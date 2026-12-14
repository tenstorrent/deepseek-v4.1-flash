// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_galaxy.h"
#include "vision/dsv41_image_wire.h"

#include "common/sha256.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <unistd.h>

namespace {

// How often the launch thread reads the steps done beside a launch, and what the server is told to ask again in: a
// launch is tens of milliseconds at least.
constexpr uint64_t poll_ns = 500000;

// A continuation's record is applied at the step two past the steps done as its stage begins (measured on the
// placed load at 32 users, two armed pairs), and the device allows it two steps
// more: a launch thread that was not scheduled or a slow read-back costs whole steps.
constexpr uint32_t arm_steps = 2, arm_margin = 2;
// The steps of its launch a seat inside it is begun with at least: its record's edge, two steps to its members, its
// caches written twice two steps apart, and an arm behind them.
constexpr uint32_t seat_steps = 24;
// The steps of its launch a state's staging for the next lay is begun with at least. Its caches' write beside the
// launch takes more (measured on the real line at 64-step launches: 41 ms a pass, 147 ms the most; a step 19 ms),
// and one that outlasts the launch holds the launch's end as long: the lay's relay would read and write the same
// state behind that end, on its slowest chip (measured there: 0.02 s the read, 0.03 s the write).
constexpr uint32_t stage_steps = 2;
// The steps behind a seat before the launch begins another: the server's edge places the prompts that waited on the
// seated states, and their arms go ahead of a seat.
constexpr uint32_t seat_rest = 2;
// The step a lay is cut at with `done` of its steps done: the verify's edge a whole verify ahead, two steps on or
// three. A tile runs a step ahead of the count read at most, and the seam's word is a step's time at most: both are
// short of it.
constexpr uint32_t cut_step(uint32_t done) {
    return (done + 3) / 2 * 2;
}
static_assert(cut_step(0) == 2 && cut_step(1) == 4 && cut_step(2) == 4 && cut_step(3) == 6);

// A refused cut restores the original end. Allow one more attempt two verify
// cycles later, only if it still saves at least one complete verify. No poll,
// arm or other seat operation can intervene on this launch thread.
struct CutResult {
    uint32_t at;
    bool stands;
};
constexpr CutResult try_cut(uint32_t at, uint32_t end, bool retry, auto cut) {
    if (cut(at)) {
        return {at, true};
    }
    if (retry && end - at >= 6) {
        return {at + 4, cut(at + 4)};
    }
    return {at, false};
}
static_assert([] {
    unsigned calls = 0;
    const auto attempt = [&](uint32_t at) { ++calls; return at == 14; };
    const auto recovered = try_cut(10, 20, true, attempt);
    const auto missed = try_cut(8, 20, true, attempt);
    const auto late = try_cut(10, 14, true, attempt);
    const auto off = try_cut(10, 20, false, attempt);
    const auto first = try_cut(14, 20, true, attempt);
    return calls == 7 && recovered.stands && recovered.at == 14 && !missed.stands && missed.at == 12 &&
           !late.stands && late.at == 10 && !off.stands && off.at == 10 && first.stands && first.at == 14;
}());

// What a prompt no slot holds a state of is refused as: by its room where its request names one.
constexpr Dsv41DeviceError stateless(const Dsv41Room &room) {
    return room.named ? Dsv41DeviceError::room_state : Dsv41DeviceError::no_state;
}

const char *armed_name(Dsv41GalaxyArmed status) {
    constexpr const char *names[] = {"APPLIED", "UNSERVED", "RUNNING", "not taken"};
    return names[size_t(status)];
}

uint64_t now_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

double ms_of(uint64_t ns) {
    return double(ns) / 1e6;
}

// What a device with a vocabulary to walk a form by covers of one: every field of it, each held by validation.
constexpr uint32_t form_can = dsv41_can_json_object | dsv41_can_json_schema | dsv41_can_tool_choice |
                              dsv41_can_serial_calls | dsv41_can_call_form;

// The first of `count` ids a form's `state` does not allow, the state moved through those before it; `count`: the
// form holds them all.
size_t ids_in_form(const Dsv41Grammar &grammar, const Dsv41GrammarVocab &vocab, uint32_t &state, const int32_t *ids,
                   size_t count) {
    size_t held = 0;
    while (held < count && dsv41_grammar_take(grammar, vocab, state, ids[held])) {
        ++held;
    }
    return held;
}

// Whether a request under `sampling` asks a filter of its launch. A greedy row takes its top, which every kept set
// holds: it asks none.
bool asks_filter(const Dsv41Sampling &sampling) {
    return sampling.temperature != 0.0f && (sampling.top_k != 0 || sampling.top_p != 1.0f);
}

// Whether a request under `sampling` asks its launch to bar the call block's tag from its reply, in its reasoning
// and its content: a reply that may call no tool, on a device that knows the tag's token by its vocabulary.
bool asks_ban(const Dsv41Sampling &sampling, const Dsv41GrammarVocab *vocab) {
    return sampling.no_calls && vocab;
}

// Whether a request under `sampling` takes its launch's near ties: one whose rows the test rounds do not read again
// and whose reply no form holds.
bool asks_near(const Dsv41Sampling &sampling) {
    return !asks_filter(sampling) && !sampling.grammar && !dsv41_sampling_formed(sampling);
}

} // namespace

std::string dsv41_galaxy_refusal(const Dsv41GalaxyBounds &b) {
    const auto n = [](uint64_t value) { return std::to_string(value); };
    if (b.users == 0 || b.user_rows == 0 || b.ring_tokens == 0 || b.group_entries == 0 || b.stop_tokens == 0 ||
        b.context_tokens < 2) {
        return "a launch with no user, no row a user, no ring, no deal, no stop token or no context";
    }
    if (b.slots == 0 || b.slots > b.users) {
        return "a launch of " + n(b.users) + " users with " + n(b.slots) + " of them laid from a state: 1 to its users";
    }
    if (b.steps == 0 || b.steps % 2 != 0) {
        return "a served launch's steps are even, a verify and a draft step in turn: " + n(b.steps);
    }
    if (uint64_t(b.steps) * b.user_rows > b.group_entries) {
        return n(b.steps) + " steps of " + n(b.user_rows) + " rows a user pass the " + n(b.group_entries) +
               " entries the lay's deal holds ahead of a user: at most " + n(b.group_entries / b.user_rows) + " steps";
    }
    if (uint64_t(b.steps / 2) * b.user_rows > b.ring_tokens) {
        return n(b.steps) + " steps are " + n(b.steps / 2) + " verifies of " + n(b.user_rows) +
               " tokens a user at most, over its ring of " + n(b.ring_tokens) +
               " tokens, which nobody reads inside a launch: at most " + n(2 * (b.ring_tokens / b.user_rows)) +
               " steps";
    }
    if (b.reach != 0 && b.reach < uint64_t(b.steps / 2) * b.user_rows) {
        return "a reach of " + n(b.reach) + " positions is under the " + n(uint64_t(b.steps / 2) * b.user_rows) +
               " a user commits in a launch of " + n(b.steps) + " steps: a lay allots a carried turn a launch at least";
    }
    if (b.steps / 2 >= b.context_tokens) {
        return n(b.steps / 2) + " verifies a launch fill the context of " + n(b.context_tokens) + " tokens";
    }
    if (b.forced_tokens > uint64_t(b.steps / 2) * b.user_rows) {
        return "a launch that forces " + n(b.forced_tokens) + " tokens of a user's tail (forced_tokens), over the " +
               n(uint64_t(b.steps / 2) * b.user_rows) + " a user commits in its " + n(b.steps / 2) + " verifies";
    }
    return "";
}

bool dsv41_galaxy_tail_held(const int32_t *ids, size_t count, size_t held, size_t since, size_t tail, uint32_t rows) {
    const int32_t *end = ids + count;
    const size_t words = size_t(std::count_if(end - tail, end, dsv41_image_word_is));
    if (words == 0) {
        return true;
    }
    const size_t stepped = held != 0 && dsv41_image_word_is(ids[held - 1]) ? 1 : 0;
    return since == 0 && words + stepped == rows && std::all_of(end - tail, end - tail + words, dsv41_image_word_is) &&
           !dsv41_image_word_is(end[-1]);
}

Dsv41GalaxyDevice::Dsv41GalaxyDevice(const Dsv41GalaxyRules &rules, Dsv41GalaxySeam &seam)
    : rules_(rules), seam_(seam), bounds_(seam.bounds()) {
    if (rules.launch_ns == 0 || rules.stop_ns == 0 || !rules.leave) {
        throw std::invalid_argument("the Galaxy device's rules: a launch's time (launch_ms), a failure's time to "
                                    "the exit (stop_ms) and a way to leave, none of them 0");
    }
    if (rules.gather_ns > dsv41_galaxy_gather_most_ns) {
        throw std::invalid_argument("the Galaxy device's rules: a gather (gather_ms) of a day at most");
    }
    if (rules.reply_tokens == 0) {
        throw std::invalid_argument("the Galaxy device's rules: the most tokens a reply holds (reply_tokens), not 0");
    }
    const std::string refusal = dsv41_galaxy_refusal(bounds_);
    if (!refusal.empty()) {
        throw std::invalid_argument("the Galaxy device's launch: " + refusal);
    }
    if (rules.turn_tokens > bounds_.turn_tokens) {
        throw std::invalid_argument("the Galaxy device's rules: a turn of " + std::to_string(rules.turn_tokens) +
                                    " ids (turn_tokens) on a launch that runs " + std::to_string(bounds_.turn_tokens) +
                                    " as one (its bounds' turn_tokens)");
    }
    const uint32_t verifies = bounds_.steps / 2;
    if (rules.tail_tokens != 0 && bounds_.forced_tokens == 0) {
        throw std::invalid_argument("the Galaxy device's rules: a tail of " + std::to_string(rules.tail_tokens) +
                                    " tokens (tail_tokens) on a launch that forces none (its bounds' forced_tokens)");
    }
    // A launch surely holds a turn whose tail's verifies, a user's rows of forced tokens each, and whose reply's, a
    // token each, are its own at most, its tail under what a launch forces: a user that is asked that whole is
    // stopped behind it.
    const uint64_t forcing = (uint64_t(rules.tail_tokens) + bounds_.user_rows - 1) / bounds_.user_rows;
    const uint64_t turn = uint64_t(rules.reply_tokens) + rules.tail_tokens;
    const bool held = forcing + rules.reply_tokens <= verifies &&
                      (rules.tail_tokens == 0 || rules.tail_tokens < bounds_.forced_tokens);
    if (!held && bounds_.reach != turn) {
        throw std::invalid_argument("the Galaxy device's rules: a reply of " + std::to_string(rules.reply_tokens) +
                                    " tokens (reply_tokens) behind a tail of " + std::to_string(rules.tail_tokens) +
                                    " (tail_tokens) is not surely one launch's, " + std::to_string(verifies) +
                                    " verifies that force a tail under " + std::to_string(bounds_.forced_tokens) +
                                    " tokens, so its turn is carried, and the launch's lay allots a reach of " +
                                    std::to_string(bounds_.reach) + " positions: the reach is the two's sum, " +
                                    std::to_string(turn));
    }
    const uint32_t cut = rules.cut_steps;
    if (cut != 0 && (cut % 2 != 0 || cut + 2 > bounds_.steps)) {
        throw std::invalid_argument("the Galaxy device's rules: a lay cut at its step " + std::to_string(cut) +
                                    " at least (cut_steps): an even step, a verify and a draft step in turn, with a " +
                                    "verify of the launch's " + std::to_string(bounds_.steps) +
                                    " steps left behind it, 2 to " + std::to_string(bounds_.steps - 2));
    }
    if (cut != 0 && (bounds_.reach == 0 || !bounds_.cuts)) {
        throw std::invalid_argument(std::string("the Galaxy device's rules: a lay cut (cut_steps) on a launch ") +
                                    (bounds_.reach == 0 ? "with no reach: no turn is carried across a cut"
                                                        : "whose seam cuts none (its bounds' cuts)"));
    }
    if (rules.cut_arrivals && cut == 0) {
        throw std::invalid_argument("the Galaxy device's rules: a lay cut for a state's arrival (cut_arrivals) with "
                                    "no lay cut (cut_steps)");
    }
    if (rules.cut_stops && cut == 0) {
        throw std::invalid_argument("the Galaxy device's rules: a lay cut for a turn its launch stopped (cut_stops) "
                                    "with no lay cut (cut_steps)");
    }
    if (rules.accept_milli != 0) {
        if (rules.accept_milli < 1000u || rules.accept_milli > bounds_.user_rows * 1000u) {
            throw std::invalid_argument("the Galaxy device's rules: accept_length must be 0 (off) or in [1, " +
                                        std::to_string(bounds_.user_rows) + "]");
        }
        if (rules.near_gap != 0) {
            throw std::invalid_argument(
                "the Galaxy device's rules: accept_length cannot be combined with near_gap");
        }
    }
    shape_ = {dsv41_can_temperature | dsv41_can_seed | dsv41_can_max_tokens | dsv41_can_stop_tokens | dsv41_can_top_p |
                  dsv41_can_top_k | (rules.vocab ? form_can : 0u) | (bounds_.images ? dsv41_can_images : 0u),
              bounds_.slots,
              bounds_.context_tokens,
              bounds_.ring_tokens,
              verifies,
              rules.end_token,
              rules.reply_tokens};
    slots_.resize(bounds_.slots);
    tokens_.resize(size_t(bounds_.slots) * rules.reply_tokens);
    take_room_ = size_t(verifies) * bounds_.user_rows;
    // A user that stands keeps the ids it committed since its state across launches, the reach's at most.
    since_room_ = std::max<size_t>(take_room_, bounds_.reach);
    laid_.resize(bounds_.slots);
    freed_.resize(bounds_.slots);
    seating_.resize(bounds_.slots);
    unseated_.resize(bounds_.slots);
    armed_.resize(bounds_.slots);
    cuts_.resize(bounds_.slots);
    stopped_.resize(bounds_.slots);
    seat_slots_.reserve(bounds_.slots);
    seat_stands_.resize(bounds_.slots);
    since_.resize(bounds_.slots * since_room_);
    asks_.resize(bounds_.slots);
    awaited_.resize(bounds_.slots);
    streams_.resize(bounds_.slots);
    gathered_.resize(bounds_.slots);
    fresh_.resize(bounds_.slots);
    finishes_.resize(bounds_.slots);
    took_.resize(bounds_.slots);
    took_tokens_.resize(bounds_.slots * take_room_);
    shown_ns_.resize(size_t(bounds_.steps) + 1);
    launcher_ = std::thread([this] { run(); });
    watcher_ = std::thread([this] { watch(); });
    seam_.on_offer([this](size_t state) { return vacate(uint32_t(state)); });
}

Dsv41GalaxyDevice::~Dsv41GalaxyDevice() {
    seam_.on_offer({});
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    launch_wake_.notify_all();
    watch_wake_.notify_all();
    launcher_.join();
    watcher_.join();
}

void Dsv41GalaxyDevice::line(const char *text) const {
    if (rules_.log_fd >= 0) {
        (void)!write(rules_.log_fd, text, std::char_traits<char>::length(text));
    }
}

void Dsv41GalaxyDevice::fail(const char *why) {
    if (failed_) {
        return;
    }
    failed_ = true;
    ready_ = false;
    deadline_ns_ = now_ns() + rules_.stop_ns;
    launch_wake_.notify_all();
    watch_wake_.notify_all();
    line("dsv41-serve: galaxy failed: ");
    line(why);
    line("\n");
}

// Whether these ids begin with `slot`'s state's ids and the first `since` its user committed since its state; before
// the open has returned no slot holds a state, and a slot whose state has not arrived holds none.
bool Dsv41GalaxyDevice::holds(uint32_t slot, const int32_t *ids, size_t count, size_t since) const {
    if (!opened_ || seam_.state_ids(slot).empty()) {
        return false;
    }
    const std::vector<int32_t> &state = seam_.state_ids(slot);
    const int32_t *committed = since_.data() + slot * since_room_;
    return count >= state.size() + since && std::equal(state.begin(), state.end(), ids) &&
           std::equal(committed, committed + since, ids + state.size());
}

// Whether `slot`'s state is one a request that names `room` is served from: the state that arrived under the room's
// nonce. A request that names none is served from any. Of a slot that holds a state.
bool Dsv41GalaxyDevice::in_room(uint32_t slot, const Dsv41Room &room) const {
    return !room.named || seam_.arrived_under(slot, room.nonce);
}

// Whether a slot holds, under `room`'s nonce, a state these ids begin with: a turn's state once the seam has made
// it, the prompt whole or its first ids, whose others the launch forces as a tail.
bool Dsv41GalaxyDevice::made(const int32_t *ids, size_t count, const Dsv41Room &room) const {
    for (uint32_t slot = 0; slot < shape_.slots; ++slot) {
        if (holds(slot, ids, count, 0) && in_room(slot, room)) {
            return true;
        }
    }
    return false;
}

// Why a turn's prompt gets no state made in its room, with counts alone; empty once the seam has made it. An
// image's row is a state's alone: a launch forces tokens.
std::string Dsv41GalaxyDevice::turn_refusal(const int32_t *ids, size_t count, const Dsv41Room &room) {
    if (!opened_) {
        return "the device has not opened its states";
    }
    if (count > rules_.turn_tokens) {
        return std::to_string(count) + " ids are over the " + std::to_string(rules_.turn_tokens) +
               " a turn holds (turn_tokens)";
    }
    if (std::any_of(ids, ids + count, dsv41_image_word_is)) {
        return "the prompt holds an image's rows";
    }
    return seam_.turn(room.nonce, ids, count);
}

// The most tokens a continuation armed with `done` of the running launch's steps done is asked: a token a verify
// from the step its record is applied at, at the latest. None behind an arm that was not taken.
uint32_t Dsv41GalaxyDevice::arm_room(uint32_t done) const {
    const uint32_t verifies = lay_ends_ / 2, late = (done + arm_steps + arm_margin + 1) / 2;
    return untaken_ || late >= verifies ? 0 : verifies - late;
}

// Whether `slot` takes a prompt asked a reply under `sampling`. A state's own prompt (its ids whole) is its slot's
// between launches: the next relay lays its user at its state again where it has moved. A slot's user's ids so far
// are its state's and those it committed since it was laid from it: a prompt that is those whole is its
// continuation, taken once its turn has ended, between launches for the next begin and inside one by an arm, for a
// limit within the arm's room. What a running launch does not arm (a limit over the arm's room, a filter where it
// runs no test rounds) waits for the next begin where its user stands until then, a state's own prompt always and a
// continuation under a reach; with no reach a continuation has no later lay. Inside a launch a state's own prompt on
// a user that has moved, and one longer than its user's ids so far while its turn runs, wait for a later edge. A
// state that arrived behind the lay is none of the launch's users: its own prompt waits for the next lay. A state
// the seam names a refusal of is laid by no lay: its own prompt is refused, the refusal's slot told. A limit that
// would move the user past its state's room (the seam's) since its state is refused with the most the prompt takes.
// A prompt that is its user's ids so far and more has a tail, `tail` ids, which its launch forces: taken where its
// user's turn has ended, or where no launch holds its user and it is at its state, which the next lay lays (a state
// that lay does not lay refuses it as its own prompt), for the rules' tail_tokens at most and with its limit within
// the state's room; between launches for the next begin, and not now while a launch runs, where its user stands
// until then: no arm forces a tail. `tail` is 0 where the prompt does not hold its user's ids so far. A tail with an
// image's word is taken where its user is at its state and the state brings the rows of the tail's image words
// (dsv41_galaxy_tail_held); with none it seats nowhere.
// A request that names its room is taken by the slot whose state arrived under the room's nonce alone (in_room).
Dsv41Seat Dsv41GalaxyDevice::seat_in(uint32_t slot, const int32_t *ids, size_t count, const Dsv41Sampling &sampling,
                                     size_t &tail) const {
    const Dsv41Seat here{Dsv41DeviceError::none, false, slot, false}, later{Dsv41DeviceError::none, false, 0, true};
    const Dsv41Seat nowhere{stateless(sampling.room), false, 0, false};
    const uint32_t max_tokens = sampling.max_tokens;
    const Laid &laid = laid_[slot];
    tail = 0;
    if (!holds(slot, ids, count, 0) || !in_room(slot, sampling.room)) {
        return nowhere;
    }
    // Read behind the check: a state that arrives between the two is held from here on.
    const std::vector<int32_t> &state = seam_.state_ids(slot);
    const bool own = count == state.size();
    // A state no lay lays seats no prompt of its own, now or later.
    if (own && !seam_.refusal(slot).empty()) {
        return {Dsv41DeviceError::state_refused, false, slot, false};
    }
    // The state's room is the request's to keep: over it no lay and no arm serves the prompt. A slot keeps no more
    // ids since its state than since_room_.
    const uint32_t room = uint32_t(std::min<size_t>(seam_.room(slot), since_room_));
    if (own && max_tokens > room) {
        return {Dsv41DeviceError::reply_limit, false, 0, false, room};
    }
    if (own && !running_) {
        return here;
    }
    // A user no launch holds, at its state: the next lay lays it there, for a prompt with a tail to force.
    const bool unlaid = !own && !laid.held && !laid.strayed && laid.since == 0;
    if (!unlaid && (!laid.held || laid.strayed)) {
        return own ? later : nowhere;
    }
    if (own && laid.since != 0) {
        return later;
    }
    if (!holds(slot, ids, count, laid.since)) {
        return nowhere;
    }
    if (!unlaid && !laid.ended) {
        return later;
    }
    tail = count - state.size() - laid.since;
    // An image's row is a state's: a tail's image words are forced where the state brings their rows.
    if (tail > rules_.tail_tokens ||
        !dsv41_galaxy_tail_held(ids, count, state.size(), laid.since, tail, seam_.tail_rows(slot))) {
        return nowhere;
    }
    if (unlaid && !seam_.refusal(slot).empty()) {
        return {Dsv41DeviceError::state_refused, false, slot, false};
    }
    const size_t ahead = laid.since + tail;
    if (ahead + max_tokens > room) {
        return {Dsv41DeviceError::reply_limit, false, 0, false, room - uint32_t(std::min<size_t>(ahead, room))};
    }
    if (!running_) {
        return here;
    }
    // The latch stages no forced token: a tail is the next begin's, where its user stands until then.
    if (tail != 0) {
        return laid.since == 0 || bounds_.reach != 0 ? later : nowhere;
    }
    const bool stands = own || bounds_.reach != 0;
    if (!filters_ && asks_filter(sampling)) {
        return stands ? later : Dsv41Seat{Dsv41DeviceError::not_covered, false, 0, false};
    }
    // Under a reach a turn the launch does not hold whole is armed where a verify of it is left: it is carried.
    const uint32_t arms = arm_room(done_);
    if (max_tokens <= arms || (bounds_.reach != 0 && arms != 0)) {
        return here;
    }
    return stands ? later : Dsv41Seat{Dsv41DeviceError::reply_limit, false, 0, false};
}

// A prompt is served in the first slot that takes it and holds no user: two slots may hold one prompt's state
// (twins), and the second request of the prompt is the free one's, not a wait behind the first's reply. Where every
// slot that takes it holds a user it waits for the first of them; else it waits where a slot may take it later.
// Of the free slots that take it with a tail, the one that forces the fewest ids is its seat: the longest state of
// those it begins with. A state no lay lays refuses a prompt with a tail where no other slot takes the prompt or
// holds it back. A prompt no slot takes, whose tail a slot holds to be over the rules' bound, is told in a line.
Dsv41Seat Dsv41GalaxyDevice::seat(const int32_t *ids, size_t count, const Dsv41Sampling &sampling) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) {
        return {Dsv41DeviceError::failed, false, 0, false};
    }
    // A turn's prompt has no state until the seam makes it in its room's slot: from there it is that state's own.
    const std::string unseated =
        sampling.room.turn && !made(ids, count, sampling.room) ? turn_refusal(ids, count, sampling.room) : "";
    if (!unseated.empty()) {
        const std::string text = "dsv41-serve: galaxy: a turn of " + std::to_string(count) + " ids under nonce " +
                                 std::to_string(sampling.room.nonce) + " is not seated: " + unseated + "\n";
        line(text.c_str());
        return {Dsv41DeviceError::turn_unseated, false, 0, false};
    }
    Dsv41Seat best{Dsv41DeviceError::no_state, false, 0, false}, nearest = best, declined = best;
    bool taken = false;
    size_t least = SIZE_MAX, over = SIZE_MAX;
    int32_t waits = -1;
    for (uint32_t slot = 0; slot < shape_.slots && opened_; ++slot) {
        size_t tail = 0;
        const Dsv41Seat seat = seat_in(slot, ids, count, sampling, tail);
        // The first slot that takes it not now while a launch runs, its user unlaid or at rest.
        const bool rests = !laid_[slot].held || laid_[slot].ended;
        waits = waits < 0 && seat.error == Dsv41DeviceError::none && seat.later && running_ && rests ? int32_t(slot)
                                                                                                     : waits;
        const bool refuses = seat.error == Dsv41DeviceError::state_refused;
        if (refuses && tail == 0) {
            refused(slot);
        }
        const bool here = seat.error == Dsv41DeviceError::none && !seat.later;
        const bool vacant = here && !slots_[slot].placed;
        if ((refuses || vacant) && tail == 0) {
            return seat;
        }
        nearest = vacant && tail < least ? seat : nearest;
        least = vacant ? std::min(least, tail) : least;
        over = tail > rules_.tail_tokens ? std::min(over, tail) : over;
        declined = refuses && declined.error == Dsv41DeviceError::no_state ? seat : declined;
        // The first slot that takes it and holds a user is the wait's from here on.
        if (taken || vacant || refuses) {
            continue;
        }
        taken = here;
        if (here || seat.later || (seat.error == Dsv41DeviceError::reply_limit && !best.later)) {
            best = seat;
        }
    }
    if (least != SIZE_MAX) {
        return nearest;
    }
    // The prompt waits, and the next begin may serve it in that slot: the running lay's cut is its to ask (cut_owed).
    if (waits >= 0) {
        cuts_[size_t(waits)] = true;
    }
    if (best.error != Dsv41DeviceError::no_state) {
        return best;
    }
    // A state that waits at the seam for a slot seats its own prompt once a slot holds it.
    // A named handoff can leave a suffix for the first lay. Recheck rows and limits in seat_in once seated.
    const size_t max_tail = sampling.room.named && !sampling.room.turn ? rules_.tail_tokens : 0;
    if (opened_ && seam_.waits(ids, count, sampling.room, max_tail)) {
        return {Dsv41DeviceError::none, false, 0, true};
    }
    if (declined.error == Dsv41DeviceError::state_refused) {
        refused(declined.slot);
        return declined;
    }
    if (over != SIZE_MAX) {
        tail_refused(over);
    }
    return {stateless(sampling.room), false, 0, false};
}

// A prompt no slot takes for its tail, the shortest a slot holds of it: over the rules' bound. Counts alone.
void Dsv41GalaxyDevice::tail_refused(size_t tail) const {
    char text[200];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: a prompt's tail of %zu tokens is over the %u a tail holds (tail_tokens): no "
                  "state\n",
                  tail, rules_.tail_tokens);
    line(text);
}

Dsv41DeviceError Dsv41GalaxyDevice::place(uint32_t slot, const int32_t *ids, size_t count, size_t cached,
                                          const Dsv41Sampling &sampling, bool stream) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) {
        return Dsv41DeviceError::failed;
    }
    const bool running = (phase_ == Phase::posted || phase_ == Phase::launching) && !taking_;
    // Behind a lay's asks and ahead of its begin a seat tells no wait: the prompt waits on the slot for the next
    // begin, and the lay's cut is its to ask (cut_owed).
    if (running && !running_ && slot < shape_.slots) {
        cuts_[slot] = true;
    }
    if (running || slot >= shape_.slots) {
        return running ? Dsv41DeviceError::in_step : Dsv41DeviceError::bad_slot;
    }
    Slot &user = slots_[slot];
    if (user.placed || count == 0 || cached > count) {
        return user.placed ? Dsv41DeviceError::slot_taken : Dsv41DeviceError::no_prompt;
    }
    if (sampling.max_tokens == 0 || count > shape_.context_tokens ||
        sampling.max_tokens > shape_.context_tokens - count) {
        return Dsv41DeviceError::context;
    }
    // The end token takes a stop token's place of the request line unless ignore_eos is set.
    const uint32_t eos_slot = sampling.ignore_eos ? 0u : 1u;
    if (sampling.stop_count > dsv41_stop_tokens || sampling.stop_count + eos_slot > bounds_.stop_tokens) {
        return Dsv41DeviceError::stop_tokens;
    }
    if (sampling.max_tokens > shape_.reply_tokens) {
        return Dsv41DeviceError::reply_limit;
    }
    // Without a vocabulary the word covers no form: a sampling that asks one, or brings a grammar, needs a capability
    // it has not. A grammar is walked by the vocabulary it was compiled for: the rules', by its count of tokens.
    const bool walked = !sampling.grammar || (rules_.vocab && sampling.grammar->tokens == rules_.vocab->size());
    // A top_p is a share over 0 to 1: the server lays one of 0 as temperature 0 before its place.
    const bool shared = sampling.top_p > 0.0f && sampling.top_p <= 1.0f;
    if ((dsv41_sampling_needs(sampling) & ~shape_.capability) != 0 || !walked || !shared) {
        return Dsv41DeviceError::not_covered;
    }
    if (dsv41_sampling_formed(sampling) && !sampling.grammar) {
        return Dsv41DeviceError::grammar;
    }
    if (!opened_) {
        return Dsv41DeviceError::no_state;
    }
    // Inside a launch the slot takes its user's continuation alone: what the seat would hold back is refused here.
    size_t tail = 0;
    const Dsv41Seat seat = seat_in(slot, ids, count, sampling, tail);
    if (seat.error != Dsv41DeviceError::none) {
        return seat.error;
    }
    // A state that arrived behind the lay has no user in the launch that runs.
    if (seat.later && !laid_[slot].held) {
        return Dsv41DeviceError::no_state;
    }
    if (seat.later && !laid_[slot].ended) {
        return Dsv41DeviceError::slot_taken;
    }
    // A limit is the request's to lower; a tail no arm forces is not.
    if (seat.later) {
        return laid_[slot].since == 0 && tail == 0 ? Dsv41DeviceError::reply_limit : Dsv41DeviceError::no_state;
    }
    Dsv41GalaxyAsk ask{};
    ask.served = true;
    ask.temperature = std::bit_cast<uint32_t>(sampling.temperature);
    ask.seed = sampling.seed;
    ask.max_tokens = sampling.max_tokens;
    ask.stop_count = 0;
    if (!sampling.ignore_eos) {
        ask.stops[ask.stop_count++] = rules_.end_token;
    }
    std::copy_n(sampling.stop_tokens, sampling.stop_count, ask.stops + ask.stop_count);
    ask.stop_count += sampling.stop_count;
    const bool filter = asks_filter(sampling);
    ask.top_k = filter ? sampling.top_k : 0;
    ask.top_p = filter ? sampling.top_p : 1.0f;
    if (asks_ban(sampling, rules_.vocab)) {
        ask.edits[ask.edit_count++] = {rules_.vocab->dsml(), false};
    }
    ask.near = asks_near(sampling) ? rules_.near_gap : 0u;
    ask.near_prompt = uint32_t(count);
    ask.accept_milli = rules_.accept_milli;
    user = {};
    user.placed = true;
    cuts_[slot] = false;
    user.continues = count != seam_.state_ids(slot).size();
    user.placed_ns = now_ns();
    user.stream = stream;
    user.ask = ask;
    user.formed = sampling.grammar != nullptr;
    if (user.formed) {
        user.grammar = *sampling.grammar;
        user.automaton = user.grammar.start;
    }
    // The tail lies behind the ids its user holds, where its launches' commits of it are held to it (forced_in).
    user.tail = tail;
    std::copy_n(ids + (count - tail), tail, since_.begin() + ptrdiff_t(slot * since_room_ + laid_[slot].since));
    // A gather ends once every slot holds a user.
    launch_wake_.notify_all();
    return Dsv41DeviceError::none;
}

Dsv41DeviceError Dsv41GalaxyDevice::free(uint32_t slot) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) {
        return Dsv41DeviceError::failed;
    }
    const bool running = phase_ == Phase::posted || phase_ == Phase::launching;
    if (running || slot >= shape_.slots) {
        return running ? Dsv41DeviceError::in_step : Dsv41DeviceError::bad_slot;
    }
    if (!slots_[slot].placed) {
        return Dsv41DeviceError::slot_free;
    }
    slots_[slot] = {};
    // A carried turn freed between its launches ends where its user stands: the next begin asks it no more.
    laid_[slot].ended = laid_[slot].ended || !running_;
    freed_[slot] = true;
    give_back();
    return Dsv41DeviceError::none;
}

// Whether nothing reads `slot`'s state. A lay reads the states from its begun step to its launch's begin. Beside the
// running launch, whose users read the Galaxy's caches alone, a state is read by nobody but while a seat inside the
// launch lays it. With the lock held.
bool Dsv41GalaxyDevice::unread(uint32_t slot) const {
    return !laying_ || (running_ && !seating_[slot]);
}

// Whether `slot`'s user's turn runs in the launch. With the lock held.
bool Dsv41GalaxyDevice::turning(uint32_t slot) const {
    return running_ && laid_[slot].held && !laid_[slot].ended;
}

// Each freed slot's state back to the seam where nothing reads it (unread): what is freed while a lay reads the
// states waits for the launch's begin. One freed inside its turn goes back at the free as one freed behind it, so
// that its room is told free with its reply's end: its user commits on in the launch to the lay's end, read by
// nobody, and where the state leaves no seat inside that launch is its slot's (unseated_): the slot's next state is
// the next lay's, and is owed the lay's cut as one whose seat did not stand (cut_owed). A slot placed again by then
// keeps its state until it is freed again. With the lock held.
void Dsv41GalaxyDevice::give_back() {
    for (uint32_t slot = 0; slot < bounds_.slots; ++slot) {
        if (!freed_[slot] || slots_[slot].placed || !unread(slot)) {
            continue;
        }
        freed_[slot] = false;
        const bool turns = turning(slot);
        // A state that leaves takes its user with it: the slot's next state is laid fresh. No prompt waits on it.
        const bool left = seam_.give_back(slot);
        laid_[slot] = left ? Laid{} : laid_[slot];
        cuts_[slot] = cuts_[slot] && !left;
        unseated_[slot] = unseated_[slot] || (left && turns);
    }
}

// An offer of a state for `slot` while it still holds one, on the seam's thread: the held state goes back as a freed
// slot's (give_back: a slot that holds a user keeps its state until it is freed) where nothing reads the state, so a
// state whose prompt was never placed does not keep its slot. Where a lay reads it or its user's turn runs nothing is
// owed to the offer. False where the state stays, and of a slot that holds none.
bool Dsv41GalaxyDevice::vacate(uint32_t slot) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_ || !opened_ || slot >= bounds_.slots || !unread(slot) || turning(slot)) {
        return false;
    }
    if (seam_.state_ids(slot).empty()) {
        return false;
    }
    freed_[slot] = true;
    give_back();
    return seam_.state_ids(slot).empty();
}

// A slot whose state the launch does not take, its own prompt refused at the seat: the seam's name of it in a line,
// and the state back to the seam as a freed slot's is, so no later lay reads it and its slot takes another. With
// the lock held.
void Dsv41GalaxyDevice::refused(uint32_t slot) {
    const std::string text = "dsv41-serve: galaxy: slot " + std::to_string(slot) +
                             "'s state is refused to its own prompt and given back: " + seam_.refusal(slot) + "\n";
    line(text.c_str());
    freed_[slot] = true;
    give_back();
}

Dsv41Read Dsv41GalaxyDevice::read(uint32_t slot, int32_t *tokens, size_t room) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) {
        return {Dsv41DeviceError::failed, 0, Dsv41Finish::none};
    }
    if (slot >= shape_.slots || !slots_[slot].placed) {
        return {slot >= shape_.slots ? Dsv41DeviceError::bad_slot : Dsv41DeviceError::slot_free, 0, Dsv41Finish::none};
    }
    Slot &user = slots_[slot];
    const size_t count = std::min(room, user.committed - user.read);
    std::copy_n(tokens_.begin() + ptrdiff_t(size_t(slot) * shape_.reply_tokens + user.read), count, tokens);
    user.read += count;
    return {Dsv41DeviceError::none, count,
            user.launched && user.read == user.committed ? user.finish : Dsv41Finish::none};
}

Dsv41DeviceError Dsv41GalaxyDevice::begin_step() {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) {
        return Dsv41DeviceError::failed;
    }
    if (phase_ != Phase::idle) {
        return Dsv41DeviceError::in_step;
    }
    // A user is launched once: its reply ends in its launch. Inside a running launch the step is that launch's to
    // its next turn's end or its own, and its launch thread arms what was placed; with no launch and no reply to
    // wait for the step ends at once, as it does for a reply that ended with no step begun.
    const bool waits =
        std::any_of(slots_.begin(), slots_.end(), [](const Slot &user) { return user.placed && !user.launched; });
    phase_ = owed_ ? Phase::took : running_ ? Phase::launching : waits ? Phase::posted : Phase::took;
    taking_ = phase_ == Phase::posted;
    owed_ = false;
    const uint64_t now = now_ns();
    turns_begun_ns_ += told_at_ns_ != 0 ? now - told_at_ns_ : 0;
    told_at_ns_ = 0;
    ended_at_ns_ = now;
    launch_wake_.notify_all();
    return Dsv41DeviceError::none;
}

Dsv41Stepped Dsv41GalaxyDevice::stepped(uint64_t &due_ns) {
    const std::lock_guard<std::mutex> lock(mutex_);
    due_ns = 0;
    if (failed_ || phase_ == Phase::idle) {
        return Dsv41Stepped::idle;
    }
    if (phase_ != Phase::took) {
        due_ns = poll_ns;
        return taking_ ? Dsv41Stepped::taking : Dsv41Stepped::running;
    }
    phase_ = Phase::idle;
    told_at_ns_ = now_ns();
    const uint64_t behind = told_at_ns_ - ended_at_ns_;
    ++turns_;
    turns_told_ns_ += behind;
    turn_told_most_ns_ = std::max(turn_told_most_ns_, behind);
    return Dsv41Stepped::ended;
}

void Dsv41GalaxyDevice::on_step_end(std::function<void()> ended) {
    const std::lock_guard<std::mutex> lock(mutex_);
    ended_ = std::move(ended);
}

void Dsv41GalaxyDevice::reset() {
    const std::lock_guard<std::mutex> lock(mutex_);
    fail("the server reset the device");
}

void Dsv41GalaxyDevice::begin() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        begun_ = true;
    }
    launch_wake_.notify_all();
}

Dsv41GalaxyCounts Dsv41GalaxyDevice::counts() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return counts_;
}

// A reply's tokens or its end to read: the step's end to tell, or with no step begun owed to the next one. With the
// lock held.
void Dsv41GalaxyDevice::step_ended() {
    owed_ = owed_ || phase_ == Phase::idle;
    end_told();
}

// The step in flight's end is the server's to ask from here, stamped for the lay's line. With the lock held.
void Dsv41GalaxyDevice::end_told() {
    if (phase_ != Phase::launching) {
        return;
    }
    phase_ = Phase::took;
    ended_at_ns_ = now_ns();
    if (ended_) {
        ended_();
    }
}

// A reply that ends with no token of its own: its slot's fault alone. With the lock held.
void Dsv41GalaxyDevice::fault(Slot &user) {
    user.committed = 0;
    user.finish = Dsv41Finish::fault;
    user.launched = true;
    step_ended();
}

// What a take that stood read of `slot`'s user, or at `last` the launch's end, onto its slot. The tokens `took`
// holds, the launch thread's, are the ids the user committed since its last take while its turn runs, and its reply
// whole once its turn has ended. The reply must begin with the ids told of it while it ran: one that does not means
// a read beside the launch was not sound, and the device fails by that name. The ids not told before are its ids
// since its state from here on and, where the request the launch holds an ask of is still in the slot, its reply's,
// the step's end to tell. Its turn ends with its finish; one that runs on at the launch's end is carried where the
// launch committed a token of it or armed it, its turn not ended, and failed alone where a turn the launch began
// with committed none. The ids its launch was given to force are its ids since its state alone (forced_in): no
// reply's, and a take of none but those ends no step. With the lock held.
void Dsv41GalaxyDevice::took_ids(uint32_t slot, const Dsv41GalaxyTook &took, bool last) {
    Laid &laid = laid_[slot];
    const bool whole = took.finish != Dsv41Finish::none;
    const size_t told = laid.since - laid.before, held = whole ? told : 0;
    const auto tokens = took_tokens_.begin() + ptrdiff_t(size_t(slot) * take_room_);
    const auto turn = since_.begin() + ptrdiff_t(slot * since_room_ + laid.before);
    const size_t alike =
        size_t(std::mismatch(tokens, tokens + ptrdiff_t(std::min(held, took.count)), turn).first - tokens);
    if (alike != held) {
        throw std::runtime_error("a stream was told ids its reply does not hold: slot " + std::to_string(slot) +
                                 "'s was told " + std::to_string(told) + " and its reply taken at its turn's end " +
                                 "holds " + std::to_string(took.count) + ", alike in the first " +
                                 std::to_string(alike));
    }
    const size_t fresh = took.count - held;
    if (laid.since + fresh > since_room_) {
        throw std::runtime_error("the launch committed " + std::to_string(told + fresh) + " tokens for slot " +
                                 std::to_string(slot) + "'s user behind " + std::to_string(laid.before) +
                                 " since its state, over the " + std::to_string(since_room_) + " a slot keeps");
    }
    const size_t forced = forced_in(slot, took_tokens_.data() + size_t(slot) * take_room_ + held, fresh, whole);
    std::copy_n(tokens + ptrdiff_t(held), fresh, turn + ptrdiff_t(told));
    laid.since += fresh;
    laid.ended = whole || last;
    if (!last) {
        ++(whole || fresh != 0 ? told_ : unmoved_);
    }
    if (laid.ended) {
        ends_least_ = std::min(ends_least_, done_);
        ends_most_ = std::max(ends_most_, done_);
    }
    Slot &user = slots_[slot];
    if (!user.asked || user.launched) {
        return;
    }
    // A user under a form is told the ids its form holds: the first one out of it ends the reply there.
    const int32_t *ids = took_tokens_.data() + size_t(slot) * take_room_ + held + forced;
    const size_t past = fresh - forced;
    const size_t in_form = user.formed ? ids_in_form(user.grammar, *rules_.vocab, user.automaton, ids, past) : past;
    const bool broken = in_form != past;
    if (user.committed + in_form > shape_.reply_tokens) {
        throw std::runtime_error("slot " + std::to_string(slot) + "'s reply holds " +
                                 std::to_string(user.committed + in_form) + " tokens, over a reply's " +
                                 std::to_string(shape_.reply_tokens));
    }
    std::copy_n(ids, in_form, tokens_.begin() + ptrdiff_t(size_t(slot) * shape_.reply_tokens + user.committed));
    if (user.tail != 0 && user.committed == 0 && in_form != 0) {
        forced_line(slot);
    }
    user.committed += in_form;
    served_tokens_ += in_form;
    if (in_form != 0) {
        const size_t band = size_t(std::ranges::upper_bound(take_band_ends, user.taken) - take_band_ends);
        ++user.takes[band][std::min(in_form, take_bins) - 1];
        ++user.taken;
    }
    if (broken) {
        form_left(slot);
    }
    const bool began = laid.since != laid.before || armed_[slot];
    user.carried = laid.ended && !broken && !whole && began && bounds_.reach != 0;
    carried_ += user.carried;
    if (laid.ended && !broken && !user.carried) {
        user.finish = whole ? took.finish : Dsv41Finish::fault;
        user.launched = true;
        ++served_;
        unfinished_ += !whole;
    }
    if (user.launched && user.stream) {
        takes_line(slot);
    }
    if (laid.ended || past != 0) {
        step_ended();
    }
    laid.ended = laid.ended && !user.carried;
}

// The first of the `count` ids a take read of `slot`'s user since its last that its launch was given to force: the
// next of its prompt's tail, as many as the request the launch holds an ask of has left of it. They must be the
// tail's, which lies behind the slot's ids since its state from its place, and a turn that has ended (`whole`) has
// left none of it: a launch that committed another token, or ended a turn inside its tail, did not force what it was
// given, and the device fails by that name. With the lock held.
size_t Dsv41GalaxyDevice::forced_in(uint32_t slot, const int32_t *ids, size_t count, bool whole) {
    Slot &user = slots_[slot];
    if (!user.asked || user.launched) {
        return 0;
    }
    const size_t forced = std::min(count, user.tail - user.forced);
    const int32_t *given = since_.data() + slot * since_room_ + laid_[slot].since;
    const size_t alike = size_t(std::mismatch(ids, ids + forced, given).first - ids);
    if (alike != forced || (whole && user.forced + forced != user.tail)) {
        throw std::runtime_error("a launch did not force the tail it was given: slot " + std::to_string(slot) +
                                 "'s user was given a tail of " + std::to_string(user.tail) + " tokens, committed " +
                                 std::to_string(user.forced + alike) + " of them" +
                                 (alike != forced ? " and then another token" : " and ended its turn"));
    }
    user.forced += forced;
    return forced;
}

// A turn's tail in a line, at its first reply token: counts and a time. With the lock held.
void Dsv41GalaxyDevice::forced_line(uint32_t slot) const {
    const Slot &user = slots_[slot];
    char text[240];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: slot %u's prompt's tail of %zu tokens was forced in %u launches, its first "
                  "reply token %.1f ms behind its place\n",
                  slot, user.tail, user.forcings, ms_of(now_ns() - user.placed_ns));
    line(text);
}

// A stream's reply by its takes, at its end: a stream is taken behind each verify, so a take's tokens are a verify's
// commit, and two verifies' where a sweep missed one. A reply's last verify, cut at its limit or its stop, is among
// them. With the lock held.
void Dsv41GalaxyDevice::takes_line(uint32_t slot) const {
    const Slot &user = slots_[slot];
    char text[640];
    int at =
        std::snprintf(text, sizeof(text), "dsv41-serve: galaxy: slot %u's reply of %zu tokens was told in takes of",
                      slot, user.committed);
    for (size_t band = 0; band < take_bands; ++band) {
        for (const uint32_t takes : user.takes[band]) {
            at += std::snprintf(text + at, sizeof(text) - size_t(at), " %u", takes);
        }
        at += std::snprintf(text + at, sizeof(text) - size_t(at), band + 1 < take_bands ? ";" : "");
    }
    std::snprintf(text + at, sizeof(text) - size_t(at),
                  " (of 1 token to %zu, the last of more; its takes to %u, %u and %u, and the rest)\n", take_bins - 1,
                  take_band_ends[0], take_band_ends[1], take_band_ends[2]);
    line(text);
}

// A reply whose first token out of its form was taken: it ends there, its slot's alone, the tokens before it told.
// Where its form holds no more than the reply's end the reply is whole (dsv41_grammar_whole); anywhere else it ends
// by the form's name. Its user runs on in the launch to its turn's end, read by nobody. With the lock held.
void Dsv41GalaxyDevice::form_left(uint32_t slot) {
    Slot &user = slots_[slot];
    const bool whole = dsv41_grammar_whole(user.grammar, user.automaton);
    user.finish = whole ? Dsv41Finish::whole : Dsv41Finish::form;
    user.launched = true;
    ++(whole ? counts_.whole : counts_.broken);
    char text[160];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: slot %u's reply left its form at its token %zu and ends there, %s, alone\n",
                  slot, user.committed, whole ? "whole" : "broken");
    line(text);
}

// Whether `slot`'s user stands where its placed prompt ends: a continuation's, or a state's own prompt's on a user at
// its state. With the lock held.
bool Dsv41GalaxyDevice::seated(uint32_t slot) const {
    return slots_[slot].continues || laid_[slot].since == 0;
}

// Whether `slot`'s user was placed inside the running launch and is owed its arm. A user placed into the lay whose
// state it did not lay is none of the launch's: the next lay's, as a state's own prompt on a user that has moved is,
// and a prompt with a tail, which no arm forces, whose state the launch seated behind its place.
// With the lock held.
bool Dsv41GalaxyDevice::arm_owed(uint32_t slot) const {
    const Slot &user = slots_[slot];
    return user.placed && !user.asked && !user.launched && laid_[slot].held && seated(slot) && user.tail == 0;
}

// The slot whose user is owed its arm in a begun step; -1: none. With the lock held.
int32_t Dsv41GalaxyDevice::arm_waits() const {
    for (uint32_t slot = 0; slot < bounds_.slots && phase_ == Phase::launching; ++slot) {
        if (arm_owed(slot)) {
            return int32_t(slot);
        }
    }
    return -1;
}

// The slots a seat inside the running launch takes, with `done` of its steps done, into seat_slots_: under a reach,
// with the steps a staging takes left (a seat's own are seat()'s to tell the seam) and no arm of the launch untaken,
// each slot whose state arrived behind the lay (the launch holds no user of it: none was laid for it, or its state left
// with its user's turn ended) and is one a lay lays. A slot whose seat did not stand in this launch waits for the next
// lay, and one whose state returned onto what the Galaxy keeps of it is the relay's alone (the seam's returns). Each
// is read from here until its seat ends (unread). None while a user is owed its arm, whatever the step's
// phase, or the last seats rest: a seat holds the launch thread for steps, and a seated user waits on its arm alone.
// With the lock held.
void Dsv41GalaxyDevice::seats_wait(uint32_t done) {
    seat_slots_.clear();
    if (bounds_.reach == 0 || untaken_ || done == 0 || done < seat_rest_ || done + stage_steps > lay_ends_) {
        return;
    }
    for (uint32_t slot = 0; slot < bounds_.slots; ++slot) {
        if (arm_owed(slot)) {
            return;
        }
    }
    for (uint32_t slot = 0; slot < bounds_.slots; ++slot) {
        const Laid &laid = laid_[slot];
        if (laid.held || laid.strayed || unseated_[slot] || seam_.state_ids(slot).empty() ||
            !seam_.refusal(slot).empty() || seam_.returns(slot)) {
            continue;
        }
        seating_[slot] = true;
        seat_slots_.push_back(slot);
    }
}

// The seats inside the running launch of the slots seats_wait named, with `done` of its steps done: the seam seats
// each state for its slot's user, waited for as an arm is. A slot whose user stands seated is held by the launch
// from here, its user at its state with its turn ended: its own prompt is armed as a continuation is. The launch
// thread takes no user while it seats: a stream's tokens wait as long. What was freed while a state was read goes
// back behind it.
void Dsv41GalaxyDevice::seat(Dsv41GalaxyLaunches &launches, uint32_t done, uint64_t started_ns) {
    const uint64_t now = now_ns();
    if (now < started_ns) {
        throw std::runtime_error("the launch shows " + std::to_string(done) +
                                 " steps done before the start its begin posted");
    }
    const uint64_t wait_ns = uint64_t(lay_ends_ - done) * ((now - started_ns) / done) * 2;
    const bool taken = launches.seat(seat_slots_.data(), seat_slots_.size(), done + seat_steps <= lay_ends_, wait_ns,
                                     seat_stands_.data());
    const uint32_t rest = launches.stepped() + seat_rest;
    const std::lock_guard<std::mutex> lock(mutex_);
    seat_rest_ = rest;
    size_t stand = 0;
    for (size_t i = 0; i < seat_slots_.size(); ++i) {
        const uint32_t slot = seat_slots_[i];
        seating_[slot] = false;
        unseated_[slot] = !seat_stands_[i];
        // A prompt that waited on a state seated here is asked its seat again: its own is armed.
        cuts_[slot] = cuts_[slot] && !seat_stands_[i];
        laid_[slot] = seat_stands_[i] ? Laid{0, 0, true, true, false} : laid_[slot];
        stand += seat_stands_[i] != 0;
    }
    untaken_ = untaken_ || !taken;
    char text[240];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: %zu of %zu states that arrived behind the lay seated inside its launch, begun "
                  "with %u of its %u steps done, in %.1f ms%s\n",
                  stand, seat_slots_.size(), done, lay_ends_, ms_of(now_ns() - now),
                  taken ? "" : "; no edge took a seat's record, and the launch arms no more");
    line(text);
    give_back();
    // A prompt that waits on a seated state is asked its seat again at a step's end.
    if (stand != 0) {
        step_ended();
    }
}

// A continuation's arm beside the launch, with `done` of its steps done: `slot`'s user's turn has ended and was
// taken, so the seam stages its ask from the position its reply ended at. The limit is held to the arm's room once
// more, the steps having moved since the place. The record is taken by an edge of this launch or never, so the
// wait is the steps left twice over, a step's time the launch's own so far: `started_ns` is the start its begin
// posted for its chips. Applied, the user's turn is awaited again; else the reply ends as its slot's fault, and behind
// an arm that was not taken the launch arms no more. The launch thread reads no other user's state while it arms:
// a reply that ends during an arm is told behind it, two steps or so behind one that is taken and the whole wait
// behind one that is not, and a stream's tokens wait as long. So no take runs between an arm's post and its answer,
// when an edge may store the user's request line inside a take's bracket.
void Dsv41GalaxyDevice::arm(Dsv41GalaxyLaunches &launches, uint32_t slot, uint32_t done, uint64_t started_ns) {
    if (awaited_[slot]) {
        throw std::runtime_error("slot " + std::to_string(slot) + "'s continuation would be armed before its user's " +
                                 "turn's end was taken");
    }
    const uint64_t now = now_ns();
    if (now < started_ns) {
        throw std::runtime_error("the launch shows " + std::to_string(done) +
                                 " steps done before the start its begin posted");
    }
    Dsv41GalaxyAsk ask{};
    char text[320];
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        Slot &user = slots_[slot];
        ask = user.ask;
        streams_[slot] = user.stream || user.formed;
        const uint32_t arms = arm_room(done);
        user.asked = ask.max_tokens <= arms || (bounds_.reach != 0 && arms != 0);
        // Under a reach its user stands: with no verify left to arm it for, the next begin asks it.
        if (!user.asked && bounds_.reach != 0) {
            return;
        }
        if (!user.asked) {
            fault(user);
            std::snprintf(text, sizeof(text),
                          "dsv41-serve: galaxy: slot %u's continuation of %u tokens at most was not armed with %u of "
                          "the launch's %u steps done: the verifies left hold %u\n",
                          slot, ask.max_tokens, done, bounds_.steps, arm_room(done));
            line(text);
            return;
        }
    }
    const uint64_t wait_ns = uint64_t(lay_ends_ - done) * ((now - started_ns) / done) * 2;
    const Dsv41GalaxyArm armed = launches.arm(slot, ask, wait_ns);
    const std::lock_guard<std::mutex> lock(mutex_);
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: slot %u's continuation of %u tokens at most, armed with %u of the launch's %u "
                  "steps done and waited %.1f ms at most: %s at step %u\n",
                  slot, ask.max_tokens, done, bounds_.steps, ms_of(wait_ns), armed_name(armed.status), armed.step);
    line(text);
    if (armed.status == Dsv41GalaxyArmed::applied) {
        awaited_[slot] = true;
        armed_[slot] = true;
        laid_[slot].before = laid_[slot].since;
        laid_[slot].ended = false;
        return;
    }
    untaken_ = untaken_ || armed.status == Dsv41GalaxyArmed::untaken;
    if (armed.status == Dsv41GalaxyArmed::untaken) {
        strays(slot);
    }
    fault(slots_[slot]);
}

// Whether a prompt waits on `slot` that the running launch does not serve: where a seat answered it not now (cuts_),
// and where it was placed into the lay and its launch neither asks it nor owes it an arm. With the lock held.
bool Dsv41GalaxyDevice::prompt_waits(uint32_t slot) const {
    const Slot &user = slots_[slot];
    const bool placed = user.placed && !user.asked && !user.launched && !arm_owed(slot);
    return user.placed ? placed : cuts_[slot] != 0;
}

// Whether `slot`'s state is the next relay's alone, with no seat inside the launch to try: one a lay lays that
// returned onto what the Galaxy keeps of its session (the seam's returns). With the lock held.
bool Dsv41GalaxyDevice::relays(uint32_t slot) const {
    return seam_.returns(slot) && seam_.refusal(slot).empty();
}

// Whether a prompt waits on `slot` (prompt_waits) that the next begin serves and the running launch does not. The
// next begin serves it where the slot's user is laid and at rest, and where the slot's state is the next relay's
// to lay with no staging of it beside the launch still to come: its seat inside the launch did not stand, or none
// is tried for it (relays). Under the
// rules' cut_arrivals such a state is owed the cut with no prompt behind it yet. Under the rules' cut_stops the
// slot's turn waits on the next begin too once its launch has stopped it (stopped_). With the lock held.
bool Dsv41GalaxyDevice::cut_owed(uint32_t slot) const {
    const Laid &laid = laid_[slot];
    const bool rests = laid.held && laid.ended;
    const bool staged = !laid.held && !seam_.state_ids(slot).empty() && (unseated_[slot] || relays(slot));
    const bool arrived = rules_.cut_arrivals && staged;
    return arrived || stopped_[slot] || (prompt_waits(slot) && (rests || staged));
}

// The slot the running lay is cut for with `done` of its steps done (cut_owed); -1: no cut. Under the
// rules' cut_steps, once a lay, behind no arm or seat an edge did not take, and where the cut's step (cut_step) is
// one of the rules' at least and leaves a verify of the lay behind it: a later cut saves a prompt less than that.
int32_t Dsv41GalaxyDevice::cut_waits(uint32_t done) const {
    const std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t at = cut_step(done);
    if (rules_.cut_steps == 0 || cut_ || untaken_ || at < rules_.cut_steps || at + 2 > bounds_.steps) {
        return -1;
    }
    for (uint32_t slot = 0; slot < bounds_.slots; ++slot) {
        if (cut_owed(slot)) {
            return int32_t(slot);
        }
    }
    return -1;
}

// The running lay's cut for the prompt, the state or the stopped turn that waits on `slot`, with `done` of its steps
// done, at the seam's word. A cut that stands is the lay's end from here (lay_ends_): the steps left hold no arm
// (arm_room), a seat is a staging alone, and the poll ends at the cut's step. One the seam refuses leaves the lay as it
// was. An optional fallback can only follow a refusal.
void Dsv41GalaxyDevice::cut(Dsv41GalaxyLaunches &launches, uint32_t slot, uint32_t done) {
    static const bool retry = std::getenv("TT_LAB_CUT_RETRY") != nullptr;
    const uint64_t began = now_ns();
    const auto [at, stands] = try_cut(cut_step(done), bounds_.steps, retry,
                                      [&](uint32_t step) { return launches.cut(step); });
    const std::lock_guard<std::mutex> lock(mutex_);
    cut_ = true;
    cut_ns_ = now_ns();
    lay_ends_ = stands ? at : lay_ends_;
    ++(stands ? counts_.cuts : counts_.uncut);
    char text[320];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: a %s waits on slot %u for the next begin: the lay of %u steps cut at step "
                  "%u with %u done, the seam's word in %.1f ms: %s\n",
                  stopped_[slot]       ? "turn"
                  : prompt_waits(slot) ? "prompt"
                                       : "state",
                  slot, bounds_.steps, at, done, ms_of(cut_ns_ - began),
                  stands ? "it ends there" : "refused, a tile at the step or past it, and the lay runs out");
    line(text);
}

// The takes beside the launch behind a verify, with `done` of its steps shown done by every chip, an odd count: each
// owner's tile runs the draft step behind that verify or is past it. The awaited users' states are read, then each
// of them whose turn has ended is taken, and each one placed to stream while its turn runs. A take that stood is
// told (took_ids); one that did not tells nothing. The steps done are told with a take: a place behind it is held
// to the room they leave. False when a take did not stand: the next poll sweeps again.
bool Dsv41GalaxyDevice::sweep(Dsv41GalaxyLaunches &launches, uint32_t done) {
    const size_t room = take_room_;
    bool stood = true;
    launches.finished(finishes_.data());
    for (uint32_t slot = 0; slot < bounds_.slots; ++slot) {
        const bool ended = finishes_[slot] != Dsv41Finish::none;
        {
            // A user whose slot was freed inside its turn has nobody to tell: it is awaited no more. Where its state
            // left with the free the slot's record is its next state's user's, which has not strayed.
            const std::lock_guard<std::mutex> lock(mutex_);
            if (awaited_[slot] && !slots_[slot].asked && laid_[slot].held) {
                strays(slot);
            }
            awaited_[slot] = awaited_[slot] && slots_[slot].asked;
            stopped_[slot] = rules_.cut_stops && awaited_[slot] && launches.stopped(slot);
        }
        if (!awaited_[slot] || !(ended || streams_[slot])) {
            continue;
        }
        const Dsv41GalaxyTook took = launches.take(slot, took_tokens_.data() + slot * room, room);
        const std::lock_guard<std::mutex> lock(mutex_);
        done_ = done;
        if (!took.stood) {
            ++unbracketed_;
            stood = false;
            continue;
        }
        awaited_[slot] = !ended && laid_[slot].held;
        // A state that left inside the take, its slot freed inside its turn: the take is nobody's.
        if (laid_[slot].held) {
            took_ids(slot, took, false);
        }
    }
    return stood;
}

// One launch of a lay, of the launch thread's asks: begun, polled beside it until every chip shows its steps or the
// device fails, its end taken. A poll reads the steps done and asks the lay's cut where a prompt waits on the next
// begin (cut_waits): a cut that stands is the step the polls end at; once a verify, at the first poll that shows the
// draft step behind it, the awaited users are swept, their turns' ends and their streams' tokens told as steps' ends;
// and a continuation placed since is armed. At the launch's end the users still awaited are taken and the step's end is
// told; a continuation never armed waits for the next begin where its user stands (a reach) and ends as its slot's
// fault where it does not. The timer thread fails the device at the launch's deadline, which a read that never
// returns cannot.
void Dsv41GalaxyDevice::serve(Dsv41GalaxyLaunches &launches) {
    const uint64_t begun = now_ns();
    const size_t room = take_room_;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) {
            throw std::runtime_error("the device failed before its launch began");
        }
        deadline_ns_ = begun + rules_.launch_ns;
        watch_wake_.notify_all();
    }
    take_asks(launches);
    const uint64_t asked = now_ns();
    // A step's time is measured from the start the begin posted for the launch's chips, which the bench's seam
    // posts a lead ahead (20 ms and 3 ms a chip): neither the begin's host work nor the lead is a step's.
    const uint64_t started = launches.begin(asks_.data());
    const uint64_t returned = now_ns();
    parts_.asks_ns = asked - begun;
    parts_.begin_ns = returned - asked;
    parts_.go_ns = std::max(started, returned);
    parts_.lead_ns = parts_.go_ns - returned;
    parts_.shown = 0;
    shown_ns_[0] = parts_.go_ns;
    const bool filters = launches.filters();
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        running_ = true;
        filters_ = filters;
        untaken_ = false;
        done_ = 0;
        lay_ends_ = bounds_.steps;
        cut_ = false;
        std::fill(unseated_.begin(), unseated_.end(), uint8_t(0));
        std::fill(armed_.begin(), armed_.end(), uint8_t(0));
        std::fill(stopped_.begin(), stopped_.end(), uint8_t(0));
        seat_rest_ = 0;
        for (size_t slot = 0; slot < asks_.size(); ++slot) {
            awaited_[slot] = asks_[slot].served;
            // A user stands where its launches left it: a turn it is asked begins behind the ids it holds.
            const size_t since = laid_[slot].since;
            laid_[slot] = {since, since, !asks_[slot].served, launches.laid(slot), false};
        }
        // What was freed while the lay read the states.
        give_back();
    }
    uint32_t swept = 0;
    for (uint32_t done = polled(launches); done < lay_ends_; done = polled(launches)) {
        // Ahead of the poll's other work: the cut's step is counted from the steps just read.
        const int32_t cuts = cut_waits(done);
        if (cuts >= 0) {
            cut(launches, uint32_t(cuts), done);
        }
        const uint32_t verifies = (done + 1) / 2;
        if (done % 2 == 1 && verifies > swept) {
            const uint64_t sweeping = now_ns();
            swept = sweep(launches, done) ? verifies : swept;
            const uint64_t read_ns = now_ns() - sweeping;
            parts_.sweeps_ns += read_ns;
            parts_.sweep_most_ns = std::max(parts_.sweep_most_ns, read_ns);
        }
        int32_t waits = -1;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            done_ = done;
            waits = arm_waits();
            seat_slots_.clear();
            if (waits < 0) {
                seats_wait(done);
            }
        }
        // A step's time is not measured before a step is done: the arm waits a poll, and a seat too (seats_wait).
        if (waits >= 0 && done != 0) {
            arm(launches, uint32_t(waits), done, started);
        }
        if (!seat_slots_.empty()) {
            seat(launches, done, started);
        }
        std::unique_lock<std::mutex> lock(mutex_);
        if (launch_wake_.wait_for(lock, std::chrono::nanoseconds(poll_ns), [&] { return failed_; })) {
            throw std::runtime_error("the launch was failed with " + std::to_string(done) + " of its " +
                                     std::to_string(lay_ends_) + " steps done");
        }
    }
    std::fill(took_.begin(), took_.end(), Dsv41GalaxyTook{0, Dsv41Finish::none, false});
    const uint64_t ending = now_ns();
    launches.end(took_.data(), took_tokens_.data(), room);
    parts_.end_ns = now_ns() - ending;
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) {
        throw std::runtime_error("the launch ended after the device had failed");
    }
    done_ = lay_ends_;
    for (uint32_t slot = 0; slot < bounds_.slots; ++slot) {
        if (awaited_[slot] && !took_[slot].stood) {
            throw std::runtime_error("the launch's end did not take slot " + std::to_string(slot) + "'s user");
        }
        if (awaited_[slot] && laid_[slot].held) {
            took_ids(slot, took_[slot], true);
        }
        Slot &user = slots_[slot];
        if (bounds_.reach == 0 && user.placed && !user.asked && !user.launched && laid_[slot].held) {
            fault(user);
            line("dsv41-serve: galaxy: a continuation's launch ended before its arm\n");
        }
    }
    running_ = false;
    // With no reach the next relay lays every user at its state again: nothing a launch left stands.
    if (bounds_.reach == 0) {
        std::fill(laid_.begin(), laid_.end(), Laid{0, 0, false, false, false});
    }
    end_told();
    deadline_ns_ = 0;
    counts_.launch_ns = now_ns() - begun;
    counts_.launch_at_ns = begun;
}

// A lay's end, its launch's replies told already: its counts and its line. With the lock held, behind the lay.
void Dsv41GalaxyDevice::lay_ended(uint64_t laid_ns) {
    ++counts_.lays;
    ++counts_.launches;
    counts_.carries += carrying_;
    counts_.lay_ns = now_ns() - laid_ns;
    counts_.lay_at_ns = laid_ns;
    counts_.told += told_;
    counts_.unbracketed += unbracketed_;
    counts_.unmoved += unmoved_;
    char cut[96] = "";
    if (lay_ends_ != bounds_.steps) {
        std::snprintf(cut, sizeof(cut), ", cut at step %u, its end taken %.1f ms behind the cut", lay_ends_,
                      ms_of(counts_.launch_at_ns + counts_.launch_ns - cut_ns_));
    }
    char text[736];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: %zu served of %u users laid from a state in a launch of %u users and %u "
                  "steps%s%s: the lay %.1f ms, its launch %.1f ms of it, %zu tokens, %zu users that did not finish and "
                  "end as faults, %zu whose turns run on and are carried; its turns' ends taken with %u to %u steps "
                  "done; its takes beside the launch: %llu told, %llu whose bracket did not stand, %llu with nothing "
                  "new\n",
                  served_, bounds_.slots, bounds_.users, bounds_.steps, carrying_ ? " behind a carry-relay" : "", cut,
                  ms_of(counts_.lay_ns), ms_of(counts_.launch_ns), served_tokens_, unfinished_, carried_, ends_least_,
                  ends_most_, (unsigned long long)told_, (unsigned long long)unbracketed_,
                  (unsigned long long)unmoved_);
    line(text);
    if (rules_.lay_parts) {
        parts_line();
    }
    turns_ = turns_told_ns_ = turn_told_most_ns_ = turns_begun_ns_ = 0;
}

// The steps the launch shows done (Dsv41GalaxyLaunches::stepped), a poll of the lay's line: each count it is the
// first to show is stamped behind its read.
uint32_t Dsv41GalaxyDevice::polled(Dsv41GalaxyLaunches &launches) {
    const uint64_t before = now_ns();
    const uint32_t done = launches.stepped();
    const uint64_t now = now_ns();
    ++parts_.polls;
    parts_.polls_ns += now - before;
    while (parts_.shown < std::min(done, bounds_.steps)) {
        shown_ns_[++parts_.shown] = now;
    }
    return done;
}

// The lay's time by part, behind its line: what came before its launch's steps, the steps as the polls first showed
// them done (a verify and a draft step in turn from the launch's go, the first verify apart: it begins at a launch's
// start or a hold's release), the launch thread's reads beside them, and the server's turns since the lay before's
// end: how long behind a step's end the server asked for it, and how long behind that it began the next step. With
// the lock held, behind the lay.
void Dsv41GalaxyDevice::parts_line() const {
    const uint32_t verifies = lay_ends_ / 2;
    uint64_t later_ns = 0, later_most_ns = 0, drafts_ns = 0, draft_most_ns = 0;
    for (uint32_t verify = 0; verify < verifies; ++verify) {
        const uint64_t verified = shown_ns_[2 * verify + 1] - shown_ns_[2 * verify];
        const uint64_t drafted = shown_ns_[2 * verify + 2] - shown_ns_[2 * verify + 1];
        later_ns += verify != 0 ? verified : 0;
        later_most_ns = std::max(later_most_ns, verify != 0 ? verified : 0);
        drafts_ns += drafted;
        draft_most_ns = std::max(draft_most_ns, drafted);
    }
    const double later = verifies > 1 ? ms_of(later_ns) / double(verifies - 1) : 0.0;
    const double turns = turns_ != 0 ? double(turns_) : 1.0;
    char text[960];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: the lay by part, ms: its begun step taken %.2f behind the lay before's end, "
                  "the relay %.2f, the asks %.2f, the begin %.2f, its steps' go %.2f behind the begin's return; %u "
                  "steps from the go in %.2f: the first verify %.2f, a verify behind it %.2f (%.2f the most), a draft "
                  "step %.2f (%.2f the most), as %llu polls first showed them, a poll's read %.3f; the sweeps %.2f "
                  "(%.2f the most), the end's take %.2f; the server's %llu turns since the lay before's end: a "
                  "step's end asked %.2f behind its setting (%.2f the most), the next step begun %.2f behind that\n",
                  ms_of(parts_.awaited_ns), ms_of(parts_.relay_ns), ms_of(parts_.asks_ns), ms_of(parts_.begin_ns),
                  ms_of(parts_.lead_ns), lay_ends_, ms_of(shown_ns_[lay_ends_] - shown_ns_[0]),
                  ms_of(shown_ns_[1] - shown_ns_[0]), later, ms_of(later_most_ns), ms_of(drafts_ns) / double(verifies),
                  ms_of(draft_most_ns), (unsigned long long)parts_.polls, ms_of(parts_.polls_ns) / double(parts_.polls),
                  ms_of(parts_.sweeps_ns), ms_of(parts_.sweep_most_ns), ms_of(parts_.end_ns),
                  (unsigned long long)turns_, ms_of(turns_told_ns_) / turns, ms_of(turn_told_most_ns_),
                  ms_of(turns_begun_ns_) / turns);
    line(text);
}

void Dsv41GalaxyDevice::run() {
    try {
        seam_.open();
        if (seam_.states() != bounds_.slots) {
            throw std::runtime_error("the Galaxy holds " + std::to_string(seam_.states()) + " states for a launch of " +
                                     std::to_string(bounds_.slots) + " users laid from a state");
        }
    } catch (const std::exception &error) {
        const std::lock_guard<std::mutex> lock(mutex_);
        fail(error.what());
        return;
    }
    bool warmed = false;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        opened_ = !rules_.warm;
        ready_ = opened_ && !failed_;
        launch_wake_.wait(lock, [&] { return !rules_.warm || begun_ || quit_ || failed_; });
        warmed = rules_.warm && !quit_ && !failed_;
        if (warmed) {
            lay_begun();
        }
    }
    // A warm device lays once its server listens; any other waits for its first begun step.
    if (rules_.warm ? !warmed : !posted()) {
        return;
    }
    if (!first_held()) {
        return;
    }
    const uint64_t laid = now_ns();
    try {
        seam_.lay([&](Dsv41GalaxyLaunches &launches) {
            try {
                launch_on(launches, laid);
            } catch (const std::exception &error) {
                {
                    const std::lock_guard<std::mutex> lock(mutex_);
                    fail(error.what());
                }
                // What a reset is told with, read while the launch's handles live. The exit does not wait on it.
                const std::string report = launches.report();
                line(report.empty() ? "dsv41-serve: galaxy: the launch left no report" : report.c_str());
                line("\n");
                throw;
            }
        });
    } catch (const std::exception &error) {
        const std::lock_guard<std::mutex> lock(mutex_);
        fail(error.what());
    }
}

// Waits while the seam's first entry's state has yet to arrive (Dsv41GalaxySeam::first_awaited): a lay's checks read
// it. It has no bound of its own: the device is not ready until the lay is done. False where the device quits or
// fails first. A line where it waits and one when the state is there.
bool Dsv41GalaxyDevice::first_held() {
    if (!seam_.first_awaited()) {
        return true;
    }
    line("dsv41-serve: galaxy: the lay waits for the table's first entry's state to arrive\n");
    while (seam_.first_awaited()) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (launch_wake_.wait_for(lock, std::chrono::nanoseconds(poll_ns), [&] { return quit_ || failed_; })) {
            return false;
        }
    }
    line("dsv41-serve: galaxy: the table's first entry's state has arrived: the lay begins\n");
    return true;
}

// Whether a slot holds a user whose turn ran on at its launch's end: the next lay carries it. With the lock held.
bool Dsv41GalaxyDevice::carries() const {
    return std::any_of(slots_.begin(), slots_.end(), [](const Slot &user) { return user.placed && user.carried; });
}

// Whether the next relay lays `slot`'s user at its state again: every slot's with no reach, and under one a user
// that strayed and the user of a state's own prompt that waits where it has moved since it was laid from its state.
// With the lock held.
bool Dsv41GalaxyDevice::rolls(uint32_t slot) const {
    const Slot &user = slots_[slot];
    const bool own = user.placed && !user.launched && !user.carried && !user.continues;
    return bounds_.reach == 0 || laid_[slot].strayed || (own && laid_[slot].since != 0);
}

// `slot`'s user may move from here with nobody to read it. Under a reach it would stand past its launch where the
// device does not know: it has strayed. With no reach the next relay lays every user again. With the lock held.
void Dsv41GalaxyDevice::strays(uint32_t slot) {
    laid_[slot].strayed = bounds_.reach != 0;
}

// When a lay's gather ends: gather_ns past the earliest placement that waits on a launch, and at once where none
// waits. With the lock held. Behind a step posted for a lay a user waits, and none of those that wait leaves before
// the lay: the time stands for the hold.
uint64_t Dsv41GalaxyDevice::gather_due() const {
    uint64_t first = UINT64_MAX;
    for (const Slot &user : slots_) {
        first = user.placed && !user.launched ? std::min(first, user.placed_ns) : first;
    }
    return first == UINT64_MAX ? 0 : first + rules_.gather_ns;
}

// Waits for a begun step with a reply to launch, holds the rules' gather and takes the step: a lay is in flight from
// here, its line's counts cleared. The users that wait by now are the lay's to lay, those of them whose users a
// relay lays at their states again named (rolls) and at their states from here; more are placed into it until its
// launch's asks are taken (take_asks). No launch's time runs across the wait. False where the device quits or has
// failed.
bool Dsv41GalaxyDevice::posted() {
    std::unique_lock<std::mutex> lock(mutex_);
    launch_wake_.wait(lock, [&] { return quit_ || failed_ || phase_ == Phase::posted; });
    if (quit_ || failed_) {
        return false;
    }
    const uint64_t held = now_ns();
    const std::chrono::steady_clock::time_point due{std::chrono::nanoseconds(gather_due())};
    launch_wake_.wait_until(lock, due, [&] {
        return quit_ || failed_ ||
               std::all_of(slots_.begin(), slots_.end(), [](const Slot &user) { return user.placed; });
    });
    if (quit_ || failed_) {
        return false;
    }
    gather_held_ns_ = now_ns() - held;
    phase_ = Phase::launching;
    lay_begun();
    return true;
}

// A lay is in flight from here, its line's counts cleared: the users that wait by now are its to lay, those of them
// whose users a relay lays at their states again named (rolls) and at their states from here. With the lock held.
void Dsv41GalaxyDevice::lay_begun() {
    laying_ = true;
    carrying_ = carries();
    served_ = served_tokens_ = unfinished_ = carried_ = 0;
    told_ = unbracketed_ = unmoved_ = 0;
    ends_least_ = UINT32_MAX;
    ends_most_ = 0;
    for (uint32_t slot = 0; slot < slots_.size(); ++slot) {
        gathered_[slot] = slots_[slot].placed && !slots_[slot].launched;
        fresh_[slot] = rolls(slot);
        laid_[slot] = fresh_[slot] ? Laid{0, 0, true, laid_[slot].held, false} : laid_[slot];
    }
}

// The launch's asks, behind its lay: the users that wait whose state the lay laid and who stand where their prompt
// ends are this one's, those placed while it laid among them: a carried turn's user, asked the tokens its request
// has left, a continuation's, and a state's own prompt's on a user at its state (seated). An ask forces what its
// user's prompt's tail has left, the launch's bound of it at most (forced_tokens), from the slot's ids since its
// state, and its limit counts the tail's rest whole. Every other slot's user
// is asked nothing. A user placed while it laid stays placed for the next lay where its state arrived behind the
// lay's read, or where its own prompt's user has moved, which this lay did not lay again. No user is taken into the
// step from here. The line: the gather's hold, the users that waited at its end, those placed behind it, the asks
// and those that wait for the next lay.
void Dsv41GalaxyDevice::take_asks(const Dsv41GalaxyLaunches &launches) {
    const std::lock_guard<std::mutex> lock(mutex_);
    size_t gathered = 0, asked = 0, unlaid = 0;
    for (size_t slot = 0; slot < slots_.size(); ++slot) {
        Slot &user = slots_[slot];
        const bool waits = user.placed && !user.launched;
        const bool laid = launches.laid(slot) && (user.carried || seated(uint32_t(slot)));
        if (waits && gathered_[slot] && !laid) {
            throw std::runtime_error("slot " + std::to_string(slot) + " was placed and the lay laid no state for it");
        }
        asks_[slot] = waits && laid ? user.ask : Dsv41GalaxyAsk{};
        asks_[slot].max_tokens -= waits && laid && user.carried ? uint32_t(user.committed) : 0u;
        const size_t unforced = waits && laid ? user.tail - user.forced : 0;
        asks_[slot].max_tokens += uint32_t(unforced);
        asks_[slot].forced = uint32_t(std::min<size_t>(unforced, bounds_.forced_tokens));
        asks_[slot].tail = unforced != 0 ? since_.data() + slot * since_room_ + laid_[slot].since : nullptr;
        user.forcings += unforced != 0;
        streams_[slot] = asks_[slot].served && (user.stream || user.formed);
        user.asked = user.asked || asks_[slot].served;
        gathered += waits && gathered_[slot];
        asked += waits && laid;
        unlaid += waits && !laid;
    }
    taking_ = false;
    // The waits told of the lay before are over: a prompt offered from here waits on this lay (place).
    std::fill(cuts_.begin(), cuts_.end(), uint8_t(0));
    char text[320];
    std::snprintf(text, sizeof(text),
                  "dsv41-serve: galaxy: a lay's gather held %.1f ms of %.1f at most and ended with %zu users placed; "
                  "%zu more were placed while it laid; its launch asks %zu, and %zu whose state it did not lay wait "
                  "for the next lay\n",
                  ms_of(gather_held_ns_), ms_of(rules_.gather_ns), gathered, asked + unlaid - gathered, asked, unlaid);
    line(text);
}

// The launches of the seam's lay, the Galaxy open from the first to the device's end: the first launch behind the
// lay, begun `laid_ns`, and each later one behind a relay of the slots to lay fresh, once a step is begun for it. A
// freed slot's state is given back at every launch's end. Returns when the device quits; a device that fails
// between two launches throws, as one that fails in a launch does.
void Dsv41GalaxyDevice::launch_on(Dsv41GalaxyLaunches &launches, uint64_t laid_ns) {
    serve(launches);
    for (;;) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            lay_ended(laid_ns);
            laying_ = false;
            give_back();
            // A warm device seats prompts and is ready from its first launch's end on.
            opened_ = true;
            ready_ = !failed_;
        }
        const uint64_t ended = now_ns();
        if (!posted()) {
            break;
        }
        laid_ns = now_ns();
        parts_ = {};
        parts_.awaited_ns = laid_ns - ended;
        launches.relay(fresh_.data());
        parts_.relay_ns = now_ns() - laid_ns;
        serve(launches);
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) {
        throw std::runtime_error("the device failed between two launches, the Galaxy open");
    }
}

// The timer: fails the device when a launch outlasts its deadline, and leaves the process stop_ns after a failure.
void Dsv41GalaxyDevice::watch() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        if (quit_) {
            return;
        }
        if (deadline_ns_ == 0) {
            watch_wake_.wait(lock);
            continue;
        }
        const uint64_t now = now_ns();
        if (now < deadline_ns_) {
            watch_wake_.wait_for(lock, std::chrono::nanoseconds(deadline_ns_ - now));
            continue;
        }
        if (failed_) {
            break;
        }
        fail("the launch did not end in its time (launch_ms)");
    }
    left_ = true;
    lock.unlock();
    line("dsv41-serve: device_reset: the process leaves for its supervisor to reset the Galaxy and start it again\n");
    rules_.leave(dsv41_galaxy_exit_status);
}

std::vector<Dsv41GalaxyReply> dsv41_galaxy_once(Dsv41GalaxyDevice &device, const Dsv41GalaxySeam &seam,
                                                const Dsv41Sampling &sampling, const Dsv41Sampling *then, bool stream,
                                                uint64_t every_ns) {
    // A failed device is not ready, refuses every call and tells no step's end: what ends a wait on it is its leave.
    const auto wait = [&](const std::function<bool()> &done) {
        while (!done()) {
            if (device.left()) {
                throw std::runtime_error("the Galaxy device failed and told the process to leave: its log says why");
            }
            std::this_thread::sleep_for(std::chrono::nanoseconds(every_ns));
        }
    };
    const auto taken = [&](Dsv41DeviceError error, const char *call) {
        if (error == Dsv41DeviceError::failed) {
            wait([] { return false; });
        }
        if (error != Dsv41DeviceError::none) {
            throw std::invalid_argument(std::string("the Galaxy device refused the reply's ") + call + ": " +
                                        dsv41_device_error_name(error));
        }
    };
    wait([&] { return device.ready(); });
    const uint32_t slots = device.shape().slots, turns = then ? 2 : 1;
    const uint64_t lays = device.counts().lays;
    std::vector<Dsv41GalaxyReply> replies(size_t(slots) * turns, Dsv41GalaxyReply{{}, Dsv41Finish::none});
    std::vector<std::vector<int32_t>> prompts;
    std::vector<uint32_t> turn(slots, 0);
    for (uint32_t slot = 0; slot < slots; ++slot) {
        prompts.push_back(seam.state_ids(slot));
        taken(device.place(slot, prompts[slot].data(), prompts[slot].size(), 0, sampling, stream), "place");
    }
    // A slot's read behind a step's end, joined to its reply's reads before: a stream's holds what its user
    // committed since, any other reply is whole in one. At its turn's end its slot is freed and its continuation
    // placed behind it. False while its user runs on.
    std::vector<int32_t> some(device.shape().reply_tokens);
    const auto ended = [&](uint32_t slot) {
        Dsv41GalaxyReply &reply = replies[size_t(turn[slot]) * slots + slot];
        const Dsv41Read read = device.read(slot, some.data(), some.size());
        taken(read.error, "read");
        reply.tokens.insert(reply.tokens.end(), some.begin(), some.begin() + ptrdiff_t(read.count));
        if (read.finish == Dsv41Finish::none && (stream || read.count == 0)) {
            return false;
        }
        if (read.finish != Dsv41Finish::stop && read.finish != Dsv41Finish::limit) {
            throw std::runtime_error("the launch's reply of " + std::to_string(reply.tokens.size()) +
                                     " tokens in slot " + std::to_string(slot) +
                                     " was read without a stop's or a limit's finish");
        }
        reply.finish = read.finish;
        taken(device.free(slot), "free");
        if (++turn[slot] == turns) {
            return true;
        }
        prompts[slot].insert(prompts[slot].end(), reply.tokens.begin(), reply.tokens.end());
        taken(device.place(slot, prompts[slot].data(), prompts[slot].size(), 0, *then, stream), "continuation's place");
        return true;
    };
    for (size_t open = replies.size(); open != 0;) {
        taken(device.begin_step(), "step");
        wait([&] {
            uint64_t due_ns = 0;
            return device.stepped(due_ns) == Dsv41Stepped::ended;
        });
        for (uint32_t slot = 0; slot < slots; ++slot) {
            open -= turn[slot] != turns && ended(slot);
        }
    }
    // The device's counts are the lay's once it has returned, behind its launch's end.
    wait([&] { return device.counts().lays != lays; });
    return replies;
}

std::string dsv41_galaxy_reply_ids(const Dsv41GalaxyReply &reply) {
    std::string ids;
    for (const int32_t id : reply.tokens) {
        ids += std::to_string(id) + "\n";
    }
    return ids;
}

std::string dsv41_galaxy_reply_told(const Dsv41GalaxyReply &reply) {
    if (reply.finish != Dsv41Finish::stop && reply.finish != Dsv41Finish::limit) {
        throw std::invalid_argument("a reply that ended neither at a stop token nor at its limit");
    }
    Sha256 sha;
    for (const int32_t id : reply.tokens) {
        const uint32_t word = uint32_t(id);
        const uint8_t bytes[4] = {uint8_t(word), uint8_t(word >> 8), uint8_t(word >> 16), uint8_t(word >> 24)};
        sha.add(bytes, sizeof(bytes));
    }
    return std::to_string(reply.tokens.size()) + " tokens, finish " +
           (reply.finish == Dsv41Finish::stop ? "stop" : "limit") + ", sha256 " + Sha256::hex(sha.finish()) +
           " of its ids as 32-bit little-endian words";
}

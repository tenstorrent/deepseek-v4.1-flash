// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The Galaxy behind the DeepSeek V4.1 server's device (dsv41_galaxy.h): the seam's
// calls on the step bench. A lay is the bench's own line whole, run_dsv41_step_bench of the free looped launch on a
// load's slots with --state's user the device's one slot, entered through the bench's hook (dsv41_step_serve): the
// Galaxy opened, the load's marks read, every user's caches written, the draft setup's lone launch, the check launch
// and its compare, and then, in the looped launch's place, the device's launches: the first, and behind the bench's
// relay each later one, the hook left when the device ends. The served user's line and request line
// go into the bench's chain, which the launch's load lays; its tokens are read from its ring on its home chip's owner
// once the launch has ended. A host stand-in for a prefilled state in. Included by
// tt_backend.cpp after the bench's sources, whose statics it calls.
// A prompt's tail (dsv41_galaxy.h): a begin's ask's forced tokens are laid by the accept's forced rows (dsv41.h): the
// user's request line's forced word, the tokens in its ring at their positions, the rest of the ring standing, and
// its line's tokens past its anchor. The accept ends no turn at a forced token, so a user its launch must stop
// inside its tail is laid a line of its own (dsv41_galaxy_stop_request).

#include "serve/dsv41_galaxy.h"

namespace {

// Why no request line forces `ask`'s tokens, in the words behind "an ask"; empty where one does, and of an ask that
// forces none. A served ask's, each a token of the vocabulary or one of its user's staged ids from `staged` on (its
// tail's image words', dsv41_dram_tail_id; 0: none), its limit past them. Counts alone, no id.
std::string dsv41_galaxy_forced_refusal(const Dsv41GalaxyAsk &ask, uint32_t staged = 0) {
    const std::string forces = "forces " + std::to_string(ask.forced) + " tokens";
    if (ask.forced == 0) {
        return ask.tail ? "holds a tail and forces no token of it" : "";
    }
    if (!ask.served) {
        return forces + " on a user it asks no reply";
    }
    if (!ask.tail) {
        return forces + " and holds no tail of them";
    }
    if (ask.forced >= ask.max_tokens) {
        return forces + " under a limit of " + std::to_string(ask.max_tokens) +
               " tokens: the limit counts them and is past them";
    }
    const int32_t *end = ask.tail + ask.forced;
    const int32_t *bad = std::find_if(ask.tail, end, [&](int32_t id) {
        const bool own = staged != 0u && uint32_t(id) - staged < dsv41_dram_tail_rows;
        return (id < 0 || id >= int32_t(TT_DSV41_VOCAB)) && !own;
    });
    if (bad != end) {
        return forces + ", and the one at " + std::to_string(bad - ask.tail) + " of them is no token of the " +
               "vocabulary's " + std::to_string(TT_DSV41_VOCAB) + " and no staged id of its user's";
    }
    return "";
}

// The most tokens of a prompt's tail a launch of `steps` steps forces on a user of `rows` rows
// (Dsv41GalaxyBounds::forced_tokens): its verifies of its rows, and what its ring's room lets a user reach in a
// launch whose host reads no ring (dsv41_forced_most).
constexpr uint32_t dsv41_galaxy_forced_most(uint32_t steps, uint32_t rows) {
    return std::min(steps / 2u * rows, dsv41_forced_most(rows));
}

// Why a launch of `steps` steps lays no forced token of `ask` for a user of `rows` rows, in the words behind "an
// ask"; empty where it lays them: an ask a request line forces (dsv41_galaxy_forced_refusal, its user's staged ids
// from `staged`), the most a launch forces at most.
std::string dsv41_galaxy_launch_forced_refusal(const Dsv41GalaxyAsk &ask, uint32_t steps, uint32_t rows,
                                               uint32_t staged = 0) {
    const std::string unforced = dsv41_galaxy_forced_refusal(ask, staged);
    const uint32_t most = dsv41_galaxy_forced_most(steps, rows);
    if (!unforced.empty() || ask.forced <= most) {
        return unforced;
    }
    return "forces " + std::to_string(ask.forced) + " tokens, over the " + std::to_string(most) +
           " a launch forces of a user: its " + std::to_string(steps / 2u) + " verifies of " + std::to_string(rows) +
           " rows, and the " + std::to_string(dsv41_forced_most(rows)) +
           " its ring's room lets a user reach with no host read";
}

// What a launch lays of the `forced` tokens an ask forces on a user at `position` whose launch's edge is `edge`
// (dsv41_unscanned_edge), `most` the most a launch forces: `count`, those its user commits as given in the launch,
// and whether the launch `stops` its user at the last of them. It stops a user whose ask forces the most (its tail
// may go on behind them) and one whose forced tokens reach its edge, behind which the launch commits nothing of it:
// such a user samples no token in the launch and its turn runs on.
struct Dsv41Forcing {
    uint32_t count = 0;
    bool stops = false;
};
constexpr Dsv41Forcing dsv41_galaxy_forcing(uint32_t position, uint32_t edge, uint32_t forced, uint32_t most) {
    const uint32_t count = std::min(forced, edge - position);
    return {count, forced != 0u && (count == edge - position || forced == most)};
}
static_assert(!dsv41_galaxy_forcing(100u, UINT32_MAX, 0u, 64u).stops &&
                  dsv41_galaxy_forcing(100u, UINT32_MAX, 63u, 64u).count == 63u &&
                  !dsv41_galaxy_forcing(100u, UINT32_MAX, 63u, 64u).stops &&
                  dsv41_galaxy_forcing(100u, UINT32_MAX, 64u, 64u).stops &&
                  dsv41_galaxy_forcing(1000u, 1025u, 24u, 64u).count == 24u &&
                  !dsv41_galaxy_forcing(1000u, 1025u, 24u, 64u).stops &&
                  dsv41_galaxy_forcing(1000u, 1025u, 25u, 64u).count == 25u &&
                  dsv41_galaxy_forcing(1000u, 1025u, 25u, 64u).stops &&
                  dsv41_galaxy_forcing(1000u, 1025u, 60u, 64u).count == 25u &&
                  dsv41_galaxy_forcing(1000u, 1025u, 60u, 64u).stops &&
                  dsv41_galaxy_forcing(511u, 512u, 9u, 64u).count == 1u,
              "a launch forces an ask's tokens whole short of its edge and of the most it forces, and stops its user "
              "at the edge or at the most");

// The request line of a user at `position` that its launch stops at the last of `count` forced tokens `tail`
// (dsv41_galaxy_forcing). The accept ends no turn at a token its line's word forces, so the word forces the tokens
// before the last, and the last is the token of the line's limit: an edit holds the user's rows to it, and the line
// has no stop token, so the limit's finish follows it whatever token it is. No cut word: it is no sample. An edit
// holds rows to a token of the vocabulary alone, so the last is no staged id: a launch moves a stop that would land
// on an image's row back to the tail's token before it (Dsv41BenchLaunches::seat_forcing).
TtDsv41UserRequest dsv41_galaxy_stop_request(uint32_t position, const int32_t *tail, uint32_t count) {
    TtDsv41UserRequest request = dsv41_request_running(position + count);
    request.forced = count > 1u ? position + count - 1u : 0u;
    Dsv41RowEdits edits;
    edits.edits[edits.count++] = {dsv41_edit_force, uint32_t(tail[count - 1u])};
    return dsv41_request_edited(request, edits);
}

// The request line of a user at `position` asked `ask`: its limit the position of its reply's last token, its stop
// tokens the end token and the request's, its cut words its top_k and top_p's (dsv41_request_cut), which a launch
// that runs the test rounds alone serves, and its edits, which every served launch's rows take
// (dsv41_galaxy_sampling). Its forced word is the position of the last token the ask forces, 0 for none, and its
// limit counts them. A user that is asked nothing is laid ended at its position, the limit's finish latched, so
// its accepts commit nothing. A forced token may be one of the user's staged ids from `staged` on.
TtDsv41UserRequest dsv41_galaxy_request(uint32_t position, const Dsv41GalaxyAsk &ask, uint32_t staged = 0) {
    const std::string unforced = dsv41_galaxy_forced_refusal(ask, staged);
    if (!unforced.empty()) {
        throw std::runtime_error("dsv41 galaxy: an ask " + unforced);
    }
    if (!ask.served) {
        TtDsv41UserRequest ended = dsv41_request_running(position);
        ended.state = TT_DSV41_FINISH_LIMIT;
        return ended;
    }
    if (ask.stop_count > TT_DSV41_REQUEST_STOPS || ask.max_tokens == 0) {
        throw std::runtime_error("dsv41 galaxy: a launch asked " + std::to_string(ask.stop_count) +
                                 " stop tokens and a limit of " + std::to_string(ask.max_tokens) + ": 0 to " +
                                 std::to_string(TT_DSV41_REQUEST_STOPS) + " stop tokens and a token at least");
    }
    if (!dsv41_accept_milli_valid(ask.accept_milli, TT_DSV41_PAIR_ROWS)) {
        throw std::runtime_error("dsv41 galaxy: a launch asked an accept_milli of " + std::to_string(ask.accept_milli) +
                                 ": 0 or 1000 to " + std::to_string(TT_DSV41_PAIR_ROWS * 1000u));
    }
    if (!(ask.top_p > 0.0f && ask.top_p <= 1.0f)) {
        throw std::runtime_error("dsv41 galaxy: a launch asked a top_p of " + std::to_string(ask.top_p) +
                                 ": over 0 to 1, and 1 for no mass test");
    }
    if (ask.edit_count > dsv41_galaxy_edits) {
        throw std::runtime_error("dsv41 galaxy: a launch asked " + std::to_string(ask.edit_count) +
                                 " edits of a user's rows: " + std::to_string(dsv41_galaxy_edits) + " at most");
    }
    TtDsv41UserRequest request = dsv41_request_running(position + ask.max_tokens);
    request.forced = ask.forced != 0u ? position + ask.forced : 0u;
    request.penalty[0] = ask.accept_milli;
    for (uint32_t s = 0; s < ask.stop_count; ++s) {
        request.stop[s] = uint32_t(ask.stops[s]);
    }
    Dsv41RowEdits edits;
    for (; edits.count < ask.edit_count; ++edits.count) {
        const Dsv41GalaxyEdit &edit = ask.edits[edits.count];
        edits.edits[edits.count] = {edit.forced ? dsv41_edit_force : dsv41_edit_ban, uint32_t(edit.token)};
    }
    // A near tie's entry takes an entry no edit holds, of a line that asks no filter: the test rounds read a row's
    // logits again. It stands from the position whose draft step sees the reply's own rows alone.
    if (ask.near != 0u && edits.count < TT_DSV41_ROW_EDITS && !dsv41_galaxy_filtered(ask)) {
        edits.edits[edits.count++] = {ask.near, TT_DSV41_EDIT_NEAR | (ask.near_prompt + TT_DSV41_WINDOW)};
    }
    const TtDsv41UserRequest laid =
        dsv41_request_edited(dsv41_request_under(request, dsv41_request_cut(ask.top_k, ask.top_p)), edits);
    if (!dsv41_request_edits_served(laid, TT_DSV41_SAMPLING_EDITS)) {
        throw std::runtime_error("dsv41 galaxy: a launch asked edits of a user's rows that no step serves: each a "
                                 "token of the vocabulary, no token twice");
    }
    return laid;
}

// The sampling a served launch's verifies run: its rows take their edits always, so a request that lays one never
// waits for a begin (the bit with no user's edit costs a step nothing measured), and the test rounds where one of
// its begin's asks asks a filter.
constexpr uint32_t dsv41_galaxy_sampling(bool filters) {
    return TT_DSV41_SAMPLING_EDITS | (filters ? TT_DSV41_SAMPLING_FILTERS : TT_DSV41_SAMPLING_PLAIN);
}

// A slot's user's place in the bench's chain, --state's user's: its request line is the ask's, and where it is asked
// a reply its line takes the request's temperature and seed. Returns the user's position, its anchor's, before the
// launch. Its forced tokens may be its staged ids from `staged` on (dsv41_galaxy_request).
uint32_t dsv41_galaxy_lay_ask(Dsv41TokenChain &chain, size_t at, const Dsv41GalaxyAsk &ask, uint32_t staged = 0) {
    TtDsv41UserLine &line = chain.lines.at(at);
    chain.requests.at(at) = dsv41_galaxy_request(line.position, ask, staged);
    if (ask.served) {
        line.temperature = ask.temperature;
        line.seed = ask.seed;
    }
    return line.position;
}

// A pair's second user's request line behind its first user's `first`, as a launch lays it or the latch stages
// it: the accept hands it the pair's run and its turn's end, and its rows take its own line's cut words and edits,
// so it holds the first user's. It stands `ahead` positions past that user, its rows the pair's later ones, and
// runs for as long. It forces no token: a pair's forced tokens are its first user's.
TtDsv41UserRequest dsv41_galaxy_follower_request(TtDsv41UserRequest first, uint32_t ahead) {
    first.forced = 0u;
    first.limit += ahead;
    // A near tie's entry stands from the same draft step for the pair's two lines.
    for (uint32_t e = 0; e < first.edits; ++e) {
        first.edit[e].token += first.edit[e].token & TT_DSV41_EDIT_NEAR ? ahead : 0u;
    }
    return first;
}

// A pair's second user in the chain behind its first user's lay at `at` (dsv41_galaxy_lay_ask,
// dsv41_galaxy_lay_forced): its request line (dsv41_galaxy_follower_request) and its line's temperature and seed,
// which its rows sample by.
void dsv41_galaxy_lay_follower(Dsv41TokenChain &chain, size_t at) {
    const TtDsv41UserLine &first = chain.lines.at(at);
    TtDsv41UserLine &line = chain.lines.at(at + 1u);
    chain.requests.at(at + 1u) = dsv41_galaxy_follower_request(chain.requests.at(at), line.position - first.position);
    line.temperature = first.temperature;
    line.seed = first.seed;
}

// An ask as a launch lays it for a user at `position` whose launch's edge is `edge`, its forced tokens as `forcing`
// says: the request's, its limit ended at the edge at most, and at the last forced token of a user the launch stops
// there, the token of that limit left to the stop's line. `bounded`: the user stops short of its request's limit,
// so the limit's finish there is no end of its turn. `end`: where its line ends.
struct Dsv41LaunchAsk {
    Dsv41GalaxyAsk ask;
    bool bounded;
    uint32_t end;
};
Dsv41LaunchAsk dsv41_galaxy_launch_ask(uint32_t position, uint32_t edge, Dsv41GalaxyAsk ask, Dsv41Forcing forcing) {
    const uint32_t most = forcing.stops ? forcing.count : edge - position;
    const bool bounded = ask.served && ask.max_tokens > most;
    ask.max_tokens = std::min(ask.max_tokens, most);
    ask.forced = forcing.count - (forcing.stops ? 1u : 0u);
    ask.tail = ask.forced != 0u ? ask.tail : nullptr;
    return {ask, bounded, position + (ask.served ? ask.max_tokens : 0u)};
}

// A seat's user's image words and the staged ids they take (dsv41_dram_tail_id): its tail rows' first id and their
// count (Dsv41UserState tail_rows; none of a state that brings none), the image words staged so far, `count` of
// `word`, its step's token the first where `stepped`. The k-th image word from the state's step's token on is the
// k-th tail row its lay staged (dsv41_write_tail_rows).
struct Dsv41GalaxyTailWords {
    uint32_t tail_id, rows, count;
    bool stepped;
    int32_t *word;
};

// The tokens `ask` forces with its tail's image words as `words`' staged ids, into `staged` (`room` of them at most):
// a forced word's row is its own. An image's words lie together, its last ones the tail's first
// (dsv41_galaxy_tail_held), and a user forces them all in its first launch from its state: a new word is the next of
// `words` in the tail's order, kept there for the user's takes (dsv41_galaxy_taken_id). An ask whose tail holds none,
// or that forces more than `room` (which no launch lays, dsv41_galaxy_launch_forced_refusal), is its own tail.
// Throws, `who` first, on a word past the rows its state brings or out of that order.
const int32_t *dsv41_galaxy_staged_tail(const Dsv41GalaxyAsk &ask, Dsv41GalaxyTailWords &words, int32_t *staged,
                                        uint32_t room, const std::string &who) {
    if (ask.forced == 0u || ask.forced > room || std::none_of(ask.tail, ask.tail + ask.forced, dsv41_image_word_is)) {
        return ask.tail;
    }
    for (uint32_t i = 0; i < ask.forced; ++i) {
        const int32_t id = ask.tail[i];
        const uint32_t k = uint32_t(std::find(words.word, words.word + words.count, id) - words.word);
        if (dsv41_image_word_is(id) && k == words.count) {
            if (words.count == words.rows || i + (words.stepped ? 1u : 0u) != words.count) {
                throw std::runtime_error(who + " forces an image's word at " + std::to_string(i) + " of its tail, " +
                                         "past the " + std::to_string(words.rows) + " tail rows its state brings or " +
                                         "behind a token of the tail");
            }
            words.word[words.count++] = id;
        }
        staged[i] = dsv41_image_word_is(id) ? int32_t(words.tail_id + k) : id;
    }
    return staged;
}

// A token a take reads of a user: one of its staged ids is the image word staged at it (dsv41_galaxy_staged_tail),
// which its prompt's tail holds there.
int32_t dsv41_galaxy_taken_id(const Dsv41GalaxyTailWords &words, uint32_t token) {
    const uint32_t k = token - words.tail_id;
    return words.rows != 0u && k < words.count ? words.word[k] : int32_t(token);
}

// Whether a launch takes a state's `rows` tail rows at context `context`, its user's edge `edge` there
// (dsv41_unscanned_edge, dsv41_no_edge for none): the image words of its tail, all the rows but its step's token's
// where `stepped`, lie before the edge, the tail's first ids (dsv41_galaxy_tail_held), so no stop at the edge lands
// on one (dsv41_galaxy_staged_forcing).
constexpr bool dsv41_galaxy_edge_takes(uint32_t rows, bool stepped, uint32_t context, uint32_t edge) {
    return edge - context > rows - (stepped ? 1u : 0u);
}
static_assert(dsv41_galaxy_edge_takes(3u, false, 508u, 512u) && dsv41_galaxy_edge_takes(3u, false, 1020u, 1025u) &&
                  dsv41_galaxy_edge_takes(3u, true, 15000u, dsv41_no_edge) &&
                  dsv41_galaxy_edge_takes(3u, true, 1022u, 1025u) &&
                  !dsv41_galaxy_edge_takes(3u, false, 1022u, 1025u) && !dsv41_galaxy_edge_takes(1u, false, 511u, 512u),
              "a launch takes tail rows whose words lie before its edge, and no others");

// `forcing` of a tail `tail` whose image words are staged ids: a stop's last token is an edit's
// (dsv41_galaxy_stop_request), which holds rows to no staged id, so a stop that would land on an image's row moves
// back to the tail's last token before it, which the launch forces and stops its user at, the next launch forcing
// the rest. Throws, `who` first, where no token of the tail lies before the stop.
Dsv41Forcing dsv41_galaxy_staged_forcing(Dsv41Forcing forcing, const int32_t *tail, const std::string &who) {
    while (forcing.stops && forcing.count != 0u && dsv41_dram_staged_id(uint32_t(tail[forcing.count - 1u]))) {
        --forcing.count;
    }
    if (forcing.stops && forcing.count == 0u) {
        throw std::runtime_error(who + " stops its user inside its tail's image words, with no token of the tail "
                                       "before its stop");
    }
    return forcing;
}

// A user's forced tokens in the chain as its launch lays them (`forcing`), behind its ask's lay
// (dsv41_galaxy_lay_ask): a stopped user's request line is the stop's in the ask's place, and the tokens its line's
// word forces, those of `asked`'s tail, go into the chain by `force` (Dsv41ServedLay's), which takes them only as
// the line's word counts them.
using Dsv41ForceTokens = std::function<void(const uint32_t *tokens, uint32_t count)>;
void dsv41_galaxy_lay_forced(Dsv41TokenChain &chain, size_t at, const Dsv41GalaxyAsk &asked, Dsv41Forcing forcing,
                             const Dsv41ForceTokens &force) {
    if (forcing.stops) {
        chain.requests.at(at) = dsv41_galaxy_stop_request(chain.lines.at(at).position, asked.tail, forcing.count);
    }
    const uint32_t laid = forcing.count - (forcing.stops ? 1u : 0u);
    if (laid != 0u) {
        force((const uint32_t *)asked.tail, laid);
    }
}

// What a request line's state is to the server.
Dsv41Finish dsv41_galaxy_finish(uint32_t state) {
    if (state > TT_DSV41_FINISH_LIMIT) {
        throw std::runtime_error("dsv41 galaxy: the served user's request line holds state " + std::to_string(state));
    }
    return state == TT_DSV41_FINISH_STOP    ? Dsv41Finish::stop
           : state == TT_DSV41_FINISH_LIMIT ? Dsv41Finish::limit
                                            : Dsv41Finish::none;
}

// Whether a take stands on the two counts of steps done that bracket it, in a launch of `steps`.
bool dsv41_galaxy_take_stands(uint32_t before, uint32_t after, uint32_t steps) {
    return before == after && (before % 2u == 1u || before == steps);
}

// Whether a launch of `steps` steps that stands held at its step `base` has a lay of `lay` steps left: the next lay's
// begin goes on in it. Held at a lay's end it has, and held by a cut it may not.
constexpr bool dsv41_galaxy_lay_left(uint32_t base, uint32_t lay, uint32_t steps) {
    return base + lay <= steps;
}
static_assert(dsv41_galaxy_lay_left(104u, 104u, 208u) && dsv41_galaxy_lay_left(12u, 104u, 208u) &&
              !dsv41_galaxy_lay_left(116u, 104u, 208u));

// What a taken record's status is to the device.
Dsv41GalaxyArmed dsv41_galaxy_armed(uint32_t status) {
    if (status != TT_DSV41_LATCH_APPLIED && status != TT_DSV41_LATCH_UNSERVED && status != TT_DSV41_LATCH_RUNNING) {
        throw std::runtime_error("dsv41 galaxy: a continuation's record was taken with status " +
                                 std::to_string(status));
    }
    return status == TT_DSV41_LATCH_APPLIED    ? Dsv41GalaxyArmed::applied
           : status == TT_DSV41_LATCH_UNSERVED ? Dsv41GalaxyArmed::unserved
                                               : Dsv41GalaxyArmed::running;
}

// A served launch's user laid unscanned at a source: its slot, the context its launch was laid at, its request
// line's end as laid, its launch's edge (dsv41_unscanned_edge) and its position at the launch's end.
struct Dsv41EdgeUser {
    size_t slot;
    uint32_t context, end, edge, position;
};
// Those users as a served lay's report says them, numbers alone: how many ran rows held at their group behind their
// lines' ends (a user's `rows` rows from its position), and how many a line or a commit took past their edge, which
// the launch's rule lets none be. Empty for none.
std::string dsv41_edge_report(const std::vector<Dsv41EdgeUser> &users, uint32_t rows) {
    size_t held = 0, past = 0;
    std::string each;
    for (const Dsv41EdgeUser &user : users) {
        held += user.position + rows > user.edge;
        past += user.end > user.edge || user.position > user.edge;
        each += (each.empty() ? " slot " : "; slot ") + std::to_string(user.slot) + " laid at context " +
                std::to_string(user.context) + ", its line's end " + std::to_string(user.end) + " of its edge " +
                std::to_string(user.edge) + ", at " + std::to_string(user.position);
    }
    if (users.empty()) {
        return "";
    }
    return "dsv41 step: a served launch laid " + std::to_string(users.size()) + " users unscanned at a source, " +
           std::to_string(held) + " of them with rows held at their group behind their lines' ends, " +
           std::to_string(past) + " past their edge:" + each + "\n";
}

// Why a launch of `passes` passes runs no test round. A served line of such a launch is refused before its Galaxy is
// touched (Dsv41BenchSeam), so a request's top_k or top_p never meets it; the model's own step fits.
static_assert(dsv41_filter_rounds_fit(TT_DSV41_TABLE_LAYERS + 1u), "the model's step keeps its test rounds' nonces");
static std::string dsv41_galaxy_rounds_unfit(uint32_t passes) {
    return "dsv41 galaxy: a launch of " + std::to_string(passes) + " passes keeps no nonce for its verifies' " +
           std::to_string(TT_DSV41_FILTER_ROUNDS) + " test rounds";
}

// The reference's pick (dsv41_filter_pick) of the first reply token of a served ask `ask` of a user at `position`, on
// the logits a check launch left of that user's row: the row's sampling state as the row table makes it of the ask's
// temperature and seed (dsv41_head_user_row), under the ask's top_k and top_p.
Dsv41Filtered dsv41_galaxy_pick(const Dsv41HeadRowOut &row, uint32_t position, const Dsv41GalaxyAsk &ask) {
    const TtDsv41HeadRow table =
        dsv41_head_user_row(TtDsv41HeadUser{ask.temperature, position, ask.seed}, 0u, row.scale);
    const Dsv41SampleRow sampled{table.tau, {table.k0, table.k1}};
    const Dsv41FilterRow asked{row.bits.data(), row.bits.size(),
                               nullptr,         {table.tau, dsv41_sample_rtau(table.tau), 0u, 0u},
                               ask.top_k,       std::bit_cast<uint32_t>(ask.top_p),
                               nullptr,         dsv41_filter_noised,
                               &sampled};
    const Dsv41Filtered picked = dsv41_filter_pick(asked);
    if (picked.error != Dsv41FilterError::none) {
        throw std::runtime_error("dsv41 galaxy: the reference picks no token of a check launch's row of " +
                                 std::to_string(row.bits.size()) + " logits");
    }
    return picked;
}

// A served lay's line of slot `slot`'s first reply id `first` against the reference's pick `picked` for its ask
// `ask`: a count of one id and what the pick was, no id. Where the pick is the plain one's (round 1's candidate, a
// greedy row's top) a launch without the test rounds commits the same id, and the line says so.
std::string dsv41_galaxy_pick_line(size_t slot, const Dsv41GalaxyAsk &ask, const Dsv41Filtered &picked,
                                   uint32_t first) {
    char asked[96];
    std::snprintf(asked, sizeof(asked), "top_k %u, top_p %g, temperature %g", ask.top_k, double(ask.top_p),
                  double(std::bit_cast<float>(ask.temperature)));
    const bool plain = picked.token == picked.candidate[0].token;
    return "dsv41 step: slot " + std::to_string(slot) + "'s first reply id against the reference's pick on the check " +
           "launch's logits of its row (" + asked + "): " + std::to_string(uint32_t(first == picked.token)) +
           " of 1 equal; the reference " +
           (picked.fell ? "fell to the row's top behind 3 candidates"
                        : "took its candidate " + std::to_string(picked.candidates)) +
           (plain ? ", the plain pick's id, so this compare does not tell the test rounds from none"
                  : ", another id than the plain pick's") +
           (picked.token == picked.top_token ? ", the row's top\n" : ", not the row's top\n");
}

// The launches of one lay of the bench (Dsv41ServedLay), on the launch's calls: a slot an entry of the bench's table
// of states, in its order, `slots` of them; an entry whose state had not arrived at the lay has no seat. One latch
// host a launch: a continuation is the latch's three calls on the launch in hand. `limit_refusal`(slot, limit): why the
// launch takes no request line of the slot's user whose reply's last token lies at `limit` (the seam's rule, which
// the seat holds a request to: the last guard here). The lay's check launch left the row of its first state's user
// (Dsv41ServedLay's checked): where a begin asks that user at its state's position, on the table's states as the
// check launch read them, its first reply id is held to the reference's pick on that row (dsv41_galaxy_pick) and
// counted in a line; an arm's, a carried turn's and another slot's are not, nor that of an ask that forces tokens,
// whose first token read is a forced one.
using Dsv41LimitRefusal = std::function<std::string(size_t, uint32_t)>;
// Whether a lay's seats are made of the `states` the bench holds on a chain of `chain_users` users a chip: on a
// chain, and at the lay's `first` of a state's user, whose row its check launch left. A relay may hold no state.
constexpr bool dsv41_galaxy_lay_seats(bool first, size_t states, uint32_t chain_users) {
    return chain_users != 0u && (!first || states != 0u);
}
static_assert(dsv41_galaxy_lay_seats(false, 0u, 2u) && !dsv41_galaxy_lay_seats(true, 0u, 2u) &&
                  dsv41_galaxy_lay_seats(true, 1u, 2u) && !dsv41_galaxy_lay_seats(false, 1u, 0u),
              "a relay with no state held makes its seats, none laid; a first lay with none, or no chain, does not");
// A turn the seam made a state for (Dsv41BenchSeam::turn), which its launches lay: its block and its prompt's ids.
struct Dsv41SeamTurn {
    uint32_t block;
    std::vector<int32_t> ids;
};
// The seam's turns as its launches meet them. `take`: the turn made since the last relay, once. `passed`: its pass
// has run, and its home's entry holds its state from here. `stale`: a relay named the slot of a turn's state fresh,
// so its user is rolled back onto caches its launches since wrote over, and the state serves no prompt again.
struct Dsv41SeamTurns {
    std::function<std::optional<Dsv41SeamTurn>()> take;
    std::function<void()> passed;
    std::function<void(size_t slot)> stale;
};
class Dsv41BenchLaunches final : public Dsv41GalaxyLaunches {
  public:
    Dsv41BenchLaunches(const Dsv41ServedLay &lay, size_t slots, Dsv41LimitRefusal limit_refusal, Dsv41SeamTurns turns)
        : lay_(lay), seats_(slots), limit_refusal_(std::move(limit_refusal)), turns_(std::move(turns)),
          staged_room_(dsv41_galaxy_forced_most(lay.launch.loop_steps, dsv41_bench_accept_rows())),
          staged_(slots * staged_room_) {
        seat_states(true);
        end_requests();
        if (lay_.checked.bits.size() != TT_DSV41_VOCAB) {
            throw std::runtime_error("dsv41 galaxy: the lay's check launch left no row of its first state's user");
        }
        const Dsv41BenchState &checked = dsv41_bench_states.front();
        checked_slot_ = checked.entry;
        checked_position_ = uint32_t(checked.user.tokens.size() - 1u);
    }

    bool laid(size_t slot) const override {
        return seats_.at(slot).laid;
    }

    // The bench's relay of the slots' users `slots` names fresh (Dsv41ServedLay), then the seats of the states it
    // laid. The launch before's home collects go to the next begin only where the relay's answer lets them stand
    // (dsv41_homes_stand). Every user is laid ended where it stands until a begin asks it (end_requests), and
    // where the chain is kept users stand past their lay from there on: the check launch's row is its user's
    // arrival's no more.
    void relay(const uint8_t *slots) override {
        if (const std::optional<Dsv41SeamTurn> turn = turns_.take()) {
            pass(*turn);
        }
        std::vector<bool> fresh = dsv41_fresh_users(lay_.step.chips.size(), false);
        for (size_t slot = 0; slot < seats_.size(); ++slot) {
            const Dsv41StateEntry &entry = dsv41_bench_state_table.at(slot);
            dsv41_name_run(fresh, entry.chip, entry.user, slots[slot] != 0);
            const Dsv41BenchState *state = dsv41_state_of(entry.chip, entry.user);
            if (slots[slot] != 0 && state && state->user.stands) {
                turns_.stale(slot);
            }
        }
        homes_.clear();
        if (launch_ && !held_) {
            homes_ = std::move(launch_->homes);
        }
        if (!held_) {
            launch_.reset();
        }
        const Dsv41Relaid told = lay_.relay(fresh);
        homes_stand_ = dsv41_homes_stand(told);
        if (!homes_stand_) {
            homes_.clear();
        }
        checked_stands_ = checked_stands_ && !told.kept && !told.changed;
        end_requests();
        seat_states();
    }

    // The launch runs the test rounds where one of the asks it lays asks a filter, and its rows take their edits
    // whatever its asks lay (dsv41_galaxy_sampling). An ask's forced tokens are copied into the chain here, by the
    // tokens its launch lays of them (seat_forcing, lay_forced), for the begin's lay of the users' lines and rings,
    // its tail's image words as its user's staged ids (stage_ask).
    uint64_t begin(const Dsv41GalaxyAsk *asks) override {
        filters_ = false;
        lay_ends_ = lay_.launch.loop_steps;
        for (size_t slot = 0; slot < seats_.size(); ++slot) {
            Seat &seat = seats_[slot];
            if (!seat.laid) {
                continue;
            }
            filters_ = filters_ || dsv41_galaxy_filtered(asks[slot]);
            seat_launch(slot, seat);
            const Dsv41GalaxyAsk staged = stage_ask(slot, seat, asks[slot]);
            const Dsv41Forcing forcing = seat_forcing(slot, seat, staged);
            const Dsv41GalaxyAsk ask = launch_ask(seat, seat.context, staged, forcing);
            require_room(slot, seat, seat.context, asks[slot]);
            seat.owed = ask.served;
            seat.finish = ask.served ? Dsv41Finish::none : Dsv41Finish::limit;
            seat.position = dsv41_galaxy_lay_ask(dsv41_bench_token_chain, seat.at, ask, seat.tail_id);
            seat.began = seat.position;
            lay_forced(seat, staged, forcing);
            lay_follower(slot, seat);
        }
        picked_ = arrival_pick(asks);
        const uint32_t sampling = dsv41_galaxy_sampling(filters_);
        // A launch a cut left with less than a lay of its steps ends where it stands too.
        if (held_ && (((sampling & TT_DSV41_SAMPLING_FILTERS) != 0u) != launch_->launch.filters ||
                      !dsv41_galaxy_lay_left(base_, lay_.launch.loop_steps, launch_->launch.loop_steps))) {
            end_held();
        }
        if (held_) {
            return resume();
        }
        latch_ = {};
        const auto began = std::chrono::steady_clock::now();
        const bool handed = !homes_.empty();
        // The relay's own home collects, as a lay's begin on a held launch takes them (resume).
        const bool relaid = !handed && !homes_stand_ && dsv41_laid_homes.size() == lay_.step.chips.size();
        if (relaid) {
            homes_ = dsv41_laid_homes;
        }
        // Behind a launch of this lay that ended clean every tile holds the image it ran: its first words alone are
        // loaded again. The lay's first launch, and one behind a launch that did not end, load whole.
        Dsv41MoeLaunch launch = lay_.launch;
        launch.images_stand = ended_;
        launch.loop_steps = lay_.launch.loop_steps * dsv41_bench_head.launch_lays;
        launch.loop_hold = dsv41_bench_head.launch_lays > 1u ? lay_.launch.loop_steps : 0u;
        dsv41_require_launch_steps(launch);
        base_ = 0;
        launch.filters = (sampling & TT_DSV41_SAMPLING_FILTERS) != 0u;
        launch.edits = (sampling & TT_DSV41_SAMPLING_EDITS) != 0u;
        if (launch.filters && !dsv41_filter_rounds_fit(launch.passes)) {
            throw std::runtime_error(dsv41_galaxy_rounds_unfit(launch.passes));
        }
        ended_ = false;
        launch_.emplace(
            dsv41_launch_begin(lay_.api, lay_.step, lay_.ports, lay_.x, {}, lay_.users, launch, std::move(homes_)));
        homes_.clear();
        std::printf("dsv41 step: a served launch's begin on the host %.3f s: its chips' home collects %s %.3f s, the "
                    "chips' jobs written %.3f s (the tiles' images %s), the start posted %.3f s; its verifies run %s\n",
                    seconds_since(began, std::chrono::steady_clock::now()),
                    handed   ? "handed from the launch before,"
                    : relaid ? "the relay's,"
                             : "made,",
                    launch_->begin_seconds[0], launch_->begin_seconds[1],
                    launch.images_stand ? "standing" : "loaded whole", launch_->begin_seconds[2],
                    launch.filters ? "the test rounds" : "no test round");
        std::printf("dsv41 step: a served launch's starts were posted in %.4f s of their lead of %u ms\n",
                    launch_->posts_seconds, dsv41_start_lead_ms);
        const std::array<double, 6> &load = launch_->load_seconds;
        std::printf("dsv41 step: a served launch's jobs by part, a chip's mean: the members' jobs %.3f s, the summers "
                    "and the rows' x %.3f, the owners %.3f, the lookups and means %.3f, the hubs and router tiles "
                    "%.3f, the loop words, the edge and the latch %.3f; of the members' jobs the plan's lists %.3f, "
                    "the members' words made %.3f and written %.3f, their jobs loaded %.3f, their kinds' stores "
                    "%.3f\n",
                    load[0], load[1], load[2], load[3], load[4], load[5], launch_->member_seconds[0],
                    launch_->member_seconds[1], launch_->member_seconds[2], launch_->member_seconds[3],
                    launch_->member_seconds[4]);
        return uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(launch_->start.time_since_epoch()).count());
    }

    bool filters() const override {
        return filters_;
    }

    // The fewest steps a chip's first owner shows done: 4 bytes a chip, read beside the launch as its end's poll of
    // a worker's result is.
    uint32_t stepped() override {
        return dsv41_launch_owners_done(lay_.api, lay_.step) - base_;
    }

    // 4 bytes a user last shown running, on its home chip's owner. A user shown ended is whole to a take whose
    // bracket stands, whatever the order of the accept's stores.
    void finished(Dsv41Finish *finishes) override {
        for (size_t slot = 0; slot < seats_.size(); ++slot) {
            finishes[slot] = seats_[slot].laid ? finish_of(seats_[slot]) : Dsv41Finish::limit;
        }
    }

    bool stopped(size_t slot) const override {
        return seats_[slot].laid && seats_[slot].stopped;
    }

    Dsv41GalaxyTook take(size_t slot, int32_t *tokens, size_t room) override {
        return took_of(laid_seat(slot), tokens, room);
    }

    // The latch's three calls (dsv41_latch_stage, its read-back inside, dsv41_latch_arm, dsv41_latch_taken): the
    // request line is the lay's form at the position the last take read, so a paused launch laid the same at the
    // answer's step is this one's twin.
    Dsv41GalaxyArm arm(size_t slot, const Dsv41GalaxyAsk &ask, uint64_t wait_ns) override {
        Seat &seat = laid_seat(slot);
        const Dsv41Launch &launch = launch_.value();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(wait_ns);
        if (ask.forced != 0u || ask.tail) {
            throw std::runtime_error("dsv41 galaxy: slot " + std::to_string(slot) + "'s continuation forces " +
                                     std::to_string(ask.forced) + " tokens: the latch stages no forced token, " +
                                     "and a prompt's tail is a begin's");
        }
        // A user that stands at its launch's edge takes no token before the relay that lays it scanned: its
        // continuation is answered as one whose limit is not past its position.
        if (seat.position >= seat.edge) {
            return {Dsv41GalaxyArmed::unserved, 0u};
        }
        const Dsv41GalaxyAsk bound = launch_ask(seat, seat.position, ask, Dsv41Forcing{});
        require_room(slot, seat, seat.position, ask);
        const TtDsv41UserRequest request = dsv41_galaxy_request(seat.position, bound);
        dsv41_latch_stage(lay_.api, launch, latch_, seat.block, seat.block_user, ask.temperature, ask.seed, request);
        // A pair's second user's record is armed with its first user's and taken at the same edge.
        if (dsv41_bench_pairs()) {
            dsv41_latch_stage(lay_.api, launch, latch_, seat.block, seat.block_user + 1u, ask.temperature, ask.seed,
                              dsv41_galaxy_follower_request(request, dsv41_shape(lay_.users).user_rows));
        }
        dsv41_latch_arm(lay_.api, launch, latch_);
        const std::optional<Dsv41LatchTaken> taken =
            dsv41_latch_taken(lay_.api, launch, latch_, seat.block, seat.block_user, deadline);
        if (!taken) {
            return {Dsv41GalaxyArmed::untaken, 0u};
        }
        require_follower_taken(slot, seat, *taken, deadline);
        const Dsv41GalaxyArmed status = dsv41_galaxy_armed(taken->status);
        if (status == Dsv41GalaxyArmed::applied) {
            seat.owed = true;
            seat.finish = Dsv41Finish::none;
            seat.began = seat.position;
        }
        return {status, taken->step};
    }

    // The bench's seats of the slots' entries (Dsv41ServedLay), then the seat of each state it seated, its user at
    // its state with its turn ended.
    bool seat(const uint32_t *slots, size_t count, bool latch, uint64_t wait_ns, uint8_t *seated) override {
        const Dsv41Seated told = lay_.seat(launch_.value(), latch_, std::vector<size_t>(slots, slots + count), latch,
                                           std::chrono::steady_clock::now() + std::chrono::nanoseconds(wait_ns));
        for (size_t i = 0; i < count; ++i) {
            seated[i] = told.seated[i];
            if (!told.seated[i]) {
                continue;
            }
            Seat &seat = seats_.at(slots[i]);
            seat = seat_of(dsv41_bench_states.at(size_t(dsv41_bench_state_at[dsv41_fresh_at(
                dsv41_bench_state_table.at(slots[i]).chip, dsv41_bench_state_table.at(slots[i]).user)])));
            seat_launch(slots[i], seat);
            seat.position = seat.began = seat.context;
            seat.finish = Dsv41Finish::limit;
        }
        return told.taken;
    }

    // The lay's go lowered to its step `at` on the launch that runs it (dsv41_launch_cut), and written back to the
    // lay's own end where a worker had come to the step. A cut that stands is the lay's end (lay_ends_): end() finds
    // the launch held there, as at a lay's end that is not its launch's last. On a launch of several lays alone: the
    // bench reads a launch of one lay as run whole.
    bool cut(uint32_t at) override {
        const uint32_t steps = lay_.launch.loop_steps;
        const bool fits = at != 0u && at % TT_DSV41_STEP_KINDS == 0u && at < steps;
        if (dsv41_bench_head.launch_lays == 1u || !launch_ || lay_ends_ != steps || !fits) {
            throw std::runtime_error("dsv41 galaxy: a lay of " + std::to_string(steps) + " steps cut at its step " +
                                     std::to_string(at) + ": a running lay of a launch of several (--launch-lays) " +
                                     "is cut once, at a whole turn of its steps' kinds past 0 and short of its steps");
        }
        const auto began = std::chrono::steady_clock::now();
        const bool stands = dsv41_launch_cut(lay_.api, *launch_, base_ + at, base_ + steps);
        lay_ends_ = stands ? at : steps;
        std::printf("dsv41 step: a served lay begun at its launch's step %u cut at its step %u, the go written and "
                    "every worker's count read in %.4f s: %s\n",
                    base_, at, seconds_since(began, std::chrono::steady_clock::now()),
                    stands ? "every worker short of it, and the launch comes to its hold there"
                           : "a worker at it or past it, the go written back, and the lay runs out");
        return stands;
    }

    void end(Dsv41GalaxyTook *took, int32_t *tokens, size_t room) override {
        // A lay that is not its launch's last ends at a hold: the launch stands there for the next relay and begin.
        const uint32_t steps = lay_ends_;
        const bool holds = base_ + steps < launch_->launch.loop_steps;
        if (holds && !dsv41_launch_held(lay_.api, *launch_, base_ + steps,
                                        std::chrono::steady_clock::now() +
                                            std::chrono::duration_cast<std::chrono::milliseconds>(
                                                std::chrono::duration<double>(dsv41_launch_end_seconds(*launch_))))) {
            throw std::runtime_error("dsv41 galaxy: the launch did not reach its hold at step " +
                                     std::to_string(base_ + steps));
        }
        if (!holds) {
            dsv41_launch_end(lay_.api, *launch_);
        }
        if (dsv41_bench_head.route_counts) {
            // The lay's last verify: the step before its last draft step's, or its last.
            const uint32_t verify = base_ + steps - (dsv41_bench_head.steps_draft ? TT_DSV41_STEP_KINDS : 1u);
            dsv41_route_counts_take(lay_.api, lay_.step, tt_nonce_add(launch_->nonce, verify * TT_DSV41_STEP_NONCES),
                                    launch_->launch.passes);
        }
        for (size_t slot = 0; slot < seats_.size(); ++slot) {
            if (!seats_[slot].owed) {
                continue;
            }
            (void)finish_of(seats_[slot]);
            took[slot] = took_of(seats_[slot], tokens + slot * room, room);
            if (!took[slot].stood) {
                throw std::runtime_error("dsv41 galaxy: slot " + std::to_string(slot) + "'s user's owner does not " +
                                         "show the launch's " + std::to_string(steps) +
                                         " steps done behind the launch's end");
            }
        }
        std::vector<Dsv41EdgeUser> edged;
        for (size_t slot = 0; slot < seats_.size(); ++slot) {
            const Seat &seat = seats_[slot];
            if (seat.laid && seat.edge != dsv41_no_edge) {
                edged.push_back({slot, seat.context, seat.end, seat.edge, seat.position});
            }
        }
        std::fputs(dsv41_edge_report(edged, dsv41_shape(lay_.users).user_rows).c_str(), stdout);
        held_ = holds;
        base_ += holds ? steps : 0u;
        ended_ = !holds;
    }

    // A launch that stands held ends there with the seam: no tile is left inside a loop.
    ~Dsv41BenchLaunches() override {
        try {
            if (held_) {
                end_held();
            }
        } catch (const std::exception &error) {
            std::printf("dsv41 galaxy: the held launch's end failed: %s\n", error.what());
        }
    }

    std::string report() override {
        if (!launch_) {
            return "";
        }
        return "dsv41 galaxy: the failed launch:" + dsv41_failed_tiles(lay_.api, *launch_) +
               dsv41_launch_edge_report(lay_.api, *launch_) + stand();
    }

  private:
    // A turn's pass, inside the relay that meets it: relay R1 lays its
    // block's chips cold, each at its run's first position with its ids forced and ended, its words naming the step
    // the launch stands held at (a launch's first where none does); a lay of its own runs that step's verify and is
    // cut behind it; and the turn ends, so the caller's relay (R2) seats its home on the state the pass made, a
    // state's user like any other. No slot is asked in the pass's lay: every other user stands ended for it.
    void pass(const Dsv41SeamTurn &turn) {
        const auto began = std::chrono::steady_clock::now();
        // As a begin ends a held launch that has no lay of its steps left; and the pass runs no test round.
        if (held_ && (launch_->launch.filters ||
                      !dsv41_galaxy_lay_left(base_, lay_.launch.loop_steps, launch_->launch.loop_steps))) {
            end_held();
        }
        const uint32_t step = held_ ? base_ : 0u;
        const std::vector<uint8_t> unnamed(seats_.size(), 0);
        const std::vector<Dsv41GalaxyAsk> unasked(seats_.size());
        lay_.turn.lay(turn.block, turn.ids.data(), uint32_t(turn.ids.size()), step);
        relay(unnamed.data());
        lay_.turn.force();
        const auto laid = std::chrono::steady_clock::now();
        (void)begin(unasked.data());
        if (base_ != step) {
            throw std::runtime_error("dsv41 galaxy: a turn's pass was laid for its launch's step " +
                                     std::to_string(step) + " and begun at step " + std::to_string(base_));
        }
        const bool stands = cut(TT_DSV41_STEP_KINDS);
        end(nullptr, nullptr, 0u);
        lay_.turn.end();
        turns_.passed();
        const auto passed = std::chrono::steady_clock::now();
        std::printf("dsv41 galaxy: a turn of %zu ids in block %u: its relay (R1) %.4f s, its pass at the launch's "
                    "step %u, begun, cut %s and held %.4f s\n",
                    turn.ids.size(), turn.block, seconds_since(began, laid), step,
                    stands ? "behind its verify" : "nowhere (the lay ran out)", seconds_since(laid, passed));
    }

    // Where the failed launch stands (dsv41_hang_report: its layers count from the launch's nonce, a step
    // TT_DSV41_STEP_NONCES on), the lookups' marks at the step its first chip's first owner had not finished; why,
    // where the Galaxy could not be read.
    std::string stand() {
        try {
            const Dsv41Step &step = launch_->step;
            TtDsv41Loop loop{};
            read_tile_bytes(lay_.api, 0u, step.chips[0].owners[0], TT_DSV41_LOOP_ADDR, &loop, sizeof(loop));
            dsv41_bench_steps_done = loop.done;
            return dsv41_hang_report(lay_.api, step, launch_->ports, launch_->workers, launch_->users, launch_->nonce,
                                     dsv41_image());
        } catch (const std::exception &error) {
            return std::string("\n  where the launch stands was not read: ") + error.what();
        }
    }

    // A slot's user: its home chip and its place in the chain, its column owner there and its user of the owner's,
    // its position before the launch or at its last take that stood, the position its turn began at (the begin's,
    // or its last applied arm's), whether the launch owes its turn's end (asked a reply, at the begin or by an
    // applied arm, and no take has read it ended), its block and block user, its request line's state as last
    // read, and whether the lay laid its state: a slot it did not lay has no user in the launch. Then the launch's
    // own: the context it was laid at, its edge of the user (dsv41_unscanned_edge), the user's request line's end
    // as laid, whether that end is the edge's or the last forced token the launch stops its user at, short of
    // its request's limit (launch_ask), and whether its request line's last read showed it stopped there
    // (finish_of). Then its state's: its tail rows' first staged id (dsv41_state_tail_id) and their count, none of a
    // state that brings none, the image words staged at its ids so far (stage_ask), and whether its step's token is
    // the first of them.
    struct Seat {
        size_t chip, at;
        uint32_t owner, user, position, began;
        bool owed;
        uint32_t block, block_user;
        Dsv41Finish finish;
        bool laid;
        uint32_t context = 0, edge = dsv41_no_edge, end = 0;
        bool bounded = false;
        bool stopped = false;
        uint32_t tail_id = 0, rows = 0, words = 0;
        std::array<int32_t, dsv41_dram_tail_rows> word = {};
        bool stepped = false;
    };

    // Every user's request line ended where its line stands, behind a lay or a relay: a begin's ask runs a seat's
    // user from there, and a seat with no state (the bench's own line would run its user to the launch's bound)
    // commits nothing and never moves. No ring is laid for a line that forces nothing: the forced tokens of the
    // launch before are its user's committed ones.
    void end_requests() {
        Dsv41TokenChain &chain = dsv41_bench_token_chain;
        for (size_t at = 0; at < chain.lines.size(); ++at) {
            chain.requests[at] = dsv41_galaxy_request(chain.lines[at].position, Dsv41GalaxyAsk{});
            chain.rings.at(at).clear();
        }
    }

    // The seats of the states the bench's lay in hand laid; every other slot's is not laid, one whose state left it
    // for its room to keep among them: its user stands for the session's return and takes no request. A relay may
    // hold no state at all: a turn's first relay on a Galaxy whose rooms are free, its home's state not yet its
    // entry's.
    void seat_states(bool first = false) {
        if (!dsv41_galaxy_lay_seats(first, dsv41_bench_states.size(), dsv41_bench_token_chain.chip_users)) {
            throw std::runtime_error("dsv41 galaxy: the bench's lay holds no chain, or its first no state's user");
        }
        std::fill(seats_.begin(), seats_.end(), Seat{});
        for (const Dsv41BenchState &state : dsv41_bench_states) {
            seats_.at(state.entry) = state.left ? Seat{} : seat_of(state);
        }
    }

    // The seat of a state the bench holds laid for its user: a pair's is its first user's, whose owner holds the
    // pair's line, request line and ring. A state's tail rows are at its user's staged ids, the first its step's
    // token's where that is an image's word (dsv41_state_row_token).
    Seat seat_of(const Dsv41BenchState &state) const {
        const Dsv41LineOwner held = dsv41_line_owner(dsv41_shape(lay_.users), state.block_user);
        const size_t block_user = size_t(state.block) * dsv41_bench_token_chain.block_users + state.block_user;
        Seat seat{dsv41_block_user_home(lay_.step, lay_.users, block_user).chip,
                  dsv41_bench_token_chain.block_at.at(block_user),
                  lay_.step.chips[state.chip].owners[held.owner],
                  held.user,
                  0u,
                  0u,
                  false,
                  state.block,
                  state.block_user,
                  Dsv41Finish::none,
                  true};
        seat.rows = uint32_t(state.user.tail_rows.size() / TT_DSV41_DIM);
        seat.tail_id = seat.rows != 0u ? dsv41_state_tail_id(state, 0u) : 0u;
        seat.stepped = seat.rows != 0u && dsv41_image_word_is(int32_t(state.user.tokens.back()));
        if (seat.stepped) {
            seat.word[seat.words++] = int32_t(state.user.tokens.back());
        }
        if (seat.chip != state.chip) {
            throw std::runtime_error("dsv41 galaxy: the state under " + state.directory + " is chip " +
                                     std::to_string(state.chip) + "'s and its block user's home is chip " +
                                     std::to_string(seat.chip));
        }
        return seat;
    }

    // The launch a begin lays for a seat's user: the context the lay or the carry-relay before it laid the user at,
    // which its line holds, and the launch's edge of it.
    void seat_launch(size_t slot, Seat &seat) const {
        const Dsv41TokenChain &chain = dsv41_bench_token_chain;
        seat.context = dsv41_launch_context(seat.chip, uint32_t(seat.at % chain.chip_users));
        seat.edge = dsv41_unscanned_edge(seat.context, dsv41_bench_sources);
        if (chain.lines.at(seat.at).position != seat.context) {
            throw std::runtime_error("dsv41 galaxy: slot " + std::to_string(slot) + "'s user's line is at " +
                                     std::to_string(chain.lines.at(seat.at).position) + " and its launch was laid " +
                                     "at context " + std::to_string(seat.context));
        }
    }

    // The ask as the seat's launch lays it at `position` (dsv41_galaxy_launch_ask): the request's, its limit ended
    // at the launch's edge of the user at most, or at the last forced token the launch stops it at (`forcing`). A
    // user that stops there short of its request's limit is bounded: its turn runs on, carried to the next relay,
    // which lays a user at its edge scanned (finish_of).
    Dsv41GalaxyAsk launch_ask(Seat &seat, uint32_t position, const Dsv41GalaxyAsk &ask, Dsv41Forcing forcing) const {
        const Dsv41LaunchAsk laid = dsv41_galaxy_launch_ask(position, seat.edge, ask, forcing);
        seat.bounded = laid.bounded;
        seat.stopped = false;
        seat.end = laid.end;
        return laid.ask;
    }

    // What the seat's launch lays of the tokens `ask` forces (dsv41_galaxy_forcing), from the context the launch
    // was laid at. Throws by name on an ask whose forced tokens no launch lays
    // (dsv41_galaxy_launch_forced_refusal, its staged ids its user's own). A stop's last token is an edit's
    // (dsv41_galaxy_stop_request), which holds rows to no staged id: a stop that would land on an image's row moves
    // back to the tail's last token before it, which the launch forces and stops its user at as at its edge, the next
    // launch forcing the rest. The seam takes no tail whose launch would stop inside its image words
    // (Dsv41BenchSeam::tail_rows), so a launch meets none, and throws by name where it would.
    Dsv41Forcing seat_forcing(size_t slot, const Seat &seat, const Dsv41GalaxyAsk &ask) const {
        const uint32_t steps = lay_.launch.loop_steps, rows = dsv41_bench_accept_rows();
        const std::string unforced = dsv41_galaxy_launch_forced_refusal(ask, steps, rows, seat.tail_id);
        if (!unforced.empty()) {
            throw std::runtime_error("dsv41 galaxy: slot " + std::to_string(slot) + "'s ask " + unforced);
        }
        return dsv41_galaxy_staged_forcing(
            dsv41_galaxy_forcing(seat.context, seat.edge, ask.forced, dsv41_galaxy_forced_most(steps, rows)), ask.tail,
            "dsv41 galaxy: slot " + std::to_string(slot) + "'s ask");
    }

    // `ask` with its tail's image words as the seat's user's staged ids (dsv41_galaxy_staged_tail).
    Dsv41GalaxyAsk stage_ask(size_t slot, Seat &seat, const Dsv41GalaxyAsk &ask) {
        Dsv41GalaxyTailWords words{seat.tail_id, seat.rows, seat.words, seat.stepped, seat.word.data()};
        Dsv41GalaxyAsk laid = ask;
        laid.tail = dsv41_galaxy_staged_tail(ask, words, staged_.data() + slot * staged_room_, staged_room_,
                                             "dsv41 galaxy: slot " + std::to_string(slot) + "'s ask");
        seat.words = words.count;
        return laid;
    }

    // The seat's user's forced tokens in the chain (dsv41_galaxy_lay_forced), behind its ask's lay.
    void lay_forced(const Seat &seat, const Dsv41GalaxyAsk &asked, Dsv41Forcing forcing) const {
        Dsv41TokenChain &chain = dsv41_bench_token_chain;
        const uint32_t user = uint32_t(seat.at % chain.chip_users);
        dsv41_galaxy_lay_forced(chain, seat.at, asked, forcing, [&](const uint32_t *tokens, uint32_t count) {
            lay_.force(seat.chip, user, tokens, count);
        });
    }

    // A pair's second user behind its first user's lay in the chain (dsv41_galaxy_lay_follower), a user's rows
    // past it; a user alone has none.
    void lay_follower(size_t slot, const Seat &seat) const {
        if (!dsv41_bench_pairs()) {
            return;
        }
        Dsv41TokenChain &chain = dsv41_bench_token_chain;
        const uint32_t ahead = chain.lines.at(seat.at + 1u).position - chain.lines.at(seat.at).position;
        const uint32_t user_rows = dsv41_shape(lay_.users).user_rows;
        if (ahead != user_rows) {
            throw std::runtime_error("dsv41 galaxy: slot " + std::to_string(slot) + "'s pair's second user's line is " +
                                     std::to_string(ahead) + " positions past its first user's: " +
                                     std::to_string(user_rows) + ", its rows the pair's later ones");
        }
        dsv41_galaxy_lay_follower(chain, seat.at);
    }

    // A pair's second user's record, armed with its first user's whose owners answered `first`: taken at the same
    // edge with the same answer, or the pair's two request lines no longer go together and nothing is served on it.
    void require_follower_taken(size_t slot, const Seat &seat, const Dsv41LatchTaken &first,
                                std::chrono::steady_clock::time_point deadline) {
        if (!dsv41_bench_pairs()) {
            return;
        }
        const std::optional<Dsv41LatchTaken> taken =
            dsv41_latch_taken(lay_.api, launch_.value(), latch_, seat.block, seat.block_user + 1u, deadline);
        if (!taken || taken->status != first.status || taken->step != first.step) {
            throw std::runtime_error(
                "dsv41 galaxy: slot " + std::to_string(slot) + "'s pair's first user's record " +
                "was taken with status " + std::to_string(first.status) + " at step " + std::to_string(first.step) +
                " and its second user's " +
                (taken ? "with status " + std::to_string(taken->status) + " at step " + std::to_string(taken->step)
                       : std::string("was not taken")));
        }
    }

    // A request asked at `position` stays within its slot's user's room, and its line as the launch lays it
    // (launch_ask) commits from no row held at a group the launch lays the user unscanned in, or nothing is laid for
    // it.
    void require_room(size_t slot, const Seat &seat, uint32_t position, const Dsv41GalaxyAsk &ask) const {
        if (!ask.served) {
            return;
        }
        const std::string turn = limit_refusal_(slot, position + ask.max_tokens);
        const std::string held = dsv41_held_refusal("its user (context " + std::to_string(seat.context) + ")",
                                                    seat.context, dsv41_bench_sources, seat.end);
        if (!turn.empty() || !held.empty()) {
            throw std::runtime_error("dsv41 galaxy: slot " + std::to_string(slot) +
                                     "'s request line passes its state's room: " + (turn.empty() ? held : turn) +
                                     "; its ask's limit is " + std::to_string(ask.max_tokens) +
                                     " tokens from position " + std::to_string(position) + ", " +
                                     std::to_string(ask.forced) + " of them a tail's it forces");
        }
    }

    Seat &laid_seat(size_t slot) {
        Seat &seat = seats_.at(slot);
        if (!seat.laid) {
            throw std::runtime_error("dsv41 galaxy: slot " + std::to_string(slot) +
                                     "'s state had not arrived at the lay: the launch holds no user of it");
        }
        return seat;
    }

    // A user's request line's state: 4 bytes on its home chip's owner where it was last shown running.
    Dsv41Finish finish_of(Seat &seat) {
        if (seat.finish != Dsv41Finish::none) {
            return seat.finish;
        }
        uint32_t state = 0;
        read_tile_bytes(lay_.api, seat.chip, seat.owner,
                        dsv41_owner_request(seat.user) + uint32_t(offsetof(TtDsv41UserRequest, state)), &state,
                        sizeof(state));
        // A user its launch's edge stopped short of its request's limit runs on.
        const Dsv41Finish read = dsv41_galaxy_finish(state);
        seat.stopped = seat.bounded && read == Dsv41Finish::limit;
        seat.finish = seat.stopped ? Dsv41Finish::none : read;
        return seat.finish;
    }

    // The steps a user's owner's tile shows done: 4 bytes.
    uint32_t done_of(const Seat &seat) {
        uint32_t done = 0;
        read_tile_bytes(lay_.api, seat.chip, seat.owner, TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, done), &done,
                        sizeof(done));
        return done - base_;
    }

    // The held launch ended where it stands (dsv41_launch_end_held), as a launch that ran its steps: the next begin
    // is a launch's.
    void end_held() {
        dsv41_launch_end_held(lay_.api, *launch_);
        held_ = false;
        ended_ = true;
        homes_.clear();
        launch_.reset();
        std::printf("dsv41 step: a served launch held at step %u ended there\n", base_);
    }

    // The next lay's begin on the launch that stands held (dsv41_launch_resume): the hubs' home collects made again
    // unless the relay let them stand.
    uint64_t resume() {
        const auto began = std::chrono::steady_clock::now();
        std::vector<std::vector<TtDsv41HubHomes>> homes;
        if (!homes_stand_ && dsv41_laid_homes.size() == lay_.step.chips.size()) {
            homes = dsv41_laid_homes;
        }
        if (!homes_stand_ && homes.empty()) {
            homes.resize(lay_.step.chips.size());
            host_parallel(homes.size(),
                          [&](size_t chip) { homes[chip] = dsv41_hubs_homes(lay_.step, chip, lay_.users); });
        }
        const auto collected = std::chrono::steady_clock::now();
        const bool made = !homes.empty();
        const auto start =
            dsv41_launch_resume(lay_.api, *launch_, base_, base_ + lay_.launch.loop_steps, std::move(homes));
        std::printf("dsv41 step: a served lay's begin on its launch held at step %u, %.4f s: its chips' home collects "
                    "%s %.4f s, the users' lines and the go %.4f s\n",
                    base_, seconds_since(began, start), made ? "made," : "standing,", seconds_since(began, collected),
                    seconds_since(collected, start));
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count());
    }

    // One bracketed take of a user on its home chip's owner: the steps the tile has done, its line's position word
    // alone, its ring's tokens from the seat's position to it (from its turn's first for a user shown ended), a
    // staged id as the image word it was staged for (dsv41_galaxy_taken_id), and the steps done again. The tile's one
    // core stores a step's count behind the step, its accept settled: with the same odd count before and after, the
    // tile ran a draft step throughout, which commits nothing, and with the launch's steps nothing moves again; so the
    // words read are one verify's, whole. In a draft step's window the edge stores a line's step word and, for an arm,
    // a request line: neither is read here. Nothing is concluded from the words before the second count: a position
    // over the reply's room reads no ring word and throws only where the take stands. A take that stands moves the
    // seat's position to the line's, and of a user shown ended it is the last the launch owes.
    Dsv41GalaxyTook took_of(Seat &seat, int32_t *tokens, size_t room) {
        static const bool trace = std::getenv("TT_LAB_VERIFY_TRACE") != nullptr;
        const uint32_t before = done_of(seat);
        uint32_t position = 0;
        read_tile_bytes(lay_.api, seat.chip, seat.owner,
                        dsv41_owner_user_line(seat.user) + uint32_t(offsetof(TtDsv41UserLine, position)), &position,
                        sizeof(position));
        const uint32_t from = seat.finish == Dsv41Finish::none ? seat.position : seat.began;
        const uint32_t count = position - from;
        // A commit's token of position p lies at p of the ring: the reply's from the anchor's position + 1.
        for (uint32_t i = 0; count <= room && i < count; ++i) {
            uint32_t token = 0;
            read_tile_bytes(lay_.api, seat.chip, seat.owner, dsv41_owner_ring(seat.user, from + 1u + i), &token,
                            sizeof(token));
            tokens[i] =
                dsv41_galaxy_taken_id({seat.tail_id, seat.rows, seat.words, seat.stepped, seat.word.data()}, token);
        }
        // Diagnostic only. The draft step reuses the head's bests before its done count changes.
        // Read the head status last and require the verify commit's layer and DONE, as well as
        // the normal take bracket. Only attribute a single complete commit matching the ring.
        TtDsv41Commit commit{};
        TtDsv41Sample winners[TT_DSV41_COMMIT_TOKENS]{};
        uint32_t head[2]{};
        const bool sample = trace && position > seat.position && count <= room && (before & 1u);
        if (sample) {
            read_tile_bytes(lay_.api, seat.chip, seat.owner, dsv41_owner_commit(seat.user), &commit, sizeof(commit));
            const uint32_t offset = seat.user * dsv41_user_rows * uint32_t(sizeof(TtDsv41Sample));
            read_tile_bytes(lay_.api, seat.chip, seat.owner, TT_DSV41_OWNER_HEAD_BESTS_ADDR + offset, winners,
                            dsv41_bench_accept_rows() * uint32_t(sizeof(TtDsv41Sample)));
            read_tile_bytes(lay_.api, seat.chip, seat.owner, TT_DSV41_OWNER_HEAD_STATE_ADDR, head, sizeof(head));
        }
        if (!dsv41_galaxy_take_stands(before, done_of(seat), lay_ends_)) {
            return {0, Dsv41Finish::none, false};
        }
        if (count > room) {
            throw std::runtime_error("dsv41 galaxy: a served user's line moved " + std::to_string(count) +
                                     " positions in a launch whose reply holds " + std::to_string(room));
        }
        if (trace && position > seat.position && seat.position >= from) {
            const uint32_t added = position - seat.position;
            bool exact = sample && added <= dsv41_bench_accept_rows() && added == dsv41_commit_count(commit.n) &&
                         head[0] == commit.layer && head[1] == TT_DSV41_OWNER_HEAD_DONE;
            for (uint32_t i = 0; exact && i < added; ++i) {
                exact = commit.token[i] == uint32_t(tokens[count - added + i]);
            }
            // Local equality labels across this isolated test process. Never print prompt or token IDs.
            static std::map<uint32_t, size_t> labels;
            const auto label = [](uint32_t id) { return labels.emplace(id, labels.size()).first->second; };
            std::ostringstream line;
            line << "verify_trace " << (&seat - seats_.data()) << ' ' << seat.chip << ' ' << seat.block << ' '
                 << seat.block_user << ' ' << seat.owner << ' ' << seat.user << ' ' << seat.context << ' '
                 << seat.position << ' ' << position << ' ' << base_ + before << ' ' << exact;
            for (uint32_t i = 0; i < added; ++i) {
                line << ' ' << label(uint32_t(tokens[count - added + i]));
                if (exact) {
                    line << ',' << label(winners[i].token) << ',' << winners[i].value;
                }
            }
            std::printf("%s\n", line.str().c_str());
        }
        if (picked_ && &seat == &seats_[checked_slot_] && count != 0) {
            std::fputs(dsv41_galaxy_pick_line(checked_slot_, picked_->ask, picked_->pick, uint32_t(tokens[0])).c_str(),
                       stdout);
            picked_.reset();
        }
        seat.position = position;
        seat.owed = seat.finish == Dsv41Finish::none;
        return {count, seat.finish, true};
    }

    // The reference's pick for the check launch's row's user where a begin asks it a reply at its state's position
    // on the table's states as that launch read them; none for any other begin, and none where its ask forces
    // tokens: the first token its take reads is then a forced one, not the row's pick.
    struct Picked {
        Dsv41GalaxyAsk ask;
        Dsv41Filtered pick;
    };
    std::optional<Picked> arrival_pick(const Dsv41GalaxyAsk *asks) const {
        const Seat &seat = seats_[checked_slot_];
        const Dsv41GalaxyAsk &ask = asks[checked_slot_];
        if (!checked_stands_ || !seat.laid || !ask.served || ask.forced != 0u || seat.position != checked_position_) {
            return std::nullopt;
        }
        return Picked{ask, dsv41_galaxy_pick(lay_.checked, seat.position, ask)};
    }

    const Dsv41ServedLay &lay_;
    std::vector<Seat> seats_;
    const Dsv41LimitRefusal limit_refusal_;
    const Dsv41SeamTurns turns_;
    // A slot's forced tokens as a begin lays them (stage_ask), the most a launch forces of a user each.
    const uint32_t staged_room_;
    std::vector<int32_t> staged_;
    std::optional<Dsv41Launch> launch_;
    // Whether the launch before the next begin ended clean, its takes standing.
    bool ended_ = false;
    // --launch-lays: whether the launch stands held at a step behind a lay's end, the launch's steps done when the lay
    // at hand began, and whether the last relay let the launch's home collects stand.
    bool held_ = false;
    uint32_t base_ = 0;
    bool homes_stand_ = false;
    // The step the lay in hand ends at, of its own steps: those, or the step a cut that stands gave.
    uint32_t lay_ends_ = 0;
    // Whether the launch begun runs the test rounds.
    bool filters_ = false;
    // The check launch's row's user: its slot, its position at the lay, and whether every relay since laid every
    // user at its state or draw again with the table's states standing, so the row is still its arrival's. A relay
    // that keeps the chain is none: under a reach the row speaks for the lay's first launch alone.
    size_t checked_slot_ = 0;
    uint32_t checked_position_ = 0;
    bool checked_stands_ = true;
    // The begin's pick for that user (arrival_pick), until a take reads its first reply id.
    std::optional<Picked> picked_;
    // The launch before's home collects, for the next begin behind a relay that lets them stand (dsv41_homes_stand);
    // else none.
    std::vector<std::vector<TtDsv41HubHomes>> homes_;
    Dsv41LatchHost latch_;
};

// The states that arrive at a serving process: the hand-off's receivers on rooms (tt_dsv41_handoff.cpp), a room a
// state by the nonce it is expected under, dsv41_arrivals_at_once of them behind one listener on 127.0.0.1, each
// turned by a thread of its own, a connection at a time: a state of 95K positions takes a receiver 0.1 s, and one
// receiver held a served line to 10 states a second. Its rooms are host memory taken here once: nothing of an arriving
// state is written to a file. Its lines (the receiver's events, a state attached or refused) hold counts, a nonce and a
// hash.
constexpr size_t dsv41_arrivals_at_once = 8;
class Dsv41Arrivals {
  public:
    // `expected`: the rooms' nonces, the first `seats` the seats' own rooms' and the rest a backlog's
    // (Dsv41StateRooms). `rule`: what the launch's line takes no state for at a seat. `offered`: what the rooms' holder
    // does with an offer under a seat's room's nonce (Dsv41RoomOffer). `log_fd`: where its lines go; -1: nowhere.
    Dsv41Arrivals(const std::vector<uint64_t> &expected, size_t seats, const Dsv41StepOptions &line, Dsv41RoomRule rule,
                  Dsv41RoomOffer offered, int log_fd)
        : log_fd_(log_fd), limits_(dsv41_handoff_limits_file(line.arrive_limits)),
          secret_(dsv41_handoff_secret_file(line.arrive_secret)),
          rooms_(expected, seats, limits_, std::move(rule), std::move(offered), line.arrive_images, log_fd),
          listener_(dsv41_handoff_listen(dsv41_handoff_loopback(line.arrive_listen), port_)) {
        for (size_t i = 0; i < dsv41_arrivals_at_once; ++i) {
            receivers_.push_back(
                std::make_unique<Dsv41HandoffReceiver>(dsv41_handoff_state_rules(limits_, secret_, log_fd), rooms_));
        }
        for (size_t i = 0; i < dsv41_arrivals_at_once; ++i) {
            turning_.emplace_back([this, i] { turn(*receivers_[i]); });
        }
        say("states arrive on 127.0.0.1:" + std::to_string(port_) + ", " + std::to_string(expected.size()) +
            " rooms of " + std::to_string(limits_.state_bytes) + " B for " + std::to_string(seats) + " seats");
    }
    ~Dsv41Arrivals() {
        quit_ = true;
        for (std::thread &thread : turning_) {
            thread.join();
        }
        close(listener_);
    }
    Dsv41Arrivals(const Dsv41Arrivals &) = delete;
    Dsv41Arrivals &operator=(const Dsv41Arrivals &) = delete;

    const Dsv41StateRooms &rooms() const {
        return rooms_;
    }
    // A seat's state back (Dsv41StateRooms::give_back): the caller keeps the seat's readers off it. Its room keeps
    // the state for a delta under its nonce and is free for the next state offered under it.
    void give_back(size_t seat) {
        rooms_.give_back(seat);
    }
    // A turn's state under a room's nonce (Dsv41StateRooms::make).
    std::string make(uint64_t nonce, const int32_t *ids, uint32_t count) {
        return rooms_.make(nonce, ids, count);
    }
    // What a seat's holder keeps of a room's session, as its lay says it (Dsv41StateRooms::laid, gone).
    void laid(size_t seat) {
        rooms_.laid(seat);
    }
    void gone(size_t room, size_t seat) {
        rooms_.gone(room, seat);
    }
    // Whether a room given back was wiped and freed since, for a test.
    bool settled(size_t room) const {
        return rooms_.settled(room);
    }
    uint16_t port() const {
        return port_;
    }

  private:
    void say(const std::string &what) const {
        const std::string text = "dsv41-serve: galaxy: " + what + "\n";
        if (log_fd_ >= 0 && write(log_fd_, text.data(), text.size()) < 0) {
            return;
        }
    }

    void turn(Dsv41HandoffReceiver &receiver) {
        while (!quit_) {
            try {
                rooms_.settle();
                dsv41_handoff_receive(receiver, listener_, quit_, 100);
            } catch (const std::exception &error) {
                say(std::string("a connection of arriving states was closed: ") + error.what());
            }
        }
    }

    const int log_fd_;
    const Dsv41HandoffLimits limits_;
    const std::vector<unsigned char> secret_;
    Dsv41StateRooms rooms_;
    uint16_t port_ = 0;
    const int listener_;
    std::vector<std::unique_ptr<Dsv41HandoffReceiver>> receivers_;
    std::atomic<bool> quit_{false};
    std::vector<std::thread> turning_;
};

// The main KV pool a table's entry draws from and its users, for an arrival's rule: a chip's pool and its
// `chip_users` users; by heads (`heads`) its block's (dsv41_kv_book_at), whose users are the streams of the block's
// `home_chips` chips, a chip's run of `run_users` users one, held by its first.
struct Dsv41ArrivalPool {
    bool heads;
    uint32_t chip_users, home_chips, run_users;
    constexpr uint32_t chip_streams() const {
        return chip_users - (run_users - 1u);
    }
    constexpr uint32_t users() const {
        return heads ? home_chips * chip_streams() : chip_users;
    }
    constexpr uint32_t pool(uint32_t chip) const {
        return heads ? chip / TT_DSV41_BLOCK_CHIPS : chip;
    }
    // Chip `chip`'s user `user`, a run's first or a user past its chip's run, among the pool's users.
    constexpr uint32_t user(uint32_t chip, uint32_t user) const {
        const uint32_t stream = user < run_users ? 0u : user - (run_users - 1u);
        return heads ? chip % TT_DSV41_BLOCK_CHIPS * chip_streams() + stream : user;
    }
};
static_assert(
    Dsv41ArrivalPool{false, 2u, 32u, 1u}.users() == 2u && Dsv41ArrivalPool{false, 2u, 32u, 1u}.pool(17u) == 17u &&
        Dsv41ArrivalPool{false, 2u, 32u, 1u}.user(17u, 1u) == 1u && Dsv41ArrivalPool{true, 2u, 4u, 2u}.users() == 4u &&
        Dsv41ArrivalPool{true, 2u, 4u, 2u}.pool(3u) == 0u && Dsv41ArrivalPool{true, 2u, 4u, 2u}.user(3u, 0u) == 3u &&
        Dsv41ArrivalPool{true, 2u, 4u, 1u}.users() == 8u && Dsv41ArrivalPool{true, 2u, 4u, 1u}.user(3u, 1u) == 7u,
    "a pool's users: a chip's, and by heads the block's home chips' streams, 4 pairs or 8 users at 4 homes");

// The pool's part of an arrival's rule (dsv41_arrival_refusal): why a main KV pool does not hold its user `user` at
// `context` beside the pool's other users, `contexts` a user each (a chip's, by heads its block's:
// Dsv41ArrivalPool), `user`'s its seat's while it holds no state, every user's pages allotted `reach` positions on,
// to `most` at most (the line's --carry-reach and --carry-context, as a lay allots them).
std::string dsv41_arrival_pool_refusal(uint32_t sources, uint32_t user, uint32_t context,
                                       std::vector<uint32_t> contexts, uint32_t reach, uint32_t most) {
    contexts.at(user) = std::max(contexts.at(user), context);
    for (uint32_t &held : contexts) {
        held = dsv41_reached_context(held, reach, most);
    }
    return dsv41_kv_pool_refusal(contexts, sources);
}

// Why a line whose turns are carried `reach` positions, to context `most` at most (--carry-context), takes no state
// of `positions` ids: its user would stand at that context or past it, where the line serves no room. Empty where it
// takes one, and on a line with no reach.
std::string dsv41_arrival_past(uint32_t positions, uint32_t reach, uint32_t most) {
    const uint32_t context = positions - 1u;
    return reach != 0u && context >= most
               ? "its user (context " + std::to_string(context) + ") is past the line's --carry-context " +
                     std::to_string(most) + ", which no turn is carried past"
               : "";
}

// Why a served launch of `rows` rows a user, its deal holding `deal_steps` steps, takes no state of `positions` ids
// for its chip's user `user`, by a rule the state does not keep before any launch, with counts; empty where it takes
// one. The looped launch's rule (dsv41_loop_refusal) of a user asked one token, the least a request asks, at each of
// `sources` sources; its own page table (dsv41_kv_table_refusal), its pages allotted `reach` positions on, to `most`
// at most (dsv41_reached_context); and its chip's main KV pool (dsv41_arrival_pool_refusal).
std::string dsv41_arrival_refusal(uint32_t sources, uint32_t rows, uint32_t deal_steps, uint32_t user,
                                  uint32_t positions, std::vector<uint32_t> contexts, uint32_t reach, uint32_t most) {
    const uint32_t context = positions - 1u;
    const std::string who = "its user (context " + std::to_string(context) + ")";
    const std::string loop = dsv41_loop_refusal(who, context, sources, dsv41_asked_reach(1u, rows), rows, deal_steps);
    if (!loop.empty()) {
        return loop;
    }
    const std::string table = dsv41_kv_table_refusal(who, dsv41_reached_context(context, reach, most), sources);
    if (!table.empty()) {
        return table;
    }
    return dsv41_arrival_pool_refusal(sources, user, context, std::move(contexts), reach, most);
}

// The contexts a main KV pool must hold beside a state that arrives for `table`'s entry `entry`, a user each
// of its pool's (`pool`: its chip's users, by heads its block's streams): an empty seat's (dsv41_empty_context, what
// a served line lays a user with no state at), and of the table's other entries on the pool the state each holds,
// `held`(at) its ids, 0 for none. A state that leaves its user leaves an empty seat, which no state is shorter than.
std::vector<uint32_t> dsv41_arrival_contexts(const std::vector<Dsv41StateEntry> &table, size_t entry,
                                             const Dsv41ArrivalPool &pool, const std::function<size_t(size_t)> &held) {
    const uint32_t drawn = pool.pool(table.at(entry).chip);
    std::vector<uint32_t> contexts(pool.users(), dsv41_empty_context);
    for (size_t at = 0; at < table.size(); ++at) {
        const size_t ids = pool.pool(table[at].chip) == drawn && at != entry ? held(at) : 0u;
        if (ids == 0) {
            continue;
        }
        contexts.at(pool.user(table[at].chip, table[at].user)) = std::max(dsv41_empty_context, uint32_t(ids - 1u));
    }
    return contexts;
}

// The most tokens of a launch's `verifies` a served launch takes of a state's user at `context`, from its state on:
// the looped launch's rule of a user asked that many. What a request may ask of it.
uint32_t dsv41_asked_room(uint32_t context, uint32_t sources, uint32_t rows, uint32_t deal_steps, uint32_t verifies) {
    uint32_t tokens = 0;
    while (tokens < verifies &&
           dsv41_loop_refusal("", context, sources, dsv41_asked_reach(tokens + 1u, rows), rows, deal_steps).empty()) {
        ++tokens;
    }
    return tokens;
}

// The most tokens a turn takes of a state's user at `context`, from its state on, where a turn may be carried `most`
// tokens: those, where a launch takes a token of it. Every launch of the turn is laid by its own position: a user
// unscanned at a source stops at its launch's edge and the relay lays it scanned there (dsv41_unscanned_edge).
uint32_t dsv41_turn_room(uint32_t context, uint32_t sources, uint32_t rows, uint32_t deal_steps, uint32_t most) {
    return dsv41_asked_room(context, sources, rows, deal_steps, 1u) ? most : 0u;
}

// The step bench's line as the seam: its states are the line's table's entries (--state's one, or --states'), the
// launch's users laid from a state. An `@handoff:NONCE` entry's state arrives (Dsv41Arrivals) under its nonce, the
// entries' rooms in the table's order.
class Dsv41BenchSeam final : public Dsv41GalaxySeam {
  public:
    explicit Dsv41BenchSeam(const Dsv41StepOptions &line)
        : line_(line), table_(dsv41_state_table(line)), sources_(dsv41_handoff_state_shape().sources) {
        const Dsv41HeadOptions &head = line.head;
        if (head.control) {
            throw std::invalid_argument("dsv41 galaxy: --control is the step bench's alone: a served launch runs on "
                                        "decode's image, never on the control image");
        }
        if (head.state_sampling) {
            throw std::invalid_argument("dsv41 galaxy: --state-temperature and --state-seed are the step bench's "
                                        "alone: a served launch samples by its request, and its check launch would "
                                        "run at the flags' sampling");
        }
        if (head.state_ask) {
            throw std::invalid_argument("dsv41 galaxy: --state-limit and --state-stop are the step bench's alone: a "
                                        "served launch's request lines are its requests'");
        }
        if (head.state_edits) {
            throw std::invalid_argument("dsv41 galaxy: --state-ban, --state-force and --state-near are the step "
                                        "bench's alone: a served launch's edits are its requests', its near ties "
                                        "the server's --near-gap's");
        }
        if (head.state_forced) {
            throw std::invalid_argument("dsv41 galaxy: --state-forced is the step bench's alone: a served launch "
                                        "forces its requests' tails");
        }
        if (head.filters) {
            throw std::invalid_argument("dsv41 galaxy: --head-filters is the step bench's alone: a served launch's "
                                        "top_k and top_p are its requests'");
        }
        if (head.carry_fresh) {
            throw std::invalid_argument("dsv41 galaxy: --carry-fresh is the step bench's alone: a served launch's "
                                        "users are laid fresh by its relay, from its table's states");
        }
        if (head.steps_delta) {
            throw std::invalid_argument("dsv41 galaxy: --steps-delta is the step bench's alone: a served launch's "
                                        "returning user is its hand-off's, by the record's cached positions");
        }
        if (!head.steps_cut.empty()) {
            throw std::invalid_argument("dsv41 galaxy: --steps-cut is the step bench's alone: a served lay is cut by "
                                        "its device, for a prompt that waits (dsv41-serve's --cut-least)");
        }
        const std::string carried = dsv41_carry_refusal(line.carry_reach, line.carry_context);
        if (!carried.empty()) {
            throw std::invalid_argument("dsv41 galaxy: " + carried);
        }
        // A served launch's verify is the line's --layers passes (--loaded-slots).
        if (!dsv41_filter_rounds_fit(line.layers)) {
            throw std::invalid_argument(dsv41_galaxy_rounds_unfit(line.layers) +
                                        ": a served request may ask a top_k or a top_p, so the line is refused");
        }
        if (!line.slots || line.loaded.empty() || table_.empty() || !line.start || !line.end || !head.on ||
            head.steps == 0 || !head.steps_free || !head.steps_draft || !line.rings || line.user_rows == 0) {
            throw std::invalid_argument(
                "dsv41 galaxy: the served launch's line is the step bench's free looped launch on a load's slots: "
                "--loaded-slots, --state or --states, --start, --end, --head, --steps S, --steps-draft, --rings, "
                "--steps-end FILE and --steps-free");
        }
        // An arriving state is held to its chip's main KV pool alone (dsv41_arrival_refusal).
        if (!dsv41_index_pool_follows(line.users / line.user_rows, sources_, deal_steps(), line.user_rows,
                                      line.unrouted && (line.levers & TT_DSV41_UNROUTED_HEADS) != 0u)) {
            throw std::invalid_argument(
                "dsv41 galaxy: at " + std::to_string(line.users / line.user_rows) + " users a chip of " +
                std::to_string(sources_) + " sources and a deal of " + std::to_string(deal_steps()) +
                " steps, a block's index K pool is not held by its chips' main KV pools: an arriving state would "
                "need that pool's own rule");
        }
        std::vector<uint64_t> expected;
        for (const Dsv41StateEntry &entry : table_) {
            // A slot is a user of a chip that homes rows, and of a run its first.
            const std::string misplaced = dsv41_entry_misplaced(
                entry.chip, entry.user, dsv41_homes_chips(line.homes, line.chips), line.users / line.user_rows);
            if (!misplaced.empty()) {
                throw std::invalid_argument("dsv41 galaxy: the table's entry " + entry.directory + " is " + misplaced);
            }
            if (entry.chip < line.run_chips && entry.user != 0u && entry.user < line.run_users) {
                throw std::invalid_argument("dsv41 galaxy: the table's entry " + entry.directory + " is chip " +
                                            std::to_string(entry.chip) + "'s user " + std::to_string(entry.user) +
                                            ", a run's later user: a slot is its run's first");
            }
            rooms_.push_back(dsv41_state_arrives(entry) ? int32_t(expected.size()) : -1);
            if (dsv41_state_arrives(entry)) {
                room_entries_.push_back(size_t(&entry - table_.data()));
                expected.push_back(dsv41_state_nonce(entry));
            }
        }
        // --arrive-waiting's rooms, behind the seats' own.
        const size_t seats = expected.size();
        for (size_t at = 0; !line.arrive_waiting.empty() && at <= line.arrive_waiting.size();) {
            const size_t end = std::min(line.arrive_waiting.find(',', at), line.arrive_waiting.size());
            expected.push_back(dsv41_nonce_of(std::string_view(line.arrive_waiting).substr(at, end - at)));
            at = end + 1;
        }
        const size_t flags = !line.arrive_listen.empty() + !line.arrive_secret.empty() + !line.arrive_limits.empty();
        if (flags != (expected.empty() ? 0u : 3u)) {
            throw std::invalid_argument("dsv41 galaxy: a table with " + std::string(dsv41_state_arriving) +
                                        "NONCE entries takes --arrive-listen 127.0.0.1:PORT, --arrive-secret FILE "
                                        "and --arrive-limits FILE, all three, and a table with none takes none");
        }
        if (!expected.empty()) {
            arrivals_ = std::make_unique<Dsv41Arrivals>(
                expected, seats, line,
                [this](size_t seat, uint32_t positions) { return arrival_refusal(room_entries_.at(seat), positions); },
                [this](size_t seat) { return offered(room_entries_.at(seat)); }, STDERR_FILENO);
        }
    }

    Dsv41GalaxyBounds bounds() const override {
        const uint32_t forced = dsv41_galaxy_forced_most(line_.head.steps, accept_rows());
        return {dsv41_home_streams(dsv41_homes_chips(line_.homes, line_.chips), line_.users / line_.user_rows,
                                   line_.run_users, line_.run_chips),
                uint32_t(table_.size()),
                line_.head.steps,
                accept_rows(),
                TT_DSV41_RING_TOKENS,
                TT_DSV41_GROUP_ENTRIES,
                TT_DSV41_REQUEST_STOPS,
                line_.carry_reach != 0u ? line_.carry_context : dsv41_model_context,
                line_.carry_reach,
                forced,
                line_.head.launch_lays > 1u,
                line_.arrive_images,
                turns() ? dsv41_turn_most : 0u};
    }

    void open() override {
        ids_.clear();
        tail_counts_.clear();
        for (const Dsv41StateEntry &entry : table_) {
            // An arriving entry's ids are its room's.
            const std::vector<uint32_t> tokens =
                dsv41_state_arrives(entry) ? std::vector<uint32_t>{} : dsv41_state_tokens(entry.directory);
            ids_.emplace_back(tokens.begin(), tokens.end());
            tail_counts_.push_back(dsv41_state_arrives(entry) ? 0u : dsv41_state_tail_rows(entry.directory));
        }
        opened_ = true;
    }

    size_t states() const override {
        return ids_.size();
    }

    const std::vector<int32_t> &state_ids(size_t state) const override {
        const int32_t room = rooms_.at(state);
        return room < 0 ? ids_.at(state) : arrivals_->rooms().ids(size_t(room));
    }

    // The launch's rule of a held state's user asked one token, the least a request asks: its rows within the
    // groups the lay's deal holds for it, or the group it is unscanned in (what a lay throws on for a state's user).
    // A state whose step's token is an image's word runs its rows on its first tail row (Dsv41UserState tail_rows,
    // dsv41_state_row_token): one that brings none is laid by no lay.
    std::string refusal(size_t state) const override {
        if (state_ids(state).empty()) {
            return "";
        }
        if (dsv41_image_word_is(state_ids(state).back()) && rows_of(state) == 0u) {
            return "its step's token is an image's word and it brings no tail row of it";
        }
        const int32_t room = rooms_.at(state);
        if (room >= 0 && stale_[state] != 0u && stale_[state] == arrivals_->rooms().arrival(size_t(room))) {
            return "its state is a turn's and its user was rolled back onto it: the caches the turn's pass made "
                   "there do not stand";
        }
        return limit_refusal(state, context_of(state) + 1u);
    }

    // A state's tail rows, which its lay stages at its user's staged ids (dsv41_write_tail_rows), on any line: the
    // decode images all take a staged id's row (the pairs' too). None of a tail its launches would stop inside of its
    // image words: a stop's token is an edit's, no staged id (dsv41_galaxy_stop_request), and a launch stops its user
    // at its edge (dsv41_galaxy_edge_takes). The in-place prefill's states end on a multiple of 4, and an edge is 4
    // past one at the least (tested): none of its states with rows is refused so.
    uint32_t tail_rows(size_t state) const override {
        const uint32_t rows = rows_of(state);
        const uint32_t context = rows != 0u ? context_of(state) : 0u;
        return rows != 0u && dsv41_galaxy_edge_takes(rows, dsv41_image_word_is(state_ids(state).back()), context,
                                                     dsv41_unscanned_edge(context, sources_))
                   ? rows
                   : 0u;
    }

    // Under --carry-reach a turn is carried: its room is the turn's, the reach at most.
    uint32_t room(size_t state) const override {
        if (line_.carry_reach != 0) {
            return dsv41_turn_room(context_of(state), sources_, run_rows(state), deal_steps(), line_.carry_reach);
        }
        return dsv41_asked_room(context_of(state), sources_, run_rows(state), deal_steps(), line_.head.steps / 2u);
    }

    // An arriving entry's room is free for its nonce's next state; a directory's state stays.
    bool give_back(size_t state) override {
        const int32_t room = rooms_.at(state);
        if (room >= 0) {
            arrivals_->give_back(size_t(room));
        }
        return room >= 0;
    }

    // A turn: the room's state is the one a maker gives the prompt, its
    // first ids to where that state ends (dsv41_turn_chips), which the launches' next relay makes by a pass on the
    // room's block's chips; the device forces the prompt's other ids as that state's tail. The room is the turn's
    // home's, and no room of the block holds a state at its seat. A session a room of the block keeps past its
    // seat gives its pages up at the turn's relay (dsv41_parked_leave). One turn at a time: the next waits for
    // this one's pass.
    std::string turn(uint64_t nonce, const int32_t *ids, size_t count) override {
        const std::lock_guard<std::mutex> lock(turn_mutex_);
        const auto named = std::find_if(table_.begin(), table_.end(), [&](const Dsv41StateEntry &entry) {
            return dsv41_state_arrives(entry) && dsv41_state_nonce(entry) == nonce;
        });
        if (!turns() || !step_ || named == table_.end()) {
            return "the line lays no turn (--pairs, --carry-reach, --launch-lays 2 or more, arriving entries), has "
                   "laid no launch yet, or no room expects nonce " +
                   std::to_string(nonce);
        }
        if (turn_) {
            return "a turn made before it has not run its pass";
        }
        std::vector<bool> taken(step_->chips.size(), false);
        for (size_t entry = 0; entry < table_.size(); ++entry) {
            taken[table_[entry].chip] = taken[table_[entry].chip] || !state_ids(entry).empty();
        }
        const uint32_t block = step_->places[named->chip] / TT_DSV41_BLOCK_CHIPS, asked = uint32_t(count);
        const std::string refusal = dsv41_turn_refusal(*step_, line_.users, block, ids, asked, taken);
        if (!refusal.empty()) {
            return refusal;
        }
        const Dsv41TurnChips chips = dsv41_turn_chips(*step_, block, ids, asked);
        if (chips.home != named->chip || named->user != 0u) {
            return "its room is chip " + std::to_string(named->chip) + "'s user " + std::to_string(named->user) +
                   " and the turn's home, where its state of " + std::to_string(chips.positions) +
                   " positions ends, is chip " + std::to_string(chips.home) + "'s first";
        }
        const std::string unmade = arrivals_->make(nonce, ids, chips.positions + 1u);
        if (!unmade.empty()) {
            return unmade;
        }
        turn_ = Turn{size_t(named - table_.begin()), {block, std::vector<int32_t>(ids, ids + count)}, false};
        stale_[turn_->entry] = 0u;
        return "";
    }
    bool arrived_under(size_t state, uint64_t nonce) const override {
        const int32_t room = rooms_.at(state);
        return room >= 0 && arrivals_->rooms().under(size_t(room), nonce);
    }

    bool returns(size_t state) const override {
        const int32_t room = rooms_.at(state);
        return room >= 0 && keeps() && arrivals_->rooms().kept(size_t(room)) != 0u;
    }

    // An arriving first entry's room counts no arrival a lay lays (a state the launch's rule refuses is none).
    bool first_awaited() const override {
        const int32_t room = rooms_.front();
        return room >= 0 && (!refusal(0u).empty() || arrivals_->rooms().arrival(size_t(room)) == 0u);
    }

    bool waits(const int32_t *ids, size_t count, const Dsv41Room &room, size_t max_tail) const override {
        return arrivals_ && arrivals_->rooms().waits(ids, count, room, max_tail);
    }

    void on_offer(std::function<bool(size_t state)> vacate) override {
        const std::lock_guard<std::mutex> lock(offer_mutex_);
        vacate_ = std::move(vacate);
    }

    void lay(const std::function<void(Dsv41GalaxyLaunches &)> &serve) override {
        bool served = false;
        // The hooks are the bench's for this lay alone.
        struct Hooked {
            ~Hooked() {
                dsv41_step_serve({});
                dsv41_step_arrive({});
            }
        } hooked;
        // A state the launch's rule refuses has not arrived to a lay. A session is kept past its state (a room's,
        // counted from 1) where a turn is carried and a chip holds one user, or one pair: beside another
        // user of its chip's own pool, a session that stands at its seat with no state would hold pages that nothing
        // gives back yet. A pair's by heads is parked at its leave, where the books give its pages up at need.
        const bool keeps = this->keeps();
        const auto seat = [&](size_t entry) { return size_t(rooms_.at(entry)); };
        dsv41_step_arrive(
            {[&](size_t entry) { return arrivals_->rooms().state(seat(entry)); },
             [&](size_t entry) {
                 return refusal(entry).empty() && !turn_unpassed(entry) ? arrivals_->rooms().arrival(seat(entry))
                                                                        : uint64_t(0);
             },
             [&, keeps](size_t entry) { return keeps ? arrivals_->rooms().kept(seat(entry)) : 0u; },
             [&](size_t entry, uint32_t kept, Dsv41UserState base) {
                 return arrivals_->rooms().state(seat(entry), kept, std::move(base));
             },
             [&, keeps](size_t entry) { return keeps ? size_t(arrivals_->rooms().room(seat(entry)) + 1) : size_t(0); },
             [&, keeps](size_t session, size_t entry) {
                 return keeps && arrivals_->rooms().keeps(session - 1u, seat(entry));
             },
             [&, keeps](size_t entry) {
                 if (keeps) {
                     arrivals_->laid(seat(entry));
                 }
             },
             [&](size_t session, size_t entry) { arrivals_->gone(session - 1u, seat(entry)); }});
        dsv41_step_serve([&](const Dsv41ServedLay &laid) {
            // A turn is made on the planned step's blocks, while this lay's launches stand to run its pass.
            struct Planned {
                Dsv41BenchSeam &seam;
                ~Planned() {
                    seam.plan(nullptr);
                }
            } planned{*this};
            plan(&laid.step);
            std::string blocks;
            for (size_t place = 0; turns() && place < laid.step.chips.size(); ++place) {
                blocks += (place == 0u                          ? ""
                           : place % TT_DSV41_BLOCK_CHIPS == 0u ? " "
                                                                : ":") +
                          std::to_string(laid.step.block_chips[place]);
            }
            if (turns()) {
                std::printf("dsv41 galaxy: a turn's blocks, each block's chips in its places' order (the kit's "
                            "POD_TURN_BLOCKS): %s\n",
                            blocks.c_str());
            }
            Dsv41BenchLaunches launches(
                laid, table_.size(), [this](size_t state, uint32_t limit) { return limit_refusal(state, limit); },
                {[this] { return turn_taken(); }, [this] { turn_passed(); },
                 [this](size_t slot) { stale_[slot] = arrivals_->rooms().arrival(size_t(rooms_.at(slot))); }});
            served = true;
            serve(launches);
        });
        run_dsv41_step_bench(line_);
        if (!served) {
            throw std::runtime_error("dsv41 galaxy: the bench's line ended without its free looped launch");
        }
    }

  private:
    // Whether the line lays turns (dsv41_turn_refusal's launch): its rooms arrive, and its launch is routed pairs
    // that carries its turns and is held between its lays.
    bool turns() const {
        return arrivals_ && line_.pairs && line_.users == TT_DSV41_TURN_ROWS && line_.carry_reach != 0u &&
               line_.head.launch_lays > 1u;
    }
    // The planned step of the lay whose launches stand, none between lays; a turn made and not passed goes with
    // the lay it was made for.
    void plan(const Dsv41Step *step) {
        const std::lock_guard<std::mutex> lock(turn_mutex_);
        step_ = step;
        turn_.reset();
    }
    // The turn made since the launches last took one (Dsv41SeamTurns' take), and its pass's end (passed).
    std::optional<Dsv41SeamTurn> turn_taken() {
        const std::lock_guard<std::mutex> lock(turn_mutex_);
        if (!turn_ || turn_->taken) {
            return std::nullopt;
        }
        turn_->taken = true;
        return turn_->turn;
    }
    void turn_passed() {
        const std::lock_guard<std::mutex> lock(turn_mutex_);
        turn_.reset();
    }
    // Whether the table's entry `entry` is the home of a turn whose pass has not run: its state is no lay's yet.
    bool turn_unpassed(size_t entry) const {
        const std::lock_guard<std::mutex> lock(turn_mutex_);
        return turn_ && turn_->entry == entry;
    }

    // An offer under the nonce of the table's entry `entry` while its room holds a state, on the receiver's thread:
    // the device's word (on_offer), and with no device the state stays.
    bool offered(size_t entry) {
        const std::lock_guard<std::mutex> lock(offer_mutex_);
        return vacate_ && vacate_(entry);
    }

    // What the line takes no state for at its arrival for the table's entry `entry` (dsv41_arrival_refusal), on the
    // receiver's thread, beside its chip's other users as the pool must hold them (dsv41_arrival_contexts).
    std::string arrival_refusal(size_t entry, uint32_t positions) const {
        if (!opened_) {
            return "the line has not read its table's directories yet: offer the state again";
        }
        const std::string past = dsv41_arrival_past(positions, line_.carry_reach, line_.carry_context);
        if (!past.empty()) {
            return past;
        }
        const Dsv41ArrivalPool pool = this->pool();
        return dsv41_arrival_refusal(
            sources_, run_rows(entry), deal_steps(), pool.user(table_[entry].chip, table_[entry].user), positions,
            dsv41_arrival_contexts(table_, entry, pool, [&](size_t at) { return state_ids(at).size(); }),
            line_.carry_reach, line_.carry_context);
    }

    // The line's levers: the farm's pairs or a routed launch's (--pairs), and attention by heads, under which a
    // block's main KV is one pool.
    bool pairs() const {
        const uint32_t levers = TT_DSV41_UNROUTED_FARM | TT_DSV41_UNROUTED_PAIRS;
        return line_.pairs || (line_.unrouted && (line_.levers & levers) == levers);
    }
    bool heads() const {
        return line_.unrouted && (line_.levers & TT_DSV41_UNROUTED_HEADS) != 0u;
    }
    Dsv41ArrivalPool pool() const {
        return {heads(), line_.users / line_.user_rows, uint32_t(dsv41_homes_chips(line_.homes, line_.chips)),
                line_.run_users};
    }
    // The rows the table's entry `entry`'s stream runs a step, its run's users' together, and the rows of them an
    // accept commits at most.
    uint32_t run_rows(size_t entry) const {
        return (table_.at(entry).chip < line_.run_chips ? line_.run_users : 1u) * line_.user_rows;
    }
    uint32_t accept_rows() const {
        return dsv41_stream_accept_rows(pairs(), line_.user_rows);
    }

    // The steps the line's deal holds.
    uint32_t deal_steps() const {
        return dsv41_deal_steps_of(line_.deal_steps, line_.head.steps);
    }

    // A held state's user's context: its position before a launch's rows.
    uint32_t context_of(size_t state) const {
        return uint32_t(state_ids(state).size() - 1u);
    }
    // The tail rows a held state brings: an arriving state's its record's (Dsv41StateRooms tail_rows), a directory's
    // its file's (dsv41_state_tail_rows).
    uint32_t rows_of(size_t state) const {
        const int32_t room = rooms_.at(state);
        return room < 0 ? tail_counts_.at(state) : arrivals_->rooms().tail_rows(size_t(room));
    }

    // Whether a session is kept past its state (lay).
    bool keeps() const {
        const bool pair = pairs() && line_.users == 2u * line_.user_rows;
        return line_.carry_reach != 0u && (line_.users == line_.user_rows || pair);
    }

    // Why the launch takes no request line of a held state's user whose reply's last token lies at `limit`
    // (dsv41_loop_refusal of a user asked the tokens from its context to there). Under --carry-reach the request
    // line is a carried turn's, held to the turn's room from its state on.
    std::string limit_refusal(size_t state, uint32_t limit) const {
        const Dsv41StateEntry &entry = table_.at(state);
        const uint32_t context = context_of(state);
        if (line_.carry_reach != 0) {
            const uint32_t most = room(state);
            return limit - context <= most
                       ? ""
                       : "chip " + std::to_string(entry.chip) + "'s user " + std::to_string(entry.user) + " (context " +
                             std::to_string(context) + ") is asked " + std::to_string(limit - context) +
                             " tokens of a carried turn, and its state takes " + std::to_string(most);
        }
        return dsv41_loop_refusal("chip " + std::to_string(entry.chip) + "'s user " + std::to_string(entry.user) +
                                      " (context " + std::to_string(context) + ")",
                                  context, sources_, dsv41_asked_reach(limit - context, run_rows(state)),
                                  run_rows(state), deal_steps());
    }

    const Dsv41StepOptions line_;
    const std::vector<Dsv41StateEntry> table_;
    // The sources of a state's user, the hand-off's shape's: the model's, which a served launch's whole step runs.
    const uint32_t sources_;
    std::vector<std::vector<int32_t>> ids_;
    // A directory's state's tail rows, by entry (an arriving entry's 0: its room says them).
    std::vector<uint32_t> tail_counts_;
    // Whether open() has read the directories' ids, which an arrival's rule reads from the receiver's thread.
    std::atomic<bool> opened_{false};
    // An entry's room among the arriving ones; -1: its state is its directory's. And a room's entry.
    std::vector<int32_t> rooms_;
    std::vector<size_t> room_entries_;
    // The device's word for an offer under a held state's nonce; empty with no device.
    std::mutex offer_mutex_;
    std::function<bool(size_t state)> vacate_;
    std::unique_ptr<Dsv41Arrivals> arrivals_;
    // The turn made and not yet passed: its home's entry, and whether the launches took it. Under the mutex with
    // the planned step.
    struct Turn {
        size_t entry;
        Dsv41SeamTurn turn;
        bool taken;
    };
    mutable std::mutex turn_mutex_;
    const Dsv41Step *step_ = nullptr;
    std::optional<Turn> turn_;
    // By entry: the arrival of a turn's state its user was rolled back onto (refusal); 0: none.
    std::vector<std::atomic<uint64_t>> stale_ = std::vector<std::atomic<uint64_t>>(table_.size());
};

// An arrival's rule held to a served line's books (tt-lab dsv41-step-bench --test), on the host, under the served
// hook, at `chip_rows` rows a chip under a reach: a table of arriving entries, every user of block 0's chips,
// through a hook of states that hold ids alone (the books read a user's context and nothing else of it), the books
// begun on empty seats (dsv41_empty_context). Every user of the block arrives at the most ids the offer's rule
// takes (dsv41_arrival_contexts, dsv41_arrival_refusal), its page table's bound, an id more refused by the table's
// name, and both books seat them all at once. A user's page table is no bound of a book's, so the pool's part of
// the rule (dsv41_arrival_pool_refusal) is held to the books past it. On each chip its last user's state arrives at
// the most ids the pool's part takes beside the chip's empty seats and the books seat it; a main KV page's entries
// more at every source is refused by the pool's name and, laid with the rule passed by, meets the book's throw at
// its draw. Then beside the first user's short state the pool's part takes no more ids for the last user than
// beside its empty seat, so the first user's state leaves and its user is laid empty again on a pool that holds it.
// With every chip of the block at its pool's brink the block's index K book has seated every user within the bound
// a line is held to at the seam's start (dsv41_index_pool_follows). A context at a pool's brink passes the model's
// at these users a chip: the rule and the books are arithmetic on a context. The bench's table and hooks as they
// were after it.
static void dsv41_arrival_books_test(const Dsv41Step &step, uint32_t chip_rows) {
    constexpr uint32_t reach = 4u * TT_DSV41_KV_PAGE_ENTRIES, short_ids = 1025u, past_ids = 1u << 26;
    const uint32_t chip_users = chip_rows / dsv41_user_rows;
    const std::vector<Dsv41StateEntry> table_before = dsv41_bench_state_table;
    const std::vector<Dsv41BenchState> states_before = dsv41_bench_states;
    const std::vector<uint64_t> arrivals_before = dsv41_bench_state_arrivals;
    const auto at_before = dsv41_bench_state_at;
    const uint32_t rows_before = dsv41_bench_state_rows;
    const bool had_state = dsv41_bench_state != nullptr;
    const Dsv41HeadOptions head = dsv41_bench_head;
    std::vector<Dsv41StateEntry> table;
    for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * chip_users; ++i) {
        table.push_back(
            {uint32_t(step.block_chips[i / chip_users]), i % chip_users, "@handoff:" + std::to_string(i + 1u)});
    }
    // The ids each entry's state holds, 0 for none, and which of its room's states that is.
    std::vector<uint32_t> ids(table.size(), 0u);
    std::vector<uint64_t> arrival(table.size(), 0u);
    uint64_t arrivals = 0;
    dsv41_bench_state_table = table;
    dsv41_bench_states.clear();
    dsv41_bench_state_arrivals.assign(table.size(), 0u);
    dsv41_bench_state_rows = chip_rows;
    dsv41_step_arrive({[&](size_t entry) {
                           return std::optional<Dsv41UserState>(
                               Dsv41UserState{std::vector<uint32_t>(ids[entry], 31u), {}, {}, {}, {}, {}, {}});
                       },
                       [&](size_t entry) { return arrival[entry]; }});
    dsv41_step_serve([](const Dsv41ServedLay &) {});
    dsv41_bench_schedule(1u, 3u, 2u);
    dsv41_run_users = 1u;
    dsv41_bench_head.steps = 26u;
    dsv41_bench_head.steps_carry = false;
    dsv41_allot_reach = reach;
    const uint32_t sources = dsv41_bench_sources, rows = dsv41_user_rows, deal_steps = dsv41_deal_steps();
    const auto beside = [&](size_t entry) {
        return dsv41_arrival_contexts(table, entry, {false, chip_users, TT_DSV41_BLOCK_CHIPS, 1u},
                                      [&](size_t at) { return size_t(ids[at]); });
    };
    // The offer's rule, and its pool's part.
    const auto offer = [&](size_t entry, uint32_t positions) {
        return dsv41_arrival_refusal(sources, rows, deal_steps, table[entry].user, positions, beside(entry), reach,
                                     dsv41_model_context);
    };
    const auto rule = [&](size_t entry, uint32_t positions) {
        return dsv41_arrival_pool_refusal(sources, table[entry].user, positions - 1u, beside(entry), reach,
                                          dsv41_model_context);
    };
    // The most ids `asked` takes for an entry, its answer monotone in a scanned context.
    const auto most = [&](const auto &asked, size_t entry) {
        uint32_t taken = short_ids, refused = past_ids;
        while (refused - taken > 1u) {
            const uint32_t middle = taken + (refused - taken) / 2u;
            (asked(entry, middle).empty() ? taken : refused) = middle;
        }
        return taken;
    };
    // An entry's state of `positions` ids arrives, or with 0 leaves, and a relay's books seat its user again: the
    // books' throw, or nothing where it is seated.
    const auto seat = [&](size_t entry, uint32_t positions) -> std::string {
        ids[entry] = positions;
        arrival[entry] = positions ? ++arrivals : 0u;
        try {
            dsv41_books_reseat(step, chip_rows, dsv41_read_states());
        } catch (const std::runtime_error &thrown) {
            return thrown.what();
        }
        return dsv41_books_sound() ? "" : "a page of a book is held twice or by none";
    };
    const std::string pool = "over the chip's pool of " + std::to_string(dsv41_kv_pool());
    const std::string paged = "over a user's page table of " + std::to_string(TT_DSV41_KV_PAGES);
    const auto pool_held = [&](size_t entry) {
        const Dsv41PageBook &book = dsv41_kv_books.at(dsv41_kv_book_at(table[entry].chip));
        return uint32_t(book.taken.size()) - dsv41_book_free(book);
    };
    const auto index_held = [&] {
        return dsv41_index_books.empty() ? 0u : dsv41_index_pool() - dsv41_book_free(dsv41_index_books.at(0));
    };
    std::string wrong;
    uint32_t tabled = 0, tabled_pool = 0, tabled_index = 0, fullest = 0, longest = 0;
    const auto block_at_tables = [&]() -> std::string {
        for (size_t entry = 0; entry < table.size(); ++entry) {
            tabled = most(offer, entry);
            const bool bound = offer(entry, tabled + 1u).find(paged) != std::string::npos;
            const std::string seated = seat(entry, tabled);
            if (!bound || !seated.empty()) {
                return "the books do not seat every user of a block at the most ids the offer takes, or an id more "
                       "is not refused by its page table's name: " +
                       seated;
            }
        }
        tabled_pool = pool_held(table.size() - 1u);
        tabled_index = index_held();
        for (size_t entry = 0; entry < table.size(); ++entry) {
            if (!seat(entry, 0u).empty()) {
                return "the books do not seat a user laid empty again when its state at its page table's bound left";
            }
        }
        return "";
    };
    const auto chip_at_brink = [&](uint32_t place) -> std::string {
        const size_t first = size_t(place) * chip_users, last = first + chip_users - 1u;
        const uint32_t brink = most(rule, last), over = brink + 2u * TT_DSV41_KV_PAGE_ENTRIES;
        if (!offer(last, short_ids).empty() || rule(last, past_ids).find(pool) == std::string::npos) {
            return "a short state is refused beside its chip's empty seats, or one of 2^26 ids is not refused by the "
                   "pool";
        }
        const std::string seated = seat(last, brink);
        if (!seated.empty()) {
            return "the books do not seat the most ids the rule takes beside the chip's empty seats: " + seated;
        }
        if (rule(last, over).find(pool) == std::string::npos ||
            seat(last, over).find("'s main KV draws ") == std::string::npos) {
            return "a main KV page more at every source is not refused by the pool's name, or the books seat it";
        }
        if (!seat(last, 0u).empty() || !seat(first, short_ids).empty()) {
            return "the books do not seat a user whose state left, or a short state";
        }
        const uint32_t shared = most(rule, last);
        if (shared > brink) {
            return "beside a short state the rule takes more ids than beside that user's empty seat";
        }
        const std::string again = seat(last, shared), left = seat(first, 0u);
        if (!again.empty() || !left.empty()) {
            return "the pool at its brink does not hold a user laid empty again when its short state left: " + again +
                   left;
        }
        fullest = std::max(fullest, pool_held(last));
        longest = std::max(longest, brink);
        return "";
    };
    try {
        (void)dsv41_read_states();
        dsv41_books_begin(step, chip_rows);
        wrong = block_at_tables();
        for (uint32_t place = 0; wrong.empty() && place < TT_DSV41_BLOCK_CHIPS; ++place) {
            wrong = chip_at_brink(place);
        }
    } catch (const std::runtime_error &thrown) {
        wrong = thrown.what();
    }
    const uint64_t shards = uint64_t(TT_DSV41_BLOCK_CHIPS) * chip_users * sources;
    const uint64_t bound = dsv41_index_bound(shards, dsv41_bench_heads());
    const uint32_t brink_index = index_held();
    const bool follows = dsv41_index_pool_follows(chip_users, sources, deal_steps, rows, dsv41_bench_heads());
    dsv41_books_end();
    dsv41_allot_reach = 0u;
    dsv41_bench_head = head;
    dsv41_step_arrive({});
    dsv41_step_serve({});
    dsv41_bench_state_table = table_before;
    dsv41_bench_states = states_before;
    dsv41_bench_state_arrivals = arrivals_before;
    dsv41_bench_state_at = at_before;
    dsv41_bench_state_rows = rows_before;
    dsv41_bench_state = had_state ? dsv41_bench_states.data() : nullptr;
    if (wrong.empty() && (!follows || brink_index == 0u || brink_index > bound || bound > dsv41_index_pool())) {
        wrong = "with its chips' main KV pools at their brink the block's index K book holds " +
                std::to_string(brink_index) + " pages, over the bound " + std::to_string(bound) + " of a pool of " +
                std::to_string(dsv41_index_pool()) + ", or none";
    }
    if (!wrong.empty()) {
        throw std::runtime_error("dsv41 step test: an arrival's rule against the books at " +
                                 std::to_string(chip_rows) + " rows a chip: " + wrong);
    }
    std::printf("dsv41 step arrival's rule against the books: %u rows a chip, reach %u: a block's %zu users seated at "
                "once at the most ids the offer takes, its page table's bound (%u ids; a pool %u of %u pages held, "
                "the index K book %u of %u); past the tables, on each of the block's %u chips the most ids the "
                "pool's part takes is seated (the longest %u ids, the fullest pool %u of %u pages held), a "
                "page more at every source refused by the pool's name and thrown by the book with the rule passed "
                "by, a user laid empty again at the brink held; the block's index K book %u pages of %u, within "
                "%llu\n",
                chip_rows, reach, table.size(), tabled, tabled_pool, dsv41_kv_pool(), tabled_index, dsv41_index_pool(),
                TT_DSV41_BLOCK_CHIPS, longest, fullest, dsv41_kv_pool(), brink_index, dsv41_index_pool(),
                (unsigned long long)bound);
}

// The scanners' bound inside a served shape's window (tt-lab dsv41-step-bench --test), host only. A block user's
// groups span its home scanner and TT_DSV41_SCAN_COPIERS copiers at most, and a deal by bytes that spans a long user
// over more beside other long users fails its price (dsv41_step_scan_plan). At each shape as its example line serves
// it, block 0's seats take contexts within the window (no turn is carried past it, --carry-context) and each of its
// chips' sets is laid as a launch lays it, the deal and its scanners' descriptors and masks: every combination of
// `levels` contexts a seat from none to the window's end; a seat's turn grown from nothing to the window's end
// beside the others empty, at the window's middle and at its end, and all of them grown together; and mixes drawn
// at random. Every mix must be laid, which holds the bound. Counted: the mixes in which a price failed for a user's
// span, whose deal at that price no descriptor holds.
static void dsv41_window_mixes_test(const Dsv41Step &step) {
    struct Shape {
        const char *name;
        uint32_t chip_rows, steps, window, levels;
        bool heads;
    };
    constexpr uint32_t grown = 32u, drawn = 2000u;
    const std::vector<Dsv41StateEntry> table_before = dsv41_bench_state_table;
    const std::vector<Dsv41BenchState> states_before = dsv41_bench_states;
    const std::vector<uint64_t> arrivals_before = dsv41_bench_state_arrivals;
    const auto at_before = dsv41_bench_state_at;
    const uint32_t rows_before = dsv41_bench_state_rows;
    const bool had_state = dsv41_bench_state != nullptr;
    const Dsv41HeadOptions head = dsv41_bench_head;
    const bool unrouted = dsv41_bench_unrouted;
    const uint32_t levers = dsv41_bench_levers, homes = dsv41_bench_homes, run_users = dsv41_run_users,
                   run_chips = dsv41_run_chips;
    dsv41_user_rows = TT_DSV41_STEP_USER_ROWS;
    dsv41_bench_schedule(1u, 3u, 2u);
    const uint32_t sets = dsv41_bench_sources + 1u;
    std::string wrong;
    for (const Shape &shape : {Shape{"4-user", 8u, 62u, dsv41_model_context, 5u, true},
                               Shape{"32-user", 4u, 32u, dsv41_model_context, 3u, false}}) {
        dsv41_bench_unrouted = shape.heads;
        dsv41_bench_levers =
            shape.heads ? TT_DSV41_UNROUTED_FARM | TT_DSV41_UNROUTED_HEADS | TT_DSV41_UNROUTED_PAIRS : 0u;
        dsv41_bench_homes = shape.heads ? dsv41_homes_of(TT_DSV41_BENCH_HALF_HOMES) : TT_DSV41_BLOCK_CHIPS;
        dsv41_run_users = shape.heads ? 2u : 1u;
        dsv41_run_chips = shape.heads ? TT_DSV41_BLOCK_CHIPS : 1u;
        const uint32_t seats = dsv41_bench_homes, last = shape.window - 1u;
        std::vector<Dsv41StateEntry> table;
        for (uint32_t seat = 0; seat < seats; ++seat) {
            table.push_back({uint32_t(step.block_chips[seat]), 0u, "@handoff:" + std::to_string(seat + 1u)});
        }
        // A seat's state is of its context's ids and one more; an empty seat's has left.
        std::vector<uint32_t> ids(seats, 0u);
        std::vector<uint64_t> arrival(seats, 0u);
        uint64_t arrivals = 0;
        dsv41_bench_state_table = table;
        dsv41_bench_states.clear();
        dsv41_bench_state_arrivals.assign(seats, 0u);
        dsv41_bench_state_rows = shape.chip_rows;
        dsv41_step_arrive({[&](size_t entry) {
                               return std::optional<Dsv41UserState>(
                                   Dsv41UserState{std::vector<uint32_t>(ids[entry], 31u), {}, {}, {}, {}, {}, {}});
                           },
                           [&](size_t entry) { return arrival[entry]; }});
        dsv41_step_serve([](const Dsv41ServedLay &) {});
        dsv41_bench_head.steps = shape.steps;
        dsv41_bench_head.steps_carry = false;
        const auto level = [&](uint32_t k, uint32_t of) { return uint32_t(uint64_t(last) * k / of); };
        std::vector<std::vector<uint32_t>> mixes;
        uint32_t grid = 1;
        for (uint32_t seat = 0; seat < seats; ++seat) {
            grid *= shape.levels;
        }
        for (uint32_t m = 0; m < grid; ++m) {
            std::vector<uint32_t> contexts(seats);
            for (uint32_t seat = 0, rest = m; seat < seats; ++seat, rest /= shape.levels) {
                contexts[seat] = level(rest % shape.levels, shape.levels - 1u);
            }
            mixes.push_back(contexts);
        }
        for (uint32_t i = 0; i < seats * 3u * grown; ++i) {
            std::vector<uint32_t> contexts(seats, level(i / grown % 3u, 2u));
            contexts[i / (3u * grown)] = level(i % grown + 1u, grown);
            mixes.push_back(contexts);
        }
        for (uint32_t i = 1; i <= grown; ++i) {
            mixes.push_back(std::vector<uint32_t>(seats, level(i, grown)));
        }
        std::mt19937 random(shape.window);
        for (uint32_t m = 0; m < drawn; ++m) {
            std::vector<uint32_t> contexts(seats);
            for (uint32_t &context : contexts) {
                context = random() % 4u == 0u ? 0u : 1u + uint32_t(random() % last);
            }
            mixes.push_back(contexts);
        }
        // A chip set's lay with the seats at a mix: the prices failed for a user's span, or why it is not laid.
        struct Dealt {
            uint32_t wide = 0, scanners = 0;
            std::string refused;
        };
        uint32_t wide = 0, scanners = 0;
        for (size_t m = 0; m < mixes.size() && wrong.empty(); ++m) {
            for (uint32_t seat = 0; seat < seats; ++seat) {
                const uint32_t want = mixes[m][seat] ? mixes[m][seat] + 1u : 0u;
                if (ids[seat] != want) {
                    ids[seat] = want;
                    arrival[seat] = want ? ++arrivals : 0u;
                }
            }
            (void)dsv41_read_states();
            std::vector<Dealt> dealt(TT_DSV41_BLOCK_CHIPS * sets);
            host_parallel(dealt.size(), [&](size_t i) {
                const size_t chip = step.block_chips[i / sets];
                const uint32_t set = uint32_t(i % sets);
                const Dsv41MoePlan &plan = step.chips[chip].plan;
                const std::vector<uint32_t> members = dsv41_scanners(dsv41_shared_roles(plan, shape.chip_rows));
                dealt[i].scanners = uint32_t(members.size());
                try {
                    const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
                    const Dsv41IndexShard shard = dsv41_step_index(step, chip, shape.chip_rows, set);
                    const Dsv41StepScanPlan p = dsv41_step_shard_plan(plan, members, shard, shape.chip_rows, place);
                    std::vector<std::vector<uint8_t>> descriptors =
                        dsv41_step_plan_scans(plan, members, shard, shape.chip_rows, place, true, p);
                    dsv41_step_plan_masks(step, chip, shape.chip_rows, set, members, p, descriptors);
                    dealt[i].wide = p.wide;
                } catch (const std::runtime_error &e) {
                    dealt[i].refused =
                        "chip " + std::to_string(chip) + "'s set " + std::to_string(set) + ": " + e.what();
                }
            });
            bool turned = false;
            for (const Dealt &d : dealt) {
                turned = turned || d.wide != 0u;
                scanners = std::max(scanners, d.scanners);
                if (d.refused.empty() || !wrong.empty()) {
                    continue;
                }
                wrong = std::string("at the ") + shape.name + " shape the seats at";
                for (const uint32_t context : mixes[m]) {
                    wrong += " " + std::to_string(context);
                }
                wrong += " are not laid: " + d.refused;
            }
            wide += turned ? 1u : 0u;
        }
        if (wrong.empty()) {
            std::printf("dsv41 step scanners' bound in a window: the %s shape, %u seats a block within %u, %u "
                        "scanners a chip: %zu mixes dealt and their descriptors made on block 0's %u chip sets (%u "
                        "with each seat at one of %u "
                        "contexts from none to the window's end, %u of a turn grown beside the others, %u drawn), "
                        "no block user over %u scanners; in %u of them a price failed for a user's span\n",
                        shape.name, seats, shape.window, scanners, mixes.size(), TT_DSV41_BLOCK_CHIPS * sets, grid,
                        shape.levels, (seats * 3u + 1u) * grown, drawn, TT_DSV41_SCAN_COPIERS + 1u, wide);
        }
    }
    dsv41_run_users = run_users;
    dsv41_run_chips = run_chips;
    dsv41_bench_unrouted = unrouted;
    dsv41_bench_levers = levers;
    dsv41_bench_homes = homes;
    dsv41_bench_head = head;
    dsv41_step_arrive({});
    dsv41_step_serve({});
    dsv41_bench_state_table = table_before;
    dsv41_bench_states = states_before;
    dsv41_bench_state_arrivals = arrivals_before;
    dsv41_bench_state_at = at_before;
    dsv41_bench_state_rows = rows_before;
    dsv41_bench_state = had_state ? dsv41_bench_states.data() : nullptr;
    if (!wrong.empty()) {
        throw std::runtime_error("dsv41 step test: the scanners' bound in a window: " + wrong);
    }
}

} // namespace

std::unique_ptr<Dsv41GalaxySeam> dsv41_galaxy_bench_seam(const Dsv41StepOptions &line) {
    return std::make_unique<Dsv41BenchSeam>(line);
}

// The table's forms (dsv41_state_table): --state's one entry, a file's entries in its order, and each refusal by
// name: both flags, a file that cannot be read, no entry, a first entry that is not chip 0's user 0, a chip's user
// twice, a user past a chip's, and by its number a line that is not an entry whole: two fields, a last line cut
// short, an empty line before the last, a fourth field. An empty last line is the file's end. An entry whose state
// arrives is one of the table's, refused as its first; the step bench alone refuses to lay one, and the flags of the
// receiver; a served launch's line takes those flags all three with such an entry and none without.
void dsv41_state_table_test() {
    const auto fail = [](const std::string &what) { throw std::runtime_error("dsv41 state table test: " + what); };
    const std::string directory = dsv41_test_directory(), path = directory + "/states";
    const auto table_of = [&](const std::string &text) {
        dsv41_write_file(path, std::vector<uint8_t>(text.begin(), text.end()), "the test's table");
        Dsv41StepOptions line{};
        line.states = path;
        return dsv41_state_table(line);
    };
    const auto refused = [&](const std::string &text, const char *names) {
        try {
            (void)table_of(text);
        } catch (const std::runtime_error &refusal) {
            return std::string(refusal.what()).find(names) != std::string::npos;
        }
        return false;
    };
    Dsv41StepOptions line{};
    if (!dsv41_state_table(line).empty()) {
        fail("a line with neither flag has a table");
    }
    line.state = "one";
    const std::vector<Dsv41StateEntry> one = dsv41_state_table(line);
    if (one.size() != 1u || one[0].chip != 0u || one[0].user != 0u || one[0].directory != "one") {
        fail("--state is not the table of chip 0's user 0");
    }
    line.states = path;
    bool both = false;
    try {
        (void)dsv41_state_table(line);
    } catch (const std::runtime_error &) {
        both = true;
    }
    const std::vector<Dsv41StateEntry> three = table_of("0 0 a\n5 1 b\n31 7 c\n\n");
    if (!both || three.size() != 3u || three[1].chip != 5u || three[1].user != 1u || three[1].directory != "b" ||
        three[2].chip != 31u || three[2].user != 7u || three[2].directory != "c") {
        fail("--state with --states is taken, or a file's entries are not its lines in order");
    }
    if (!refused("", "holds no entry") || !refused("1 0 a\n", "first is not chip 0's user 0") ||
        !refused("0 0 a\n5 1 b\n5 1 c\n", "line 3: chip 5's user 1 is given twice") ||
        !refused("0 0 a\n32 0 b\n", "line 2: chip 32's user 0") ||
        !refused("0 0 a\n3 8 b\n", "line 2: chip 3's user 8") ||
        !refused("0 0 a\n3 b\n", "line 2 is not `CHIP USER DIRECTORY`") ||
        !refused("0 0 a\n5 1", "line 2 is not `CHIP USER DIRECTORY`") ||
        !refused("0 0 a\n\n5 1 b\n", "line 2 is not `CHIP USER DIRECTORY`") ||
        !refused("0 0 a b\n", "line 1 is not `CHIP USER DIRECTORY`") ||
        !refused("0 0 a\n5 1 @handoff:41\n6 1 @handoff:041\n", "line 3: the nonce 41 is given twice")) {
        fail("a table that is no table is not refused by name");
    }
    for (const char *unnamed : {"@handoff", "@handoff:", "@handoff:0", "@handoff:x", "@handoff:4 1", "@handoffs:4"}) {
        try {
            (void)table_of(std::string("0 0 a\n16 0 ") + unnamed + "\n");
            fail("an arriving entry that names no nonce is taken");
        } catch (const std::invalid_argument &) {
        } catch (const std::runtime_error &refusal) {
            if (std::string(refusal.what()).find("is not `CHIP USER DIRECTORY`") == std::string::npos) {
                throw;
            }
        }
    }
    const std::vector<Dsv41StateEntry> arriving = table_of("0 0 a\n16 0 @handoff:41\n");
    // The first entry's state may arrive: a served lay waits for it, and a lay that finds none refuses by name.
    const std::vector<Dsv41StateEntry> rooms = table_of("0 0 @handoff:40\n16 0 @handoff:41\n");
    if (rooms.size() != 2u || !dsv41_state_arrives(rooms[0]) || dsv41_state_nonce(rooms[0]) != 40u) {
        fail("a table whose first entry's state arrives is not taken");
    }
    const auto thrown = [](const std::function<void()> &call) {
        try {
            call();
        } catch (const std::exception &refusal) {
            return std::string(refusal.what());
        }
        return std::string();
    };
    Dsv41StepOptions flagged{};
    flagged.arrive_secret = "secret";
    if (arriving.size() != 2u || dsv41_state_arrives(arriving[0]) || !dsv41_state_arrives(arriving[1]) ||
        thrown([&] { (void)dsv41_entry_arrival(arriving[1], 1); }).find("a served launch's line alone") ==
            std::string::npos ||
        thrown([&] { run_dsv41_step_bench(flagged); }).find("are a served launch's alone") == std::string::npos ||
        dsv41_state_nonce(arriving[1]) != 41u) {
        fail("an entry whose state arrives is not the table's, or the step bench alone lays one or takes the "
             "receiver's flags");
    }
    std::filesystem::remove_all(directory);
    line.states = path;
    line.state.clear();
    try {
        (void)dsv41_state_table(line);
    } catch (const std::runtime_error &refusal) {
        if (std::string(refusal.what()).find("cannot be read") != std::string::npos) {
            return;
        }
    }
    fail("a table's file that is not there is not refused by name");
}

// A served line's empty seats are laid alike (dsv41_drawn; the seam's tests): at the pairs' shape the seats of two
// chips take one token a row, one history, one window, one state ring, one main KV entry and one dump user's
// drafter rings, a pair's second user its own rows' tokens; on a line that is not served a drawn user keeps its own,
// and on a served line of routed pairs (--pairs).
static void dsv41_drawn_test() {
    constexpr uint32_t chip_rows = 2u * TT_DSV41_STEP_USER_ROWS, chip_users = 2u;
    const uint32_t rows_before = dsv41_bench_state_rows, user_rows = dsv41_user_rows;
    const uint32_t run_users = dsv41_run_users, run_chips = dsv41_run_chips;
    std::vector<Dsv41BenchState> states;
    states.swap(dsv41_bench_states);
    dsv41_bench_state_rows = chip_rows;
    dsv41_user_rows = TT_DSV41_STEP_USER_ROWS;
    dsv41_run_users = chip_users;
    dsv41_run_chips = TT_DSV41_BLOCK_CHIPS;
    const auto tokens_alike = [&](size_t a, size_t b) {
        uint32_t same = 0;
        for (uint32_t row = 0; row < chip_rows; ++row) {
            same += dsv41_laid_token(uint32_t(a) * chip_rows + row) == dsv41_laid_token(uint32_t(b) * chip_rows + row);
        }
        return same;
    };
    const auto caches_alike = [&](size_t a, size_t b) {
        const std::vector<uint32_t> takes = dsv41_draft_takes(TT_DSV41_BLOCK_CHIPS, chip_users);
        return uint32_t(dsv41_window_bytes(a, 0u, 3u) == dsv41_window_bytes(b, 0u, 3u)) +
               uint32_t(dsv41_compress_ring(a, 0u, 0u) == dsv41_compress_ring(b, 0u, 0u)) +
               uint32_t(dsv41_kv_entry(a, 0u, 0u, 1u) == dsv41_kv_entry(b, 0u, 0u, 1u)) +
               uint32_t(dsv41_step_history(uint32_t(a), 0u, 1u) == dsv41_step_history(uint32_t(b), 0u, 1u)) +
               uint32_t(takes[a * chip_users] == takes[b * chip_users] &&
                        takes[a * chip_users + 1u] == takes[b * chip_users + 1u]);
    };
    const bool apart = tokens_alike(1u, 3u) == 0u && caches_alike(1u, 3u) <= 1u;
    dsv41_step_serve([](const Dsv41ServedLay &) {});
    const bool alike = tokens_alike(1u, 3u) == chip_rows && caches_alike(1u, 3u) == 5u &&
                       dsv41_laid_token(chip_rows) != dsv41_laid_token(chip_rows + TT_DSV41_STEP_USER_ROWS) &&
                       dsv41_laid_token(3u * chip_rows) == dsv41_laid_token(0u);
    dsv41_bench_routed_pairs = true;
    const bool routed_apart = tokens_alike(1u, 3u) == 0u && caches_alike(1u, 3u) <= 1u;
    dsv41_bench_routed_pairs = false;
    dsv41_step_serve({});
    dsv41_run_users = run_users;
    dsv41_run_chips = run_chips;
    dsv41_user_rows = user_rows;
    dsv41_bench_state_rows = rows_before;
    states.swap(dsv41_bench_states);
    if (!apart || !alike || !routed_apart) {
        throw std::runtime_error("dsv41 galaxy test: a served line's empty seats are not laid alike (their rows' "
                                 "tokens, history, window, state ring, main KV entry and drafter rings' dump user), "
                                 "or a line that is not served, or a served line of routed pairs (--pairs), lays two "
                                 "drawn users alike");
    }
    std::printf("dsv41 galaxy test: a served line's empty seats are laid alike, %u rows' tokens, a window, a state "
                "ring, a main KV entry, a history token and the drafter rings' dump users of two chips' seats; a "
                "line that is not served keeps each drawn user's own\n",
                chip_rows);
}

// A serving process's arriving states: a served launch's line takes the receiver's three flags with an `@handoff:NONCE`
// entry and none without, and a listener on 127.0.0.1 alone, each refused by name (`refusal_of`: a line's as the
// seam's); behind its listener on a thread of its own the receiver takes a made state sent on loopback into its room,
// byte for byte; the held room refuses its nonce again, and given back it holds nothing and takes another state.
void dsv41_arrivals_test(const std::function<std::string(const Dsv41StepOptions &)> &refusal_of) {
    const auto fail = [](const char *what) { throw std::runtime_error(std::string("dsv41 arrivals test: ") + what); };
    const std::string directory = dsv41_test_directory();
    const auto file = [&](const char *name, const std::string &text) {
        dsv41_write_file(directory + "/" + name, std::vector<uint8_t>(text.begin(), text.end()), "the test's file");
        return directory + "/" + name;
    };
    Dsv41StepOptions line{};
    line.slots = true;
    line.start = true;
    line.end = true;
    line.rings = true;
    line.loaded = "load";
    line.chips = 32;
    line.users = 8;
    line.user_rows = 4;
    line.head.on = true;
    line.head.steps_free = true;
    line.head.steps_draft = true;
    line.head.steps = 26;
    line.states = file("states", "0 0 a\n16 0 @handoff:41\n");
    line.homes = TT_DSV41_BLOCK_CHIPS;
    line.run_users = 1;
    line.run_chips = 1;
    const char *flags = "takes --arrive-listen 127.0.0.1:PORT, --arrive-secret FILE and --arrive-limits FILE";
    const bool none_refused = refusal_of(line).find(flags) != std::string::npos;
    // The pairs' shape: 4 of block 0's chips home two users each, a chip's two one stream, a slot its first.
    Dsv41StepOptions pairs = line;
    pairs.chips = TT_DSV41_BLOCK_CHIPS;
    pairs.homes = TT_DSV41_BLOCK_CHIPS / 2u;
    pairs.run_users = 2;
    pairs.run_chips = TT_DSV41_BLOCK_CHIPS;
    pairs.states = file("pairs", "0 0 a\n3 0 b\n");
    const Dsv41GalaxyBounds shaped = Dsv41BenchSeam(pairs).bounds();
    Dsv41StepOptions follower = pairs, homeless = pairs;
    follower.states = file("follower", "0 0 a\n3 1 b\n");
    homeless.states = file("homeless", "0 0 a\n4 0 b\n");
    if (shaped.users != 4u || shaped.slots != 2u ||
        refusal_of(follower).find("b is chip 3's user 1, a run's later user") == std::string::npos ||
        refusal_of(homeless).find("b is chip 4's user 0, past the launch's 4 chips of 2 users") == std::string::npos) {
        fail("a served launch's line of 4 pairs on 4 homes is not 4 users, or takes a slot at a pair's second user or "
             "at a chip that homes no row");
    }
    line.arrive_secret = file("secret", std::string(32, 's'));
    const bool one_refused = refusal_of(line).find(flags) != std::string::npos;
    line.arrive_listen = "127.0.0.1:0";
    line.arrive_limits = file("limits", "states=1\npositions=4096\nviews_bytes=1\nstate_bytes=8388608\n"
                                        "frame_bytes=1179648\nparts=4096\ncredit_bytes=8388608\nconnect_ms=2000\n"
                                        "hello_ms=2000\ngrant_ms=2000\nframe_ms=2000\nack_ms=2000\nidle_ms=2000\n");
    Dsv41StepOptions plain = line, wide = line, past = line;
    plain.states = file("plain", "0 0 a\n");
    wide.arrive_listen = "0.0.0.0:0";
    past.states = file("past", "0 0 a\n16 2 @handoff:41\n");
    if (!none_refused || !one_refused || refusal_of(plain).find(flags) == std::string::npos ||
        refusal_of(wide).find("is not 127.0.0.1:PORT") == std::string::npos) {
        fail("a served launch's line does not take the receiver's flags all three with an arriving entry alone, or "
             "listens off loopback");
    }
    if (refusal_of(past).find("@handoff:41 is chip 16's user 2, past the launch's 32 chips of 2 users") ==
        std::string::npos) {
        fail("a table's entry past the launch's users is not refused at the line's start by name");
    }
    // A reach with no context a turn ends at, an older unit's line, and the context alone.
    Dsv41StepOptions reached = line, bounded = line;
    reached.carry_reach = 640u;
    bounded.carry_context = dsv41_model_context;
    if (refusal_of(reached).find("--carry-reach 640 with --carry-context 0") == std::string::npos ||
        refusal_of(bounded).find("--carry-reach 0 with --carry-context 1048576") == std::string::npos) {
        fail("a line with --carry-reach and no --carry-context, or the context alone, is not refused at its start "
             "by name");
    }
    const Dsv41UserState state = dsv41_handoff_made_state(1025, 43u);
    const Dsv41StateImage image = dsv41_handoff_state_image(state);
    const std::vector<unsigned char> secret = dsv41_handoff_secret_file(line.arrive_secret);
    const Dsv41HandoffRules rules =
        dsv41_handoff_state_rules(dsv41_handoff_limits_file(line.arrive_limits), secret, -1);
    // The rule of a served line's room, chip 16's user 0's beside a second user at its draw.
    const uint32_t sources = dsv41_handoff_state_shape().sources;
    const std::vector<uint32_t> drawn = {dsv41_agentx_context(16u, 0u), dsv41_agentx_context(16u, 1u)};
    const uint32_t deal_steps = dsv41_deal_steps_of(line.deal_steps, line.head.steps);
    const auto arrival = [&](uint32_t positions, const std::vector<uint32_t> &contexts) {
        return dsv41_arrival_refusal(sources, line.user_rows, deal_steps, 0u, positions, contexts, 0u, 0u);
    };
    // The receiver's rule under a deal of one step, which holds no row past a group's last entries: the loop's rule
    // refuses a state a token there alone (an unscanned state's line ends at its launch's edge, so each takes one).
    const Dsv41RoomRule rule = [&](size_t, uint32_t positions) {
        return dsv41_arrival_refusal(sources, line.user_rows, 1u, 0u, positions, drawn, 0u, 0u);
    };
    struct Said {
        int ends[2];
        ~Said() {
            close(ends[0]);
            close(ends[1]);
        }
    } said{};
    if (pipe(said.ends) != 0) {
        fail("no pipe for the arrivals' lines");
    }
    // The room's holder's word at an offer under its held nonce: the state stays, until the test lets it go.
    std::atomic<bool> gives{false};
    std::atomic<uint32_t> offers{0};
    Dsv41Arrivals *holder = nullptr;
    Dsv41Arrivals arrivals(
        {41, 51, 52, 53, 54, 55, 56, 57, 61, 62}, 8, line, rule,
        [&](size_t room) {
            ++offers;
            if (gives) {
                holder->give_back(room);
            }
            return gives.load();
        },
        said.ends[1]);
    holder = &arrivals;
    const sockaddr_in to = dsv41_handoff_loopback("127.0.0.1:" + std::to_string(arrivals.port()));
    // A state whose user's first token's rows would pass its dealt groups is refused at its offer by the rule's
    // name, before its room holds a byte of it: the room is as empty as before, and takes the next state.
    const Dsv41StateImage low = dsv41_handoff_state_image(dsv41_handoff_made_state(2044, 46u));
    const bool low_refused = dsv41_handoff_send_state(low, rules, to, 41).error == Dsv41HandoffError::no_room &&
                             !arrivals.rooms().held(0) && arrivals.rooms().ids(0).empty() &&
                             !arrivals.rooms().state(0) && arrivals.rooms().arrival(0) == 0u;
    std::string lines(4096, '\0');
    lines.resize(size_t(std::max<ssize_t>(read(said.ends[0], lines.data(), lines.size()), 0)));
    if (!low_refused ||
        lines.find("a state offered under nonce 41 refused: its user (context 2044) would pass its dealt groups: "
                   "its rows reach entry 2049 of source 3 at ratio 1, 5 positions past its context, and the deal of "
                   "1 steps holds 2048") == std::string::npos) {
        fail("an arriving state with no room for a token in its dealt groups is not refused at its offer by the "
             "rule's name with its room left empty");
    }
    // The chip's pool: a state is taken where the chip's users hold it at their contexts, and refused by the
    // pool's name where they do not.
    const std::vector<uint32_t> full(8u, dsv41_model_context);
    if (!arrival(100001u, std::vector<uint32_t>(8u, 100000u)).empty() ||
        arrival(2000u, full).find("over the chip's pool of 2208") == std::string::npos) {
        fail("a state is not held to its chip's main KV pool beside the chip's other users at its arrival");
    }
    // A user's own page table: a state whose last source would be granted a page over it is refused by that name,
    // where the pool alone would hold it; one position under is taken. And the shortest states, of 2 and of 3 ids,
    // are refused by no rule of the offer.
    constexpr uint32_t paged = (TT_DSV41_KV_PAGES - 1u) * TT_DSV41_KV_PAGE_ENTRIES;
    if (arrival(paged + 1u, drawn)
                .find("is granted 277 pages from 1126400 positions, over a user's page table of "
                      "276") == std::string::npos ||
        !arrival(paged, drawn).empty() || !arrival(2u, drawn).empty() || !arrival(3u, drawn).empty()) {
        fail("a state that would pass its user's page table is not refused by that name at its arrival, or one a "
             "position under it, or one of 2 or of 3 ids, is refused");
    }
    // Under a reach a user's pages are allotted to the model's context at most: a state at the window's end is
    // taken under a reach that from there would pass the table, and the pool is held to the same positions.
    constexpr uint32_t long_reach = 393280u;
    static_assert(dsv41_kv_granted(dsv41_model_context + long_reach) > TT_DSV41_KV_PAGES);
    const std::vector<uint32_t> alone = {dsv41_empty_context, dsv41_empty_context};
    constexpr uint32_t whole = dsv41_model_context;
    if (!dsv41_arrival_refusal(sources, line.user_rows, deal_steps, 0u, whole - 63u, alone, long_reach, whole)
             .empty() ||
        dsv41_arrival_pool_refusal(sources, 0u, 2000u, full, long_reach, whole).find("over the chip's pool of 2208") ==
            std::string::npos) {
        fail("a state at the window's end is refused under a reach that passes the model's context, or the pool "
             "takes users it does not hold");
    }
    // Under a --carry-context the pages stop there: a chip's 8 users near it are held under the long reach, which to
    // the model's context the pool does not hold, and a state past it is refused by its name.
    constexpr uint32_t window = 262144u;
    const std::vector<uint32_t> close_by(8u, window - 64u);
    if (!dsv41_arrival_pool_refusal(sources, 0u, window - 64u, close_by, long_reach, window).empty() ||
        dsv41_arrival_pool_refusal(sources, 0u, window - 64u, close_by, long_reach, whole)
                .find("over the chip's pool of 2208") == std::string::npos ||
        !dsv41_arrival_refusal(sources, line.user_rows, deal_steps, 0u, window - 63u, alone, long_reach, window)
             .empty() ||
        dsv41_arrival_past(window + 1u, long_reach, window).find("is past the line's --carry-context 262144") ==
            std::string::npos ||
        !dsv41_arrival_past(window, long_reach, window).empty() || !dsv41_arrival_past(window + 1u, 0u, 0u).empty()) {
        fail("under a --carry-context a pool is not held to it, a state under it is refused, or one past it is not "
             "refused by its name");
    }
    // The index K pool asks nothing of an arrival: a source's pages there are under half its main KV pages and
    // 5 / 8 at every context and either ratio, under the longest deal a group takes, so the chips' main KV pools
    // hold a block's index K at a served line's shapes. A line whose deal passes a group is refused at its start.
    constexpr uint32_t group = dsv41_step_group_entries, rows = TT_DSV41_STEP_USER_ROWS;
    for (uint32_t i = 0; i < 2u * (dsv41_model_context + 1u); ++i) {
        const uint32_t context = i / 2u, ratio = 1u + i % 2u, entries = context / ratio;
        const uint32_t dealt = dsv41_dealt_entries(context, group / rows, rows, ratio);
        const uint32_t groups = entries < group ? 0u : (dealt + group - 1u) / group;
        if (8u * dsv41_index_granted(groups) > 4u * dsv41_kv_granted(entries) + 5u) {
            fail("a user's source takes more index K pages than half its main KV pages and 5 / 8");
        }
    }
    Dsv41StepOptions deep = line;
    deep.deal_steps = group / line.user_rows + 1u;
    if (!dsv41_index_pool_follows(TT_DSV41_MAX_CHIP_USERS, sources, group / rows, rows, false) ||
        !dsv41_index_pool_follows(TT_DSV41_MAX_CHIP_USERS, sources, group / rows, rows, true) ||
        dsv41_index_pool_follows(TT_DSV41_MAX_CHIP_USERS, TT_DSV41_SCAN_SETS - 1u, group / rows, rows, false) ||
        refusal_of(deep).find("a block's index K pool is not held by its chips' main KV pools") == std::string::npos) {
        fail("the chips' main KV pools are not shown to hold a block's index K pool at a served line's shapes, or "
             "a line they do not hold it for is taken");
    }
    // The launch's rule of a user, by source. Scanned: within its dealt groups where the deal holds the launch's
    // steps, refused by name where it holds fewer.
    const Dsv41Reach launch = dsv41_loop_reach(26u, rows);
    const uint32_t last = sources - 1u;
    const auto loop = [&](uint32_t context, Dsv41Reach reach, uint32_t ahead) {
        return dsv41_loop_refusal("a user", context, sources, reach, rows, dsv41_deal_steps_of(ahead, 26u));
    };
    const std::string undealt = "a user would pass its dealt groups: its rows reach entry 1628 of source " +
                                std::to_string(last) + " at ratio 1, 104 positions past its context, and the deal " +
                                "of 1 steps holds 1536";
    if (!loop(1524u, launch, 0u).empty() || loop(1524u, launch, 1u).find(undealt) == std::string::npos) {
        fail("a user whose rows pass its dealt groups in the launch's steps is not refused by name");
    }
    // Unscanned: its commits end within its first group, to the entry, at the source of ratio 1 by context 512 and
    // at those of ratio 2 by 1,025, whatever rows run held past them; a launch run to its bound, a state asked one
    // token, which every unscanned state takes, and one asked a token past its edge.
    const Dsv41Reach asked = dsv41_asked_reach(1u, rows);
    const auto passes = [&](uint32_t context, Dsv41Reach reach, uint32_t source, uint32_t ratio, uint32_t entry) {
        const std::string name = "a user would commit from a row held at the group it is unscanned in: its commits "
                                 "end at entry " +
                                 std::to_string(entry) + " of source " + std::to_string(source) + " at ratio " +
                                 std::to_string(ratio) + ", " + std::to_string(reach.commits) + " positions past " +
                                 "its context, over a group's 512";
        return loop(context, reach, 0u).find(name) != std::string::npos;
    };
    if (!loop(0u, launch, 0u).empty() || !loop(408u, launch, 0u).empty() || !passes(409u, launch, last, 1u, 513u) ||
        !loop(512u, launch, 0u).empty() || !loop(921u, launch, 0u).empty() || !passes(922u, launch, 0u, 2u, 513u) ||
        !loop(1024u, launch, 0u).empty() || !loop(511u, asked, 0u).empty() || !loop(1023u, asked, 0u).empty() ||
        !loop(500u, dsv41_asked_reach(12u, rows), 0u).empty() ||
        !passes(500u, dsv41_asked_reach(13u, rows), last, 1u, 513u) ||
        !passes(1000u, dsv41_asked_reach(26u, rows), 0u, 2u, 513u) || !arrival(512u, drawn).empty() ||
        !arrival(1024u, drawn).empty()) {
        fail("an unscanned user's commits are not held to its first group at each source, to the entry, or a user "
             "within it is refused");
    }
    // An empty seat commits nothing: a launch of a group's steps takes it, whose bound a running user at its
    // context would pass.
    const uint32_t group_steps = group / rows;
    if (!loop(dsv41_empty_context, dsv41_empty_reach(group_steps, rows), 0u).empty() ||
        !passes(dsv41_empty_context, dsv41_loop_reach(group_steps, rows), last, 1u, group + dsv41_empty_context)) {
        fail("a launch of a group's steps does not take an empty seat, or takes a user that runs to its bound from "
             "an empty seat's context");
    }
    // The launch's edge of a user is the last context the rule lets its commits end at, at every context: a line
    // laid a position past it (a launch that did not bound its ask) is refused by name.
    bool edged = dsv41_unscanned_edge(0u, sources) == 512u && dsv41_unscanned_edge(512u, sources) == 1025u;
    for (uint32_t context = 0; context < 1100u; ++context) {
        const uint32_t edge = dsv41_unscanned_edge(context, sources);
        const bool none = edge == dsv41_no_edge;
        edged = edged && none == (context >= 1024u) && (none || edge > context) &&
                dsv41_held_refusal("", context, sources, std::min(edge, dsv41_model_context)).empty() &&
                (none || dsv41_held_refusal("", context, sources, edge + 1u).find("would commit from a row held") !=
                             std::string::npos);
    }
    // A served lay's report of them: the users with rows held behind their lines' ends, and one a line or a commit
    // took past its edge counted as that.
    const std::string edges = dsv41_edge_report(
        {{0u, 500u, 512u, 512u, 512u}, {3u, 600u, 610u, 1025u, 610u}, {5u, 1000u, 1030u, 1025u, 1026u}}, rows);
    if (!edged || !dsv41_edge_report({}, rows).empty() ||
        edges.find("laid 3 users unscanned at a source, 2 of them with rows held at their group behind their lines' "
                   "ends, 1 past their edge: slot 0 laid at context 500, its line's end 512 of its edge 512, at 512; "
                   "slot 3") == std::string::npos ||
        edges.find("slot 5 laid at context 1000, its line's end 1030 of its edge 1025, at 1026") == std::string::npos) {
        fail("a launch's edge is not the last context its unscanned user's commits may end at, a line past it is "
             "not refused by name, or a lay's report does not count a user past its edge");
    }
    // A state's room, what a request may ask of its user in a launch: its 13 verifies where the rule takes them,
    // fewer up to its launch's edge, a token at least.
    const auto room = [&](uint32_t context) { return dsv41_asked_room(context, sources, rows, deal_steps, 13u); };
    bool roomy = room(0u) == 13u && room(495u) == 13u && room(500u) == 12u && room(507u) == 5u && room(511u) == 1u &&
                 room(512u) == 13u && room(1008u) == 13u && room(1015u) == 10u && room(1020u) == 5u &&
                 room(1023u) == 2u && room(1024u) == 13u;
    for (uint32_t context = 0; context < 1100u; ++context) {
        roomy = roomy && (room(context) == 0u) == !arrival(context + 1u, drawn).empty();
    }
    if (!roomy) {
        fail("a state's room is not what the rule takes of its user asked that many tokens, or a state with none "
             "is not the one its arrival refuses");
    }
    // A turn's room under a reach: the reach, for a user unscanned at a source too, whose launches end at their
    // edges.
    const auto turn = [&](uint32_t context, uint32_t most) {
        return dsv41_turn_room(context, sources, rows, deal_steps, most);
    };
    bool turned = turn(1024u, 512u) == 512u && turn(95000u, 4096u) == 4096u;
    for (uint32_t context = 0; context < 1024u; ++context) {
        turned = turned && turn(context, 512u) == 512u;
    }
    if (!turned) {
        fail("a turn's room under a reach is not the reach at every context");
    }
    const bool empty = !arrivals.rooms().held(0) && arrivals.rooms().ids(0).empty() && !arrivals.rooms().state(0) &&
                       dsv41_handoff_send_state(image, rules, to, 42).error == Dsv41HandoffError::no_room &&
                       !arrivals.rooms().held(0) && arrivals.rooms().arrival(0) == 0u;
    const Dsv41StateSent sent = dsv41_handoff_send_state(image, rules, to, 41);
    const std::optional<Dsv41UserState> arrived = arrivals.rooms().state(0);
    std::filesystem::remove_all(directory);
    if (!empty || sent.error != Dsv41HandoffError::none || !arrived || !dsv41_same_state(*arrived, state) ||
        arrivals.rooms().ids(0) != image.ids || arrivals.rooms().arrival(0) != 1u) {
        fail("a state sent to a serving process's listener under its entry's nonce is not its room's, byte for "
             "byte, or one under another nonce is taken");
    }
    // The room again: held, its nonce is refused; given back, it holds nothing and takes another state whole.
    const Dsv41UserState other = dsv41_handoff_made_state(2048, 44u);
    const Dsv41StateImage next = dsv41_handoff_state_image(other);
    const bool kept = dsv41_handoff_send_state(next, rules, to, 41).error == Dsv41HandoffError::nonce_held &&
                      dsv41_same_state(*arrivals.rooms().state(0), state);
    arrivals.give_back(0);
    const bool freed = !arrivals.rooms().held(0) && arrivals.rooms().ids(0).empty() && !arrivals.rooms().state(0) &&
                       arrivals.rooms().arrival(0) == 0u;
    arrivals.give_back(0);
    // The wipe is the receiver's thread's, at its next turn.
    for (int waited = 0; waited < 2000 && !arrivals.settled(0); ++waited) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool wiped = arrivals.settled(0);
    const Dsv41StateSent again = dsv41_handoff_send_state(next, rules, to, 41);
    const std::optional<Dsv41UserState> second = arrivals.rooms().state(0);
    if (!kept || !freed || !wiped || again.error != Dsv41HandoffError::none || !second ||
        !dsv41_same_state(*second, other) || dsv41_same_state(*second, state) || arrivals.rooms().ids(0) != next.ids ||
        arrivals.rooms().arrival(0) != 2u) {
        fail("a held room takes its nonce again, or a room given back does not take the next state under its nonce "
             "byte for byte as its second arrival");
    }
    // A held room's holder is asked at each offer under its nonce, and at no other: where it says the state stays
    // the offer is refused as held, and where it gives the room back the offered state takes it whole, with no wait.
    const uint32_t offers_held = offers;
    const bool stays = dsv41_handoff_send_state(image, rules, to, 41).error == Dsv41HandoffError::nonce_held &&
                       offers == offers_held + 1u && dsv41_same_state(*arrivals.rooms().state(0), other);
    gives = true;
    const Dsv41StateSent replaced = dsv41_handoff_send_state(image, rules, to, 41);
    const std::optional<Dsv41UserState> third = arrivals.rooms().state(0);
    if (offers_held != 1u || !stays || replaced.error != Dsv41HandoffError::none || offers != offers_held + 2u ||
        !third || !dsv41_same_state(*third, state) || arrivals.rooms().ids(0) != image.ids ||
        arrivals.rooms().arrival(0) != 3u) {
        fail("an offer under a held room's nonce does not ask the room's holder once, is taken where the holder "
             "says the state stays, or is not the room's third arrival byte for byte where the holder gives the "
             "room back");
    }
    // Seven states sent at once, a room each: each is its room's byte for byte, and the first room's stays.
    std::vector<Dsv41HandoffError> errors(7, Dsv41HandoffError::peer_closed);
    std::vector<std::thread> senders;
    for (size_t i = 0; i < errors.size(); ++i) {
        senders.emplace_back(
            [&, i] { errors[i] = dsv41_handoff_send_state(i % 2u ? image : next, rules, to, 51u + i).error; });
    }
    for (std::thread &sender : senders) {
        sender.join();
    }
    bool together = dsv41_same_state(*arrivals.rooms().state(0), state) && arrivals.rooms().arrival(0) == 3u;
    for (size_t i = 0; i < errors.size(); ++i) {
        const std::optional<Dsv41UserState> held = arrivals.rooms().state(1u + i);
        together = together && errors[i] == Dsv41HandoffError::none && held &&
                   dsv41_same_state(*held, i % 2u ? state : other) &&
                   arrivals.rooms().ids(1u + i) == (i % 2u ? image : next).ids &&
                   arrivals.rooms().arrival(1u + i) == 1u;
    }
    if (!together) {
        fail("seven states sent at once under seven rooms' nonces are not each its room's byte for byte");
    }
    // The rooms past the seats: with every seat held two more states arrive and wait, the first of them takes the
    // first seat given back, inside the give-back, and the other the next.
    const auto waits = [&](const Dsv41StateImage &of, const Dsv41Room &named = {}) {
        return arrivals.rooms().waits(of.ids.data(), of.ids.size(), named);
    };
    const bool none_waits = !waits(image) && !waits(next);
    const bool backlog = dsv41_handoff_send_state(image, rules, to, 61).error == Dsv41HandoffError::none &&
                         dsv41_handoff_send_state(next, rules, to, 62).error == Dsv41HandoffError::none &&
                         waits(image) && waits(next) && arrivals.rooms().arrival(3) == 1u;
    // A state waits under its own room's nonce and no other's, and a seat's state is its room's by the nonce it
    // arrived under, in a seat that is another room's own too.
    const bool named = waits(image, {true, 61, false}) && !waits(image, {true, 62, false}) &&
                       !waits(image, {true, 53, false}) && arrivals.rooms().under(3, 53) &&
                       !arrivals.rooms().under(3, 61);
    arrivals.give_back(3);
    const std::optional<Dsv41UserState> fourth = arrivals.rooms().state(3);
    const bool first_in =
        fourth && dsv41_same_state(*fourth, state) && arrivals.rooms().arrival(3) == 2u && !waits(image) && waits(next);
    const bool crossed =
        arrivals.rooms().under(3, 61) && !arrivals.rooms().under(3, 53) && !waits(image, {true, 61, false});
    arrivals.give_back(5);
    const std::optional<Dsv41UserState> fifth = arrivals.rooms().state(5);
    if (!none_waits || !backlog || !first_in || !fifth || !dsv41_same_state(*fifth, other) ||
        arrivals.rooms().arrival(5) != 2u || waits(next)) {
        fail("with every seat held a state does not arrive and wait in a room past the seats, or a seat given back "
             "does not read the oldest waiting state when the give-back returns");
    }
    if (!named || !crossed || arrivals.rooms().under(4, 53)) {
        fail("a state is not its room's by the nonce it arrived under: waiting, at its room's own seat, or at a "
             "seat another room's state left");
    }
}

// The table's read at a relay (dsv41_read_states): an entry that holds the state it was read from before keeps it
// unread, and the entries told are those whose state is new or left. Three arriving entries on two
// chips through a hook of made states; the bench's table and hook as they were after it.
void dsv41_relay_read_test() {
    const auto fail = [](const char *what) { throw std::runtime_error(std::string("dsv41 relay test: ") + what); };
    const std::vector<Dsv41StateEntry> table_before = dsv41_bench_state_table;
    const std::vector<Dsv41BenchState> states_before = dsv41_bench_states;
    const std::vector<uint64_t> arrivals_before = dsv41_bench_state_arrivals;
    const auto at_before = dsv41_bench_state_at;
    const bool had_state = dsv41_bench_state != nullptr;
    const std::vector<Dsv41UserState> made = {dsv41_handoff_made_state(1025, 43u), dsv41_handoff_made_state(2048, 44u),
                                              dsv41_handoff_made_state(1500, 45u)};
    std::array<uint64_t, 3> arrival = {1u, 0u, 1u};
    size_t reads = 0;
    dsv41_bench_state_table = {{3u, 0u, "@handoff:1"}, {5u, 0u, "@handoff:2"}, {5u, 1u, "@handoff:3"}};
    dsv41_bench_states.clear();
    dsv41_bench_state_arrivals.assign(3u, 0u);
    dsv41_step_arrive({[&](size_t entry) {
                           ++reads;
                           return std::optional<Dsv41UserState>(made[(entry + arrival[entry]) % made.size()]);
                       },
                       [&](size_t entry) { return arrival[entry]; }});
    const auto read = [&](std::array<uint64_t, 3> now) {
        arrival = now;
        return dsv41_read_states();
    };
    const auto holds = [&](size_t at, size_t entry) {
        return dsv41_bench_states.at(at).entry == entry &&
               dsv41_same_state(dsv41_bench_states[at].user, made[(entry + arrival[entry]) % made.size()]);
    };
    const bool first = read({1u, 0u, 1u}) == std::vector<size_t>{0u, 2u} && reads == 2u &&
                       dsv41_bench_states.size() == 2u && holds(0, 0) && holds(1, 2);
    const bool kept =
        read({1u, 0u, 1u}).empty() && reads == 2u && dsv41_bench_states.size() == 2u && holds(0, 0) && holds(1, 2);
    const bool moved = read({1u, 1u, 2u}) == std::vector<size_t>{1u, 2u} && reads == 4u &&
                       dsv41_bench_states.size() == 3u && holds(0, 0) && holds(1, 1) && holds(2, 2);
    const bool left = read({0u, 1u, 2u}) == std::vector<size_t>{0u} && reads == 4u && dsv41_bench_states.size() == 2u &&
                      holds(0, 1) && holds(1, 2) && dsv41_state_of(3u, 0u) == nullptr &&
                      dsv41_state_of(5u, 1u) == &dsv41_bench_states[1];
    // The lay's own guard, with the arrival's rule passed by: a state the table holds whose user a launch of 26
    // steps would run to its bound, with no line ended at its edge, and so commit from rows held at the group it is
    // unscanned in, is refused before a relay writes anything, by the rule's name.
    dsv41_bench_states.at(0).user = dsv41_handoff_made_state(511, 47u);
    const uint32_t steps_before = dsv41_bench_head.steps;
    dsv41_bench_head.steps = 26u;
    std::string guarded;
    try {
        dsv41_require_loop_users(TT_EP32_CHIPS, 2u * dsv41_user_rows);
    } catch (const std::runtime_error &refusal) {
        guarded = refusal.what();
    }
    dsv41_bench_head.steps = steps_before;
    // A state of 3 ids, then of 2: its line's history is its tokens before its step's, the nearest first, and the
    // pad token before its first position, as its prefill's lookups took it.
    dsv41_bench_states.at(0).user = dsv41_handoff_made_state(2, 48u);
    const std::vector<uint32_t> three = dsv41_bench_states[0].user.tokens;
    const std::array<uint32_t, 3> of_three = {dsv41_step_history(5u, 0u, 0u), dsv41_step_history(5u, 0u, 1u),
                                              dsv41_step_history(5u, 0u, 2u)};
    dsv41_bench_states.at(0).user = dsv41_handoff_made_state(1, 49u);
    const std::vector<uint32_t> two = dsv41_bench_states[0].user.tokens;
    const std::array<uint32_t, 3> of_two = {dsv41_step_history(5u, 0u, 0u), dsv41_step_history(5u, 0u, 1u),
                                            dsv41_step_history(5u, 0u, 2u)};
    // An image's word in a state's ids is its position's pad token.
    dsv41_bench_states.at(0).user = dsv41_handoff_made_state(3, 50u);
    dsv41_bench_states[0].user.tokens[1] = 0x80000005u;
    const std::vector<uint32_t> four = dsv41_bench_states[0].user.tokens;
    const std::array<uint32_t, 3> of_four = {dsv41_step_history(5u, 0u, 0u), dsv41_step_history(5u, 0u, 1u),
                                             dsv41_step_history(5u, 0u, 2u)};
    constexpr uint32_t pad = TT_DSV41_ENGRAM_PAD_TOKEN;
    const bool padded = three.size() == 3u && of_three == std::array<uint32_t, 3>{three[1], three[0], pad} &&
                        two.size() == 2u && of_two == std::array<uint32_t, 3>{two[0], pad, pad} && four.size() == 4u &&
                        of_four == std::array<uint32_t, 3>{four[2], pad, four[0]};
    // A relay on a line with no reach lays every user at its state or draw again: it takes every entry's user named
    // fresh, and a set that would leave one standing is refused by name.
    std::vector<bool> named = dsv41_fresh_users(TT_EP32_CHIPS, false);
    named[dsv41_fresh_at(3u, 0u)] = true;
    named[dsv41_fresh_at(5u, 1u)] = true;
    std::string mixed;
    try {
        dsv41_require_whole_relay(named);
    } catch (const std::runtime_error &refusal) {
        mixed = refusal.what();
    }
    named[dsv41_fresh_at(5u, 0u)] = true;
    dsv41_require_whole_relay(named);
    dsv41_step_arrive({});
    dsv41_bench_state_table = table_before;
    dsv41_bench_states = states_before;
    dsv41_bench_state_arrivals = arrivals_before;
    dsv41_bench_state_at = at_before;
    dsv41_bench_state = had_state ? dsv41_bench_states.data() : nullptr;
    if (!first || !kept || !moved || !left) {
        fail("a relay's read of the table does not keep an entry's state unread while its arrival stands, or does not "
             "tell the entries whose state is new or left");
    }
    if (guarded.find("chip 5's user 0 (context 511) would commit from a row held at the group it is unscanned in: "
                     "its commits end at entry 615 of source") == std::string::npos) {
        fail("a relay's guard does not refuse a state that reached the table and would commit from a row held at "
             "the group it is unscanned in");
    }
    if (!padded) {
        fail("the line's history of a state of 2 or of 3 ids is not its tokens before its step's and the pad token "
             "before its first position");
    }
    if (mixed.find("a relay on a line with no reach (--carry-reach 0) lays every user at its state or draw again: "
                   "one that names 2 of the table's 3 entries' users fresh") == std::string::npos) {
        fail("a relay on a line with no reach that would leave a user standing is not refused by name");
    }
}

// A served request's top_k and top_p in its line, `ask` a served ask of neither at `position`: the two cut words
// (40 and what 0.95 cuts off 2^23), which an accept serves under the test rounds alone, and nothing else of the line;
// each of the two alone asks a filter and an ask of neither, or one that is not served, asks none and lays none; a
// top_p outside 0 to 1 is refused. And the load's lay of a chain's line (dsv41_bench_user_request) keeps a served
// line's words, where the bench's own flag lays its tested users'.
void dsv41_galaxy_cut_test(const Dsv41GalaxyAsk &ask, uint32_t position) {
    const auto fail = [](const char *what) { throw std::runtime_error(std::string("dsv41 galaxy test: ") + what); };
    const TtDsv41UserRequest plain = dsv41_galaxy_request(position, ask);
    Dsv41GalaxyAsk cut = ask;
    cut.top_k = 40;
    cut.top_p = 0.95f;
    const TtDsv41UserRequest tested = dsv41_galaxy_request(position, cut);
    const TtDsv41UserRequest uncut = dsv41_request_under(tested, {0u, 0u});
    if (tested.cut[0] != 40u || tested.cut[1] != 419431u || tested.forced != 0u ||
        std::memcmp(&plain, &uncut, sizeof(plain)) != 0 || plain.cut[0] != 0u || plain.cut[1] != 0u) {
        fail("a request's top_k and top_p are not its line's two cut words, or move another word of it");
    }
    if (dsv41_request_served(tested, position, TT_DSV41_SAMPLING_PLAIN) ||
        !dsv41_request_served(tested, position, TT_DSV41_SAMPLING_FILTERS) ||
        !dsv41_request_served(plain, position, TT_DSV41_SAMPLING_FILTERS)) {
        fail("a line with cut words is served without the test rounds, or not under them");
    }
    Dsv41GalaxyAsk counted = ask, massed = ask, unserved = cut;
    counted.top_k = 40;
    massed.top_p = 0.95f;
    unserved.served = false;
    const TtDsv41UserRequest ended = dsv41_galaxy_request(position, unserved);
    if (!dsv41_galaxy_filtered(cut) || !dsv41_galaxy_filtered(counted) || !dsv41_galaxy_filtered(massed) ||
        dsv41_galaxy_filtered(ask) || dsv41_galaxy_filtered(unserved) || dsv41_galaxy_filtered(Dsv41GalaxyAsk{}) ||
        ended.cut[0] != 0u || ended.cut[1] != 0u) {
        fail("an ask of a top_k or a top_p does not ask a filter, or one of neither or one not served does");
    }
    // A continuation's arm stages the same line: its record's with cut words under the test rounds alone.
    constexpr uint32_t rounds = TT_DSV41_SAMPLING_FILTERS, edits = TT_DSV41_SAMPLING_EDITS;
    if (!dsv41_latch_stages(tested, rounds) || dsv41_latch_stages(tested, TT_DSV41_SAMPLING_PLAIN) ||
        !dsv41_latch_stages(plain, rounds) || !dsv41_latch_stages(plain, TT_DSV41_SAMPLING_PLAIN) ||
        dsv41_latch_stages(ended, rounds)) {
        fail("the latch stages a line with cut words in a launch without the test rounds, or not in one with them");
    }
    // An ask's edits are its line's: a ban and a force by their values, served and staged where the rows take their
    // edits alone, beside cut words where the launch runs the test rounds too. Every served launch's rows take
    // them: a ban's line is served and staged by a launch whose asks ask no filter and by one that runs the rounds,
    // and a line with cut words by the second alone, as before.
    Dsv41GalaxyAsk barred = ask, held = cut;
    barred.edits[barred.edit_count++] = {7, false};
    held.edits[held.edit_count++] = {7, false};
    held.edits[held.edit_count++] = {9, true};
    const TtDsv41UserRequest ban = dsv41_galaxy_request(position, barred), both = dsv41_galaxy_request(position, held);
    const TtDsv41UserRequest unbarred = dsv41_request_edited(ban, Dsv41RowEdits{});
    if (ban.edits != 1u || ban.edit[0].value != TT_DSV41_EDIT_BAN || ban.edit[0].token != 7u ||
        std::memcmp(&unbarred, &plain, sizeof(plain)) != 0 || both.edits != 2u ||
        both.edit[1].value != TT_DSV41_EDIT_FORCE || both.edit[1].token != 9u || both.cut[0] != tested.cut[0] ||
        both.cut[1] != tested.cut[1]) {
        fail("an ask's edits are not its line's count and entries, or move another word of it");
    }
    if (!dsv41_request_served(ban, position, edits) || dsv41_request_served(ban, position, TT_DSV41_SAMPLING_PLAIN) ||
        dsv41_request_served(ban, position, rounds) || !dsv41_request_served(both, position, edits | rounds) ||
        dsv41_request_served(both, position, edits) || !dsv41_latch_stages(ban, edits) ||
        dsv41_latch_stages(ban, rounds) || !dsv41_latch_stages(both, edits | rounds) ||
        dsv41_latch_stages(both, rounds)) {
        fail("an ask's edits' line is served or staged where no row takes it, or not where the rows do");
    }
    for (const bool filters : {false, true}) {
        const uint32_t served = dsv41_galaxy_sampling(filters);
        if (!dsv41_request_served(ban, position, served) || !dsv41_latch_stages(ban, served) ||
            !dsv41_request_served(plain, position, served) || !dsv41_latch_stages(plain, served) ||
            dsv41_request_served(both, position, served) != filters || dsv41_latch_stages(both, served) != filters ||
            dsv41_request_served(tested, position, served) != filters ||
            dsv41_latch_stages(tested, served) != filters) {
            fail("a served launch does not serve and stage a ban's line whatever its asks, or its cut words' lines "
                 "by its test rounds");
        }
    }
    Dsv41GalaxyAsk unserved_edit = barred;
    unserved_edit.served = false;
    if (dsv41_galaxy_request(position, unserved_edit).edits != 0u) {
        fail("a user asked nothing lays an edit");
    }
    // An ask's near ties: an entry behind its edits where one is free and it asks no filter, from a drafter's window
    // past its prompt, and its pair's second user's a user's rows later.
    constexpr uint32_t gap = 0x3F000000u, prompt = 1000u;
    Dsv41GalaxyAsk near = barred, near_cut = cut, near_full = held;
    near.near = near_cut.near = near_full.near = gap;
    near.near_prompt = near_cut.near_prompt = near_full.near_prompt = prompt;
    const TtDsv41UserRequest neared = dsv41_galaxy_request(position, near),
                             full = dsv41_galaxy_request(position, near_full);
    const TtDsv41UserRequest follower = dsv41_galaxy_follower_request(neared, 4u);
    if (neared.edits != 2u || neared.edit[0].token != 7u || neared.edit[1].value != gap ||
        neared.edit[1].token != (TT_DSV41_EDIT_NEAR | (prompt + TT_DSV41_WINDOW)) ||
        follower.edit[1].token != neared.edit[1].token + 4u || follower.edit[0].token != 7u ||
        !dsv41_request_served(neared, position, edits) || !dsv41_latch_stages(neared, edits) ||
        dsv41_galaxy_request(position, near_cut).edits != 0u || full.edits != 2u ||
        full.edit[1].value != TT_DSV41_EDIT_FORCE) {
        fail("an ask's near ties are not its line's entry behind its edits from a window past its prompt, or are "
             "laid beside a filter or over an edit");
    }
    const auto wrong = [&](const char *what, const auto &change) {
        Dsv41GalaxyAsk bad = barred;
        change(bad);
        bool refused = false;
        try {
            (void)dsv41_galaxy_request(position, bad);
        } catch (const std::runtime_error &) {
            refused = true;
        }
        if (!refused) {
            fail((std::string("a launch asked ") + what + " is not refused").c_str());
        }
    };
    wrong("three edits", [](Dsv41GalaxyAsk &a) { a.edit_count = 3; });
    wrong("an edit of a token past the vocabulary",
          [](Dsv41GalaxyAsk &a) { a.edits[0].token = int32_t(TT_DSV41_VOCAB); });
    wrong("an edit of a token below 0", [](Dsv41GalaxyAsk &a) { a.edits[0].token = -1; });
    wrong("one token banned and forced", [](Dsv41GalaxyAsk &a) { a.edits[a.edit_count++] = {7, true}; });
    for (const float top_p : {0.0f, -0.5f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
        Dsv41GalaxyAsk bad = ask;
        bad.top_p = top_p;
        bool refused = false;
        try {
            (void)dsv41_galaxy_request(position, bad);
        } catch (const std::runtime_error &) {
            refused = true;
        }
        if (!refused) {
            fail("a launch asked a top_p outside 0 to 1 is not refused");
        }
    }
    // Block 0's user 1 is one --head-filters tests.
    const Dsv41TokenChain chain_before = dsv41_bench_token_chain;
    const Dsv41HeadOptions head_before = dsv41_bench_head;
    const uint32_t users = 2u * dsv41_user_rows;
    std::array<uint8_t, TT_EP32_CHIPS> block_chips{};
    std::iota(block_chips.begin(), block_chips.end(), uint8_t(0));
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    chain = {};
    chain.chip_users = users / dsv41_user_rows;
    chain.requests.assign(size_t(TT_EP32_CHIPS) * chain.chip_users, tested);
    dsv41_bench_head.filters.reset();
    const TtDsv41UserRequest served = dsv41_bench_user_request(block_chips, users, 0u, 1u);
    dsv41_bench_head.filters = Dsv41HeadFilters{5u, 0.5f, std::nullopt};
    const TtDsv41UserRequest bench = dsv41_bench_user_request(block_chips, users, 0u, 1u);
    const TtDsv41UserRequest bench_uncut = dsv41_request_under(bench, {0u, 0u});
    dsv41_bench_token_chain = chain_before;
    dsv41_bench_head = head_before;
    if (std::memcmp(&served, &tested, sizeof(tested)) != 0 || bench.cut[0] != 5u || bench.cut[1] != 1u << 22 ||
        std::memcmp(&plain, &bench_uncut, sizeof(plain)) != 0) {
        fail("the load's lay of a chain's line does not keep a served line's cut words, or the bench's flag does not "
             "lay its tested user's");
    }
}

// The reference's pick of a served ask's first reply token on a check launch's row (dsv41_galaxy_pick) and its line,
// `ask` a served ask at `position`. On a made row of the vocabulary's size at temperature 0.6 with top_k 40 and top_p
// 0.95: the line counts the pick's own id 1 of 1 and another id 0 of 1; with no test asked the pick is the sampling
// kernel's best under the noise key of the position after the user's and the tau of the row's scale; a greedy ask
// picks the row's top. On smaller made rows at temperature 2.0 over 64 seeds: a top_k of 2 moves the pick off the
// plain one at some seed, where the line says so and counts the plain id 0 of 1; and a top_p of 1e-6 (a share of 8
// of 2^23, under which no candidate but the top stands) picks the row's top at every seed, where the plain pick
// leaves it at some. Each made row's top is one token's alone.
void dsv41_galaxy_pick_test(const Dsv41GalaxyAsk &ask, uint32_t position) {
    const auto fail = [](const char *what) { throw std::runtime_error(std::string("dsv41 galaxy test: ") + what); };
    const auto bits = [](float value) { return std::bit_cast<uint32_t>(value); };
    std::mt19937 random(3011u);
    const auto made = [&](uint32_t tokens, float scale) {
        Dsv41HeadRowOut row{{}, {}, std::vector<uint32_t>(tokens), bits(scale)};
        for (uint32_t &logit : row.bits) {
            const uint32_t near = uint32_t(random() % tokens);
            const uint32_t steps = uint32_t(near < 4u    ? random() % 17u
                                            : near < 36u ? random() % 81u
                                                         : 80u + random() % 241u);
            logit = bits(-0.125f * float(steps) / scale);
        }
        row.bits[random() % tokens] = bits(0.125f / scale);
        return row;
    };
    const auto told = [](const std::string &line, const char *what) { return line.find(what) != std::string::npos; };
    const float scale = 0.37f;
    const Dsv41HeadRowOut whole = made(TT_DSV41_VOCAB, scale);
    const auto logit = [&](uint32_t token) { return whole.bits[token]; };
    Dsv41GalaxyAsk cut = ask;
    cut.temperature = bits(0.6f);
    cut.top_k = 40;
    cut.top_p = 0.95f;
    const Dsv41Filtered picked = dsv41_galaxy_pick(whole, position, cut);
    const std::string right = dsv41_galaxy_pick_line(0u, cut, picked, picked.token);
    const std::string wrong = dsv41_galaxy_pick_line(0u, cut, picked, picked.token + 1u);
    if (!told(right, "slot 0's first reply id against the reference's pick") || !told(right, "): 1 of 1 equal; ") ||
        !told(right, "(top_k 40, top_p 0.95, temperature 0.6)") || !told(wrong, "): 0 of 1 equal; ")) {
        fail("the line of a first reply id against the reference's pick does not count the pick's id 1 of 1, or "
             "another id 0 of 1");
    }
    Dsv41GalaxyAsk untested = cut, greedy = cut;
    untested.top_k = 0;
    untested.top_p = 1.0f;
    greedy.temperature = 0u;
    const Dsv41SampleRow sampled = dsv41_sample_row(0.6f, scale, cut.seed, position + 1u);
    if (dsv41_galaxy_pick(whole, position, untested).token !=
            dsv41_sample_best(TT_DSV41_VOCAB, 0u, sampled, logit).token ||
        dsv41_galaxy_pick(whole, position, greedy).token != dsv41_logits_top(TT_DSV41_VOCAB, 0u, logit).token) {
        fail("the reference's pick of an ask with no test is not the kernel's best at the position after its user's, "
             "or a greedy ask's is not the row's top");
    }
    constexpr uint32_t seeds = 64;
    const Dsv41HeadRowOut small = made(4096u, scale);
    uint32_t moved = 0, forced = 0, left = 0;
    for (uint32_t seed = 0; seed < seeds; ++seed) {
        Dsv41GalaxyAsk hot = ask;
        hot.temperature = bits(2.0f);
        hot.seed = seed;
        hot.top_p = 1.0f;
        Dsv41GalaxyAsk two = hot, top_alone = hot;
        two.top_k = 2;
        top_alone.top_p = 1e-6f;
        const Dsv41Filtered plain = dsv41_galaxy_pick(small, position, hot);
        const Dsv41Filtered counted = dsv41_galaxy_pick(small, position, two);
        const Dsv41Filtered massed = dsv41_galaxy_pick(small, position, top_alone);
        const std::string line = dsv41_galaxy_pick_line(0u, two, counted, plain.token);
        const bool off = counted.token != plain.token;
        if (off != told(line, "another id than the plain pick's") || off != told(line, "): 0 of 1 equal; ")) {
            fail("the line does not say whether a top_k moved the pick off the plain one");
        }
        moved += off;
        forced += massed.token == massed.top_token &&
                  told(dsv41_galaxy_pick_line(0u, top_alone, massed, massed.token), ", the row's top\n");
        left += plain.token != plain.top_token;
    }
    if (moved == 0 || forced != seeds || left == 0) {
        fail("over 64 seeds at temperature 2.0 a top_k of 2 never moves the pick, or a top_p of 1e-6 does not pick "
             "the row's top at every seed, or the plain pick never leaves it");
    }
}

// A served ask's forced tokens, a prompt's tail, as a launch lays them (tt-lab dsv41-step-bench --test), `ask` a
// served ask that forces none and `sources` the model's. An ask's forced word and its refusals by name: forced with
// no reply asked, no tail, a limit not past them, a token that is not the vocabulary's, more than a launch forces.
// Then a user's launch on the host, by the accept's proxy (dsv41_accept_commit) behind each draft step's rule
// (dsv41_draft_taken), its drafts right and a row under a force edit held to it: a tail of 6 and a reply of 3 commit
// the tail's 4 in the first verify and end at the limit in the third; a tail of the most a launch forces, a stop
// token its last and another inside it, commits those tokens and no other and its turn runs on; a tail past the
// launch's edge of an unscanned user commits the tokens to the edge and none behind, from a position before it; a
// tail short of the edge is followed by the reply to the edge. The ring the begin writes is the forced positions
// alone, across the ring's last slot too, every other slot of a device's ring standing. The chain takes forced
// tokens only as the line's word counts them and of the vocabulary. The bench's chain, tokens and head as they were.
void dsv41_galaxy_forced_test(const Dsv41GalaxyAsk &ask, uint32_t sources) {
    const auto fail = [](const std::string &what) {
        throw std::runtime_error("dsv41 galaxy test: forced tokens: " + what);
    };
    const uint32_t rows = dsv41_user_rows, users = 2u * rows, none = dsv41_sample_none.token;
    constexpr uint32_t stood = 77u;
    constexpr size_t at = 1;
    std::array<int32_t, 2u * TT_DSV41_RING_TOKENS> tail;
    std::iota(tail.begin(), tail.end(), 60001);
    const auto asked = [&](uint32_t forced, uint32_t reply) {
        Dsv41GalaxyAsk made = ask;
        made.forced = forced;
        made.max_tokens = forced + reply;
        made.tail = tail.data();
        return made;
    };
    const auto thrown = [](const std::function<void()> &call) {
        try {
            call();
        } catch (const std::runtime_error &refusal) {
            return std::string(refusal.what());
        }
        return std::string();
    };

    // The line's word, and the asks no line forces.
    constexpr uint32_t position = 15000u;
    const TtDsv41UserRequest line = dsv41_galaxy_request(position, asked(6u, 3u));
    TtDsv41UserRequest unforced = line;
    unforced.forced = 0u;
    Dsv41GalaxyAsk nine = ask;
    nine.max_tokens = 9u;
    const TtDsv41UserRequest of_nine = dsv41_galaxy_request(position, nine);
    if (line.forced != position + 6u || line.limit != position + 9u ||
        std::memcmp(&unforced, &of_nine, sizeof(unforced)) != 0 ||
        !dsv41_request_served(line, position, TT_DSV41_SAMPLING_PLAIN) ||
        dsv41_request_finish(line, uint32_t(ask.stops[0]), position + 6u) != 0u ||
        dsv41_request_finish(line, uint32_t(ask.stops[0]), position + 7u) != TT_DSV41_FINISH_STOP) {
        fail("an ask's forced word is not the position of its last forced token in a line its limit counts them in, "
             "or moves another word of the line");
    }
    Dsv41GalaxyAsk unserved = asked(6u, 3u), untailed = asked(6u, 3u), unlimited = asked(6u, 0u), stray = ask;
    unserved.served = false;
    untailed.tail = nullptr;
    stray.tail = tail.data();
    std::array<int32_t, 6> past = {60001, 60002, int32_t(TT_DSV41_VOCAB), 60004, 60005, 60006}, below = past;
    below[2] = -1;
    Dsv41GalaxyAsk over = asked(6u, 3u), under = asked(6u, 3u);
    over.tail = past.data();
    under.tail = below.data();
    const std::pair<Dsv41GalaxyAsk, const char *> refused[] = {
        {unserved, "forces 6 tokens on a user it asks no reply"},
        {untailed, "forces 6 tokens and holds no tail of them"},
        {unlimited, "forces 6 tokens under a limit of 6 tokens"},
        {over, "forces 6 tokens, and the one at 2 of them is no token of the vocabulary's"},
        {under, "forces 6 tokens, and the one at 2 of them is no token of the vocabulary's"},
        {stray, "holds a tail and forces no token of it"},
    };
    for (const auto &[bad, name] : refused) {
        if (dsv41_galaxy_forced_refusal(bad).find(name) == std::string::npos ||
            thrown([&] { (void)dsv41_galaxy_request(position, bad); }).find(name) == std::string::npos ||
            dsv41_galaxy_launch_forced_refusal(bad, 128u, 4u).find(name) == std::string::npos) {
            fail(std::string("an ask that ") + name + " is not refused by that name, as a line's and as a launch's");
        }
    }
    static_assert(dsv41_galaxy_forced_most(128u, 4u) == 249u && dsv41_galaxy_forced_most(124u, 4u) == 248u &&
                  dsv41_galaxy_forced_most(32u, 4u) == 64u && dsv41_galaxy_forced_most(128u, 6u) == 245u);
    if (!dsv41_galaxy_forced_refusal(ask).empty() || !dsv41_galaxy_forced_refusal(Dsv41GalaxyAsk{}).empty() ||
        !dsv41_galaxy_launch_forced_refusal(asked(249u, 3u), 128u, 4u).empty() ||
        dsv41_galaxy_launch_forced_refusal(asked(250u, 3u), 128u, 4u)
                .find("forces 250 tokens, over the 249 a launch forces of a user: its 64 verifies of 4 rows, and the "
                      "249 its ring's room lets a user reach") == std::string::npos ||
        !dsv41_galaxy_launch_forced_refusal(asked(64u, 3u), 32u, 4u).empty() ||
        dsv41_galaxy_launch_forced_refusal(asked(65u, 3u), 32u, 4u).find("over the 64 a launch forces") ==
            std::string::npos) {
        fail("an ask that forces none or the most a launch forces is refused, or one that forces a token more is not "
             "refused with its numbers");
    }

    const Dsv41TokenChain chain_before = dsv41_bench_token_chain;
    const std::vector<uint32_t> tokens_before = dsv41_bench_tokens;
    const Dsv41HeadOptions head_before = dsv41_bench_head;
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    // A served launch's rows take their edits (dsv41_galaxy_sampling).
    dsv41_bench_head.edits = true;
    dsv41_bench_head.state_edits.reset();
    dsv41_bench_head.filters.reset();
    const auto sampled = [](uint32_t q) { return 20000u + q % 4096u; };
    struct Laid {
        Dsv41Forcing forcing;
        Dsv41LaunchAsk launch;
    };
    // The chain's second user of chip 0 at `from`, its line's tokens past its anchor a draft step's, laid `made` as
    // a begin lays it for a launch that forces `most` at most.
    const auto lay = [&](uint32_t from, uint32_t edge, const Dsv41GalaxyAsk &made, uint32_t most) {
        chain = {};
        chain.chip_users = users / rows;
        chain.lines.resize(chain.chip_users);
        chain.requests.resize(chain.chip_users);
        chain.rings.resize(chain.chip_users);
        chain.ring_stands.resize(chain.chip_users);
        chain.x.assign(size_t(users) * TT_DSV41_DIM, uint16_t(0));
        dsv41_bench_tokens.assign(users, none);
        TtDsv41UserLine &user = chain.lines[at];
        user.position = from;
        user.read = from + 1u;
        std::fill(std::begin(user.token), std::end(user.token), none);
        for (uint32_t j = 0; j < rows; ++j) {
            user.token[j] = sampled(from + j);
        }
        const Dsv41Forcing forcing = dsv41_galaxy_forcing(from, edge, made.forced, most);
        const Dsv41LaunchAsk launch = dsv41_galaxy_launch_ask(from, edge, made, forcing);
        (void)dsv41_galaxy_lay_ask(chain, at, launch.ask);
        dsv41_galaxy_lay_forced(chain, at, made, forcing, [&](const uint32_t *tokens, uint32_t count) {
            dsv41_token_chain_forced(users, 0u, uint32_t(at), tokens, count, true, nullptr);
        });
        return Laid{forcing, launch};
    };
    // `verifies` verifies of that user, a draft step behind each: the tokens it commits.
    const auto run = [&](uint32_t verifies) {
        std::vector<uint32_t> committed;
        TtDsv41UserLine &user = chain.lines[at];
        TtDsv41UserRequest &request = chain.requests[at];
        for (uint32_t v = 0; v < verifies; ++v) {
            const Dsv41RowEdits edits = dsv41_request_edits(request);
            const bool held = edits.count == 1u && edits.edits[0].value == dsv41_edit_force;
            TtDsv41Sample bests[TT_DSV41_MAX_USER_ROWS];
            for (uint32_t j = 0; j < rows; ++j) {
                bests[j] = {0u, held ? edits.edits[0].token : sampled(user.position + 1u + j)};
            }
            const uint32_t *ring = chain.rings[at].empty() ? nullptr : chain.rings[at].data();
            const Dsv41Accepted made = dsv41_accept_commit(user, request, ring, rows, bests);
            committed.insert(committed.end(), made.commit.token, made.commit.token + dsv41_commit_count(made.commit.n));
            user = made.line;
            request = made.request;
            for (uint32_t j = 1; j < rows; ++j) {
                user.token[j] =
                    dsv41_draft_taken(request.forced, user.position, j) ? sampled(user.position + j) : user.token[j];
            }
        }
        return committed;
    };
    // The tail's first `forced` tokens, then the `reply` a user samples from the position behind them.
    const auto want = [&](uint32_t from, uint32_t forced, uint32_t reply) {
        std::vector<uint32_t> tokens(tail.begin(), tail.begin() + forced);
        for (uint32_t k = 0; k < reply; ++k) {
            tokens.push_back(sampled(from + forced + 1u + k));
        }
        return tokens;
    };
    // The ring a begin writes over a device's ring of `stood` in every slot: the tail's first `laid` tokens at the
    // positions past `from` and every other slot as it stood.
    const auto ring_written = [&](uint32_t from, uint32_t laid) {
        std::vector<uint32_t> device(TT_DSV41_RING_TOKENS, stood), wanted = device;
        const std::vector<uint32_t> &ring = chain.rings[at];
        if (laid == 0u) {
            return ring.empty();
        }
        uint32_t written = 0;
        for (const Dsv41RingRun &piece : dsv41_laid_ring_runs(from, chain.requests[at].forced, chain.ring_stands[at])) {
            std::copy_n(ring.begin() + piece.slot, piece.count, device.begin() + piece.slot);
            written += piece.count;
        }
        for (uint32_t k = 0; k < laid; ++k) {
            wanted[(from + 1u + k) % TT_DSV41_RING_TOKENS] = uint32_t(tail[k]);
        }
        return written == laid && device == wanted && chain.ring_stands[at] != 0 &&
               size_t(std::count(ring.begin(), ring.end(), none)) == ring.size() - laid;
    };
    std::string wrong;
    const auto held = [&](bool ok, const char *what) { wrong = wrong.empty() && !ok ? what : wrong; };

    // A tail of 6 and a reply of 3, no edge: 4 forced tokens in the first verify, the limit in the third.
    const Laid plain = lay(position, dsv41_no_edge, asked(6u, 3u), 64u);
    const TtDsv41UserLine begun = chain.lines[at];
    held(plain.forcing.count == 6u && !plain.forcing.stops && !plain.launch.bounded &&
             chain.requests[at].forced == position + 6u && chain.requests[at].limit == position + 9u &&
             begun.token[0] == sampled(position) && begun.token[1] == uint32_t(tail[0]) &&
             begun.token[rows - 1u] == uint32_t(tail[rows - 2u]) && ring_written(position, 6u),
         "a tail of 6 is not laid whole: its line's word, its line's tokens past its anchor and its ring's 6 slots");
    const std::string miscounted = thrown(
        [&] { dsv41_token_chain_forced(users, 0u, uint32_t(at), (const uint32_t *)tail.data(), 5u, true, nullptr); });
    const uint32_t invalid[6] = {60001u, 60002u, none, 60004u, 60005u, 60006u};
    const std::string unknown =
        thrown([&] { dsv41_token_chain_forced(users, 0u, uint32_t(at), invalid, 6u, true, nullptr); });
    held(miscounted.find("is laid 5 forced tokens under a request line that forces to position 15006") !=
                 std::string::npos &&
             unknown.find("is laid 6 forced tokens under a request line") != std::string::npos,
         "the chain takes fewer forced tokens than its line's word counts, or one that is no token");
    const std::vector<uint32_t> first = run(1u);
    std::vector<uint32_t> rest = run(2u);
    rest.insert(rest.begin(), first.begin(), first.end());
    held(first == want(position, 4u, 0u) && rest == want(position, 6u, 3u) &&
             chain.requests[at].state == TT_DSV41_FINISH_LIMIT && chain.lines[at].position == position + 9u,
         "a tail of 6 and a reply of 3 do not commit 4 forced tokens in the first verify and end at the limit, the "
         "reply the tokens sampled behind the tail");

    // The most a launch forces, 16, a stop token its last and its fourth: the 16 and no other, the turn running on.
    const int32_t fourth = tail[3], last = tail[15];
    tail[3] = ask.stops[1];
    tail[15] = ask.stops[0];
    const Laid stopped = lay(position, dsv41_no_edge, asked(16u, 4u), 16u);
    const TtDsv41UserRequest stop = chain.requests[at];
    const std::vector<uint32_t> forced = run(4u), behind = run(1u);
    held(stopped.forcing.count == 16u && stopped.forcing.stops && stopped.launch.bounded &&
             stopped.launch.end == position + 16u && stop.forced == position + 15u && stop.limit == position + 16u &&
             std::count(std::begin(stop.stop), std::end(stop.stop), none) == ptrdiff_t(TT_DSV41_REQUEST_STOPS) &&
             stop.edits == 1u && stop.edit[0].value == dsv41_edit_force && stop.edit[0].token == uint32_t(tail[15]) &&
             stop.cut[0] == 0u && stop.cut[1] == 0u &&
             dsv41_request_served(stop, position, dsv41_galaxy_sampling(false)) &&
             dsv41_request_served(stop, position, dsv41_galaxy_sampling(true)) && ring_written(position, 15u) &&
             forced == want(position, 16u, 0u) && behind.empty() && chain.requests[at].state == TT_DSV41_FINISH_LIMIT &&
             chain.lines[at].position == position + 16u,
         "a user asked the most a launch forces does not commit those tokens and no other, a stop token among them "
         "and the last, its line ended at the last by the limit");
    tail[3] = fourth;
    tail[15] = last;

    // An unscanned user 8 positions before its launch's edge, a tail of 12: the 8 to the edge, none behind.
    constexpr uint32_t near = 1017u, edge = 1025u;
    const Laid edged = lay(near, dsv41_unscanned_edge(near, sources), asked(12u, 3u), 64u);
    const std::vector<uint32_t> to_edge = run(2u), over_edge = run(1u);
    held(dsv41_unscanned_edge(near, sources) == edge && edged.forcing.count == 8u && edged.forcing.stops &&
             edged.launch.bounded && edged.launch.end == edge &&
             dsv41_held_refusal("", near, sources, edged.launch.end).empty() && to_edge == want(near, 8u, 0u) &&
             over_edge.empty() && chain.lines[at].position == edge,
         "a tail past its user's launch's edge is not forced to the edge and stopped there");
    // One position before the edge of the first source: the one token, by the stop's line alone, and no ring.
    const Laid one = lay(511u, dsv41_unscanned_edge(511u, sources), asked(5u, 3u), 64u);
    const bool unringed =
        chain.rings[at].empty() && chain.requests[at].forced == 0u && chain.requests[at].limit == 512u;
    held(one.forcing.count == 1u && one.forcing.stops && unringed && run(2u) == want(511u, 1u, 0u) &&
             chain.lines[at].position == 512u,
         "a tail from a position before its user's edge does not commit its one token to the edge");
    // A tail of 3 short of the edge and a reply over it: the tail, then the reply to the edge, bounded there.
    const Laid short_of = lay(near, edge, asked(3u, 20u), 64u);
    held(short_of.forcing.count == 3u && !short_of.forcing.stops && short_of.launch.bounded &&
             short_of.launch.end == edge && chain.requests[at].forced == near + 3u &&
             chain.requests[at].limit == edge && run(3u) == want(near, 3u, 5u) &&
             chain.requests[at].state == TT_DSV41_FINISH_LIMIT,
         "a tail short of its user's edge is not followed by its reply to the edge");
    // A ring's forced positions across its last slot, and the bench's ring whole.
    constexpr uint32_t wraps = 58u * TT_DSV41_RING_TOKENS + 250u;
    (void)lay(wraps, dsv41_no_edge, asked(10u, 3u), 64u);
    const std::array<Dsv41RingRun, 2> across = dsv41_laid_ring_runs(wraps, wraps + 10u, true),
                                      whole = dsv41_laid_ring_runs(wraps, wraps + 10u, false);
    held(ring_written(wraps, 10u) && across[0].slot == 251u && across[0].count == 5u && across[1].slot == 0u &&
             across[1].count == 5u && whole[0].slot == 0u && whole[0].count == TT_DSV41_RING_TOKENS &&
             whole[1].count == 0u && thrown([&] {
                                         (void)dsv41_laid_ring_runs(wraps, wraps, true);
                                     }).find("1 to 256 forced positions") != std::string::npos,
         "a ring's forced positions across its last slot are not two runs of them alone, the bench's ring is not "
         "written whole, or a standing ring with no forced position is laid");
    dsv41_bench_token_chain = chain_before;
    dsv41_bench_tokens = tokens_before;
    dsv41_bench_head = head_before;
    if (!wrong.empty()) {
        fail(wrong);
    }
    std::printf("dsv41 galaxy test: a served ask's forced tokens: its line's word and its refusals by name; on the "
                "accept's proxy a tail of 6 commits %u in its first verify and its reply follows to the limit, a tail "
                "of the most a launch forces (16, a stop token its last) commits those and no other with its turn "
                "running on, a tail past an unscanned user's edge is forced to the edge (8 tokens, and 1 from the "
                "position before it) and one short of it is followed by its reply to the edge; a begin writes the "
                "forced positions of a ring alone, across its last slot too\n",
                rows);
}

// A tail's image words as its user's staged ids (tt-lab dsv41-step-bench --test), `ask` a served ask that forces
// none. The forced refusals take the user's own staged ids and refuse them as no token without them, another user's
// by its place. A state that ends on an image's word with a tail of two more and two tokens: the words staged at the
// user's next ids in their order, the tokens as they are, the words kept for the takes, which give each staged id
// back as its word and any other token as it is; a later begin's of the same words the same; a tail of tokens its
// own; a word past the state's rows, and one behind a token, refused by name. A stop moved back from an image's row
// to the token before it, and refused where none is; at every multiple of 4 that has an edge at `sources` sources,
// 3 rows whose words are all past the step's token taken (dsv41_galaxy_edge_takes). Then the chain's user laid that
// tail: its ring and its line's tokens past its anchor the staged ids, its rows' x their tail rows (dsv41_staged_row),
// and the accept's proxy committing them as given, which the takes give back as the tail. The bench's chain, tokens,
// states and head as they were.
void dsv41_galaxy_staged_test(const Dsv41GalaxyAsk &ask, uint32_t sources) {
    const auto thrown = [](const std::function<void()> &call) {
        try {
            call();
        } catch (const std::runtime_error &refusal) {
            return std::string(refusal.what());
        }
        return std::string();
    };
    std::string wrong;
    const auto held = [&](bool ok, const char *what) { wrong = wrong.empty() && !ok ? what : wrong; };
    constexpr uint32_t position = 15000u;
    // Image words: bit 31 (dsv41_image_wire.h), each its position's.
    constexpr int32_t w0 = int32_t(0x80000101u), w1 = int32_t(0x80000102u), w2 = int32_t(0x80000103u),
                      w3 = int32_t(0x80000104u);
    const uint32_t id = dsv41_dram_tail_id(5u, 0u);
    const auto asked = [&](const int32_t *tail, uint32_t forced) {
        Dsv41GalaxyAsk made = ask;
        made.forced = forced;
        made.max_tokens = forced + 3u;
        made.tail = tail;
        return made;
    };

    // The refusals: the user's own staged ids, and none of another's.
    const std::array<int32_t, 4> own = {int32_t(id + 1u), int32_t(id + 2u), 60003, 60004},
                                 other = {int32_t(id + 3u), int32_t(id + 2u), 60003, 60004};
    const std::string staged_refused = dsv41_galaxy_forced_refusal(asked(own.data(), 4u));
    held(dsv41_galaxy_forced_refusal(asked(own.data(), 4u), id).empty() &&
             dsv41_galaxy_launch_forced_refusal(asked(own.data(), 4u), 128u, 4u, id).empty() &&
             dsv41_galaxy_request(position, asked(own.data(), 4u), id).forced == position + 4u &&
             staged_refused.find("the one at 0 of them is no token of the vocabulary's") != std::string::npos &&
             staged_refused.find("and no staged id of its user's") != std::string::npos &&
             dsv41_galaxy_forced_refusal(asked(other.data(), 4u), id).find("the one at 0 of them") != std::string::npos,
         "an ask's forced staged ids are refused as its user's own, or taken without them or as another user's");

    // The words staged: a state that ends on w0, its tail w1, w2 and two tokens.
    std::array<int32_t, dsv41_dram_tail_rows> word = {w0};
    Dsv41GalaxyTailWords words{id, dsv41_dram_tail_rows, 1u, true, word.data()};
    const std::array<int32_t, 4> tail = {w1, w2, 60003, 60004};
    std::array<int32_t, 8> into{}, again{};
    const int32_t *laid = dsv41_galaxy_staged_tail(asked(tail.data(), 4u), words, into.data(), 8u, "an ask");
    const int32_t *relaid = dsv41_galaxy_staged_tail(asked(tail.data(), 4u), words, again.data(), 8u, "an ask");
    held(laid == into.data() && std::equal(own.begin(), own.end(), into.begin()) && relaid == again.data() &&
             again == into && words.count == 3u && word[1] == w1 && word[2] == w2 &&
             dsv41_galaxy_taken_id(words, id) == w0 && dsv41_galaxy_taken_id(words, id + 1u) == w1 &&
             dsv41_galaxy_taken_id(words, id + 2u) == w2 && dsv41_galaxy_taken_id(words, id + 3u) == int32_t(id + 3u) &&
             dsv41_galaxy_taken_id(words, 60003u) == 60003,
         "a tail's image words are not their state's next staged ids in order, kept for the takes, the tokens as "
         "they are, or a take does not give a staged id back as its word");
    const std::array<int32_t, 3> tokens = {60001, 60002, 60003}, four = {w3, 60002, 60003}, behind = {60001, w1, 60003};
    std::array<int32_t, dsv41_dram_tail_rows> fresh_word = {};
    Dsv41GalaxyTailWords fresh{id, 2u, 0u, false, fresh_word.data()};
    held(dsv41_galaxy_staged_tail(asked(tokens.data(), 3u), words, into.data(), 8u, "an ask") == tokens.data() &&
             thrown([&] {
                 (void)dsv41_galaxy_staged_tail(asked(four.data(), 3u), words, into.data(), 8u, "an ask");
             }).find("an ask forces an image's word at 0 of its tail, past the 3 tail rows") != std::string::npos &&
             thrown([&] {
                 (void)dsv41_galaxy_staged_tail(asked(behind.data(), 3u), fresh, into.data(), 8u, "an ask");
             }).find("behind a token of the tail") != std::string::npos,
         "a tail of tokens is not its own, or a word past its state's rows or behind a token is not refused by name");

    // A stop that lands on an image's row moves back to the token before it; none before it is refused.
    const std::array<int32_t, 4> inside = {60001, int32_t(id + 1u), int32_t(id + 2u), 60004};
    const Dsv41Forcing moved = dsv41_galaxy_staged_forcing({3u, true}, inside.data(), "an ask"),
                       kept = dsv41_galaxy_staged_forcing({3u, false}, inside.data(), "an ask"),
                       whole = dsv41_galaxy_staged_forcing({4u, true}, inside.data(), "an ask");
    held(moved.count == 1u && moved.stops && kept.count == 3u && whole.count == 4u &&
             thrown([&] {
                 (void)dsv41_galaxy_staged_forcing({2u, true}, own.data(), "an ask");
             }).find("an ask stops its user inside its tail's image words") != std::string::npos,
         "a stop on an image's row is not moved back to the tail's token before it, or one with none is not refused");

    uint32_t edged = 0;
    bool taken = true;
    for (uint32_t context = 0; context < 4u * dsv41_step_group_entries; context += 4u) {
        const uint32_t edge = dsv41_unscanned_edge(context, sources);
        edged += edge != dsv41_no_edge;
        taken = taken && dsv41_galaxy_edge_takes(dsv41_dram_tail_rows, false, context, edge);
    }
    held(taken && edged == 2u * dsv41_step_group_entries / 4u,
         "a state at a multiple of 4 with an edge refuses 3 rows past its step's token");

    // The chain's user laid that tail, its state's tail rows the lay's.
    const Dsv41TokenChain chain_before = dsv41_bench_token_chain;
    const std::vector<uint32_t> tokens_before = dsv41_bench_tokens;
    const std::vector<Dsv41BenchState> states_before = dsv41_bench_states;
    const uint32_t rows_before = dsv41_bench_state_rows;
    const Dsv41HeadOptions head_before = dsv41_bench_head;
    const uint32_t rows = dsv41_user_rows, users = 2u * rows, none = dsv41_sample_none.token;
    constexpr size_t at = 1;
    dsv41_bench_head.edits = true;
    dsv41_bench_head.state_edits.reset();
    dsv41_bench_head.filters.reset();
    Dsv41BenchState state{};
    state.user.tokens = {11u, 12u, uint32_t(w0)};
    state.user.tail_rows.resize(size_t(dsv41_dram_tail_rows) * TT_DSV41_DIM);
    for (size_t i = 0; i < state.user.tail_rows.size(); ++i) {
        state.user.tail_rows[i] = uint16_t(0x3C00u + i % 1013u);
    }
    state.placed = true;
    state.block_user = uint32_t(at);
    state.chip_user = uint32_t(at);
    dsv41_bench_states = {state};
    dsv41_bench_state_rows = users;
    const uint32_t first = dsv41_state_tail_id(state, 0u);
    std::array<int32_t, dsv41_dram_tail_rows> chain_word = {w0};
    Dsv41GalaxyTailWords chain_words{first, dsv41_dram_tail_rows, 1u, true, chain_word.data()};
    std::array<int32_t, 8> chain_tail{};
    (void)dsv41_galaxy_staged_tail(asked(tail.data(), 4u), chain_words, chain_tail.data(), 8u, "an ask");
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    chain = {};
    chain.chip_users = users / rows;
    chain.lines.resize(chain.chip_users);
    chain.requests.resize(chain.chip_users);
    chain.rings.resize(chain.chip_users);
    chain.ring_stands.resize(chain.chip_users);
    chain.x.assign(size_t(users) * TT_DSV41_DIM, uint16_t(0));
    dsv41_bench_tokens.assign(users, none);
    TtDsv41UserLine &user = chain.lines[at];
    user.position = position;
    user.read = position + 1u;
    std::fill(std::begin(user.token), std::end(user.token), first);
    const Dsv41GalaxyAsk staged = asked(chain_tail.data(), 4u);
    const Dsv41Forcing forcing = dsv41_galaxy_staged_forcing(
        dsv41_galaxy_forcing(position, dsv41_no_edge, staged.forced, 64u), staged.tail, "an ask");
    const Dsv41LaunchAsk launch = dsv41_galaxy_launch_ask(position, dsv41_no_edge, staged, forcing);
    (void)dsv41_galaxy_lay_ask(chain, at, launch.ask, first);
    dsv41_galaxy_lay_forced(chain, at, staged, forcing, [&](const uint32_t *forced, uint32_t count) {
        dsv41_token_chain_forced(users, 0u, uint32_t(at), forced, count, true, nullptr);
    });
    const auto x_of = [&](uint32_t j) {
        return std::vector<uint16_t>(chain.x.begin() + ptrdiff_t(at * rows + j) * TT_DSV41_DIM,
                                     chain.x.begin() + ptrdiff_t(at * rows + j + 1u) * TT_DSV41_DIM);
    };
    const auto tail_row = [&](uint32_t k) {
        return std::vector<uint16_t>(state.user.tail_rows.begin() + ptrdiff_t(k) * TT_DSV41_DIM,
                                     state.user.tail_rows.begin() + ptrdiff_t(k + 1u) * TT_DSV41_DIM);
    };
    const std::vector<uint32_t> &ring = chain.rings[at];
    held(ring.size() == TT_DSV41_RING_TOKENS && ring[(position + 1u) % TT_DSV41_RING_TOKENS] == first + 1u &&
             ring[(position + 2u) % TT_DSV41_RING_TOKENS] == first + 2u &&
             ring[(position + 3u) % TT_DSV41_RING_TOKENS] == 60003u && user.token[1] == first + 1u &&
             user.token[2] == first + 2u && x_of(1u) == tail_row(1u) && x_of(2u) == tail_row(2u) &&
             chain.requests[at].forced == position + 4u,
         "a staged tail is not laid in its user's ring and line as its staged ids, or its rows do not take their "
         "tail rows as their x");
    TtDsv41Sample bests[TT_DSV41_MAX_USER_ROWS];
    for (uint32_t j = 0; j < rows; ++j) {
        bests[j] = {0u, 20000u + j};
    }
    const Dsv41Accepted made = dsv41_accept_commit(user, chain.requests[at], ring.data(), rows, bests);
    std::vector<int32_t> given;
    for (uint32_t k = 0; k < dsv41_commit_count(made.commit.n); ++k) {
        given.push_back(dsv41_galaxy_taken_id(chain_words, made.commit.token[k]));
    }
    held(dsv41_commit_count(made.commit.n) == rows && std::equal(given.begin(), given.end(), tail.begin()) &&
             made.line.position == position + rows,
         "the accept does not commit a staged tail as given, or its takes do not give back the prompt's tail");
    dsv41_bench_token_chain = chain_before;
    dsv41_bench_tokens = tokens_before;
    dsv41_bench_states = states_before;
    dsv41_bench_state_rows = rows_before;
    dsv41_bench_head = head_before;
    if (!wrong.empty()) {
        throw std::runtime_error(std::string("dsv41 galaxy test: staged tails: ") + wrong);
    }
    std::printf("dsv41 galaxy test: a tail's image words: the forced refusals take a user's own staged ids alone; "
                "a state that ends on an image's word stages its tail's two more at its next ids, its takes give "
                "them back, a word past its rows or behind a token is refused; a stop on an image's row moves back "
                "to the token before it, and 3 rows past a step's token are taken at the %u multiples of 4 with an "
                "edge; the chain lays the staged ids in the ring and line, its rows take their tail rows, and the "
                "accept's proxy commits the %u forced tokens a verify holds as the prompt's tail\n",
                edged, rows);
}

// tt-lab dsv41-step-bench --test's part of the seam: a request's line as the accept reads it (served, its limit the
// reply's last token's position, the end token and the request's stops ending it), the step bench's --state-limit
// and --state-stop line that of a served request with its end token alone, a continuation's arm's line that of
// --latch-limit under --state-stop at the position its user's take read, a taken record's statuses as the device's
// answers, the chain's line of the served
// user alone taking the request's temperature and seed, a user that is asked nothing laid ended at its position with
// its line as it was, a request line's states as the server's finishes, a request's top_k and top_p as its line's
// cut words (served under the test rounds alone, standing through the load's lay of a chain's line, none of an ask
// of neither), the reference's pick of a first reply id on a check launch's row and its line
// (dsv41_galaxy_pick_test), a served ask's forced tokens as a launch lays them (dsv41_galaxy_forced_test), a line
// with --control, one with --state-temperature and --state-seed, one with --state-limit and --state-stop, one with
// --head-filters and one with --carry-fresh each refused by name, --served-ids refused by the bench alone and a
// report's token ids left out
// of a line that tells none, and the launch's shape of the bench's globals as it was after them.
void dsv41_galaxy_seam_test() {
    const auto fail = [](const char *what) { throw std::runtime_error(std::string("dsv41 galaxy test: ") + what); };
    const Dsv41LaunchShape before = dsv41_launch_shape();
    Dsv41GalaxyAsk ask{};
    ask.served = true;
    ask.temperature = std::bit_cast<uint32_t>(0.5f);
    ask.seed = 0x0123456789abcdefull;
    ask.max_tokens = 3;
    ask.stops[0] = 1;
    ask.stops[1] = 77;
    ask.stop_count = 2;
    ask.top_p = 1.0f;
    const uint32_t position = 99747;
    const TtDsv41UserRequest request = dsv41_galaxy_request(position, ask);
    const bool stops_held = request.stop[0] == 1u && request.stop[1] == 77u &&
                            request.stop[2] == dsv41_sample_none.token && request.stop[3] == dsv41_sample_none.token;
    if (!dsv41_request_served(request, position, TT_DSV41_SAMPLING_PLAIN) || request.state != 0u ||
        request.limit != position + 3u || !stops_held) {
        fail("a request line is not one an accept serves, with the reply's limit and its stops");
    }
    if (dsv41_request_finish(request, 5u, position + 2u) != 0u ||
        dsv41_request_finish(request, 5u, position + 3u) != TT_DSV41_FINISH_LIMIT ||
        dsv41_request_finish(request, 77u, position + 1u) != TT_DSV41_FINISH_STOP ||
        dsv41_request_finish(request, 1u, position + 3u) != TT_DSV41_FINISH_STOP) {
        fail("a request line does not end its reply at its third token or at a stop token");
    }
    Dsv41GalaxyAsk ended_alone = ask;
    ended_alone.stop_count = 1;
    const TtDsv41UserRequest alone = dsv41_galaxy_request(position, ended_alone);
    const TtDsv41UserRequest asked = dsv41_request_asked(position, ask.max_tokens, uint32_t(ask.stops[0]));
    if (std::memcmp(&asked, &alone, sizeof(alone)) != 0) {
        fail("the step bench's --state-limit and --state-stop lay another line than a served request's with its end "
             "token alone");
    }
    // A continuation's arm stages the same form at the position its user's take read: the line --latch-limit lays
    // at a paused twin's pause under --state-stop, one the edge's latch applies there and refuses at its limit.
    Dsv41GalaxyAsk next = ended_alone;
    next.max_tokens = 6;
    const uint32_t taken_at = position + ask.max_tokens;
    const TtDsv41UserRequest armed = dsv41_galaxy_request(taken_at, next);
    const TtDsv41UserRequest twin = dsv41_request_asked(taken_at, next.max_tokens, uint32_t(next.stops[0]));
    if (std::memcmp(&armed, &twin, sizeof(twin)) != 0 || armed.state != 0u ||
        !dsv41_request_served(armed, taken_at, TT_DSV41_SAMPLING_PLAIN) ||
        dsv41_request_served(armed, taken_at + next.max_tokens, TT_DSV41_SAMPLING_PLAIN)) {
        fail("a continuation's arm stages another line than the paused twin's --latch-limit and --state-stop, or "
             "one the latch does not apply at its user's position and refuse at its limit");
    }
    if (dsv41_galaxy_armed(TT_DSV41_LATCH_APPLIED) != Dsv41GalaxyArmed::applied ||
        dsv41_galaxy_armed(TT_DSV41_LATCH_UNSERVED) != Dsv41GalaxyArmed::unserved ||
        dsv41_galaxy_armed(TT_DSV41_LATCH_RUNNING) != Dsv41GalaxyArmed::running) {
        fail("a taken record's status is not its answer");
    }
    // A take's bracket: a verify is an even step, so an odd count of steps done is a draft step running.
    static_assert(dsv41_kind_of_step(0u) == 0u && dsv41_kind_of_step(1u) == 1u);
    if (!dsv41_galaxy_take_stands(1u, 1u, 26u) || !dsv41_galaxy_take_stands(25u, 25u, 26u) ||
        !dsv41_galaxy_take_stands(26u, 26u, 26u) || dsv41_galaxy_take_stands(0u, 0u, 26u) ||
        dsv41_galaxy_take_stands(2u, 2u, 26u) || dsv41_galaxy_take_stands(1u, 2u, 26u) ||
        dsv41_galaxy_take_stands(1u, 3u, 26u)) {
        fail("a take stands on another bracket than one odd count of steps done, or the launch's steps");
    }
    bool pending = false;
    try {
        (void)dsv41_galaxy_armed(TT_DSV41_LATCH_PENDING);
    } catch (const std::runtime_error &) {
        pending = true;
    }
    if (!pending) {
        fail("a record taken with no status is given an answer");
    }
    dsv41_galaxy_cut_test(ask, position);
    dsv41_galaxy_pick_test(ask, position);
    dsv41_galaxy_forced_test(ask, dsv41_handoff_state_shape().sources);
    dsv41_galaxy_staged_test(ask, dsv41_handoff_state_shape().sources);
    // Zero stop tokens is valid (ignore_eos with no custom stop tokens): all four slots hold none.
    {
        Dsv41GalaxyAsk no_stops = ask;
        no_stops.stop_count = 0;
        const TtDsv41UserRequest laid = dsv41_galaxy_request(position, no_stops);
        if (!dsv41_request_served(laid, position, TT_DSV41_SAMPLING_PLAIN) ||
            std::count(std::begin(laid.stop), std::end(laid.stop), dsv41_sample_none.token) !=
                ptrdiff_t(TT_DSV41_REQUEST_STOPS)) {
            fail("a launch asked 0 stop tokens (ignore_eos) is not served with all stop slots none");
        }
    }
    // Synthetic acceptance length is laid in penalty[0], served, staged, and inherited by a pair's follower.
    {
        Dsv41GalaxyAsk synth = ask;
        synth.accept_milli = 2500u;
        const TtDsv41UserRequest laid = dsv41_galaxy_request(position, synth);
        const TtDsv41UserRequest follow = dsv41_galaxy_follower_request(laid, 4u);
        if (laid.penalty[0] != 2500u || follow.penalty[0] != 2500u ||
            !dsv41_request_served(laid, position, TT_DSV41_SAMPLING_EDITS) ||
            !dsv41_latch_stages(laid, TT_DSV41_SAMPLING_EDITS)) {
            fail("accept_milli is not laid, served, staged, or inherited by a follower");
        }
        Dsv41GalaxyAsk bad_synth = ask;
        bad_synth.accept_milli = 999u;
        bool bad_refused = false;
        try {
            (void)dsv41_galaxy_request(position, bad_synth);
        } catch (const std::runtime_error &) {
            bad_refused = true;
        }
        if (!bad_refused) {
            fail("an out-of-range accept_milli is not refused");
        }
    }
    {
        Dsv41GalaxyAsk bad = ask;
        bad.stop_count = TT_DSV41_REQUEST_STOPS + 1u;
        bool refused = false;
        try {
            (void)dsv41_galaxy_request(position, bad);
        } catch (const std::runtime_error &) {
            refused = true;
        }
        if (!refused) {
            fail("a launch asked stop tokens past the request line's is not refused");
        }
    }
    Dsv41TokenChain chain;
    chain.lines.resize(2);
    chain.requests.resize(2);
    for (size_t at = 0; at < 2; ++at) {
        chain.lines[at].position = position + uint32_t(at);
        chain.lines[at].token[0] = 5u + uint32_t(at);
        chain.lines[at].read = position + 1u;
    }
    const Dsv41TokenChain made = chain;
    if (dsv41_galaxy_lay_ask(chain, 1, ask) != position + 1u) {
        fail("the served user's position is not its line's");
    }
    TtDsv41UserLine want = made.lines[1];
    want.temperature = ask.temperature;
    want.seed = ask.seed;
    if (std::memcmp(&chain.lines[1], &want, sizeof(want)) != 0 ||
        std::memcmp(&chain.lines[0], &made.lines[0], sizeof(want)) != 0 ||
        std::memcmp(&chain.requests[0], &made.requests[0], sizeof(TtDsv41UserRequest)) != 0 ||
        chain.requests[1].limit != position + 1u + 3u) {
        fail("a served user's lay changed more of the chain than its line's temperature and seed and its request");
    }
    // Asked nothing: the accept serves the line as a finished user's, and the chain's line stands.
    const TtDsv41UserRequest ended = dsv41_galaxy_request(position, Dsv41GalaxyAsk{});
    if (!dsv41_request_served(ended, position, TT_DSV41_SAMPLING_PLAIN) || ended.state != TT_DSV41_FINISH_LIMIT ||
        ended.limit != position) {
        fail("a user that is asked nothing is not laid ended at its position");
    }
    if (dsv41_galaxy_lay_ask(chain, 0, Dsv41GalaxyAsk{}) != position ||
        std::memcmp(&chain.lines[0], &made.lines[0], sizeof(want)) != 0 ||
        chain.requests[0].state != TT_DSV41_FINISH_LIMIT || chain.requests[0].limit != position) {
        fail("the lay of a user that is asked nothing moved its line, or left its request line running");
    }
    // A pair, its second user a user's rows past its first: it holds that user's request line but for the forced
    // word, its limit as far past its own position, and its line that user's sampling. The accept writes the
    // pair's turn's state into both lines: a second user left ended would run from a token on with its limit
    // behind it, a line no accept serves.
    Dsv41TokenChain pair = made;
    pair.lines[1].position = position + 4u;
    (void)dsv41_galaxy_lay_ask(pair, 0, ask);
    pair.requests[0].forced = position + 1u;
    dsv41_galaxy_lay_follower(pair, 0);
    TtDsv41UserRequest second = pair.requests[0];
    second.forced = 0u;
    second.limit += 4u;
    TtDsv41UserRequest left = dsv41_galaxy_request(position + 4u, Dsv41GalaxyAsk{});
    left.state = 0u;
    if (std::memcmp(&pair.requests[1], &second, sizeof(second)) != 0 || pair.lines[1].position != position + 4u ||
        pair.lines[1].temperature != ask.temperature || pair.lines[1].seed != ask.seed ||
        !dsv41_request_served(pair.requests[1], position + 5u, TT_DSV41_SAMPLING_EDITS) ||
        dsv41_request_served(left, position + 5u, TT_DSV41_SAMPLING_EDITS)) {
        fail("a pair's second user is not laid its first user's request line at its own position");
    }
    if (dsv41_galaxy_finish(0u) != Dsv41Finish::none ||
        dsv41_galaxy_finish(TT_DSV41_FINISH_STOP) != Dsv41Finish::stop ||
        dsv41_galaxy_finish(TT_DSV41_FINISH_LIMIT) != Dsv41Finish::limit) {
        fail("a request line's state is not its finish");
    }
    bool unknown = false;
    try {
        (void)dsv41_galaxy_finish(TT_DSV41_FINISH_LIMIT + 1u);
    } catch (const std::runtime_error &) {
        unknown = true;
    }
    const auto refusal_of = [](const Dsv41StepOptions &line) {
        try {
            (void)dsv41_galaxy_bench_seam(line);
        } catch (const std::invalid_argument &refusal) {
            return std::string(refusal.what());
        }
        return std::string();
    };
    Dsv41StepOptions controlled{};
    controlled.head.control = 0u;
    if (refusal_of(controlled).find("--control is the step bench's alone") == std::string::npos) {
        fail("a served launch's line with --control is not refused by name");
    }
    Dsv41StepOptions sampled{};
    sampled.head.state_sampling = Dsv41StateSampling{0.7f, 7u};
    if (refusal_of(sampled).find("--state-temperature and --state-seed are the step bench's alone") ==
        std::string::npos) {
        fail("a served launch's line with --state-temperature and --state-seed is not refused by name");
    }
    Dsv41StepOptions asked_line{};
    asked_line.head.state_ask = Dsv41StateAsk{5u, 1u, 0u};
    if (refusal_of(asked_line).find("--state-limit and --state-stop are the step bench's alone") == std::string::npos) {
        fail("a served launch's line with --state-limit and --state-stop is not refused by name");
    }
    Dsv41StepOptions filtered{};
    filtered.head.filters = Dsv41HeadFilters{40u, 0.95f, std::nullopt};
    if (refusal_of(filtered).find("--head-filters is the step bench's alone") == std::string::npos) {
        fail("a served launch's line with --head-filters is not refused by name");
    }
    Dsv41StepOptions swapped{};
    swapped.head.carry_fresh = Dsv41CarryFresh{0u, 1u, 4096u};
    if (refusal_of(swapped).find("--carry-fresh is the step bench's alone") == std::string::npos) {
        fail("a served launch's line with --carry-fresh is not refused by name");
    }
    // A line whose launch keeps no nonce for the test rounds is refused at its start, the deepest that keeps them not
    // by that name.
    Dsv41StepOptions deep{};
    deep.layers = TT_DSV41_STEP_WAVE_LAYERS - TT_DSV41_FILTER_ROUNDS - 1u;
    const std::string unfit = dsv41_galaxy_rounds_unfit(deep.layers);
    Dsv41StepOptions deepest = deep;
    deepest.layers = deep.layers - 1u;
    if (refusal_of(deep).find(unfit + ": a served request may ask") == std::string::npos ||
        refusal_of(deepest).find("test rounds") != std::string::npos || refusal_of(deepest).empty()) {
        fail("a served line whose launch keeps no nonce for the test rounds is not refused by name at its start, or "
             "the deepest that keeps them is");
    }
    // A row's edits by flag are the step bench's looped launch's: the seam refuses a line with one, and so does the
    // step bench without a loop, before it reaches a Galaxy.
    Dsv41StepOptions edited{};
    edited.head.state_edits = Dsv41StateEdits{7u, std::nullopt, std::nullopt};
    bool unedited = false;
    try {
        run_dsv41_step_bench(edited);
    } catch (const std::runtime_error &refusal) {
        unedited = std::string(refusal.what()).find("are a looped launch's (--steps)") != std::string::npos;
    }
    if (!unedited ||
        refusal_of(edited).find("--state-ban, --state-force and --state-near are the step bench's alone") ==
            std::string::npos) {
        fail("a line with --state-ban or --state-force is not refused by name, by the seam and by the step bench");
    }
    // --state-forced is the step bench's looped launch's on a state and its text: the seam refuses a line with it,
    // and the step bench, before it reaches a Galaxy, one without them, a count of 0, a count past what a launch's
    // ring room lets its user reach, a carry-relay's line and a limit inside the forced tokens.
    const auto bench_refusal = [](const Dsv41StepOptions &line) {
        try {
            run_dsv41_step_bench(line);
        } catch (const std::runtime_error &refusal) {
            return std::string(refusal.what());
        }
        return std::string();
    };
    const auto forced_line = [](uint32_t count) {
        Dsv41StepOptions line{};
        line.state = "state";
        line.text = "text";
        line.head.steps = 8u;
        line.head.state_forced = count;
        return line;
    };
    Dsv41StepOptions forced_alone{};
    forced_alone.head.state_forced = 192u;
    Dsv41StepOptions forced_carried = forced_line(192u), forced_asked = forced_line(192u);
    forced_carried.head.steps_carry = true;
    forced_asked.head.state_ask = Dsv41StateAsk{192u, 1u, 0u};
    const uint32_t forced_most = dsv41_forced_most(TT_DSV41_STEP_USER_ROWS);
    if (refusal_of(forced_alone).find("--state-forced is the step bench's alone") == std::string::npos ||
        bench_refusal(forced_alone).find("it runs with --state or --states, --steps and --text") == std::string::npos ||
        bench_refusal(forced_line(0u)).find("--state-forced 0 forces no token") == std::string::npos ||
        bench_refusal(forced_line(forced_most + 1u))
                .find("is more than a launch forces, " + std::to_string(forced_most) + " tokens") ==
            std::string::npos ||
        bench_refusal(forced_carried).find("runs without --steps-carry and --latch-limit") == std::string::npos ||
        bench_refusal(forced_asked).find("ends the user's turn inside --state-forced 192's tokens") ==
            std::string::npos) {
        fail("a line with --state-forced is not refused by name: by the seam, and by the step bench without a state, "
             "a loop and a text, at a count of 0 or past a launch's ring room, with a carry-relay or with a limit "
             "inside the forced tokens");
    }
    // --served-ids is a served lay's: the bench alone refuses it before it reaches a Galaxy, and a report's ids
    // are its line's words with them and none without.
    Dsv41StepOptions told_line{};
    told_line.head.served_ids = true;
    bool refused = false;
    try {
        run_dsv41_step_bench(told_line);
    } catch (const std::runtime_error &refusal) {
        refused = std::string(refusal.what()).find("--served-ids is a served launch's alone") != std::string::npos;
    }
    const uint32_t tokens[] = {7u, 129279u};
    if (!refused || dsv41_march_ids(tokens, 2, true) != ", token 7 129279" ||
        !dsv41_march_ids(tokens, 2, false).empty() || dsv41_march_id(7u, true) != "7" ||
        dsv41_march_id(7u, false) != "-") {
        fail("the step bench alone takes --served-ids, or a report's token ids are not left out of a line that tells "
             "none");
    }
    // A begin is handed the launch before's home collects behind a relay that left every user on that launch's deal,
    // whole or inside a kept chain, and makes them behind one that moved a user, laid one fresh or read a changed
    // entry.
    if (!dsv41_homes_stand({false, false, false, false}) || !dsv41_homes_stand({true, false, false, false}) ||
        dsv41_homes_stand({true, true, false, false}) || dsv41_homes_stand({true, false, true, false}) ||
        dsv41_homes_stand({false, false, false, true})) {
        fail("a begin is handed home collects behind a relay that moved a user, laid one fresh or read a changed "
             "entry, or makes them where every user stands on the launch before's deal");
    }
    dsv41_state_table_test();
    dsv41_drawn_test();
    dsv41_arrivals_test(refusal_of);
    dsv41_relay_read_test();
    const Dsv41LaunchShape after = dsv41_launch_shape();
    const bool shape_kept =
        after.kind.step_ends == before.kind.step_ends && after.kind.slot == before.kind.slot &&
        after.kind.engram_passes == before.kind.engram_passes && after.kind.index_layers == before.kind.index_layers &&
        after.user_rows == before.user_rows && after.wave_rows == before.wave_rows && after.stream == before.stream &&
        after.slot_sites == before.slot_sites && after.routes == before.routes &&
        after.head.steps == before.head.steps && after.places.entries == before.places.entries &&
        after.one_slot == before.one_slot && after.fronts == before.fronts;
    if (!unknown || !shape_kept || dsv41_bench_token_chain.chip_users != 0 || dsv41_step_served) {
        fail("a state the server has no finish for is taken, or the seam's lay of a user moved a global of the bench");
    }
    std::printf("dsv41 galaxy test: a served user's request line is one the accept serves and ends at its limit and "
                "its stops; its lay changes its chain line's temperature and seed and its request line, and nothing "
                "else of the chain or of the launch's shape\n");
}

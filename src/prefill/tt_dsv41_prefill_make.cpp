// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The prefill Galaxy's make command: what a
// serving front's `prefill_galaxy` maker runs on the Galaxy's host, with its own entry point
// (dsv41_prefill_make_main). A prompt's ids come on standard input, the launch on the load the Galaxy holds makes
// their state with no proxy run (the pass bench's launch under Dsv41PfMake), and the state goes from memory to a
// decode server's arrive port by the hand-off's send. No id and no state byte meets a file or either output. With
// --state the ids are a turn's, the rows past a state of the session's turns before, which the host lays from its
// directory (the first form of a turn: the state resident on its home chip is the next).
// Included by tt_backend.cpp after tt_dsv41_handoff.cpp.

#include <csignal>
#include <sys/file.h>
#include <unistd.h>

static void dsv41_prefill_make_run(const Dsv41PfLaunchAsk &ask, const std::vector<uint32_t> &ids, uint32_t q_pace_ns,
                                   Dsv41PfMake &make, std::optional<Dsv41UserState> state,
                                   const std::vector<uint32_t> &ends, std::optional<uint32_t> pause_ms);

namespace {

// A session's state as a turn's end left it, the part no later state of the session holds: its positions, its
// layers' window rings and its compressors' state rings. The lists' entries of those positions are any later
// state's first.
struct Dsv41PfFork {
    uint32_t positions = 0;
    std::vector<std::vector<uint8_t>> windows = {};
    std::vector<std::vector<float>> rings = {};
    // The end lies where the session's prompt stopped sharing another session's first ids, a shared opening's end
    // (Dsv41PfSession opening), or a step's end that lies there too: thinning passes it over (dsv41_pf_fork_gives).
    // A session begun from such an end keeps its copy marked alike.
    bool opening = false;
    // That end lies before the opening's last home, for a prompt whose fork's reach stops short of that home
    // (npf_inplace_opening_end).
    bool below = false;
};
// A server's session: the host's copy of its state, the last its launches left, and whether that state lies on the
// chips as a launch from a state left it (Dsv41PfPassBench state_left): the chips hold one session's, so any other's
// next launch lays its copy.
struct Dsv41PfSession {
    std::optional<Dsv41UserState> state = std::nullopt;
    bool left = false;
    // Its turns' ends kept, by their positions (dsv41_pf_fork_keep): what another session's state is begun from.
    std::vector<Dsv41PfFork> forks = {};
    // The positions its prompt shared with the session it was begun from (dsv41_pf_session_fork); 0: begun from none.
    uint32_t shared = 0;
    // What the maker keeps beside the state for a turn begun from its end, the maker's own bytes: the server holds
    // and counts them and reads none. The in-place maker's are npf_inplace_kept's rows; the pipeline's keeps none.
    std::vector<uint8_t> engine = {};
    // The state came back from the store's SSD tier (Dsv41PfSsd) since this session's last make: the chips hold no
    // part of it, whatever session they last made, so its next turn lays it from the host.
    bool restored = false;
    // The first ids its prompt shares with another session of its tenant where it is begun short of the last of
    // that opening's ends its fork's reach allows (npf_inplace_opening_reached), which no session keeps then: its
    // make keeps the opening's ends too, at the last home's first position of them and every 512 positions before
    // (npf_inplace_forks_keep), so a later prompt with the same opening is begun at one of them. 0: none to keep.
    uint32_t opening = 0;
    // Local to this maker process. Dropping, forking or restoring a session starts with no device ownership.
    uint64_t resident_lists = 0;
    // Only a busy, unpublished child may depend on another slot. The
    // scheduler resolves this before reusing or evicting the donor.
    std::optional<uint32_t> list_parent = {};
};

// Called by the single maker thread, normally just after the device post.
// Copy directly into the final append allocation. No borrowed data survives
// the join or becomes visible to a receiver.
static void npf_finish_lists(std::vector<Dsv41PfSession> &slots, size_t at, size_t end = 0u) {
    auto &child = slots.at(at);
    if (!child.list_parent) return;
    const auto before = std::chrono::steady_clock::now();
    const auto &parent = slots.at(*child.list_parent);
    auto &dst = child.state.value();
    const auto &src = parent.state.value();
    const size_t start = child.shared;
    if (&child == &parent || parent.list_parent || !start || dst.tokens.size() != start + 1u ||
        src.tokens.size() <= start || src.sources != dst.sources || !dst.entries.empty() || !dst.keys.empty() ||
        !std::equal(dst.tokens.begin(), dst.tokens.end() - 1, src.tokens.begin())) {
        throw std::logic_error("npf tail lists: invalid donor");
    }
    const size_t count = dst.sources.size();
    dst.entries.resize(count);
    dst.keys.resize(count);
    dsv41_pf_parallel(2u * count, [&](size_t job) {
        const size_t i = job / 2u;
        const size_t ratio = npf_inplace_source_ratio(dst.sources[i]);
        const size_t bytes = job % 2u ? npf_state_key_bytes : TT_DSV41_KV_ENTRY_BYTES;
        const auto &source = job % 2u ? src.keys.at(i) : src.entries.at(i);
        auto &target = job % 2u ? dst.keys[i] : dst.entries[i];
        const size_t size = start / ratio * bytes;
        if (size > source.size()) throw std::logic_error("npf tail lists: short donor");
        target.reserve(std::max(end, start) / ratio * bytes);
        target.assign(source.begin(), source.begin() + size);
    });
    child.list_parent.reset();
    if (std::getenv("TT_LAB_NPF_OVERLAP_PROFILE")) {
        const auto took = std::chrono::steady_clock::now() - before;
        std::printf("npf tail lists: slot=%zu start=%zu reserve=%zu us=%.1f\n",
                    at, start, end, std::chrono::duration<double, std::micro>(took).count());
    }
}

static void npf_release_donor(std::vector<Dsv41PfSession> &slots, size_t at) {
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].list_parent == at) npf_finish_lists(slots, i);
    }
}

} // namespace

// One prompt's launch on an open Galaxy's load: its ids in, its state and times in the make. `session`: the
// server's session the prompt is of. `from`: the positions of the state that session's launch before left, which the
// prompt continues; 0, a prompt from position 0.
using Dsv41PfMaker = std::function<void(const std::vector<uint32_t> &, uint32_t session, uint32_t from, Dsv41PfMake &)>;
// A session's state begun from another's: session `to`'s becomes session `of`'s as it stood at the last of its kept
// turns' ends of `most` positions or fewer (Dsv41PfFork), `of` as it is (`to` may be `of`). Those positions; 0 with
// none kept, and nothing changed.
using Dsv41PfForker = std::function<uint32_t(uint32_t to, uint32_t of, uint32_t most)>;

namespace {

// A request of a make of several (turn packing): a maker's call's words, its
// prompt's ids, its session, the positions of the state it continues (0: from position 0) and its make, whose
// `more` and `image_rows` say whether turns of its prompt follow and its image rows; and the homes of the make's
// chunk its rows take, `homes` of them from `first_home`.
struct Dsv41PfPacked {
    const std::vector<uint32_t> *ids;
    uint32_t session, from;
    Dsv41PfMake *make;
    uint32_t first_home, homes;
};
// A maker of several requests a make, beside a server's maker. `homes`: the homes of a make's chunk that a turn of
// session `session` from `from` to `end` positions takes in a make of several, 0 where it takes part in none (the
// maker makes it alone). `make`: the requests of `packed`, in a make: their homes the chunk's in turn, each its own
// state in its own make as the maker's call leaves it, a list of one that call. None (no `make`): a make is of one
// request.
struct Dsv41PfPacker {
    std::function<uint32_t(uint32_t session, uint32_t from, uint32_t end)> homes = {};
    // The maker returns the actual assignment in first_home and homes.
    std::function<void(std::vector<Dsv41PfPacked> &)> make = {};
    std::function<bool(uint32_t session, uint32_t first, uint32_t count)> resident = {};
    // Narrow cost for a movable resident generation, or zero if placement is constrained.
    std::function<uint32_t(uint32_t session, uint32_t from, uint32_t end)> movable = {};
};

} // namespace

// A server's run over its maker, its forker, its packer and the sessions they hold, by the server's own numbers: one
// that no make is in gives its state and kept ends up when the server empties it.
using Dsv41PfServing = std::function<void(const Dsv41PfMaker &, const Dsv41PfForker &, const Dsv41PfPacker &,
                                          std::vector<Dsv41PfSession> &)>;
// The Galaxy opened once on the load it holds (dsv41_prefill_make_run's open), and `serve` called with its maker of
// `sessions` sessions, each keeping `forks` of its turns' ends, and their forker, with no packer (a make is one
// request's): a launch behind the first stands on the images the one before it loaded.
static void dsv41_prefill_serve_run(const Dsv41PfLaunchAsk &ask, uint32_t q_pace_ns, uint32_t standing_steps,
                                    uint32_t sessions, uint32_t forks, const Dsv41PfServing &serve);

namespace {

// A make's exit statuses, the front's `maker_ends`: the receiver said attached under the nonce; the ids are outside
// what a launch reaches, nothing touched; the box is held or locked, nothing launched; a launch began and did not
// end right; the input was not the count's ids, nothing touched. Every other end is unnamed there: a stop (a
// signal, or an output closed) and any other failure.
enum Dsv41PfMakeStatus : int {
    dsv41_pf_make_attached = 0,
    dsv41_pf_make_failed = 1,
    dsv41_pf_make_usage = 2,
    dsv41_pf_make_ids = 64,
    dsv41_pf_make_held = 65,
    dsv41_pf_make_launch = 66,
    dsv41_pf_make_short = 67,
    dsv41_pf_make_stopped = 70,
};

// The ids a make takes. At most one more than the rows of a stream a launch's map holds from position 0
// (TT_DSV41_PF_Q_ROWS: the keys' range's jobs). At least three, two rows and the step's token: a prompt of one row
// completes no entry of the first source (its ratio 2), which the bench's proxy refuses (dsv41_pf_pass_expected),
// so its made state has no proxy-compared state to be held to.
constexpr size_t dsv41_pf_make_least = 3u, dsv41_pf_make_most = TT_DSV41_PF_Q_ROWS + 1u;

// A session keeps none or three and more of its turns' ends: the first, the last and those between.
constexpr bool dsv41_pf_forks_fit(uint32_t forks) {
    return forks == 0u || forks >= 3u;
}
// The last of `forks` of `most` positions or fewer; null, none.
const Dsv41PfFork *dsv41_pf_fork_at(const std::vector<Dsv41PfFork> &forks, uint32_t most) {
    const Dsv41PfFork *last = nullptr;
    for (const Dsv41PfFork &fork : forks) {
        if (fork.positions <= most && (last == nullptr || fork.positions > last->positions)) {
            last = &fork;
        }
    }
    return last;
}
// Thinning's passes over a shared opening's end (Dsv41PfFork opening) where another gave way instead: since the
// process began, and since the last take (the server's line a minute).
struct Dsv41PfForksPinned {
    uint64_t passed = 0, passed_since = 0;
};
Dsv41PfForksPinned &dsv41_pf_forks_pinned() {
    static Dsv41PfForksPinned pinned;
    return pinned;
}
// The one of a session's kept ends `forks`, three or more in their positions' order, that gives way to a later end:
// one between the first and the last, the one whose neighbours lie closest, so that the kept ends stay spread over
// the session's positions. The last end within the positions `shared` the session shared at its begin gives way
// only where no other lies between: a prompt of the same opening is begun from it, and the ends about it are the
// first thinned. A shared opening's end gives way only where no other end but that one lies between: an opening
// many conversations share is what later prompts are begun from, and its ends sit a home or two from a step's, the
// closest neighbours, so they would be the first thinned.
size_t dsv41_pf_fork_gives(const std::vector<Dsv41PfFork> &forks, uint32_t shared) {
    const Dsv41PfFork *held = dsv41_pf_fork_at(forks, shared);
    const auto apart = [&](size_t at) { return forks[at + 1u].positions - forks[at - 1u].positions; };
    size_t gives = forks.size(), pinned = forks.size();
    for (size_t at = 1u; at + 1u < forks.size(); ++at) {
        size_t &among = forks[at].opening ? pinned : gives;
        if (&forks[at] != held && (among == forks.size() || apart(at) < apart(among))) {
            among = at;
        }
    }
    if (gives != forks.size() && pinned != forks.size() && apart(pinned) < apart(gives)) {
        dsv41_pf_forks_pinned().passed += 1u;
        dsv41_pf_forks_pinned().passed_since += 1u;
    }
    return gives != forks.size() ? gives : pinned != forks.size() ? pinned : 1u;
}
// `session`'s state, a turn's end, kept as the last of its kept ends, `most` of them at most and none of a state a
// turn does not begin from (under a cold launch's most, or off whole compress jobs: a part step's). Full, one of
// them gives way (dsv41_pf_fork_gives).
void dsv41_pf_fork_keep(Dsv41PfSession &session, uint32_t most) {
    std::vector<Dsv41PfFork> &forks = session.forks;
    const Dsv41UserState &state = *session.state;
    const uint32_t positions = uint32_t(state.tokens.size()) - 1u;
    if (most == 0u || positions + 1u < dsv41_pf_make_most || positions % TT_DSV41_PF_JOB_ROWS != 0u) {
        return;
    }
    if (forks.size() < most) {
        forks.emplace_back();
    } else {
        const size_t gives = dsv41_pf_fork_gives(forks, session.shared);
        std::rotate(forks.begin() + ptrdiff_t(gives), forks.begin() + ptrdiff_t(gives) + 1, forks.end());
    }
    Dsv41PfFork &kept = forks.back();
    kept.positions = positions;
    kept.windows = state.windows;
    kept.rings = state.rings;
}
// The state `state`'s session held at `fork`, one of its turns' ends: the state's first ids and lists' entries, the
// fork's rings. Its step's token is the state's id behind its positions.
Dsv41UserState dsv41_pf_fork_state(const Dsv41UserState &state, const Dsv41PfFork &fork) {
    const uint32_t sources = uint32_t(state.sources.size());
    Dsv41UserState forked{};
    forked.tokens.assign(state.tokens.begin(), state.tokens.begin() + ptrdiff_t(fork.positions) + 1);
    forked.windows = fork.windows;
    forked.sources = state.sources;
    forked.rings = fork.rings;
    for (uint32_t source = 0; source < sources; ++source) {
        const ptrdiff_t entries = ptrdiff_t(fork.positions / dsv41_ratio_among(source, sources));
        const std::vector<uint8_t> &kv = state.entries[source], &keys = state.keys[source];
        forked.entries.emplace_back(kv.begin(), kv.begin() + entries * ptrdiff_t(TT_DSV41_KV_ENTRY_BYTES));
        forked.keys.emplace_back(keys.begin(), keys.begin() + entries * ptrdiff_t(dsv41_state_key_bytes));
    }
    return forked;
}

// Session `to` of `held` begun from session `of`'s last kept end of `most` positions or fewer (Dsv41PfForker).
uint32_t dsv41_pf_session_fork(std::vector<Dsv41PfSession> &held, uint32_t to, uint32_t of, uint32_t most) {
    const Dsv41PfSession &from = held.at(of);
    const Dsv41PfFork *fork = from.state ? dsv41_pf_fork_at(from.forks, most) : nullptr;
    if (fork == nullptr) {
        return 0u;
    }
    Dsv41PfSession begun{dsv41_pf_fork_state(*from.state, *fork), false, {*fork}, most};
    held.at(to) = std::move(begun);
    return held[to].forks.front().positions;
}
// `session` gives up what it holds: its state, its kept ends and the maker's bytes beside the state. The list of
// its kept ends keeps its room, which a maker may have reserved at its open.
void dsv41_pf_session_empty(Dsv41PfSession &session) {
    std::vector<Dsv41PfFork> forks = std::move(session.forks);
    forks.clear();
    session = {};
    session.forks = std::move(forks);
}

// Whether a turn of `ids` from `from` positions has no row past its session's state: the state is the prompt's as
// it stands and nothing is made. A session's rows are its positions', so a prompt alike in them and unlike in the
// step's token is such a turn: the token the state names is this turn's from here. False, and the state as it was,
// where the turn has rows to make.
bool dsv41_pf_session_stands(Dsv41PfSession &of, const std::vector<uint32_t> &ids, uint32_t from) {
    if (!of.state || ids.size() != size_t(from) + 1u) {
        return false;
    }
    if (of.state->tokens.size() != ids.size()) {
        throw std::runtime_error("prefill make: a turn of " + std::to_string(from) +
                                 " positions with no row to make is not behind its session's state of " +
                                 std::to_string(of.state->tokens.size()) + " ids");
    }
    of.state->tokens.back() = ids[from];
    return true;
}

// The bytes a list holds on the host: its room, which a turn's growth leaves past its entries.
template<typename T> uint64_t dsv41_pf_list_bytes(const std::vector<T> &list) {
    return uint64_t(list.capacity()) * sizeof(T);
}
template<typename T> uint64_t dsv41_pf_lists_bytes(const std::vector<std::vector<T>> &lists) {
    uint64_t bytes = 0;
    for (const std::vector<T> &list : lists) {
        bytes += dsv41_pf_list_bytes(list);
    }
    return bytes;
}
// The bytes a session's state and kept ends hold on the host: the rooms of the state's ids, rings, entries and keys,
// of the kept ends' rings and of the maker's own bytes beside the state.
uint64_t dsv41_pf_session_bytes(const Dsv41PfSession &session) {
    uint64_t bytes = dsv41_pf_list_bytes(session.engine);
    if (session.state) {
        const Dsv41UserState &state = *session.state;
        bytes += dsv41_pf_list_bytes(state.tokens) + dsv41_pf_lists_bytes(state.windows) +
                 dsv41_pf_lists_bytes(state.entries) + dsv41_pf_lists_bytes(state.keys) +
                 dsv41_pf_lists_bytes(state.rings) + dsv41_pf_lists_bytes(state.drafter);
    }
    for (const Dsv41PfFork &fork : session.forks) {
        bytes += dsv41_pf_lists_bytes(fork.windows) + dsv41_pf_lists_bytes(fork.rings);
    }
    return bytes;
}
// Those bytes of a session whose state is a launch's of `positions` positions (dsv41_pf_state_read: its ids, each
// layer's window ring, each source's entries and keys at its ratio and its state ring) with `forks` kept ends, a
// state's rings each, every list's room its entries'.
uint64_t dsv41_pf_session_bytes_at(uint32_t positions, uint32_t forks) {
    const Dsv41HandoffShape shape = dsv41_handoff_state_shape();
    const uint64_t rings = uint64_t(shape.layers) * TT_DSV41_WINDOW_BYTES +
                           uint64_t(shape.sources) * TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES;
    uint64_t lists = (uint64_t(positions) + 1u) * sizeof(uint32_t);
    for (uint32_t source = 0; source < shape.sources; ++source) {
        lists += uint64_t(positions / dsv41_ratio_among(source, shape.sources)) *
                 (TT_DSV41_KV_ENTRY_BYTES + dsv41_state_key_bytes);
    }
    return lists + rings * (1u + forks);
}

// The counts of ids a make takes: `least` to `most` of them, a multiple of `whole`.
struct Dsv41PfMakeCounts {
    size_t least, most, whole;
};
// A turn's from a state (--state): the rows past it, one step's at most, in whole compress jobs: the state the turn
// leaves is then one the next begins from (the launch's scans' quads are the stream's).
Dsv41PfMakeCounts dsv41_pf_make_turn_counts() {
    return {TT_DSV41_PF_JOB_ROWS, dsv41_pf_prompt_tokens(), TT_DSV41_PF_JOB_ROWS};
}

// A make's end: its status and its last line's words.
struct Dsv41PfMakeEnd {
    int status;
    std::string words;
};

// Set by a signal that ends the make, and by the watch of its outputs.
volatile std::sig_atomic_t dsv41_pf_make_stop = 0;
void dsv41_pf_make_on_signal(int) {
    dsv41_pf_make_stop = 1;
}

// Standard input to its end. Bytes past `most` are read and not kept; returns the bytes read in all.
size_t dsv41_pf_make_read_input(std::vector<uint8_t> &kept, size_t most) {
    uint8_t chunk[65536];
    size_t all = 0;
    for (ssize_t got = 0; (got = read(STDIN_FILENO, chunk, sizeof(chunk))) != 0;) {
        if (got < 0 && errno == EINTR) {
            continue;
        }
        if (got < 0) {
            throw Dsv41PfMakeEnd{dsv41_pf_make_failed, "input_unread"};
        }
        const size_t room = std::min<size_t>(size_t(got), most - std::min(most, kept.size()));
        kept.insert(kept.end(), chunk, chunk + room);
        all += size_t(got);
    }
    return all;
}

// The prompt's ids from standard input, 32-bit little-endian words to the input's end: its launches' counts `turns`
// in order, the first a prompt's from position 0 (`cold`) or a turn's from a state as the others are. A count outside
// what a launch reaches, and an id outside the vocabulary, end the make before anything is opened; so does an input
// that is not the counts' words to its end, by another status: across ssh a request cut while its ids were fed reads
// as a whole shorter prompt, and the count its front names is what tells the two apart. A cold prompt with a turn
// behind it ends its state at a quad of positions, where the turn begins.
std::vector<uint32_t> dsv41_pf_make_ids_in(const std::vector<uint32_t> &turns, bool cold) {
    const Dsv41PfMakeCounts prompt{dsv41_pf_make_least, dsv41_pf_make_most, 1u}, turn = dsv41_pf_make_turn_counts();
    const auto counts_of = [&](size_t t) { return cold && t == 0u ? prompt : turn; };
    size_t count = 0, most = 0;
    for (size_t t = 0; t < turns.size(); ++t) {
        count += turns[t];
        most += counts_of(t).most;
    }
    std::vector<uint8_t> bytes;
    const size_t all = dsv41_pf_make_read_input(bytes, (most + 1u) * 4u);
    for (size_t t = 0; t < turns.size(); ++t) {
        const Dsv41PfMakeCounts counts = counts_of(t);
        const bool begins_next = turns.size() == 1u || !cold || t != 0u || (turns[t] - 1u) % turn.whole == 0u;
        if (turns[t] < counts.least || turns[t] > counts.most || turns[t] % counts.whole || !begins_next) {
            throw Dsv41PfMakeEnd{dsv41_pf_make_ids,
                                 "ids_count " + std::to_string(turns[t]) + " of " + std::to_string(counts.least) +
                                     " to " + std::to_string(counts.most) +
                                     (counts.whole == 1u ? "" : " by " + std::to_string(counts.whole)) +
                                     (begins_next ? "" : " one past a multiple of " + std::to_string(turn.whole))};
        }
    }
    if (all != size_t(count) * 4u) {
        throw Dsv41PfMakeEnd{dsv41_pf_make_short,
                             "ids_short " + std::to_string(all / 4u) + " of " + std::to_string(count)};
    }
    std::vector<uint32_t> ids(count);
    std::memcpy(ids.data(), bytes.data(), all);
    if (!dsv41_pf_ids_known(ids)) {
        throw Dsv41PfMakeEnd{dsv41_pf_make_ids, "ids_range an id at or over " + std::to_string(dsv41_dram_vocab)};
    }
    return ids;
}

// The box's lock, held from before the Galaxy is opened to the process's end (the kernel frees it with the process,
// however it dies), and beside it the held marker: written before a launch's start and removed once the launch has
// ended right, so a launch that did not, or a make killed inside one, holds the box for every later make until its
// recovery removes the marker.
struct Dsv41PfMakeLock {
    std::string marker;
    int fd;

    explicit Dsv41PfMakeLock(const std::string &path)
        : marker(path + ".held"), fd(open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600)) {
        if (fd < 0) {
            throw Dsv41PfMakeEnd{dsv41_pf_make_failed, "lock_unopened"};
        }
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            close(fd);
            throw Dsv41PfMakeEnd{dsv41_pf_make_held, "box_locked"};
        }
        if (access(marker.c_str(), F_OK) == 0) {
            close(fd);
            throw Dsv41PfMakeEnd{dsv41_pf_make_held, "box_held"};
        }
    }
    Dsv41PfMakeLock(const Dsv41PfMakeLock &) = delete;
    Dsv41PfMakeLock &operator=(const Dsv41PfMakeLock &) = delete;
    ~Dsv41PfMakeLock() {
        close(fd);
    }
    void hold() const {
        const int held = open(marker.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (held < 0) {
            throw std::runtime_error("prefill make: the held marker " + marker + " is not written");
        }
        close(held);
    }
    void release() const {
        if (unlink(marker.c_str()) != 0) {
            throw std::runtime_error("prefill make: the held marker " + marker + " is not removed");
        }
    }
};

// The make's outputs: standard output is kept aside while the launch runs, whose bench's lines are not the make's
// to say, and a thread watches it and standard error, since a front stops a make by closing its ends of the pipes
// and over ssh a far side that left shows as a closed pipe alone (standard input's end is the ids' and says
// nothing). Once one is seen closed the make is stopped and writes nothing more to either: a write into a closed
// pipe can end the near ssh while a launch is still in flight.
struct Dsv41PfMakeOutputs {
    int out;
    std::atomic<bool> done{false}, closed{false};
    std::thread watch;

    Dsv41PfMakeOutputs() : out(dup(STDOUT_FILENO)) {
        const int null = open("/dev/null", O_WRONLY | O_CLOEXEC);
        std::fflush(stdout);
        if (out < 0 || null < 0 || dup2(null, STDOUT_FILENO) < 0) {
            throw Dsv41PfMakeEnd{dsv41_pf_make_failed, "outputs_unkept"};
        }
        close(null);
        watch = std::thread([this] {
            while (!done && !cut(100)) {
            }
        });
    }
    // Whether an output is closed, seen now or within `wait_ms`: the make is then stopped.
    bool cut(int wait_ms) {
        pollfd fds[2] = {{out, 0, 0}, {STDERR_FILENO, 0, 0}};
        if (!closed && poll(fds, 2, wait_ms) > 0) {
            closed = true;
            dsv41_pf_make_stop = 1;
        }
        return closed;
    }
    Dsv41PfMakeOutputs(const Dsv41PfMakeOutputs &) = delete;
    Dsv41PfMakeOutputs &operator=(const Dsv41PfMakeOutputs &) = delete;
    // Standard output is the make's again: the send's line and the last line go there.
    void restore() {
        std::fflush(stdout);
        dup2(out, STDOUT_FILENO);
    }
    ~Dsv41PfMakeOutputs() {
        done = true;
        watch.join();
        close(out);
    }
};

// A decimal number of 32 bits, `text` whole.
bool dsv41_pf_make_number(std::string_view text, uint32_t &number) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    return !text.empty() && parsed.ec == std::errc() && parsed.ptr == text.data() + text.size();
}

// A list of chips, a comma between two: false unless it is one number or more.
bool dsv41_pf_make_chips(const std::string &text, std::vector<uint32_t> &chips) {
    std::stringstream list(text);
    bool known = true;
    for (std::string chip; known && std::getline(list, chip, ',');) {
        chips.emplace_back();
        known = dsv41_pf_make_number(chip, chips.back());
    }
    return known && !chips.empty();
}

// A last line's words in its alphabet, [a-z0-9_ .:-], 192 bytes at most with its name before them.
std::string dsv41_pf_make_line(const std::string &words) {
    std::string line = "dsv41 prefill make: " + words;
    for (char &c : line) {
        const bool kept = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == ' ' || c == '.' ||
                          c == ':' || c == '-';
        c = kept ? c : '_';
    }
    return line.substr(0, 192u);
}

// A launch's lay by part (Dsv41PfMake laps, and its loads of the hubs, the chains' chips and the home chips), the
// parts of a millisecond or more, as lines of a last line's alphabet and length.
std::vector<std::string> dsv41_pf_make_laps(size_t launch, const Dsv41PfMake &make) {
    std::vector<std::pair<std::string, double>> parts(make.laps.begin(), make.laps.end());
    parts.insert(parts.end(),
                 {{"load hubs", make.host.hubs}, {"load chains", make.host.chains}, {"load homes", make.host.homes}});
    const std::string name = "launch " + std::to_string(launch) + " lay by part ms:";
    std::vector<std::string> lines = {name};
    for (const auto &[part, seconds] : parts) {
        const std::string said = " " + part + " " + std::to_string(uint64_t(1e3 * seconds));
        if (seconds < 1e-3) {
            continue;
        }
        if (lines.back().size() + said.size() > 160u) {
            lines.push_back(name);
        }
        lines.back() += said;
    }
    return lines;
}

// Milliseconds from `from` to `to`.
uint64_t dsv41_pf_make_ms(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) {
    return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(to - from).count());
}

// The end of a make whose launch's run threw past stage `reached`: before the Galaxy held the load's marks, nothing
// launched and the box not ready; before the launch was laid, nothing launched; inside the launch, the box held by
// the marker; past it, its state unread. No word of the failure is said: a report of a stopped launch holds words
// of the device that are not shown free of a prompt's ids.
Dsv41PfMakeEnd dsv41_pf_make_failed_past(Dsv41PfMakeStage reached) {
    if (reached < Dsv41PfMakeStage::opened) {
        return {dsv41_pf_make_held, "box_not_ready no galaxy opened under the load s marks"};
    }
    if (reached == Dsv41PfMakeStage::opened) {
        return {dsv41_pf_make_failed, "launch_not_laid"};
    }
    if (reached == Dsv41PfMakeStage::laid) {
        return {dsv41_pf_make_launch, "launch_stopped the box is held"};
    }
    return {dsv41_pf_make_launch, "state_unread"};
}

// The make's ends on the host (tt-lab dsv41-state --test): a failed launch's end by the stage it is past, and a last
// line held to its alphabet and length whatever words it is given.
void dsv41_prefill_make_test() {
    using Stage = Dsv41PfMakeStage;
    const auto ends = [](Stage reached, int status, const std::string &name) {
        const Dsv41PfMakeEnd end = dsv41_pf_make_failed_past(reached);
        return end.status == status && end.words.rfind(name, 0u) == 0u;
    };
    if (!ends(Stage::none, 65, "box_not_ready") || !ends(Stage::sourced, 65, "box_not_ready") ||
        !ends(Stage::device, 65, "box_not_ready") || !ends(Stage::opened, 1, "launch_not_laid") ||
        !ends(Stage::laid, 66, "launch_stopped") || !ends(Stage::ended, 66, "state_unread")) {
        throw std::runtime_error("dsv41 prefill make test: a failed launch's end is not its stage's");
    }
    const std::string line = dsv41_pf_make_line(std::string("Launch_Stopped\n\x01 id 7,") + std::string(300u, 'x'));
    const std::string alphabet = "abcdefghijklmnopqrstuvwxyz0123456789_ .:-";
    if (line.size() != 192u || line.find_first_not_of(alphabet) != std::string::npos ||
        line.rfind("dsv41 prefill make: _aunch__topped__ id 7_x", 0u) != 0u) {
        throw std::runtime_error("dsv41 prefill make test: a last line is not held to its alphabet and 192 bytes");
    }
    std::printf("dsv41 prefill make test: a failed launch ends 65 before the load's marks, unnamed before its lay, "
                "66 inside it and past it; a last line is held to its alphabet and 192 bytes\n");
}

// --state's state, read before anything is opened; none without it.
std::optional<Dsv41UserState> dsv41_pf_make_state_in(const std::string &path) {
    if (path.empty()) {
        return std::nullopt;
    }
    try {
        return dsv41_read_state(path);
    } catch (const std::exception &) {
        throw Dsv41PfMakeEnd{dsv41_pf_make_failed, "state_unread"};
    }
}

// One make (the usage below) of the launches `turns`, each a count of the input's ids: returns its end.
Dsv41PfMakeEnd dsv41_pf_make(const Dsv41PfLaunchAsk &ask, uint32_t q_pace_ns, const std::string &lock_path,
                             const std::string &nonce_text, const std::string &arrive, const std::string &secret_path,
                             const std::string &limits_path, const std::vector<uint32_t> &turns,
                             const std::string &state_path, std::optional<uint32_t> pause_ms,
                             Dsv41PfMakeOutputs &outputs) {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point began = Clock::now();
    const std::vector<uint32_t> ids = dsv41_pf_make_ids_in(turns, state_path.empty());
    // An input cut with its outputs is no whole prompt, whatever words it held.
    if (outputs.cut(0)) {
        return {dsv41_pf_make_stopped, "stopped by a closed output"};
    }
    // The prompt: the state's ids, its step's token the last, and then the turns'; `ends`, the ids of it each launch's
    // prompt holds.
    std::optional<Dsv41UserState> state = dsv41_pf_make_state_in(state_path);
    std::vector<uint32_t> prompt = state ? state->tokens : std::vector<uint32_t>{};
    std::vector<uint32_t> ends;
    for (uint32_t turn : turns) {
        ends.push_back((ends.empty() ? uint32_t(prompt.size()) : ends.back()) + turn);
    }
    prompt.insert(prompt.end(), ids.begin(), ids.end());
    const sockaddr_in to = dsv41_handoff_loopback(arrive);
    const uint64_t nonce = dsv41_nonce_of(nonce_text);
    const std::vector<unsigned char> secret = dsv41_handoff_secret_file(secret_path);
    const Dsv41HandoffRules rules =
        dsv41_handoff_state_rules(dsv41_handoff_limits_file(limits_path), secret, STDERR_FILENO);
    const Dsv41PfMakeLock lock(lock_path);
    // The stages' times, and the last one reached: what an end past it means. A launch behind another is told from
    // `opened` again: `before` holds the launches before it by their lay, launch and read, and `marked` the first's
    // `opened`.
    Clock::time_point stamps[size_t(Dsv41PfMakeStage::read) + 1u] = {began};
    Dsv41PfMakeStage reached = Dsv41PfMakeStage::none;
    const auto stage_ms = [&](Dsv41PfMakeStage from, Dsv41PfMakeStage to_stage) {
        return std::to_string(dsv41_pf_make_ms(stamps[size_t(from)], stamps[size_t(to_stage)]));
    };
    const auto launch_ms = [&] {
        return "lay " + stage_ms(Dsv41PfMakeStage::opened, Dsv41PfMakeStage::laid) + " launch " +
               stage_ms(Dsv41PfMakeStage::laid, Dsv41PfMakeStage::ended) + " read " +
               stage_ms(Dsv41PfMakeStage::ended, Dsv41PfMakeStage::read);
    };
    std::vector<std::string> before, laps;
    Clock::time_point marked = began;
    Dsv41PfMake make;
    const auto laps_said = [&] {
        const std::vector<std::string> said = dsv41_pf_make_laps(before.size(), make);
        laps.insert(laps.end(), said.begin(), said.end());
        make.laps.clear();
    };
    make.at = [&](Dsv41PfMakeStage stage) {
        if (stage == Dsv41PfMakeStage::opened && reached == Dsv41PfMakeStage::read) {
            laps_said();
            before.push_back(launch_ms());
        }
        stamps[size_t(stage)] = Clock::now();
        if (stage == Dsv41PfMakeStage::opened && before.empty()) {
            marked = stamps[size_t(stage)];
        }
        // A stop asked before a launch's start starts none; one asked inside a launch waits it out, and its state is
        // not read.
        const bool edge = stage == Dsv41PfMakeStage::laid || stage == Dsv41PfMakeStage::ended;
        if (stage == Dsv41PfMakeStage::ended) {
            lock.release();
        }
        if (edge && (outputs.cut(0) || dsv41_pf_make_stop != 0)) {
            throw Dsv41PfMakeEnd{dsv41_pf_make_stopped, "stopped by a signal or a closed output"};
        }
        if (stage == Dsv41PfMakeStage::laid) {
            lock.hold();
        }
        reached = stage;
    };
    try {
        dsv41_prefill_make_run(ask, prompt, q_pace_ns, make, std::move(state), ends, pause_ms);
    } catch (const Dsv41PfMakeEnd &) {
        throw;
    } catch (const std::exception &) {
        return dsv41_pf_make_failed_past(reached);
    }
    const Clock::time_point closed = Clock::now();
    Dsv41StateImage image;
    try {
        image = dsv41_handoff_state_image(make.state);
    } catch (const std::exception &) {
        return {dsv41_pf_make_launch, "state_refused by its own image"};
    }
    if (outputs.cut(0) || dsv41_pf_make_stop != 0) {
        return {dsv41_pf_make_stopped, "stopped by a signal or a closed output"};
    }
    outputs.restore();
    const Clock::time_point sending = Clock::now();
    const double made_s = std::chrono::duration<double>(sending - began).count();
    Dsv41HandoffError said = Dsv41HandoffError::none;
    try {
        said = dsv41_handoff_send_said(image, rules, to, nonce, made_s);
    } catch (const std::exception &) {
        return {dsv41_pf_make_failed, "send_failed no connection or no outcome"};
    }
    if (said != Dsv41HandoffError::none) {
        return {dsv41_pf_make_failed, std::string("send_refused ") + dsv41_handoff_error_name(said)};
    }
    for (size_t t = 0; t < before.size(); ++t) {
        std::printf("%s\n", dsv41_pf_make_line("launch " + std::to_string(t) + " of " + std::to_string(turns.size()) +
                                               " ids " + std::to_string(turns[t]) + " ms: " + before[t])
                                .c_str());
    }
    laps_said();
    for (const std::string &line : laps) {
        std::printf("%s\n", dsv41_pf_make_line(line).c_str());
    }
    return {dsv41_pf_make_attached,
            "attached nonce " + std::to_string(nonce) + " ids " + std::to_string(ids.size()) + " positions " +
                std::to_string(image.record.positions) + " ms: sources " +
                stage_ms(Dsv41PfMakeStage::none, Dsv41PfMakeStage::sourced) + " device " +
                stage_ms(Dsv41PfMakeStage::sourced, Dsv41PfMakeStage::device) + " marks " +
                std::to_string(dsv41_pf_make_ms(stamps[size_t(Dsv41PfMakeStage::device)], marked)) + " " + launch_ms() +
                " close " + std::to_string(dsv41_pf_make_ms(stamps[size_t(Dsv41PfMakeStage::read)], closed)) +
                " pack " + std::to_string(dsv41_pf_make_ms(closed, sending)) + " send " +
                std::to_string(dsv41_pf_make_ms(sending, Clock::now())) + " all " +
                std::to_string(dsv41_pf_make_ms(began, Clock::now()))};
}

} // namespace

// tt-lab dsv41-prefill-make --device --loaded PLACES --shares DIR --homes CHIP,... --heat (none | TABLE) --q-pace NS
// --lock FILE [--state STATE_DIR] [--pause-ms MS] NONCE ARRIVE SECRET_FILE LIMITS_FILE COUNT: one prompt's state made
// on the prefill
// load the Galaxy holds (dsv41-prefill-load with the same PLACES, DIR, homes and heat) and handed to the decode
// server that listens on ARRIVE (127.0.0.1:PORT) under NONCE, by the hand-off's SECRET_FILE and LIMITS_FILE, as
// `tt-lab dsv41-state-send` sends one. The prompt's COUNT ids are standard input's 32-bit little-endian words to its
// end, read before anything else. With --state they are a turn's: the ids past those of the state in STATE_DIR
// (dsv41-state's directory), which the launch begins from. With --turns N,... they are several launches' in one open
// of the Galaxy, N ids each in order and COUNT in all: a launch behind one from a state begins from what that one
// left on the chips, nothing laid, and one behind a prompt's from position 0 from its state read and laid; the last
// launch's state is the one handed on. With --pause-ms a prompt of two steps or more is a paused
// walk: the host idles MS at each step past the first before it releases it.
int dsv41_prefill_make_main(int argc, char **argv) {
    std::map<std::string, std::string> args;
    constexpr int words = 5, needed = 6;
    const int options = (argc - 3 - words) / 2;
    bool known = options >= needed && options <= needed + 2 && argc == 3 + 2 * options + words &&
                 std::string(argv[2]) == "--device";
    for (int i = 3; known && i < argc - words; i += 2) {
        const std::string arg = argv[i];
        known = (arg == "--loaded" || arg == "--shares" || arg == "--homes" || arg == "--heat" || arg == "--q-pace" ||
                 arg == "--lock" || arg == "--state" || arg == "--turns" || arg == "--pause-ms") &&
                args.emplace(arg, argv[i + 1]).second;
    }
    std::vector<uint32_t> homes, turns;
    uint32_t q_pace = 0, count = 0, pause = 0;
    const bool paused = args.count("--pause-ms") != 0u;
    known = known &&
            int(args.count("--state") + args.count("--turns") + args.count("--pause-ms")) == options - needed &&
            dsv41_pf_make_chips(args["--homes"], homes) && dsv41_pf_make_number(args["--q-pace"], q_pace) &&
            dsv41_pf_make_number(argv[argc - 1], count) &&
            (args.count("--turns") == 0u || dsv41_pf_make_chips(args["--turns"], turns)) &&
            (!paused || dsv41_pf_make_number(args["--pause-ms"], pause));
    if (known && turns.empty()) {
        turns = {count};
    }
    known = known && std::accumulate(turns.begin(), turns.end(), uint64_t(0)) == count;
    if (!known) {
        std::fprintf(
            stderr,
            "usage: tt-lab dsv41-prefill-make --device --loaded PLACES --shares DIR --homes CHIP,... "
            "--heat (none | TABLE) --q-pace NS --lock FILE [--state STATE_DIR] [--turns N,...] [--pause-ms MS] "
            "NONCE ARRIVE "
            "SECRET_FILE "
            "LIMITS_FILE COUNT\n"
            "  A prompt's state made on the prefill load the Galaxy holds, on its first home chip, and handed to\n"
            "  the receiver that listens on ARRIVE (127.0.0.1:PORT) under NONCE. Standard input: the prompt's\n"
            "  COUNT ids, 32-bit little-endian words to its end, %zu to %zu of them; an input of another length\n"
            "  is refused `ids_short`. --state: the ids are a turn's, the rows past the state in STATE_DIR, which\n"
            "  the host lays and the launch begins from: a multiple of %u ids, one step's at most. --turns:\n"
            "  the ids are several launches' in one open, N each and COUNT in all, each behind the first a turn\n"
            "  from the state the one before it left. --pause-ms: a prompt of two steps or more is a paused\n"
            "  walk, the host idle MS before each step past the first. FILE of\n"
            "  --lock: the box's lock, one make at a time; FILE.held beside it\n"
            "  holds the box after a launch that did not end right. Exit 0: the receiver said attached; 64: the\n"
            "  ids are outside what a launch reaches, nothing touched; 65: the box is held or locked, nothing\n"
            "  launched; 66: a launch began and did not end right; 67: the input was not COUNT ids, nothing\n"
            "  touched. The last line of each output is the make's end in [a-z0-9_ .:-]; no id and no state\n"
            "  byte is written anywhere.\n",
            dsv41_pf_make_least, dsv41_pf_make_most, TT_DSV41_PF_JOB_ROWS);
        return dsv41_pf_make_usage;
    }
    struct sigaction action{};
    action.sa_handler = dsv41_pf_make_on_signal;
    action.sa_flags = SA_RESTART;
    for (int signal : {SIGTERM, SIGINT, SIGHUP, SIGPIPE}) {
        sigaction(signal, &action, nullptr);
    }
    Dsv41PfMakeEnd end{dsv41_pf_make_failed, "failed"};
    try {
        Dsv41PfMakeOutputs outputs;
        try {
            end = dsv41_pf_make(
                {args["--loaded"], homes, args["--heat"] == "none" ? "" : args["--heat"], args["--shares"], ""}, q_pace,
                args["--lock"], argv[argc - 5], argv[argc - 4], argv[argc - 3], argv[argc - 2], turns, args["--state"],
                paused ? std::optional<uint32_t>(pause) : std::nullopt, outputs);
        } catch (const Dsv41PfMakeEnd &ended) {
            end = ended;
        } catch (const std::exception &) {
            end = {dsv41_pf_make_failed, "send_words_refused"};
        }
        outputs.restore();
        if (outputs.cut(0)) {
            return end.status;
        }
        const std::string line = dsv41_pf_make_line(end.words);
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
        std::fprintf(stderr, "%s\n", line.c_str());
    } catch (const Dsv41PfMakeEnd &ended) {
        return ended.status;
    }
    return end.status;
}

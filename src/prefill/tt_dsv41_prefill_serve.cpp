// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The few-homes prefill's server, with its own entry point
// (dsv41_prefill_serve_main): dsv41-prefill-make as a process that stays. It opens the Galaxy once on the prefill
// load it holds and makes a prompt's state a request, from position 0, one launch at a time, the request with the
// fewest positions left first (a long prompt's turns give way to a returning turn between them; it
// holds --sessions sessions: a prompt that continues one of its tenant's, past a cold launch's most, is a turn from
// the state that session's last launch left, dsv41_pf_serve_turn and dsv41_pf_serve_session; their states and kept
// ends take --session-bytes on the host at most, dsv41_pf_serve_fit); a
// launch behind the first stands on the images the one before it loaded. A state ends at the prompt's last
// multiple of dsv41_pf_serve_quad positions, a prompt past a launch's reach made in turns (dsv41_pf_serve_one), and
// the prompt's ids past it are decode's forced tail. A request is the pipeline's server's
// (tt_npf_serve.cpp: its wire, its threads and its hand-off; tt-lab npf-ask is its client), so a front's maker for
// that server is this one's. A launch that does not end right ends the server with the box's held marker left:
// reset, reload, start again. With --park the makes are those of a launch that stands (the park):
// the box's marker is held from its first make to the server's end.
// Included by tt_backend.cpp after tt_dsv41_prefill_make.cpp and tt_npf_serve.cpp.

#include <sys/statvfs.h>
#include <unordered_set>

namespace {

static_assert((dsv41_pf_make_most - 1u) % dsv41_pf_serve_quad == 0u &&
              dsv41_pf_serve_quad + 1u >= dsv41_pf_make_least && dsv41_pf_serve_quad == TT_DSV41_PF_JOB_ROWS);

// What the server's loop takes from the engine behind its maker, each number and choice set by the loop's caller.
// `floor`: a state ends at a multiple of that many positions. `cold`: the most positions a make from position 0
// leaves. `step`: the most rows of a turn behind a state. `images`: a prompt's image words are made as rows, and a
// state ends off the floor behind one past it (a part step); not: a prompt with an image is refused. `tail_rows`:
// with images, a state ends on the floor whatever lies past it, and the image words from its step's token on go to
// decode as its tail's rows (dsv41_pf_serve_tail_words), dsv41_dram_tail_rows at most; not: as `images` says.
// `turn_images`: a turn behind a session's state makes the image rows among its new rows; not: a prompt that
// continues a session with an image's row past its state is refused. `continues`:
// the maker makes a turn from a state its session holds whatever the chips hold, so a later request is a turn from
// its tenant's session's state; not: only a request's own turns follow each other, and every request is made from
// position 0. `gives_way`: a request in the make gives way between its turns to one with fewer rows left; not: a
// request with a turn made runs to its end. `launch_parts`: a make's host times are a pipeline launch's parts
// (Dsv41PfHostTimes), told in its line. `least`: the fewest positions of a session's state that a turn is made
// behind; a prompt behind a shorter one is made from position 0. `grain`: a turn's rows begin on the chips at the
// last multiple of this many positions at or before its state's end, so it ends a step's rows past that at the most.
// `fork_reach`: a prompt is begun from a kept end only that many positions or more before its own state's end's last
// multiple of the grain (dsv41_pf_serve_fork_most); 0: from any within its state. `part_ends`: a session keeps a
// part step's state, one that ends off the floor, as an end. `lists_ends`: a session's kept ends lie in its own
// lists and --session-bytes counts them with it; not: the maker holds them in a place of its own with its own bound,
// and a session is counted for none (dsv41_pf_serve_listed).
struct Dsv41PfServeShape {
    size_t floor, cold, step;
    bool images, tail_rows, turn_images, continues, gives_way, launch_parts;
    size_t least, grain, fork_reach;
    bool part_ends, lists_ends;
};
// The pipeline's makes (dsv41_prefill_serve_run): a cold launch's most positions, then a step's rows a turn, behind
// a session past a cold launch's most, from its state's end.
Dsv41PfServeShape dsv41_pf_serve_pipeline() {
    return {.floor = dsv41_pf_serve_quad,
            .cold = dsv41_pf_make_most - 1u,
            .step = dsv41_pf_prompt_tokens(),
            .images = true,
            .tail_rows = false,
            .turn_images = true,
            .continues = true,
            .gives_way = true,
            .launch_parts = true,
            .least = dsv41_pf_make_most - 1u,
            .grain = dsv41_pf_serve_quad,
            .fork_reach = 0u,
            .part_ends = true,
            .lists_ends = true};
}
// A make in place is a chunk of this many rows at most: 256 a home on the Galaxy's 32 chips.
constexpr size_t dsv41_pf_serve_chunk_rows = TT_EP32_CHIPS * 256u;
static_assert(dsv41_pf_serve_chunk_rows % npf_inplace_make_floor(0u) == 0u);
// The in-place makes (npf_inplace_serve_run): a chunk a make, from position 0 or behind a state, the request's make
// before's or a session's the host lays again, a turn's chunk then from the state's end's last multiple of 64
// positions (npf_start_floor) and no state under 192 positions gone on from; with no request giving way. An
// image's rows are made below a state's floor, and those past it go to decode with the state as its tail's rows
// (tail_rows): a state ends on the floor, the ends a session keeps being inside its makes. A turn behind a state makes
// the image rows among its new rows as a make from position 0 does, each a host row of the chunk it lies in, whether
// the chips hold the state or the host lays it or the kept end it is begun from: the state laid holds the rows below
// it. A state's floor
// is its rings', the lay's whose chunks hold `upper` upper laps (npf_inplace_make_floor). A kept end holds the
// encoder's rings alone, so a prompt is begun from one only where the upper laps behind it read the make's own rows
// (npf_inplace_fork_reach). The ends lie in the maker's pool (NpfInplaceEnds), which --fork-bytes bounds.
constexpr Dsv41PfServeShape dsv41_pf_serve_in_place(uint32_t upper) {
    return {.floor = npf_inplace_make_floor(upper),
            .cold = dsv41_pf_serve_chunk_rows,
            .step = dsv41_pf_serve_chunk_rows,
            .images = true,
            .tail_rows = true,
            .turn_images = true,
            .continues = true,
            .gives_way = false,
            .launch_parts = false,
            .least = npf_start_least,
            .grain = npf_start_grain,
            .fork_reach = npf_inplace_fork_reach,
            .part_ends = false,
            .lists_ends = false};
}
// Throws unless the loop runs under `shape` with `forks` kept ends a session: its numbers are set, a make and a turn
// end on the floor, a request gives way only where the maker lays its session's state again, and no end is kept
// where no session is continued (a prompt begun from one is a turn from a state).
void dsv41_pf_serve_require(const Dsv41PfServeShape &shape, uint32_t forks) {
    if (shape.floor == 0u || shape.cold == 0u || shape.step == 0u || shape.least == 0u || shape.grain == 0u) {
        throw std::invalid_argument("dsv41 prefill serve: a shape's floor, cold make, step, least state behind a "
                                    "turn and turn's grain are each set, not 0");
    }
    if (shape.cold % shape.floor != 0u || shape.step % shape.floor != 0u || shape.grain % shape.floor != 0u) {
        throw std::invalid_argument("dsv41 prefill serve: a shape's cold make of " + std::to_string(shape.cold) +
                                    " positions, step of " + std::to_string(shape.step) + " rows and turn's grain of " +
                                    std::to_string(shape.grain) + " are each a multiple of its floor of " +
                                    std::to_string(shape.floor));
    }
    if (shape.gives_way && !shape.continues) {
        throw std::invalid_argument("dsv41 prefill serve: a request gives way between its turns only where the "
                                    "maker continues a session from the state it holds");
    }
    if (!shape.continues && forks != 0u) {
        throw std::invalid_argument("dsv41 prefill serve: --forks is 0 where the maker continues no session: a "
                                    "prompt begun from a kept end is a turn from a state");
    }
}

// The positions of the state a prompt of `count` ids `ids` gets, its last multiple of the shape's floor (the
// pipeline's quad); 0 for a prompt under a floor of them. Where the shape makes images, hands decode no tail rows and
// an image word lies past that quad and before the prompt's last id, the positions through the last such word, a
// part step of under a quad's rows: decode forces tokens, and an image's row is then a launch's alone.
constexpr size_t dsv41_pf_serve_end(const int32_t *ids, size_t count, const Dsv41PfServeShape &shape) {
    const size_t quads = count == 0u ? 0u : (count - 1u) / shape.floor * shape.floor;
    size_t end = quads;
    for (size_t p = quads; shape.images && !shape.tail_rows && quads != 0u && p + 1u < count; ++p) {
        end = dsv41_image_word_is(ids[p]) ? p + 1u : end;
    }
    return end;
}
// The asserts' shape: the pipeline's quads, with images. Under it the rule is the one decode's turn shares
// (dsv41_image_wire.h's dsv41_pf_serve_end), held here on that header's prompt.
constexpr Dsv41PfServeShape dsv41_pf_serve_end_quads = {.floor = dsv41_pf_serve_quad,
                                                        .cold = dsv41_pf_make_most - 1u,
                                                        .step = dsv41_pf_serve_quad,
                                                        .images = true,
                                                        .tail_rows = false,
                                                        .turn_images = true,
                                                        .continues = true,
                                                        .gives_way = true,
                                                        .launch_parts = true,
                                                        .least = dsv41_pf_make_most - 1u,
                                                        .grain = dsv41_pf_serve_quad,
                                                        .fork_reach = 0u,
                                                        .part_ends = true,
                                                        .lists_ends = true};
static_assert(dsv41_pf_serve_end(dsv41_pf_serve_end_made, 4u, dsv41_pf_serve_end_quads) == 0u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 5u, dsv41_pf_serve_end_quads) == 4u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 6u, dsv41_pf_serve_end_quads) == 4u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 7u, dsv41_pf_serve_end_quads) == 6u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 8u, dsv41_pf_serve_end_quads) == 7u);

// A prompt's turn: the positions of the state it continues, and those of the state it gets.
struct Dsv41PfServeTurn {
    size_t from, positions;
};
// The positions of the session whose state's ids are `held` (its positions' and the step's token; none, no session)
// where a prompt of `count` ids `ids` is that session's: it holds the positions' ids and the session is of the
// shape's least positions or more (the pipeline's: past a cold launch's most). 0: it is not. The session's step's
// token is not held to the prompt: a chat's last id is its turn's own, and no row was made of it.
size_t dsv41_pf_serve_behind(const int32_t *ids, size_t count, const std::vector<uint32_t> &held,
                             const Dsv41PfServeShape &shape) {
    const size_t end = dsv41_pf_serve_end(ids, count, shape), from = held.empty() ? 0u : held.size() - 1u;
    const bool holds = from >= shape.least && end >= from &&
                       std::equal(held.begin(), held.begin() + ptrdiff_t(from), ids,
                                  [](uint32_t id, int32_t asked) { return id == uint32_t(asked); });
    return holds ? from : 0u;
}
// The turn of a prompt of `count` ids `ids` behind the session whose state's ids are `held`: it continues the
// session it is (dsv41_pf_serve_behind) from a state that ends at a quad, a step's rows at most from the state's
// end's last multiple of the shape's grain, where its rows begin on the chips; any other prompt is
// made from position 0. A state a part step left off a quad is continued by no turn: the scan of a turn starts at a
// quad, so its session's next prompt begins from a kept end (Dsv41PfForker). A prompt with no
// quad past the session's positions (the same prompt again) gets the session's state as it stands, with no launch.
Dsv41PfServeTurn dsv41_pf_serve_turn(const int32_t *ids, size_t count, const std::vector<uint32_t> &held,
                                     const Dsv41PfServeShape &shape) {
    const size_t end = dsv41_pf_serve_end(ids, count, shape), cold = std::min(end, shape.cold),
                 from = dsv41_pf_serve_behind(ids, count, held, shape);
    const bool continues = from != 0u && from % shape.floor == 0u;
    const size_t reach = from - from % shape.grain + shape.step;
    return continues ? Dsv41PfServeTurn{from, std::min(end, reach)} : Dsv41PfServeTurn{0u, cold};
}

// A list of ids in blocks of dsv41_pf_serve_block ids, a hash a block, each block's begun from the one before's and the
// first from the tenant's key (dsv41_pf_serve_blocks): two lists of one tenant's whose k-th blocks hash the same share
// their first k blocks' ids, but where two hashes meet by chance. A lookup over the sessions finds the blocks a prompt
// shares with each by their hashes, by halves, and reads the ids of one block past them, in place of every id the two
// share (dsv41_pf_serve_shares_blocked); the session it picks it reads whole.
constexpr size_t dsv41_pf_serve_block = 256u;
constexpr uint64_t dsv41_pf_serve_hash_k1 = 0x9e3779b185ebca87ull, dsv41_pf_serve_hash_k2 = 0xc2b2ae3d27d4eb4full;
constexpr uint64_t dsv41_pf_serve_mixed(uint64_t h) {
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}
// The hashes `blocks` of the whole blocks of a list of `count` ids `ids` of the tenant `key`: four lanes a block, its
// ids in turn over them, from the block before's hash.
template<typename Id>
void dsv41_pf_serve_blocks(uint64_t key, const Id *ids, size_t count, std::vector<uint64_t> &blocks) {
    static_assert(dsv41_pf_serve_block % 4u == 0u);
    blocks.resize(count / dsv41_pf_serve_block);
    uint64_t chained = dsv41_pf_serve_mixed(key ^ dsv41_pf_serve_hash_k1);
    for (size_t k = 0; k < blocks.size(); ++k) {
        const Id *block = ids + k * dsv41_pf_serve_block;
        uint64_t lanes[4] = {chained, chained ^ dsv41_pf_serve_hash_k1, chained ^ dsv41_pf_serve_hash_k2, ~chained};
        for (size_t i = 0; i < dsv41_pf_serve_block; i += 4u) {
            for (size_t j = 0; j < 4u; ++j) {
                lanes[j] = std::rotl(lanes[j] + uint64_t(uint32_t(block[i + j])) * dsv41_pf_serve_hash_k2, 31) *
                           dsv41_pf_serve_hash_k1;
            }
        }
        chained = dsv41_pf_serve_mixed(lanes[0] ^ std::rotl(lanes[1], 17) ^ std::rotl(lanes[2], 34) ^
                                       std::rotl(lanes[3], 51));
        blocks[k] = chained;
    }
}

// A hash of `count` ids: the check that a prompt holds every one of a ghost's or an SSD record's positions' ids, past
// the whole blocks their hashes hold.
template<typename Id> uint64_t dsv41_pf_ssd_ids_hash(const Id *ids, size_t count) {
    uint64_t h = dsv41_pf_serve_mixed(count ^ dsv41_pf_serve_hash_k2);
    for (size_t i = 0; i < count; ++i) {
        h = std::rotl(h ^ (uint64_t(uint32_t(ids[i])) * dsv41_pf_serve_hash_k1), 29) * dsv41_pf_serve_hash_k2;
    }
    return dsv41_pf_serve_mixed(h);
}
// A session the server holds: its tenant's key, the ids of its state (its positions' and the step's token; none, no
// state), the count of the server's requests at its last, and whether a request in the make is its (`busy`).
// `lent`: the immutable state while any handoff holds it. The session stays busy until all return. `bytes`: what
// it is counted for under --session-bytes (dsv41_pf_serve_counted). `blocks`: the hashes of its ids' blocks
// (dsv41_pf_serve_blocks), which follow `held` (dsv41_pf_serve_hold); where they do not, a lookup reads its ids.
// `first` and `last`: the steady clock's seconds (dsv41_pf_serve_now) at its conversation's first request and its
// last, and `requests` its requests since its first, for the store's diagnostics alone (dsv41_pf_serve_entered).
struct Dsv41PfServeSession {
    uint64_t key = 0;
    std::vector<uint32_t> held = {};
    uint64_t used = 0;
    bool busy = false;
    const Dsv41UserState *lent = nullptr;
    uint64_t bytes = 0;
    std::vector<uint64_t> blocks = {};
    double first = 0.0, last = 0.0;
    uint32_t requests = 0;
};
// A session's ids are its `held` from here on, of its tenant `key`: its blocks' hashes follow them.
void dsv41_pf_serve_hold(Dsv41PfServeSession &session) {
    dsv41_pf_serve_blocks(session.key, session.held.data(), session.held.size(), session.blocks);
}
// The ids a prompt of `count` ids `ids`, whose blocks' hashes are `blocks`, shares with `session`'s from the first of
// both: the last block whose hash both hold the same and the ids past it read. That block is sought about `hint`'s
// (the session before's, where a tenant's sessions share an opening most part ids at the same block), first in
// steps that double, then by halves; a block found is one whose hash is the prompt's where the next's is not, so
// that the ids found are never fewer than those the two share: more only where two hashes met by chance, which a
// lookup holds against by reading the ids of the session it picks. A session whose blocks do not follow its ids (a
// count of them not its ids') is read whole.
size_t dsv41_pf_serve_shares_blocked(const int32_t *ids, size_t count, const std::vector<uint64_t> &blocks,
                                     const Dsv41PfServeSession &session, size_t &hint) {
    const auto same = [](int32_t asked, uint32_t id) { return uint32_t(asked) == id; };
    const auto holds = [&](size_t k) { return session.blocks[k - 1u] == blocks[k - 1u]; };
    const size_t most = std::min(count, session.held.size());
    // `whole` holds the prompt's hashes; past `top` none is held.
    size_t whole = 0, top = 0;
    if (session.blocks.size() == session.held.size() / dsv41_pf_serve_block) {
        top = std::min(blocks.size(), session.blocks.size());
        const size_t near = std::min(hint, top);
        if (near != 0u && holds(near)) {
            whole = near;
            for (size_t step = 1; whole < top; step *= 2u) {
                const size_t next = std::min(top, whole + step);
                if (!holds(next)) {
                    top = next - 1u;
                    break;
                }
                whole = next;
            }
        } else if (near != 0u) {
            top = near - 1u;
            for (size_t step = 1; top != 0u; step *= 2u) {
                const size_t next = top > step ? top - step + 1u : 1u;
                if (holds(next)) {
                    whole = next;
                    break;
                }
                top = next - 1u;
            }
        }
        while (whole < top) {
            const size_t mid = whole + (top - whole + 1u) / 2u;
            if (holds(mid)) {
                whole = mid;
            } else {
                top = mid - 1u;
            }
        }
        hint = whole;
    }
    const size_t from = whole * dsv41_pf_serve_block;
    return from + size_t(std::mismatch(ids + from, ids + most, session.held.data() + from, same).first - (ids + from));
}
// The same, sought from no session before.
size_t dsv41_pf_serve_shares_blocked(const int32_t *ids, size_t count, const std::vector<uint64_t> &blocks,
                                     const Dsv41PfServeSession &session) {
    size_t hint = 0;
    return dsv41_pf_serve_shares_blocked(ids, count, blocks, session, hint);
}
// Whether TT_LAB_DSV41_SHARED_CHECK is set: each lookup of the sessions by their blocks is held to the one that reads
// every id (dsv41_pf_serve_session_read, dsv41_pf_serve_shared_read), and a difference ends the server. Off in
// service: it costs what the blocks save.
bool dsv41_pf_serve_checks() {
    static const bool checks = std::getenv("TT_LAB_DSV41_SHARED_CHECK") != nullptr;
    return checks;
}

// The store's diagnostics: counts, sizes and ages, never a prompt's ids. A
// session that gives way, for --sessions (the one used longest ago, taken by a prompt that continues none) or for
// --session-bytes (dsv41_pf_serve_fit), is told by a line (dsv41_pf_serve_gone) and leaves a ghost: its last
// block's hash, which holds every block's before it (dsv41_pf_serve_blocks), its positions and when it went. A
// prompt that continues no session and whose blocks hold a ghost's past what it is begun from would have been a
// turn from that session's state: it was evicted (a thrash miss). Each prompt that enters the make is told by its
// kind (Dsv41PfServeKind, dsv41_pf_serve_entered), and the counts by a line a minute (dsv41_pf_serve_tell).
// `own`: a turn from its session's state; `kept`: begun from a kept end; `prefix`: it shares a block's ids or more
// with a session but is begun from no kept end; `evicted`: a ghost's, as above; `fresh` ("new"): none of these;
// `ssd`: a turn from a state the store's SSD tier gave back (Dsv41PfSsd).
enum class Dsv41PfServeKind : uint8_t { own, kept, prefix, evicted, fresh, ssd };
constexpr const char *dsv41_pf_serve_kind_names[] = {"own", "kept", "prefix", "evicted", "new", "ssd"};
// A session given way: when (dsv41_pf_serve_now), the positions of its state, whether for bytes, its place in the
// ghosts' order, and the hash of its positions' ids (dsv41_pf_ssd_ids_hash): a prompt is its session's only where it
// holds them all, as a turn from the state would, not where it parts inside the ids past its last whole block.
struct Dsv41PfServeGhost {
    double gone = 0.0;
    size_t positions = 0;
    bool bytes = false;
    uint64_t order = 0, ids_hash = 0;
};
// The ghosts held at the most, the oldest first to go: some 4 MB of them.
constexpr size_t dsv41_pf_serve_ghosts_most = 65536u;
// The server's store's counts: the ghosts by their last block's hash, in their order, and since the last line
// (dsv41_pf_serve_tell) its start, the main thread's CPU seconds then, the seconds of the sessions' lookups, the
// sessions given way for --sessions and for bytes and their idle seconds, the prompts by kind, their positions and
// those they were begun from, and of the evicted ones the positions lost and the seconds since their ghosts went.
struct Dsv41PfServeStore {
    std::unordered_map<uint64_t, Dsv41PfServeGhost> ghosts = {};
    std::deque<std::pair<uint64_t, uint64_t>> order = {};
    uint64_t ghosts_made = 0;
    double since = 0.0, cpu = 0.0, lookups = 0.0;
    uint64_t gave[2] = {}, kinds[6] = {}, positions = 0, behind = 0, lost = 0, parted = 0, unreturned = 0;
    std::vector<double> idle = {}, ago = {};
};
// The server's store's counts: one server a process.
Dsv41PfServeStore &dsv41_pf_serve_store() {
    static Dsv41PfServeStore store;
    return store;
}
// The steady clock's seconds.
double dsv41_pf_serve_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// The calling thread's CPU seconds, user and system; 0 where the host tells no thread's.
double dsv41_pf_serve_cpu() {
#ifdef RUSAGE_THREAD
    rusage used{};
    if (getrusage(RUSAGE_THREAD, &used) == 0) {
        return double(used.ru_utime.tv_sec + used.ru_stime.tv_sec) +
               1e-6 * double(used.ru_utime.tv_usec + used.ru_stime.tv_usec);
    }
#endif
    return 0.0;
}
// The host's MemAvailable in MiB; 0 where /proc/meminfo tells none.
uint64_t dsv41_pf_serve_available() {
    std::ifstream meminfo("/proc/meminfo");
    std::string name;
    uint64_t kib = 0;
    while (meminfo >> name >> kib) {
        if (name == "MemAvailable:") {
            return kib / 1024u;
        }
        meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0u;
}
// The store's counts from here on, none yet.
void dsv41_pf_serve_store_begun() {
    Dsv41PfServeStore &store = dsv41_pf_serve_store();
    store = {};
    store.since = dsv41_pf_serve_now();
    store.cpu = dsv41_pf_serve_cpu();
}
// A session given way at `now`, for bytes or not, leaves a ghost where its blocks follow its ids; past their most
// the oldest ghost goes.
void dsv41_pf_serve_haunt(const Dsv41PfServeSession &session, bool bytes, double now) {
    Dsv41PfServeStore &store = dsv41_pf_serve_store();
    if (session.blocks.empty() || session.blocks.size() != session.held.size() / dsv41_pf_serve_block) {
        return;
    }
    const uint64_t order = ++store.ghosts_made;
    const size_t positions = session.held.size() - 1u;
    store.ghosts[session.blocks.back()] = {now, positions, bytes, order,
                                           dsv41_pf_ssd_ids_hash(session.held.data(), positions)};
    store.order.emplace_back(session.blocks.back(), order);
    while (store.order.size() > dsv41_pf_serve_ghosts_most) {
        const auto [hash, made] = store.order.front();
        store.order.pop_front();
        const auto ghost = store.ghosts.find(hash);
        if (ghost != store.ghosts.end() && ghost->second.order == made) {
            store.ghosts.erase(ghost);
        }
    }
}
// A session gives way, for bytes or for --sessions, its line begun by the caller: the rest of it, its kept ends
// (`state`'s), its requests and its idle seconds and age; it is counted and leaves a ghost (dsv41_pf_serve_haunt).
// Its ids and state are the caller's to drop.
void dsv41_pf_serve_gone(const Dsv41PfServeSession &session, const Dsv41PfSession &state, bool bytes) {
    Dsv41PfServeStore &store = dsv41_pf_serve_store();
    const double now = dsv41_pf_serve_now(), idle = now - session.last;
    std::printf("; %zu kept ends, %u requests, idle %.1f s, %.1f s since its first\n", state.forks.size(),
                session.requests, idle, now - session.first);
    store.gave[bytes ? 1 : 0] += 1u;
    store.idle.push_back(idle);
    dsv41_pf_serve_haunt(session, bytes, now);
}
// The ghost whose blocks a prompt's blocks' hashes `blocks` hold, the most of them, and its hash; none, nothing.
std::optional<std::pair<uint64_t, Dsv41PfServeGhost>> dsv41_pf_serve_ghost(const std::vector<uint64_t> &blocks) {
    const Dsv41PfServeStore &store = dsv41_pf_serve_store();
    for (size_t k = blocks.size(); k != 0u && !store.ghosts.empty(); --k) {
        const auto ghost = store.ghosts.find(blocks[k - 1u]);
        if (ghost != store.ghosts.end()) {
            return *ghost;
        }
    }
    return std::nullopt;
}
// A prompt's kind: a turn from its session's state at `continued` (0, none), else evicted where a ghost's state of
// `ghost` positions within its own (0, none) is past the kept end it is begun from, else by that kept end and the
// ids it shares (`shared`).
Dsv41PfServeKind dsv41_pf_serve_kind(size_t continued, size_t positions, size_t shares, size_t ghost) {
    using enum Dsv41PfServeKind;
    return continued != 0u ? own
           : ghost > positions ? evicted
           : positions != 0u   ? kept
           : shares >= dsv41_pf_serve_block ? prefix
                                            : fresh;
}
// The store's SSD tier: with --ssd-dir, a session that gives way, for bytes or for
// --sessions, sends its state's host copy to one file on the host's NVMe instead of dropping it, and a later prompt
// of its tenant that continues it finds it there and is a turn from it, as from a session the server held. The file
// is the process's own: opened O_DIRECT, unlinked at once, so it ends with the process and no state outlives it,
// as none in the host's memory does. A writer thread of its own writes it in 2 MiB pieces, held to --ssd-write-mbps;
// the main thread only moves a state into the writer's queue (bounded: past it the state is dropped as before, and
// counted) and, for a prompt that finds a record, reads it back at once with pread. The file is a ring of
// --ssd-bytes: a record past its end goes to its start, and the records it then covers give way, the oldest first.
// A record read back leaves the file (its session holds the state again). Each record is checked on its way back:
// its header's tenant, ids' hash and length, and a sum over its bytes; any difference is a miss, counted. Nothing of
// a record is told but counts, sizes and times.
// A record's state, moved from its session: the tenant's key, the positions its prompt shared at its begin, the
// state and the maker's bytes beside it.
struct Dsv41PfSsdPayload {
    uint64_t key = 0;
    uint32_t shared = 0;
    Dsv41UserState state = {};
    std::vector<uint8_t> engine = {};
};
// A record the tier holds: its tenant, the positions of its state (its ids but the step's token), a hash of those
// positions' ids (dsv41_pf_ssd_ids_hash) and the hash of their last whole block (dsv41_pf_serve_blocks), by which
// a prompt finds it; when it went; and in the file its place and length (0 while it waits for the writer, or the
// writer writes it) and the sum of its bytes.
struct Dsv41PfSsdRecord {
    uint64_t key = 0, ids_hash = 0, last_block = 0;
    size_t positions = 0;
    double gone = 0.0;
    uint64_t offset = 0, length = 0, sum = 0, queued = 0;
    bool written = false, writing = false;
};
// A record's header in the file, a 4 KiB page of its own.
struct Dsv41PfSsdHeader {
    uint64_t magic, id, key, ids_hash, positions, bytes, sum;
};
constexpr uint64_t dsv41_pf_ssd_magic = 0x31445353'34565344ull; // "DSV4SSD1"
constexpr uint64_t dsv41_pf_ssd_page = 4096u, dsv41_pf_ssd_piece = 2u << 20;
// The queue's bytes at the most: past them a session given way is dropped, as with no tier.
constexpr uint64_t dsv41_pf_ssd_queue_bytes = 4ull << 30;
// The tier's writes a second without --ssd-write-mbps, in MB: 8.6 TB a day at the most, about one write a day of
// a prefill host's 7 TB drive. Past it the writer's queue fills and states are dropped as without the tier.
constexpr uint32_t dsv41_pf_ssd_mbps = 100u;
// A sum over `bytes` bytes, 8 at a time, the last word padded with zeros.
uint64_t dsv41_pf_ssd_sum(const uint8_t *bytes, size_t count) {
    uint64_t h = dsv41_pf_serve_mixed(count ^ dsv41_pf_serve_hash_k1);
    size_t i = 0;
    for (; i + 8u <= count; i += 8u) {
        uint64_t word;
        std::memcpy(&word, bytes + i, 8u);
        h = std::rotl(h ^ (word * dsv41_pf_serve_hash_k2), 31) * dsv41_pf_serve_hash_k1;
    }
    uint64_t last = 0;
    std::memcpy(&last, bytes + i, count - i);
    return dsv41_pf_serve_mixed(h ^ last);
}
// A record's bytes as one run, the payload's lists each behind its length, 8-byte aligned: written by `put` into a
// buffer of `room` or counted with none.
struct Dsv41PfSsdWriter {
    uint8_t *at = nullptr;
    size_t size = 0;
    void bytes(const void *from, size_t count) {
        const uint64_t length = count;
        if (at != nullptr) {
            std::memcpy(at + size, &length, 8u);
            if (count != 0u) {
                std::memcpy(at + size + 8u, from, count);
            }
        }
        size += 8u + (count + 7u) / 8u * 8u;
    }
    template<typename T> void list(const std::vector<T> &list) {
        bytes(list.data(), list.size() * sizeof(T));
    }
    template<typename T> void lists(const std::vector<std::vector<T>> &lists) {
        const uint64_t count = lists.size();
        bytes(&count, 8u);
        for (const std::vector<T> &one : lists) {
            list(one);
        }
    }
    void payload(const Dsv41PfSsdPayload &p) {
        const uint64_t head[2] = {p.shared, p.state.stands ? 1u : 0u};
        bytes(head, sizeof(head));
        list(p.state.tokens);
        list(p.state.sources);
        lists(p.state.windows);
        lists(p.state.entries);
        lists(p.state.keys);
        lists(p.state.rings);
        lists(p.state.drafter);
        list(p.engine);
    }
    void session(const Dsv41PfSession &s) {
        const Dsv41UserState &st = *s.state;
        const uint64_t head[2] = {s.shared, st.stands ? 1u : 0u};
        bytes(head, sizeof(head));
        list(st.tokens);
        list(st.sources);
        lists(st.windows);
        lists(st.entries);
        lists(st.keys);
        lists(st.rings);
        lists(st.drafter);
        list(s.engine);
    }
};
// The payload of a record's bytes, each length held to what is left; false where one is past it.
struct Dsv41PfSsdReader {
    const uint8_t *at;
    size_t size, read = 0;
    bool fails = false;
    const uint8_t *bytes(size_t &count) {
        uint64_t length = 0;
        if (fails || read + 8u > size) {
            fails = true;
            return nullptr;
        }
        std::memcpy(&length, at + read, 8u);
        const size_t padded = (length + 7u) / 8u * 8u;
        if (length > size || read + 8u + padded > size) {
            fails = true;
            return nullptr;
        }
        const uint8_t *from = at + read + 8u;
        read += 8u + padded;
        count = length;
        return from;
    }
    template<typename T> void list(std::vector<T> &list) {
        size_t count = 0;
        const uint8_t *from = bytes(count);
        if (from == nullptr || count % sizeof(T) != 0u) {
            fails = true;
            return;
        }
        list.resize(count / sizeof(T));
        if (count != 0u) {
            std::memcpy(list.data(), from, count);
        }
    }
    template<typename T> void lists(std::vector<std::vector<T>> &lists) {
        size_t count = 0;
        const uint8_t *from = bytes(count);
        uint64_t n = 0;
        if (from == nullptr || count != 8u) {
            fails = true;
            return;
        }
        std::memcpy(&n, from, 8u);
        if (n > size / 8u) {
            fails = true;
            return;
        }
        lists.resize(n);
        for (std::vector<T> &one : lists) {
            list(one);
        }
    }
    bool payload(Dsv41PfSsdPayload &p) {
        size_t count = 0;
        const uint8_t *head = bytes(count);
        if (head == nullptr || count != 16u) {
            return false;
        }
        uint64_t words[2];
        std::memcpy(words, head, 16u);
        p.shared = uint32_t(words[0]);
        p.state.stands = words[1] != 0u;
        list(p.state.tokens);
        list(p.state.sources);
        lists(p.state.windows);
        lists(p.state.entries);
        lists(p.state.keys);
        lists(p.state.rings);
        lists(p.state.drafter);
        list(p.engine);
        return !fails && read == size;
    }
};
// A buffer of 4 KiB pages, aligned for O_DIRECT.
struct Dsv41PfSsdBuffer {
    uint8_t *data = nullptr;
    size_t size = 0;
    explicit Dsv41PfSsdBuffer(size_t bytes)
        : size((bytes + dsv41_pf_ssd_page - 1u) / dsv41_pf_ssd_page * dsv41_pf_ssd_page) {
        if (posix_memalign((void **)&data, dsv41_pf_ssd_page, size) != 0) {
            throw std::bad_alloc();
        }
        std::memset(data, 0, size);
    }
    Dsv41PfSsdBuffer(const Dsv41PfSsdBuffer &) = delete;
    Dsv41PfSsdBuffer &operator=(const Dsv41PfSsdBuffer &) = delete;
    ~Dsv41PfSsdBuffer() {
        std::free(data);
    }
};
// The tier's counts since the store's last line (dsv41_pf_serve_tell), and the bytes written since its open.
struct Dsv41PfSsdCounts {
    uint64_t written = 0, records_written = 0, read = 0, from_queue = 0, dropped = 0, unfit = 0, busy = 0,
             failed = 0, overwritten = 0, unusable = 0;
    std::vector<double> read_ms = {};
};
// The tier: off until opened (dsv41_pf_ssd_open). One a process, as the store's counts are.
struct Dsv41PfSsd {
    bool on = false, direct = false;
    int fd = -1;
    std::string path;
    uint64_t cap = 0, rate = 0;
    size_t least = 0, floor = 1;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::unordered_map<uint64_t, Dsv41PfSsdRecord> records;
    std::unordered_map<uint64_t, std::vector<uint64_t>> by_block;
    std::deque<std::pair<uint64_t, std::unique_ptr<Dsv41PfSsdPayload>>> queue;
    std::deque<uint64_t> log;
    uint64_t next_id = 0, head = 0, queued_bytes = 0, held_bytes = 0, written_total = 0;
    // The region the main thread reads; the writer waits to write over it.
    bool reading = false;
    uint64_t reading_offset = 0, reading_length = 0;
    // A test's hold on the writer: it takes nothing from the queue while it holds.
    bool held_writer = false;
    uint64_t queue_cap = dsv41_pf_ssd_queue_bytes;
    Dsv41PfSsdCounts counts;
    std::jthread writer;
};
Dsv41PfSsd &dsv41_pf_ssd() {
    static Dsv41PfSsd tier;
    return tier;
}
// A record's index entries go (the caller holds the mutex).
void dsv41_pf_ssd_unindex(Dsv41PfSsd &tier, uint64_t id) {
    const auto record = tier.records.find(id);
    if (record == tier.records.end()) {
        return;
    }
    const auto entries = tier.by_block.find(record->second.last_block);
    if (entries != tier.by_block.end()) {
        std::erase(entries->second, id);
        if (entries->second.empty()) {
            tier.by_block.erase(entries);
        }
    }
    if (record->second.written) {
        tier.held_bytes -= record->second.length;
    }
    tier.records.erase(record);
}
// The writer's loop: each queued record written to the ring's next place, the records it covers given way first.
void dsv41_pf_ssd_write_loop(std::stop_token stop) {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    using Clock = std::chrono::steady_clock;
    Clock::time_point due = Clock::now();
    while (!stop.stop_requested()) {
        std::unique_lock lock(tier.mutex);
        tier.wake.wait(lock, stop, [&] { return !tier.queue.empty() && !tier.held_writer; });
        if (stop.stop_requested()) {
            return;
        }
        auto [id, payload] = std::move(tier.queue.front());
        tier.queue.pop_front();
        const auto found = tier.records.find(id);
        if (found == tier.records.end()) {
            continue;
        }
        found->second.writing = true;
        const Dsv41PfSsdRecord record = found->second;
        lock.unlock();
        Dsv41PfSsdWriter counted;
        counted.payload(*payload);
        const size_t bytes = counted.size;
        Dsv41PfSsdBuffer buffer(dsv41_pf_ssd_page + bytes);
        Dsv41PfSsdWriter put{buffer.data + dsv41_pf_ssd_page};
        put.payload(*payload);
        const uint64_t sum = dsv41_pf_ssd_sum(buffer.data + dsv41_pf_ssd_page, bytes);
        const Dsv41PfSsdHeader header{dsv41_pf_ssd_magic, id,    record.key, record.ids_hash,
                                      record.positions,   bytes, sum};
        std::memcpy(buffer.data, &header, sizeof(header));
        const uint64_t length = buffer.size;
        lock.lock();
        tier.queued_bytes -= std::min(tier.queued_bytes, record.queued);
        payload.reset();
        if (length > tier.cap || !tier.records.contains(id)) {
            tier.counts.dropped += tier.records.contains(id) ? 1u : 0u;
            dsv41_pf_ssd_unindex(tier, id);
            continue;
        }
        if (tier.head + length > tier.cap) {
            tier.head = 0;
        }
        const auto covers = [&](uint64_t offset, uint64_t size) {
            return offset < tier.head + length && tier.head < offset + size;
        };
        // The records the place covers give way, the oldest first; a region the main thread reads is waited for.
        tier.wake.wait(lock, stop, [&] { return !tier.reading || !covers(tier.reading_offset, tier.reading_length); });
        while (!tier.log.empty()) {
            const auto oldest = tier.records.find(tier.log.front());
            if (oldest == tier.records.end()) {
                tier.log.pop_front();
                continue;
            }
            if (!covers(oldest->second.offset, oldest->second.length)) {
                break;
            }
            tier.counts.overwritten += 1u;
            dsv41_pf_ssd_unindex(tier, tier.log.front());
            tier.log.pop_front();
        }
        const uint64_t offset = tier.head;
        tier.head += length;
        lock.unlock();
        bool wrote = true;
        for (uint64_t done = 0; done < length && !stop.stop_requested();) {
            const uint64_t piece = std::min(dsv41_pf_ssd_piece, length - done);
            if (tier.rate != 0u) {
                const std::chrono::duration<double> takes(double(piece) / double(tier.rate));
                due = std::max(due, Clock::now()) + std::chrono::duration_cast<Clock::duration>(takes);
                std::this_thread::sleep_until(due);
            }
            const ssize_t put_bytes = pwrite(tier.fd, buffer.data + done, piece, off_t(offset + done));
            if (put_bytes != ssize_t(piece)) {
                wrote = false;
                break;
            }
            done += piece;
        }
        lock.lock();
        const auto now_record = tier.records.find(id);
        if (!wrote || now_record == tier.records.end()) {
            tier.counts.failed += wrote ? 0u : 1u;
            dsv41_pf_ssd_unindex(tier, id);
            continue;
        }
        now_record->second.offset = offset;
        now_record->second.length = length;
        now_record->second.sum = sum;
        now_record->second.written = true;
        now_record->second.writing = false;
        tier.held_bytes += length;
        tier.log.push_back(id);
        tier.counts.written += length;
        tier.counts.records_written += 1u;
        tier.written_total += length;
    }
}
// The tier opened on `dir`: its file of `cap` bytes at the most (the filesystem holds that many free or the tier is
// refused), written `rate` bytes a second at the most (0, no bound); a session's state of fewer than `least`
// positions, or off a multiple of `floor`, is no record (no turn would continue it).
void dsv41_pf_ssd_open(const std::string &dir, uint64_t cap, uint64_t rate, size_t least, size_t floor) {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    if (tier.on) {
        throw std::logic_error("dsv41 prefill serve: the SSD tier is open already");
    }
    struct statvfs fs{};
    if (statvfs(dir.c_str(), &fs) != 0) {
        throw std::invalid_argument("dsv41 prefill serve: --ssd-dir " + dir + " is no directory the host holds");
    }
    const uint64_t free = uint64_t(fs.f_bavail) * fs.f_frsize;
    if (free < cap) {
        throw std::invalid_argument("dsv41 prefill serve: --ssd-dir " + dir + " holds " + std::to_string(free) +
                                    " B free, under --ssd-bytes " + std::to_string(cap));
    }
    tier.path = dir + "/dsv41-pf-ssd." + std::to_string(getpid());
    tier.direct = true;
    tier.fd = open(tier.path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
    if (tier.fd < 0 && errno == EINVAL) {
        tier.direct = false;
        tier.fd = open(tier.path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
    if (tier.fd < 0) {
        throw std::invalid_argument("dsv41 prefill serve: the SSD tier's file under " + dir + " is not opened: " +
                                    std::strerror(errno));
    }
    unlink(tier.path.c_str());
    tier.cap = cap / dsv41_pf_ssd_page * dsv41_pf_ssd_page;
    tier.rate = rate;
    tier.least = least;
    tier.floor = floor;
    tier.records.clear();
    tier.by_block.clear();
    tier.queue.clear();
    tier.log.clear();
    tier.next_id = tier.head = tier.queued_bytes = tier.held_bytes = tier.written_total = 0u;
    tier.reading = tier.held_writer = false;
    tier.queue_cap = dsv41_pf_ssd_queue_bytes;
    tier.counts = {};
    tier.on = true;
    tier.writer = std::jthread(dsv41_pf_ssd_write_loop);
    std::printf("dsv41 prefill serve: the SSD tier is open under %s: %llu B at the most, %s, written %s; its file is "
                "the process's own, unlinked, and ends with it\n",
                dir.c_str(), (unsigned long long)tier.cap, tier.direct ? "O_DIRECT" : "through the page cache",
                rate == 0u ? "with no bound" : (std::to_string(rate / 1000000u) + " MB/s at the most").c_str());
    std::fflush(stdout);
}
// The tier closed: its writer stopped, its records and file gone.
void dsv41_pf_ssd_close() {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    if (!tier.on) {
        return;
    }
    tier.writer.request_stop();
    tier.wake.notify_all();
    if (tier.writer.joinable()) {
        tier.writer.join();
    }
    close(tier.fd);
    tier.fd = -1;
    tier.records.clear();
    tier.by_block.clear();
    tier.queue.clear();
    tier.log.clear();
    tier.on = false;
}
// A session's state gives way to the tier: moved from `state` (its kept ends stay the caller's), with the tenant
// `key`, a record its prompt finds again. One the tier cannot take is dropped, as with no tier, and counted: a state
// of fewer positions than a turn continues, a stand-in's, or one past the queue's bytes.
void dsv41_pf_ssd_spill(uint64_t key, Dsv41PfSession &state) {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    if (!tier.on || !state.state) {
        return;
    }
    const std::vector<uint32_t> &tokens = state.state->tokens;
    const size_t positions = tokens.empty() ? 0u : tokens.size() - 1u;
    if (positions < tier.least || positions % tier.floor != 0u || positions < dsv41_pf_serve_block ||
        state.state->stands) {
        const std::lock_guard lock(tier.mutex);
        tier.counts.unfit += 1u;
        return;
    }
    std::vector<uint64_t> blocks;
    dsv41_pf_serve_blocks(key, tokens.data(), positions, blocks);
    const uint64_t bytes = dsv41_pf_session_bytes(state);
    auto payload = std::make_unique<Dsv41PfSsdPayload>(Dsv41PfSsdPayload{key, state.shared, std::move(*state.state),
                                                                         std::move(state.engine)});
    state.state.reset();
    state.engine = {};
    const std::lock_guard lock(tier.mutex);
    if (tier.queued_bytes + bytes > tier.queue_cap) {
        tier.counts.dropped += 1u;
        return;
    }
    const uint64_t id = ++tier.next_id;
    Dsv41PfSsdRecord &record = tier.records[id];
    record = {key, dsv41_pf_ssd_ids_hash(payload->state.tokens.data(), positions), blocks.back(), positions,
              dsv41_pf_serve_now()};
    record.queued = bytes;
    tier.by_block[blocks.back()].push_back(id);
    tier.queued_bytes += bytes;
    tier.queue.emplace_back(id, std::move(payload));
    tier.wake.notify_all();
}
// The record a prompt of `count` ids `ids` of tenant `key`, whose blocks' hashes are `blocks` and whose state ends
// at `end`, continues: the one whose positions' ids it holds, the most of them, `end` or fewer. Its id and positions;
// none, nothing. Nothing is read.
std::optional<std::pair<uint64_t, size_t>> dsv41_pf_ssd_find(uint64_t key, const int32_t *ids, size_t count,
                                                              const std::vector<uint64_t> &blocks, size_t end) {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    if (!tier.on) {
        return std::nullopt;
    }
    const std::lock_guard lock(tier.mutex);
    for (size_t k = blocks.size(); k != 0u && !tier.by_block.empty(); --k) {
        const auto entries = tier.by_block.find(blocks[k - 1u]);
        if (entries == tier.by_block.end()) {
            continue;
        }
        std::optional<std::pair<uint64_t, size_t>> best;
        for (const uint64_t id : entries->second) {
            const Dsv41PfSsdRecord &record = tier.records.at(id);
            const bool fits = record.key == key && record.positions / dsv41_pf_serve_block == k &&
                              record.positions <= end && record.positions < count &&
                              (!best || record.positions > best->second) &&
                              dsv41_pf_ssd_ids_hash(ids, record.positions) == record.ids_hash;
            if (fits) {
                best = std::pair{id, record.positions};
            }
        }
        if (best) {
            return best;
        }
    }
    return std::nullopt;
}
// The state of record `id` back from the tier, which then holds it no more: from the writer's queue where it waits
// there, else read from the file and checked (dsv41_pf_ssd_sum, the header's words). None where the writer writes it
// now, where the ring covered it since it was found, or where a check fails; each is counted.
std::optional<Dsv41PfSsdPayload> dsv41_pf_ssd_take(uint64_t id) {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    const double began = dsv41_pf_serve_now();
    std::unique_lock lock(tier.mutex);
    const auto found = tier.records.find(id);
    if (found == tier.records.end()) {
        return std::nullopt;
    }
    const Dsv41PfSsdRecord record = found->second;
    if (record.writing) {
        tier.counts.busy += 1u;
        std::printf("dsv41 prefill serve: the SSD tier's record of %zu positions is not given back: the writer "
                    "writes it now\n",
                    record.positions);
        return std::nullopt;
    }
    if (!record.written) {
        const auto queued = std::ranges::find(tier.queue, id, &decltype(tier.queue)::value_type::first);
        if (queued == tier.queue.end()) {
            tier.counts.busy += 1u;
            return std::nullopt;
        }
        std::unique_ptr<Dsv41PfSsdPayload> payload = std::move(queued->second);
        tier.queue.erase(queued);
        tier.queued_bytes -= std::min(tier.queued_bytes, record.queued);
        dsv41_pf_ssd_unindex(tier, id);
        tier.counts.from_queue += 1u;
        return std::move(*payload);
    }
    dsv41_pf_ssd_unindex(tier, id);
    tier.reading = true;
    tier.reading_offset = record.offset;
    tier.reading_length = record.length;
    lock.unlock();
    Dsv41PfSsdBuffer buffer(record.length);
    bool read = true;
    for (uint64_t done = 0; done < record.length && read;) {
        const uint64_t piece = std::min(dsv41_pf_ssd_piece, record.length - done);
        read = pread(tier.fd, buffer.data + done, piece, off_t(record.offset + done)) == ssize_t(piece);
        done += piece;
    }
    lock.lock();
    tier.reading = false;
    tier.wake.notify_all();
    Dsv41PfSsdHeader header{};
    std::memcpy(&header, buffer.data, sizeof(header));
    Dsv41PfSsdPayload payload;
    payload.key = record.key;
    const bool sound = read && header.magic == dsv41_pf_ssd_magic && header.id == id && header.key == record.key &&
                       header.ids_hash == record.ids_hash && header.positions == record.positions &&
                       header.sum == record.sum && dsv41_pf_ssd_page + header.bytes <= record.length &&
                       dsv41_pf_ssd_sum(buffer.data + dsv41_pf_ssd_page, header.bytes) == header.sum &&
                       Dsv41PfSsdReader{buffer.data + dsv41_pf_ssd_page, header.bytes}.payload(payload) &&
                       payload.state.tokens.size() == record.positions + 1u;
    if (!sound) {
        tier.counts.failed += 1u;
        std::printf("dsv41 prefill serve: the SSD tier's record of %zu positions is not given back: %s\n",
                    record.positions, read ? "its bytes fail its checks" : "its read failed");
        return std::nullopt;
    }
    tier.counts.read += 1u;
    tier.counts.read_ms.push_back(1e3 * (dsv41_pf_serve_now() - began));
    return payload;
}
// A record's state that a prompt's turn will not continue after all (dsv41_pf_serve_turn says otherwise): counted.
void dsv41_pf_ssd_unusable() {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    const std::lock_guard lock(tier.mutex);
    tier.counts.unusable += 1u;
    std::printf("dsv41 prefill serve: the SSD tier gave a state back that the prompt's turn does not continue\n");
}
// Whether the writer's queue is empty and it writes nothing: a test's wait.
bool dsv41_pf_ssd_idle() {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    const std::lock_guard lock(tier.mutex);
    return tier.queue.empty() && std::ranges::none_of(tier.records, [](const auto &r) { return r.second.writing; });
}
// The tier's part of the store's line a minute (dsv41_pf_serve_tell), its counts begun again behind it; empty
// where it is off.
std::string dsv41_pf_ssd_told(double over) {
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    if (!tier.on) {
        return {};
    }
    const std::lock_guard lock(tier.mutex);
    std::vector<double> &ms = tier.counts.read_ms;
    std::ranges::sort(ms);
    const auto at = [&](size_t part) {
        return ms.empty() ? 0.0 : ms[std::min(ms.size() - 1u, ms.size() * part / 100u)];
    };
    char line[640];
    std::snprintf(line, sizeof(line),
                  "; ssd: %zu records, %llu B of --ssd-bytes %llu, %zu queued; wrote %llu records, %llu B (%.0f MB/s), "
                  "%llu B since its open; read %llu (p50 %.1f ms, p99 %.1f ms), %llu from the queue; dropped %llu, "
                  "unfit %llu, busy %llu, failed %llu, overwritten %llu, unusable %llu",
                  tier.records.size(), (unsigned long long)tier.held_bytes, (unsigned long long)tier.cap,
                  tier.queue.size(), (unsigned long long)tier.counts.records_written,
                  (unsigned long long)tier.counts.written, double(tier.counts.written) / 1e6 / std::max(over, 1e-9),
                  (unsigned long long)tier.written_total, (unsigned long long)tier.counts.read, at(50u), at(99u),
                  (unsigned long long)tier.counts.from_queue, (unsigned long long)tier.counts.dropped,
                  (unsigned long long)tier.counts.unfit, (unsigned long long)tier.counts.busy,
                  (unsigned long long)tier.counts.failed, (unsigned long long)tier.counts.overwritten,
                  (unsigned long long)tier.counts.unusable);
    tier.counts = {};
    return line;
}

// Model-agnostic CPU KV sharing tier (src/serve/dsv41_kv_share.h): publishes immutable serialized Dsv41PfSsdPayload
// snapshots to a local TCP-served LRU store (--kv-listen) and/or remote standalone CPU KV servers (--kv-put-peers),
// and fetches warm prefixes from peer prefill hosts or standalone KV servers (--kv-peers).
constexpr uint64_t dsv41_pf_kv_default_bytes = 32ull << 30;

Dsv41KvFormatSig dsv41_pf_kv_format(const Dsv41PfServeShape &shape) {
    return Dsv41KvFormatSig{uint32_t(shape.floor), uint32_t(shape.grain), uint32_t(shape.least),
                            uint32_t(dsv41_handoff_version), 1u, 0u};
}

struct Dsv41PfKvJob {
    size_t slot = 0;
    const Dsv41PfSession *borrowed = nullptr;
    uint64_t key = 0;
    size_t positions = 0;
};

struct Dsv41PfKv {
    bool on = false;
    size_t least = 0, floor = 0;
    Dsv41KvFormatSig format = {};
    std::shared_ptr<Dsv41KvShareStore> store;
    std::unique_ptr<Dsv41KvShareServer> server;
    std::unique_ptr<Dsv41KvShareClient> client;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::condition_variable slot_cv;
    std::deque<Dsv41PfKvJob> queue;
    std::unordered_set<size_t> active_slots;
    std::atomic<size_t> borrowed_count{0};
    bool pub_busy = false;
    uint64_t pub_queued = 0, pub_dropped = 0, pub_unfit = 0, restored_hits = 0, restored_unusable = 0;
    std::jthread publisher;
};

Dsv41PfKv &dsv41_pf_kv() {
    static Dsv41PfKv kv;
    return kv;
}

void dsv41_pf_kv_pub_loop(std::stop_token stop) {
    Dsv41PfKv &kv = dsv41_pf_kv();
    while (true) {
        Dsv41PfKvJob job;
        {
            std::unique_lock lock(kv.mutex);
            kv.wake.wait(lock, stop, [&] { return !kv.queue.empty(); });
            if (kv.queue.empty()) {
                kv.active_slots.clear();
                kv.borrowed_count.store(0u, std::memory_order_release);
                kv.slot_cv.notify_all();
                return;
            }
            job = kv.queue.front();
            kv.queue.pop_front();
            kv.pub_busy = true;
        }
        // Serialize and hash directly from the borrowed idle session slot on the background thread (zero main-thread
        // memcpy), then release the slot borrow immediately before CRC / store / async network PUT.
        std::shared_ptr<Dsv41KvBlob> blob;
        if (job.borrowed && job.borrowed->state) {
            const std::vector<uint32_t> &tokens = job.borrowed->state->tokens;
            const size_t positions = job.positions;
            std::vector<uint64_t> blocks;
            dsv41_pf_serve_blocks(job.key, tokens.data(), positions, blocks);
            if (!blocks.empty()) {
                const uint64_t hash = dsv41_pf_ssd_ids_hash(tokens.data(), positions);
                Dsv41PfSsdWriter measure{nullptr};
                measure.session(*job.borrowed);
                blob = std::make_shared<Dsv41KvBlob>();
                blob->bytes.resize(measure.size);
                Dsv41PfSsdWriter put{blob->bytes.data()};
                put.session(*job.borrowed);
                blob->meta.tenant_key = job.key;
                blob->meta.ids_hash = hash;
                blob->meta.last_block = blocks.back();
                blob->meta.positions = positions;
                blob->meta.payload_bytes = blob->bytes.size();
                blob->meta.format = kv.format;
            }
        }
        {
            const std::lock_guard lock(kv.mutex);
            kv.active_slots.erase(job.slot);
            kv.borrowed_count.store(kv.active_slots.size(), std::memory_order_release);
            kv.slot_cv.notify_all();
        }
        if (blob) {
            blob->meta.payload_crc32c = dsv41_crc32c(0u, blob->bytes.data(), blob->bytes.size());
            if (kv.store) {
                kv.store->put(blob);
            }
            if (kv.client && kv.client->has_put_peers()) {
                kv.client->enqueue_put(blob);
            }
        }
        {
            const std::lock_guard lock(kv.mutex);
            kv.pub_busy = false;
            kv.wake.notify_all();
        }
    }
}

void dsv41_pf_kv_wait_slot(size_t slot) {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on || kv.borrowed_count.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::unique_lock lock(kv.mutex);
    kv.slot_cv.wait(lock, [&] { return !kv.active_slots.contains(slot); });
}

void dsv41_pf_kv_drain_borrows() {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on || kv.borrowed_count.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::unique_lock lock(kv.mutex);
    kv.slot_cv.wait(lock, [&] { return kv.active_slots.empty(); });
}

void dsv41_pf_kv_close() {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on) {
        return;
    }
    dsv41_pf_kv_drain_borrows();
    if (kv.publisher.joinable()) {
        kv.publisher.request_stop();
        kv.wake.notify_all();
        kv.publisher.join();
    }
    if (kv.client) {
        kv.client->stop();
        kv.client.reset();
    }
    if (kv.server) {
        kv.server->stop();
        kv.server.reset();
    }
    kv.store.reset();
    const std::lock_guard lock(kv.mutex);
    kv.queue.clear();
    kv.active_slots.clear();
    kv.borrowed_count.store(0u, std::memory_order_release);
    kv.pub_busy = false;
    kv.pub_queued = kv.pub_dropped = kv.pub_unfit = kv.restored_hits = kv.restored_unusable = 0u;
    kv.on = false;
}

void dsv41_pf_kv_open_raw(const std::optional<sockaddr_in> &listen_addr, const std::vector<sockaddr_in> &read_peers,
                          const std::vector<sockaddr_in> &put_peers, const std::vector<unsigned char> &secret,
                          uint64_t max_bytes, const Dsv41PfServeShape &shape) {
    dsv41_pf_kv_close();
    if (!listen_addr && read_peers.empty() && put_peers.empty()) {
        return;
    }
    Dsv41PfKv &kv = dsv41_pf_kv();
    kv.least = shape.least;
    kv.floor = shape.floor;
    kv.format = dsv41_pf_kv_format(shape);
    if (listen_addr) {
        const uint64_t cap = max_bytes != 0u ? max_bytes : dsv41_pf_kv_default_bytes;
        kv.store = std::make_shared<Dsv41KvShareStore>(cap);
        kv.server = std::make_unique<Dsv41KvShareServer>(*listen_addr, secret, kv.store);
    }
    if (!read_peers.empty() || !put_peers.empty()) {
        kv.client = std::make_unique<Dsv41KvShareClient>(read_peers, put_peers, secret);
    }
    kv.active_slots.clear();
    kv.borrowed_count.store(0u, std::memory_order_release);
    kv.pub_busy = false;
    kv.pub_queued = kv.pub_dropped = kv.pub_unfit = kv.restored_hits = kv.restored_unusable = 0u;
    kv.on = true;
    if (kv.store || (kv.client && kv.client->has_put_peers())) {
        kv.publisher = std::jthread(dsv41_pf_kv_pub_loop);
    }
}

void dsv41_pf_kv_open(const std::string &listen, const std::string &peers, const std::string &put_peers,
                      const std::string &secret_path, uint64_t max_bytes, const Dsv41PfServeShape &shape) {
    if (listen.empty() && peers.empty() && put_peers.empty()) {
        return;
    }
    const std::vector<unsigned char> secret = dsv41_kv_read_secret(secret_path);
    const std::optional<sockaddr_in> listen_addr =
        listen.empty() ? std::nullopt : std::optional<sockaddr_in>(dsv41_kv_parse_addr(listen));
    const std::vector<sockaddr_in> r_peers = dsv41_kv_parse_addrs(peers);
    const std::vector<sockaddr_in> p_peers = dsv41_kv_parse_addrs(put_peers);
    dsv41_pf_kv_open_raw(listen_addr, r_peers, p_peers, secret, max_bytes, shape);
}

void dsv41_pf_kv_publish_borrow(size_t slot, uint64_t key, const Dsv41PfSession &state) {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on || !state.state || (!kv.store && (!kv.client || !kv.client->has_put_peers()))) {
        return;
    }
    const std::vector<uint32_t> &tokens = state.state->tokens;
    const size_t positions = tokens.empty() ? 0u : tokens.size() - 1u;
    if (positions < kv.least || positions % kv.floor != 0u || positions < dsv41_pf_serve_block || state.state->stands) {
        const std::lock_guard lock(kv.mutex);
        kv.pub_unfit += 1u;
        return;
    }
    std::unique_lock lock(kv.mutex);
    if (kv.active_slots.contains(slot)) {
        kv.slot_cv.wait(lock, [&] { return !kv.active_slots.contains(slot); });
    }
    kv.active_slots.insert(slot);
    kv.borrowed_count.store(kv.active_slots.size(), std::memory_order_release);
    kv.pub_queued += 1u;
    kv.queue.push_back(Dsv41PfKvJob{slot, &state, key, positions});
    kv.wake.notify_one();
}

std::vector<Dsv41KvPeerCandidate> dsv41_pf_kv_find(uint64_t key, const int32_t *ids, size_t count,
                                                   const std::vector<uint64_t> &blocks, size_t min_positions,
                                                   size_t end) {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on || !kv.client || !kv.client->has_read_peers() || blocks.empty()) {
        return {};
    }
    const auto hash_of = [&](uint64_t pos) -> uint64_t {
        if (pos == 0u || pos >= count || pos > end) {
            return 0u;
        }
        return dsv41_pf_ssd_ids_hash(ids, size_t(pos));
    };
    return kv.client->find_candidates(key, kv.format, blocks, hash_of, min_positions, end);
}

std::optional<Dsv41PfSsdPayload> dsv41_pf_kv_take(const std::vector<Dsv41KvPeerCandidate> &candidates, uint64_t key,
                                                  size_t &positions_out) {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on || !kv.client || candidates.empty()) {
        return std::nullopt;
    }
    std::optional<Dsv41KvBlob> got = kv.client->get_candidates(candidates, key, kv.format);
    if (!got) {
        return std::nullopt;
    }
    Dsv41PfSsdPayload payload;
    payload.key = key;
    if (!Dsv41PfSsdReader{got->bytes.data(), got->bytes.size()}.payload(payload) ||
        payload.state.tokens.size() != got->meta.positions + 1u) {
        const std::lock_guard lock(kv.mutex);
        kv.restored_unusable += 1u;
        return std::nullopt;
    }
    positions_out = size_t(got->meta.positions);
    const std::lock_guard lock(kv.mutex);
    kv.restored_hits += 1u;
    return payload;
}

void dsv41_pf_kv_unusable() {
    Dsv41PfKv &kv = dsv41_pf_kv();
    const std::lock_guard lock(kv.mutex);
    kv.restored_unusable += 1u;
    std::printf("dsv41 prefill serve: a KV share peer gave a state back that the prompt's turn does not continue\n");
}

bool dsv41_pf_kv_idle() {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on) {
        return true;
    }
    {
        const std::lock_guard lock(kv.mutex);
        if (!kv.queue.empty() || kv.pub_busy) {
            return false;
        }
    }
    return !kv.client || kv.client->wait_put_idle(0u);
}

std::string dsv41_pf_kv_told(double over) {
    Dsv41PfKv &kv = dsv41_pf_kv();
    if (!kv.on) {
        return {};
    }
    (void)over;
    uint64_t queued = 0, dropped = 0, unfit = 0, hits = 0, unusable = 0;
    {
        const std::lock_guard lock(kv.mutex);
        queued = kv.pub_queued;
        dropped = kv.pub_dropped;
        unfit = kv.pub_unfit;
        hits = kv.restored_hits;
        unusable = kv.restored_unusable;
        kv.pub_queued = kv.pub_dropped = kv.pub_unfit = kv.restored_hits = kv.restored_unusable = 0u;
    }
    const Dsv41KvPingInfo info = kv.store ? kv.store->info() : Dsv41KvPingInfo{};
    const Dsv41KvShareCounts sc = kv.server ? kv.server->server_counts(true) : Dsv41KvShareCounts{};
    const Dsv41KvShareCounts cc = kv.client ? kv.client->client_counts(true) : Dsv41KvShareCounts{};
    std::vector<double> ms = cc.fetch_ms;
    std::ranges::sort(ms);
    const auto pct = [&](size_t p) { return ms.empty() ? 0.0 : ms[std::min(ms.size() - 1u, ms.size() * p / 100u)]; };
    char line[640];
    std::snprintf(
        line, sizeof(line),
        "; kv_share: local %llu records (%llu/%llu B), served %llu finds/%llu gets (%llu B), auth_fail %llu, "
        "fmt_mismatch %llu; pub %llu queued/%llu drop/%llu unfit, async_put %llu sent/%llu fail; "
        "peer %llu queries/%llu hits (p50 %.1f ms, p99 %.1f ms, %llu B), %llu restored, %llu unusable",
        (unsigned long long)info.records, (unsigned long long)info.held_bytes, (unsigned long long)info.max_bytes,
        (unsigned long long)sc.find_reqs, (unsigned long long)sc.get_hits, (unsigned long long)sc.get_bytes,
        (unsigned long long)sc.auth_failed, (unsigned long long)sc.format_mismatch, (unsigned long long)queued,
        (unsigned long long)dropped, (unsigned long long)unfit, (unsigned long long)cc.put_sent,
        (unsigned long long)cc.put_failed, (unsigned long long)cc.client_queries, (unsigned long long)cc.client_hits,
        pct(50u), pct(99u), (unsigned long long)cc.client_fetched_bytes, (unsigned long long)hits,
        (unsigned long long)unusable);
    return line;
}

// The line a minute of the store's counts since the last (`every` seconds or more since; 0, now): the sessions held
// of `sessions`, those in the make, their bytes against `bound`, the sessions given way and their idle seconds (the
// 10th percentile and the median), the prompts by kind and the share of their positions they were begun from, the
// positions the evicted ones lost and how long ago their ghosts went, the ghosts held, the lookups' time, the main
// thread's share of the interval on a CPU and the host's MemAvailable. The counts begin again.
void dsv41_pf_serve_tell(const std::vector<Dsv41PfServeSession> &sessions, uint64_t bound, double every,
                         const std::vector<Dsv41PfSession> &states = {}) {
    Dsv41PfServeStore &store = dsv41_pf_serve_store();
    const double now = dsv41_pf_serve_now();
    if (now - store.since < every) {
        return;
    }
    // The shared openings' ends the sessions hold (Dsv41PfFork opening), in the in-place maker's pool.
    size_t pinned = 0;
    for (const Dsv41PfSession &state : states) {
        pinned += size_t(std::ranges::count(state.forks, true, &Dsv41PfFork::opening));
    }
    size_t held = 0, making = 0;
    uint64_t bytes = 0;
    for (const Dsv41PfServeSession &session : sessions) {
        held += !session.held.empty();
        making += session.busy;
        bytes += session.bytes;
    }
    const auto at = [](std::vector<double> &seconds, size_t part) {
        std::ranges::sort(seconds);
        return seconds.empty() ? 0.0 : seconds[seconds.size() * part / 100u];
    };
    const uint64_t prompts =
        store.kinds[0] + store.kinds[1] + store.kinds[2] + store.kinds[3] + store.kinds[4] + store.kinds[5];
    const double cpu = dsv41_pf_serve_cpu(), over = std::max(now - store.since, 1e-9);
    std::printf("dsv41 prefill serve: store over %.0f s: sessions %zu held of %zu, %zu in the make; %llu B of "
                "--session-bytes %llu (%.1f%%); gave way %llu for --sessions, %llu for bytes, idle p10 %.0f s, median "
                "%.0f s; prompts %llu: own %llu, kept %llu, prefix %llu, evicted %llu, new %llu, ssd %llu; %.1f%% of "
                "their positions held; the evicted lost %llu positions, gone a median %.0f s; %zu ghosts, %llu parted "
                "from past their whole blocks, %llu evicted the SSD tier gave nothing back to; lookups %.1f ms; main "
                "thread %.0f%% busy; host MemAvailable %llu MiB; pairs lists read again %llu (%llu since its start, "
                "the longest wait %u cycles); shared openings' ends kept %llu, prompts begun at one %llu, %llu positions past "
                "the step's end (%llu, %llu, %llu since its start); of them below the opening's last home %llu, %llu "
                "positions (%llu, %llu); steps' ends marked an opening's %llu (%llu); openings' ends held %zu, %llu B; "
                "thinning passed over one %llu (%llu)%s%s\n",
                over, held, sessions.size(), making, (unsigned long long)bytes, (unsigned long long)bound,
                bound != 0u ? 100.0 * double(bytes) / double(bound) : 0.0, (unsigned long long)store.gave[0],
                (unsigned long long)store.gave[1], at(store.idle, 10u), at(store.idle, 50u),
                (unsigned long long)prompts, (unsigned long long)store.kinds[0], (unsigned long long)store.kinds[1],
                (unsigned long long)store.kinds[2], (unsigned long long)store.kinds[3],
                (unsigned long long)store.kinds[4], (unsigned long long)store.kinds[5],
                store.positions != 0u ? 100.0 * double(store.behind) / double(store.positions) : 0.0,
                (unsigned long long)store.lost, at(store.ago, 50u), store.ghosts.size(),
                (unsigned long long)store.parted, (unsigned long long)store.unreturned, 1e3 * store.lookups,
                100.0 * (cpu - store.cpu) / over, (unsigned long long)dsv41_pf_serve_available(),
                (unsigned long long)npf_late_lists().since, (unsigned long long)npf_late_lists().total,
                npf_late_lists().longest, (unsigned long long)npf_openings().kept_since,
                (unsigned long long)npf_openings().begun_since, (unsigned long long)npf_openings().saved_since,
                (unsigned long long)npf_openings().kept, (unsigned long long)npf_openings().begun,
                (unsigned long long)npf_openings().saved, (unsigned long long)npf_openings().below_since,
                (unsigned long long)npf_openings().below_saved_since, (unsigned long long)npf_openings().below,
                (unsigned long long)npf_openings().below_saved, (unsigned long long)npf_openings().marked_since,
                (unsigned long long)npf_openings().marked, pinned,
                (unsigned long long)(pinned * npf_inplace_end_bytes(npf_inplace_made_rings)),
                (unsigned long long)dsv41_pf_forks_pinned().passed_since,
                (unsigned long long)dsv41_pf_forks_pinned().passed, dsv41_pf_ssd_told(over).c_str(),
                dsv41_pf_kv_told(over).c_str());
    std::fflush(stdout);
    npf_late_lists().since = 0u;
    npf_openings().kept_since = npf_openings().begun_since = npf_openings().saved_since = 0u;
    npf_openings().marked_since = npf_openings().below_since = npf_openings().below_saved_since = 0u;
    dsv41_pf_forks_pinned().passed_since = 0u;
    store.since = now;
    store.cpu = cpu;
    store.lookups = 0.0;
    std::fill(std::begin(store.gave), std::end(store.gave), 0u);
    std::fill(std::begin(store.kinds), std::end(store.kinds), 0u);
    store.positions = store.behind = store.lost = store.parted = store.unreturned = 0u;
    store.idle.clear();
    store.ago.clear();
}
// The sessions whose lent states their requests hold no longer are their own again.
void dsv41_pf_serve_returned(const NpfServe &serve, std::vector<Dsv41PfServeSession> &sessions) {
    for (Dsv41PfServeSession &session : sessions) {
        if (session.lent && !serve.lends(session.lent)) {
            session.busy = false;
            session.lent = nullptr;
        }
    }
}
// Whether a taken request may be a turn from `session`'s state: its tenant's, where the maker continues a session.
bool dsv41_pf_serve_owns(const NpfServeTaken &taken, const Dsv41PfServeSession &session,
                         const Dsv41PfServeShape &shape) {
    return shape.continues && session.key == taken.key;
}
// The session of `sessions` a taken request is of, among those no request in the make holds: its tenant's whose
// prompt it is (dsv41_pf_serve_behind), the longest, a state off a quad's too, which the forker begins again in its
// place; else the one used longest ago, whose state gives way to the prompt's from position 0. The sessions' count
// if every one is held.
size_t dsv41_pf_serve_session_read(const NpfServeTaken &taken, const std::vector<Dsv41PfServeSession> &sessions,
                                   const Dsv41PfServeShape &shape) {
    size_t continued = sessions.size(), from = 0, oldest = sessions.size();
    for (size_t s = 0; s < sessions.size(); ++s) {
        const Dsv41PfServeSession &session = sessions[s];
        if (session.busy) {
            continue;
        }
        const size_t turn = dsv41_pf_serve_owns(taken, session, shape)
                                ? dsv41_pf_serve_behind(taken.ids, taken.count, session.held, shape)
                                : 0u;
        if (turn > from) {
            continued = s;
            from = turn;
        }
        if (oldest == sessions.size() || session.used < sessions[oldest].used) {
            oldest = s;
        }
    }
    return continued != sessions.size() ? continued : oldest;
}
// The same session (dsv41_pf_serve_session_read), the ids each holds found by the blocks' hashes `blocks` of the
// prompt's (dsv41_pf_serve_shares_blocked): those never fall short, so the session picked is the one read where its
// own ids, read whole, hold the prompt's; where they do not (two hashes met by chance) every session is read.
size_t dsv41_pf_serve_session(const NpfServeTaken &taken, const std::vector<uint64_t> &blocks,
                              const std::vector<Dsv41PfServeSession> &sessions, const Dsv41PfServeShape &shape) {
    const double began = dsv41_pf_serve_now();
    const size_t end = dsv41_pf_serve_end(taken.ids, taken.count, shape);
    size_t continued = sessions.size(), from = 0, oldest = sessions.size(), hint = 0;
    for (size_t s = 0; s < sessions.size(); ++s) {
        const Dsv41PfServeSession &session = sessions[s];
        if (session.busy) {
            continue;
        }
        const size_t at = session.held.empty() ? 0u : session.held.size() - 1u;
        const bool holds = dsv41_pf_serve_owns(taken, session, shape) && at >= shape.least && end >= at &&
                           dsv41_pf_serve_shares_blocked(taken.ids, taken.count, blocks, session, hint) >= at;
        if (holds && at > from) {
            continued = s;
            from = at;
        }
        if (oldest == sessions.size() || session.used < sessions[oldest].used) {
            oldest = s;
        }
    }
    const bool read = continued == sessions.size() ||
                      dsv41_pf_serve_behind(taken.ids, taken.count, sessions[continued].held, shape) == from;
    if (!read) {
        std::printf("dsv41 prefill serve: two blocks' hashes met by chance: a prompt's session is found by reading "
                    "every session's ids\n");
    }
    const size_t at = read ? (continued != sessions.size() ? continued : oldest)
                           : dsv41_pf_serve_session_read(taken, sessions, shape);
    if (dsv41_pf_serve_checks() && at != dsv41_pf_serve_session_read(taken, sessions, shape)) {
        std::printf("dsv41 prefill serve: TT_LAB_DSV41_SHARED_CHECK: a prompt of %u ids is of session %zu by the "
                    "blocks' hashes and of session %zu read whole\n",
                    taken.count, at, dsv41_pf_serve_session_read(taken, sessions, shape));
        std::fflush(stdout);
        throw std::logic_error("prefill serve: a prompt's session by the blocks' hashes is not the one read whole");
    }
    dsv41_pf_serve_store().lookups += dsv41_pf_serve_now() - began;
    return at;
}

// The server's bounds on its sessions: the turns' ends one keeps (--forks), the rows of other requests the make runs
// before a request's own (--backlog; 0, no bound), the rows of a request past what a session holds of it
// (--cold-rows; 0, no bound), the bytes the sessions take on the host in all (--session-bytes) and the last
// position a turn begins at (the pipeline's dsv41_pf_serve_last_from, in place dsv41_pf_serve_in_place_last_from).
// Then the requests a make takes at the most (--pack-most; 1, a make is one request's): past 1 the next make is one
// of several where the request it takes packs with others (dsv41_pf_serve_packed).
// npf-inplace-serve's --hold-ms without it: a front's admit_ms (dsv41_front.cpp), so a request held is let into the
// make, or answered, about when its front stops waiting for its taking.
constexpr uint32_t dsv41_pf_serve_hold_ms = 10000;
struct Dsv41PfServeBounds {
    uint32_t forks;
    size_t backlog, cold_rows;
    uint64_t bytes;
    size_t last_from;
    uint32_t pack_most = 1u;
    // The longest a taken request is held out of the make behind a request of its tenant's (dsv41_pf_serve_waits)
    // before it enters on its own (npf-inplace-serve's --hold-ms); 0: until that request's turns pass the ids they
    // share, however long.
    uint32_t hold_ms = 0u;
};
// The last position a turn may begin at: its launch is laid as a whole step of `step` rows (the pipeline's,
// dsv41_pf_prompt_tokens()), each within the RoPE tables' positions (dsv41_pf_require_walk).
size_t dsv41_pf_serve_last_from(size_t step) {
    return TT_DSV41_ROPE_POSITIONS - step;
}
// The last position a turn in place may begin at: its chunk is from its state's end's last multiple of the shape's
// grain, at or before that end, and the last a chunk begins at is npf_inplace_make_last_start. That is the model's
// context or more, so no turn of a prompt within the context begins past it.
constexpr size_t dsv41_pf_serve_in_place_last_from = npf_inplace_make_last_start;
static_assert(dsv41_pf_serve_in_place_last_from >= dsv41_model_context);
// Whether a prompt made to `end` in turns from `from` on, `step` rows each, holds a turn that begins past `last`.
bool dsv41_pf_serve_begins_past(size_t from, size_t end, size_t step, size_t last) {
    return end > from && from + (end - from - 1u) / step * step > last;
}
// The bytes a session takes on the host whose state is of `positions` positions, with `forks` kept ends: its
// state's and kept ends' lists (dsv41_pf_session_bytes_at) and the server's own copy of its ids.
uint64_t dsv41_pf_serve_whole(size_t positions, uint32_t forks) {
    return dsv41_pf_session_bytes_at(uint32_t(positions), forks) + (uint64_t(positions) + 1u) * sizeof(uint32_t);
}
// The kept ends a session is counted for under `shape` of the `forks` it keeps: those its own lists hold.
constexpr uint32_t dsv41_pf_serve_listed(const Dsv41PfServeShape &shape, uint32_t forks) {
    return shape.lists_ends ? forks : 0u;
}
// A session is counted for what it holds on the host, `state`'s lists' rooms (dsv41_pf_session_bytes) and its ids',
// and for `whole` where that is more: the bytes its request in the make ends at (dsv41_pf_serve_whole).
void dsv41_pf_serve_counted(Dsv41PfServeSession &session, const Dsv41PfSession &state, uint64_t whole) {
    session.bytes = std::max(dsv41_pf_session_bytes(state) + dsv41_pf_list_bytes(session.held), whole);
}
// The bytes `sessions` are counted for: with `busy`, those of the sessions a request in the make holds alone.
uint64_t dsv41_pf_serve_bytes(const std::vector<Dsv41PfServeSession> &sessions, bool busy) {
    uint64_t bytes = 0;
    for (const Dsv41PfServeSession &session : sessions) {
        bytes += session.busy || !busy ? session.bytes : 0u;
    }
    return bytes;
}
// The session used longest ago of those that hold bytes and that no request in the make holds; the sessions' count
// with none.
size_t dsv41_pf_serve_gives(const std::vector<Dsv41PfServeSession> &sessions) {
    size_t gives = sessions.size();
    for (size_t s = 0; s < sessions.size(); ++s) {
        const bool free = !sessions[s].busy && sessions[s].bytes != 0u;
        if (free && (gives == sessions.size() || sessions[s].used < sessions[gives].used)) {
            gives = s;
        }
    }
    return gives;
}
// Sessions give way, each its state and kept ends in `states` and all the server knows of it, the one used longest
// ago first (dsv41_pf_serve_gives), until the sessions are counted for `bound` bytes or fewer or none is left that
// may: one a request in the make holds never does. Each is told and leaves a ghost (dsv41_pf_serve_gone), and its
// state goes to the SSD tier where it is open (dsv41_pf_ssd_spill).
void dsv41_pf_serve_fit(std::vector<Dsv41PfServeSession> &sessions, std::vector<Dsv41PfSession> &states,
                        uint64_t bound) {
    uint64_t bytes = dsv41_pf_serve_bytes(sessions, false);
    for (size_t gives; bytes > bound && (gives = dsv41_pf_serve_gives(sessions)) != sessions.size();) {
        std::printf("dsv41 prefill serve: session %zu gives way for bytes: its state of %zu ids and its kept ends "
                    "held %llu B of the sessions' %llu, past --session-bytes %llu",
                    gives, sessions[gives].held.size(), (unsigned long long)sessions[gives].bytes,
                    (unsigned long long)bytes, (unsigned long long)bound);
        dsv41_pf_serve_gone(sessions[gives], states[gives], true);
        bytes -= sessions[gives].bytes;
        dsv41_pf_kv_wait_slot(gives);
        npf_release_donor(states, gives);
        dsv41_pf_ssd_spill(sessions[gives].key, states[gives]);
        sessions[gives] = {};
        dsv41_pf_session_empty(states[gives]);
    }
}

// A request's host times by part, its turns' summed.
struct Dsv41PfServeTimes {
    double lay = 0.0, rows = 0.0, read = 0.0;
};

// The box's marker under a server: `stands`, the makes are a standing launch's and the marker, held from the first
// (`marked`), stays behind each.
struct Dsv41PfServeMark {
    bool stands, marked = false;
};

// One turn of a taken request's prompt made by `maker` into `make` as the maker's session `session`, with a line of
// its times by part; `held` is the made state's ids behind it. Its times are added to `times`. The state made is
// the maker's session's own (Dsv41PfMake made). `end` includes all turns of this prompt.
void dsv41_pf_serve_made(const NpfServeTaken &taken, const Dsv41PfServeTurn &turn, size_t end,
                         const Dsv41PfMakeLock &lock, const Dsv41PfMaker &maker, const Dsv41PfServeShape &shape,
                         Dsv41PfMake &make, uint32_t session, std::vector<uint32_t> &held,
                         const std::vector<const uint16_t *> &image_rows, Dsv41PfServeTimes &times,
                         Dsv41PfServeMark &mark) {
    using Clock = std::chrono::steady_clock;
    const std::vector<uint32_t> ids(taken.ids, taken.ids + turn.positions + 1u);
    Clock::time_point stamps[size_t(Dsv41PfMakeStage::read) + 1u] = {};
    const Clock::time_point began = Clock::now();
    make = Dsv41PfMake{};
    make.more = turn.positions != end;
    make.request_positions = end;
    make.image_rows = image_rows.empty() ? nullptr : &image_rows;
    make.at = [&](Dsv41PfMakeStage stage) {
        stamps[size_t(stage)] = Clock::now();
        if (stage == Dsv41PfMakeStage::laid && !mark.marked) {
            lock.hold();
            mark.marked = true;
        }
        if (stage == Dsv41PfMakeStage::ended && !mark.stands) {
            lock.release();
            mark.marked = false;
        }
    };
    held.clear();
    maker(ids, session, uint32_t(turn.from), make);
    held = make.made->tokens;
    const Dsv41PfHostTimes &host = make.host;
    const double lay = seconds_since(began, stamps[size_t(Dsv41PfMakeStage::laid)]),
                 rows = seconds_since(stamps[size_t(Dsv41PfMakeStage::laid)], stamps[size_t(Dsv41PfMakeStage::ended)]),
                 read = seconds_since(stamps[size_t(Dsv41PfMakeStage::ended)], stamps[size_t(Dsv41PfMakeStage::read)]);
    if (shape.launch_parts) {
        std::printf("dsv41 prefill serve: session %u: a state of %zu ids and %zu window rings made from %zu positions, "
                    "ms: lay %.1f (of it the launch's "
                    "loads: hubs %.1f, the "
                    "chains' chips %.1f, the home chips %.1f), launch %.1f (start %.1f, the timed lead %.1f, the home "
                    "chips seen done %.1f after the go, the chains' results %.1f, the links stopped %.1f, the stamps "
                    "and records read %.1f), read %.1f\n",
                    session, ids.size(), make.made->windows.size(), turn.from, 1e3 * lay, 1e3 * host.hubs,
                    1e3 * host.chains, 1e3 * host.homes, 1e3 * rows, 1e3 * host.start, 1e3 * host.lead,
                    1e3 * host.seen, 1e3 * host.results, 1e3 * host.stopped, 1e3 * host.reads, 1e3 * read);
    } else {
        std::printf("dsv41 prefill serve: session %u: a state of %zu ids and %zu window rings made from %zu positions, "
                    "ms: lay %.1f, launch %.1f, read %.1f\n",
                    session, ids.size(), make.made->windows.size(), turn.from, 1e3 * lay, 1e3 * rows, 1e3 * read);
    }
    for (const auto &[part, seconds] : make.laps) {
        std::printf("%s %s %.1f", part == make.laps.front().first ? "dsv41 prefill serve: its lay by part, ms:" : ",",
                    part, 1e3 * seconds);
    }
    std::printf("\n");
    std::fflush(stdout);
    times.lay += lay;
    times.rows += rows;
    times.read += read;
}

// Waits at its end until no request holds a lent state.
struct Dsv41PfServeLent {
    NpfServe &serve;
    ~Dsv41PfServeLent() {
        serve.await_lent();
    }
};

// A request in the make: its session, the positions its state began from and ends at, the turn it takes next and its
// times so far. `image_rows`: its prompt's image rows by position (dsv41_image_word_rows); none, a prompt of text.
// `whole`: the bytes its session is counted for until its last turn is made (dsv41_pf_serve_whole).
bool dsv41_pf_exact_loans() {
    static const bool exact_loans = [] {
        const char *s = std::getenv("TT_LAB_NPF_EXACT_LOANS");
        return s && std::string_view(s) == "1";
    }();
    return exact_loans;
}

bool dsv41_pf_chunk_yield() {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_CHUNK_YIELD");
        return s && std::string_view(s) == "1";
    }();
    return enabled;
}

struct Dsv41PfServeAsk {
    NpfServeTaken taken;
    size_t session, from, end;
    Dsv41PfServeTurn turn;
    Dsv41PfServeTimes times = {};
    std::vector<const uint16_t *> image_rows = {};
    uint64_t whole = 0;
    size_t resume_after = 0;
    double entered = dsv41_pf_serve_now();
};
// Whether a request in the make has a turn made.
bool dsv41_pf_serve_begun(const Dsv41PfServeAsk &ask) {
    return ask.turn.from != ask.from;
}
// Whether a request in the make runs to its end before any other's turn: one with a turn made, where none gives way.
bool dsv41_pf_serve_runs_on(const Dsv41PfServeAsk &ask, const Dsv41PfServeShape &shape) {
    return !shape.gives_way && dsv41_pf_serve_begun(ask);
}

// Whether a taken request's prompt holds an image: spans, or an image word among its ids.
bool dsv41_pf_serve_pictured(const NpfServeTaken &taken) {
    return taken.spans.count != 0u ||
           std::any_of(taken.ids, taken.ids + taken.count, [](int32_t id) { return dsv41_image_word_is(id); });
}
// The image words of a prompt of `count` ids `ids` from its state's step's token, at position `end`, on: those of
// decode's tail, whose rows go with the state as its tail rows (Dsv41UserState tail_rows).
size_t dsv41_pf_serve_tail_words(const int32_t *ids, size_t count, size_t end) {
    return size_t(std::count_if(ids + std::min(end, count), ids + count, dsv41_image_word_is));
}
// A taken request's prompt's image rows by position, of its spans; none for a prompt of text. No value: an id that
// is none of the vocabulary's and no word of the request's spans in their order, or a word past the state's
// positions `end`, in the ids decode forces, which are tokens. With `tail` a word there before the prompt's last id
// is decode's, whose row is a tail row (dsv41_pf_serve_tail_words): the rows by position hold none from `end` on.
std::optional<std::vector<const uint16_t *>> dsv41_pf_serve_images(const NpfServeTaken &taken, size_t end,
                                                                   bool tail) {
    const std::vector<uint32_t> known(taken.ids, taken.ids + end + 1u);
    std::vector<const uint16_t *> rows(taken.spans.count != 0u ? taken.count : 0u);
    if (rows.empty()) {
        return dsv41_pf_ids_known(known) ? std::optional(rows) : std::nullopt;
    }
    const size_t forced = tail ? taken.count - 1u : end;
    const bool held =
        dsv41_image_word_rows(taken.ids, taken.count, taken.spans.bytes, taken.spans.size, taken.spans.count,
                              rows.data()) &&
        std::none_of(rows.begin() + ptrdiff_t(forced), rows.end(), [](const uint16_t *row) { return row != nullptr; });
    for (size_t p = 0; held && p <= end; ++p) {
        if (rows[p] == nullptr && uint32_t(taken.ids[p]) >= dsv41_dram_vocab) {
            return std::nullopt;
        }
    }
    std::fill(rows.begin() + ptrdiff_t(end), rows.end(), nullptr);
    return held ? std::optional(rows) : std::nullopt;
}
// Whether one of a prompt's image rows by position `rows` (none: a prompt of text) lies at position `from` or past
// it.
bool dsv41_pf_serve_pictured_from(const std::vector<const uint16_t *> &rows, size_t from) {
    return std::any_of(rows.begin() + ptrdiff_t(std::min(from, rows.size())), rows.end(),
                       [](const uint16_t *row) { return row != nullptr; });
}

// The ids a taken request's prompt shares with the `count` ids `held` of a prompt or a state, from the first of both.
template<typename Id> size_t dsv41_pf_serve_shares(const NpfServeTaken &taken, const Id *held, size_t count) {
    const int32_t *ends = taken.ids + std::min(count, size_t(taken.count));
    const auto same = [](int32_t asked, Id id) { return uint32_t(asked) == uint32_t(id); };
    return size_t(std::mismatch(taken.ids, ends, held, same).first - taken.ids);
}
// The kept end a taken request's prompt is begun from where it continues no session: of its tenant's sessions, whose
// states `states` holds, the last end one keeps (Dsv41PfSession forks) within the ids the prompt shares with that
// session from its first and within the prompt's own state's positions `end`; of equals the session that shares the
// most ids. It is what a prompt made from position 0 need not make again. A session a request in the make holds is
// read as any other: a prompt is begun between two launches, when that session's state is the one its last launch
// left. `positions` 0: no session keeps such an end, and the session is the one that shares the most ids.
struct Dsv41PfServeShared {
    size_t session = 0, ids = 0, positions = 0;
};
// The most positions of a kept end that a prompt whose state ends at `end` positions is begun from, `ids` the first
// ids it shares with the end's session: within both, and under a shape with a fork's reach that many positions
// before the last multiple of the grain at or before `end`, where a turn from the prompt's own state would start.
constexpr size_t dsv41_pf_serve_fork_most(size_t ids, size_t end, const Dsv41PfServeShape &shape) {
    const size_t within = std::min(ids, end), floor = end - end % shape.grain;
    const size_t reached = floor > shape.fork_reach ? floor - shape.fork_reach : 0u;
    return shape.fork_reach != 0u ? std::min(within, reached) : within;
}
Dsv41PfServeShared dsv41_pf_serve_shared_read(const NpfServeTaken &taken, size_t end, const Dsv41PfServeShape &shape,
                                              const std::vector<Dsv41PfServeSession> &sessions,
                                              const std::vector<Dsv41PfSession> &states) {
    Dsv41PfServeShared most{};
    for (size_t s = 0; s < sessions.size(); ++s) {
        const Dsv41PfServeSession &session = sessions[s];
        if (session.key != taken.key) {
            continue;
        }
        const size_t ids = dsv41_pf_serve_shares(taken, session.held.data(), session.held.size());
        const Dsv41PfFork *fork =
            states[s].state ? dsv41_pf_fork_at(states[s].forks, uint32_t(dsv41_pf_serve_fork_most(ids, end, shape)))
                            : nullptr;
        const uint32_t tail_floor = npf_inplace_tail_floor(states[s]);
        const size_t positions = tail_floor && tail_floor <= ids && tail_floor < end && tail_floor > (fork ? fork->positions : 0u)
                                     ? tail_floor : (fork ? fork->positions : 0u);
        if (positions > most.positions || (positions == most.positions && ids > most.ids)) {
            most = {s, ids, positions};
        }
    }
    return most;
}
// The same kept end (dsv41_pf_serve_shared_read), the ids the prompt shares with each session found by the blocks'
// hashes `blocks` of the prompt's (dsv41_pf_serve_shares_blocked). Those never fall short and a kept end's positions
// grow with the ids, so the session picked is the one read where its ids, read whole, hold the ids found; where they
// do not (two hashes met by chance) every session is read.
Dsv41PfServeShared dsv41_pf_serve_shared(const NpfServeTaken &taken, const std::vector<uint64_t> &blocks, size_t end,
                                         const Dsv41PfServeShape &shape,
                                         const std::vector<Dsv41PfServeSession> &sessions,
                                         const std::vector<Dsv41PfSession> &states) {
    const double began = dsv41_pf_serve_now();
    Dsv41PfServeShared most{};
    size_t hint = 0;
    for (size_t s = 0; s < sessions.size(); ++s) {
        const Dsv41PfServeSession &session = sessions[s];
        if (session.key != taken.key) {
            continue;
        }
        const size_t ids = dsv41_pf_serve_shares_blocked(taken.ids, taken.count, blocks, session, hint);
        const Dsv41PfFork *fork =
            states[s].state ? dsv41_pf_fork_at(states[s].forks, uint32_t(dsv41_pf_serve_fork_most(ids, end, shape)))
                            : nullptr;
        const uint32_t tail_floor = npf_inplace_tail_floor(states[s]);
        const size_t positions = tail_floor && tail_floor <= ids && tail_floor < end && tail_floor > (fork ? fork->positions : 0u)
                                     ? tail_floor : (fork ? fork->positions : 0u);
        if (positions > most.positions || (positions == most.positions && ids > most.ids)) {
            most = {s, ids, positions};
        }
    }
    const bool read =
        most.ids == 0u || dsv41_pf_serve_shares(taken, sessions[most.session].held.data(), most.ids) == most.ids;
    if (!read) {
        std::printf("dsv41 prefill serve: two blocks' hashes met by chance: a prompt's kept end is found by reading "
                    "every session's ids\n");
    }
    const Dsv41PfServeShared shared = read ? most : dsv41_pf_serve_shared_read(taken, end, shape, sessions, states);
    if (dsv41_pf_serve_checks()) {
        const Dsv41PfServeShared whole = dsv41_pf_serve_shared_read(taken, end, shape, sessions, states);
        if (whole.session != shared.session || whole.ids != shared.ids || whole.positions != shared.positions) {
            std::printf("dsv41 prefill serve: TT_LAB_DSV41_SHARED_CHECK: a prompt of %u ids shares %zu ids with "
                        "session %zu, begun from %zu, by the blocks' hashes, and %zu ids with session %zu, begun from "
                        "%zu, read whole\n",
                        taken.count, shared.ids, shared.session, shared.positions, whole.ids, whole.session,
                        whole.positions);
            std::fflush(stdout);
            throw std::logic_error(
                "prefill serve: a prompt's kept end by the blocks' hashes is not the one read whole");
        }
    }
    dsv41_pf_serve_store().lookups += dsv41_pf_serve_now() - began;
    return shared;
}
// The same, the prompt's blocks' hashes made here.
Dsv41PfServeShared dsv41_pf_serve_shared(const NpfServeTaken &taken, size_t end, const Dsv41PfServeShape &shape,
                                         const std::vector<Dsv41PfServeSession> &sessions,
                                         const std::vector<Dsv41PfSession> &states) {
    std::vector<uint64_t> blocks;
    dsv41_pf_serve_blocks(taken.key, taken.ids, taken.count, blocks);
    return dsv41_pf_serve_shared(taken, blocks, end, shape, sessions, states);
}

// The rows a prompt ending at `end` positions has made of it: those past the session of its tenant's it continues
// (`continued`, its turn's from; 0, it continues none), else past the kept end it is begun from.
size_t dsv41_pf_serve_rows(size_t end, size_t continued, const Dsv41PfServeShared &shared) {
    return end - (continued != 0u ? continued : shared.positions);
}
// The rows of other requests the make runs before a request of `rows` rows is whole: those left of every request in
// the make with no more left than it (the make takes the fewest left first), and of one that runs to its end
// (dsv41_pf_serve_runs_on).
size_t dsv41_pf_serve_ahead_rows(const std::vector<Dsv41PfServeAsk> &asks, size_t rows,
                                 const Dsv41PfServeShape &shape) {
    size_t ahead = 0;
    for (const Dsv41PfServeAsk &ask : asks) {
        const size_t left = ask.end - ask.turn.from;
        ahead += left <= rows || dsv41_pf_serve_runs_on(ask, shape) ? left : 0u;
    }
    return ahead;
}

// The ids about where a prompt parts from a session's state, as a line's words: the 6 before `at` and the 6 from it,
// a special id (the vocabulary's marks, from dsv41_pf_serve_marks on, and its first three) by its number, an image
// word as an i and any other as a dot. No word of a text is in it.
constexpr uint32_t dsv41_pf_serve_marks = 128000u;
template<typename Ids> std::string dsv41_pf_serve_parting(const Ids &ids, size_t count, size_t at) {
    std::string words;
    for (size_t i = at < 6u ? 0u : at - 6u; i < std::min(count, at + 6u); ++i) {
        const uint32_t id = uint32_t(ids[i]);
        words += i == at ? " |" : "";
        const bool mark = id >= dsv41_pf_serve_marks || id < 3u;
        words += dsv41_image_word_is(int32_t(id)) ? " i" : mark ? " " + std::to_string(id) : " .";
    }
    return words;
}

// A taken request that enters the make, for the store's diagnostics: its kind (dsv41_pf_serve_kind) told and
// counted, its state to `end` begun from its session's `continued` positions or the kept end `shared`; where it
// continues no session, the ghost its blocks `blocks` hold (dsv41_pf_serve_ghost) is its kind's and goes where the
// prompt holds every one of the ghost's positions' ids, as a turn from that state would; one that parts from them
// past the ghost's whole blocks (a conversation whose end is written again) leaves the ghost be and is counted as
// parted, its kind by the rest. The session `at` of `sessions` it takes gives way where it holds a state (for
// --sessions: the one used longest ago). A prompt the SSD tier gave a state of `restored` positions back to (0, none)
// is of kind ssd, its ghost gone too; an evicted one under an open tier is told and counted as one it gave nothing
// back to.
// Then that session's request is counted and timed, the first of a conversation where it continues none.
void dsv41_pf_serve_entered(const NpfServeTaken &taken, const std::vector<uint64_t> &blocks, size_t end,
                            size_t continued, const Dsv41PfServeShared &shared, size_t at,
                            std::vector<Dsv41PfServeSession> &sessions, const Dsv41PfSession &state,
                            size_t restored = 0u, bool from_kv = false) {
    Dsv41PfServeStore &store = dsv41_pf_serve_store();
    const double now = dsv41_pf_serve_now();
    const std::optional<std::pair<uint64_t, Dsv41PfServeGhost>> ghost =
        continued == 0u ? dsv41_pf_serve_ghost(blocks) : std::nullopt;
    const bool holds = ghost && ghost->second.positions <= end && ghost->second.positions < taken.count &&
                       dsv41_pf_ssd_ids_hash(taken.ids, ghost->second.positions) == ghost->second.ids_hash;
    const size_t haunted = holds ? ghost->second.positions : 0u,
                 behind = restored != 0u ? restored : (continued != 0u ? continued : shared.positions);
    store.positions += end;
    store.behind += behind;
    if (restored != 0u && from_kv) {
        std::printf("dsv41 prefill serve: cache: a prompt of %u ids to %zu positions, begun from %zu: kv_peer",
                    taken.count, end, behind);
        if (ghost) {
            store.ghosts.erase(ghost->first);
        }
        std::printf("\n");
    } else {
        const Dsv41PfServeKind kind = restored != 0u
                                          ? Dsv41PfServeKind::ssd
                                          : dsv41_pf_serve_kind(continued, shared.positions, shared.ids, haunted);
        store.kinds[size_t(kind)] += 1u;
        std::printf("dsv41 prefill serve: cache: a prompt of %u ids to %zu positions, begun from %zu: %s", taken.count,
                    end, behind, dsv41_pf_serve_kind_names[size_t(kind)]);
        if (kind == Dsv41PfServeKind::evicted) {
            store.lost += haunted - behind;
            store.ago.push_back(now - ghost->second.gone);
            std::printf("; its session gave way for %s %.1f s ago at %zu positions",
                        ghost->second.bytes ? "bytes" : "--sessions", now - ghost->second.gone,
                        ghost->second.positions);
            if (dsv41_pf_ssd().on) {
                store.unreturned += 1u;
                std::printf("; the SSD tier gave none of it back");
            }
            store.ghosts.erase(ghost->first);
        } else if (kind == Dsv41PfServeKind::prefix) {
            std::printf("; it shares %zu ids", shared.ids);
        }
        if (ghost && !holds && kind != Dsv41PfServeKind::ssd) {
            store.parted += 1u;
            std::printf("; it parts from a ghost of %zu positions, given way %.1f s ago, past its whole blocks",
                        ghost->second.positions, now - ghost->second.gone);
        }
        if (kind == Dsv41PfServeKind::ssd) {
            if (ghost) {
                std::printf("; its session gave way for %s %.1f s ago", ghost->second.bytes ? "bytes" : "--sessions",
                            now - ghost->second.gone);
                store.ghosts.erase(ghost->first);
            }
        }
        std::printf("\n");
    }
    Dsv41PfServeSession &session = sessions[at];
    if (continued == 0u && !session.held.empty()) {
        std::printf("dsv41 prefill serve: session %zu gives way for --sessions %zu: its state of %zu ids and its kept "
                    "ends held %llu B",
                    at, sessions.size(), session.held.size(), (unsigned long long)session.bytes);
        dsv41_pf_serve_gone(session, state, false);
    }
    if (continued == 0u) {
        session.first = now;
        session.requests = 0u;
    }
    session.requests += 1u;
    session.last = now;
}
// A taken request enters the make: refused when its ids are none a launch makes a state of, else it holds a session
// of `sessions` (dsv41_pf_serve_session) at the server's request `count` and is added to `asks` with its first turn.
// A prompt that continues no session is begun by `forker` from the last kept end of its tenant's sessions that the
// ids it shares with the end's session and its own state reach (dsv41_pf_serve_shared); with
// none it is made from position 0, told with the ids it shares. With `backlog` not 0, a request the make would run
// more than that many rows of other requests before (dsv41_pf_serve_ahead_rows) is refused as full with nothing of
// a session changed: its client is told at once, not after the wait. Its own rows are no part of the bound: a long
// prompt alone in the make is made. With `cold_rows` not 0, a request with more rows than that to make past what a
// session holds of it (dsv41_pf_serve_rows) is refused as cold the same way, whatever else the make holds: a make
// runs to its end whoever left, so the bound is the longest make no client waits for. A request that brings a bound
// of its own (NpfServeTaken cold_rows: its front asks where its conversation is held) is refused as cold past that
// one too, where its rows are more than a cold launch makes at once. A prompt whose state ends off
// a quad (a part step's, dsv41_pf_serve_end) is answered images where the sessions keep no end (`forks` 0): its
// session's next prompt would begin from none.
// The sessions' bytes (`bounds.bytes`): a prompt whose session alone would take more (dsv41_pf_serve_whole) is
// answered capacity, as no other server of the same bound would make it, and so is a prompt with a turn that would
// begin past the last position a launch is laid from (dsv41_pf_serve_begins_past: a launch that is refused at its
// plan ends the server); one that would not fit beside the
// sessions the requests in the make hold is refused as full, with nothing of a session changed; any other is
// counted for its whole state from here on, and sessions that no request is of give their states in `states` up
// to it (dsv41_pf_serve_fit). A session begun again from position 0 gives its last state up here, not at its
// launch. Under a shape that hands decode tail rows a prompt with more image words past its state than decode's tail
// takes (dsv41_pf_serve_tail_words, dsv41_dram_tail_rows) is answered images, with a line that says why.
// Under a shape that makes no images a prompt that holds one (dsv41_pf_serve_pictured) is answered images,
// and so under one whose turns make none (`turn_images`) is a prompt that goes on from a state, its session's or a
// kept end, with an image's row past it (dsv41_pf_serve_pictured_from); under one that continues no session the
// prompt's session gives up what it held, its tenant's own too.
void dsv41_pf_serve_begin(const NpfServeTaken &taken, const std::vector<uint64_t> &blocks, NpfServe &serve,
                          const Dsv41PfForker &forker, const Dsv41PfServeShape &shape, const Dsv41PfServeBounds &bounds,
                          std::vector<Dsv41PfServeSession> &sessions, std::vector<Dsv41PfSession> &states,
                          uint64_t count, std::vector<Dsv41PfServeAsk> &asks) {
    const uint32_t forks = bounds.forks;
    const size_t backlog = bounds.backlog, cold_rows = bounds.cold_rows;
    const size_t end = dsv41_pf_serve_end(taken.ids, taken.count, shape);
    if (end == 0u) {
        serve.refuse(taken.ticket, NpfServeOutcome::short_prompt);
        return;
    }
    if (!shape.images && dsv41_pf_serve_pictured(taken)) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused: it holds an image, and the server's makes "
                    "are of text alone\n",
                    taken.count);
        serve.refuse(taken.ticket, NpfServeOutcome::images);
        return;
    }
    const size_t tail_words = shape.tail_rows ? dsv41_pf_serve_tail_words(taken.ids, taken.count, end) : 0u;
    if (tail_words > dsv41_dram_tail_rows) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused: %zu image words lie past its state's %zu "
                    "positions, decode's tail, which takes %u image rows at most\n",
                    taken.count, tail_words, end, dsv41_dram_tail_rows);
        serve.refuse(taken.ticket, NpfServeOutcome::images);
        return;
    }
    std::optional<std::vector<const uint16_t *>> image_rows = dsv41_pf_serve_images(taken, end, shape.tail_rows);
    if (!image_rows) {
        serve.refuse(taken.ticket, taken.spans.count != 0u ? NpfServeOutcome::images : NpfServeOutcome::malformed);
        return;
    }
    if (end % shape.floor != 0u && (forks == 0u || !shape.part_ends)) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused: its last image's rows end past its last "
                    "multiple of %zu positions, a part step's state, and the sessions keep no %s\n",
                    taken.count, shape.floor, forks == 0u ? "end (--forks 0)" : "end there");
        serve.refuse(taken.ticket, NpfServeOutcome::images);
        return;
    }
    const uint64_t whole = dsv41_pf_serve_whole(end, dsv41_pf_serve_listed(shape, forks));
    if (whole > bounds.bytes) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused: its state and kept ends would take %llu B "
                    "alone, past --session-bytes %llu\n",
                    taken.count, (unsigned long long)whole, (unsigned long long)bounds.bytes);
        serve.refuse(taken.ticket, NpfServeOutcome::capacity);
        return;
    }
    // Exact text repeats need no maker turn, even when a previous receiver
    // still holds the state. Compare the step token too. Decode owns the tail.
    if (dsv41_pf_exact_loans() && taken.key && shape.continues && shape.tail_rows && !shape.gives_way &&
        (shape.step == dsv41_pf_serve_chunk_rows || (npf_short_program() && shape.step == TT_EP32_CHIPS * 128u)) &&
        end >= shape.least && !dsv41_pf_serve_pictured(taken)) {
        for (size_t s = 0; s < sessions.size(); ++s) {
            Dsv41PfServeSession &held = sessions[s];
            if (held.key != taken.key || held.held.size() != end + 1u || (held.busy && !held.lent)) continue;
            const auto &state = states[s].state;
            if (!state || (held.lent && held.lent != &*state) || state->stands || !state->tail_rows.empty() ||
                state->windows.size() != TT_DSV41_BACKBONE_LAYERS || state->tokens != held.held ||
                !std::equal(held.held.begin(), held.held.end(), taken.ids,
                            [](uint32_t id, int32_t asked) { return id == uint32_t(asked); })) continue;
            dsv41_pf_serve_entered(taken, blocks, end, end, {}, s, sessions, states[s]);
            held.used = count;
            held.busy = true;
            held.lent = &*state;
            serve.entered(taken.ticket);
            const bool overlap = serve.lend(taken.ticket, *state, {uint32_t(end), uint32_t(end), 0.0, 0.0, 0.0}, true);
            std::printf("dsv41 prefill serve: exact loan of %zu positions, shared %u\n", end, unsigned(overlap));
            return;
        }
    }
    const Dsv41PfServeShared shared = dsv41_pf_serve_shared(taken, blocks, end, shape, sessions, states);
    const size_t at = dsv41_pf_serve_session(taken, blocks, sessions, shape);
    if (at == sessions.size()) {
        throw std::logic_error("prefill serve: every session is a request's in the make");
    }
    Dsv41PfServeSession &session = sessions[at];
    const bool owned = dsv41_pf_serve_owns(taken, session, shape);
    const size_t continued = owned ? dsv41_pf_serve_turn(taken.ids, taken.count, session.held, shape).from : 0u;
    // A prompt that continues no session it holds may continue a state the SSD tier holds, past any kept end.
    std::optional<std::pair<uint64_t, size_t>> stored =
        continued == 0u && shape.continues ? dsv41_pf_ssd_find(taken.key, taken.ids, taken.count, blocks, end)
                                           : std::nullopt;
    if (stored && stored->second <= shared.positions) {
        stored.reset();
    }
    const uint64_t stored_id = stored ? stored->first : 0u;
    const size_t stored_pos = stored ? stored->second : 0u;
    const size_t local_best = std::max(stored_pos, shared.positions);
    // Probe remote KV sharing peers only on local RAM miss (continued == 0) so local RAM hits pay 0 lookup overhead.
    const std::vector<Dsv41KvPeerCandidate> peer_hits =
        continued == 0u && shape.continues ? dsv41_pf_kv_find(taken.key, taken.ids, taken.count, blocks, local_best, end)
                                           : std::vector<Dsv41KvPeerCandidate>{};
    const size_t peer_found = peer_hits.empty() ? 0u : size_t(peer_hits.front().hit.positions);
    const size_t found = peer_found != 0u ? peer_found : stored_pos;
    const size_t behind = peer_found != 0u ? peer_found : (continued != 0u ? continued : (found != 0u ? found : shared.positions));
    if (!shape.turn_images && behind != 0u && dsv41_pf_serve_pictured_from(*image_rows, behind)) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused: it goes on from a state of %zu positions "
                    "with an image's row past them, and the shape's turns make no image's rows\n",
                    taken.count, behind);
        serve.refuse(taken.ticket, NpfServeOutcome::images);
        return;
    }
    // A prompt made from position 0 begins its later turns at a cold launch's end, its session's own at its state's
    // and one begun from a kept end at that end.
    const size_t begins = shared.positions != 0u ? shared.positions : shape.cold,
                 first = peer_found != 0u ? peer_found : (continued != 0u ? continued : (found != 0u ? found : begins));
    if (dsv41_pf_serve_begins_past(first, end, shape.step, bounds.last_from)) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused: a turn of it would begin past position "
                    "%zu, the last a launch's rows lie within the RoPE tables from\n",
                    taken.count, bounds.last_from);
        serve.refuse(taken.ticket, NpfServeOutcome::capacity);
        return;
    }
    const size_t rows = dsv41_pf_serve_rows(end, peer_found != 0u ? peer_found : (continued != 0u ? continued : found), shared);
    // Report only locally held positions (RAM, local SSD, or kept fork) on cold refusals so fronts prefer a Galaxy
    // holding the prefix locally over a peer that would have to copy it over TCP via kv_share.
    const size_t local_rows = dsv41_pf_serve_rows(end, continued != 0u ? continued : stored_pos, shared);
    const uint32_t cold_held = uint32_t(end - local_rows);
    if (cold_rows != 0u && rows > cold_rows) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused as cold: %zu of its rows are past what a "
                    "session holds, over --cold-rows %zu\n",
                    taken.count, rows, cold_rows);
        serve.refuse(taken.ticket, NpfServeOutcome::cold, cold_held);
        return;
    }
    // A prompt of a cold launch's rows or fewer is made as soon from nothing: its request's bound does not hold it.
    if (taken.cold_rows != 0u && rows > taken.cold_rows && rows > shape.cold) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused as cold: %zu of its rows are past what a "
                    "session holds, over its request's bound of %u\n",
                    taken.count, rows, taken.cold_rows);
        serve.refuse(taken.ticket, NpfServeOutcome::cold, cold_held);
        return;
    }
    const size_t ahead = dsv41_pf_serve_ahead_rows(asks, rows, shape);
    if (backlog != 0u && ahead > backlog) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused as full: the make would run %zu rows of "
                    "other requests before its own\n",
                    taken.count, ahead);
        serve.refuse(taken.ticket, NpfServeOutcome::full);
        return;
    }
    const uint64_t making = dsv41_pf_serve_bytes(sessions, true),
                   own = std::max(whole, continued != 0u ? session.bytes : 0u);
    if (making + own > bounds.bytes) {
        std::printf("dsv41 prefill serve: a prompt of %u ids is refused as full: its session's %llu B beside the "
                    "%llu B of the requests in the make would pass --session-bytes %llu\n",
                    taken.count, (unsigned long long)own, (unsigned long long)making, (unsigned long long)bounds.bytes);
        serve.refuse(taken.ticket, NpfServeOutcome::full);
        return;
    }
    // Fetch from KV peer if a peer had a longer verified prefix; otherwise fall back to SSD tier.
    std::optional<Dsv41PfSsdPayload> back;
    size_t restored = 0u;
    bool restored_from_kv = false;
    if (!peer_hits.empty()) {
        size_t got_pos = 0u;
        back = dsv41_pf_kv_take(peer_hits, taken.key, got_pos);
        if (back && dsv41_pf_serve_turn(taken.ids, taken.count, back->state.tokens, shape).from == got_pos) {
            restored = got_pos;
            restored_from_kv = true;
        } else if (back) {
            back.reset();
            dsv41_pf_kv_unusable();
        }
    }
    if (!back && stored_pos != 0u) {
        back = dsv41_pf_ssd_take(stored_id);
        if (back && dsv41_pf_serve_turn(taken.ids, taken.count, back->state.tokens, shape).from == stored_pos) {
            restored = stored_pos;
        } else if (back) {
            back.reset();
            dsv41_pf_ssd_unusable();
        }
    }
    // Wait for any background KV publisher reading slot `at` before mutating or evicting states[at].
    dsv41_pf_kv_wait_slot(at);
    npf_release_donor(states, at);
    // The session's state that gives way here goes to the tier (dsv41_pf_ssd_spill); where a kept end of it is what
    // the prompt is begun from, the forker reads it, so a copy goes.
    const bool gives = continued == 0u && !session.held.empty();
    const uint64_t gave = session.key;
    dsv41_pf_serve_entered(taken, blocks, end, continued, shared, at, sessions, states[at], restored, restored_from_kv);
    if (!owned) {
        session.held.clear();
    }
    session.key = taken.key;
    session.used = count;
    session.busy = true;
    if (!owned) {
        dsv41_pf_serve_hold(session);
    }
    if (restored != 0u) {
        if (gives) {
            dsv41_pf_ssd_spill(gave, states[at]);
        }
        dsv41_pf_session_empty(states[at]);
        states[at].state = std::move(back->state);
        states[at].engine = std::move(back->engine);
        states[at].shared = back->shared;
        states[at].restored = true;
        session.held = states[at].state->tokens;
        dsv41_pf_serve_hold(session);
        std::printf("dsv41 prefill serve: a prompt of %u ids is a turn from a state of %zu positions %s gave back\n",
                    taken.count, restored, restored_from_kv ? "the KV share peer" : "the SSD tier");
    } else if (dsv41_pf_serve_turn(taken.ids, taken.count, session.held, shape).from == 0u) {
        if (gives && (shared.positions == 0u || shared.session != at)) {
            dsv41_pf_ssd_spill(gave, states[at]);
        } else if (gives && dsv41_pf_ssd().on && states[at].state) {
            Dsv41PfSession copy{states[at].state, false, {}, states[at].shared, states[at].engine};
            dsv41_pf_ssd_spill(gave, copy);
        }
        if (shared.ids >= shape.cold) {
            const std::vector<uint32_t> &state = sessions[shared.session].held;
            std::printf("dsv41 prefill serve: the prompt parts from a session's %zu ids at %zu: the session's%s; the "
                        "prompt's%s\n",
                        state.size(), shared.ids, dsv41_pf_serve_parting(state, state.size(), shared.ids).c_str(),
                        dsv41_pf_serve_parting(taken.ids, taken.count, shared.ids).c_str());
        }
        const uint32_t reach = uint32_t(dsv41_pf_serve_fork_most(shared.ids, end, shape));
        // Whether the end it is begun from is a shared opening's, and the end before it on the maker's steps that it
        // would have been begun from without it: read before the forker, which may be the same session.
        bool opened = false, below = false;
        uint32_t stepped = 0;
        if (shared.positions != 0u) {
            for (const Dsv41PfFork &fork : states[shared.session].forks) {
                const bool from_it = fork.positions == shared.positions && fork.opening;
                opened = opened || from_it;
                below = below || (from_it && fork.below);
                stepped = !fork.opening && fork.positions <= reach ? std::max(stepped, fork.positions) : stepped;
            }
        }
        // A new branch may itself start at a child awaiting dispatch.
        if (shared.positions) npf_finish_lists(states, shared.session);
        const uint32_t begun =
            shared.positions == 0u ? 0u : forker(uint32_t(at), uint32_t(shared.session),
                shared.positions == npf_inplace_tail_floor(states[shared.session]) ? uint32_t(shared.positions) : reach);
        // A busy source can itself run in the next group. Take its copy now.
        if (states[at].list_parent && sessions.at(*states[at].list_parent).busy) npf_finish_lists(states, at);
        if (begun != shared.positions) {
            throw std::logic_error("prefill serve: a prompt is not begun from the kept end its rows were counted past");
        }
        if (begun == 0u) {
            dsv41_pf_session_empty(states[at]);
        }
        // Begun short of the last of the opening's ends its reach allows, which no session keeps then: its make
        // keeps the opening's ends (Dsv41PfSession opening). One begun there keeps none again: the end it was begun
        // from is its own too, marked, and the session that kept them holds the rest.
        const uint32_t reached = npf_inplace_opening_reached(uint32_t(shared.ids), reach);
        states[at].opening = reached > begun ? uint32_t(shared.ids) : 0u;
        if (opened) {
            const uint64_t saved = begun - std::min(stepped, begun);
            npf_openings().begun += 1u;
            npf_openings().begun_since += 1u;
            npf_openings().saved += saved;
            npf_openings().saved_since += saved;
            npf_openings().below += below ? 1u : 0u;
            npf_openings().below_since += below ? 1u : 0u;
            npf_openings().below_saved += below ? saved : 0u;
            npf_openings().below_saved_since += below ? saved : 0u;
        }
        session.held.assign(taken.ids, taken.ids + (begun == 0u ? 0u : begun + 1u));
        dsv41_pf_serve_hold(session);
        std::printf("dsv41 prefill serve: a prompt of %u ids is made from %u; it shares %zu ids from its first with "
                    "a session its tenant holds%s\n",
                    taken.count, begun, shared.ids,
                    below    ? "; begun at a shared opening's end below its last home"
                    : opened ? "; begun at a shared opening's end"
                             : "");
    }
    dsv41_pf_serve_counted(session, states[at], whole);
    dsv41_pf_serve_fit(sessions, states, bounds.bytes);
    const Dsv41PfServeTurn turn = dsv41_pf_serve_turn(taken.ids, taken.count, session.held, shape);
    serve.entered(taken.ticket);
    asks.push_back({taken, at, turn.from, end, turn, {}, std::move(*image_rows), whole});
}

// The last end a session will keep (dsv41_pf_fork_keep, with `forks` not 0) that the next turn of a request of a
// taken request's tenant in the make leaves within the ids the two prompts share and the taken prompt's own state's
// positions `end`, over `asks`; 0: none.
size_t dsv41_pf_serve_ahead(const NpfServeTaken &taken, size_t end, const Dsv41PfServeShape &shape, uint32_t forks,
                            const std::vector<Dsv41PfServeAsk> &asks) {
    size_t last = 0;
    for (const Dsv41PfServeAsk &ask : asks) {
        const size_t to = ask.turn.positions;
        const bool kept = forks != 0u && to >= shape.cold && to % shape.floor == 0u;
        if (ask.taken.key != taken.key || !kept || to <= last || to > end) {
            continue;
        }
        const size_t ids = dsv41_pf_serve_shares(taken, ask.taken.ids, ask.taken.count);
        last = to <= dsv41_pf_serve_fork_most(ids, end, shape) ? to : last;
    }
    return last;
}
// Whether a taken request stays out of the make for now: the next turn of a request in it leaves a kept end the
// prompt shares (dsv41_pf_serve_ahead) past the one it would be begun from now (dsv41_pf_serve_shared). It enters
// behind the last such turn, between that request's turns, and is begun from that turn's end: the rows the two
// prompts share are made once, and it waits for none of that request's rows past them.
bool dsv41_pf_serve_waits(const NpfServeTaken &taken, const std::vector<uint64_t> &blocks,
                          const Dsv41PfServeShape &shape, uint32_t forks,
                          const std::vector<Dsv41PfServeSession> &sessions, const std::vector<Dsv41PfSession> &states,
                          const std::vector<Dsv41PfServeAsk> &asks) {
    const size_t end = dsv41_pf_serve_end(taken.ids, taken.count, shape),
                 ahead = dsv41_pf_serve_ahead(taken, end, shape, forks, asks);
    return ahead != 0u && ahead > dsv41_pf_serve_shared(taken, blocks, end, shape, sessions, states).positions;
}
// The fewest rows a taken request held behind its tenant's requests in the make could have left to make past what it
// is begun from once they are past the ids they share: its state's end past the furthest end any of them leaves
// within those ids (dsv41_pf_serve_fork_most, and that request's own end), or past the kept end it would be begun
// from now. No hold brings it fewer, so where these are past its bound it is cold however long it is held.
size_t dsv41_pf_serve_rows_best(const NpfServeTaken &taken, const std::vector<uint64_t> &blocks,
                                const Dsv41PfServeShape &shape, const std::vector<Dsv41PfServeSession> &sessions,
                                const std::vector<Dsv41PfSession> &states, const std::vector<Dsv41PfServeAsk> &asks) {
    const size_t end = dsv41_pf_serve_end(taken.ids, taken.count, shape);
    size_t best = dsv41_pf_serve_shared(taken, blocks, end, shape, sessions, states).positions;
    for (const Dsv41PfServeAsk &ask : asks) {
        if (ask.taken.key == taken.key) {
            const size_t ids = dsv41_pf_serve_shares(taken, ask.taken.ids, ask.taken.count);
            best = std::max(best, std::min(dsv41_pf_serve_fork_most(ids, end, shape), ask.end));
        }
    }
    return end - std::min(best, end);
}
// Whether `rows` past what a request is begun from are over a bound it is refused cold by (dsv41_pf_serve_begin):
// the server's --cold-rows, or the request's own past a cold launch's rows.
bool dsv41_pf_serve_over_bound(const NpfServeTaken &taken, size_t rows, const Dsv41PfServeShape &shape,
                               const Dsv41PfServeBounds &bounds) {
    return (bounds.cold_rows != 0u && rows > bounds.cold_rows) ||
           (taken.cold_rows != 0u && rows > taken.cold_rows && rows > shape.cold);
}
// What becomes of a taken request a request in the make would hold (dsv41_pf_serve_waits): held on, or let in now,
// because no hold brings it under its bound (`cold_anyway`) or because it has been held `held_ms` of a bound
// `hold_ms` (0: none).
enum class Dsv41PfServeHold : uint8_t { held, cold_anyway, past_bound };
constexpr Dsv41PfServeHold dsv41_pf_serve_hold(bool cold_anyway, uint64_t held_ms, uint32_t hold_ms) {
    return cold_anyway                         ? Dsv41PfServeHold::cold_anyway
           : hold_ms != 0u && held_ms >= hold_ms ? Dsv41PfServeHold::past_bound
                                                 : Dsv41PfServeHold::held;
}
// The same, the prompt's blocks' hashes made here.
bool dsv41_pf_serve_waits(const NpfServeTaken &taken, const Dsv41PfServeShape &shape, uint32_t forks,
                          const std::vector<Dsv41PfServeSession> &sessions, const std::vector<Dsv41PfSession> &states,
                          const std::vector<Dsv41PfServeAsk> &asks) {
    std::vector<uint64_t> blocks;
    dsv41_pf_serve_blocks(taken.key, taken.ids, taken.count, blocks);
    return dsv41_pf_serve_waits(taken, blocks, shape, forks, sessions, states, asks);
}
// A taken request not yet in the make, the turns made while it stayed out, and its prompt's blocks' hashes
// (dsv41_pf_serve_blocks), made once as it is taken for every lookup of the sessions it stays for.
struct Dsv41PfServeWait {
    NpfServeTaken taken;
    uint32_t turns = 0;
    std::vector<uint64_t> blocks = {};
    // When it was taken: a hold is bounded from here (Dsv41PfServeBounds hold_ms).
    NpfServeClock::time_point since = NpfServeClock::now();
};
// Every request of `waiting` enters the make (dsv41_pf_serve_begin) in its arrival's order, but those that stay
// behind a request in it (dsv41_pf_serve_waits). `count`: the server's requests begun.
void dsv41_pf_serve_enter(std::vector<Dsv41PfServeWait> &waiting, NpfServe &serve, const Dsv41PfForker &forker,
                          const Dsv41PfServeShape &shape, const Dsv41PfServeBounds &bounds,
                          std::vector<Dsv41PfServeSession> &sessions, std::vector<Dsv41PfSession> &states,
                          uint64_t &count, std::vector<Dsv41PfServeAsk> &asks) {
    size_t stay = 0;
    for (size_t at = 0; at < waiting.size(); ++at) {
        Dsv41PfServeWait &wait = waiting[at];
        const uint64_t held_ms = uint64_t(npf_serve_since(wait.since) * 1e3);
        // One whose client left while it was held, or before it entered, is made no state of.
        if (serve.left(wait.taken.ticket)) {
            std::printf("dsv41 prefill serve: a prompt of %u ids is left by its client after it stayed behind a "
                        "request in the make for %u turns (held %llu ms): not made\n",
                        wait.taken.count, wait.turns, (unsigned long long)held_ms);
            serve.refuse(wait.taken.ticket, NpfServeOutcome::left);
            continue;
        }
        if (dsv41_pf_serve_waits(wait.taken, wait.blocks, shape, bounds.forks, sessions, states, asks)) {
            // Held only where the hold can bring it under its bound, and for hold_ms at the most: past either it
            // enters now, begun from what it reaches now, or refused there (cold, full) at once.
            const size_t best = dsv41_pf_serve_rows_best(wait.taken, wait.blocks, shape, sessions, states, asks);
            const Dsv41PfServeHold hold =
                dsv41_pf_serve_hold(dsv41_pf_serve_over_bound(wait.taken, best, shape, bounds), held_ms, bounds.hold_ms);
            if (hold == Dsv41PfServeHold::held) {
                wait.turns += 1u;
                if (stay != at) {
                    waiting[stay] = std::move(wait);
                }
                ++stay;
                continue;
            }
            if (hold == Dsv41PfServeHold::cold_anyway) {
                std::printf("dsv41 prefill serve: a prompt of %u ids is not held behind a request in the make: %zu of "
                            "its rows at the fewest would be past what it is begun from behind it, over its bound "
                            "(held %llu ms, %u turns)\n",
                            wait.taken.count, best, (unsigned long long)held_ms, wait.turns);
            } else {
                std::printf("dsv41 prefill serve: a prompt of %u ids held behind a request in the make for %llu ms "
                            "(%u turns) is released at the hold's bound of %u ms\n",
                            wait.taken.count, (unsigned long long)held_ms, wait.turns, bounds.hold_ms);
            }
        } else if (wait.turns != 0u) {
            std::printf("dsv41 prefill serve: a prompt of %u ids stayed behind a request in the make for %u turns "
                        "(held %llu ms)\n",
                        wait.taken.count, wait.turns, (unsigned long long)held_ms);
        }
        dsv41_pf_serve_begin(wait.taken, wait.blocks, serve, forker, shape, bounds, sessions, states, ++count, asks);
    }
    waiting.resize(stay);
}

// A request of a make of several (turn packing): its place in the requests in
// the make, and the homes of the make's chunk it takes, `homes` of them from `first_home`.
struct Dsv41PfServePart {
    size_t ask;
    uint32_t first_home, homes;
    bool operator==(const Dsv41PfServePart &) const = default;
};
// A make's chunk in place holds this many homes: every chip of the Galaxy one, 256 rows each.
constexpr uint32_t dsv41_pf_serve_homes = TT_EP32_CHIPS;
static_assert(dsv41_pf_serve_chunk_rows == dsv41_pf_serve_homes * 256u && npf_pack_most <= 8u);
// Whether a request in the make may take part in a make of several: its next turn is its prompt's first made and its
// last (a cold prompt within a make's reach, or a turn behind its session's state), and its prompt holds no image.
// A request with a turn made, which runs to its end, makes its later turns alone.
bool dsv41_pf_serve_packs(const Dsv41PfServeAsk &ask) {
    return !dsv41_pf_serve_begun(ask) && ask.turn.positions == ask.end && ask.image_rows.empty();
}
// The make of several that the next make is, `most` requests at the most: of `asks`, the request the make takes next
// (`first`), where it packs (dsv41_pf_serve_packs) and its next turn takes two homes or more of the chunk (by
// `homes`, the maker's: 0, it takes part in none); then, of the others that pack, those with the fewest positions
// left first (the first of equals, as the make takes them), each whose homes fit in the chunk's homes still free,
// in turn after the one before's; and the last takes the chunk's homes past its own, its padding. None where no other
// request packs beside the first: the first is made alone, as with `most` 1.
std::vector<Dsv41PfServePart> dsv41_pf_serve_packed(const std::vector<Dsv41PfServeAsk> &asks, size_t first,
                                                    uint32_t most,
                                                    const std::function<uint32_t(const Dsv41PfServeAsk &)> &homes,
                                                    const std::function<uint32_t(const Dsv41PfServeAsk &)> &movable = {}) {
    const auto homes_of = [&](size_t at) { return dsv41_pf_serve_packs(asks[at]) ? homes(asks[at]) : 0u; };
    const uint32_t leads = most > 1u ? homes_of(first) : 0u;
    if (leads < 2u || leads > dsv41_pf_serve_homes) {
        return {};
    }
    std::vector<size_t> order;
    for (size_t at = 0; at < asks.size(); ++at) {
        if (at != first) {
            order.push_back(at);
        }
    }
    const auto left = [&](size_t at) { return asks[at].end - asks[at].turn.from; };
    std::ranges::stable_sort(order, [&](size_t a, size_t b) { return left(a) < left(b); });
    // At most two ready packs. Keep the age-selected leader, group sizes
    // and stable order. Move followers only to avoid a wide dispatch.
    // There is no wait or reservation for the predicted second pack.
    if (movable && most <= npf_pack_most && asks.size() >= most + 2u && asks.size() <= 2u * most) {
        const auto balance = [&] {
            const uint32_t lead = movable(asks[first]);
            if (!lead || lead < leads) return;
            std::array<uint32_t, 2 * npf_pack_most> cost{};
            uint32_t total = lead;
            for (size_t i = 0; i < order.size(); ++i) {
                const auto wide = homes_of(order[i]);
                if (wide < 2u) return;
                cost[i] = movable(asks[order[i]]);
                if (cost[i] < wide) return;
                total += cost[i];
            }
            if (total > 2u * dsv41_pf_serve_homes) return;
            // The first mask is the original shortest-first choice.
            uint32_t best = 0, least = UINT32_MAX;
            const uint32_t original = (1u << (most - 1u)) - 1u;
            for (uint32_t mask = original; mask < (1u << order.size()); ++mask) {
                if (uint32_t(std::popcount(mask)) != most - 1u) continue;
                uint32_t sum = lead, rows = 0;
                for (size_t i = 0; i < order.size(); ++i) {
                    if (!(mask & (1u << i))) continue;
                    sum += cost[i];
                    rows += uint32_t(left(order[i]));
                }
                if (sum > dsv41_pf_serve_homes || total - sum > dsv41_pf_serve_homes) continue;
                if (mask == original) return;
                if (rows < least) {
                    least = rows;
                    best = mask;
                }
            }
            if (!best) return;
            const auto sorted = order;
            size_t next = 0;
            for (size_t i = 0; i < sorted.size(); ++i) {
                if (best & (1u << i)) order[next++] = sorted[i];
            }
            // Only these followers are needed. Their wide assignments also fit.
            order.resize(next);
        };
        balance();
    }
    std::vector<Dsv41PfServePart> parts = {{first, 0u, leads}};
    uint32_t free = dsv41_pf_serve_homes - leads;
    for (size_t n = 0; n < order.size() && parts.size() < most; ++n) {
        const uint32_t taken = homes_of(order[n]);
        if (taken >= 2u && taken <= free) {
            parts.push_back({order[n], dsv41_pf_serve_homes - free, taken});
            free -= taken;
        }
    }
    if (parts.size() < 2u) {
        return {};
    }
    parts.back().homes += free;
    return parts;
}

// The requests of `parts` (dsv41_pf_serve_packed) of `asks` made in one make by `packer`, each its prompt's last
// turn into a make of its own as its maker's session, with a line of each one's times by part, the make's, and one
// of the make: its requests, their homes and its times. The box's marker is held and let go once, by the stages of
// the make's first request (Dsv41PfServeMark). Each request's times are added to its own, and its session's ids are
// its made state's. A maker's refusal for capacity answers every request of the make so.
void dsv41_pf_serve_packed_made(const std::vector<Dsv41PfServePart> &parts, const Dsv41PfMakeLock &lock,
                                const Dsv41PfPacker &packer, NpfServe &serve,
                                std::vector<Dsv41PfServeSession> &sessions, Dsv41PfServeMark &mark,
                                std::vector<Dsv41PfServeAsk> &asks, std::vector<Dsv41PfMake> &makes) {
    using Clock = std::chrono::steady_clock;
    constexpr size_t stages = size_t(Dsv41PfMakeStage::read) + 1u;
    std::vector<std::vector<uint32_t>> ids(parts.size());
    std::vector<std::array<Clock::time_point, stages>> stamps(parts.size());
    std::vector<Dsv41PfPacked> packed;
    makes.assign(parts.size(), Dsv41PfMake{});
    const Clock::time_point began = Clock::now();
    for (size_t n = 0; n < parts.size(); ++n) {
        const Dsv41PfServeAsk &ask = asks[parts[n].ask];
        ids[n].assign(ask.taken.ids, ask.taken.ids + ask.turn.positions + 1u);
        makes[n].at = [&, n](Dsv41PfMakeStage stage) {
            stamps[n][size_t(stage)] = Clock::now();
            if (n == 0u && stage == Dsv41PfMakeStage::laid && !mark.marked) {
                lock.hold();
                mark.marked = true;
            }
            if (n == 0u && stage == Dsv41PfMakeStage::ended && !mark.stands) {
                lock.release();
                mark.marked = false;
            }
        };
        sessions[ask.session].held.clear();
        dsv41_pf_serve_hold(sessions[ask.session]);
        packed.push_back(
            {&ids[n], uint32_t(ask.session), uint32_t(ask.turn.from), &makes[n], parts[n].first_home, parts[n].homes});
    }
    try {
        packer.make(packed);
    } catch (const Dsv41PfCapacity &) {
        for (const Dsv41PfServePart &part : parts) {
            serve.refuse(asks[part.ask].taken.ticket, NpfServeOutcome::capacity);
        }
        throw;
    }
    std::string said;
    double lay = 0.0, rows = 0.0, read = 0.0;
    for (size_t n = 0; n < parts.size(); ++n) {
        Dsv41PfServeAsk &ask = asks[parts[n].ask];
        const Dsv41PfMake &make = makes[n];
        sessions[ask.session].held = make.made->tokens;
        dsv41_pf_serve_hold(sessions[ask.session]);
        const auto &at = stamps[n];
        lay = seconds_since(began, at[size_t(Dsv41PfMakeStage::laid)]);
        rows = seconds_since(at[size_t(Dsv41PfMakeStage::laid)], at[size_t(Dsv41PfMakeStage::ended)]);
        read = seconds_since(at[size_t(Dsv41PfMakeStage::ended)], at[size_t(Dsv41PfMakeStage::read)]);
        std::printf("dsv41 prefill serve: session %zu: a state of %zu ids and %zu window rings made from %zu positions "
                    "in a make of %zu requests, ms: lay %.1f, launch %.1f, read %.1f\n",
                    ask.session, ids[n].size(), make.made->windows.size(), ask.turn.from, parts.size(), 1e3 * lay,
                    1e3 * rows, 1e3 * read);
        for (const auto &[part, seconds] : make.laps) {
            std::printf("%s %s %.1f",
                        part == make.laps.front().first ? "dsv41 prefill serve: its lay by part, ms:" : ",", part,
                        1e3 * seconds);
        }
        std::printf("\n");
        ask.times.lay += lay;
        ask.times.rows += rows;
        ask.times.read += read;
        said += (n ? "; session " : "session ") + std::to_string(ask.session) + " on homes " +
                std::to_string(packed[n].first_home) + " to " +
                std::to_string(packed[n].first_home + packed[n].homes - 1u) + ", " +
                std::to_string(ask.turn.positions - ask.turn.from) + " rows from " + std::to_string(ask.turn.from);
    }
    std::printf("dsv41 prefill serve: a make of %zu requests in one chunk: %s; ms: lay %.1f, launch %.1f, read %.1f\n",
                parts.size(), said.c_str(), 1e3 * lay, 1e3 * rows, 1e3 * read);
    std::fflush(stdout);
}

// One turn of the request in the make with the fewest positions left (a returning turn is not held behind a long
// prompt's turns; the first of equals), made by `maker`; a prompt past a launch's reach is made in turns, each
// behind the one before, to the prompt's last quad. A request whose state is whole is lent to its thread and
// leaves `asks`; its session is its own again when that thread holds the state no longer
// (dsv41_pf_serve_returned). `make`: the server's make. Behind the turn its session is counted for what it now
// holds in `states`, and for its whole state while turns are left, and other sessions give way where the sessions
// then pass `bound` bytes (dsv41_pf_serve_fit). A request that runs to its end (dsv41_pf_serve_runs_on) is before
// any other.
// With `pack_most` past 1 and a packer, that turn is a make of several where the request packs with others
// (dsv41_pf_serve_packed): each of them is made, counted, lent and leaves `asks` as a request alone is, its make one
// of `makes`.
void dsv41_pf_serve_next(const Dsv41PfMakeLock &lock, const Dsv41PfMaker &maker, const Dsv41PfPacker &packer,
                         uint32_t pack_most, NpfServe &serve, const Dsv41PfServeShape &shape,
                         std::vector<Dsv41PfServeSession> &sessions, std::vector<Dsv41PfSession> &states,
                         uint64_t bound, Dsv41PfServeMark &mark, Dsv41PfMake &make, std::vector<Dsv41PfMake> &makes,
                         std::vector<Dsv41PfServeAsk> &asks) {
    auto next = std::min_element(asks.begin(), asks.end(), [&](const auto &a, const auto &b) {
        const bool a_on = dsv41_pf_serve_runs_on(a, shape), b_on = dsv41_pf_serve_runs_on(b, shape);
        return a_on != b_on ? a_on : a.end - a.turn.from < b.end - b.turn.from;
    });
    // Preserve uninterrupted continuations. Otherwise let the oldest
    // unstarted make lead once it has waited a full scheduling budget.
    static const double budget = [] {
        const char *s = std::getenv("TT_LAB_NPF_AGE_MS");
        return s ? double(std::strtoul(s, nullptr, 10)) * .001 : 0.0;
    }();
    const double now = dsv41_pf_serve_now();
    if (budget > 0 && !dsv41_pf_serve_runs_on(*next, shape)) {
        const auto oldest = std::min_element(asks.begin(), asks.end(),
                                            [](const auto &a, const auto &b) { return a.entered < b.entered; });
        if (now - oldest->entered >= budget) next = oldest;
    }
    // Yield only ahead of another complete encoder chunk. The final turn
    // must follow that chunk directly to consume its upper-layer history.
    // The default allows one interruption. With repeated yields, require
    // two complete encoder chunks between interruptions. Disallow a yield
    // before the final turn even if a waiting follower is already late.
    static const bool repeat = [] {
        const char *value = std::getenv("TT_LAB_NPF_REPEAT_YIELD");
        return value && std::string_view(value) == "1";
    }();
    const size_t follower_limit = repeat ? 4096u : 2048u;
    bool yielding = false;
    if (dsv41_pf_chunk_yield() && !shape.gives_way &&
        (shape.step == dsv41_pf_serve_chunk_rows || (npf_short_program() && shape.step == TT_EP32_CHIPS * 128u)) &&
        dsv41_pf_serve_begun(*next) && next->turn.from >= next->resume_after && next->image_rows.empty() &&
        next->turn.positions < next->end && next->turn.positions - next->turn.from == shape.step &&
        states[next->session].resident_lists) {
        auto follower = asks.end();
        for (auto it = asks.begin(); it != asks.end(); ++it) {
            if (!dsv41_pf_serve_packs(*it) || it->end - it->turn.from > follower_limit) continue;
            if (follower == asks.end() || it->end - it->turn.from < follower->end - follower->turn.from)
                follower = it;
        }
        if (follower != asks.end()) {
            next->resume_after = repeat ? next->turn.from + 2u * shape.step : next->end;
            if (repeat && std::getenv("TT_LAB_NPF_SCHEDULE_TRACE")) {
                std::printf("npf yield: session %zu from %zu next eligible %zu follower rows %zu\n",
                            next->session, size_t(next->turn.from), next->resume_after,
                            size_t(follower->end - follower->turn.from));
            }
            next = follower;
            yielding = true;
        }
    }
    std::function<uint32_t(const Dsv41PfServeAsk &)> movable;
    if (!yielding && packer.movable) {
        movable = [&](const Dsv41PfServeAsk &ask) {
            return packer.movable(uint32_t(ask.session), uint32_t(ask.turn.from), uint32_t(ask.turn.positions));
        };
    }
    std::vector<Dsv41PfServePart> parts =
        packer.make ? dsv41_pf_serve_packed(asks, size_t(next - asks.begin()), pack_most,
                                            [&](const Dsv41PfServeAsk &ask) {
                                                if (yielding && ask.end - ask.turn.from > follower_limit) return 0u;
                                                return packer.homes(uint32_t(ask.session), uint32_t(ask.turn.from),
                                                                    uint32_t(ask.turn.positions));
                                            }, movable)
                    : std::vector<Dsv41PfServePart>();
    if (std::getenv("TT_LAB_NPF_SCHEDULE_TRACE")) {
        const auto trace = [&](const Dsv41PfServeAsk &a) {
            if (dsv41_pf_serve_begun(a)) return;
            std::printf("npf first turn: session %zu from %zu to %zu wait_ms %.3f pending %zu width %zu\n",
                        a.session, a.from, a.end, 1e3 * (now - a.entered), asks.size(), std::max(size_t(1), parts.size()));
        };
        if (parts.empty()) trace(*next);
        for (const auto &part : parts) trace(asks[part.ask]);
    }
    if (!parts.empty()) {
        // Exchange equally sized lanes only. Preserve the chosen jobs and the padded last lane.
        if (packer.resident) {
            for (size_t i = 0; i < parts.size(); ++i) {
                auto &slot = parts[i];
                const auto fits = [&](const Dsv41PfServePart &candidate) {
                    return slot.homes == candidate.homes &&
                           packer.resident(uint32_t(asks[candidate.ask].session), slot.first_home, slot.homes);
                };
                if (fits(slot)) continue;
                for (size_t j = 0; j < parts.size(); ++j) {
                    auto &other = parts[j];
                    if (fits(other) && !packer.resident(uint32_t(asks[other.ask].session), other.first_home, other.homes) &&
                        packer.homes(uint32_t(asks[other.ask].session), uint32_t(asks[other.ask].turn.from),
                                     uint32_t(asks[other.ask].turn.positions)) == slot.homes &&
                        packer.homes(uint32_t(asks[slot.ask].session), uint32_t(asks[slot.ask].turn.from),
                                     uint32_t(asks[slot.ask].turn.positions)) == other.homes) {
                        std::swap(slot.ask, other.ask);
                        break;
                    }
                }
            }
        }
        dsv41_pf_serve_packed_made(parts, lock, packer, serve, sessions, mark, asks, makes);
        for (size_t n = 0; n < parts.size(); ++n) {
            const Dsv41PfServeAsk &ask = asks[parts[n].ask];
            dsv41_pf_serve_counted(sessions[ask.session], states[ask.session], 0u);
        }
        dsv41_pf_serve_fit(sessions, states, bound);
        std::vector<size_t> leaving;
        for (size_t n = 0; n < parts.size(); ++n) {
            const Dsv41PfServeAsk &ask = asks[parts[n].ask];
            dsv41_pf_kv_publish_borrow(ask.session, sessions[ask.session].key, states[ask.session]);
            serve.lend(ask.taken.ticket, *makes[n].made,
                       {uint32_t(ask.from), uint32_t(ask.end), ask.times.lay, ask.times.rows, ask.times.read});
            sessions[ask.session].lent = makes[n].made;
            leaving.push_back(parts[n].ask);
        }
        std::ranges::sort(leaving, std::greater<size_t>());
        for (const size_t at : leaving) {
            asks.erase(asks.begin() + ptrdiff_t(at));
        }
        return;
    }
    Dsv41PfServeAsk &ask = *next;
    Dsv41PfServeSession &session = sessions[ask.session];
    try {
        dsv41_pf_serve_made(ask.taken, ask.turn, ask.end, lock, maker, shape, make,
                            uint32_t(ask.session), session.held, ask.image_rows, ask.times, mark);
    } catch (const Dsv41PfCapacity &) {
        dsv41_pf_serve_hold(session);
        serve.refuse(ask.taken.ticket, NpfServeOutcome::capacity);
        throw;
    }
    dsv41_pf_serve_hold(session);
    dsv41_pf_serve_counted(session, states[ask.session], ask.turn.positions != ask.end ? ask.whole : 0u);
    dsv41_pf_serve_fit(sessions, states, bound);
    if (ask.turn.positions != ask.end) {
        const Dsv41PfServeTurn behind = dsv41_pf_serve_turn(ask.taken.ids, ask.taken.count, session.held, shape);
        if (behind.from != ask.turn.positions) {
            throw std::logic_error("prefill serve: a prompt's next turn is not behind the turn made");
        }
        ask.turn = behind;
        return;
    }
    dsv41_pf_kv_publish_borrow(ask.session, session.key, states[ask.session]);
    serve.lend(ask.taken.ticket, *make.made,
               {uint32_t(ask.from), uint32_t(ask.end), ask.times.lay, ask.times.rows, ask.times.read});
    session.lent = make.made;
    asks.erase(next);
}

// The seconds between the store's lines (dsv41_pf_serve_tell); an idle server tells its next with its next request.
constexpr double dsv41_pf_serve_tell_every = 60.0;
// The server's run until `stop`: the requests `serve` holds are taken, enter the make over `sessions` sessions whose
// states `states` holds (dsv41_pf_serve_enter) and are made a turn at a time (dsv41_pf_serve_next); `asks`, the
// requests it holds at once. It returns once no request holds a lent state. `shape`: the maker's engine's
// (dsv41_pf_serve_require). A make takes bounds.pack_most requests at the most, 1 to npf_pack_most, past 1 by
// `packer`, which then makes several. The store's counts are told a line a minute (dsv41_pf_serve_tell).
void dsv41_pf_serve_loop(NpfServe &serve, const Dsv41PfMakeLock &lock, Dsv41PfServeMark &mark,
                         const Dsv41PfServeShape &shape, const Dsv41PfServeBounds &bounds, uint32_t sessions,
                         uint32_t asks, const volatile std::sig_atomic_t &stop, const Dsv41PfMaker &maker,
                         const Dsv41PfForker &forker, const Dsv41PfPacker &packer,
                         std::vector<Dsv41PfSession> &states) {
    dsv41_pf_serve_require(shape, bounds.forks);
    if (bounds.pack_most == 0u || bounds.pack_most > npf_pack_most ||
        (bounds.pack_most > 1u && (!packer.make || !packer.homes))) {
        throw std::invalid_argument("dsv41 prefill serve: a make takes 1 to " + std::to_string(npf_pack_most) +
                                    " requests (--pack-most), more than 1 where the maker makes several, not " +
                                    std::to_string(bounds.pack_most));
    }
    // One request a make: no packer.
    const Dsv41PfPacker &packs = bounds.pack_most > 1u ? packer : Dsv41PfPacker{};
    std::vector<Dsv41PfServeSession> held(sessions);
    // The sessions' states are the maker's: no request holds one behind this.
    const Dsv41PfServeLent lent{serve};
    // Drain any background KV publisher borrowing from `states` before `states` leaves scope.
    struct KvBorrowDrain {
        ~KvBorrowDrain() {
            dsv41_pf_kv_drain_borrows();
        }
    } kv_borrow_drain;
    std::vector<Dsv41PfServeAsk> making;
    std::vector<Dsv41PfServeWait> waiting;
    waiting.reserve(asks);
    uint64_t count = 0;
    Dsv41PfMake make;
    std::vector<Dsv41PfMake> makes;
    makes.reserve(npf_pack_most);
    dsv41_pf_serve_store_begun();
    while (stop == 0) {
        // Every waiting request enters the make; with none in it the next is waited for.
        for (std::optional<NpfServeTaken> taken; (taken = serve.take(making.empty() && waiting.empty()));) {
            waiting.push_back({*taken});
            dsv41_pf_serve_blocks(taken->key, taken->ids, taken->count, waiting.back().blocks);
        }
        dsv41_pf_serve_returned(serve, held);
        dsv41_pf_serve_enter(waiting, serve, forker, shape, bounds, held, states, count, making);
        if (!making.empty()) {
            // Resolving an interior restart can take longer than receiving
            // another group. Check once for already queued work before
            // committing a full resident pack. Never wait or re-enter a
            // held request here. Bound the extra work to one pack.
            static const bool refresh = [] {
                const char *value = std::getenv("TT_LAB_NPF_REFRESH_PACK");
                return value && std::string_view(value) == "1";
            }();
            if (refresh && packs.resident && waiting.empty() && making.size() >= bounds.pack_most &&
                making.size() < 2u * bounds.pack_most &&
                std::ranges::all_of(making, [&](const auto &a) {
                    return states[a.session].resident_lists && dsv41_pf_serve_packs(a);
                })) {
                const size_t before = making.size();
                const size_t limit = 2u * bounds.pack_most - before;
                for (size_t i = 0; i < limit; ++i) {
                    const auto taken = serve.take(false);
                    if (!taken) break;
                    waiting.push_back({*taken});
                    dsv41_pf_serve_blocks(taken->key, taken->ids, taken->count, waiting.back().blocks);
                }
                if (!waiting.empty()) {
                    const size_t extra = waiting.size();
                    dsv41_pf_serve_returned(serve, held);
                    dsv41_pf_serve_enter(waiting, serve, forker, shape, bounds, held, states, count, making);
                    if (std::getenv("TT_LAB_NPF_SCHEDULE_TRACE")) {
                        std::printf("npf refresh pack: before %zu taken %zu ready %zu held %zu\n",
                                    before, extra, making.size(), waiting.size());
                    }
                }
            }
            if (packs.resident && waiting.empty() && making.size() < bounds.pack_most) {
                uint32_t homes = 0;
                const bool returning = std::ranges::all_of(making, [&](const auto &ask) {
                    if (!states[ask.session].resident_lists || !dsv41_pf_serve_packs(ask)) return false;
                    const uint32_t count_homes = packs.homes(uint32_t(ask.session), uint32_t(ask.turn.from),
                                                             uint32_t(ask.turn.positions));
                    homes += count_homes;
                    return count_homes >= 2u;
                });
                if (returning && homes < dsv41_pf_serve_homes &&
                    serve.wait_for_pack(making.front().taken.ticket, std::chrono::milliseconds(6))) continue;
            }
            dsv41_pf_serve_next(lock, maker, packs, bounds.pack_most, serve, shape, held, states, bounds.bytes, mark,
                                make, makes, making);
        }
        dsv41_pf_serve_tell(held, bounds.bytes, dsv41_pf_serve_tell_every, states);
    }
}

// --session-bytes' number: the bytes the sessions' states and kept ends take on the host in all, a session's of a
// cold launch's most positions `cold` with `forks` kept ends or more, so that a prompt of one launch is never past
// it.
uint64_t dsv41_pf_serve_session_bytes(const std::string &text, size_t cold, uint32_t forks) {
    const uint64_t bytes = npf_serve_number("--session-bytes", text, UINT64_MAX),
                   least = dsv41_pf_serve_whole(cold, forks);
    if (bytes < least) {
        throw std::invalid_argument("dsv41 prefill serve: --session-bytes is " + std::to_string(least) +
                                    " or more, the bytes of a session of one launch's " + std::to_string(cold) +
                                    " positions with --forks kept ends");
    }
    return bytes;
}

// --fork-bytes' number as the places of the in-place maker's pool of kept ends (NpfInplaceEnds): the whole ends its
// bytes hold, and no more than `sessions` lists of `forks` name. It is required where a session keeps ends and
// refused where none does, and it holds the ends one make leaves (npf_inplace_fork_leaves) or more.
uint32_t npf_inplace_serve_fork_places(const std::string &text, uint32_t sessions, uint32_t forks, uint32_t fork_rows) {
    const uint64_t each = npf_inplace_end_bytes(npf_inplace_made_rings);
    if (forks == 0u && !text.empty()) {
        throw std::invalid_argument("npf in place serve: --fork-bytes is given with --forks 0, under which no "
                                    "session keeps an end: the pool's bytes are named with the ends alone");
    }
    if (forks == 0u) {
        return 0u;
    }
    if (text.empty()) {
        throw std::invalid_argument("npf in place serve: --fork-bytes is required with --forks " +
                                    std::to_string(forks) +
                                    ": the bytes of the one pool all the sessions' kept "
                                    "ends lie in, " +
                                    std::to_string(each) + " B an end, with no default");
    }
    const uint64_t bytes = npf_serve_number("--fork-bytes", text, UINT64_MAX),
                   least = npf_inplace_fork_leaves(forks, fork_rows);
    if (bytes / each < least) {
        throw std::invalid_argument("npf in place serve: --fork-bytes is " + std::to_string(least * each) +
                                    " or more, the " + std::to_string(least) + " ends one make leaves its session at " +
                                    std::to_string(each) + " B an end, not " + std::to_string(bytes));
    }
    return uint32_t(std::min(bytes / each, uint64_t(sessions) * forks));
}

// The server's limits of its command line's words: npf-serve's four, `sessions` kept states, a session a request in
// the make or more, and its images' rows.
NpfServeLimits dsv41_pf_serve_limits(const std::string &connections, const std::string &asks,
                                     const std::string &most_ids, const std::string &request_ms, uint32_t sessions,
                                     uint32_t image_rows) {
    const NpfServeLimits bounds{uint32_t(npf_serve_number("--connections", connections, 4096u)),
                                uint32_t(npf_serve_number("--asks", asks, 4096u)),
                                uint32_t(npf_serve_number("--ids", most_ids, UINT32_MAX)),
                                uint32_t(npf_serve_number("--request-ms", request_ms, UINT32_MAX)),
                                sessions,
                                image_rows};
    if (sessions < bounds.asks) {
        throw std::invalid_argument("dsv41 prefill serve: --sessions is --asks or more: a request in the make "
                                    "holds a session");
    }
    return bounds;
}
// A server's command line's words that are no engine's: the box's lock, the listener's address and the receivers'
// (npf-serve's --to, --secret and --limits).
struct Dsv41PfServeWords {
    std::string lock, listen, to, secret, limits;
};
// A server's engine: its Galaxy opened once on its load, and the server's run called over its maker.
using Dsv41PfServeEngine = std::function<void(const Dsv41PfServing &)>;
// A server's stop line: the requests it answered by outcome, every outcome, so that its counts are its requests.
static std::string dsv41_pf_serve_stopped_line(const std::function<uint64_t(NpfServeOutcome)> &answered) {
    using enum NpfServeOutcome;
    constexpr NpfServeOutcome order[] = {attached, refused, failed,   full,  short_prompt, cold, long_prompt, capacity,
                                         images,   spent,   unplaced, keys,  stopping,     auth, malformed, left};
    static_assert(std::size(order) == npf_serve_outcomes);
    std::string line = "dsv41 prefill serve: stopped:";
    for (NpfServeOutcome outcome : order) {
        line += (outcome == attached ? " " : ", ") + std::to_string(answered(outcome)) + " " +
                npf_serve_outcome_names[size_t(outcome)];
    }
    return line;
}
// A server from its command line's checked numbers to its stop, over `engine` under `shape`: --ids is held to a cold
// make's ids or more and the model's positions and a step's token or fewer, then the receivers, the box's lock and
// the listener are opened and the loop runs until a stop (dsv41_pf_serve_loop); npf_serve_stopped. `stands`: the
// makes are a standing launch's (Dsv41PfServeMark).
int dsv41_pf_serve_serving(const NpfServeLimits &bounds, const Dsv41PfServeShape &shape,
                           const Dsv41PfServeBounds &held_to, bool stands, const Dsv41PfServeWords &words,
                           const Dsv41PfServeEngine &engine) {
    if (bounds.ids < shape.cold + 1u) {
        throw std::invalid_argument("dsv41 prefill serve: --ids is " + std::to_string(shape.cold + 1u) +
                                    " or more, the ids of the longest state a launch makes");
    }
    if (bounds.ids > dsv41_pf_scan_index_positions + 1u) {
        throw std::invalid_argument("dsv41 prefill serve: --ids is " +
                                    std::to_string(dsv41_pf_scan_index_positions + 1u) +
                                    " or fewer, the model's positions and a step's token");
    }
    const std::vector<NpfServeReceiver> receivers = npf_serve_receivers(words.to, words.secret, words.limits);
    const Dsv41PfMakeLock lock(words.lock);
    uint16_t port = 0;
    const int listener = dsv41_handoff_listen(dsv41_handoff_loopback(words.listen), port);
    for (int signal : {SIGTERM, SIGINT}) {
        std::signal(signal, [](int) { npf_serve_stop = 1; });
    }
    // No store of streams: a key a request held, and a made state swaps whole into its request's room.
    NpfReplayLimits no_store{};
    no_store.places = 1u;
    std::printf("dsv41 prefill serve: listening on 127.0.0.1:%u, %zu receivers; %u requests held of %u "
                "connections, %u ids\n",
                unsigned(port), receivers.size(), bounds.asks, bounds.connections, bounds.ids);
    std::fflush(stdout);
    {
        NpfServe serve(bounds, no_store, listener, receivers, npf_serve_stop);
        try {
            Dsv41PfServeMark mark{stands};
            const auto run = [&](const Dsv41PfMaker &maker, const Dsv41PfForker &forker, const Dsv41PfPacker &packer,
                                 std::vector<Dsv41PfSession> &states) {
                std::printf("dsv41 prefill serve: the Galaxy is open on its load; taking requests\n");
                std::fflush(stdout);
                dsv41_pf_serve_loop(serve, lock, mark, shape, held_to, bounds.kept, bounds.asks, npf_serve_stop, maker,
                                    forker, packer, states);
            };
            engine(run);
            if (mark.marked) {
                lock.release();
            }
            serve.end(NpfServeOutcome::stopping);
        } catch (...) {
            serve.end(NpfServeOutcome::failed);
            close(listener);
            throw;
        }
        const std::string stopped =
            dsv41_pf_serve_stopped_line([&](NpfServeOutcome outcome) { return serve.answered(outcome); });
        std::printf("%s\n", stopped.c_str());
    }
    close(listener);
    return npf_serve_stopped;
}
// A command's status on `words`, its line; its words on standard error are not a test's.
int dsv41_pf_serve_commanded(int (*command)(int, char **), std::vector<std::string> words) {
    std::vector<char *> argv;
    for (std::string &word : words) {
        argv.push_back(word.data());
    }
    std::fflush(stderr);
    const int kept = dup(STDERR_FILENO), null = open("/dev/null", O_WRONLY | O_CLOEXEC);
    dup2(null, STDERR_FILENO);
    const int status = command(int(argv.size()), argv.data());
    std::fflush(stderr);
    dup2(kept, STDERR_FILENO);
    close(kept);
    close(null);
    return status;
}

// A server of the test: the server's run (dsv41_pf_serve_loop) under `shape` on no device, over a maker that makes a
// state of the device's shape at a prompt's positions (dsv41_handoff_made_state) and keeps its turns' ends as the
// device's does. The maker waits before a turn from `gate` positions for as long as `gate` is those, and says so by
// `waits`: a test holds a request in the make there. `failed`: what ended the run, or nothing.
// Where the bounds' pack_most is past 1 its packer gives a turn the in-place maker's homes, a chunk's rows from
// position 0 or its state's end's last multiple of 64 positions in whole homes of 256 (npf_part_homes; 0: none), and
// makes the requests of a make of several each as the maker makes one alone, in their order; `packs` holds each such
// make's requests' homes in turn.
struct Dsv41PfServeTested {
    uint16_t port = 0;
    int listener;
    volatile std::sig_atomic_t stop = 0;
    NpfServe serve;
    std::vector<Dsv41PfSession> states;
    std::atomic<uint32_t> gate{UINT32_MAX};
    std::atomic<bool> waits{false};
    // The positions of the turn the maker waits before; UINT32_MAX, it waits before none.
    std::atomic<uint32_t> waits_from{UINT32_MAX};
    // The makes begun, a turn each.
    std::atomic<uint32_t> makes{0};
    // The image rows the last make was given, its prompt's.
    std::atomic<uint32_t> image_rows{0};
    // The makes of several, each its requests' homes in turn, under `mutex`.
    std::mutex mutex;
    std::vector<std::vector<uint32_t>> packs;
    std::string failed;
    std::thread engine;

    Dsv41PfServeTested(const std::string &lock_path, const NpfServeLimits &limits,
                       const std::vector<NpfServeReceiver> &receivers, const Dsv41PfServeShape &shape,
                       const Dsv41PfServeBounds &bounds)
        : listener(dsv41_handoff_listen(dsv41_handoff_loopback("127.0.0.1:0"), port)),
          serve(limits, no_store(), listener, receivers, stop), states(limits.kept) {
        engine = std::thread([this, lock_path, shape, bounds, limits] {
            try {
                const Dsv41PfMakeLock lock(lock_path);
                Dsv41PfServeMark mark{false};
                const auto pack_homes = [&](uint32_t, uint32_t from, uint32_t end) {
                    const uint32_t start = from - from % uint32_t(shape.grain);
                    return end > start ? npf_part_homes(end - start, 256u, dsv41_pf_serve_homes) : 0u;
                };
                const auto pack_make = [&](const std::vector<Dsv41PfPacked> &packed) {
                    std::vector<uint32_t> homes;
                    for (const Dsv41PfPacked &one : packed) {
                        made(*one.ids, one.session, one.from, bounds.forks, *one.make);
                        homes.push_back(one.homes);
                    }
                    const std::lock_guard held(mutex);
                    packs.push_back(homes);
                };
                const Dsv41PfPacker packer{pack_homes, pack_make};
                dsv41_pf_serve_loop(
                    serve, lock, mark, shape, bounds, limits.kept, limits.asks, stop,
                    [&](const std::vector<uint32_t> &ids, uint32_t session, uint32_t from, Dsv41PfMake &make) {
                        made(ids, session, from, bounds.forks, make);
                    },
                    [&](uint32_t to, uint32_t of, uint32_t most) {
                        return dsv41_pf_session_fork(states, to, of, most);
                    },
                    bounds.pack_most > 1u ? packer : Dsv41PfPacker{}, states);
                serve.end(NpfServeOutcome::stopping);
            } catch (const std::exception &error) {
                failed = error.what();
                serve.end(NpfServeOutcome::failed);
            }
        });
    }
    static NpfReplayLimits no_store() {
        NpfReplayLimits store{};
        store.places = 1u;
        return store;
    }
    void made(const std::vector<uint32_t> &ids, uint32_t session, uint32_t from, uint32_t forks, Dsv41PfMake &make) {
        Dsv41PfSession &of = states.at(session);
        if (from != (of.state ? uint32_t(of.state->tokens.size()) - 1u : 0u)) {
            throw std::runtime_error("a turn from " + std::to_string(from) +
                                     " positions is not behind the state its session holds");
        }
        ++makes;
        const auto held = [](const uint16_t *row) { return row != nullptr; };
        image_rows = make.image_rows ? uint32_t(std::ranges::count_if(*make.image_rows, held)) : 0u;
        waits = gate == from;
        waits_from = gate == from ? from : UINT32_MAX;
        while (gate == from) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        waits = false;
        waits_from = UINT32_MAX;
        for (Dsv41PfMakeStage stage : {Dsv41PfMakeStage::laid, Dsv41PfMakeStage::ended, Dsv41PfMakeStage::read}) {
            make.at(stage);
        }
        std::vector<Dsv41PfFork> kept = from == 0u ? std::vector<Dsv41PfFork>{} : std::move(of.forks);
        of = {dsv41_handoff_made_state(uint32_t(ids.size()) - 1u, 5u), false, std::move(kept),
              from == 0u ? 0u : of.shared};
        of.state->tokens = ids;
        dsv41_pf_fork_keep(of, forks);
        make.made = &*of.state;
    }
    // Stops and waits for the run's end.
    void finish() {
        stop = 1;
        engine.join();
    }
    ~Dsv41PfServeTested() {
        if (engine.joinable()) {
            finish();
        }
        close(listener);
    }
};

// The test's part on a prompt that continues no session and shares its first ids with others of its tenant's, over
// the test's own helpers. Every launch of a cold prompt leaves a kept end, so a conversation that shares ids inside
// another's first prompt is begun from the last launch's end within them. Of several sessions the prompt is begun
// from the one whose kept end is the last, not the one it shares the most ids with. Its rows for --cold-rows are
// those past that end. It does not stay behind a request in the make whose next turn ends past the ids they share,
// and it is begun from that request's session between its turns, behind the last turn that ends within them.
template<typename Require, typename PromptOf, typename Await, typename Ask, typename AskAlone, typename MadeFrom>
void dsv41_prefill_serve_test_shared(const std::string &under, const std::vector<NpfServeReceiver> &alone,
                                     const Require &require, const PromptOf &prompt_of, const Await &await,
                                     const Ask &ask, const AskAlone &ask_alone, const MadeFrom &made_from) {
    constexpr uint32_t most = uint32_t(dsv41_pf_make_most) - 1u;
    const Dsv41PfServeShape pipeline = dsv41_pf_serve_pipeline();
    const uint32_t step = uint32_t(dsv41_pf_prompt_tokens()), longest = most + 6u * step;
    const uint64_t room = 8u * dsv41_pf_serve_whole(longest, 32u);
    const NpfServeLimits limits{4u, 3u, 8192u, 5000u, 4u, 0u};
    // A prompt of `count` ids whose first `shared` are `of`'s and whose next is not.
    const auto parted = [&](const std::vector<int32_t> &of, uint32_t shared, uint32_t count) {
        std::vector<int32_t> ids = prompt_of(count);
        std::copy(of.begin(), of.begin() + shared, ids.begin());
        ids[shared] = of[shared] + 1;
        return ids;
    };
    // A session's prompt with a step's rows more.
    const auto grown = [&](std::vector<int32_t> ids) {
        const std::vector<int32_t> more = prompt_of(step);
        ids.insert(ids.end(), more.begin(), more.end());
        return ids;
    };
    {
        Dsv41PfServeTested served(under + "/lock-shared1", limits, alone, pipeline, {32u, 0u, 0u, room, SIZE_MAX});
        const std::vector<int32_t> first = prompt_of(longest + 1u);
        require(made_from(ask_alone(served, 1u, first), 0u, longest), "a conversation's first prompt is not made");
        require(made_from(ask_alone(served, 2u, parted(first, most + 2u * step + 300u, most + 4u * step + 1u)),
                          most + 2u * step, most + 4u * step),
                "a conversation that shares ids inside another's first prompt is not begun from the end of the last "
                "launch within them");
        served.finish();
        require(served.failed.empty(), "a server of two conversations of one opening did not run to its stop");
    }
    {
        // Three kept ends a session: the first conversation's are thinned to 1,024, 4,096 and 4,864, the second's,
        // begun from 1,024 and parted at 2,900, are 1,024, 2,560 and 3,000.
        Dsv41PfServeTested served(under + "/lock-shared2", limits, alone, pipeline, {3u, 0u, 0u, room, SIZE_MAX});
        const std::vector<int32_t> first = prompt_of(most + 5u * step + 1u), second = parted(first, 2900u, 3001u);
        require(made_from(ask_alone(served, 1u, first), 0u, most + 5u * step) &&
                    made_from(ask_alone(served, 2u, second), most, 3000u),
                "two conversations of one opening are not made, the second from the first's first kept end");
        require(made_from(ask_alone(served, 3u, parted(first, 2950u, 3601u)), most + 2u * step, 3600u),
                "a prompt is begun from the session it shares the most ids with and not from the one whose kept "
                "end within their shared ids is the last");
        served.finish();
        require(served.failed.empty(), "a server of three conversations of one opening did not run to its stop");
    }
    {
        // Four kept ends a session: the first conversation's are thinned to 1,024, 2,560, 4,096 and 4,864. The
        // second, begun from 2,560 and parted at 3,900, keeps 3,328 through its own thinning, and a third of the
        // same opening is begun from it.
        Dsv41PfServeTested served(under + "/lock-shared6", limits, alone, pipeline, {4u, 0u, 0u, room, SIZE_MAX});
        const std::vector<int32_t> first = prompt_of(most + 5u * step + 1u);
        require(made_from(ask_alone(served, 1u, first), 0u, most + 5u * step) &&
                    made_from(ask_alone(served, 2u, parted(first, 3900u, longest + 1u)), most + 2u * step, longest),
                "two conversations of one opening are not made, the second from the first's kept end within it");
        require(made_from(ask_alone(served, 3u, parted(first, 3800u, 4401u)), most + 3u * step, 4400u),
                "a session's last kept end within the positions it shared at its begin gave way as its ends were "
                "thinned");
        served.finish();
        require(served.failed.empty(), "a server of conversations of one opening past a session's kept ends did not "
                                       "run to its stop");
    }
    {
        // A session grown by turns to 4,864 positions keeps 1,024, 4,096 and 4,864: a prompt that shares 3,200 ids
        // with it has 3,176 rows past 1,024.
        Dsv41PfServeTested served(under + "/lock-shared3", limits, alone, pipeline, {3u, 0u, 3000u, room, SIZE_MAX});
        std::vector<int32_t> session = prompt_of(most + 2u * step + 1u);
        require(made_from(ask_alone(served, 1u, session), 0u, most + 2u * step), "a first prompt is not made");
        for (uint32_t turn = 2u; turn < 5u; ++turn) {
            session = grown(session);
            require(made_from(ask_alone(served, turn, session), most + turn * step, most + (turn + 1u) * step),
                    "a session's next turn is not made from its state");
        }
        const NpfAsked far = ask_alone(served, 5u, parted(session, 3200u, 4201u));
        require(far.answer.outcome == NpfServeOutcome::cold && far.status == npf_ask_cold && far.answer.held == most,
                "a prompt with more rows past the kept end it is begun from than --cold-rows is not answered cold "
                "with the kept end's positions held");
        require(made_from(ask_alone(served, 6u, parted(session, 4200u, 5001u)), most + 4u * step, 5000u),
                "a prompt within --cold-rows of a kept end is not begun from it");
        served.finish();
        require(served.failed.empty(), "a server with a bound on a prompt's cold rows did not run to its stop");
    }
    {
        // A request in the make from 1,024 whose next turn ends at 3,328: a prompt that shares 1,600 ids with it is
        // begun at once from 1,024, from that request's session, and made between its turns.
        Dsv41PfServeTested served(under + "/lock-shared4", limits, alone, pipeline, {32u, 0u, 0u, room, SIZE_MAX});
        const std::vector<int32_t> kept = prompt_of(most + 2u * step + 1u), lengthy = parted(kept, 1500u, longest + 1u),
                                   brief = parted(lengthy, 1600u, 2401u);
        require(made_from(ask_alone(served, 1u, kept), 0u, most + 2u * step), "a first prompt is not made");
        NpfAsked asked[2];
        std::atomic<bool> answered{false};
        served.gate = most + step;
        std::thread ahead([&] { asked[0] = ask(served, 2u, lengthy); });
        await([&] { return served.waits_from == most + step; }, "a long prompt's second turn is not begun");
        std::thread behind([&] {
            asked[1] = ask(served, 3u, brief);
            answered = true;
        });
        await([&] { return served.serve.held() == 2u; }, "a request behind a turn in the make is not held");
        served.gate = most + 2u * step;
        await([&] { return answered.load(); },
              "a prompt stays behind a request in the make whose next turn ends past the ids they share");
        await([&] { return served.waits_from == most + 2u * step && served.serve.held() == 1u; },
              "the request in the make is not still in it behind the prompt made between its turns");
        served.gate = UINT32_MAX;
        ahead.join();
        behind.join();
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        require(made_from(asked[1], most, 2400u) && made_from(asked[0], most, longest),
                "a prompt and the request in the make it shares ids with are not each begun from the kept end "
                "within those ids");
        served.finish();
        require(served.failed.empty(), "a server with a prompt made between a request's turns did not run to its stop");
    }
    {
        // A cold request in the make: a prompt that shares 3,000 ids with it stays out while that request's next
        // turn ends within them, and is begun from 2,560, that request's session's end, once its next ends at 3,328.
        Dsv41PfServeTested served(under + "/lock-shared5", limits, alone, pipeline, {32u, 0u, 0u, room, SIZE_MAX});
        const std::vector<int32_t> lengthy = prompt_of(longest + 1u), brief = parted(lengthy, 3000u, 3201u);
        NpfAsked asked[2];
        std::atomic<bool> answered{false};
        served.gate = most;
        std::thread ahead([&] { asked[0] = ask(served, 1u, lengthy); });
        await([&] { return served.waits_from == most; }, "a long prompt's second turn is not begun");
        std::thread behind([&] {
            asked[1] = ask(served, 2u, brief);
            answered = true;
        });
        await([&] { return served.serve.held() == 2u; }, "a request behind a turn in the make is not held");
        served.gate = most + step;
        await([&] { return served.waits_from == most + step; }, "a long prompt's third turn is not begun");
        require(!answered, "a prompt did not stay behind a request in the make whose next turn ends within the ids "
                           "they share");
        served.gate = most + 3u * step;
        await([&] { return answered.load(); },
              "a prompt stays behind a request in the make past the last of its turns that ends within the ids they "
              "share");
        await([&] { return served.waits_from == most + 3u * step && served.serve.held() == 1u; },
              "the request in the make is not still in it behind the prompt begun from its session");
        served.gate = UINT32_MAX;
        ahead.join();
        behind.join();
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        require(made_from(asked[1], most + 2u * step, 3200u) && made_from(asked[0], 0u, longest),
                "a prompt is not begun from the end a request in the make left within the ids they share, or that "
                "request is not made from position 0");
        require(made_from(ask_alone(served, 3u, lengthy), longest, longest),
                "a session a prompt was begun from between its turns does not hold its own state");
        served.finish();
        require(served.failed.empty(), "a server with a prompt begun from a session in the make did not run to its "
                                       "stop");
    }
    std::printf("dsv41 prefill serve test: a prompt that continues no session is begun from the last kept end of its "
                "tenant's sessions within the ids it shares, a cold prompt's launches' ends among them, its rows "
                "counted past that end; a session keeps the last end within the positions it shared at its begin; "
                "a prompt stays behind a request in the make only for the turns that end within "
                "the ids they share and is begun from that request's session between its turns\n");
}

// The test's part on the loop under a second engine's shape, over the test's own helpers and a far end of its own
// for a long prompt's state: a state ends on a floor of 16 positions, a floored state's (npf_inplace_make_floor of a
// lay with no upper lap, the test's; a lay with the model's upper laps differs in its floor alone, 4), a
// make from position 0 and a turn behind it are 8,192 rows at most, no request gives way, and a
// later request continues its tenant's session of 192 positions or more, its turn's rows from the state's end's
// last multiple of 64. A shape with a number unset, a make off the floor, a turn's grain off the floor, a request
// that gives way with no session continued or kept ends with none continued is refused. A prompt's ids past its
// last 16 positions are decode's tail, as the pipeline's past its last quad, and a prompt of 16 ids is short; one
// with an image word that no span holds is answered malformed, one whose image's rows end past its state's floor
// images, and one with them below it is made; a prompt of three makes runs to its end while one of fewer rows waits in
// the make, its makes cut at 8,192 and 16,384 positions; its tenant's same prompt again is its session's state as
// it stands; a prompt whose state ends 48 positions past a make's end is made in its two makes, and one that goes
// on from that state is a turn from it whose first make ends 8,192 rows past the state's end's last multiple of 64.
// One that goes on from a state with an image's row among its new rows is a turn from that state, made with its
// span's rows. A prompt that shares a chunk's end with a request in the make, its own state a fork's reach or more
// past it, stays behind that make and is begun from the end, which the in-place maker's session keeps; one that ends
// nearer does not. Under a second server whose sessions keep 3 ends, a prompt that parts from a long prompt of its
// tenant's past its first make's end, an image's words past that end, is begun from the end there and made with its
// span's rows in two makes.
template<typename Require, typename PromptOf, typename Await, typename MadeFrom>
void dsv41_prefill_serve_test_chunked(const std::string &under, const std::vector<unsigned char> &secret,
                                      const Require &require, const PromptOf &prompt_of, const Await &await,
                                      const MadeFrom &made_from) {
    constexpr Dsv41PfServeShape chunked = dsv41_pf_serve_in_place(0u);
    static_assert(chunked.floor == 16u && chunked.cold == 8192u && chunked.step == 8192u && chunked.images &&
                  chunked.continues && !chunked.gives_way && chunked.least == 192u && chunked.grain == 64u);
    constexpr Dsv41PfServeShape ringed = dsv41_pf_serve_in_place(npf_inplace_upper_laps);
    // A prompt of text: the shape makes images, so an end reads the ids past its floor.
    static constexpr int32_t texted[2031] = {};
    static_assert(ringed.floor == 4u && ringed.cold == chunked.cold && ringed.step == chunked.step &&
                  ringed.least == chunked.least && ringed.grain == chunked.grain &&
                  dsv41_pf_serve_end(texted, 2021u, ringed) == 2020u &&
                  dsv41_pf_serve_end(texted, 2031u, ringed) == 2028u && dsv41_pf_serve_end(texted, 4u, ringed) == 0u);
    const Dsv41PfServeShape pipeline = dsv41_pf_serve_pipeline();
    constexpr uint32_t tail = 9u, brief_end = 3u * 16u, long_end = 2u * 8192u + 2u * brief_end;
    // The in-place server's command line: every other flag with a value it takes, then without --at-once, with it
    // 0, without --laid, with it 0, and with both and a bound under a session's; then without --forks and with 2,
    // and without --fork-rows and with rows that are no whole homes' or more than a make's; then the pool's bytes.
    const auto commanded = [](const std::vector<std::string> &more,
                              const std::vector<std::string> &forks = {"--forks", "3", "--fork-rows", "256",
                                                                       "--fork-bytes", "4700160"}) {
        std::vector<std::string> words = {"tt-lab", "npf-inplace-serve", "--device"};
        words.insert(words.end(), forks.begin(), forks.end());
        for (const char *flag : {"--shares", "--heat", "--lock", "--listen", "--to", "--secret", "--limits"}) {
            words.insert(words.end(), {flag, "none"});
        }
        words.insert(words.end(), {"--backlog", "0", "--cold-rows", "0", "--connections", "4", "--asks", "2", "--ids",
                                   "16384", "--request-ms", "1000", "--sessions", "4", "--session-bytes", "1",
                                   "--chunk-ms", "1000", "--image-rows", "8"});
        words.insert(words.end(), more.begin(), more.end());
        return dsv41_pf_serve_commanded(npf_inplace_serve_main, words);
    };
    require(commanded({"--laid", "20"}) == npf_serve_usage &&
                commanded({"--at-once", "0", "--laid", "20"}) == npf_serve_usage &&
                commanded({"--at-once", "16"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--laid", "0"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--laid", "20"}) == npf_serve_failed,
            "the in-place server's command line without --at-once or --laid, or with either 0, is not refused as "
            "no command, or one with both and a bound under a session's is not refused by its number");
    const auto kept = [&](const char *forks, const char *rows,
                          const std::vector<std::string> &pool = {"--fork-bytes", "1073741824"}) {
        std::vector<std::string> ends = {"--forks", forks, "--fork-rows", rows};
        ends.insert(ends.end(), pool.begin(), pool.end());
        return commanded({"--at-once", "16", "--laid", "20"}, ends);
    };
    require(commanded({"--at-once", "16", "--laid", "20"}, {"--fork-rows", "256"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--laid", "20"}, {"--forks", "3"}) == npf_serve_usage &&
                kept("2", "256") == npf_serve_usage && kept("3", "0") == npf_serve_usage &&
                kept("3", "300") == npf_serve_usage && kept("3", "8448") == npf_serve_usage &&
                kept("0", "256", {}) == npf_serve_failed && kept("32", "768") == npf_serve_failed &&
                kept("3", "8192") == npf_serve_failed,
            "the in-place server's command line without --forks or --fork-rows, with 2 kept ends a session, or "
            "with rows between them that are no whole homes' or more than a make's, is not refused as no command, "
            "or one that keeps none, or ends 768 or 8,192 rows apart, is");
    // The pool's bytes: required with kept ends and refused without, by name, and the ends one make leaves or more;
    // its places are the bytes' whole ends, those the sessions' lists name at the most.
    constexpr uint64_t end_bytes = npf_inplace_end_bytes(npf_inplace_made_rings);
    static_assert(end_bytes == 1566720u);
    const auto pool_refused = [](const std::string &text, uint32_t forks, const char *named) {
        try {
            (void)npf_inplace_serve_fork_places(text, 4096u, forks, 768u);
        } catch (const std::invalid_argument &error) {
            return std::string(error.what()).find(named) != std::string::npos;
        }
        return false;
    };
    require(pool_refused("", 32u, "--fork-bytes is required with --forks 32") &&
                pool_refused("1073741824", 0u, "--fork-bytes is given with --forks 0") &&
                pool_refused(std::to_string(12u * end_bytes - 1u), 32u,
                             "--fork-bytes is 18800640 or more, the 12 ends one make leaves") &&
                pool_refused("many", 32u, "--fork-bytes `many` is no number") &&
                kept("32", "768", {}) == npf_serve_failed && kept("0", "256") == npf_serve_failed &&
                kept("3", "256", {"--fork-bytes", "4700160", "--fork-bytes", "4700160"}) == npf_serve_usage,
            "the in-place server's --fork-bytes missing with kept ends, given with none, under one make's ends or "
            "no number is not refused by name, or the flag given twice is a command");
    require(npf_inplace_serve_fork_places("", 4096u, 0u, 768u) == 0u &&
                npf_inplace_serve_fork_places(std::to_string(12u * end_bytes), 4096u, 32u, 768u) == 12u &&
                npf_inplace_serve_fork_places("34359738368", 4096u, 32u, 768u) == 21931u &&
                npf_inplace_serve_fork_places("1073741824", 16u, 32u, 768u) == 512u &&
                npf_inplace_serve_fork_places("4700160", 4u, 3u, 256u) == 3u,
            "the pool's places are not its bytes' whole ends of 1,566,720 B, or more than the sessions' lists name");
    require(commanded({"--at-once", "16", "--laid", "20", "--post-laps", "10", "--idle-laps", "8"}) ==
                    npf_serve_failed &&
                commanded({"--at-once", "16", "--laid", "20", "--post-laps", "0"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--laid", "20", "--post-laps", "21"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--laid", "20", "--idle-laps", "4"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--post-laps", "10"}) == npf_serve_usage,
            "the in-place server's command line with a test's two flags is refused as no command, or one with "
            "its laps of a post none or past a chunk's, idle laps off a whole 8, or such a flag in --laid's place "
            "is not");
    require(commanded({"--at-once", "16", "--laid", "20", "--pack-most", "4"}) == npf_serve_failed &&
                commanded({"--at-once", "16", "--laid", "20", "--pack-most", "1"}) == npf_serve_failed &&
                commanded({"--at-once", "16", "--laid", "20", "--pack-most", "0"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--laid", "20", "--pack-most", "8"}) == npf_serve_failed &&
                commanded({"--at-once", "16", "--laid", "20", "--pack-most", "9"}) == npf_serve_usage &&
                commanded({"--at-once", "16", "--laid", "20", "--pack-most", "4", "--pack-most", "4"}) ==
                    npf_serve_usage,
            "the in-place server's command line with --pack-most of 1 to 8 is refused as no command, or one with "
            "it 0, past 8 or given twice is not");
    const auto refused = [&](Dsv41PfServeShape shape, uint32_t forks) {
        try {
            dsv41_pf_serve_require(shape, forks);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    require(dsv41_pf_serve_stopped_line([](NpfServeOutcome outcome) { return uint64_t(outcome) + 1u; }) ==
                "dsv41 prefill serve: stopped: 1 attached, 2 refused, 10 failed, 7 full, 3 short, 15 cold, 4 long, "
                "14 capacity, 13 images, 8 spent, 5 unplaced, 6 keys, 9 stopping, 11 auth, 12 malformed, 16 left",
            "the server's stop line does not count every outcome by its name");
    Dsv41PfServeShape unset = chunked, off_floor = chunked, off_grain = chunked, apart = chunked;
    unset.least = 0u;
    off_floor.cold = 8200u;
    off_grain.grain = 40u;
    apart.continues = false;
    Dsv41PfServeShape gives = apart;
    gives.gives_way = true;
    require(!refused(chunked, 0u) && !refused(apart, 0u) && !refused(pipeline, 3u) && refused(unset, 0u) &&
                refused(off_floor, 0u) && refused(off_grain, 0u) && refused(gives, 0u) && refused(apart, 3u),
            "a shape the loop runs under is refused, or one with a number unset, a make or a turn's grain off the "
            "floor, a request that gives way with no session continued or kept ends with none continued is not");
    const auto turn_behind = [&](const std::vector<int32_t> &ids, size_t positions) {
        const std::vector<uint32_t> held(ids.begin(), ids.begin() + ptrdiff_t(positions + 1u));
        return dsv41_pf_serve_turn(ids.data(), ids.size(), held, chunked);
    };
    const std::vector<int32_t> turned = prompt_of(3u * 8192u + 1u);
    const auto turn_is = [&](size_t positions, size_t from, size_t to) {
        const Dsv41PfServeTurn turn = turn_behind(turned, positions);
        return turn.from == from && turn.positions == to;
    };
    require(turn_is(160u, 0u, 8192u) && turn_is(192u, 192u, 8384u) && turn_is(224u, 224u, 8384u) &&
                turn_is(2016u, 2016u, 10176u) && turn_is(8192u, 8192u, 16384u) && turn_is(16416u, 16416u, 24576u),
            "a prompt behind a state of under 192 positions is not made from position 0, or a turn behind a longer "
            "one does not end 8,192 rows past the state's end's last multiple of 64");
    std::vector<int32_t> worded(200u, 1);
    for (size_t count = 1u; count <= worded.size(); ++count) {
        require(dsv41_pf_serve_end(worded.data(), count, chunked) == (count - 1u) / 16u * 16u &&
                    dsv41_pf_serve_end(worded.data(), count, pipeline) == (count - 1u) / 4u * 4u,
                "a prompt of text does not end at the last multiple of its shape's floor before its last id");
    }
    worded[64] = -2;
    Dsv41PfServeShape text = chunked;
    text.images = false;
    require(dsv41_pf_serve_end(worded.data(), 66u, text) == 64u &&
                dsv41_pf_serve_end(worded.data(), 66u, chunked) == 64u &&
                dsv41_pf_serve_end(worded.data(), 66u, pipeline) == 65u &&
                dsv41_pf_serve_tail_words(worded.data(), 66u, 64u) == 1u &&
                dsv41_pf_serve_tail_words(worded.data(), 66u, 65u) == 0u &&
                dsv41_pf_serve_tail_words(worded.data(), 66u, 70u) == 0u,
            "a state ends off the floor behind an image word under a shape that makes no image or hands decode its "
            "tail rows, or does not under one that makes them in a part step, or a tail's words are miscounted");
    const std::vector<Dsv41PfServeAsk> begun = {{{}, 0u, 0u, long_end, {8192u, 16384u}}};
    require(dsv41_pf_serve_ahead_rows(begun, brief_end, chunked) == long_end - 8192u &&
                dsv41_pf_serve_ahead_rows(begun, brief_end, pipeline) == 0u,
            "the rows left of a request that runs to its end are not ahead of a request of fewer rows, or are where "
            "it gives way");
    // A prompt that shares a chunk's end with a request in the make stays behind that request's turn. The in-place
    // maker's session keeps that end whatever the rows between its ends (npf_inplace_fork_next), so behind the turn
    // the prompt is begun from it. Its own state ends a fork's reach or more past that end; a prompt that parts at the
    // same id and ends nearer stays for no such end and is begun from the last end that far before its own.
    std::vector<int32_t> parted(turned.begin(), turned.begin() + 10800);
    std::for_each(parted.begin() + 8500, parted.end(), [](int32_t &id) { id += 1; });
    const std::vector<int32_t> near(parted.begin(), parted.begin() + 8600);
    const NpfServeTaken making{0u, 0u, turned.data(), uint32_t(turned.size()), {}, 0u},
        staying{0u, 0u, parted.data(), uint32_t(parted.size()), {}, 0u},
        nearing{0u, 0u, near.data(), uint32_t(near.size()), {}, 0u};
    const size_t parted_end = dsv41_pf_serve_end(parted.data(), parted.size(), chunked),
                 near_end = dsv41_pf_serve_end(near.data(), near.size(), chunked);
    const std::vector<Dsv41PfServeAsk> in_first = {{making, 0u, 0u, 3u * 8192u, {0u, 8192u}}},
                                       in_second = {{making, 0u, 0u, 3u * 8192u, {8192u, 16384u}}};
    std::vector<Dsv41PfServeSession> tenant(1u);
    std::vector<Dsv41PfSession> made(1u);
    require(dsv41_pf_serve_ahead(staying, parted_end, chunked, 32u, in_first) == 8192u &&
                dsv41_pf_serve_waits(staying, chunked, 32u, tenant, made, in_first),
            "a prompt that shares 8,500 ids with a request whose next make ends at 8,192 positions does not stay "
            "behind that make for its end");
    tenant[0].held.assign(turned.begin(), turned.begin() + 8193);
    dsv41_pf_serve_hold(tenant[0]);
    made[0].state.emplace();
    npf_inplace_forks_keep(made[0], 32u, 0u, 8192u, 768u, 32u);
    require(dsv41_pf_serve_shared(staying, parted_end, chunked, tenant, made).positions == 8192u &&
                !dsv41_pf_serve_waits(staying, chunked, 32u, tenant, made, in_second),
            "behind a make that filled its chunk, its ends kept 768 rows apart, a prompt that stayed for the "
            "chunk's end is not begun from it, or stays on");
    require(dsv41_pf_serve_fork_most(8500u, 8192u + 2559u, chunked) == 10688u - npf_inplace_fork_reach &&
                dsv41_pf_serve_fork_most(8500u, 8192u + 2560u, chunked) == 10752u - npf_inplace_fork_reach &&
                dsv41_pf_serve_fork_most(8500u, npf_inplace_fork_reach, chunked) == 0u &&
                dsv41_pf_serve_fork_most(8500u, 8600u, pipeline) == 8500u &&
                dsv41_pf_serve_ahead(nearing, near_end, chunked, 32u, in_first) == 0u &&
                !dsv41_pf_serve_waits(nearing, chunked, 32u, tenant, made, in_first) &&
                dsv41_pf_serve_shared(nearing, near_end, chunked, tenant, made).positions == 5376u,
            "a prompt is begun from a kept end nearer its own state's end's last multiple of 64 positions than a "
            "fork's reach, or not from the last end that far before it, or stays for a nearer one");

    // A shared opening's ends: a session whose prompt shares 3,000 ids with another keeps ends at 2,816 and every
    // 512 positions before it, those on the steps' ends (2,304 and 768) marked, the rest kept besides, in its ends'
    // order; the opening asked once. One of 3,100 ids, its last home a step's end (3,072), marks that end. A chunk
    // past the opening keeps none for it; an opening of 9,100 ids is kept over the two chunks it lies in, asked
    // until the second. A prompt of 4,000 ids sharing the 3,000 is begun at the opening's end 1,280, the last its
    // reach allows (the steps' is 768), and one of 6,000 ids at 2,816.
    {
        const auto kept_of = [](const Dsv41PfSession &session, std::vector<uint32_t> &marked,
                                std::vector<uint32_t> &below) {
            std::vector<uint32_t> at;
            for (const Dsv41PfFork &fork : session.forks) {
                at.push_back(fork.positions);
                if (fork.opening) {
                    marked.push_back(fork.positions);
                }
                if (fork.below) {
                    below.push_back(fork.positions);
                }
            }
            return at;
        };
        std::vector<Dsv41PfSession> opened(1u);
        opened[0].state.emplace();
        opened[0].opening = 3000u;
        const uint64_t before = npf_openings().kept, marked_before = npf_openings().marked;
        npf_inplace_forks_keep(opened[0], 32u, 0u, 8192u, 768u, 32u);
        std::vector<uint32_t> marked, below;
        const std::vector<uint32_t> at = kept_of(opened[0], marked, below);
        require(std::ranges::is_sorted(at) &&
                    marked == std::vector<uint32_t>{256u, 768u, 1280u, 1792u, 2304u, 2816u} &&
                    below == std::vector<uint32_t>{256u, 768u, 1280u, 1792u, 2304u} && opened[0].opening == 0u &&
                    npf_openings().kept == before + 4u && npf_openings().marked == marked_before + 2u &&
                    at.size() == 15u,
                "a session whose prompt shares 3,000 ids keeps no marked ends at 2,816 and every 512 positions "
                "before it among its steps' ends, or out of order, or kept twice, or asks it again");
        std::vector<Dsv41PfSession> stepped(1u);
        stepped[0].state.emplace();
        stepped[0].opening = 3100u;
        npf_inplace_forks_keep(stepped[0], 32u, 0u, 8192u, 768u, 32u);
        std::vector<uint32_t> stepped_marked, stepped_below;
        const std::vector<uint32_t> stepped_at = kept_of(stepped[0], stepped_marked, stepped_below);
        require(stepped_at.size() == 15u && std::ranges::is_sorted(stepped_at) &&
                    stepped_marked == std::vector<uint32_t>{512u, 1024u, 1536u, 2048u, 2560u, 3072u} &&
                    stepped_below.size() == 5u,
                "an opening whose last home is a step's end (3,072) is kept twice, or that end is not marked");
        std::vector<Dsv41PfSession> later(1u);
        later[0].state.emplace();
        later[0].opening = 3000u;
        npf_inplace_forks_keep(later[0], 32u, 8192u, 16384u, 768u, 32u);
        require(std::ranges::none_of(later[0].forks, &Dsv41PfFork::opening) && later[0].opening == 0u,
                "a chunk past the opening keeps an end for it, or keeps asking");
        std::vector<Dsv41PfSession> spans(1u);
        spans[0].state.emplace();
        spans[0].opening = 9100u;
        npf_inplace_forks_keep(spans[0], 32u, 0u, 8192u, 768u, 32u);
        std::vector<uint32_t> first_marked, first_below;
        kept_of(spans[0], first_marked, first_below);
        const bool asks = spans[0].opening == 9100u;
        npf_inplace_forks_keep(spans[0], 32u, 8192u, 16384u, 768u, 32u);
        std::vector<uint32_t> both_marked, both_below;
        kept_of(spans[0], both_marked, both_below);
        require(first_marked == std::vector<uint32_t>{6400u, 6912u, 7424u, 7936u} && asks &&
                    both_marked == std::vector<uint32_t>{6400u, 6912u, 7424u, 7936u, 8448u, 8960u} &&
                    both_below.size() == 5u && spans[0].opening == 0u,
                "an opening of 9,100 ids is not kept over both chunks it lies in, or not asked until the second");
        // Begun from the opening's ends: the session of 3,000 ids' first, its state's ids those of the prompt.
        std::vector<int32_t> prompt(6000u);
        std::iota(prompt.begin(), prompt.end(), 1000);
        std::vector<Dsv41PfServeSession> tenant_of(1u);
        tenant_of[0].held.assign(prompt.begin(), prompt.begin() + 3000);
        tenant_of[0].held.resize(8193u, 7u);
        dsv41_pf_serve_hold(tenant_of[0]);
        const NpfServeTaken brief{0u, 0u, prompt.data(), 4000u, {}, 0u}, whole_one{0u, 0u, prompt.data(), 6000u, {}, 0u};
        const size_t brief_at = dsv41_pf_serve_end(prompt.data(), 4000u, chunked),
                     whole_at = dsv41_pf_serve_end(prompt.data(), 6000u, chunked);
        const uint32_t brief_reach = uint32_t(dsv41_pf_serve_fork_most(3000u, brief_at, chunked));
        require(dsv41_pf_serve_shared(brief, brief_at, chunked, tenant_of, opened).positions == 1280u &&
                    npf_inplace_opening_reached(3000u, brief_reach) == 1280u &&
                    dsv41_pf_serve_shared(whole_one, whole_at, chunked, tenant_of, opened).positions == 2816u &&
                    dsv41_pf_serve_shared(brief, brief_at, chunked, tenant_of, later).positions == 0u,
                "a prompt of 4,000 ids sharing an opening of 3,000 is not begun at its end 1,280, or one of 6,000 "
                "not at 2,816");
    }

    const uint64_t whole = dsv41_pf_serve_whole(long_end, 0u);
    const std::string limits_path = under + "/limits-chunked";
    std::ofstream(limits_path) << "states=4\npositions=32768\nviews_bytes=1024\nstate_bytes=" << whole + whole / 2u
                               << "\nframe_bytes=65536\nparts=4096\ncredit_bytes=268435456\nconnect_ms=2000\n"
                                  "hello_ms=2000\ngrant_ms=2000\nframe_ms=2000\nack_ms=5000\nidle_ms=2000\n";
    const Dsv41HandoffLimits handoff = dsv41_handoff_limits_file(limits_path);
    NpfServeTestFar far(handoff, secret, ""), picturing(handoff, secret, "", true);
    const auto loopback = [](uint16_t port) { return dsv41_handoff_loopback("127.0.0.1:" + std::to_string(port)); };
    const std::vector<NpfServeReceiver> alone = {{loopback(far.port), secret, handoff},
                                                 {loopback(picturing.port), secret, handoff}};
    Dsv41PfServeTested served(under + "/lock-chunked", {4u, 3u, long_end + 1u + tail, 5000u, 4u, 8u}, alone, chunked,
                              {0u, 0u, 0u, 4u * whole, SIZE_MAX});
    const auto ask = [&](uint64_t nonce, const std::vector<int32_t> &ids, const NpfServeSpans &spans = {}) {
        return npf_ask(loopback(served.port), loopback(far.port), secret, 0xD0u, nonce, ids.data(),
                       uint32_t(ids.size()), spans, 0u, 20000u, npf_ask_unwatched);
    };
    const auto ask_alone = [&](uint64_t nonce, const std::vector<int32_t> &ids, const NpfServeSpans &spans = {}) {
        const NpfAsked asked = ask(nonce, ids, spans);
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        return asked;
    };
    const std::vector<int32_t> lengthy = prompt_of(long_end + 1u + tail), brief = prompt_of(brief_end + 1u + tail);
    require(made_from(ask_alone(1u, brief), 0u, brief_end),
            "a prompt's state does not end at its last multiple of 16 positions, the ids past it decode's");
    const NpfAsked under_floor = ask_alone(2u, prompt_of(16u));
    require(under_floor.answer.outcome == NpfServeOutcome::short_prompt && under_floor.status == npf_ask_ids,
            "a prompt of no 16 positions before its last id is not answered short");
    std::vector<int32_t> stray = brief;
    stray[5] = -2;
    const NpfAsked wordless = ask_alone(3u, stray);
    require(wordless.answer.outcome == NpfServeOutcome::malformed && wordless.status == npf_ask_failed,
            "a prompt with an image word that no span of its request holds is not answered malformed");
    // An image's span of 4 rows, and the brief prompt with its words from a position on.
    const Dsv41ImageSpan span{dsv41_image_span_magic, 1u, 1u, dsv41_image_span_rows(1u, 1u), {}, {}};
    std::vector<unsigned char> span_bytes(sizeof(span) + span.rows * dsv41_image_row_bytes);
    std::memcpy(span_bytes.data(), &span, sizeof(span));
    const NpfServeSpans spans{1u, span_bytes.data(), span_bytes.size()};
    const auto pictured = [&](uint32_t from) {
        std::vector<int32_t> ids = brief;
        for (uint32_t i = 0; i < span.rows; ++i) {
            ids[from + i] = dsv41_image_word(span, i);
        }
        return ids;
    };
    const NpfAsked past_floor = ask_alone(9u, pictured(brief_end + 2u), spans);
    require(past_floor.answer.outcome == NpfServeOutcome::images && past_floor.status == npf_ask_ids,
            "a prompt with four image words past its state's floor, more than decode's tail takes, is not answered "
            "images");
    const uint32_t before = served.makes;
    require(before == 1u, "a prompt answered short, malformed or images was made");
    NpfAsked asked[2];
    std::atomic<bool> answered{false};
    served.gate = 8192u;
    std::thread ahead([&] { asked[0] = ask(4u, lengthy); });
    await([&] { return served.waits_from == 8192u; }, "a long prompt's second make does not begin at 8,192 positions");
    std::thread behind([&] {
        asked[1] = ask(5u, brief);
        answered = true;
    });
    await([&] { return served.serve.held() == 2u; }, "a request behind a make is not held");
    served.gate = 16384u;
    await([&] { return served.waits_from == 16384u; }, "a long prompt's third make does not begin at 16,384 positions");
    require(served.makes == before + 3u && !answered,
            "a request with a make behind it gave way to one of fewer rows before its end");
    served.gate = UINT32_MAX;
    ahead.join();
    behind.join();
    await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
    require(made_from(asked[0], 0u, long_end) && made_from(asked[1], 0u, brief_end) && served.makes == before + 4u,
            "a prompt of three makes and the one that waited behind it are not each made from position 0");
    const uint32_t after_repeat = before + (dsv41_pf_exact_loans() ? 4u : 5u);
    require(made_from(ask_alone(6u, lengthy), long_end, long_end) && served.makes == after_repeat,
            "a tenant's same prompt again is not its session's state as it stands");
    std::vector<int32_t> grown = prompt_of(8192u + 48u + 1u + tail);
    require(made_from(ask_alone(7u, grown), 0u, 8192u + 48u) && served.makes == after_repeat + 2u,
            "a prompt whose state ends fewer than the window's positions past a make's end is not made in its two "
            "makes to that end");
    const std::vector<int32_t> more = prompt_of(8192u + 16u);
    grown.insert(grown.end(), more.begin(), more.end());
    served.gate = 16384u;
    std::thread returning([&] { asked[0] = ask(8u, grown); });
    await([&] { return served.waits_from == 16384u; },
          "a turn behind a state that ends 48 positions past a multiple of 64 does not end 8,192 rows past that "
          "multiple");
    served.gate = UINT32_MAX;
    returning.join();
    await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
    require(made_from(asked[0], 8192u + 48u, 2u * 8192u + 64u) && served.makes == after_repeat + 4u,
            "a prompt that goes on from its tenant's session's state is not a turn from that state in two makes");
    // That prompt with more ids, to the most the server takes, an image's words among them: a turn behind its
    // session's state of 16,448 positions, made with its span's rows. The test's far end's rooms take no image word:
    // the state is made and refused there.
    constexpr uint32_t held_end = 2u * 8192u + 64u;
    std::vector<int32_t> turned_image = grown;
    turned_image.resize(lengthy.size(), 1);
    for (uint32_t i = 0; i < span.rows; ++i) {
        turned_image[held_end + 2u + i] = dsv41_image_word(span, i);
    }
    served.gate = held_end;
    std::thread in_turn_asked([&] { asked[0] = ask(11u, turned_image, spans); });
    await([&] { return served.waits_from == held_end; },
          "a prompt that goes on from its session's state with an image's row among its new rows is not a turn from "
          "that state");
    served.gate = UINT32_MAX;
    in_turn_asked.join();
    await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
    const uint16_t row = 0;
    std::vector<const uint16_t *> rows(64u);
    rows[5] = &row;
    require(asked[0].answer.outcome == NpfServeOutcome::refused && served.makes == after_repeat + 5u &&
                served.image_rows == span.rows && dsv41_pf_serve_pictured_from(rows, 5u) &&
                !dsv41_pf_serve_pictured_from(rows, 6u) && !dsv41_pf_serve_pictured_from({}, 0u),
            "a prompt that goes on from its session's state with an image's row among its new rows is not made in "
            "one make with its span's rows, or an image's row before a state's end is taken for one past it");
    const NpfAsked image = ask_alone(10u, pictured(5u), spans);
    require(image.answer.outcome == NpfServeOutcome::refused && served.makes == after_repeat + 6u &&
                served.image_rows == span.rows,
            "a prompt with an image below its state's floor is not made with its span's rows");
    // An image whose last three words lie past the floor, its step's token one: its first row is made, and its state
    // goes with the three as its tail rows, which rooms that take images attach (its step's token a word) and
    // rooms that take none refuse.
    const std::vector<int32_t> straddling = pictured(brief_end - 1u);
    const NpfAsked tailed = npf_ask(loopback(served.port), loopback(picturing.port), secret, 0xD0u, 7u,
                                    straddling.data(), uint32_t(straddling.size()), spans, 0u, 20000u,
                                    npf_ask_unwatched);
    await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
    const NpfAsked untailed = ask_alone(7u, straddling, spans);
    require(tailed.answer.outcome == NpfServeOutcome::attached && tailed.answer.h == brief_end &&
                tailed.answer.tail == tail && untailed.answer.outcome == NpfServeOutcome::refused &&
                untailed.answer.handoff == uint32_t(Dsv41HandoffError::not_attached) &&
                served.makes == after_repeat + 8u && served.image_rows == 1u,
            "a prompt with three image words past its state's floor is not made to the floor with its row below it "
            "and attached with its tail rows where rooms take images, or is attached where they take none");
    served.finish();
    require(served.failed.empty(), "a server under a second engine's shape did not run to its stop");
    // A prompt begun from a kept end with an image's row past it. The long prompt's three makes leave its session
    // the ends at 8,192, 16,384 and 16,480 positions; a prompt of its tenant's that parts from it at an image's words
    // at 9,000 positions is begun from the last end within the ids they share, at 8,192, and the image's rows are
    // among those of its first make from there.
    constexpr uint32_t kept_end = 8192u, image_at = 9000u;
    std::vector<int32_t> forked_image = lengthy;
    for (uint32_t i = 0; i < span.rows; ++i) {
        forked_image[image_at + i] = dsv41_image_word(span, i);
    }
    const size_t forked_end = dsv41_pf_serve_end(forked_image.data(), forked_image.size(), chunked);
    require(forked_end == long_end && dsv41_pf_serve_fork_most(image_at, forked_end, chunked) == image_at,
            "the prompt begun from a kept end with an image past it does not reach the ids it shares");
    NpfServeTestFar keeps_far(handoff, secret, "");
    const std::vector<NpfServeReceiver> keeps_alone = {{loopback(keeps_far.port), secret, handoff}};
    Dsv41PfServeTested keeps(under + "/lock-chunked-kept", {4u, 3u, long_end + 1u + tail, 5000u, 4u, 8u},
                             keeps_alone, chunked, {3u, 0u, 0u, 16u * whole, SIZE_MAX});
    const auto ask_keeps = [&](uint64_t nonce, const std::vector<int32_t> &ids, const NpfServeSpans &with = {}) {
        return npf_ask(loopback(keeps.port), loopback(keeps_far.port), secret, 0xD0u, nonce, ids.data(),
                       uint32_t(ids.size()), with, 0u, 20000u, npf_ask_unwatched);
    };
    require(made_from(ask_keeps(1u, lengthy), 0u, long_end) && keeps.makes == 3u,
            "a long prompt under a server whose sessions keep ends is not made in its three makes");
    await([&] { return keeps.serve.held() == 0u; }, "a request answered is still held");
    keeps.gate = kept_end;
    std::thread forked_asked([&] { asked[1] = ask_keeps(2u, forked_image, spans); });
    await([&] { return keeps.waits_from == kept_end; },
          "a prompt that parts from a long prompt past its first make's end, with an image's words past that end, is "
          "not begun from the kept end at 8,192 positions");
    keeps.gate = UINT32_MAX;
    forked_asked.join();
    await([&] { return keeps.serve.held() == 0u; }, "a request answered is still held");
    require(asked[1].answer.outcome == NpfServeOutcome::refused && keeps.makes == 3u + 2u &&
                keeps.image_rows == span.rows,
            "a prompt begun from a kept end with an image's row past it is not made in two makes with its span's "
            "rows");
    keeps.finish();
    require(keeps.failed.empty(), "a server whose sessions keep ends did not run to its stop");
    std::printf("dsv41 prefill serve test: under a shape of a floor of 16 positions and makes of 8,192 rows, with no "
                "request giving way, a session of 192 positions or more continued: a state ends at its "
                "prompt's last multiple of 16 positions; a prompt with an image word and no span is answered "
                "malformed, one with four image words past its state's floor images, one with them below it is "
                "made with its span's rows, and one with three past it is made to the floor and attached with them "
                "as its tail rows where rooms take images; a prompt of "
                "%u positions is made in three makes to its end while one of %u waits in the make; its tenant's "
                "same prompt again is its session's state as it stands; a prompt whose state ends 48 positions past "
                "a make's end is made in two makes, and one that goes on from it is a turn from that state, its "
                "first make to position 16,384; one that goes on from a state with an image's row among its new rows "
                "is a turn from it made with its span's rows, and one begun from a kept end with an image's row past "
                "it is made from that end with them\n",
                long_end, brief_end);
}

// The test's part on makes of several (turn packing), over the test's own helpers, under the in-place maker's shape
// with no upper lap. The choice first (dsv41_pf_serve_packed), on requests in the make alone: the make takes the
// request with the fewest positions left, and with --pack-most past 1 the others that pack with the fewest left
// first while their homes fit, up to the most, the last taking the chunk's homes past its own; a request with a turn
// made, one whose next turn is not its last, one with an image, one of a home's rows or fewer and a turn of that many
// rows on the chips takes part in none, nor one whose end's ring would land on its own first home (npf_part_homes), and
// a make whose first request packs with none is that request's alone, as one whose first does not pack. Then a server
// of the test with --pack-most 4: behind a long prompt that runs to its end, four of five cold prompts waiting are made
// in one make, the shortest first, the fifth alone; behind them turns of two of those conversations are made in one
// make from their sessions' states, a turn of 96 rows on the chips alone, and an image's prompt alone; every request's
// state is attached as made alone, and its session's next turn is made from it, the image's prompt's with a second
// image among its new rows alone.
template<typename Require, typename PromptOf, typename Await, typename MadeFrom>
void dsv41_prefill_serve_test_packed(const std::string &under, const std::vector<unsigned char> &secret,
                                     const Require &require, const PromptOf &prompt_of, const Await &await,
                                     const MadeFrom &made_from) {
    constexpr Dsv41PfServeShape chunked = dsv41_pf_serve_in_place(0u);
    // A request in the make of `from` to `end` positions, its next turn from `turned` to `to`, and its image rows: one
    // a position past its state's start, among its new rows.
    const auto asked = [](size_t from, size_t end, size_t turned, size_t to, bool pictured = false) {
        static const uint16_t row = 0;
        Dsv41PfServeAsk ask{{}, 0u, from, end, {turned, to}};
        ask.image_rows.assign(pictured ? end + 1u : 0u, nullptr);
        if (pictured) {
            ask.image_rows[from + 1u] = &row;
        }
        return ask;
    };
    const auto cold = [&](size_t end) { return asked(0u, end, 0u, end); };
    const auto homes = [](const Dsv41PfServeAsk &ask) {
        const size_t start = ask.turn.from - ask.turn.from % chunked.grain;
        return npf_part_homes(uint32_t(ask.turn.positions - start), 256u, dsv41_pf_serve_homes);
    };
    using Parts = std::vector<Dsv41PfServePart>;
    const auto narrow = [](const Dsv41PfServeAsk &ask) {
        return npf_part_homes(uint32_t(ask.end), 128u, dsv41_pf_serve_homes);
    };
    const std::vector<Dsv41PfServeAsk> ready = {cold(672), cold(732), cold(836), cold(836),
                                               cold(876), cold(948), cold(1104), cold(1352)};
    const auto blocked = [&](const Dsv41PfServeAsk &ask) { return ask.end == 948 ? 0u : narrow(ask); };
    require(dsv41_pf_serve_packed(ready, 0u, 4u, homes, narrow) ==
                    Parts{{0u, 0u, 3u}, {2u, 3u, 4u}, {3u, 7u, 4u}, {6u, 11u, 21u}} &&
                dsv41_pf_serve_packed(ready, 0u, 4u, homes, blocked) ==
                    dsv41_pf_serve_packed(ready, 0u, 4u, homes),
            "two resident narrow packs failed to preserve the lead or moved a constrained donor");
    // Eight 448-row edits require 2 homes each at 256 and 4 each at 128.
    std::vector<Dsv41PfServeAsk> short_edits;
    for (size_t i = 0; i < 9; ++i) short_edits.push_back(cold(448u));
    require(dsv41_pf_serve_packed(short_edits, 8u, 8u, narrow) ==
                Parts{{8u, 0u, 4u}, {0u, 4u, 4u}, {1u, 8u, 4u}, {2u, 12u, 4u},
                      {3u, 16u, 4u}, {4u, 20u, 4u}, {5u, 24u, 4u}, {6u, 28u, 4u}} &&
            dsv41_pf_serve_packed(short_edits, 8u, 4u, homes) ==
                Parts{{8u, 0u, 2u}, {0u, 2u, 2u}, {1u, 4u, 2u}, {2u, 6u, 26u}},
            "a short pack lost its lead, exceeded its cap or left uncovered homes");
    const std::vector<Dsv41PfServeAsk> five = {cold(4992u), cold(448u), cold(992u), cold(1984u), cold(2992u)};
    require(dsv41_pf_serve_packed(five, 1u, 4u, homes) ==
                    Parts{{1u, 0u, 2u}, {2u, 2u, 4u}, {3u, 6u, 8u}, {4u, 14u, 18u}} &&
                dsv41_pf_serve_packed(five, 1u, 3u, homes) == Parts{{1u, 0u, 2u}, {2u, 2u, 4u}, {3u, 6u, 26u}} &&
                dsv41_pf_serve_packed(five, 1u, 1u, homes).empty() &&
                dsv41_pf_serve_packed(five, 0u, 4u, homes) == Parts{{0u, 0u, 20u}, {1u, 20u, 2u}, {2u, 22u, 10u}},
            "a make of several is not its first request and the others with the fewest positions left whose homes "
            "fit, up to the most, the last taking the chunk's homes past its own, or one of a most of 1 is");
    // Turns behind held states: 4,096 to 6,000 positions takes 8 homes, 1,856 to 3,500 7 and 3,000 to 7,144 17 (from
    // 2,944); a turn of 200 rows behind 4,096 takes one home and one of 368 behind 1,008 two (416 rows from 960): a
    // turn's homes are its rows on the chips (npf_part_homes).
    const std::vector<Dsv41PfServeAsk> turns = {asked(4096u, 6000u, 4096u, 6000u), asked(1856u, 3500u, 1856u, 3500u),
                                                asked(3000u, 7144u, 3000u, 7144u), asked(4096u, 4296u, 4096u, 4296u),
                                                asked(1008u, 1376u, 1008u, 1376u)};
    require(dsv41_pf_serve_packed(turns, 1u, 4u, homes) == Parts{{1u, 0u, 7u}, {4u, 7u, 2u}, {0u, 9u, 23u}} &&
                dsv41_pf_serve_packed(turns, 3u, 4u, homes).empty(),
            "turns behind held states do not pack by their homes from their states' ends' last multiples of 64, or a "
            "turn of one home's rows on the chips is not made alone");
    // A turn with an image's row among its new rows takes part in none, as a cold prompt with one does.
    std::vector<Dsv41PfServeAsk> pictured_turns = turns;
    pictured_turns[0] = asked(4096u, 6000u, 4096u, 6000u, true);
    require(dsv41_pf_serve_packed(pictured_turns, 0u, 4u, homes).empty() &&
                dsv41_pf_serve_packed(pictured_turns, 1u, 4u, homes) ==
                    Parts{{1u, 0u, 7u}, {4u, 7u, 2u}, {2u, 9u, 23u}},
            "a turn with an image's row among its new rows took part in a make of several");
    // A request with a turn made, one whose turn is not its last, one with an image and one of a home's rows take
    // part in none: the first packs with none, and a first that does not pack is made alone.
    const std::vector<Dsv41PfServeAsk> others = {cold(1024u), asked(0u, 16384u, 8192u, 16384u),
                                                 asked(0u, 16384u, 0u, 8192u), asked(0u, 2048u, 0u, 2048u, true),
                                                 cold(256u)};
    std::vector<Dsv41PfServeAsk> with_one = others;
    with_one.push_back(cold(512u));
    require(dsv41_pf_serve_packed(others, 0u, 4u, homes).empty() &&
                dsv41_pf_serve_packed(with_one, 1u, 4u, homes).empty() &&
                dsv41_pf_serve_packed(with_one, 3u, 4u, homes).empty() &&
                dsv41_pf_serve_packed(with_one, 0u, 4u, homes) == Parts{{0u, 0u, 4u}, {5u, 4u, 28u}},
            "a request with a turn made, a turn not its last, an image or a home's rows took part in a make of "
            "several, or a make whose first request packs with none is not that request's alone");

    const std::string limits_path = under + "/limits-packed";
    std::ofstream(limits_path) << "states=8\npositions=32768\nviews_bytes=1024\nstate_bytes=268435456\n"
                                  "frame_bytes=65536\nparts=4096\ncredit_bytes=268435456\nconnect_ms=2000\n"
                                  "hello_ms=2000\ngrant_ms=2000\nframe_ms=2000\nack_ms=5000\nidle_ms=2000\n";
    const Dsv41HandoffLimits handoff = dsv41_handoff_limits_file(limits_path);
    NpfServeTestFar far(handoff, secret, "");
    const auto loopback = [](uint16_t port) { return dsv41_handoff_loopback("127.0.0.1:" + std::to_string(port)); };
    const std::vector<NpfServeReceiver> alone = {{loopback(far.port), secret, handoff}};
    constexpr uint32_t long_end = 3u * 8192u, tail = 5u;
    const uint64_t whole = dsv41_pf_serve_whole(long_end, 0u);
    Dsv41PfServeBounds bounds{0u, 0u, 0u, 16u * whole, SIZE_MAX};
    bounds.pack_most = 4u;
    Dsv41PfServeTested served(under + "/lock-packed", {8u, 7u, long_end + 1u + tail, 20000u, 8u, 8u}, alone, chunked,
                              bounds);
    const auto ask = [&](uint64_t nonce, const std::vector<int32_t> &ids, const NpfServeSpans &spans = {}) {
        return npf_ask(loopback(served.port), loopback(far.port), secret, 0xD0u + nonce, nonce, ids.data(),
                       uint32_t(ids.size()), spans, 0u, 20000u, npf_ask_unwatched);
    };
    // Behind a long prompt held in the make at its second make, the prompts of `waiting` (each its nonce and ids, and
    // spans) are held, then made: their answers.
    const auto behind = [&](const std::vector<std::pair<uint64_t, std::vector<int32_t>>> &waiting,
                            const NpfServeSpans &spans = {}) {
        std::vector<NpfAsked> answers(waiting.size());
        NpfAsked first;
        served.gate = 8192u;
        std::thread ahead([&] { first = ask(8u, prompt_of(long_end + 1u + tail)); });
        await([&] { return served.waits_from == 8192u; }, "a long prompt's second make does not begin");
        std::vector<std::thread> threads;
        for (size_t n = 0; n < waiting.size(); ++n) {
            threads.emplace_back([&, n] {
                answers[n] = ask(waiting[n].first, waiting[n].second, waiting[n].first == 7u ? spans : NpfServeSpans{});
            });
        }
        await([&] { return served.serve.held() == waiting.size() + 1u; }, "requests behind a make are not held");
        served.gate = UINT32_MAX;
        ahead.join();
        for (std::thread &thread : threads) {
            thread.join();
        }
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        require(made_from(first, 0u, long_end), "a long prompt held in the make is not made from position 0");
        return answers;
    };
    const auto packs = [&] {
        const std::lock_guard held(served.mutex);
        return served.packs;
    };
    std::vector<int32_t> a = prompt_of(1000u), b = prompt_of(2000u), c = prompt_of(3000u), d = prompt_of(460u),
                         e = prompt_of(5000u);
    const std::vector<NpfAsked> first = behind({{1u, a}, {2u, b}, {3u, c}, {4u, d}, {5u, e}});
    require(made_from(first[0], 0u, 992u) && made_from(first[1], 0u, 1984u) && made_from(first[2], 0u, 2992u) &&
                made_from(first[3], 0u, 448u) && made_from(first[4], 0u, 4992u),
            "cold prompts made in a make of several are not each attached from position 0 to their ends");
    require(packs() == std::vector<std::vector<uint32_t>>{{2u, 4u, 8u, 18u}} && served.makes == 3u + 5u,
            "behind a long prompt four of five cold prompts are not made in one make, the shortest first and the "
            "last taking the chunk's homes past its own, and the fifth alone");
    // Turns: a's of 600 ids more (992 to 1,584, 624 rows from 960) and b's of 2,000 (1,984 to 3,984), in one make; d's
    // of 100 (448 to 544, 96 rows) alone, and an image's prompt alone.
    const auto grown = [&](std::vector<int32_t> ids, uint32_t more) {
        const std::vector<int32_t> added = prompt_of(more);
        ids.insert(ids.end(), added.begin(), added.end());
        return ids;
    };
    a = grown(a, 600u);
    b = grown(b, 2000u);
    d = grown(d, 100u);
    const Dsv41ImageSpan span{dsv41_image_span_magic, 1u, 1u, dsv41_image_span_rows(1u, 1u), {}, {}};
    std::vector<unsigned char> span_bytes(sizeof(span) + span.rows * dsv41_image_row_bytes);
    std::memcpy(span_bytes.data(), &span, sizeof(span));
    std::vector<int32_t> pictured = prompt_of(1201u);
    for (uint32_t i = 0; i < span.rows; ++i) {
        pictured[5u + i] = dsv41_image_word(span, i);
    }
    const uint32_t made_before = served.makes;
    const std::vector<NpfAsked> second =
        behind({{1u, a}, {2u, b}, {4u, d}, {7u, pictured}}, {1u, span_bytes.data(), span_bytes.size()});
    require(made_from(second[0], 992u, 1584u) && made_from(second[1], 1984u, 3984u) &&
                made_from(second[2], 448u, 544u) && second[3].answer.outcome == NpfServeOutcome::refused,
            "turns made in a make of several are not each attached from their sessions' states, a short turn is not "
            "made, or an image's prompt is not made");
    require(packs() == std::vector<std::vector<uint32_t>>{{2u, 4u, 8u, 18u}, {3u, 29u}} &&
                served.makes == made_before + 3u + 4u && served.image_rows == span.rows,
            "turns of two conversations are not made in one make, or a turn of 96 rows on the chips or an image's "
            "prompt is not made alone");
    // The image's prompt's next turn brings a second image, its words among the turn's new rows (1,200 to 1,792, 640
    // rows from 1,152): its spans are the two images' in their order, and it is made alone behind the make of two.
    Dsv41ImageSpan second_span = span;
    second_span.hash[0] = 1u;
    std::vector<unsigned char> two_bytes = span_bytes;
    two_bytes.resize(2u * span_bytes.size());
    std::memcpy(two_bytes.data() + span_bytes.size(), &second_span, sizeof(second_span));
    std::vector<int32_t> pictured_more = grown(pictured, 600u);
    for (uint32_t i = 0; i < second_span.rows; ++i) {
        pictured_more[1250u + i] = dsv41_image_word(second_span, i);
    }
    const uint32_t third_before = served.makes;
    const std::vector<NpfAsked> third =
        behind({{1u, grown(a, 400u)}, {3u, grown(c, 900u)}, {7u, pictured_more}},
               {2u, two_bytes.data(), two_bytes.size()});
    require(made_from(third[0], 1584u, 1984u) && made_from(third[1], 2992u, 3888u) &&
                packs().back() == std::vector<uint32_t>{2u, 30u},
            "a session's next turn behind a make of several is not made from the state it made");
    require(third[2].answer.outcome == NpfServeOutcome::refused && served.makes == third_before + 3u + 3u &&
                served.image_rows == 2u * span.rows && packs().size() == 3u,
            "a turn with a second image among its new rows is not made alone with both images' rows");
    served.finish();
    require(served.failed.empty(), "a server of makes of several did not run to its stop");
    std::printf("dsv41 prefill serve test: with --pack-most 4 a make is the request with the fewest positions left and "
                "the others that pack with the fewest left first while their homes fit, the last taking the chunk's "
                "homes past its own; a request with a turn made, a turn not its last, an image or one home's rows is "
                "made alone; cold prompts and turns made in one make are each attached as made alone, and their "
                "sessions' next turns are made from their states, a turn with an image among its new rows alone\n");
}

// tt-lab dsv41-prefill-serve --test: the sessions' bytes on the host. A made state's and a kept end's counted bytes
// are their lists' (dsv41_pf_session_bytes_at), and a list's room past its entries is counted. A turn with no row
// past its session's state is that state under the turn's own step token (dsv41_pf_session_stands), a session begun
// from a kept end too. Sessions give way the one used longest ago first, never one a request in the make holds,
// until the bound is met or none is left.
// --session-bytes is a number, a session of one launch's or more, and the command line without it is no command.
// Then servers of the test (Dsv41PfServeTested) in front of a far end on loopback, asked by the client's own call:
// under a bound of two sessions a third conversation takes the place of the one used longest ago, which is made
// from position 0 when it returns while the one used since is its state as it stands; with a long prompt in the
// make, the oldest session, another's state gives way and never its own, and a prompt that would not fit beside the
// make's is refused as full; a prompt whose own state passes the bound is answered capacity, and the server serves
// on behind it. Then the in-place maker's sessions' kept ends (npf_inplace_session_test).
// The lookups of the sessions by their blocks' hashes (dsv41_pf_serve_session, dsv41_pf_serve_shared) against
// those that read every id, over sessions drawn at random: tenants with openings of their own, conversations on
// them and branches of those parted inside a block and on its edge, kept ends, busy sessions and sessions with no
// state, and prompts that continue, part from, repeat, cut short or share nothing with them; then two hashes met by
// chance, blocks that do not follow their ids, a tenant's ids under another's key, and sessions given way.
template<typename Require> void dsv41_prefill_serve_test_blocks(const Require &require) {
    std::mt19937_64 drawn(20261203u);
    const auto below = [&](size_t n) { return n == 0u ? size_t(0) : size_t(drawn() % n); };
    const auto ids_of = [&](size_t count) {
        std::vector<uint32_t> ids(count);
        for (uint32_t &id : ids) {
            id = 3u + uint32_t(below(120000u));
        }
        return ids;
    };
    const auto equal = [](const Dsv41PfServeShared &a, const Dsv41PfServeShared &b) {
        return a.session == b.session && a.ids == b.ids && a.positions == b.positions;
    };
    size_t begun = 0, continued = 0, prompts = 0;
    for (const auto &[count, asked, shape] : {std::tuple{size_t(1024), size_t(400), dsv41_pf_serve_in_place(0u)},
                                              std::tuple{size_t(1024), size_t(150), dsv41_pf_serve_pipeline()},
                                              std::tuple{size_t(4096), size_t(40), dsv41_pf_serve_in_place(0u)}}) {
        constexpr uint64_t keys[3] = {11u, 12u, 13u};
        std::vector<std::vector<uint32_t>> openings;
        for (const size_t length : {300u, 2048u, 6000u, 255u, 256u, 1023u}) {
            openings.push_back(ids_of(length));
        }
        std::vector<Dsv41PfServeSession> sessions(count);
        std::vector<Dsv41PfSession> states(count);
        for (size_t s = 0; s < count; ++s) {
            Dsv41PfServeSession &session = sessions[s];
            session.key = keys[below(3u)];
            session.used = drawn();
            session.busy = below(10u) == 0u;
            if (below(12u) != 0u) {
                const bool branch = s > 0u && below(3u) == 0u;
                const Dsv41PfServeSession &from = sessions[below(s == 0u ? 1u : s)];
                if (branch && !from.held.empty()) {
                    // a branch of an earlier session: its tenant's, parted on a block's edge or inside one.
                    const size_t part = below(3u) == 0u
                                            ? below(from.held.size() / dsv41_pf_serve_block + 1u) * dsv41_pf_serve_block
                                            : below(from.held.size());
                    session.key = from.key;
                    session.held.assign(from.held.begin(),
                                        from.held.begin() + ptrdiff_t(std::min(part, from.held.size())));
                } else {
                    session.held = openings[below(openings.size())];
                }
                const std::vector<uint32_t> more = ids_of(below(4000u));
                session.held.insert(session.held.end(), more.begin(), more.end());
            }
            dsv41_pf_serve_hold(session);
            session.bytes = session.held.size() + 1u;
            if (!session.held.empty() && below(4u) != 0u) {
                states[s].state = Dsv41UserState{};
                for (size_t f = 0, forks = below(5u); f < forks; ++f) {
                    states[s].forks.push_back({uint32_t(below(session.held.size() / 64u + 1u) * 64u)});
                }
            }
        }
        prompts += asked;
        for (size_t a = 0; a < asked; ++a) {
            const Dsv41PfServeSession &like = sessions[below(count)];
            std::vector<uint32_t> prompt;
            uint64_t key = like.key;
            switch (below(7u)) {
                case 0: // its session's next turn
                    prompt = like.held;
                    break;
                case 1: // parted from a session inside a block or on its edge
                    prompt.assign(like.held.begin(), like.held.begin() + ptrdiff_t(below(like.held.size() + 1u)));
                    break;
                case 2: // an opening and a new conversation
                    prompt = openings[below(openings.size())];
                    break;
                case 3: // cut short of the session's ids
                    prompt.assign(like.held.begin(), like.held.begin() + ptrdiff_t(like.held.size() / 2u));
                    break;
                case 4: // nothing shared
                    break;
                case 5: // a session's ids under another tenant's key
                    prompt = like.held;
                    key = like.key == keys[0] ? keys[1] : keys[0];
                    break;
                default: // shared ids to a block's edge and about it
                    prompt.assign(like.held.begin(),
                                  like.held.begin() +
                                      ptrdiff_t(std::min(like.held.size(),
                                                         dsv41_pf_serve_block * (1u + below(8u)) + below(3u) - 1u)));
                    break;
            }
            const std::vector<uint32_t> more = ids_of(1u + below(9000u));
            prompt.insert(prompt.end(), more.begin(), more.end());
            const std::vector<int32_t> ids(prompt.begin(), prompt.end());
            const NpfServeTaken taken{uint32_t(a), key, ids.data(), uint32_t(ids.size()), {}, 0u};
            const size_t end = dsv41_pf_serve_end(taken.ids, taken.count, shape);
            std::vector<uint64_t> blocks;
            dsv41_pf_serve_blocks(taken.key, taken.ids, taken.count, blocks);
            const Dsv41PfServeShared shared = dsv41_pf_serve_shared(taken, blocks, end, shape, sessions, states);
            const size_t at = dsv41_pf_serve_session(taken, blocks, sessions, shape);
            require(equal(shared, dsv41_pf_serve_shared_read(taken, end, shape, sessions, states)) &&
                        at == dsv41_pf_serve_session_read(taken, sessions, shape),
                    "a prompt's kept end or session found by the blocks' hashes is not the one read whole");
            begun += shared.positions != 0u;
            continued += dsv41_pf_serve_owns(taken, sessions[at], shape) &&
                         dsv41_pf_serve_behind(taken.ids, taken.count, sessions[at].held, shape) != 0u;
        }
        // Sessions given way: their blocks go with their ids.
        dsv41_pf_serve_fit(sessions, states, 0u);
        for (const Dsv41PfServeSession &session : sessions) {
            require(session.busy || (session.held.empty() && session.blocks.empty()),
                    "a session given way kept its blocks' hashes");
        }
    }
    {
        // Two hashes met by chance, and blocks that do not follow their ids: the session picked is read whole.
        const Dsv41PfServeShape shape = dsv41_pf_serve_in_place(0u);
        std::vector<uint32_t> held = ids_of(9000u), other = held;
        other[100] += 1u;
        std::vector<Dsv41PfServeSession> sessions(3);
        std::vector<Dsv41PfSession> states(3);
        for (size_t s = 0; s < sessions.size(); ++s) {
            sessions[s].key = 7u;
            sessions[s].held = s == 0u ? other : held;
            dsv41_pf_serve_hold(sessions[s]);
            states[s].state = Dsv41UserState{};
            states[s].forks = {{768u}, {4096u}};
        }
        sessions[1].held.resize(5000u);
        dsv41_pf_serve_hold(sessions[1]);
        std::vector<uint32_t> prompt = held;
        prompt.push_back(5u);
        const std::vector<int32_t> ids(prompt.begin(), prompt.end());
        const NpfServeTaken taken{1u, 7u, ids.data(), uint32_t(ids.size()), {}, 0u};
        const size_t end = dsv41_pf_serve_end(taken.ids, taken.count, shape);
        std::vector<uint64_t> blocks;
        dsv41_pf_serve_blocks(taken.key, taken.ids, taken.count, blocks);
        sessions[0].blocks =
            std::vector<uint64_t>(blocks.begin(), blocks.begin() + ptrdiff_t(sessions[0].blocks.size()));
        sessions[2].blocks.pop_back();
        require(dsv41_pf_serve_shares_blocked(taken.ids, taken.count, blocks, sessions[0]) > 100u &&
                    equal(dsv41_pf_serve_shared(taken, blocks, end, shape, sessions, states),
                          dsv41_pf_serve_shared_read(taken, end, shape, sessions, states)) &&
                    dsv41_pf_serve_session(taken, blocks, sessions, shape) ==
                        dsv41_pf_serve_session_read(taken, sessions, shape) &&
                    dsv41_pf_serve_shares_blocked(taken.ids, taken.count, blocks, sessions[2]) == held.size(),
                "two blocks' hashes met by chance, or blocks that do not follow their ids, changed a lookup");
        sessions[0].blocks.assign(sessions[0].blocks.size(), 0u);
        sessions[0].held = held;
        dsv41_pf_serve_hold(sessions[0]);
        const NpfServeTaken elsewhere{2u, 8u, ids.data(), uint32_t(ids.size()), {}, 0u};
        std::vector<uint64_t> others;
        dsv41_pf_serve_blocks(elsewhere.key, elsewhere.ids, elsewhere.count, others);
        require(others.size() == blocks.size() && others[0] != blocks[0] &&
                    dsv41_pf_serve_shared(elsewhere, others, end, shape, sessions, states).ids == 0u,
                "a prompt shares ids with another tenant's session");
        for (const size_t shared : {255u, 256u, 257u, 511u, 512u, 513u}) {
            std::vector<uint32_t> parted = held;
            parted[shared] += 1u;
            const std::vector<int32_t> part_ids(parted.begin(), parted.end());
            const NpfServeTaken part{3u, 7u, part_ids.data(), uint32_t(part_ids.size()), {}, 0u};
            std::vector<uint64_t> part_blocks;
            dsv41_pf_serve_blocks(part.key, part.ids, part.count, part_blocks);
            require(dsv41_pf_serve_shares_blocked(part.ids, part.count, part_blocks, sessions[0]) == shared,
                    "a prompt parted about a block's edge shares other than its ids by the blocks' hashes");
        }
    }
    std::printf("dsv41 prefill serve test: the sessions found by their blocks' hashes are those read whole for %zu "
                "prompts over random sessions of three tenants (1,024 and 4,096; %zu prompts begun from a kept end, "
                "%zu a session's turns), past two hashes met by chance and blocks that do not follow their ids\n",
                prompts, begun, continued);
}

// The store's diagnostics (dsv41_pf_serve_entered, dsv41_pf_serve_gone, dsv41_pf_serve_tell) on sessions of their
// own: a prompt's kinds; sessions given way for bytes and for --sessions, each counted with its idle seconds and
// leaving a ghost; a prompt that holds a ghost's blocks is evicted, the positions it lost counted and the ghost
// gone, and one of another tenant's or parted inside the ghost's first block holds none; the ghosts held to their
// most, the oldest first to go; and the line a minute's counts, which begin again behind it.
template<typename Require> void dsv41_prefill_serve_test_store(const Require &require) {
    using enum Dsv41PfServeKind;
    require(dsv41_pf_serve_kind(900u, 768u, 4000u, 5000u) == own &&
                dsv41_pf_serve_kind(0u, 768u, 4000u, 5000u) == evicted &&
                dsv41_pf_serve_kind(0u, 768u, 4000u, 768u) == kept && dsv41_pf_serve_kind(0u, 0u, 256u, 0u) == prefix &&
                dsv41_pf_serve_kind(0u, 0u, 255u, 0u) == fresh && dsv41_pf_serve_kind(0u, 0u, 0u, 300u) == evicted,
            "a prompt's kind is not by its session's state, a ghost past its kept end, its kept end, its shared "
            "ids and none, in that order");
    std::mt19937 drawn(20261204u);
    const auto ids_of = [&](size_t count) {
        std::vector<uint32_t> ids(count);
        for (uint32_t &id : ids) {
            id = 3u + uint32_t(drawn() % 120000u);
        }
        return ids;
    };
    const auto prompt_blocks = [](uint64_t key, const std::vector<int32_t> &ids) {
        std::vector<uint64_t> blocks;
        dsv41_pf_serve_blocks(key, ids.data(), ids.size(), blocks);
        return blocks;
    };
    const auto past = [&](const std::vector<uint32_t> &held, size_t more) {
        std::vector<int32_t> ids(held.begin(), held.end());
        for (const uint32_t id : ids_of(more)) {
            ids.push_back(int32_t(id));
        }
        return ids;
    };
    const Dsv41PfServeShape shape = dsv41_pf_serve_in_place(0u);
    dsv41_pf_serve_store_begun();
    Dsv41PfServeStore &store = dsv41_pf_serve_store();
    std::vector<Dsv41PfServeSession> sessions(3);
    std::vector<Dsv41PfSession> states(3);
    const double now = dsv41_pf_serve_now();
    for (size_t s = 0; s < sessions.size(); ++s) {
        sessions[s].key = 7u;
        sessions[s].held = ids_of(1000u + 700u * s);
        dsv41_pf_serve_hold(sessions[s]);
        sessions[s].used = s + 1u;
        sessions[s].bytes = 10u;
        sessions[s].first = now - 100.0;
        sessions[s].last = now - 10.0 * double(s + 1u);
        sessions[s].requests = 2u;
        states[s].state = Dsv41UserState{};
        states[s].forks = {{512u}};
    }
    const std::vector<uint32_t> first = sessions[0].held, second = sessions[1].held;
    // Session 0, used longest ago, gives way for bytes.
    dsv41_pf_serve_fit(sessions, states, 25u);
    require(store.gave[1] == 1u && store.gave[0] == 0u && store.idle.size() == 1u && store.idle[0] >= 10.0 &&
                store.ghosts.size() == 1u && sessions[0].held.empty(),
            "a session given way for bytes is not counted with its idle seconds, or leaves no ghost");
    // A prompt past session 0's ids holds its ghost; another tenant's, or one parted inside the first block, none.
    const std::vector<int32_t> returning = past(first, 600u);
    std::vector<int32_t> parted = returning;
    parted[100] += 1;
    const std::optional<std::pair<uint64_t, Dsv41PfServeGhost>> ghost =
        dsv41_pf_serve_ghost(prompt_blocks(7u, returning));
    require(ghost && ghost->second.positions == first.size() - 1u && ghost->second.bytes &&
                !dsv41_pf_serve_ghost(prompt_blocks(8u, returning)) && !dsv41_pf_serve_ghost(prompt_blocks(7u, parted)),
            "a prompt past a session given way does not hold its ghost, or another tenant's or a parted one does");
    // It enters as session 0's place: evicted, and the ghost goes; session 1's, given way for --sessions, leaves one.
    const NpfServeTaken back{1u, 7u, returning.data(), uint32_t(returning.size()), {}, 0u};
    const size_t end = dsv41_pf_serve_end(back.ids, back.count, shape);
    dsv41_pf_serve_entered(back, prompt_blocks(7u, returning), end, 0u, {}, 0u, sessions, states[0]);
    require(store.kinds[size_t(evicted)] == 1u && store.lost == first.size() - 1u && store.ghosts.empty() &&
                store.ago.size() == 1u && store.positions == end && store.behind == 0u && sessions[0].requests == 1u &&
                store.gave[0] == 0u,
            "a prompt that holds a ghost is not evicted with the positions it lost, or its ghost stays, or an empty "
            "session it takes gave way");
    const std::vector<int32_t> other = past(ids_of(300u), 10u);
    const NpfServeTaken fresh_one{2u, 7u, other.data(), uint32_t(other.size()), {}, 0u};
    dsv41_pf_serve_entered(fresh_one, prompt_blocks(7u, other),
                           dsv41_pf_serve_end(fresh_one.ids, fresh_one.count, shape), 0u, {}, 1u, sessions, states[1]);
    const std::vector<int32_t> again = past(second, 300u);
    require(store.gave[0] == 1u && store.kinds[size_t(fresh)] == 1u && store.ghosts.size() == 1u &&
                dsv41_pf_serve_ghost(prompt_blocks(7u, again)) && !dsv41_pf_serve_ghost(prompt_blocks(7u, other)),
            "a session taken by a prompt that continues none does not give way for --sessions with a ghost");
    const NpfServeTaken turn{3u, 7u, again.data(), uint32_t(again.size()), {}, 0u};
    dsv41_pf_serve_entered(turn, prompt_blocks(7u, again), dsv41_pf_serve_end(turn.ids, turn.count, shape), 1600u, {},
                           2u, sessions, states[2]);
    require(store.kinds[size_t(own)] == 1u && store.ghosts.size() == 1u && sessions[2].requests == 3u &&
                store.behind == 1600u,
            "a turn from its session's state is not counted as its own, or took a ghost, or began its session again");
    // A conversation whose end is written again (served traffic's: a turn's last ids before the generation prompt's
    // after it): its prompt holds the ghost's whole blocks and parts from its ids past them. It is no evicted one, as
    // no store of the session's state would have made it a turn; it is counted parted and the ghost stays.
    std::vector<int32_t> retold = past(second, 300u);
    retold[second.size() - 3u] += 1;
    sessions[1].held.clear();
    const NpfServeTaken told{4u, 7u, retold.data(), uint32_t(retold.size()), {}, 0u};
    dsv41_pf_serve_entered(told, prompt_blocks(7u, retold), dsv41_pf_serve_end(told.ids, told.count, shape), 0u, {},
                           1u, sessions, states[1]);
    require(dsv41_pf_serve_ghost(prompt_blocks(7u, retold)) && store.kinds[size_t(evicted)] == 1u &&
                store.parted == 1u && store.kinds[size_t(fresh)] == 2u && store.ghosts.size() == 1u,
            "a prompt that parts from a ghost past its whole blocks is counted evicted, or not parted, or took the "
            "ghost");
    // The ghosts are held to their most.
    Dsv41PfServeSession many{};
    for (size_t g = 0; g < dsv41_pf_serve_ghosts_most + 10u; ++g) {
        many.held.assign(dsv41_pf_serve_block, uint32_t(g));
        many.blocks = {uint64_t(g) * 0x9e3779b97f4a7c15ull + 1u};
        dsv41_pf_serve_haunt(many, false, now);
    }
    const uint64_t newest = uint64_t(dsv41_pf_serve_ghosts_most + 9u) * 0x9e3779b97f4a7c15ull + 1u;
    require(store.ghosts.size() == dsv41_pf_serve_ghosts_most && store.order.size() == dsv41_pf_serve_ghosts_most &&
                !dsv41_pf_serve_ghost({1u}) && dsv41_pf_serve_ghost({newest}),
            "the ghosts pass their most, or the oldest is not the first to go");
    dsv41_pf_serve_tell(sessions, 25u, 0.0);
    require(store.gave[0] == 0u && store.gave[1] == 0u && store.kinds[size_t(evicted)] == 0u && store.idle.empty() &&
                store.lost == 0u && store.parted == 0u && store.ghosts.size() == dsv41_pf_serve_ghosts_most,
            "the line a minute's counts do not begin again behind it, or the ghosts went with them");
    std::printf("dsv41 prefill serve test: the store's diagnostics count sessions given way for bytes and for "
                "--sessions, prompts by kind, ghosts' evictions and their bound\n");
}

// The store's SSD tier (Dsv41PfSsd) on states of the device's shape, under `under`: a state given way comes back
// byte for byte, found by its tenant's prompt past it and by no other tenant's, no parted prompt and none whose
// state ends before it; from the writer's queue as from the file; the ring gives way oldest first past its bytes;
// a record whose bytes changed on the file is a miss; a state past the queue's bytes, or of fewer positions than a
// turn continues, is dropped and counted; and a tier opened again holds nothing of the one before.
template<typename Require> void dsv41_prefill_serve_test_ssd(const Require &require, const std::string &under) {
    const std::string dir = under + "/ssd";
    std::filesystem::create_directories(dir);
    std::mt19937 drawn(20261204u);
    const auto session_of = [&](uint32_t positions) {
        Dsv41PfSession session{dsv41_handoff_made_state(positions, 3u + positions % 7u), false, {}, 123u};
        for (uint32_t &id : session.state->tokens) {
            id = 3u + uint32_t(drawn() % 120000u);
        }
        for (std::vector<uint8_t> &window : session.state->windows) {
            for (uint8_t &byte : window) {
                byte = uint8_t(drawn());
            }
        }
        session.engine.resize(1000u + positions % 97u);
        for (uint8_t &byte : session.engine) {
            byte = uint8_t(drawn());
        }
        return session;
    };
    const auto prompt_past = [&](const Dsv41PfSession &session, size_t more) {
        std::vector<int32_t> ids(session.state->tokens.begin(), session.state->tokens.end() - 1);
        for (size_t i = 0; i <= more; ++i) {
            ids.push_back(int32_t(3u + drawn() % 120000u));
        }
        return ids;
    };
    const auto blocks_of = [](uint64_t key, const std::vector<int32_t> &ids) {
        std::vector<uint64_t> blocks;
        dsv41_pf_serve_blocks(key, ids.data(), ids.size(), blocks);
        return blocks;
    };
    const auto find = [&](uint64_t key, const std::vector<int32_t> &ids) {
        return dsv41_pf_ssd_find(key, ids.data(), ids.size(), blocks_of(key, ids), ids.size() - 1u);
    };
    const auto same = [](const Dsv41PfSession &kept, const Dsv41PfSsdPayload &back) {
        const Dsv41UserState &a = *kept.state, &b = back.state;
        return a.tokens == b.tokens && a.sources == b.sources && a.windows == b.windows && a.entries == b.entries &&
               a.keys == b.keys && a.rings == b.rings && a.drafter == b.drafter && a.stands == b.stands &&
               kept.engine == back.engine && kept.shared == back.shared;
    };
    const auto idle = [&] {
        for (int i = 0; i < 20000 && !dsv41_pf_ssd_idle(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return dsv41_pf_ssd_idle();
    };
    Dsv41PfSsd &tier = dsv41_pf_ssd();
    const uint32_t positions = 2048u;
    const uint64_t record = dsv41_pf_session_bytes(session_of(positions)) + 2u * dsv41_pf_ssd_page;
    dsv41_pf_ssd_open(dir, 4u * record, 0u, 256u, 16u);
    // A state given way comes back from the file byte for byte, found by its prompt and no other.
    Dsv41PfSession one = session_of(positions);
    const Dsv41PfSession kept_one = one;
    dsv41_pf_ssd_spill(7u, one);
    require(!one.state && one.engine.empty() && idle(), "a state given to the SSD tier stays its session's");
    const std::vector<int32_t> returning = prompt_past(kept_one, 300u);
    std::vector<int32_t> parted = returning;
    parted[100] += 1;
    const std::vector<int32_t> shorter(returning.begin(), returning.begin() + ptrdiff_t(positions) - 16);
    const auto found = find(7u, returning);
    require(found && found->second == positions && !find(8u, returning) && !find(7u, parted) &&
                !find(7u, shorter),
            "the SSD tier's record is not found by its tenant's prompt past it, or is by another tenant's, a parted "
            "prompt or one whose state ends before it");
    std::optional<Dsv41PfSsdPayload> back = dsv41_pf_ssd_take(found->first);
    require(back && same(kept_one, *back) && back->key == 7u && !find(7u, returning) && tier.counts.read == 1u,
            "a state the SSD tier gives back from its file is not the one given, or the tier holds it still");
    // From the writer's queue, before it is written.
    {
        const std::lock_guard lock(tier.mutex);
        tier.held_writer = true;
    }
    Dsv41PfSession two = session_of(positions + 64u);
    const Dsv41PfSession kept_two = two;
    dsv41_pf_ssd_spill(7u, two);
    const auto queued = find(7u, prompt_past(kept_two, 10u));
    back = queued ? dsv41_pf_ssd_take(queued->first) : std::nullopt;
    require(back && same(kept_two, *back) && tier.counts.from_queue == 1u && tier.queue.empty(),
            "a state the writer has not written yet is not given back from its queue");
    // Past the queue's bytes a state is dropped, and one of fewer positions than a turn continues is no record.
    tier.queue_cap = 1u;
    Dsv41PfSession three = session_of(positions);
    const Dsv41PfSession kept_three = three;
    dsv41_pf_ssd_spill(7u, three);
    Dsv41PfSession small = session_of(128u);
    dsv41_pf_ssd_spill(7u, small);
    require(tier.counts.dropped == 1u && tier.counts.unfit == 1u && !find(7u, prompt_past(kept_three, 10u)) &&
                tier.records.empty(),
            "a state past the SSD tier's queue, or one no turn continues, is not dropped and counted");
    {
        const std::lock_guard lock(tier.mutex);
        tier.queue_cap = dsv41_pf_ssd_queue_bytes;
        tier.held_writer = false;
    }
    tier.wake.notify_all();
    // The ring gives way oldest first: of six records, four bytes' room, the first two are gone.
    std::vector<Dsv41PfSession> kept;
    for (uint32_t n = 0; n < 6u; ++n) {
        Dsv41PfSession each = session_of(positions);
        kept.push_back(each);
        dsv41_pf_ssd_spill(9u, each);
        require(idle(), "the SSD tier's writer does not write its queue");
    }
    require(!find(9u, prompt_past(kept[0], 10u)) && !find(9u, prompt_past(kept[1], 10u)) &&
                find(9u, prompt_past(kept[5], 10u)) && tier.counts.overwritten >= 2u && tier.held_bytes <= tier.cap,
            "past its bytes the SSD tier's ring does not give way oldest first");
    // A record whose bytes changed on the file is a miss, counted.
    const auto last = find(9u, prompt_past(kept[5], 10u));
    {
        const std::lock_guard lock(tier.mutex);
        Dsv41PfSsdBuffer junk(dsv41_pf_ssd_page);
        std::memset(junk.data, 0x5a, junk.size);
        const Dsv41PfSsdRecord &r = tier.records.at(last->first);
        require(pwrite(tier.fd, junk.data, junk.size, off_t(r.offset + dsv41_pf_ssd_page)) == ssize_t(junk.size),
                "the test's write to the SSD tier's file fails");
    }
    require(!dsv41_pf_ssd_take(last->first) && tier.counts.failed == 1u,
            "a record whose bytes changed on the SSD tier's file is given back");
    const std::string told = dsv41_pf_ssd_told(60.0);
    require(told.find("; ssd: ") == 0u && tier.counts.read == 0u,
            "the SSD tier's part of the store's line is not told, or its counts do not begin again");
    // Opened again, the tier holds nothing of the one before: its file was the process's and is gone.
    const auto fifth = find(9u, prompt_past(kept[4], 10u));
    dsv41_pf_ssd_close();
    require(!find(9u, prompt_past(kept[4], 10u)), "a closed SSD tier finds a record");
    dsv41_pf_ssd_open(dir, 4u * record, 0u, 256u, 16u);
    require(fifth && !find(9u, prompt_past(kept[4], 10u)) && std::filesystem::is_empty(dir),
            "an SSD tier opened again holds a record of the one before, or its file is named under its directory");
    dsv41_pf_ssd_close();
    std::filesystem::remove_all(under);
    std::printf("dsv41 prefill serve test: the SSD tier gives a state back byte for byte, from its file and from its "
                "queue, to its tenant's prompt past it alone; its ring gives way oldest first; a changed record, a "
                "full queue and an unfit state are misses, counted; and a tier opened again holds nothing\n");
}

void dsv41_prefill_serve_test() {
    const auto require = [](bool holds, const char *what) {
        if (!holds) {
            std::fprintf(stderr, "dsv41 prefill serve test: %s\n", what);
            throw std::runtime_error(std::string("dsv41 prefill serve test: ") + what);
        }
    };
    dsv41_prefill_serve_test_blocks(require);
    dsv41_prefill_serve_test_store(require);
    dsv41_prefill_serve_test_ssd(require, "/tmp/tt-lab-dsv41-prefill-serve-ssd." + std::to_string(getpid()));
    constexpr uint32_t forks = 3u, most = uint32_t(dsv41_pf_make_most) - 1u, end = most + 4u;
    for (const uint32_t positions : {most, most + 5u, 4u * most}) {
        const Dsv41PfSession session{dsv41_handoff_made_state(positions, 3u), false, {}};
        require(dsv41_pf_session_bytes(session) == dsv41_pf_session_bytes_at(positions, 0u),
                "a made state's counted bytes are not its lists' at its positions");
    }
    {
        Dsv41PfSession session{dsv41_handoff_made_state(most, 3u), false, {}};
        dsv41_pf_fork_keep(session, forks);
        require(session.forks.size() == 1u && dsv41_pf_session_bytes(session) == dsv41_pf_session_bytes_at(most, 1u),
                "a kept end's counted bytes are not a state's rings'");
        std::vector<uint8_t> &entries = session.state->entries.at(0);
        entries.reserve(entries.size() + 4096u);
        require(dsv41_pf_session_bytes(session) >= dsv41_pf_session_bytes_at(most, 1u) + 4096u,
                "a list's room past its entries is not counted");
    }
    {
        Dsv41PfSession session{dsv41_handoff_made_state(most, 3u), false, {}};
        const std::vector<uint32_t> held = session.state->tokens;
        std::vector<uint32_t> alike = held, longer = held;
        alike.back() = held.back() + 1u;
        longer.push_back(held.back());
        require(!dsv41_pf_session_stands(session, longer, most) && session.state->tokens == held,
                "a turn with a row to make is taken for its session's state as it stands, or moved the state's ids");
        require(dsv41_pf_session_stands(session, held, most) && session.state->tokens == held,
                "a session's same prompt again is not its state as it stands");
        require(dsv41_pf_session_stands(session, alike, most) && session.state->tokens == alike,
                "a prompt unlike its session's in the step's token alone is handed the session's token, not its own");
        Dsv41PfSession none{};
        require(!dsv41_pf_session_stands(none, alike, most), "a session with no state stands for a prompt");
        std::vector<Dsv41PfSession> begun{{dsv41_handoff_made_state(most, 3u), false, {}}, {}};
        dsv41_pf_fork_keep(begun[0], forks);
        require(dsv41_pf_session_fork(begun, 1u, 0u, most) == most && dsv41_pf_session_stands(begun[1], alike, most) &&
                    begun[1].state->tokens == alike,
                "a session begun from a kept end is not its state under the step token of a turn with no row to make");
    }
    {
        std::vector<Dsv41PfServeSession> sessions(4);
        std::vector<Dsv41PfSession> states(4);
        constexpr uint64_t used[4] = {4u, 1u, 3u, 2u};
        for (size_t s = 0; s < sessions.size(); ++s) {
            sessions[s].held = {1u};
            sessions[s].used = used[s];
            sessions[s].bytes = 10u;
            states[s].state = Dsv41UserState{};
        }
        sessions[1].busy = true;
        dsv41_pf_serve_fit(sessions, states, 25u);
        require(states[0].state && states[1].state && !states[2].state && !states[3].state &&
                    sessions[2].held.empty() && sessions[3].bytes == 0u && dsv41_pf_serve_bytes(sessions, false) == 20u,
                "the sessions used longest ago that no request holds do not give way, in that order, until the "
                "bound is met and no further");
        dsv41_pf_serve_fit(sessions, states, 5u);
        require(!states[0].state && states[1].state && sessions[1].bytes == 10u && sessions[1].held.size() == 1u,
                "a session a request in the make holds gave way for bytes");
    }
    const uint64_t whole = dsv41_pf_serve_whole(end, forks), least = dsv41_pf_serve_whole(most, forks);
    const auto refused = [&](const std::string &text) {
        try {
            (void)dsv41_pf_serve_session_bytes(text, most, forks);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    require(dsv41_pf_serve_session_bytes(std::to_string(least), most, forks) == least &&
                refused(std::to_string(least - 1u)) && refused("") && refused("1g") && refused("-1"),
            "--session-bytes is not held to a number of a one-launch session's bytes or more");
    // The command line: every other flag with a value it takes, then without --session-bytes and with one too few.
    const auto commanded = [](const std::vector<std::string> &more) {
        std::vector<std::string> words = {"tt-lab", "dsv41-prefill-serve", "--device"};
        for (const char *flag :
             {"--loaded", "--shares", "--heat", "--lock", "--listen", "--to", "--secret", "--limits"}) {
            words.insert(words.end(), {flag, "none"});
        }
        for (const char *flag : {"--homes", "--q-pace", "--park", "--backlog", "--cold-rows", "--image-rows"}) {
            words.insert(words.end(), {flag, "0"});
        }
        words.insert(words.end(), {"--connections", "4", "--asks", "2", "--ids", "2048", "--request-ms", "1000",
                                   "--sessions", "4", "--forks", "3"});
        words.insert(words.end(), more.begin(), more.end());
        return dsv41_pf_serve_commanded(dsv41_prefill_serve_main, words);
    };
    require(commanded({}) == npf_serve_usage && commanded({"--session-bytes", "1"}) == npf_serve_failed,
            "a command line without --session-bytes is not refused as no command, or one with a bound under a "
            "session's is not refused by its number");

    const std::string under = "/tmp/tt-lab-dsv41-prefill-serve-test." + std::to_string(getpid());
    const std::string secret_path = under + "/secret", limits_path = under + "/limits";
    std::filesystem::create_directories(under);
    std::ofstream(secret_path) << std::string(48, 's');
    std::ofstream(limits_path) << "states=4\npositions=8192\nviews_bytes=1024\nstate_bytes=67108864\n"
                                  "frame_bytes=65536\nparts=4096\ncredit_bytes=268435456\nconnect_ms=2000\n"
                                  "hello_ms=2000\ngrant_ms=2000\nframe_ms=2000\nack_ms=5000\nidle_ms=2000\n";
    const std::vector<unsigned char> secret = dsv41_handoff_secret_file(secret_path);
    const Dsv41HandoffLimits handoff = dsv41_handoff_limits_file(limits_path);
    NpfServeTestFar far(handoff, secret, "");
    const auto loopback = [](uint16_t port) { return dsv41_handoff_loopback("127.0.0.1:" + std::to_string(port)); };
    const std::vector<NpfServeReceiver> alone = {{loopback(far.port), secret, handoff}};
    std::mt19937 random(11u);
    const auto prompt_of = [&](uint32_t count) {
        std::vector<int32_t> ids(count);
        for (int32_t &id : ids) {
            id = int32_t(random() % 100000u);
        }
        return ids;
    };
    const auto await = [&](const auto &met, const char *what) {
        for (const auto until = NpfServeClock::now() + std::chrono::seconds(20); !met();) {
            require(NpfServeClock::now() < until, what);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    // A request that brings its own bound on its cold rows (0: none).
    const auto ask_bound = [&](Dsv41PfServeTested &served, uint64_t nonce, const std::vector<int32_t> &ids,
                               uint32_t cold_rows) {
        return npf_ask(loopback(served.port), loopback(far.port), secret, 0xD0u, nonce, ids.data(),
                       uint32_t(ids.size()), {}, cold_rows, 20000u, npf_ask_unwatched);
    };
    const auto ask = [&](Dsv41PfServeTested &served, uint64_t nonce, const std::vector<int32_t> &ids) {
        return ask_bound(served, nonce, ids, 0u);
    };
    // One request with no other held, and its session its own again behind it.
    const auto ask_alone = [&](Dsv41PfServeTested &served, uint64_t nonce, const std::vector<int32_t> &ids) {
        const NpfAsked asked = ask(served, nonce, ids);
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        return asked;
    };
    // Whether a request's state was attached, of `h` positions, made from `held` of them.
    const auto made_from = [](const NpfAsked &asked, uint32_t held, uint32_t h) {
        return asked.answer.outcome == NpfServeOutcome::attached && asked.status == npf_ask_attached &&
               asked.answer.held == held && asked.answer.h == h;
    };
    const std::vector<int32_t> a = prompt_of(end + 1u), b = prompt_of(end + 1u), c = prompt_of(end + 1u),
                               d = prompt_of(end + 1u);
    const Dsv41PfServeShape pipeline = dsv41_pf_serve_pipeline();
    {
        Dsv41PfServeTested served(under + "/lock1", {4u, 2u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, 2u * whole, SIZE_MAX});
        require(made_from(ask_alone(served, 1u, a), 0u, end) && made_from(ask_alone(served, 2u, b), 0u, end),
                "two conversations' first prompts are not each made from position 0");
        require(made_from(ask_alone(served, 3u, a), end, end),
                "a prompt asked again is not its session's state as it stands");
        require(made_from(ask_alone(served, 4u, c), 0u, end), "a third conversation's prompt is not made");
        require(made_from(ask_alone(served, 5u, a), end, end),
                "the session used last gave way to a third conversation's bytes, not the one used longest ago");
        require(made_from(ask_alone(served, 6u, b), 0u, end),
                "the session used longest ago did not give way when a third conversation's state passed the bound");
        served.finish();
        require(served.failed.empty(), "a server of two sessions' bytes did not run to its stop");
    }
    {
        // Two sessions and a bound of bytes no prompt meets: a third conversation takes the session used longest
        // ago, which gives way for --sessions; that conversation's next prompt holds its ghost, is made from
        // position 0 and counted evicted.
        static_assert(end >= 2u * dsv41_pf_serve_block);
        Dsv41PfServeTested served(under + "/lock1s", {4u, 2u, 8192u, 5000u, 2u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, 8u * whole, SIZE_MAX});
        std::vector<int32_t> a_on = a;
        for (const int32_t id : prompt_of(4u * dsv41_pf_serve_quad)) {
            a_on.push_back(id);
        }
        require(made_from(ask_alone(served, 1u, a), 0u, end) && made_from(ask_alone(served, 2u, b), 0u, end) &&
                    made_from(ask_alone(served, 3u, c), 0u, end),
                "three conversations' first prompts over two sessions are not each made from position 0");
        require(ask_alone(served, 4u, a_on).answer.outcome == NpfServeOutcome::attached,
                "a conversation whose session gave way for --sessions is not made again");
        served.finish();
        require(served.failed.empty(), "a server of two sessions did not run to its stop");
        const Dsv41PfServeStore &store = dsv41_pf_serve_store();
        require(store.gave[0] == 2u && store.gave[1] == 0u && store.kinds[size_t(Dsv41PfServeKind::fresh)] == 3u &&
                    store.kinds[size_t(Dsv41PfServeKind::evicted)] == 1u && store.lost == end &&
                    store.ghosts.size() == 1u,
                "sessions given way for --sessions, or a conversation evicted from one, are not counted as such");
    }
    {
        // A long prompt, in the make from its second turn to its last, with more rows left behind each of them than
        // a brief prompt has: the brief ones are made between its turns.
        const uint32_t step = uint32_t(dsv41_pf_prompt_tokens()), turns = end / step + 3u,
                       long_end = most + turns * step;
        require(step % dsv41_pf_serve_quad == 0u && long_end < 8192u, "a step's rows are not whole quads of them");
        const std::vector<int32_t> lengthy = prompt_of(long_end + 1u);
        const uint64_t whole_long = dsv41_pf_serve_whole(long_end, forks);
        Dsv41PfServeTested served(under + "/lock2", {4u, 3u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, whole_long + whole, SIZE_MAX});
        NpfAsked asked[4];
        served.gate = most;
        std::thread first([&] { asked[0] = ask(served, 1u, lengthy); });
        await([&] { return served.waits.load(); }, "a long prompt's second turn is not begun");
        std::thread second([&] { asked[1] = ask(served, 2u, a); });
        await([&] { return served.serve.held() == 2u; }, "a request behind a turn in the make is not held");
        served.gate = most + step;
        second.join();
        await([&] { return served.serve.held() == 1u && served.waits.load(); },
              "a brief prompt is not made between a long prompt's turns");
        std::thread third([&] { asked[2] = ask(served, 3u, b); });
        await([&] { return served.serve.held() == 2u; }, "a third request is not held");
        std::thread fourth([&] { asked[3] = ask(served, 4u, c); });
        await([&] { return served.serve.held() == 3u; }, "a fourth request is not held");
        served.gate = UINT32_MAX;
        first.join();
        third.join();
        fourth.join();
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        require(made_from(asked[0], 0u, long_end) && made_from(asked[1], 0u, end) && made_from(asked[2], 0u, end),
                "a long prompt and two brief ones between its turns are not each made from position 0");
        require(asked[3].answer.outcome == NpfServeOutcome::full && asked[3].status == npf_ask_held,
                "a prompt whose state would not fit beside those of the requests in the make is not refused as "
                "full");
        require(made_from(ask_alone(served, 5u, lengthy), long_end, long_end),
                "the session of a request in the make, the one used longest ago, gave way for bytes");
        require(made_from(ask_alone(served, 6u, a), 0u, end),
                "no session gave way to a prompt whose state passed the bound beside a request's in the make");
        served.finish();
        require(served.failed.empty(), "a server with a long prompt in its make did not run to its stop");
    }
    {
        Dsv41PfServeTested served(under + "/lock3", {4u, 2u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, whole, SIZE_MAX});
        const NpfAsked over = ask_alone(served, 1u, prompt_of(end + 5u));
        require(over.answer.outcome == NpfServeOutcome::capacity && over.status == npf_ask_capacity,
                "a prompt whose own state passes the sessions' bytes is not answered capacity");
        require(made_from(ask_alone(served, 2u, d), 0u, end) && made_from(ask_alone(served, 3u, d), end, end),
                "behind a prompt answered capacity the server does not make a state and hold its session");
        served.finish();
        require(served.failed.empty(), "a server of one session's bytes did not run to its stop");
    }
    {
        // A session is counted for the kept ends its own lists hold: under a bound of one state's bytes with no end
        // the pipeline's prompt, counted with its session's ends, is answered capacity, and the in-place shape's,
        // whose ends lie in its maker's pool, is made.
        const Dsv41PfServeShape in_place = dsv41_pf_serve_in_place(0u);
        const Dsv41PfServeBounds one_state{forks, 0u, 0u, dsv41_pf_serve_whole(end, 0u), SIZE_MAX};
        require(dsv41_pf_serve_listed(pipeline, forks) == forks && dsv41_pf_serve_listed(in_place, forks) == 0u,
                "a session is not counted for its kept ends under the pipeline's shape, or is under the in-place");
        Dsv41PfServeTested listed(under + "/lock-listed", {4u, 2u, 8192u, 5000u, 4u, 0u}, alone, pipeline, one_state);
        const NpfAsked over = ask_alone(listed, 1u, d);
        listed.finish();
        Dsv41PfServeTested pooled(under + "/lock-pooled", {4u, 2u, 8192u, 5000u, 4u, 0u}, alone, in_place, one_state);
        const NpfAsked within = ask_alone(pooled, 2u, d);
        pooled.finish();
        require(over.answer.outcome == NpfServeOutcome::capacity && over.status == npf_ask_capacity &&
                    made_from(within, 0u, uint32_t(dsv41_pf_serve_end(d.data(), d.size(), in_place))) &&
                    listed.failed.empty() && pooled.failed.empty(),
                "under a bound of one state's bytes a pipeline's prompt with kept ends is not answered capacity, or "
                "an in-place prompt, whose session lists no end, is not made");
    }
    dsv41_prefill_serve_test_shared(under, alone, require, prompt_of, await, ask, ask_alone, made_from);
    {
        // A request that asks to be told when it is taken: a long prompt is told as it enters the make, before its
        // answer; a prompt that stays behind it is told nothing while it waits, and once its client leaves (its
        // maker stopped by its front) it is answered left and made nothing of, the long prompt made on.
        constexpr uint32_t made_most = uint32_t(dsv41_pf_make_most) - 1u;
        const uint32_t a_step = uint32_t(dsv41_pf_prompt_tokens()), longest = made_most + 6u * a_step;
        Dsv41PfServeTested served(under + "/lock-taken", {4u, 3u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {32u, 0u, 0u, 8u * dsv41_pf_serve_whole(longest, 32u), SIZE_MAX});
        const std::vector<int32_t> lengthy = prompt_of(longest + 1u);
        std::vector<int32_t> brief = prompt_of(3201u);
        std::copy(lengthy.begin(), lengthy.begin() + 3000, brief.begin());
        brief[3000] = lengthy[3000] + 1;
        int stop[2] = {-1, -1};
        require(pipe(stop) == 0, "a test's pipe is not made");
        const int watched[2] = {stop[0], stop[0]};
        NpfAsked asked[2];
        std::atomic<bool> answered{false};
        served.gate = made_most;
        std::thread ahead([&] {
            asked[0] = npf_ask(loopback(served.port), loopback(far.port), secret, 0xD0u, 1u, lengthy.data(),
                               uint32_t(lengthy.size()), {}, 0u, 20000u, npf_ask_unwatched, 3000u, false, true);
        });
        await([&] { return served.waits_from == made_most; }, "a long prompt's second turn is not begun");
        std::thread behind([&] {
            asked[1] = npf_ask(loopback(served.port), loopback(far.port), secret, 0xD0u, 2u, brief.data(),
                               uint32_t(brief.size()), {}, 0u, 20000u, watched, 3000u, false, true);
            answered = true;
        });
        await([&] { return served.serve.held() == 2u; }, "a request behind a turn in the make is not held");
        served.gate = made_most + a_step;
        await([&] { return served.waits_from == made_most + a_step; }, "a long prompt's third turn is not begun");
        require(!answered, "a prompt did not stay behind a request in the make whose next turn ends within the ids "
                           "they share");
        // The make's turns stand at the gate: the server marks the asker gone (its read end closed, within its 0.1 s
        // look), and the loop's next turn, the gate open, answers it left before the shared ids are made.
        close(stop[1]);
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        served.gate = UINT32_MAX;
        await([&] { return answered.load(); }, "a stopped ask did not end");
        await([&] { return served.serve.answered(NpfServeOutcome::left) == 1u; },
              "a waiting prompt whose client left is not answered left");
        ahead.join();
        behind.join();
        close(stop[0]);
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        require(made_from(asked[0], 0u, longest) && asked[0].taken,
                "a long prompt that asked to be told is not told it is taken, or not made");
        require(asked[1].status == npf_ask_stopped && !asked[1].taken,
                "a prompt that stayed behind and was stopped is told it is taken, or not stopped");
        served.finish();
        require(served.failed.empty(), "a server with a prompt left while it waited did not run to its stop");
    }
    {
        // A hold that cannot bring a prompt under its bound is not held: a long prompt in the make whose next turn
        // ends within the 3,000 ids a later prompt of its tenant shares; that prompt brings a bound of 64 rows and
        // has 2,000 of its own past them, so it is answered cold at once while the make stands at its gate, and the
        // long prompt is made on.
        constexpr uint32_t made_most = uint32_t(dsv41_pf_make_most) - 1u;
        const uint32_t a_step = uint32_t(dsv41_pf_prompt_tokens()), longest = made_most + 6u * a_step;
        Dsv41PfServeTested served(under + "/lock-cold-held", {4u, 3u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {32u, 0u, 0u, 8u * dsv41_pf_serve_whole(longest, 32u), SIZE_MAX});
        const std::vector<int32_t> lengthy = prompt_of(longest + 1u);
        std::vector<int32_t> brief = prompt_of(5001u);
        std::copy(lengthy.begin(), lengthy.begin() + 3000, brief.begin());
        brief[3000] = lengthy[3000] + 1;
        NpfAsked asked[2];
        std::atomic<bool> answered{false};
        served.gate = made_most;
        std::thread ahead([&] { asked[0] = ask(served, 1u, lengthy); });
        await([&] { return served.waits_from == made_most; }, "a long prompt's second turn is not begun");
        const auto began = NpfServeClock::now();
        std::thread behind([&] {
            asked[1] = ask_bound(served, 2u, brief, 64u);
            answered = true;
        });
        await([&] { return served.serve.held() == 2u; }, "a request behind a turn in the make is not held");
        // One turn of the long prompt's: the loop takes the prompt, which a hold would keep out for two more.
        served.gate = made_most + a_step;
        await([&] { return answered.load(); }, "a prompt no hold brings under its bound is not answered");
        const double answered_s = npf_serve_since(began);
        require(asked[1].answer.outcome == NpfServeOutcome::cold && asked[1].status == npf_ask_cold &&
                    served.waits_from == made_most + a_step,
                "a prompt no hold brings under its bound is not answered cold while the make stands");
        served.gate = UINT32_MAX;
        ahead.join();
        behind.join();
        await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
        require(made_from(asked[0], 0u, longest) && answered_s < 10.0,
                "the long prompt is not made behind a cold answer, or the answer waited");
        served.finish();
        require(served.failed.empty(), "a server with a prompt not held for its bound did not run to its stop");
    }
    {
        // The hold's choice (dsv41_pf_serve_hold): one no hold brings under its bound is let in at once, whatever its
        // bound; one held its bound's time or more is let in; with no bound (0) one is held however long.
        using enum Dsv41PfServeHold;
        require(dsv41_pf_serve_hold(true, 0u, 10000u) == cold_anyway && dsv41_pf_serve_hold(true, 0u, 0u) == cold_anyway &&
                    dsv41_pf_serve_hold(false, 9999u, 10000u) == held &&
                    dsv41_pf_serve_hold(false, 10000u, 10000u) == past_bound &&
                    dsv41_pf_serve_hold(false, 3600000u, 0u) == held,
                "a hold's choice is not let in where no hold brings a prompt under its bound or past the hold's "
                "bound, and held otherwise");
        require(dsv41_pf_serve_hold_ms == 10000u, "a hold's bound without --hold-ms is not a front's admit_ms");
    }
    dsv41_prefill_serve_test_chunked(under, secret, require, prompt_of, await, made_from);
    dsv41_prefill_serve_test_packed(under, secret, require, prompt_of, await, made_from);
    {
        // A session's turn that would begin past the last position a launch is laid from, the second of two here.
        const uint32_t step = uint32_t(dsv41_pf_prompt_tokens());
        const size_t last = dsv41_pf_serve_last_from(step);
        require(!dsv41_pf_serve_begins_past(dsv41_pf_make_most - 1u, dsv41_model_context, step, last) &&
                    !dsv41_pf_serve_begins_past(last, dsv41_model_context, step, last) &&
                    dsv41_pf_serve_begins_past(last + dsv41_pf_serve_quad, dsv41_model_context, step, last) &&
                    dsv41_pf_serve_begins_past(last - step + dsv41_pf_serve_quad, dsv41_model_context, step, last),
                "a prompt made from position 0 to the model's context holds a turn past the last a launch is laid "
                "from, or a session's turn past it does not");
        std::vector<int32_t> once = a, twice = a;
        const std::vector<int32_t> more = prompt_of(2u * step);
        once.insert(once.end(), more.begin(), more.begin() + step);
        twice.insert(twice.end(), more.begin(), more.end());
        Dsv41PfServeTested served(under + "/lock4", {4u, 2u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, 2u * dsv41_pf_serve_whole(end + 2u * step, forks), end + step - 1u});
        require(made_from(ask_alone(served, 1u, a), 0u, end), "a conversation's first prompt is not made");
        const NpfAsked past = ask_alone(served, 2u, twice);
        require(past.answer.outcome == NpfServeOutcome::capacity && past.status == npf_ask_capacity,
                "a session's prompt with a turn that would begin past the last position a launch is laid from is "
                "not answered capacity");
        require(made_from(ask_alone(served, 3u, once), end, end + step) && made_from(ask_alone(served, 4u, d), 0u, end),
                "behind that answer the session's next turn is not made from its state, or another prompt is not "
                "made");
        served.finish();
        require(served.failed.empty(), "a server that refused a turn past its last launch did not run to its stop");
    }
    {
        // A turn in place near the model's context's end. Its bound is the context, so no turn of a prompt within it
        // begins past it: one from a state past the pipeline's last, one from the last state the context holds, and
        // the turns of a prompt run to the context's end from a kept end off a chunk or from a cold make. The first
        // start refused is past every prompt the listener takes. A turn of 20 rows behind a state that ends 68
        // positions before the context's ends with its prompt, its chunk within the lay's reach.
        constexpr Dsv41PfServeShape ringed = dsv41_pf_serve_in_place(npf_inplace_upper_laps);
        constexpr size_t last = dsv41_pf_serve_in_place_last_from, context = dsv41_model_context;
        const size_t pipeline_last = dsv41_pf_serve_last_from(dsv41_pf_prompt_tokens());
        require(!dsv41_pf_serve_begins_past(pipeline_last + ringed.floor, context, ringed.step, last) &&
                    !dsv41_pf_serve_begins_past(context - ringed.floor, context, ringed.step, last) &&
                    !dsv41_pf_serve_begins_past(768u, context, ringed.step, last) &&
                    !dsv41_pf_serve_begins_past(ringed.cold, context, ringed.step, last) &&
                    dsv41_pf_serve_begins_past(last + ringed.floor, last + 2u * ringed.floor, ringed.step, last),
                "in place a prompt within the model's context holds a turn past the last position a chunk begins "
                "at, or a turn begun past that position does not");
        const std::vector<int32_t> window(context + 1u);
        const std::vector<uint32_t> state(context - 68u + 1u);
        const Dsv41PfServeTurn turn = dsv41_pf_serve_turn(window.data(), state.size() + 20u, state, ringed);
        require(turn.from == state.size() - 1u && turn.positions == turn.from + 20u &&
                    npf_start_floor(uint32_t(turn.from)) + ringed.step <= npf_inplace_reach_positions,
                "in place a turn of 20 rows behind a state 68 positions before the model's context's end is not "
                "made from that state to its prompt's end, or its chunk passes the lay's reach");
        // Under a bound at a session's state's end a prompt with a second turn behind it is answered capacity, and
        // the session's state stands: its next turn is made from it.
        constexpr Dsv41PfServeShape chunked = dsv41_pf_serve_in_place(0u);
        constexpr uint32_t held = 448u, rows = 80u;
        const std::vector<int32_t> first = prompt_of(held + 1u), more = prompt_of(uint32_t(chunked.step) + rows);
        std::vector<int32_t> once = first, twice = first;
        once.insert(once.end(), more.begin(), more.begin() + rows);
        twice.insert(twice.end(), more.begin(), more.end());
        Dsv41PfServeTested served(under + "/lock-in-place-last", {4u, 2u, uint32_t(twice.size()), 5000u, 4u, 0u}, alone,
                                  chunked, {0u, 0u, 0u, 2u * dsv41_pf_serve_whole(twice.size(), 0u), held});
        require(made_from(ask_alone(served, 1u, first), 0u, held),
                "in place a conversation's first prompt is not made");
        const NpfAsked past = ask_alone(served, 2u, twice);
        require(past.answer.outcome == NpfServeOutcome::capacity && past.status == npf_ask_capacity,
                "in place a session's prompt with a turn that would begin past the last position a chunk begins at "
                "is not answered capacity");
        require(made_from(ask_alone(served, 3u, once), held, held + rows),
                "in place a session's next turn behind that answer is not made from the state it held");
        served.finish();
        require(served.failed.empty(), "an in-place server that refused a turn did not run to its stop");
    }
    {
        // A request's own bound on its cold rows: a session's next turn within it is made, a prompt no session
        // holds is answered cold past it with nothing made, and a prompt of a cold launch's rows is made whatever
        // its bound.
        Dsv41PfServeTested served(under + "/lock5", {4u, 2u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, 4u * whole, SIZE_MAX});
        constexpr uint32_t more = 64u, bound = 80u;
        const auto next_of = [&](std::vector<int32_t> ids) {
            const std::vector<int32_t> added = prompt_of(more);
            ids.insert(ids.end(), added.begin(), added.end());
            return ids;
        };
        const auto alone_bound = [&](uint64_t nonce, const std::vector<int32_t> &ids) {
            const NpfAsked asked = ask_bound(served, nonce, ids, bound);
            await([&] { return served.serve.held() == 0u; }, "a request answered is still held");
            return asked;
        };
        require(made_from(ask_alone(served, 1u, a), 0u, end), "a conversation's first prompt is not made");
        const std::vector<int32_t> turn2 = next_of(a);
        require(made_from(alone_bound(2u, turn2), end, end + more),
                "a session's next turn of fewer rows than its request's bound is not made from its state");
        const NpfAsked elsewhere = alone_bound(3u, next_of(b));
        require(elsewhere.answer.outcome == NpfServeOutcome::cold && elsewhere.status == npf_ask_cold &&
                    elsewhere.answer.held == 0u,
                "a prompt no session holds is not answered cold past its request's bound with 0 held");
        std::vector<int32_t> long_turn2 = turn2;
        const std::vector<int32_t> far_more = prompt_of(most + more);
        long_turn2.insert(long_turn2.end(), far_more.begin(), far_more.end());
        const NpfAsked over_bound = alone_bound(6u, long_turn2);
        require(over_bound.answer.outcome == NpfServeOutcome::cold && over_bound.status == npf_ask_cold &&
                    over_bound.answer.held == end + more,
                "a held conversation past its request's bound is not answered cold with its session's positions held");
        require(made_from(ask_alone(served, 4u, next_of(a)), end, end + more) &&
                    made_from(alone_bound(5u, prompt_of(most + 1u)), 0u, most),
                "a prompt answered cold changed a session, or one of a cold launch's rows is held to its bound");
        served.finish();
        require(served.failed.empty(), "a server asked with a request's bound did not run to its stop");
    }
    {
        // The SSD tier under a server of two sessions: a third conversation takes the place of the first, whose
        // state goes to the tier, and the first's next prompt is a turn from that state, not made from position 0;
        // its own place's state, the second's, goes to the tier in turn and comes back the same way.
        dsv41_pf_ssd_open(under, 1ull << 30, 0u, pipeline.least, pipeline.floor);
        Dsv41PfServeTested served(under + "/lock-ssd", {4u, 2u, 8192u, 5000u, 2u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, 4u * whole, SIZE_MAX});
        constexpr uint32_t more = 64u;
        const auto next_of = [&](std::vector<int32_t> ids) {
            const std::vector<int32_t> added = prompt_of(more);
            ids.insert(ids.end(), added.begin(), added.end());
            return ids;
        };
        require(made_from(ask_alone(served, 1u, a), 0u, end) && made_from(ask_alone(served, 2u, b), 0u, end) &&
                    made_from(ask_alone(served, 3u, c), 0u, end),
                "three conversations' first prompts are not each made from position 0 under the SSD tier");
        await([] { return dsv41_pf_ssd_idle(); }, "the SSD tier's writer does not write the state given way");
        const uint64_t before = dsv41_pf_serve_store().kinds[size_t(Dsv41PfServeKind::ssd)];
        std::vector<int32_t> ssd_long_a = a;
        const std::vector<int32_t> ssd_far = prompt_of(most + more);
        ssd_long_a.insert(ssd_long_a.end(), ssd_far.begin(), ssd_far.end());
        const NpfAsked ssd_cold = ask_bound(served, 6u, ssd_long_a, 80u);
        await([&] { return served.serve.held() == 0u; }, "a cold SSD request answered is still held");
        require(ssd_cold.answer.outcome == NpfServeOutcome::cold && ssd_cold.status == npf_ask_cold &&
                    ssd_cold.answer.held == end,
                "a conversation on the SSD tier past its request's bound is not answered cold with its held "
                "positions");
        require(made_from(ask_alone(served, 4u, next_of(a)), end, end + more),
                "a conversation whose session gave way to the SSD tier is not a turn from the state it gave back");
        await([] { return dsv41_pf_ssd_idle(); }, "the SSD tier's writer does not write the state given way");
        require(made_from(ask_alone(served, 5u, next_of(b)), end, end + more) &&
                    dsv41_pf_serve_store().kinds[size_t(Dsv41PfServeKind::ssd)] == before + 2u,
                "the session that gave way to a state the SSD tier gave back is not a turn from its own state back "
                "from the tier, or the prompts are not counted as the tier's");
        served.finish();
        require(served.failed.empty(), "a server with the SSD tier did not run to its stop");
        dsv41_pf_ssd_close();
    }
    {
        // The same under --session-bytes (a store full by its bytes): sessions give way for bytes
        // to the tier, and a conversation's next prompt is a turn from its state back from it. One whose end is
        // written again (it parts from its state 2 ids before that state's end, past its whole blocks) is no turn
        // from any state: neither the tier's nor evicted, but parted, as it would be were its session held.
        dsv41_pf_ssd_open(under, 1ull << 30, 0u, pipeline.least, pipeline.floor);
        Dsv41PfServeTested served(under + "/lock-ssd-bytes", {4u, 2u, 8192u, 5000u, 4u, 0u}, alone, pipeline,
                                  {forks, 0u, 0u, 2u * whole, SIZE_MAX});
        constexpr uint32_t more = 64u;
        const auto next_of = [&](std::vector<int32_t> ids) {
            const std::vector<int32_t> added = prompt_of(more);
            ids.insert(ids.end(), added.begin(), added.end());
            return ids;
        };
        const Dsv41PfServeStore &store = dsv41_pf_serve_store();
        require(made_from(ask_alone(served, 1u, a), 0u, end) && made_from(ask_alone(served, 2u, b), 0u, end) &&
                    made_from(ask_alone(served, 3u, c), 0u, end),
                "three conversations' first prompts are not each made from position 0 under the SSD tier and bytes");
        await([] { return dsv41_pf_ssd_idle(); }, "the SSD tier's writer does not write the state given way");
        const uint64_t ssd = store.kinds[size_t(Dsv41PfServeKind::ssd)],
                       evicted = store.kinds[size_t(Dsv41PfServeKind::evicted)], parted = store.parted;
        require(made_from(ask_alone(served, 4u, next_of(a)), end, end + more) &&
                    store.kinds[size_t(Dsv41PfServeKind::ssd)] == ssd + 1u,
                "a conversation whose session gave way for bytes is not a turn from its state back from the SSD tier");
        await([] { return dsv41_pf_ssd_idle(); }, "the SSD tier's writer does not write the state given way");
        std::vector<int32_t> retold = next_of(b);
        retold[end - 2u] += 1;
        const NpfAsked again = ask_alone(served, 5u, retold);
        require(again.answer.outcome == NpfServeOutcome::attached && again.answer.held == 0u &&
                    store.kinds[size_t(Dsv41PfServeKind::evicted)] == evicted &&
                    store.kinds[size_t(Dsv41PfServeKind::ssd)] == ssd + 1u && store.parted == parted + 1u,
                "a conversation whose end is written again is made from a state, or counted evicted or the tier's, "
                "or not parted");
        served.finish();
        require(served.failed.empty(), "a server with the SSD tier under its bytes did not run to its stop");
        dsv41_pf_ssd_close();
    }
    {
        // End-to-end CPU KV sharing: Server A produces a state and publishes it to a standalone Dsv41KvShareServer;
        // Server B (empty local RAM, no SSD tier) fetches the warm prefix over TCP, restores Dsv41UserState + engine,
        // verifies exact token IDs, and serves a warm turn (while rejecting modified prefixes and wrong tenants).
        const std::vector<unsigned char> kv_secret(48u, 0x42u);
        auto shared_store = std::make_shared<Dsv41KvShareStore>(128ull << 20);
        Dsv41KvShareServer kv_hub(dsv41_kv_parse_addr("127.0.0.1:0"), kv_secret, shared_store);
        const sockaddr_in hub_addr = kv_hub.bound_addr();
        constexpr uint32_t more = 64u;
        const auto next_of = [&](std::vector<int32_t> ids) {
            const std::vector<int32_t> added = prompt_of(more);
            ids.insert(ids.end(), added.begin(), added.end());
            return ids;
        };

        // Server A runs cold prompt `a` and publishes asynchronously to kv_hub.
        dsv41_pf_kv_open_raw(std::nullopt, {}, {hub_addr}, kv_secret, 0u, pipeline);
        {
            Dsv41PfServeTested server_a(under + "/lock-kv-a", {4u, 2u, 8192u, 5000u, 2u, 0u}, alone, pipeline,
                                        {forks, 0u, 0u, 4u * whole, SIZE_MAX});
            require(made_from(ask_alone(server_a, 1u, a), 0u, end),
                    "KV share server A did not run initial prompt cold");
            await([] { return dsv41_pf_kv_idle(); }, "KV share server A did not publish state to hub");
            server_a.finish();
            require(server_a.failed.empty(), "KV share server A did not run to its stop");
        }
        dsv41_pf_kv_close();
        require(shared_store->info().records == 1u, "standalone KV hub did not receive published record");

        // Server B has empty local RAM and reads from kv_hub.
        dsv41_pf_kv_open_raw(std::nullopt, {hub_addr}, {}, kv_secret, 0u, pipeline);
        {
            Dsv41PfServeTested server_b(under + "/lock-kv-b", {4u, 2u, 8192u, 5000u, 2u, 0u}, alone, pipeline,
                                        {forks, 0u, 0u, 4u * whole, SIZE_MAX});
            // Over-bound continuation of `a` while server B has empty local RAM and only kv_hub holds `a` must
            // report 0 local held on cold (69), so fronts prefer a Galaxy holding the prefix locally over copying
            // from a peer.
            std::vector<int32_t> long_peer_a = a;
            const std::vector<int32_t> peer_far = prompt_of(most + more);
            long_peer_a.insert(long_peer_a.end(), peer_far.begin(), peer_far.end());
            const NpfAsked peer_cold = ask_bound(server_b, 6u, long_peer_a, more);
            await([&] { return server_b.serve.held() == 0u; }, "KV share server B held cold peer request");
            require(peer_cold.answer.outcome == NpfServeOutcome::cold && peer_cold.status == npf_ask_cold &&
                        peer_cold.answer.held == 0u,
                    "KV share server B reported peer-only held tokens as local on a cold refusal");
            // Modified prefix (1 token altered near end) must miss and run cold.
            std::vector<int32_t> altered = next_of(a);
            altered[end - 2u] += 1;
            require(made_from(ask_alone(server_b, 2u, altered), 0u, end + more),
                    "KV share server B wrongly reused state for an altered prefix");
            // Exact continuation of `a` with a strict cold_rows bound must hit kv_hub and run warm from `end`.
            const std::vector<int32_t> cont_a = next_of(a);
            const NpfAsked warm_hit = ask_bound(server_b, 3u, cont_a, more);
            await([&] { return server_b.serve.held() == 0u; }, "KV share server B held warm request");
            require(made_from(warm_hit, end, end + more),
                    "KV share server B did not restore warm state from peer KV hub under cold_rows bound");
            // Next turn of the same conversation now hits Server B's local RAM: must send 0 peer FIND RPCs.
            const uint64_t finds_before = kv_hub.server_counts(false).find_reqs;
            require(made_from(ask_alone(server_b, 5u, next_of(cont_a)), end + more, end + 2u * more),
                    "KV share server B did not continue restored session from local RAM");
            require(kv_hub.server_counts(false).find_reqs == finds_before,
                    "KV share server B probed peer on a local RAM hit");
            // Different tenant key (0xD1u != 0xD0u) must not hit tenant 0xD0u's record.
            const NpfAsked other_tenant = npf_ask(loopback(server_b.port), loopback(far.port), secret, 0xD1u, 4u,
                                                  cont_a.data(), uint32_t(cont_a.size()), {}, 0u, 20000u,
                                                  npf_ask_unwatched);
            await([&] { return server_b.serve.held() == 0u; }, "KV share server B held other-tenant request");
            require(made_from(other_tenant, 0u, end + more),
                    "KV share server B leaked state across tenant keys");
            server_b.finish();
            require(server_b.failed.empty(), "KV share server B did not run to its stop");
        }
        dsv41_pf_kv_close();
        kv_hub.stop();
    }
    std::filesystem::remove_all(under);
    std::printf("dsv41 prefill serve test: a session of %u positions with %u kept ends is %llu B, counted by its "
                "lists' rooms; under --session-bytes the sessions used longest ago give way first and never one a "
                "request in the make holds, a prompt that would not fit beside the make's is refused as full, one "
                "whose own state passes the bound is answered capacity and so is one with a turn that would begin "
                "past the last position a launch is laid from; a request's own bound on its cold rows is held past a "
                "cold launch's rows\n",
                end, forks, (unsigned long long)whole);
    npf_inplace_session_test();
}

// tt-lab dsv41-prefill-serve --bench-shared SESSIONS: the host's time a request's lookups of the sessions take
// (dsv41_pf_serve_shared and dsv41_pf_serve_session) by the blocks' hashes and reading every id, over SESSIONS
// sessions of one tenant on four openings of 5,000 to 30,000 ids, each a conversation of up to 170,000 ids more, with
// kept ends; the prompts are sessions' next turns, new conversations on an opening and branches. Nothing of a device.
void dsv41_prefill_serve_bench_shared(size_t count) {
    using Clock = std::chrono::steady_clock;
    const Dsv41PfServeShape shape = dsv41_pf_serve_in_place(0u);
    std::mt19937_64 drawn(20261203u);
    const auto below = [&](size_t n) { return n == 0u ? size_t(0) : size_t(drawn() % n); };
    const auto ids_of = [&](size_t n) {
        std::vector<uint32_t> ids(n);
        for (uint32_t &id : ids) {
            id = 3u + uint32_t(below(120000u));
        }
        return ids;
    };
    std::vector<std::vector<uint32_t>> openings;
    for (const size_t length : {5000u, 12000u, 20000u, 30000u}) {
        openings.push_back(ids_of(length));
    }
    std::vector<Dsv41PfServeSession> sessions(count);
    std::vector<Dsv41PfSession> states(count);
    size_t held = 0;
    for (size_t s = 0; s < count; ++s) {
        sessions[s].key = 1u;
        sessions[s].used = s;
        sessions[s].held = openings[below(openings.size())];
        const size_t more = below(4u) == 0u ? below(170000u) : below(30000u);
        const std::vector<uint32_t> added = ids_of(more);
        sessions[s].held.insert(sessions[s].held.end(), added.begin(), added.end());
        dsv41_pf_serve_hold(sessions[s]);
        held += sessions[s].held.size();
        states[s].state = Dsv41UserState{};
        for (uint32_t f = 768u; f + 1u < sessions[s].held.size(); f += 8192u) {
            states[s].forks.push_back({f});
        }
    }
    double read = 0.0, blocked = 0.0, hashed = 0.0, read_most = 0.0, blocked_most = 0.0;
    size_t asked = 0, differ = 0;
    for (size_t a = 0; a < 300u; ++a) {
        std::vector<uint32_t> prompt;
        const Dsv41PfServeSession &like = sessions[below(count)];
        switch (a % 3u) {
            case 0:
                prompt = like.held;
                break;
            case 1:
                prompt = openings[below(openings.size())];
                break;
            default:
                prompt.assign(like.held.begin(), like.held.begin() + ptrdiff_t(below(like.held.size())));
                break;
        }
        const std::vector<uint32_t> added = ids_of(500u + below(3000u));
        prompt.insert(prompt.end(), added.begin(), added.end());
        const std::vector<int32_t> ids(prompt.begin(), prompt.end());
        const NpfServeTaken taken{uint32_t(a), 1u, ids.data(), uint32_t(ids.size()), {}, 0u};
        const size_t end = dsv41_pf_serve_end(taken.ids, taken.count, shape);
        const Clock::time_point began = Clock::now();
        const Dsv41PfServeShared whole = dsv41_pf_serve_shared_read(taken, end, shape, sessions, states);
        const size_t whole_at = dsv41_pf_serve_session_read(taken, sessions, shape);
        const Clock::time_point read_end = Clock::now();
        std::vector<uint64_t> blocks;
        dsv41_pf_serve_blocks(taken.key, taken.ids, taken.count, blocks);
        const Clock::time_point hashed_end = Clock::now();
        const Dsv41PfServeShared found = dsv41_pf_serve_shared(taken, blocks, end, shape, sessions, states);
        const size_t found_at = dsv41_pf_serve_session(taken, blocks, sessions, shape);
        const Clock::time_point blocked_end = Clock::now();
        const double r = seconds_since(began, read_end), h = seconds_since(read_end, hashed_end),
                     b = seconds_since(read_end, blocked_end);
        read += r;
        hashed += h;
        blocked += b;
        read_most = std::max(read_most, r);
        blocked_most = std::max(blocked_most, b);
        differ += whole.session != found.session || whole.ids != found.ids || whole.positions != found.positions ||
                  whole_at != found_at;
        ++asked;
    }
    std::printf("dsv41 prefill serve bench: %zu sessions, %.0f ids a session on average; %zu prompts, %zu found "
                "otherwise. A request's lookups, ms: read whole %.3f mean, %.3f most; by the blocks' hashes %.3f mean "
                "(of it the prompt's hashes %.3f), %.3f most\n",
                count, double(held) / double(count), asked, differ, 1e3 * read / double(asked), 1e3 * read_most,
                1e3 * blocked / double(asked), 1e3 * hashed / double(asked), 1e3 * blocked_most);
}

} // namespace

// tt-lab dsv41-prefill-serve --device --loaded PLACES --shares DIR --homes CHIP,... --heat (none | TABLE) --q-pace NS
// --lock FILE --listen 127.0.0.1:PORT --to 127.0.0.1:PORT[,...] --secret FILE[,...] --limits FILE[,...]
// --connections N --asks N --ids N --request-ms N --park STEPS --sessions N --session-bytes N --forks N
// --backlog ROWS --cold-rows ROWS --image-rows N
int dsv41_prefill_serve_main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[2]) == "--test") {
            dsv41_prefill_serve_test();
            return 0;
        }
        if (argc == 4 && std::string(argv[2]) == "--bench-shared") {
            dsv41_prefill_serve_bench_shared(std::stoul(argv[3]));
            return 0;
        }
        std::string loaded, shares, homes_text, heat, q_pace_text, lock_path, listen, to, secret, limits, connections,
            asks, most_ids, request_ms, park, sessions_text, session_bytes_text, forks_text, backlog_text,
            cold_rows_text, image_rows_text;
        const std::vector<std::pair<const char *, std::string *>> all = {{"--loaded", &loaded},
                                                                         {"--shares", &shares},
                                                                         {"--homes", &homes_text},
                                                                         {"--heat", &heat},
                                                                         {"--q-pace", &q_pace_text},
                                                                         {"--lock", &lock_path},
                                                                         {"--listen", &listen},
                                                                         {"--to", &to},
                                                                         {"--secret", &secret},
                                                                         {"--limits", &limits},
                                                                         {"--connections", &connections},
                                                                         {"--asks", &asks},
                                                                         {"--ids", &most_ids},
                                                                         {"--request-ms", &request_ms},
                                                                         {"--park", &park},
                                                                         {"--sessions", &sessions_text},
                                                                         {"--session-bytes", &session_bytes_text},
                                                                         {"--forks", &forks_text},
                                                                         {"--backlog", &backlog_text},
                                                                         {"--cold-rows", &cold_rows_text},
                                                                         {"--image-rows", &image_rows_text}};
        std::vector<uint32_t> homes;
        uint32_t q_pace = 0, park_steps = 0, sessions = 0, forks = 0, backlog = 0, cold_rows = 0, image_rows = 0;
        if (argc != 3 + 2 * int(all.size()) || std::string(argv[2]) != "--device" ||
            !dsv41_handoff_flags(argc, argv, 3, all) || !dsv41_pf_make_chips(homes_text, homes) ||
            !dsv41_pf_make_number(q_pace_text, q_pace) || !dsv41_pf_make_number(park, park_steps) ||
            !dsv41_pf_make_number(sessions_text, sessions) || sessions == 0u ||
            !dsv41_pf_make_number(forks_text, forks) || !dsv41_pf_forks_fit(forks) ||
            !dsv41_pf_make_number(backlog_text, backlog) || !dsv41_pf_make_number(cold_rows_text, cold_rows) ||
            !dsv41_pf_make_number(image_rows_text, image_rows)) {
            std::fprintf(
                stderr,
                "usage: tt-lab dsv41-prefill-serve --device --loaded PLACES --shares DIR --homes CHIP,...\n"
                "         --heat (none | TABLE) --q-pace NS --lock FILE --listen 127.0.0.1:PORT\n"
                "         --to 127.0.0.1:PORT[,...] --secret FILE[,...] --limits FILE[,...] --connections N --asks N\n"
                "         --ids N --request-ms N --park STEPS --sessions N --session-bytes N --forks N\n"
                "         --backlog ROWS --cold-rows ROWS --image-rows N\n"
                "  The few-homes prefill's server: dsv41-prefill-make as a process that stays. It opens the Galaxy\n"
                "  once on the prefill load it holds (dsv41-prefill-load with the same PLACES, DIR, homes and heat)\n"
                "  and makes a prompt's state a request, on its first home chip from position 0, of %zu to %zu ids,\n"
                "  one launch at a time, the request with the fewest positions left first. A state ends at the\n"
                "  prompt's last multiple of %zu\n"
                "  positions, a longer prompt made in turns; the ids past it are decode's forced tail. --ids: a\n"
                "  prompt's ids at most, a cold launch's or more and the model's positions and one or fewer.\n"
                "  A request is npf-serve's (tt-lab npf-ask): a hand-off's\n"
                "  nonce, a receiver of --to and a prompt's ids; its state is sent under the nonce to that receiver\n"
                "  as dsv41-state-send sends one. --to, --secret, --limits, --connections, --asks and --request-ms\n"
                "  are npf-serve's. FILE of --lock: the box's lock, held to the server's end; FILE.held beside it\n"
                "  holds the box after a launch that did not end right, which ends the server with status 1.\n"
                "  --park: the makes are those of one launch that stays up, each make its next steps, STEPS steps\n"
                "  before the launch ends and the next make begins another; 0: a launch a make.\n"
                "  --sessions: the sessions the server holds a state of, --asks or more, on the host: a prompt that\n"
                "  continues one of its tenant's is a turn from that state, and one that continues none takes the\n"
                "  place of the session used longest ago. The chips hold the last made session's state, and a turn\n"
                "  of another begins from its state laid again.\n"
                "  --session-bytes: the bytes the sessions' states and kept ends take on the host in all, a\n"
                "  session's of one launch's positions or more: before a prompt's state would pass them the\n"
                "  sessions used longest ago that no request is of give theirs up, a prompt whose own state and\n"
                "  kept ends would pass them alone is answered capacity, and one that would beside the states of\n"
                "  the requests in the make is refused as full. A state's lists are counted by their rooms, which\n"
                "  a turn's growth leaves up to twice their entries: a request in the make is counted for its\n"
                "  whole state's entries, and for its rooms behind each turn made.\n"
                "  --forks: the turns' ends a session keeps, 0 or 3 and more, spread over its positions: a prompt\n"
                "  that continues no session begins from the last kept end of its tenant's sessions within the\n"
                "  first ids it shares with the end's session, and one with none is made from position 0.\n"
                "  --backlog: a request is refused as full, at once, when the make would run more than ROWS rows\n"
                "  of other requests before its own: those left of every request in the make with no more left\n"
                "  than it has past what a session holds of it. 0: none is refused for the make's length.\n"
                "  --cold-rows: a request is refused as cold, at once, when it has more than ROWS rows to make\n"
                "  past what a session holds of it: a make runs to its end whoever left, and a prompt of more\n"
                "  rows is a conversation's, grown a turn at a time. 0: none is refused for its rows.\n"
                "  --image-rows: a request's images' spans' rows in all (npf-ask's, behind its ids); a request of\n"
                "  more is answered images. 0: any request with spans is. An image's rows are a launch's alone:\n"
                "  where one lies past the prompt's last multiple of %zu positions the state ends behind it (a part\n"
                "  step), is kept as no end and continued by no turn, and under --forks 0 the request is answered\n"
                "  images.\n"
                "  SIGTERM or SIGINT: no new request is taken, the launch in flight ends, and the status is 0.\n"
                "  Every flag is required.\n",
                dsv41_pf_serve_quad + 1u, dsv41_pf_make_most, dsv41_pf_serve_quad, dsv41_pf_serve_quad);
            return npf_serve_usage;
        }
        const NpfServeLimits bounds =
            dsv41_pf_serve_limits(connections, asks, most_ids, request_ms, sessions, image_rows);
        const Dsv41PfServeShape shape = dsv41_pf_serve_pipeline();
        const Dsv41PfServeBounds held_to{forks, backlog, cold_rows,
                                         dsv41_pf_serve_session_bytes(session_bytes_text, shape.cold, forks),
                                         dsv41_pf_serve_last_from(shape.step)};
        const Dsv41PfLaunchAsk ask{loaded, homes, heat == "none" ? "" : heat, shares, ""};
        return dsv41_pf_serve_serving(
            bounds, shape, held_to, park_steps != 0u, {lock_path, listen, to, secret, limits},
            [&](const Dsv41PfServing &run) { dsv41_prefill_serve_run(ask, q_pace, park_steps, sessions, forks, run); });
    } catch (const Dsv41PfMakeEnd &end) {
        std::fprintf(stderr, "error: dsv41 prefill serve: %s\n", end.words.c_str());
        return npf_serve_failed;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return npf_serve_failed;
    }
}

// tt-lab npf-inplace-serve --device --shares DIR --heat TABLE --at-once N --chunk-ms N --laid N --lock FILE
// --listen 127.0.0.1:PORT --to 127.0.0.1:PORT[,...] --secret FILE[,...] --limits FILE[,...] --connections N
// --asks N --ids N --request-ms N --sessions N --session-bytes N --forks N --fork-rows ROWS [--fork-bytes N]
// --backlog ROWS --cold-rows ROWS --image-rows N [--pack-most N] [--post-laps N] [--idle-laps N]
int npf_inplace_serve_main(int argc, char **argv) {
    try {
        std::string shares, heat, at_once_text, chunk_ms_text, laid_text, lock_path, listen, to, secret, limits,
            connections, asks, most_ids, request_ms, sessions_text, session_bytes_text, forks_text, fork_rows_text,
            fork_bytes_text, backlog_text, cold_rows_text, image_rows_text, post_laps_text, idle_laps_text,
            pack_most_text, ssd_dir, ssd_bytes_text, ssd_mbps_text, hold_ms_text, kv_listen, kv_peers, kv_put_peers,
            kv_secret, kv_bytes_text;
        const std::vector<std::pair<const char *, std::string *>> all = {{"--shares", &shares},
                                                                         {"--heat", &heat},
                                                                         {"--at-once", &at_once_text},
                                                                         {"--chunk-ms", &chunk_ms_text},
                                                                         {"--laid", &laid_text},
                                                                         {"--lock", &lock_path},
                                                                         {"--listen", &listen},
                                                                         {"--to", &to},
                                                                         {"--secret", &secret},
                                                                         {"--limits", &limits},
                                                                         {"--connections", &connections},
                                                                         {"--asks", &asks},
                                                                         {"--ids", &most_ids},
                                                                         {"--request-ms", &request_ms},
                                                                         {"--sessions", &sessions_text},
                                                                         {"--session-bytes", &session_bytes_text},
                                                                         {"--forks", &forks_text},
                                                                         {"--fork-rows", &fork_rows_text},
                                                                         {"--backlog", &backlog_text},
                                                                         {"--cold-rows", &cold_rows_text},
                                                                         {"--image-rows", &image_rows_text}};
        // Every flag above is required; a test's two are each given or not, --fork-bytes is given where --forks is
        // not 0 (npf_inplace_serve_fork_places), --pack-most is given or not (1: a make is one request's), and the
        // SSD tier's three and KV share's five are each optional.
        std::vector<std::pair<const char *, std::string *>> flags = all;
        flags.insert(flags.end(), {{"--post-laps", &post_laps_text},
                                   {"--idle-laps", &idle_laps_text},
                                   {"--fork-bytes", &fork_bytes_text},
                                   {"--pack-most", &pack_most_text},
                                   {"--ssd-dir", &ssd_dir},
                                   {"--ssd-bytes", &ssd_bytes_text},
                                   {"--ssd-write-mbps", &ssd_mbps_text},
                                   {"--hold-ms", &hold_ms_text},
                                   {"--kv-listen", &kv_listen},
                                   {"--kv-peers", &kv_peers},
                                   {"--kv-put-peers", &kv_put_peers},
                                   {"--kv-secret", &kv_secret},
                                   {"--kv-bytes", &kv_bytes_text}});
        uint32_t at_once = 0, chunk_ms = 0, laid = 0, sessions = 0, forks = 0, fork_rows = 0, backlog = 0,
                 cold_rows = 0, image_rows = 0, post_laps = 0, idle_laps = 0, pack_most = 1,
                 ssd_mbps = dsv41_pf_ssd_mbps, hold_ms = dsv41_pf_serve_hold_ms;
        const Dsv41PfServeShape floored = dsv41_pf_serve_in_place(0u);
        const bool known = argc >= 3 && std::string(argv[2]) == "--device" && dsv41_handoff_flags(argc, argv, 3, flags);
        const size_t others = (post_laps_text.empty() ? 0u : 1u) + (idle_laps_text.empty() ? 0u : 1u) +
                              (fork_bytes_text.empty() ? 0u : 1u) + (pack_most_text.empty() ? 0u : 1u) +
                              (ssd_dir.empty() ? 0u : 1u) + (ssd_bytes_text.empty() ? 0u : 1u) +
                              (ssd_mbps_text.empty() ? 0u : 1u) + (hold_ms_text.empty() ? 0u : 1u) +
                              (kv_listen.empty() ? 0u : 1u) + (kv_peers.empty() ? 0u : 1u) +
                              (kv_put_peers.empty() ? 0u : 1u) + (kv_secret.empty() ? 0u : 1u) +
                              (kv_bytes_text.empty() ? 0u : 1u);
        const bool mbps_fits =
            ssd_mbps_text.empty() || (dsv41_pf_make_number(ssd_mbps_text, ssd_mbps) && ssd_mbps <= 20000u);
        const bool ssd_words = ssd_dir.empty() ? ssd_bytes_text.empty() && ssd_mbps_text.empty()
                                               : !ssd_bytes_text.empty() && mbps_fits;
        const bool kv_any = !kv_listen.empty() || !kv_peers.empty() || !kv_put_peers.empty();
        const bool kv_words = kv_any ? (!kv_secret.empty() && (kv_bytes_text.empty() || !kv_listen.empty()))
                                     : (kv_secret.empty() && kv_bytes_text.empty());
        if (!known || argc != 3 + 2 * int(all.size() + others) || !dsv41_pf_make_number(at_once_text, at_once) ||
            at_once == 0u || !dsv41_pf_make_number(chunk_ms_text, chunk_ms) || chunk_ms == 0u ||
            !dsv41_pf_make_number(laid_text, laid) || laid == 0u || !dsv41_pf_make_number(sessions_text, sessions) ||
            sessions == 0u || !dsv41_pf_make_number(forks_text, forks) || !dsv41_pf_forks_fit(forks) ||
            !dsv41_pf_make_number(fork_rows_text, fork_rows) || !npf_inplace_fork_rows_fit(fork_rows) ||
            !dsv41_pf_make_number(backlog_text, backlog) || !dsv41_pf_make_number(cold_rows_text, cold_rows) ||
            !dsv41_pf_make_number(image_rows_text, image_rows) ||
            (!post_laps_text.empty() && (!dsv41_pf_make_number(post_laps_text, post_laps) || post_laps == 0u ||
                                         post_laps > npf_pipe_max_layers)) ||
            (!idle_laps_text.empty() &&
             (!dsv41_pf_make_number(idle_laps_text, idle_laps) || idle_laps == 0u || idle_laps % TT_NPF_KEPT_PLACES)) ||
            (!pack_most_text.empty() &&
             (!dsv41_pf_make_number(pack_most_text, pack_most) || pack_most == 0u || pack_most > npf_pack_most)) ||
            (!hold_ms_text.empty() && !dsv41_pf_make_number(hold_ms_text, hold_ms)) || !ssd_words || !kv_words) {
            std::fprintf(
                stderr,
                "usage: tt-lab npf-inplace-serve --device --shares DIR --heat TABLE --at-once N --chunk-ms N\n"
                "         --laid N --lock FILE --listen 127.0.0.1:PORT --to 127.0.0.1:PORT[,...]\n"
                "         --secret FILE[,...] --limits FILE[,...] --connections N --asks N --ids N --request-ms N\n"
                "         --sessions N --session-bytes N --forks N --fork-rows ROWS [--fork-bytes N] --backlog ROWS\n"
                "         --cold-rows ROWS --image-rows N\n"
                "         [--pack-most N] [--post-laps N] [--idle-laps N]\n"
                "         [--ssd-dir DIR --ssd-bytes N [--ssd-write-mbps N]] [--hold-ms N]\n"
                "         [--kv-listen HOST:PORT [--kv-bytes N]] [--kv-peers HOST:PORT[,...]]\n"
                "         [--kv-put-peers HOST:PORT[,...]] [--kv-secret FILE]\n"
                "  The in-place prefill's server: dsv41-prefill-serve's loop, requests and hand-off over the\n"
                "  in-place makes. It opens the Galaxy once on the load of DIR's shares and the heat TABLE, a chip\n"
                "  streaming N chains at once (--at-once, 1 or more) and holding the weights of the model's first\n"
                "  --laid layers (the encoder's 20 or more: a make runs the encoder's), and makes a prompt's state\n"
                "  a request from\n"
                "  position 0, a make of %zu rows at most after another, a request with a make behind it to its\n"
                "  end before any other's. A make whose laps have not ended --chunk-ms milliseconds (1 or more)\n"
                "  after its post ends the server. A state ends at the prompt's last multiple of %zu positions,\n"
                "  or of %zu where the chips hold the model's layers and a state a ring of each; the ids past it\n"
                "  are decode's forced tail, and a prompt of that many ids or fewer is short. A prompt\n"
                "  that continues one of its tenant's sessions of %zu positions or more is a turn from that state,\n"
                "  its rows from the state's end's last multiple of %zu positions; a shorter session's is made\n"
                "  from position 0. --image-rows: a request's images' spans' rows in all (npf-ask's,\n"
                "  behind its ids), their room taken at the open; a request of more is answered images, and with\n"
                "  0 any request with spans is. An image's rows are a make's alone: a prompt whose last image's\n"
                "  rows end past its state's last position is answered images.\n"
                "  --forks: the ends a session keeps inside its prompts, 0 or 3 and more: a make's chunk leaves one\n"
                "  at every whole count of --fork-rows positions inside it (counted from its own first row where\n"
                "  that is no whole count of a home's rows) and at its own end where the make fills it, and a full\n"
                "  session thins them as dsv41-prefill-serve's does. --fork-rows is a whole count of a home's %u\n"
                "  rows, a make's rows at the most: a make reads each end it keeps off the chips but its own, so\n"
                "  fewer rows are more ends and a longer read. A prompt that continues no session begins from the\n"
                "  last kept end of\n"
                "  its tenant's sessions within the first ids it shares with the end's session, %u positions or\n"
                "  more before its own state's last multiple of %zu: an end holds the encoder's rings, and the\n"
                "  upper layers' laps behind it then read rows of the make alone. The ends' rings\n"
                "  are held in one pool for all sessions, reserved at the open: --fork-bytes' whole ends of %zu B,\n"
                "  required with --forks not 0 and refused with 0, the ends one make leaves or more. --session-bytes\n"
                "  bounds the states beside it and counts no end. A session past a full pool keeps a new end in\n"
                "  the place of one of its own, by its thinning, and one that holds fewer than %zu keeps none until\n"
                "  the server drops a session, the one used longest ago first.\n"
                "  --pack-most N (1 to %u; 1 without it): a make's chunk holds N requests at the most, each over\n"
                "  whole homes of its own: where the request the make takes next is a prompt's last make of text\n"
                "  over 2 homes or more, from position 0 or a turn behind its session's state with a ring of each\n"
                "  of the chunk's layers, the waiting requests alike with the fewest positions left join it while\n"
                "  their homes fit, each its state as made alone. Any other make is one request's.\n"
                "  --ssd-dir DIR --ssd-bytes N: the sessions' SSD tier. A session that gives way, for\n"
                "  --session-bytes or --sessions, writes its state to one file under DIR (opened O_DIRECT and\n"
                "  unlinked at once: it ends with the process) of N bytes at the most, the oldest records giving\n"
                "  way past them, and a later prompt of its tenant that continues it is a turn from it. DIR holds N\n"
                "  bytes free at the open or the server is refused. --ssd-write-mbps N (0 to 20000; %u without\n"
                "  it, 0 no bound): the tier's writes held to N MB a second; a state the writer has no room for in\n"
                "  its queue (%llu B) is dropped as without the tier.\n"
                "  --hold-ms N (%u without it; 0, no bound): a request held out of the make behind a request of\n"
                "  its tenant's that will leave a kept end within the ids they share is held N ms at the most,\n"
                "  then enters on its own, begun from what it reaches then (or refused there, full or cold, at\n"
                "  once); one that no hold brings under its cold bound is not held; one whose client left is\n"
                "  answered left and not made.\n"
                "  The other flags are dsv41-prefill-serve's. Every other flag is required but\n"
                "  a test's two: --post-laps N (1 to a chunk's layers) posts a make's chunk N laps at a time, each\n"
                "  post waited for, and --idle-laps N (8 or more, whole 8s) gives a chunk of the programs' table N\n"
                "  laps after its layers' that no post names.\n",
                floored.step, floored.floor, dsv41_pf_serve_in_place(npf_inplace_upper_laps).floor, floored.least,
                floored.grain, unsigned(TT_NPF_ENGRAM_HOME_ROWS), unsigned(npf_inplace_fork_reach), floored.grain,
                npf_inplace_end_bytes(npf_inplace_made_rings), npf_inplace_forks_thin, npf_pack_most,
                unsigned(dsv41_pf_ssd_mbps), (unsigned long long)dsv41_pf_ssd_queue_bytes,
                unsigned(dsv41_pf_serve_hold_ms));
            return npf_serve_usage;
        }
        Dsv41PfServeShape shape = dsv41_pf_serve_in_place(npf_inplace_laid_upper(laid));
        if (npf_short_program()) {
            shape.cold = shape.step = TT_EP32_CHIPS * 128u;
        }
        const uint32_t fork_places = npf_inplace_serve_fork_places(fork_bytes_text, sessions, forks, fork_rows);
        const NpfServeLimits bounds =
            dsv41_pf_serve_limits(connections, asks, most_ids, request_ms, sessions, image_rows);
        const Dsv41PfServeBounds held_to{
            forks,
            backlog,
            cold_rows,
            dsv41_pf_serve_session_bytes(session_bytes_text, shape.cold, dsv41_pf_serve_listed(shape, forks)),
            dsv41_pf_serve_in_place_last_from,
            pack_most,
            hold_ms};
        // A longer prompt is answered long by the listener, where the maker's refusal would end the server.
        const size_t most = size_t(npf_inplace_make_chunks) * npf_inplace_make_most;
        if (bounds.ids > most + 1u) {
            throw std::invalid_argument("npf in place serve: --ids is " + std::to_string(most + 1u) +
                                        " or fewer: a state is " + std::to_string(npf_inplace_make_chunks) +
                                        " chunks of positions at the most, and a step's token");
        }
        const NpfInplaceAsk ask{shares,    heat,        at_once,   chunk_ms,  laid,      forks,
                                fork_rows, fork_places, post_laps, idle_laps, image_rows};
        // The SSD tier, open for the server's run and closed behind it, whatever ends it.
        struct SsdOpen {
            ~SsdOpen() {
                dsv41_pf_ssd_close();
            }
        } ssd_open;
        if (!ssd_dir.empty()) {
            const uint64_t ssd_bytes = npf_serve_number("--ssd-bytes", ssd_bytes_text, UINT64_MAX);
            if (ssd_bytes < (1ull << 30)) {
                throw std::invalid_argument("npf in place serve: --ssd-bytes is 1 GiB or more, not " + ssd_bytes_text);
            }
            dsv41_pf_ssd_open(ssd_dir, ssd_bytes, uint64_t(ssd_mbps) * 1000000u, shape.least, shape.floor);
        }
        struct KvOpen {
            ~KvOpen() {
                dsv41_pf_kv_close();
            }
        } kv_open;
        if (kv_any) {
            const uint64_t kv_bytes = kv_bytes_text.empty()
                                          ? dsv41_pf_kv_default_bytes
                                          : npf_serve_number("--kv-bytes", kv_bytes_text, UINT64_MAX);
            dsv41_pf_kv_open(kv_listen, kv_peers, kv_put_peers, kv_secret, kv_bytes, shape);
        }
        return dsv41_pf_serve_serving(bounds, shape, held_to, false, {lock_path, listen, to, secret, limits},
                                      [&](const Dsv41PfServing &run) { npf_inplace_serve_run(ask, sessions, run); });
    } catch (const Dsv41PfMakeEnd &end) {
        std::fprintf(stderr, "error: dsv41 prefill serve: %s\n", end.words.c_str());
        return npf_serve_failed;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return npf_serve_failed;
    }
}

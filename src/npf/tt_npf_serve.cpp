// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The pipeline's server and its client, with their own entry points
// (npf_serve_main, npf_ask_main). The server is the live run (npf_live.h) with a socket in front of it: a request is
// a tenant's key, a hand-off's nonce, a decode server's receiver and a prompt's ids; the run admits it, lays its rows,
// reads its state at h and the server sends that state to that receiver's arrive port under the nonce by the
// hand-off's own send (dsv41_handoff_send_state), then answers with the outcome by name, counts and times. No id and
// no state byte meets a file or a log. `npf-ask` is the client, and a serving front's maker as it stands.
// A server sends to the receivers its command line names, each a decode server's with a secret and limits of its
// own: a request is checked and answered under its receiver's secret, so one decode server's front asks for no
// other's rooms.
//
// The wire: one request a connection, on loopback alone, every number little-endian.
//   The server's hello, 40 B: "NPFS", the version u16 (2), 0 u16, a challenge of 32 B.
//   The request, 104 B then its ids: "NPFA", the version u16, its images' count u16 (0 for a prompt of text), the
//     key u64, the nonce u64 (not 0), the ids' count u32, its receiver's loopback port u32, its own bound on its
//     cold rows u32 (0: none), its asks u32 (0, or npf_serve_asks_taken), a challenge of 32 B, a
//     MAC of 32 B; then the ids, 32 bits each; then each image's span, a Dsv41ImageSpan and its rows
//     (dsv41_image_wire.h), in the prompt's order.
//   A request's own bound: the rows past what a session of its tenant's holds of the prompt over which the server
//     answers cold and makes nothing, as it does past its own bound (dsv41-prefill-serve's --cold-rows). A front
//     asks so where a conversation's state is. A run with a store holds no session by a prompt's rows and answers
//     every request that brings a bound cold.
//   Version 1 had no bound (a request of 96 B). The two ends of one exchange are of one version: a client reads the
//     server's in its hello before it sends and ends `wire_version` where it is another's, and a server answers a
//     head of another version malformed.
//   A request that asks npf_serve_asks_taken is told when the run takes it into its work (NpfServe::entered: an
//     in-place server's make, a pipeline's run), before its response: 40 B, "NPFT", the version u16, 0 u16, a MAC
//     of 32 B of "npf-serve taken 1" and the request's challenge. A request refused at once (full, cold, ...) is
//     told nothing before its response. A server of a release before it answers a request that asks anything
//     malformed, so a client asks it only of a server it is told takes it (a front's maker row's taken=1).
//   The response, 128 B: "NPFR", the version u16, 0 u16, 18 words of 32 bits (NpfServeAnswer's in their order: the
//     outcome, the hand-off's word, the ids' count, h, the tail, what the store did, the tokens it went on from,
//     the rows run, then NpfServeTime's ten times in microseconds), the bytes read off the chips u64, the bytes the
//     hand-off carried u64, a MAC of 32 B.
// A request that names no receiver of the server's is closed unanswered: no secret is its answer's.
// The MACs are the hand-off's primitive under the receiver's hand-off's secret (HMAC-SHA-256, dsv41_hmac_sha256; the
// secret's file, dsv41_handoff_secret_file): the request's is of "npf-ask request 1", the server's challenge, the
// request's first 72 B and the SHA-256 of the ids' bytes and the spans' behind them; the response's of "npf-serve
// response 1", the request's challenge and the response's first 96 B. The hand-off's own HELLO and AUTH are frames of
// its two ends, which carry states and nothing else, so the same challenge and answer ride this exchange's own two
// messages; unlike the hand-off's, an answer here covers its message. Nothing is encrypted: loopback and the ssh
// forward are the boundary, as there.
//
// Included by tt_backend.cpp after tt_dsv41_handoff.cpp.

#include "vision/dsv41_image_wire.h"

#include <condition_variable>
#include <csignal>
#include <mutex>
#include <future>
#include <thread>

// `run` on the Galaxy, opened and closed around it (tt_backend.cpp, run_galaxy_grid_bench).
static void npf_serve_on_galaxy(const std::function<void(TtSimApi &, const EthPorts &, const EthGrid &)> &run);

namespace {

constexpr uint16_t npf_serve_version = 2;
constexpr size_t npf_serve_hello_bytes = 40, npf_serve_request_bytes = 104, npf_serve_response_bytes = 128;
constexpr size_t npf_serve_request_signed = 72, npf_serve_response_signed = 96;
// Where a request's challenge lies in it: its signed bytes' last 32.
constexpr size_t npf_serve_request_challenge = npf_serve_request_signed - 32u;
constexpr std::string_view npf_serve_hello_magic = "NPFS", npf_serve_request_magic = "NPFA";
constexpr std::string_view npf_serve_response_magic = "NPFR", npf_serve_taken_magic = "NPFT";
constexpr std::string_view npf_serve_request_tag = "npf-ask request 1", npf_serve_response_tag = "npf-serve response 1";
constexpr std::string_view npf_serve_taken_tag = "npf-serve taken 1";
// A request's asks word: tell it when the run takes it (the wire's "NPFT"). 0 asks nothing.
constexpr uint32_t npf_serve_asks_taken = 1;
// The taken word: its head and its MAC.
constexpr size_t npf_serve_taken_bytes = 40;

// What a request came to. The value goes in the response.
enum class NpfServeOutcome : uint32_t {
    attached,     // The decode server's receiver attached the state under the nonce.
    refused,      // That receiver refused it: the response's hand-off word says why.
    short_prompt, // No state: the prompt is all tail (h would be 0).
    long_prompt,  // Past the server's ids or a stream's tokens.
    unplaced,     // The store had no place or pages for it.
    keys,         // Not answered: a server has a key a tenant it can hold (npf_serve_keys). A response's number.
    full,         // As many requests are held as the server takes.
    spent,        // The run's passes no longer hold its rows: the server ends and is started again.
    stopping,     // The server was told to stop.
    failed,       // The state was read and the hand-off did not carry it.
    auth,         // The request, or the answer, is not under the secret.
    malformed,    // Not a request of this version.
    // The request's images are none the server takes: more rows than its bound or any where it takes none, a span
    // that is none a tower lays, or image words among the ids that are not the spans' own in their order.
    images,
    // No state: a launch of the prompt's rows stopped at a room of the device's select, which another server's
    // would as well. The server ends behind it as behind any launch that did not end right. Or the prompt's own
    // state would pass the bytes a server's sessions take (dsv41-prefill-serve's --session-bytes): answered before
    // any launch, and the server serves on.
    capacity,
    // No state, and nothing run: more of the prompt's rows are past what a session of its tenant's holds than the
    // server makes for one request. A conversation grown turn by turn stays under it.
    cold,
    // No state, and nothing run: its client left while it waited for the run's work (NpfServe::left). No client
    // reads it.
    left,
};
constexpr const char *npf_serve_outcome_names[] = {"attached", "refused",   "short",  "long",     "unplaced",
                                                   "keys",     "full",      "spent",  "stopping", "failed",
                                                   "auth",     "malformed", "images", "capacity", "cold",
                                                   "left"};
constexpr uint32_t npf_serve_outcomes = uint32_t(std::size(npf_serve_outcome_names));
// What the store did with a request (NpfReplayAdmit), by name; the word past them: the store was not asked.
constexpr const char *npf_serve_did_names[] = {"resumed", "forked", "started",  "restored",
                                               "short",   "long",   "unplaced", "none"};
constexpr uint32_t npf_serve_did_none = uint32_t(std::size(npf_serve_did_names)) - 1u;

// A response's times, each from the one before: the request whole at the server to the run's taking it, to its admit
// (behind its stream's last request), to its first pass's posting, to its last row's leaving the cache layer, to its
// state read off the chips (and of that the read itself), the conversion to decode's parts, the hand-off's image, the
// hand-off from its connect to the receiver's word; and the whole, to the response.
enum NpfServeTime : uint32_t {
    npf_serve_queue,
    npf_serve_admit,
    npf_serve_post,
    npf_serve_rows,
    npf_serve_read,
    npf_serve_read_own,
    npf_serve_convert,
    npf_serve_pack,
    npf_serve_carry,
    npf_serve_total,
    npf_serve_times,
};
constexpr const char *npf_serve_time_names[npf_serve_times] = {"queue",    "admit",   "post", "rows",  "read",
                                                               "read_own", "convert", "pack", "carry", "total"};

struct NpfServeAnswer {
    NpfServeOutcome outcome = NpfServeOutcome::failed;
    uint32_t handoff = 0; // Dsv41HandoffError's value, with attached and refused.
    uint32_t count = 0;   // The prompt's ids.
    uint32_t h = 0;       // The positions the state holds.
    uint32_t tail = 0;    // The prompt's ids past h and the step's token, which decode forces: count - 1 - h.
    uint32_t did = npf_serve_did_none;
    uint32_t held = 0; // The tokens the store went on from: the prefix cache's hit.
    uint32_t rows = 0; // The rows the pipeline ran for it.
    uint32_t us[npf_serve_times] = {};
    uint64_t read_bytes = 0, sent_bytes = 0;
};
constexpr size_t npf_serve_answer_words = 8u + npf_serve_times;
static_assert(8u + npf_serve_answer_words * 4u + 16u == npf_serve_response_signed);

void npf_serve_put(unsigned char *&at, uint64_t value, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) {
        *at++ = (unsigned char)(value >> (8u * i));
    }
}
uint64_t npf_serve_get(const unsigned char *&at, size_t bytes) {
    uint64_t value = 0;
    for (size_t i = 0; i < bytes; ++i) {
        value |= uint64_t(*at++) << (8u * i);
    }
    return value;
}
// A message's first 8 B, a request's with its images' count and any other's with 0, and whether `wire` begins
// with them.
void npf_serve_put_head(unsigned char *&at, std::string_view magic, uint32_t images) {
    at = std::copy(magic.begin(), magic.end(), at);
    npf_serve_put(at, npf_serve_version, 2u);
    npf_serve_put(at, images, 2u);
}
bool npf_serve_head_is(const unsigned char *wire, std::string_view magic, uint32_t images) {
    unsigned char head[8], *at = head;
    npf_serve_put_head(at, magic, images);
    return std::memcmp(wire, head, sizeof(head)) == 0;
}

// A request's images behind its ids: `count` spans, a Dsv41ImageSpan and its rows each, `size` bytes in all.
struct NpfServeSpans {
    uint32_t count = 0;
    const unsigned char *bytes = nullptr;
    size_t size = 0;
};
// The most images a request's head counts.
constexpr uint32_t npf_serve_images_most = UINT16_MAX;
// The bytes of spans of `rows` rows in all at most: a span is 4 rows or more.
constexpr size_t npf_serve_spans_room(uint32_t rows) {
    return size_t(rows) * dsv41_image_row_bytes + size_t(rows) / 4u * sizeof(Dsv41ImageSpan);
}
// The span that begins at `at` of `spans`' bytes, where those hold it whole and it is one a tower lays; null else.
// `at` is then behind it.
const Dsv41ImageSpan *npf_serve_span_at(const NpfServeSpans &spans, size_t &at) {
    Dsv41ImageSpan span{};
    if (spans.size - at < sizeof(span)) {
        return nullptr;
    }
    std::memcpy(&span, spans.bytes + at, sizeof(span));
    const size_t whole = sizeof(span) + size_t(span.rows) * dsv41_image_row_bytes;
    if (!dsv41_image_span_held(span) || spans.size - at < whole) {
        return nullptr;
    }
    const Dsv41ImageSpan *held = (const Dsv41ImageSpan *)(spans.bytes + at);
    at += whole;
    return held;
}
// Whether `spans`' bytes are its count's spans, whole, and nothing else.
bool npf_serve_spans_whole(const NpfServeSpans &spans) {
    size_t at = 0;
    uint32_t held = 0;
    while (held < spans.count && npf_serve_span_at(spans, at) != nullptr) {
        ++held;
    }
    return held == spans.count && at == spans.size;
}

// The MAC of a message's signed bytes under the secret: of the message's tag, the peer's challenge, the bytes and,
// for a request, the hash of its ids.
void npf_serve_mac(const std::vector<unsigned char> &secret, std::string_view tag, const unsigned char *challenge,
                   const unsigned char *bytes, size_t size, const Sha256::Digest *ids, unsigned char mac[32]) {
    unsigned char message[32u + 32u + npf_serve_response_signed + 32u], *at = message;
    at = std::copy(tag.begin(), tag.end(), at);
    at = std::copy(challenge, challenge + 32u, at);
    at = std::copy(bytes, bytes + size, at);
    if (ids != nullptr) {
        at = std::copy(ids->begin(), ids->end(), at);
    }
    dsv41_hmac_sha256(secret.data(), secret.size(), message, size_t(at - message), mac);
}
bool npf_serve_same_mac(const unsigned char *a, const unsigned char *b) {
    unsigned differs = 0;
    for (size_t i = 0; i < 32u; ++i) {
        differs |= unsigned(a[i] ^ b[i]);
    }
    return differs == 0u;
}
Sha256::Digest npf_serve_ids_hash(const int32_t *ids, uint32_t count, const NpfServeSpans &spans) {
    Sha256 sha;
    sha.add(ids, size_t(count) * sizeof(int32_t));
    sha.add(spans.bytes, spans.size);
    return sha.finish();
}

void npf_serve_response_put(const NpfServeAnswer &answer, const std::vector<unsigned char> &secret,
                            const unsigned char *challenge, unsigned char wire[npf_serve_response_bytes]) {
    unsigned char *at = wire;
    npf_serve_put_head(at, npf_serve_response_magic, 0u);
    for (uint32_t word : {uint32_t(answer.outcome), answer.handoff, answer.count, answer.h, answer.tail, answer.did,
                          answer.held, answer.rows}) {
        npf_serve_put(at, word, 4u);
    }
    for (uint32_t us : answer.us) {
        npf_serve_put(at, us, 4u);
    }
    npf_serve_put(at, answer.read_bytes, 8u);
    npf_serve_put(at, answer.sent_bytes, 8u);
    npf_serve_mac(secret, npf_serve_response_tag, challenge, wire, npf_serve_response_signed, nullptr, at);
}
// The response's answer, or false where it is no response of this version or names no outcome. Its MAC is its
// caller's to check.
bool npf_serve_response_get(const unsigned char wire[npf_serve_response_bytes], NpfServeAnswer &answer) {
    const unsigned char *at = wire + 8u;
    uint32_t *const words[] = {&answer.handoff, &answer.count, &answer.h,   &answer.tail,
                               &answer.did,     &answer.held,  &answer.rows};
    const uint32_t outcome = uint32_t(npf_serve_get(at, 4u));
    answer.outcome = NpfServeOutcome(outcome);
    for (uint32_t *word : words) {
        *word = uint32_t(npf_serve_get(at, 4u));
    }
    for (uint32_t &us : answer.us) {
        us = uint32_t(npf_serve_get(at, 4u));
    }
    answer.read_bytes = npf_serve_get(at, 8u);
    answer.sent_bytes = npf_serve_get(at, 8u);
    return npf_serve_head_is(wire, npf_serve_response_magic, 0u) && outcome < npf_serve_outcomes &&
           answer.did <= npf_serve_did_none && answer.handoff < dsv41_handoff_errors;
}

using NpfServeClock = std::chrono::steady_clock;
uint32_t npf_serve_us(double seconds) {
    return uint32_t(std::clamp(seconds * 1e6, 0.0, double(UINT32_MAX)));
}
double npf_serve_since(NpfServeClock::time_point begin) {
    return std::chrono::duration<double>(NpfServeClock::now() - begin).count();
}

// `size` bytes read from or written to a socket as the hand-off's pump holds one (dsv41_handoff_socket), by
// `deadline`. False: the peer left, the socket failed or the time passed.
bool npf_serve_move(int fd, unsigned char *bytes, size_t size, bool writes, NpfServeClock::time_point deadline) {
    for (size_t done = 0; done < size;) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - NpfServeClock::now());
        pollfd waiting = {fd, short(writes ? POLLOUT : POLLIN), 0};
        if (left.count() <= 0) {
            return false;
        }
        if (poll(&waiting, 1, int(std::min<int64_t>(left.count(), 1000))) < 0 && errno != EINTR) {
            return false;
        }
        const ssize_t moved =
            writes ? send(fd, bytes + done, size - done, MSG_NOSIGNAL) : recv(fd, bytes + done, size - done, 0);
        if ((moved == 0 && !writes) || (moved < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
            return false;
        }
        done += size_t(std::max<ssize_t>(moved, 0));
    }
    return true;
}

// A decode server's receiver: the loopback port its states go to, by which a request names it, and the hand-off's
// secret and limits of its own.
struct NpfServeReceiver {
    sockaddr_in to;
    std::vector<unsigned char> secret;
    Dsv41HandoffLimits limits;
};

// The server's bounds, none with a default.
struct NpfServeLimits {
    uint32_t connections; // Sockets at once, a thread and a state's room each.
    uint32_t asks;        // Requests held at once, waiting, in the run or handed off: one more is answered full.
    uint32_t ids;         // A prompt's ids.
    uint32_t request_ms;  // From a connection's accept to its request's last byte, and again for a response's write.
    uint32_t kept;        // Attached states held for the next one's delta, a receiver's room each.
    uint32_t image_rows;  // A request's images' spans' rows in all; 0: a request with images is answered `images`.
};

// The keys of a server that holds `asks` requests at once over a store of `places` places: one a stream the chips
// hold, a place each but the filler's, and one a request held. Tenants with rows on the chips or a request in the
// run are never more, so none is without a key. A key is a word and two bytes of the host's table, a stream's tag
// in the store and nothing on the chips.
constexpr uint32_t npf_serve_keys(uint32_t places, uint32_t asks) {
    return places - 1u + asks;
}

// The tenants' words by the store's keys: a tenant's requests share rows with no other's (NpfReplayStore::admit
// goes by the key). A word new to the table takes a key no word has, or one whose tenant has no stream on the chips
// and no request in the run: with npf_serve_keys of them there is always one. So no tenant is refused for a key,
// and what a new tenant's stream displaces is the store's own choice among every tenant's, the stream unused
// longest (NpfReplayStore::place_for); a tenant whose streams all went so starts from nothing, under whichever key.
struct NpfServeKeys {
    static constexpr uint32_t none = UINT32_MAX;
    std::vector<uint64_t> words;
    std::vector<uint8_t> named, used;

    explicit NpfServeKeys(uint32_t keys) : words(keys), named(keys), used(keys) {}
    uint32_t first(const std::vector<uint8_t> &flags, uint8_t flag, uint64_t word, bool any) const {
        for (uint32_t key = 0; key < words.size(); ++key) {
            if (flags[key] == flag && (any || words[key] == word)) {
                return key;
            }
        }
        return none;
    }
    uint32_t key_of(uint64_t word, const NpfLive &live) {
        uint32_t key = first(named, 1u, word, false);
        if (key != none) {
            return key;
        }
        if (first(named, 0u, 0u, true) == none) {
            std::fill(used.begin(), used.end(), uint8_t(0));
            for (const NpfReplayStream &s : live.store.streams) {
                if (s.ends != 0u && s.key < used.size()) {
                    used[s.key] = 1u;
                }
            }
            for (const NpfLiveRequest &r : live.requests) {
                used[r.request.key] = NpfLive::settles(r.stage) ? used[r.request.key] : uint8_t(1);
            }
            named = used;
        }
        key = first(named, 0u, 0u, true);
        if (key == none) {
            throw std::logic_error("npf serve: no key is free with one a stream on the chips and one a request held");
        }
        named[key] = 1u;
        words[key] = word;
        return key;
    }
};

// What the run gives a state's read beside the request: the bytes off the chips, when its first pass was posted and
// its last row left the cache layer (the run's clock; its admit's time with no rows to lay), and the read's and the
// conversion's seconds.
struct NpfServeRead {
    size_t bytes;
    double posted, gone, read_seconds, convert_seconds;
};

// What a run with no store gives a made state beside it (NpfServe::made): the positions its stream held on the chips
// before the request, the positions the state holds (the prompt's ids past them and the step's token are decode's
// tail), and the seconds of the request's lay, its rows on the chips and its state's read. Its bytes off the chips
// are not counted: the answer's are 0.
struct NpfServeMade {
    uint32_t held, positions;
    double lay_seconds, rows_seconds, read_seconds;
};

// A request a run with no store has taken (NpfServe::take): its thread's ticket, its tenant's key, its ids and its
// images' spans, the thread's own, and its own bound on its cold rows (0: none).
struct NpfServeTaken {
    uint32_t ticket;
    uint64_t key;
    const int32_t *ids;
    uint32_t count;
    NpfServeSpans spans;
    uint32_t cold_rows;
};

// The server: `connections` threads behind one listener, a connection a request, and the run's side of them. A
// thread takes a request whole into its own room, checks its MAC, queues it and waits; the run's thread takes the
// queue each turn (feed), gives a read state to its request's thread (read) and ends (end); that thread sends the
// state by the hand-off and answers. The socket threads never touch the store, and the run's thread never a
// socket. All its memory is taken when it is made, but what a hand-off's image and sender take a state and the
// ids of the last states attached, kept for the next ones' deltas.
class NpfServe {
  public:
    NpfServe(const NpfServeLimits &limits, const NpfReplayLimits &store, int listener,
             const std::vector<NpfServeReceiver> &receivers, const volatile std::sig_atomic_t &stop)
        : limits_(limits), listener_(listener), receivers_(receivers), stop_(stop),
          keys_(npf_serve_keys(store.places, limits.asks)) {
        if (limits.connections == 0u || limits.asks == 0u || limits.asks > limits.connections || limits.ids < 2u ||
            limits.request_ms == 0u || limits.kept == 0u) {
            throw std::invalid_argument("npf serve: connections, asks of them at most, ids of 2 or more, "
                                        "request_ms and kept are each 1 or more");
        }
        asks_.resize(limits.connections);
        for (Ask &ask : asks_) {
            ask.ids.resize(limits.ids);
            ask.state = npf_state_room(store.most_tokens);
            // Not cleared: a page is touched when a span first reaches it.
            ask.spans_room.reset(new unsigned char[npf_serve_spans_room(limits.image_rows)]);
        }
        queue_.reserve(limits.connections);
        const char *setting = std::getenv("TT_LAB_ROOM_ARCHIVE_MIB");
        if (setting && std::getenv("TT_LAB_ROOM_BASES")) {
            const char *end = setting + std::strlen(setting);
            size_t mib = 0;
            const auto parsed = std::from_chars(setting, end, mib);
            if (parsed.ec == std::errc{} && parsed.ptr == end && mib && mib <= 16384) {
                // Budget one ID per list position, independently bounded to 64 MiB.
                history_limit_ = std::min<size_t>((mib << 20) / 900, 16u << 20);
                history_.reserve(4096);
            }
        }
    }
    NpfServe(const NpfServe &) = delete;
    ~NpfServe() {
        quit_ = true;
        for (std::thread &thread : threads_) {
            thread.join();
        }
        for (auto &base : history_) explicit_bzero(base.ids.data(), base.ids.size() * sizeof(uint32_t));
    }

    // The run's turn: answers what the store did not run or the run no longer holds, forgets what is settled, and
    // gives the run the requests that wait, in their order. False once no more will come: the server is stopping or
    // the run is spent. A stopping server's run is told to stop. The first turn opens the listener's threads.
    bool feed(NpfLive &live, double now) {
        std::unique_lock lock(mutex_);
        if (open()) {
            std::printf("npf serve: the run has begun, %u passes of %u rows; taking requests\n", live.passes,
                        live.store.limits.pass_rows);
            std::fflush(stdout);
        }
        for (const NpfLiveRequest &r : live.requests) {
            Ask &ask = asks_[r.ticket];
            if (ask.stage != Stage::running || r.stage == NpfLiveStage::read || !NpfLive::settles(r.stage)) {
                continue;
            }
            spent_ = spent_ || r.stage == NpfLiveStage::late;
            ask.answer.did = r.stage == NpfLiveStage::late ? npf_serve_did_none : uint32_t(r.did.did);
            settle(ask, r.stage == NpfLiveStage::late                ? NpfServeOutcome::spent
                        : r.did.did == NpfReplayAdmit::short_request ? NpfServeOutcome::short_prompt
                        : r.did.did == NpfReplayAdmit::long_request  ? NpfServeOutcome::long_prompt
                                                                     : NpfServeOutcome::unplaced);
        }
        live.forget();
        for (uint32_t at : queue_) {
            Ask &ask = asks_[at];
            if (ask.cold_rows != 0u) {
                settle(ask, NpfServeOutcome::cold);
                continue;
            }
            const uint32_t key = keys_.key_of(ask.key, live);
            ask.answer.us[npf_serve_queue] = npf_serve_us(npf_serve_since(ask.received));
            ask.stage = Stage::running;
            ask.entered = true;
            live.arrive({key, ask.ids.data(), ask.count}, now, at);
        }
        queue_.clear();
        stopping_ = stopping_ || stop_ != 0;
        if (stopping_) {
            live.stop();
        }
        changed_.notify_all();
        return !(stopping_ || spent_);
    }
    // A request's state is read, in `state`: it is its thread's to hand off, and `state` takes that thread's room.
    void read(const NpfLiveRequest &r, Dsv41UserState &state, const NpfServeRead &times) {
        Ask &ask = asks_[r.ticket];
        NpfServeAnswer &answer = ask.answer;
        answer.h = r.did.end;
        answer.tail = ask.count - 1u - r.did.end;
        answer.did = uint32_t(r.did.did);
        answer.held = r.did.held;
        answer.rows = r.did.end - r.did.held;
        answer.read_bytes = times.bytes;
        const double read_began = r.read - times.convert_seconds;
        answer.us[npf_serve_admit] = npf_serve_us(r.admitted - r.arrived);
        answer.us[npf_serve_post] = npf_serve_us(times.posted - r.admitted);
        answer.us[npf_serve_rows] = npf_serve_us(times.gone - times.posted);
        answer.us[npf_serve_read] = npf_serve_us(read_began - times.gone);
        answer.us[npf_serve_read_own] = npf_serve_us(times.read_seconds);
        answer.us[npf_serve_convert] = npf_serve_us(times.convert_seconds);
        std::swap(ask.state, state);
        std::unique_lock lock(mutex_);
        ask.stage = Stage::read;
        changed_.notify_all();
    }
    // The turn of a run with no store of streams (dsv41-prefill-serve): the request that has waited longest, which
    // the run then answers by made or refuse; with `wait` it waits for one, and without it none where none waits.
    // None once the server is told to stop. The first turn opens the listener's threads.
    std::optional<NpfServeTaken> take(bool wait) {
        std::unique_lock lock(mutex_);
        (void)open();
        while (wait && queue_.empty() && stop_ == 0) {
            changed_.wait_for(lock, std::chrono::milliseconds(20));
        }
        stopping_ = stop_ != 0;
        if (stopping_ || queue_.empty()) {
            return std::nullopt;
        }
        const uint32_t at = queue_.front();
        queue_.erase(queue_.begin());
        Ask &ask = asks_[at];
        ask.answer.us[npf_serve_queue] = npf_serve_us(npf_serve_since(ask.received));
        ask.stage = Stage::running;
        return NpfServeTaken{at, ask.key, ask.ids.data(), ask.count, ask.spans, ask.cold_rows};
    }
    // The absolute deadline starts when the oldest authenticated request entered the queue.
    bool wait_for_pack(uint32_t oldest, std::chrono::milliseconds budget) {
        std::unique_lock lock(mutex_);
        changed_.wait_until(lock, asks_[oldest].received + budget, [&] { return !queue_.empty() || stop_ != 0; });
        return stop_ == 0 && !queue_.empty();
    }
    // A taken request's state is made, in `state`: it is its thread's to hand off, and `state` takes that thread's
    // room.
    void made(uint32_t ticket, Dsv41UserState &state, const NpfServeMade &made) {
        Ask &ask = asks_[ticket];
        answer_made(ask, made);
        std::swap(ask.state, state);
        std::unique_lock lock(mutex_);
        ask.stage = Stage::read;
        changed_.notify_all();
    }
    // A taken request's state is made and lent: `state` is its thread's to hand off and stays its lender's, who
    // leaves it as it is while the request holds it (lends).
    bool lend(uint32_t ticket, const Dsv41UserState &state, const NpfServeMade &made, bool check_shared = false) {
        Ask &ask = asks_[ticket];
        answer_made(ask, made);
        std::unique_lock lock(mutex_);
        const bool shared = check_shared && std::any_of(asks_.begin(), asks_.end(),
                                                        [&](const Ask &a) { return a.lent == &state; });
        ask.lent = &state;
        ask.stage = Stage::read;
        changed_.notify_all();
        return shared;
    }
    // A completed state is immutable until the last handoff releases it.
    bool lends(const Dsv41UserState *state) const {
        std::unique_lock lock(mutex_);
        return std::any_of(asks_.begin(), asks_.end(), [state](const Ask &ask) { return ask.lent == state; });
    }
    // Waits until no request holds a lent state: its lender may then end.
    void await_lent() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] {
            return std::none_of(asks_.begin(), asks_.end(), [](const Ask &ask) { return ask.lent != nullptr; });
        });
    }
    // A taken request is in the run's work (an in-place server's make): one that asked is told so (the wire's
    // "NPFT") before its response.
    void entered(uint32_t ticket) {
        std::unique_lock lock(mutex_);
        asks_[ticket].entered = true;
        changed_.notify_all();
    }
    // Whether a taken request's client has left (its connection's read end closed) while it waited: the run need
    // make nothing of it (refuse, left).
    bool left(uint32_t ticket) const {
        std::unique_lock lock(mutex_);
        return asks_[ticket].left;
    }
    // A taken request the run makes no state of is answered `outcome`; `held` names the prefix tokens this server holds
    // for it where known (reported on a cold refusal so a front can fall back to the best-held maker).
    void refuse(uint32_t ticket, NpfServeOutcome outcome, uint32_t held = 0u) {
        std::unique_lock lock(mutex_);
        asks_[ticket].answer.held = held;
        settle(asks_[ticket], outcome);
        changed_.notify_all();
    }
    // The run has ended: what it still held is answered `outcome`, and no request is taken from here on.
    void end(NpfServeOutcome outcome) {
        std::unique_lock lock(mutex_);
        ended_ = true;
        for (Ask &ask : asks_) {
            if (ask.stage == Stage::queued || ask.stage == Stage::running) {
                settle(ask, outcome);
            }
        }
        queue_.clear();
        changed_.notify_all();
    }
    bool spent() const {
        std::unique_lock lock(mutex_);
        return spent_;
    }
    // The requests held, and those answered by each outcome so far.
    uint32_t held() const {
        std::unique_lock lock(mutex_);
        return held_;
    }
    uint64_t answered(NpfServeOutcome outcome) const {
        std::unique_lock lock(mutex_);
        return answered_[size_t(outcome)];
    }

  private:
    enum class Stage : uint8_t {
        idle,
        queued,  // Whole and checked, for the run's next turn.
        running, // The run's.
        read,    // Its state is in its room, for its thread to hand off.
        settled, // Its answer is laid, for its thread to write.
    };
    // A thread's request: its ids in its own room until its answer (the state's step token is not among those the
    // store keeps), and its state's room.
    struct Ask {
        Stage stage = Stage::idle;
        const NpfServeReceiver *receiver = nullptr;
        uint64_t key = 0, nonce = 0;
        uint32_t count = 0, cold_rows = 0;
        std::vector<int32_t> ids;
        // Its images' spans, in the room taken for them.
        std::unique_ptr<unsigned char[]> spans_room;
        NpfServeSpans spans;
        Dsv41UserState state;
        // A state lent for the hand-off (lend) in the room's place; none, the room's.
        const Dsv41UserState *lent = nullptr;
        NpfServeAnswer answer;
        NpfServeClock::time_point received;
        // Whether it asked to be told when the run takes it, the run has, and it was told; and whether its client
        // closed its end while it waited.
        bool tells_taken = false, entered = false, told_taken = false, left = false;
    };

    // The listener's threads, opened by the run's first turn: whether this turn opened them. With the lock held.
    bool open() {
        if (!threads_.empty()) {
            return false;
        }
        for (uint32_t at = 0; at < limits_.connections; ++at) {
            threads_.emplace_back([this, at] { serve(at); });
        }
        return true;
    }
    // With the lock held.
    void settle(Ask &ask, NpfServeOutcome outcome) {
        ask.answer.outcome = outcome;
        ask.stage = Stage::settled;
    }
    // Why a request is not taken as the server stands, or attached where it is. With the lock held.
    NpfServeOutcome refusal() const {
        return ended_ && !spent_       ? NpfServeOutcome::stopping
               : stopping_ || stop_    ? NpfServeOutcome::stopping
               : spent_ || ended_      ? NpfServeOutcome::spent
               : held_ == limits_.asks ? NpfServeOutcome::full
                                       : NpfServeOutcome::attached;
    }
    void answer(int fd, const Ask &ask, const unsigned char *challenge) {
        unsigned char wire[npf_serve_response_bytes];
        npf_serve_response_put(ask.answer, ask.receiver->secret, challenge, wire);
        (void)npf_serve_move(fd, wire, sizeof(wire), true,
                             NpfServeClock::now() + std::chrono::milliseconds(limits_.request_ms));
    }
    // A made state's counts and times into its request's answer.
    static void answer_made(Ask &ask, const NpfServeMade &made) {
        NpfServeAnswer &answer = ask.answer;
        answer.h = made.positions;
        answer.tail = ask.count - 1u - made.positions;
        answer.did = uint32_t(made.held != 0u ? NpfReplayAdmit::resumed : NpfReplayAdmit::started);
        answer.held = made.held;
        answer.rows = answer.h - made.held;
        answer.us[npf_serve_post] = npf_serve_us(made.lay_seconds);
        answer.us[npf_serve_rows] = npf_serve_us(made.rows_seconds);
        answer.us[npf_serve_read] = npf_serve_us(made.read_seconds);
        answer.us[npf_serve_read_own] = answer.us[npf_serve_read];
    }
    // A state this server attached, a tenant's, which its receiver's room keeps under the nonce: its ids and the
    // hash the receiver said of it as sent.
    struct Kept {
        const NpfServeReceiver *receiver = nullptr;
        uint64_t key = 0, nonce = 0;
        std::vector<uint32_t> ids;
        Sha256::Digest said{};
        bool text = false;
    };
    // The kept state of the request's tenant under its nonce at its receiver, taken out: a hand-off of another
    // request to that room meanwhile finds none.
    std::optional<Kept> take_kept(const Ask &ask) {
        std::unique_lock lock(mutex_);
        const auto at = std::find_if(kept_.begin(), kept_.end(), [&](const Kept &each) {
            return each.receiver == ask.receiver && each.key == ask.key && each.nonce == ask.nonce;
        });
        if (at == kept_.end()) {
            return std::nullopt;
        }
        Kept taken = std::move(*at);
        kept_.erase(at);
        return taken;
    }
    // An attached state is the one its receiver's room keeps under the nonce, whatever that room kept; past the
    // server's bound the state attached longest ago gives way.
    // Keep bounded text hints for displaced rooms. A hint is advisory only.
    // It never grants input cache credit or allows the receiver to skip validation.
    void displaced(Kept &base) {
        if (!history_limit_ || !base.text || base.ids.size() <= dsv41_kept_align ||
            base.ids.capacity() > history_limit_) return;
        while (history_.size() >= 4096 || history_ids_ > history_limit_ - base.ids.capacity()) {
            auto &old = history_.front();
            history_ids_ -= old.ids.capacity();
            explicit_bzero(old.ids.data(), old.ids.size() * sizeof(uint32_t));
            history_.erase(history_.begin());
        }
        history_ids_ += base.ids.capacity();
        history_.push_back(std::move(base));
    }
    void keep(Kept attached) {
        std::unique_lock lock(mutex_);
        const auto old = std::find_if(kept_.begin(), kept_.end(), [&](const Kept &each) {
            return each.receiver == attached.receiver && each.nonce == attached.nonce;
        });
        if (old != kept_.end()) {
            displaced(*old);
            kept_.erase(old);
        }
        if (kept_.size() == limits_.kept) {
            displaced(kept_.front());
            kept_.erase(kept_.begin());
        }
        kept_.push_back(std::move(attached));
    }
    struct BaseOffer {
        uint32_t held = 0;
        Sha256::Digest hash{};
    };
    BaseOffer base_offer(const Ask &ask, const Dsv41UserState &state, bool share) {
        if (!share) {
            const auto base = take_kept(ask);
            return base ? BaseOffer{held_of(state, *base), base->said} : BaseOffer{};
        }
        std::lock_guard lock(mutex_);
        BaseOffer best{};
        for (const Kept &base : kept_) {
            if (base.receiver != ask.receiver || base.key != ask.key || (!base.text && base.nonce != ask.nonce))
                continue;
            const uint32_t held = held_of(state, base);
            if (held > best.held || (held && held == best.held && base.nonce == ask.nonce))
                best = {held, base.said};
        }
        for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
            if (it->receiver != ask.receiver || it->key != ask.key) continue;
            const uint32_t held = held_of(state, *it);
            if (held > best.held) best = {held, it->said};
        }
        return best;
    }
    // A receiver can splice any common whole grain from this exact base when its destination is at
    // least as long. Ignore the base's step token. Keep the established image path for image prefixes.
    static uint32_t held_of(const Dsv41UserState &state, const Kept &base) {
        if (base.ids.empty() || state.tokens.size() < base.ids.size()) return 0u;
        const size_t cached = (base.ids.size() - 1u) / dsv41_kept_align * dsv41_kept_align;
        const auto end = base.ids.begin() + ptrdiff_t(cached);
        const auto common = std::mismatch(base.ids.begin(), end, state.tokens.begin()).first;
        if (common == end) return uint32_t(cached);
        const size_t held = size_t(common - base.ids.begin()) / dsv41_kept_align * dsv41_kept_align;
        if (std::any_of(base.ids.begin(), base.ids.begin() + ptrdiff_t(held), dsv41_image_word_is)) return 0u;
        return uint32_t(held);
    }
    // The rows of a request's image words from its state's step's token, at `positions`, on, in their order, of its
    // spans: decode's tail runs on them (Dsv41HandoffRecord tail_rows). None for a prompt with no word there. Throws
    // where the spans hold no row of one.
    static std::vector<const uint16_t *> tail_rows(const Ask &ask, size_t positions) {
        const int32_t *ids = ask.ids.data(), *end = ids + ask.count;
        if (positions >= ask.count || std::none_of(ids + positions, end, dsv41_image_word_is)) {
            return {};
        }
        std::vector<const uint16_t *> rows(ask.count);
        if (!dsv41_image_word_rows(ids, ask.count, ask.spans.bytes, ask.spans.size, ask.spans.count, rows.data())) {
            throw std::runtime_error("npf serve: a request's image words past its state are not its spans' own");
        }
        rows.erase(rows.begin(), rows.begin() + ptrdiff_t(positions));
        std::erase(rows, nullptr);
        return rows;
    }
    // The state in a request's room to its receiver's decode server under the request's nonce, by the hand-off's
    // send: as a delta where it continues the state the receiver's room keeps of this server's last hand-off there,
    // the same tenant's under the nonce, and whole where it does not or the receiver refuses the delta. Either brings
    // the rows of the image words of its tail (tail_rows).
    void hand_off(Ask &ask, std::string &hash) {
        NpfServeAnswer &answer = ask.answer;
        const NpfServeReceiver &receiver = *ask.receiver;
        try {
            const auto began = NpfServeClock::now();
            const Dsv41UserState &state = ask.lent != nullptr ? *ask.lent : ask.state;
            const bool scoped = ask.key && std::getenv("TT_LAB_ROOM_BASES");
            const bool text = scoped && !ask.spans.count &&
                              std::none_of(state.tokens.begin(), state.tokens.end(), dsv41_image_word_is);
            const BaseOffer base = base_offer(ask, state, text);
            const uint32_t held = base.held;
            Dsv41PrefixKey tenant{};
            if (scoped) {
                unsigned char identity[24] = "npf-room-base-v1";
                std::memcpy(identity + 16, &ask.key, sizeof(ask.key));
                dsv41_hmac_sha256(receiver.secret.data(), receiver.secret.size(), identity, sizeof(identity), tenant.bytes);
            }
            const std::vector<const uint16_t *> tail = tail_rows(ask, state.tokens.size() - 1u);
            std::vector<Dsv41HandoffSpan> loan;
            auto *borrow = tail.empty() && !ask.spans.count && std::getenv("TT_LAB_LOAN_WIRE") ? &loan : nullptr;
            Dsv41StateImage image = dsv41_handoff_state_image(state, held, base.hash, borrow);
            const auto bytes = [&]() {
                return size_t(dsv41_handoff_state_map(image.record, dsv41_handoff_state_shape()).bytes);
            };
            image.record.key = tenant;
            dsv41_handoff_tail_image(image, tail.data(), tail.size());
            answer.us[npf_serve_pack] = npf_serve_us(npf_serve_since(began));
            const Dsv41HandoffRules rules = dsv41_handoff_state_rules(receiver.limits, receiver.secret, STDERR_FILENO);
            Sha256::Digest said{};
            // Each connection owns one immutable image until both consumers finish. Join even on
            // refusal before rebuilding it for the full retry. A failed send unwinds the future first.
            const auto send = [&]() {
                const auto digest = [&]() {
                    if (!loan.empty()) {
                        Sha256 sha;
                        if (image.record.cached) sha.add(image.record.base_hash, sizeof(image.record.base_hash));
                        for (const auto &part : loan) sha.add(part.bytes, part.size);
                        sha.add(image.ids.data(), image.ids.size() * sizeof(int32_t));
                        return sha.finish();
                    }
                    return dsv41_handoff_state_hash(image.record, image.bytes.data(), image.bytes.size(),
                                                   image.ids.data());
                };
                std::future<Sha256::Digest> pending;
                if (std::getenv("TT_LAB_OVERLAP_DIGEST")) {
                    pending = std::async(std::launch::async | std::launch::deferred, digest);
                }
                const Dsv41StateSent result = dsv41_handoff_send_state(image, rules, receiver.to, ask.nonce, loan);
                const auto ack = NpfServeClock::now();
                said = pending.valid() ? pending.get() : digest();
                if (std::getenv("TT_LAB_DIGEST_TIMING")) {
                    std::printf("npf digest: %zu B, post-ack %.3f ms\n", bytes(),
                                npf_serve_since(ack) * 1000.);
                }
                return result;
            };
            Dsv41StateSent sent = send();
            if (held != 0u) {
                std::printf("npf serve: a delta onto %u positions its receiver keeps, %zu B of parts: %s\n", held,
                            bytes(),
                            sent.error == Dsv41HandoffError::none ? "attached" : dsv41_handoff_error_name(sent.error));
            }
            if (held != 0u && sent.error != Dsv41HandoffError::none) {
                const double refused = sent.seconds;
                image = dsv41_handoff_state_image(state, 0u, {}, borrow);
                image.record.key = tenant;
                dsv41_handoff_tail_image(image, tail.data(), tail.size());
                sent = send();
                sent.seconds += refused;
            }
            answer.us[npf_serve_carry] = npf_serve_us(sent.seconds);
            answer.sent_bytes = sent.size.bytes;
            answer.handoff = uint32_t(sent.error);
            answer.outcome =
                sent.error == Dsv41HandoffError::none ? NpfServeOutcome::attached : NpfServeOutcome::refused;
            hash = Sha256::hex(said);
            if (sent.error == Dsv41HandoffError::none) {
                keep(Kept{&receiver, ask.key, ask.nonce, state.tokens, said, text});
            }
        } catch (const std::exception &error) {
            answer.outcome = NpfServeOutcome::failed;
            std::fprintf(stderr, "npf serve: a hand-off failed: %s\n", error.what());
        }
    }
    // One connection, from its hello to its close: thread `at`'s.
    void connection(int fd, uint32_t at) {
        Ask &ask = asks_[at];
        unsigned char hello[npf_serve_hello_bytes], *laid = hello, request[npf_serve_request_bytes], mac[32];
        const auto deadline = NpfServeClock::now() + std::chrono::milliseconds(limits_.request_ms);
        npf_serve_put_head(laid, npf_serve_hello_magic, 0u);
        if (!dsv41_handoff_challenge(laid) || !npf_serve_move(fd, hello, sizeof(hello), true, deadline) ||
            !npf_serve_move(fd, request, sizeof(request), false, deadline)) {
            return;
        }
        const unsigned char *word = request + 8u, *const challenge = request + npf_serve_request_challenge;
        ask.key = npf_serve_get(word, 8u);
        ask.nonce = npf_serve_get(word, 8u);
        ask.count = uint32_t(npf_serve_get(word, 4u));
        const uint32_t port = uint32_t(npf_serve_get(word, 4u));
        ask.cold_rows = uint32_t(npf_serve_get(word, 4u));
        const uint32_t asked = uint32_t(npf_serve_get(word, 4u));
        const bool padded = asked == 0u || asked == npf_serve_asks_taken;
        const auto named = std::find_if(receivers_.begin(), receivers_.end(),
                                        [&](const NpfServeReceiver &each) { return ntohs(each.to.sin_port) == port; });
        if (named == receivers_.end()) {
            std::printf("npf serve: a request names a receiver at port %u, none of this server's: closed unanswered\n",
                        port);
            std::fflush(stdout);
            return;
        }
        ask.receiver = &*named;
        ask.tells_taken = asked == npf_serve_asks_taken;
        ask.entered = ask.told_taken = ask.left = false;
        ask.answer = {};
        ask.answer.count = ask.count;
        const uint32_t images = uint32_t(request[6]) | uint32_t(request[7]) << 8;
        ask.spans = {images, ask.spans_room.get(), 0u};
        const bool formed =
            npf_serve_head_is(request, npf_serve_request_magic, images) && ask.nonce != 0u && ask.count != 0u && padded;
        if (!formed || ask.count > limits_.ids) {
            ask.answer.outcome = formed ? NpfServeOutcome::long_prompt : NpfServeOutcome::malformed;
            count_and_answer(fd, ask, challenge, "");
            return;
        }
        if (!npf_serve_move(fd, (unsigned char *)ask.ids.data(), size_t(ask.count) * 4u, false, deadline)) {
            return;
        }
        if (!read_spans(fd, ask, deadline)) {
            ask.answer.outcome = NpfServeOutcome::images;
            count_and_answer(fd, ask, challenge, "");
            return;
        }
        const Sha256::Digest ids = npf_serve_ids_hash(ask.ids.data(), ask.count, ask.spans);
        npf_serve_mac(ask.receiver->secret, npf_serve_request_tag, hello + 8u, request, npf_serve_request_signed, &ids,
                      mac);
        ask.received = NpfServeClock::now();
        {
            std::unique_lock lock(mutex_);
            const bool ours = npf_serve_same_mac(mac, request + npf_serve_request_signed);
            ask.answer.outcome = ours ? refusal() : NpfServeOutcome::auth;
            if (ask.answer.outcome == NpfServeOutcome::attached) {
                ask.stage = Stage::queued;
                queue_.push_back(at);
                ++held_;
                changed_.notify_all();
                wait_answer(lock, fd, ask, challenge);
            }
        }
        std::string hash;
        char gone = 0;
        // A client that left takes no state: its room at the decode server may be another request's by now.
        const bool left = ask.stage == Stage::read && recv(fd, &gone, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
        if (ask.stage == Stage::read && !left) {
            hand_off(ask, hash);
        }
        if (left) {
            std::printf("npf serve: a request's client left before its state's hand-off: %u ids, h %u; not sent\n",
                        ask.count, ask.answer.h);
            std::fflush(stdout);
        }
        if (!left) {
            ask.answer.us[npf_serve_total] = npf_serve_us(npf_serve_since(ask.received));
            count_and_answer(fd, ask, challenge, hash);
        }
        std::unique_lock lock(mutex_);
        held_ -= ask.stage == Stage::idle ? 0u : 1u;
        ask.stage = Stage::idle;
        ask.lent = nullptr;
        changed_.notify_all();
    }
    // Waits, the lock held, for a queued request's state or answer. One that asked is told when the run takes it
    // (taken), at once; one not yet in the run's work whose client closed its end is marked left, which the run may
    // answer without making it (an in-place server's waiting requests, dsv41_pf_serve_enter).
    void wait_answer(std::unique_lock<std::mutex> &lock, int fd, Ask &ask, const unsigned char *challenge) {
        const auto answered = [&] { return ask.stage == Stage::read || ask.stage == Stage::settled; };
        while (!answered()) {
            const bool tells = ask.tells_taken && ask.entered && !ask.told_taken;
            if (tells) {
                ask.told_taken = true;
                lock.unlock();
                taken(fd, ask, challenge);
                lock.lock();
                continue;
            }
            if (changed_.wait_for(lock, std::chrono::milliseconds(100), [&] {
                    return answered() || (ask.tells_taken && ask.entered && !ask.told_taken);
                })) {
                continue;
            }
            if (!ask.entered && !ask.left) {
                char gone = 0;
                lock.unlock();
                const bool closed = recv(fd, &gone, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
                lock.lock();
                ask.left = closed;
            }
        }
    }
    // The taken word on a request's socket: its head and its MAC of the request's challenge.
    void taken(int fd, const Ask &ask, const unsigned char *challenge) {
        unsigned char wire[npf_serve_taken_bytes], *at = wire;
        npf_serve_put_head(at, npf_serve_taken_magic, 0u);
        npf_serve_mac(ask.receiver->secret, npf_serve_taken_tag, challenge, wire, 8u, nullptr, wire + 8u);
        (void)npf_serve_move(fd, wire, sizeof(wire), true,
                             NpfServeClock::now() + std::chrono::milliseconds(limits_.request_ms));
    }
    // A request's images' spans into its room, each held to a tower's and all to the server's rows. False: they are
    // none the server takes, or the connection ended. Spans past the server's rows are read and dropped, so the
    // answer finds its asker reading; behind a span that is none a tower lays the request is left unread.
    bool read_spans(int fd, Ask &ask, NpfServeClock::time_point deadline) const {
        uint32_t rows = 0;
        bool taken = true;
        for (uint32_t image = 0; image < ask.spans.count; ++image) {
            Dsv41ImageSpan span{};
            if (!npf_serve_move(fd, (unsigned char *)&span, sizeof(span), false, deadline) ||
                !dsv41_image_span_held(span)) {
                return false;
            }
            taken = taken && span.rows <= limits_.image_rows - rows;
            unsigned char dropped[4096];
            unsigned char *const at = ask.spans_room.get() + ask.spans.size;
            for (size_t left = size_t(span.rows) * dsv41_image_row_bytes; !taken && left != 0u;) {
                const size_t piece = std::min(left, sizeof(dropped));
                if (!npf_serve_move(fd, dropped, piece, false, deadline)) {
                    return false;
                }
                left -= piece;
            }
            if (!taken) {
                continue;
            }
            std::memcpy(at, &span, sizeof(span));
            if (!npf_serve_move(fd, at + sizeof(span), size_t(span.rows) * dsv41_image_row_bytes, false, deadline)) {
                return false;
            }
            rows += span.rows;
            ask.spans.size += sizeof(span) + size_t(span.rows) * dsv41_image_row_bytes;
        }
        return taken;
    }
    // A request's answer on its socket, among the counts and as a line: counts, names and times, no id and no key.
    void count_and_answer(int fd, const Ask &ask, const unsigned char *challenge, const std::string &hash) {
        const NpfServeAnswer &a = ask.answer;
        answer(fd, ask, challenge);
        char times[256] = "";
        int size = 0;
        for (uint32_t t = 0; t < npf_serve_times; ++t) {
            size += std::snprintf(times + size, sizeof(times) - size_t(size), " %s %.3f", npf_serve_time_names[t],
                                  double(a.us[t]) / 1e6);
        }
        std::printf("npf serve: %s%s%s, %u ids, h %u, tail %u, the store %s, %u tokens held, %u rows run, %llu B off "
                    "the chips, %llu B handed off to 127.0.0.1:%u%s%s; seconds:%s\n",
                    npf_serve_outcome_names[size_t(a.outcome)], a.handoff ? " " : "",
                    a.handoff ? dsv41_handoff_error_name(Dsv41HandoffError(a.handoff)) : "", a.count, a.h, a.tail,
                    npf_serve_did_names[a.did], a.held, a.rows, (unsigned long long)a.read_bytes,
                    (unsigned long long)a.sent_bytes, unsigned(ntohs(ask.receiver->to.sin_port)),
                    hash.empty() ? "" : ", its hand-off's sha256 ", hash.c_str(), times);
        std::fflush(stdout);
        std::unique_lock lock(mutex_);
        ++answered_[size_t(a.outcome)];
    }
    // A thread's life: a connection after another, each of the listener's that it takes, until the server is gone.
    void serve(uint32_t at) {
        while (!quit_) {
            pollfd waiting = {listener_, POLLIN, 0};
            if (poll(&waiting, 1, 100) <= 0) {
                continue;
            }
            const int fd = accept(listener_, nullptr, nullptr);
            if (fd >= 0 && dsv41_handoff_socket(fd)) {
                connection(fd, at);
            }
            if (fd >= 0) {
                close(fd);
            }
        }
    }

    const NpfServeLimits limits_;
    const int listener_;
    const std::vector<NpfServeReceiver> receivers_;
    const volatile std::sig_atomic_t &stop_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<Ask> asks_;
    // The threads whose requests wait for the run's next turn, in their order.
    std::vector<uint32_t> queue_;
    NpfServeKeys keys_;
    std::vector<std::thread> threads_;
    std::atomic<bool> quit_{false};
    bool stopping_ = false, spent_ = false, ended_ = false;
    uint32_t held_ = 0;
    uint64_t answered_[npf_serve_outcomes] = {};
    // In the order of their attaches.
    std::vector<Kept> kept_;
    size_t history_limit_ = 0, history_ids_ = 0;
    std::vector<Kept> history_;
};

// The chips' stand-in for a server with no device: the live run's turns as npf_live_post takes them, a pass leaving
// `cross_s` after it is laid, in their order, and a request's state a made one of the device's shape at its h
// (dsv41_handoff_made_state, the pipeline's rings alone), its tokens the request's ids to the step's.
void npf_serve_fake_run(NpfLive &live, NpfServe &serve, double cross_s) {
    const auto began = NpfServeClock::now();
    std::vector<double> posted;
    posted.reserve(live.passes);
    uint32_t left = 0;
    bool closing = false;
    while (!live.finished()) {
        const double now = npf_serve_since(began);
        while (left < posted.size() && posted[left] + cross_s <= now) {
            ++left;
        }
        live.leave(left);
        for (NpfLiveRequest *r = live.readable(); r != nullptr; r = live.readable()) {
            const auto read_began = NpfServeClock::now();
            Dsv41UserState state = dsv41_handoff_made_state(r->did.end, r->did.end);
            state.windows.resize(npf_pipe_max_layers);
            state.tokens.assign(r->request.ids, r->request.ids + r->did.end + 1u);
            const double seconds = npf_serve_since(read_began);
            const bool rows = r->first != NpfLive::none;
            live.read(*r, npf_serve_since(began));
            serve.read(*r, state,
                       {0u, rows ? posted[r->first] : r->admitted, rows ? posted[r->last] + cross_s : r->admitted, 0.0,
                        seconds});
        }
        closing = !serve.feed(live, now) || closing;
        live.admit(now);
        if (live.next_pass(closing) != nullptr) {
            posted.push_back(now);
            continue;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// The server's run on the chips: the live run (npf_live_run) fed by the server's queue, each read state given to its
// request's thread.
void npf_serve_device_run(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                          uint32_t scan_chip, uint32_t flight, NpfLive &live, NpfServe &serve) {
    NpfSchedule schedule = npf_live_stand_in(live.store, live.passes);
    NpfStateReader reader(live.store.limits.most_tokens);
    NpfPipeLeft left;
    NpfLiveHost host{live, schedule, [&](double now) { return serve.feed(live, now); }, reader,
                     [&](const NpfLiveRequest &r) {
                         const bool rows = r.first != NpfLive::none;
                         serve.read(r, reader.state,
                                    {reader.bytes, rows ? left.posted.at(r.first) : r.admitted,
                                     rows ? left.at.at(r.last) : r.admitted, reader.read_seconds,
                                     reader.convert_seconds});
                     }};
    npf_live_run(api, ports, grid, shares, scan_chip, flight, host, left);
}

// A flag's value as a number of at most `most`. Throws by the flag's name.
uint64_t npf_serve_number(const char *flag, const std::string &text, uint64_t most) {
    uint64_t number = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    if (text.empty() || parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() || number > most) {
        throw std::invalid_argument(std::string("npf serve: ") + flag + " `" + text + "` is no number of at most " +
                                    std::to_string(most));
    }
    return number;
}

// The server's exit statuses: its stop by a signal, with every request answered and the chips' jobs ended by the
// host where the run was (npf_pipe_hold); a failure, after which the Galaxy is reset before another run; a wrong
// command line; and a run whose passes are spent, which a supervisor starts again (the decode server's status for
// the same).
enum NpfServeStatus : int {
    npf_serve_stopped = 0,
    npf_serve_failed = 1,
    npf_serve_usage = 2,
    npf_serve_spent = 75,
};

volatile std::sig_atomic_t npf_serve_stop = 0;

// The band a server leaves decode as a store's margin: the tail is the band or more, and the step's token after it.
constexpr uint32_t npf_serve_margin(uint32_t band) {
    return band + 1u;
}

// A flag's words, a comma between two.
std::vector<std::string> npf_serve_words(const std::string &text) {
    std::vector<std::string> words;
    for (size_t at = 0; at <= text.size();) {
        const size_t end = std::min(text.find(',', at), text.size());
        words.push_back(text.substr(at, end - at));
        at = end + 1u;
    }
    return words;
}

// The receivers --to, --secret and --limits name, a word of each a receiver in their order. Throws on lists of
// unlike lengths and on a port named twice: a request names its receiver by it.
std::vector<NpfServeReceiver> npf_serve_receivers(const std::string &to, const std::string &secret,
                                                  const std::string &limits) {
    const std::vector<std::string> ports = npf_serve_words(to), secrets = npf_serve_words(secret),
                                   bounds = npf_serve_words(limits);
    if (secrets.size() != ports.size() || bounds.size() != ports.size()) {
        throw std::invalid_argument("npf serve: --to names " + std::to_string(ports.size()) + " receivers, --secret " +
                                    std::to_string(secrets.size()) + " and --limits " + std::to_string(bounds.size()) +
                                    ": a word of each a receiver, a comma between two");
    }
    std::vector<NpfServeReceiver> receivers;
    for (size_t at = 0; at < ports.size(); ++at) {
        const sockaddr_in address = dsv41_handoff_loopback(ports[at]);
        const bool twice = std::any_of(receivers.begin(), receivers.end(), [&](const NpfServeReceiver &each) {
            return each.to.sin_port == address.sin_port;
        });
        if (twice) {
            throw std::invalid_argument("npf serve: --to names the receiver " + ports[at] + " twice");
        }
        receivers.push_back({address, dsv41_handoff_secret_file(secrets[at]), dsv41_handoff_limits_file(bounds[at])});
    }
    return receivers;
}

// What both kinds of server take, a flag each and none with a default.
struct NpfServeFlags {
    std::string listen, to, secret, limits, band, passes, rows, places, kept, aged, pool, connections, asks, ids,
        request_ms;
    std::vector<std::pair<const char *, std::string *>> all() {
        return {{"--listen", &listen}, {"--to", &to},         {"--secret", &secret},
                {"--limits", &limits}, {"--band", &band},     {"--passes", &passes},
                {"--rows", &rows},     {"--places", &places}, {"--kept", &kept},
                {"--aged", &aged},     {"--pool", &pool},     {"--connections", &connections},
                {"--asks", &asks},     {"--ids", &ids},       {"--request-ms", &request_ms}};
    }
};

// A server from its flags to its end: the store, the listener and the server, then `run` with them, which returns
// when the run's passes have all left. Returns the server's status.
int npf_serve_with(NpfServeFlags &flags, const NpfReplayRequest &filler,
                   const std::function<void(NpfLive &, NpfServe &)> &run) {
    constexpr uint32_t u32 = UINT32_MAX;
    const NpfServeLimits limits{uint32_t(npf_serve_number("--connections", flags.connections, 4096u)),
                                uint32_t(npf_serve_number("--asks", flags.asks, 4096u)),
                                uint32_t(npf_serve_number("--ids", flags.ids, u32)),
                                uint32_t(npf_serve_number("--request-ms", flags.request_ms, u32)),
                                1u,
                                0u};
    const uint32_t margin = npf_serve_margin(uint32_t(npf_serve_number("--band", flags.band, 1u << 20)));
    const NpfReplayLimits store = npf_live_limits(uint32_t(npf_serve_number("--rows", flags.rows, u32)), margin,
                                                  uint32_t(npf_serve_number("--places", flags.places, u32)),
                                                  uint32_t(npf_serve_number("--kept", flags.kept, u32)),
                                                  npf_serve_number("--pool", flags.pool, UINT64_MAX),
                                                  uint32_t(npf_serve_number("--aged", flags.aged, u32)));
    const uint32_t passes = uint32_t(npf_serve_number("--passes", flags.passes, u32));
    const std::vector<NpfServeReceiver> receivers = npf_serve_receivers(flags.to, flags.secret, flags.limits);
    std::string to;
    for (const NpfServeReceiver &receiver : receivers) {
        to += (to.empty() ? "127.0.0.1:" : ", 127.0.0.1:") + std::to_string(ntohs(receiver.to.sin_port));
    }
    NpfLive live(store, filler, passes, npf_live_tail, limits.connections);
    uint16_t port = 0;
    const int listener = dsv41_handoff_listen(dsv41_handoff_loopback(flags.listen), port);
    for (int signal : {SIGTERM, SIGINT}) {
        std::signal(signal, [](int) { npf_serve_stop = 1; });
    }
    std::printf("npf serve: listening on 127.0.0.1:%u, states to %s; a band of %u, %u requests held of %u "
                "connections, %u ids, %u keys; a run of %u passes of %u rows, %u aged, over %u places\n",
                unsigned(port), to.c_str(), margin - 1u, limits.asks, limits.connections, limits.ids,
                npf_serve_keys(store.places, limits.asks), passes, store.pass_rows, store.aged, store.places);
    std::fflush(stdout);
    int status = npf_serve_failed;
    {
        NpfServe serve(limits, store, listener, receivers, npf_serve_stop);
        try {
            run(live, serve);
            status = serve.spent() && npf_serve_stop == 0 ? npf_serve_spent : npf_serve_stopped;
            serve.end(serve.spent() ? NpfServeOutcome::spent : NpfServeOutcome::stopping);
        } catch (...) {
            serve.end(NpfServeOutcome::failed);
            close(listener);
            throw;
        }
        std::printf("npf serve: the run has ended, %s, %u of its %u passes laid: %llu attached, %llu refused, %llu "
                    "failed, %llu spent, %llu full, %llu short\n",
                    status == npf_serve_spent ? "its passes spent" : "stopped", live.store.pass.number, live.passes,
                    (unsigned long long)serve.answered(NpfServeOutcome::attached),
                    (unsigned long long)serve.answered(NpfServeOutcome::refused),
                    (unsigned long long)serve.answered(NpfServeOutcome::failed),
                    (unsigned long long)serve.answered(NpfServeOutcome::spent),
                    (unsigned long long)serve.answered(NpfServeOutcome::full),
                    (unsigned long long)serve.answered(NpfServeOutcome::short_prompt));
    }
    close(listener);
    return status;
}

// The client's exit statuses, a serving front's `maker_ends`: attached; the prompt is outside what the pipeline
// makes a state of (short, long), nothing run; the pipeline is held (full, spent, stopping, no place, no key, or no
// server listens), nothing sent; the state was not attached; the input was not the count's ids; a launch stopped at
// a room of the device's; the prompt has more rows no session holds than the pipeline makes for one request,
// nothing run; the client was told to stop by a closed output.
enum NpfAskStatus : int {
    npf_ask_attached = 0,
    npf_ask_usage = 2,
    npf_ask_ids = 64,
    npf_ask_held = 65,
    npf_ask_failed = 66,
    npf_ask_ids_short = 67,
    npf_ask_capacity = 68,
    npf_ask_cold = 69,
    npf_ask_stopped = 70,
};
constexpr int npf_ask_statuses[npf_serve_outcomes] = {
    npf_ask_attached, npf_ask_failed, npf_ask_ids,  npf_ask_ids,      npf_ask_held,
    npf_ask_held,     npf_ask_held,   npf_ask_held, npf_ask_held,     npf_ask_failed,
    npf_ask_failed,   npf_ask_failed, npf_ask_ids,  npf_ask_capacity, npf_ask_cold,
    npf_ask_stopped};

// A maker's bound on its server's hello, from its connect: a server serving answers one at once from a thread of
// its listener's (NpfServe::serve); one started and not yet at its run's first turn holds the connection unanswered
// in its listener's backlog, and a maker that waited its --wait-ms there held its request past its front's
// keep-alive (a 200 out) to its make_ms. Failed (66) in this time, the front asks its next maker.
constexpr uint32_t npf_ask_hello_ms = 3000;

// What stops an ask: a maker's two outputs, or nothing.
constexpr int npf_ask_outputs[2] = {STDOUT_FILENO, STDERR_FILENO}, npf_ask_unwatched[2] = {-1, -1};

// An ask's end: its status, its last line's words, and the response where the server gave one.
struct NpfAsked {
    int status;
    std::string words;
    NpfServeAnswer answer = {};
    double seconds = 0.0;
    // A request that asked to be told: whether its server said it took it (`npf_ask taken`).
    bool taken = false;
};

// One request to the server that listens on `to`, for a state sent to the decode receiver at `receiver` under that
// receiver's `secret`, and its answer, within `wait_ms`; the server's hello within `hello_ms` of them (a server whose
// listener stands before its run's first turn opens its threads answers no hello: `no_hello`, failed, in that time).
// `says_sent`: the line `npf_ask sent` on standard output once the request is all with a server that said hello, which
// a front's keep-alive counts from (dsv41_front.cpp, handed). `says_taken`: the request asks to be told when the
// server's run takes it into its work, and the line `npf_ask taken` is written when it is (a server of a release
// before it answers such a request malformed). `cold_rows`: the request's own bound on its cold rows (the
// wire's; 0, none). `watched` are two descriptors whose far ends' close stops
// the ask, as a front stops its maker by its two outputs, or -1 each. A stopped ask tells the server that it left
// and ends once the server is done with the request, a hand-off in flight waited out: behind its end no state of
// the request's arrives under the nonce.
NpfAsked npf_ask(const sockaddr_in &to, const sockaddr_in &receiver, const std::vector<unsigned char> &secret,
                 uint64_t key, uint64_t nonce, const int32_t *ids, uint32_t count, const NpfServeSpans &spans,
                 uint32_t cold_rows, uint32_t wait_ms, const int watched[2], uint32_t hello_ms = UINT32_MAX,
                 bool says_sent = false, bool says_taken = false) {
    const auto began = NpfServeClock::now(), deadline = began + std::chrono::milliseconds(wait_ms);
    const uint32_t greeted_ms = std::min(wait_ms, hello_ms);
    const auto greeted = began + std::chrono::milliseconds(greeted_ms);
    const int fd = dsv41_handoff_connect(to, greeted_ms);
    if (fd < 0) {
        return {npf_ask_held, "no_server"};
    }
    struct Socket {
        int fd;
        ~Socket() {
            close(fd);
        }
    } socket{fd};
    unsigned char hello[npf_serve_hello_bytes], request[npf_serve_request_bytes], *at = request;
    unsigned char response[npf_serve_response_bytes], mac[32];
    if (!npf_serve_move(fd, hello, sizeof(hello), false, greeted) ||
        std::memcmp(hello, npf_serve_hello_magic.data(), npf_serve_hello_magic.size()) != 0) {
        return {npf_ask_failed, "no_hello"};
    }
    if (!npf_serve_head_is(hello, npf_serve_hello_magic, 0u)) {
        return {npf_ask_failed, "wire_version"};
    }
    npf_serve_put_head(at, npf_serve_request_magic, spans.count);
    npf_serve_put(at, key, 8u);
    npf_serve_put(at, nonce, 8u);
    npf_serve_put(at, count, 4u);
    npf_serve_put(at, ntohs(receiver.sin_port), 4u);
    npf_serve_put(at, cold_rows, 4u);
    npf_serve_put(at, says_taken ? npf_serve_asks_taken : 0u, 4u);
    if (!dsv41_handoff_challenge(at)) {
        return {npf_ask_failed, "no_random"};
    }
    const Sha256::Digest hash = npf_serve_ids_hash(ids, count, spans);
    npf_serve_mac(secret, npf_serve_request_tag, hello + 8u, request, npf_serve_request_signed, &hash,
                  request + npf_serve_request_signed);
    if (!npf_serve_move(fd, request, sizeof(request), true, deadline) ||
        !npf_serve_move(fd, (unsigned char *)ids, size_t(count) * 4u, true, deadline) ||
        !npf_serve_move(fd, (unsigned char *)spans.bytes, spans.size, true, deadline)) {
        return {npf_ask_failed, "request_unsent"};
    }
    if (says_sent) {
        std::printf("npf_ask sent\n");
        std::fflush(stdout);
    }
    // Where the request asked to be told when it is taken, the first 8 B in are the taken word's head or the
    // response's: a taken word's MAC is held to the request's challenge and the response waited for behind it.
    pollfd waits[3] = {{fd, POLLIN, 0}, {watched[0], 0, 0}, {watched[1], 0, 0}};
    bool taken = false;
    size_t headed = 0;
    for (;;) {
        while (poll(waits, 3, 100) >= 0 && waits[0].revents == 0) {
            if (waits[1].revents != 0 || waits[2].revents != 0) {
                // A stopped ask waits out the server's end with the request: its response, behind a taken word.
                (void)shutdown(fd, SHUT_WR);
                const size_t owed = sizeof(response) + (says_taken && !taken ? npf_serve_taken_bytes : 0u);
                unsigned char drained[npf_serve_response_bytes + npf_serve_taken_bytes];
                (void)npf_serve_move(fd, drained, owed, false, deadline);
                return {npf_ask_stopped, ""};
            }
            if (NpfServeClock::now() > deadline) {
                return {npf_ask_failed, "no_answer"};
            }
        }
        if (!says_taken || taken) {
            break;
        }
        if (!npf_serve_move(fd, response, 8u, false, deadline)) {
            return {npf_ask_failed, "no_answer"};
        }
        if (!npf_serve_head_is(response, npf_serve_taken_magic, 0u)) {
            headed = 8u;
            break;
        }
        unsigned char said[32];
        if (!npf_serve_move(fd, said, sizeof(said), false, deadline)) {
            return {npf_ask_failed, "no_answer"};
        }
        npf_serve_mac(secret, npf_serve_taken_tag, request + npf_serve_request_challenge, response, 8u, nullptr, mac);
        if (!npf_serve_same_mac(mac, said)) {
            return {npf_ask_failed, npf_serve_outcome_names[size_t(NpfServeOutcome::auth)]};
        }
        taken = true;
        std::printf("npf_ask taken\n");
        std::fflush(stdout);
    }
    NpfAsked asked{npf_ask_failed, "no_answer"};
    asked.taken = taken;
    if (!npf_serve_move(fd, response + headed, sizeof(response) - headed, false, deadline)) {
        return asked;
    }
    npf_serve_mac(secret, npf_serve_response_tag, request + npf_serve_request_challenge, response,
                  npf_serve_response_signed, nullptr, mac);
    if (!npf_serve_same_mac(mac, response + npf_serve_response_signed)) {
        return {npf_ask_failed, npf_serve_outcome_names[size_t(NpfServeOutcome::auth)]};
    }
    if (!npf_serve_response_get(response, asked.answer)) {
        return {npf_ask_failed, npf_serve_outcome_names[size_t(NpfServeOutcome::malformed)]};
    }
    const NpfServeAnswer &a = asked.answer;
    asked.status = npf_ask_statuses[size_t(a.outcome)];
    asked.seconds = npf_serve_since(began);
    asked.words = npf_serve_outcome_names[size_t(a.outcome)];
    if (a.handoff != 0u) {
        asked.words += std::string(" ") + dsv41_handoff_error_name(Dsv41HandoffError(a.handoff));
    }
    return asked;
}

// An ask's one line on standard output: its words, then counts and times in ms, of `a` to `z`, digits and `_ .:-`
// alone, which a front's log keeps of a maker within its maker_line_bytes.
void npf_ask_say(const NpfAsked &asked) {
    const NpfServeAnswer &a = asked.answer;
    std::printf("npf_ask %s", asked.words.c_str());
    if (a.count != 0u) {
        std::printf(" ids %u h %u tail %u store %s held %u rows %u", a.count, a.h, a.tail, npf_serve_did_names[a.did],
                    a.held, a.rows);
    }
    if (a.outcome == NpfServeOutcome::attached && a.count != 0u) {
        for (uint32_t t = 0; t < npf_serve_times; ++t) {
            std::printf(" %s %u", npf_serve_time_names[t], a.us[t] / 1000u);
        }
        std::printf(" asked %.0f", asked.seconds * 1e3);
    }
    std::printf("\n");
    std::fflush(stdout);
}

// A tenant's key from its text: 1 to 16 hex digits.
uint64_t npf_ask_key(const std::string &text) {
    uint64_t key = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), key, 16);
    if (text.empty() || text.size() > 16u || parsed.ec != std::errc() || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument("npf ask: the key `" + text + "` is not 1 to 16 hex digits");
    }
    return key;
}

// A maker's standard input to its end: `count` ids, 32 bits each, and behind them the spans of the `images` images
// its front says (DSV41_IMAGES). By the front's own status and line an input that ends elsewhere (a request cut
// while its ids or its spans were fed).
struct NpfAskInput {
    std::vector<uint8_t> bytes;
    uint32_t count;
    NpfServeSpans spans;

    const int32_t *ids() const {
        return (const int32_t *)bytes.data();
    }
};
NpfAskInput npf_ask_input(uint32_t count, uint32_t images) {
    constexpr size_t span_most = sizeof(Dsv41ImageSpan) + size_t(TT_TOWER_MAX_TOKENS) * dsv41_image_row_bytes;
    const size_t ids_bytes = size_t(count) * 4u;
    NpfAskInput input{{}, count, {}};
    const size_t all = dsv41_pf_make_read_input(input.bytes, ids_bytes + size_t(images) * span_most + 4u);
    if (all < ids_bytes || (images == 0u && all != ids_bytes)) {
        throw NpfAsked{npf_ask_ids_short, "ids_short " + std::to_string(all / 4u) + " of " + std::to_string(count)};
    }
    input.spans = {images, input.bytes.data() + ids_bytes, input.bytes.size() - ids_bytes};
    if (all != input.bytes.size() || !npf_serve_spans_whole(input.spans)) {
        throw NpfAsked{npf_ask_ids_short, "spans_short " + std::to_string(all - ids_bytes) +
                                              " bytes behind the ids are not the spans of " + std::to_string(images) +
                                              " images"};
    }
    return input;
}

void npf_serve_require(bool holds, const char *what) {
    if (!holds) {
        throw std::runtime_error(std::string("npf serve test: ") + what);
    }
}

// A test's far end with a room a nonce, 1 to 8: its port and its engine's thread. With `keep`, each attached state
// is written under it (dsv41_handoff_arrivals); with `images` its rooms take images.
struct NpfServeTestFar {
    std::atomic<bool> quit{false};
    uint16_t port = 0;
    int listener;
    std::thread thread;
    NpfServeTestFar(const Dsv41HandoffLimits &limits, const std::vector<unsigned char> &secret, const std::string &keep,
                    bool images = false)
        : listener(dsv41_handoff_listen(dsv41_handoff_loopback("127.0.0.1:0"), port)) {
        thread = std::thread([this, &limits, &secret, keep, images] {
            dsv41_handoff_arrivals({1, 2, 3, 4, 5, 6, 7, 8}, limits, secret, listener, quit, -1, keep, images);
        });
    }
    ~NpfServeTestFar() {
        quit = true;
        thread.join();
        close(listener);
    }
};

// tt-lab npf-serve --test: a server with no device (npf_serve_fake_run) in front of a far end that keeps
// (dsv41_handoff_arrivals), on loopback, asked by the client's own call. Several requests at once are each attached
// and kept as their prompt's ids to the step's token with the pipeline's rings; a returning turn goes on from its
// key's last h, and another key's same prompt from nothing; three prompts of one key at once are each admitted as
// they arrive; a prompt under the band is short; one past the ids,
// long; with as many held as the server takes one more is full; tenants past the store's places and the server's
// keys, in turn with one prompt, are each attached from nothing, the first of them, whose place a later one's
// stream took, from nothing again; another secret is auth; a nonce no room expects is refused by the receiver's word;
// an ask stopped with its rows in the chips ends behind the server's end of its request, no state sent; a stop while
// requests wait answers them and refuses the next, and its run ends short of its passes; a stop from idle lays no
// pass; a dense tile's load refuses the first count of passes past its banks'; a run that no longer holds a prompt's
// rows answers spent, lays its passes to the last and ends by
// that status; and a server of two receivers sends a request's state to the one it names, checks it under that one's
// secret and answers none that names neither. Images: a request's spans reach a run with no store as sent, a
// request of more rows than the server takes or of any where it takes none is answered images, and a text request
// there is attached as before.
void npf_serve_test() {
    const std::string under = "/tmp/tt-lab-npf-serve-test." + std::to_string(getpid());
    const std::string secret_path = under + "/secret", other_path = under + "/other", limits_path = under + "/limits";
    const std::string kept = under + "/kept";
    std::filesystem::create_directories(kept);
    std::ofstream(secret_path) << std::string(48, 's');
    std::ofstream(other_path) << std::string(48, 'o');
    std::ofstream(limits_path) << "states=4\npositions=8192\nviews_bytes=1024\nstate_bytes=33554432\n"
                                  "frame_bytes=65536\nparts=4096\ncredit_bytes=67108864\nconnect_ms=2000\n"
                                  "hello_ms=2000\ngrant_ms=2000\nframe_ms=2000\nack_ms=2000\nidle_ms=2000\n";
    const std::vector<unsigned char> secret = dsv41_handoff_secret_file(secret_path);
    const std::vector<unsigned char> other = dsv41_handoff_secret_file(other_path);
    const Dsv41HandoffLimits handoff = dsv41_handoff_limits_file(limits_path);
    constexpr uint32_t band = 40u, most = npf_bench_kv_pages * TT_DSV41_KV_PAGE_ENTRIES;
    const std::vector<int32_t> filler_ids(most, 7);
    const NpfReplayRequest filler{0u, filler_ids.data(), most};
    std::mt19937 random(5u);
    std::vector<int32_t> prompt(4000u);
    for (int32_t &id : prompt) {
        id = int32_t(random() % 100000u);
    }
    // A far end with a room a nonce, 1 to 8, and a server in front of it: its port, its engine's thread, its status.
    NpfServeTestFar far(handoff, secret, kept);
    struct Served {
        NpfLive live;
        uint16_t port = 0;
        int listener;
        volatile std::sig_atomic_t stop = 0;
        NpfServe serve;
        std::thread engine;
        Served(const NpfReplayLimits &store, const NpfReplayRequest &filler, uint32_t passes,
               const NpfServeLimits &limits, const std::vector<NpfServeReceiver> &receivers, double cross_s)
            : live(store, filler, passes, npf_live_tail, limits.connections),
              listener(dsv41_handoff_listen(dsv41_handoff_loopback("127.0.0.1:0"), port)),
              serve(limits, store, listener, receivers, stop) {
            engine = std::thread([this, cross_s] {
                npf_serve_fake_run(live, serve, cross_s);
                serve.end(serve.spent() ? NpfServeOutcome::spent : NpfServeOutcome::stopping);
            });
        }
        // Stops and waits for the run's end.
        void finish() {
            stop = 1;
            engine.join();
        }
        ~Served() {
            if (engine.joinable()) {
                finish();
            }
            close(listener);
        }
    };
    const NpfReplayLimits store = npf_live_limits(512u, npf_serve_margin(band), 8u, 4u, 0u, 64u);
    const auto loopback = [](uint16_t port) { return dsv41_handoff_loopback("127.0.0.1:" + std::to_string(port)); };
    const std::vector<NpfServeReceiver> alone = {{loopback(far.port), secret, handoff}};
    const auto ask_ids = [&](Served &served, uint16_t receiver, const std::vector<unsigned char> &under_secret,
                             uint64_t key, uint64_t nonce, const int32_t *ids, uint32_t count) {
        return npf_ask(loopback(served.port), loopback(receiver), under_secret, key, nonce, ids, count, {}, 0u, 20000u,
                       npf_ask_unwatched);
    };
    const auto ask = [&](Served &served, const std::vector<unsigned char> &under_secret, uint64_t key, uint64_t nonce,
                         uint32_t count) {
        return ask_ids(served, far.port, under_secret, key, nonce, prompt.data(), count);
    };
    // Whether the far end that keeps under `where` holds a state of `ids` to the step's token at `h`. It writes a
    // state behind its hand-off's answer: read once it is whole.
    const auto keeps_under = [&](const std::string &where, const int32_t *ids, uint32_t h) {
        Dsv41UserState probe{};
        probe.tokens.assign(ids, ids + h + 1u);
        bool held = false;
        for (const auto until = NpfServeClock::now() + std::chrono::seconds(10); !held && NpfServeClock::now() < until;
             std::this_thread::sleep_for(std::chrono::milliseconds(5))) {
            try {
                const Dsv41UserState back = dsv41_read_state(dsv41_handoff_kept(where, probe));
                held = back.tokens == probe.tokens && back.windows.size() == npf_pipe_max_layers;
            } catch (const std::exception &) {
            }
        }
        return held;
    };
    const auto keeps = [&](const int32_t *ids, uint32_t h) { return keeps_under(kept, ids, h); };
    const auto is = [](const NpfAsked &asked, NpfServeOutcome outcome, int status) {
        return asked.answer.outcome == outcome && asked.status == status &&
               asked.words.rfind(npf_serve_outcome_names[size_t(outcome)], 0) == 0;
    };
    const auto h_of = [&](uint32_t count) { return npf_replay_request_end(count, band + 1u, 32u); };
    {
        Served served(store, filler, 4096u, {6u, 4u, 3000u, 5000u, 1u, 0u}, alone, 0.02);
        // Four at once, two tenants: each attached, its state kept as its ids to the step's token, 20 rings.
        constexpr uint32_t counts[4] = {300u, 1300u, 2100u, 73u};
        NpfAsked at_once[4];
        {
            std::vector<std::thread> asks;
            for (uint32_t i = 0; i < 4u; ++i) {
                asks.emplace_back([&, i] { at_once[i] = ask(served, secret, 0xA0u + i % 2u, 1u + i, counts[i]); });
            }
            for (std::thread &each : asks) {
                each.join();
            }
        }
        for (uint32_t i = 0; i < 4u; ++i) {
            const NpfServeAnswer &a = at_once[i].answer;
            const uint32_t h = h_of(counts[i]);
            npf_serve_require(is(at_once[i], NpfServeOutcome::attached, npf_ask_attached) && a.h == h && h != 0u &&
                                  a.tail == counts[i] - 1u - h && a.tail >= band && a.tail < band + 32u &&
                                  a.count == counts[i] && a.held + a.rows == h && a.sent_bytes != 0u,
                              "a request among four at once is not attached at its h with its tail");
            npf_serve_require(keeps(prompt.data(), h),
                              "a kept state is not its prompt's ids to the step's token with the pipeline's rings");
        }
        // A returning turn.
        const NpfAsked turn = ask(served, secret, 0xA0u, 5u, 2500u);
        npf_serve_require(is(turn, NpfServeOutcome::attached, npf_ask_attached) && turn.answer.held == h_of(2100u) &&
                              turn.answer.did == uint32_t(NpfReplayAdmit::resumed) &&
                              turn.answer.rows == h_of(2500u) - h_of(2100u),
                          "a returning turn does not go on from its key's last h");
        // Another tenant's same prompt: none of the first's rows are its own.
        const NpfAsked same = ask(served, secret, 0xC0u, 6u, 2500u);
        npf_serve_require(is(same, NpfServeOutcome::attached, npf_ask_attached) && same.answer.held == 0u &&
                              same.answer.did == uint32_t(NpfReplayAdmit::started) && same.answer.rows == h_of(2500u),
                          "another tenant's same prompt does not start from nothing");
        npf_serve_require(is(ask(served, secret, 0xA1u, 6u, band + 32u), NpfServeOutcome::short_prompt, npf_ask_ids) &&
                              is(ask(served, secret, 0xA1u, 6u, 3001u), NpfServeOutcome::long_prompt, npf_ask_ids),
                          "a prompt under the band and a chunk is not short, or one past the ids not long");
        npf_serve_require(is(npf_ask(loopback(served.port), loopback(far.port), secret, 0xA1u, 6u, prompt.data(), 500u,
                                     {}, 64u, 20000u, npf_ask_unwatched),
                             NpfServeOutcome::cold, npf_ask_cold),
                          "a request that brings a bound on its cold rows is not answered cold by a run with a store");
        // The server counts an answer behind its write.
        const NpfAsked wrong = ask(served, other, 0xA1u, 6u, 500u);
        for (const auto until = NpfServeClock::now() + std::chrono::seconds(10);
             served.serve.answered(NpfServeOutcome::auth) == 0u && NpfServeClock::now() < until;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        npf_serve_require(wrong.status == npf_ask_failed && wrong.words == "auth" &&
                              served.serve.answered(NpfServeOutcome::auth) == 1u,
                          "a request under another secret is not auth at both ends");
        const NpfAsked unknown = ask(served, secret, 0xA1u, 99u, 1400u);
        npf_serve_require(is(unknown, NpfServeOutcome::refused, npf_ask_failed) && unknown.words == "refused no_room",
                          "a nonce no room expects is not refused by the receiver's word");
        served.finish();
        npf_serve_require(is(ask(served, secret, 0xA0u, 7u, 500u), NpfServeOutcome::stopping, npf_ask_held),
                          "a request after the run's end is not answered stopping");
    }
    {
        // One tenant's three prompts at once, a pass a fifth of a second in the chips: each starts a stream of its
        // own in the turn it arrives, whichever of them is unread.
        Served served(store, filler, 4096u, {4u, 3u, 3000u, 5000u, 1u, 0u}, alone, 0.2);
        constexpr uint32_t from[3] = {0u, 1000u, 2000u}, counts[3] = {600u, 900u, 700u};
        NpfAsked at_once[3];
        {
            std::vector<std::thread> asks;
            for (uint32_t i = 0; i < 3u; ++i) {
                asks.emplace_back([&, i] {
                    at_once[i] = ask_ids(served, far.port, secret, 0xE0u, 1u + i, prompt.data() + from[i], counts[i]);
                });
            }
            for (std::thread &each : asks) {
                each.join();
            }
        }
        for (uint32_t i = 0; i < 3u; ++i) {
            const NpfServeAnswer &a = at_once[i].answer;
            npf_serve_require(is(at_once[i], NpfServeOutcome::attached, npf_ask_attached) &&
                                  a.did == uint32_t(NpfReplayAdmit::started) && a.held == 0u &&
                                  a.rows == h_of(counts[i]) && a.us[npf_serve_admit] == 0u &&
                                  keeps(prompt.data() + from[i], a.h),
                              "one of a key's three prompts at once is not admitted as it arrives, or not kept as its "
                              "own ids");
        }
        served.finish();
    }
    {
        // Two held at the most, a pass a fifth of a second in the chips: a third is full; a stop then answers the two,
        // the second behind the first of its stream, and refuses the next.
        Served served(store, filler, 4096u, {4u, 2u, 3000u, 5000u, 1u, 0u}, alone, 0.2);
        NpfAsked first, second;
        const auto held = [&](uint32_t count) {
            while (served.serve.held() != count) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };
        std::thread one([&] { first = ask(served, secret, 0xB0u, 1u, 600u); });
        held(1u);
        std::thread two([&] { second = ask(served, secret, 0xB0u, 2u, 900u); });
        held(2u);
        npf_serve_require(is(ask(served, secret, 0xB1u, 3u, 600u), NpfServeOutcome::full, npf_ask_held),
                          "a request past those the server holds is not full");
        served.stop = 1;
        while (served.serve.answered(NpfServeOutcome::stopping) == 0u) {
            (void)ask(served, secret, 0xB1u, 3u, 600u);
        }
        one.join();
        two.join();
        npf_serve_require(is(first, NpfServeOutcome::attached, npf_ask_attached) &&
                              is(second, NpfServeOutcome::attached, npf_ask_attached) && first.answer.held == 0u &&
                              second.answer.held == h_of(600u) &&
                              second.answer.us[npf_serve_admit] > first.answer.us[npf_serve_rows] / 2u,
                          "a stop does not answer the requests it holds, a stream's second behind its first");
        served.finish();
        npf_serve_require(served.live.early(), "a stopped run lays its passes to their end");
    }
    uint32_t stopped_at = 0;
    constexpr uint32_t long_run = 1u << 20;
    {
        // Images: a request's spans reach a run with no store as its asker sent them, under the request's MAC, and
        // its state is attached as any; a request of more rows than the server takes, and one with spans at a
        // server that takes none, is answered images with nothing run; a text request there is attached as before.
        std::vector<unsigned char> span_bytes;
        // Spans of `span_bytes` so far, and one more of a grid laid behind them.
        const auto add_span = [&](uint32_t t_h, uint32_t t_w) {
            Dsv41ImageSpan span{dsv41_image_span_magic, t_h, t_w, dsv41_image_span_rows(t_h, t_w), {}, {}};
            span.hash[0] = (unsigned char)(t_h * 16u + t_w);
            const size_t at = span_bytes.size(), rows_bytes = span.rows * dsv41_image_row_bytes;
            span_bytes.resize(at + sizeof(span) + rows_bytes);
            std::memcpy(span_bytes.data() + at, &span, sizeof(span));
            std::generate(span_bytes.begin() + ptrdiff_t(at + sizeof(span)), span_bytes.end(),
                          [&] { return (unsigned char)random(); });
            return span_bytes.size();
        };
        add_span(1u, 1u);
        const size_t two_size = add_span(2u, 3u), three_size = add_span(1u, 1u);
        const NpfServeSpans two{2u, span_bytes.data(), two_size}, three{3u, span_bytes.data(), three_size};
        npf_serve_require(npf_serve_spans_whole(two) && npf_serve_spans_whole(three) &&
                              !npf_serve_spans_whole({2u, three.bytes, three.size}) &&
                              !npf_serve_spans_whole({2u, two.bytes, two.size - 1u}),
                          "spans are whole with a byte missing or one behind them, or not whole as laid");
        // A prompt's image words against its spans (dsv41_image_word_rows): each span's words whole, once and in order.
        const auto span_of = [&](size_t at) {
            Dsv41ImageSpan span;
            std::memcpy(&span, span_bytes.data() + at, sizeof(span));
            return span;
        };
        const Dsv41ImageSpan first_span = span_of(0u),
                             second_span = span_of(sizeof(Dsv41ImageSpan) + 4u * dsv41_image_row_bytes);
        std::vector<int32_t> worded = {5};
        for (uint32_t i = 0; i < first_span.rows; ++i) {
            worded.push_back(dsv41_image_word(first_span, i));
        }
        worded.insert(worded.end(), {7, 9});
        for (uint32_t i = 0; i < second_span.rows; ++i) {
            worded.push_back(dsv41_image_word(second_span, i));
        }
        worded.push_back(11);
        std::vector<const uint16_t *> image_rows(worded.size());
        const auto rows_of = [&](const std::vector<int32_t> &ids, const NpfServeSpans &spans) {
            return dsv41_image_word_rows(ids.data(), ids.size(), spans.bytes, spans.size, spans.count,
                                         image_rows.data());
        };
        const unsigned char *const second_rows = two.bytes + 2u * sizeof(Dsv41ImageSpan) + 4u * dsv41_image_row_bytes;
        npf_serve_require(rows_of(worded, two) && image_rows[0] == nullptr &&
                              (const unsigned char *)image_rows[1] == two.bytes + sizeof(Dsv41ImageSpan) &&
                              (const unsigned char *)image_rows[4] ==
                                  two.bytes + sizeof(Dsv41ImageSpan) + 3u * dsv41_image_row_bytes &&
                              image_rows[5] == nullptr && (const unsigned char *)image_rows[7] == second_rows &&
                              (const unsigned char *)image_rows[16] == second_rows + 9u * dsv41_image_row_bytes &&
                              image_rows[17] == nullptr,
                          "a prompt's image words are not given their spans' rows");
        std::vector<int32_t> changed = worded, cut = worded, short_of = worded;
        changed[9] = dsv41_image_word(second_span, 3u);
        cut[3] = 6;
        short_of.erase(short_of.begin() + 16);
        npf_serve_require(!rows_of(changed, two) && !rows_of(cut, two) && !rows_of(short_of, two) &&
                              !rows_of(worded, three) && !rows_of(worded, {1u, two.bytes, two.size}) &&
                              !rows_of(worded, {}) && rows_of({5, 7, 9}, {}) && !rows_of({5, 7, 9}, two),
                          "words that are not the spans' own, whole, once and in order are given rows, or a prompt of "
                          "text is not taken");
        constexpr uint32_t made_h = 544u, made_ids = 600u, two_rows = 14u;
        uint16_t port = 0;
        const int listener = dsv41_handoff_listen(dsv41_handoff_loopback("127.0.0.1:0"), port);
        volatile std::sig_atomic_t stop = 0;
        NpfReplayLimits no_store{};
        no_store.places = 1u;
        std::atomic<uint32_t> taken_with{0}, taken_without{0};
        {
            NpfServe serve({4u, 2u, 3000u, 5000u, 1u, two_rows}, no_store, listener, alone, stop);
            std::thread run([&] {
                for (std::optional<NpfServeTaken> taken; (taken = serve.take(true));) {
                    const NpfServeSpans &got = taken->spans;
                    const bool same = got.count == two.count && got.size == two.size &&
                                      std::memcmp(got.bytes, two.bytes, two.size) == 0;
                    taken_with += same ? 1u : 0u;
                    taken_without += got.count == 0u && got.size == 0u ? 1u : 0u;
                    Dsv41UserState state = dsv41_handoff_made_state(made_h, made_h);
                    state.windows.resize(npf_pipe_max_layers);
                    state.tokens.assign(taken->ids, taken->ids + made_h + 1u);
                    serve.made(taken->ticket, state, {0u, made_h, 0.0, 0.0, 0.0});
                }
                serve.end(NpfServeOutcome::stopping);
            });
            const auto asked = [&](uint64_t nonce, const NpfServeSpans &spans) {
                return npf_ask(loopback(port), loopback(far.port), secret, 0xC0u, nonce, prompt.data(), made_ids, spans,
                               0u, 20000u, npf_ask_unwatched);
            };
            const NpfAsked with = asked(6u, two), over = asked(7u, three), without = asked(7u, {});
            stop = 1;
            run.join();
            npf_serve_require(is(with, NpfServeOutcome::attached, npf_ask_attached) && with.answer.h == made_h &&
                                  taken_with == 1u,
                              "a request with two images' spans is not attached, or its run was not given the spans "
                              "as sent");
            npf_serve_require(is(over, NpfServeOutcome::images, npf_ask_ids) && taken_with == 1u,
                              "a request of more rows of spans than the server takes is not answered images");
            npf_serve_require(is(without, NpfServeOutcome::attached, npf_ask_attached) && taken_without == 1u,
                              "a text request at a server that takes images is not attached with no span");
        }
        close(listener);
        Served served(store, filler, 4096u, {4u, 2u, 3000u, 5000u, 1u, 0u}, alone, 0.02);
        const NpfAsked none = npf_ask(loopback(served.port), loopback(far.port), secret, 0xC1u, 5u, prompt.data(), 700u,
                                      two, 0u, 20000u, npf_ask_unwatched);
        npf_serve_require(is(none, NpfServeOutcome::images, npf_ask_ids),
                          "a request with spans at a server that takes no image is not answered images");
    }
    {
        // A request that asks to be told when the run takes it is told (NPFT) before its answer, and attached as
        // one that asks nothing; one that asks nothing is told nothing.
        Served served(store, filler, 4096u, {4u, 2u, 3000u, 5000u, 1u, 0u}, alone, 0.02);
        const NpfAsked told = npf_ask(loopback(served.port), loopback(far.port), secret, 0xC3u, 7u, prompt.data(),
                                      900u, {}, 0u, 20000u, npf_ask_unwatched, 3000u, false, true);
        npf_serve_require(is(told, NpfServeOutcome::attached, npf_ask_attached) && told.taken &&
                              told.answer.h == h_of(900u),
                          "a request that asks to be told when it is taken is not told so and attached");
        const NpfAsked untold = npf_ask(loopback(served.port), loopback(far.port), secret, 0xC4u, 8u, prompt.data(),
                                        900u, {}, 0u, 20000u, npf_ask_unwatched, 3000u, false, false);
        npf_serve_require(is(untold, NpfServeOutcome::attached, npf_ask_attached) && !untold.taken,
                          "a request that asks nothing is told it is taken, or is not attached");
        // One refused at once (a cold bound the pipeline's server answers cold) is told nothing before its answer.
        const NpfAsked cold = npf_ask(loopback(served.port), loopback(far.port), secret, 0xC5u, 9u, prompt.data(),
                                      900u, {}, 5u, 20000u, npf_ask_unwatched, 3000u, false, true);
        npf_serve_require(is(cold, NpfServeOutcome::cold, npf_ask_cold) && !cold.taken,
                          "a request answered cold at once is told it is taken");
    }
    {
        // A server whose listener stands and whose run has not opened its threads (one started, its Galaxy opening)
        // holds a connection in its backlog unanswered: a maker's ask ends no_hello, failed, in its hello_ms, not
        // its wait_ms, so its front asks another maker with no keep-alive sent.
        uint16_t port = 0;
        const int listener = dsv41_handoff_listen(dsv41_handoff_loopback("127.0.0.1:0"), port);
        const auto asked_at = NpfServeClock::now();
        const NpfAsked unopened = npf_ask(loopback(port), loopback(far.port), secret, 0xC2u, 6u, prompt.data(), 700u, {},
                                          0u, 20000u, npf_ask_unwatched, 300u, false);
        const double waited = npf_serve_since(asked_at);
        close(listener);
        npf_serve_require(unopened.status == npf_ask_failed && unopened.words == "no_hello" && waited < 2.0,
                          "an ask of a server that says no hello is not failed no_hello within its hello_ms");
    }
    {
        // A stop from idle, of a run of a million passes: it ends where it is. The run is idle behind the answer,
        // so the count read beside it is still.
        Served served(store, filler, long_run, {4u, 2u, 3000u, 5000u, 1u, 0u}, alone, 0.01);
        npf_serve_require(is(ask(served, secret, 0xB8u, 1u, 600u), NpfServeOutcome::attached, npf_ask_attached),
                          "a request of a long run is not attached");
        stopped_at = served.live.store.pass.number;
        served.finish();
        npf_serve_require(stopped_at != 0u && served.live.early() && served.live.store.pass.number == stopped_at,
                          "a stop from idle lays a pass");
    }
    // A wkv tile of one unit, the pod's: as many passes as its count of banks holds and none more.
    constexpr uint32_t most_wkv = UINT32_MAX / TT_NPF_WKV_UNIT_BANKS;
    const auto banks_fit = [](uint32_t passes) {
        try {
            npf_banks_fit(passes, TT_NPF_UNIT_ROWS, TT_NPF_WKV_UNIT_BANKS);
        } catch (const std::runtime_error &) {
            return false;
        }
        return true;
    };
    npf_serve_require(banks_fit(most_wkv) && !banks_fit(most_wkv + 1u),
                      "a dense tile's load does not refuse the first count of passes past its banks'");
    {
        // An ask stopped while its rows are in the chips, a pass a fifth of a second: it ends only once the server
        // holds its request no more, and no state of it is sent under its nonce, which the next ask's state takes.
        Served served(store, filler, 4096u, {4u, 2u, 3000u, 5000u, 1u, 0u}, alone, 0.2);
        int told[2];
        npf_serve_require(pipe(told) == 0, "no pipe to stop an ask by");
        const int stopped_by[2] = {told[1], -1};
        NpfAsked stopped;
        std::thread asking([&] {
            stopped = npf_ask(loopback(served.port), loopback(far.port), secret, 0xF0u, 8u, prompt.data(), 700u, {}, 0u,
                              20000u, stopped_by);
        });
        while (served.serve.held() != 1u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        close(told[0]);
        asking.join();
        close(told[1]);
        npf_serve_require(stopped.status == npf_ask_stopped && served.serve.held() == 0u &&
                              served.serve.answered(NpfServeOutcome::attached) == 0u,
                          "a stopped ask does not end behind the server's end of its request, or its state is sent");
        npf_serve_require(is(ask(served, secret, 0xF0u, 8u, 700u), NpfServeOutcome::attached, npf_ask_attached),
                          "the nonce of a stopped ask does not take the next ask's state");
        served.finish();
    }
    {
        // Two decode servers' receivers, a secret each. A state goes to the receiver its request names and to no
        // other; the first's secret asks nothing of the second; the server's own port is no receiver.
        const std::string second_kept = under + "/second";
        std::filesystem::create_directories(second_kept);
        NpfServeTestFar second(handoff, other, second_kept);
        Served served(store, filler, 4096u, {4u, 2u, 3000u, 5000u, 1u, 0u},
                      {alone[0], {loopback(second.port), other, handoff}}, 0.02);
        const int32_t *const theirs = prompt.data() + 3000u;
        const NpfAsked to_first = ask_ids(served, far.port, secret, 0xF0u, 1u, prompt.data(), 700u);
        const NpfAsked to_second = ask_ids(served, second.port, other, 0xF0u, 1u, theirs, 900u);
        Dsv41UserState crossed{};
        crossed.tokens.assign(theirs, theirs + to_second.answer.h + 1u);
        npf_serve_require(is(to_first, NpfServeOutcome::attached, npf_ask_attached) &&
                              is(to_second, NpfServeOutcome::attached, npf_ask_attached) &&
                              keeps_under(kept, prompt.data(), to_first.answer.h) &&
                              keeps_under(second_kept, theirs, to_second.answer.h) &&
                              !std::filesystem::exists(dsv41_handoff_kept(kept, crossed)),
                          "a state of two receivers' server is not kept by the receiver its request names alone");
        const NpfAsked wrong = ask_ids(served, second.port, secret, 0xF0u, 2u, prompt.data(), 700u);
        npf_serve_require(wrong.status == npf_ask_failed && wrong.words == "auth",
                          "a request for one receiver under another's secret is not auth");
        // The server may close before the client's ids are out.
        const NpfAsked unnamed = ask_ids(served, served.port, secret, 0xF0u, 2u, prompt.data(), 700u);
        npf_serve_require(unnamed.status == npf_ask_failed &&
                              (unnamed.words == "no_answer" || unnamed.words == "request_unsent"),
                          "a request that names no receiver of the server's is answered");
        served.finish();
    }
    constexpr uint32_t tenants = 16u, turn_ids = 700u;
    {
        // More tenants than the store has places and the server keys, in turn, each with the one prompt: each is
        // attached from nothing, no tenant's rows another's. The last one's rows are still its own; the first one's
        // place went to a later tenant's stream and its key to a later tenant, so its prompt runs from nothing
        // again.
        const NpfServeLimits few{4u, 2u, 3000u, 5000u, 1u, 0u};
        npf_serve_require(tenants > npf_serve_keys(store.places, few.asks) && tenants > store.places,
                          "the test's tenants are not more than its server's keys and its store's places");
        Served served(store, filler, 4096u, few, alone, 0.01);
        const auto from_nothing = [&](const NpfAsked &asked) {
            return is(asked, NpfServeOutcome::attached, npf_ask_attached) && asked.answer.held == 0u &&
                   asked.answer.did == uint32_t(NpfReplayAdmit::started) && asked.answer.rows == h_of(turn_ids);
        };
        for (uint32_t tenant = 0; tenant < tenants; ++tenant) {
            npf_serve_require(from_nothing(ask(served, secret, 0x500u + tenant, 1u + tenant % 8u, turn_ids)),
                              "a tenant past the server's keys or the store's places is not attached, or not from "
                              "nothing: it is refused, or runs on another tenant's rows");
        }
        const NpfAsked last = ask(served, secret, 0x500u + tenants - 1u, 1u, turn_ids);
        npf_serve_require(is(last, NpfServeOutcome::attached, npf_ask_attached) &&
                              last.answer.did == uint32_t(NpfReplayAdmit::resumed) &&
                              last.answer.held == h_of(turn_ids) && last.answer.rows == 0u,
                          "the tenant asked last does not hold its own rows still");
        npf_serve_require(from_nothing(ask(served, secret, 0x500u, 2u, turn_ids)),
                          "a tenant whose place a later tenant's stream took is not run from nothing again");
        served.finish();
    }
    int spent_status = 0;
    {
        // A run of 40 passes: a cold prompt of 3,000 ids is 6 of them, and with the passes the bound keeps for it
        // no sixth one is held.
        Served served(store, filler, 40u, {4u, 2u, 3000u, 5000u, 1u, 0u}, alone, 0.01);
        uint32_t attached = 0;
        // A room a request: the far end gives one back behind its state's file.
        NpfAsked asked = ask(served, secret, 0xD0u, 1u, 3000u);
        while (is(asked, NpfServeOutcome::attached, npf_ask_attached)) {
            ++attached;
            asked = ask(served, secret, 0xD0u + attached, 1u + attached, 3000u);
        }
        npf_serve_require(is(asked, NpfServeOutcome::spent, npf_ask_held) && attached == 5u,
                          "a run that no longer holds a prompt's rows does not answer spent, or not at its bound");
        served.engine.join();
        npf_serve_require(served.serve.spent() && !served.live.early() &&
                              is(ask(served, secret, 0xD0u, 1u, 600u), NpfServeOutcome::spent, npf_ask_held),
                          "a spent run does not end by itself at its last pass, or a request after it is not "
                          "answered spent");
        spent_status = served.serve.spent() ? npf_serve_spent : npf_serve_stopped;
    }
    std::filesystem::remove_all(under);
    std::printf("npf serve test: on a server with no device and a far end that keeps, four requests at once of two "
                "tenants each attached at its h and kept as its ids to the step's token with %u rings; a returning "
                "turn went on from its key's last h and another tenant's same prompt from nothing; %u tenants in turn "
                "over %u places and %u keys were each attached from nothing, the last still on its own rows and the "
                "first, its place taken, from nothing again; a prompt under the "
                "band short, one past the ids long, another secret auth, a nonce with no room refused no_room; one "
                "key's three prompts at once were each admitted as it arrived and kept as its own ids; a "
                "third request of two held full; a stop answered the two it held, a stream's second behind its first, "
                "and stopping after, its run ended short of its passes; a stop from idle ended a run of %u passes at "
                "pass %u, where it was; a wkv tile of a unit loads %u passes and refuses one more; "
                "an ask stopped with its rows in the chips ended behind the server's end of it, "
                "no state sent; a server of two receivers sent each request's state to the receiver it named "
                "alone, answered one receiver's request under the other's secret auth and one that named neither "
                "not at all; a run of 40 passes attached 5 cold prompts of 3,000 ids and answered the sixth spent "
                "and laid them all, its status %d\n",
                npf_pipe_max_layers, tenants, store.places, npf_serve_keys(store.places, 2u), long_run, stopped_at,
                most_wkv, spent_status);
}

} // namespace

// tt-lab npf-serve --device|--fake|--test ...: the pipeline's server (this file's head).
int npf_serve_main(int argc, char **argv) {
    try {
        const std::string kind = argc > 2 ? argv[2] : "";
        if (kind == "--test" && argc == 3) {
            npf_serve_test();
            return 0;
        }
        NpfServeFlags flags;
        std::string shares, filler_path, scan, flight, stream, behind, wkv_lanes, cross_ms;
        std::vector<std::pair<const char *, std::string *>> all = flags.all();
        const bool device = kind == "--device";
        if (device) {
            all.insert(all.end(), {{"--shares", &shares},
                                   {"--filler", &filler_path},
                                   {"--scan", &scan},
                                   {"--flight", &flight},
                                   {"--stream", &stream},
                                   {"--behind", &behind},
                                   {"--wkv-lanes", &wkv_lanes}});
        } else {
            all.push_back({"--cross-ms", &cross_ms});
        }
        if ((!device && kind != "--fake") || argc != 3 + 2 * int(all.size()) ||
            !dsv41_handoff_flags(argc, argv, 3, all)) {
            std::fprintf(
                stderr,
                "usage: tt-lab npf-serve --device|--fake --listen 127.0.0.1:PORT --to 127.0.0.1:PORT[,...]\n"
                "         --secret FILE[,...] --limits FILE[,...] --band N --passes N --rows N --places N --kept N\n"
                "         --aged N --pool N\n"
                "         --connections N --asks N --ids N --request-ms N\n"
                "         (--device: --shares DIR --filler IDS_FILE --scan N --flight N --stream N --behind N\n"
                "          --wkv-lanes N; --fake: --cross-ms N)\n"
                "       tt-lab npf-serve --test\n"
                "  The pipeline's server: the live run (npf-live-bench) behind a socket on loopback. A request\n"
                "  (tt-lab npf-ask) is a tenant's key, a hand-off's nonce, a receiver of --to and a prompt's ids;\n"
                "  its state at h is sent under the nonce to that receiver as dsv41-state-send sends one, and its\n"
                "  answer is the outcome by name, counts and times. --to, --secret and --limits are lists of one\n"
                "  length, a comma between two: a decode server's receiver, its secret and its hand-off's limits\n"
                "  each, and a request is checked under its receiver's secret. h is the most\n"
                "  whole chunks of 32 that leave a tail of --band ids or more before the step's token. Every flag\n"
                "  is required. --passes: the run's passes, the count the chips' jobs take; when they no longer\n"
                "  hold a request's rows it is answered spent, the run ends and the status is 75, for a supervisor\n"
                "  to start it again. A pass no request takes is not laid, so the count bounds the rows a run\n"
                "  serves and not its time: it costs 5.1 KB of the host a pass, and a load refuses one past a\n"
                "  dense tile's count of banks (1,789,568 at --rows 512 --wkv-lanes 2).\n"
                "  --aged: the rows of a pass kept for the stream that has waited longest, the\n"
                "  others' rows the fewest left first (0: first come first). --pool: the store's tokens (0: all\n"
                "  the chips' pages). --asks: the requests held at once of --connections sockets, one more is\n"
                "  answered full; --ids: a prompt's ids at most; --request-ms: from a connection's accept to its\n"
                "  request's last byte. A tenant shares rows with no other, and none is refused for being one\n"
                "  more: a new prompt with no place free takes the place of the stream unused longest, whoever's.\n"
                "  --filler: an ids file whose longest prompt fills the rows of a pass no request takes, and the\n"
                "  last passes of a spent run. SIGTERM or SIGINT: no new request is taken (stopping), those held\n"
                "  are answered, no pass is laid past theirs, the host ends the chips' jobs where they are and the\n"
                "  status is 0; no row of such a run is checked. --fake: no device; a pass leaves --cross-ms after\n"
                "  it is laid and a state is a made one.\n");
            return npf_serve_usage;
        }
        if (!device) {
            const double cross_s = double(npf_serve_number("--cross-ms", cross_ms, 60000u)) / 1e3;
            const std::vector<int32_t> ids(npf_bench_kv_pages * TT_DSV41_KV_PAGE_ENTRIES, 7);
            return npf_serve_with(flags, {0u, ids.data(), uint32_t(ids.size())},
                                  [&](NpfLive &live, NpfServe &serve) { npf_serve_fake_run(live, serve, cross_s); });
        }
        constexpr uint32_t u32 = UINT32_MAX;
        const NpfIdsFile file = npf_read_ids(filler_path);
        const uint32_t scan_chip = uint32_t(npf_serve_number("--scan", scan, u32));
        const uint32_t flying = uint32_t(npf_serve_number("--flight", flight, u32));
        set_npf_streams(uint32_t(npf_serve_number("--rows", flags.rows, u32)),
                        uint32_t(npf_serve_number("--stream", stream, u32)),
                        uint32_t(npf_serve_number("--behind", behind, u32)),
                        uint32_t(npf_serve_number("--wkv-lanes", wkv_lanes, u32)));
        return npf_serve_with(flags, npf_live_filler(file, npf_bench_kv_pages * TT_DSV41_KV_PAGE_ENTRIES),
                              [&](NpfLive &live, NpfServe &serve) {
                                  npf_serve_on_galaxy([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid) {
                                      npf_serve_device_run(api, ports, grid, shares, scan_chip, flying, live, serve);
                                  });
                              });
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return npf_serve_failed;
    }
}

// tt-lab npf-ask: one request to the pipeline's server, by hand or as a serving front's maker (this file's head).
int npf_ask_main(int argc, char **argv) {
    try {
        int words = 2;
        while (words + 1 < argc && std::string_view(argv[words]).rfind("--", 0) == 0) {
            words += 2;
        }
        const bool maker = argc - words == 5;
        std::string to, secret_path, key_text, nonce_text, ids_path, wait_ms, arrive;
        std::vector<std::pair<const char *, std::string *>> all = {
            {"--to", &to}, {"--wait-ms", &wait_ms}, {"--arrive", &arrive}};
        if (!maker) {
            all.insert(
                all.end(),
                {{"--secret", &secret_path}, {"--key", &key_text}, {"--nonce", &nonce_text}, {"--ids", &ids_path}});
        }
        if ((argc != words && !maker) || words != 2 + 2 * int(all.size()) ||
            !dsv41_handoff_flags(words, argv, 2, all)) {
            std::fprintf(
                stderr,
                "usage: tt-lab npf-ask --to 127.0.0.1:PORT --wait-ms N --arrive 127.0.0.1:PORT --secret FILE\n"
                "                      --key HEX --nonce N --ids FILE\n"
                "       tt-lab npf-ask --to 127.0.0.1:PORT --wait-ms N --arrive 127.0.0.1:PORT\n"
                "                      NONCE ARRIVE SECRET_FILE LIMITS_FILE COUNT\n"
                "  One request to the pipeline's server at --to (tt-lab npf-serve): the prompt's state is made\n"
                "  there and sent under the nonce to the decode receiver at --arrive, one of that server's --to,\n"
                "  under that receiver's secret. The first form's prompt is the one request of an ids file\n"
                "  (tt-lab npf-ids) and its tenant's key 1 to 16 hex digits. The second is a serving front's\n"
                "  maker as it stands: the front's five words after the row's own, the COUNT ids on standard\n"
                "  input, the tenant's key in DSV41_TENANT (16 hex digits), the secret the front's SECRET_FILE;\n"
                "  with DSV41_IMAGES=N in its environment the N images' spans follow the ids on standard input\n"
                "  and go to the server behind them, which takes them where it is started to; with\n"
                "  DSV41_COLD_ROWS=N the server makes the state only where N rows or fewer of the prompt are\n"
                "  past what a session of the tenant's holds, and answers cold where more are;\n"
                "  --arrive is the room's receiver as the front's table writes it, and a room of another\n"
                "  receiver's is refused; a maker's server says its hello within 3 s, else no_hello (66), and a maker writes\n"
                "  `npf_ask sent` once its request is all with a server; with DSV41_TAKEN=1 it asks the server to\n"
                "  tell it when its run takes the request into its work and writes `npf_ask taken` then (a server\n"
                "  of a release before it answers such a request malformed). Standard output: the outcome by name,\n"
                "  then counts and times, on the last line.\n"
                "  Exit: 0 attached; 64 short, long or images (no state is made of the prompt); 65 full, spent, "
                "stopping,\n"
                "  unplaced, keys or no server (nothing was sent); 66 refused, failed, auth, or no answer (a\n"
                "  receiver the server does not send to); 67 the input was not COUNT ids; 68 capacity (the\n"
                "  prompt's rows pass a room of the device's select: no server makes its state); 69 cold (more\n"
                "  of the prompt's rows are past what a session holds than the server makes for one request);\n"
                "  70 stopped by a closed output.\n");
            return npf_ask_usage;
        }
        const sockaddr_in at = dsv41_handoff_loopback(to);
        const uint32_t wait = uint32_t(npf_serve_number("--wait-ms", wait_ms, UINT32_MAX));
        NpfAskInput input{};
        NpfIdsFile file;
        const char *tenant = maker ? std::getenv("DSV41_TENANT") : nullptr;
        const char *images = maker ? std::getenv("DSV41_IMAGES") : nullptr;
        const char *cold = maker ? std::getenv("DSV41_COLD_ROWS") : nullptr;
        const char *taken = maker ? std::getenv("DSV41_TAKEN") : nullptr;
        if (taken != nullptr && std::string_view(taken) != "1") {
            throw std::invalid_argument("npf ask: a maker's DSV41_TAKEN is 1 where it is set");
        }
        if (maker && (tenant == nullptr || std::strlen(tenant) != 16u)) {
            throw std::invalid_argument("npf ask: a maker's tenant is DSV41_TENANT in its environment, 16 hex digits");
        }
        if (maker && arrive != argv[words + 1]) {
            throw std::invalid_argument("npf ask: the room's receiver " + std::string(argv[words + 1]) +
                                        " is not --arrive's, " + arrive);
        }
        if (maker) {
            input =
                npf_ask_input(uint32_t(npf_serve_number("COUNT", argv[words + 4], UINT32_MAX)),
                              images ? uint32_t(npf_serve_number("DSV41_IMAGES", images, npf_serve_images_most)) : 0u);
        } else {
            file = npf_read_ids(ids_path);
            if (file.requests.size() != 1u) {
                throw std::invalid_argument("npf ask: " + ids_path + " holds " + std::to_string(file.requests.size()) +
                                            " requests, not one");
            }
        }
        const NpfAsked asked = npf_ask(
            at, dsv41_handoff_loopback(arrive), dsv41_handoff_secret_file(maker ? argv[words + 2] : secret_path),
            npf_ask_key(maker ? tenant : key_text), dsv41_nonce_of(maker ? argv[words] : nonce_text.c_str()),
            maker ? input.ids() : file.requests[0].ids, maker ? input.count : file.requests[0].count, input.spans,
            cold ? uint32_t(npf_serve_number("DSV41_COLD_ROWS", cold, UINT32_MAX)) : 0u, wait,
            maker ? npf_ask_outputs : npf_ask_unwatched, maker ? npf_ask_hello_ms : UINT32_MAX, maker, taken != nullptr);
        if (asked.status != npf_ask_stopped) {
            npf_ask_say(asked);
        }
        return asked.status;
    } catch (const NpfAsked &asked) {
        npf_ask_say(asked);
        return asked.status;
    } catch (const Dsv41PfMakeEnd &end) {
        std::printf("npf_ask %s\n", end.words.c_str());
        return npf_ask_failed;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return npf_ask_failed;
    }
}

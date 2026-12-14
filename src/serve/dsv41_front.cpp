// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_admission.h"
#include "serve/dsv41_stream_watch.h"
#include "serve/dsv41_front.h"

#include "vision/dsv41_image.h"
#include "vision/dsv41_image_wire.h"
#include "common/sha256.h"

#include <algorithm>
#include <cctype>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// A maker reads its prompt's ids as the front holds them.
static_assert(std::endian::native == std::endian::little);

namespace {

using Event = Dsv41FrontEvent;

constexpr uint64_t ms_ns = 1000000ull;
constexpr size_t end_text_bytes = 64, message_bytes = 512;
// The pieces the front's encodes remember (Dsv41PieceMemo), 64 bytes a piece.
constexpr size_t dsv41_front_memo_pieces = size_t(1) << 16;
// A response's label, which the front lays behind a decode server's status line.
constexpr std::string_view label_name = "X-Dsv41-Prefill: ";
// The headers that tell a decode server the room of a request the front forwards, and the prompt's tokens its
// maker's cache held.
constexpr std::string_view room_name = "X-Dsv41-Room: ", cached_name = "X-Dsv41-Cached-Tokens: ",
                           ids_name = "X-Dsv41-Ids: ";
// The header of a request that is asked again where its reply begins as content, 0 on its first ask and 1 on its
// second, and a decode server's code for such a reply.
constexpr std::string_view again_name = "X-Dsv41-Again: ", content_code = "content_begun";
// A turn's word to its decode server, and the code of the 503 that seats none of it.
constexpr std::string_view turn_line = "X-Dsv41-Turn: 1\r\n", turn_code = "turn_unseated";
// A maker's line once its request is all with its server (npf-ask's): what its stream's keep-alive counts from.
constexpr std::string_view maker_sent_line = "npf_ask sent", maker_taken_line = "npf_ask taken";
// The word of a maker's last line that its cache's held tokens follow.
constexpr std::string_view held_word = "held";
// The positions a delta onto the state of a prompt of `count` ids holds to (Dsv41HandoffRecord cached): the prompt's
// last whole dsv41_handoff_kept_align before its last id.
constexpr size_t kept_positions(size_t count) {
    return count == 0 ? 0 : (count - 1) / dsv41_handoff_kept_align * dsv41_handoff_kept_align;
}
// A hash of ids (FNV-1a over their bytes), one id on from `hash`: a room's mark, never a state's name.
constexpr uint64_t mark_basis = 14695981039346656037ull;
constexpr uint64_t mark_on(uint64_t hash, int32_t id) {
    for (unsigned byte = 0; byte < 4; ++byte) {
        hash = (hash ^ (uint32_t(id) >> 8 * byte & 0xFFu)) * 1099511628211ull;
    }
    return hash;
}
// A word's bits mixed (splitmix64's finish): two words that differ in a bit differ in about half of theirs.
constexpr uint64_t mixed(uint64_t word) {
    word = (word ^ word >> 30) * 0xbf58476d1ce4e5b9ull;
    word = (word ^ word >> 27) * 0x94d049bb133111ebull;
    return word ^ word >> 31;
}
// A maker's name's word, and its weight for a conversation by it (dsv41_front_maker_weight).
constexpr uint64_t maker_word(std::string_view name) {
    uint64_t hash = mark_basis;
    for (const char byte : name) {
        hash = (hash ^ uint8_t(byte)) * 1099511628211ull;
    }
    return mixed(hash);
}
constexpr uint64_t maker_weight(uint64_t conversation, uint64_t word) {
    return mixed(conversation ^ word);
}
// The room a response keeps for its label's line until it is laid.
constexpr size_t label_room = label_name.size() + 64;
// A kept-alive stream's comment, a chunk each, until its response's first byte; and the comment's word before a
// label laid in a kept-alive stream's body, where its head has none.
constexpr std::string_view keep_alive_text = ": keep-alive\n\n", comment_word = ": ";
// The routes that are requests, by Dsv41Route: each is forwarded to its decode server under its own path.
constexpr std::string_view request_paths[] = {"/v1/chat/completions", "/v1/completions"};
// The routes that ask a request's ids, by Dsv41Route: the front's own, as a decode server answers them.
constexpr std::string_view render_paths[] = {"/v1/chat/completions/render", "/v1/completions/render"};
// An image request's spans on their way from the tower's server to its maker: the bytes a record holds of them.
constexpr size_t span_relay_bytes = size_t(1) << 16;
// How long a turn waits at most while a maker's command has closed its output, or is told to stop, and is not
// reaped yet.
constexpr int reap_ms = 5;
// A decode server's health probe, and the status line's first bytes of a server that serves.
constexpr std::string_view probe_request = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
constexpr std::string_view probe_healthy = "HTTP/1.1 200";

struct Told {
    const char *name;
    int status; // 0: no response of its own.
    bool retry;
    const char *message;
};

constexpr Told told[dsv41_front_events] = {
    {"connection", 0, false, ""},
    {"connection_limit", 0, false, ""},
    {"served", 0, false, ""},
    {"relayed", 0, false, ""},
    {"decode_cut", 0, false, ""},
    {"decode_refused", 0, false, ""},
    {"decode_full", 0, false, ""},
    {"decode_error", 0, false, ""},
    {"decode_unavailable", 0, false, ""},
    {"head_refused", 0, false, ""},
    // A 429, not a 404: a route this front does not serve may be another provider's (an embeddings or a responses
    // route), so a client with other servers asks one; the line names the method and the path (answer).
    {"route_not_found", 429, true,
     "the front serves GET /health (and GET /tt-liveness, the same), GET /metrics, GET /v1/models, POST "
     "/v1/chat/completions and POST /v1/completions"},
    {"method_not_allowed", 405, false, "the route does not take this method"},
    {"no_bearer", 401, false, "the request brings no bearer token"},
    {"bearer_not_accepted", 401, false, "the bearer token is not one the front accepts"},
    {"not_json_type", 415, false, "a request's body is application/json"},
    {"front_queue_full", 429, true, "the front holds as many requests as its queue takes"},
    {"field_refused", 400, false, ""},
    {"messages_refused", 429, true,
     "the request's messages are not ones this server reads; another server may"},
    {"prompt_refused", 400, false, ""},
    {"form_refused", 400, false, ""},
    {"prompt_bound", 400, false, "the prompt's ids are outside what its maker reaches"},
    {"seat_deadline", 429, true, "no maker and room were free for the request in the time the front gives it"},
    {"make_deadline", 429, true, "the prompt's state was not made and handed off in the time the front gives it"},
    {"maker_failed", 429, true, "the prompt's state was not made or not handed off"},
    {"maker_held", 429, true, "the prompt's maker is held, and nothing was made"},
    {"maker_capacity", 400, false,
     "the prompt's state cannot be made: its content passes a bound of the maker's device"},
    {"prompt_cold", 429, true,
     "the part of the prompt that no earlier request of its conversation brought is longer than one request may "
     "bring here now; a conversation may grow to the full context turn by turn"},
    {"maker_killed", 0, false, ""},
    {"rooms_silent", 0, false, ""},
    {"rooms_told", 0, false, ""},
    {"room_unknown", 0, false, ""},
    {"decode_unreachable", 429, true, "the decode server did not take the front's connection"},
    {"decode_closed", 429, true, "the decode server closed before its response"},
    {"reply_deadline", 429, true, "the decode server's response did not end in the time the front gives it"},
    {"write_deadline", 0, false, ""},
    {"idle_deadline", 0, false, ""},
    {"head_deadline", 408, false, "the request's head did not arrive in the time the front gives it"},
    {"body_deadline", 408, false, "the request's body did not arrive in the time the front gives it"},
    {"client_gone", 0, false, ""},
    {"bytes_past_body", 0, false, ""},
    {"stopping", 503, true, "the front is stopping"},
    {"decode_down", 0, false, ""},
    {"decode_up", 0, false, ""},
    {"no_decode", 503, true, "no decode server of the front's is up"},
    {"image_refused", 429, true, "the request's image is not one the server can read"},
    {"tower_unreachable", 429, true, "the image tower's server did not take the front's connection"},
    {"tower_closed", 429, true, "the image tower's server closed before the request's images were all its maker's"},
    {"tower_deadline", 429, true, "the request's images were not through the tower in the time the front gives them"},
    {"asked_again", 0, false, ""},
    {"turn_passed", 0, false, ""},
    {"images_over", 429, true, "the request's images are more than this server makes in one request"},
    {"kept_alive", 0, false, ""},
    {"failed_in_stream", 0, false, ""},
    {"messages_over", 429, true,
     "the request's messages hold a form, a tool or a size this server does not serve; another server may"},
    {"admit_deadline", 429, true,
     "no prefill server took the prompt into its work in the time the front gives it; another server may"},
    {"no_maker", 503, true, "all prefill workers are quarantined"},
};

const Told &telling(Event event) {
    return told[size_t(event)];
}

// Whether an image's refusal is this server's own bound (a format, a form or a size it does not take, which another
// server may): its request is 429 images_over, so a client with other servers goes there. Bytes that are no image
// anywhere (no source, broken base64, a corrupt file) are the request's own: a 400 image_refused.
bool image_ours(Dsv41ImageError error) {
    return error == Dsv41ImageError::webp || error == Dsv41ImageError::gif || error == Dsv41ImageError::format ||
           error == Dsv41ImageError::unsupported || error == Dsv41ImageError::too_large;
}

// Whether a chat error is this server's own (messages_over, a 429 another server may answer) rather than the
// request's (messages_refused, which any server would refuse; a 429 too, refuse_messages). By the request another
// server would take:
//   ours   tool_choice                  "required", "none" or a named tool: served elsewhere, not here yet
//          opened_calls                 a call block opened where the template has no reply to open it in
//          tool_declaration, tool_call  a declaration or a call the release's template cannot write (its names, a
//                                       namespace, arguments Python would read otherwise); a few are shapes a strict
//                                       server refuses too, and those cost a client one more server's answer
//          encoding_field               content_blocks, or wo_eos where the release's encoding does not take it:
//                                       the release's own fields, which another server ignores
//          image_input                  an image block where this front serves no images
//          too_many_messages, too_many_tools, too_many_calls, arena_full, prompt_full: the front's own bounds
//   theirs json, not_messages, no_messages, field_type, unknown_role, unknown_task, tools_not_array, effort,
//          number_range, image_source, image_token (the image placeholder written in a text)
bool chat_ours(Dsv41ChatError error) {
    switch (error) {
    case Dsv41ChatError::tool_choice:
    case Dsv41ChatError::opened_calls:
    case Dsv41ChatError::tool_declaration:
    case Dsv41ChatError::tool_call:
    case Dsv41ChatError::encoding_field:
    case Dsv41ChatError::image_input:
    case Dsv41ChatError::too_many_messages:
    case Dsv41ChatError::too_many_tools:
    case Dsv41ChatError::too_many_calls:
    case Dsv41ChatError::arena_full:
    case Dsv41ChatError::prompt_full:
        return true;
    default:
        return false;
    }
}

// A chat error's word for the lines and a messages_over's code: its enumerator's name (dsv41_chat_error_name is a
// sentence, the 400's message).
const char *chat_error_word(Dsv41ChatError error) {
    switch (error) {
    case Dsv41ChatError::none: return "none";
    case Dsv41ChatError::json: return "json";
    case Dsv41ChatError::not_messages: return "not_messages";
    case Dsv41ChatError::no_messages: return "no_messages";
    case Dsv41ChatError::too_many_messages: return "too_many_messages";
    case Dsv41ChatError::field_type: return "field_type";
    case Dsv41ChatError::encoding_field: return "encoding_field";
    case Dsv41ChatError::unknown_role: return "unknown_role";
    case Dsv41ChatError::unknown_task: return "unknown_task";
    case Dsv41ChatError::image_input: return "image_input";
    case Dsv41ChatError::image_token: return "image_token";
    case Dsv41ChatError::image_source: return "image_source";
    case Dsv41ChatError::too_many_images: return "too_many_images";
    case Dsv41ChatError::tools_not_array: return "tools_not_array";
    case Dsv41ChatError::too_many_tools: return "too_many_tools";
    case Dsv41ChatError::tool_declaration: return "tool_declaration";
    case Dsv41ChatError::tool_call: return "tool_call";
    case Dsv41ChatError::too_many_calls: return "too_many_calls";
    case Dsv41ChatError::tool_choice: return "tool_choice";
    case Dsv41ChatError::effort: return "effort";
    case Dsv41ChatError::number_range: return "number_range";
    case Dsv41ChatError::arena_full: return "arena_full";
    case Dsv41ChatError::prompt_full: return "prompt_full";
    case Dsv41ChatError::opened_calls: return "opened_calls";
    }
    return "unknown";
}

const char *error_type(int status) {
    if (status == 401) {
        return "authentication_error";
    }
    if (status == 429) {
        return "rate_limit_error";
    }
    return status >= 500 ? "server_error" : "invalid_request_error";
}

// A maker's command's end by its exit status: the state is attached and the request goes on to be relayed, or the
// request ends by `event`, whose row of `told` is the client's status and whether it may send again. 64 and 65 are
// the make command's words (dsv41_front.h). The last row is every other status's and an end by a signal: a launch
// that began and did not end right (66), the send's own refusals, ssh's 255.
struct MakerEnd {
    int status;
    bool attached;
    Event event;
};

constexpr int any_status = -1, maker_ids_short = 67;
constexpr MakerEnd maker_ends[] = {
    {0, true, Event::relayed},          {64, false, Event::prompt_bound}, {65, false, Event::maker_held},
    {68, false, Event::maker_capacity}, {69, false, Event::prompt_cold},  {any_status, false, Event::maker_failed},
};

// `waited` is waitpid's word of the command.
const MakerEnd &maker_end(int waited) {
    const int status = WIFEXITED(waited) ? WEXITSTATUS(waited) : any_status;
    return *std::find_if(std::begin(maker_ends), std::end(maker_ends) - 1,
                         [&](const MakerEnd &end) { return end.status == status; });
}

// Whether a decode server's response of `status` is a refusal, and the event it is counted by.
bool refusal_class(int status, Event &event) {
    event = status == 429   ? Event::decode_full
            : status == 503 ? Event::decode_unavailable
            : status < 500  ? Event::decode_refused
                            : Event::decode_error;
    return status >= 400;
}

uint64_t now_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// Overwrites a secret's bytes. A compiler may not drop the store: the barrier says the bytes are read. A request's
// record is 12 MB of them at its end, on the loop's one thread: a byte at a time was 13 ms of every request.
void wipe(void *bytes, size_t size) {
    std::memset(bytes, 0, size);
    __asm__ __volatile__("" : : "r"(bytes) : "memory");
}

// Closes those of a request's descriptors that are open.
void shut(std::initializer_list<int *> fds) {
    for (int *fd : fds) {
        if (*fd >= 0) {
            close(*fd);
        }
        *fd = -1;
    }
}

// A descriptor as the loop holds it: no call waits and no maker's command inherits it.
bool held(int fd) {
    const int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0;
}

bool held_socket(int fd) {
    const int on = 1;
#ifdef SO_NOSIGPIPE
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)) != 0) {
        return false;
    }
#endif
    return held(fd) && setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on)) == 0;
}

struct Moved {
    size_t bytes;
    bool ended;  // The peer closed, or the descriptor failed.
    bool failed; // The descriptor failed.
};

Moved moved(ssize_t result, bool end_at_zero) {
    if (result > 0) {
        return {size_t(result), false, false};
    }
    const bool waits = result < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
    return {0, !waits && (result < 0 || end_at_zero), !waits && result < 0};
}

Moved read_some(int fd, char *to, size_t room) {
    return moved(read(fd, to, room), true);
}

Moved send_some(int fd, const char *from, size_t size) {
#ifdef MSG_NOSIGNAL
    return moved(send(fd, from, size, MSG_NOSIGNAL), false);
#else
    return moved(send(fd, from, size, 0), false);
#endif
}

// The table.

struct LimitName {
    const char *name;
    uint64_t least, most;
    void (*set)(Dsv41FrontLimits &, uint64_t);
};

constexpr uint64_t u32_most = UINT32_MAX;
// A log line holds a failed maker's two lines.
constexpr uint64_t maker_line_most = 192;
// The words a maker row may give its command before the five the front adds.
constexpr size_t maker_args_most = 64;
// The reads of 1,024 B a command's standard error is given at its end: a pipe's 64 KB, what the command itself can
// have left there. A child of its that still writes there is not followed.
constexpr int error_reads_most = 64;
constexpr LimitName limit_names[] = {
    {"connections", 1, INT32_MAX, [](Dsv41FrontLimits &l, uint64_t v) { l.connections = size_t(v); }},
    {"queue", 1, INT32_MAX / 4, [](Dsv41FrontLimits &l, uint64_t v) { l.queue = size_t(v); }},
    {"head_bytes", 1024, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.http.head_bytes = size_t(v); }},
    {"body_bytes", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.http.body_bytes = size_t(v); }},
    {"arena_bytes", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.chat.arena_bytes = size_t(v); }},
    {"messages", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.chat.messages = size_t(v); }},
    {"tools", 0, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.chat.tools = size_t(v); }},
    {"calls", 0, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.chat.calls = size_t(v); }},
    {"json_depth", 1, INT32_MAX - 1, [](Dsv41FrontLimits &l, uint64_t v) { l.chat.json_depth = int(v); }},
    {"prompt_bytes", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.prompt_bytes = size_t(v); }},
    {"prompt_tokens", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.prompt_tokens = size_t(v); }},
    {"piece_bytes", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.piece_bytes = size_t(v); }},
    {"stop_bytes", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.stop_bytes = size_t(v); }},
    {"out_bytes", 1024, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.out_bytes = size_t(v); }},
    {"idle_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.idle_ms = uint32_t(v); }},
    {"head_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.head_ms = uint32_t(v); }},
    {"body_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.body_ms = uint32_t(v); }},
    {"seat_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.seat_ms = uint32_t(v); }},
    {"make_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.make_ms = uint32_t(v); }},
    {"maker_line_bytes", 1, maker_line_most, [](Dsv41FrontLimits &l, uint64_t v) { l.maker_line_bytes = size_t(v); }},
    {"maker_fails", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.maker_fails = uint32_t(v); }},
    {"maker_down_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.maker_down_ms = uint32_t(v); }},
    {"maker_make_rows", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.maker_make_rows = uint32_t(v); }},
    {"maker_recent_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.maker_recent_ms = uint32_t(v); }},
    {"reply_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.reply_ms = uint32_t(v); }},
    {"write_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.write_ms = uint32_t(v); }},
    {"linger_ms", 0, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.linger_ms = uint32_t(v); }},
    {"retry_after_s", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.retry_after_s = uint32_t(v); }},
    {"probe_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.probe_ms = uint32_t(v); }},
    {"probe_wait_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.probe_wait_ms = uint32_t(v); }},
    {"keepalive_ms", 0, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.keepalive_ms = uint32_t(v); }},
    {"keepalive_every_ms", 1, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.keepalive_every_ms = uint32_t(v); }},
    {"admit_ms", 0, u32_most, [](Dsv41FrontLimits &l, uint64_t v) { l.admit_ms = uint32_t(v); }},
};
// The limits a table may leave out, and what they are then: a stream's keep-alive, none. A table of a release
// before it is read as it was.
struct LimitUnset {
    const char *name;
    uint64_t value;
};
constexpr LimitUnset limits_unset[] = {{"keepalive_ms", 0}, {"keepalive_every_ms", 15000}, {"admit_ms", 10000}};

// A row of the table as written: its line, its words before the fields and its fields, each taken once.
struct Row {
    size_t line;
    std::string kind, name;
    std::vector<std::pair<std::string, std::string>> fields;
    std::vector<bool> taken;

    [[noreturn]] void refuse(const std::string &what) const {
        throw std::invalid_argument("dsv41 front: the table's line " + std::to_string(line) + ": " + what);
    }
    std::string take(const std::string &field) {
        size_t found = fields.size();
        for (size_t i = 0; i < fields.size(); ++i) {
            if (fields[i].first != field) {
                continue;
            }
            if (found != fields.size()) {
                refuse("the field " + field + " is given twice");
            }
            found = i;
        }
        if (found == fields.size()) {
            refuse("a " + kind + " row sets " + field + ", and this one does not");
        }
        taken[found] = true;
        return fields[found].second;
    }
    // Every value of a field a row may repeat, in the row's order.
    std::vector<std::string> take_all(const std::string &field) {
        std::vector<std::string> values;
        for (size_t i = 0; i < fields.size(); ++i) {
            if (fields[i].first == field) {
                taken[i] = true;
                values.push_back(fields[i].second);
            }
        }
        return values;
    }
    void done() const {
        const auto unknown = std::find(taken.begin(), taken.end(), false);
        if (unknown != taken.end()) {
            refuse("a " + kind + " row has no field " + fields[size_t(unknown - taken.begin())].first);
        }
    }
};

uint64_t number_of(const Row &row, const std::string &field, const std::string &text, uint64_t least, uint64_t most) {
    uint64_t number = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    if (text.empty() || parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() || number < least ||
        number > most) {
        row.refuse(field + " is a whole number of " + std::to_string(least) + " to " + std::to_string(most) +
                   ", not `" + text + "`");
    }
    return number;
}

std::vector<std::string> split(const std::string &text, char by) {
    std::vector<std::string> parts;
    std::istringstream in(text);
    for (std::string part; std::getline(in, part, by);) {
        parts.push_back(part);
    }
    return parts;
}

Row row_of(const std::string &text, size_t line) {
    Row row{line, {}, {}, {}, {}};
    std::istringstream in(text);
    in >> row.kind;
    const bool named = row.kind == "decode" || row.kind == "maker";
    if (named && !(in >> row.name)) {
        row.refuse("a " + row.kind + " row begins with its name");
    }
    for (std::string word; in >> word;) {
        const size_t cut = word.find('=');
        if (cut == std::string::npos || cut == 0) {
            row.refuse("`" + word + "` is no field as NAME=VALUE");
        }
        row.fields.emplace_back(word.substr(0, cut), word.substr(cut + 1));
    }
    row.taken.assign(row.fields.size(), false);
    return row;
}

void front_row(Row &row, Dsv41FrontTable &table) {
    table.listen = row.take("listen");
    (void)dsv41_front_loopback(table.listen);
    table.tokenizer = row.take("tokenizer");
    table.model = row.take("model");
    table.tokens = row.take("tokens");
    table.capability = uint32_t(number_of(row, "capability", row.take("capability"), 0, u32_most));
    table.end_token = int32_t(number_of(row, "end_token", row.take("end_token"), 0, INT32_MAX));
    if (table.model.empty() || table.model.size() > 64) {
        row.refuse("the model's name is 1 to 64 bytes");
    }
}

void limit_row(Row &row, Dsv41FrontTable &table, std::vector<bool> &given) {
    if (row.fields.size() != 1) {
        row.refuse("a limit row is one NAME=VALUE");
    }
    const std::string &name = row.fields[0].first;
    const auto limit = std::find_if(std::begin(limit_names), std::end(limit_names),
                                    [&](const LimitName &each) { return name == each.name; });
    if (limit == std::end(limit_names)) {
        row.refuse("the front has no limit " + name);
    }
    const size_t at = size_t(limit - std::begin(limit_names));
    if (given[at]) {
        row.refuse("the limit " + name + " is given twice");
    }
    given[at] = true;
    limit->set(table.limits, number_of(row, name, row.fields[0].second, limit->least, limit->most));
}

// A decode row's turns: a list of the row's rooms a block, each room once in all. Not given: none.
std::vector<std::vector<std::string>> turn_blocks(Row &row, const std::vector<std::string> &rooms) {
    const std::vector<std::string> given = row.take_all("turns");
    if (given.empty()) {
        return {};
    }
    if (given.size() != 1 || given[0].empty()) {
        row.refuse("turns names a block's rooms at least, once");
    }
    std::vector<std::vector<std::string>> blocks;
    std::vector<std::string> named;
    for (const std::string &block : split(given[0], ',')) {
        blocks.push_back(split(block, ':'));
        if (blocks.back().empty()) {
            row.refuse("turns names a block of no room");
        }
        named.insert(named.end(), blocks.back().begin(), blocks.back().end());
    }
    for (const std::string &room : named) {
        if (std::count(rooms.begin(), rooms.end(), room) != 1) {
            row.refuse("turns names " + room + ", which is no room of the row");
        }
        if (std::count(named.begin(), named.end(), room) != 1) {
            row.refuse("turns names the room " + room + " twice");
        }
    }
    return blocks;
}

void decode_row(Row &row, Dsv41FrontTable &table) {
    Dsv41FrontDecode decode{row.name,           row.take("http"),           row.take("arrive"),
                            row.take("secret"), row.take("handoff_limits"), split(row.take("rooms"), ',')};
    (void)dsv41_front_loopback(decode.http);
    (void)dsv41_front_loopback(decode.arrive);
    if (decode.rooms.empty()) {
        row.refuse("rooms names a nonce at least");
    }
    for (const std::string &room : decode.rooms) {
        const std::string nonce = std::to_string(number_of(row, "a room's nonce", room, 1, UINT64_MAX));
        // A maker is given the room as written and a decode server reads it as a number: one nonce is one text.
        if (nonce != room) {
            row.refuse("the room " + room + " is the nonce " + nonce + " written another way");
        }
        if (std::count(decode.rooms.begin(), decode.rooms.end(), room) != 1) {
            row.refuse("the room " + room + " is given twice");
        }
    }
    decode.turns = turn_blocks(row, decode.rooms);
    const bool twice = std::any_of(table.decodes.begin(), table.decodes.end(),
                                   [&](const Dsv41FrontDecode &other) { return other.name == decode.name; });
    if (twice) {
        row.refuse("the decode server " + decode.name + " is given twice");
    }
    table.decodes.push_back(std::move(decode));
}

void maker_row(Row &row, Dsv41FrontTable &table) {
    Dsv41FrontMaker maker{row.name, row.take("kind"), row.take("run"), row.take_all("arg"), 0, 0, 0, false, 0};
    const std::vector<std::string> images = row.take_all("images");
    if (images.size() > 1 || (images.size() == 1 && images[0] != "1")) {
        row.refuse("a maker that takes images says images=1, once");
    }
    maker.images = !images.empty();
    const std::vector<std::string> taken = row.take_all("taken");
    if (taken.size() > 1 || (taken.size() == 1 && taken[0] != "1")) {
        row.refuse("a maker whose server says when it takes a request says taken=1, once");
    }
    maker.taken = !taken.empty();
    const std::vector<std::string> range = split(row.take("ids"), ':');
    if (range.size() != 2) {
        row.refuse("ids is LEAST:MOST");
    }
    maker.least = size_t(number_of(row, "ids' least", range[0], 1, u32_most));
    maker.most = size_t(number_of(row, "ids' most", range[1], maker.least, u32_most));
    const std::vector<std::string> first = row.take_all("first");
    if (first.size() > 1) {
        row.refuse("a maker's first is given once");
    }
    maker.first = first.empty() ? 0 : size_t(number_of(row, "first", first[0], maker.least, maker.most));
    maker.at_once = size_t(number_of(row, "at_once", row.take("at_once"), 1, 4096));
    if (std::find(std::begin(dsv41_front_kinds), std::end(dsv41_front_kinds), maker.kind) ==
        std::end(dsv41_front_kinds)) {
        row.refuse("the front has no maker kind " + maker.kind);
    }
    if (maker.run.empty()) {
        row.refuse("run names the maker's command");
    }
    if (maker.args.size() > maker_args_most) {
        row.refuse("a maker row gives " + std::to_string(maker_args_most) + " arg fields at most, and this one " +
                   std::to_string(maker.args.size()));
    }
    const bool twice = std::any_of(table.makers.begin(), table.makers.end(),
                                   [&](const Dsv41FrontMaker &other) { return other.name == maker.name; });
    if (twice) {
        row.refuse("the maker " + maker.name + " is given twice");
    }
    table.makers.push_back(std::move(maker));
}

void tower_row(Row &row, Dsv41FrontTable &table) {
    if (!table.tower.at.empty()) {
        row.refuse("the tower row is given twice");
    }
    Dsv41FrontTower &tower = table.tower;
    tower.at = row.take("at");
    (void)dsv41_front_loopback(tower.at);
    tower.images = size_t(number_of(row, "images", row.take("images"), 1, 4096));
    tower.source_bytes = size_t(number_of(row, "source_bytes", row.take("source_bytes"), 1, u32_most));
    tower.wait_ms = uint32_t(number_of(row, "wait_ms", row.take("wait_ms"), 1, u32_most));
    table.limits.chat.images = tower.images;
}

void turn_row(Row &row, Dsv41FrontTable &table) {
    if (table.turn.most != 0) {
        row.refuse("the turn row is given twice");
    }
    const std::vector<std::string> range = split(row.take("ids"), ':');
    if (range.size() != 2) {
        row.refuse("ids is LEAST:MOST");
    }
    table.turn.least = size_t(number_of(row, "ids' least", range[0], 1, u32_most));
    table.turn.most = size_t(number_of(row, "ids' most", range[1], table.turn.least, u32_most));
}

} // namespace

size_t dsv41_front_limit_count() {
    return std::size(limit_names);
}

const char *dsv41_front_limit_name(size_t index) {
    return limit_names[index].name;
}

const char *dsv41_front_event_name(Dsv41FrontEvent event) {
    return size_t(event) < dsv41_front_events ? told[size_t(event)].name : "";
}

sockaddr_in dsv41_front_loopback(const std::string &address) {
    constexpr std::string_view host = "127.0.0.1:";
    const std::string port = address.compare(0, host.size(), host) == 0 ? address.substr(host.size()) : "";
    uint32_t number = 0;
    const auto parsed = std::from_chars(port.data(), port.data() + port.size(), number);
    if (port.empty() || parsed.ec != std::errc() || parsed.ptr != port.data() + port.size() || number > 65535) {
        throw std::invalid_argument("dsv41 front: `" + address +
                                    "` is not 127.0.0.1:PORT: every address of the front's is loopback");
    }
    sockaddr_in at{};
    at.sin_family = AF_INET;
    at.sin_port = htons(uint16_t(number));
    at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return at;
}

Dsv41FrontTable dsv41_front_table(std::string_view text) {
    Dsv41FrontTable table{};
    std::vector<bool> given(std::size(limit_names), false);
    bool fronted = false;
    std::istringstream in{std::string(text)};
    size_t line = 0;
    for (std::string written; std::getline(in, written);) {
        ++line;
        if (written.find_first_not_of(" \t\r") == std::string::npos || written[0] == '#') {
            continue;
        }
        Row row = row_of(written, line);
        if (row.kind == "limit") {
            limit_row(row, table, given);
            continue;
        }
        if (row.kind == "front" && fronted) {
            row.refuse("the front row is given twice");
        }
        if (row.kind == "front") {
            front_row(row, table);
            fronted = true;
        } else if (row.kind == "decode") {
            decode_row(row, table);
        } else if (row.kind == "maker") {
            maker_row(row, table);
        } else if (row.kind == "tower") {
            tower_row(row, table);
        } else if (row.kind == "turn") {
            turn_row(row, table);
        } else {
            row.refuse("the table has no row `" + row.kind + "`");
        }
        row.done();
    }
    for (const LimitUnset &unset : limits_unset) {
        const auto limit = std::find_if(std::begin(limit_names), std::end(limit_names), [&](const LimitName &each) {
            return std::string_view(unset.name) == each.name;
        });
        const size_t at = size_t(limit - std::begin(limit_names));
        if (!given[at]) {
            limit->set(table.limits, unset.value);
            given[at] = true;
        }
    }
    const auto missing = std::find(given.begin(), given.end(), false);
    if (missing != given.end()) {
        throw std::invalid_argument(std::string("dsv41 front: the table does not set the limit ") +
                                    limit_names[size_t(missing - given.begin())].name);
    }
    if (!fronted || table.decodes.empty() || table.makers.empty()) {
        throw std::invalid_argument("dsv41 front: the table has no front row, no decode row or no maker row");
    }
    const bool takes = std::any_of(table.makers.begin(), table.makers.end(),
                                   [](const Dsv41FrontMaker &maker) { return maker.images; });
    if (takes != !table.tower.at.empty()) {
        throw std::invalid_argument("dsv41 front: the table has a tower row and no maker that takes images, or such "
                                    "a maker and no tower row");
    }
    const bool homed = std::any_of(table.decodes.begin(), table.decodes.end(),
                                   [](const Dsv41FrontDecode &decode) { return !decode.turns.empty(); });
    if (homed != (table.turn.most != 0)) {
        throw std::invalid_argument("dsv41 front: the table has a turn row and no decode row with turns, or such a "
                                    "row and no turn row");
    }
    if (takes && (table.capability & dsv41_can_images) == 0) {
        throw std::invalid_argument("dsv41 front: the table has a tower row and a capability word of decode servers "
                                    "that take no prompt with images");
    }
    return table;
}

uint64_t dsv41_front_conversation(uint64_t tenant, const int32_t *ids, size_t count, int32_t turn) {
    uint64_t hash = mark_on(mark_on(mark_basis, int32_t(uint32_t(tenant))), int32_t(uint32_t(tenant >> 32)));
    for (size_t at = 0; at < count && ids[at] != turn; ++at) {
        hash = mark_on(hash, ids[at]);
    }
    return mixed(hash);
}

uint64_t dsv41_front_maker_weight(uint64_t conversation, std::string_view name) {
    return maker_weight(conversation, maker_word(name));
}

uint64_t dsv41_front_maker_load(uint64_t running_rows, uint64_t rows, uint64_t elapsed_ns, uint64_t half_ns) {
    return running_rows + uint64_t(double(rows) * std::exp2(-double(elapsed_ns) / double(half_ns)));
}

int32_t dsv41_front_maker_choice(const uint64_t *loads, const uint64_t *weights, const uint8_t *takes, size_t count,
                                 uint64_t equal) {
    uint64_t least = UINT64_MAX;
    for (size_t at = 0; at < count; ++at) {
        least = takes[at] != 0 ? std::min(least, loads[at]) : least;
    }
    int32_t choice = -1;
    for (size_t at = 0; at < count; ++at) {
        const bool among = takes[at] != 0 && loads[at] - least <= equal;
        if (among && (choice < 0 || weights[at] > weights[size_t(choice)])) {
            choice = int32_t(at);
        }
    }
    return choice;
}

// The loop.

namespace {

struct Connection {
    enum class State : uint8_t {
        free,
        head,
        body,
        held,   // Its request is in flight.
        reply,  // A response's bytes wait on the socket: the front's own from `head`, a relayed one from its request.
        linger, // A response that closes is out: the client's bytes are discarded.
    };
    State state = State::free;
    int fd = -1;
    uint64_t serial = 0;
    // A request's head, then a response of the front's own, or a kept-alive stream's bytes of the front's own while
    // its request is in flight.
    std::vector<char> head;
    size_t filled = 0, scanned = 0, sent = 0, unsent = 0;
    int32_t request = -1;
    bool close_after = false;
    uint64_t deadline = 0;
};

// The last line of a maker's output that is not empty, as far as the log may keep it.
struct Said {
    explicit Said(size_t room) : line(room) {}

    void take(const char *bytes, size_t count) {
        constexpr std::string_view named = "abcdefghijklmnopqrstuvwxyz0123456789_ .:-";
        for (size_t i = 0; i < count; ++i) {
            const char byte = bytes[i];
            if (byte == '\n' || byte == '\r') {
                ended = ended || size != 0;
                continue;
            }
            if (ended) {
                clear();
            }
            whole = whole && size < line.size() && named.find(byte) != std::string_view::npos;
            if (whole) {
                line[size] = byte;
            }
            ++size;
        }
    }
    void clear() {
        wipe(line.data(), line.size());
        size = 0;
        whole = true;
        ended = false;
    }
    // The number behind the word `name` in a kept line, as `NAME N`; false: no line is kept, or it has none.
    bool number_after(std::string_view name, uint64_t &number) const {
        std::string_view text = whole ? std::string_view(line.data(), size) : std::string_view();
        bool named = false;
        while (!text.empty()) {
            const std::string_view word = text.substr(0, text.find(' '));
            const auto parsed = std::from_chars(word.data(), word.data() + word.size(), number);
            if (named && !word.empty() && parsed.ec == std::errc() && parsed.ptr == word.data() + word.size()) {
                return true;
            }
            named = word == name;
            text.remove_prefix(std::min(word.size() + 1, text.size()));
        }
        return false;
    }
    // The line for the log: where there is none or it is not kept, upper case, which no kept line holds.
    std::string_view shown() const {
        return size == 0 ? "NONE" : whole ? std::string_view(line.data(), size) : "NOT KEPT";
    }

    std::vector<char> line;
    size_t size = 0;    // The line's bytes, kept or not.
    bool whole = true;  // Within the line's room and of the log's bytes alone.
    bool ended = false; // A line's end is behind it: the next byte begins another.
};

// The error code of a decode server's refusal as dsv41_http_error writes it, `"code": "NAME"`, read as the bytes
// pass.
struct Coded {
    void take(const char *bytes, size_t count) {
        constexpr std::string_view before = "\"code\": \"";
        for (size_t i = 0; i < count && !done; ++i) {
            const char byte = bytes[i];
            if (matched < before.size()) {
                matched = byte == before[matched] ? matched + 1 : size_t(byte == before[0]);
                continue;
            }
            const bool named = (byte >= 'a' && byte <= 'z') || (byte >= '0' && byte <= '9') || byte == '_';
            done = !named || size == sizeof(name);
            if (done && byte != '"') {
                size = 0;
            }
            if (!done) {
                name[size++] = byte;
            }
        }
    }
    void clear() {
        matched = size = 0;
        done = false;
    }
    std::string_view shown() const {
        return done && size != 0 ? std::string_view(name, size) : "NONE";
    }

    char name[32] = {};
    size_t matched = 0, size = 0;
    bool done = false; // The name's end, or a byte that is no name's or one past its room: nothing more is read.
};

// A decode server's response by its framing, read as the bytes pass: the head to its blank line, then a body of its
// Content-Length's bytes, or of chunks to the last one, as dsv41_http_response and dsv41_sse_done write them. A head
// that names neither frames nothing: its body runs to the connection's end.
struct Framed {
    void take(const char *bytes, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            if (at == At::head) {
                head(bytes[i]);
            } else if (at == At::counted || at == At::chunk) {
                const size_t passed = size_t(std::min<uint64_t>(left, count - i));
                left -= passed;
                i += passed - 1;
                at = left != 0 ? at : at == At::chunk ? At::chunk_end : At::whole;
            } else if (at == At::size || at == At::chunk_end || at == At::last_end) {
                chunked(bytes[i]);
            }
        }
    }
    void clear() {
        *this = {};
    }
    // Whether the response whose connection ended, by a failure or not, is whole.
    bool whole(bool failed) const {
        return at == At::whole || (at == At::to_end && !failed);
    }
    // Whether the framing's last byte has passed: the response is whole before its connection ends.
    bool ended() const {
        return at == At::whole;
    }
    // Whether its head said its body is chunked: a kept-alive stream's client's framing.
    bool chunks() const {
        return has_chunks;
    }

  private:
    enum class At : uint8_t {
        head,
        counted,   // A body of `left` bytes more.
        to_end,    // A body to the connection's end.
        size,      // A chunk's size, hex digits to its line's end.
        chunk,     // A chunk's `left` bytes more.
        chunk_end, // The line's end behind a chunk's bytes.
        last_end,  // The line's end behind the last chunk, of size 0: the body's.
        whole,
        broken, // No framing the front follows: never whole.
    };

    // A head's byte: a line is kept as far as the two names that frame a body reach.
    void head(char byte) {
        constexpr std::string_view length = "Content-Length: ", chunks = "Transfer-Encoding: chunked";
        if (byte != '\n') {
            if (byte != '\r' && line_size < sizeof(line)) {
                line[line_size] = byte;
            }
            line_size += byte != '\r';
            return;
        }
        const std::string_view text(line, std::min(line_size, sizeof(line)));
        if (text.substr(0, length.size()) == length) {
            const auto parsed = std::from_chars(text.data() + length.size(), text.data() + text.size(), left);
            has_length = parsed.ec == std::errc() && parsed.ptr == text.data() + text.size();
            at = has_length ? at : At::broken;
        }
        has_chunks = has_chunks || text == chunks;
        if (line_size == 0 && at == At::head) {
            left = has_chunks ? 0 : left;
            at = has_chunks ? At::size : !has_length ? At::to_end : left != 0 ? At::counted : At::whole;
        }
        line_size = 0;
    }
    // A chunked body's byte outside a chunk's own: "HEX\r\n" before each, "\r\n" behind each and behind the last.
    void chunked(char byte) {
        const bool ends = at == At::chunk_end || at == At::last_end;
        if (byte == '\r' && !returned && (ends || digits != 0)) {
            returned = true;
            return;
        }
        if (byte == '\n' && returned) {
            at = at == At::last_end ? At::whole : at == At::chunk_end ? At::size : left != 0 ? At::chunk : At::last_end;
            returned = false;
            digits = 0;
            return;
        }
        const int digit = byte >= '0' && byte <= '9'   ? byte - '0'
                          : byte >= 'a' && byte <= 'f' ? byte - 'a' + 10
                          : byte >= 'A' && byte <= 'F' ? byte - 'A' + 10
                                                       : -1;
        if (ends || returned || digit < 0 || digits == 15) {
            at = At::broken;
            return;
        }
        left = left << 4 | uint64_t(digit);
        ++digits;
    }

    At at = At::head;
    char line[40] = {};
    size_t line_size = 0; // The head's line so far, its bytes past the room counted and not kept.
    bool has_length = false, has_chunks = false, returned = false;
    unsigned digits = 0;
    uint64_t left = 0;
};

struct Request {
    enum class State : uint8_t {
        free,
        body,
        imaging,    // Its images are asked at the tower's server.
        waiting,    // In the line, for a maker and a room.
        making,     // Its maker's command runs.
        connecting, // To its room's decode server.
        sending,
        relaying,
        rendered, // Its ids' response, the front's own and whole in `out`, waits on its client.
        stopping, // Ended for its client: its maker's command, told to stop, holds its slot and its room.
    };
    explicit Request(const Dsv41FrontLimits &limits)
        : body(limits.http.body_bytes), arena(limits.chat.arena_bytes), prompt(limits.prompt_bytes),
          stops(dsv41_request_stops * limits.stop_bytes), ids(limits.prompt_tokens),
          prefix_hash(1 + kept_positions(limits.prompt_tokens) / dsv41_handoff_kept_align),
          forward(limits.http.head_bytes + 256), said(limits.maker_line_bytes), erred(limits.maker_line_bytes),
          out(limits.out_bytes), ask(sizeof(Dsv41TowerAsk) + limits.chat.images * sizeof(Dsv41TowerSource)),
          told(limits.chat.images), relay(limits.chat.images != 0 ? span_relay_bytes : 0) {}

    State state = State::free;
    int32_t connection = -1;
    Dsv41Route route = Dsv41Route::chat;
    bool expects_sse = false;
    Dsv41StreamWatch stream_watch;
    bool formed_reply = false;
    std::string_view priority_text;
    bool render = false; // Asks its prompt's ids, not a reply: nothing is made for it.
    uint64_t serial = 0;
    std::vector<char> body;
    size_t body_size = 0, body_length = 0;
    Dsv41Arena arena;
    std::vector<char> prompt, stops;
    std::vector<int32_t> ids;
    // Room hints only. The maker and receiver still validate the requested prefix.
    std::vector<uint64_t> prefix_hash;
    size_t id_count = 0;
    // Its bearer token's hash until its body is read, then its tenant's word, which its maker's command is given.
    Dsv41TokenHash token{};
    uint64_t tenant = 0;
    // Its conversation's word (dsv41_front_conversation); by maker, whether a command of that maker's ended held,
    // cold or failed for it, which passes it on to each other once (make_behind); and whether one ended held, and
    // one failed.
    uint64_t conversation = 0;
    std::vector<uint8_t> passed;
    // By maker, prefix tokens reported held on a cold (69) refusal during the bounded search; 0: none.
    std::vector<size_t> cold_held;
    bool met_held = false, met_failed = false;
    // The maker of the longest state the front marks that its prompt continues, and that state's positions; -1 and
    // 0: none. And the rows its command that runs counts for in its maker's line (maker_work).
    int32_t marked = -1;
    size_t marked_kept = 0;
    uint64_t work = 0;
    // A later turn's bound on its cold rows where the front marks no state of it (later_rows; 0: none), and
    // whether its command that runs was given it.
    size_t cold_bound = 0;
    bool bounded = false;
    // Its first maker's command's start (admit_ms counts from it), its first `npf_ask sent` (a stream's keep-alive
    // counts from it, handed), and whether a maker of taken=1 said `npf_ask taken` of it; 0 and false: not yet.
    uint64_t admit_from_ns = 0, sent_ns = 0;
    bool taken = false;
    uint64_t taken_ns = 0;
    // Its ask is a turn's whose response has not said whether its decode server seats it (first_told), and whether
    // a turn of it was passed on (pass_turn): it is asked as one once.
    bool turns = false, unturned = false;
    // A turn's block among its decode row's turns while it holds the rooms beside its home; -1: it holds none.
    int32_t turn_block = -1;
    // The request's head as the decode server is sent it, the client's bearer in it, its last lines its length with
    // its ids, its room's nonce, what its maker's cache held and its ids' count, laid once its maker has ended
    // (end_head); how much of the head, the body and the ids behind it the server has taken.
    std::vector<char> forward;
    size_t forward_size = 0, forwarded = 0;
    // Whether its reply's first token tells content from a tool's call (dsv41_chat_tells_content): `first` until its
    // first ask's response says which, `again` once it is asked again as content. And the forwarded head's bytes
    // before its last lines, which a second ask lays anew: a first ask keeps them until its response says.
    enum class Asks : uint8_t {
        once,
        first,
        again,
    };
    Asks asks = Asks::once;
    size_t head_size = 0;
    // The room its first ask left, of a request asked again; -1: none.
    int32_t left_decode = -1, left_room = -1;
    int32_t maker = -1, decode = -1, room = -1;
    pid_t pid = 0;
    int ids_fd = -1, told_fd = -1, erred_fd = -1, decode_fd = -1;
    size_t ids_sent = 0;
    bool sync_input = false;
    uint64_t sync_until = 0;
    // What its maker's command said last on its standard output and on its standard error.
    Said said, erred;
    // The decode server's bytes the client has not taken, whether its status line is in and labelled, whether it
    // closed, its status and, of a refusal, its error code.
    std::vector<char> out;
    size_t out_size = 0, out_sent = 0;
    bool labelled = false, ended = false;
    int status = 0;
    Coded refusal;
    // The response by its framing, and whether it ended before its end.
    Framed framed;
    bool cut = false;
    uint64_t arrived_ns = 0, made_ns = 0, make_began_ns = 0, deadline = 0;
    struct Wait {
        uint64_t joined = 0, last = 0, ns[5]{};
        size_t cause = 0;
        uint64_t wait_limit = 0, base_until = 0, base_since = 0, base_ns = 0;
    } wait;
    bool renewing = false;
    // When its response's first byte went to its client (its label laid, relay; a kept-alive stream's server's
    // body's first, unhead); 0: none yet.
    uint64_t first_ns = 0;
    // Whether it is a stream the front keeps alive; its next keep-alive while none of its response is out
    // (keep_alive; UINT64_MAX: none, or its first hand-off still to come, handed); and whether the front sent its
    // own head: its client's bytes of the front's own wait in its connection's buffer, before any of its decode
    // server's, and its end is told in its stream.
    bool streams = false;
    uint64_t alive_ns = UINT64_MAX;
    bool committed = false;
    // A request with images: the images as its messages listed them, on its arena; its ask's heads, an ask's and a
    // source's each (dsv41_image_wire.h); its connection to the tower's server; how far the ask is sent, a piece a
    // head or a source's text; the tolds' bytes read; and the spans' bytes its maker is still owed, with those of
    // them read and not yet written to it.
    const Dsv41Image *images = nullptr;
    size_t image_count = 0;
    std::vector<char> ask;
    std::vector<Dsv41TowerTold> told;
    int tower_fd = -1;
    bool tower_connecting = false;
    size_t ask_piece = 0, ask_sent = 0, told_got = 0;
    uint64_t spans_owed = 0;
    std::vector<char> relay;
    size_t relay_size = 0, relay_sent = 0;
};

// A room as the front books it. Its decode server's word alone makes it free (dsv41_front.h).
struct Room {
    enum class State : uint8_t {
        owed,    // The front has no use of it, or none any more: its decode server is to be asked.
        asked,   // Asked, on the word's connection.
        free,    // Its decode server said so, and no request took it since.
        taken,   // A request's.
        unknown, // Its decode server has no room under the nonce.
    };
    State state = State::owed;
    uint64_t nonce = 0;
    uint64_t released_ns = 0; // Last positive release acknowledgement.
    uint64_t owed_ns = 0; // Since when it is owed its word.
    uint64_t used_ns = 0; // When a request last took it.
    // The mark of the state its decode server keeps past its seat, its last request's, which a delta goes onto: the
    // positions that delta holds to (kept_positions) and the hash of their ids. 0 positions: none.
    size_t kept = 0;
    uint64_t kept_hash = 0, kept_tenant = 0;
    int32_t kept_maker = -1;
};

// The front's mark of a state a maker made: its tenant's word, the positions a delta onto it holds to and the hash
// of their ids (a room's mark's), and the maker. A prompt of that tenant's whose ids continue it is that maker's,
// whose server may hold the session.
struct MakerMark {
    uint64_t tenant = 0, hash = 0;
    size_t kept = 0;
    int32_t maker = -1;
};
// The marks the front holds, a power of two: a mark takes its hash's place, over the one there.
constexpr size_t maker_marks = size_t(1) << 16;

// On the single text maker use four ways per bucket and remember the
// preceding block too. Appending can replace the template's final tokens.
// Mix tenant into the index so identical openings do not all compete
// for one bucket. Only the maker can decide whether to reuse a state.
static bool estimate_tail() {
    static const bool on = [] {
        const char *value = std::getenv("TT_LAB_FRONT_ESTIMATE_TAIL");
        return value && std::string_view(value) == "1";
    }();
    return on;
}
static constexpr size_t estimate_ways = 4;
static size_t estimate_bucket(uint64_t hash, uint64_t tenant) {
    return size_t(mixed(hash ^ tenant)) & (maker_marks - estimate_ways);
}
static void remember_estimate(std::vector<MakerMark> &marks, MakerMark mark) {
    MakerMark *const bucket = &marks[estimate_bucket(mark.hash, mark.tenant)];
    size_t i = 0;
    while (i + 1 < estimate_ways && bucket[i].kept &&
           (bucket[i].tenant != mark.tenant || bucket[i].hash != mark.hash || bucket[i].kept != mark.kept)) ++i;
    std::move_backward(bucket, bucket + i, bucket + i + 1);
    bucket[0] = mark;
}

// A decode server's word of its rooms: the front's end of a hand-off's connection to the server's receiver, open
// while a room is asked.
struct Word {
    std::unique_ptr<Dsv41HandoffSender> asker;
    sockaddr_in to{};
    int fd = -1;
    bool connecting = false;
    bool silent = false; // The last connection ended with a word owed, or was not made.
    size_t asked = 0;    // Rooms asked and not answered, `most` at once.
    size_t most = 0;     // The hand-off's limit of states in flight a connection.
    uint64_t due_ns = 0; // No connection: the next one's start. One being made: its deadline.
    uint32_t connect_ms = 0;
};

// The requests that wait, in their order.
struct Line {
    std::vector<int32_t> ring;
    size_t first = 0, count = 0;

    void push(int32_t record) {
        ring[(first + count++) % ring.size()] = record;
    }
    int32_t pop() {
        const int32_t record = ring[first];
        first = (first + 1) % ring.size();
        --count;
        return record;
    }
    // Takes `record` out, the others keeping their order.
    void remove(int32_t record) {
        for (size_t waiting = count; waiting != 0; --waiting) {
            const int32_t other = pop();
            if (other != record) {
                push(other);
            }
        }
    }
};

enum class Watched : uint8_t {
    wake,
    listener,
    connection,
    tower,  // A request's connection to the tower's server.
    input,  // A maker's standard input.
    output, // A maker's standard output.
    error,  // A maker's standard error.
    decode, // A request's connection to its decode server.
    probe,  // A decode server's health probe.
    word,   // A decode server's word of its rooms.
};

// A decode server's health as the front last saw it, and its probe.
struct Probe {
    bool quarantined = false;
    bool up = false;
    int fd = -1;        // The probe in flight.
    bool asked = false; // Its request is out.
    size_t got = 0;     // Its response's bytes kept, the status line's first.
    char head[probe_healthy.size()];
    uint64_t due_ns = 0;     // A probe in flight: its deadline. None: the next one's start.
    uint64_t changed_ns = 0; // When `up` last changed, the front's start at first.
};

struct Watch {
    Watched what;
    int32_t index;
};

// Seconds of the front's served requests for its /metrics, as Prometheus's histograms count them: each bucket the
// requests at or under its bound, the last every request.
struct Seconds {
    static constexpr double bounds[] = {0.25, 0.5, 1, 2, 5, 10, 30, 60};
    uint64_t at_most[std::size(bounds)] = {};
    uint64_t count = 0;
    double sum = 0;
    void add(double seconds) {
        ++count;
        sum += seconds;
        for (size_t b = 0; b < std::size(bounds); ++b) {
            at_most[b] += seconds <= bounds[b];
        }
    }
};

// `seconds` under `name` as Prometheus's text format has a histogram.
void put_seconds(Dsv41HttpWriter &body, std::string_view name, const Seconds &seconds) {
    char line[160];
    body.put("# TYPE ");
    body.put(name);
    body.put(" histogram\n");
    for (size_t b = 0; b < std::size(Seconds::bounds); ++b) {
        const int size = std::snprintf(line, sizeof(line), "%.*s_bucket{le=\"%g\"} %llu\n", int(name.size()),
                                       name.data(), Seconds::bounds[b], (unsigned long long)seconds.at_most[b]);
        body.put({line, size_t(size)});
    }
    const int size =
        std::snprintf(line, sizeof(line), "%.*s_bucket{le=\"+Inf\"} %llu\n%.*s_sum %.3f\n%.*s_count %llu\n",
                      int(name.size()), name.data(), (unsigned long long)seconds.count, int(name.size()), name.data(),
                      seconds.sum, int(name.size()), name.data(), (unsigned long long)seconds.count);
    body.put({line, size_t(size)});
}

} // namespace

static size_t front_pending_limit() {
    static const size_t pending_limit = []() -> size_t {
        const char *s = std::getenv("TT_LAB_FRONT_PENDING_MAKES");
        if (!s) return 0;
        const char *end = s + std::strlen(s);
        size_t n = 0;
        const auto parsed = std::from_chars(s, end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end || n == 0 || n > 4096)
            return 0;
        return n;
    }();
    return pending_limit;
}

static uint64_t front_row_limit() {
    static const uint64_t backlog = []() -> uint64_t {
        const char *value = std::getenv("TT_LAB_FRONT_MAKER_BACKLOG_ROWS");
        return value ? std::strtoull(value, nullptr, 10) : 0;
    }();
    return backlog;
}

struct Dsv41Front::Loop {
    explicit Loop(const Dsv41FrontRules &given);
    ~Loop();

    void say(const char *format, ...) const __attribute__((format(printf, 2, 3)));
    void note(Event event, const Connection *connection = nullptr, std::string_view more = {});

    void accept_all(uint64_t now);
    void close_connection(Connection &connection);
    void drop(Connection &connection, Event event);
    Dsv41HttpWriter small(Connection &connection);
    void send_small(Connection &connection, const Dsv41HttpWriter &written, bool close, uint64_t now);
    void answer(Connection &connection, Event event, std::string_view message, std::string_view param, bool close,
                uint64_t now, int status = 0, std::string_view code = {}, std::string_view why = {});
    void readable(Connection &connection, uint64_t now);
    void read_head(Connection &connection, uint64_t now);
    void read_body(Connection &connection, uint64_t now);
    void flush(Connection &connection, uint64_t now);
    void drained(Connection &connection, uint64_t now);
    void take_head(Connection &connection, const Dsv41HttpHead &head, uint64_t now);
    bool authorized(Connection &connection, const Dsv41HttpHead &head, bool closes, uint64_t now,
                    Dsv41TokenHash &token);
    void take_chat(Connection &connection, const Dsv41HttpHead &head, bool closes, uint64_t now, Dsv41Route route,
                   bool render);

    void admit(Request &request, uint64_t now);
    void seat(Request &request, uint64_t now);
    void join_line(Request &request, uint64_t now);
    void image_begin(Request &request, uint64_t now);
    void image_turn(Request &request, uint64_t now);
    bool image_ask(Request &request, uint64_t now);
    void image_told(Request &request, uint64_t now);
    bool lay_spans(Request &request, uint64_t now);
    void relay_spans(Request &request, uint64_t now);
    void lay_render(Request &request, uint64_t now);
    void end_render(Request &request, uint64_t now);
    bool chat_ids(Request &request, const Dsv41ChatFields &fields, uint64_t now);
    bool prompt_ids(Request &request, const Dsv41ChatFields &fields, uint64_t now);
    void refuse(Request &request, Event event, int status, std::string_view code, std::string_view message,
                std::string_view param, uint64_t now, std::string_view why = {});
    void refuse_messages(Request &request, Dsv41ChatError error, uint64_t now);
    void fail(Request &request, Event event, uint64_t now);
    Dsv41HttpWriter behind(Connection &connection);
    void handed(Request &request, uint64_t now);
    void heard(Request &request, uint64_t now);
    bool admits(const Request &request) const;
    void keep_alive(Request &request, uint64_t now);
    void end_in_stream(Request &request, Event event, int status, std::string_view code, std::string_view message,
                       std::string_view param, uint64_t now);
    void release(Request &request);
    void leave_room(Request &request);
    void vacate(Request &request);
    bool end_stopping(Request &request, bool kills);
    void mark_of(Request &request) const;
    size_t later_rows(const Request &request) const;
    template<class Asks> int32_t unmarked_maker(const Request &request, uint64_t now, Asks asks) const;
    bool maker_takes(const Request &request, size_t maker) const;
    uint32_t maker_rank(const Request &request, size_t maker) const;
    template<class Asks> uint32_t first_rank(const Request &request, Asks asks) const;
    bool turn_takes(const Request &request) const;
    uint64_t maker_work(const Request &request, size_t maker) const;
    void maker_runs(Request &request);
    void maker_rests(Request &request);
    int32_t free_maker(const Request &request, uint64_t now) const;
    bool row_blocked() const {
        static const bool enabled = [] {
            const char *s = std::getenv("TT_LAB_FRONT_SHED_BACKLOG");
            return s && std::string_view(s) == "1";
        }();
        // With a single prefill route and no decoder turns the same
        // condition in free_maker already forbids any new dispatch.
        return enabled && table.makers.size() == 1 && !table.turn.most && front_row_limit() &&
               maker_lines[0].running_rows > front_row_limit();
    }
    int32_t maker_behind(const Request &request) const;
    bool make_behind(Request &request, uint64_t now);
    void maker_ended(size_t maker, const MakerEnd &end, int status, uint64_t now);
    bool free_room(const Request &request, int32_t maker, int32_t &decode, int32_t &room) const;
    bool free_turn_block(const Request &request, int32_t &decode, int32_t &block) const;
    int32_t take_turn_rooms(Request &request, int32_t decode, int32_t block, uint64_t now);
    void leave_turn_rooms(Request &request);
    void place_waiting(uint64_t now);
    bool make(Request &request, uint64_t now);
    void feed(Request &request, uint64_t now);
    size_t hear(int &fd, Said &said);
    void reap(Request &request, uint64_t now);
    void probe_begin(size_t decode, uint64_t now);
    void probe_step(size_t decode, uint64_t now);
    void probe_end(size_t decode, bool healthy, uint64_t now);
    void probe_soon(size_t decode, uint64_t now);
    void decode_seen(size_t decode, bool up, const char *by, uint64_t now);
    void room_set(Room &room, Room::State state);
    bool word_wanted(size_t decode) const;
    void word_begin(size_t decode, uint64_t now);
    void word_turn(size_t decode, bool ready, uint64_t now);
    void word_taken(size_t decode, const Dsv41HandoffOutcome &outcome, uint64_t now);
    void word_end(size_t decode, const char *by, uint64_t now);
    void word_seen(size_t decode, bool silent, const char *by);
    void end_head(Request &request);
    void connect_decode(Request &request, uint64_t now);
    void connected(Request &request, uint64_t now);
    void forward(Request &request, uint64_t now);
    void relay(Request &request, uint64_t now);
    bool first_told(Request &request, bool ended, bool &again, bool &unseated);
    void unsend(Request &request);
    void pass_turn(Request &request, uint64_t now);
    bool left_owed(const Request &request) const;
    void ask_again(Request &request, uint64_t now);
    std::string_view made_kind(const Request &request) const;
    void label(Request &request);
    bool unhead(Request &request, bool ended, uint64_t now);
    void finish(Request &request, uint64_t now);
    void deadlines(uint64_t now);
    void turn(int wait_ms);
    void stop_all();

    const Dsv41FrontRules rules;
    const Dsv41FrontTable &table;
    const Dsv41FrontLimits limits;
    std::string end_text;
    Dsv41FieldRules field_rules{};
    Dsv41TokenizerScratch scratch;
    std::unique_ptr<Dsv41SpanMemo> span_memo;
    std::vector<Dsv41TokenHash> accepted;
    std::vector<sockaddr_in> decode_http;
    sockaddr_in tower_at{};
    std::vector<Connection> connections;
    uint64_t refill_arrivals[8]{};
    uint64_t refill_latest = 0;
    size_t refill_cursor = 0;
    std::vector<Request> requests;
    dsv41_admission::Gate admission;
    bool shed(Request &request, uint64_t now);
    std::vector<std::vector<Room>> rooms;
    // A decode row's turns: each block's rooms as they are in `rooms`, in the places' order.
    std::vector<std::vector<std::vector<int32_t>>> blocks;
    std::vector<Probe> probes;  // A decode server's.
    std::vector<Word> words;    // A decode server's.
    std::vector<size_t> making; // A maker's commands that run.
    // A maker's commands failed in a row, and the time it is held down to (maker_ended).
    struct MakerHealth {
        uint32_t fails = 0;
        uint64_t down_ns = 0;
    };
    std::vector<MakerHealth> maker_health;
    std::vector<uint8_t> maker_quarantined;
    // A maker's work as this front counts it (dsv41_front_maker_load): the rows of its commands that run, and those
    // of its commands that ended with a state made as they counted at `since_ns`.
    struct MakerLine {
        uint64_t running_rows = 0, recent_rows = 0, since_ns = 0;
    };
    std::vector<MakerLine> maker_lines;
    // free_maker's rooms, a maker each: its load, its weight for the request and whether it may take it.
    mutable std::vector<uint64_t> choice_loads, choice_weights;
    mutable std::vector<uint8_t> choice_takes;
    std::vector<MakerMark> marks;
    // The makers' names' words (maker_word), and the id of dsv41_front_turn_text.
    std::vector<uint64_t> maker_words;
    int32_t turn_id = 0;
    // A maker's command's environment: the front's own, then the tenant's word of the request it is run for and,
    // for a request with images, their count.
    std::vector<char *> maker_environ;
    char maker_tenant[dsv41_front_tenant.size() + 18] = {};
    char maker_images[dsv41_front_images.size() + 24] = {};
    char maker_cold[dsv41_front_cold_rows.size() + 24] = {};
    char maker_taken[dsv41_front_taken.size() + 3] = {};
    Line line;
    std::vector<pollfd> polled;
    std::vector<Watch> watched;
    uint64_t feed_deadline = 0;
    int listener = -1, wake[2] = {-1, -1};
    uint64_t connection_serial = 0, request_serial = 0, started = 0;
    std::atomic<bool> stopping{false};
    Dsv41FrontCounts counts{};
    // A served request's seconds (finish): from its arrival to its response's first byte to its client (of a
    // kept-alive stream, its decode server's body's first, not the front's head); its maker's command, which ends
    // with its state attached at its decode server (prefill, its queue and the hand-off); and from that end to the
    // first byte (the decode server's seat and first token).
    Seconds first_byte, prefill, decode_wait;
};

Dsv41Front::Loop::Loop(const Dsv41FrontRules &given)
    : rules(given), table(*given.table), limits(given.table->limits),
      scratch(given.table->limits.piece_bytes, dsv41_front_memo_pieces) {
    if (!rules.tokenizer || (rules.accepted_count != 0 && !rules.accepted) || rules.accepted_count == 0) {
        throw std::invalid_argument("dsv41 front: no tokenizer, or no accepted token: nobody could be served");
    }
    const char *memo = std::getenv("TT_LAB_FRONT_SPAN_MEMO");
    if (memo && std::string_view(memo) == "1") {
        span_memo = std::make_unique<Dsv41SpanMemo>(*rules.tokenizer, scratch);
    }
    // An event whose status the HTTP writer has no line for would be answered with nothing.
    for (const Told &tells : told) {
        char head[message_bytes];
        Dsv41HttpWriter out(head, sizeof(head));
        Dsv41HttpResponse response{};
        response.status = tells.status;
        if (tells.status != 0 && !dsv41_http_response(out, response)) {
            throw std::logic_error(std::string("dsv41 front: no response is written for ") + tells.name);
        }
    }
    char text[end_text_bytes];
    const Dsv41Decoded end = rules.tokenizer->decode_to(table.end_token, text, sizeof(text));
    if (end.error != Dsv41DecodeError::none || end.size == 0) {
        throw std::invalid_argument("dsv41 front: the table's end_token is no token of the tokenizer's of 1 to 64 "
                                    "bytes");
    }
    end_text.assign(text, end.size);
    field_rules = {table.model, end_text, table.capability, limits.chat.json_depth + 1, limits.stop_bytes};
    accepted.assign(rules.accepted, rules.accepted + rules.accepted_count);
    if (!rules.handoff) {
        throw std::invalid_argument("dsv41 front: no hand-off's rules to ask a decode server's rooms by");
    }
    words.resize(table.decodes.size());
    for (const Dsv41FrontDecode &decode : table.decodes) {
        decode_http.push_back(dsv41_front_loopback(decode.http));
        rooms.emplace_back(decode.rooms.size());
        blocks.emplace_back();
        for (const std::vector<std::string> &block : decode.turns) {
            blocks.back().emplace_back();
            for (const std::string &room : block) {
                const auto named = std::find(decode.rooms.begin(), decode.rooms.end(), room);
                blocks.back().back().push_back(int32_t(named - decode.rooms.begin()));
            }
        }
        for (size_t room = 0; room < decode.rooms.size(); ++room) {
            (void)std::from_chars(decode.rooms[room].data(), decode.rooms[room].data() + decode.rooms[room].size(),
                                  rooms.back()[room].nonce);
            rooms.back()[room].owed_ns = now_ns();
        }
        std::vector<unsigned char> secret;
        Dsv41HandoffRules asking = rules.handoff(decode.handoff_limits, decode.secret, secret);
        asking.log_fd = -1;
        Word &word = words[rooms.size() - 1];
        word.asker = std::make_unique<Dsv41HandoffSender>(asking);
        wipe(secret.data(), secret.size());
        word.to = dsv41_front_loopback(decode.arrive);
        word.most = asking.limits.states;
        word.connect_ms = asking.limits.connect_ms;
    }
    probes.resize(table.decodes.size());
    for (Probe &probe : probes) {
        probe.changed_ns = now_ns();
    }
    making.assign(table.makers.size(), 0);
    maker_health.assign(table.makers.size(), {});
    maker_quarantined.assign(table.makers.size(), 0);
    maker_lines.assign(table.makers.size(), {});
    choice_loads.assign(table.makers.size(), 0);
    choice_weights.assign(table.makers.size(), 0);
    choice_takes.assign(table.makers.size(), 0);
    marks.assign(maker_marks, {});
    int32_t turn[2];
    const Dsv41Encoded turned = rules.tokenizer->encode(dsv41_front_turn_text, turn, std::size(turn), scratch);
    if (turned.error != Dsv41EncodeError::none || turned.count != 1) {
        throw std::invalid_argument("dsv41 front: the tokenizer does not encode the assistant's marker as one id: "
                                    "no conversation's makers could be ordered");
    }
    turn_id = turn[0];
    for (const Dsv41FrontMaker &maker : table.makers) {
        maker_words.push_back(maker_word(maker.name));
        struct stat run{};
        if (stat(maker.run.c_str(), &run) != 0 || !S_ISREG(run.st_mode) || access(maker.run.c_str(), X_OK) != 0) {
            throw std::invalid_argument("dsv41 front: the maker " + maker.name + "'s command " + maker.run +
                                        " is no file this process may run");
        }
    }
    for (char **each = environ; *each != nullptr; ++each) {
        const std::string_view word(*each);
        if (word.rfind(std::string(dsv41_front_tenant) + "=", 0) != 0 &&
            word.rfind(std::string(dsv41_front_images) + "=", 0) != 0 &&
            word.rfind(std::string(dsv41_front_cold_rows) + "=", 0) != 0 &&
            word.rfind(std::string(dsv41_front_taken) + "=", 0) != 0) {
            maker_environ.push_back(*each);
        }
    }
    maker_environ.push_back(maker_tenant);
    maker_environ.push_back(nullptr);
    maker_environ.push_back(nullptr);
    maker_environ.push_back(nullptr);
    std::snprintf(maker_taken, sizeof(maker_taken), "%s=1", dsv41_front_taken.data());
    if (!table.tower.at.empty()) {
        tower_at = dsv41_front_loopback(table.tower.at);
        // The placeholder the chat load writes for an image is the one id the spans are laid by.
        int32_t placeholder[2];
        const Dsv41Encoded encoded =
            rules.tokenizer->encode(dsv41_chat_image_text, placeholder, std::size(placeholder), scratch);
        if (encoded.error != Dsv41EncodeError::none || encoded.count != 1 || placeholder[0] != dsv41_image_token) {
            throw std::invalid_argument("dsv41 front: the tokenizer does not encode the image placeholder as the "
                                        "image token's id alone");
        }
    }
    connections.resize(limits.connections);
    for (Connection &connection : connections) {
        connection.head.resize(limits.http.head_bytes);
    }
    requests.reserve(limits.queue);
    for (size_t i = 0; i < limits.queue; ++i) {
        requests.emplace_back(limits);
        requests.back().passed.assign(table.makers.size(), 0);
        requests.back().cold_held.assign(table.makers.size(), 0);
    }
    line.ring.assign(limits.queue, -1);
    polled.resize(2 + limits.connections + 4 * limits.queue + probes.size() + words.size());
    watched.resize(polled.size());
    if (pipe(wake) != 0 || !held(wake[0]) || !held(wake[1])) {
        throw std::invalid_argument("dsv41 front: no pipe to wake the loop by");
    }
    started = uint64_t(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}

Dsv41Front::Loop::~Loop() {
    stop_all();
    for (const Probe &probe : probes) {
        if (probe.fd >= 0) {
            close(probe.fd);
        }
    }
    for (const Word &word : words) {
        if (word.fd >= 0) {
            close(word.fd);
        }
    }
    close(wake[0]);
    close(wake[1]);
}

void Dsv41Front::Loop::say(const char *format, ...) const {
    if (rules.log_fd < 0) {
        return;
    }
    char text[message_bytes];
    va_list args;
    va_start(args, format);
    const int size = std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    const size_t bytes = std::min(size_t(std::max(size, 0)), sizeof(text) - 1);
    // A line cut at the room keeps its end: the next one begins a line of its own.
    if (size_t(std::max(size, 0)) > bytes) {
        text[bytes - 1] = '\n';
    }
    if (write(rules.log_fd, text, bytes) < 0) {
        return;
    }
}

void Dsv41Front::Loop::note(Event event, const Connection *connection, std::string_view more) {
    ++counts.events[size_t(event)];
    // An empty view may have no bytes to print from.
    const char *between = more.empty() ? "" : " ", *text = more.empty() ? "" : more.data();
    if (connection) {
        say("dsv41-front: connection %llu: %s%s%.*s\n", (unsigned long long)connection->serial, telling(event).name,
            between, int(more.size()), text);
        return;
    }
    say("dsv41-front: %s%s%.*s\n", telling(event).name, between, int(more.size()), text);
}

void Dsv41Front::Loop::accept_all(uint64_t now) {
    for (;;) {
        const int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) {
            return;
        }
        const auto free_one = std::find_if(connections.begin(), connections.end(), [](const Connection &each) {
            return each.state == Connection::State::free;
        });
        if (free_one == connections.end() || !held_socket(fd)) {
            note(Event::connection_limit);
            close(fd);
            continue;
        }
        Connection &connection = *free_one;
        connection.state = Connection::State::head;
        connection.fd = fd;
        connection.serial = ++connection_serial;
        connection.filled = connection.scanned = connection.sent = connection.unsent = 0;
        connection.request = -1;
        connection.close_after = false;
        connection.deadline = now + limits.idle_ms * ms_ns;
        ++counts.connections;
        note(Event::connection, &connection);
    }
}

void Dsv41Front::Loop::close_connection(Connection &connection) {
    wipe(connection.head.data(), connection.head.size());
    close(connection.fd);
    connection.fd = -1;
    connection.state = Connection::State::free;
    connection.request = -1;
    --counts.connections;
}

// A connection that ends with no response: its request in flight ends with it.
void Dsv41Front::Loop::drop(Connection &connection, Event event) {
    note(event, &connection);
    if (connection.request >= 0) {
        release(requests[size_t(connection.request)]);
    }
    close_connection(connection);
}

Dsv41HttpWriter Dsv41Front::Loop::small(Connection &connection) {
    return Dsv41HttpWriter(connection.head.data(), connection.head.size());
}

void Dsv41Front::Loop::send_small(Connection &connection, const Dsv41HttpWriter &written, bool close, uint64_t now) {
    connection.state = Connection::State::reply;
    connection.request = -1;
    connection.sent = 0;
    connection.unsent = written.size();
    connection.close_after = close;
    connection.deadline = now + limits.write_ms * ms_ns;
    flush(connection, now);
}

// A response of the front's own to `event`: its status and name, or the ones given.
void Dsv41Front::Loop::answer(Connection &connection, Event event, std::string_view message, std::string_view param,
                              bool close, uint64_t now, int status, std::string_view code, std::string_view why) {
    const Told &tells = telling(event);
    // The line names the code the client is told and, behind it, the server's own name for why (a chat error's, an
    // encoding error's): never the request's text.
    char noted[96];
    const int size = why.empty() || why == code ? 0
                     : code.empty()
                         ? std::snprintf(noted, sizeof(noted), "%.*s", int(why.size()), why.data())
                         : std::snprintf(noted, sizeof(noted), "%.*s %.*s", int(code.size()), code.data(),
                                         int(why.size()), why.data());
    note(event, &connection,
         size > 0 ? std::string_view(noted, std::min(size_t(size), sizeof(noted) - 1)) : code);
    Dsv41HttpResponse response{};
    response.status = status != 0 ? status : tells.status;
    response.close = close;
    response.retry_after = tells.retry ? limits.retry_after_s : 0;
    response.challenge = response.status == 401;
    // Every front of the model would answer an image request it cannot make the same: no router sends it to another.
    response.same_elsewhere = event == Event::images_over || event == Event::image_refused ||
                              event == Event::prompt_cold || event == Event::messages_over ||
                              event == Event::messages_refused || event == Event::route_not_found;
    Dsv41HttpWriter out = small(connection);
    (void)dsv41_http_error(out, response, message.empty() ? std::string_view(tells.message) : message,
                           error_type(response.status), param, code.empty() ? std::string_view(tells.name) : code);
    send_small(connection, out, close, now);
}

void Dsv41Front::Loop::readable(Connection &connection, uint64_t now) {
    if (connection.state == Connection::State::head) {
        read_head(connection, now);
        return;
    }
    if (connection.state == Connection::State::body) {
        read_body(connection, now);
        return;
    }
    char discarded[1024];
    const Moved got = read_some(connection.fd, discarded, sizeof(discarded));
    if (connection.state == Connection::State::linger) {
        if (got.ended) {
            close_connection(connection);
        }
        return;
    }
    if (got.ended || got.bytes != 0) {
        drop(connection, got.ended ? Event::client_gone : Event::bytes_past_body);
    }
}

void Dsv41Front::Loop::read_head(Connection &connection, uint64_t now) {
    const Moved got = read_some(connection.fd, connection.head.data() + connection.filled,
                                connection.head.size() - connection.filled);
    if (got.ended) {
        if (connection.filled != 0) {
            note(Event::client_gone, &connection);
        }
        close_connection(connection);
        return;
    }
    if (got.bytes == 0) {
        return;
    }
    if (connection.filled == 0) {
        connection.deadline = now + limits.head_ms * ms_ns;
    }
    connection.filled += got.bytes;
    const Dsv41HttpHead head =
        dsv41_http_head({connection.head.data(), connection.filled}, connection.scanned, limits.http);
    if (head.error != Dsv41HttpError::none) {
        note(Event::head_refused, &connection, dsv41_http_error_code(head.error));
        Dsv41HttpWriter out = small(connection);
        (void)dsv41_http_refusal(out, head.error);
        send_small(connection, out, true, now);
        return;
    }
    if (head.size != 0) {
        take_head(connection, head, now);
    }
}

void Dsv41Front::Loop::read_body(Connection &connection, uint64_t now) {
    Request &request = requests[size_t(connection.request)];
    const Moved got =
        read_some(connection.fd, request.body.data() + request.body_size, request.body_length - request.body_size);
    if (got.ended) {
        drop(connection, Event::client_gone);
        return;
    }
    request.body_size += got.bytes;
    if (request.body_size == request.body_length) {
        connection.state = Connection::State::held;
        admit(request, now);
    }
}

// Writes what a connection has unsent: the front's own response, or its request's relayed bytes behind those of
// the front's own a kept-alive stream has.
void Dsv41Front::Loop::flush(Connection &connection, uint64_t now) {
    if (connection.request >= 0 && connection.unsent != 0) {
        const Moved own = send_some(connection.fd, connection.head.data() + connection.sent, connection.unsent);
        if (own.ended) {
            drop(connection, Event::client_gone);
            return;
        }
        connection.sent += own.bytes;
        connection.unsent -= own.bytes;
        if (own.bytes != 0) {
            connection.deadline = now + limits.write_ms * ms_ns;
        }
        if (connection.unsent != 0) {
            return;
        }
    }
    if (connection.request >= 0) {
        Request &request = requests[size_t(connection.request)];
        const Moved put = send_some(connection.fd, request.out.data() + request.out_sent,
                                    request.labelled ? request.out_size - request.out_sent : 0);
        if (put.ended) {
            drop(connection, Event::client_gone);
            return;
        }
        request.out_sent += put.bytes;
        if (put.bytes != 0) {
            connection.deadline = now + limits.write_ms * ms_ns;
        }
        if (request.out_sent == request.out_size && request.labelled) {
            request.out_sent = request.out_size = 0;
        }
        if (request.ended && request.out_size == 0) {
            request.render ? end_render(request, now) : finish(request, now);
        }
        return;
    }
    const Moved put = send_some(connection.fd, connection.head.data() + connection.sent, connection.unsent);
    if (put.ended) {
        drop(connection, Event::client_gone);
        return;
    }
    connection.sent += put.bytes;
    connection.unsent -= put.bytes;
    if (connection.unsent == 0) {
        drained(connection, now);
    }
}

// A response of the front's own is out: the connection takes its next request, or ends.
void Dsv41Front::Loop::drained(Connection &connection, uint64_t now) {
    if (!connection.close_after) {
        connection.state = Connection::State::head;
        connection.filled = connection.scanned = 0;
        connection.deadline = now + limits.idle_ms * ms_ns;
        return;
    }
    if (limits.linger_ms == 0 || shutdown(connection.fd, SHUT_WR) != 0) {
        close_connection(connection);
        return;
    }
    connection.state = Connection::State::linger;
    connection.deadline = now + limits.linger_ms * ms_ns;
}

namespace {

// A route the front does not serve, for its line: the method and the path, its query left out, of the log's bytes
// alone (any other a `_`), into `word` (64 bytes; the path cut at 48): no client's query or body is said, and nothing
// is allocated on the loop's thread.
std::string_view route_word(const Dsv41HttpHead &head, char (&word)[64]) {
    const std::string_view method = head.method == Dsv41HttpMethod::post ? "post " : "get ";
    size_t size = method.copy(word, method.size());
    const std::string_view target = head.target.substr(0, head.target.find('?'));
    constexpr std::string_view kept = "abcdefghijklmnopqrstuvwxyz0123456789_.-/";
    for (size_t at = 0; at < target.size() && at < 48u; ++at) {
        const char lower = char(std::tolower((unsigned char)target[at]));
        word[size++] = kept.find(lower) != std::string_view::npos ? lower : '_';
    }
    return {word, size};
}

} // namespace

void Dsv41Front::Loop::take_head(Connection &connection, const Dsv41HttpHead &head, uint64_t now) {
    // A refusal leaves a body that is not all here unread: the connection ends with it.
    const bool closes = head.close || head.body_here < head.length;
    const std::string_view *const path = std::find(std::begin(request_paths), std::end(request_paths), head.target);
    const std::string_view *const render = std::find(std::begin(render_paths), std::end(render_paths), head.target);
    const bool renders = render != std::end(render_paths);
    const bool asks = renders || path != std::end(request_paths), models = head.target == "/v1/models",
               // GET /tt-liveness is GET /health by another name, what a liveness probe before the router asks.
               health = head.target == "/health" || head.target == "/tt-liveness", metrics = head.target == "/metrics";
    if (!asks && !models && !health && !metrics) {
        wipe((void *)head.authorization.data(), head.authorization.size());
        char word[64];
        answer(connection, Event::route_not_found, {}, {}, closes, now, 0, {}, route_word(head, word));
        return;
    }
    if ((head.method == Dsv41HttpMethod::post) != asks) {
        wipe((void *)head.authorization.data(), head.authorization.size());
        note(Event::method_not_allowed, &connection);
        Dsv41HttpResponse response{};
        response.status = 405;
        response.close = closes;
        response.allow = asks ? "POST" : "GET";
        Dsv41HttpWriter out = small(connection);
        const Told &tells = telling(Event::method_not_allowed);
        (void)dsv41_http_error(out, response, tells.message, error_type(405), {}, tells.name);
        send_small(connection, out, closes, now);
        return;
    }
    if (asks) {
        take_chat(connection, head, closes, now,
                  Dsv41Route(renders ? render - std::begin(render_paths) : path - std::begin(request_paths)), renders);
        return;
    }
    Dsv41TokenHash token;
    if (models && !authorized(connection, head, closes, now, token)) {
        return;
    }
    wipe((void *)head.authorization.data(), head.authorization.size());
    if (health && counts.decodes_up == 0) {
        answer(connection, Event::no_decode, {}, {}, closes, now);
        return;
    }
    if (health && std::all_of(maker_quarantined.begin(), maker_quarantined.end(), [](uint8_t q) { return q; })) {
        answer(connection, Event::no_maker, {}, {}, closes, now);
        return;
    }
    // Only a local supervisor uses /tt-liveness. Keep the router probe on /health.
    // The per-process marker is created after the direct known-answer request.
    if (health && head.target == "/health") {
        const char *marker = std::getenv("TT_LAB_FRONT_READY_FILE");
        if (marker && *marker && access(marker, F_OK) != 0) {
            answer(connection, Event::stopping, {}, {}, closes, now);
            return;
        }
    }
    char text[4096];
    Dsv41HttpWriter body(text, sizeof(text));
    // The metrics' gauges' end: their histograms behind it go where the response fits the connection's buffer.
    size_t gauges = 0;
    if (health) {
        body.put("{\"status\":\"ok\"}");
    } else if (metrics) {
        // Under vLLM's names, which a router's drain reads as every request taken and not answered: those with a
        // room, their state being made or their reply relayed, and those the front holds with none.
        body.put("# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running ");
        body.number(counts.rooms_taken);
        body.put("\n# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting ");
        body.number(counts.in_flight - counts.rooms_taken);
        body.put("\n");
        // A stream's keep-alive's counts, with it on: the streams it held open and those of them that ended in it.
        if (limits.keepalive_ms != 0) {
            body.put("# TYPE dsv41_front_kept_alive_total counter\ndsv41_front_kept_alive_total ");
            body.number(counts.events[size_t(Event::kept_alive)]);
            body.put("\n# TYPE dsv41_front_failed_in_stream_total counter\ndsv41_front_failed_in_stream_total ");
            body.number(counts.events[size_t(Event::failed_in_stream)]);
            body.put("\n");
        }
        gauges = body.size();
        put_seconds(body, "dsv41_front_first_byte_seconds", first_byte);
        put_seconds(body, "dsv41_front_prefill_seconds", prefill);
        put_seconds(body, "dsv41_front_decode_wait_seconds", decode_wait);
    } else {
        body.put("{\"object\":\"list\",\"data\":[{\"id\":");
        body.json_string(table.model);
        body.put(",\"object\":\"model\",\"created\":");
        body.number(started);
        // The longest prompt a maker of the table reaches, under vLLM's name and an API aggregator's: what a client's
        // tool sizes its requests by.
        const size_t reach =
            std::max_element(table.makers.begin(), table.makers.end(), [](const auto &a, const auto &b) {
                return a.most < b.most;
            })->most;
        body.put(",\"owned_by\":\"tt-lab\",\"max_model_len\":");
        body.number(reach);
        body.put(",\"context_length\":");
        body.number(reach);
        body.put("}]}");
    }
    Dsv41HttpResponse response{};
    response.status = 200;
    response.content_type = metrics ? "text/plain; version=0.0.4" : "application/json";
    response.content_length = body.size();
    response.close = closes;
    Dsv41HttpWriter out = small(connection);
    (void)dsv41_http_response(out, response);
    out.put({text, body.size()});
    // Metrics whose histograms pass the buffer (a small head_bytes) are the gauges alone.
    if (metrics && (out.full() || body.full())) {
        body.rewind(gauges);
        response.content_length = body.size();
        out = small(connection);
        (void)dsv41_http_response(out, response);
        out.put({text, body.size()});
    }
    note(Event::served, &connection);
    send_small(connection, out, closes, now);
}

// Whether the head's bearer token is one the front accepts, compared as its SHA-256 with every accepted one, which
// `hash` takes. A refusal overwrites the token's bytes in the head.
bool Dsv41Front::Loop::authorized(Connection &connection, const Dsv41HttpHead &head, bool closes, uint64_t now,
                                  Dsv41TokenHash &hash) {
    const std::string_view token = dsv41_http_bearer(head.authorization);
    Sha256 sha;
    sha.add(token.data(), token.size());
    const Sha256::Digest digest = sha.finish();
    sha.wipe();
    std::copy(digest.begin(), digest.end(), hash.bytes);
    unsigned accepts = 0;
    for (const Dsv41TokenHash &one : accepted) {
        unsigned differs = 0;
        for (size_t i = 0; i < sizeof(one.bytes); ++i) {
            differs |= unsigned(one.bytes[i] ^ digest[i]);
        }
        accepts |= unsigned(differs == 0);
    }
    if (!token.empty() && accepts != 0) {
        return true;
    }
    wipe((void *)head.authorization.data(), head.authorization.size());
    answer(connection, token.empty() ? Event::no_bearer : Event::bearer_not_accepted, {}, {}, closes, now);
    return false;
}

// A request of either route: a record, its head as its decode server is sent it, and its body read into the record.
void Dsv41Front::Loop::take_chat(Connection &connection, const Dsv41HttpHead &head, bool closes, uint64_t now,
                                 Dsv41Route route, bool render) {
    Dsv41TokenHash token;
    if (!authorized(connection, head, closes, now, token)) {
        return;
    }
    const auto free_one = std::find_if(requests.begin(), requests.end(),
                                       [](const Request &each) { return each.state == Request::State::free; });
    const bool json = dsv41_http_is_json(head.content_type);
    // Bound work waiting for the single maker before parsing another body.
    // Streaming responses keep their front records but no longer need prefill.
    const size_t pending_limit = front_pending_limit();
    bool full = free_one == requests.end() || (!render && row_blocked());
    if (json && pending_limit && !render && table.makers.size() == 1) {
        const auto pending = std::count_if(requests.begin(), requests.end(), [](const Request &r) {
            using S = Request::State;
            return !r.render && (r.state == S::body || r.state == S::imaging || r.state == S::waiting ||
                                 r.state == S::making || r.state == S::stopping);
        });
        full = full || size_t(pending) >= pending_limit;
        // Optional single-maker pressure control. When decode already
        // has enough work, decline the start of the previous pack's service
        // interval. Never delay a request or reserve an empty decoder seat.
        static const auto setting = [](const char *name, size_t maximum) -> size_t {
            const char *s = std::getenv(name);
            if (!s) return 0;
            const char *end = s + std::strlen(s);
            size_t n = 0;
            const auto parsed = std::from_chars(s, end, n);
            return parsed.ec == std::errc{} && parsed.ptr == end && n <= maximum ? n : 0;
        };
        static const size_t floor = setting("TT_LAB_FRONT_REFILL_USERS", 4096);
        static const size_t interval = setting("TT_LAB_FRONT_REFILL_MS", 250);
        static const size_t service = setting("TT_LAB_FRONT_SERVICE_MS", 1000);
        static const size_t reserve = setting("TT_LAB_FRONT_RESERVE_OFFERS", 128);
        if (floor && interval && service && reserve && table.makers[0].taken) {
            // Count authenticated offers including refusals. Leave enough of
            // the service interval open for another pack at the observed rate.
            // A gap after a burst immediately shortens the refusal window.
            const uint64_t old = refill_arrivals[refill_cursor];
            const uint64_t previous = refill_latest;
            refill_arrivals[refill_cursor] = now;
            refill_cursor = (refill_cursor + 1) % 8;
            refill_latest = now;
            uint64_t closed = 0;
            if (old && old <= previous && previous <= now && now - old <= 8000 * ms_ns) {
                const uint64_t gap = std::max((now - old) / 8, now - previous);
                const uint64_t fill = gap * reserve;
                if (fill < service * ms_ns)
                    closed = std::min<uint64_t>(interval * ms_ns, service * ms_ns - fill);
            }
            size_t users = 0;
            uint64_t last = 0;
            for (const auto &r : requests) {
                using S = Request::State;
                if (r.state == S::making && r.taken) last = std::max(last, r.taken_ns);
                if (r.state == S::connecting || r.state == S::sending || r.state == S::relaying) ++users;
            }
            full = full || (users >= floor && last && now >= last && now - last < closed);
        }
    }
    if (!json || full) {
        wipe((void *)head.authorization.data(), head.authorization.size());
        answer(connection, !json ? Event::not_json_type : Event::front_queue_full, {}, {}, closes, now);
        return;
    }
    Request &request = *free_one;
    request.state = Request::State::body;
    request.connection = int32_t(&connection - connections.data());
    request.route = route;
    request.render = render;
    request.priority_text = {};
    request.formed_reply = false;
    request.expects_sse = false;
    request.stream_watch = {};
    request.serial = ++request_serial;
    request.token = token;
    request.arrived_ns = now;
    request.body_length = head.length;
    request.body_size = head.body_here;
    request.id_count = 0;
    request.maker = request.decode = request.room = -1;
    request.turns = request.unturned = false;
    request.turn_block = -1;
    request.out_size = request.out_sent = request.forwarded = request.ids_sent = 0;
    request.labelled = request.ended = request.cut = false;
    request.status = 0;
    request.refusal.clear();
    request.framed.clear();
    request.made_ns = request.make_began_ns = request.first_ns = 0;
    request.streams = request.committed = false;
    request.alive_ns = UINT64_MAX;
    request.images = nullptr;
    request.image_count = request.ask_piece = request.ask_sent = request.told_got = 0;
    request.relay_size = request.relay_sent = 0;
    request.spans_owed = 0;
    // The request as its decode server is sent it: the client's own bearer and no other header of the client's, one
    // request a connection. Its head's end, its length first, is laid at its maker's end (end_head).
    Dsv41HttpWriter forward(request.forward.data(), request.forward.size());
    forward.put("POST ");
    forward.put(request_paths[size_t(route)]);
    forward.put(" HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: ");
    forward.put(head.authorization);
    forward.put("\r\nContent-Type: application/json\r\n");
    request.forward_size = request.head_size = forward.size();
    request.asks = Request::Asks::once;
    request.left_decode = request.left_room = -1;
    const bool expects = head.expects_continue;
    std::copy_n(connection.head.data() + head.size, head.body_here, request.body.data());
    wipe(connection.head.data(), connection.filled);
    ++counts.in_flight;
    connection.request = int32_t(&request - requests.data());
    connection.close_after = head.close;
    connection.deadline = now + limits.body_ms * ms_ns;
    if (request.body_size == request.body_length) {
        connection.state = Connection::State::held;
        admit(request, now);
        return;
    }
    connection.state = Connection::State::body;
    if (expects) {
        (void)send_some(connection.fd, dsv41_http_continue.data(), dsv41_http_continue.size());
    }
}

// A chat request's ids: its messages, held to its reply's form and with a response schema laid among them by the
// decode server's own rule (dsv41_chat_lay_form), rendered and encoded as that server does it. False: it is
// refused.
bool Dsv41Front::Loop::chat_ids(Request &request, const Dsv41ChatFields &fields, uint64_t now) {
    const uint64_t began = now_ns();
    request.arena.reset();
    Dsv41Request chat{};
    const Dsv41Loaded loaded = dsv41_chat_load(fields.messages, fields.tools, {}, limits.chat, request.arena, chat);
    if (loaded.error == Dsv41ChatError::too_many_images) {
        char text[96];
        const int size = std::snprintf(text, sizeof(text), "more image blocks than the %u this server takes",
                                       unsigned(limits.chat.images));
        refuse(request, Event::images_over, 0, "too_many_images", {text, size_t(size)}, "messages", now);
        return false;
    }
    if (loaded.error != Dsv41ChatError::none) {
        refuse_messages(request, loaded.error, now);
        return false;
    }
    const Dsv41FormRefusal refusal = dsv41_chat_lay_form(chat, dsv41_sampling_form_field(fields.sampling),
                                                         dsv41_sampling_schema(fields.sampling), request.arena);
    if (refusal.code) {
        // The messages' own refusal is their arena's: the front's bound, a 429.
        refuse(request, refusal.messages ? Event::messages_over : Event::form_refused, refusal.messages ? 0 : 400,
               refusal.code, refusal.message, refusal.param, now,
               refusal.messages ? chat_error_word(Dsv41ChatError::arena_full) : "");
        return false;
    }
    const uint64_t loaded_at = now_ns();
    const Dsv41Rendered rendered = dsv41_chat_render(chat, fields.variables, limits.chat, request.arena,
                                                     request.prompt.data(), request.prompt.size());
    if (rendered.error != Dsv41ChatError::none) {
        refuse_messages(request, rendered.error, now);
        return false;
    }
    const uint64_t rendered_at = now_ns();
    const std::string_view prompt(request.prompt.data(), rendered.size);
    const Dsv41Encoded encoded =
        span_memo ? span_memo->encode(request.tenant, prompt, request.ids.data(), request.ids.size())
                  : rules.tokenizer->encode(prompt, request.ids.data(), request.ids.size(), scratch);
    if (encoded.error != Dsv41EncodeError::none) {
        refuse(request, Event::prompt_refused, 400, "invalid_prompt", dsv41_encode_error_name(encoded.error),
               "messages", now, dsv41_encode_error_name(encoded.error));
        return false;
    }
    const uint64_t encoded_at = now_ns();
    if (std::getenv("TT_LAB_FRONT_TRACE")) {
        if (span_memo) {
            say("dsv41-front: front_memo serial=%llu hits=%zu reused=%zu\n",
                (unsigned long long)request.serial, span_memo->hits, span_memo->reused);
        }
        say("dsv41-front: front_cpu serial=%llu ids=%zu load_us=%llu render_us=%llu encode_us=%llu\n",
            (unsigned long long)request.serial, encoded.count, (unsigned long long)((loaded_at-began)/1000),
            (unsigned long long)((rendered_at-loaded_at)/1000), (unsigned long long)((encoded_at-rendered_at)/1000));
    }
    request.id_count = encoded.count;
    if (limits.chat.images == 0) {
        return true;
    }
    request.images = chat.images;
    request.image_count = chat.image_count;
    // The release's rule (prepare_vl_inputs): the prompt's ids hold a placeholder an image and no other.
    const auto placeholders =
        std::count(request.ids.begin(), request.ids.begin() + ptrdiff_t(encoded.count), dsv41_image_token);
    if (size_t(placeholders) != chat.image_count) {
        refuse_messages(request, Dsv41ChatError::image_token, now);
        return false;
    }
    return true;
}

// A completions request's ids, as its decode server lays them. False: it is refused.
bool Dsv41Front::Loop::prompt_ids(Request &request, const Dsv41ChatFields &fields, uint64_t now) {
    const Dsv41PromptIds laid = dsv41_prompt_ids(fields, *rules.tokenizer, request.prompt.data(), request.prompt.size(),
                                                 request.ids.data(), request.ids.size(), scratch);
    if (laid.refusal) {
        refuse(request, Event::prompt_refused, 400, "invalid_prompt", laid.refusal, "prompt", now);
        return false;
    }
    request.id_count = laid.count;
    return true;
}

// A request's body is here: it is held to the decode servers' field map and its ids are made as they make them.
// With images it is asked at the tower's server first (image_begin); else it is seated.
void Dsv41Front::Loop::admit(Request &request, uint64_t now) {
    Dsv41ChatFields fields{};
    const bool chat = request.route == Dsv41Route::chat;
    const std::string_view body(request.body.data(), request.body_size);
    const uint64_t mapping_at = now_ns();
    const Dsv41Mapped mapped = chat ? dsv41_chat_fields(body, field_rules, request.stops.data(), fields)
                                    : dsv41_completion_fields(body, field_rules, request.stops.data(), fields);
    if (std::getenv("TT_LAB_FRONT_TRACE")) {
        say("dsv41-front: front_map serial=%llu us=%llu\n", (unsigned long long)request.serial,
            (unsigned long long)((now_ns()-mapping_at)/1000));
    }
    if (mapped.error != Dsv41FieldError::none) {
        refuse(request, Event::field_refused, dsv41_field_error_status(mapped.error),
               dsv41_field_error_code(mapped.error), dsv41_field_error_name(mapped.error), mapped.field, now);
        return;
    }
    if (request.asks == Request::Asks::again) {
        dsv41_chat_as_content(fields);
    } else {
        // The tenant's word for a maker: the first 8 bytes of the key its decode server's prefix index goes by.
        const Dsv41PrefixKey key = dsv41_tenant_key(request.token, fields.user);
        std::memcpy(&request.tenant, key.bytes, sizeof(request.tenant));
        wipe(request.token.bytes, sizeof(request.token.bytes));
        const bool tells = chat && !request.render && dsv41_chat_tells_content(fields);
        request.asks = tells ? Request::Asks::first : Request::Asks::once;
        // A stream's keep-alive counts from its first hand-off (handed); a second ask's goes on as its first's.
        request.expects_sse = fields.stream && !request.render;
        request.streams = fields.stream && !request.render && limits.keepalive_ms != 0;
    }
    if (!(chat ? chat_ids(request, fields, now) : prompt_ids(request, fields, now))) {
        return;
    }
    if (dsv41_admission::enabled() && !request.render && request.asks != Request::Asks::again) {
        request.formed_reply = dsv41_sampling_formed(fields.sampling) || fields.tools_strict;
        request.priority_text = chat ? fields.messages : fields.prompt_ids ? std::string_view{} : fields.prompt;
        if (request.image_count && shed(request, now)) return;
    }
    if (request.image_count != 0) {
        // An image request's spans go to its first maker's command: it is asked once.
        request.asks = Request::Asks::once;
        image_begin(request, now);
        return;
    }
    seat(request, now);
}

// A request's ids are whole: it joins the line when a maker's range holds them.
// Called once per original offer after field validation. Refuse images
// before tower work and text before maker placement. Do not count unread
// bodies against the soft reserve: the hard guard already counts them.
bool Dsv41Front::Loop::shed(Request &request, uint64_t now) {
    using S = Request::State;
    size_t active = 1, pending = 1;
    for (const auto &other : requests) {
        if (&other == &request || other.state == S::free || other.state == S::body || other.render) continue;
        ++active;
        if (other.state == S::imaging || other.state == S::waiting || other.state == S::making ||
            other.state == S::stopping) ++pending;
    }
    size_t available = requests.size() - active;
    const size_t limit = table.makers.size() == 1 ? front_pending_limit() : 0;
    if (limit >= 8) available = std::min(available, limit - std::min(limit, pending));
    if (requests.size() < 8 || !admission.shed(available, request.id_count,
        request.image_count ? 0 : request.marked_kept, request.image_count != 0,
        request.formed_reply, request.priority_text)) return false;
    fail(request, Event::front_queue_full, now);
    return true;
}

void Dsv41Front::Loop::seat(Request &request, uint64_t now) {
    // A render ends at its ids: no maker's range bounds it, and it joins no line.
    if (request.render) {
        lay_render(request, now);
        return;
    }
    const size_t count = request.id_count;
    const bool reached = std::any_of(table.makers.begin(), table.makers.end(), [&](const Dsv41FrontMaker &maker) {
        return count >= maker.least && count <= maker.most && (request.image_count == 0 || maker.images);
    });
    if (!reached) {
        char text[message_bytes];
        Dsv41HttpWriter message(text, sizeof(text));
        message.put("the prompt is ");
        message.number(count);
        message.put(" ids and no maker's range holds it:");
        for (const Dsv41FrontMaker &maker : table.makers) {
            message.put(" ");
            message.number(maker.least);
            message.put(" to ");
            message.number(maker.most);
        }
        refuse(request, request.image_count != 0 ? Event::images_over : Event::prompt_bound, 0, {},
               {text, message.size()}, dsv41_prompt_field(request.route), now);
        return;
    }
    request.conversation = dsv41_front_conversation(request.tenant, request.ids.data(), count, turn_id);
    mark_of(request);
    if (dsv41_admission::enabled() && !request.image_count && request.asks != Request::Asks::again &&
        shed(request, now)) return;
    request.cold_bound = later_rows(request);
    std::fill(request.passed.begin(), request.passed.end(), uint8_t(0));
    std::fill(request.cold_held.begin(), request.cold_held.end(), size_t(0));
    request.met_held = false;
    request.met_failed = false;
    request.admit_from_ns = request.sent_ns = 0;
    request.taken = false;
    request.taken_ns = 0;
    join_line(request, now);
}

// A request with no room waits at the line's end for a maker and a room, seat_ms from here.
void Dsv41Front::Loop::join_line(Request &request, uint64_t now) {
    request.state = Request::State::waiting;
    request.wait = {};
    request.wait.joined = request.wait.last = now;
    request.deadline = now + limits.seat_ms * ms_ns;
    line.push(int32_t(&request - requests.data()));
}

// An image request's ask is laid, an ask's head and a source's an image, and its connection to the tower's server
// begun.
void Dsv41Front::Loop::image_begin(Request &request, uint64_t now) {
    const Dsv41TowerAsk ask{dsv41_tower_ask_magic, uint32_t(request.image_count), request.tenant};
    std::memcpy(request.ask.data(), &ask, sizeof(ask));
    size_t bytes = 0;
    for (size_t i = 0; i < request.image_count; ++i) {
        const Dsv41Image &image = request.images[i];
        const bool data = !image.data.empty();
        const Dsv41TowerSource source{uint32_t(data ? Dsv41TowerSourceKind::data : Dsv41TowerSourceKind::url),
                                      uint32_t(data ? image.data.size() : image.url.size())};
        std::memcpy(request.ask.data() + sizeof(ask) + i * sizeof(source), &source, sizeof(source));
        bytes += source.bytes;
    }
    if (bytes > table.tower.source_bytes) {
        refuse(request, Event::images_over, 0, dsv41_image_error_name(Dsv41ImageError::too_large),
               "the request's images are more bytes than the front takes", "messages", now);
        return;
    }
    request.tower_fd = socket(AF_INET, SOCK_STREAM, 0);
    const bool begun =
        request.tower_fd >= 0 && held_socket(request.tower_fd) &&
        (connect(request.tower_fd, (const sockaddr *)&tower_at, sizeof(tower_at)) == 0 || errno == EINPROGRESS);
    if (!begun) {
        fail(request, Event::tower_unreachable, now);
        return;
    }
    request.state = Request::State::imaging;
    request.tower_connecting = true;
    request.deadline = now + table.tower.wait_ms * ms_ns;
}

// An image request's connection to the tower's server can go on: its connect's end, its ask, its tolds.
void Dsv41Front::Loop::image_turn(Request &request, uint64_t now) {
    int error = 0;
    socklen_t size = sizeof(error);
    if (request.tower_connecting &&
        (getsockopt(request.tower_fd, SOL_SOCKET, SO_ERROR, &error, &size) != 0 || error != 0)) {
        fail(request, Event::tower_unreachable, now);
        return;
    }
    request.tower_connecting = false;
    if (image_ask(request, now)) {
        image_told(request, now);
    }
}

// The ask's pieces as far as the socket takes them: the ask's head with the first source's, that source's text,
// and each next source's head and text in turn. False: more is to send, or the request ended.
bool Dsv41Front::Loop::image_ask(Request &request, uint64_t now) {
    while (request.ask_piece < 2 * request.image_count) {
        const size_t at = request.ask_piece / 2;
        const Dsv41Image &image = request.images[at];
        const size_t head_at = at == 0 ? 0 : sizeof(Dsv41TowerAsk) + at * sizeof(Dsv41TowerSource);
        const size_t head_size = sizeof(Dsv41TowerSource) + (at == 0 ? sizeof(Dsv41TowerAsk) : 0);
        const std::string_view piece = request.ask_piece % 2 == 0
                                           ? std::string_view(request.ask.data() + head_at, head_size)
                                       : !image.data.empty() ? image.data
                                                             : image.url;
        const Moved put = send_some(request.tower_fd, piece.data() + request.ask_sent, piece.size() - request.ask_sent);
        if (put.ended) {
            fail(request, Event::tower_closed, now);
            return false;
        }
        request.ask_sent += put.bytes;
        if (request.ask_sent < piece.size()) {
            return false;
        }
        ++request.ask_piece;
        request.ask_sent = 0;
    }
    return true;
}

// The tolds as far as they are here. A refused image ends the request by its error's name. With every image told,
// the prompt's ids take the spans' words and the request is seated.
void Dsv41Front::Loop::image_told(Request &request, uint64_t now) {
    const size_t bytes = request.image_count * sizeof(Dsv41TowerTold);
    const Moved got =
        read_some(request.tower_fd, (char *)request.told.data() + request.told_got, bytes - request.told_got);
    const size_t before = request.told_got / sizeof(Dsv41TowerTold);
    request.told_got += got.bytes;
    for (size_t at = before; at < request.told_got / sizeof(Dsv41TowerTold); ++at) {
        const Dsv41TowerTold &told = request.told[at];
        const bool refused = told.error != uint32_t(Dsv41ImageError::none);
        if (told.magic != dsv41_tower_told_magic || told.error >= uint32_t(Dsv41ImageError::count) ||
            (!refused && !dsv41_image_span_held(told.span))) {
            fail(request, Event::tower_closed, now);
            return;
        }
        if (refused) {
            const Dsv41ImageError error = Dsv41ImageError(told.error);
            refuse(request, image_ours(error) ? Event::images_over : Event::image_refused, 0,
                   dsv41_image_error_name(error),
                   {told.what, strnlen(told.what, sizeof(told.what))}, "messages", now);
            return;
        }
    }
    if (request.told_got < bytes) {
        if (got.ended) {
            fail(request, Event::tower_closed, now);
        }
        return;
    }
    if (!lay_spans(request, now)) {
        return;
    }
    say("dsv41-front: request %llu: %zu images, %zu ids with their spans, %.3f s at the tower\n",
        (unsigned long long)request.serial, request.image_count, request.id_count,
        double(now - request.arrived_ns) / 1e9);
    seat(request, now);
}

// Each image's placeholder among the prompt's ids becomes its span's words, from the last id back so that none is
// written over before it is read, and the spans' bytes are owed to the request's maker. False: the ids are more
// than a prompt's, and the request is refused.
bool Dsv41Front::Loop::lay_spans(Request &request, uint64_t now) {
    size_t more = 0;
    request.spans_owed = 0;
    for (size_t at = 0; at < request.image_count; ++at) {
        const uint32_t rows = request.told[at].span.rows;
        more += rows - 1u;
        request.spans_owed += sizeof(Dsv41ImageSpan) + rows * dsv41_image_row_bytes;
    }
    if (more > request.ids.size() - request.id_count) {
        refuse(request, Event::prompt_refused, 400, "invalid_prompt",
               dsv41_encode_error_name(Dsv41EncodeError::ids_full), "messages", now);
        return false;
    }
    size_t to = request.id_count + more, image = request.image_count;
    for (size_t from = request.id_count; from-- != 0;) {
        if (request.ids[from] != dsv41_image_token) {
            request.ids[--to] = request.ids[from];
            continue;
        }
        const Dsv41ImageSpan &span = request.told[--image].span;
        for (uint32_t index = span.rows; index-- != 0;) {
            request.ids[--to] = dsv41_image_word(span, index);
        }
    }
    request.id_count += more;
    return true;
}

// A render's response, whole in the request's room for one: its ids as a decode server's render gives them. It is
// the front's own, so no label is waited for, and what bounds it is its client's taking it (write_ms).
void Dsv41Front::Loop::lay_render(Request &request, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    Dsv41HttpWriter out(request.out.data(), request.out.size());
    const uint64_t serial_at = now_ns();
    dsv41_render_response(out, table.model, request.ids.data(), request.id_count, connection.close_after);
    if (std::getenv("TT_LAB_FRONT_TRACE")) {
        say("dsv41-front: front_render_ids serial=%llu us=%llu\n",(unsigned long long)request.serial,
            (unsigned long long)((now_ns()-serial_at)/1000));
    }
    if (out.full()) {
        refuse(request, Event::prompt_refused, 400, "render_too_long",
               "the prompt's ids as a render's response are more than the front's out_bytes hold",
               dsv41_prompt_field(request.route), now);
        return;
    }
    request.out_size = out.size();
    request.labelled = request.ended = true;
    request.state = Request::State::rendered;
    request.deadline = UINT64_MAX;
    connection.state = Connection::State::reply;
    connection.deadline = now + limits.write_ms * ms_ns;
    flush(connection, now);
}

// A render's response is out: one more 200 of the front's own, its record free, its connection kept or ended as its
// client asked.
void Dsv41Front::Loop::end_render(Request &request, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    note(Event::served, &connection);
    release(request);
    drained(connection, now);
}

// A request that ends with a response of the front's own, before any byte of a decode server's; a kept-alive
// stream's, in its stream.
void Dsv41Front::Loop::refuse(Request &request, Event event, int status, std::string_view code,
                              std::string_view message, std::string_view param, uint64_t now, std::string_view why) {
    if (request.committed) {
        end_in_stream(request, event, status, code, message, param, now);
        return;
    }
    Connection &connection = connections[size_t(request.connection)];
    const bool close = connection.close_after;
    char kept[message_bytes], named[64];
    const size_t size = std::min(message.size(), sizeof(kept)), param_size = std::min(param.size(), sizeof(named));
    std::copy_n(message.data(), size, kept);
    std::copy_n(param.data(), param_size, named);
    // `why` is a name of the server's own (a chat error's, an encoding error's), never the request's text.
    say("dsv41-front: request %llu: %s%s%.*s\n", (unsigned long long)request.serial, telling(event).name,
        why.empty() ? "" : " ", int(why.size()), why.empty() ? "" : why.data());
    release(request);
    answer(connection, event, {kept, size}, {named, param_size}, close, now, status, code, why);
}

// A chat request refused for its messages, by its error's name: messages_over where the error is this server's own
// (chat_ours); else messages_refused. Both are 429s with Retry-After and the same-elsewhere word, so a client with
// other servers asks another: a request any server would refuse costs it one more server's answer.
// Both tell the error's sentence (dsv41_chat_error_name) as their message, as before; a messages_over's code is the
// error's word, a messages_refused's invalid_messages. The lines name the word.
void Dsv41Front::Loop::refuse_messages(Request &request, Dsv41ChatError error, uint64_t now) {
    const char *word = chat_error_word(error);
    if (chat_ours(error)) {
        refuse(request, Event::messages_over, 0, word, dsv41_chat_error_name(error), "messages", now, word);
        return;
    }
    refuse(request, Event::messages_refused, 0, "invalid_messages", dsv41_chat_error_name(error), "messages", now,
           word);
}

// A request that fails in flight: a response of the front's own while no byte of a decode server's is out, and the
// connection's end behind one.
void Dsv41Front::Loop::fail(Request &request, Event event, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    if (request.state == Request::State::relaying && request.labelled) {
        say("dsv41-front: request %llu: %s behind its response's first bytes\n", (unsigned long long)request.serial,
            telling(event).name);
        drop(connection, event);
        return;
    }
    refuse(request, event, 0, {}, {}, {}, now);
}

// A writer behind the bytes of the front's own that a connection's client has not taken, those moved to its
// buffer's start.
Dsv41HttpWriter Dsv41Front::Loop::behind(Connection &connection) {
    std::memmove(connection.head.data(), connection.head.data() + connection.sent, connection.unsent);
    connection.sent = 0;
    return Dsv41HttpWriter(connection.head.data() + connection.unsent, connection.head.size() - connection.unsent);
}

// A request handed to what makes its state: its request all with a maker's server (the maker's line `npf_ask sent`,
// heard), or a turn sent to its decode server. A stream's keep-alive counts from its first such hand-off: one
// still at the tower's server, in the line for its first seat, or with a maker whose server has not taken it (none
// listens, or one started that is not yet serving) is never kept alive, so what ends it there (tower_deadline,
// seat_deadline, images_over, make_deadline, maker_failed, ...) is the status it was, never one in its stream. A
// maker behind the first, a turn passed on and a second ask go on with the first's count.
void Dsv41Front::Loop::handed(Request &request, uint64_t now) {
    if (request.streams && request.alive_ns == UINT64_MAX && !request.committed) {
        // Taken behind its first `sent`: keepalive_ms from that, or now where that has passed.
        const uint64_t from = request.sent_ns != 0 ? request.sent_ns : now;
        request.alive_ns = std::max(from + limits.keepalive_ms * ms_ns, now);
    }
}

// Whether a request waits on admit_ms: making at a maker of taken=1 that has not said `npf_ask taken` of it, and no
// byte of its response out.
bool Dsv41Front::Loop::admits(const Request &request) const {
    return request.state == Request::State::making && !request.taken && limits.admit_ms != 0 &&
           request.admit_from_ns != 0 && table.makers[size_t(request.maker)].taken && !request.committed;
}

// A maker's output's line, heard: `npf_ask sent` (its first starts a stream's keep-alive's count, handed, where its
// maker does not say taken=1), and a taken=1 maker's `npf_ask taken` (handed from the first `sent`'s count, or at
// once where that has passed). A line that ends behind another in one read is the one shown: a `taken` stands for
// its `sent` too.
void Dsv41Front::Loop::heard(Request &request, uint64_t now) {
    if (!request.said.ended) {
        return;
    }
    const std::string_view shown = request.said.shown();
    const bool taken = shown == maker_taken_line, sent = shown == maker_sent_line || taken;
    request.sent_ns = sent && request.sent_ns == 0 ? now : request.sent_ns;
    if (!table.makers[size_t(request.maker)].taken) {
        if (sent) {
            handed(request, now);
        }
        return;
    }
    if (taken) {
        request.taken = true;
        request.taken_ns = now;
        if (std::getenv("TT_LAB_FRONT_TRACE"))
            say("front_taken serial=%llu at=%llu\n", (unsigned long long)request.serial, (unsigned long long)now);
        handed(request, now);
    }
}

// A stream with none of its response out at its keep-alive's time: the front's own head where it has not sent it,
// and a chunk of the comment `: keep-alive`, the next keepalive_every_ms on. One that does not fit behind what its
// client has not taken is not laid: that client is bounded by write_ms.
void Dsv41Front::Loop::keep_alive(Request &request, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    request.alive_ns = now + limits.keepalive_every_ms * ms_ns;
    const bool waited = connection.unsent != 0;
    Dsv41HttpWriter out = behind(connection);
    if (!request.committed) {
        // A decode server's stream's head as the front relays it, but for its label: one request a connection.
        Dsv41HttpResponse response{};
        response.status = 200;
        response.content_type = "text/event-stream";
        response.chunked = true;
        response.close = true;
        (void)dsv41_http_response(out, response);
    }
    const size_t chunk = out.begin_chunk();
    out.put(keep_alive_text);
    out.end_chunk(chunk);
    if (out.full()) {
        return;
    }
    if (!request.committed) {
        request.committed = true;
        ++counts.events[size_t(Event::kept_alive)];
        say("dsv41-front: request %llu: kept_alive: no byte of its response %.3f s in\n",
            (unsigned long long)request.serial, double(now - request.arrived_ns) / 1e9);
    }
    connection.unsent += out.size();
    if (!waited) {
        connection.deadline = now + limits.write_ms * ms_ns;
    }
    flush(connection, now);
}

// A kept-alive stream that ends before its decode server's body: an SSE event of the error object, as a decode
// server's stream ends by one, its code the end's name and its type its status's, and the body's last chunk, behind
// what its client has not taken; then its connection's end. `status` 0, an empty code or message: the event's own.
void Dsv41Front::Loop::end_in_stream(Request &request, Event event, int status, std::string_view code,
                                     std::string_view message, std::string_view param, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    const Told &tells = telling(event);
    const std::string_view named = code.empty() ? std::string_view(tells.name) : code;
    say("dsv41-front: request %llu: failed_in_stream: %s %.*s, %.3f s in\n", (unsigned long long)request.serial,
        tells.name, int(named.size()), named.data(), double(now - request.arrived_ns) / 1e9);
    ++counts.events[size_t(Event::failed_in_stream)];
    note(event, &connection, code);
    // The texts may be the record's: they are laid before it is given back.
    Dsv41HttpWriter out = behind(connection);
    const size_t chunk = dsv41_sse_begin(out);
    dsv41_http_error_object(out, message.empty() ? std::string_view(tells.message) : message,
                            error_type(status != 0 ? status : tells.status), param, named);
    dsv41_sse_end(out, chunk);
    out.put("0\r\n\r\n");
    release(request);
    if (out.full()) {
        close_connection(connection);
        return;
    }
    connection.unsent += out.size();
    connection.state = Connection::State::reply;
    connection.close_after = true;
    connection.deadline = now + limits.write_ms * ms_ns;
    flush(connection, now);
}

// Gives back all a request holds. A maker's command that still runs is told to stop by the close of its three
// pipes, its outputs' no later than its ids': the record stays, stopping, with the command's slot and its room, for
// make_ms more at most (end_stopping).
void Dsv41Front::Loop::release(Request &request) {
    shut({&request.told_fd, &request.erred_fd, &request.ids_fd, &request.decode_fd, &request.tower_fd});
    request.said.clear();
    request.erred.clear();
    if (request.state == Request::State::waiting) {
        line.remove(int32_t(&request - requests.data()));
    }
    wipe(request.forward.data(), request.forward_size);
    wipe(request.body.data(), request.body_size);
    // What was made of the body and what a decode server answered are a client's bytes too. The prompt, its ids and
    // the arena are wiped whole: none says how far it was written (a refused encode leaves ids and no count).
    size_t arena_bytes = 0;
    request.arena.reset();
    char *const arena = request.arena.rest(arena_bytes);
    wipe(arena, arena_bytes);
    wipe(request.prompt.data(), request.prompt.size());
    wipe(request.stops.data(), request.stops.size());
    wipe(request.ids.data(), request.ids.size() * sizeof(int32_t));
    wipe(request.prefix_hash.data(), request.prefix_hash.size() * sizeof(uint64_t));
    wipe(request.out.data(), request.out.size());
    // An image's hash and its rows are a client's too.
    if (request.image_count != 0) {
        wipe(request.told.data(), request.told.size() * sizeof(Dsv41TowerTold));
        wipe(request.relay.data(), request.relay.size());
    }
    if (request.connection >= 0) {
        connections[size_t(request.connection)].request = -1;
    }
    request.connection = -1;
    request.alive_ns = UINT64_MAX;
    request.streams = request.committed = false;
    if (request.pid > 0) {
        request.state = Request::State::stopping;
        request.deadline = now_ns() + limits.make_ms * ms_ns;
        return;
    }
    vacate(request);
}

// A request's use of its room ends: the room is owed its decode server's word, and the request has none.
void Dsv41Front::Loop::leave_room(Request &request) {
    leave_turn_rooms(request);
    if (request.room >= 0) {
        Room &room = rooms[size_t(request.decode)][size_t(request.room)];
        room.owed_ns = now_ns();
        room_set(room, Room::State::owed);
    }
    request.maker = request.decode = request.room = -1;
}

// A record with no command of a maker's left: its room and the record are free.
void Dsv41Front::Loop::vacate(Request &request) {
    leave_room(request);
    request.state = Request::State::free;
    --counts.in_flight;
}

// A stopping record's command: once it has ended, or with `kills` whether it has or not, what is left of its
// process group is killed and it is reaped, and its slot, its room and the record are free. Its pipes are closed,
// so its exit status is all the log's line has of its end: -1 where it did not exit by itself. Returns whether it
// killed a command that had not ended.
bool Dsv41Front::Loop::end_stopping(Request &request, bool kills) {
    siginfo_t ended{};
    const bool gone =
        waitid(P_PID, id_t(request.pid), &ended, WEXITED | WNOHANG | WNOWAIT) == 0 && ended.si_pid == request.pid;
    if (!gone && !kills) {
        return false;
    }
    const uint64_t told_ns = request.deadline - limits.make_ms * ms_ns;
    say("dsv41-front: request %llu: maker %s %s %.3f s behind its stop, its exit %d\n",
        (unsigned long long)request.serial, table.makers[size_t(request.maker)].name.c_str(), gone ? "ended" : "killed",
        double(now_ns() - told_ns) / 1e9, gone && ended.si_code == CLD_EXITED ? ended.si_status : -1);
    kill(-request.pid, SIGKILL);
    waitpid(request.pid, nullptr, 0);
    request.pid = 0;
    maker_rests(request);
    vacate(request);
    return !gone;
}

// Find the longest previously made prefix for this tenant and record its length.
// A single maker may use a text prefix as a work estimate. Leave the route unmarked:
// turn selection and retry handling use marked to choose a destination. The maker
// still validates every token and enforces its own backlog on the actual work.
void Dsv41Front::Loop::mark_of(Request &request) const {
    request.marked = -1;
    request.marked_kept = 0;
    uint64_t hash = mark_basis;
    static const bool estimate = [] {
        const char *s = std::getenv("TT_LAB_FRONT_ESTIMATE_PREFIX");
        return s && std::string_view(s) == "1";
    }();
    const bool single = table.makers.size() == 1;
    const bool lookup = !single || ((estimate || dsv41_admission::enabled()) && request.image_count == 0);
    // Hash each complete block once. place_waiting can revisit the same long
    // prompt on every poll while no decoder rooms are free.
    for (size_t held = 0; held < request.id_count;
         hash = mark_on(hash, request.ids[held]), ++held) {
        if (held % dsv41_handoff_kept_align != 0) {
            continue;
        }
        request.prefix_hash[held / dsv41_handoff_kept_align] = hash;
        if (!lookup) {
            continue;
        }
        const bool tail = single && estimate_tail();
        const size_t slot = tail ? estimate_bucket(hash, request.tenant) : hash & (maker_marks - 1);
        const size_t ways = tail ? estimate_ways : 1;
        for (size_t i = 0; i < ways; ++i) {
            const MakerMark &mark = marks[slot + i];
            if (!mark.kept) break;
            if (mark.kept == held && mark.hash == hash && mark.tenant == request.tenant) {
                if (!single) request.marked = mark.maker;
                request.marked_kept = held;
                break;
            }
        }
    }
}

// A later turn's bound on its cold rows (Dsv41FrontMaker): the prompt's rows past its last reply's marker but one,
// where the turn before's prompt ended, and dsv41_front_held_slack. 0: the prompt holds no reply before its last
// turn, or has images (its spans go to one command), or the front marks a state of it, or has one maker.
size_t Dsv41Front::Loop::later_rows(const Request &request) const {
    if (request.marked >= 0 || request.image_count != 0 || table.makers.size() == 1) {
        return 0;
    }
    size_t at = request.id_count, markers = 0;
    while (at != 0 && markers < 2) {
        markers += request.ids[--at] == turn_id;
    }
    return markers == 2 ? request.id_count - at + dsv41_front_held_slack : 0;
}

// Whether a maker's range holds a request's ids, and it takes images where the request has some.
bool Dsv41Front::Loop::maker_takes(const Request &request, size_t maker) const {
    const Dsv41FrontMaker &row = table.makers[maker];
    return !maker_quarantined[maker] && request.id_count >= row.least && request.id_count <= row.most && (request.image_count == 0 || row.images);
}

// A maker's rank for a request, the least asked first: a maker with a first bound (Dsv41FrontMaker) is before the
// others for a prompt of text within it and behind them for a longer one; any maker is among the others for a
// request with images.
constexpr uint32_t maker_rank_first = 0, maker_rank_other = 1, maker_rank_last = 2;
uint32_t Dsv41Front::Loop::maker_rank(const Request &request, size_t maker) const {
    const size_t first = table.makers[maker].first;
    if (first == 0 || request.image_count != 0) {
        return maker_rank_other;
    }
    return request.id_count <= first ? maker_rank_first : maker_rank_last;
}

// The least rank (maker_rank) among the makers `asks` holds for; maker_rank_last where it holds for none.
template<class Asks> uint32_t Dsv41Front::Loop::first_rank(const Request &request, Asks asks) const {
    uint32_t rank = maker_rank_last;
    for (size_t at = 0; at < table.makers.size(); ++at) {
        rank = asks(at) ? std::min(rank, maker_rank(request, at)) : rank;
    }
    return rank;
}

// Whether a request is asked as a turn (the table's turn row): text within the row's ids that continues no state
// the front marks and brings no bound, once.
bool Dsv41Front::Loop::turn_takes(const Request &request) const {
    const Dsv41FrontTurn &row = table.turn;
    const bool cold = request.marked < 0 && request.cold_bound == 0 && request.image_count == 0;
    return cold && !request.unturned && request.id_count >= row.least && request.id_count <= row.most;
}

// The rows a request's command counts for in a maker's line: a make's fixed time (maker_make_rows) and its prompt's
// rows past the state the front marks or the maker reported held there.
uint64_t Dsv41Front::Loop::maker_work(const Request &request, size_t maker) const {
    const bool use_mark = table.makers.size() == 1 || int32_t(maker) == request.marked;
    const size_t held = use_mark ? request.marked_kept : request.cold_held[maker];
    return limits.maker_make_rows + (request.bounded ? request.cold_bound : request.id_count - held);
}

// A request's command runs at its maker, and runs no more: the maker's commands at once and its line's rows.
void Dsv41Front::Loop::maker_runs(Request &request) {
    request.work = maker_work(request, size_t(request.maker));
    maker_lines[size_t(request.maker)].running_rows += request.work;
    ++making[size_t(request.maker)];
    ++counts.making;
}
void Dsv41Front::Loop::maker_rests(Request &request) {
    maker_lines[size_t(request.maker)].running_rows -= request.work;
    --making[size_t(request.maker)];
    --counts.making;
}

// The maker a request with no marked state asks next, of those `asks` holds for; -1: none. One that brings no
// bound: the one with the least work of this front's, of equals the first in its conversation's order
// (dsv41_front_maker_choice). One that brings a bound asks them all, to find who holds its conversation: the one
// with the least work last, of equals the conversation's last, and the others before it in the conversation's
// order. With its bound answered cold by every one (make_behind) it brings none.
template<class Asks> int32_t Dsv41Front::Loop::unmarked_maker(const Request &request, uint64_t now, Asks asks) const {
    const bool finds = request.cold_bound != 0;
    const uint64_t half_ns = limits.maker_recent_ms * ms_ns;
    for (size_t at = 0; at < table.makers.size(); ++at) {
        const MakerLine &counted = maker_lines[at];
        const uint64_t weight = maker_weight(request.conversation, maker_words[at]);
        choice_takes[at] = asks(at);
        choice_loads[at] =
            dsv41_front_maker_load(counted.running_rows, counted.recent_rows, now - counted.since_ns, half_ns);
        choice_weights[at] = finds ? ~weight : weight;
    }
    const int32_t least = dsv41_front_maker_choice(choice_loads.data(), choice_weights.data(), choice_takes.data(),
                                                   table.makers.size(), limits.maker_make_rows);
    if (!finds || least < 0) {
        return least;
    }
    // The weights are complemented: the conversation's first of the others is the lightest.
    int32_t first = least;
    for (size_t at = 0; at < table.makers.size(); ++at) {
        const bool other = choice_takes[at] != 0 && int32_t(at) != least;
        if (other && (first == least || choice_weights[at] < choice_weights[size_t(first)])) {
            first = int32_t(at);
        }
    }
    return first;
}

// A request's maker, of those whose range holds its ids, that take images where the request has some and that
// have a command to spare: the one that made the state its prompt continues (mark_of), which is where that state
// is, else the one unmarked_maker says, wherever the table lists it; -1: none now. A maker held down (maker_ended)
// is taken only where no other can take the request. A state marked at a maker that ranks last for the request
// (maker_rank: its prompt has outgrown that maker's first bound) is not gone on from, and of the makers that may
// take a request with no such state those of the least rank are asked.
int32_t Dsv41Front::Loop::free_maker(const Request &request, uint64_t now) const {
    const uint64_t backlog = front_row_limit();
    const auto spare = [&](size_t at) {
        return maker_takes(request, at) && making[at] < table.makers[at].at_once &&
               (!backlog || maker_lines[at].running_rows <= backlog);
    };
    const auto well = [&](size_t at) { return maker_health[at].down_ns <= now; };
    const int32_t marked = request.marked;
    const bool goes_on = marked >= 0 && maker_rank(request, size_t(marked)) != maker_rank_last;
    if (goes_on && spare(size_t(marked)) && well(size_t(marked))) {
        return marked;
    }
    bool any_well = false;
    for (size_t at = 0; at < table.makers.size(); ++at) {
        any_well = any_well || (spare(at) && well(at));
    }
    const auto free = [&](size_t at) { return spare(at) && well(at) == any_well; };
    const uint32_t rank = first_rank(request, free);
    return unmarked_maker(request, now, [&](size_t at) { return free(at) && maker_rank(request, at) == rank; });
}

// The maker a request goes to behind one whose command made nothing of it (held, 65, or cold, 69): among those
// that take it (maker_takes) and have not answered it so, of the least rank (maker_rank), the one that reported the
// most tokens held on a cold refusal, and of equals the first in its conversation's order
// (dsv41_front_maker_weight); -1: every one has.
int32_t Dsv41Front::Loop::maker_behind(const Request &request) const {
    const auto weight = [&](size_t at) { return maker_weight(request.conversation, maker_words[at]); };
    const auto unasked = [&](size_t at) { return maker_takes(request, at) && request.passed[at] == 0; };
    const uint32_t rank = first_rank(request, unasked);
    int32_t next = -1;
    for (size_t at = 0; at < table.makers.size(); ++at) {
        const bool asks = unasked(at) && maker_rank(request, at) == rank;
        if (!asks) {
            continue;
        }
        if (next < 0 || request.cold_held[at] > request.cold_held[size_t(next)] ||
            (request.cold_held[at] == request.cold_held[size_t(next)] && weight(at) > weight(size_t(next)))) {
            next = int32_t(at);
        }
    }
    return next;
}

// A request whose maker's command ended held or cold, nothing sent, is made by the next (maker_behind, or
// unmarked_maker for one that brings a bound) in the room it holds, its ids fed again: another pipeline may have
// room for it, or may hold its conversation where this front marks none. One whose bound every maker has answered
// without any ending held is held by none within its bound: it brings its bound no more and is asked again of the
// maker that reported the most tokens held on its cold refusal (tie-broken by least work then conversation order),
// or the one with the least work when none reported any held. Where any maker ended held, it may still hold the
// conversation, so the bound is kept and the request ends 429 maker_held instead of spilling cold. A maker with no
// command to spare is not waited for: the request is held, a 429.
// False: no maker is left, or the request has images, whose spans went to its first maker.
bool Dsv41Front::Loop::make_behind(Request &request, uint64_t now) {
    request.passed[size_t(request.maker)] = 1;
    const auto takes = [&](size_t at) { return maker_takes(request, at); };
    const auto unasked = [&](size_t at) { return takes(at) && request.passed[at] == 0; };
    const auto ranked = [&](const auto &asks) {
        const uint32_t rank = first_rank(request, asks);
        return unmarked_maker(request, now,
                              [&, rank](size_t at) { return asks(at) && maker_rank(request, at) == rank; });
    };
    int32_t next = request.image_count != 0 ? -1 : request.cold_bound != 0 ? ranked(unasked) : maker_behind(request);
    if (next < 0 && request.cold_bound != 0 && !request.met_held) {
        const uint32_t rank = first_rank(request, takes);
        size_t best_held = 0;
        for (size_t at = 0; at < table.makers.size(); ++at) {
            if (takes(at) && maker_rank(request, at) == rank && request.cold_held[at] > best_held) {
                best_held = request.cold_held[at];
            }
        }
        if (best_held != 0) {
            say("dsv41-front: request %llu: no maker holds its conversation within its bound of %zu rows; best held "
                "%zu\n",
                (unsigned long long)request.serial, request.cold_bound, best_held);
        } else {
            say("dsv41-front: request %llu: no maker holds its conversation within its bound of %zu rows\n",
                (unsigned long long)request.serial, request.cold_bound);
        }
        request.cold_bound = 0;
        std::fill(request.passed.begin(), request.passed.end(), uint8_t(0));
        next = unmarked_maker(request, now, [&](size_t at) {
            return takes(at) && maker_rank(request, at) == rank && request.cold_held[at] == best_held;
        });
    }
    if (next < 0) {
        return false;
    }
    say("dsv41-front: request %llu: behind maker %s its next maker is %s\n", (unsigned long long)request.serial,
        table.makers[size_t(request.maker)].name.c_str(), table.makers[size_t(next)].name.c_str());
    shut({&request.told_fd, &request.erred_fd, &request.ids_fd});
    request.said.clear();
    request.erred.clear();
    request.maker = next;
    if (making[size_t(next)] == table.makers[size_t(next)].at_once) {
        fail(request, Event::maker_held, now);
        return true;
    }
    if (!make(request, now)) {
        fail(request, Event::maker_failed, now);
    }
    return true;
}

// A maker's command's end told to its health: maker_fails commands failed in a row (maker_failed, but a request
// cut while its ids were fed, status 67) hold the maker down maker_down_ms; any other end is a maker that answers.
void Dsv41Front::Loop::maker_ended(size_t maker, const MakerEnd &end, int status, uint64_t now) {
    MakerHealth &health = maker_health[maker];
    if (end.event != Event::maker_failed) {
        health = {};
        return;
    }
    if (status == maker_ids_short || ++health.fails < limits.maker_fails) {
        return;
    }
    health = {0, now + limits.maker_down_ms * ms_ns};
    say("dsv41-front: maker %s is held down %u ms: %u of its commands failed in a row\n",
        table.makers[maker].name.c_str(), limits.maker_down_ms, limits.maker_fails);
}

// On a miss, protect costlier retained lists for a bounded interval per doubling.
// A zero bonus restores LRU. Never delay a request or change which rooms are free.
static uint64_t room_priority(const Room &room) {
    if (!room.kept) return 0;
    static const uint64_t bonus = []() -> uint64_t {
        const char *s = std::getenv("TT_LAB_FRONT_ROOM_BONUS_MS");
        if (!s) return 0;
        const auto end = s + std::strlen(s);
        uint64_t value = 0;
        const auto parsed = std::from_chars(s, end, value);
        return parsed.ec == std::errc{} && parsed.ptr == end && value <= 60000 ? value * ms_ns : 0;
    }();
    const auto credit = bonus * std::bit_width(room.kept / dsv41_handoff_kept_align);
    return std::min(room.used_ns, UINT64_MAX - 1 - credit) + credit;
}

// A request's room: of the decode servers that are up, a free room whose kept state the request's prompt continues
// (its ids begin with the room's mark's, the longest such), so that its maker's state may go as a delta onto it;
// else, of the first such server in the table's order with a free room, its first that keeps no state, and with
// none the lowest priority by recency and optional size credit. A request is served
// from its own room's state (end_head), so requests of one prompt take a room each at one server.
bool Dsv41Front::Loop::free_room(const Request &request, int32_t maker, int32_t &decode, int32_t &room) const {
    const auto free_in = [&](size_t at, const auto &takes) {
        for (size_t r = 0; probes[at].up && r < rooms[at].size(); ++r) {
            if (rooms[at][r].state == Room::State::free && takes(rooms[at][r])) {
                decode = int32_t(at);
                room = int32_t(r);
            }
        }
    };
    decode = -1;
    // Keep the last match at the longest length, as in the increasing-prefix walk.
    size_t best = 0;
    for (size_t at = 0; at < rooms.size(); ++at) {
        free_in(at, [&](const Room &each) {
            if (each.kept == 0 || each.kept < best || each.kept >= request.id_count ||
                each.kept_tenant != request.tenant || each.kept_maker != maker ||
                each.kept_hash != request.prefix_hash[each.kept / dsv41_handoff_kept_align]) {
                return false;
            }
            best = each.kept;
            return true;
        });
    }
    for (size_t at = 0; decode < 0 && at < rooms.size(); ++at) {
        uint64_t oldest = UINT64_MAX;
        free_in(at, [&](const Room &each) {
            const uint64_t used = room_priority(each);
            const bool older = used < oldest;
            oldest = older ? used : oldest;
            return older;
        });
    }
    return decode >= 0;
}

// Whether a turn books every room of its block's list, or those its ids run in alone: the whole block until the
// device runs a short turn beside pairs on the block's earlier places.
constexpr bool turn_books_block = true;

// The place of a turn's home among its block's rooms, in the places' order: the room where the state a maker gives
// `count` ids of text ends (dsv41_pf_serve_end: the last quad under the prompt's last id), a room's
// dsv41_front_turn_room_ids positions a place. No place (SIZE_MAX) for a prompt a maker makes no state of.
constexpr size_t turn_home(size_t count) {
    const size_t end = count == 0 ? 0 : (count - 1) / dsv41_pf_serve_quad * dsv41_pf_serve_quad;
    return end == 0 ? SIZE_MAX : (end - 1) / dsv41_front_turn_room_ids;
}
static_assert(turn_home(4) == SIZE_MAX && turn_home(5) == 0 && turn_home(9) == 0 && turn_home(10) == 0 &&
              turn_home(13) == 1 && turn_home(64) == 7);

// The rooms of a block's (a decode row's turns) that a turn of `count` ids books: the first of the places' order
// to its home (turn_home), or the whole list (turn_books_block). None where it has no home in the block.
std::span<const int32_t> turn_rooms(const std::vector<int32_t> &block, size_t count) {
    const size_t home = turn_home(count);
    if (home >= block.size()) {
        return {};
    }
    return std::span<const int32_t>(block).first(turn_books_block ? block.size() : home + 1);
}

// A turn's block: of the decode servers that are up, one whose rooms the turn books are free and keep no state.
bool Dsv41Front::Loop::free_turn_block(const Request &request, int32_t &decode, int32_t &block) const {
    for (size_t at = 0; at < blocks.size(); ++at) {
        const auto idle = [&](int32_t room) {
            const Room &each = rooms[at][size_t(room)];
            return each.state == Room::State::free && each.kept == 0;
        };
        const auto found = std::find_if(blocks[at].begin(), blocks[at].end(), [&](const std::vector<int32_t> &each) {
            const std::span<const int32_t> runs = turn_rooms(each, request.id_count);
            return probes[at].up && !runs.empty() && std::all_of(runs.begin(), runs.end(), idle);
        });
        if (found != blocks[at].end()) {
            decode = int32_t(at);
            block = int32_t(found - blocks[at].begin());
            return true;
        }
    }
    return false;
}

// A turn's rooms beside its home are its request's from its seat until its response is told (leave_turn_rooms).
// Returns the home.
int32_t Dsv41Front::Loop::take_turn_rooms(Request &request, int32_t decode, int32_t block, uint64_t now) {
    const std::span<const int32_t> runs = turn_rooms(blocks[size_t(decode)][size_t(block)], request.id_count);
    const int32_t home = runs[turn_home(request.id_count)];
    for (const int32_t room : runs) {
        if (room == home) {
            continue;
        }
        Room &beside = rooms[size_t(decode)][size_t(room)];
        room_set(beside, Room::State::taken);
        beside.used_ns = now;
    }
    request.turn_block = block;
    return home;
}

// A turn's rooms beside its home are owed their decode server's word, which says them free once their chips run
// the turn's rows no more.
void Dsv41Front::Loop::leave_turn_rooms(Request &request) {
    if (request.turn_block < 0) {
        return;
    }
    const std::vector<int32_t> &block = blocks[size_t(request.decode)][size_t(request.turn_block)];
    const std::span<const int32_t> runs = turn_rooms(block, request.id_count);
    for (const int32_t room : runs) {
        if (room == request.room) {
            continue;
        }
        Room &beside = rooms[size_t(request.decode)][size_t(room)];
        beside.owed_ns = now_ns();
        room_set(beside, Room::State::owed);
    }
    request.turn_block = -1;
}

// Every waiting request once, in the line's order: one that a maker and a room are free for begins its making, and
// one that waits on goes back in the line and holds up none behind it.
void Dsv41Front::Loop::place_waiting(uint64_t now) {
    // Schedule one text maker only. A mark estimates executed positions,
    // including the restart and the final four-row boundary. Eligibility,
    // actual packing and prefix validation stay with the maker.
    static const size_t home_limit = []() -> size_t {
        const char *s = std::getenv("TT_LAB_FRONT_PLAN_HOMES");
        if (!s) return 0;
        const char *end = s + std::strlen(s);
        size_t n = 0;
        const auto parsed = std::from_chars(s, end, n);
        return parsed.ec == std::errc{} && parsed.ptr == end && n >= 32 && n <= 64 ? n : 0;
    }();
    bool plan = home_limit && line.count && line.count <= 64 && table.makers.size() == 1 &&
                      table.makers[0].taken && !table.makers[0].images && table.turn.most == 0;
    const auto homes = [](const Request &r) -> size_t {
        const size_t end = (r.id_count - 1) / 4 * 4;
        const size_t rows = end - r.marked_kept;
        if (!rows) return 1;
        if (rows <= 256) return 2;
        if (rows < 400) return 3;
        return (rows + 255) / 256;
    };
    // Keep the row and seat limits in free_maker and free_room. When
    // all work fits in one command window, leave packing to the maker.
    static const bool adapt = [] {
        const char *s = std::getenv("TT_LAB_FRONT_PLAN_BURST");
        return s && std::string_view(s) == "1";
    }();
    static const size_t chunk_ms = []() -> size_t {
        const char *s = std::getenv("TT_LAB_FRONT_CHUNK_MS");
        if (!s) return 0;
        const char *end = s + std::strlen(s);
        size_t n = 0;
        const auto parsed = std::from_chars(s, end, n);
        return parsed.ec == std::errc{} && parsed.ptr == end && n >= 100 && n <= 300 ? n : 0;
    }();
    size_t used = 0;
    bool bulk = false;
    bool successor = false;
    if (plan) {
        size_t active = 0;
        for (const auto &r : requests) {
            if (r.state != Request::State::making) continue;
            const size_t cost = homes(r);
            if (cost > 32) {
                ++active;
                // An intake acknowledgement precedes actual dispatch. Permit at most
                // one successor as the final chunk approaches. Never free
                // an existing request's command, row credits, or seat early.
                const size_t intermediate = (cost - 1) / 32;
                successor = chunk_ms && r.taken_ns && now >= r.taken_ns &&
                            (now - r.taken_ns) / ms_ns >= intermediate * chunk_ms;
            } else if (!r.taken) used += cost;
        }
        successor = active == 1 && making[0] == 1 && successor;
        bulk = active && !successor;
        if (adapt && !active && line.count + making[0] <= table.makers[0].at_once) {
            plan = false;
            for (size_t i = 0; i < line.count; ++i) {
                if (homes(requests[size_t(line.ring[(line.first + i) % line.ring.size()])]) > 32) {
                    plan = true;
                    break;
                }
            }
        }
    }
    // Skip a bulk submission while edits are already in progress. Age
    // through a bounded service penalty so new arrivals cannot starve it.
    const auto due = [&](const Request &r) {
        const size_t cost = homes(r);
        return r.wait.joined + ms_ns * std::min<uint64_t>(2200, 1450 + cost * 4);
    };
    int32_t long_next = -1;
    bool short_ready = false;
    if (plan && !bulk) {
        for (size_t i = 0; i < line.count; ++i) {
            const int32_t id = line.ring[(line.first + i) % line.ring.size()];
            const Request &r = requests[size_t(id)];
            if (homes(r) <= 32) short_ready = true;
            else if (long_next < 0 || due(r) < due(requests[size_t(long_next)])) long_next = id;
        }
        // Charge the existing edit window before adding a long request.
        // Aged bulk still wins after a finite bound under continuing arrivals.
        if (long_next >= 0 && (short_ready || used) &&
            (successor || now < requests[size_t(long_next)].wait.joined + 2200 * ms_ns)) long_next = -1;
        if (long_next >= 0 && (short_ready || (making[0] && !successor)) && now < due(requests[size_t(long_next)]))
            long_next = -1;
    }
    // At most one command per selected bit. Fill the available homes,
    // with a preference for more completions at comparable fill. The
    // oldest overdue edit must fit first on the next empty window.
    uint64_t chosen = 0;
    size_t index = 0;
    if (plan && used < home_limit && making[0] < table.makers[0].at_once) {
        const size_t spare = table.makers[0].at_once - making[0];
        const size_t slots = std::min<size_t>(8, spare - size_t(long_next >= 0));
        const size_t budget = home_limit - used;
        uint64_t masks[9][65] = {};
        uint64_t must = 0;
        size_t best = 0;
        for (size_t i = 0; i < line.count; ++i) {
            const int32_t id = line.ring[(line.first + i) % line.ring.size()];
            const Request &r = requests[size_t(id)];
            const size_t cost = homes(r);
            if (cost > 32 || cost > budget) continue;
            const uint64_t bit = uint64_t(1) << i;
            if (!used && !must && now >= r.wait.joined + 800 * ms_ns) must = bit;
            for (size_t k = std::min(i + 1, slots); k > 0; --k) {
                for (size_t j = cost; j <= budget; ++j) {
                    const uint64_t prev = masks[k - 1][j - cost];
                    if (!prev && (k != 1 || j != cost)) continue;
                    if (!masks[k][j] || (must && !(masks[k][j] & must) && ((prev | bit) & must)))
                        masks[k][j] = prev | bit;
                }
            }
        }
        for (size_t k = 1; k <= slots; ++k) {
            for (size_t j = 1; j <= budget; ++j) {
                const uint64_t set = masks[k][j];
                const size_t score = j + 2 * k;
                if (set && (!must || (set & must)) && score >= best) {
                    best = score;
                    chosen = set;
                }
            }
        }
    }
    for (size_t waiting = line.count; waiting != 0; --waiting) {
        const int32_t record = line.pop();
        Request &request = requests[size_t(record)];
        // A turn has no maker: its decode server makes its state, in a block's rooms, and seats it in its home.
        int32_t decode = -1, room = -1, block = -1;
        const bool turns = turn_takes(request) && free_turn_block(request, decode, block);
        const int32_t maker = turns ? -1 : free_maker(request, now);
        bool delayed = !turns && (maker < 0 || !free_room(request, maker, decode, room));
        const bool outside = plan && record != long_next && !(chosen & (uint64_t(1) << index));
        ++index;
        if (outside) delayed = true;
        auto &timing = request.wait;
        if (timing.base_since) timing.base_ns += now - timing.base_since;
        timing.base_since = timing.base_until = 0;
        // A same-room delta temporarily consumes a known host image. A
        // simultaneous fork onto that image can force a full transfer.
        // Leave the follower queued without a room or command until the
        // first command finishes or the bounded wait expires.
        static const bool protect = [] {
            const char *s = std::getenv("TT_LAB_FRONT_RENEW");
            return s && std::string_view(s) == "1";
        }();
        const size_t retained = kept_positions(request.id_count);
        request.renewing = false;
        if (protect && !delayed && !turns && rooms.size() == 1 && table.makers.size() == 1 &&
            request.image_count == 0 && retained >= 32768u) {
            const Room &target = rooms[size_t(decode)][size_t(room)];
            request.renewing = target.kept == retained && target.kept_tenant == request.tenant &&
                               target.kept_maker == maker &&
                               target.kept_hash == request.prefix_hash[retained / dsv41_handoff_kept_align];
            if (!request.renewing && request.deadline > now + 10u * ms_ns) {
                for (const Request &other : requests) {
                    if (other.state != Request::State::making || !other.renewing ||
                        other.tenant != request.tenant || other.decode != decode || other.maker != maker ||
                        other.id_count != request.id_count ||
                        other.prefix_hash[retained / dsv41_handoff_kept_align] !=
                            request.prefix_hash[retained / dsv41_handoff_kept_align]) continue;
                    if (!timing.wait_limit) timing.wait_limit = now_ns() + 350u * ms_ns;
                    const uint64_t limit = timing.wait_limit;
                    if (now >= limit) continue;
                    timing.base_since = now;
                    timing.base_until = std::min(limit, request.deadline - 10u * ms_ns);
                    delayed = true;
                    break;
                }
            }
        }
        static const bool trace = std::getenv("TT_LAB_FRONT_TRACE") != nullptr;
        if (trace && table.makers.size() == 1) {
            // Attribute each interval to the previous poll's blocker. When both resources
            // are unavailable, keep that time separate instead of charging it twice.
            auto &wait = request.wait;
            wait.ns[wait.cause] += now - wait.last;
            wait.last = now;
            if (delayed) {
                bool available = false;
                for (size_t at = 0; at < rooms.size() && !available; ++at) {
                    available = probes[at].up &&
                                std::any_of(rooms[at].begin(), rooms[at].end(),
                                            [](const Room &r) { return r.state == Room::State::free; });
                }
                if (timing.base_since) wait.cause = 0;
                else if (outside && maker >= 0 && available) wait.cause = 4;
                else wait.cause = maker >= 0 ? 1 : !available ? 2 : making[0] >= table.makers[0].at_once ? 3 : 4;
            } else {
                if (timing.base_ns) {
                    say("dsv41-front: front_renew serial=%llu within_poll=%llu\n",
                        (unsigned long long)request.serial, (unsigned long long)timing.base_ns);
                }
                say("dsv41-front: front_wait serial=%llu joined=%llu placed=%llu poll=%llu room=%llu both=%llu "
                    "commands=%llu maker=%llu marked=%zu\n",
                    (unsigned long long)request.serial, (unsigned long long)wait.joined, (unsigned long long)now,
                    (unsigned long long)wait.ns[0], (unsigned long long)wait.ns[1], (unsigned long long)wait.ns[2],
                    (unsigned long long)wait.ns[3], (unsigned long long)wait.ns[4], request.marked_kept);
            }
        }
        if (delayed) {
            line.push(record);
            // A group may already have arrived together before the first
            // command crossed the limit. fail removes a waiting line entry.
            if (maker < 0 && !turns && !request.admit_from_ns && request.asks != Request::Asks::again &&
                row_blocked()) {
                fail(request, Event::front_queue_full, now);
            }
            continue;
        }
        room = turns ? take_turn_rooms(request, decode, block, now) : room;
        request.maker = maker;
        request.decode = decode;
        request.room = room;
        Room &taken = rooms[size_t(decode)][size_t(room)];
        room_set(taken, Room::State::taken);
        // Its kept state is the request's maker's to send onto or over: the front says none until that one attached.
        taken.used_ns = now;
        taken.kept = 0;
        request.turns = turns;
        if (turns) {
            request.made_ns = 0;
            handed(request, now);
            end_head(request);
            connect_decode(request, now);
            continue;
        }
        if (!make(request, now)) {
            fail(request, Event::maker_failed, now);
        }
    }
}

// Starts the request's maker's command for its room: `run args... NONCE ARRIVE SECRET LIMITS COUNT`, a process
// group of its own, its tenant's word in its environment, the COUNT ids to come on its standard input, its standard
// output read to its end and its standard error to the command's.
bool Dsv41Front::Loop::make(Request &request, uint64_t now) {
    const Dsv41FrontMaker &maker = table.makers[size_t(request.maker)];
    const Dsv41FrontDecode &decode = table.decodes[size_t(request.decode)];
    char *argv[maker_args_most + 7];
    char ids_count[24];
    *std::to_chars(ids_count, std::end(ids_count) - 1, request.id_count).ptr = '\0';
    std::snprintf(maker_tenant, sizeof(maker_tenant), "%s=%016llx", dsv41_front_tenant.data(),
                  (unsigned long long)request.tenant);
    // The environment's two rooms behind the tenant's, in order: images or a bound (they share one), then taken.
    char **const slots = maker_environ.data() + maker_environ.size() - 3;
    slots[0] = slots[1] = nullptr;
    if (request.image_count != 0) {
        std::snprintf(maker_images, sizeof(maker_images), "%s=%zu", dsv41_front_images.data(), request.image_count);
        slots[0] = maker_images;
    }
    // A request with images brings no bound: the two words share the environment's one room.
    bool others = false;
    for (size_t at = 0; at < table.makers.size(); ++at) {
        others = others || (int32_t(at) != request.maker && maker_takes(request, at));
    }
    request.bounded = request.cold_bound != 0 && others;
    if (request.bounded) {
        std::snprintf(maker_cold, sizeof(maker_cold), "%s=%zu", dsv41_front_cold_rows.data(), request.cold_bound);
        slots[0] = maker_cold;
    }
    if (maker.taken) {
        slots[slots[0] != nullptr ? 1 : 0] = maker_taken;
    }
    size_t count = 0;
    argv[count++] = (char *)maker.run.c_str();
    for (const std::string &arg : maker.args) {
        argv[count++] = (char *)arg.c_str();
    }
    argv[count++] = (char *)decode.rooms[size_t(request.room)].c_str();
    argv[count++] = (char *)decode.arrive.c_str();
    argv[count++] = (char *)decode.secret.c_str();
    argv[count++] = (char *)decode.handoff_limits.c_str();
    argv[count++] = ids_count;
    argv[count] = nullptr;
    int ids[2] = {-1, -1}, tells[2] = {-1, -1}, errs[2] = {-1, -1};
    // The command's ends close at its start under their own numbers and stay as its three standard descriptors
    // alone: a child of its that set its own standard descriptors then holds no output of the command's open.
    const bool piped = pipe(ids) == 0 && pipe(tells) == 0 && pipe(errs) == 0 &&
                       fcntl(ids[0], F_SETFD, FD_CLOEXEC) == 0 && fcntl(tells[1], F_SETFD, FD_CLOEXEC) == 0 &&
                       fcntl(errs[1], F_SETFD, FD_CLOEXEC) == 0;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    sigset_t defaults;
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    bool spawned = piped && posix_spawn_file_actions_init(&actions) == 0;
    if (spawned) {
        spawned = posix_spawnattr_init(&attributes) == 0 &&
                  posix_spawn_file_actions_adddup2(&actions, ids[0], 0) == 0 &&
                  posix_spawn_file_actions_adddup2(&actions, tells[1], 1) == 0 &&
                  posix_spawn_file_actions_adddup2(&actions, errs[1], 2) == 0 &&
                  posix_spawn_file_actions_addclose(&actions, ids[1]) == 0 &&
                  posix_spawn_file_actions_addclose(&actions, tells[0]) == 0 &&
                  posix_spawn_file_actions_addclose(&actions, errs[0]) == 0 &&
                  posix_spawnattr_setpgroup(&attributes, 0) == 0 &&
                  posix_spawnattr_setsigdefault(&attributes, &defaults) == 0 &&
                  posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF) == 0 &&
                  posix_spawn(&request.pid, maker.run.c_str(), &actions, &attributes, argv, maker_environ.data()) == 0;
        posix_spawnattr_destroy(&attributes);
        posix_spawn_file_actions_destroy(&actions);
    }
    for (const int fd : {ids[0], tells[1], errs[1]}) {
        if (fd >= 0) {
            close(fd);
        }
    }
    request.ids_fd = ids[1];
    request.told_fd = tells[0];
    request.erred_fd = errs[0];
    if (!spawned) {
        request.pid = 0;
        return false;
    }
    maker_runs(request);
    if (!held(request.ids_fd) || !held(request.told_fd) || !held(request.erred_fd)) {
        return false;
    }
    request.state = Request::State::making;
    request.ids_sent = 0;
    const char *sync = std::getenv("TT_LAB_FRONT_SYNC_INPUT");
    request.sync_input = sync && std::string_view(sync) == "1" && table.makers.size() == 1 &&
                         table.makers[0].at_once > 1u && !request.image_count && request.marked_kept >= 32768u;
    request.sync_until = 0;
    if (std::getenv("TT_LAB_FRONT_TRACE")) {
        say("dsv41-front: front_spawn serial=%llu at=%llu\n",
            (unsigned long long)request.serial, (unsigned long long)now_ns());
    }
    request.make_began_ns = now;
    request.admit_from_ns = request.admit_from_ns != 0 ? request.admit_from_ns : now;
    request.deadline = now + limits.make_ms * ms_ns;
    feed(request, now);
    return true;
}

// The prompt's ids onto the maker's standard input, as far as it takes them, and its end behind the last; behind
// an image request's ids, its spans first (relay_spans).
void Dsv41Front::Loop::feed(Request &request, uint64_t now) {
    const size_t bytes = request.id_count * sizeof(int32_t);
    if (request.ids_sent == bytes) {
        relay_spans(request, now);
        return;
    }
    // Overlap input transfers. Only the final ID waits for sibling
    // pipes, with a deadline set once their own bytes reach this point.
    const size_t limit = request.sync_input ? bytes - sizeof(int32_t) : bytes;
    const ssize_t put =
        write(request.ids_fd, (const char *)request.ids.data() + request.ids_sent, limit - request.ids_sent);
    const Moved fed = moved(put, false);
    request.ids_sent += fed.bytes;
    if (request.sync_input && request.ids_sent == limit && !fed.ended) {
        request.sync_until = now_ns() + 2u * ms_ns;
        return;
    }
    if (request.ids_sent == bytes && std::getenv("TT_LAB_FRONT_TRACE")) {
        say("dsv41-front: front_fed serial=%llu at=%llu\n",
            (unsigned long long)request.serial, (unsigned long long)now_ns());
    }
    if (fed.ended || (request.ids_sent == bytes && request.spans_owed == 0)) {
        close(request.ids_fd);
        request.ids_fd = -1;
        return;
    }
    if (request.ids_sent == bytes) {
        relay_spans(request, now);
    }
}

// An image request's spans from the tower's server onto its maker's standard input, as far as the one gives them
// and the other takes them, and the input's end behind the last. A maker that closed its input says why by its
// exit.
void Dsv41Front::Loop::relay_spans(Request &request, uint64_t now) {
    for (;;) {
        const bool owed = request.spans_owed != 0;
        if (request.relay_sent == request.relay_size && owed) {
            const Moved got = read_some(request.tower_fd, request.relay.data(),
                                        size_t(std::min<uint64_t>(request.relay.size(), request.spans_owed)));
            if (got.ended) {
                fail(request, Event::tower_closed, now);
                return;
            }
            if (got.bytes == 0) {
                return;
            }
            request.relay_sent = 0;
            request.relay_size = got.bytes;
            request.spans_owed -= got.bytes;
        }
        const size_t left = request.relay_size - request.relay_sent;
        const Moved put = moved(write(request.ids_fd, request.relay.data() + request.relay_sent, left), false);
        request.relay_sent += put.bytes;
        if (put.ended || (put.bytes == left && request.spans_owed == 0)) {
            close(request.ids_fd);
            request.ids_fd = -1;
            return;
        }
        if (put.bytes < left) {
            return;
        }
    }
}

// What a maker's command wrote on one of its two outputs, its last line kept, to the output's end. Returns the
// bytes this read took.
size_t Dsv41Front::Loop::hear(int &fd, Said &said) {
    char bytes[1024];
    const Moved got = read_some(fd, bytes, sizeof(bytes));
    said.take(bytes, got.bytes);
    wipe(bytes, got.bytes);
    if (got.ended) {
        close(fd);
        fd = -1;
    }
    return got.bytes;
}

// Takes the end of a maker's command that has closed its output: by its exit status the request goes on, is made
// by its next maker (make_behind, a command that ended held or cold) or fails by that status's event; with no maker
// left it is held where one of them ended held, which a later request may find free, and cold where every one
// ended cold. The command is gone, so what its standard error holds is all it wrote there: whoever else holds that
// pipe open is not waited for, and not read past a pipe's bytes (error_reads_most).
void Dsv41Front::Loop::reap(Request &request, uint64_t now) {
    int status = 0;
    if (waitpid(request.pid, &status, WNOHANG) != request.pid) {
        return;
    }
    request.pid = 0;
    maker_rests(request);
    request.made_ns = now - request.make_began_ns;
    for (int reads = 0; reads < error_reads_most && request.erred_fd >= 0 && hear(request.erred_fd, request.erred) != 0;
         ++reads) {
    }
    const MakerEnd &end = maker_end(status);
    maker_ended(size_t(request.maker), end, WIFEXITED(status) ? WEXITSTATUS(status) : any_status, now);
    if (!end.attached) {
        const std::string_view said = request.said.shown(), erred = request.erred.shown();
        say("dsv41-front: request %llu: maker %s ended %d, its output's last line `%.*s`, its standard error's "
            "`%.*s`\n",
            (unsigned long long)request.serial, table.makers[size_t(request.maker)].name.c_str(),
            WIFEXITED(status) ? WEXITSTATUS(status) : -1, int(said.size()), said.data(), int(erred.size()),
            erred.data());
        // A command that failed (a pipeline down or stopped, not one whose ids were cut, 67, nor one ended by a signal)
        // passes its request on as held and cold do: another pipeline may make it while this one is down. A marked
        // maker that ends held (65) does not pass its warm conversation onto a cold maker: it ends 429 maker_held.
        // With none left the request is 429 where one was held, else 503 where one failed.
        const bool failed = end.event == Event::maker_failed && WIFEXITED(status) &&
                            WEXITSTATUS(status) != maker_ids_short;
        const bool held_marked =
            end.event == Event::maker_held && request.marked >= 0 && request.maker == request.marked;
        const bool passes =
            (!held_marked && end.event == Event::maker_held) || end.event == Event::prompt_cold || failed;
        if (end.event == Event::prompt_cold && request.cold_bound != 0) {
            uint64_t held = 0;
            if (request.said.number_after(held_word, held)) {
                request.cold_held[size_t(request.maker)] = size_t(std::min<uint64_t>(held, request.id_count));
            }
        }
        request.met_held = request.met_held || end.event == Event::maker_held;
        request.met_failed = request.met_failed || failed;
        if (!passes || !make_behind(request, now)) {
            const Event event = !passes          ? end.event
                                : request.met_held   ? Event::maker_held
                                : request.met_failed ? Event::maker_failed
                                                     : end.event;
            fail(request, event == Event::prompt_bound && request.image_count != 0 ? Event::images_over : event, now);
        }
        return;
    }
    Room &room = rooms[size_t(request.decode)][size_t(request.room)];
    room.kept = kept_positions(request.id_count);
    room.kept_tenant = request.tenant;
    room.kept_maker = request.maker;
    room.kept_hash = request.prefix_hash[room.kept / dsv41_handoff_kept_align];
    if (room.kept != 0) {
        const MakerMark mark{request.tenant, room.kept_hash, room.kept, request.maker};
        if (table.makers.size() == 1 && estimate_tail()) {
            if (!request.image_count && room.kept > dsv41_handoff_kept_align) {
                const size_t before = room.kept - dsv41_handoff_kept_align;
                const uint64_t prefix = request.prefix_hash[before / dsv41_handoff_kept_align];
                remember_estimate(marks, {request.tenant, prefix, before, request.maker});
            }
            remember_estimate(marks, mark);
        } else {
            marks[room.kept_hash & (maker_marks - 1)] = mark;
        }
    }
    MakerLine &counted = maker_lines[size_t(request.maker)];
    counted.recent_rows = dsv41_front_maker_load(request.work, counted.recent_rows, now - counted.since_ns,
                                                 limits.maker_recent_ms * ms_ns);
    counted.since_ns = now;
    end_head(request);
    connect_decode(request, now);
}

// A decode server's health as just seen: a change is a line of the log and a count.
void Dsv41Front::Loop::decode_seen(size_t decode, bool up, const char *by, uint64_t now) {
    Probe &probe = probes[decode];
    if (probe.quarantined && up) return;
    if (probe.up == up) {
        return;
    }
    say("dsv41-front: decode %s is %s by %s, %.3f s %s\n", table.decodes[decode].name.c_str(), up ? "up" : "down", by,
        double(now - probe.changed_ns) / 1e9, up ? "down" : "up");
    probe.up = up;
    probe.changed_ns = now;
    ++counts.events[size_t(up ? Event::decode_up : Event::decode_down)];
    counts.decodes_up += up ? 1 : -1;
}

// A room's state in the front's book, and the counts of the rooms taken and free.
void Dsv41Front::Loop::room_set(Room &room, Room::State state) {
    counts.rooms_taken += size_t(state == Room::State::taken) - size_t(room.state == Room::State::taken);
    counts.rooms_free += size_t(state == Room::State::free) - size_t(room.state == Room::State::free);
    room.state = state;
}

// A decode server's receiver as just seen by its rooms' word: a change is a line of the log and a count.
void Dsv41Front::Loop::word_seen(size_t decode, bool silent, const char *by) {
    Word &word = words[decode];
    if (word.silent == silent) {
        return;
    }
    word.silent = silent;
    ++counts.events[size_t(silent ? Event::rooms_silent : Event::rooms_told)];
    say("dsv41-front: decode %s %s by %s\n", table.decodes[decode].name.c_str(),
        silent ? "does not say which rooms are free" : "says which rooms are free again", by);
}

// Whether a room of the decode server's is owed its word.
bool Dsv41Front::Loop::word_wanted(size_t decode) const {
    return std::any_of(rooms[decode].begin(), rooms[decode].end(),
                       [](const Room &room) { return room.state == Room::State::owed; });
}

// A connection to the decode server's receiver is begun.
void Dsv41Front::Loop::word_begin(size_t decode, uint64_t now) {
    Word &word = words[decode];
    word.fd = socket(AF_INET, SOCK_STREAM, 0);
    word.connecting = true;
    word.due_ns = now + word.connect_ms * ms_ns;
    const bool begun = word.fd >= 0 && held_socket(word.fd) &&
                       (connect(word.fd, (const sockaddr *)&word.to, sizeof(word.to)) == 0 || errno == EINPROGRESS);
    if (!begun) {
        word_end(decode, "its connection", now);
    }
}

// The connection ends: every room asked on it is owed its word again, on the next one. `by` names a failure;
// nullptr: the front's own close, with no room asked.
void Dsv41Front::Loop::word_end(size_t decode, const char *by, uint64_t now) {
    Word &word = words[decode];
    if (word.fd >= 0) {
        close(word.fd);
    }
    word.fd = -1;
    word.connecting = false;
    word.asker->close(by ? Dsv41HandoffError::peer_closed : Dsv41HandoffError::none);
    Dsv41HandoffOutcome outcome{};
    while (word.asker->take(outcome)) {
    }
    for (Room &room : rooms[decode]) {
        if (room.state == Room::State::asked) {
            room_set(room, Room::State::owed);
        }
    }
    word.asked = 0;
    word.due_ns = by ? now + limits.probe_ms * ms_ns : now;
    if (by) {
        word_seen(decode, true, by);
    }
}

// A room's word from its decode server: free, a line of the log with how long the room was owed it, or no room of
// the server's.
void Dsv41Front::Loop::word_taken(size_t decode, const Dsv41HandoffOutcome &outcome, uint64_t now) {
    const auto room = std::find_if(rooms[decode].begin(), rooms[decode].end(), [&](const Room &each) {
        return each.state == Room::State::asked && each.nonce == outcome.nonce;
    });
    if (room == rooms[decode].end() ||
        (outcome.error != Dsv41HandoffError::none && outcome.error != Dsv41HandoffError::no_room)) {
        return;
    }
    --words[decode].asked;
    word_seen(decode, false, "a room's word");
    const char *server = table.decodes[decode].name.c_str();
    const char *nonce = table.decodes[decode].rooms[size_t(room - rooms[decode].begin())].c_str();
    if (outcome.error == Dsv41HandoffError::none) {
        room->released_ns = now;
        room_set(*room, Room::State::free);
        say("dsv41-front: decode %s says room %s is free, %.3f s owed its word\n", server, nonce,
            double(now - room->owed_ns) / 1e9);
        return;
    }
    room_set(*room, Room::State::unknown);
    ++counts.events[size_t(Event::room_unknown)];
    say("dsv41-front: decode %s has no room %s: it is booked for no request\n", server, nonce);
}

// The word's connection as it stands: made (`ready`: its socket has an event), each room owed its word asked, the
// hand-off's frames moved, each word taken. With no room asked it is closed.
void Dsv41Front::Loop::word_turn(size_t decode, bool ready, uint64_t now) {
    Word &word = words[decode];
    if (word.connecting && !ready) {
        return;
    }
    if (word.connecting) {
        int error = 0;
        socklen_t size = sizeof(error);
        unsigned char challenge[32];
        if (getsockopt(word.fd, SOL_SOCKET, SO_ERROR, &error, &size) != 0 || error != 0 ||
            !dsv41_handoff_challenge(challenge)) {
            word_end(decode, "its connection", now);
            return;
        }
        word.connecting = false;
        word.asker->open(now, challenge);
    }
    for (Room &room : rooms[decode]) {
        if (room.state == Room::State::owed && word.asked < word.most &&
            word.asker->release(room.nonce, now) == Dsv41HandoffError::none) {
            room_set(room, Room::State::asked);
            ++word.asked;
        }
    }
    const bool open = dsv41_handoff_pump(*word.asker, word.fd, 0);
    Dsv41HandoffOutcome outcome{};
    Dsv41HandoffError closed_by = Dsv41HandoffError::peer_closed;
    while (word.asker->take(outcome)) {
        word_taken(decode, outcome, now);
        closed_by = outcome.error;
    }
    if (!open) {
        word_end(decode, dsv41_handoff_error_name(closed_by), now);
        return;
    }
    if (word.asked == 0) {
        word_end(decode, nullptr, now);
    }
}

void Dsv41Front::Loop::probe_begin(size_t decode, uint64_t now) {
    Probe &probe = probes[decode];
    probe.fd = socket(AF_INET, SOCK_STREAM, 0);
    probe.asked = false;
    probe.got = 0;
    probe.due_ns = now + limits.probe_wait_ms * ms_ns;
    const sockaddr_in &to = decode_http[decode];
    const bool begun = probe.fd >= 0 && held_socket(probe.fd) &&
                       (connect(probe.fd, (const sockaddr *)&to, sizeof(to)) == 0 || errno == EINPROGRESS);
    if (!begun) {
        probe_end(decode, false, now);
    }
}

// The probe's socket is ready: its request in one write, then its response's first bytes.
void Dsv41Front::Loop::probe_step(size_t decode, uint64_t now) {
    Probe &probe = probes[decode];
    if (!probe.asked) {
        probe.asked = send_some(probe.fd, probe_request.data(), probe_request.size()).bytes == probe_request.size();
        if (!probe.asked) {
            probe_end(decode, false, now);
        }
        return;
    }
    const Moved got = read_some(probe.fd, probe.head + probe.got, sizeof(probe.head) - probe.got);
    probe.got += got.bytes;
    if (got.ended || probe.got == sizeof(probe.head)) {
        probe_end(decode, std::string_view(probe.head, probe.got) == probe_healthy, now);
    }
}

void Dsv41Front::Loop::probe_end(size_t decode, bool healthy, uint64_t now) {
    Probe &probe = probes[decode];
    if (probe.fd >= 0) {
        close(probe.fd);
    }
    probe.fd = -1;
    probe.due_ns = now + limits.probe_ms * ms_ns;
    decode_seen(decode, healthy, "its probe", now);
}

// The decode server's next probe now, where none is in flight: the next turn begins it.
void Dsv41Front::Loop::probe_soon(size_t decode, uint64_t now) {
    Probe &probe = probes[decode];
    if (probe.fd < 0) {
        probe.due_ns = now;
    }
}

// The end of the head a decode server is sent: the length of the body with the ids behind it; the request's room by
// its nonce, as the table writes it, so the server serves the request from the state its maker sent under that nonce
// and from no other of the same ids; where its maker's last line says `held N`, the prompt's tokens the maker's
// cache held, which the server's usage then says as cached; and the count of the prompt's ids, which follow the body
// as the words they are held in (forward): the server takes them and does not encode the prompt.
void Dsv41Front::Loop::end_head(Request &request) {
    Dsv41HttpWriter last(request.forward.data() + request.forward_size, request.forward.size() - request.forward_size);
    last.put("Content-Length: ");
    last.number(request.body_length + request.id_count * sizeof(int32_t));
    last.put("\r\nConnection: close\r\n");
    last.put(room_name);
    last.put(table.decodes[size_t(request.decode)].rooms[size_t(request.room)]);
    last.put("\r\n");
    if (request.turns) {
        last.put(turn_line);
    }
    uint64_t held = 0;
    if (request.said.number_after(held_word, held)) {
        last.put(cached_name);
        last.number(held);
        last.put("\r\n");
    }
    if (request.asks != Request::Asks::once) {
        last.put(again_name);
        last.number(request.asks == Request::Asks::again ? 1 : 0);
        last.put("\r\n");
    }
    last.put(ids_name);
    last.number(request.id_count);
    last.put("\r\n\r\n");
    request.forward_size += last.size();
}

void Dsv41Front::Loop::connect_decode(Request &request, uint64_t now) {
    request.decode_fd = socket(AF_INET, SOCK_STREAM, 0);
    const sockaddr_in &to = decode_http[size_t(request.decode)];
    const bool begun = request.decode_fd >= 0 && held_socket(request.decode_fd) &&
                       (connect(request.decode_fd, (const sockaddr *)&to, sizeof(to)) == 0 || errno == EINPROGRESS);
    if (!begun) {
        decode_seen(size_t(request.decode), false, "a request's connection", now);
        fail(request, Event::decode_unreachable, now);
        return;
    }
    request.state = Request::State::connecting;
    request.deadline = now + limits.reply_ms * ms_ns;
    request.stream_watch.start(request.expects_sse, now, Dsv41StreamWatch::interval());
}

void Dsv41Front::Loop::connected(Request &request, uint64_t now) {
    int error = 0;
    socklen_t size = sizeof(error);
    if (getsockopt(request.decode_fd, SOL_SOCKET, SO_ERROR, &error, &size) != 0 || error != 0) {
        decode_seen(size_t(request.decode), false, "a request's connection", now);
        fail(request, Event::decode_unreachable, now);
        return;
    }
    request.state = Request::State::sending;
    forward(request, now);
}

// The request's head, its body and its ids' words to its decode server, as far as the socket takes them.
void Dsv41Front::Loop::forward(Request &request, uint64_t now) {
    const size_t body_end = request.forward_size + request.body_size,
                 end = body_end + request.id_count * sizeof(int32_t);
    const bool in_head = request.forwarded < request.forward_size, in_body = request.forwarded < body_end;
    const char *from = in_head   ? request.forward.data() + request.forwarded
                       : in_body ? request.body.data() + (request.forwarded - request.forward_size)
                                 : (const char *)request.ids.data() + (request.forwarded - body_end);
    const size_t size = (in_head ? request.forward_size : in_body ? body_end : end) - request.forwarded;
    const Moved put = send_some(request.decode_fd, from, size);
    if (put.ended) {
        decode_seen(size_t(request.decode), false, "a request's connection", now);
        fail(request, Event::decode_closed, now);
        return;
    }
    request.forwarded += put.bytes;
    if (request.forwarded == end) {
        // A first ask's head is its second's too, and a turn's its maker's ask's: kept until its response says
        // which it is (first_told).
        if (request.asks != Request::Asks::first && !request.turns) {
            wipe(request.forward.data(), request.forward_size);
        }
        request.state = Request::State::relaying;
        connections[size_t(request.connection)].state = Connection::State::reply;
    }
}

// The decode server's bytes into the request's room for them, labelled behind the status line, and on to the client.
void Dsv41Front::Loop::relay(Request &request, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    const size_t kept = request.labelled ? 0 : label_room;
    const bool waited = request.labelled && request.out_sent < request.out_size;
    const Moved got = read_some(request.decode_fd, request.out.data() + request.out_size,
                                request.out.size() - kept - request.out_size);
    request.stream_watch.receive({request.out.data() + request.out_size, got.bytes}, now);
    request.framed.take(request.out.data() + request.out_size, got.bytes);
    // Until its label is laid no byte of the response has left: its status comes with all of them still here.
    const size_t unread = request.labelled ? request.out_size : 0;
    request.out_size += got.bytes;
    bool again = false, unseated = false;
    const bool untold = request.asks == Request::Asks::first || request.turns;
    if (untold && !first_told(request, got.ended, again, unseated)) {
        return;
    }
    if (again) {
        ask_again(request, now);
        return;
    }
    if (unseated) {
        pass_turn(request, now);
        return;
    }
    if (!request.labelled && request.committed && !unhead(request, got.ended, now)) {
        return;
    }
    if (!request.labelled) {
        label(request);
        request.first_ns = request.labelled ? now : 0u;
    }
    // A byte of the response is the client's: no keep-alive follows it.
    request.alive_ns = request.labelled ? UINT64_MAX : request.alive_ns;
    if (request.labelled && request.status >= 400) {
        request.refusal.take(request.out.data() + unread, request.out_size - unread);
    }
    if (got.ended && !request.labelled) {
        decode_seen(size_t(request.decode), false, "a request's connection", now);
        fail(request, Event::decode_closed, now);
        return;
    }
    // A response ends at its framing's last byte: its server's close behind that is not waited for, so a client
    // that leaves with the whole response in hand leaves a request that has ended.
    if (got.ended || request.framed.ended()) {
        request.ended = true;
        request.cut = !request.framed.whole(got.failed);
        // The server's last byte is in: reply_ms has nothing left to bound, and the client has write_ms.
        request.deadline = UINT64_MAX;
        close(request.decode_fd);
        request.decode_fd = -1;
    }
    // Bytes begin to wait on the client here: write_ms counts from now, and then from each send that takes some.
    if (!waited && request.labelled && request.out_sent < request.out_size) {
        connection.deadline = now + limits.write_ms * ms_ns;
    }
    flush(connection, now);
}

// Whether a first ask's response or a turn's, none of it relayed yet, has said which it is: `again`, a first ask's
// 429 or 503 whose code is content_begun, read whole; `unseated`, a turn's whose code is turn_unseated; or any other,
// which is the request's response and is relayed from here on. False: more of it is needed, a status line or such a
// refusal's body. A response that ends or fills its room before that is the request's.
bool Dsv41Front::Loop::first_told(Request &request, bool ended, bool &again, bool &unseated) {
    const std::string_view text(request.out.data(), request.out_size);
    const size_t line_end = text.find("\r\n");
    const bool whole = ended || request.framed.ended() || request.out_size == request.out.size() - label_room;
    const bool refused = line_end != std::string_view::npos && line_end >= 12 &&
                         (text.substr(9, 3) == "503" || text.substr(9, 3) == "429");
    if (!whole && (line_end == std::string_view::npos || refused)) {
        return false;
    }
    Coded code;
    code.take(text.data(), text.size());
    again = refused && request.asks == Request::Asks::first && code.shown() == content_code;
    unseated = refused && request.turns && code.shown() == turn_code;
    request.turns = false;
    leave_turn_rooms(request);
    if (!again && !unseated) {
        request.asks = request.asks == Request::Asks::first ? Request::Asks::once : request.asks;
        wipe(request.forward.data(), request.forward_size);
    }
    return true;
}

// Whether a request asked again waits for its seat while the room its first ask left is owed its decode server's
// word, the server up and telling its rooms: a seat_ms that ends then begins again (deadlines).
bool Dsv41Front::Loop::left_owed(const Request &request) const {
    if (request.state != Request::State::waiting || request.left_room < 0) {
        return false;
    }
    const size_t decode = size_t(request.left_decode);
    const Room::State state = rooms[decode][size_t(request.left_room)].state;
    return probes[decode].up && !words[decode].silent && (state == Room::State::owed || state == Room::State::asked);
}

// A response dropped unsent and its decode server's connection with it: the request's head is its own lines
// again, as before its maker, and its client waits on.
void Dsv41Front::Loop::unsend(Request &request) {
    shut({&request.told_fd, &request.erred_fd, &request.ids_fd, &request.decode_fd});
    wipe(request.out.data(), request.out_size);
    request.out_size = request.out_sent = request.forwarded = request.ids_sent = 0;
    request.ended = request.cut = false;
    request.status = 0;
    request.framed.clear();
    request.said.clear();
    request.erred.clear();
    wipe(request.forward.data() + request.head_size, request.forward_size - request.head_size);
    request.forward_size = request.head_size;
    connections[size_t(request.connection)].state = Connection::State::held;
}

// A turn its decode server did not seat: nothing was made there. Its response is dropped unsent and the request is
// given, in the room it holds, to the maker it would have had with no turn row. Where none has a command to spare
// it leaves the room and waits in the line as a request with no turn row does, a seat_ms from here, which begins
// again while the room it left is owed its word (left_owed).
void Dsv41Front::Loop::pass_turn(Request &request, uint64_t now) {
    ++counts.events[size_t(Event::turn_passed)];
    say("dsv41-front: request %llu: turn_passed: decode %s seats no turn of its %zu ids in room %s, %.3f s in\n",
        (unsigned long long)request.serial, table.decodes[size_t(request.decode)].name.c_str(), request.id_count,
        table.decodes[size_t(request.decode)].rooms[size_t(request.room)].c_str(),
        double(now - request.arrived_ns) / 1e9);
    unsend(request);
    request.unturned = true;
    request.maker = free_maker(request, now);
    if (request.maker < 0) {
        request.left_decode = request.decode;
        request.left_room = request.room;
        leave_room(request);
        join_line(request, now);
        return;
    }
    if (!make(request, now)) {
        fail(request, Event::maker_failed, now);
    }
}

// A first ask's reply began as content: its response is dropped unsent, its room is left as at a use's end, and
// the request is admitted again as content (admit), into the line behind the requests that wait there.
void Dsv41Front::Loop::ask_again(Request &request, uint64_t now) {
    ++counts.events[size_t(Event::asked_again)];
    say("dsv41-front: request %llu: asked_again: its reply began as content at decode %s room %s, %.3f s in\n",
        (unsigned long long)request.serial, table.decodes[size_t(request.decode)].name.c_str(),
        table.decodes[size_t(request.decode)].rooms[size_t(request.room)].c_str(),
        double(now - request.arrived_ns) / 1e9);
    unsend(request);
    request.left_decode = request.decode;
    request.left_room = request.room;
    leave_room(request);
    request.asks = Request::Asks::again;
    admit(request, now);
}

// What made the state a request is served from: its maker's kind, and of a turn, which has no maker, the turn's.
std::string_view Dsv41Front::Loop::made_kind(const Request &request) const {
    return request.maker < 0 ? dsv41_front_turn_kind : std::string_view(table.makers[size_t(request.maker)].kind);
}

// Lays the label behind the status line once the line is whole.
void Dsv41Front::Loop::label(Request &request) {
    const std::string_view text(request.out.data(), request.out_size);
    const size_t line_end = text.find("\r\n");
    if (line_end == std::string_view::npos) {
        return;
    }
    const std::string_view kind = made_kind(request);
    const size_t at = line_end + 2, added = label_name.size() + kind.size() + 2;
    std::move_backward(request.out.data() + at, request.out.data() + request.out_size,
                       request.out.data() + request.out_size + added);
    char *to = std::copy(label_name.begin(), label_name.end(), request.out.data() + at);
    to = std::copy(kind.begin(), kind.end(), to);
    std::copy_n("\r\n", 2, to);
    request.out_size += added;
    request.labelled = true;
    // "HTTP/1.1 200 ...": the status for the request's line, 0 where the line holds none.
    request.status = 0;
    if (line_end >= 12) {
        (void)std::from_chars(text.data() + 9, text.data() + 12, request.status);
    }
}

// A kept-alive stream's response, none of it relayed: a 200 whose head says chunks, the framing its client was
// told, is relayed from its body's first byte on, its head dropped and its label a comment of the front's own
// before it. Any other is read whole and ended in the stream by its status and its code (end_in_stream). False:
// more of it is needed, or the request ended here.
bool Dsv41Front::Loop::unhead(Request &request, bool ended, uint64_t now) {
    const std::string_view text(request.out.data(), request.out_size);
    const size_t head_end = text.find("\r\n\r\n");
    if (head_end == std::string_view::npos) {
        if (ended) {
            decode_seen(size_t(request.decode), false, "a request's connection", now);
            fail(request, Event::decode_closed, now);
        }
        return false;
    }
    const size_t body = head_end + 4;
    int status = 0;
    if (head_end >= 12) {
        (void)std::from_chars(text.data() + 9, text.data() + 12, status);
    }
    const bool whole = ended || request.framed.ended() || request.out_size + label_room == request.out.size();
    if (status == 200 && request.framed.chunks()) {
        // The response's first byte is its body's first: a head alone waits for it.
        if (request.out_size == body && !whole) {
            return false;
        }
        Connection &connection = connections[size_t(request.connection)];
        Dsv41HttpWriter out = behind(connection);
        const std::string_view kind = made_kind(request);
        const size_t chunk = out.begin_chunk();
        out.put(comment_word);
        out.put(label_name);
        out.put(kind);
        out.put("\n\n");
        out.end_chunk(chunk);
        connection.unsent += out.full() ? 0 : out.size();
        std::move(request.out.data() + body, request.out.data() + request.out_size, request.out.data());
        wipe(request.out.data() + request.out_size - body, body);
        request.out_size -= body;
        request.labelled = true;
        request.status = status;
        request.first_ns = now;
        return true;
    }
    if (!whole) {
        return false;
    }
    // A 200 that is no stream's (no decode server's to a stream) is told as the server's error.
    Event refused = Event::decode_error;
    const bool refusal = refusal_class(status, refused);
    request.status = refusal ? status : 502;
    refused = refusal ? refused : Event::decode_error;
    request.refusal.take(text.data() + body, request.out_size - body);
    const std::string_view code = request.refusal.shown() == "NONE" ? std::string_view() : request.refusal.shown();
    end_in_stream(request, refused, request.status, code,
                  refusal ? "the decode server refused the request behind the stream's head the front sent"
                          : "the decode server's response to the stream is not a stream",
                  {}, now);
    return false;
}

// All the decode server sent of its response is out: the request's line, its room free, its client's connection
// ended. A response that was cut is counted and said so, not relayed, and its server is probed at once: it may be
// gone.
void Dsv41Front::Loop::finish(Request &request, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    const std::string_view kind = made_kind(request);
    const char *maker = request.maker < 0 ? "none" : table.makers[size_t(request.maker)].name.c_str();
    const Dsv41FrontDecode &decode = table.decodes[size_t(request.decode)];
    const bool cut = request.cut;
    ++counts.events[size_t(cut ? Event::decode_cut : Event::relayed)];
    Event refused = Event::relayed;
    if (!cut && refusal_class(request.status, refused)) {
        ++counts.events[size_t(refused)];
    }
    const std::string_view code = request.refusal.shown(), said = request.said.shown();
    // Its first byte's seconds, and of them those behind its state's make (a turn's: behind its arrival).
    const uint64_t made_at = request.make_began_ns != 0u ? request.make_began_ns + request.made_ns : request.arrived_ns;
    const double first = request.first_ns != 0u ? double(request.first_ns - request.arrived_ns) / 1e9 : 0.0,
                 behind = request.first_ns > made_at ? double(request.first_ns - made_at) / 1e9 : 0.0;
    if (std::getenv("TT_LAB_FRONT_TRACE")) {
        sockaddr_in peer{};
        socklen_t length = sizeof(peer);
        if (getpeername(connection.fd, reinterpret_cast<sockaddr *>(&peer), &length) == 0 && peer.sin_family == AF_INET) {
            say("dsv41-front: front_trace serial=%llu port=%u status=%d ingress=%llu make_begin=%llu make_end=%llu "
                "upstream_head=%llu relay_done=%llu\n", (unsigned long long)request.serial,
                unsigned(ntohs(peer.sin_port)), request.status, (unsigned long long)request.arrived_ns,
                (unsigned long long)request.make_began_ns, (unsigned long long)(request.make_began_ns + request.made_ns),
                (unsigned long long)request.first_ns, (unsigned long long)now);
        }
    }
    if (!cut && request.status == 200 && request.first_ns != 0u) {
        first_byte.add(first);
        prefill.add(double(request.made_ns) / 1e9);
        decode_wait.add(behind);
    }
    say("dsv41-front: request %llu: %s%zu ids, maker %s (%.*s) %.3f s, decode %s room %s, status %d code %.*s, first "
        "byte %.3f s (%.3f s behind its state), %.3f s in all, its maker's output's last line `%.*s`\n",
        (unsigned long long)request.serial, cut ? "decode_cut: " : "", request.id_count, maker, int(kind.size()),
        kind.data(), double(request.made_ns) / 1e9, decode.name.c_str(), decode.rooms[size_t(request.room)].c_str(),
        request.status, int(code.size()), code.data(), first, behind, double(now - request.arrived_ns) / 1e9,
        int(said.size()), said.data());
    if (cut) {
        probe_soon(size_t(request.decode), now);
    }
    release(request);
    connection.close_after = true;
    drained(connection, now);
}

void Dsv41Front::Loop::deadlines(uint64_t now) {
    for (size_t at = 0; at < probes.size(); ++at) {
        if (probes[at].fd >= 0 && now >= probes[at].due_ns) {
            probe_end(at, false, now);
        }
        if (words[at].connecting && now >= words[at].due_ns) {
            word_end(at, "its connection", now);
        }
    }
    for (Request &request : requests) {
        if (request.state >= Request::State::imaging && now >= request.alive_ns) {
            keep_alive(request, now);
        }
        // Untaken by a maker of taken=1 in admit_ms: a 429 before any byte, its command told to stop.
        if (admits(request) && now >= request.admit_from_ns + limits.admit_ms * ms_ns) {
            size_t asked = 1;
            for (const uint8_t passed : request.passed) {
                asked += passed;
            }
            say("dsv41-front: request %llu: admit_deadline: no maker took it in %.3f s; %zu makers asked, the last "
                "%s\n",
                (unsigned long long)request.serial, double(now - request.admit_from_ns) / 1e9, asked,
                table.makers[size_t(request.maker)].name.c_str());
            fail(request, Event::admit_deadline, now);
            continue;
        }
        // A release can be read in the same poll that ends a retry's seat
        // interval. Retire that debt before checking the timer, even when
        // another waiter will take the room first. Later uses cannot renew it.
        if (request.state == Request::State::waiting && request.left_room >= 0) {
            const size_t decode = size_t(request.left_decode);
            const Room &prior = rooms[decode][size_t(request.left_room)];
            if (prior.released_ns >= request.wait.joined && prior.released_ns != 0) {
                if (request.deadline <= prior.released_ns && probes[decode].up && !words[decode].silent)
                    request.deadline = prior.released_ns + limits.seat_ms * ms_ns;
                request.left_decode = request.left_room = -1;
            }
        }
        // A responsive HTTP probe is insufficient after a stream stall.
        // Keep this route closed until a fresh, checked front replaces it.
        if (request.state >= Request::State::connecting && request.state <= Request::State::relaying && !request.ended && now >= request.stream_watch.due) {
            if (request.labelled && request.out_sent < request.out_size) {
                // A blocked client has a separate write deadline.
                request.stream_watch.due = now + request.stream_watch.period;
            } else {
                const size_t decode = size_t(request.decode);
                probes[decode].quarantined = true;
                decode_seen(decode, false, "stream idle", now);
                say("dsv41-front: quarantine decode %zu stream idle\n", decode);
                fail(request, Event::reply_deadline, now);
                continue;
            }
        }
        if (request.state < Request::State::imaging || now < request.deadline) {
            continue;
        }
        if (request.state == Request::State::stopping) {
            counts.events[size_t(Event::maker_killed)] += size_t(end_stopping(request, true));
            continue;
        }
        if (left_owed(request)) {
            request.deadline = now + limits.seat_ms * ms_ns;
            continue;
        }
        const Event event = request.state == Request::State::imaging   ? Event::tower_deadline
                            : request.state == Request::State::waiting ? Event::seat_deadline
                            : request.state == Request::State::making  ? Event::make_deadline
                                                                       : Event::reply_deadline;
        if (event == Event::make_deadline && request.maker >= 0 && Dsv41StreamWatch::interval()) {
            maker_quarantined[size_t(request.maker)] = 1;
            say("dsv41-front: quarantine maker %d make deadline\n", request.maker);
        }
        fail(request, event, now);
    }
    for (Connection &connection : connections) {
        // A connection whose request is in flight waits on it, but for a kept-alive stream's bytes of the front's.
        const bool waits = connection.state == Connection::State::held && connection.unsent == 0;
        if (connection.state == Connection::State::free || waits || now < connection.deadline) {
            continue;
        }
        if (connection.state == Connection::State::linger) {
            close_connection(connection);
            continue;
        }
        const bool relays = connection.state == Connection::State::reply && connection.request >= 0;
        const Request *relayed = relays ? &requests[size_t(connection.request)] : nullptr;
        // A relayed response with nothing for the client to take waits on its decode server, not on the client.
        if (relayed && connection.unsent == 0 && !(relayed->labelled && relayed->out_sent < relayed->out_size)) {
            connection.deadline = now + limits.write_ms * ms_ns;
            continue;
        }
        if (connection.state == Connection::State::reply || connection.state == Connection::State::held) {
            drop(connection, Event::write_deadline);
            continue;
        }
        const bool idle = connection.state == Connection::State::head && connection.filled == 0;
        if (idle) {
            note(Event::idle_deadline, &connection);
            close_connection(connection);
            continue;
        }
        const Event event = connection.state == Connection::State::head ? Event::head_deadline : Event::body_deadline;
        if (connection.request >= 0) {
            release(requests[size_t(connection.request)]);
        }
        answer(connection, event, {}, {}, true, now);
    }
}

void Dsv41Front::Loop::turn(int wait_ms) {
    size_t count = 0;
    const auto watch = [&](int fd, short events, Watched what, size_t index) {
        polled[count] = {fd, events, 0};
        watched[count++] = {what, int32_t(index)};
    };
    watch(wake[0], POLLIN, Watched::wake, 0);
    if (listener >= 0) {
        watch(listener, POLLIN, Watched::listener, 0);
    }
    bool reaping = false;
    uint64_t sync_due = UINT64_MAX;
    size_t pending_inputs = 0, ready_inputs = 0;
    const auto syncing = [](const Request &r) {
        return r.state == Request::State::making && r.sync_input && r.ids_fd >= 0;
    };
    for (const auto &r : requests) {
        if (!syncing(r)) continue;
        ++pending_inputs;
        if (!r.sync_until) continue;
        ++ready_inputs;
        sync_due = std::min(sync_due, r.sync_until);
    }
    if (ready_inputs && (ready_inputs == pending_inputs || ready_inputs >= 4u || now_ns() >= sync_due)) {
        if (std::getenv("TT_LAB_FRONT_TRACE"))
            say("dsv41-front: release inputs ready=%zu pending=%zu\n", ready_inputs, pending_inputs);
        for (auto &r : requests) {
            if (!syncing(r) || !r.sync_until) continue;
            r.sync_input = false;
            r.sync_until = 0;
            feed(r, now_ns());
        }
        sync_due = UINT64_MAX;
    }
    const char *group = std::getenv("TT_LAB_FRONT_GROUP");
    const bool grouped = table.makers.size() == 1 && group && std::string_view(group) == "1";
    // Give a full set of commands one bounded chance to finish their
    // text inputs before preparing more prompts. A stalled reader cannot
    // renew this deadline. Keep all in-flight clients and replies polled.
    const bool feeding = grouped && making[0] == table.makers[0].at_once &&
        std::any_of(requests.begin(), requests.end(), [](const Request &r) {
            return r.state == Request::State::making && r.ids_fd >= 0 && !r.image_count;
        });
    if (!feeding) feed_deadline = 0;
    if (feeding && !feed_deadline) feed_deadline = now_ns() + 3u * ms_ns;
    const bool draining = feeding && now_ns() < feed_deadline;
    for (size_t at = 0; at < connections.size(); ++at) {
        const Connection &connection = connections[at];
        if (connection.state == Connection::State::free) {
            continue;
        }
        if (draining && (connection.state == Connection::State::head || connection.state == Connection::State::body)) {
            continue;
        }
        const bool relays = connection.request >= 0 && connection.state == Connection::State::reply;
        const Request *request = relays ? &requests[size_t(connection.request)] : nullptr;
        // A kept-alive stream's bytes of the front's own wait while its request is held or relayed.
        const bool own = connection.request >= 0 && connection.unsent != 0;
        const bool unsent = own || (request ? request->labelled && request->out_sent < request->out_size
                                            : connection.state == Connection::State::reply);
        // A relayed response's client is read as one's whose request is in flight: its end or a byte cancels.
        const bool reads = request || connection.state != Connection::State::reply;
        watch(connection.fd, short((unsent ? POLLOUT : 0) | (reads ? POLLIN : 0)), Watched::connection, at);
    }
    for (size_t at = 0; at < requests.size(); ++at) {
        const Request &request = requests[at];
        if (request.state == Request::State::imaging) {
            const bool asks = request.tower_connecting || request.ask_piece < 2 * request.image_count;
            watch(request.tower_fd, asks ? POLLOUT : POLLIN, Watched::tower, at);
        }
        if (request.state == Request::State::making) {
            // An image request's spans: the maker's input is watched while bytes wait for it, and the tower's
            // server while none do.
            const bool fed = request.ids_sent == request.id_count * sizeof(int32_t);
            const bool empty = fed && request.relay_sent == request.relay_size;
            if (request.ids_fd >= 0 && !empty && !request.sync_until) {
                watch(request.ids_fd, POLLOUT, Watched::input, at);
            }
            if (request.ids_fd >= 0 && empty) {
                watch(request.tower_fd, POLLIN, Watched::tower, at);
            }
            if (request.told_fd >= 0) {
                watch(request.told_fd, POLLIN, Watched::output, at);
            }
            if (request.erred_fd >= 0) {
                watch(request.erred_fd, POLLIN, Watched::error, at);
            }
            reaping = reaping || request.told_fd < 0;
        }
        reaping = reaping || request.state == Request::State::stopping;
        const bool writes = request.state == Request::State::connecting || request.state == Request::State::sending;
        const bool reads = request.state == Request::State::relaying && !request.ended &&
                           request.out_size + label_room < request.out.size();
        if (writes || reads) {
            watch(request.decode_fd, writes ? POLLOUT : POLLIN, Watched::decode, at);
        }
    }
    uint64_t now = now_ns(), due = draining ? feed_deadline : UINT64_MAX;
    due = std::min(due, sync_due);
    for (size_t at = 0; at < probes.size(); ++at) {
        if (probes[at].fd < 0 && now >= probes[at].due_ns) {
            probe_begin(at, now);
        }
        if (probes[at].fd >= 0) {
            watch(probes[at].fd, probes[at].asked ? POLLIN : POLLOUT, Watched::probe, at);
        }
        due = std::min(due, probes[at].due_ns);
    }
    for (size_t at = 0; at < words.size(); ++at) {
        Word &word = words[at];
        if (word.fd < 0 && word_wanted(at) && now >= word.due_ns) {
            word_begin(at, now);
        }
        iovec pieces[2];
        if (word.fd >= 0) {
            const bool writes = word.connecting || word.asker->pending(pieces) != 0;
            watch(word.fd, short((writes ? POLLOUT : 0) | (word.connecting ? 0 : POLLIN)), Watched::word, at);
        }
        const bool waits = word.fd >= 0 || word_wanted(at);
        const uint64_t word_due = word.fd < 0 || word.connecting ? word.due_ns : word.asker->due();
        due = waits ? std::min(due, word_due) : due;
    }
    for (const Request &request : requests) {
        if (request.state == Request::State::waiting && request.wait.base_until)
            due = std::min(due, request.wait.base_until);
        if (request.state >= Request::State::connecting && request.state <= Request::State::relaying && !request.ended)
            due = std::min(due, request.stream_watch.due);
        due = request.state >= Request::State::imaging ? std::min({due, request.deadline, request.alive_ns}) : due;
        due = admits(request) ? std::min(due, request.admit_from_ns + limits.admit_ms * ms_ns) : due;
    }
    for (const Connection &connection : connections) {
        const bool waits = connection.state == Connection::State::held && connection.unsent == 0;
        const bool timed = connection.state != Connection::State::free && !waits;
        due = timed ? std::min(due, connection.deadline) : due;
    }
    const uint64_t until = due == UINT64_MAX ? uint64_t(wait_ms) : due <= now ? 0 : (due - now) / ms_ns + 1;
    const int wait = int(std::min<uint64_t>({uint64_t(std::max(wait_ms, 0)), until, reaping ? reap_ms : UINT64_MAX}));
    if (poll(polled.data(), nfds_t(count), wait) < 0 && errno != EINTR) {
        throw std::runtime_error("dsv41 front: poll failed");
    }
    now = now_ns();
    const bool filling = grouped && making[0] + line.count < table.makers[0].at_once;
    for (size_t at = 0; at < count; ++at) {
        const short events = polled[at].revents;
        if (events == 0) {
            continue;
        }
        const Watch seen = watched[at];
        if (seen.what == Watched::wake) {
            char drained[64];
            (void)read_some(wake[0], drained, sizeof(drained));
            continue;
        }
        if (seen.what == Watched::listener) {
            accept_all(now);
            continue;
        }
        if (seen.what == Watched::connection) {
            Connection &connection = connections[size_t(seen.index)];
            if (connection.fd != polled[at].fd || connection.state == Connection::State::free) {
                continue;
            }
            // A request in flight's client is read as its bytes are written: a held one's has bytes to take only of
            // a kept-alive stream.
            const bool relays =
                (connection.state == Connection::State::reply || connection.state == Connection::State::held) &&
                connection.request >= 0;
            const bool replies = connection.state == Connection::State::reply || relays;
            if (!replies || (relays && (events & ~POLLOUT) != 0)) {
                // Dispatch immediately when this poll has filled the command group.
                if (filling && events == POLLIN && making[0] + line.count >= table.makers[0].at_once &&
                    (connection.state == Connection::State::head || connection.state == Connection::State::body)) {
                    continue;
                }
                readable(connection, now);
            } else if ((events & POLLOUT) != 0) {
                flush(connection, now);
            } else {
                drop(connection, Event::client_gone);
            }
            continue;
        }
        if (seen.what == Watched::probe) {
            if (probes[size_t(seen.index)].fd == polled[at].fd) {
                probe_step(size_t(seen.index), now);
            }
            continue;
        }
        if (seen.what == Watched::word) {
            if (words[size_t(seen.index)].fd == polled[at].fd) {
                word_turn(size_t(seen.index), true, now);
            }
            continue;
        }
        Request &request = requests[size_t(seen.index)];
        if (seen.what == Watched::input && request.state == Request::State::making && request.ids_fd == polled[at].fd) {
            feed(request, now);
        } else if (seen.what == Watched::tower && request.tower_fd == polled[at].fd) {
            if (request.state == Request::State::imaging) {
                image_turn(request, now);
            } else if (request.state == Request::State::making && request.ids_fd >= 0) {
                relay_spans(request, now);
            }
        } else if (seen.what == Watched::output && request.state == Request::State::making &&
                   request.told_fd == polled[at].fd) {
            (void)hear(request.told_fd, request.said);
            heard(request, now);
        } else if (seen.what == Watched::error && request.state == Request::State::making &&
                   request.erred_fd == polled[at].fd) {
            (void)hear(request.erred_fd, request.erred);
        } else if (seen.what == Watched::decode && request.decode_fd == polled[at].fd) {
            if (request.state == Request::State::connecting) {
                connected(request, now);
            } else if (request.state == Request::State::sending) {
                forward(request, now);
            } else if (request.state == Request::State::relaying) {
                relay(request, now);
            }
        }
    }
    for (Request &request : requests) {
        if (request.state == Request::State::making && request.told_fd < 0) {
            reap(request, now);
        }
        if (request.state == Request::State::stopping) {
            (void)end_stopping(request, false);
        }
    }
    deadlines(now);
    // A room whose use just ended is asked in this turn, on the connection that stands.
    for (size_t at = 0; at < words.size(); ++at) {
        if (words[at].fd >= 0) {
            word_turn(at, false, now);
        }
    }
    place_waiting(now);
}

// Ends every request in flight and every connection: a 503 in one write that does not wait where no byte of a
// response is out. No maker's command outlives it: one told to stop is killed with the others.
void Dsv41Front::Loop::stop_all() {
    const uint64_t now = now_ns();
    for (Connection &connection : connections) {
        if (connection.state == Connection::State::free) {
            continue;
        }
        Request *const request = connection.request >= 0 ? &requests[size_t(connection.request)] : nullptr;
        const bool told_nothing = request && !request->labelled && !request->committed;
        // A kept-alive stream is told in its stream, in the same one write.
        if (request && !request->labelled && request->committed) {
            end_in_stream(*request, Event::stopping, 0, {}, {}, {}, now);
        } else if (request) {
            release(*request);
        }
        if (told_nothing) {
            answer(connection, Event::stopping, {}, {}, true, now);
        }
        if (connection.state != Connection::State::free) {
            close_connection(connection);
        }
    }
    for (Request &request : requests) {
        if (request.state == Request::State::stopping) {
            (void)end_stopping(request, true);
        }
    }
}

Dsv41Front::Dsv41Front(const Dsv41FrontRules &rules) : loop_(std::make_unique<Loop>(rules)) {}

Dsv41Front::~Dsv41Front() = default;

void Dsv41Front::listen_on(int fd) {
    rlimit files{};
    // A request holds three of its maker's pipes at most, six while they are made, or its decode server's
    // connection, and with a tower row its connection to the tower's server beside them; a decode server holds
    // its probe's socket and its rooms' word's.
    const size_t decodes = loop_->table.decodes.size();
    const size_t towers = loop_->table.tower.at.empty() ? 0 : loop_->limits.queue;
    const rlim_t needed = rlim_t(loop_->limits.connections + 3 * loop_->limits.queue + towers + 2 * decodes + 12);
    if (getrlimit(RLIMIT_NOFILE, &files) != 0 || files.rlim_cur < needed) {
        throw std::invalid_argument("dsv41 front: the process may not open the " + std::to_string(needed) +
                                    " descriptors its limits connections and queue and its " + std::to_string(decodes) +
                                    " decode rows need");
    }
    if (!held(fd)) {
        throw std::invalid_argument("dsv41 front: the listener refuses to be held");
    }
    loop_->listener = fd;
}

void Dsv41Front::turn(int wait_ms) {
    loop_->turn(wait_ms);
}

void Dsv41Front::run() {
    while (!loop_->stopping.load()) {
        loop_->turn(1000);
    }
    loop_->stop_all();
}

void Dsv41Front::stop() {
    loop_->stopping.store(true);
    const char byte = 0;
    if (write(loop_->wake[1], &byte, 1) < 0) {
        return;
    }
}

Dsv41FrontCounts Dsv41Front::counts() const {
    return loop_->counts;
}

size_t Dsv41Front::record_bytes_left() const {
    size_t left = 0;
    const auto count = [&](const void *bytes, size_t size) {
        const char *const at = (const char *)bytes;
        left += size - size_t(std::count(at, at + size, '\0'));
    };
    for (Request &request : loop_->requests) {
        if (request.state != Request::State::free) {
            continue;
        }
        size_t arena_bytes = 0;
        request.arena.reset();
        const char *const arena = request.arena.rest(arena_bytes);
        count(arena, arena_bytes);
        count(request.body.data(), request.body.size());
        count(request.prompt.data(), request.prompt.size());
        count(request.stops.data(), request.stops.size());
        count(request.ids.data(), request.ids.size() * sizeof(int32_t));
        count(request.prefix_hash.data(), request.prefix_hash.size() * sizeof(uint64_t));
        count(request.forward.data(), request.forward.size());
        count(request.said.line.data(), request.said.line.size());
        count(request.erred.line.data(), request.erred.line.size());
        count(request.out.data(), request.out.size());
        count(request.told.data(), request.told.size() * sizeof(Dsv41TowerTold));
        count(request.relay.data(), request.relay.size());
    }
    return left;
}

// tt-lab dsv41-front.

namespace {

std::string file_text(const std::string &path, const char *what) {
    std::ifstream file(path, std::ios::binary);
    std::ostringstream text;
    text << file.rdbuf();
    if (!file) {
        throw std::invalid_argument(std::string("dsv41 front: ") + what + " " + path + " cannot be read");
    }
    return text.str();
}

// The accepted tokens' hashes: every line is 64 hex digits in lower case, as the decode servers read their file.
std::vector<Dsv41TokenHash> accepted_hashes(const std::string &path) {
    constexpr std::string_view hex = "0123456789abcdef";
    std::vector<Dsv41TokenHash> hashes;
    std::istringstream in(file_text(path, "the accepted tokens' file"));
    size_t line = 0;
    for (std::string text; std::getline(in, text);) {
        ++line;
        Dsv41TokenHash hash{};
        if (text.size() != 2 * sizeof(hash.bytes) || text.find_first_not_of(hex) != std::string::npos) {
            throw std::invalid_argument("dsv41 front: line " + std::to_string(line) +
                                        " of the accepted tokens' file is not 64 hex digits in lower case and "
                                        "nothing else");
        }
        for (size_t i = 0; i < text.size(); ++i) {
            hash.bytes[i / 2] = (unsigned char)(size_t(hash.bytes[i / 2]) << 4 | hex.find(text[i]));
        }
        hashes.push_back(hash);
    }
    return hashes;
}

int bound_listener(const sockaddr_in &at, uint16_t &port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    sockaddr_in bound{};
    socklen_t size = sizeof(bound);
    if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on)) != 0 ||
        bind(fd, (const sockaddr *)&at, sizeof(at)) != 0 || listen(fd, 1024) != 0 ||
        getsockname(fd, (sockaddr *)&bound, &size) != 0) {
        throw std::invalid_argument(std::string("dsv41 front: no socket listens on 127.0.0.1:") +
                                    std::to_string(ntohs(at.sin_port)) + ": " + std::strerror(errno));
    }
    port = ntohs(bound.sin_port);
    return fd;
}

// The front a signal stops: set while its main holds a Stopped, and none before or behind.
std::atomic<Dsv41Front *> running{nullptr};

void on_signal(int) {
    if (Dsv41Front *const front = running.load()) {
        front->stop();
    }
}

// SIGINT and SIGTERM stop `front` from here to this object's end, where the handlers that stood before are back:
// a signal behind it meets no front that is gone.
struct Stopped {
    explicit Stopped(Dsv41Front &front) {
        running = &front;
        struct sigaction action{};
        action.sa_handler = on_signal;
        sigaction(SIGINT, &action, &before[0]);
        sigaction(SIGTERM, &action, &before[1]);
    }
    ~Stopped() {
        sigaction(SIGINT, &before[0], nullptr);
        sigaction(SIGTERM, &before[1], nullptr);
        running = nullptr;
    }
    Stopped(const Stopped &) = delete;
    Stopped &operator=(const Stopped &) = delete;

    struct sigaction before[2];
};

} // namespace

int dsv41_front_main(int argc, char **argv, const Dsv41FrontHandoff &handoff) {
    const bool check = argc == 5 && std::string_view(argv[4]) == "--check";
    if ((argc != 4 && !check) || std::string_view(argv[2]) != "--table") {
        std::fprintf(stderr,
                     "usage: %s dsv41-front --table FILE [--check]\n"
                     "The serving front: clients' chat completions requests on the table's listener, each given a\n"
                     "state by a maker's command, a room at a decode server and that server's reply. FILE is a row a\n"
                     "line, every field NAME=VALUE and none with a default but a stream's keep-alive's two limits:\n"
                     "  front listen=127.0.0.1:PORT tokenizer=FILE model=NAME tokens=FILE capability=N end_token=N\n"
                     "  limit NAME=VALUE\n"
                     "  decode NAME http=127.0.0.1:PORT arrive=127.0.0.1:PORT secret=FILE handoff_limits=FILE\n"
                     "         rooms=NONCE[,NONCE...] [turns=NONCE[:NONCE...][,NONCE[:NONCE...]...]]\n"
                     "  maker NAME kind=KIND ids=LEAST:MOST at_once=N run=FILE [images=1] [first=N] [arg=WORD ...]\n"
                     "  tower at=127.0.0.1:PORT images=N source_bytes=N wait_ms=N\n"
                     "tokens: the SHA-256 of each accepted bearer token, a line each of 64 hex digits, the decode\n"
                     "servers' own file: no key's value is read. capability and end_token: the decode servers'\n"
                     "device's word and end token. A maker's command is run as\n"
                     "`FILE WORD... NONCE ARRIVE SECRET_FILE LIMITS_FILE COUNT` with the prompt's COUNT ids on its\n"
                     "standard input (32-bit little-endian words) and ends 0 once the state is attached under NONCE.\n"
                     "It ends 67, `ids_short GOT of COUNT` its last line and no device touched, when its input ends\n"
                     "at another count: a request cut while its ids are fed ends the input early. Exit status 64\n"
                     "(the ids are outside what a launch reaches, no device touched) fails its request 400\n"
                     "prompt_bound, 65 (its box is held, nothing launched) 429 maker_held, 68 (the prompt's content\n"
                     "passes a bound of its device) 400 maker_capacity, 69 (more of the prompt is past what its\n"
                     "maker holds than it makes for one request, nothing launched) 429 prompt_cold, any other 429\n"
                     "maker_failed. A request whose prompt continues a state the front saw made is its maker's;\n"
                     "any other goes to the makers in an order of its conversation's own, by the makers' names: the\n"
                     "same at every front that names its pipelines' makers alike, whatever the tables' order. A\n"
                     "request of text whose command ends 65 or 69, or fails (any other status but 67, not a signal),\n"
                     "is passed to the next maker in that order whose range holds its ids: it is 429 once none is\n"
                     "left and one ended 65, 429 where one failed, 429 prompt_cold when every one ended 69, and\n"
                     "429 where the next has no command to spare. A maker with first=N is asked before\n"
                     "the others by a prompt of text of N ids or fewer and behind them by a longer one, whose\n"
                     "state there is not gone on from.\n"
                     "A row `turn ids=LEAST:MOST`, once at most: a prompt of text within the range that continues\n"
                     "no state the front marks is sent to its decode server with no maker's state, as a turn\n"
                     "(X-Dsv41-Turn: 1; dsv41-serve --turn-most), its response labelled decode_turn, where the\n"
                     "rooms it runs in are free and keep no state; where none are, the request is its maker's at\n"
                     "once. A decode row's turns names them, a list for each block of its Galaxy: the rooms of the\n"
                     "block's places' chips in the places' order, from its first. A turn of n ids has its home\n"
                     "in the room where the state a maker gives it ends, its request there, and books the\n"
                     "list whole; the others are its own until its response is told and free again by the decode\n"
                     "server's word. A server that\n"
                     "seats no turn of it answers 503 turn_unseated: the request is then its maker's, in the room\n"
                     "it holds, as with no turn row; where no maker has a command to spare it waits in the line.\n"
                     "A maker whose maker_fails commands in a row end maker_failed (67 apart) is held\n"
                     "down maker_down_ms: it then takes a request only where no other maker can. The log's line holds "
                     "the status and the last line of\n"
                     "the command's output and of its standard error, each within maker_line_bytes and of a to z,\n"
                     "digits and `_ .:-` alone, and a relayed request's line its command's output's the same way.\n"
                     "make_ms bounds a command twice: past it the request is 429\n"
                     "make_deadline and the command is told to stop by its three pipes' close, and it keeps its\n"
                     "maker's slot and its room until it has ended; make_ms behind the close it is killed with its\n"
                     "process group (maker_killed in the log and the counts). A request whose client goes ends its\n"
                     "command the same way. Every address is 127.0.0.1: another host is a forwarded loopback\n"
                     "port. A decode server is given requests while it is up: down at the start, probed by GET\n"
                     "/health every probe_ms (probe_wait_ms a probe), up on a 200, down on any other end and on a\n"
                     "request's connection it does not take or closes before a status line; a line of the log a\n"
                     "change. The front's own GET /health (and GET /tt-liveness, the same) is 200 while one is\n"
                     "up and 503 no_decode while none is. Quarantine of every maker also makes health\n"
                     "503 no_maker until a fresh front is ready.\n"
                     "A room is booked only once its decode server said it is free: the front asks the\n"
                     "server's receiver at arrive, under the row's secret and handoff_limits, at its start and behind\n"
                     "each use of a room, and a receiver that does not answer is asked again probe_ms on. --check: a\n"
                     "start to its listener bound and no further, so every refusal of one (the table's rows and\n"
                     "limits, the tokenizer, the accepted tokens, a decode row's secret and hand-off limits, a\n"
                     "maker's command, the listener's address, the descriptors the limits need) by its name and\n"
                     "exit status 1, or a line and 0; no decode server is asked and no command is run.\n"
                     "The tower row, one at most, serves image input: a chat request's image blocks, images of them\n"
                     "and source_bytes of their base64 at most, are asked at the image tower's server (tt-lab\n"
                     "dsv41-tower-serve) as written, wait_ms at most, and each image's span is image words among the\n"
                     "prompt's ids. The request is made by a maker that says images=1: DSV41_IMAGES=N is in its\n"
                     "environment and the spans, a header and its rows each, follow the ids on its standard input.\n"
                     "The capability word then has the decode servers' bit for prompts with images. An image that\n"
                     "is refused is a 400 by its error's name (image_webp, image_gif, image_url, image_base64,\n"
                     "image_format, image_unsupported, image_corrupt, image_too_large). With no tower row an image\n"
                     "block is refused as image_input, and nothing of a text request changes.\n"
                     "A stream's keep-alive: keepalive_ms (not set, 0: none) and keepalive_every_ms (not set,\n"
                     "15000). A request with \"stream\": true and no byte of its response keepalive_ms behind its\n"
                     "first maker's start (a turn's send; not at the tower or in the line for a seat) is sent the\n"
                     "front's own 200 head and an SSE comment `: keep-alive`, then another each keepalive_every_ms\n"
                     "until its decode server's body; from that head on, what was a 429 or any other status is an\n"
                     "SSE error event and the stream's end (failed_in_stream). The limits:",
                     argv[0]);
        for (size_t i = 0; i < dsv41_front_limit_count(); ++i) {
            std::fprintf(stderr, " %s", dsv41_front_limit_name(i));
        }
        std::fprintf(stderr, ".\nKinds:");
        for (const std::string_view kind : dsv41_front_kinds) {
            std::fprintf(stderr, " %.*s", int(kind.size()), kind.data());
        }
        std::fprintf(stderr, ".\n");
        return 2;
    }
    try {
        const Dsv41FrontTable table = dsv41_front_table(file_text(argv[3], "the table"));
        const Dsv41Tokenizer tokenizer(table.tokenizer);
        const std::vector<Dsv41TokenHash> accepted = accepted_hashes(table.tokens);
        std::signal(SIGPIPE, SIG_IGN);
        // Started with SIGCHLD ignored, no maker's command could be waited for.
        std::signal(SIGCHLD, SIG_DFL);
        Dsv41Front front({&table, &tokenizer, accepted.data(), accepted.size(), STDERR_FILENO, handoff});
        uint16_t port = 0;
        const int listener = bound_listener(dsv41_front_loopback(table.listen), port);
        front.listen_on(listener);
        if (check) {
            close(listener);
            std::printf("dsv41-front: the table is taken: 127.0.0.1:%u, %zu decode servers, %zu makers, a queue of "
                        "%zu; nothing was started\n",
                        unsigned(port), table.decodes.size(), table.makers.size(), table.limits.queue);
            return 0;
        }
        const Stopped stopped(front);
        std::printf("dsv41-front: listening on 127.0.0.1:%u, %zu decode servers, %zu makers, a queue of %zu\n",
                    unsigned(port), table.decodes.size(), table.makers.size(), table.limits.queue);
        std::fflush(stdout);
        front.run();
        close(listener);
        const Dsv41FrontCounts counts = front.counts();
        for (size_t event = 0; event < dsv41_front_events; ++event) {
            if (counts.events[event] != 0) {
                std::printf("dsv41-front: %s %zu\n", dsv41_front_event_name(Dsv41FrontEvent(event)),
                            counts.events[event]);
            }
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

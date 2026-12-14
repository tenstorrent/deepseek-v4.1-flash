// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The DeepSeek V4.1 serving front: one endpoint that takes many clients' chat
// completions requests, holds them in a bounded line, has a state made for each prompt, has it handed to a decode
// server that has a room for it, forwards the request there and relays the reply. It opens no device and holds no
// state byte: a maker's command makes a state and sends it over the hand-off (dsv41_handoff.h) by itself, and the
// front books who makes and which room is taken. Every address in its table is 127.0.0.1: another host is reached
// through a forwarded loopback port.

#pragma once

#include "serve/dsv41_handoff.h"
#include "serve/dsv41_serve.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <netinet/in.h>

// The front's bounds: none but a stream's keep-alive's two has a default, and the table refuses one it does not set,
// by its name.
struct Dsv41FrontLimits {
    size_t connections; // Client sockets at once: one more is closed as it is taken.
    size_t queue;       // Requests the front holds in all, waiting, making or at a decode server: one more is a 429.
    Dsv41HttpLimits http;
    Dsv41ChatLimits chat;
    size_t prompt_bytes;     // A rendered prompt.
    size_t prompt_tokens;    // Its ids.
    size_t piece_bytes;      // The longest unbroken run of a prompt the tokenizer's scratch takes.
    size_t stop_bytes;       // A stop string.
    size_t out_bytes;        // A reply's bytes read from a decode server that the client has not taken.
    uint32_t idle_ms;        // A connection without a byte of a request.
    uint32_t head_ms;        // From a head's first byte to its blank line.
    uint32_t body_ms;        // From the head to the body's last byte.
    uint32_t seat_ms;        // From the body to a maker and a room.
    uint32_t make_ms;        // A maker's command, the state's send within it; again, one told to stop before its kill.
    size_t maker_line_bytes; // The last line of a maker's output, and of a failed one's standard error, the log keeps.
    uint32_t maker_fails;    // A maker's commands failed in a row (maker_failed) that hold it down.
    uint32_t maker_down_ms;  // A maker held down takes a request only where no other maker can, this long.
    uint32_t reply_ms;       // From the request's forward to the decode server's last byte.
    uint32_t write_ms;       // A response's bytes waiting on a client that takes none.
    uint32_t linger_ms;      // After a response that closes: the client's bytes are discarded this long at most.
    uint32_t retry_after_s;  // What a 429 and a 503 tell the client to wait.
    uint32_t probe_ms;       // From a decode server's health probe's end to its next one's start.
    uint32_t probe_wait_ms;  // A probe, from its connect to its response's status line.
    // What a command counts for in its maker's line beside the rows it makes: a make's fixed time, in rows.
    uint32_t maker_make_rows;
    // The time in which the work a maker's commands ended with comes to count half.
    uint32_t maker_recent_ms;
    // A stream's keep-alive (Dsv41Front's): from a stream's first hand-off to a maker (or a turn's to its decode
    // server) to the front's own head and first SSE comment where no byte of its response is out, 0 (not set) none;
    // and from each comment to the next, 15000 not set.
    uint32_t keepalive_ms;
    uint32_t keepalive_every_ms;
    // From a request's first maker's command to a maker of taken=1's `npf_ask taken`: past it, untaken, the request
    // is a 429 admit_deadline and its command told to stop (10000 not set; 0, none).
    uint32_t admit_ms;
};

// A decode server: `dsv41-serve` behind two loopback ports, its HTTP and its arriving states', and the rooms its
// states table names, a nonce each, in decimal as its `@handoff:NONCE` entries write them. Its arriving states'
// receiver is also who says that a room is free: the front asks it there, as a sender of the hand-off's that
// sends no state (RELEASE and FREED), under the row's secret and limits. The limits' `states` is the rooms asked
// at once. `turns`: the rooms of the row a turn runs in (the turn row), a list for each of its Galaxy's blocks: the
// rooms of the block's places' chips in the places' order, from its first. A turn's home is the room where the
// state a maker gives its ids ends (dsv41_front.cpp's turn_home), where the device seats that state and the reply
// runs on: its request goes there, and it is asked where the rooms it
// books (the list whole, dsv41_front.cpp's turn_rooms) are free. None: no turn is asked of this server.
struct Dsv41FrontDecode {
    std::string name, http, arrive, secret, handoff_limits;
    std::vector<std::string> rooms;
    std::vector<std::vector<std::string>> turns = {};
};
// The ids of a turn that one room's chip runs: a chip's rows of a verify.
constexpr size_t dsv41_front_turn_room_ids = 8;

// A maker: a command that makes the state of a prompt of `least` to `most` ids and sends it. It is run as
// `run args... NONCE ARRIVE SECRET_FILE LIMITS_FILE COUNT`, the prompt's COUNT ids on its standard input as 32-bit
// little-endian words to the input's end, and ends 0 once the receiver at ARRIVE has attached the state under NONCE.
// Its environment is the front's and DSV41_TENANT (dsv41_front_tenant): the request's tenant as 16 hex digits, the
// first 8 bytes of the key its decode server's prefix index goes by (dsv41_tenant_key: the bearer token's hash and
// the body's `user`), least byte first as a number. Two requests have one word exactly when they are one tenant's,
// but for a chance of 2^-64 a pair: a maker that keeps rows between requests shares them within a word alone. The
// word is no token and opens nothing; a maker that keeps nothing ignores it.
// An input that ends at another count than COUNT is refused before a device is touched, exit 67 with the last line
// `ids_short GOT of COUNT`: a request cut while its ids are fed ends the input early and cleanly, and behind ssh a
// far command cannot tell that from a shorter prompt's end. Any other end than 0 is its failure, and its exit status
// is all of it a client is told by: 64, the ids are outside what a launch reaches and no device was touched (400
// prompt_bound); 65, its box is held or locked and nothing was launched (429 maker_held); 68, the prompt's content
// passes a bound of its device and no other maker would make it (400 maker_capacity); 69, more of the prompt is
// past what the maker holds of its conversation than it makes for one request, and nothing was launched (429
// prompt_cold, which every front of the fleet would answer alike and another server may make:
// the conversation grows to it a turn at a time); every other, a launch
// that began and did not end right (66) and 67 among them, 429 maker_failed. Its
// words are the operator's: the last line of its standard output and of its standard error that is not empty goes
// in the log's line of the failure, when it is within maker_line_bytes and of `a` to `z`, digits and `_ .:-` alone:
// names and numbers, which its writer keeps free of a prompt's ids. A command that ends 0 has its output's last
// line in the log's line of its request, kept the same way: its counts and times. A word `held` in that line with
// a number behind it (`held N`) is the prompt's tokens the maker's cache held: the front says them to the decode
// server, whose usage reports them as cached_tokens. `kind` is what a response's X-Dsv41-Prefill says made its
// state.
// A command whose request ends before it does (make_ms, the client gone) is told to stop by the close of the
// front's ends of its three pipes, its two outputs' no later than its ids', and is not killed: it ends by itself,
// a launch in flight waited out, and writes nothing more. It keeps its maker's slot and its room until it has
// ended. One that has not ended make_ms behind the close is killed with its process group (maker_killed).
// A maker that takes images (`images=1`) is given a prompt with images: each span position's id among the ids is
// an image word (dsv41_image_wire.h), DSV41_IMAGES=N (dsv41_front_images) in its environment says the prompt's
// images, and behind the COUNT ids its standard input brings each image's span in the prompt's order, a
// Dsv41ImageSpan and its rows. A prompt with no image is given as to any maker, with no such word.
// A maker's name is its pipeline's at every front of a fleet. A request whose prompt continues a state its front
// marks is its maker's, where that state is. Any other is given to the maker with the least work of this front's
// (dsv41_front_maker_load): the rows its commands that run have to make and those its commands made of late, a
// maker_make_rows a command beside them. Makers within one command's maker_make_rows of the least are equals, and
// of equals the first in the order of their names' weights for the request's conversation
// (dsv41_front_maker_weight) takes it. That is a conversation's first turn, where no maker holds a state of it.
// A later turn of text that the front marks no state of (its prompt holds a reply before its last turn: another
// front made its state, or this one before a start) is asked of every maker that takes it until one holds its
// conversation: each is run with DSV41_COLD_ROWS=N (dsv41_front_cold_rows) in its environment, the rows of the
// prompt past the turn before's and dsv41_front_held_slack, and ends 69 with nothing made where more of the
// prompt's rows than N are past what it holds. The last asked is the maker with the least work, of equals the
// conversation's last, and the others are asked before it in the conversation's order: so every front finds a
// conversation's state at the maker that holds it, whichever front gave it there, for a command that ends 69 a
// maker asked before it. With every one's ended 69 (or failed, none held) no maker holds the conversation within
// its bound: the request is run plainly by the maker that reported the most tokens held on its 69 (tie-broken by
// least work then conversation order), or by the maker with the least work when none reported any held; where any
// maker ended 65 (held) it may still hold the conversation, so the bound is kept and the request ends 429
// maker_held instead of spilling cold. A maker that keeps nothing ignores the word.
// A request of text whose command ends 65 or 69, nothing
// made, is passed on in that order, in the same room, to each maker whose range holds its ids once: another may
// have room for it, or may hold its conversation where the front marks none -- except a request whose marked maker
// itself ends 65, which ends 429 maker_held rather than spilling its warm conversation onto a cold maker (a marked
// maker that fails, down or restarting, still passes the request on). With none left it is 429 maker_held
// where a command ended 65 and 429 prompt_cold where every one ended 69; a next maker with no command to spare is
// not waited for, a 429. An image request's spans went to the command that ended, so it fails by that end at once.
// `first` (a row's first=N; 0: none): a maker that is quicker at short prompts. A prompt of text of N ids or fewer
// asks the makers with such a bound before the others, and a longer one asks them only where no other has a
// command to spare, whatever state of it the front marks there: a conversation that outgrows the bound is made
// again by the others. A request with images asks a maker that takes them, whatever its first.
struct Dsv41FrontMaker {
    std::string name, kind, run;
    std::vector<std::string> args;
    size_t least, most, at_once;
    bool images;
    size_t first;
    // taken=1: its command is run with DSV41_TAKEN=1 and says `npf_ask taken` once its server's run takes the
    // request into its work (a server that tells so, tt_npf_serve.cpp's NPFT): a stream's keep-alive counts from
    // there, not from `npf_ask sent`, and a request no such maker took in admit_ms is a 429 admit_deadline.
    bool taken = false;
};

// The image tower's server (dsv41_tower_serve.h), which a table with a tower row serves image input by: a chat
// request's image blocks are asked there as the request wrote them, and its prompt's ids hold each image's span.
// No row: an image block is refused as it was (image_input).
struct Dsv41FrontTower {
    std::string at;      // Empty: the table has no tower row.
    size_t images;       // A request's image blocks.
    size_t source_bytes; // Their base64 in all, the server's own bound at most.
    uint32_t wait_ms;    // From a request's body to its images' spans told.
};

// A turn row: a prompt of text of `least` to `most` ids that continues no state the front marks has no state made
// by a maker where the rooms it runs in (a decode row's turns) are free and keep no state; where none are, it is its
// maker's as with no turn row. The rooms beside its home are the request's until its response is told, and then
// owed their decode server's word. Its request is sent to its decode server at once with X-Dsv41-Turn: 1 beside its
// room, and the server
// makes the room's state from the prompt alone (dsv41-serve's --turn-most). A server that seats no turn of it
// answers 503 turn_unseated with nothing made: the request is then given, in the room it holds, to the maker it
// would have had with no turn row (where none has a command to spare it waits in the line again, as a request with
// no turn row does), once a request. Its
// response's X-Dsv41-Prefill says dsv41_front_turn_kind. No row (`most` 0): no request is a turn.
struct Dsv41FrontTurn {
    size_t least, most;
};
inline constexpr std::string_view dsv41_front_turn_kind = "decode_turn";

struct Dsv41FrontTable {
    std::string listen, tokenizer, model, tokens;
    uint32_t capability; // The decode servers' device's word, of Dsv41Can: what the field map refuses by.
    int32_t end_token;   // Their device's end token.
    Dsv41FrontLimits limits;
    std::vector<Dsv41FrontDecode> decodes;
    std::vector<Dsv41FrontMaker> makers;
    Dsv41FrontTower tower;
    Dsv41FrontTurn turn;
};

// The name of a maker's tenant's word in its environment, and of its prompt's images' count.
inline constexpr std::string_view dsv41_front_tenant = "DSV41_TENANT";
inline constexpr std::string_view dsv41_front_images = "DSV41_IMAGES";
// A maker of taken=1's word in its command's environment (DSV41_TAKEN=1).
inline constexpr std::string_view dsv41_front_taken = "DSV41_TAKEN";
// The name of a later turn's bound on its cold rows in a maker's environment, and what the bound gives a maker's
// state of the turn before over that turn's prompt: its state ends a few positions before its prompt does.
inline constexpr std::string_view dsv41_front_cold_rows = "DSV41_COLD_ROWS";
inline constexpr size_t dsv41_front_held_slack = 64;

// What the chat template lays behind a prompt's first user turn, one id of the tokenizer's: the ids before it are
// a conversation's own in every turn of it, its system message and its first user turn.
inline constexpr std::string_view dsv41_front_turn_text = "<｜Assistant｜>";
// A conversation's word, the same at every front: of its tenant's word and its prompt's ids before the first `turn`
// (the id of dsv41_front_turn_text), an image's span words among them. A prompt with no such id, a completions
// prompt of its client's own lay, is a conversation by itself, whole.
uint64_t dsv41_front_conversation(uint64_t tenant, const int32_t *ids, size_t count, int32_t turn);
// The weight of the maker `name` for a conversation: the makers in the order of their weights, the highest first,
// are an order of the conversation's own (rendezvous hashing). Conversations spread evenly over the makers'
// first places, and a maker that leaves a table moves only the conversations it was first for, each to its next.
uint64_t dsv41_front_maker_weight(uint64_t conversation, std::string_view name);
// The work a front counts a maker for `elapsed_ns` after it counted `rows` of commands that ended, with the rows of
// the commands that run: the ended ones' halve every `half_ns`.
uint64_t dsv41_front_maker_load(uint64_t running_rows, uint64_t rows, uint64_t elapsed_ns, uint64_t half_ns);
// The maker a request with no marked state is given, of `count` makers' loads and weights for its conversation: of
// those that `take` it and whose load is within `equal` of their least, the one of the most weight; -1: none
// takes.
int32_t dsv41_front_maker_choice(const uint64_t *loads, const uint64_t *weights, const uint8_t *takes, size_t count,
                                 uint64_t equal);

// The maker kinds a table may name.
inline constexpr std::string_view dsv41_front_kinds[] = {"prefill_galaxy", "premade"};

// Reads a table: a row a line, its first word the row's kind, then NAME=VALUE fields in any order; a line that is
// empty or begins with `#` is none.
//   front listen=127.0.0.1:PORT tokenizer=FILE model=NAME tokens=FILE capability=N end_token=N
//   limit NAME=VALUE                 (every limit of Dsv41FrontLimits once, by dsv41_front_limit_name; the two
//                                     of a stream's keep-alive at most once)
//   decode NAME http=127.0.0.1:PORT arrive=127.0.0.1:PORT secret=FILE handoff_limits=FILE rooms=NONCE[,NONCE...]
//   maker NAME kind=KIND ids=LEAST:MOST at_once=N run=FILE [images=1] [arg=WORD ...]
//   tower at=127.0.0.1:PORT images=N source_bytes=N wait_ms=N
// One front row, one decode row and one maker row at least; a tower row at most, and with one a maker that takes
// images. Throws std::invalid_argument, naming the line and the
// field, on a row or a field it does not know, one given twice, one missing, a value out of its range, an address
// that is not 127.0.0.1's, a room's nonce not written as its number's digits alone and more than 64 arg fields.
Dsv41FrontTable dsv41_front_table(std::string_view text);
size_t dsv41_front_limit_count();
const char *dsv41_front_limit_name(size_t index);

// `address` as a socket's: 127.0.0.1:PORT and no other host. Throws std::invalid_argument.
sockaddr_in dsv41_front_loopback(const std::string &address);

// What the front counts, by name. A log line is "dsv41-front: connection N: NAME", "dsv41-front: request N: ..." or
// "dsv41-front: NAME": numbers, the table's own names and times, and no byte a client sent.
enum class Dsv41FrontEvent : uint8_t {
    connection,
    connection_limit,
    served, // A 200 of the front's own: the models, the health with a decode server up, the metrics, a render.
    // A decode server's response relayed whole, whatever its status. A response is whole at its framing's last
    // byte: its server's close behind that is not waited for.
    relayed,
    // A decode server's response that ended before its framing's end (its Content-Length's bytes, a chunked body's
    // last chunk) or by a failure of its connection: relayed as far as it came and not counted `relayed`. Its
    // server is probed at once.
    decode_cut,
    // A relayed response that is a decode server's refusal, counted beside `relayed` by its status; the request's
    // line adds the server's error code.
    decode_refused,     // A 4xx but 429.
    decode_full,        // 429.
    decode_error,       // A 5xx but 503.
    decode_unavailable, // 503.
    head_refused,
    route_not_found,
    method_not_allowed,
    no_bearer,
    bearer_not_accepted,
    not_json_type,
    front_queue_full,
    field_refused,    // By dsv41_chat_fields or dsv41_completion_fields; the line adds the refusal's code.
    messages_refused, // By dsv41_chat_load or dsv41_chat_render.
    prompt_refused,   // By the tokenizer or dsv41_prompt_ids, or a prompt longer than the front takes.
    form_refused,     // By dsv41_chat_lay_form: a form on an open reply, a schema beside a system message's own.
    prompt_bound,     // No maker's range holds the prompt's ids, or its maker's command ended 64.
    seat_deadline,
    make_deadline,
    maker_failed, // A maker's command ended by no status of its own but 0's, or could not be started.
    maker_held,   // A maker's command ended 65: its box is held, nothing was launched.
    // A maker's command ended 68: its device cannot make this prompt's state (a bound its content passes).
    maker_capacity,
    // Every maker's command ended 69: the prompt has more that none holds a state of than one request may bring.
    prompt_cold,
    maker_killed, // A command told to stop had not ended make_ms later. No response is its own.
    // A decode server's receiver took no connection of the front's, or closed one, with a room's word owed: its
    // rooms are asked again on the next, probe_ms on. No response is its own.
    rooms_silent,
    rooms_told,         // A receiver that was silent said a room's word.
    room_unknown,       // A decode server's receiver has no room under a nonce its row names: it is never booked.
    decode_unreachable, // No connection to the decode server's HTTP port.
    decode_closed,      // The decode server closed before a response's status line, or a request's bytes were taken.
    reply_deadline,
    write_deadline,
    idle_deadline,
    head_deadline,
    body_deadline,
    client_gone,
    bytes_past_body,
    stopping,
    decode_down, // A decode server that was up failed a probe or a request's connection. No response is its own.
    decode_up,   // A decode server that was down answered a probe 200.
    no_decode,   // GET /health with no decode server up: a 503.
    // An image of the request's is refused, by the tower's server or for its sources' bytes: a 400 whose code is
    // the image's error's name (dsv41_image_error_name), which the line adds.
    image_refused,
    tower_unreachable, // No connection to the tower's server.
    tower_closed,      // It closed, or answered what is no answer, before the request's spans were all taken.
    tower_deadline,    // The request's images were not told in the tower row's wait_ms: a 429.
    // A request's reply began as content where it might have called a tool (its decode server's content_begun): it
    // is asked once more with a JSON object's opening laid. No response is its own.
    asked_again,
    // A turn its decode server did not seat (turn_unseated): it is given to a maker. No response is its own.
    turn_passed,
    // An image request this front's makers cannot make: more image blocks than it takes, an image in a format, form
    // or size the tower does not take (image_ours), or its image maker's command ended 64. A 429 with a Retry-After,
    // so that a client with other servers sends it there.
    images_over,
    // A stream with no byte of its response out keepalive_ms behind its first hand-off: the front sent its own head
    // and its first keep-alive. No response is its own.
    kept_alive,
    // A stream the front kept alive that ended before its decode server's first byte of a 200's body: told by an
    // SSE error event and the body's end, not by a status. The line names the end, which is counted by its own
    // event too (make_deadline, a decode server's refusal by its status, ...).
    failed_in_stream,
    // A chat request whose messages hold what this front's model does not serve but another server may: a tool_choice
    // other than "auto", a tool's declaration or call the release's template cannot write, the release's own message
    // fields, an image where images are not served, more messages, tools or calls than the front takes, a prompt past
    // its buffers (chat_ours). A 429 with a Retry-After, so that a client with other servers sends it there; its line
    // names the chat error. A request no server would take (no JSON, no messages, a field of the wrong type, ...)
    // stays the 400 messages_refused, its line naming the error too.
    messages_over,
    // A request whose maker says when its server takes it (a maker row's taken=1) and that none took in admit_ms: a
    // 429 with a Retry-After, before any byte of a response (its keep-alive waits for the taking), so that a client
    // with other servers sends it there. Its line names the makers asked.
    admit_deadline,
    no_maker,    // GET /health while every maker is quarantined.
};
inline constexpr size_t dsv41_front_events = size_t(Dsv41FrontEvent::no_maker) + 1;
const char *dsv41_front_event_name(Dsv41FrontEvent event);

struct Dsv41FrontCounts {
    size_t events[dsv41_front_events];
    size_t in_flight;   // Request records in use, those of commands told to stop among them.
    size_t making;      // Makers' commands that run.
    size_t rooms_taken; // Rooms booked: from a maker's start to its request's end, or its command's if later.
    size_t rooms_free;  // Rooms their decode server said are free, and no request took since.
    size_t connections;
    size_t decodes_up; // Decode servers whose last probe was a 200 and that failed no request since.
};

// The hand-off's rules of a decode row's receiver for a sender of this build: its device's states' shape and its
// load's signature, under the limits and the secret of the row's two files. `secret` takes the secret's bytes,
// which the rules point at. Throws std::invalid_argument, naming it, on a file it cannot read.
using Dsv41FrontHandoff = std::function<Dsv41HandoffRules(
    const std::string &limits_file, const std::string &secret_file, std::vector<unsigned char> &secret)>;

struct Dsv41FrontRules {
    const Dsv41FrontTable *table;    // The two outlive the front.
    const Dsv41Tokenizer *tokenizer; // The table's.
    const Dsv41TokenHash *accepted;  // The SHA-256 of each accepted bearer token: the decode servers' own list.
    size_t accepted_count;
    int log_fd; // Where the log's lines go; -1: nowhere.
    Dsv41FrontHandoff handoff;
};

// GET /health, GET /v1/models and GET /metrics are the front's own. /health requires a reachable decoder and
// at least one maker outside quarantine. Ordinary capacity pressure leaves readiness unchanged.
// /metrics is in Prometheus' text format under vLLM's
// names: vllm:num_requests_running, the requests with a room, and vllm:num_requests_waiting, those held with none. A
// router's drain reads the two as every request taken and not answered. With a stream's keep-alive (below) the
// counts kept_alive and failed_in_stream follow them, as dsv41_front_kept_alive_total and
// dsv41_front_failed_in_stream_total.
// POST /v1/chat/completions and POST /v1/completions are
// requests. A request is held to the decode servers' field map and its prompt rendered and encoded by their code (a
// completions prompt's ids laid by dsv41_prompt_ids), so its ids are theirs; refused there, it is answered as a
// server answers it and nothing is made. One whose ids no maker's range holds is a 400 prompt_bound.
// POST /v1/chat/completions/render and POST /v1/completions/render, which a router that routes by a prompt's ids
// asks its workers, are the front's own too: a request of the route, authorized and held to the field map as one,
// answered with its ids as a decode server's render answers them (dsv41_render_response). It waits in no line, no
// maker's range bounds it and nothing is made; its response is whole in out_bytes, or a 400 render_too_long.
// A chat request with image blocks, where the table has a tower row, is first asked at the tower's server: its
// images' sources as written, which the front neither decodes nor keeps. Each image's placeholder among the
// prompt's ids becomes its span's image words (dsv41_image_wire.h), so the ids a maker, a room's mark and a decode
// server go by name the prompt with its images, and the span's positions count as the prompt's tokens. The spans'
// rows stay at the server until the request's maker runs and are then relayed onto its standard input behind the
// ids. An image the server refuses is a 400 by its error's name; a text request asks nothing there and waits on
// nothing of it.
// Then it waits in the line, in the order of its body's last byte, for a maker whose range holds its ids (of those
// with a command to spare, the one Dsv41FrontMaker says) and a room (the first decode server in the table's order
// with a free room): one that cannot be given both holds up none behind it. Its
// maker's command is run for that room's nonce; at its end 0 the request is sent to the room's decode server in a
// head of the front's own, with the client's bearer and no other header of the client's, its body as it came, and
// X-Dsv41-Room: NONCE: the server serves it from the state that arrived under the nonce, so requests of one prompt
// are made and served at once, a room each. Where the maker said what its cache held, X-Dsv41-Cached-Tokens: N
// follows, and the response's usage says N as its cached_tokens. X-Dsv41-Ids: N ends the head and the prompt's N
// ids, the ones its state was made from, follow the body as 32-bit words: the server takes them and encodes
// nothing. The server's response is relayed as its bytes
// come, with the header
// X-Dsv41-Prefill: KIND after its status line. A relayed response
// ends its client's connection. reply_ms runs to the server's last byte; behind it what the client has not taken
// waits under write_ms alone, which counts from when bytes begin to wait and from each that is taken.
//
// A chat request whose reply's first token tells content from a tool's call (dsv41_chat_tells_content: a JSON
// object asked with no reasoning beside tools the reply may call), and that has no image, is asked twice at most.
// Its forward says X-Dsv41-Again: 0, and no byte of its response is relayed before the response's status line: a
// 503 is read whole first, and one whose code is content_begun is not relayed at all. The front then gives the
// room back as at a use's end and admits the request again, its fields as dsv41_chat_as_content lays them: its
// ids end with the object's opening, a maker makes their state for another room behind the requests that wait,
// and its forward says X-Dsv41-Again: 1. That second response is the request's, whatever it is: its status, its
// stream and its usage, whose prompt_tokens count the opening and nothing of the first ask. The wait is the first
// ask's first tokens, until its reply is out of its preface (dsv41_preface_tokens at most); a request of any
// other kind is forwarded and relayed as without this. A client that leaves between the two asks ends the request
// as one that leaves at any time. The log has a line an ask again.
// The second ask waits for a seat as any request does, but that a seat_ms which ends while the room its first ask
// left is still owed its decode server's word, the server up and telling its rooms, begins again: that room is
// the request's own to come back.
//
// A room is free by its decode server's word alone. The front's own end of a use (its request's, or its command's
// if later) says only that the front offers no more under the room's nonce: the server may serve or read the
// room's state past the response's last byte, and an offer under a nonce it still holds is refused. So the front
// asks: at its start for every room, and behind each use for that room, a RELEASE to the server's receiver, which
// gives back a state that nothing serves or reads and answers FREED once the room holds none. Until then the room
// is booked for no request, and the next takes another; the log holds a line a room told free, with how long it
// was owed its word. A receiver that takes no connection, or closes one with a word owed, is asked again probe_ms
// on (rooms_silent); a nonce it has no room under is never booked (room_unknown).
//
// A decode server is given requests while it is up. Each is down at the start and is probed, one probe at a time:
// GET /health on its HTTP port, probe_wait_ms at most, the next probe_ms behind its end. A 200 is up; any other
// end is down, and so is a request's connection that the server does not take or closes before a status line. The
// log holds a line a change. With no server up a request waits in the line, to seat_ms.
//
// What a client may send again is said with Retry-After: 429 front_queue_full, maker_held, seat_deadline and
// tower_deadline (no room for the request now, and nothing made of it) and maker_failed, decode_unreachable,
// decode_closed, tower_unreachable, tower_closed, make_deadline and reply_deadline (a failure here that another
// server or a later send may not meet: a 429, which a client's provider does not count as the server's error); 503
// stopping and no_decode (this front serves none now). A failure
// behind a relayed byte ends the connection there. EOF or a byte on a connection whose request is in flight cancels the
// request, while its response is relayed too. A request that ends while its maker's command runs (so, or at make_ms)
// leaves its record in the queue's count, with the command's slot and its room, until the command, told to stop, has
// ended (Dsv41FrontMaker).
//
// A stream's keep-alive, where keepalive_ms is not 0: a request of either route whose body says "stream": true, and
// none of whose response is out keepalive_ms behind its first hand-off (its maker's command begun with its ids, a
// turn's request sent to its decode server; make_ms counts from each command's start, so from the first at the
// earliest), is committed to a 200 by the front. One at the tower's server or in the line for its first seat is never
// committed: what ends it there (tower_deadline, seat_deadline, images_over, prompt_bound, front_queue_full, ...) is
// the status it was. A maker behind the first, a turn passed on and a second ask go on with the first's count. It
// is sent the front's own head, a decode server's stream's but for the label (text/event-stream, chunked,
// Cache-Control: no-store, Connection: close; no X-Dsv41-Prefill, which a maker behind the first or a turn passed on
// may change), and a chunk of the SSE comment `: keep-alive`, then another each keepalive_every_ms until its
// response's first byte. A client that does not take them is bounded by write_ms. From then on nothing is told by a
// status. A decode server's 200 is relayed from its body's first byte on, its chunks as they come (the client's
// framing is the server's), behind a comment `: X-Dsv41-Prefill: KIND`. Its refusal, and every end of the request's
// before that body that a status would tell (make_deadline, maker_failed, seat_deadline, decode_closed, prompt_cold,
// stopping, ...), is an SSE event of the error object, its code the end's name and its type its status's, and the
// body's last chunk: failed_in_stream, and the end's own count. An ask again and a turn passed on go on as before,
// unseen by the client but for the keep-alives. Its first byte, which first_byte's seconds count, is the server's
// body's first and not the front's head. A stream with a byte of its response before keepalive_ms, and a request
// that is no stream, are relayed as with no keep-alive.
//
// One thread, the caller of turn(), owns everything. The caller ignores SIGPIPE and leaves SIGCHLD at its default:
// a maker's command is waited for. Nothing allocates after the constructor but what posix_spawn does for a maker's
// command (no operator new of the loop's).
class Dsv41Front {
  public:
    // Throws std::invalid_argument, naming it, on a rule it cannot keep, a decode row's secret or hand-off limits
    // that are not read and a maker's command that is no file the process may run.
    explicit Dsv41Front(const Dsv41FrontRules &rules);
    ~Dsv41Front();
    Dsv41Front(const Dsv41Front &) = delete;
    Dsv41Front &operator=(const Dsv41Front &) = delete;

    // Accepts from a listening socket, which the caller bound and closes after the front is gone. Throws
    // std::invalid_argument where the process may not open the descriptors the table's limits and decode rows need.
    void listen_on(int fd);
    // One pass of the loop: waits `wait_ms` at most.
    void turn(int wait_ms);
    // Turns until stop(), then ends every request in flight (503 stopping before its response's first byte), kills
    // every maker's command and closes every connection.
    void run();
    // From any thread or a signal handler.
    void stop();

    Dsv41FrontCounts counts() const;
    // The bytes that are not zero in the rooms of its free requests' records that a client's bytes reach: none,
    // each wiped at its request's end. Reads every room whole, on a front that is not turning: a test's check.
    size_t record_bytes_left() const;

  private:
    struct Loop;
    std::unique_ptr<Loop> loop_;
};

// tt-lab dsv41-front --table FILE: the front on its table's listener until SIGINT or SIGTERM. With --check behind
// FILE: a start to its listener bound, every refusal of one by its name, and then its end with nothing run.
int dsv41_front_main(int argc, char **argv, const Dsv41FrontHandoff &handoff);

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The DeepSeek V4.1 chat completions and completions server: what it takes of a
// request's body, and the loop from a socket to a stream over a device.

#pragma once

#include "serve/dsv41_chat.h"
#include "serve/dsv41_device.h"
#include "serve/dsv41_galaxy.h"
#include "serve/dsv41_grammar.h"
#include "serve/dsv41_http.h"
#include "serve/dsv41_prefix.h"
#include "serve/dsv41_tokenizer.h"
#include "common/json_scan.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <string_view>

// The stop strings of a request at most, as the OpenAI body bounds them.
inline constexpr size_t dsv41_request_stops = 4;

// Why a body is refused: a server answers with the status, the name and the field.
enum class Dsv41FieldError {
    none,
    json,                    // Not JSON: Dsv41Mapped says what and where.
    not_object,              // JSON that is no object.
    repeated_field,          // A field, or a member of one, twice: two readers could take either.
    unknown_field,           // A field, or a member of one, that the map does not know.
    missing_field,           // No model, no messages or prompt, or a member a field must have.
    field_type,              // A value of a JSON type the field does not take.
    field_value,             // A value outside the field's range or words.
    model_not_found,         // A model other than the one served.
    limit_mismatch,          // max_tokens and max_completion_tokens, unequal.
    effort_without_thinking, // A reasoning_effort that thinking disabled would leave unread.
    not_served,              // A value off its identity value that no device serves.
    not_covered,             // A value off its identity value that this server's device does not cover.
    too_many_stops,
    stop_too_long,
};
inline constexpr size_t dsv41_field_errors = 15;
const char *dsv41_field_error_name(Dsv41FieldError error);
const char *dsv41_field_error_code(Dsv41FieldError error);
int dsv41_field_error_status(Dsv41FieldError error);

// The field map's part of a server's startup.
struct Dsv41FieldRules {
    std::string_view model;    // The served name, at most 64 bytes: a body's model must be it, byte for byte.
    std::string_view end_text; // The end token's text, at most 64 bytes.
    uint32_t capability;       // The device's word, of Dsv41Can.
    int json_depth;            // Arrays and objects nested in a body: one more than Dsv41ChatLimits' for its messages.
    size_t stop_bytes;         // A stop string's bytes at most.
};

// The routes that take a body. One map reads both: a field is a row of it, taken by one rule on every route that
// has it.
enum class Dsv41Route : uint8_t {
    chat,        // POST /v1/chat/completions.
    completions, // POST /v1/completions.
};

// The field a route's prompt comes in, as a refusal of the prompt names it.
constexpr std::string_view dsv41_prompt_field(Dsv41Route route) {
    return route == Dsv41Route::chat ? "messages" : "prompt";
}

// What the server takes of a body. The views are of the body, but the stops, which are laid in the caller's room.
struct Dsv41ChatFields {
    std::string_view messages, tools; // The JSON of the two fields as written, for dsv41_chat_load; no tools: empty.
    std::string_view user;            // The end-customer id as written, between its quotes; none: empty.
    // A completions body's one prompt as written, for dsv41_prompt_ids: a JSON string or, with prompt_ids, a JSON
    // array of token ids.
    std::string_view prompt;
    bool prompt_ids;
    Dsv41Template variables;
    // Its seed holds when `seeded`, its max_tokens when `limited`; no stop token is laid, and no grammar.
    Dsv41Sampling sampling;
    bool seeded, limited;
    // With a response schema: one that does not compile, or holds a keyword the server does not enforce, refuses
    // the request. Without it such a keyword is counted, and a schema that does not compile holds the reply to a
    // JSON object.
    bool strict;
    // A declared tool's function is strict: a call block the reply opens under tool_choice auto is held to the
    // strict tools' schemas and the others' syntax (Dsv41GrammarAsk's tools). With none strict such a block is held
    // to no form and parsed at the reply's end.
    bool tools_strict;
    uint32_t needs;                              // The capabilities the fields need, all of them covered.
    std::string_view stops[dsv41_request_stops]; // The stop strings' bytes, for the server to find in the content.
    size_t stop_count;
    bool stream;
    // The reply holds no reasoning text, in a message or in a stream's chunks; its tokens are counted all the same.
    bool reasoning_excluded;
};

struct Dsv41Mapped {
    Dsv41FieldError error;
    std::string_view field;  // The field refused; unknown_field: its name as written, 64 bytes at most.
    std::string_view member; // The member of the field that is refused, as `field`; empty: the field itself.
    JsonChecked json;        // With the error json.
};

// Reads a chat completions body. A field the map does not know is refused by its name, and so is a field twice; a
// null is an absent field. Known and acted on: model (the served name, else model_not_found), messages and tools
// (their JSON, for dsv41_chat_load; a declaration's function.strict, a boolean, for the reply's form), stream,
// temperature (0 to 2), seed, max_tokens and max_completion_tokens (one
// limit, 1 or more), stop (a string or at most dsv41_request_stops of them, each of 1 to rules.stop_bytes bytes,
// laid in `stop_room`, which holds dsv41_request_stops times rules.stop_bytes), thinking
// ({"type": "enabled" or "disabled"}), chat_template_kwargs ({"enable_thinking": a boolean} or {"thinking": a
// boolean}: the same switch under the names other servers' clients write, so a body that writes it twice, by
// whichever two, is refused by the second's name), reasoning_effort (low, medium, high or max, the template's
// names; minimal as low and xhigh as max; none, which is the thinking switch off), reasoning (an aggregator's object:
// {"enabled": a boolean} the thinking switch, {"effort": a reasoning_effort}, {"exclude": a boolean} and, not acted
// on, {"max_tokens": 1 or more}; the switch and the effort are each written once a body, whichever fields write
// them, and an effort beside a switch that is off is effort_without_thinking by the name of the field that wrote
// it), include_reasoning (false, or reasoning's exclude true, either one whatever the other says: the reply's
// reasoning is counted in the usage and none of its text is in the response), user,
// top_p (0 to 1), top_k (0 or more), presence_penalty and frequency_penalty (-2 to 2), response_format (text,
// json_object, or json_schema with {"name", "schema", and perhaps "description" and "strict"}; an object's, with no
// tool the reply may call, lays the variables' opens_object), tool_choice (auto,
// none, required, a function; the last two lay the variables' opens_calls and turn their thinking off, and a
// reasoning effort beside them is unread) and parallel_tool_calls: each of the
// last seven off its identity value needs a capability of the device, like a temperature other than 1, a seed and
// a limit, and is refused by its name when rules.capability does not cover it. Known at the identity value only:
// n 1, logprobs false, no top_logprobs, an empty logit_bias, store false. Known at the value that names what the
// server does, as a router writes its defaults into every body: continue_final_message, no_stop_trim and
// return_hidden_states false; separate_reasoning, skip_special_tokens and stream_reasoning true. ignore_eos is acted
// on (boolean, default false): when true, the model's end token does not end the reply.
// Known and not acted on: the inert list.
// With an error `fields` is not to be read. Allocates nothing.
[[nodiscard]] Dsv41Mapped dsv41_chat_fields(std::string_view body, const Dsv41FieldRules &rules, char *stop_room,
                                            Dsv41ChatFields &fields);

// Whether a chat request's reply's first token tells content from a tool's call, and its content is a JSON object
// its prompt could have opened: a response_format of json_object, or of a schema whose value is an object, no
// reasoning, and tools the reply may call and need not. Nothing is laid for such a reply, which may be a call; a
// reply that leaves its form at its first token is content, since a call's tag is in the form.
// Its form takes a preface before a call (Dsv41GrammarAsk's format): a reply that leaves its form in its preface,
// or is in it past dsv41_preface_tokens, is content too, and one that comes to its call is the call, its preface
// the content. A stream's head waits until the reply is out of its preface: a value begun, or the call's marker.
[[nodiscard]] bool dsv41_chat_tells_content(const Dsv41ChatFields &fields);
// The tokens a reply may be in its preface: of 16 prompts that fit a tool the model's prefaces were 3 to 15 tokens
// to the call's tag.
inline constexpr size_t dsv41_preface_tokens = 48;
// The tokens a JSON reply's content may be in the text before its value, behind a reasoning (Dsv41GrammarAsk's
// format), its fence's line among them: a reply past them there has left its form. None of that text is served, a
// stream's content waiting for the value as it waits for a fence's line. Of 12 document prompts the model's text
// was 17 to 38 tokens where it wrote some of itself or was asked a sentence, and 74 where it was asked to describe
// the document first.
inline constexpr size_t dsv41_text_tokens = 256;
// Such a request's fields for its second ask, behind a reply that began as content: the reply calls no tool, as
// under tool_choice none, so its prompt ends with the object's opening (the variables' opens_object).
void dsv41_chat_as_content(Dsv41ChatFields &fields);

// Reads a completions body through the same map. Taken as on the chat route, by the same rules and refusals: model,
// stream_options, temperature, top_p, top_k, presence_penalty, frequency_penalty, seed, max_tokens, stop, user, n
// and logit_bias. Its own: prompt (a string, a list of one string, a list of token ids or a list of one list of
// them; more prompts than one are not_served), and at the identity value only echo false, best_of 1, no logprobs,
// no suffix. Of a router's defaults, as on the chat route: ignore_eos, no_stop_trim, return_hidden_states and
// skip_special_tokens. A chat route's other fields are unknown here, messages and the thinking switch among them: no
// template renders a prompt, so `fields.variables.thinking` is false and a reply is not split.
[[nodiscard]] Dsv41Mapped dsv41_completion_fields(std::string_view body, const Dsv41FieldRules &rules, char *stop_room,
                                                  Dsv41ChatFields &fields);

// The text of the token every rendered chat prompt begins with.
inline constexpr std::string_view dsv41_bos_text = "<｜begin▁of▁sentence｜>";

// A completions prompt as its ids, as a server lays them and as a front that has its state made must count them.
// Token ids are taken as given, each one of the vocabulary's. A string is encoded as a rendered chat prompt is (a
// special token's text is its id), behind the BOS token where it does not begin with that token's text: the rule of
// a server that encodes a prompt with special tokens on, not verified against the release's tokenizer_config.json.
// `text` is room for the string's bytes behind the BOS token's. `refusal` is nullptr, or
// what a request is refused by, the message of a 400 invalid_prompt: the tokenizer's own words, the chat render's
// for a string past `text_bytes` and for the image placeholder's id (dsv41_image_token: no image stands behind it
// on this route), and its own for an id that is not one of the vocabulary's. Allocates nothing.
struct Dsv41PromptIds {
    const char *refusal;
    size_t count;
};
[[nodiscard]] Dsv41PromptIds dsv41_prompt_ids(const Dsv41ChatFields &fields, const Dsv41Tokenizer &tokenizer,
                                              char *text, size_t text_bytes, int32_t *ids, size_t most,
                                              Dsv41TokenizerScratch &scratch);

// A render's whole response, a server's and a front's: a 200 and, in vLLM's shape, the model, a prompt's ids and no
// multimodal features. What a router that routes by a prompt's ids asks. Whether it fit, out.full() says.
void dsv41_render_response(Dsv41HttpWriter &out, std::string_view model, const int32_t *ids, size_t count, bool close);

// A field, a member of one or a value that is accepted and not acted on, with the reason it cannot change a reply.
struct Dsv41Inert {
    std::string_view field, member; // The member empty: the field itself.
    std::string_view values;        // The values taken.
    std::string_view reason;
};
size_t dsv41_inert_count();
const Dsv41Inert &dsv41_inert(size_t index);

// The fields the map knows on a route, the inert ones among them.
size_t dsv41_field_count(Dsv41Route route);
std::string_view dsv41_field_name(Dsv41Route route, size_t index);

// The loop.

// A server's bounds, laid at startup: none has a default, the constructor refuses one it cannot keep by its name, and
// nothing allocates after it. The device's slots, context, ring and step are its shape's, not limits.
struct Dsv41ServeLimits {
    size_t connections;     // Sockets at once: one more is closed as it is taken.
    size_t queue;           // Requests in flight beyond the device's slots: one more is refused, 429.
    size_t workers;         // Threads that read, render and encode requests.
    size_t accepted_tokens; // The accepted bearer tokens at most.
    Dsv41HttpLimits http;   // A head's bytes, which also hold a refusal's response, and a body's.
    Dsv41ChatLimits chat;
    size_t prompt_bytes;  // A rendered prompt.
    size_t prompt_tokens; // Its ids.
    size_t piece_bytes;   // The longest unbroken run of a prompt a worker's tokenizer scratch takes, 48 B a byte.
    size_t stop_bytes;    // A stop string.
    // A reply's text with stream false, and a stream's call block: a reply past it is refused reply_too_long, so it
    // is sized by the largest limit a client may ask times the bytes of a token (128 at most, 4 to 5 in prose).
    size_t reply_bytes;
    // A response's bytes the socket has not taken; with stream false the whole response, a byte of the reply 7 at
    // most in it.
    size_t out_bytes;
    size_t prefix_blocks; // The prefix index's pool, a block a 64 tokens kept.
    // A reply's form (dsv41_grammar.h): a compile's bounds, of which a worker holds a scratch and grammar_bytes.
    Dsv41GrammarLimits grammar;
    // The compiled forms kept, each by the hash of its tenant's key and of what it was compiled from, so that a tool
    // set's compile is paid once: with as many as the device's slots and the queue no request waits for one.
    size_t grammars;
    size_t grammar_pool_bytes; // Their tables' bytes in all: grammar_bytes at least.
    uint32_t idle_ms;          // A connection without a byte of a request.
    uint32_t head_ms;          // From a head's first byte to its blank line.
    uint32_t body_ms;          // From the head to the body's last byte.
    uint32_t queue_ms;         // From the body to a slot of the device.
    uint32_t write_ms;         // A response's bytes waiting on a socket that takes none.
    uint32_t linger_ms;        // After a response that closes: the client's bytes are discarded this long at most.
    uint32_t step_ms;          // A step of the device: one that outlasts it is a wedge.
    uint32_t ready_ms;         // How often a device that is not ready is asked.
    uint32_t accept_ms;     // After an accept that failed for want of a descriptor or of memory: no accept this long.
    uint32_t retry_after_s; // What a 429 and a 503 tell the client to wait.
};

// What the loop counts, by name. A log line is "dsv41-serve: connection N: NAME" or "dsv41-serve: NAME", N a count
// of the connections taken: no byte a client sent goes anywhere but into its own response, so neither the log nor a
// count holds a target, a header, a field's name as written, a user, a token or a key.
enum class Dsv41ServeEvent : uint8_t {
    connection,       // A socket taken.
    connection_limit, // A socket closed as it was taken: as many are open as the limit.
    served,           // A 200 written whole: a reply, a render, the models, the health, the metrics.
    head_refused,     // By dsv41_http_head; the line adds the refusal's code.
    route_not_found,
    method_not_allowed,
    no_bearer,
    bearer_not_accepted,
    not_json_type, // A POST whose Content-Type is not application/json.
    not_ready,     // The device does not serve: after a reset, or at the start.
    queue_full,
    idle_deadline,
    head_deadline,
    body_deadline,
    queue_deadline,
    write_deadline,
    client_gone,       // The connection ended, or failed, with a request in flight or a response unsent.
    bytes_past_body,   // Bytes on a connection whose request is in flight: one request at a time.
    field_refused,     // By dsv41_chat_fields or dsv41_completion_fields; the line adds the refusal's code.
    messages_refused,  // By dsv41_chat_load or dsv41_chat_render.
    prompt_refused,    // By the tokenizer or dsv41_prompt_ids, or a prompt longer than the server takes.
    tool_not_declared, // A tool_choice that names a function `tools` does not declare.
    no_tools,          // A tool_choice that requires or names a tool, and no tools.
    context_length,    // The prompt fills the device's context.
    prefix_full,       // The prefix index has no room beside the requests in flight: 429.
    device_fault,      // The device failed one user: its client may send the request again.
    device_reset,      // A step outlasted its deadline, or the device refused a call: every request in flight failed.
    device_ready,      // The device serves again.
    device_refused,    // The device refused a place the server made: the server's fault, 500.
    reply_too_long,    // A reply past reply_bytes, or a response past out_bytes.
    calls_not_parsed,  // A reply's call block that does not parse (whole) or the limit cut (cut): sent as content.
    stopping,          // The server was told to stop with the request in flight.
    accept_failed,     // The listener gave no connection; the line adds emfile, enfile, aborted or other.
    // The device committed a token that ends a reply by its id, one the vocabulary marks special or one that opens a
    // turn: the reply ended before it.
    ended_by_token,
    form_refused, // By dsv41_grammar_compile, of a schema or of tools a call is required of; the line adds the name.
    grammar_full, // No entry or no room for a form beside those of requests in flight: 429.
    // Strict tools under tool_choice auto that do not compile, the reply held to no form, or a schema without strict
    // that does not, the reply held to a JSON object: the line adds the compiler's name.
    form_not_held,
    // The reply's limit is over the room the device has behind the request's prompt (a place's or a seat's
    // Dsv41DeviceError::reply_limit): 400, the most the prompt takes in the message where the seat tells it. A limit
    // over the device's bound for one reply (Dsv41DeviceShape's reply_tokens) is none of these: it is lowered to it.
    // Nor is a request that gave no limit where its seat tells the most: it is served that many.
    reply_bound,
    // A device that validates met the first token out of the reply's form: the reply ended there and none of it is
    // passed as if it held. Its client may send the request again: 503, or a stream's error chunk. At temperature 0
    // the reply is the same on every server and at every retry: 422 with no Retry-After, and a message that says so.
    form_broken,
    // That token was the reply's first, of a request whose first token tells content from a tool's call and whose
    // front asks it again as content (X-Dsv41-Again: 0): 503, to the front alone, before a stream's head.
    // Or the reply left its form in its preface, or was in it past dsv41_preface_tokens.
    content_begun,
    // The device seats no turn of the request (X-Dsv41-Turn): nothing was made, and its front passes it on to a
    // maker. 503, to the front alone.
    turn_unseated,
};
inline constexpr size_t dsv41_serve_events = 41;
const char *dsv41_serve_event_name(Dsv41ServeEvent event);

struct Dsv41ServeCounts {
    size_t events[dsv41_serve_events]; // By Dsv41ServeEvent.
    size_t in_flight;                  // Request records in use.
    size_t placed;                     // Slots of the device that hold a user of the server's.
    size_t holds;                      // The prefix index's admits not yet released.
    size_t retaken;                    // Admits taken again at a place, behind a lay under their key: a walk each.
    size_t forms_held;                 // The holds of compiled forms not yet released: a request in flight's each.
    size_t connections;                // Sockets open.
    // The server's own time of the chat requests answered 200: from the read that completed a request's head to the
    // first write the socket took of its response. It holds the body's arrival, the worker, the wait for a step's
    // edge and the first step; a response that is not a stream's is whole at its first byte.
    size_t first_bytes;          // The requests timed.
    uint64_t first_byte_ns;      // Their times' sum.
    uint64_t first_byte_most_ns; // The longest.
    // From the same read to the read of a reply's first token off the device: what a stream's client waits for its
    // first text, the wait for a step's edge and the first step in it.
    size_t first_tokens;
    uint64_t first_token_ns;
    uint64_t first_token_most_ns;
    // Forms, by the compiler's own names and never by a request's text. Requests refused for their form and requests
    // whose tools were not held to one, by Dsv41GrammarError; requests whose form holds a keyword that is accepted
    // and not enforced, by dsv41_unenforced_keywords; requests of which an object that takes more than it declares
    // was served closed; the compiles made, and the requests that found theirs made.
    size_t form_refused[dsv41_grammar_errors];
    size_t form_not_held[dsv41_grammar_errors];
    size_t unenforced[std::size(dsv41_unenforced_keywords)];
    size_t closed;
    size_t compiles, compile_hits;
};

// The SHA-256 of a bearer token the server accepts.
struct Dsv41TokenHash {
    unsigned char bytes[32];
};

// The tenant's key of a request: its bearer token's hash and, when its body names one, the end customer (`user`),
// each with its length. A user splits a token's scope and never joins two tokens'.
Dsv41PrefixKey dsv41_tenant_key(const Dsv41TokenHash &token, std::string_view user);

struct Dsv41ServeRules {
    Dsv41ServeLimits limits;
    std::string_view model;          // The served name, 1 to 64 bytes.
    const Dsv41Tokenizer *tokenizer; // The three outlive the server.
    Dsv41ServeDevice *device;
    const Dsv41GrammarVocab *vocab; // The tokenizer's, with the device's end token: what a device walks a form by.
    const Dsv41TokenHash *accepted; // limits.accepted_tokens of them at most.
    size_t accepted_count;
    bool any_token; // Every well-formed bearer is accepted, each a tenant of its own: with a fake device alone.
    Dsv41PrefixSecret secret; // The prefix index's hash key, from the system's random source.
    uint64_t seed;            // Where the seeds of requests that bring none start, from the same source.
    int log_fd;               // Where the log's lines go; -1: nowhere.
    // The buffers hold a reply of the device's bound (its shape's reply_tokens) whole, at a token's most bytes:
    // reply_bytes its text and out_bytes its response, or the constructor refuses them by name with the bytes they
    // need. A Galaxy's server: no reply it serves is refused reply_too_long. Without it the two are sized by the
    // caller, and a reply past one is the request's reply_too_long.
    bool reply_held;
    // The two forms no client byte shapes, any JSON object behind a reasoning and with none, are compiled in the
    // constructor and never give way: no request waits for the compile of one, whatever its token and user. The
    // constructor refuses limits that do not hold them, by name. Without it the first request that asks one
    // compiles it, and it gives way like a tenant's form.
    bool keep_forms;
    // The device holds a reply's form by validation (a Galaxy, a fake that validates): it samples free, so a
    // response schema's objects take their members in any order (Dsv41GrammarAsk's unordered), as JSON Schema does.
    // What that form does not hold the server checks at the reply's end (dsv41_schema_holds): a reply whose object
    // lacks a required member or writes one twice fails as form_broken there, a stream's by an error chunk behind
    // its content.
    bool forms_validated;
};

// An OpenAI-style chat completions server over one device: GET /health (no token; 200 only when the device serves),
// GET /v1/models, POST /v1/chat/completions and POST /v1/completions (a bearer token whose SHA-256 is accepted). A
// completions request is a chat request from its prompt's ids on: the same line, seat, device and counts; its reply
// is the committed tokens' text whole, the reasoning's end token as its text, with no reasoning apart and no call
// parsed. Plain HTTP/1.1, keep-alive, a body by Content-Length, one request at a time a connection: it stands behind
// a terminator for anything but loopback.
//
// For a router in front of it. POST /v1/chat/completions/render and POST /v1/completions/render: a request of the
// route, answered with its prompt's ids as the request would run them (dsv41_render_response) and no reply, seat or
// cached count. GET /metrics (no token; a 200 whether the device serves or not): Prometheus' text of the requests in
// the device's slots (vllm:num_requests_running), those the server holds in none, from a request's head to its
// response's last byte (vllm:num_requests_waiting), the 200s written whole, a health's and a metrics' own among
// them (dsv41_serve_requests_total), the requests told 429 (dsv41_serve_refused_429_total) and whether /health
// answers 200 (dsv41_serve_ready).
//
// A request whose head says X-Dsv41-Again is one whose reply's first token tells content from a tool's call
// (dsv41_chat_tells_content; any other is a 400 again_refused). With 0 a reply that leaves its form at its first
// token is a 503 content_begun and not form_broken, a stream's too, with no head sent: its front asks it again.
// So is one that leaves its form in its preface, or its preface's bound. With no header those are form_broken.
// With 1 it is that second ask, served as dsv41_chat_as_content lays it.
// For a front before it (dsv41_front.h), on loopback: a request whose head says X-Dsv41-Room: NONCE is served from
// the state that arrived under that nonce and no other (Dsv41Sampling's room), refused where the room holds no state
// of its prompt. With X-Dsv41-Cached-Tokens: N its usage's cached_tokens is N, the prompt's tokens the front's
// pipeline held, in the place of this server's prefix index's count; N over the prompt's tokens is a 400
// cached_tokens_bound. With X-Dsv41-Ids: N the last 4 N bytes of its Content-Length are the prompt's ids as the front
// made them, 32-bit words as the host holds them behind the body's JSON: they are the request's ids, and the server
// does not encode its prompt. The body's fields, messages and render are held as without them; ids that are not
// the vocabulary's, none, or more than a prompt's are a 400 invalid_prompt, more words than the body holds a 400
// ids_length, and the device holds them to the state it seats as any prompt's. The headers are trusted as the
// request's bearer is: a front writes its own and passes on no client's.
//
// One thread, the caller of turn(), owns the sockets, the requests and every call of the device; workers read,
// render and encode a request and admit it to the prefix index, which fixes its cached count. A request waits for a
// slot in admission order and is laid at a step's edge, and only then is its prompt laid in the index: a request
// that is never placed leaves nothing there. Its tokens are read after each step as far as its response
// buffer has room (a slow reader's user stalls in the device's ring and loses nothing), split into reasoning and
// content at the reasoning's end token, and written as SSE chunks (stream true) or one JSON body (stream false). A
// request that excludes its reasoning (Dsv41ChatFields' reasoning_excluded) is sent none of that text: its stream
// holds the role chunk and then nothing until the content. The
// request's stop strings are matched on the content: the first one's place ends the reply before it, and a stream
// holds back a text that may begin one. A call block is held back and sent whole at the reply's
// end; one that does not parse, or that the limit cut, is sent as content. A request that may call no tool (it
// declares none, or its tool_choice is none) says so to the device (Dsv41Sampling's no_calls), which bars the
// block's opening token where it can; a block that comes all the same is the reply's content, streamed as any, and
// never tool calls. A token the vocabulary marks special
// (other than the end token that ends a reply) and a tag that opens a turn in the template are never rendered: a
// reply that commits one has left its turn, and ends before it as at a stop. Usage is in the response and nowhere
// else.
//
// A reply's form (a response schema, a JSON object, a required or named tool, no tool, and where the device's word
// covers it and a declared tool is strict the call block a model opens of itself) is compiled by the worker before
// the prompt is rendered, or found compiled under the tenant's key, and laid in the sampling struct; its tables are
// held until the request's slot is free. Under tool_choice auto with no strict tool nothing is compiled and nothing
// ends the reply for its block: the block is parsed at the reply's end, and one of more calls than one under
// parallel_tool_calls false is passed as its first. A schema under strict or required tools that do not compile
// refuse the request by the compiler's name (a required tool without strict whose schema the form does not serve
// compiles: its call is held to its syntax); strict tools under tool_choice auto that do not compile are served held
// to no form, a schema without strict that does not is served held to a JSON object, and both are counted. A schema
// whose value is no object (an array, a string, an enum) is refused 400 schema_not_supported whatever its strict:
// under the release's template the model writes an object there, and such a reply left its form at its first token. A
// response schema is laid in the prompt where the
// release's template has a system message's own. A form that holds from a reply's first byte (a response format, a
// required or named tool) is refused on a prompt that ends inside the assistant's reply (an open reply), whose first
// bytes it could not see. A device that holds a form by validation ends a reply at its first token out of it
// (Dsv41Finish::form): the request fails as form_broken, by a name of its own beside a device's fault. Where the
// form holds no more than the reply's end there (Dsv41Finish::whole: text behind a JSON value or a call block, a code
// fence's closing) the reply is served as one that stopped, without the token. A call block's form takes more calls
// than one under parallel_tool_calls false too, and the block's first call alone is passed, as of a block no form
// holds.
//
// A required or named tool's call is forced, where its form alone was checked. Its prompt ends, behind its generation
// prompt, with the call block's opening as the encoding writes one, to the first call's name or past a named
// function's name line (dsv41_chat_render, the variables' opens_calls): the device takes those tokens as any
// prompt's, the reply goes on inside the block, and its form begins there (Dsv41GrammarAsk's opened). The opening is
// the reply's first text, so its parse reads the block whole; its tokens are the prompt's in the usage, and no limit
// counts them. Such a request is rendered with thinking off whatever its switch says, and its reasoning_effort is
// unread: a device forces tokens at a turn's begin alone, never behind a reasoning. That costs a conversation that
// otherwise thinks its prefix: the turn renders differently from its first tokens, finds none of the conversation
// cached, and pays a prefill of its whole prompt. Its stream's head waits for the block's end, which nothing is shown
// before, so a block that leaves its form is a 503 its router sends again (at temperature 0 a 422, which it does
// not) and never an error chunk.
//
// A JSON object is opened likewise where its reply has no reasoning: a response_format of json_object, or of a schema
// whose type is "object" alone, with thinking off, no tool the reply may call and a last message that asks a reply,
// has its prompt end with the object's opening (dsv41_object_opening, the variables' opens_object), so that the model
// does not open a code fence in its stead. The opening is the first of the reply's content, a stream's too, its
// token the prompt's in the usage, and the form begins behind it. Such a request's thinking is its own switch: with
// reasoning, beside tools the reply may call, and behind a last message that asks no reply, nothing is laid and the
// form is checked from the reply's first token. There the form takes a code fence's opening line before the value,
// which a model writes of itself, and the line is no part of the content: a stream sends nothing of the content
// until its first bytes tell whether one is there, and the reply ends behind its value, before the fence's closing.
//
// What a client may send again is said with Retry-After: 429 (the queue, the prefix index) and 503 (not ready; a
// fault of its user; a reply that left its form; a reset of the device). Once a stream's head is out, an error is a
// `data: {"error": ...}` chunk and the body's end. A reply that left its form at temperature 0 leaves it on every
// server of the model and at every retry: its answer is a 422 with the 503's code and type, a message that says so
// in place of the one that says to send it again, no Retry-After, and a header that says so too
// (Dsv41HttpResponse's same_elsewhere); no router sends it to another server.
// A step that outlasts limits.step_ms is a wedge: every request in
// flight fails so, the device is reset and the prefix index cleared with it, and requests are refused 503 until the
// device is ready; the next turn of a session then reports 0 cached tokens. EOF or a byte on a connection whose request
// is in flight cancels the request: its slot is freed at the next edge and its hold released.
class Dsv41Server {
  public:
    // Throws std::invalid_argument, naming it, on a limit or a rule it cannot keep.
    explicit Dsv41Server(const Dsv41ServeRules &rules);
    ~Dsv41Server();
    Dsv41Server(const Dsv41Server &) = delete;
    Dsv41Server &operator=(const Dsv41Server &) = delete;

    // Takes a connected stream socket, which the server closes. The loop's thread calls.
    void adopt(int fd);
    // Accepts from a listening socket, which the caller bound and closes after the server is gone. Throws
    // std::invalid_argument when the process may not open limits.connections descriptors beside the server's own.
    void listen_on(int fd);
    // One pass of the loop: waits `wait_ms` at most for a socket, a worker, a deadline or the device's step.
    void turn(int wait_ms);
    // Turns until stop(), then fails every request in flight with a retryable error (503 before its response's
    // first byte, an error chunk after) in one write that does not wait, and closes every connection.
    void run();
    // From any thread or a signal handler.
    void stop();

    Dsv41ServeCounts counts() const;
    // The bytes of the buffers a request in flight holds, and those of a connection.
    size_t request_bytes() const;
    size_t connection_bytes() const;

  private:
    struct Loop;
    std::unique_ptr<Loop> loop_;
};

// tt-lab dsv41-serve: the server on a listening socket until SIGINT or SIGTERM. Its usage says the rest.
// `galaxy` makes the seam of --device's Galaxy (dsv41_galaxy.h): the backend's in tt-lab, none in a binary that holds
// no backend, where --device is refused by name.
using Dsv41GalaxyMaker = std::function<std::unique_ptr<Dsv41GalaxySeam>()>;
int dsv41_serve_main(int argc, char **argv, const Dsv41GalaxyMaker &galaxy);

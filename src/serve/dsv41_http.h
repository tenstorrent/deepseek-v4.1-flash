// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// HTTP/1.1 as the DeepSeek V4.1 server speaks it, on buffers: a request's head
// read from a connection's bytes, and the writers of a response, of a JSON text and of a stream's events. No socket
// here. The server speaks plain HTTP and stands behind a terminator for anything but loopback, but the bytes it
// reads are still a stranger's: a head that two readers could take two ways is refused by name, never repaired.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

// A request's bounds, laid at startup.
struct Dsv41HttpLimits {
    size_t head_bytes; // The request line and the headers, through the blank line.
    size_t body_bytes; // The most a Content-Length may say.
};

// Why a head is refused: a server answers with the status and the name, and closes the connection, since where the
// request ends is not known.
enum class Dsv41HttpError {
    none,
    head_too_long,
    bare_lf,                 // A line that ends in LF without CR.
    bare_cr,                 // A CR that no LF follows.
    control_byte,            // A byte under 0x20 other than a tab, or 0x7f.
    request_line,            // Not METHOD, one space, the target, one space, HTTP/1.1.
    target,                  // Not a path that starts with "/": another form of target, a fragment, a byte no path has.
    version,                 // An HTTP version other than 1.1.
    method,                  // A method other than GET and POST.
    header_form,             // A header line that is not a name of token bytes, a colon and a value.
    folded_header,           // A header line that starts with a space or a tab.
    repeated_header,         // Host, Authorization, Content-Type, Content-Encoding, Expect or a front's, twice.
    no_host,                 // HTTP/1.1 needs Host.
    content_length,          // Not digits alone.
    repeated_content_length, // Two lines, alike or not.
    length_and_encoding,     // Both Content-Length and Transfer-Encoding.
    transfer_encoding,       // A body is taken by Content-Length only: chunked request bodies are not read.
    no_length,               // A POST without Content-Length.
    unexpected_body,         // A GET with a body.
    body_too_long,
    bytes_past_body, // More bytes than the head and its Content-Length: one request at a time a connection.
    expectation,     // An Expect other than 100-continue.
    content_encoding,
    // Content_Length or Transfer_Encoding: a front end that reads "_" as "-" would frame the request by a header this
    // server does not read.
    underscore_name,
    // An X-Dsv41-Room, an X-Dsv41-Cached-Tokens or an X-Dsv41-Ids that is not a decimal number of 64 bits, an
    // X-Dsv41-Again that is not 0 or 1, or an X-Dsv41-Turn that is not 1 or stands with no
    // X-Dsv41-Room.
    front_header,
    ids_length, // An X-Dsv41-Ids of more words than the Content-Length holds.
};
inline constexpr size_t dsv41_http_errors = 26;
// What a client reads, a phrase.
const char *dsv41_http_error_name(Dsv41HttpError error);
// The error's identifier, for the `code` of an error body.
const char *dsv41_http_error_code(Dsv41HttpError error);
// The response's status; 0 for none.
int dsv41_http_error_status(Dsv41HttpError error);

enum class Dsv41HttpMethod : uint8_t {
    get,
    post,
};

struct Dsv41HttpHead {
    Dsv41HttpError error;
    size_t size; // The head's bytes through its blank line; 0 without an error: not all of it is read yet.
    Dsv41HttpMethod method;
    std::string_view target;                      // As written: a path, and a query if the client sent one.
    std::string_view authorization, content_type; // The values without the white space around them; empty: none.
    size_t length;                                // Content-Length; 0 without one.
    size_t body_here;                             // Of the bytes given, those past the head: the body's first.
    bool expects_continue;                        // Expect: 100-continue.
    bool close;                                   // Connection: close.
    // X-Dsv41-Room, a front's word to its decode server: the hand-off's nonce the request's state arrived under.
    // A front reads it of no client and writes its own.
    bool names_room;
    uint64_t room;
    // X-Dsv41-Cached-Tokens, the same way: the prompt's tokens the front's maker's cache held, for the request's
    // usage.
    bool says_cached;
    uint64_t cached;
    // X-Dsv41-Ids, the same way: the prompt's ids as the front made them, that many 32-bit words as the host holds
    // them behind the body's JSON, the last bytes of its Content-Length.
    bool says_ids;
    uint64_t ids;
    // X-Dsv41-Again, the same way, of a request whose reply's first token tells content from a tool's call
    // (dsv41_chat_tells_content). 0: its front asks it again where that token is content. 1: it is asked again.
    bool says_again;
    uint64_t again;
    // X-Dsv41-Turn: 1, the same way: no state arrives for the request, and its decode server makes its room's state
    // from the prompt alone (a small cold prompt's turn, Dsv41Room).
    bool says_turn;
    uint64_t turn;
};

// Reads the head of a request from `bytes`, all that a connection has read of it so far, the body's first bytes
// behind it or not. `scanned` is the caller's, 0 for a new request: the bytes before it are not looked at again, so
// a head that arrives a byte a read costs its length once. Until the blank line is there the result is no error and
// size 0, and the caller reads on; a head with no blank line in limits.head_bytes is refused. Every line ends in
// CR LF. The request line is one of two methods, an absolute path and HTTP/1.1; a header is a token, a colon and a
// value. Host stands once; Content-Length is digits and stands at most once, with a POST always; no
// Transfer-Encoding is taken; Authorization, Content-Type, Content-Encoding (identity alone), Expect
// (100-continue alone), X-Dsv41-Room, X-Dsv41-Cached-Tokens and X-Dsv41-Ids (a decimal number each) and
// X-Dsv41-Again (0 or 1) and X-Dsv41-Turn (1) stand at most once, and the Content-Length holds the words X-Dsv41-Ids
// says; Connection
// is read for `close`. Any other header is not interpreted.
// With an error every other field is zero. Once a head is read the caller does not call again for its request: what
// follows is the body, which this does not look at. The views are of `bytes`. Allocates nothing.
[[nodiscard]] Dsv41HttpHead dsv41_http_head(std::string_view bytes, size_t &scanned, const Dsv41HttpLimits &limits);

// The token of an Authorization value "Bearer TOKEN" (one space, the scheme in any case), or nothing: another
// scheme, no token, or a byte that RFC 6750's token has not.
std::string_view dsv41_http_bearer(std::string_view authorization);

// Whether a Content-Type value is application/json, alone or with the one parameter charset=utf-8.
bool dsv41_http_is_json(std::string_view content_type);

// The bytes at the end of `text` that begin a UTF-8 sequence the text does not finish, 0 to 3: a stream holds them
// back for the bytes that follow.
size_t dsv41_utf8_held(std::string_view text);

// Writes into a caller's buffer. What does not fit whole is not stored, and from then on nothing is: full() says so
// and the caller rewinds to a size it noted.
class Dsv41HttpWriter {
  public:
    Dsv41HttpWriter(char *buffer, size_t capacity) : data_(buffer), capacity_(capacity) {}
    // Stores nothing and counts: the size of a body before its head is written.
    static Dsv41HttpWriter counting() {
        return Dsv41HttpWriter(SIZE_MAX);
    }

    size_t size() const {
        return size_;
    }
    bool full() const {
        return full_;
    }
    // Back to a size it had, and no longer full; a size it has not reached leaves it full.
    void rewind(size_t mark) {
        full_ = mark > size_;
        size_ = full_ ? size_ : mark;
    }

    void put(std::string_view text);
    void number(uint64_t value);
    // `text` as a JSON string, with its quotes: the bytes JSON escapes escaped, and each maximal part of `text` that
    // is not UTF-8 written as U+FFFD, as Python's decode with errors="replace" has it, so that the output is always
    // UTF-8.
    void json_string(std::string_view text);

    // A chunk of a chunked body: begin_chunk leaves room for its size, end_chunk writes it and ends the chunk.
    [[nodiscard]] size_t begin_chunk();
    void end_chunk(size_t mark);

  private:
    explicit Dsv41HttpWriter(size_t capacity) : data_(nullptr), capacity_(capacity) {}

    char *data_; // Null: counting.
    size_t capacity_;
    size_t size_ = 0;
    bool full_ = false;
};

// A response's head. A header whose field is zero or empty is not written.
struct Dsv41HttpResponse {
    int status;
    std::string_view content_type;
    size_t content_length; // Written unless `chunked`, a 0 too.
    bool chunked;          // Transfer-Encoding: chunked, a stream's.
    bool close;
    uint32_t retry_after;   // Seconds.
    bool challenge;         // WWW-Authenticate: Bearer, a 401's.
    std::string_view allow; // A 405's methods.
    // X-Dsv41-Same-Elsewhere: 1, on an answer every server of the model would give to the request, which a router
    // sends to no other (the router in router/ reads it on a 503 and a 429).
    bool same_elsewhere = false;
};

// Writes the head through its blank line. Every response says Cache-Control: no-store: a reply is a user's text.
// The type and the methods are the server's own texts, written as they are: never a client's bytes. False, with
// nothing written, for a status the server has no reason phrase for.
[[nodiscard]] bool dsv41_http_response(Dsv41HttpWriter &out, const Dsv41HttpResponse &response);

// The answer to Expect: 100-continue, before the body is read.
inline constexpr std::string_view dsv41_http_continue = "HTTP/1.1 100 Continue\r\n\r\n";

// The error object of an OpenAI-style body: {"error": {"message": ..., "type": ..., "param": ..., "code": ...}},
// `param` null when empty.
void dsv41_http_error_object(Dsv41HttpWriter &out, std::string_view message, std::string_view type,
                             std::string_view param, std::string_view code);

// A whole error response: `response`'s head with the JSON type and the body's length, then the error object. False
// as dsv41_http_response.
[[nodiscard]] bool dsv41_http_error(Dsv41HttpWriter &out, Dsv41HttpResponse response, std::string_view message,
                                    std::string_view type, std::string_view param, std::string_view code);

// The response to a head that dsv41_http_head refused: its status, its name and its code, and Connection: close.
// False, with nothing written, for no error.
[[nodiscard]] bool dsv41_http_refusal(Dsv41HttpWriter &out, Dsv41HttpError error);

// An event of a chunked text/event-stream body, a chunk an event: begin, the caller's JSON text, end.
[[nodiscard]] size_t dsv41_sse_begin(Dsv41HttpWriter &out);
void dsv41_sse_end(Dsv41HttpWriter &out, size_t mark);
// The stream's last event, "data: [DONE]", and the body's last chunk.
void dsv41_sse_done(Dsv41HttpWriter &out);

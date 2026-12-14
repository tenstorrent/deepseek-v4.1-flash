// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_http.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string_view>

namespace {

using Error = Dsv41HttpError;
constexpr size_t npos = std::string_view::npos;

struct Refusal {
    const char *code;
    const char *name;
    int status;
};

static_assert(size_t(Error::ids_length) + 1 == dsv41_http_errors);

constexpr Refusal refusals[dsv41_http_errors] = {
    {"none", "none", 0},
    {"head_too_long", "the request's head is longer than the server takes", 431},
    {"bare_lf", "a line of the request's head ends in LF without CR", 400},
    {"bare_cr", "a CR in the request's head that no LF follows", 400},
    {"control_byte", "a control byte in the request's head", 400},
    {"request_line", "the request line is not a method, a space, a target, a space and HTTP/1.1", 400},
    {"target", "the request target is not a path that starts with /", 400},
    {"version", "the HTTP version is not 1.1", 505},
    {"method", "a method other than GET and POST", 501},
    {"header_form", "a header line that is not a name, a colon and a value", 400},
    {"folded_header", "a header line folded onto a second line", 400},
    {"repeated_header",
     "Host, Authorization, Content-Type, Content-Encoding, Expect, X-Dsv41-Room, X-Dsv41-Cached-Tokens, X-Dsv41-Ids, "
     "X-Dsv41-Again or X-Dsv41-Turn more than once",
     400},
    {"no_host", "no Host header", 400},
    {"content_length", "a Content-Length that is not a decimal number", 400},
    {"repeated_content_length", "Content-Length more than once", 400},
    {"length_and_encoding", "both Content-Length and Transfer-Encoding", 400},
    {"transfer_encoding", "a Transfer-Encoding: a body is taken by its Content-Length only", 411},
    {"no_length", "a POST without Content-Length", 411},
    {"unexpected_body", "a GET with a body", 400},
    {"body_too_long", "the body is longer than the server takes", 413},
    {"bytes_past_body", "bytes after the request's Content-Length: one request at a time a connection", 400},
    {"expectation", "an Expect other than 100-continue", 417},
    {"content_encoding", "a Content-Encoding other than identity", 415},
    {"underscore_name", "a header named Content-Length or Transfer-Encoding with _ for -", 400},
    {"front_header",
     "an X-Dsv41-Room, an X-Dsv41-Cached-Tokens or an X-Dsv41-Ids that is not a decimal number of 64 bits, an "
     "X-Dsv41-Again that is not 0 or 1, or an X-Dsv41-Turn that is not 1 or names no room",
     400},
    {"ids_length", "an X-Dsv41-Ids of more 32-bit words than the Content-Length holds", 400},
};

const Refusal &refusal(Error error) {
    return refusals[size_t(error) < dsv41_http_errors ? size_t(error) : 0];
}

constexpr char lower(char c) {
    return c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : c;
}

// Whether `text` is `lowered`, a text without capitals, in any case.
bool same_word(std::string_view text, std::string_view lowered) {
    return text.size() == lowered.size() &&
           std::equal(text.begin(), text.end(), lowered.begin(), [](char a, char b) { return lower(a) == b; });
}

constexpr bool is_letter_or_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// RFC 9110's token.
bool is_token(std::string_view text) {
    constexpr std::string_view marks = "!#$%&'*+-.^_`|~";
    return !text.empty() && std::all_of(text.begin(), text.end(),
                                        [&](char c) { return is_letter_or_digit(c) || marks.find(c) != npos; });
}

// `value` without the spaces and tabs around it.
std::string_view trimmed(std::string_view value) {
    constexpr std::string_view space = " \t";
    const size_t begin = value.find_first_not_of(space);
    if (begin == npos) {
        return {};
    }
    return value.substr(begin, value.find_last_not_of(space) + 1 - begin);
}

struct Scanned {
    Error error;
    size_t at;  // The bytes looked at.
    size_t end; // Past the blank line; 0: not found.
};

// Looks at the bytes of a head from `from` on for its blank line, at most `head_bytes` of them in all. A byte is
// judged with the one before it, which the caller still holds.
Scanned scan_head(std::string_view bytes, size_t from, size_t head_bytes) {
    const size_t bound = std::min(bytes.size(), head_bytes);
    for (size_t i = std::min(from, bound); i < bound; ++i) {
        const char c = bytes[i];
        const bool after_cr = i > 0 && bytes[i - 1] == '\r';
        if (c == '\n' && !after_cr) {
            return {Error::bare_lf, i, 0};
        }
        if (c == '\n' && i >= 3 && bytes[i - 3] == '\r' && bytes[i - 2] == '\n') {
            return {Error::none, i + 1, i + 1};
        }
        if (c == '\n') {
            continue;
        }
        if (after_cr) {
            return {Error::bare_cr, i, 0};
        }
        if (c != '\r' && c != '\t' && (uint8_t(c) < 0x20 || c == 0x7f)) {
            return {Error::control_byte, i, 0};
        }
    }
    return {bound == head_bytes ? Error::head_too_long : Error::none, bound, 0};
}

// "HTTP/", a digit, a point and a digit.
bool is_version(std::string_view text) {
    constexpr std::string_view name = "HTTP/";
    const auto digit = [&](size_t at) { return text[at] >= '0' && text[at] <= '9'; };
    return text.size() == name.size() + 3 && text.substr(0, name.size()) == name && digit(name.size()) &&
           text[name.size() + 1] == '.' && digit(name.size() + 2);
}

// A path and perhaps a query: it starts with "/" and holds visible ASCII alone, without "#".
bool is_path(std::string_view target) {
    return target[0] == '/' &&
           std::all_of(target.begin(), target.end(), [](char c) { return c > 0x20 && c < 0x7f && c != '#'; });
}

Error request_line(std::string_view line, Dsv41HttpHead &head) {
    const size_t first = line.find(' ');
    const size_t second = first == npos ? npos : line.find(' ', first + 1);
    if (second == npos) {
        return Error::request_line;
    }
    const std::string_view method = line.substr(0, first);
    const std::string_view target = line.substr(first + 1, second - first - 1);
    const std::string_view version = line.substr(second + 1);
    if (!is_token(method) || target.empty() || !is_version(version)) {
        return Error::request_line;
    }
    if (version != "HTTP/1.1") {
        return Error::version;
    }
    if (!is_path(target)) {
        return Error::target;
    }
    if (method != "GET" && method != "POST") {
        return Error::method;
    }
    head.method = method == "GET" ? Dsv41HttpMethod::get : Dsv41HttpMethod::post;
    head.target = target;
    return Error::none;
}

// The headers the server reads.
enum Field : size_t {
    host,
    authorization,
    content_type,
    content_encoding,
    expect,
    content_length,
    transfer_encoding,
    connection,
    room,
    cached_tokens,
    ids,
    again,
    turn,
    other,
};

constexpr std::string_view field_names[other] = {
    "host",           "authorization",     "content-type", "content-encoding", "expect",
    "content-length", "transfer-encoding", "connection",   "x-dsv41-room",     "x-dsv41-cached-tokens",
    "x-dsv41-ids",    "x-dsv41-again",     "x-dsv41-turn",
};

Field field_of(std::string_view name) {
    const auto found = std::find_if(std::begin(field_names), std::end(field_names),
                                    [&](std::string_view known) { return same_word(name, known); });
    return Field(found - std::begin(field_names));
}

// Whether `name` is one of the two headers that say where a body ends once "_" is read as "-".
bool frames_with_underscore(std::string_view name) {
    const auto reads_as = [&](std::string_view lowered) {
        return name.size() == lowered.size() &&
               std::equal(name.begin(), name.end(), lowered.begin(),
                          [](char a, char b) { return (a == '_' ? '-' : lower(a)) == b; });
    };
    return reads_as(field_names[content_length]) || reads_as(field_names[transfer_encoding]);
}

struct Fields {
    size_t lines[other] = {}; // Of each header the server reads.
    bool over = false;        // Content-Length says more than the limit.
};

// Reads `value` as digits alone into `number`; false when it is anything else. A number past `most` sets `over`
// and is not kept.
bool decimal(std::string_view value, size_t most, size_t &number, bool &over) {
    number = 0;
    for (const char c : value) {
        if (c < '0' || c > '9') {
            return false;
        }
        const size_t digit = size_t(c - '0');
        over = over || digit > most || number > (most - digit) / 10;
        number = over ? 0 : number * 10 + digit;
    }
    return !value.empty();
}

// Reads a header of a front's, a decimal number of 64 bits, into `number`; false when it is anything else.
bool front_number(std::string_view value, uint64_t &number) {
    size_t read = 0;
    bool over = false;
    const bool digits = decimal(value, SIZE_MAX, read, over);
    number = read;
    return digits && !over;
}

// Whether a comma-separated list holds `lowered` in any case.
bool lists(std::string_view list, std::string_view lowered) {
    for (size_t at = 0; at <= list.size();) {
        const size_t comma = std::min(list.find(',', at), list.size());
        if (same_word(trimmed(list.substr(at, comma - at)), lowered)) {
            return true;
        }
        at = comma + 1;
    }
    return false;
}

Error header_line(std::string_view line, const Dsv41HttpLimits &limits, Fields &fields, Dsv41HttpHead &head) {
    if (line[0] == ' ' || line[0] == '\t') {
        return Error::folded_header;
    }
    const size_t colon = line.find(':');
    if (colon == npos || !is_token(line.substr(0, colon))) {
        return Error::header_form;
    }
    const Field field = field_of(line.substr(0, colon));
    const std::string_view value = trimmed(line.substr(colon + 1));
    if (field == other) {
        return frames_with_underscore(line.substr(0, colon)) ? Error::underscore_name : Error::none;
    }
    const bool repeated = fields.lines[field]++ != 0;
    if (field == connection) {
        head.close = head.close || lists(value, "close");
        return Error::none;
    }
    if (field == content_length && repeated) {
        return Error::repeated_content_length;
    }
    if (repeated && field != transfer_encoding) {
        return Error::repeated_header;
    }
    switch (field) {
        case authorization:
            head.authorization = value;
            return Error::none;
        case content_type:
            head.content_type = value;
            return Error::none;
        case content_encoding:
            return same_word(value, "identity") ? Error::none : Error::content_encoding;
        case expect:
            head.expects_continue = same_word(value, "100-continue");
            return head.expects_continue ? Error::none : Error::expectation;
        case content_length:
            return decimal(value, limits.body_bytes, head.length, fields.over) ? Error::none : Error::content_length;
        case room:
            head.names_room = front_number(value, head.room);
            return head.names_room ? Error::none : Error::front_header;
        case cached_tokens:
            head.says_cached = front_number(value, head.cached);
            return head.says_cached ? Error::none : Error::front_header;
        case ids:
            head.says_ids = front_number(value, head.ids);
            return head.says_ids ? Error::none : Error::front_header;
        case again:
            head.says_again = front_number(value, head.again) && head.again <= 1;
            return head.says_again ? Error::none : Error::front_header;
        case turn:
            head.says_turn = front_number(value, head.turn) && head.turn == 1;
            return head.says_turn ? Error::none : Error::front_header;
        default:
            return Error::none;
    }
}

// What only the whole head says.
Error whole_head(const Fields &fields, const Dsv41HttpHead &head) {
    const bool length = fields.lines[content_length] != 0;
    const bool encoding = fields.lines[transfer_encoding] != 0;
    if (encoding) {
        return length ? Error::length_and_encoding : Error::transfer_encoding;
    }
    if (fields.lines[host] == 0) {
        return Error::no_host;
    }
    if (head.method == Dsv41HttpMethod::post && !length) {
        return Error::no_length;
    }
    if (head.method == Dsv41HttpMethod::get && (fields.over || head.length != 0)) {
        return Error::unexpected_body;
    }
    if (fields.over) {
        return Error::body_too_long;
    }
    if (head.says_turn && !head.names_room) {
        return Error::front_header;
    }
    return head.says_ids && head.ids > head.length / sizeof(int32_t) ? Error::ids_length : Error::none;
}

// `text` is a head as scan_head passed it: its lines end in CR LF and its first blank line is its end.
Error parse_head(std::string_view text, const Dsv41HttpLimits &limits, Dsv41HttpHead &head) {
    size_t at = 0;
    const auto line = [&] {
        const size_t end = std::min(text.find("\r\n", at), text.size());
        const std::string_view found = text.substr(at, end - at);
        at = std::min(end + 2, text.size());
        return found;
    };
    Error error = request_line(line(), head);
    Fields fields;
    for (std::string_view next = line(); error == Error::none && !next.empty(); next = line()) {
        error = header_line(next, limits, fields, head);
    }
    return error != Error::none ? error : whole_head(fields, head);
}

Dsv41HttpHead refused(Error error) {
    Dsv41HttpHead head{};
    head.error = error;
    return head;
}

struct Utf8 {
    size_t size; // The sequence's bytes, or those of a part that is not UTF-8: one at least.
    bool valid;
    bool cut; // The text ends inside what its bytes so far allow.
};

// The UTF-8 sequence at `at`, by the Unicode standard's table of well-formed byte sequences.
Utf8 utf8_at(std::string_view text, size_t at) {
    const uint8_t lead = uint8_t(text[at]);
    if (lead < 0x80) {
        return {1, true, false};
    }
    if (lead < 0xc2 || lead > 0xf4) {
        return {1, false, false};
    }
    const size_t more = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    // The second byte's range keeps out overlong forms, surrogates and code points past U+10FFFF.
    uint8_t low = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
    uint8_t high = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;
    for (size_t i = 1; i <= more; ++i) {
        if (at + i == text.size()) {
            return {i, false, true};
        }
        const uint8_t next = uint8_t(text[at + i]);
        if (next < low || next > high) {
            return {i, false, false};
        }
        low = 0x80;
        high = 0xbf;
    }
    return {more + 1, true, false};
}

// Writes what stands at `at`, a byte JSON escapes or a UTF-8 sequence, and returns the bytes of `text` it took.
size_t put_special(Dsv41HttpWriter &out, std::string_view text, size_t at) {
    constexpr std::string_view short_forms = "\"\\\b\f\n\r\t", letters = "\"\\bfnrt", hex = "0123456789abcdef";
    const char c = text[at];
    const size_t short_form = short_forms.find(c);
    if (short_form != npos) {
        const char escape[2] = {'\\', letters[short_form]};
        out.put({escape, sizeof(escape)});
        return 1;
    }
    if (uint8_t(c) < 0x20) {
        const char escape[6] = {'\\', 'u', '0', '0', hex[uint8_t(c) >> 4], hex[uint8_t(c) & 15]};
        out.put({escape, sizeof(escape)});
        return 1;
    }
    const Utf8 sequence = utf8_at(text, at);
    out.put(sequence.valid ? text.substr(at, sequence.size) : std::string_view("\xef\xbf\xbd"));
    return sequence.size;
}

// The bytes from `at` on that a JSON string holds as they are: ASCII from the space up but the quote and the
// backslash.
size_t plain_bytes(std::string_view text, size_t at) {
    size_t end = at;
    while (end < text.size() && uint8_t(text[end]) >= 0x20 && uint8_t(text[end]) < 0x80 && text[end] != '"' &&
           text[end] != '\\') {
        ++end;
    }
    return end - at;
}

// The room of a chunk's size: eight hex digits, so that it is written once the chunk's bytes are known.
constexpr std::string_view chunk_room = "00000000\r\n";

const char *reason_phrase(int status) {
    switch (status) {
        case 200:
            return "OK";
        case 400:
            return "Bad Request";
        case 401:
            return "Unauthorized";
        case 404:
            return "Not Found";
        case 405:
            return "Method Not Allowed";
        case 408:
            return "Request Timeout";
        case 411:
            return "Length Required";
        case 413:
            return "Content Too Large";
        case 415:
            return "Unsupported Media Type";
        case 417:
            return "Expectation Failed";
        case 422:
            return "Unprocessable Content";
        case 429:
            return "Too Many Requests";
        case 431:
            return "Request Header Fields Too Large";
        case 500:
            return "Internal Server Error";
        case 501:
            return "Not Implemented";
        case 503:
            return "Service Unavailable";
        case 505:
            return "HTTP Version Not Supported";
        default:
            return nullptr;
    }
}

void put_header(Dsv41HttpWriter &out, std::string_view name, std::string_view value) {
    out.put(name);
    out.put(": ");
    out.put(value);
    out.put("\r\n");
}

void put_header(Dsv41HttpWriter &out, std::string_view name, uint64_t value) {
    out.put(name);
    out.put(": ");
    out.number(value);
    out.put("\r\n");
}

} // namespace

const char *dsv41_http_error_name(Dsv41HttpError error) {
    return refusal(error).name;
}

const char *dsv41_http_error_code(Dsv41HttpError error) {
    return refusal(error).code;
}

int dsv41_http_error_status(Dsv41HttpError error) {
    return refusal(error).status;
}

Dsv41HttpHead dsv41_http_head(std::string_view bytes, size_t &scanned, const Dsv41HttpLimits &limits) {
    const Scanned scan = scan_head(bytes, scanned, limits.head_bytes);
    scanned = scan.at;
    if (scan.end == 0) {
        return refused(scan.error);
    }
    Dsv41HttpHead head{};
    const Error error = parse_head(bytes.substr(0, scan.end), limits, head);
    if (error != Error::none) {
        return refused(error);
    }
    head.size = scan.end;
    head.body_here = bytes.size() - scan.end;
    return head.body_here > head.length ? refused(Error::bytes_past_body) : head;
}

std::string_view dsv41_http_bearer(std::string_view authorization) {
    constexpr std::string_view scheme = "bearer ", marks = "-._~+/";
    if (authorization.size() <= scheme.size() || !same_word(authorization.substr(0, scheme.size()), scheme)) {
        return {};
    }
    const std::string_view token = authorization.substr(scheme.size());
    // The token's bytes, then padding of "=" alone.
    const std::string_view body = token.substr(0, token.find_last_not_of('=') + 1);
    const bool formed = !body.empty() && std::all_of(body.begin(), body.end(), [&](char c) {
        return is_letter_or_digit(c) || marks.find(c) != npos;
    });
    return formed ? token : std::string_view();
}

bool dsv41_http_is_json(std::string_view content_type) {
    const size_t semicolon = content_type.find(';');
    if (!same_word(trimmed(content_type.substr(0, semicolon)), "application/json")) {
        return false;
    }
    if (semicolon == npos) {
        return true;
    }
    const std::string_view parameter = trimmed(content_type.substr(semicolon + 1));
    return same_word(parameter, "charset=utf-8") || same_word(parameter, "charset=\"utf-8\"");
}

size_t dsv41_utf8_held(std::string_view text) {
    // The last byte that starts a sequence is at most three from the end if that sequence is cut.
    for (size_t back = 1; back <= std::min<size_t>(3, text.size()); ++back) {
        const size_t at = text.size() - back;
        if ((uint8_t(text[at]) & 0xc0) != 0x80) {
            return utf8_at(text, at).cut ? back : 0;
        }
    }
    return 0;
}

void Dsv41HttpWriter::put(std::string_view text) {
    if (full_ || text.size() > capacity_ - size_) {
        full_ = true;
        return;
    }
    if (data_ && !text.empty()) {
        std::memcpy(data_ + size_, text.data(), text.size());
    }
    size_ += text.size();
}

void Dsv41HttpWriter::number(uint64_t value) {
    char digits[20];
    const char *end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    put({digits, size_t(end - digits)});
}

void Dsv41HttpWriter::json_string(std::string_view text) {
    put("\"");
    for (size_t at = 0; at < text.size();) {
        const size_t plain = plain_bytes(text, at);
        put(text.substr(at, plain));
        at += plain;
        at += at < text.size() ? put_special(*this, text, at) : 0;
    }
    put("\"");
}

size_t Dsv41HttpWriter::begin_chunk() {
    const size_t mark = size_;
    put(chunk_room);
    return mark;
}

void Dsv41HttpWriter::end_chunk(size_t mark) {
    if (full_) {
        return;
    }
    // A chunk of no bytes would end the body, and one no eight digits count has no size to write.
    const size_t bytes = mark <= size_ && size_ - mark > chunk_room.size() ? size_ - mark - chunk_room.size() : 0;
    if (bytes == 0 || bytes > UINT32_MAX) {
        full_ = true;
        return;
    }
    constexpr std::string_view hex = "0123456789abcdef";
    for (size_t digit = 0; data_ && digit < 8; ++digit) {
        data_[mark + digit] = hex[bytes >> (28 - 4 * digit) & 15];
    }
    put("\r\n");
}

bool dsv41_http_response(Dsv41HttpWriter &out, const Dsv41HttpResponse &response) {
    const char *phrase = reason_phrase(response.status);
    if (!phrase) {
        return false;
    }
    out.put("HTTP/1.1 ");
    out.number(uint64_t(response.status));
    out.put(" ");
    out.put(phrase);
    out.put("\r\n");
    if (!response.content_type.empty()) {
        put_header(out, "Content-Type", response.content_type);
    }
    if (response.chunked) {
        put_header(out, "Transfer-Encoding", "chunked");
    } else {
        put_header(out, "Content-Length", uint64_t(response.content_length));
    }
    put_header(out, "Cache-Control", "no-store");
    if (response.close) {
        put_header(out, "Connection", "close");
    }
    if (response.retry_after != 0) {
        put_header(out, "Retry-After", uint64_t(response.retry_after));
    }
    if (response.challenge) {
        put_header(out, "WWW-Authenticate", "Bearer");
    }
    if (!response.allow.empty()) {
        put_header(out, "Allow", response.allow);
    }
    if (response.same_elsewhere) {
        put_header(out, "X-Dsv41-Same-Elsewhere", uint64_t(1));
    }
    out.put("\r\n");
    return true;
}

void dsv41_http_error_object(Dsv41HttpWriter &out, std::string_view message, std::string_view type,
                             std::string_view param, std::string_view code) {
    out.put("{\"error\": {\"message\": ");
    out.json_string(message);
    out.put(", \"type\": ");
    out.json_string(type);
    out.put(", \"param\": ");
    if (param.empty()) {
        out.put("null");
    } else {
        out.json_string(param);
    }
    out.put(", \"code\": ");
    out.json_string(code);
    out.put("}}");
}

bool dsv41_http_error(Dsv41HttpWriter &out, Dsv41HttpResponse response, std::string_view message, std::string_view type,
                      std::string_view param, std::string_view code) {
    Dsv41HttpWriter body = Dsv41HttpWriter::counting();
    dsv41_http_error_object(body, message, type, param, code);
    response.content_type = "application/json";
    response.content_length = body.size();
    response.chunked = false;
    if (!dsv41_http_response(out, response)) {
        return false;
    }
    dsv41_http_error_object(out, message, type, param, code);
    return true;
}

bool dsv41_http_refusal(Dsv41HttpWriter &out, Dsv41HttpError error) {
    Dsv41HttpResponse response{};
    response.status = dsv41_http_error_status(error);
    response.close = true;
    return dsv41_http_error(out, response, dsv41_http_error_name(error), "invalid_request_error", {},
                            dsv41_http_error_code(error));
}

size_t dsv41_sse_begin(Dsv41HttpWriter &out) {
    const size_t mark = out.begin_chunk();
    out.put("data: ");
    return mark;
}

void dsv41_sse_end(Dsv41HttpWriter &out, size_t mark) {
    out.put("\n\n");
    out.end_chunk(mark);
}

void dsv41_sse_done(Dsv41HttpWriter &out) {
    const size_t mark = dsv41_sse_begin(out);
    out.put("[DONE]");
    dsv41_sse_end(out, mark);
    out.put("0\r\n\r\n");
}

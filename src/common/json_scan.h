// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A reader over JSON text that allocates nothing, for a request's path: a value is the span of its text. json_check
// takes a text once, by RFC 8259 as parse_json reads it, and names what is wrong and where; everything else here
// steps through text that passed it.

#pragma once

#if defined(TT_LAB_JSON_BLOCKS)
#include <cstring>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#endif
#include <cstddef>
#include <cstdint>
#include <string_view>

enum class JsonError {
    none,
    end_of_text, // The text ends inside a value.
    bad_token,   // A byte that starts no value, or stands where a key, a colon, a comma or a bracket must.
    bad_number,
    unterminated_string,
    control_character, // A byte under 0x20 inside a string.
    bad_escape,
    lone_surrogate,
    too_deep,       // Arrays and objects nested past the caller's bound.
    trailing_bytes, // Something after the value.
};

inline const char *json_error_name(JsonError error) {
    constexpr const char *names[] = {
        "none",
        "the JSON ends inside a value",
        "a byte no JSON value has there",
        "a malformed JSON number",
        "an unterminated JSON string",
        "a control character in a JSON string",
        "a bad escape in a JSON string",
        "a lone surrogate in a JSON string",
        "JSON nested too deep",
        "bytes after the JSON value",
    };
    return names[size_t(error)];
}

struct JsonChecked {
    JsonError error;
    size_t at; // The offset of the byte the error names; with none, the offset after the value.
};

namespace json_scan {

inline size_t skip_space(std::string_view text, size_t at) {
    while (at < text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r')) {
        ++at;
    }
    return at;
}

inline bool hex4(std::string_view text, size_t at, uint32_t &value) {
    if (at > text.size() || text.size() - at < 4) {
        return false;
    }
    value = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char c = char(text[at + i] | 0x20);
        const bool digit = text[at + i] >= '0' && text[at + i] <= '9';
        if (!digit && (c < 'a' || c > 'f')) {
            return false;
        }
        value = value << 4 | uint32_t(digit ? c - '0' : c - 'a' + 10);
    }
    return true;
}

// The string whose opening quote is at `at`.
inline JsonChecked string(std::string_view text, size_t at) {
    constexpr std::string_view escapes = "\"\\/bfnrt";
    const size_t open = at;
    for (++at; at < text.size(); ++at) {
#if defined(TT_LAB_JSON_BLOCKS) && defined(__SSE2__)
        // Stop at the first quote, escape or control byte, leaving the existing
        // scalar path to validate it and report the exact offset. No overread.
        while (text.size() - at >= 16) {
            const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(text.data() + at));
            const auto low = _mm_set1_epi8(31);
            const auto control = _mm_cmpeq_epi8(_mm_max_epu8(v, low), low);
            const auto special = _mm_or_si128(_mm_cmpeq_epi8(v, _mm_set1_epi8('"')),
                                               _mm_cmpeq_epi8(v, _mm_set1_epi8('\\')));
            const unsigned mask = unsigned(_mm_movemask_epi8(_mm_or_si128(special, control)));
            if (mask) {
                at += unsigned(__builtin_ctz(mask));
                break;
            }
            at += 16;
        }
        if (at == text.size()) break;
#endif
        const char c = text[at];
        if (c == '"') {
            return {JsonError::none, at + 1};
        }
        if (uint8_t(c) < 0x20) {
            return {JsonError::control_character, at};
        }
        if (c != '\\') {
            continue;
        }
        const size_t escape = at++;
        if (at < text.size() && escapes.find(text[at]) != std::string_view::npos) {
            continue;
        }
        uint32_t code = 0;
        uint32_t low = 0;
        if (at >= text.size() || text[at] != 'u' || !hex4(text, at + 1, code)) {
            return {JsonError::bad_escape, escape};
        }
        at += 4;
        if (code < 0xd800 || code >= 0xe000) {
            continue;
        }
        // A high surrogate needs its low one behind it.
        if (code >= 0xdc00 || text.substr(at + 1, 2) != "\\u" || !hex4(text, at + 3, low) || low < 0xdc00 ||
            low >= 0xe000) {
            return {JsonError::lone_surrogate, escape};
        }
        at += 6;
    }
    return {JsonError::unterminated_string, open};
}

inline size_t digits(std::string_view text, size_t at) {
    while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
        ++at;
    }
    return at;
}

// The number at `at`.
inline JsonChecked number(std::string_view text, size_t at) {
    const size_t begin = at;
    at += text[at] == '-';
    const size_t whole = text.substr(at, 1) == "0" ? at + 1 : digits(text, at);
    if (whole == at) {
        return {at == begin ? JsonError::bad_token : JsonError::bad_number, begin};
    }
    at = whole;
    if (text.substr(at, 1) == ".") {
        const size_t fraction = digits(text, at + 1);
        if (fraction == at + 1) {
            return {JsonError::bad_number, begin};
        }
        at = fraction;
    }
    if (text.substr(at, 1) == "e" || text.substr(at, 1) == "E") {
        at += 1 + (text.substr(at + 1, 1) == "+" || text.substr(at + 1, 1) == "-");
        const size_t exponent = digits(text, at);
        if (exponent == at) {
            return {JsonError::bad_number, begin};
        }
        at = exponent;
    }
    return {JsonError::none, at};
}

inline JsonChecked value(std::string_view text, size_t at, int depth);

// Where a list's run of whole numbers ends: `at` is its close with `closed`, else its first item that is none.
struct JsonWholes {
    size_t at;
    bool closed;
};

// A list's items from the item at `at` on that are whole numbers written in digits alone (no sign, no leading zero,
// 18 digits at most), each to `each`(value): one pass over their bytes. The reader of any value takes the list from
// the first item that is none.
template<class Each> JsonWholes wholes(std::string_view text, size_t at, Each each) {
    for (;;) {
        size_t end = at;
        uint64_t whole = 0;
        while (end < text.size() && text[end] >= '0' && text[end] <= '9') {
            whole = whole * 10 + uint64_t(text[end] - '0');
            ++end;
        }
        const size_t count = end - at;
        if (count == 0 || count > 18 || (count > 1 && text[at] == '0')) {
            return {at, false};
        }
        const size_t behind = skip_space(text, end);
        if (behind == text.size() || (text[behind] != ',' && text[behind] != ']')) {
            return {at, false};
        }
        each(whole);
        if (text[behind] == ']') {
            return {behind, true};
        }
        at = skip_space(text, behind + 1);
    }
}

// What must stand at `at` after white space: one of `wanted`.
inline JsonChecked token(std::string_view text, size_t at, std::string_view wanted) {
    at = skip_space(text, at);
    if (at == text.size()) {
        return {JsonError::end_of_text, at};
    }
    return {wanted.find(text[at]) == std::string_view::npos ? JsonError::bad_token : JsonError::none, at};
}

// The array or object whose bracket is at `at`, with `depth` more levels allowed inside it.
inline JsonChecked container(std::string_view text, size_t at, int depth) {
    const bool object = text[at] == '{';
    const std::string_view close = object ? "}" : "]";
    JsonChecked next = token(text, at + 1, close);
    if (next.error == JsonError::none) {
        return {JsonError::none, next.at + 1};
    }
    next.at = at + 1;
    if (!object) {
        const JsonWholes run = wholes(text, skip_space(text, next.at), [](uint64_t) {});
        if (run.closed) {
            return {JsonError::none, run.at + 1};
        }
        next.at = run.at;
    }
    for (;;) {
        if (object) {
            next = token(text, next.at, "\"");
            next = next.error == JsonError::none ? string(text, next.at) : next;
            next = next.error == JsonError::none ? token(text, next.at, ":") : next;
            if (next.error != JsonError::none) {
                return next;
            }
            ++next.at;
        }
        next = value(text, next.at, depth);
        next = next.error == JsonError::none ? token(text, next.at, object ? ",}" : ",]") : next;
        if (next.error != JsonError::none) {
            return next;
        }
        if (text[next.at++] != ',') {
            return next;
        }
    }
}

inline JsonChecked value(std::string_view text, size_t at, int depth) {
    at = skip_space(text, at);
    if (at == text.size()) {
        return {JsonError::end_of_text, at};
    }
    if (text[at] == '{' || text[at] == '[') {
        return depth == 0 ? JsonChecked{JsonError::too_deep, at} : container(text, at, depth - 1);
    }
    if (text[at] == '"') {
        return string(text, at);
    }
    for (const std::string_view word : {"true", "false", "null"}) {
        if (text.substr(at, word.size()) == word) {
            return {JsonError::none, at + word.size()};
        }
    }
    return number(text, at);
}

} // namespace json_scan

// Checks that `text` is one JSON value with arrays and objects nested at most `depth` deep, by recursion no deeper.
inline JsonChecked json_check(std::string_view text, int depth) {
    const JsonChecked checked = json_scan::value(text, 0, depth);
    if (checked.error != JsonError::none) {
        return checked;
    }
    const size_t end = json_scan::skip_space(text, checked.at);
    return end == text.size() ? checked : JsonChecked{JsonError::trailing_bytes, end};
}

// What follows is for text json_check took.

// `text` without the white space around its value, which `checked` ends.
inline std::string_view json_value(std::string_view text, const JsonChecked &checked) {
    const size_t begin = json_scan::skip_space(text, 0);
    return text.substr(begin, checked.at - begin);
}

enum class JsonKind {
    null,
    boolean,
    number,
    string,
    array,
    object,
};

// The kind of a value by its first byte.
inline JsonKind json_kind(std::string_view value) {
    switch (value[0]) {
        case 'n':
            return JsonKind::null;
        case 't':
        case 'f':
            return JsonKind::boolean;
        case '"':
            return JsonKind::string;
        case '[':
            return JsonKind::array;
        case '{':
            return JsonKind::object;
        default:
            return JsonKind::number;
    }
}

// The items of an array or the members of an object, in order: next() moves to each and is false after the last.
struct JsonItems {
    explicit JsonItems(std::string_view container) : text(container), at(1) {}
    // From the item at `from` on, or the container's close.
    JsonItems(std::string_view container, size_t from) : text(container), at(from) {}

    bool next() {
        at = json_scan::skip_space(text, at);
        if (text[at] == ']' || text[at] == '}') {
            return false;
        }
        at = json_scan::skip_space(text, at + (text[at] == ','));
        if (text[0] == '{') {
            const size_t key_end = json_scan::string(text, at).at;
            key = text.substr(at, key_end - at);
            at = json_scan::skip_space(text, json_scan::skip_space(text, key_end) + 1);
        }
        const size_t end = json_scan::value(text, at, int(text.size())).at;
        value = text.substr(at, end - at);
        at = end;
        return true;
    }

    std::string_view key; // A member's key, a string as written.
    std::string_view value;

  private:
    std::string_view text;
    size_t at;
};

// A list's leading items that are whole numbers written in digits alone (json_scan::wholes), each to `each`(value):
// where JsonItems reads the list's other items from.
template<class Each> size_t json_wholes(std::string_view list, Each each) {
    return json_scan::wholes(list, json_scan::skip_space(list, 1), each).at;
}

// The code point the escape of a string as written stands for, a surrogate pair as one; `at` is the escape's
// backslash and moves to its last byte.
inline uint32_t json_escape(std::string_view written, size_t &at) {
    constexpr std::string_view escapes = "\"\\/bfnrt", escaped = "\"\\/\b\f\n\r\t";
    const size_t escape = escapes.find(written[++at]);
    if (escape != std::string_view::npos) {
        return uint8_t(escaped[escape]);
    }
    uint32_t code = 0;
    uint32_t low = 0;
    json_scan::hex4(written, at + 1, code);
    at += 4;
    if (code < 0xd800 || code >= 0xdc00) {
        return code;
    }
    json_scan::hex4(written, at + 3, low);
    at += 6;
    return 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
}

// Writes `code` as UTF-8 to `out`, which holds 4 bytes, and returns its bytes.
inline size_t json_utf8(uint32_t code, char *out) {
    if (code <= 0x7f) {
        out[0] = char(code);
        return 1;
    }
    if (code <= 0x7ff) {
        out[0] = char(0xc0 | code >> 6);
        out[1] = char(0x80 | (code & 0x3f));
        return 2;
    }
    if (code <= 0xffff) {
        out[0] = char(0xe0 | code >> 12);
        out[1] = char(0x80 | (code >> 6 & 0x3f));
        out[2] = char(0x80 | (code & 0x3f));
        return 3;
    }
    out[0] = char(0xf0 | code >> 18);
    out[1] = char(0x80 | (code >> 12 & 0x3f));
    out[2] = char(0x80 | (code >> 6 & 0x3f));
    out[3] = char(0x80 | (code & 0x3f));
    return 4;
}

// Writes the bytes a string as written (with its quotes) stands for to `out` unless it is null, and returns their
// count, never more than the bytes between the quotes.
inline size_t json_string(std::string_view written, char *out) {
    size_t size = 0;
    for (size_t at = 1; at + 1 < written.size(); ++at) {
#if defined(TT_LAB_JSON_BLOCKS)
        if (written.size() - at > 16 && written[at] != '\\') {
            const size_t end = written.size() - 1;
            const size_t escape = written.find('\\', at);
            const size_t next = escape == std::string_view::npos ? end : escape;
            if (out) std::memmove(out + size, written.data() + at, next - at);
            size += next - at;
            if (next == end) break;
            at = next;
        }
#endif
        char bytes[4] = {written[at]};
        const size_t count = written[at] == '\\' ? json_utf8(json_escape(written, at), bytes) : 1;
        for (size_t i = 0; out && i < count; ++i) {
            out[size + i] = bytes[i];
        }
        size += count;
    }
    return size;
}

// Whether a string as written stands for `text`, which is no longer than 64 bytes.
inline bool json_string_is(std::string_view written, std::string_view text) {
    if (written.find('\\') == std::string_view::npos) {
        return written.substr(1, written.size() - 2) == text;
    }
    char decoded[64];
    return text.size() <= sizeof(decoded) && json_string(written, nullptr) == text.size() &&
           std::string_view(decoded, json_string(written, decoded)) == text;
}

// The value of an object's last member named `key`, as Python's json module keeps it, or nothing without one.
inline std::string_view json_member(std::string_view object, std::string_view key) {
    std::string_view found;
    for (JsonItems members(object); members.next();) {
        if (json_string_is(members.key, key)) {
            found = members.value;
        }
    }
    return found;
}

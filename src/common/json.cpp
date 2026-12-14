// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "common/json.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace {

struct JsonParser {
    static constexpr int max_depth = 64;
    std::string_view text;
    size_t at = 0;

    [[noreturn]] void fail(const char *what) const {
        throw std::runtime_error("invalid JSON at byte " + std::to_string(at) + ": " + what);
    }

    void skip_space() {
        while (at < text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r')) {
            ++at;
        }
    }

    bool consume(std::string_view word) {
        if (text.substr(at, word.size()) != word) {
            return false;
        }
        at += word.size();
        return true;
    }

    uint32_t hex4() {
        if (at + 4 > text.size()) {
            fail("short \\u escape");
        }
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            constexpr std::string_view digits = "0123456789abcdefABCDEF";
            const size_t digit = digits.find(text[at++]);
            if (digit == std::string_view::npos) {
                fail("bad \\u escape");
            }
            value = value << 4 | uint32_t(digit < 16 ? digit : digit - 6);
        }
        return value;
    }

    std::string string() {
        constexpr std::string_view escapes = "\"\\/bfnrt", escaped = "\"\\/\b\f\n\r\t";
        ++at;
        std::string out;
        for (;;) {
            if (at >= text.size()) {
                fail("unterminated string");
            }
            const char c = text[at++];
            if (c == '"') {
                return out;
            }
            if (uint8_t(c) < 0x20) {
                fail("control character in string");
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            const size_t escape = at < text.size() ? escapes.find(text[at++]) : std::string_view::npos;
            if (escape != std::string_view::npos) {
                out.push_back(escaped[escape]);
                continue;
            }
            if (text[at - 1] != 'u') {
                fail("bad escape");
            }
            uint32_t code = hex4();
            if (code >= 0xdc00 && code < 0xe000) {
                fail("unpaired surrogate");
            }
            if (code >= 0xd800 && code < 0xdc00) {
                const uint32_t low = consume("\\u") ? hex4() : 0;
                if (low < 0xdc00 || low >= 0xe000) {
                    fail("unpaired surrogate");
                }
                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
            }
            append_utf8(out, code);
        }
    }

    bool digits() {
        const size_t begin = at;
        while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
            ++at;
        }
        return at > begin;
    }

    // The RFC 8259 number at `at`, as its text.
    std::string_view number() {
        const size_t begin = at;
        consume("-");
        if (!consume("0") && !digits()) {
            fail("unexpected character");
        }
        if (consume(".") && !digits()) {
            fail("bad number");
        }
        if (consume("e") || consume("E")) {
            if (!consume("+")) {
                consume("-");
            }
            if (!digits()) {
                fail("bad number");
            }
        }
        return text.substr(begin, at - begin);
    }

    // The object whose '{' is at `at`.
    Json object(int depth) {
        Json json;
        json.type = Json::Type::object;
        ++at;
        skip_space();
        if (consume("}")) {
            return json;
        }
        do {
            skip_space();
            if (at >= text.size() || text[at] != '"') {
                fail("expected a key");
            }
            std::string key = string();
            skip_space();
            if (!consume(":")) {
                fail("expected ':'");
            }
            json.fields.emplace_back(std::move(key), value(depth + 1));
            skip_space();
        } while (consume(","));
        if (!consume("}")) {
            fail("expected '}'");
        }
        return json;
    }

    // The array whose '[' is at `at`.
    Json array(int depth) {
        Json json;
        json.type = Json::Type::array;
        ++at;
        skip_space();
        if (consume("]")) {
            return json;
        }
        do {
            json.items.push_back(value(depth + 1));
            skip_space();
        } while (consume(","));
        if (!consume("]")) {
            fail("expected ']'");
        }
        return json;
    }

    Json scalar() {
        Json json;
        if (text[at] == '"') {
            json.type = Json::Type::string;
            json.text = string();
            return json;
        }
        if (consume("null")) {
            return json;
        }
        const bool yes = consume("true");
        if (yes || consume("false")) {
            json.type = Json::Type::boolean;
            json.boolean = yes;
            return json;
        }
        json.type = Json::Type::number;
        json.text = number();
        json.number = std::strtod(json.text.c_str(), nullptr);
        if (!std::isfinite(json.number)) {
            fail("number out of range");
        }
        return json;
    }

    // `depth` containers enclose the value: a container at max_depth of them is too deep.
    Json value(int depth) {
        skip_space();
        if (at >= text.size()) {
            fail("unexpected end");
        }
        const bool container = text[at] == '{' || text[at] == '[';
        if (!container) {
            return scalar();
        }
        if (depth >= max_depth) {
            fail("nesting too deep");
        }
        return text[at] == '{' ? object(depth) : array(depth);
    }

    // Rejects bytes that are not UTF-8 (overlong forms, surrogates and code points past U+10FFFF among them), so one
    // name has one spelling.
    void require_utf8() {
        constexpr uint32_t smallest[5] = {0, 0, 0x80, 0x800, 0x10000};
        for (at = 0; at < text.size();) {
            const uint8_t lead = uint8_t(text[at]);
            const size_t length = lead < 0x80 ? 1 : lead >> 5 == 6 ? 2 : lead >> 4 == 14 ? 3 : lead >> 3 == 30 ? 4 : 0;
            if (!length || at + length > text.size()) {
                fail("not UTF-8");
            }
            uint32_t code = length == 1 ? lead : lead & (0x7fu >> length);
            for (size_t i = 1; i < length; ++i) {
                const uint8_t next = uint8_t(text[at + i]);
                if (next >> 6 != 2) {
                    fail("not UTF-8");
                }
                code = code << 6 | (next & 0x3fu);
            }
            if (code < smallest[length] || code > 0x10ffff || (code >= 0xd800 && code < 0xe000)) {
                fail("not UTF-8");
            }
            at += length;
        }
        at = 0;
    }

    Json document() {
        require_utf8();
        Json json = value(0);
        skip_space();
        if (at != text.size()) {
            fail("trailing characters");
        }
        return json;
    }
};

} // namespace

Json parse_json(std::string_view text) {
    JsonParser parser{text};
    return parser.document();
}

const Json &json_field(const Json &object, std::string_view key, Json::Type type) {
    const Json *value = object.type == Json::Type::object ? object.find(key) : nullptr;
    if (!value || value->type != type) {
        throw std::runtime_error("JSON field " + std::string(key) + " is missing or has the wrong type");
    }
    return *value;
}

int64_t json_integer(const Json &value, int64_t minimum, int64_t maximum) {
    if (value.type != Json::Type::number || value.text.find_first_of(".eE") != std::string::npos) {
        throw std::runtime_error("JSON value is not an integer");
    }
    errno = 0;
    char *end = nullptr;
    const long long result = std::strtoll(value.text.c_str(), &end, 10);
    if (errno != 0 || *end != 0 || result < minimum || result > maximum) {
        throw std::runtime_error("JSON integer " + value.text + " is out of range");
    }
    return int64_t(result);
}

void append_utf8(std::string &result, uint32_t codepoint) {
    if (codepoint <= 0x7f) {
        result.push_back(char(codepoint));
    } else if (codepoint <= 0x7ff) {
        result.push_back(char(0xc0 | (codepoint >> 6)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
        result.push_back(char(0xe0 | (codepoint >> 12)));
        result.push_back(char(0x80 | ((codepoint >> 6) & 0x3f)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    } else {
        result.push_back(char(0xf0 | (codepoint >> 18)));
        result.push_back(char(0x80 | ((codepoint >> 12) & 0x3f)));
        result.push_back(char(0x80 | ((codepoint >> 6) & 0x3f)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    }
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct Json {
    enum class Type {
        null,
        boolean,
        number,
        string,
        array,
        object
    };
    Type type = Type::null;
    bool boolean = false;
    double number = 0.0;
    std::string text; // A string's value or a number's JSON text.
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    // The last field named `key`, as Python's json module keeps it.
    const Json *find(std::string_view key) const {
        for (auto field = fields.rbegin(); field != fields.rend(); ++field) {
            if (field->first == key) {
                return &field->second;
            }
        }
        return nullptr;
    }
};

// Parses one JSON document; throws std::runtime_error when `text` is not one.
Json parse_json(std::string_view text);

// The field `key` of `object` with type `type`; throws when it is absent or has another type.
const Json &json_field(const Json &object, std::string_view key, Json::Type type);

// The integer value of `value`; throws unless it is a number with an integral value in [minimum, maximum].
int64_t json_integer(const Json &value, int64_t minimum, int64_t maximum);

// Appends `codepoint` as UTF-8.
void append_utf8(std::string &result, uint32_t codepoint);

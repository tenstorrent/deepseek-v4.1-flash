// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_serve.h"

#include "vision/dsv41_image_wire.h"
#include "serve/dsv41_reply_reuse.h"
#include "common/sha256.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

using Error = Dsv41FieldError;
constexpr size_t npos = std::string_view::npos;

struct Refusal {
    const char *code;
    const char *name;
    int status;
};

static_assert(size_t(Error::stop_too_long) + 1 == dsv41_field_errors);

constexpr Refusal refusals[dsv41_field_errors] = {
    {"none", "none", 0},
    {"json", "the body is not JSON", 400},
    {"not_object", "the body is not a JSON object", 400},
    {"repeated_field", "a field stands twice", 400},
    {"unknown_field", "a field the server does not know", 400},
    {"missing_field", "a field the request must have is absent", 400},
    {"field_type", "a value of a JSON type the field does not take", 400},
    {"field_value", "a value the field does not take", 400},
    {"model_not_found", "the model is not the one this server serves", 404},
    {"limit_mismatch", "max_tokens and max_completion_tokens say two limits", 400},
    {"effort_without_thinking", "a reasoning_effort with thinking disabled", 400},
    {"not_served", "a value the server does not serve: the field is taken at its default alone", 400},
    {"not_covered", "a value the server's device does not cover yet: the field is taken at its default alone", 400},
    {"too_many_stops", "more than 4 stop strings", 400},
    {"stop_too_long", "a stop string longer than the server takes", 400},
};

const Refusal &refusal(Error error) {
    return refusals[size_t(error) < dsv41_field_errors ? size_t(error) : 0];
}

// Accepted and not acted on. Nothing is here by default: a field joins with the reason it cannot change a reply.
constexpr Dsv41Inert inert[] = {
    {"metadata", "", "an object", "a client's tags: the server stores nothing"},
    {"service_tier", "", "\"auto\" or \"default\"", "one tier is served, and both name it"},
    {"stream_options", "include_usage", "true or false",
     "a stream's last chunk holds the usage whether it is asked for or not"},
    {"stop", "", "the end token's text",
     "every reply ends at the end token and no content holds its text; the other stop strings are acted on"},
    {"reasoning", "max_tokens", "a whole number over 0",
     "the model's reasoning is held to no budget of its own: the reply's max_tokens bounds reasoning and content "
     "together"},
};

// A body's read in progress.
struct Taking {
    Taking(Dsv41Route route_, const Dsv41FieldRules &rules_, Dsv41ChatFields &fields_, char *stop_room_)
        : route(route_), rules(rules_), fields(fields_), stop_room(stop_room_) {}

    const Dsv41Route route;
    const Dsv41FieldRules &rules;
    Dsv41ChatFields &fields;
    char *stop_room;
    size_t stop_bytes = 0;   // Of the room, laid.
    std::string_view member; // The member of the field in hand that a refusal is about.
    bool model = false;
    bool switched = false; // The thinking switch is written, by one of the fields that write it.
    // The field, and its member, that wrote the effort; none: empty.
    std::string_view effort_field, effort_member;
    bool has_max_tokens = false, has_max_completion = false;
    uint64_t max_tokens = 0, max_completion = 0;
};

bool is(std::string_view value, JsonKind kind) {
    return json_kind(value) == kind;
}

// A string as written, between its quotes.
std::string_view unquoted(std::string_view written) {
    return written.substr(1, written.size() - 2);
}

// A key as a refusal names it: as written, its first 64 bytes.
std::string_view named(std::string_view key) {
    return unquoted(key).substr(0, 64);
}

// The members of `object` that `names` names into `values`, each at most once and a null as an absent one. A member
// not named is refused, and taking.member says which.
Error members_of(std::string_view object, std::initializer_list<std::string_view> names, std::string_view *values,
                 Taking &taking) {
    size_t seen = 0;
    for (JsonItems members(object); members.next();) {
        const std::string_view *found = std::find_if(
            names.begin(), names.end(), [&](std::string_view name) { return json_string_is(members.key, name); });
        if (found == names.end()) {
            taking.member = named(members.key);
            return Error::unknown_field;
        }
        const size_t index = size_t(found - names.begin());
        taking.member = *found;
        if (seen >> index & 1) {
            return Error::repeated_field;
        }
        seen |= size_t(1) << index;
        values[index] = members.value == "null" ? std::string_view() : members.value;
    }
    taking.member = {};
    return Error::none;
}

// A JSON number written without a fraction or an exponent.
bool is_integer(std::string_view value) {
    return is(value, JsonKind::number) && value.find_first_of(".eE") == npos;
}

template<class Number> bool parsed(std::string_view value, Number &number) {
    const std::from_chars_result result = std::from_chars(value.data(), value.data() + value.size(), number);
    return result.ec == std::errc() && result.ptr == value.data() + value.size();
}

// A number of `low` to `high`.
Error real(std::string_view value, double low, double high, float &number) {
    double read = 0.0;
    if (!is(value, JsonKind::number)) {
        return Error::field_type;
    }
    if (!parsed(value, read) || !(read >= low && read <= high)) {
        return Error::field_value;
    }
    number = float(read);
    return Error::none;
}

// An integer of `low` to `high`.
Error whole(std::string_view value, uint64_t low, uint64_t high, uint64_t &number) {
    if (!is_integer(value)) {
        return Error::field_type;
    }
    return parsed(value, number) && number >= low && number <= high ? Error::none : Error::field_value;
}

Error boolean(std::string_view value, bool &flag) {
    if (!is(value, JsonKind::boolean)) {
        return Error::field_type;
    }
    flag = value == "true";
    return Error::none;
}

// The field is off its identity value: it needs `can` of the device.
void need(Taking &taking, uint32_t can, bool off_identity) {
    taking.fields.needs |= off_identity ? can : 0u;
}

Error take_model(std::string_view value, Taking &taking) {
    if (!is(value, JsonKind::string)) {
        return Error::field_type;
    }
    taking.model = true;
    return json_string_is(value, taking.rules.model) ? Error::none : Error::model_not_found;
}

Error take_messages(std::string_view value, Taking &taking) {
    taking.fields.messages = value;
    return is(value, JsonKind::array) ? Error::none : Error::field_type;
}

// A declaration's function.strict into `strict`, which stays where it is absent or null. What is no declaration
// is dsv41_chat_load's to refuse.
Error take_tool_strict(std::string_view declaration, bool &strict) {
    const std::string_view function =
        is(declaration, JsonKind::object) ? json_member(declaration, "function") : std::string_view();
    const bool declared = !function.empty() && is(function, JsonKind::object);
    const std::string_view written = declared ? json_member(function, "strict") : std::string_view();
    return written.empty() || written == "null" ? Error::none : boolean(written, strict);
}

Error take_tools(std::string_view value, Taking &taking) {
    taking.fields.tools = value;
    taking.fields.sampling.tools = value;
    if (!is(value, JsonKind::array)) {
        return Error::field_type;
    }
    taking.member = "function.strict";
    for (JsonItems tools(value); tools.next();) {
        bool strict = false;
        if (const Error error = take_tool_strict(tools.value, strict); error != Error::none) {
            return error;
        }
        taking.fields.tools_strict = taking.fields.tools_strict || strict;
    }
    taking.member = {};
    return Error::none;
}

// {"type": "function", "function": {"name": NAME}}.
Error take_named_tool(std::string_view value, Taking &taking) {
    std::string_view outer[2], name;
    if (const Error error = members_of(value, {"type", "function"}, outer, taking); error != Error::none) {
        return error;
    }
    taking.member = "type";
    if (outer[0].empty() || !is(outer[0], JsonKind::string)) {
        return outer[0].empty() ? Error::missing_field : Error::field_type;
    }
    if (!json_string_is(outer[0], "function")) {
        return Error::field_value;
    }
    taking.member = "function";
    if (outer[1].empty() || !is(outer[1], JsonKind::object)) {
        return outer[1].empty() ? Error::missing_field : Error::field_type;
    }
    if (const Error error = members_of(outer[1], {"name"}, &name, taking); error != Error::none) {
        return error;
    }
    taking.member = "name";
    if (name.empty() || !is(name, JsonKind::string)) {
        return name.empty() ? Error::missing_field : Error::field_type;
    }
    if (unquoted(name).empty()) {
        return Error::field_value;
    }
    taking.member = {};
    taking.fields.sampling.tool_choice = Dsv41ToolChoice::named;
    taking.fields.sampling.tool = name;
    return Error::none;
}

Error take_tool_choice_word(std::string_view value, Taking &taking) {
    constexpr struct {
        std::string_view word;
        Dsv41ToolChoice choice;
    } words[] = {
        {"auto", Dsv41ToolChoice::automatic},
        {"none", Dsv41ToolChoice::none},
        {"required", Dsv41ToolChoice::required},
    };
    for (const auto &known : words) {
        if (json_string_is(value, known.word)) {
            taking.fields.sampling.tool_choice = known.choice;
            return Error::none;
        }
    }
    return Error::field_value;
}

Error take_tool_choice(std::string_view value, Taking &taking) {
    if (!is(value, JsonKind::string) && !is(value, JsonKind::object)) {
        return Error::field_type;
    }
    const Error error =
        is(value, JsonKind::string) ? take_tool_choice_word(value, taking) : take_named_tool(value, taking);
    need(taking, dsv41_can_tool_choice, taking.fields.sampling.tool_choice != Dsv41ToolChoice::automatic);
    return error;
}

Error take_stream(std::string_view value, Taking &taking) {
    return boolean(value, taking.fields.stream);
}

Error take_stream_options(std::string_view value, Taking &taking) {
    std::string_view include_usage;
    bool unread = false;
    if (!is(value, JsonKind::object)) {
        return Error::field_type;
    }
    if (const Error error = members_of(value, {"include_usage"}, &include_usage, taking); error != Error::none) {
        return error;
    }
    taking.member = include_usage.empty() ? std::string_view() : "include_usage";
    return include_usage.empty() ? Error::none : boolean(include_usage, unread);
}

Error take_temperature(std::string_view value, Taking &taking) {
    const Error error = real(value, 0.0, 2.0, taking.fields.sampling.temperature);
    need(taking, dsv41_can_temperature, taking.fields.sampling.temperature != 1.0f);
    return error;
}

Error take_top_p(std::string_view value, Taking &taking) {
    const Error error = real(value, 0.0, 1.0, taking.fields.sampling.top_p);
    need(taking, dsv41_can_top_p, taking.fields.sampling.top_p != 1.0f);
    return error;
}

Error take_top_k(std::string_view value, Taking &taking) {
    uint64_t top_k = 0;
    const Error error = whole(value, 0, UINT32_MAX, top_k);
    taking.fields.sampling.top_k = uint32_t(top_k);
    need(taking, dsv41_can_top_k, top_k != 0);
    return error;
}

Error take_presence_penalty(std::string_view value, Taking &taking) {
    const Error error = real(value, -2.0, 2.0, taking.fields.sampling.presence_penalty);
    need(taking, dsv41_can_presence_penalty, taking.fields.sampling.presence_penalty != 0.0f);
    return error;
}

Error take_frequency_penalty(std::string_view value, Taking &taking) {
    const Error error = real(value, -2.0, 2.0, taking.fields.sampling.frequency_penalty);
    need(taking, dsv41_can_frequency_penalty, taking.fields.sampling.frequency_penalty != 0.0f);
    return error;
}

// Any integer an int64_t or a uint64_t holds: its 64 bits are the seed.
Error take_seed(std::string_view value, Taking &taking) {
    uint64_t seed = 0;
    int64_t negative = 0;
    if (!is_integer(value)) {
        return Error::field_type;
    }
    if (!parsed(value, seed) && !parsed(value, negative)) {
        return Error::field_value;
    }
    taking.fields.sampling.seed = negative < 0 ? uint64_t(negative) : seed;
    taking.fields.seeded = true;
    need(taking, dsv41_can_seed, true);
    return Error::none;
}

Error take_max_tokens(std::string_view value, Taking &taking) {
    taking.has_max_tokens = true;
    return whole(value, 1, UINT32_MAX, taking.max_tokens);
}

Error take_max_completion_tokens(std::string_view value, Taking &taking) {
    taking.has_max_completion = true;
    return whole(value, 1, UINT32_MAX, taking.max_completion);
}

// One stop string, laid in the room past the stops before it. The room holds dsv41_request_stops strings of
// rules.stop_bytes, and take_stop gives this no more than that many.
Error take_stop_string(std::string_view written, Taking &taking) {
    if (!is(written, JsonKind::string)) {
        return Error::field_type;
    }
    // The end token's text: accepted and not acted on, as the inert list says.
    if (json_string_is(written, taking.rules.end_text)) {
        return Error::none;
    }
    const size_t size = json_string(written, nullptr);
    if (size == 0) {
        return Error::field_value;
    }
    if (size > taking.rules.stop_bytes) {
        return Error::stop_too_long;
    }
    char *laid = taking.stop_room + taking.stop_bytes;
    json_string(written, laid);
    taking.fields.stops[taking.fields.stop_count++] = {laid, size};
    taking.stop_bytes += size;
    return Error::none;
}

Error take_stop(std::string_view value, Taking &taking) {
    if (is(value, JsonKind::string)) {
        return take_stop_string(value, taking);
    }
    if (!is(value, JsonKind::array)) {
        return Error::field_type;
    }
    size_t count = 0;
    Error error = Error::none;
    for (JsonItems items(value); error == Error::none && items.next();) {
        error = count++ == dsv41_request_stops ? Error::too_many_stops : take_stop_string(items.value, taking);
    }
    return error;
}

Error take_n(std::string_view value, Taking &taking) {
    uint64_t n = 0;
    const Error error = whole(value, 1, UINT64_MAX, n);
    return error != Error::none || n == 1 ? error : Error::not_served;
}

Error take_logprobs(std::string_view value, Taking &taking) {
    bool logprobs = false;
    const Error error = boolean(value, logprobs);
    return logprobs ? Error::not_served : error;
}

Error take_top_logprobs(std::string_view value, Taking &taking) {
    return is_integer(value) ? Error::not_served : Error::field_type;
}

Error take_logit_bias(std::string_view value, Taking &taking) {
    if (!is(value, JsonKind::object)) {
        return Error::field_type;
    }
    return JsonItems(value).next() ? Error::not_served : Error::none;
}

// {"name": NAME, "schema": SCHEMA} and perhaps "description" and "strict". The name and the description are a
// client's labels: they are held to their type and laid nowhere.
Error take_json_schema(std::string_view value, Taking &taking) {
    std::string_view members[4];
    if (!is(value, JsonKind::object)) {
        return Error::field_type;
    }
    if (const Error error = members_of(value, {"name", "description", "schema", "strict"}, members, taking);
        error != Error::none) {
        return error;
    }
    const std::string_view name = members[0], description = members[1], schema = members[2], strict = members[3];
    taking.member = "json_schema.name";
    if (name.empty() || !is(name, JsonKind::string)) {
        return name.empty() ? Error::missing_field : Error::field_type;
    }
    taking.member = "json_schema.description";
    if (!description.empty() && !is(description, JsonKind::string)) {
        return Error::field_type;
    }
    taking.member = "json_schema.schema";
    if (schema.empty() || !is(schema, JsonKind::object)) {
        return schema.empty() ? Error::missing_field : Error::field_type;
    }
    taking.member = "json_schema.strict";
    taking.fields.sampling.schema = schema;
    return strict.empty() ? Error::none : boolean(strict, taking.fields.strict);
}

Error take_response_format(std::string_view value, Taking &taking) {
    std::string_view members[2];
    if (!is(value, JsonKind::object)) {
        return Error::field_type;
    }
    if (const Error error = members_of(value, {"type", "json_schema"}, members, taking); error != Error::none) {
        return error;
    }
    const std::string_view type = members[0], schema = members[1];
    taking.member = "type";
    if (type.empty() || !is(type, JsonKind::string)) {
        return type.empty() ? Error::missing_field : Error::field_type;
    }
    const bool by_schema = json_string_is(type, "json_schema"), object = json_string_is(type, "json_object");
    if (!by_schema && !object && !json_string_is(type, "text")) {
        return Error::field_value;
    }
    taking.member = "json_schema";
    if (by_schema == schema.empty()) {
        return by_schema ? Error::missing_field : Error::field_value;
    }
    if (by_schema) {
        if (const Error error = take_json_schema(schema, taking); error != Error::none) {
            return error;
        }
    }
    taking.member = {};
    taking.fields.sampling.format = by_schema ? Dsv41Format::json_schema
                                    : object  ? Dsv41Format::json_object
                                              : Dsv41Format::text;
    need(taking, dsv41_can_json_schema, by_schema);
    need(taking, dsv41_can_json_object, object);
    return Error::none;
}

Error take_parallel_tool_calls(std::string_view value, Taking &taking) {
    bool parallel = true;
    const Error error = boolean(value, parallel);
    taking.fields.sampling.serial_calls = !parallel;
    need(taking, dsv41_can_serial_calls, !parallel);
    return error;
}

// One switch, written by `thinking`, by a member of `chat_template_kwargs`, by `reasoning`'s enabled or by an effort
// of "none": a body may write one value under several of them, as a client that serves several servers does, and
// two values are refused, or two readers could take either.
Error lay_thinking(Taking &taking, bool enabled) {
    if (taking.switched && taking.fields.variables.thinking != enabled) {
        return Error::repeated_field;
    }
    taking.switched = true;
    taking.fields.variables.thinking = enabled;
    return Error::none;
}

Error take_thinking(std::string_view value, Taking &taking) {
    std::string_view type;
    if (!is(value, JsonKind::object)) {
        return Error::field_type;
    }
    if (const Error error = members_of(value, {"type"}, &type, taking); error != Error::none) {
        return error;
    }
    taking.member = "type";
    if (type.empty() || !is(type, JsonKind::string)) {
        return type.empty() ? Error::missing_field : Error::field_type;
    }
    const bool enabled = json_string_is(type, "enabled");
    if (!enabled && !json_string_is(type, "disabled")) {
        return Error::field_value;
    }
    taking.member = {};
    return lay_thinking(taking, enabled);
}

// The template's switch as other servers' clients write it: {"enable_thinking": BOOLEAN} or {"thinking": BOOLEAN},
// or both names with one value, as a client that serves several templates writes it. Two values are refused, and
// the refusal names the second.
Error take_chat_template_kwargs(std::string_view value, Taking &taking) {
    std::string_view written[2];
    bool enabled = false, first = false;
    if (!is(value, JsonKind::object)) {
        return Error::field_type;
    }
    if (const Error error = members_of(value, {"enable_thinking", "thinking"}, written, taking); error != Error::none) {
        return error;
    }
    const bool both = !written[0].empty() && !written[1].empty();
    const size_t at = both || written[0].empty() ? 1 : 0;
    if (written[at].empty()) {
        return Error::none;
    }
    taking.member = "enable_thinking";
    if (const Error error = both ? boolean(written[0], first) : Error::none; error != Error::none) {
        return error;
    }
    taking.member = at == 0 ? "enable_thinking" : "thinking";
    if (const Error error = boolean(written[at], enabled); error != Error::none) {
        return error;
    }
    if (both && first != enabled) {
        return Error::repeated_field;
    }
    return lay_thinking(taking, enabled);
}

// An effort as a body writes it and the template's name it is taken as: the template's four, and of an API aggregator's
// levels minimal as the least of them and xhigh as the most.
constexpr struct {
    std::string_view written, name;
} efforts[] = {
    {"minimal", "low"}, {"low", "low"}, {"medium", "medium"}, {"high", "high"}, {"xhigh", "max"}, {"max", "max"},
};

// One effort, written by `reasoning_effort` or by `reasoning`'s effort (`field` and `member`): a body writes it
// once, as the switch. "none" is no effort: it is the switch, off.
Error lay_effort(std::string_view value, std::string_view field, std::string_view member, Taking &taking) {
    if (!is(value, JsonKind::string)) {
        return Error::field_type;
    }
    if (json_string_is(value, "none")) {
        return lay_thinking(taking, false);
    }
    const auto *effort = std::find_if(std::begin(efforts), std::end(efforts),
                                      [&](const auto &level) { return json_string_is(value, level.written); });
    if (effort == std::end(efforts)) {
        return Error::field_value;
    }
    if (!taking.effort_field.empty()) {
        return Error::repeated_field;
    }
    taking.effort_field = field;
    taking.effort_member = member;
    taking.fields.variables.reasoning_effort = dsv41_reasoning_effort(effort->name);
    return Error::none;
}

Error take_reasoning_effort(std::string_view value, Taking &taking) {
    return lay_effort(value, "reasoning_effort", {}, taking);
}

// The reply holds no reasoning's text where `include_reasoning` is false or `reasoning`'s exclude true, either one:
// vllm-router writes `include_reasoning` true into every body it forwards, so a true there is no client's word
// against an exclude.
Error take_include_reasoning(std::string_view value, Taking &taking) {
    bool included = true;
    const Error error = boolean(value, included);
    taking.fields.reasoning_excluded |= !included;
    return error;
}

Error take_reasoning_enabled(std::string_view value, Taking &taking) {
    bool enabled = false;
    const Error error = boolean(value, enabled);
    return error != Error::none ? error : lay_thinking(taking, enabled);
}

Error take_reasoning_level(std::string_view value, Taking &taking) {
    return lay_effort(value, "reasoning", "effort", taking);
}

// Accepted and not acted on, as the inert list says.
Error take_reasoning_budget(std::string_view value, Taking &taking) {
    uint64_t tokens = 0;
    return whole(value, 1, UINT64_MAX, tokens);
}

Error take_reasoning_exclude(std::string_view value, Taking &taking) {
    bool excluded = false;
    const Error error = boolean(value, excluded);
    taking.fields.reasoning_excluded |= excluded;
    return error;
}

// An API aggregator's object, each member as the field that says the same: {"enabled": BOOLEAN} is the thinking
// switch, {"effort": LEVEL} a `reasoning_effort`, {"exclude": BOOLEAN} an `include_reasoning` of the other value, and
// {"max_tokens": N} a budget the server does not hold the reasoning to.
Error take_reasoning(std::string_view value, Taking &taking) {
    constexpr struct {
        std::string_view name;
        Error (*take)(std::string_view value, Taking &taking);
    } members[] = {
        {"enabled", take_reasoning_enabled},
        {"effort", take_reasoning_level},
        {"max_tokens", take_reasoning_budget},
        {"exclude", take_reasoning_exclude},
    };
    std::string_view written[std::size(members)];
    if (!is(value, JsonKind::object)) {
        return Error::field_type;
    }
    if (const Error error =
            members_of(value, {members[0].name, members[1].name, members[2].name, members[3].name}, written, taking);
        error != Error::none) {
        return error;
    }
    for (size_t i = 0; i < std::size(members); ++i) {
        taking.member = members[i].name;
        const Error error = written[i].empty() ? Error::none : members[i].take(written[i], taking);
        if (error != Error::none) {
            return error;
        }
    }
    taking.member = {};
    return Error::none;
}

Error take_user(std::string_view value, Taking &taking) {
    if (!is(value, JsonKind::string)) {
        return Error::field_type;
    }
    taking.fields.user = unquoted(value);
    return Error::none;
}

Error take_store(std::string_view value, Taking &taking) {
    bool store = false;
    const Error error = boolean(value, store);
    return store ? Error::not_served : error;
}

Error take_metadata(std::string_view value, Taking &taking) {
    return is(value, JsonKind::object) ? Error::none : Error::field_type;
}

Error take_service_tier(std::string_view value, Taking &taking) {
    if (!is(value, JsonKind::string)) {
        return Error::field_type;
    }
    return json_string_is(value, "auto") || json_string_is(value, "default") ? Error::none : Error::not_served;
}

// A prompt's token ids as written: integers alone, one at least. dsv41_prompt_ids holds each to the vocabulary.
Error take_prompt_ids(std::string_view list, Taking &taking) {
    size_t count = 0;
    for (JsonItems ids(list, json_wholes(list, [&](uint64_t) { ++count; })); ids.next(); ++count) {
        if (!is_integer(ids.value)) {
            return Error::field_type;
        }
    }
    taking.fields.prompt = list;
    taking.fields.prompt_ids = true;
    return count != 0 ? Error::none : Error::field_value;
}

// One prompt: a string, a list of token ids, or a list of one of either. A list of more is a batch of prompts.
Error take_prompt(std::string_view value, Taking &taking) {
    if (is(value, JsonKind::string)) {
        taking.fields.prompt = value;
        return Error::none;
    }
    JsonItems items(value);
    if (!is(value, JsonKind::array) || !items.next()) {
        return is(value, JsonKind::array) ? Error::field_value : Error::field_type;
    }
    const std::string_view first = items.value;
    if (is(first, JsonKind::number)) {
        return take_prompt_ids(value, taking);
    }
    if (!is(first, JsonKind::string) && !is(first, JsonKind::array)) {
        return Error::field_type;
    }
    size_t more = 0;
    for (; items.next(); ++more) {
        if (json_kind(items.value) != json_kind(first)) {
            return Error::field_type;
        }
    }
    if (more != 0) {
        return Error::not_served;
    }
    if (is(first, JsonKind::array)) {
        return take_prompt_ids(first, taking);
    }
    taking.fields.prompt = first;
    return Error::none;
}

// A boolean the server serves at one value, `served`: the other is refused.
Error flag_at(std::string_view value, bool served) {
    bool flag = false;
    const Error error = boolean(value, flag);
    return error != Error::none || flag == served ? error : Error::not_served;
}

Error take_false_alone(std::string_view value, Taking &taking) {
    return flag_at(value, false);
}

Error take_true_alone(std::string_view value, Taking &taking) {
    return flag_at(value, true);
}

Error take_ignore_eos(std::string_view value, Taking &taking) {
    return boolean(value, taking.fields.sampling.ignore_eos);
}

Error take_suffix(std::string_view value, Taking &taking) {
    return is(value, JsonKind::string) ? Error::not_served : Error::field_type;
}

// The routes a field is read on, a bit each by Dsv41Route.
constexpr uint8_t on_chat = 1u << unsigned(Dsv41Route::chat);
constexpr uint8_t on_completions = 1u << unsigned(Dsv41Route::completions);
constexpr uint8_t on_both = on_chat | on_completions;

struct Known {
    std::string_view name;
    Error (*take)(std::string_view value, Taking &taking);
    uint8_t routes;
};

constexpr bool read_on(const Known &field, Dsv41Route route) {
    return (field.routes >> unsigned(route) & 1) != 0;
}

// The map: every field of a body the server knows, with the routes it is read on. A field of another name, or of
// another route alone, is refused.
constexpr Known known[] = {
    {"model", take_model, on_both},
    {"messages", take_messages, on_chat},
    {"prompt", take_prompt, on_completions},
    {"tools", take_tools, on_chat},
    {"tool_choice", take_tool_choice, on_chat},
    {"parallel_tool_calls", take_parallel_tool_calls, on_chat},
    {"stream", take_stream, on_both},
    {"stream_options", take_stream_options, on_both},
    {"temperature", take_temperature, on_both},
    {"top_p", take_top_p, on_both},
    {"top_k", take_top_k, on_both},
    {"presence_penalty", take_presence_penalty, on_both},
    {"frequency_penalty", take_frequency_penalty, on_both},
    {"seed", take_seed, on_both},
    {"max_tokens", take_max_tokens, on_both},
    {"max_completion_tokens", take_max_completion_tokens, on_chat},
    {"stop", take_stop, on_both},
    {"thinking", take_thinking, on_chat},
    {"chat_template_kwargs", take_chat_template_kwargs, on_chat},
    {"reasoning_effort", take_reasoning_effort, on_chat},
    {"reasoning", take_reasoning, on_chat},
    {"include_reasoning", take_include_reasoning, on_chat},
    {"response_format", take_response_format, on_chat},
    {"user", take_user, on_both},
    {"n", take_n, on_both},
    {"logprobs", take_logprobs, on_chat},
    {"top_logprobs", take_top_logprobs, on_chat},
    {"logit_bias", take_logit_bias, on_both},
    {"store", take_store, on_chat},
    {"metadata", take_metadata, on_chat},
    {"service_tier", take_service_tier, on_chat},
    {"echo", take_false_alone, on_completions},
    // One reply, as n.
    {"best_of", take_n, on_completions},
    // The count of top logprobs a token, which the chat route names top_logprobs.
    {"logprobs", take_top_logprobs, on_completions},
    {"suffix", take_suffix, on_completions},
    // vllm-router writes its own defaults into every body it forwards: each of these at the value that names what
    // the server does already.
    {"continue_final_message", take_false_alone, on_chat},
    {"ignore_eos", take_ignore_eos, on_both},
    {"no_stop_trim", take_false_alone, on_both},
    {"return_hidden_states", take_false_alone, on_both},
    {"separate_reasoning", take_true_alone, on_chat},
    {"skip_special_tokens", take_true_alone, on_both},
    {"stream_reasoning", take_true_alone, on_chat},
};
static_assert(std::size(known) <= 64, "a body's fields seen are a bit each of 64");

// The field that needs each capability, for a refusal's name; a limit is named as the request named it.
constexpr struct {
    uint32_t can;
    std::string_view field;
} needing[] = {
    {dsv41_can_temperature, "temperature"},
    {dsv41_can_seed, "seed"},
    {dsv41_can_max_tokens, ""},
    {dsv41_can_top_p, "top_p"},
    {dsv41_can_top_k, "top_k"},
    {dsv41_can_presence_penalty, "presence_penalty"},
    {dsv41_can_frequency_penalty, "frequency_penalty"},
    {dsv41_can_json_object, "response_format"},
    {dsv41_can_json_schema, "response_format"},
    {dsv41_can_tool_choice, "tool_choice"},
    {dsv41_can_serial_calls, "parallel_tool_calls"},
};

Dsv41Mapped refused(Error error, std::string_view field = {}, std::string_view member = {}) {
    return {error, field, member, {JsonError::none, 0}};
}

// A top_k of 1 and a top_p of 0 keep a row's top token alone. A greedy row takes it in one round, where the filters
// reach it by their tested candidates or their fall to the top: such a request is laid as temperature 0, of a device
// whose word covers one.
Dsv41Mapped lay_top_alone(Taking &taking) {
    Dsv41Sampling &sampling = taking.fields.sampling;
    if (sampling.top_k != 1 && sampling.top_p != 0.0f) {
        return refused(Error::none);
    }
    if ((taking.rules.capability & dsv41_can_temperature) == 0) {
        return refused(Error::not_covered, sampling.top_k == 1 ? "top_k" : "top_p");
    }
    sampling.temperature = 0.0f;
    sampling.top_k = 0;
    sampling.top_p = 1.0f;
    return refused(Error::none);
}

// Whether a chat request's reply may call a tool: it declares one and does not choose none.
bool may_call(const Dsv41ChatFields &fields) {
    const bool declares = !fields.tools.empty() && JsonItems(fields.tools).next();
    return declares && fields.sampling.tool_choice != Dsv41ToolChoice::none;
}

// Whether a reply's content is a JSON object: a json_object, or a schema whose value is an object whatever it holds.
bool object_format(const Dsv41Sampling &sampling) {
    return sampling.format == Dsv41Format::json_object ||
           (sampling.format == Dsv41Format::json_schema && dsv41_schema_opens_object(sampling.schema));
}

// Whether a reply is a JSON object and nothing in its stead: with no tool call required and no tool the reply may
// call.
bool asks_object(const Dsv41ChatFields &fields) {
    return object_format(fields.sampling) && !dsv41_sampling_must_call(fields.sampling) && !may_call(fields);
}

// What only the whole body says.
Dsv41Mapped finish(Taking &taking) {
    Dsv41ChatFields &fields = taking.fields;
    const bool completions = taking.route == Dsv41Route::completions;
    if (!taking.model || (completions ? fields.prompt : fields.messages).empty()) {
        return refused(Error::missing_field, taking.model ? dsv41_prompt_field(taking.route) : "model");
    }
    // No template renders a completions prompt: nothing reads the switch, and no reply is split by it.
    fields.variables.thinking = fields.variables.thinking && !completions;
    if (taking.has_max_tokens && taking.has_max_completion && taking.max_tokens != taking.max_completion) {
        return refused(Error::limit_mismatch, "max_completion_tokens");
    }
    const std::string_view limit = taking.has_max_tokens ? "max_tokens" : "max_completion_tokens";
    fields.limited = taking.has_max_tokens || taking.has_max_completion;
    fields.sampling.max_tokens = uint32_t(taking.has_max_tokens ? taking.max_tokens : taking.max_completion);
    need(taking, dsv41_can_max_tokens, fields.limited);
    if (!taking.effort_field.empty() && !fields.variables.thinking) {
        return refused(Error::effort_without_thinking, taking.effort_field, taking.effort_member);
    }
    // A reply that must call a tool goes on from the call block's opening, which its prompt holds: the device forces
    // tokens at a turn's begin alone, so no reasoning stands before the block, whatever the switch says, and an
    // effort is unread.
    fields.variables.opens_calls = dsv41_sampling_must_call(fields.sampling);
    fields.variables.call_name = fields.sampling.tool;
    fields.variables.thinking = fields.variables.thinking && !fields.variables.opens_calls;
    // A reply that is a JSON object goes on from the object's opening where it has no reasoning. Its switch stays the
    // request's own: with reasoning nothing is laid (dsv41_chat_opens_object).
    fields.variables.opens_object = asks_object(fields);
    fields.sampling.thinking = fields.variables.thinking;
    fields.sampling.reasoning_effort = fields.variables.reasoning_effort;
    for (const auto &needs : needing) {
        if ((fields.needs & needs.can & ~taking.rules.capability) != 0) {
            return refused(Error::not_covered, needs.field.empty() ? limit : needs.field);
        }
    }
    return lay_top_alone(taking);
}

} // namespace

const char *dsv41_field_error_name(Dsv41FieldError error) {
    return refusal(error).name;
}

const char *dsv41_field_error_code(Dsv41FieldError error) {
    return refusal(error).code;
}

int dsv41_field_error_status(Dsv41FieldError error) {
    return refusal(error).status;
}

namespace {

// A body read by the map's rows of `route`.
Dsv41Mapped route_fields(Dsv41Route route, std::string_view body, const Dsv41FieldRules &rules, char *stop_room,
                         Dsv41ChatFields &fields) {
    fields = {};
    fields.sampling.temperature = 1.0f;
    fields.sampling.top_p = 1.0f;
    const JsonChecked checked = json_check(body, rules.json_depth);
    if (checked.error != JsonError::none) {
        return {Error::json, {}, {}, checked};
    }
    const std::string_view object = json_value(body, checked);
    if (!is(object, JsonKind::object)) {
        return refused(Error::not_object);
    }
    Taking taking(route, rules, fields, stop_room);
    uint64_t seen = 0;
    for (JsonItems members(object); members.next();) {
        const Known *field = std::find_if(std::begin(known), std::end(known), [&](const Known &entry) {
            return read_on(entry, route) && json_string_is(members.key, entry.name);
        });
        if (field == std::end(known)) {
            return refused(Error::unknown_field, named(members.key));
        }
        const uint64_t bit = uint64_t(1) << (field - std::begin(known));
        if ((seen & bit) != 0) {
            return refused(Error::repeated_field, field->name);
        }
        seen |= bit;
        taking.member = {};
        const Error error = members.value == "null" ? Error::none : field->take(members.value, taking);
        if (error != Error::none) {
            return refused(error, field->name, taking.member);
        }
    }
    return finish(taking);
}

} // namespace

Dsv41Mapped dsv41_chat_fields(std::string_view body, const Dsv41FieldRules &rules, char *stop_room,
                              Dsv41ChatFields &fields) {
    return route_fields(Dsv41Route::chat, body, rules, stop_room, fields);
}

bool dsv41_chat_tells_content(const Dsv41ChatFields &fields) {
    return object_format(fields.sampling) && !fields.variables.thinking && may_call(fields) &&
           !dsv41_sampling_must_call(fields.sampling);
}

void dsv41_chat_as_content(Dsv41ChatFields &fields) {
    fields.sampling.tool_choice = Dsv41ToolChoice::none;
    fields.variables.opens_object = asks_object(fields);
}

Dsv41Mapped dsv41_completion_fields(std::string_view body, const Dsv41FieldRules &rules, char *stop_room,
                                    Dsv41ChatFields &fields) {
    return route_fields(Dsv41Route::completions, body, rules, stop_room, fields);
}

Dsv41PromptIds dsv41_prompt_ids(const Dsv41ChatFields &fields, const Dsv41Tokenizer &tokenizer, char *text,
                                size_t text_bytes, int32_t *ids, size_t most, Dsv41TokenizerScratch &scratch) {
    if (fields.prompt_ids) {
        size_t count = 0;
        const char *refusal = nullptr;
        // An id as written, or one past every vocabulary's for what is no whole number: the first refusal stands.
        const auto lay = [&](uint64_t id) {
            if (refusal != nullptr) {
                return;
            }
            if (count == most) {
                refusal = dsv41_encode_error_name(Dsv41EncodeError::ids_full);
                return;
            }
            if (id >= tokenizer.size()) {
                refusal = "a token id that is not one of the vocabulary's";
                return;
            }
            if (id == uint64_t(dsv41_image_token)) {
                refusal = dsv41_chat_error_name(Dsv41ChatError::image_token);
                return;
            }
            ids[count++] = int32_t(id);
        };
        for (JsonItems written(fields.prompt, json_wholes(fields.prompt, lay)); refusal == nullptr && written.next();) {
            uint64_t id = 0;
            lay(parsed(written.value, id) ? id : UINT64_MAX);
        }
        return {refusal, refusal != nullptr ? 0 : count};
    }
    const size_t bos = dsv41_bos_text.size(), size = json_string(fields.prompt, nullptr);
    if (text_bytes < bos || size > text_bytes - bos) {
        return {dsv41_chat_error_name(Dsv41ChatError::prompt_full), 0};
    }
    std::copy(dsv41_bos_text.begin(), dsv41_bos_text.end(), text);
    json_string(fields.prompt, text + bos);
    const bool begun = std::string_view(text + bos, size).starts_with(dsv41_bos_text);
    const std::string_view prompt = begun ? std::string_view(text + bos, size) : std::string_view(text, bos + size);
    const Dsv41Encoded encoded = tokenizer.encode(prompt, ids, most, scratch);
    if (encoded.error != Dsv41EncodeError::none) {
        return {dsv41_encode_error_name(encoded.error), encoded.count};
    }
    const bool image = std::find(ids, ids + encoded.count, dsv41_image_token) != ids + encoded.count;
    return {image ? dsv41_chat_error_name(Dsv41ChatError::image_token) : nullptr, encoded.count};
}

namespace {

// A render's body in vLLM's shape: the model, the prompt's ids, and no multimodal features.
void put_render(Dsv41HttpWriter &out, std::string_view model, const int32_t *ids, size_t count) {
    out.put("{\"model\":");
    out.json_string(model);
    out.put(",\"token_ids\":[");
    for (size_t i = 0; i < count; ++i) {
        out.put(i ? "," : "");
        // An image word, which has bit 31, is told as its 32 bits.
        out.number(uint64_t(uint32_t(ids[i])));
    }
    out.put("],\"features\":null}");
}

} // namespace

void dsv41_render_response(Dsv41HttpWriter &out, std::string_view model, const int32_t *ids, size_t count, bool close) {
    Dsv41HttpWriter body = Dsv41HttpWriter::counting();
    put_render(body, model, ids, count);
    Dsv41HttpResponse response{};
    response.status = 200;
    response.content_type = "application/json";
    response.content_length = body.size();
    response.close = close;
    (void)dsv41_http_response(out, response);
    put_render(out, model, ids, count);
}

size_t dsv41_inert_count() {
    return std::size(inert);
}

const Dsv41Inert &dsv41_inert(size_t index) {
    return inert[index];
}

size_t dsv41_field_count(Dsv41Route route) {
    return size_t(
        std::count_if(std::begin(known), std::end(known), [&](const Known &field) { return read_on(field, route); }));
}

std::string_view dsv41_field_name(Dsv41Route route, size_t index) {
    for (const Known &field : known) {
        if (read_on(field, route) && index-- == 0) {
            return field.name;
        }
    }
    return {};
}

// The loop.

namespace {

using Event = Dsv41ServeEvent;

// An event's name, and what its refusal tells the client: a status of 0 has no response of its own.
struct Told {
    const char *name;
    int status;
    bool retry; // With Retry-After.
    const char *message;
};

static_assert(size_t(Event::turn_unseated) + 1 == dsv41_serve_events);

constexpr Told told[dsv41_serve_events] = {
    {"connection", 0, false, ""},
    {"connection_limit", 0, false, ""},
    {"served", 0, false, ""},
    {"head_refused", 0, false, ""},
    {"route_not_found", 404, false,
     "no such route: the server has /health, /v1/models, /v1/chat/completions and /v1/completions"},
    {"method_not_allowed", 405, false, "the route does not take this method"},
    {"no_bearer", 401, false, "no bearer token: send Authorization: Bearer TOKEN"},
    {"bearer_not_accepted", 401, false, "the bearer token is not accepted"},
    {"not_json_type", 415, false, "the Content-Type is not application/json"},
    {"not_ready", 503, true, "the device does not serve yet: send the request again after Retry-After"},
    {"queue_full", 429, true,
     "as many requests are in flight as the server holds, its device's slots and its queue: send the request again "
     "after Retry-After, or lower the client's concurrency"},
    {"idle_deadline", 0, false, ""},
    {"head_deadline", 408, false, "the request's head did not arrive in the time the server gives it"},
    {"body_deadline", 408, false, "the request's body did not arrive in the time the server gives it"},
    {"queue_deadline", 429, true,
     "the request waited for a slot of the device longer than the server's queue deadline: send it again after "
     "Retry-After, or lower the client's concurrency"},
    {"write_deadline", 0, false, ""},
    {"client_gone", 0, false, ""},
    {"bytes_past_body", 0, false, ""},
    {"field_refused", 400, false, ""},
    {"messages_refused", 400, false, ""},
    {"prompt_refused", 400, false, ""},
    {"tool_not_declared", 400, false, "tool_choice names a function that tools does not declare"},
    {"no_tools", 400, false, "tool_choice requires or names a tool and the request declares none"},
    {"context_length", 400, false, "the prompt fills the context: no token is left for a reply"},
    {"prefix_full", 429, true, ""},
    {"device_fault", 429, true, "the device failed this request: send it again"},
    {"device_reset", 429, true, "the device was reset with the request in flight: send it again after Retry-After"},
    {"device_ready", 0, false, ""},
    {"device_refused", 500, false, "the device refused the request as the server laid it"},
    {"reply_too_long", 500, false,
     "the reply is longer than the server's buffers hold: ask with a smaller max_tokens, or with stream true"},
    {"calls_not_parsed", 0, false, ""},
    {"stopping", 503, true, "the server is stopping: send the request again after Retry-After"},
    {"accept_failed", 0, false, ""},
    {"ended_by_token", 0, false, ""},
    {"form_refused", 400, false, ""},
    {"grammar_full", 429, true,
     "the server holds as many compiled forms as it has room for, each of a request in flight: send the request "
     "again after Retry-After"},
    {"form_not_held", 0, false, ""},
    {"reply_bound", 429, true, ""},
    {"form_broken", 429, true,
     "the reply left the form the request asks of it and ended there: send the request again, under another seed "
     "where it brings one"},
    {"content_begun", 429, true,
     "the reply began as content where it might have called a tool: its front asks it again with the JSON object's "
     "opening laid"},
    {"turn_unseated", 503, false, "the device seats no turn of this prompt: its front has a maker make its state"},
};

const Told &telling(Event event) {
    return told[size_t(event) < dsv41_serve_events ? size_t(event) : 0];
}

// What a reply the device ended short of its end fails as; served: the finish is no such end.
Event failed_as(Dsv41Finish finish) {
    return finish == Dsv41Finish::fault  ? Event::device_fault
           : finish == Dsv41Finish::form ? Event::form_broken
                                         : Event::served;
}

// What a refused admit is answered as: room the index gets back is retryable, the prompt's own fault is not.
Event prefix_refusal(Dsv41PrefixError error) {
    const bool full = error == Dsv41PrefixError::blocks_full || error == Dsv41PrefixError::holds_full;
    return full ? Event::prefix_full : Event::prompt_refused;
}

// The `type` of an error object.
const char *error_type(int status) {
    return status == 401   ? "authentication_error"
           : status == 429 ? "rate_limit_error"
           : status >= 500 ? "server_error"
                           : "invalid_request_error";
}

constexpr uint64_t ms_ns = 1000000;
// A response to a request that gets no reply (a refusal, the models, the health) is written into its connection's
// head buffer: 200 bytes of head, a message of 224, a parameter of 129 bytes that are 3 each at most once written,
// and the object's frame.
constexpr size_t least_head_bytes = 1024;
constexpr size_t message_bytes = 224;
// The body of a 200 that needs no record: the metrics' is the longest, 409 bytes with every number at 20 digits.
constexpr size_t own_body_bytes = 512;
// Prometheus' text format.
constexpr std::string_view metrics_type = "text/plain; version=0.0.4";
// A refused field and its member as dsv41_chat_fields names them, 64 bytes each, and a point.
constexpr size_t param_bytes = 136;
// A byte of a reply is 6 at most in a JSON string.
constexpr size_t json_bytes_a_byte = 6;
// What a read of a stream's tokens may write beside their text: the response's head and the role chunk (500 bytes
// with a model of 64), two chunks' frames (330 each), the bytes held back before (22, written as 132 at most), and
// the error chunk that may end the stream (700). The reads' gate keeps this much room, and a held-back stop string's.
constexpr size_t out_reserve = 2048;
// A byte of a reply is 7 at most in a response: 6 in a JSON string, and of a call's string parameter, 6 at most in
// the call's arguments, the backslash of that escape once more.
constexpr size_t response_bytes_a_byte = json_bytes_a_byte + 1;
// Room past a reply's text for the end token's text, which the parse of a call block reads after it.
constexpr size_t end_text_bytes = 64;
// The descriptors a listening server holds beside its connections: the three standard streams, the listener, the two
// ends of the workers' pipe, and one on which a connection past the limit is taken before it is closed.
constexpr size_t own_descriptors = 7;
// A compile's tables at least: a header and two states' rows and infos.
constexpr size_t least_grammar_bytes = dsv41_grammar_header_bytes + 2 * (dsv41_row_bytes + dsv41_info_bytes);
// The forms kept at most: a place for a form's tables is found in passes over them, their square at most.
constexpr size_t most_grammars = 4096;
// The pieces a worker's encodes remember (Dsv41PieceMemo), 64 bytes a piece.
constexpr size_t dsv41_serve_memo_pieces = size_t(1) << 16;
// The tags the template opens a turn with: a reply that commits one has left its turn.
constexpr std::string_view turn_openers[] = {"<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<｜latest_reminder｜>"};

uint64_t now_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// Overwrites a secret's bytes through a volatile pointer, which a compiler may not drop.
void wipe(void *bytes, size_t size) {
    volatile unsigned char *at = (volatile unsigned char *)bytes;
    for (size_t i = 0; i < size; ++i) {
        at[i] = 0;
    }
}

#ifdef MSG_NOSIGNAL
constexpr int send_flags = MSG_NOSIGNAL;
#else
constexpr int send_flags = 0;
#endif

// No read or write of `fd` waits.
bool no_wait(int fd) {
    const int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

// A socket as the loop holds it: nothing waits, and a write to a client that left raises no SIGPIPE (the send flag
// where there is one, the socket's option elsewhere).
bool prepare_socket(int fd) {
    if (!no_wait(fd)) {
        return false;
    }
#ifdef SO_NOSIGPIPE
    const int on = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)) != 0) {
        return false;
    }
#endif
    return true;
}

struct Moved {
    size_t count; // Bytes read or written; 0 with either flag.
    bool again;   // The socket has none, or takes none, now.
    bool ended;   // The peer closed, or the socket failed.
};

Moved moved(ssize_t result, bool end_at_zero) {
    if (result > 0) {
        return {size_t(result), false, false};
    }
    const bool again = result < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
    return {0, again || (result == 0 && !end_at_zero), !again && (result < 0 || end_at_zero)};
}

// One read of at most `room` bytes, taken again on EINTR. The count may be short: the caller reads until `again`.
Moved read_some(int fd, char *to, size_t room) {
    ssize_t result = 0;
    do {
        result = recv(fd, to, room, 0);
    } while (result < 0 && errno == EINTR);
    return moved(result, room != 0);
}

Moved write_some(int fd, const char *from, size_t size) {
    ssize_t result = 0;
    do {
        result = send(fd, from, size, send_flags);
    } while (result < 0 && errno == EINTR);
    return moved(result, false);
}

// Record numbers, first in first out, at most as many as there are records.
struct Line {
    explicit Line(size_t capacity) : items(capacity) {}

    void push(int32_t item) {
        items[(first + count++) % items.size()] = item;
    }
    int32_t pop() {
        const int32_t item = items[first];
        first = (first + 1) % items.size();
        --count;
        return item;
    }
    // Takes `item` out and keeps the others' order.
    void remove(int32_t item) {
        size_t kept = 0;
        for (size_t i = 0; i < count; ++i) {
            const int32_t at = items[(first + i) % items.size()];
            if (at != item) {
                items[(first + kept++) % items.size()] = at;
            }
        }
        count = kept;
    }

    std::vector<int32_t> items;
    size_t first = 0, count = 0;
};

struct Connection {
    enum class State : uint8_t {
        free,
        head,   // Reads a request's head: no byte yet under the idle deadline, then under the head's.
        body,   // Reads its request's body into the request's record.
        wait,   // Its request is in flight; the reply's bytes go out as they are made.
        reply,  // Writes a response from its head buffer.
        linger, // Shut on the server's side after a response that closes: the client's bytes are discarded.
    };

    Connection(size_t head_bytes, int32_t index_) : index(index_), head(head_bytes) {}

    const int32_t index; // Among the connections: a deque's elements do not lie in one array.
    State state = State::free;
    int fd = -1;
    uint32_t number = 0;
    std::vector<char> head;         // A request's head as read; then a response that needs no record.
    size_t filled = 0, scanned = 0; // Of a head being read.
    size_t sent = 0, unsent = 0;    // Of a response in the head buffer: head[sent, unsent) is to be written.
    int32_t request = -1;
    uint64_t deadline = 0;       // Of the state; 0: none.
    uint64_t write_deadline = 0; // Of bytes the socket has not taken; 0: none wait.
    bool close_after = false;    // The response in hand ends the connection.
};

enum class Phase : uint8_t {
    reasoning,
    content,
    calls, // Past the call block's marker.
};

struct Request {
    enum class State : uint8_t {
        free,
        body,     // Its connection reads its body.
        working,  // In the jobs' line or with a worker, whose it is until it is in the done line.
        admitted, // Its cached count set by the prefix index, which holds none of it yet; in the line for a slot.
                  // The count is taken again where it is placed, if the index laid a prompt or a reply since.
        placed,   // In a slot of the device.
        done,     // Its response is whole in `out`, or it was cancelled: what it holds is given back.
    };

    Request(const Dsv41ServeLimits &limits, int32_t index_)
        : index(index_), body(limits.http.body_bytes), prompt(limits.prompt_bytes),
          stops(dsv41_request_stops * limits.stop_bytes), reply(limits.reply_bytes + end_text_bytes),
          out(limits.out_bytes), ids(limits.prompt_tokens), arena(limits.chat.arena_bytes) {}

    const int32_t index; // Among the records.
    State state = State::free;
    std::atomic<bool> cancelled{false}; // Nothing more is written for it; a worker gives it up.
    int32_t connection = -1;
    int32_t slot = -1;
    std::vector<char> body, prompt, stops, reply, out;
    std::vector<int32_t> ids;
    Dsv41Arena arena;
    size_t body_size = 0, body_length = 0;
    Dsv41TokenHash token{};
    Dsv41Route route = Dsv41Route::chat;
    bool render = false; // Asks its prompt's ids, not a reply (its route's /render).
    Dsv41Room room{};    // The room its head names (X-Dsv41-Room), which its seat and its place are held to.
    // The prompt's tokens its front's maker's cache held, where its head says them (X-Dsv41-Cached-Tokens): its
    // usage's cached count, in the place of the prefix index's.
    bool cached_said = false;
    uint64_t cached_tokens = 0;
    // The prompt's ids as its front made them, where its head says them (X-Dsv41-Ids): that many 32-bit words behind
    // its body's JSON, taken in the place of the ids its body encodes to.
    bool ids_said = false;
    size_t said_ids = 0;
    // Its head says X-Dsv41-Again, and says 1: its front asks it again where its reply begins as content, and this
    // is that second ask (dsv41_chat_as_content).
    bool again_said = false, asked_again = false;
    uint64_t seed = 0, serial = 0, epoch = 0, created = 0;
    uint64_t trace_dispatch = 0, trace_worker = 0, trace_prepared = 0, trace_admitted = 0;
    uint64_t trace_laying = 0, trace_seated = 0;
    uint64_t head_at = 0;     // When its head was read whole.
    bool timed = false;       // Its response's first byte is with the socket.
    bool token_timed = false; // Its reply's first token is counted.

    // A worker's result.
    Dsv41ChatFields fields{};
    Event event = Event::served; // Else the refusal.
    int status = 0;
    const char *code = "";
    char message[message_bytes] = {}, param[param_bytes] = {};
    size_t message_size = 0, param_size = 0;
    size_t id_count = 0;
    Dsv41Admitted admitted{};
    Dsv41PrefixKey key{}; // Its tenant's, from the worker's start until its reply is laid or its hold released.
    bool held = false;    // The index holds its admit, and once it is placed its prompt's end, under `epoch`.
    // Its reply's ids as read so far, kept behind its prompt's in `ids` for the index's lay at the reply's end.
    // reply_kept: every id read is there.
    size_t reply_ids = 0;
    bool reply_kept = true;
    // Read by the reply-reuse measurement (dsv41_reply_reuse.h): its reply is recorded under its prompt's hash.
    bool reuse_sampled = false;
    uint64_t reuse_key = 0;
    // Its reply's form: the cache's entry it holds until its record is given back, or -1; why its tools are held to
    // no form; what the form does not enforce; whether this request compiled it.
    int32_t grammar = -1;
    Dsv41GrammarError form_error = Dsv41GrammarError::none;
    uint32_t unenforced = 0, closed = 0;
    bool compiled = false;

    // The reply.
    bool head_sent = false, ending = false, parse_counted = false;
    bool left = false; // A token that ends a reply by its id was committed: nothing after it is read.
    // A JSON reply's content: its first bytes have told whether a code fence's opening line begins it, and the line
    // is out of `reply`.
    bool fence_told = false;
    // Its reply may begin with a preface before a call (dsv41_chat_tells_content, and no second ask), and its
    // content has begun as a value: a bracket, or a code fence's line.
    bool prefaces = false, value_begun = false;
    // Its reply's form takes a schema's members in any order (Dsv41GrammarAsk's unordered): its content stays
    // whole in `reply` to the reply's end, where members_held asks what the form does not hold.
    bool unordered = false;
    // The bytes its JSON value may begin with where its form takes text before it (dsv41_grammar_openers).
    std::string_view openers;
    Phase phase = Phase::content;
    Dsv41Finish finish = Dsv41Finish::none;
    size_t reply_size = 0;               // Stream false: the reply's text. Stream true: the text not yet sent.
    size_t sent = 0;                     // Stream true, unordered: the content's bytes at the front of `reply` sent.
    size_t think_bytes = 0;              // Stream false: the reasoning's bytes, which the content follows.
    size_t marker = 0;                   // Past the marker: where in `reply` the call block starts.
    size_t cut = std::string_view::npos; // Where a stop string cut the content, in `reply` as scan saw it.
    uint32_t completion = 0, reasoning = 0;
    uint32_t unread_steps = 0; // Steps begun since a read was held back for room in `out`.
    size_t out_sent = 0, out_size = 0;
};

// The schema's keywords counted are a bit each of a request's word.
static_assert(std::size(dsv41_unenforced_keywords) <= 32);

size_t request_buffer_bytes(const Dsv41ServeLimits &limits) {
    return limits.http.body_bytes + limits.chat.arena_bytes + limits.prompt_bytes +
           limits.prompt_tokens * sizeof(int32_t) + dsv41_request_stops * limits.stop_bytes + limits.reply_bytes +
           end_text_bytes + limits.out_bytes;
}

[[noreturn]] void refuse_start(const std::string &what) {
    throw std::invalid_argument("dsv41-serve: " + what);
}

// What a compile's refusal tells the client. A required or named tool without its declaration is the loop's own
// event; a form past the compile's sizes is one name, whichever size it met.
struct FormTold {
    const char *code;
    int status;
    const char *message;
};

constexpr FormTold too_large{"grammar_too_large", 400,
                             "the form compiles to more than the server holds: fewer tools, or plainer schemas"};
constexpr FormTold form_fault{"grammar_fault", 500, "the server could not compile the form"};

constexpr FormTold form_told[dsv41_grammar_errors] = {
    {"none", 0, ""},
    form_fault,
    {"schema_json", 400, "a schema or a tool's declaration is not the JSON a schema is"},
    {"schema_bytes", 400, "a schema, a tool's parameters or a name is longer than the server takes"},
    {"schema_depth", 400, "schemas nested deeper than the server takes"},
    {"schema_properties", 400, "more properties declared than the server takes"},
    {"enum_values", 400, "an enum, an anyOf or a list of types of more values than the server takes"},
    {"schema_not_supported", 400, "a schema keyword the server does not serve"},
    // This server's own bound, not the request's fault: a server that enforces the keyword serves it, so a 429
    // with Retry-After, which a client with other servers sends there (answer).
    {"schema_not_enforced", 429, "strict, and a schema keyword this server accepts and does not enforce"},
    {"schema_recursive", 400, "a schema that refers to itself"},
    {"name", 400, "a tool's or a property's name a call cannot hold, or one written twice"},
    {"no_tools", 400, ""},
    {"tool_not_declared", 400, ""},
    too_large,
    too_large,
    too_large,
    form_fault,
    form_fault,
    form_fault,
};
static_assert(size_t(Dsv41GrammarError::opened) + 1 == dsv41_grammar_errors);

// What a worker holds: its tokenizer's scratch, a compile's, and the room a compile lays its tables in.
struct Worker {
    Worker(const Dsv41ServeLimits &limits, const Dsv41GrammarVocab &vocab)
        : tokens(limits.piece_bytes, dsv41_serve_memo_pieces), grammar(limits.grammar, vocab),
          tables(limits.grammar.grammar_bytes) {}

    Dsv41TokenizerScratch tokens;
    Dsv41GrammarScratch grammar;
    std::vector<uint8_t> tables;
};

// The rules a server can be built on, or a refusal that names the first that is not.
const Dsv41ServeRules &checked(const Dsv41ServeRules &rules) {
    const Dsv41ServeLimits &limits = rules.limits;
    const struct {
        const char *name;
        uint64_t value, least, most;
    } bounds[] = {
        {"connections", limits.connections, 1, INT32_MAX},
        {"queue", limits.queue, 0, INT32_MAX / 2},
        {"workers", limits.workers, 1, 4096},
        {"accepted_tokens", limits.accepted_tokens, 0, UINT32_MAX},
        {"http.head_bytes", limits.http.head_bytes, least_head_bytes, UINT32_MAX},
        {"http.body_bytes", limits.http.body_bytes, 1, UINT32_MAX},
        {"chat.arena_bytes", limits.chat.arena_bytes, 1, UINT32_MAX},
        {"chat.messages", limits.chat.messages, 1, UINT32_MAX},
        {"chat.tools", limits.chat.tools, 0, UINT32_MAX},
        {"chat.calls", limits.chat.calls, 0, UINT32_MAX},
        {"chat.json_depth", uint64_t(std::max(limits.chat.json_depth, 0)), 1, INT32_MAX - 1},
        {"prompt_bytes", limits.prompt_bytes, 1, UINT32_MAX},
        {"prompt_tokens", limits.prompt_tokens, 1, UINT32_MAX},
        {"piece_bytes", limits.piece_bytes, 1, UINT32_MAX},
        {"stop_bytes", limits.stop_bytes, 1, UINT32_MAX},
        {"reply_bytes", limits.reply_bytes, 1, UINT32_MAX},
        {"out_bytes", limits.out_bytes, 1, UINT32_MAX},
        {"prefix_blocks", limits.prefix_blocks, 1, UINT32_MAX - 1},
        {"grammar.schema_bytes", limits.grammar.schema_bytes, 1, 1u << 24},
        {"grammar.schema_depth", limits.grammar.schema_depth, 1, 64},
        {"grammar.schema_properties", limits.grammar.schema_properties, 1, 4096},
        {"grammar.enum_values", limits.grammar.enum_values, 1, 1u << 16},
        {"grammar.any_depth", limits.grammar.any_depth, 0, 12},
        {"grammar.json_object_depth", limits.grammar.json_object_depth, 0, 12},
        {"grammar.grammar_states", limits.grammar.grammar_states, 2, 65535},
        {"grammar.grammar_masks", limits.grammar.grammar_masks, 1, 65535},
        {"grammar.grammar_bytes", limits.grammar.grammar_bytes, least_grammar_bytes, UINT32_MAX},
        {"grammars", limits.grammars, 1, most_grammars},
        {"grammar_pool_bytes", limits.grammar_pool_bytes, limits.grammar.grammar_bytes, SIZE_MAX},
        {"idle_ms", limits.idle_ms, 1, UINT32_MAX},
        {"head_ms", limits.head_ms, 1, UINT32_MAX},
        {"body_ms", limits.body_ms, 1, UINT32_MAX},
        {"queue_ms", limits.queue_ms, 1, UINT32_MAX},
        {"write_ms", limits.write_ms, 1, UINT32_MAX},
        {"linger_ms", limits.linger_ms, 1, UINT32_MAX},
        {"step_ms", limits.step_ms, 1, UINT32_MAX},
        {"ready_ms", limits.ready_ms, 1, UINT32_MAX},
        {"accept_ms", limits.accept_ms, 1, UINT32_MAX},
        {"retry_after_s", limits.retry_after_s, 1, UINT32_MAX},
    };
    for (const auto &bound : bounds) {
        if (bound.value < bound.least || bound.value > bound.most) {
            refuse_start(std::string("the limit ") + bound.name + " is not " + std::to_string(bound.least) + " to " +
                         std::to_string(bound.most));
        }
    }
    if (!rules.tokenizer || !rules.device || !rules.vocab) {
        refuse_start("no tokenizer, no device, or no vocabulary for a reply's form");
    }
    if (rules.vocab->size() != rules.tokenizer->size()) {
        refuse_start("the vocabulary for a reply's form is not the tokenizer's");
    }
    if (limits.chat.images != 0 && (rules.device->shape().capability & dsv41_can_images) == 0) {
        refuse_start("--images with a device that takes no prompt with images");
    }
    if (rules.model.empty() || rules.model.size() > 64) {
        refuse_start("the model's name is not 1 to 64 bytes");
    }
    if (rules.accepted_count > limits.accepted_tokens || (rules.accepted_count != 0 && !rules.accepted)) {
        refuse_start("more accepted tokens than the limit accepted_tokens");
    }
    if (rules.accepted_count == 0 && !rules.any_token) {
        refuse_start("no accepted token: nobody could be served");
    }
    const Dsv41DeviceShape &shape = rules.device->shape();
    if (shape.slots == 0 || shape.slots > INT32_MAX / 2 || shape.context_tokens < 2 || shape.ring_tokens == 0 ||
        shape.step_tokens == 0 || shape.reply_tokens == 0 || shape.reply_tokens > shape.context_tokens) {
        refuse_start("the device's shape has no slot, no context, no ring, no step or no reply within its context");
    }
    return rules;
}

} // namespace

struct Dsv41Server::Loop {
    explicit Loop(const Dsv41ServeRules &given);
    ~Loop();

    // Counts and the log.
    void note(Event event, const Connection *connection = nullptr, const char *more = nullptr);

    // Connections.
    void adopt(int fd);
    void accept_all(uint64_t now);
    void close_connection(Connection &connection);
    void drop(Connection &connection, Event event);
    void linger(Connection &connection);
    void next_request(Connection &connection);
    void readable(Connection &connection, uint64_t now);
    void read_head(Connection &connection, uint64_t now);
    void read_body(Connection &connection, uint64_t now);
    void flush(Connection &connection, uint64_t now);
    void drained(Connection &connection, uint64_t now);
    void timed_out(Connection &connection, uint64_t now);

    // Responses from a connection's head buffer.
    Dsv41HttpWriter small(Connection &connection);
    void send_small(Connection &connection, const Dsv41HttpWriter &written, bool close);
    void answer(Connection &connection, Event event, int status, const char *code, std::string_view message,
                std::string_view param, bool close);
    void answer(Connection &connection, Event event, bool close);
    void answer_refusal(Connection &connection, const Request &request);

    // A head, routed.
    void take_head(Connection &connection, const Dsv41HttpHead &head, uint64_t now);
    bool authorized(Connection &connection, const Dsv41HttpHead &head, bool closes, Dsv41TokenHash &hash);
    void take_chat(Connection &connection, const Dsv41HttpHead &head, bool closes, uint64_t now, Dsv41Route route,
                   bool render);
    void put_metrics(Dsv41HttpWriter &out) const;
    size_t placed() const;

    // Requests.
    int32_t take_record();
    void free_record(Request &request);
    void detach(Request &request);
    void cancel(Request &request);
    void settle(Request &request);
    void release_hold(Request &request);
    void forget_reply(Request &request);
    void dispatch(Request &request, uint64_t now);
    void work(Worker &worker);
    void wake();
    void prepare(Request &request, Worker &worker);
    bool prepare_chat(Request &request, Worker &worker);
    bool prepare_prompt(Request &request, Worker &worker);
    bool take_said_ids(Request &request, bool images);
    bool open_reply(Request &request, std::string_view opening);
    int32_t held_form(Request &request, const Dsv41GrammarAsk &ask, Worker &worker);
    void keep_forms(Worker &worker);
    bool take_form(Request &request, Dsv41Request &chat, Worker &worker);
    void refuse_form(Request &request, const Dsv41Compiled &result);
    void count_form(const Request &request);
    void refuse(Request &request, Event event, int status, const char *code, std::string_view message,
                std::string_view param = {}, std::string_view member = {});
    void worked(Request &request);
    void lay_render(Request &request);

    // The device.
    void edge(uint64_t now);
    bool read_slot(Request &request);
    void keep_reply(Request &request, size_t count);
    void lay_reply(Request &request);
    void look_reuse(Request &request);
    void record_reuse(const Request &request);
    void set_reuse(const Dsv41Tokenizer &tokenizer, Dsv41TokenizerScratch &scratch);
    uint32_t unlimited(size_t count) const;
    Dsv41Seat seat_of(Request &request);
    int32_t free_seat(const Dsv41Seat &seat) const;
    bool place_admitted();
    Dsv41PrefixError admit_again(Request &request);
    void lay_prompt(Request &request);
    void wedge();
    void fail_all(Event event);
    void fail(Request &request, Event event);

    // A reply.
    bool open_stream(Request &request);
    void take_tokens(Request &request, size_t count, Dsv41Finish finish);
    bool add_text(Request &request, int32_t token);
    size_t take_fence(Request &request);
    void scan(Request &request, size_t before);
    void send_ready(Request &request, bool all);
    void end_reply(Request &request);
    Dsv41HttpWriter appending(Request &request);
    bool commit(Request &request, const Dsv41HttpWriter &written);
    void put_role(Dsv41HttpWriter &out, const Request &request);
    void put_chunk(Dsv41HttpWriter &out, const Request &request, std::string_view key, std::string_view text);
    void put_chunk_head(Dsv41HttpWriter &out, const Request &request);
    void put_usage(Dsv41HttpWriter &out, const Request &request);
    void put_calls(Dsv41HttpWriter &out, const Request &request, const Dsv41Reply &reply, bool indexed);
    void put_end(Dsv41HttpWriter &out, const Request &request, bool has_calls);
    void put_completion(Dsv41HttpWriter &out, const Request &request, const Dsv41Reply &reply, bool parsed);
    bool parse_calls(Request &request, std::string_view block, Dsv41Reply &reply);
    bool members_held(const Request &request) const;

    void turn(int wait_ms);
    void shut();

    Dsv41ServeRules rules;
    const Dsv41ServeLimits &limits;
    std::string model, end_text;
    Dsv41DeviceShape shape;
    Dsv41FieldRules field_rules{};
    int32_t think_end = 0;
    size_t longest = 0;    // A token's bytes at most, over the vocabulary.
    size_t token_cost = 0; // The bytes of `out` a token's text takes at most.
    // The bytes of `out` a read of a stream's tokens keeps beside their text: out_reserve, and those of a beginning
    // of a stop string held back before.
    size_t stream_reserve = 0;
    // By id: a token the vocabulary marks special, or one that opens a turn. A reply ends before it.
    std::vector<uint8_t> ends_reply;
    std::vector<Dsv41TokenHash> accepted;

    std::mutex index_mutex; // The index and the epoch.
    Dsv41PrefixIndex index;
    Dsv41ReplyReuse reuse; // Off where TT_LAB_DSV41_REPLY_RECORDS is 0.
    uint64_t reuse_due = 0; // Its next minute's line.
    uint64_t epoch = 0; // Of the index: a hold of an earlier one went with a clear.

    std::deque<Connection> connections;
    std::deque<Request> requests;
    std::vector<int32_t> slot_request; // The record in each slot of the device, or -1.
    std::vector<int32_t> tokens;       // A read of a ring.
    std::vector<pollfd> polled;
    std::vector<int32_t> polled_connection;

    std::mutex jobs_mutex; // The two lines of the workers and `quit`.
    std::condition_variable jobs_ready;
    Line jobs, done;
    bool quit = false;
    Line admitted; // Waiting for a slot, in admission order.
    Dsv41GrammarCache grammars;
    size_t kept_forms = 0; // The cache's holds that are the server's own and never given back (keep_forms).
    std::deque<Worker> rooms;
    std::vector<std::thread> workers;

    int wake_read = -1, wake_write = -1, listener = -1;
    bool serving = false, in_step = false, dirty = false;
    // A request was admitted since the admitted were last offered to the device (place_admitted).
    bool unoffered = false;
    uint64_t step_deadline = 0, step_due = 0, ready_due = 0, seed_state = 0, serial = 0, started = 0;
    uint64_t accept_due = 0; // The listener is not asked before it.
    uint32_t connection_count = 0;
    std::atomic<bool> stop_asked{false};
    Dsv41ServeCounts counts{};
};

Dsv41Server::Loop::Loop(const Dsv41ServeRules &given)
    : rules(checked(given)), limits(rules.limits), model(given.model), shape(given.device->shape()),
      accepted(given.accepted, given.accepted + given.accepted_count),
      index({limits.prefix_blocks, size_t(shape.slots) + limits.queue, limits.prompt_tokens}, given.secret,
            dsv41_prefix_hash),
      slot_request(shape.slots, -1), tokens(shape.ring_tokens), polled(limits.connections + 2),
      polled_connection(limits.connections + 2), jobs(size_t(shape.slots) + limits.queue),
      done(size_t(shape.slots) + limits.queue), admitted(size_t(shape.slots) + limits.queue),
      grammars(limits.grammars, limits.grammar_pool_bytes), seed_state(given.seed) {
    rules.model = model;
    rules.accepted = accepted.data();
    const Dsv41Tokenizer &tokenizer = *rules.tokenizer;
    char text[4096];
    const Dsv41Decoded end = tokenizer.decode_to(shape.end_token, text, sizeof(text));
    if (end.error != Dsv41DecodeError::none || end.size == 0 || end.size > end_text_bytes) {
        refuse_start("the device's end token has no text of 1 to 64 bytes in the vocabulary");
    }
    end_text.assign(text, end.size);
    Dsv41TokenizerScratch scratch(64);
    int32_t ids[2];
    const Dsv41Encoded think = tokenizer.encode("</think>", ids, 2, scratch);
    if (think.error != Dsv41EncodeError::none || think.count != 1 || ids[0] == shape.end_token) {
        refuse_start("the vocabulary has no one token for </think>");
    }
    think_end = ids[0];
    ends_reply.assign(tokenizer.size(), 0);
    for (size_t id = 0; id < tokenizer.size(); ++id) {
        const Dsv41Decoded piece = tokenizer.decode_to(int32_t(id), text, sizeof(text));
        if (piece.error != Dsv41DecodeError::none) {
            refuse_start("the vocabulary has a token of more than 4,096 bytes");
        }
        longest = std::max(longest, piece.size);
        // A special token is one whose text a decode leaves out when it is told to.
        ends_reply[id] = piece.size != 0 && tokenizer.decode_to(int32_t(id), text, sizeof(text), false).size == 0;
    }
    for (const std::string_view opener : turn_openers) {
        const Dsv41Encoded tag = tokenizer.encode(opener, ids, 2, scratch);
        if (tag.error != Dsv41EncodeError::none || tag.count != 1) {
            refuse_start("the vocabulary has no one token for the turn opener " + std::string(opener));
        }
        ends_reply[size_t(ids[0])] = 1;
    }
    set_reuse(tokenizer, scratch);
    token_cost = json_bytes_a_byte * longest;
    stream_reserve = out_reserve + json_bytes_a_byte * (limits.stop_bytes - 1);
    const size_t least_reply = longest + std::max(dsv41_calls_start.size(), limits.stop_bytes) + 3;
    if (limits.reply_bytes < least_reply) {
        refuse_start("the limit reply_bytes is under a token's bytes at most and what a stream holds back, " +
                     std::to_string(least_reply));
    }
    if (limits.out_bytes < stream_reserve + 2 * token_cost) {
        refuse_start("the limit out_bytes is under two tokens at their most, a stop string and a chunk's frame, " +
                     std::to_string(stream_reserve + 2 * token_cost));
    }
    // A server that holds its device's replies: one of the bound's tokens, each of a token's most bytes.
    const uint64_t held_reply = uint64_t(shape.reply_tokens) * longest;
    const uint64_t held_out = out_reserve + response_bytes_a_byte * held_reply;
    const std::string bound = "a reply of the device's bound, " + std::to_string(shape.reply_tokens) + " tokens of " +
                              std::to_string(longest) + " bytes at most: ";
    if (rules.reply_held && limits.reply_bytes < held_reply) {
        refuse_start("the limit reply_bytes is under the text of " + bound + std::to_string(held_reply));
    }
    if (rules.reply_held && limits.out_bytes < held_out) {
        refuse_start("the limit out_bytes is under the response of " + bound + std::to_string(held_out));
    }
    field_rules = {model, end_text, shape.capability, limits.chat.json_depth + 1, limits.stop_bytes};

    for (size_t i = 0; i < limits.connections; ++i) {
        connections.emplace_back(limits.http.head_bytes, int32_t(i));
    }
    for (size_t i = 0; i < size_t(shape.slots) + limits.queue; ++i) {
        requests.emplace_back(limits, int32_t(i));
    }
    int ends[2];
    if (pipe(ends) != 0 || !no_wait(ends[0]) || !no_wait(ends[1])) {
        refuse_start("no pipe for the workers to wake the loop by");
    }
    wake_read = ends[0];
    wake_write = ends[1];
    rules.device->on_step_end([this] { wake(); });
    started = uint64_t(std::time(nullptr));
    serving = rules.device->ready();
    for (size_t i = 0; i < limits.workers; ++i) {
        rooms.emplace_back(limits, *rules.vocab);
    }
    if (rules.keep_forms && (shape.capability & dsv41_can_json_object) != 0) {
        keep_forms(rooms[0]);
    }
    for (size_t i = 0; i < limits.workers; ++i) {
        workers.emplace_back([this, i] { work(rooms[i]); });
    }
}

Dsv41Server::Loop::~Loop() {
    rules.device->on_step_end({});
    {
        const std::lock_guard<std::mutex> lock(jobs_mutex);
        quit = true;
    }
    jobs_ready.notify_all();
    for (std::thread &worker : workers) {
        worker.join();
    }
    for (Connection &connection : connections) {
        if (connection.state != Connection::State::free) {
            close(connection.fd);
        }
    }
    close(wake_read);
    close(wake_write);
}

// A line of the log: the server's own words and a connection's number, never a byte a client sent.
void Dsv41Server::Loop::note(Event event, const Connection *connection, const char *more) {
    ++counts.events[size_t(event)];
    if (rules.log_fd < 0) {
        return;
    }
    char line[160];
    Dsv41HttpWriter out(line, sizeof(line));
    out.put("dsv41-serve: ");
    if (connection) {
        out.put("connection ");
        out.number(connection->number);
        out.put(": ");
    }
    out.put(telling(event).name);
    if (more) {
        out.put(" ");
        out.put(more);
    }
    out.put("\n");
    ssize_t result = 0;
    do {
        result = write(rules.log_fd, line, out.size());
    } while (result < 0 && errno == EINTR);
    (void)result;
}

void Dsv41Server::Loop::adopt(int fd) {
    const auto free_one = std::find_if(connections.begin(), connections.end(), [](const Connection &connection) {
        return connection.state == Connection::State::free;
    });
    if (free_one == connections.end() || !prepare_socket(fd)) {
        note(free_one == connections.end() ? Event::connection_limit : Event::client_gone);
        close(fd);
        return;
    }
    Connection &connection = *free_one;
    const int on = 1;
    // A stream's chunks go out as they are written. Not every socket is TCP: a test's is not.
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
    connection.fd = fd;
    connection.number = ++connection_count;
    connection.write_deadline = 0;
    connection.request = -1;
    ++counts.connections;
    note(Event::connection, &connection);
    next_request(connection);
}

// Takes the connections that wait at the listener, in one turn at most as many as the server holds. A connection its
// client gave up is passed over. After any other failure (no descriptor, no memory) the listener is not asked again
// for limits.accept_ms: Linux leaves the connection in the listener's line, which would wake every turn.
void Dsv41Server::Loop::accept_all(uint64_t now) {
    for (size_t taken = 0; taken < limits.connections; ++taken) {
        int fd = -1;
        do {
            fd = accept(listener, nullptr, nullptr);
        } while (fd < 0 && errno == EINTR);
        if (fd >= 0) {
            adopt(fd);
            continue;
        }
        const int error = errno;
        if (error == EAGAIN || error == EWOULDBLOCK) {
            return;
        }
        note(Event::accept_failed, nullptr,
             error == EMFILE         ? "emfile"
             : error == ENFILE       ? "enfile"
             : error == ECONNABORTED ? "aborted"
                                     : "other");
        if (error != ECONNABORTED) {
            accept_due = now + limits.accept_ms * ms_ns;
            return;
        }
    }
}

void Dsv41Server::Loop::close_connection(Connection &connection) {
    close(connection.fd);
    connection.fd = -1;
    connection.state = Connection::State::free;
    --counts.connections;
}

// Ends a connection at once, with what is in flight on it.
void Dsv41Server::Loop::drop(Connection &connection, Event event) {
    note(event, &connection);
    if (connection.request >= 0) {
        cancel(requests[size_t(connection.request)]);
    }
    close_connection(connection);
}

// After a response that closes: the server's side is shut and the client's bytes are discarded until it closes or
// the deadline, so that a client still sending its request reads the response and not a reset.
void Dsv41Server::Loop::linger(Connection &connection) {
    (void)shutdown(connection.fd, SHUT_WR);
    connection.state = Connection::State::linger;
    connection.deadline = now_ns() + limits.linger_ms * ms_ns;
    connection.write_deadline = 0;
}

void Dsv41Server::Loop::next_request(Connection &connection) {
    connection.state = Connection::State::head;
    connection.filled = 0;
    connection.scanned = 0;
    connection.sent = 0;
    connection.unsent = 0;
    connection.close_after = false;
    connection.deadline = now_ns() + limits.idle_ms * ms_ns;
}

Dsv41HttpWriter Dsv41Server::Loop::small(Connection &connection) {
    return Dsv41HttpWriter(connection.head.data(), connection.head.size());
}

// Starts the response written into the head buffer; with `close` it ends the connection.
void Dsv41Server::Loop::send_small(Connection &connection, const Dsv41HttpWriter &written, bool close) {
    // A response half sent cannot be followed by another: the 100 Continue of a request that is then refused.
    if (written.full() || written.size() == 0 || connection.unsent > connection.sent) {
        drop(connection, Event::client_gone);
        return;
    }
    connection.state = Connection::State::reply;
    connection.sent = 0;
    connection.unsent = written.size();
    connection.close_after = close;
    connection.deadline = 0;
    flush(connection, now_ns());
}

namespace {

// Whether a request's failure is one every server of the model would give it: its reply left its form with nothing
// of it sampled (temperature 0, and a reply under a form takes no near tie), so each commits the same tokens.
bool same_elsewhere(Event event, const Request &request) {
    return event == Event::form_broken && request.fields.sampling.temperature == 0.0f;
}

// The status of such a failure, in place of its event's: the request sent again fails the same, here and on any
// other server, so it is no 429 and brings no Retry-After. Its body is the event's code with the type of its own
// status, and a message that says so where the event's says to send the request again; a stream's error chunk has
// that message and type too.
constexpr int same_elsewhere_status = 422;
constexpr std::string_view same_elsewhere_message =
    "the reply left the form the request asks of it and ended there: at temperature 0 nothing of it is sampled, and "
    "the same request gives the same reply";
static_assert(same_elsewhere_message.size() <= message_bytes);

} // namespace

// An error response; what is in flight on the connection is cancelled. `param` may be a client's bytes: the writer
// lays it as a JSON string, whatever they are.
void Dsv41Server::Loop::answer(Connection &connection, Event event, int status, const char *code,
                               std::string_view message, std::string_view param, bool close) {
    note(event, &connection, code == telling(event).name ? nullptr : code);
    Dsv41HttpResponse response{};
    bool same = false;
    if (connection.request >= 0) {
        same = same_elsewhere(event, requests[size_t(connection.request)]);
        cancel(requests[size_t(connection.request)]);
    }
    // A form this server does not enforce (form_told's 429) is its own bound: another provider's server may serve
    // it, so it is a 429 with Retry-After under the word that every server of this model answers it the same (no
    // router of ours asks another).
    const bool ours_alone = event == Event::form_refused && status == 429;
    response.same_elsewhere = same || ours_alone;
    response.status = same ? same_elsewhere_status : status;
    response.close = close;
    response.retry_after = (telling(event).retry || ours_alone) && !same ? limits.retry_after_s : 0;
    response.challenge = status == 401;
    Dsv41HttpWriter out = small(connection);
    const std::string_view text = same ? same_elsewhere_message : message;
    (void)dsv41_http_error(out, response, text, error_type(response.status), param, code);
    send_small(connection, out, close);
}

void Dsv41Server::Loop::answer(Connection &connection, Event event, bool close) {
    const Told &tells = telling(event);
    answer(connection, event, tells.status, tells.name, tells.message, {}, close);
}

void Dsv41Server::Loop::answer_refusal(Connection &connection, const Request &request) {
    // The record is given back by the answer: its texts are copied first.
    char message[message_bytes], param[param_bytes];
    std::copy_n(request.message, request.message_size, message);
    std::copy_n(request.param, request.param_size, param);
    answer(connection, request.event, request.status, request.code, {message, request.message_size},
           {param, request.param_size}, connection.close_after);
}

void Dsv41Server::Loop::readable(Connection &connection, uint64_t now) {
    switch (connection.state) {
        case Connection::State::head:
            read_head(connection, now);
            return;
        case Connection::State::body:
            read_body(connection, now);
            return;
        case Connection::State::wait: {
            // One request at a time: with one in flight, the client's end is its leaving and a byte is refused.
            char byte = 0;
            const Moved got = read_some(connection.fd, &byte, 1);
            if (got.again) {
                return;
            }
            if (got.ended || requests[size_t(connection.request)].head_sent) {
                drop(connection, got.ended ? Event::client_gone : Event::bytes_past_body);
                return;
            }
            note(Event::bytes_past_body, &connection);
            cancel(requests[size_t(connection.request)]);
            Dsv41HttpWriter out = small(connection);
            (void)dsv41_http_refusal(out, Dsv41HttpError::bytes_past_body);
            send_small(connection, out, true);
            return;
        }
        case Connection::State::linger: {
            char discarded[4096];
            Moved got = read_some(connection.fd, discarded, sizeof(discarded));
            while (got.count != 0) {
                got = read_some(connection.fd, discarded, sizeof(discarded));
            }
            if (got.ended) {
                close_connection(connection);
            }
            return;
        }
        default:
            return;
    }
}

void Dsv41Server::Loop::read_head(Connection &connection, uint64_t now) {
    // A head is refused once it fills the buffer, so there is room for a byte while one is being read.
    for (;;) {
        const Moved got = read_some(connection.fd, connection.head.data() + connection.filled,
                                    connection.head.size() - connection.filled);
        if (got.again) {
            return;
        }
        if (got.ended && connection.filled == 0) {
            close_connection(connection);
            return;
        }
        if (got.ended) {
            drop(connection, Event::client_gone);
            return;
        }
        if (connection.filled == 0) {
            connection.deadline = now + limits.head_ms * ms_ns;
        }
        connection.filled += got.count;
        const Dsv41HttpHead head =
            dsv41_http_head({connection.head.data(), connection.filled}, connection.scanned, limits.http);
        if (head.error != Dsv41HttpError::none) {
            note(Event::head_refused, &connection, dsv41_http_error_code(head.error));
            Dsv41HttpWriter out = small(connection);
            (void)dsv41_http_refusal(out, head.error);
            send_small(connection, out, true);
            return;
        }
        if (head.size != 0) {
            take_head(connection, head, now);
            return;
        }
    }
}

void Dsv41Server::Loop::read_body(Connection &connection, uint64_t now) {
    Request &request = requests[size_t(connection.request)];
    while (request.body_size < request.body_length) {
        const Moved got =
            read_some(connection.fd, request.body.data() + request.body_size, request.body_length - request.body_size);
        if (got.again) {
            return;
        }
        if (got.ended) {
            drop(connection, Event::client_gone);
            return;
        }
        request.body_size += got.count;
    }
    dispatch(request, now);
}

// Writes what waits for the socket: the head buffer's response first, then the reply's bytes of the request in
// flight. A count may be short; the write deadline starts again at every byte the socket takes.
void Dsv41Server::Loop::flush(Connection &connection, uint64_t now) {
    for (;;) {
        Request *request = connection.request >= 0 ? &requests[size_t(connection.request)] : nullptr;
        const bool from_head = connection.unsent > connection.sent;
        const bool from_out = !from_head && connection.state == Connection::State::wait && request &&
                              request->out_size > request->out_sent;
        if (!from_head && !from_out) {
            break;
        }
        const char *from =
            from_head ? connection.head.data() + connection.sent : request->out.data() + request->out_sent;
        const size_t size = from_head ? connection.unsent - connection.sent : request->out_size - request->out_sent;
        const Moved wrote = write_some(connection.fd, from, size);
        if (wrote.ended) {
            drop(connection, Event::client_gone);
            return;
        }
        if (wrote.again) {
            connection.write_deadline =
                connection.write_deadline ? connection.write_deadline : now + limits.write_ms * ms_ns;
            return;
        }
        (from_head ? connection.sent : request->out_sent) += wrote.count;
        connection.write_deadline = now + limits.write_ms * ms_ns;
        if (from_out && !request->timed && !request->render) {
            const uint64_t took = now_ns() - request->head_at;
            request->timed = true;
            ++counts.first_bytes;
            counts.first_byte_ns += took;
            counts.first_byte_most_ns = std::max(counts.first_byte_most_ns, took);
        }
        // Room in a reply's buffer: a read held back for it may go on.
        dirty = dirty || from_out;
    }
    connection.write_deadline = 0;
    drained(connection, now);
}

// Every byte in hand is with the socket.
void Dsv41Server::Loop::drained(Connection &connection, uint64_t now) {
    if (connection.state == Connection::State::reply) {
        connection.close_after ? linger(connection) : next_request(connection);
        return;
    }
    if (connection.state != Connection::State::wait) {
        return;
    }
    Request &request = requests[size_t(connection.request)];
    request.out_sent = 0;
    request.out_size = 0;
    if (request.ending) {
        end_reply(request);
        return;
    }
    if (request.state != Request::State::done) {
        return;
    }
    detach(request);
    settle(request);
    connection.close_after ? linger(connection) : next_request(connection);
}

void Dsv41Server::Loop::timed_out(Connection &connection, uint64_t now) {
    switch (connection.state) {
        case Connection::State::head:
            if (connection.filled == 0) {
                note(Event::idle_deadline, &connection);
                close_connection(connection);
                return;
            }
            answer(connection, Event::head_deadline, true);
            return;
        case Connection::State::body:
            answer(connection, Event::body_deadline, true);
            return;
        case Connection::State::wait:
            answer(connection, Event::queue_deadline, connection.close_after);
            return;
        case Connection::State::linger:
            close_connection(connection);
            return;
        default:
            connection.deadline = 0;
            return;
    }
}

namespace {

enum class RouteKind : uint8_t {
    health,
    metrics,
    models,
    chat,
    completions,
};

struct Route {
    std::string_view path;
    Dsv41HttpMethod method;
    RouteKind kind;
    bool render = false; // Of a route that takes a body: it asks the prompt's ids, not a reply.
};

// A route is its path byte for byte: a query is another path.
constexpr Route routes[] = {
    {"/health", Dsv41HttpMethod::get, RouteKind::health},
    // What a router's drain reads a server's requests in flight from.
    {"/metrics", Dsv41HttpMethod::get, RouteKind::metrics},
    {"/v1/models", Dsv41HttpMethod::get, RouteKind::models},
    {"/v1/chat/completions", Dsv41HttpMethod::post, RouteKind::chat},
    {"/v1/completions", Dsv41HttpMethod::post, RouteKind::completions},
    // vLLM's render of a chat request: what a router that routes by a prompt's ids asks every server.
    {"/v1/chat/completions/render", Dsv41HttpMethod::post, RouteKind::chat, true},
    {"/v1/completions/render", Dsv41HttpMethod::post, RouteKind::completions, true},
};

// A route anyone may read: its head's bearer is not looked at.
constexpr bool open_route(RouteKind kind) {
    return kind == RouteKind::health || kind == RouteKind::metrics;
}

} // namespace

void Dsv41Server::Loop::take_head(Connection &connection, const Dsv41HttpHead &head, uint64_t now) {
    // A refusal leaves a body that is not all here unread: the connection ends with it.
    const bool closes = head.close || head.body_here < head.length;
    const Route *route = std::find_if(std::begin(routes), std::end(routes),
                                      [&](const Route &served) { return served.path == head.target; });
    const bool reads_bearer = route != std::end(routes) && head.method == route->method && !open_route(route->kind);
    if (!reads_bearer) {
        wipe((void *)head.authorization.data(), head.authorization.size());
    }
    if (route == std::end(routes)) {
        answer(connection, Event::route_not_found, closes);
        return;
    }
    if (head.method != route->method) {
        note(Event::method_not_allowed, &connection);
        Dsv41HttpResponse response{};
        response.status = 405;
        response.close = closes;
        response.allow = route->method == Dsv41HttpMethod::get ? "GET" : "POST";
        Dsv41HttpWriter out = small(connection);
        const Told &tells = telling(Event::method_not_allowed);
        (void)dsv41_http_error(out, response, tells.message, error_type(405), {}, tells.name);
        send_small(connection, out, closes);
        return;
    }
    if (route->kind == RouteKind::chat || route->kind == RouteKind::completions) {
        take_chat(connection, head, closes, now,
                  route->kind == RouteKind::completions ? Dsv41Route::completions : Dsv41Route::chat, route->render);
        return;
    }
    Dsv41TokenHash unused{};
    if (route->kind == RouteKind::models && !authorized(connection, head, closes, unused)) {
        return;
    }
    if (route->kind == RouteKind::health && !serving) {
        answer(connection, Event::not_ready, closes);
        return;
    }
    char text[own_body_bytes];
    Dsv41HttpWriter body(text, sizeof(text));
    if (route->kind == RouteKind::health) {
        body.put("{\"status\":\"ok\"}");
    } else if (route->kind == RouteKind::metrics) {
        put_metrics(body);
    } else {
        body.put("{\"object\":\"list\",\"data\":[{\"id\":");
        body.json_string(model);
        body.put(",\"object\":\"model\",\"created\":");
        body.number(started);
        body.put(",\"owned_by\":\"tt-lab\"}]}");
    }
    Dsv41HttpResponse response{};
    response.status = 200;
    response.content_type = route->kind == RouteKind::metrics ? metrics_type : "application/json";
    response.content_length = body.size();
    response.close = closes;
    Dsv41HttpWriter out = small(connection);
    (void)dsv41_http_response(out, response);
    out.put({text, body.size()});
    note(Event::served, &connection);
    send_small(connection, out, closes);
}

// The loop's state in Prometheus' text format, under vLLM's names where a router reads them: the requests in the
// device's slots and those the server holds in none, the 200s written whole (Event::served), the requests told 429
// and whether /health answers 200. A request waits from its head to its response's last byte, wherever it is: its
// body arriving, at a worker, in the line for a slot, or its response not yet with the socket. A drain reads the
// two as every request taken and not answered.
void Dsv41Server::Loop::put_metrics(Dsv41HttpWriter &out) const {
    size_t told_429 = 0;
    for (size_t event = 0; event < dsv41_serve_events; ++event) {
        told_429 += told[event].status == 429 ? counts.events[event] : 0;
    }
    const struct {
        std::string_view name, type;
        uint64_t value;
    } metrics[] = {
        {"vllm:num_requests_running", "gauge", placed()},
        {"vllm:num_requests_waiting", "gauge", counts.in_flight - placed()},
        {"dsv41_serve_requests_total", "counter", counts.events[size_t(Event::served)]},
        {"dsv41_serve_refused_429_total", "counter", told_429},
        {"dsv41_serve_ready", "gauge", serving ? 1u : 0u},
    };
    for (const auto &metric : metrics) {
        out.put("# TYPE ");
        out.put(metric.name);
        out.put(" ");
        out.put(metric.type);
        out.put("\n");
        out.put(metric.name);
        out.put(" ");
        out.number(metric.value);
        out.put("\n");
    }
}

size_t Dsv41Server::Loop::placed() const {
    return size_t(std::count_if(slot_request.begin(), slot_request.end(), [](int32_t record) { return record >= 0; }));
}

// Whether the head's bearer token is one the server accepts, and its SHA-256. The token is hashed once and its bytes
// in the head buffer and in the hash are overwritten; it is compared, as its hash, with every accepted one, whichever
// matches.
bool Dsv41Server::Loop::authorized(Connection &connection, const Dsv41HttpHead &head, bool closes,
                                   Dsv41TokenHash &hash) {
    const std::string_view token = dsv41_http_bearer(head.authorization);
    Sha256 sha;
    sha.add(token.data(), token.size());
    const Sha256::Digest digest = sha.finish();
    sha.wipe();
    const bool sent = !token.empty();
    wipe((void *)head.authorization.data(), head.authorization.size());
    if (!sent) {
        answer(connection, Event::no_bearer, closes);
        return false;
    }
    std::copy(digest.begin(), digest.end(), hash.bytes);
    unsigned accepts = rules.any_token ? 1u : 0u;
    for (const Dsv41TokenHash &one : accepted) {
        unsigned differs = 0;
        for (size_t i = 0; i < sizeof(one.bytes); ++i) {
            differs |= unsigned(one.bytes[i] ^ hash.bytes[i]);
        }
        accepts |= unsigned(differs == 0);
    }
    if (accepts == 0) {
        answer(connection, Event::bearer_not_accepted, closes);
        return false;
    }
    return true;
}

// A request of either route that takes a body: a record, and its body read into it.
void Dsv41Server::Loop::take_chat(Connection &connection, const Dsv41HttpHead &head, bool closes, uint64_t now,
                                  Dsv41Route route, bool render) {
    // What the head says is read before the head buffer is written again.
    const bool json = dsv41_http_is_json(head.content_type);
    const size_t length = head.length, here = head.body_here, head_size = head.size;
    const bool expects = head.expects_continue, close = head.close;
    const Dsv41Room room{head.names_room, head.room, head.says_turn};
    const bool cached_said = head.says_cached;
    const uint64_t cached_tokens = head.cached;
    const bool ids_said = head.says_ids;
    const size_t said_ids = size_t(head.ids);
    const bool again_said = head.says_again, asked_again = head.again != 0;
    Dsv41TokenHash hash{};
    if (!authorized(connection, head, closes, hash)) {
        return;
    }
    if (!json || !serving) {
        answer(connection, !json ? Event::not_json_type : Event::not_ready, closes);
        return;
    }
    const int32_t record = take_record();
    if (record < 0) {
        answer(connection, Event::queue_full, closes);
        return;
    }
    Request &request = requests[size_t(record)];
    request.connection = connection.index;
    request.route = route;
    request.render = render;
    request.room = room;
    request.cached_said = cached_said;
    request.cached_tokens = cached_tokens;
    request.ids_said = ids_said;
    request.said_ids = said_ids;
    request.again_said = again_said;
    request.asked_again = asked_again;
    request.token = hash;
    request.head_at = now;
    request.body_length = length;
    request.body_size = here;
    std::copy_n(connection.head.data() + head_size, here, request.body.data());
    connection.request = record;
    connection.state = Connection::State::body;
    connection.close_after = close;
    connection.deadline = now + limits.body_ms * ms_ns;
    if (here == length) {
        dispatch(request, now);
        return;
    }
    if (expects) {
        std::copy(dsv41_http_continue.begin(), dsv41_http_continue.end(), connection.head.data());
        connection.sent = 0;
        connection.unsent = dsv41_http_continue.size();
        flush(connection, now);
    }
}

int32_t Dsv41Server::Loop::take_record() {
    const auto free_one = std::find_if(requests.begin(), requests.end(),
                                       [](const Request &request) { return request.state == Request::State::free; });
    if (free_one == requests.end()) {
        return -1;
    }
    Request &request = *free_one;
    request.state = Request::State::body;
    request.cancelled = false;
    request.slot = -1;
    request.event = Event::served;
    request.held = false;
    request.head_sent = false;
    request.ending = false;
    request.parse_counted = false;
    request.left = false;
    request.timed = false;
    request.token_timed = false;
    request.finish = Dsv41Finish::none;
    request.reply_size = 0;
    request.sent = 0;
    request.think_bytes = 0;
    request.marker = 0;
    request.fence_told = false;
    request.prefaces = request.value_begun = false;
    request.unordered = false;
    request.openers = {};
    request.cut = std::string_view::npos;
    request.completion = 0;
    request.reasoning = 0;
    request.unread_steps = 0;
    request.out_sent = 0;
    request.out_size = 0;
    request.form_error = Dsv41GrammarError::none;
    request.unenforced = 0;
    request.closed = 0;
    request.compiled = false;
    request.reply_ids = 0;
    request.reply_kept = true;
    request.reuse_sampled = false;
    ++counts.in_flight;
    return request.index;
}

void Dsv41Server::Loop::free_record(Request &request) {
    // No slot holds the request here: nothing reads its form's tables any more.
    if (request.grammar >= 0) {
        grammars.release(request.grammar);
        request.grammar = -1;
    }
    wipe(request.token.bytes, sizeof(request.token.bytes));
    wipe(request.key.bytes, sizeof(request.key.bytes));
    request.state = Request::State::free;
    --counts.in_flight;
}

void Dsv41Server::Loop::detach(Request &request) {
    if (request.connection >= 0) {
        connections[size_t(request.connection)].request = -1;
        request.connection = -1;
    }
}

// Nothing more is written for the request; what it holds is given back as soon as it may be.
void Dsv41Server::Loop::cancel(Request &request) {
    detach(request);
    request.cancelled = true;
    settle(request);
}

// Gives back what a request without a connection holds: its hold and its record. A worker's request waits for the
// worker, a placed one for the step's edge, where its slot is freed.
void Dsv41Server::Loop::settle(Request &request) {
    if (request.state == Request::State::working) {
        return;
    }
    if (request.slot >= 0) {
        dirty = true;
        return;
    }
    if (request.state == Request::State::admitted) {
        admitted.remove(request.index);
    }
    release_hold(request);
    free_record(request);
}

// A hold of an epoch before the index's last clear went with it. A request that was never placed drops its admit:
// the index holds nothing of its prompt, and the prompt sent again is cached as far as it was before.
void Dsv41Server::Loop::release_hold(Request &request) {
    if (request.held && request.epoch == epoch) {
        const std::lock_guard<std::mutex> lock(index_mutex);
        (void)(request.admitted.laid ? index.release(request.admitted.end) : index.drop(request.admitted));
    }
    request.held = false;
    forget_reply(request);
}

// Past its reply's lay, and past its hold's release, a request has no use for its key or its reply's ids: both
// are wiped from its record.
void Dsv41Server::Loop::forget_reply(Request &request) {
    wipe(request.key.bytes, sizeof(request.key.bytes));
    wipe(request.ids.data() + request.id_count, request.reply_ids * sizeof(int32_t));
    request.reply_ids = 0;
    request.reply_kept = false;
}

// The body is whole: the request goes to a worker.
void Dsv41Server::Loop::dispatch(Request &request, uint64_t now) {
    Connection &connection = connections[size_t(request.connection)];
    connection.state = Connection::State::wait;
    connection.deadline = now + limits.queue_ms * ms_ns;
    seed_state += 0x9e3779b97f4a7c15ull;
    uint64_t seed = seed_state;
    seed = (seed ^ seed >> 30) * 0xbf58476d1ce4e5b9ull;
    seed = (seed ^ seed >> 27) * 0x94d049bb133111ebull;
    request.seed = seed ^ seed >> 31;
    request.serial = ++serial;
    request.created = uint64_t(std::time(nullptr));
    request.epoch = epoch;
    request.trace_dispatch = std::getenv("TT_LAB_DECODE_TIMELINE") ? now_ns() : 0;
    request.state = Request::State::working;
    {
        const std::lock_guard<std::mutex> lock(jobs_mutex);
        jobs.push(request.index);
    }
    jobs_ready.notify_one();
}

void Dsv41Server::Loop::work(Worker &worker) {
    for (;;) {
        int32_t job = -1;
        {
            std::unique_lock<std::mutex> lock(jobs_mutex);
            jobs_ready.wait(lock, [&] { return quit || jobs.count != 0; });
            if (quit) {
                return;
            }
            job = jobs.pop();
        }
        Request &request = requests[size_t(job)];
        if (request.trace_dispatch) request.trace_worker = now_ns();
        prepare(request, worker);
        if (request.trace_dispatch) request.trace_prepared = now_ns();
        {
            const std::lock_guard<std::mutex> lock(jobs_mutex);
            done.push(job);
        }
        wake();
    }
}

// Wakes the loop's turn from another thread: a byte down its pipe, which a full pipe holds already.
void Dsv41Server::Loop::wake() {
    const char byte = 0;
    ssize_t result = 0;
    do {
        result = write(wake_write, &byte, 1);
    } while (result < 0 && errno == EINTR);
}

void Dsv41Server::Loop::refuse(Request &request, Event event, int status, const char *code, std::string_view message,
                               std::string_view param, std::string_view member) {
    request.event = event;
    request.status = status;
    request.code = code;
    Dsv41HttpWriter text(request.message, sizeof(request.message));
    text.put(message.substr(0, sizeof(request.message)));
    request.message_size = text.size();
    Dsv41HttpWriter names(request.param, sizeof(request.param));
    names.put(param);
    if (!member.empty()) {
        names.put(".");
        names.put(member);
    }
    request.param_size = names.full() ? 0 : names.size();
}

namespace {

void add_sized(Sha256 &sha, const void *bytes, size_t size) {
    unsigned char length[8];
    for (size_t i = 0; i < sizeof(length); ++i) {
        length[i] = (unsigned char)(uint64_t(size) >> (8 * i));
    }
    sha.add(length, sizeof(length));
    sha.add(bytes, size);
}

} // namespace

Dsv41PrefixKey dsv41_tenant_key(const Dsv41TokenHash &token, std::string_view user) {
    static constexpr char tag[] = "tt-lab dsv41 tenant key 1";
    Sha256 sha;
    sha.add(tag, sizeof(tag));
    add_sized(sha, token.bytes, sizeof(token.bytes));
    const unsigned char has_user = user.empty() ? 0 : 1;
    sha.add(&has_user, 1);
    if (has_user) {
        add_sized(sha, user.data(), user.size());
    }
    Sha256::Digest digest = sha.finish();
    sha.wipe();
    Dsv41PrefixKey key;
    std::copy(digest.begin(), digest.end(), key.bytes);
    wipe(digest.data(), digest.size());
    return key;
}

// A compile's refusal of a schema, or of tools a call is required of, laid on the record: the compiler's name, the
// field, the keyword as the request wrote it, and where.
void Dsv41Server::Loop::refuse_form(Request &request, const Dsv41Compiled &result) {
    const Dsv41GrammarError error = result.error;
    request.form_error = error;
    if (error == Dsv41GrammarError::no_tools || error == Dsv41GrammarError::tool_not_declared) {
        const Event event = error == Dsv41GrammarError::no_tools ? Event::no_tools : Event::tool_not_declared;
        refuse(request, event, 400, telling(event).name, telling(event).message, "tool_choice");
        return;
    }
    const FormTold &tells = form_told[size_t(error) < dsv41_grammar_errors ? size_t(error) : 0];
    char text[message_bytes];
    Dsv41HttpWriter message(text, sizeof(text));
    message.put(tells.message);
    if (error == Dsv41GrammarError::schema_json && result.json != JsonError::none) {
        message.put(": ");
        message.put(json_error_name(result.json));
    }
    if (result.tool >= 0) {
        message.put(", in tool ");
        message.number(size_t(result.tool));
    }
    message.put(", at byte ");
    message.number(result.at);
    const bool of_schema = result.tool == -1 && request.fields.sampling.format == Dsv41Format::json_schema;
    refuse(request, Event::form_refused, tells.status, tells.code, {text, message.size()},
           of_schema ? "response_format" : "tools", result.keyword.substr(0, 64));
}

namespace {

// A form's key in the cache: its tenant's key and everything a compile reads. Forms are a tenant's, as prefixes are:
// one found under another key would tell, by a first request's time, what that key had sent. A form whose ask holds
// no byte of a client (no schema, no named tool, no tools: any JSON object) tells nothing and is no tenant's: its key
// is the same under every token and user, and it is compiled once.
void form_key(const Dsv41PrefixKey &tenant, const Dsv41GrammarAsk &ask, unsigned char *key) {
    static constexpr char tag[] = "tt-lab dsv41 form 1";
    const unsigned char owned = !ask.schema.empty() || !ask.tool.empty() || !ask.tools.empty();
    const unsigned char flags[] = {owned,
                                   ask.thinking,
                                   (unsigned char)(ask.format),
                                   ask.strict,
                                   (unsigned char)(ask.tool_choice),
                                   ask.serial_calls,
                                   ask.call_form,
                                   ask.opened,
                                   ask.unordered};
    Sha256 sha;
    sha.add(tag, sizeof(tag));
    sha.add(tenant.bytes, owned ? sizeof(tenant.bytes) : 0);
    sha.add(flags, sizeof(flags));
    for (const std::string_view text : {ask.schema, ask.tool, ask.tools}) {
        add_sized(sha, text.data(), text.size());
    }
    Sha256::Digest digest = sha.finish();
    sha.wipe();
    std::copy(digest.begin(), digest.end(), key);
    wipe(digest.data(), digest.size());
}

} // namespace

// The forms no client byte shapes, compiled before the first request and held for the server's life, so that they
// never give way: any JSON object, behind a reasoning and with none, as a request that asks one and no more does,
// and behind the object's opening, as such a request's is whose prompt holds it.
void Dsv41Server::Loop::keep_forms(Worker &worker) {
    if (limits.grammars < 4) {
        refuse_start(
            "the limit grammars is under 4: the three forms of a JSON object the server keeps and a request's");
    }
    constexpr struct {
        bool thinking, opened;
    } kept[] = {{false, false}, {true, false}, {false, true}};
    for (const auto &form : kept) {
        const Dsv41GrammarAsk ask{
            form.thinking, Dsv41Format::json_object, {}, false, Dsv41ToolChoice::automatic, {}, false, false, {},
            form.opened};
        unsigned char key[32];
        form_key({}, ask, key);
        bool fresh = false;
        const int32_t entry = grammars.take(key, fresh);
        const Dsv41Compiled result =
            dsv41_grammar_compile(ask, *rules.vocab, worker.grammar, worker.tables.data(), worker.tables.size());
        if (result.error != Dsv41GrammarError::none) {
            refuse_start(std::string("the limits do not hold a JSON object's form at json_object_depth: ") +
                         dsv41_grammar_error_name(result.error));
        }
        if (!grammars.finish(entry, result, {}, worker.tables.data())) {
            refuse_start("the limit grammar_pool_bytes is under the three forms of a JSON object the server keeps");
        }
        ++kept_forms;
    }
}

// The cache's entry of `ask` under the request's tenant, held once more for the request: found, or compiled here.
// -1: no entry or no room for it beside the forms of requests in flight.
int32_t Dsv41Server::Loop::held_form(Request &request, const Dsv41GrammarAsk &ask, Worker &worker) {
    unsigned char key[32];
    form_key(request.key, ask, key);
    bool fresh = false;
    const int32_t entry = grammars.take(key, fresh);
    wipe(key, sizeof(key));
    if (entry < 0 || !fresh) {
        return entry;
    }
    const Dsv41Compiled result =
        dsv41_grammar_compile(ask, *rules.vocab, worker.grammar, worker.tables.data(), worker.tables.size());
    request.compiled = true;
    return grammars.finish(entry, result, dsv41_keyword_place(result.keyword, ask), worker.tables.data()) ? entry : -1;
}

// A request's form: compiled, or found compiled under its tenant's key, and laid in its sampling struct; a response
// schema laid in the prompt. Under tool_choice auto the call block a reply opens of itself is held to a form only
// where a declared tool is strict: a sampled reply is not ended by a form its request did not ask, and with none
// strict nothing is compiled. Strict tools under tool_choice auto that do not compile leave the reply held to no
// form, and a schema without strict that does not compile leaves it held to a JSON object. A schema that compiles to
// a value that is no object is refused whatever its strict. The request holds its
// form's entry
// from here until its record is given back, which is after its slot is freed. A render's form is laid in its prompt
// and no more: nothing is compiled for it and it holds no entry. False: the request is refused.
bool Dsv41Server::Loop::take_form(Request &request, Dsv41Request &chat, Worker &worker) {
    Dsv41ChatFields &fields = request.fields;
    Dsv41Sampling &sampling = fields.sampling;
    const bool call_form = (shape.capability & dsv41_can_call_form) != 0 && fields.tools_strict;
    const bool formed = dsv41_sampling_formed(sampling);
    const bool tools_form = !fields.tools.empty() && (call_form || sampling.tool_choice == Dsv41ToolChoice::none);
    if (!formed && !tools_form) {
        return true;
    }
    // A form asked of every reply holds from the reply's first byte, and an open reply's first bytes are the
    // prompt's: the automaton would start behind them.
    // dsv41_chat_lay_form holds that rule and lays a response schema: a front calls it too, before a state is made.
    const Dsv41FormRefusal refusal =
        dsv41_chat_lay_form(chat, dsv41_sampling_form_field(sampling), dsv41_sampling_schema(sampling), request.arena);
    if (refusal.code) {
        refuse(request, refusal.messages ? Event::messages_refused : Event::form_refused, 400, refusal.code,
               refusal.message, refusal.param);
        return false;
    }
    if (request.render) {
        return true;
    }
    // The form takes a block of more calls than one under parallel_tool_calls false too, and put_calls passes its
    // first, as of a block no form holds: a device that validates could only fail a reply whose first call stands.
    const bool serial_form = false;
    Dsv41GrammarAsk ask{fields.variables.thinking,
                        sampling.format,
                        sampling.schema,
                        fields.strict,
                        sampling.tool_choice,
                        sampling.tool,
                        serial_form,
                        call_form,
                        fields.tools,
                        fields.variables.opens_calls || dsv41_chat_opens_object(chat, fields.variables)};
    ask.unordered = rules.forms_validated && sampling.format == Dsv41Format::json_schema;
    int32_t entry = held_form(request, ask, worker);
    // A schema without strict that does not compile: the reply is held to a JSON object, and the schema's fault is
    // counted as tools' under tool_choice auto is.
    const bool loose = entry >= 0 && sampling.format == Dsv41Format::json_schema && !fields.strict &&
                       grammars.entry(entry).result.error != Dsv41GrammarError::none;
    if (loose) {
        request.form_error = grammars.entry(entry).result.error;
        grammars.release(entry);
        ask.format = Dsv41Format::json_object;
        ask.schema = {};
        ask.unordered = false;
        entry = held_form(request, ask, worker);
    }
    if (entry < 0) {
        const Told &tells = telling(Event::grammar_full);
        refuse(request, Event::grammar_full, tells.status, tells.name, tells.message);
        return false;
    }
    request.grammar = entry;
    const Dsv41GrammarCache::Entry &made = grammars.entry(entry);
    Dsv41Compiled result = made.result;
    result.keyword = dsv41_keyword_of(made, ask);
    if (result.error != Dsv41GrammarError::none && formed) {
        refuse_form(request, result);
        return false;
    }
    request.form_error = loose ? request.form_error : result.error;
    const bool held = result.error == Dsv41GrammarError::none && result.bytes != 0;
    // A schema whose value is no object: the model writes its schema back as an object in the value's place, and
    // the reply left its form at its first token on every Galaxy asked.
    const bool schemed = sampling.format == Dsv41Format::json_schema && !dsv41_sampling_must_call(sampling) && !loose;
    const bool no_object = held && schemed && !ask.opened && !dsv41_grammar_takes_object(made.grammar, ask.thinking);
    if (no_object) {
        request.form_error = Dsv41GrammarError::schema_not_supported;
        refuse(request, Event::form_refused, 400, dsv41_grammar_error_name(request.form_error),
               "a response schema whose value is no object: wrap the value in an object's property", "response_format");
        return false;
    }
    request.unordered = held && schemed && ask.unordered;
    if (held) {
        sampling.grammar = &made.grammar;
        request.openers = dsv41_grammar_openers(ask);
        request.unenforced = result.unenforced;
        request.closed = result.closed;
    }
    return true;
}

// What a request's form adds to the counts, by the compiler's names.
void Dsv41Server::Loop::count_form(const Request &request) {
    if (request.grammar < 0) {
        return;
    }
    ++(request.compiled ? counts.compiles : counts.compile_hits);
    const size_t error = size_t(request.form_error);
    if (request.event == Event::form_refused && error < dsv41_grammar_errors) {
        ++counts.form_refused[error];
        return;
    }
    if (request.event != Event::served) {
        return;
    }
    if (request.form_error != Dsv41GrammarError::none) {
        ++counts.form_not_held[error];
        note(Event::form_not_held, nullptr, dsv41_grammar_error_name(request.form_error));
        return;
    }
    for (size_t i = 0; i < std::size(dsv41_unenforced_keywords); ++i) {
        counts.unenforced[i] += request.unenforced >> i & 1;
    }
    counts.closed += request.closed != 0;
}

// A chat request's ids: the messages loaded, the reply's form, the prompt rendered and encoded, or behind the render
// its front's ids taken. False: the request is refused.
bool Dsv41Server::Loop::prepare_chat(Request &request, Worker &worker) {
    Dsv41ChatFields &fields = request.fields;
    request.arena.reset();
    Dsv41Request chat{};
    // An image block is taken with its front's ids alone: the server has no tower, and the ids hold the spans.
    Dsv41ChatLimits loads = limits.chat;
    loads.images = request.ids_said ? limits.chat.images : 0;
    const Dsv41Loaded loaded = dsv41_chat_load(fields.messages, fields.tools, {}, loads, request.arena, chat);
    if (loaded.error != Dsv41ChatError::none) {
        refuse(request, Event::messages_refused, 400, "invalid_messages", dsv41_chat_error_name(loaded.error),
               "messages");
        return false;
    }
    if (!take_form(request, chat, worker)) {
        return false;
    }
    const Dsv41Rendered rendered = dsv41_chat_render(chat, fields.variables, limits.chat, request.arena,
                                                     request.prompt.data(), request.prompt.size());
    if (rendered.error != Dsv41ChatError::none) {
        refuse(request, Event::messages_refused, 400, "invalid_messages", dsv41_chat_error_name(rendered.error),
               "messages");
        return false;
    }
    if (!open_reply(request, {request.prompt.data() + rendered.size - rendered.opened, rendered.opened})) {
        return false;
    }
    if (request.ids_said) {
        return take_said_ids(request, chat.image_count != 0);
    }
    const Dsv41Encoded encoded = rules.tokenizer->encode({request.prompt.data(), rendered.size}, request.ids.data(),
                                                         request.ids.size(), worker.tokens);
    if (encoded.error != Dsv41EncodeError::none) {
        refuse(request, Event::prompt_refused, 400, "invalid_prompt", dsv41_encode_error_name(encoded.error),
               "messages");
        return false;
    }
    request.id_count = encoded.count;
    return true;
}

// The call block's opening a request's prompt ends with (Dsv41Rendered's opened; none: empty), laid as its reply's
// first text: the reply goes on inside the block, and its parse reads the block from its start. A JSON object's
// opening likewise: it is the first of the reply's content, a stream's first chunk of it, and a stop string in it
// cuts the content there, as one in a token's text does. False: the request is refused.
bool Dsv41Server::Loop::open_reply(Request &request, std::string_view opening) {
    if (opening.size() > limits.reply_bytes) {
        const Told &tells = telling(Event::reply_too_long);
        refuse(request, Event::reply_too_long, tells.status, tells.name, tells.message);
        return false;
    }
    std::copy(opening.begin(), opening.end(), request.reply.data());
    request.reply_size = opening.size();
    for (size_t i = 0; !request.fields.variables.opens_calls && i < request.fields.stop_count; ++i) {
        request.cut = std::min(request.cut, opening.find(request.fields.stops[i]));
    }
    return true;
}

// A request's ids as its front made them (X-Dsv41-Ids), the words behind its body's JSON: one at least, as many as a
// prompt's at most, each one of the vocabulary's or, where its messages have images, an image word. The device
// holds them to the state it seats, as any prompt's. False: the request is refused.
bool Dsv41Server::Loop::take_said_ids(Request &request, bool images) {
    const size_t count = request.said_ids;
    const char *refusal = count == 0                   ? "X-Dsv41-Ids says no id"
                          : count > request.ids.size() ? dsv41_encode_error_name(Dsv41EncodeError::ids_full)
                                                       : nullptr;
    if (refusal == nullptr) {
        std::memcpy(request.ids.data(), request.body.data() + request.body_size - count * sizeof(int32_t),
                    count * sizeof(int32_t));
        const bool stray = std::any_of(request.ids.begin(), request.ids.begin() + ptrdiff_t(count), [&](int32_t id) {
            return uint32_t(id) >= rules.tokenizer->size() && !(images && dsv41_image_word_is(id));
        });
        refusal = stray ? "a token id that is not one of the vocabulary's" : nullptr;
    }
    if (refusal != nullptr) {
        refuse(request, Event::prompt_refused, 400, "invalid_prompt", refusal, dsv41_prompt_field(request.route));
        return false;
    }
    request.id_count = count;
    return true;
}

// A completions request's ids: its front's, its prompt's own, or its string encoded. False: the request is refused.
bool Dsv41Server::Loop::prepare_prompt(Request &request, Worker &worker) {
    if (request.ids_said) {
        return take_said_ids(request, false);
    }
    const Dsv41PromptIds laid =
        dsv41_prompt_ids(request.fields, *rules.tokenizer, request.prompt.data(), request.prompt.size(),
                         request.ids.data(), request.ids.size(), worker.tokens);
    if (laid.refusal) {
        refuse(request, Event::prompt_refused, 400, "invalid_prompt", laid.refusal, "prompt");
        return false;
    }
    request.id_count = laid.count;
    return true;
}

// A worker's part of a request: the body's fields, the tenant's key, the prompt's ids by its route, held to the
// device's context, and the prefix index's admit, which fixes the cached count. A refusal is laid on the record for
// the loop to answer. Allocates nothing.
void Dsv41Server::Loop::prepare(Request &request, Worker &worker) {
    if (request.cancelled) {
        return;
    }
    Dsv41ChatFields &fields = request.fields;
    const bool chat = request.route == Dsv41Route::chat;
    // The head held a front's ids to the body's length (dsv41_http_head): the JSON is what stands before them.
    const std::string_view body(request.body.data(), request.body_size - request.said_ids * sizeof(int32_t));
    const Dsv41Mapped mapped = chat ? dsv41_chat_fields(body, field_rules, request.stops.data(), fields)
                                    : dsv41_completion_fields(body, field_rules, request.stops.data(), fields);
    if (mapped.error == Dsv41FieldError::json) {
        char text[message_bytes];
        Dsv41HttpWriter message(text, sizeof(text));
        message.put(dsv41_field_error_name(mapped.error));
        message.put(": ");
        message.put(json_error_name(mapped.json.error));
        message.put(", at byte ");
        message.number(mapped.json.at);
        refuse(request, Event::field_refused, 400, dsv41_field_error_code(mapped.error), {text, message.size()});
        return;
    }
    if (mapped.error != Dsv41FieldError::none) {
        refuse(request, Event::field_refused, dsv41_field_error_status(mapped.error),
               dsv41_field_error_code(mapped.error), dsv41_field_error_name(mapped.error), mapped.field, mapped.member);
        return;
    }
    request.key = dsv41_tenant_key(request.token, fields.user);
    const bool prefaces = chat && dsv41_chat_tells_content(fields);
    if (request.again_said && !prefaces) {
        refuse(request, Event::field_refused, 400, "again_refused",
               "X-Dsv41-Again on a request whose reply's first token does not tell content from a tool's call");
        return;
    }
    if (request.asked_again) {
        dsv41_chat_as_content(fields);
    }
    request.prefaces = prefaces && !request.asked_again;
    fields.sampling.no_calls = chat && !may_call(fields);

    if (!(chat ? prepare_chat(request, worker) : prepare_prompt(request, worker))) {
        return;
    }
    // A render ends at its ids: it asks no reply, takes no seat and lays nothing in the prefix index.
    if (request.render) {
        return;
    }
    // A prompt that fills the context is the request's to change.
    const size_t count = request.id_count;
    // A front's count of the prompt's tokens its cache held is within the prompt: one past it is the front's mistake.
    if (request.cached_said && request.cached_tokens > count) {
        refuse(request, Event::prompt_refused, 400, "cached_tokens_bound",
               "X-Dsv41-Cached-Tokens says more tokens than the prompt holds");
        return;
    }
    if (count >= shape.context_tokens) {
        const Told &tells = telling(Event::context_length);
        refuse(request, Event::context_length, 400, tells.name, tells.message, dsv41_prompt_field(request.route));
        return;
    }
    // What the context leaves and the device's own bound for a reply are the clamps: a limit over either is served
    // to the nearer, where the reply ends by its length.
    const uint32_t most = unlimited(count);
    fields.sampling.max_tokens = fields.limited ? std::min(fields.sampling.max_tokens, most) : most;
    if (!fields.seeded) {
        fields.sampling.seed = request.seed;
    }
    Dsv41PrefixError error = Dsv41PrefixError::none;
    bool reset = false;
    {
        const std::lock_guard<std::mutex> lock(index_mutex);
        reset = epoch != request.epoch;
        if (!reset && !request.cancelled) {
            request.admitted = index.admit(request.key, request.ids.data(), request.id_count);
            error = request.admitted.error;
            request.held = error == Dsv41PrefixError::none;
        }
    }
    if (reset) {
        const Told &tells = telling(Event::device_reset);
        refuse(request, Event::device_reset, tells.status, tells.name, tells.message);
        return;
    }
    if (error != Dsv41PrefixError::none) {
        const Event event = prefix_refusal(error);
        refuse(request, event, telling(event).status, telling(event).name, dsv41_prefix_error_name(error));
        return;
    }
    look_reuse(request);
}

// The reply-reuse measurement's read of a chat request's prompt, on its worker: one line of counts.
void Dsv41Server::Loop::look_reuse(Request &request) {
    if (request.route != Dsv41Route::chat || request.render || !reuse.sampled(request.serial)) {
        return;
    }
    const size_t held = request.cached_said ? size_t(request.cached_tokens) : size_t(request.admitted.usage.cached);
    const Dsv41ReplyLook got = reuse.look(request.ids.data(), request.id_count, held);
    request.reuse_key = Dsv41ReplyReuse::prompt_hash(request.ids.data(), request.id_count);
    request.reuse_sampled = true;
    if (got.kind != Dsv41ReplyClass::first_turn) {
        std::printf("dsv41-serve: reply reuse: %s, new rows %zu, the earlier reply's %zu ids at %zu, %zu of them new, "
                    "%zu matched%s%s; %.1f s behind its reply\n",
                    dsv41_reply_class_name(got.kind), got.new_rows, got.segment, got.at, got.in_new, got.matched,
                    got.reasoning ? ", with reasoning" : "", got.calls ? ", which ended in a tool call" : "",
                    got.gap_s);
    }
}

// The reply-reuse measurement's record of a reply the device ended, behind its prompt's ids.
void Dsv41Server::Loop::record_reuse(const Request &request) {
    const bool ended = request.finish == Dsv41Finish::stop || request.finish == Dsv41Finish::limit;
    if (request.reuse_sampled && ended && request.reply_kept && request.reply_ids != 0) {
        reuse.record(request.reuse_key, request.id_count, request.ids.data() + request.id_count, request.reply_ids,
                     request.phase == Phase::calls);
    }
}

// The measurement's records and sampling from the environment: TT_LAB_DSV41_REPLY_RECORDS (200,000; 0 is off) and
// TT_LAB_DSV41_REPLY_SAMPLE (1: every request).
void Dsv41Server::Loop::set_reuse(const Dsv41Tokenizer &tokenizer, Dsv41TokenizerScratch &scratch) {
    const char *records = std::getenv("TT_LAB_DSV41_REPLY_RECORDS");
    const char *sample = std::getenv("TT_LAB_DSV41_REPLY_SAMPLE");
    const size_t count = records && *records ? size_t(std::strtoull(records, nullptr, 10)) : 200000;
    const uint32_t every = sample && *sample ? uint32_t(std::strtoul(sample, nullptr, 10)) : 1;
    int32_t ids[2];
    const auto one = [&](std::string_view text) {
        const Dsv41Encoded tag = tokenizer.encode(text, ids, 2, scratch);
        return tag.error == Dsv41EncodeError::none && tag.count == 1 ? ids[0] : -1;
    };
    const Dsv41ReplyTokens read_by{one("<｜Assistant｜>"), one("<think>"), think_end, shape.end_token};
    if (read_by.assistant < 0 || read_by.think_open < 0) {
        std::printf("dsv41-serve: reply reuse off: the vocabulary has no one token for <｜Assistant｜> or <think>\n");
        return;
    }
    reuse.set(read_by, count, every);
}

// A request is back from its worker.
void Dsv41Server::Loop::worked(Request &request) {
    request.state = Request::State::done;
    if (request.cancelled) {
        settle(request);
        return;
    }
    count_form(request);
    Connection &connection = connections[size_t(request.connection)];
    if (request.event != Event::served) {
        answer_refusal(connection, request);
        return;
    }
    if (request.render) {
        lay_render(request);
        return;
    }
    request.state = Request::State::admitted;
    if (request.trace_dispatch) request.trace_admitted = now_ns();
    admitted.push(request.index);
    dirty = true;
    unoffered = true;
}

// A render's response, whole in the record's buffer: its request's prompt ids as the completion would run them.
void Dsv41Server::Loop::lay_render(Request &request) {
    Connection &connection = connections[size_t(request.connection)];
    Dsv41HttpWriter out = appending(request);
    dsv41_render_response(out, model, request.ids.data(), request.id_count, connection.close_after);
    if (!commit(request, out)) {
        fail(request, Event::reply_too_long);
        return;
    }
    request.state = Request::State::done;
    // Its wait is over, as a placed request's is: what bounds its response is its client's taking it (write_ms).
    connection.deadline = 0;
    note(Event::served, &connection);
    flush(connection, now_ns());
}

// Between two steps: the rings are read, the slots of requests that ended are freed and their holds released, the
// admitted requests are laid in the free slots in their order, and the next step begins if a user can commit or a
// request waits for an edge the device seats it at. A reply that ended goes out behind its slot's free: its seat is
// free when its client reads its end.
void Dsv41Server::Loop::edge(uint64_t now) {
    dirty = false;
    for (uint32_t slot = 0; slot < shape.slots; ++slot) {
        const int32_t record = slot_request[slot];
        if (record >= 0 && !read_slot(requests[size_t(record)])) {
            wedge();
            return;
        }
    }
    for (uint32_t slot = 0; slot < shape.slots; ++slot) {
        const int32_t record = slot_request[slot];
        if (record < 0 ||
            (!requests[size_t(record)].cancelled && requests[size_t(record)].state != Request::State::done)) {
            continue;
        }
        if (rules.device->free(slot) != Dsv41DeviceError::none) {
            wedge();
            return;
        }
        Request &request = requests[size_t(record)];
        slot_request[slot] = -1;
        request.slot = -1;
        release_hold(request);
        if (request.connection < 0) {
            settle(request);
            continue;
        }
        flush(connections[size_t(request.connection)], now);
    }
    // A request the device seats not now is asked again at a step's end, with no user of its own to commit in it.
    bool commits = place_admitted();
    // A user whose reads were held back for a ring's worth of steps is stalled in its ring: a step would commit
    // nothing for it.
    for (const int32_t record : slot_request) {
        commits = commits || (record >= 0 &&
                              uint64_t(requests[size_t(record)].unread_steps) * shape.step_tokens <= shape.ring_tokens);
    }
    if (!commits) {
        return;
    }
    if (rules.device->begin_step() != Dsv41DeviceError::none) {
        wedge();
        return;
    }
    in_step = true;
    step_deadline = now + limits.step_ms * ms_ns;
    step_due = now;
}

// Reads a placed request's ring, as many tokens as its response buffer has room for at a token's most. False when
// the device refuses the read.
bool Dsv41Server::Loop::read_slot(Request &request) {
    if (request.state != Request::State::placed || request.cancelled) {
        return true;
    }
    size_t room = shape.ring_tokens;
    if (request.fields.stream) {
        const size_t free_bytes = request.out.size() - (request.out_size - request.out_sent);
        room = std::min(room, free_bytes < stream_reserve ? 0 : (free_bytes - stream_reserve) / token_cost);
    }
    if (request.fields.stream && request.phase != Phase::calls) {
        room = std::min(room, (limits.reply_bytes - request.reply_size) / longest);
    }
    if (room == 0 || request.ending) {
        ++request.unread_steps;
        return true;
    }
    request.unread_steps = 0;
    const Dsv41Read read = rules.device->read(uint32_t(request.slot), tokens.data(), room);
    if (read.error != Dsv41DeviceError::none) {
        return false;
    }
    keep_reply(request, read.count);
    take_tokens(request, read.count, read.finish);
    return true;
}

// Keeps a read's ids behind the request's prompt's and its reply's so far. A run past a prompt's bound is no later
// request's prompt: its ids are not kept and its reply is not laid.
void Dsv41Server::Loop::keep_reply(Request &request, size_t count) {
    const size_t kept = request.id_count + request.reply_ids;
    request.reply_kept = request.reply_kept && count <= request.ids.size() - kept;
    if (!request.reply_kept) {
        return;
    }
    std::copy_n(tokens.begin(), count, request.ids.begin() + ptrdiff_t(kept));
    request.reply_ids += count;
}

// A served reply the device ended: it committed the reply's ids behind the prompt's, so the index holds the run of
// both under the request's key from here on, and the tenant's next prompt is matched through them. Only a reply
// whose every id read is one of its counted tokens is laid: one the server ended before the device did is not, nor
// one that was whole where it left its form (Dsv41Finish::whole), whose user committed more behind it. The
// request's hold moves from its prompt's end to the run's, released with its slot as before; its own counts stay
// its admit's. A run the index has no room for is not laid, and the prompt stays, unpinned.
void Dsv41Server::Loop::lay_reply(Request &request) {
    const size_t count = request.id_count + request.reply_ids;
    const bool ended = request.finish == Dsv41Finish::stop || request.finish == Dsv41Finish::limit;
    const std::lock_guard<std::mutex> lock(index_mutex);
    if (!ended || !request.held || request.epoch != epoch || !request.admitted.laid || !request.reply_kept ||
        request.reply_ids == 0 || request.reply_ids != request.completion) {
        return;
    }
    (void)index.release(request.admitted.end);
    Dsv41Admitted run = index.admit(request.key, request.ids.data(), count);
    request.held = run.error == Dsv41PrefixError::none;
    if (request.held) {
        (void)index.lay(run, request.key, request.ids.data(), count);
        request.admitted.end = run.end;
    }
    forget_reply(request);
}

// The limit of a request that gave none, behind a prompt of `count` ids: what the context leaves, the device's bound
// for a reply at most.
uint32_t Dsv41Server::Loop::unlimited(size_t count) const {
    return std::min(uint32_t(shape.context_tokens - count), shape.reply_tokens);
}

// The device's seat of a request's prompt, in the room its head names. A request that gave no limit is asked the
// bound; where the device has less room behind its prompt and tells the most the prompt takes, it is seated again
// with that, and its reply ends there by its length. A request's own limit over that room is lowered to it the same
// (as other providers serve a max_tokens over what a prompt leaves), and said by a line; where the device tells no
// most, it is refused reply_bound, a 429.
Dsv41Seat Dsv41Server::Loop::seat_of(Request &request) {
    Dsv41Sampling &sampling = request.fields.sampling;
    sampling.room = request.room;
    if (!request.fields.limited) {
        sampling.max_tokens = unlimited(request.id_count);
    }
    const Dsv41Seat seat = rules.device->seat(request.ids.data(), request.id_count, sampling);
    if (seat.error != Dsv41DeviceError::reply_limit || seat.most == 0) {
        return seat;
    }
    if (request.fields.limited) {
        std::printf("dsv41-serve: request %llu: max_tokens %u is over its seat's room behind its prompt: served %u at "
                    "most\n",
                    (unsigned long long)request.serial, sampling.max_tokens, seat.most);
        std::fflush(stdout);
    }
    sampling.max_tokens = seat.most;
    return rules.device->seat(request.ids.data(), request.id_count, sampling);
}

// The free slot a seat gives a request: the one it names, or the first where any takes it; -1 while that slot, or
// every slot, holds a user, and where the device seats it not now.
int32_t Dsv41Server::Loop::free_seat(const Dsv41Seat &seat) const {
    if (seat.later) {
        return -1;
    }
    if (!seat.any) {
        return slot_request[seat.slot] < 0 ? int32_t(seat.slot) : -1;
    }
    const auto free_slot = std::find(slot_request.begin(), slot_request.end(), -1);
    return free_slot == slot_request.end() ? -1 : int32_t(free_slot - slot_request.begin());
}

// Every admitted request once, in the line's order, each laid in the slot the device seats its prompt in. One whose
// slot holds a user, or that the device seats not now, goes back in the line and holds up none behind it; those
// that wait keep their order. True where one waits on the device's word: a step's end is the edge it is asked at
// again, with no user to commit in it. Between steps, inside a step the device takes users into, and once inside
// any step for a request admitted in it.
bool Dsv41Server::Loop::place_admitted() {
    bool later = false;
    unoffered = false;
    for (size_t waiting = admitted.count; waiting != 0; --waiting) {
        const int32_t record = admitted.pop();
        Request &request = requests[size_t(record)];
        const Dsv41Seat seat = seat_of(request);
        Dsv41DeviceError error = seat.error;
        if (error == Dsv41DeviceError::none && !seat.later && !seat.any && seat.slot >= shape.slots) {
            error = Dsv41DeviceError::bad_slot;
        }
        const int32_t slot = error == Dsv41DeviceError::none ? free_seat(seat) : -1;
        if (error == Dsv41DeviceError::none && slot < 0) {
            admitted.push(record);
            later = later || seat.later;
            continue;
        }
        Connection &connection = connections[size_t(request.connection)];
        request.state = Request::State::placed;
        if (request.trace_dispatch) request.trace_laying = now_ns();
        const Dsv41PrefixError again = error == Dsv41DeviceError::none ? admit_again(request) : Dsv41PrefixError::none;
        if (again != Dsv41PrefixError::none) {
            const Event event = prefix_refusal(again);
            answer(connection, event, telling(event).status, telling(event).name, dsv41_prefix_error_name(again), "",
                   connection.close_after);
            continue;
        }
        if (error == Dsv41DeviceError::none) {
            error = rules.device->place(uint32_t(slot), request.ids.data(), request.id_count,
                                        request.admitted.usage.cached, request.fields.sampling, request.fields.stream);
        }
        // Offered inside a step whose taking ended behind the device's last word: the request waits for the edge.
        if (in_step && error == Dsv41DeviceError::in_step) {
            request.state = Request::State::admitted;
            admitted.push(record);
            continue;
        }
        // A limit over what the device has room for is the request's to lower, as one over the device's bound is.
        const bool limit = error == Dsv41DeviceError::reply_limit;
        const Event refusal = limit                                      ? Event::reply_bound
                              : error == Dsv41DeviceError::turn_unseated ? Event::turn_unseated
                                                                         : Event::device_refused;
        // A seat that tells the most its prompt takes has the refusal say it.
        char most[128] = "";
        if (limit && seat.most != 0) {
            std::snprintf(most, sizeof(most),
                          "the reply's limit is over the device's room behind this prompt: give a max_tokens of %u at "
                          "most",
                          seat.most);
        }
        if (error != Dsv41DeviceError::none) {
            answer(connection, refusal, telling(refusal).status, telling(refusal).name,
                   most[0] != '\0' ? std::string_view(most) : std::string_view(dsv41_device_error_name(error)),
                   limit ? "max_tokens" : "", connection.close_after);
            continue;
        }
        request.slot = slot;
        slot_request[size_t(slot)] = record;
        if (request.trace_dispatch) request.trace_seated = now_ns();
        // A reply whose prompt opened its call block (open_reply) is inside the block from its first token.
        request.phase = request.fields.variables.thinking      ? Phase::reasoning
                        : request.fields.variables.opens_calls ? Phase::calls
                                                               : Phase::content;
        connection.deadline = 0;
        lay_prompt(request);
    }
    return later;
}

// The request's admit, taken again where the index laid a prompt or a reply under its key since it: the count is
// what the index holds of the prompt as it is seated, a reply's ids its own tenant's request ended a step ago among
// them. One walk of the prompt's ids on the loop's thread; with no lay under its key since the admit, none: what
// other tenants laid costs a hash of the key.
Dsv41PrefixError Dsv41Server::Loop::admit_again(Request &request) {
    const std::lock_guard<std::mutex> lock(index_mutex);
    if (index.lays(request.key) == request.admitted.lays) {
        return Dsv41PrefixError::none;
    }
    (void)index.drop(request.admitted);
    request.admitted = index.admit(request.key, request.ids.data(), request.id_count);
    request.held = request.admitted.error == Dsv41PrefixError::none;
    ++counts.retaken;
    return request.admitted.error;
}

// The device holds the request's prompt, so the index does from here on.
void Dsv41Server::Loop::lay_prompt(Request &request) {
    const std::lock_guard<std::mutex> lock(index_mutex);
    (void)index.lay(request.admitted, request.key, request.ids.data(), request.id_count);
}

// The device does not serve: every request in flight fails with an error its client may retry on, the device is
// reset, and the prefix index is cleared with it, since the device holds no prefix any more.
void Dsv41Server::Loop::wedge() {
    note(Event::device_reset);
    fail_all(Event::device_reset);
    rules.device->reset();
    {
        const std::lock_guard<std::mutex> lock(index_mutex);
        index.clear();
        ++epoch;
    }
    serving = false;
    in_step = false;
    ready_due = 0;
}

// Fails every request in flight but those whose response is whole. The device's users are taken as gone.
void Dsv41Server::Loop::fail_all(Event event) {
    std::fill(slot_request.begin(), slot_request.end(), -1);
    for (Request &request : requests) {
        if (request.state == Request::State::free) {
            continue;
        }
        request.slot = -1;
        if (request.state != Request::State::working) {
            release_hold(request);
        }
        if (request.connection < 0) {
            settle(request);
            continue;
        }
        Connection &connection = connections[size_t(request.connection)];
        if (request.state == Request::State::placed) {
            fail(request, event);
        } else if (request.state != Request::State::done) {
            answer(connection, event, connection.close_after || request.state == Request::State::body);
        }
    }
}

// Fails a placed request: before its response's first byte with the event's status, after it with an error chunk
// and the body's end.
void Dsv41Server::Loop::fail(Request &request, Event event) {
    Connection &connection = connections[size_t(request.connection)];
    if (!request.head_sent) {
        answer(connection, event, connection.close_after);
        return;
    }
    note(event, &connection);
    const Told &tells = telling(event);
    Dsv41HttpWriter out = appending(request);
    const size_t chunk = dsv41_sse_begin(out);
    const bool same = same_elsewhere(event, request);
    const std::string_view text = same ? same_elsewhere_message : tells.message;
    dsv41_http_error_object(out, text, error_type(same ? same_elsewhere_status : tells.status), {}, tells.name);
    dsv41_sse_end(out, chunk);
    out.put("0\r\n\r\n");
    if (!commit(request, out)) {
        drop(connection, Event::client_gone);
        return;
    }
    request.ending = false;
    request.state = Request::State::done;
    connection.close_after = true;
    flush(connection, now_ns());
}

// A writer at the end of a reply's response bytes, the ones not yet sent moved to the buffer's start.
Dsv41HttpWriter Dsv41Server::Loop::appending(Request &request) {
    std::copy(request.out.begin() + ptrdiff_t(request.out_sent), request.out.begin() + ptrdiff_t(request.out_size),
              request.out.begin());
    request.out_size -= request.out_sent;
    request.out_sent = 0;
    return Dsv41HttpWriter(request.out.data() + request.out_size, request.out.size() - request.out_size);
}

// Keeps what was written, all of it or, when it did not fit, none.
bool Dsv41Server::Loop::commit(Request &request, const Dsv41HttpWriter &written) {
    if (written.full()) {
        return false;
    }
    request.out_size += written.size();
    return true;
}

namespace {

void put_hex(Dsv41HttpWriter &out, uint64_t value, size_t digits) {
    constexpr std::string_view hex = "0123456789abcdef";
    char text[16];
    for (size_t i = 0; i < digits; ++i) {
        text[i] = hex[value >> (4 * (digits - 1 - i)) & 15];
    }
    out.put({text, digits});
}

// The bytes at the end of `text` that may begin `marker`: a stream holds them back.
size_t marker_held(std::string_view text, std::string_view marker) {
    for (size_t held = std::min(text.size(), marker.size() - 1); held != 0; --held) {
        if (text.substr(text.size() - held) == marker.substr(0, held)) {
            return held;
        }
    }
    return 0;
}

// Whether a reply's call block is its calls: a chat reply's that may call a tool. A completions reply has no call
// block, and where no tool may be called a block the device did not bar is the reply's content.
bool takes_calls(const Request &request) {
    return request.route == Dsv41Route::chat && !request.fields.sampling.no_calls;
}

// Whether the text a reply is at is kept out of its response: the reasoning of a request that excludes it.
bool text_excluded(const Request &request) {
    return request.phase == Phase::reasoning && request.fields.reasoning_excluded;
}

// Whether a reply is in its preface, or has not told yet: its form takes a preface before a call
// (dsv41_chat_tells_content), and its content has neither begun as a value nor come to the call block's marker.
bool prefacing(const Request &request) {
    return request.prefaces && request.phase == Phase::content && !request.value_begun;
}

// Whether a stream's head waits: for its reply's end, or while the reply is in its preface. A reply whose prompt
// opened its call block shows nothing before the block is whole, so one that leaves its form fails as a reply that
// is no stream's does: by a status, which its router sends again where another server may hold the form, and never
// by an error chunk.
bool holds_head(const Request &request) {
    return request.fields.variables.opens_calls || prefacing(request);
}

// Whether a reply's content is a JSON value its form holds and its first bytes have not yet told whether a code
// fence's opening line begins it (dsv41_json_fence): until they do nothing of the content is scanned or sent.
bool awaits_fence(const Request &request) {
    const Dsv41Sampling &sampling = request.fields.sampling;
    return request.phase == Phase::content && !request.fence_told && sampling.format != Dsv41Format::text &&
           !dsv41_sampling_must_call(sampling);
}

// The bytes at the end of a stream's unsent text that wait for the text behind them: a UTF-8 sequence not yet
// whole and, in the content, a beginning of the call block's marker (a reply's that takes calls) or of a stop
// string, and all of a JSON reply's content that may yet be a code fence's opening line.
size_t stream_held(const Request &request, std::string_view pending) {
    size_t held = dsv41_utf8_held(pending);
    if (request.phase != Phase::content) {
        return held;
    }
    if (awaits_fence(request) || prefacing(request)) {
        return pending.size();
    }
    if (takes_calls(request)) {
        held = std::max(held, marker_held(pending, dsv41_calls_start));
    }
    for (size_t i = 0; i < request.fields.stop_count; ++i) {
        held = std::max(held, marker_held(pending, request.fields.stops[i]));
    }
    return held;
}

} // namespace

void Dsv41Server::Loop::put_chunk_head(Dsv41HttpWriter &out, const Request &request) {
    const bool chat = request.route == Dsv41Route::chat;
    out.put(chat ? "{\"id\":\"chatcmpl-" : "{\"id\":\"cmpl-");
    put_hex(out, started, 8);
    put_hex(out, request.serial, 8);
    out.put(!chat                   ? "\",\"object\":\"text_completion\",\"created\":"
            : request.fields.stream ? "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                    : "\",\"object\":\"chat.completion\",\"created\":");
    out.number(request.created);
    out.put(",\"model\":");
    out.json_string(model);
    out.put(",\"choices\":[{\"index\":0,");
}

// A chat stream's first chunk, the role. A completions stream has none: its first chunk is its first text.
void Dsv41Server::Loop::put_role(Dsv41HttpWriter &out, const Request &request) {
    if (request.route != Dsv41Route::chat) {
        return;
    }
    const size_t chunk = dsv41_sse_begin(out);
    put_chunk_head(out, request);
    out.put("\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}");
    dsv41_sse_end(out, chunk);
}

// A chunk of one text: a chat stream's delta under `key`, a completions stream's text.
void Dsv41Server::Loop::put_chunk(Dsv41HttpWriter &out, const Request &request, std::string_view key,
                                  std::string_view text) {
    const bool chat = request.route == Dsv41Route::chat;
    const size_t chunk = dsv41_sse_begin(out);
    put_chunk_head(out, request);
    out.put(chat ? "\"delta\":{\"" : "\"");
    out.put(chat ? key : "text");
    out.put("\":");
    out.json_string(text);
    out.put(chat ? "},\"finish_reason\":null}]}" : ",\"logprobs\":null,\"finish_reason\":null}]}");
    dsv41_sse_end(out, chunk);
}

void Dsv41Server::Loop::put_usage(Dsv41HttpWriter &out, const Request &request) {
    const Dsv41Usage &usage = request.admitted.usage;
    out.put("\"usage\":{\"prompt_tokens\":");
    out.number(usage.prompt);
    out.put(",\"completion_tokens\":");
    out.number(request.completion);
    out.put(",\"total_tokens\":");
    out.number(uint64_t(usage.prompt) + request.completion);
    out.put(",\"prompt_tokens_details\":{\"cached_tokens\":");
    out.number(request.cached_said ? request.cached_tokens : usage.cached);
    out.put("},\"completion_tokens_details\":{\"reasoning_tokens\":");
    out.number(request.reasoning);
    out.put("}}");
}

// The calls of a reply's block as tool calls: with parallel_tool_calls false the first alone, which no form holds a
// block under tool_choice auto to.
void Dsv41Server::Loop::put_calls(Dsv41HttpWriter &out, const Request &request, const Dsv41Reply &reply, bool indexed) {
    const size_t count =
        request.fields.sampling.serial_calls ? std::min<size_t>(reply.call_count, 1) : reply.call_count;
    out.put("\"tool_calls\":[");
    for (size_t i = 0; i < count; ++i) {
        const Dsv41Call &call = reply.calls[i];
        out.put(i ? ",{" : "{");
        if (indexed) {
            out.put("\"index\":");
            out.number(i);
            out.put(",");
        }
        out.put("\"id\":\"call_");
        put_hex(out, started, 8);
        put_hex(out, request.serial, 8);
        out.put("_");
        out.number(i);
        out.put("\",\"type\":\"function\",\"function\":{\"name\":");
        out.json_string(call.name);
        if (!call.ns.empty()) {
            out.put(",\"namespace\":");
            out.json_string(call.ns);
        }
        out.put(",\"arguments\":");
        out.json_string(call.arguments);
        out.put("}}");
    }
    out.put("]");
}

namespace {

const char *finish_reason(const Request &request, bool has_calls) {
    return request.cut != std::string_view::npos || request.left ? "stop"
           : request.finish == Dsv41Finish::limit                ? "length"
           : has_calls                                           ? "tool_calls"
                                                                 : "stop";
}

} // namespace

// A choice's end and what follows it in a response or in a stream's last chunk: the finish reason and the usage.
void Dsv41Server::Loop::put_end(Dsv41HttpWriter &out, const Request &request, bool has_calls) {
    out.put("\"finish_reason\":\"");
    out.put(finish_reason(request, has_calls));
    out.put("\"}],");
    put_usage(out, request);
    out.put("}");
}

// The body of a stream false response. A completions reply is its text whole, to a stop string's cut.
void Dsv41Server::Loop::put_completion(Dsv41HttpWriter &out, const Request &request, const Dsv41Reply &reply,
                                       bool has_calls) {
    const std::string_view text(request.reply.data(), request.reply_size);
    const bool reasons = request.phase == Phase::reasoning;
    const size_t begin = reasons ? text.size() : request.think_bytes;
    const size_t end = request.cut != std::string_view::npos ? request.cut : has_calls ? request.marker : text.size();
    put_chunk_head(out, request);
    if (request.route == Dsv41Route::completions) {
        out.put("\"text\":");
        out.json_string(text.substr(0, end));
        out.put(",\"logprobs\":null,");
        put_end(out, request, false);
        return;
    }
    out.put("\"message\":{\"role\":\"assistant\",\"content\":");
    if (has_calls && end == begin) {
        out.put("null");
    } else {
        out.json_string(text.substr(begin, end - begin));
    }
    if (request.fields.variables.thinking && !request.fields.reasoning_excluded) {
        out.put(",\"reasoning_content\":");
        out.json_string(text.substr(0, begin));
    }
    if (has_calls) {
        out.put(",");
        put_calls(out, request, reply, false);
    }
    out.put("},");
    put_end(out, request, has_calls);
}

// The reply's call block parsed as the release parses a reply's: the end token's text is laid after the block, in
// the room the reply buffer keeps for it. False when it does not parse or holds no call: it is then content.
bool Dsv41Server::Loop::parse_calls(Request &request, std::string_view block, Dsv41Reply &reply) {
    std::copy(end_text.begin(), end_text.end(),
              request.reply.data() + (block.data() - request.reply.data()) + block.size());
    request.arena.reset();
    reply = dsv41_reply_parse({block.data(), block.size() + end_text.size()}, false, request.fields.tools, limits.chat,
                              request.arena);
    return reply.error == Dsv41ReplyError::none && reply.call_count != 0 && reply.content.empty();
}

// Whether a reply whose form took a schema's members in any order (the request's unordered) holds what that form
// does not: every object's required members, each member once. Its content is whole in `reply`, a stream's too
// (the request's sent). A reply cut short of its value's end, by its limit, a stop string or a token that ends it, is
// not asked, nor is one that is a call.
bool Dsv41Server::Loop::members_held(const Request &request) const {
    const bool whole = dsv41_finish_stopped(request.finish) && request.cut == std::string_view::npos && !request.left;
    const std::string_view content(request.reply.data() + request.think_bytes,
                                   request.reply_size - request.think_bytes);
    if (!request.unordered || !whole || request.phase != Phase::content || content.empty()) {
        return true;
    }
    const JsonChecked checked = json_check(content, limits.chat.json_depth);
    return checked.error != JsonError::none ||
           dsv41_schema_holds(request.fields.sampling.schema, json_value(content, checked));
}

// A stream's response head and its role chunk into the record's buffer, once, with the read that brings its reply's
// first token or its end, and with its end alone where the head waits for it (holds_head): until then a fault is
// the status a reply that is no stream gets, which a router sends again. False: the request failed.
bool Dsv41Server::Loop::open_stream(Request &request) {
    if (request.head_sent) {
        return true;
    }
    Dsv41HttpResponse response{};
    response.status = 200;
    response.content_type = "text/event-stream";
    response.chunked = true;
    response.close = connections[size_t(request.connection)].close_after;
    Dsv41HttpWriter out = appending(request);
    (void)dsv41_http_response(out, response);
    put_role(out, request);
    if (!commit(request, out)) {
        fail(request, Event::reply_too_long);
        return false;
    }
    request.head_sent = true;
    return true;
}

namespace {

// Whether a reply's content is past the tokens it may be in a preface before a call, or in the text before its
// value.
bool preface_over(const Request &request) {
    const size_t content = request.completion - request.reasoning;
    const bool before_value = !request.openers.empty() && awaits_fence(request);
    return (content > dsv41_preface_tokens && prefacing(request)) || (content > dsv41_text_tokens && before_value);
}

// The event of a reply that left its form, or its preface's bound: content_begun where it had not left its preface
// and its front asks it again (X-Dsv41-Again: 0), since a value's bracket and a call's tag are in the form.
Event left_form(const Request &request) {
    return request.again_said && prefacing(request) ? Event::content_begun : Event::form_broken;
}

Event failed_by(const Request &request, Dsv41Finish finish) {
    return finish == Dsv41Finish::form ? left_form(request) : failed_as(finish);
}

} // namespace

// A read's tokens: counted, decoded and split; a stream's text goes out, a chunk a read.
void Dsv41Server::Loop::take_tokens(Request &request, size_t count, Dsv41Finish finish) {
    Connection &connection = connections[size_t(request.connection)];
    if (count == 0 && finish == Dsv41Finish::none) {
        return;
    }
    if (failed_as(finish) != Event::served && count == 0) {
        fail(request, failed_by(request, finish));
        return;
    }
    if (request.fields.stream && !holds_head(request) && !open_stream(request)) {
        return;
    }
    if (count != 0 && !request.token_timed) {
        const uint64_t took = now_ns() - request.head_at;
        request.token_timed = true;
        if (request.trace_dispatch && request.room.named) {
            std::printf("decode_timeline room=%llu ids=%zu head=%llu seated=%llu token=%llu"
                        " dispatch=%llu worker=%llu prepared=%llu admitted=%llu laying=%llu\n",
                        (unsigned long long)request.room.nonce, size_t(request.id_count),
                        (unsigned long long)request.head_at, (unsigned long long)request.trace_seated,
                        (unsigned long long)(request.head_at + took), (unsigned long long)request.trace_dispatch,
                        (unsigned long long)request.trace_worker, (unsigned long long)request.trace_prepared,
                        (unsigned long long)request.trace_admitted, (unsigned long long)request.trace_laying);
        }
        ++counts.first_tokens;
        counts.first_token_ns += took;
        counts.first_token_most_ns = std::max(counts.first_token_most_ns, took);
    }
    for (size_t i = 0; i < count && request.cut == std::string_view::npos && !request.left; ++i) {
        const int32_t token = tokens[i];
        ++request.completion;
        request.reasoning += request.phase == Phase::reasoning;
        if (request.phase == Phase::reasoning && token == think_end) {
            if (request.fields.stream) {
                send_ready(request, true);
            }
            request.think_bytes = request.reply_size;
            request.phase = Phase::content;
            continue;
        }
        // The end token ends the reply and is none of its text (unless ignore_eos is set, in which case EOS and
        // other special turn-ending tokens do not stop generation and their special text is skipped).
        if (request.fields.sampling.ignore_eos && token == shape.end_token) {
            continue;
        }
        if (i + 1 == count && finish == Dsv41Finish::stop && token == shape.end_token) {
            continue;
        }
        if (token >= 0 && size_t(token) < ends_reply.size() && ends_reply[size_t(token)]) {
            if (request.fields.sampling.ignore_eos) {
                continue;
            }
            note(Event::ended_by_token, &connection);
            request.left = true;
            continue;
        }
        if (!add_text(request, token)) {
            return;
        }
        if (preface_over(request)) {
            fail(request, left_form(request));
            return;
        }
    }
    if (request.cancelled) {
        return;
    }
    // A head that waited on a preface goes with the read that ends it.
    if (request.fields.stream && !holds_head(request) && !open_stream(request)) {
        return;
    }
    if (request.fields.stream) {
        send_ready(request, false);
    }
    if (request.cancelled || request.state != Request::State::placed) {
        return;
    }
    // What the read says of the reply's end is about tokens past the one the reply ended at.
    finish = request.left ? Dsv41Finish::none : finish;
    if (failed_as(finish) != Event::served) {
        fail(request, failed_by(request, finish));
        return;
    }
    request.finish = finish;
    if (finish != Dsv41Finish::none || request.cut != std::string_view::npos || request.left) {
        end_reply(request);
        return;
    }
    flush(connection, now_ns());
}

// A token's text onto the reply. False when the request failed on it.
bool Dsv41Server::Loop::add_text(Request &request, int32_t token) {
    const size_t before = request.reply_size;
    const Dsv41Decoded decoded =
        rules.tokenizer->decode_to(token, request.reply.data() + before, limits.reply_bytes - before);
    if (decoded.error != Dsv41DecodeError::none) {
        fail(request, decoded.error == Dsv41DecodeError::output_full ? Event::reply_too_long : Event::device_refused);
        return false;
    }
    // An excluded reasoning's tokens are counted and none of its text is kept: no chunk and no message holds it.
    if (text_excluded(request)) {
        return true;
    }
    request.reply_size += decoded.size;
    if (request.phase != Phase::content) {
        return true;
    }
    const size_t from = awaits_fence(request) ? take_fence(request) : before;
    if (from != std::string_view::npos) {
        scan(request, from);
    }
    return true;
}

// A JSON reply's content, once its first bytes tell whether a code fence's opening line begins it: the line, which
// the reply's form takes of a model that writes one, is taken out of `reply`, so that the content is the value the
// format promises, a stream's too. Returns where the content is to be scanned from, all of it; npos while its bytes
// do not tell.
size_t Dsv41Server::Loop::take_fence(Request &request) {
    const size_t begin = request.think_bytes;
    const std::string_view content(request.reply.data() + begin, request.reply_size - begin);
    const size_t lead = dsv41_json_fence(content, request.openers);
    if (lead == std::string_view::npos) {
        return lead;
    }
    const char first = content[content.find_first_not_of(" \t\r\n")];
    request.value_begun = lead != 0 || first == '{' || first == '[';
    std::copy(request.reply.begin() + ptrdiff_t(begin + lead), request.reply.begin() + ptrdiff_t(request.reply_size),
              request.reply.begin() + ptrdiff_t(begin));
    request.reply_size -= lead;
    request.fence_told = true;
    return begin;
}

// In the content: looks through the bytes a token added, and those before them that a text could straddle, for the
// call block's marker and for the request's stop strings. The first stop string's place cuts the content. A
// completions reply has no call block, nor has a reply that may call no tool: a marker is its text. A stream's
// `reply` is its text not yet sent, the
// content's from its first byte, and what a marker or a stop string could straddle is held back in it.
void Dsv41Server::Loop::scan(Request &request, size_t before) {
    const std::string_view text(request.reply.data(), request.reply_size);
    const size_t begin = request.think_bytes;
    const auto found = [&](std::string_view wanted, size_t limit) {
        const size_t back = std::min(before - begin, wanted.size() - 1);
        const size_t at = text.substr(0, limit).find(wanted, before - back);
        return at;
    };
    const size_t marker = takes_calls(request) ? found(dsv41_calls_start, text.size()) : std::string_view::npos;
    if (marker != std::string_view::npos) {
        request.phase = Phase::calls;
        request.marker = marker;
    }
    const size_t limit = marker != std::string_view::npos ? marker : text.size();
    for (size_t i = 0; i < request.fields.stop_count; ++i) {
        request.cut = std::min(request.cut, found(request.fields.stops[i], limit));
    }
    if (request.cut != std::string_view::npos) {
        request.phase = Phase::content;
    }
}

// Stream true: writes the text that may go as one chunk and keeps the rest: what stream_held holds back and, from
// the call block's marker on, everything. Nothing from a stop string's cut on is written or kept. With `all`
// nothing is kept. The content of an unordered request stays behind what is written, for members_held, until a
// call block's marker ends it.
void Dsv41Server::Loop::send_ready(Request &request, bool all) {
    request.reply_size = std::min(request.reply_size, request.cut);
    const std::string_view pending(request.reply.data() + request.sent, request.reply_size - request.sent);
    const size_t ready = request.phase == Phase::calls ? request.marker - request.sent
                         : all                         ? pending.size()
                                                       : pending.size() - stream_held(request, pending);
    const bool stays = request.unordered && request.phase == Phase::content;
    const size_t gone = stays ? 0 : request.sent + ready;
    if (ready == 0 && gone == 0) {
        return;
    }
    Dsv41HttpWriter out = appending(request);
    if (ready != 0) {
        put_chunk(out, request, request.phase == Phase::reasoning ? "reasoning_content" : "content",
                  pending.substr(0, ready));
    }
    if (!commit(request, out)) {
        fail(request, Event::reply_too_long);
        return;
    }
    std::copy(request.reply.begin() + ptrdiff_t(gone), request.reply.begin() + ptrdiff_t(request.reply_size),
              request.reply.begin());
    request.reply_size -= gone;
    request.sent = stays ? request.sent + ready : 0;
    request.marker = 0;
}

// The reply is whole: its last bytes are written. A call block that parses goes as tool calls; one that does not,
// or that the limit cut, is the model's text and goes as content. A stream's last chunks wait for room in the
// response buffer. Between steps the bytes go out at the edge, behind the slot's free; inside a step, where no slot
// is freed, at once.
void Dsv41Server::Loop::end_reply(Request &request) {
    Connection &connection = connections[size_t(request.connection)];
    const bool stream = request.fields.stream;
    if (stream && !open_stream(request)) {
        return;
    }
    Dsv41Reply reply{};
    bool has_calls = false;
    if (request.phase == Phase::calls) {
        const size_t begin = stream ? 0 : request.marker;
        has_calls = dsv41_finish_stopped(request.finish) &&
                    parse_calls(request, {request.reply.data() + begin, request.reply_size - begin}, reply);
        if (!has_calls && !request.parse_counted) {
            note(Event::calls_not_parsed, &connection, dsv41_finish_stopped(request.finish) ? "whole" : "cut");
        }
        request.parse_counted = true;
    }
    if (!members_held(request)) {
        fail(request, Event::form_broken);
        return;
    }
    Dsv41HttpWriter out = appending(request);
    if (stream) {
        const std::string_view pending(request.reply.data() + request.sent, request.reply_size - request.sent);
        if (has_calls) {
            const size_t chunk = dsv41_sse_begin(out);
            put_chunk_head(out, request);
            out.put("\"delta\":{");
            put_calls(out, request, reply, true);
            out.put("},\"finish_reason\":null}]}");
            dsv41_sse_end(out, chunk);
        } else if (!pending.empty()) {
            put_chunk(out, request, request.phase == Phase::reasoning ? "reasoning_content" : "content", pending);
        }
        const size_t chunk = dsv41_sse_begin(out);
        put_chunk_head(out, request);
        out.put(request.route == Dsv41Route::chat ? "\"delta\":{}," : "\"text\":\"\",\"logprobs\":null,");
        put_end(out, request, has_calls);
        dsv41_sse_end(out, chunk);
        dsv41_sse_done(out);
    } else {
        Dsv41HttpWriter body = Dsv41HttpWriter::counting();
        put_completion(body, request, reply, has_calls);
        Dsv41HttpResponse response{};
        response.status = 200;
        response.content_type = "application/json";
        response.content_length = body.size();
        response.close = connection.close_after;
        (void)dsv41_http_response(out, response);
        put_completion(out, request, reply, has_calls);
    }
    if (!commit(request, out)) {
        // A stream's bytes not yet sent may be all that is in the way: the end waits for them.
        request.ending = stream && request.out_size != 0;
        if (!request.ending) {
            fail(request, Event::reply_too_long);
        }
        return;
    }
    request.ending = false;
    request.state = Request::State::done;
    record_reuse(request);
    lay_reply(request);
    note(Event::served, &connection);
    if (in_step) {
        flush(connection, now_ns());
        return;
    }
    dirty = true;
}

void Dsv41Server::Loop::turn(int wait_ms) {
    uint64_t now = now_ns();
    if (reuse.on() && now >= reuse_due) {
        if (reuse_due != 0) {
            char line[1024];
            const size_t size = reuse.minute(double(now - reuse_due + 60000 * ms_ns) / 1e9, line, sizeof(line));
            std::fwrite(line, 1, size, stdout);
        }
        reuse_due = now + 60000 * ms_ns;
    }
    uint64_t wake = now + uint64_t(std::max(wait_ms, 0)) * ms_ns;
    size_t count = 0;
    polled[count] = {wake_read, POLLIN, 0};
    polled_connection[count++] = -1;
    if (listener >= 0 && now >= accept_due) {
        polled[count] = {listener, POLLIN, 0};
        polled_connection[count++] = -1;
    }
    wake = listener >= 0 && now < accept_due ? std::min(wake, accept_due) : wake;
    for (size_t i = 0; i < connections.size(); ++i) {
        const Connection &connection = connections[i];
        if (connection.state == Connection::State::free) {
            continue;
        }
        const bool waits = connection.state == Connection::State::wait;
        const bool unsent =
            connection.unsent > connection.sent ||
            (waits && requests[size_t(connection.request)].out_size > requests[size_t(connection.request)].out_sent);
        const short events =
            short((connection.state == Connection::State::reply ? 0 : POLLIN) | (unsent ? POLLOUT : 0));
        polled[count] = {connection.fd, events, 0};
        polled_connection[count++] = int32_t(i);
        wake = std::min(wake, connection.deadline ? connection.deadline : wake);
        wake = std::min(wake, connection.write_deadline ? connection.write_deadline : wake);
    }
    wake = !serving ? std::min(wake, ready_due) : in_step ? std::min(wake, std::min(step_due, step_deadline)) : wake;
    const bool at_once = stop_asked || (serving && !in_step && dirty);
    const int timeout =
        at_once || wake <= now ? 0 : int(std::min<uint64_t>((wake - now + ms_ns - 1) / ms_ns, INT32_MAX));
    const int ready = poll(polled.data(), nfds_t(count), timeout);
    now = now_ns();
    // A device that says it is ready no more failed with no call of the loop's to tell it: no request is served by
    // it, and the health says so from this turn on.
    if (serving && !rules.device->ready()) {
        wedge();
    }

    if (ready > 0 && polled[0].revents != 0) {
        char bytes[64];
        while (read(wake_read, bytes, sizeof(bytes)) > 0) {
        }
    }
    // The requests the workers are done with: the line is at most the records long.
    for (;;) {
        int32_t job = -1;
        {
            const std::lock_guard<std::mutex> lock(jobs_mutex);
            job = done.count != 0 ? done.pop() : -1;
        }
        if (job < 0) {
            break;
        }
        worked(requests[size_t(job)]);
    }
    for (size_t i = 0; ready > 0 && i < count; ++i) {
        const short events = polled[i].revents;
        if (events == 0 || polled_connection[i] < 0) {
            if (events != 0 && polled[i].fd == listener) {
                accept_all(now);
            }
            continue;
        }
        Connection &connection = connections[size_t(polled_connection[i])];
        const auto same = [&] { return connection.state != Connection::State::free && connection.fd == polled[i].fd; };
        if (same() && (events & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0) {
            readable(connection, now);
        }
        if (same() && (events & (POLLOUT | POLLHUP | POLLERR | POLLNVAL)) != 0) {
            flush(connection, now);
        }
    }

    if (!serving && now >= ready_due) {
        serving = rules.device->ready();
        ready_due = now + limits.ready_ms * ms_ns;
        if (serving) {
            note(Event::device_ready);
        }
    } else if (serving && in_step) {
        uint64_t due_ns = 0;
        const Dsv41Stepped stepped = rules.device->stepped(due_ns);
        step_due = now + due_ns;
        // A device that takes users into the step in flight is offered the requests that wait. One admitted inside
        // a step that takes none is offered once: a seat that answers not now asks its launch for an edge then, a
        // step's end sooner.
        const bool once = stepped == Dsv41Stepped::running && unoffered;
        if ((stepped == Dsv41Stepped::taking || once) && admitted.count != 0) {
            (void)place_admitted();
        }
        if (stepped != Dsv41Stepped::running && stepped != Dsv41Stepped::taking) {
            in_step = false;
            edge(now);
        } else if (now >= step_deadline) {
            wedge();
        }
    }
    if (serving && !in_step && dirty) {
        edge(now);
    }
    for (Connection &connection : connections) {
        if (connection.state == Connection::State::free) {
            continue;
        }
        if (connection.deadline != 0 && now >= connection.deadline) {
            timed_out(connection, now);
        } else if (connection.write_deadline != 0 && now >= connection.write_deadline) {
            drop(connection, Event::write_deadline);
        }
    }
}

// The server stops: every request in flight gets the error its client may retry on, and every connection is closed
// without a wait.
void Dsv41Server::Loop::shut() {
    fail_all(Event::stopping);
    for (Connection &connection : connections) {
        if (connection.state != Connection::State::free) {
            close_connection(connection);
        }
    }
}

const char *dsv41_serve_event_name(Dsv41ServeEvent event) {
    return telling(event).name;
}

Dsv41Server::Dsv41Server(const Dsv41ServeRules &rules) : loop_(std::make_unique<Loop>(rules)) {}

Dsv41Server::~Dsv41Server() = default;

void Dsv41Server::adopt(int fd) {
    loop_->adopt(fd);
}

void Dsv41Server::listen_on(int fd) {
    const size_t needed = loop_->limits.connections + own_descriptors;
    rlimit files{};
    if (getrlimit(RLIMIT_NOFILE, &files) != 0 || files.rlim_cur < needed) {
        refuse_start("the process may open " + std::to_string(files.rlim_cur) +
                     " files, under the limit connections and the " + std::to_string(own_descriptors) +
                     " descriptors the server holds beside them, " + std::to_string(needed) +
                     ": raise the open-file limit or lower connections");
    }
    if (!no_wait(fd)) {
        refuse_start("the listening socket cannot be set not to wait");
    }
    loop_->listener = fd;
}

void Dsv41Server::turn(int wait_ms) {
    loop_->turn(wait_ms);
}

void Dsv41Server::run() {
    while (!loop_->stop_asked) {
        loop_->turn(1000);
    }
    loop_->shut();
}

void Dsv41Server::stop() {
    loop_->stop_asked = true;
    const char byte = 0;
    (void)!write(loop_->wake_write, &byte, 1);
}

Dsv41ServeCounts Dsv41Server::counts() const {
    Dsv41ServeCounts counts = loop_->counts;
    counts.placed = loop_->placed();
    counts.forms_held = loop_->grammars.held() - loop_->kept_forms;
    const std::lock_guard<std::mutex> lock(loop_->index_mutex);
    counts.holds = loop_->index.counts().holds;
    return counts;
}

size_t Dsv41Server::request_bytes() const {
    return request_buffer_bytes(loop_->limits);
}

size_t Dsv41Server::connection_bytes() const {
    return loop_->limits.http.head_bytes;
}

// tt-lab dsv41-serve.

namespace {

struct LimitFlag {
    const char *name;
    const char *example;
    uint64_t most; // What the limit's field holds.
    void (*set)(Dsv41ServeLimits &limits, uint64_t value);
    const char *meaning;
};

constexpr uint64_t size_most = SIZE_MAX, u32_most = UINT32_MAX, int_most = INT32_MAX;

// Every limit by its name on the command line, with the value the usage text shows: an example, not a default.
constexpr LimitFlag limit_flags[] = {
    {"connections", "512", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.connections = size_t(v); },
     "sockets at once; one more is closed as it is taken"},
    {"queue", "128", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.queue = size_t(v); },
     "requests in flight beyond the device's slots; one more is told 429"},
    {"workers", "8", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.workers = size_t(v); },
     "threads that read, render and encode requests"},
    {"accepted_tokens", "64", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.accepted_tokens = size_t(v); },
     "the lines of --tokens FILE at most"},
    {"head_bytes", "16384", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.http.head_bytes = size_t(v); },
     "a request's line and headers"},
    {"body_bytes", "8388608", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.http.body_bytes = size_t(v); },
     "a request's body"},
    {"arena_bytes", "9437184", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.chat.arena_bytes = size_t(v); },
     "a request's working memory: its body's bytes and 1 MB hold any"},
    {"messages", "4096", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.chat.messages = size_t(v); },
     "a request's messages"},
    {"tools", "256", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.chat.tools = size_t(v); },
     "a request's tool declarations"},
    {"calls", "4096", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.chat.calls = size_t(v); },
     "tool calls, in a request's messages and in a reply"},
    {"json_depth", "64", int_most, [](Dsv41ServeLimits &l, uint64_t v) { l.chat.json_depth = int(v); },
     "arrays and objects nested in a request's messages"},
    {"prompt_bytes", "8388608", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.prompt_bytes = size_t(v); },
     "a rendered prompt"},
    {"prompt_tokens", "1048576", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.prompt_tokens = size_t(v); },
     "a prompt's tokens"},
    {"piece_bytes", "1048576", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.piece_bytes = size_t(v); },
     "the longest unbroken run of a prompt; a worker holds 48 bytes a byte of it"},
    {"stop_bytes", "64", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.stop_bytes = size_t(v); }, "a stop string"},
    {"reply_bytes", "4194304", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.reply_bytes = size_t(v); },
     "a reply's text with stream false, and a stream's call block"},
    {"out_bytes", "8388608", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.out_bytes = size_t(v); },
     "a response's bytes the socket has not taken; with stream false the whole response"},
    {"prefix_blocks", "4194304", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.prefix_blocks = size_t(v); },
     "the prefix index's pool: 312 bytes a 64 tokens kept"},
    {"schema_bytes", "65536", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.schema_bytes = size_t(v); },
     "a response schema, a tool's parameters, a name"},
    {"schema_depth", "16", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.schema_depth = size_t(v); },
     "schemas nested in a schema"},
    {"schema_properties", "1024", size_most,
     [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.schema_properties = size_t(v); },
     "properties declared, over a request's schema and tools"},
    {"enum_values", "256", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.enum_values = size_t(v); },
     "the values of an enum, an anyOf or a list of types"},
    {"any_depth", "6", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.any_depth = size_t(v); },
     "arrays and objects nested in a value no schema shapes, in a schema or a strict tool: states for each"},
    {"json_object_depth", "2", size_most,
     [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.json_object_depth = size_t(v); },
     "a json_object reply's nesting held as JSON, its states doubled a level; 16 levels more by count"},
    {"grammar_states", "12288", size_most,
     [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.grammar_states = size_t(v); },
     "a compiled form's states; strict tools past it are held to no form under tool_choice auto, refused otherwise"},
    {"grammar_masks", "1024", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.grammar_masks = size_t(v); },
     "a compiled form's distinct token masks"},
    {"grammar_bytes", "25165824", size_most,
     [](Dsv41ServeLimits &l, uint64_t v) { l.grammar.grammar_bytes = size_t(v); },
     "a compiled form's tables; a worker holds as many"},
    {"grammars", "256", size_most, [](Dsv41ServeLimits &l, uint64_t v) { l.grammars = size_t(v); },
     "the compiled forms kept, a tenant's each and a JSON object's two, which are the server's; with the slots and "
     "the queue's count beside those no request waits for one"},
    {"grammar_pool_bytes", "1073741824", size_most,
     [](Dsv41ServeLimits &l, uint64_t v) { l.grammar_pool_bytes = size_t(v); },
     "their tables' bytes in all; with grammar_bytes for each slot and queue place none is told 429 for room"},
    {"idle_ms", "60000", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.idle_ms = uint32_t(v); },
     "a connection without a byte of a request"},
    {"head_ms", "10000", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.head_ms = uint32_t(v); },
     "from a head's first byte to its blank line"},
    {"body_ms", "30000", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.body_ms = uint32_t(v); },
     "from the head to the body's last byte"},
    {"queue_ms", "600000", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.queue_ms = uint32_t(v); },
     "from the body to a slot of the device"},
    {"write_ms", "30000", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.write_ms = uint32_t(v); },
     "a response's bytes waiting on a socket that takes none"},
    {"linger_ms", "1000", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.linger_ms = uint32_t(v); },
     "after a response that closes: the client's bytes are discarded this long"},
    {"step_ms", "2000", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.step_ms = uint32_t(v); },
     "a step of the device; one that outlasts it is a wedge, and the device is reset"},
    {"ready_ms", "100", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.ready_ms = uint32_t(v); },
     "how often a device that is not ready is asked"},
    {"accept_ms", "100", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.accept_ms = uint32_t(v); },
     "no connection is taken this long after the system refused one a descriptor or memory"},
    {"retry_after_s", "1", u32_most, [](Dsv41ServeLimits &l, uint64_t v) { l.retry_after_s = uint32_t(v); },
     "what a 429 and a 503 tell the client to wait"},
};
static_assert(std::size(limit_flags) <= 64, "the limits given are a bit each of 64");

// What the command line says, as written.
struct ServeArgs {
    const char *listen, *tokenizer, *model, *tokens;
    const char *slots, *context, *ring, *step_tokens, *step_us, *reset_ms, *reasoning, *content, *wedge_at;
    const char *echo, *tail, *user_fault, *fault, *form;
    const char *launch_ms, *stop_ms, *gather_ms, *reply_most, *tail_most, *cut_least, *cut_for, *near_gap,
        *accept_length;
    const char *images, *turn_most;
    bool fake, device, any_token, lay_parts;
    Dsv41ServeLimits limits;
};

// Which device a flag stands with.
enum class With : uint8_t {
    any,
    fake,
    device,
};

struct ValueFlag {
    const char *name;
    const char *ServeArgs::*value;
    bool needed;
    With with;
};

constexpr ValueFlag value_flags[] = {
    {"--listen", &ServeArgs::listen, true, With::any},
    {"--tokenizer", &ServeArgs::tokenizer, true, With::any},
    {"--model", &ServeArgs::model, true, With::any},
    {"--tokens", &ServeArgs::tokens, false, With::any},
    {"--images", &ServeArgs::images, false, With::any},
    {"--fake-slots", &ServeArgs::slots, true, With::fake},
    {"--fake-context", &ServeArgs::context, true, With::fake},
    {"--fake-ring", &ServeArgs::ring, true, With::fake},
    {"--fake-step-tokens", &ServeArgs::step_tokens, true, With::fake},
    {"--fake-step-us", &ServeArgs::step_us, true, With::fake},
    {"--fake-reset-ms", &ServeArgs::reset_ms, true, With::fake},
    {"--fake-reasoning", &ServeArgs::reasoning, true, With::fake},
    {"--fake-content", &ServeArgs::content, true, With::fake},
    {"--fake-wedge-at", &ServeArgs::wedge_at, false, With::fake},
    {"--fake-echo", &ServeArgs::echo, false, With::fake},
    {"--fake-tail", &ServeArgs::tail, false, With::fake},
    {"--fake-user-fault", &ServeArgs::user_fault, false, With::fake},
    {"--fake-fault", &ServeArgs::fault, false, With::fake},
    {"--fake-form", &ServeArgs::form, false, With::fake},
    {"--launch-ms", &ServeArgs::launch_ms, true, With::device},
    {"--stop-ms", &ServeArgs::stop_ms, true, With::device},
    {"--gather-ms", &ServeArgs::gather_ms, true, With::device},
    {"--reply-most", &ServeArgs::reply_most, true, With::device},
    {"--tail-most", &ServeArgs::tail_most, false, With::device},
    {"--cut-least", &ServeArgs::cut_least, false, With::device},
    {"--cut-for", &ServeArgs::cut_for, false, With::device},
    {"--near-gap", &ServeArgs::near_gap, false, With::device},
    {"--accept-length", &ServeArgs::accept_length, false, With::device},
    {"--turn-most", &ServeArgs::turn_most, false, With::any},
};

void serve_usage(const char *program) {
    std::fprintf(
        stderr,
        "usage: %s dsv41-serve --fake --listen ADDR:PORT --tokenizer TOKENIZER_JSON --model NAME\n"
        "           (--tokens FILE | --any-token) --fake-slots N --fake-context TOKENS --fake-ring TOKENS\n"
        "           --fake-step-tokens N --fake-step-us US --fake-reset-ms MS --fake-reasoning TOKENS\n"
        "           --fake-content LOW:HIGH [--fake-wedge-at STEP] [--fake-echo OFFSET:COUNT]\n"
        "           [--fake-tail EVERY:TEXT] [--fake-user-fault EVERY:INDEX] [--fake-fault leak|drift|form]\n"
        "           [--images N] [--turn-most N] --limit NAME=VALUE ...\n"
        "       %s dsv41-serve --device --listen ADDR:PORT --tokenizer TOKENIZER_JSON --model NAME --tokens FILE\n"
        "           --launch-ms MS --stop-ms MS --gather-ms MS --reply-most N [--tail-most N]\n"
        "           [--cut-least N [--cut-for prompt|arrival|stop]] [--near-gap G] [--accept-length L] [--lay-parts]\n"
        "           [--images N] [--turn-most N] --limit NAME=VALUE ... -- STEP_BENCH_FLAGS\n"
        "       %s dsv41-serve --device --once --tokenizer TOKENIZER_JSON --launch-ms MS --stop-ms MS --reply-most N\n"
        "           --once-seed N --once-temperature T --once-max-tokens N --once-replies N --once-ids FILE\n"
        "           [--once-then-seed N --once-then-temperature T --once-then-max-tokens N] [--once-stream]\n"
        "           -- STEP_BENCH_FLAGS\n"
        "An OpenAI-style chat completions server for DeepSeek V4.1 Flash on a fake device: no model, no chip.\n"
        "It speaks plain HTTP/1.1 and has no TLS: a terminator stands in front of it for anything but loopback.\n"
        "Nothing has a default: no address, no limit, no rule of the fake; each flag is given once. ADDR is an\n"
        "IPv4 address; a port of 0 lets the system pick one. Standard output gets two lines at the start, the\n"
        "second `dsv41-serve: listening on ADDR:PORT`, and the counts at the stop; the log goes to standard\n"
        "error, a line an event, and holds no byte a client sent.\n"
        "FILE holds the SHA-256 of each accepted bearer token, a line each of 64 hex digits in lower case and\n"
        "nothing else. --any-token takes every bearer, each a tenant of its own, and stands only with --fake.\n"
        "The fake holds --fake-slots users of --fake-context tokens, each with a ring of --fake-ring tokens,\n"
        "and commits --fake-step-tokens a user in a step of --fake-step-us; a reply is --fake-reasoning words\n"
        "and the reasoning's end in thinking mode, then LOW to HIGH words, cut by a request's max_tokens.\n"
        "--fake-wedge-at STEP: the step begun as number STEP, 0 the first, never ends; the server resets the\n"
        "fake, which is ready again after --fake-reset-ms.\n"
        "--fake-echo OFFSET:COUNT: a reply's content opens with its prompt's tokens from OFFSET, COUNT of them.\n"
        "--fake-tail EVERY:TEXT: one reply in EVERY, by its prompt and seed, ends its content with TEXT's tokens.\n"
        "--fake-user-fault EVERY:INDEX: every EVERYth user placed fails where it would commit token INDEX.\n"
        "--fake-fault leak (the echo is of the prompt placed before; with --fake-echo), drift (a reply\n"
        "depends on the users placed before it) or form (a reply's form is not honoured): the faults a replay\n"
        "harness's control must see fail.\n"
        "--fake-form validates: a reply's form masks nothing, as on a device that validates: the made reply\n"
        "ends at its first token out of the form.\n"
        "The fake's word covers a reply's form: response_format, tool_choice, parallel_tool_calls false, and\n"
        "the call block a reply opens under tool_choice auto where a declared tool's function is strict, each\n"
        "compiled a request and kept a tenant. Under tool_choice auto with no strict tool no form is compiled\n"
        "and none ends a reply: its call block is parsed at its end, one that does not parse is content, and\n"
        "with parallel_tool_calls false the block's first call alone is passed, under a form too, which takes\n"
        "the further calls.\n"
        "It covers presence_penalty, frequency_penalty, top_k and top_p too. top_k and top_p are two tests of\n"
        "a token against the whole distribution and intersect: a token is kept when fewer than top_k tokens\n"
        "are more likely and those hold under top_p of the mass; top_p is not taken within the top_k. A top_k\n"
        "of 1 and a top_p of 0 are served as temperature 0. A filtered reply on the fake is not the unfiltered\n"
        "reply filtered: unfiltered the fake commits its made word, filtered it draws among its words.\n"
        "Slots and queue together are at least the clients' concurrency, or a client is told 429, and a full\n"
        "server may tell it so at every retry: a place that frees goes to the next request to arrive, and a\n"
        "session's next turn arrives first. A place of the queue costs a request's record in host memory (the\n"
        "first line at the start says its bytes), and queue_ms covers the wait for a slot from its last place.\n"
        "SIGINT or SIGTERM: every request in flight is told 503 with Retry-After (a stream, an error chunk)\n"
        "in one write and every connection is closed without a wait. A second signal ends the process at once.\n"
        "--device: a Galaxy that holds the placed load, served by launch. STEP_BENCH_FLAGS are the line of its\n"
        "launch, dsv41-step-bench --device's own flags: a free looped launch on a load's slots (--loaded-slots,\n"
        "--state, --start, --end, --head, --steps S, --steps-draft, --rings, --steps-end FILE, --steps-free).\n"
        "The device's slots are the launch's users laid from a premade state: the one --state lays. A prompt\n"
        "is served in the slot whose state's ids are its own and waits while that slot holds a user; one that\n"
        "is no state's ids is refused by the device. The requests placed before a launch share it.\n"
        "A launch takes the requests that wait when its lay begins and those that arrive while it lays, until\n"
        "its asks are taken behind the lay; one that arrives behind them, or whose state arrived behind the\n"
        "lay's read, waits for the next lay. --reply-most N: the most tokens a reply holds, with no default;\n"
        "a request whose max_tokens is over it, or that gives none, is served N tokens at most (what the\n"
        "context leaves, if less) and ends there with finish_reason length; a prompt that fills the\n"
        "context is refused 400 context_length. A request that gives none is served what its seat\n"
        "has room for where that is less, and one whose own max_tokens is over that room is served that\n"
        "room (a line says so); where the device tells no room it is refused 429 reply_bound. The limits\n"
        "reply_bytes and out_bytes hold a reply of N tokens\n"
        "whole, each of a token's most bytes and 7 bytes a byte in the response, or the start is refused\n"
        "with the bytes the limit needs. Over a launch's verifies (half its --steps) a reply's\n"
        "turn is carried across launches on the Galaxy's own caches, and the launch's line after `--` must\n"
        "give --carry-reach N, the same number: the positions its lay allots every user's pages for. While a\n"
        "turn is carried a state that arrives is laid, and its request asked, at the next lay, beside it.\n"
        "--tail-most N: the most tokens of a prompt its launches force, its tail: a prompt that is\n"
        "a slot's user's ids so far (its state's, and under a reach those committed since) and N more at most\n"
        "is served in that slot, the tail's tokens committed as given, a user's rows of them a verify, before\n"
        "the reply's first; they are no reply's and max_tokens does not count them. Left out, no tail is\n"
        "served and such a prompt is no state's; 0 is refused. Where a tail of N and a reply of --reply-most\n"
        "may pass one launch (N over its rows in verifies, rounded up, and --reply-most more are over the\n"
        "launch's verifies, or N is at what a launch forces: its verifies of its rows, 249 at most at 4 rows)\n"
        "the turn is carried: --carry-reach is then --reply-most plus --tail-most, and any other is refused\n"
        "at the start with the numbers. With no --carry-reach a prompt's tail and its max_tokens together are\n"
        "held to its state's room, a launch's verifies at most.\n"
        "--turn-most N: the most ids of a prompt the device makes a turn of. A front's request that says\n"
        "X-Dsv41-Turn: 1 beside its room has no state arrive: the device makes the room's state from the\n"
        "prompt alone, its ids a launch's forced rows from position 0, and serves the reply behind them.\n"
        "Where it seats no such turn (a prompt over N ids or over what its launch runs as a turn, a room\n"
        "that holds a state, a block that is not idle) the request is 503 turn_unseated with nothing made,\n"
        "and its front passes it on to a maker. Left out, no turn is served and every such request is\n"
        "turn_unseated; 0 is refused.\n"
        "--cut-least N: a lay is cut short for a prompt that waits on the next begin while it runs: one whose\n"
        "state arrived behind the lay, once the launch has staged it, and one the launch does not arm on a\n"
        "user at rest, a prompt with a tail. The lay ends at the verify's edge a whole verify ahead, two or\n"
        "three steps on, never before its step N nor with less than a verify of it left, once a lay; the\n"
        "turns that run are carried, and the next begin serves the prompt. N is even, 2 to the launch's\n"
        "--steps less 2, and the launch's line gives --carry-reach and --launch-lays 2 or more: any other is\n"
        "refused at the start by name. Left out, no lay is cut and such a prompt waits for its lay's end; 0\n"
        "is refused.\n"
        "--cut-for arrival: with --cut-least, a lay is cut too for a state that arrived behind it, once the\n"
        "launch has staged it and ahead of its prompt, so the next begin lays the state and its prompt is\n"
        "seated in the lay behind; a state no prompt follows costs the streams a relay all the same. stop:\n"
        "as arrival, and a lay is cut too for a turn its launch has stopped short of its request's limit (a\n"
        "user laid under a source's first group of entries, at that group's edge, and one that has committed\n"
        "the tokens a launch forces), which commits nothing more in the lay: the next begin carries it on.\n"
        "prompt, or left out: a lay is cut for a prompt alone. Any other word, and the flag with no\n"
        "--cut-least, are refused at the start.\n"
        "--near-gap G: an option to evaluate, off unless given; no example of the kit sets it. G is a gap in\n"
        "the model's logits, over 0 to 8. At temperature 0 a reply's row takes the token its stream drafted\n"
        "for it where that token's logit is within G of the row's best, so a verify commits more of its\n"
        "drafts and a reply is no longer the model's best token at every position. Above temperature 0 it is\n"
        "not near ties alone: the row samples with the drafted token's logit raised by G, so the draft's odds\n"
        "are e^(G/T) times the model's at every position and a reply is no sample of the model's\n"
        "distribution. A request takes none where it asks top_k or top_p, where a form or a grammar holds its\n"
        "reply (a response_format, a tool_choice required or named, a strict tool) or where its line holds\n"
        "two edits already, and no row takes one before 128 positions past the prompt, from where the drafts\n"
        "are of the reply's own text. Left out, every token is its row's own; 0 is refused, and so is the\n"
        "flag with --fake, which has no logits.\n"
        "--accept-length L: benchmark option (off or 0 unless given) that forces speculative decoding to a fixed mean\n"
        "acceptance length L (committed tokens per verify cycle: 1 + accepted drafts), in [1, accept_rows] (1 to 4,\n"
        "or 1 to 8 under --pairs). A forced accept commits the real\n"
        "draft token; each verify commits floor(L) or ceil(L) tokens. Cannot be combined with --near-gap.\n"
        "--lay-parts: each lay's line is followed by its time by part on the host's clock: the wait for its\n"
        "begun step, its relay, asks and begin, its verifies and draft steps as the launch thread's polls first\n"
        "showed them, its reads beside the launch and the server's turns. A diagnostic: a line a lay.\n"
        "--gather-ms MS: a lay is held MS past the first request that\n"
        "waits on it, for more to arrive, and no longer once every slot holds a user; 0: no hold. step_ms\n"
        "covers the hold too: MS at or over it is refused at the start.\n"
        "While a launch runs, a prompt that is a slot's state's ids and the ids its user has committed since\n"
        "the lay is that user's continuation: once the user's turn has ended it is served in the running\n"
        "launch with no lay, for as many tokens as the launch's steps left hold, and refused over them; a\n"
        "state's own prompt over them waits for the next lay. After its launch's end a continuation's prompt\n"
        "is no state's.\n"
        "A chat request that may call no tool (it declares none, or its tool_choice is none) has the call\n"
        "block's opening token barred from its reply by an edit of its user's rows, so the reply goes on as\n"
        "content; on any device a call block of such a reply is content and never tool_calls.\n"
        "Its word covers temperature, seed, max_tokens, stop tokens and a reply's form, the form held by\n"
        "validation: the launch samples free, the host walks each take's ids through the compiled form and\n"
        "tells a token only once it is in it. The first token out of it ends that reply alone: 429\n"
        "form_broken with Retry-After, and behind a stream's first byte the error chunk; nothing of such a\n"
        "reply is passed as if it held, and the retry is the client's. At temperature 0 nothing of the reply\n"
        "is sampled and it leaves its form on every server and at every retry: 422 form_broken with no\n"
        "Retry-After and with X-Dsv41-Same-Elsewhere: 1, and its message says so.\n"
        "Where the form holds no more than the\n"
        "reply's end there (text behind a JSON value or a call block, a code fence's closing) the reply is\n"
        "whole and is served as one that stopped. A JSON reply's form takes a code fence's opening line before\n"
        "its value, and the line is no part of the content. A user under a form is taken once a\n"
        "verify, stream or not. A response_format, or a tool_choice that requires or names a tool, is\n"
        "refused 400 form_on_open_reply on a last message with wo_eos, on the fake too; tool_choice none\n"
        "and the call block under auto are served there, and a block whose opening lies across that cut is\n"
        "not validated: it is parsed at the reply's end. A tool_choice that requires or names a tool is\n"
        "forced, on the fake too: the prompt ends with the call block's opening, to the call's name or past\n"
        "a named function's name line, the reply goes on inside the block, and its form is held from there.\n"
        "Such a request is rendered with thinking off whatever it asks, its reasoning effort unread, so in a\n"
        "conversation that otherwise thinks that turn finds no prefix cached; its stream's head waits for\n"
        "the block's end, and a block that leaves its form is that 429 or 422 there too. A response_format of\n"
        "json_object, or of a schema whose type is \"object\" alone, with thinking off and no tool the reply\n"
        "may call, has its prompt end with the object's opening brace and a line end, which is the first of\n"
        "the reply's content; with reasoning its form is checked from the first token. A request waits for its\n"
        "state's lay, the bench's line whole, and its launch: step_ms covers both, --launch-ms the launch\n"
        "from its begin to its end. A launch past --launch-ms, a tile's error or a step past step_ms fails the\n"
        "device: it reads the failed tiles and the step edges, and the process exits with status 75 --stop-ms\n"
        "after the failure whatever those reads do, for a supervisor to reset the Galaxy and start it again.\n"
        "The bench's own lines on standard output hold no token id unless its line says --served-ids (then\n"
        "the state's last token, each reference set's top token and the check launch's commit, as the step\n"
        "bench alone prints them); its --steps-end file holds the served user's tokens.\n"
        "--device --once: that device with no server and no client. Every slot's state is placed as its own\n"
        "prompt with --once-seed, --once-temperature (0 to 2) and --once-max-tokens as a request's seed,\n"
        "temperature and max_tokens, and one lay and one launch serve them: --once-replies times (1 to 64),\n"
        "one after another on the one device, each the same requests. Time K's reply of slot S, both from 0,\n"
        "goes to --once-ids' FILE.K.S, an id a line; standard output gets a line `dsv41-serve: once:` a\n"
        "reply with its slot and count, the\n"
        "finish, the SHA-256 of the ids as 32-bit little-endian words, the lay's time before, in and after\n"
        "its launch by the host's clock and, from the second reply on, the time from the launch before's end\n"
        "to this one's begin. With --once-then-seed, --once-then-temperature and --once-then-max-tokens, all\n"
        "three or none, each slot's reply is followed in the same launch by its continuation under them, its\n"
        "prompt the state's ids and the reply's: its ids go to FILE.K.S.then and its line says so.\n"
        "With --once-stream every place says its reply streams: the device takes each user once a verify\n"
        "while its turn runs, and the replies are those reads joined. Without it each is read at its end.\n"
        "It takes none of the server's flags or limits, none of its own has a default, and its word covers\n"
        "no form. Every slot is placed before its begin, so no lay of it is held: it takes no --gather-ms.\n"
        "It handles no signal: one that ends it inside its launch leaves the Galaxy mid-launch, for a reset.\n"
        "--images N: a chat request's image blocks, N at most, are taken where its front's ids come with it\n"
        "(X-Dsv41-Ids) and hold the images' spans as image words, on a device that takes such prompts. Not\n"
        "given: image input is refused.\n"
        "Every limit is given once as --limit NAME=VALUE; in parentheses an example:\n",
        program, program, program);
    for (const LimitFlag &flag : limit_flags) {
        std::fprintf(stderr, "  %s (%s): %s\n", flag.name, flag.example, flag.meaning);
    }
}

// A number written in digits alone, `most` at most.
uint64_t number_of(std::string_view text, const std::string &what, uint64_t most) {
    uint64_t value = 0;
    const bool digits = !text.empty() && text.find_first_not_of("0123456789") == npos;
    if (!digits || !parsed(text, value) || value > most) {
        refuse_start(what + " is not a number of 0 to " + std::to_string(most));
    }
    return value;
}

void take_limit(ServeArgs &args, uint64_t &seen, std::string_view given) {
    const size_t equals = given.find('=');
    const LimitFlag *limit = std::find_if(std::begin(limit_flags), std::end(limit_flags),
                                          [&](const LimitFlag &one) { return given.substr(0, equals) == one.name; });
    if (equals == npos || limit == std::end(limit_flags)) {
        refuse_start("--limit names no limit: " + std::string(given));
    }
    const uint64_t bit = uint64_t(1) << (limit - std::begin(limit_flags));
    if ((seen & bit) != 0) {
        refuse_start(std::string("the limit ") + limit->name + " is given twice");
    }
    seen |= bit;
    limit->set(args.limits, number_of(given.substr(equals + 1), std::string("the limit ") + limit->name, limit->most));
}

// --device's gather in ns. A lay is held inside its step, whose deadline runs from the step's begin: a gather at or
// over the limit step_ms would be a wedge by configuration, and is refused by name.
uint64_t gather_ns_of(const ServeArgs &args) {
    const uint64_t ms = number_of(args.gather_ms, "--gather-ms", dsv41_galaxy_gather_most_ns / ms_ns);
    if (ms >= args.limits.step_ms) {
        refuse_start("--gather-ms " + std::to_string(ms) + " is not under the limit step_ms, " +
                     std::to_string(args.limits.step_ms) +
                     ": a lay is held inside its step, and a step that outlasts step_ms is a wedge");
    }
    return ms * ms_ns;
}

// The command line, every flag at most once and every needed one there, or a refusal that names the flag.
ServeArgs serve_args(int argc, char **argv) {
    ServeArgs args{};
    uint64_t limits_seen = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--fake" || flag == "--device" || flag == "--any-token" || flag == "--lay-parts") {
            bool &given = flag == "--fake"        ? args.fake
                          : flag == "--device"    ? args.device
                          : flag == "--any-token" ? args.any_token
                                                  : args.lay_parts;
            if (given) {
                refuse_start(std::string(flag) + " is given twice");
            }
            given = true;
            continue;
        }
        const ValueFlag *valued = std::find_if(std::begin(value_flags), std::end(value_flags),
                                               [&](const ValueFlag &one) { return flag == one.name; });
        if (valued == std::end(value_flags) && flag != "--limit") {
            refuse_start("an argument the server does not know: " + std::string(flag));
        }
        if (++i == argc) {
            refuse_start("no value for " + std::string(flag));
        }
        if (flag == "--limit") {
            take_limit(args, limits_seen, argv[i]);
            continue;
        }
        if (args.*valued->value) {
            refuse_start(std::string(flag) + " is given twice");
        }
        args.*valued->value = argv[i];
    }
    if (args.fake == args.device) {
        refuse_start("one device: --fake or --device, and not both");
    }
    if (args.device && args.any_token) {
        refuse_start("--any-token stands only with --fake");
    }
    if (args.fake && args.lay_parts) {
        refuse_start("--lay-parts stands only with --device");
    }
    const With with = args.fake ? With::fake : With::device;
    for (const ValueFlag &flag : value_flags) {
        const bool stands = flag.with == With::any || flag.with == with;
        if (!stands && args.*flag.value) {
            refuse_start(std::string(flag.name) + " stands with " + (args.fake ? "--device" : "--fake") + " alone");
        }
        if (stands && flag.needed && !(args.*flag.value)) {
            refuse_start(std::string(flag.name) + " is not given: nothing has a default");
        }
    }
    if ((args.tokens != nullptr) == args.any_token) {
        refuse_start("one of --tokens FILE and --any-token, and not both");
    }
    for (size_t i = 0; i < std::size(limit_flags); ++i) {
        if ((limits_seen >> i & 1) == 0) {
            refuse_start(std::string("the limit ") + limit_flags[i].name + " is not given: no limit has a default");
        }
    }
    if (args.device) {
        (void)gather_ns_of(args);
    }
    return args;
}

// The accepted tokens' hashes: every line is 64 hex digits in lower case. A line of another form is refused by its
// number and never shown: it may be a token itself. One line past `most` is the last read: the server refuses the
// count by the limit's name.
std::vector<Dsv41TokenHash> read_token_hashes(const char *path, size_t most) {
    std::FILE *file = std::fopen(path, "r");
    if (!file) {
        refuse_start(std::string("cannot read the accepted tokens' file ") + path);
    }
    std::vector<Dsv41TokenHash> hashes;
    char line[128];
    constexpr std::string_view hex = "0123456789abcdef";
    size_t lines = 0;
    bool formed = true;
    while (formed && hashes.size() <= most && std::fgets(line, sizeof(line), file)) {
        std::string_view text(line);
        text.remove_suffix(text.ends_with('\n') ? size_t(1) : size_t(0));
        Dsv41TokenHash hash{};
        formed = text.size() == 2 * sizeof(hash.bytes) && text.find_first_not_of(hex) == npos;
        for (size_t i = 0; formed && i < text.size(); ++i) {
            hash.bytes[i / 2] = (unsigned char)(size_t(hash.bytes[i / 2]) << 4 | hex.find(text[i]));
        }
        ++lines;
        hashes.push_back(hash);
    }
    std::fclose(file);
    if (!formed) {
        refuse_start("line " + std::to_string(lines) +
                     " of the accepted tokens' file is not 64 hex digits in lower case and nothing else");
    }
    return hashes;
}

struct Listening {
    int fd;
    char address[INET_ADDRSTRLEN];
    unsigned port;
};

// A socket that listens on `listen_on`, "A.B.C.D:PORT", and where it is bound: a port of 0 is the system's pick.
Listening listening_socket(std::string_view listen_on, size_t backlog) {
    const size_t colon = listen_on.rfind(':');
    sockaddr_in address{};
    address.sin_family = AF_INET;
    const std::string host(listen_on.substr(0, std::min(colon, listen_on.size())));
    if (colon == npos || inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        refuse_start("--listen is not an IPv4 address, a colon and a port");
    }
    address.sin_port = htons(uint16_t(number_of(listen_on.substr(colon + 1), "the port of --listen", 65535)));
    Listening listening{};
    listening.fd = socket(AF_INET, SOCK_STREAM, 0);
    const int on = 1;
    socklen_t size = sizeof(address);
    if (listening.fd < 0 || setsockopt(listening.fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on)) != 0 ||
        bind(listening.fd, (const sockaddr *)&address, sizeof(address)) != 0 ||
        listen(listening.fd, int(std::min<size_t>(backlog, 4096))) != 0 ||
        getsockname(listening.fd, (sockaddr *)&address, &size) != 0 ||
        !inet_ntop(AF_INET, &address.sin_addr, listening.address, sizeof(listening.address))) {
        refuse_start(std::string("cannot listen on ") + std::string(listen_on) + ": " + std::strerror(errno));
    }
    listening.port = ntohs(address.sin_port);
    return listening;
}

Dsv41Server *signalled = nullptr;
volatile std::sig_atomic_t stop_signals = 0;

// The first SIGINT or SIGTERM stops the server; one more while it stops ends the process at once.
void on_stop_signal(int) {
    if (stop_signals != 0) {
        _exit(1);
    }
    stop_signals = 1;
    const int kept = errno;
    signalled->stop();
    errno = kept;
}

// The two parts of a flag's value written FIRST:SECOND, split at its first colon.
struct FlagParts {
    std::string_view first, second;
};

FlagParts flag_parts(std::string_view value, const char *flag, const char *form) {
    const size_t colon = value.find(':');
    if (colon == npos) {
        refuse_start(std::string(flag) + " is not " + form);
    }
    return {value.substr(0, colon), value.substr(colon + 1)};
}

// A flag's count that is 1 or more, as --fake-tail's EVERY.
uint32_t count_of(std::string_view text, const char *flag) {
    const uint32_t count = uint32_t(number_of(text, flag, u32_most));
    if (count == 0) {
        refuse_start(std::string(flag) + " counts 0: it is 1 or more");
    }
    return count;
}

// The fake's rules that only a replay harness sets: an echo, a tail, users that fail at a pace, a fault.
void fake_harness_rules(const ServeArgs &args, const Dsv41Tokenizer &tokenizer, Dsv41FakeRules &rules) {
    if (args.echo) {
        const FlagParts echo = flag_parts(args.echo, "--fake-echo", "OFFSET:COUNT");
        rules.echo_offset = uint32_t(number_of(echo.first, "--fake-echo", u32_most));
        rules.echo_count = count_of(echo.second, "--fake-echo");
    }
    if (args.tail) {
        const FlagParts tail = flag_parts(args.tail, "--fake-tail", "EVERY:TEXT");
        rules.tail_every = count_of(tail.first, "--fake-tail");
        if (tail.second.empty()) {
            refuse_start("--fake-tail's TEXT is empty");
        }
        Dsv41TokenizerScratch scratch(tail.second.size());
        rules.tail.resize(tail.second.size());
        const Dsv41Encoded made = tokenizer.encode(tail.second, rules.tail.data(), rules.tail.size(), scratch);
        if (made.error != Dsv41EncodeError::none || made.count == 0) {
            refuse_start("the vocabulary does not encode --fake-tail's TEXT");
        }
        rules.tail.resize(made.count);
    }
    if (args.user_fault) {
        const FlagParts fault = flag_parts(args.user_fault, "--fake-user-fault", "EVERY:INDEX");
        rules.fault_every = count_of(fault.first, "--fake-user-fault");
        rules.fault_index = uint32_t(number_of(fault.second, "--fake-user-fault", u32_most));
    }
    const std::string_view fault = args.fault ? args.fault : "";
    if (args.fault && fault != "leak" && fault != "drift" && fault != "form") {
        refuse_start("--fake-fault is not leak, drift or form");
    }
    if (fault == "leak" && !args.echo) {
        refuse_start("--fake-fault leak without --fake-echo: there is no echo to leak");
    }
    rules.fault = fault == "leak"    ? Dsv41FakeFault::leak
                  : fault == "drift" ? Dsv41FakeFault::drift
                  : fault == "form"  ? Dsv41FakeFault::form
                                     : Dsv41FakeFault::none;
    if (args.form && std::string_view(args.form) != "validates") {
        refuse_start("--fake-form is not validates");
    }
    rules.validates = args.form != nullptr;
}

// A text's tokens, for the fake's words and marks.
std::vector<int32_t> encoded(const Dsv41Tokenizer &tokenizer, std::string_view text) {
    Dsv41TokenizerScratch scratch(256);
    int32_t ids[64];
    const Dsv41Encoded made = tokenizer.encode(text, ids, std::size(ids), scratch);
    if (made.error != Dsv41EncodeError::none || made.count == 0) {
        refuse_start("the vocabulary does not encode the fake's words");
    }
    return std::vector<int32_t>(ids, ids + made.count);
}

// A flag's count as written, of a piece a server serves only where the flag stands: not given, 0, and a 0 written
// is refused.
uint32_t count_or_none(const char *text, const char *flag, const char *left_out) {
    if (!text) {
        return 0;
    }
    const uint64_t most = number_of(text, flag, UINT32_MAX);
    if (most == 0) {
        refuse_start(std::string(flag) + " is 0: a server that serves no " + left_out + " leaves it out");
    }
    return uint32_t(most);
}

// The fake device the command line describes. Its words are this sentence's tokens.
Dsv41FakeRules fake_rules(const ServeArgs &args, const Dsv41Tokenizer &tokenizer, const Dsv41GrammarVocab &vocab,
                          int32_t end_token, int32_t think_end) {
    const auto u32 = [](const char *text, const char *flag) { return uint32_t(number_of(text, flag, u32_most)); };
    const FlagParts content = flag_parts(args.content, "--fake-content", "LOW:HIGH");
    Dsv41FakeRules rules{};
    rules.shape.capability = dsv41_can_temperature | dsv41_can_seed | dsv41_can_max_tokens | dsv41_can_stop_tokens |
                             dsv41_can_top_p | dsv41_can_top_k | dsv41_can_presence_penalty |
                             dsv41_can_frequency_penalty | dsv41_can_json_object | dsv41_can_json_schema |
                             dsv41_can_tool_choice | dsv41_can_serial_calls | dsv41_can_call_form | dsv41_can_images;
    rules.vocab = &vocab;
    rules.shape.slots = u32(args.slots, "--fake-slots");
    rules.shape.context_tokens = u32(args.context, "--fake-context");
    rules.shape.ring_tokens = u32(args.ring, "--fake-ring");
    rules.shape.step_tokens = u32(args.step_tokens, "--fake-step-tokens");
    rules.shape.end_token = end_token;
    rules.shape.reply_tokens = rules.shape.context_tokens;
    rules.words = encoded(tokenizer, " The quick brown fox jumps over the lazy dog.");
    rules.think_end = think_end;
    rules.reasoning_tokens = u32(args.reasoning, "--fake-reasoning");
    rules.content_low = uint32_t(number_of(content.first, "--fake-content", u32_most));
    rules.content_high = uint32_t(number_of(content.second, "--fake-content", u32_most));
    rules.script_tokens = 1;
    rules.step_ns = number_of(args.step_us, "--fake-step-us", UINT64_MAX / 1000) * 1000;
    rules.reset_ns = number_of(args.reset_ms, "--fake-reset-ms", UINT64_MAX / ms_ns) * ms_ns;
    rules.turn_tokens = count_or_none(args.turn_most, "--turn-most", "turn");
    fake_harness_rules(args, tokenizer, rules);
    return rules;
}

void print_counts(const Dsv41ServeCounts &counts) {
    for (size_t event = 0; event < dsv41_serve_events; ++event) {
        if (counts.events[event] != 0) {
            std::printf("dsv41-serve: %s %zu\n", dsv41_serve_event_name(Dsv41ServeEvent(event)), counts.events[event]);
        }
    }
    const auto by_name = [](const char *what, std::string_view name, size_t count) {
        if (count != 0) {
            std::printf("dsv41-serve: %s %.*s %zu\n", what, int(name.size()), name.data(), count);
        }
    };
    for (size_t error = 0; error < dsv41_grammar_errors; ++error) {
        by_name("form_refused", dsv41_grammar_error_name(Dsv41GrammarError(error)), counts.form_refused[error]);
        by_name("form_not_held", dsv41_grammar_error_name(Dsv41GrammarError(error)), counts.form_not_held[error]);
    }
    for (size_t i = 0; i < std::size(dsv41_unenforced_keywords); ++i) {
        by_name("form_unenforced", dsv41_unenforced_keywords[i], counts.unenforced[i]);
    }
    by_name("form", "closed", counts.closed);
    by_name("form", "compiles", counts.compiles);
    by_name("form", "compile_hits", counts.compile_hits);
    if (counts.retaken != 0) {
        std::printf("dsv41-serve: retaken %zu\n", counts.retaken);
    }
    if (counts.first_bytes != 0) {
        std::printf("dsv41-serve: first_bytes %zu\ndsv41-serve: first_byte_mean_us %.1f\n"
                    "dsv41-serve: first_byte_most_us %.1f\n",
                    counts.first_bytes, double(counts.first_byte_ns) / 1000.0 / double(counts.first_bytes),
                    double(counts.first_byte_most_ns) / 1000.0);
    }
    if (counts.first_tokens != 0) {
        std::printf("dsv41-serve: first_tokens %zu\ndsv41-serve: first_token_mean_us %.1f\n"
                    "dsv41-serve: first_token_most_us %.1f\n",
                    counts.first_tokens, double(counts.first_token_ns) / 1000.0 / double(counts.first_tokens),
                    double(counts.first_token_most_ns) / 1000.0);
    }
    std::fflush(stdout);
}

// How the process leaves after the Galaxy device failed: at once, for its supervisor.
void leave_process(int status) {
    _exit(status);
}

// --tail-most as written: the most tokens of a prompt its launches force; not given, the device serves no tail.
uint32_t tail_most_of(const char *tail_most) {
    return count_or_none(tail_most, "--tail-most", "prompt's tail");
}

// --cut-least as written: the fewest steps a lay is cut at; not given, the device cuts no lay.
uint32_t cut_least_of(const char *cut_least) {
    if (!cut_least) {
        return 0;
    }
    const uint64_t least = number_of(cut_least, "--cut-least", UINT32_MAX);
    if (least == 0) {
        refuse_start("--cut-least is 0: a server that cuts no lay leaves it out");
    }
    return uint32_t(least);
}

// --cut-for as written: what a lay is cut for, each word the one before's and more; not given, for a prompt alone.
std::string_view cut_for_of(const char *cut_for, const char *cut_least) {
    if (!cut_for) {
        return "prompt";
    }
    const std::string_view word = cut_for;
    if (word != "prompt" && word != "arrival" && word != "stop") {
        refuse_start("--cut-for is " + std::string(word) + ": prompt, arrival or stop");
    }
    if (!cut_least) {
        refuse_start("--cut-for stands with --cut-least alone: a server that cuts no lay leaves it out");
    }
    return word;
}

// --near-gap as written: a near tie's gap in the model's logits, FP32 bits; not given, the device takes none.
uint32_t near_gap_of(const char *near_gap) {
    if (!near_gap) {
        return 0;
    }
    char *end = nullptr;
    const float gap = std::strtof(near_gap, &end);
    const bool whole = end != near_gap && *end == '\0';
    if (!whole || !(gap > 0.0f && gap <= 8.0f)) {
        refuse_start("--near-gap is " + std::string(near_gap) +
                     ": a gap of logits over 0 to 8; a server that takes no near tie leaves it out");
    }
    return std::bit_cast<uint32_t>(gap);
}

// --accept-length as written: forced mean acceptance length in thousandths of tokens per verify cycle (1000..8000),
// or 0 for off. Dsv41GalaxyDevice further bounds it by the launch's accept rows (4, or 8 under --pairs).
uint32_t accept_milli_of(const char *accept_length) {
    if (!accept_length) {
        return 0;
    }
    char *end = nullptr;
    const double al = std::strtod(accept_length, &end);
    const bool whole = end != accept_length && *end == '\0';
    if (!whole || !std::isfinite(al) || (al != 0.0 && !(al >= 1.0 && al <= 8.0))) {
        refuse_start("--accept-length is " + std::string(accept_length) +
                     ": 0 (off) or a mean acceptance length in [1, 8] (bounded by the launch's accept rows)");
    }
    return al == 0.0 ? 0u : uint32_t(std::llround(al * 1000.0));
}

// The rules of --device's Galaxy: its two times and the most tokens a reply holds, none with a default, its
// gather's hold, the most tokens of a prompt's tail (`tail_most`, null for none), the fewest steps a lay is cut at
// (`cut_least`, null for no cut), what a lay is cut for (`cut_for`, null for a prompt alone), whether a lay's line
// is followed by its time by part (`lay_parts`), a near tie's gap (`near_gap`, null for none), and what it walks a
// form by; with no vocabulary its word covers no form.
Dsv41GalaxyRules galaxy_rules(const char *launch_ms, const char *stop_ms, uint64_t gather_ns, bool warm,
                              const char *reply_most, const char *tail_most, const char *cut_least, const char *cut_for,
                              bool lay_parts, const char *near_gap, int32_t end_token, const Dsv41GrammarVocab *vocab,
                              const char *turn_most, const char *accept_length = nullptr) {
    const auto ns = [](const char *text, const char *flag) {
        const uint64_t ms = number_of(text, flag, UINT64_MAX / ms_ns);
        if (ms == 0) {
            refuse_start(std::string(flag) + " is 0");
        }
        return ms * ms_ns;
    };
    const std::string_view cut = cut_for_of(cut_for, cut_least);
    return {ns(launch_ms, "--launch-ms"),
            ns(stop_ms, "--stop-ms"),
            gather_ns,
            warm,
            uint32_t(number_of(reply_most, "--reply-most", UINT32_MAX)),
            tail_most_of(tail_most),
            cut_least_of(cut_least),
            cut != "prompt",
            cut == "stop",
            lay_parts,
            end_token,
            vocab,
            STDERR_FILENO,
            leave_process,
            near_gap_of(near_gap),
            count_or_none(turn_most, "--turn-most", "turn"),
            accept_milli_of(accept_length)};
}

// The token that ends a reply.
int32_t end_token_of(const Dsv41Tokenizer &tokenizer) {
    return encoded(tokenizer, "<｜end▁of▁sentence｜>").at(0);
}

int serve(const ServeArgs &args, const Dsv41GalaxyMaker &galaxy) {
    if (args.device && !galaxy) {
        refuse_start("--device: this binary holds no Galaxy's backend");
    }
    const std::vector<Dsv41TokenHash> accepted =
        args.tokens ? read_token_hashes(args.tokens, args.limits.accepted_tokens) : std::vector<Dsv41TokenHash>();
    const Dsv41Tokenizer tokenizer{std::string(args.tokenizer)};
    const int32_t end_token = end_token_of(tokenizer);
    const int32_t think_end = encoded(tokenizer, "</think>").at(0);
    const Dsv41GrammarVocab vocab(tokenizer, end_token, think_end, encoded(tokenizer, "｜DSML｜").at(0));
    std::optional<Dsv41FakeDevice> fake;
    std::unique_ptr<Dsv41GalaxySeam> seam;
    std::optional<Dsv41GalaxyDevice> served;
    if (args.fake) {
        fake.emplace(fake_rules(args, tokenizer, vocab, end_token, think_end));
    }
    if (args.fake && args.wedge_at) {
        fake->wedge_at(number_of(args.wedge_at, "--fake-wedge-at", UINT64_MAX - 1));
    }
    if (args.device) {
        seam = galaxy();
        served.emplace(galaxy_rules(args.launch_ms, args.stop_ms, gather_ns_of(args), true, args.reply_most,
                                    args.tail_most, args.cut_least, args.cut_for, args.lay_parts, args.near_gap,
                                    end_token, &vocab, args.turn_most, args.accept_length),
                       *seam);
    }
    Dsv41ServeDevice &device = args.fake ? static_cast<Dsv41ServeDevice &>(*fake) : *served;
    uint64_t random[3];
    if (getentropy(random, sizeof(random)) != 0) {
        refuse_start("no bytes from the system's random source");
    }
    Dsv41ServeRules rules{};
    rules.limits = args.limits;
    rules.limits.chat.images = args.images ? size_t(number_of(args.images, "--images", u32_most)) : 0;
    rules.model = args.model;
    rules.tokenizer = &tokenizer;
    rules.device = &device;
    rules.vocab = &vocab;
    rules.accepted = accepted.data();
    rules.accepted_count = accepted.size();
    rules.any_token = args.any_token;
    rules.secret = {{random[0], random[1]}};
    rules.seed = random[2];
    rules.log_fd = STDERR_FILENO;
    // A Galaxy's replies run to --reply-most; the fake's are its rules' own, under its context.
    rules.reply_held = args.device;
    rules.keep_forms = true;
    rules.forms_validated = args.device || args.form != nullptr;
    Dsv41Server server(rules);
    const Listening listening = listening_socket(args.listen, args.limits.connections);
    server.listen_on(listening.fd);

    signalled = &server;
    struct sigaction action{};
    action.sa_handler = on_stop_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);
    // A log or a client that went away must not end the server.
    std::signal(SIGPIPE, SIG_IGN);
    std::printf("dsv41-serve: laid %zu requests of %zu bytes and %zu connections of %zu bytes\n"
                "dsv41-serve: listening on %s:%u\n",
                size_t(device.shape().slots) + args.limits.queue, server.request_bytes(), args.limits.connections,
                server.connection_bytes(), listening.address, listening.port);
    std::fflush(stdout);
    if (served) {
        served->begin();
    }
    server.run();
    close(listening.fd);
    print_counts(server.counts());
    const Dsv41FakeFormCounts forms = fake ? fake->form_counts() : Dsv41FakeFormCounts{};
    if (forms.far_unknown != 0 || forms.not_nearer != 0) {
        std::printf("dsv41-serve: fake far_unknown %zu\ndsv41-serve: fake not_nearer %zu\n", forms.far_unknown,
                    forms.not_nearer);
    }
    if (served) {
        // The first bytes counted above are no first-token times here: each waited a state's lay, and behind it a
        // stream its first commit and any other reply its turn's end.
        const Dsv41GalaxyCounts launches = served->counts();
        std::printf("dsv41-serve: galaxy lays %llu\ndsv41-serve: galaxy launches %llu\n"
                    "dsv41-serve: galaxy sweeps_told %llu\ndsv41-serve: galaxy sweeps_unbracketed %llu\n"
                    "dsv41-serve: galaxy sweeps_unmoved %llu\ndsv41-serve: galaxy first_byte_waits a_lay\n",
                    (unsigned long long)launches.lays, (unsigned long long)launches.launches,
                    (unsigned long long)launches.told, (unsigned long long)launches.unbracketed,
                    (unsigned long long)launches.unmoved);
        std::fflush(stdout);
    }
    return 0;
}

// --device --once's command line, as written: a request's seed, temperature and limit among it.
struct OnceArgs {
    const char *tokenizer, *launch_ms, *stop_ms, *reply_most, *seed, *temperature, *max_tokens, *replies, *ids;
    const char *then_seed, *then_temperature, *then_max_tokens;
    bool stream; // --once-stream, which takes no value.
};

struct OnceFlag {
    const char *name;
    const char *OnceArgs::*value;
};

constexpr OnceFlag once_flags[] = {
    {"--tokenizer", &OnceArgs::tokenizer},
    {"--launch-ms", &OnceArgs::launch_ms},
    {"--stop-ms", &OnceArgs::stop_ms},
    {"--reply-most", &OnceArgs::reply_most},
    {"--once-seed", &OnceArgs::seed},
    {"--once-temperature", &OnceArgs::temperature},
    {"--once-max-tokens", &OnceArgs::max_tokens},
    {"--once-replies", &OnceArgs::replies},
    {"--once-ids", &OnceArgs::ids},
};

// A continuation's seed, temperature and limit: all three or none.
constexpr OnceFlag once_then_flags[] = {
    {"--once-then-seed", &OnceArgs::then_seed},
    {"--once-then-temperature", &OnceArgs::then_temperature},
    {"--once-then-max-tokens", &OnceArgs::then_max_tokens},
};

const OnceFlag *once_flag(std::string_view name) {
    for (const OnceFlag &flag : once_flags) {
        if (name == flag.name) {
            return &flag;
        }
    }
    for (const OnceFlag &flag : once_then_flags) {
        if (name == flag.name) {
            return &flag;
        }
    }
    return nullptr;
}

// How often --once asks its device while the Galaxy opens and while its step runs.
constexpr uint64_t once_poll_ns = ms_ns;
// --once-replies at most: each reply's file, a slot each, is held open from the start.
constexpr uint64_t once_replies_most = 64;

// --once's command line: --device, --once and each of its flags once, or a refusal that names the flag. The
// server's flags and limits are none of them.
OnceArgs once_args(int argc, char **argv) {
    OnceArgs args{};
    bool device = false, once = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--device" || flag == "--once" || flag == "--once-stream") {
            bool &given = flag == "--device" ? device : flag == "--once" ? once : args.stream;
            if (given) {
                refuse_start(std::string(flag) + " is given twice");
            }
            given = true;
            continue;
        }
        const OnceFlag *valued = once_flag(flag);
        if (!valued) {
            refuse_start("an argument --once does not know: " + std::string(flag));
        }
        if (++i == argc) {
            refuse_start("no value for " + std::string(flag));
        }
        if (args.*valued->value) {
            refuse_start(std::string(flag) + " is given twice");
        }
        args.*valued->value = argv[i];
    }
    if (!device) {
        refuse_start("--once stands with --device alone");
    }
    for (const OnceFlag &flag : once_flags) {
        if (!(args.*flag.value)) {
            refuse_start(std::string(flag.name) + " is not given: nothing has a default");
        }
    }
    const auto given = std::count_if(std::begin(once_then_flags), std::end(once_then_flags),
                                     [&](const OnceFlag &flag) { return args.*flag.value != nullptr; });
    if (given != 0 && given != std::ssize(once_then_flags)) {
        refuse_start("--once-then-seed, --once-then-temperature and --once-then-max-tokens are a continuation's: "
                     "all three or none");
    }
    return args;
}

// The request the flags `prefix`-seed, -temperature and -max-tokens write: a seed, a temperature of a request's
// range and a limit, and nothing else of a request.
Dsv41Sampling once_sampling(const std::string &prefix, const char *seed, const char *temperature,
                            const char *max_tokens) {
    Dsv41Sampling sampling{};
    sampling.top_p = 1.0f;
    if (real(temperature, 0.0, 2.0, sampling.temperature) != Error::none) {
        refuse_start(prefix + "-temperature is not a number of 0 to 2");
    }
    sampling.seed = number_of(seed, prefix + "-seed", UINT64_MAX);
    sampling.max_tokens = uint32_t(number_of(max_tokens, prefix + "-max-tokens", u32_most));
    return sampling;
}

// --once-replies: how many replies the process serves, one at least.
uint64_t once_replies(const OnceArgs &args) {
    const uint64_t replies = number_of(args.replies, "--once-replies", once_replies_most);
    if (replies == 0) {
        refuse_start("--once-replies is 0: a reply at least");
    }
    return replies;
}

// A reply's file: its name, --once-ids' FILE, the reply's number from 0 and its slot, and the file open for its ids.
struct OnceIds {
    std::string path;
    std::FILE *file;
};

// Every reply's file of every slot, the replies in turn and a reply's slots in turn, then with `then` every
// continuation's in the same order under the same names and `.then`, opened once the launch's line is taken and
// before the Galaxy is: a name that cannot be written refuses the start.
std::vector<OnceIds> once_ids(const OnceArgs &args, uint64_t replies, uint32_t slots, bool then) {
    std::vector<OnceIds> ids;
    const uint64_t files = replies * slots;
    for (uint64_t one = 0; one < files * (then ? 2 : 1); ++one) {
        const uint64_t at = one % files;
        const std::string path = std::string(args.ids) + "." + std::to_string(at / slots) + "." +
                                 std::to_string(at % slots) + (one < files ? "" : ".then");
        std::FILE *file = std::fopen(path.c_str(), "w");
        if (!file) {
            refuse_start("cannot write --once-ids' file " + path + ": " + std::strerror(errno));
        }
        ids.push_back({path, file});
    }
    return ids;
}

void once_write(const OnceIds &ids, const Dsv41GalaxyReply &reply) {
    const std::string written = dsv41_galaxy_reply_ids(reply);
    const bool wrote = std::fwrite(written.data(), 1, written.size(), ids.file) == written.size();
    if (std::fclose(ids.file) != 0 || !wrote) {
        throw std::runtime_error("dsv41-serve: --once-ids' file " + ids.path + " was not written whole");
    }
}

// A reply's line on standard output: the reply, its slot of the launch's, its lay by part and, from the second
// reply on, how long the Galaxy ran no launch between the reply before's and this one's. `before` is the device's
// counts at the reply before's end, of no launch at the first.
void once_tell(uint64_t at, uint64_t replies, size_t slot, size_t slots, const Dsv41GalaxyReply &reply,
               const Dsv41GalaxyCounts &before, const Dsv41GalaxyCounts &counts, bool continuation) {
    const auto ms = [](uint64_t ns) { return double(ns) / double(ms_ns); };
    const uint64_t ahead_ns = counts.launch_at_ns - counts.lay_at_ns;
    char gap[96] = "";
    if (before.launches != 0) {
        std::snprintf(gap, sizeof(gap), "; %.1f ms from the launch before's end to this one's begin",
                      ms(counts.launch_at_ns - before.launch_at_ns - before.launch_ns));
    }
    std::printf("dsv41-serve: once: reply %llu of %llu, slot %zu of %zu%s, one lay and one launch: %s; the lay %.1f "
                "ms: %.1f ms before its launch, the launch %.1f ms, %.1f ms after it (the host's clock)%s\n",
                (unsigned long long)at, (unsigned long long)replies, slot, slots,
                continuation ? ", its continuation in the same launch" : "", dsv41_galaxy_reply_told(reply).c_str(),
                ms(counts.lay_ns), ms(ahead_ns), ms(counts.launch_ns), ms(counts.lay_ns - ahead_ns - counts.launch_ns),
                gap);
    std::fflush(stdout);
}

// tt-lab dsv41-serve --device --once: the Galaxy's device with no server and no client, --once-replies times one
// after another a reply of every slot, and with --once-then's flags its continuation in the same launch
// (dsv41_galaxy_once each). A reply's ids go to its file, an id a line; standard output gets its line as its lay
// ends.
int serve_once(const OnceArgs &args, const Dsv41GalaxyMaker &galaxy) {
    const Dsv41Sampling sampling = once_sampling("--once", args.seed, args.temperature, args.max_tokens);
    std::optional<Dsv41Sampling> then;
    if (args.then_seed) {
        then = once_sampling("--once-then", args.then_seed, args.then_temperature, args.then_max_tokens);
    }
    const uint64_t replies = once_replies(args);
    if (!galaxy) {
        refuse_start("--device: this binary holds no Galaxy's backend");
    }
    const Dsv41Tokenizer tokenizer{std::string(args.tokenizer)};
    // Every slot is placed before a begin: no lay of it is held.
    const Dsv41GalaxyRules rules =
        galaxy_rules(args.launch_ms, args.stop_ms, 0, false, args.reply_most, nullptr, nullptr, nullptr, false, nullptr,
                     end_token_of(tokenizer), nullptr, nullptr);
    const std::unique_ptr<Dsv41GalaxySeam> seam = galaxy();
    const uint32_t slots = seam->bounds().slots;
    const std::vector<OnceIds> ids = once_ids(args, replies, slots, then.has_value());
    Dsv41GalaxyDevice device(rules, *seam);
    for (uint64_t at = 0; at < replies; ++at) {
        const Dsv41GalaxyCounts before = device.counts();
        const std::vector<Dsv41GalaxyReply> served =
            dsv41_galaxy_once(device, *seam, sampling, then ? &*then : nullptr, args.stream, once_poll_ns);
        for (size_t one = 0; one < served.size(); ++one) {
            const bool continuation = one >= slots;
            once_write(ids[(continuation ? replies * slots : 0) + at * slots + one % slots], served[one]);
            once_tell(at, replies, one % slots, slots, served[one], before, device.counts(), continuation);
        }
    }
    return 0;
}

} // namespace

int dsv41_serve_main(int argc, char **argv, const Dsv41GalaxyMaker &galaxy) {
    if (argc < 3) {
        serve_usage(argv[0]);
        return 2;
    }
    try {
        const bool once =
            std::any_of(argv + 2, argv + argc, [](const char *word) { return std::string_view(word) == "--once"; });
        return once ? serve_once(once_args(argc, argv), galaxy) : serve(serve_args(argc, argv), galaxy);
    } catch (const std::invalid_argument &error) {
        std::fprintf(stderr, "error: %s\nrun `%s dsv41-serve` alone for the usage\n", error.what(), argv[0]);
        return 2;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: 2023 DeepSeek
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The tool-calling prompt text and call format are those of chat_template.jinja and encoding/encoding.py of the
// DeepSeek-V4.1-Flash-1214 checkpoint, which are under the MIT License (see NOTICE).

#include "serve/dsv41_chat.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string_view>
#include <system_error>
#include <utility>

namespace {

constexpr std::string_view image_token = dsv41_chat_image_text;

// Python's json.dumps (ensure_ascii=False, default separators).
const char *python_escape(char c) {
    switch (c) {
        case '"':
            return "\\\"";
        case '\\':
            return "\\\\";
        case '\n':
            return "\\n";
        case '\r':
            return "\\r";
        case '\t':
            return "\\t";
        case '\b':
            return "\\b";
        case '\f':
            return "\\f";
        default:
            return nullptr;
    }
}

// `c` as json.dumps writes it in a string, through `put`.
template<class Put> void python_character(char c, Put put) {
    if (const char *escape = python_escape(c)) {
        put(std::string_view(escape));
        return;
    }
    if (uint8_t(c) >= 0x20) {
        put(std::string_view(&c, 1));
        return;
    }
    constexpr std::string_view hex = "0123456789abcdef";
    const char code[] = {'\\', 'u', '0', '0', hex[uint8_t(c) >> 4], hex[uint8_t(c) & 15]};
    put(std::string_view(code, sizeof(code)));
}

// A text as json.dumps(ensure_ascii=False) writes it between the quotes, through `put`.
template<class Put> void python_text(std::string_view text, Put put) {
    size_t plain = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (!python_escape(text[i]) && uint8_t(text[i]) >= 0x20) {
            continue;
        }
        put(text.substr(plain, i - plain));
        python_character(text[i], put);
        plain = i + 1;
    }
    put(text.substr(plain));
}

} // namespace

int dsv41_reasoning_effort(std::string_view name) {
    if (name == "low") {
        return 50;
    }
    if (name == "medium") {
        return 62;
    }
    if (name == "high") {
        return 75;
    }
    if (name == "max") {
        return 100;
    }
    return 0;
}

// ---- The release encoding (encoding/encoding.py, DeepSeek-V4.1), text and tools. ----

namespace {

constexpr std::string_view bos_text = "<｜begin▁of▁sentence｜>";
constexpr std::string_view eos_text = "<｜end▁of▁sentence｜>";
constexpr std::string_view dsml = "｜DSML｜";
// A call block from its start to its first call's name, and what ends a call's name line.
constexpr std::string_view calls_open = "\n\n<｜DSML｜ calls>\n", invoke_open = "<｜DSML｜ invoke name=\"",
                           invoke_named = "\">\n";
constexpr std::string_view tools_text_head =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
    "writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke "
    "name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" "
    "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke "
    "name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as "
    "is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON "
    "format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your "
    "complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output "
    "directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
constexpr std::string_view tools_text_tail =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

} // namespace

// ---- The forms a server runs: a request on an arena, the prompt and a reply's parse in the caller's buffers. ----

const char *dsv41_chat_error_name(Dsv41ChatError error) {
    constexpr const char *names[] = {
        "none",
        "the request is not JSON",
        "messages is not an array of objects",
        "no messages",
        "more messages than the server takes",
        "a field of a type the model's encoding does not take",
        "content_blocks is not served, and wo_eos only as true on a last message of the assistant's with thinking "
        "disabled",
        "a role the model's encoding does not know",
        "a task the model's encoding does not know",
        "image input is not served",
        "the image placeholder in a text",
        "an image block without a source",
        "more image blocks than the server takes",
        "tools is not an array",
        "more tools than the server takes",
        "a tool declaration the model's encoding cannot render",
        "a tool call without a function, a name or arguments the model's encoding can render",
        "more tool calls than the server takes",
        "a tool_choice other than auto is not served",
        "a reasoning effort outside 1 to 100",
        "a number no double holds",
        "the request is larger than the server's working memory",
        "the prompt is longer than the server's buffer",
        "a tool_choice that requires a call needs a last message that asks a reply, with no task",
    };
    return names[size_t(error)];
}

namespace {

bool is(std::string_view value, JsonKind kind) {
    return !value.empty() && json_kind(value) == kind;
}

// A field that is not there, or null: Python's None either way.
bool absent(std::string_view value) {
    return value.empty() || is(value, JsonKind::null);
}

size_t item_count(std::string_view array) {
    size_t count = 0;
    for (JsonItems items(array); items.next();) {
        ++count;
    }
    return count;
}

// The task of a name; any other text, the empty one too, is a task the encoding does not know.
Dsv41Task task_of(std::string_view name) {
    constexpr std::string_view names[] = {"action", "query", "authority", "domain", "title", "read_url"};
    for (size_t i = 0; i < std::size(names); ++i) {
        if (name == names[i]) {
            return Dsv41Task(i + 1);
        }
    }
    return Dsv41Task::unknown;
}

// Whether a role as written is the system's: "system", or "developer" as OpenAI's newer clients name it.
bool system_role(std::string_view written) {
    return is(written, JsonKind::string) && (json_string_is(written, "system") || json_string_is(written, "developer"));
}

// The fields of a message the encoding reads, each as written or nothing, the last of a name as Python keeps it.
struct MessageFields {
    std::string_view role, content, reasoning, tool_call_id, task, response_format, tools, calls;
    std::string_view content_blocks, wo_eos; // The release's own fields: refused, but for an open reply's wo_eos.
};

MessageFields message_fields(std::string_view m) {
    MessageFields fields;
    const std::pair<std::string_view, std::string_view *> names[] = {
        {"role", &fields.role},
        {"content", &fields.content},
        {"reasoning_content", &fields.reasoning},
        // vLLM's name of it, which vllm-router writes in place of the one above in every message it forwards.
        {"reasoning", &fields.reasoning},
        {"tool_call_id", &fields.tool_call_id},
        {"task", &fields.task},
        {"response_format", &fields.response_format},
        {"tools", &fields.tools},
        {"tool_calls", &fields.calls},
        {"content_blocks", &fields.content_blocks},
        {"wo_eos", &fields.wo_eos},
    };
    for (JsonItems members(m); members.next();) {
        for (const auto &[name, field] : names) {
            if (json_string_is(members.key, name)) {
                *field = members.value;
            }
        }
    }
    return fields;
}

// What the loader and the render share: the arena they take from and the first refusal, which stays. What is read
// or written after it is not used.
struct OnArena {
    Dsv41Arena &arena;
    Dsv41ChatError error = Dsv41ChatError::none;

    void refuse(Dsv41ChatError what) {
        if (error == Dsv41ChatError::none) {
            error = what;
        }
    }

    template<class T> T *take(size_t count) {
        T *taken = arena.take<T>(count);
        if (!taken) {
            refuse(Dsv41ChatError::arena_full);
        }
        return taken;
    }

    // The bytes a string as written stands for: a view of it, or of its decoding on the arena when it has escapes.
    std::string_view decoded(std::string_view written) {
        if (written.find('\\') == std::string_view::npos) {
            return written.substr(1, written.size() - 2);
        }
        char *out = take<char>(written.size());
        return out ? std::string_view(out, json_string(written, out)) : std::string_view();
    }
};

// A request being laid on its arena.
struct Loader : OnArena {
    Dsv41Turn *turns = nullptr;
    size_t turn_count = 0;
    Dsv41Part *parts = nullptr;
    size_t part_count = 0;
    Dsv41Call *calls = nullptr;
    size_t call_count = 0;
    std::string_view *tools = nullptr;
    size_t tool_count = 0;
    // The image blocks as met, and the most the request may hold.
    Dsv41Image *images = nullptr;
    size_t image_count = 0, image_limit = 0;

    // A text field as the encoding reads it: absent and null are empty, anything but a string is refused.
    std::string_view text(std::string_view value) {
        if (absent(value)) {
            return {};
        }
        if (!is(value, JsonKind::string)) {
            refuse(Dsv41ChatError::field_type);
            return {};
        }
        return decoded(value);
    }

    std::string_view text(std::string_view object, std::string_view key) {
        return text(json_member(object, key));
    }

    std::string_view text_without_image(std::string_view written) {
        const std::string_view value = text(written);
        if (value.find(image_token) != std::string_view::npos) {
            refuse(Dsv41ChatError::image_token);
        }
        return value;
    }

    static bool image_type(std::string_view type) {
        return type == "image" || type == "image_url";
    }

    // The type of a content block, refusing what is no block, and an image where none is served.
    std::string_view block_type(std::string_view block) {
        if (!is(block, JsonKind::object)) {
            refuse(Dsv41ChatError::field_type);
            return {};
        }
        const std::string_view type = text(block, "type");
        if (image_type(type) && image_limit == 0) {
            refuse(Dsv41ChatError::image_input);
        }
        return type;
    }

    // A member that is a text, or nothing when it is absent, null or empty; any other type is refused.
    std::string_view source_text(std::string_view object, std::string_view key) {
        return is(object, JsonKind::object) ? text(object, key) : std::string_view();
    }

    // An image block's source (_extract_image): an image_url block's url, written as a text or in an object; an
    // image block's data, its source's data, its source's url or its url, the first there is.
    void add_image(std::string_view block, std::string_view type) {
        const std::string_view linked = json_member(block, "image_url"), source = json_member(block, "source");
        Dsv41Image image{};
        if (type == "image_url") {
            image.url = is(linked, JsonKind::string) ? text(linked) : source_text(linked, "url");
        } else {
            const std::string_view data = text(block, "data");
            image.data = data.empty() ? source_text(source, "data") : data;
            image.url = !image.data.empty() ? std::string_view() : source_text(source, "url");
            image.url = image.data.empty() && image.url.empty() ? text(block, "url") : image.url;
        }
        if (image.data.empty() && image.url.empty()) {
            refuse(Dsv41ChatError::image_source);
        }
        if (image_count == image_limit) {
            refuse(Dsv41ChatError::too_many_images);
            return;
        }
        images[image_count++] = image;
    }

    // A text block's text as written, or nothing when the block has none. The release raises on null and on
    // anything else that is no string.
    std::string_view block_text(std::string_view block) {
        const std::string_view written = json_member(block, "text");
        if (written.empty() || is(written, JsonKind::string)) {
            return written;
        }
        refuse(Dsv41ChatError::field_type);
        return {};
    }

    // The text blocks of a content list joined by blank lines, written to `out` unless it is null; an image block
    // stands among them as the image placeholder and, in the written pass, joins the request's images; with
    // `named`, a block of another type stands among them as "[Unsupported TYPE]". Returns the join's size.
    size_t join(std::string_view list, bool named, char *out) {
        size_t size = 0;
        const auto put = [&](std::string_view piece) {
            if (out) {
                std::memcpy(out + size, piece.data(), piece.size());
            }
            size += piece.size();
        };
        bool first = true;
        for (JsonItems blocks(list); blocks.next();) {
            const std::string_view type = block_type(blocks.value);
            if (type != "text" && !named && !image_type(type)) {
                continue;
            }
            put(first ? "" : "\n\n");
            first = false;
            if (image_type(type)) {
                put(image_token);
                if (out) {
                    add_image(blocks.value, type);
                }
                continue;
            }
            if (type != "text") {
                put("[Unsupported ");
                put(type);
                put("]");
                continue;
            }
            const std::string_view written = block_text(blocks.value);
            if (written.empty()) {
                continue;
            }
            const size_t bytes = json_string(written, out ? out + size : nullptr);
            if (out && std::string_view(out + size, bytes).find(image_token) != std::string_view::npos) {
                refuse(Dsv41ChatError::image_token);
            }
            size += bytes;
        }
        return size;
    }

    // The join and the images it added.
    std::string_view joined(std::string_view list, bool named, Dsv41ImageRange &added) {
        char *out = take<char>(join(list, named, nullptr));
        added.first = image_count;
        const std::string_view text = out ? std::string_view(out, join(list, named, out)) : std::string_view();
        added.count = image_count - added.first;
        return text;
    }

    // Whether a content list has blocks and none of them is a text; an image block is one, its placeholder.
    bool no_text(std::string_view list) {
        size_t blocks = 0;
        size_t texts = 0;
        for (JsonItems items(list); items.next(); ++blocks) {
            const std::string_view type = block_type(items.value);
            texts += type == "text" || image_type(type);
        }
        return blocks && !texts;
    }

    // A tool result's content, of a tool message or of a tool_result block: a list's blocks joined, those that
    // are no text by their type's name; null as Python's str(None); else a text.
    Dsv41Part result(std::string_view content, std::string_view id) {
        Dsv41Part part{Dsv41Part::Kind::tool_result, {}, id, {}};
        if (is(content, JsonKind::array)) {
            part.text = joined(content, true, part.images);
            return part;
        }
        part.text = is(content, JsonKind::null) ? std::string_view("None") : text_without_image(content);
        return part;
    }

    // process_image_messages for one block of a user's content.
    Dsv41Part part(std::string_view block) {
        const std::string_view type = block_type(block);
        if (type == "text") {
            return {Dsv41Part::Kind::text, text_without_image(block_text(block)), {}, {}};
        }
        if (image_type(type)) {
            const size_t first = image_count;
            add_image(block, type);
            return {Dsv41Part::Kind::text, image_token, {}, {first, image_count - first}};
        }
        if (type != "tool_result") {
            return {Dsv41Part::Kind::unsupported, type, {}, {}};
        }
        return result(json_member(block, "content"), text(block, "tool_use_id"));
    }

    // A message's tool_calls: tool_calls_from_openai_format takes each call's id, name, namespace and arguments.
    void message_calls(std::string_view list, Dsv41Turn &turn) {
        if (absent(list)) {
            return;
        }
        if (!is(list, JsonKind::array)) {
            refuse(Dsv41ChatError::field_type);
            return;
        }
        turn.calls = calls + call_count;
        for (JsonItems items(list); items.next();) {
            const std::string_view function =
                is(items.value, JsonKind::object) ? json_member(items.value, "function") : std::string_view();
            if (!is(function, JsonKind::object) || json_member(function, "arguments").empty()) {
                refuse(Dsv41ChatError::tool_call);
                return;
            }
            Dsv41Call &call = calls[call_count++];
            call.id = text(items.value, "id");
            call.id = call.id.empty() ? text(function, "id") : call.id;
            call.name = text(function, "name");
            // The call's namespace when it is a text that is not empty, else the function's, which must not be
            // the empty text: the release would write the name "::name".
            const std::string_view inner = json_member(function, "namespace");
            call.ns = text(items.value, "namespace");
            if (call.ns.empty() && inner == "\"\"") {
                refuse(Dsv41ChatError::tool_call);
            }
            call.ns = call.ns.empty() ? text(inner) : call.ns;
            call.arguments = json_member(function, "arguments");
            ++turn.call_count;
        }
    }

    void message_tools(std::string_view list, Dsv41Turn &turn) {
        if (absent(list)) {
            return;
        }
        if (!is(list, JsonKind::array)) {
            refuse(Dsv41ChatError::tools_not_array);
            return;
        }
        turn.tools = tools + tool_count;
        turn.tool_count = 0;
        for (JsonItems items(list); items.next();) {
            tools[tool_count++] = items.value;
            ++turn.tool_count;
        }
    }

    // The user turn a message joins, or a new one that starts as `fresh`.
    Dsv41Turn &user_turn(bool join, const Dsv41Turn &fresh) {
        if (join) {
            return turns[turn_count - 1];
        }
        Dsv41Turn &user = turns[turn_count++] = fresh;
        user.role = Dsv41Role::user;
        user.parts = parts + part_count;
        return user;
    }

    // A user turn's parts are the last laid: nothing else takes a part between two of them.
    void add_part(Dsv41Turn &user, const Dsv41Part &added) {
        user.no_text = (user.part_count == 0 || user.no_text) && added.kind != Dsv41Part::Kind::text;
        parts[part_count++] = added;
        ++user.part_count;
    }

    // One message as the encoding reads it (every field, whatever its role uses), then merge_tool_messages: a tool
    // result and a user message join the user turn before them, the user message unless that turn has a task.
    void message(std::string_view m) {
        const MessageFields fields = message_fields(m);
        const std::string_view role = text(fields.role);
        const std::string_view content = fields.content;
        const bool list = is(content, JsonKind::array);
        // wo_eos is taken as true on an assistant's message alone; dsv41_chat_load holds it to the last turn.
        const bool open = !fields.wo_eos.empty();
        if (!fields.content_blocks.empty() || (open && (fields.wo_eos != "true" || role != "assistant"))) {
            refuse(Dsv41ChatError::encoding_field);
            return;
        }
        Dsv41Turn turn{};
        turn.open = open;
        turn.task = absent(fields.task) ? Dsv41Task::none : task_of(text(fields.task));
        turn.reasoning = text_without_image(fields.reasoning);
        turn.response_format = fields.response_format;
        message_tools(fields.tools, turn);
        message_calls(fields.calls, turn);
        const std::string_view id = text(fields.tool_call_id);
        const bool after_user = turn_count && turns[turn_count - 1].role == Dsv41Role::user;
        if (role == "tool") {
            add_part(user_turn(after_user, Dsv41Turn{}), result(content, id));
            return;
        }
        if (role == "user") {
            Dsv41Turn &user = user_turn(after_user && turns[turn_count - 1].task == Dsv41Task::none, turn);
            if (!list) {
                // The release takes a user message without content as an empty text and raises on null.
                if (is(content, JsonKind::null)) {
                    refuse(Dsv41ChatError::field_type);
                }
                add_part(user, {Dsv41Part::Kind::text, text_without_image(content), {}, {}});
                return;
            }
            for (JsonItems blocks(content); blocks.next();) {
                add_part(user, part(blocks.value));
            }
            return;
        }
        if (system_role(fields.role)) {
            turn.role = Dsv41Role::system;
        } else if (role == "assistant") {
            turn.role = Dsv41Role::assistant;
        } else if (role == "latest_reminder") {
            turn.role = Dsv41Role::latest_reminder;
            // The release writes a reminder without content as "None".
            if (absent(content)) {
                refuse(Dsv41ChatError::field_type);
            }
        } else {
            refuse(Dsv41ChatError::unknown_role);
            return;
        }
        turn.content = list ? joined(content, false, turn.images) : text_without_image(content);
        turn.no_text = list && no_text(content);
        turns[turn_count++] = turn;
    }

    // A call's id and the call's place in its turn.
    struct CallId {
        std::string_view id;
        size_t place;
    };

    // A result of a user turn: the place of the call it answers, and its own among the turn's results.
    struct Ranked {
        size_t rank;
        size_t place;
    };

    // The ids of a turn's calls, without the empty ones, in the ids' order on the arena; calls of one id by place.
    const CallId *call_ids(const Dsv41Turn &asked, size_t &count) {
        CallId *ids = take<CallId>(asked.call_count);
        count = 0;
        for (size_t i = 0; ids && i < asked.call_count; ++i) {
            if (!asked.calls[i].id.empty()) {
                ids[count++] = {asked.calls[i].id, i};
            }
        }
        const auto before = [](const CallId &a, const CallId &b) {
            return a.id != b.id ? a.id < b.id : a.place < b.place;
        };
        std::sort(ids, ids + count, before);
        return ids;
    }

    // sort_tool_results_by_call_order for one user turn: its results in the order of the calls before it, by id.
    // An id that several calls have is its last call's, and a result of no call's id sorts as the first call's.
    // The sort is stable, and a part of another kind keeps its place.
    void order_results(Dsv41Turn &user, const CallId *ids, size_t id_count) {
        const auto is_result = [](const Dsv41Part &part) { return part.kind == Dsv41Part::Kind::tool_result; };
        Dsv41Part *first = parts + (user.parts - parts);
        const size_t results = size_t(std::count_if(first, first + user.part_count, is_result));
        if (results < 2) {
            return;
        }
        const size_t mark = arena.used();
        Ranked *ranked = take<Ranked>(results);
        Dsv41Part *answers = take<Dsv41Part>(results);
        const auto id_before = [](std::string_view id, const CallId &call) { return id < call.id; };
        size_t laid = 0;
        for (size_t i = 0; ranked && answers && i < user.part_count; ++i) {
            if (!is_result(first[i])) {
                continue;
            }
            const CallId *after = std::upper_bound(ids, ids + id_count, first[i].tool_use_id, id_before);
            const bool asked = after != ids && after[-1].id == first[i].tool_use_id;
            ranked[laid] = {asked ? after[-1].place : 0, laid};
            answers[laid++] = first[i];
        }
        const auto before = [](const Ranked &a, const Ranked &b) {
            return a.rank != b.rank ? a.rank < b.rank : a.place < b.place;
        };
        std::sort(ranked, ranked + laid, before);
        for (size_t i = 0, next = 0; next < laid; ++i) {
            if (is_result(first[i])) {
                first[i] = answers[ranked[next++].place];
            }
        }
        arena.rewind(mark);
    }

    // The results of every user turn in the order of the last calls before it, when one of those has an id. The
    // working memory, a turn's ids while user turns follow it and a user turn's results, is given back.
    void order_results() {
        const size_t mark = arena.used();
        const CallId *ids = nullptr;
        size_t id_count = 0;
        for (size_t t = 0; t < turn_count && error == Dsv41ChatError::none; ++t) {
            if (turns[t].role == Dsv41Role::assistant && turns[t].call_count) {
                arena.rewind(mark);
                ids = call_ids(turns[t], id_count);
            }
            if (turns[t].role == Dsv41Role::user && id_count) {
                order_results(turns[t], ids, id_count);
            }
        }
        arena.rewind(mark);
    }

    // The images in the prompt's order: each turn's, a user turn's by its parts as they are ordered.
    const Dsv41Image *ordered_images() {
        if (image_count == 0) {
            return nullptr;
        }
        Dsv41Image *ordered = take<Dsv41Image>(image_count);
        size_t laid = 0;
        const auto lay = [&](const Dsv41ImageRange &range) {
            for (size_t i = 0; ordered && i < range.count; ++i) {
                ordered[laid++] = images[range.first + i];
            }
        };
        for (size_t t = 0; t < turn_count; ++t) {
            lay(turns[t].images);
            std::for_each(turns[t].parts, turns[t].parts + turns[t].part_count,
                          [&](const Dsv41Part &part) { lay(part.images); });
        }
        return ordered;
    }
};

} // namespace

Dsv41Loaded dsv41_chat_load(std::string_view messages, std::string_view tools, std::string_view tool_choice,
                            const Dsv41ChatLimits &limits, Dsv41Arena &arena, Dsv41Request &request) {
    arena.reset();
    request = {};
    JsonChecked malformed{JsonError::none, 0};
    // A field's value without the white space around it; nothing for an absent field.
    const auto value = [&](std::string_view text) {
        const JsonChecked checked = text.empty() ? malformed : json_check(text, limits.json_depth);
        malformed = malformed.error == JsonError::none ? checked : malformed;
        return text.empty() || checked.error != JsonError::none ? std::string_view() : json_value(text, checked);
    };
    messages = value(messages);
    tools = value(tools);
    tool_choice = value(tool_choice);
    if (malformed.error != JsonError::none) {
        return {Dsv41ChatError::json, malformed};
    }
    const auto refused = [](Dsv41ChatError error) { return Dsv41Loaded{error, {JsonError::none, 0}}; };
    if (!tool_choice.empty() && tool_choice != "null" && tool_choice != "\"auto\"") {
        return refused(Dsv41ChatError::tool_choice);
    }
    if (!is(messages, JsonKind::array)) {
        return refused(Dsv41ChatError::not_messages);
    }
    if (!tools.empty() && tools != "null" && !is(tools, JsonKind::array)) {
        return refused(Dsv41ChatError::tools_not_array);
    }
    // What the arrays must hold: a part a message or a content block, every call and declaration written.
    size_t message_count = 0;
    size_t part_count = 0;
    size_t call_count = 0;
    size_t tool_count = is(tools, JsonKind::array) ? item_count(tools) : 0;
    const bool given_tools = tool_count > 0;
    for (JsonItems items(messages); items.next(); ++message_count) {
        if (!is(items.value, JsonKind::object)) {
            return refused(Dsv41ChatError::not_messages);
        }
        const MessageFields fields = message_fields(items.value);
        // A tool message's result is one part, whatever its list holds.
        part_count += is(fields.content, JsonKind::array) ? std::max<size_t>(item_count(fields.content), 1) : 1;
        call_count += is(fields.calls, JsonKind::array) ? item_count(fields.calls) : 0;
        tool_count += is(fields.tools, JsonKind::array) ? item_count(fields.tools) : 0;
    }
    if (message_count == 0) {
        return refused(Dsv41ChatError::no_messages);
    }
    if (message_count > limits.messages) {
        return refused(Dsv41ChatError::too_many_messages);
    }
    if (call_count > limits.calls) {
        return refused(Dsv41ChatError::too_many_calls);
    }
    if (tool_count > limits.tools) {
        return refused(Dsv41ChatError::too_many_tools);
    }
    Loader loader{{arena}};
    loader.turns = loader.take<Dsv41Turn>(message_count + 1);
    loader.parts = loader.take<Dsv41Part>(part_count);
    loader.calls = loader.take<Dsv41Call>(call_count);
    loader.tools = loader.take<std::string_view>(tool_count);
    loader.images = loader.take<Dsv41Image>(limits.images);
    loader.image_limit = limits.images;
    if (loader.error != Dsv41ChatError::none) {
        return refused(loader.error);
    }
    // The request's tools where the release's chat template puts them: on the first message when it is a system
    // message, else on an empty system message before it.
    JsonItems items(messages);
    items.next();
    const std::string_view first_role = json_member(items.value, "role");
    const bool on_first = given_tools && system_role(first_role);
    if (given_tools && !on_first) {
        loader.turns[loader.turn_count++].role = Dsv41Role::system;
        loader.message_tools(tools, loader.turns[0]);
    }
    loader.message(items.value);
    if (on_first && loader.turn_count) {
        loader.message_tools(tools, loader.turns[0]);
    }
    while (items.next()) {
        loader.message(items.value);
    }
    loader.order_results();
    if (loader.error != Dsv41ChatError::none) {
        return refused(loader.error);
    }
    // An open reply is the request's last turn: before another turn it is the encoding's own use of wo_eos.
    const auto open = [](const Dsv41Turn &turn) { return turn.open; };
    if (std::any_of(loader.turns, loader.turns + loader.turn_count - 1, open)) {
        return refused(Dsv41ChatError::encoding_field);
    }
    request = {loader.turns, loader.turn_count, loader.ordered_images(), loader.image_count};
    return refused(loader.error);
}

namespace {

// Gives back, when it ends, what was taken from an arena while it lived.
struct Mark {
    explicit Mark(Dsv41Arena &arena_) : arena(arena_), used(arena_.used()) {}
    ~Mark() {
        arena.rewind(used);
    }
    Mark(const Mark &) = delete;
    Mark &operator=(const Mark &) = delete;

    Dsv41Arena &arena;
    size_t used;
};

// Python's truth of a JSON value as written; an absent field (nothing) is false.
bool truthy(std::string_view value) {
    if (value.empty()) {
        return false;
    }
    switch (json_kind(value)) {
        case JsonKind::null:
            return false;
        case JsonKind::boolean:
            return value == "true";
        case JsonKind::number:
            return value.substr(0, value.find_first_of("eE")).find_first_of("123456789") != std::string_view::npos;
        case JsonKind::string:
            return value.size() > 2;
        case JsonKind::array:
        case JsonKind::object:
            return JsonItems(value).next();
    }
    return false;
}

// Whether `text`, JSON that json_check took, writes an integer of more digits than Python's int reads from a
// text: json.loads raises on it.
bool long_integer(std::string_view text) {
    constexpr size_t python_digits = 4300;
    for (size_t at = 0; at < text.size();) {
        if (text[at] == '"') {
            at = json_scan::string(text, at).at;
            continue;
        }
        if (text[at] != '-' && (text[at] < '0' || text[at] > '9')) {
            ++at;
            continue;
        }
        const size_t end = json_scan::number(text, at).at;
        const std::string_view number = text.substr(at, end - at);
        if (number.find_first_of(".eE") == std::string_view::npos &&
            number.size() - (number[0] == '-') > python_digits) {
            return true;
        }
        at = end;
    }
    return false;
}

// Whether Python's json.loads may read a text that json_check refused with `checked` as an object or as a text:
// it reads NaN, Infinity, -Infinity and lone surrogates, and it nests deeper. Any other value it reads is no
// object, and the release's encoding treats that as it treats a text json.loads cannot read.
bool python_may_read(std::string_view text, const JsonChecked &checked) {
    const size_t first = json_scan::skip_space(text, 0);
    if (first == text.size() || (text[first] != '{' && text[first] != '"')) {
        return false;
    }
    if (checked.error == JsonError::too_deep || checked.error == JsonError::lone_surrogate) {
        return true;
    }
    const std::string_view rest = text.substr(checked.at);
    return rest.starts_with("NaN") || rest.starts_with("Infinity") || rest.starts_with("-Infinity");
}

// A member of an object: its key's text, and its value as written or nothing when a member before it has the key.
struct Member {
    std::string_view key, value;
};

struct Members {
    const Member *first;
    size_t count;
};

// A prompt being written to the caller's buffer.
struct Prompt : OnArena {
    char *data;
    size_t capacity;
    int json_depth;
    size_t size = 0;

    // The only store into the buffer. Nothing is written after a refusal.
    void put(std::string_view bytes) {
        if (error != Dsv41ChatError::none) {
            return;
        }
        if (bytes.size() > capacity - size) {
            refuse(Dsv41ChatError::prompt_full);
            return;
        }
        std::copy(bytes.begin(), bytes.end(), data + size);
        size += bytes.size();
    }

    void python_character(char c) {
        ::python_character(c, [&](std::string_view bytes) { put(bytes); });
    }

    void python_text(std::string_view plain_text) {
        ::python_text(plain_text, [&](std::string_view bytes) { put(bytes); });
    }

    // The text a string as written stands for: as it is, or with `python` as python_text writes it. A byte
    // written without an escape needs none in either.
    void text(std::string_view written, bool python) {
        size_t plain = 1;
        for (size_t at = 1; at + 1 < written.size(); ++at) {
            if (written[at] != '\\') {
                continue;
            }
            put(written.substr(plain, at - plain));
            const uint32_t code = json_escape(written, at);
            char bytes[4];
            if (python && code < 0x80) {
                python_character(char(code));
            } else {
                put({bytes, json_utf8(code, bytes)});
            }
            plain = at + 1;
        }
        put(written.substr(plain, written.size() - 1 - plain));
    }

    // Python's repr of the float a number as written reads as: the shortest digits that read back as it,
    // positional for exponents -4 to 15. A number no double holds is refused, where Python writes Infinity or 0.0.
    void python_float(std::string_view written) {
        double value = 0.0;
        if (std::from_chars(written.data(), written.data() + written.size(), value).ec != std::errc()) {
            refuse(Dsv41ChatError::number_range);
            return;
        }
        // The longest is -d.dddddddddddddddde-ddd, 24 bytes.
        char buffer[32];
        const char *end = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific).ptr;
        std::string_view digits(buffer, size_t(end - buffer));
        if (digits[0] == '-') {
            put("-");
            digits.remove_prefix(1);
        }
        const size_t e = digits.find('e');
        const std::string_view lead = digits.substr(0, 1);
        const std::string_view rest = e > 1 ? digits.substr(2, e - 2) : std::string_view();
        int exponent = 0;
        std::from_chars(digits.data() + e + 1 + (digits[e + 1] == '+'), end, exponent);
        if (exponent < -4 || exponent >= 16) {
            put(lead);
            put(rest.empty() ? "" : ".");
            put(rest);
            put(digits.substr(e));
            return;
        }
        constexpr std::string_view zeros = "0000000000000000";
        if (exponent < 0) {
            put("0.");
            put(zeros.substr(0, size_t(-exponent - 1)));
            put(lead);
            put(rest);
            return;
        }
        // The digits before the point, of which `lead` is one.
        const size_t whole = size_t(exponent) + 1;
        if (whole > rest.size()) {
            put(lead);
            put(rest);
            put(zeros.substr(0, whole - 1 - rest.size()));
            put(".0");
            return;
        }
        put(lead);
        put(rest.substr(0, whole - 1));
        put(".");
        put(rest.substr(whole - 1));
    }

    // An object's members as Python's dict holds them, on the arena: each key once, at its first place with its
    // last value. The index sorted by (key, place) finds a key's members in the time of a sort.
    Members members(std::string_view object) {
        const size_t count = item_count(object);
        if (count > UINT32_MAX) {
            refuse(Dsv41ChatError::arena_full);
        }
        if (count == 0 || error != Dsv41ChatError::none) {
            return {nullptr, 0};
        }
        Member *laid = take<Member>(count);
        uint32_t *order = take<uint32_t>(count);
        size_t filled = 0;
        for (JsonItems items(object); laid && order && filled < count && items.next(); ++filled) {
            laid[filled] = {decoded(items.key), items.value};
            order[filled] = uint32_t(filled);
        }
        if (error != Dsv41ChatError::none) {
            return {nullptr, 0};
        }
        std::sort(order, order + count, [&](uint32_t a, uint32_t b) {
            return laid[a].key != laid[b].key ? laid[a].key < laid[b].key : a < b;
        });
        for (size_t i = 0, next = 0; i < count; i = next) {
            for (next = i + 1; next < count && laid[order[next]].key == laid[order[i]].key; ++next) {
                laid[order[i]].value = laid[order[next]].value;
                laid[order[next]].value = {};
            }
        }
        return {laid, count};
    }

    // Python's json.dumps(value, ensure_ascii=False) of a JSON value as written: ", " and ": " between, a string's
    // bytes as they are, integers as written, other numbers as floats. It recurses as deep as the value nests,
    // which json_check bounded.
    void python_json(std::string_view value) {
        if (error != Dsv41ChatError::none) {
            return;
        }
        switch (json_kind(value)) {
            case JsonKind::null:
            case JsonKind::boolean:
                put(value);
                return;
            case JsonKind::number:
                if (value.find_first_of(".eE") != std::string_view::npos) {
                    python_float(value);
                } else {
                    put(value == "-0" ? "0" : value);
                }
                return;
            case JsonKind::string:
                put("\"");
                text(value, true);
                put("\"");
                return;
            case JsonKind::array: {
                put("[");
                bool first = true;
                for (JsonItems items(value); items.next(); first = false) {
                    put(first ? "" : ", ");
                    python_json(items.value);
                }
                put("]");
                return;
            }
            case JsonKind::object: {
                const Mark mark(arena);
                const Members all = members(value);
                put("{");
                bool first = true;
                for (size_t i = 0; i < all.count; ++i) {
                    if (all.first[i].value.empty()) {
                        continue;
                    }
                    key(all.first[i].key, first);
                    python_json(all.first[i].value);
                    first = false;
                }
                put("}");
                return;
            }
        }
    }

    // A member's key in an object being written, after a comma unless it is the first.
    void key(std::string_view name, bool first) {
        put(first ? "\"" : ", \"");
        python_text(name);
        put("\": ");
    }

    // A value the render writes as JSON; json.loads raises on an integer too long for Python's int.
    void python_value(std::string_view value) {
        if (long_integer(value)) {
            refuse(Dsv41ChatError::number_range);
        }
        python_json(value);
    }

    // The name the encoding writes for a tool (_split_tool_name, then _tool_name_for_encoding): `name`, or
    // "namespace::name" with a namespace, given (`spaced`) or as the name's own prefix; with `python` as json.dumps
    // writes it between the quotes. False when the two namespaces differ, when a piece still holds "::", and when
    // the namespace or the name is empty, which the release writes as "::name" and "namespace::".
    bool tool_name(std::string_view name, std::string_view ns, bool spaced, bool python) {
        const size_t split = name.find("::");
        if (split != std::string_view::npos) {
            if (spaced && ns != name.substr(0, split)) {
                return false;
            }
            ns = name.substr(0, split);
            spaced = true;
            name = name.substr(split + 2);
        }
        if (name.empty() || name.find("::") != std::string_view::npos) {
            return false;
        }
        if (spaced && (ns.empty() || ns.find("::") != std::string_view::npos)) {
            return false;
        }
        const auto write = [&](std::string_view piece) {
            if (python) {
                python_text(piece);
            } else {
                put(piece);
            }
        };
        if (spaced) {
            write(ns);
            put("::");
        }
        write(name);
        return true;
    }

    // One declaration's schema line (tools_from_openai_format, then to_json): its function object as python_json
    // writes it, without a namespace member, the name qualified by the namespace (the declaration's, else the
    // function's own), and the namespace's description, when it has one, before the function's.
    void tool(std::string_view declaration) {
        const Mark mark(arena);
        const std::string_view function =
            is(declaration, JsonKind::object) ? json_member(declaration, "function") : std::string_view();
        if (!is(function, JsonKind::object)) {
            refuse(Dsv41ChatError::tool_declaration);
            return;
        }
        const std::string_view outer = json_member(declaration, "namespace");
        const std::string_view ns = absent(outer) ? json_member(function, "namespace") : outer;
        const bool spaced = !absent(ns);
        const std::string_view ns_name = is(ns, JsonKind::object) ? json_member(ns, "name") : ns;
        const std::string_view ns_description =
            is(ns, JsonKind::object) ? json_member(ns, "description") : std::string_view();
        const std::string_view name = json_member(function, "name");
        const std::string_view own = json_member(function, "description");
        const bool merged = truthy(ns_description);
        if (!is(name, JsonKind::string) || (spaced && !is(ns_name, JsonKind::string)) ||
            (merged && !is(ns_description, JsonKind::string)) ||
            (merged && truthy(own) && !is(own, JsonKind::string))) {
            refuse(Dsv41ChatError::tool_declaration);
            return;
        }
        if (long_integer(function)) {
            refuse(Dsv41ChatError::number_range);
            return;
        }
        const auto description = [&] {
            put("\"");
            text(ns_description, true);
            put("\\n");
            text(truthy(own) ? own : std::string_view("\"\""), true);
            put("\"");
        };
        const Members all = members(function);
        put("{");
        bool first = true;
        for (size_t i = 0; i < all.count; ++i) {
            const Member &member = all.first[i];
            if (member.value.empty() || member.key == "namespace") {
                continue;
            }
            key(member.key, first);
            first = false;
            if (member.key == "name") {
                put("\"");
                if (!tool_name(decoded(name), spaced ? decoded(ns_name) : std::string_view(), spaced, true)) {
                    refuse(Dsv41ChatError::tool_declaration);
                }
                put("\"");
            } else if (merged && member.key == "description") {
                description();
            } else {
                python_json(member.value);
            }
        }
        if (merged && own.empty()) {
            key("description", false);
            description();
        }
        put("}");
    }

    void parameter(std::string_view name, std::string_view value) {
        const bool string = is(value, JsonKind::string);
        put("<｜DSML｜ parameter name=\"");
        put(name);
        put(string ? "\" string=\"true\">" : "\" string=\"false\">");
        if (string) {
            text(value, false);
        } else {
            python_json(value);
        }
        put("</｜DSML｜ parameter>");
    }

    // encode_arguments_to_dsml: the arguments' members as parameters, a string member as it is and any other as
    // python_json writes it. Arguments written as a JSON string are read, twice if they were written twice;
    // arguments that are no object then are the one parameter "arguments", as written. Where json.loads may read
    // what json_check refuses the call is refused: the release would write other parameters.
    void arguments(std::string_view written) {
        const Mark mark(arena);
        std::string_view value = written;
        for (int i = 0; i < 2 && is(value, JsonKind::string); ++i) {
            const std::string_view inner = decoded(value);
            const JsonChecked checked = json_check(inner, json_depth);
            if (checked.error != JsonError::none && python_may_read(inner, checked)) {
                refuse(Dsv41ChatError::tool_call);
            }
            if (checked.error != JsonError::none) {
                break;
            }
            value = json_value(inner, checked);
        }
        if (!is(value, JsonKind::object)) {
            if (!is(written, JsonKind::string) && long_integer(written)) {
                refuse(Dsv41ChatError::number_range);
            }
            parameter("arguments", written);
            return;
        }
        if (long_integer(value)) {
            refuse(Dsv41ChatError::number_range);
        }
        const Members all = members(value);
        bool first = true;
        for (size_t i = 0; i < all.count; ++i) {
            if (all.first[i].value.empty()) {
                continue;
            }
            put(first ? "" : "\n");
            first = false;
            parameter(all.first[i].key, all.first[i].value);
        }
    }

    void calls(const Dsv41Turn &turn) {
        put(calls_open);
        for (size_t c = 0; c < turn.call_count; ++c) {
            const Dsv41Call &call = turn.calls[c];
            put(c ? "\n" : "");
            put(invoke_open);
            // The name as it is, where a declaration's is written as JSON.
            if (!tool_name(call.name, call.ns, !call.ns.empty(), false)) {
                refuse(Dsv41ChatError::tool_call);
            }
            put(invoke_named);
            arguments(call.arguments);
            put("\n</｜DSML｜ invoke>");
        }
        put("\n</｜DSML｜ calls>");
    }

    // A call block's opening as calls() writes one, for the reply to go on from: to its first call's name, or with
    // `name`, a string as written, past that function's name line.
    void open_calls(std::string_view name) {
        put(calls_open);
        put(invoke_open);
        if (name.empty()) {
            return;
        }
        put(decoded(name));
        put(invoke_named);
    }

    void system(const Dsv41Turn &turn) {
        put(turn.content);
        if (turn.tool_count) {
            put("\n\n");
            put(tools_text_head);
            for (size_t t = 0; t < turn.tool_count; ++t) {
                put(t ? "\n" : "");
                tool(turn.tools[t]);
            }
            put(tools_text_tail);
        }
        if (truthy(turn.response_format)) {
            put("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
            python_value(turn.response_format);
        }
    }

    void user(const Dsv41Turn &turn) {
        put("<｜User｜>");
        for (size_t p = 0; p < turn.part_count; ++p) {
            const Dsv41Part &part = turn.parts[p];
            put(p ? "\n\n" : "");
            if (part.kind == Dsv41Part::Kind::tool_result) {
                put("<tool_result>");
                put(part.text);
                put("</tool_result>");
            } else if (part.kind == Dsv41Part::Kind::unsupported) {
                put("[Unsupported ");
                put(part.text);
                put("]");
            } else {
                put(part.text);
            }
        }
    }

    void assistant(const Dsv41Turn &turn, bool reasoning) {
        if (reasoning) {
            put(turn.reasoning);
            put("</think>");
        }
        put(turn.content);
        if (turn.call_count) {
            calls(turn);
        }
        if (!turn.open) {
            put(eos_text);
        }
    }
};

// The token a task ends its turn with; nothing for a task the encoding does not know.
std::string_view task_token(Dsv41Task task) {
    switch (task) {
        case Dsv41Task::action:
            return "<｜action｜>";
        case Dsv41Task::query:
            return "<｜query｜>";
        case Dsv41Task::authority:
            return "<｜authority｜>";
        case Dsv41Task::domain:
            return "<｜domain｜>";
        case Dsv41Task::title:
            return "<｜title｜>";
        case Dsv41Task::read_url:
            return "<｜read_url｜>";
        case Dsv41Task::none:
        case Dsv41Task::unknown:
            return {};
    }
    return {};
}

// A user turn, or a system message past the first: a reply follows it.
bool asks(const Dsv41Turn &turn, size_t index) {
    return turn.role == Dsv41Role::user || (turn.role == Dsv41Role::system && index > 0);
}

// Whether a reply's generation prompt ends the prompt: its last turn asks a reply and is no task's.
bool ends_prompted(const Dsv41Request &request, const Dsv41Template &variables) {
    if (request.turn_count == 0) {
        return false;
    }
    const size_t last = request.turn_count - 1;
    const Dsv41Turn &turn = request.turns[last];
    return turn.task == Dsv41Task::none && asks(turn, last) && variables.add_generation_prompt;
}

} // namespace

bool dsv41_chat_opens_object(const Dsv41Request &request, const Dsv41Template &variables) {
    return variables.opens_object && !variables.opens_calls && !variables.thinking && ends_prompted(request, variables);
}

namespace {

constexpr size_t no_fence = std::string_view::npos - 1;

// The end of the code fence's opening line that `content` holds from `from`; no_fence where what begins there is
// none; npos while the line has not ended.
size_t fence_end(std::string_view content, size_t from) {
    const std::string_view begun = content.substr(from);
    if (!dsv41_fence.starts_with(begun.substr(0, dsv41_fence.size()))) {
        return no_fence;
    }
    const size_t line = begun.size() < dsv41_fence.size() ? std::string_view::npos : begun.find('\n');
    return line == std::string_view::npos ? line : from + line + 1;
}

} // namespace

size_t dsv41_json_fence(std::string_view content, std::string_view openers) {
    const size_t at = content.find_first_not_of(" \t\r\n");
    if (at == std::string_view::npos) {
        return at;
    }
    const size_t first = fence_end(content, at);
    if (first != no_fence) {
        return first;
    }
    if (openers.find(content[at]) != std::string_view::npos || openers.empty()) {
        return 0;
    }
    for (size_t line = content.find('\n', at); line < content.size() - 1; line = content.find('\n', line + 1)) {
        const size_t fenced = fence_end(content, line + 1);
        if (fenced != no_fence) {
            return fenced;
        }
        if (openers.find(content[line + 1]) != std::string_view::npos) {
            return line + 1;
        }
    }
    return std::string_view::npos;
}

Dsv41FormRefusal dsv41_chat_lay_form(Dsv41Request &request, std::string_view form_field, std::string_view schema,
                                     Dsv41Arena &arena) {
    constexpr Dsv41FormRefusal none = {nullptr, {}, {}, false};
    if (!form_field.empty() && request.turns[request.turn_count - 1].open) {
        return {"form_on_open_reply",
                "a response_format, or a tool_choice that requires or names a tool, holds a reply from its first "
                "byte: not served on a last message with wo_eos",
                form_field, false};
    }
    if (schema.empty()) {
        return none;
    }
    const bool has_system = request.turns[0].role == Dsv41Role::system;
    if (has_system && truthy(request.turns[0].response_format)) {
        return {"schema_twice",
                "response_format gives a schema and the system message holds a response_format of its own",
                "response_format", false};
    }
    const size_t count = request.turn_count + (has_system ? 0 : 1);
    Dsv41Turn *turns = arena.take<Dsv41Turn>(count);
    if (!turns) {
        return {"invalid_messages", dsv41_chat_error_name(Dsv41ChatError::arena_full), "response_format", true};
    }
    std::copy_n(request.turns, request.turn_count, turns + (has_system ? 0 : 1));
    turns[0].role = Dsv41Role::system;
    turns[0].response_format = schema;
    request.turns = turns;
    request.turn_count = count;
    return none;
}

Dsv41Rendered dsv41_chat_render(const Dsv41Request &request, const Dsv41Template &variables,
                                const Dsv41ChatLimits &limits, Dsv41Arena &arena, char *prompt, size_t capacity) {
    if (variables.reasoning_effort < 1 || variables.reasoning_effort > 100) {
        return {Dsv41ChatError::effort, 0, 0};
    }
    const Mark mark(arena);
    Prompt out{{arena}, prompt, capacity, limits.json_depth};
    // The last turn of the user's (find_last_user_index); none is before the first turn. Tools anywhere keep every
    // turn's reasoning.
    size_t after_last_user = 0;
    bool has_tools = false;
    for (size_t i = 0; i < request.turn_count; ++i) {
        after_last_user = asks(request.turns[i], i) && !request.turns[i].no_text ? i + 1 : after_last_user;
        has_tools = has_tools || request.turns[i].tool_count;
    }
    const bool thinking = variables.thinking;
    const bool drop = variables.drop_thinking && !has_tools;
    const bool prompted = ends_prompted(request, variables); // The prompt ends with a generation prompt.
    out.put(bos_text);
    for (size_t i = 0; i < request.turn_count; ++i) {
        const Dsv41Turn &turn = request.turns[i];
        if (i == 0 && (thinking || turn.role == Dsv41Role::system)) {
            out.put("<｜System｜>");
        }
        if (i == 0 && thinking) {
            char effort[4];
            const char *end = std::to_chars(effort, effort + sizeof(effort), variables.reasoning_effort).ptr;
            out.put("Reasoning Effort: ");
            out.put({effort, size_t(end - effort)});
            out.put(" (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        }
        if (turn.role == Dsv41Role::system) {
            out.put(i ? "<｜System｜>" : "");
            out.system(turn);
        } else if (turn.role == Dsv41Role::user) {
            out.user(turn);
        } else if (turn.role == Dsv41Role::latest_reminder) {
            out.put("<｜latest_reminder｜>");
            out.put(turn.content);
        } else {
            // An open reply's prompt holds the reasoning's end: its reply would be read as reasoning.
            if (turn.open && thinking) {
                out.refuse(Dsv41ChatError::encoding_field);
            }
            // A reply to a task has no reasoning; one before the last turn of the user's has its dropped.
            const bool after_task = i > 0 && request.turns[i - 1].task != Dsv41Task::none;
            out.assistant(turn, thinking && !after_task && (!drop || i >= after_last_user));
        }
        // What opens the next turn: only before an assistant or latest_reminder turn, or after the last turn.
        const bool last = i + 1 == request.turn_count;
        if (!last && request.turns[i + 1].role != Dsv41Role::assistant &&
            request.turns[i + 1].role != Dsv41Role::latest_reminder) {
            continue;
        }
        if (turn.task == Dsv41Task::unknown) {
            out.refuse(Dsv41ChatError::unknown_task);
        } else if (turn.task != Dsv41Task::none) {
            if (turn.task == Dsv41Task::action) {
                out.put(thinking ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>");
            }
            out.put(task_token(turn.task));
        } else if (asks(turn, i) && (variables.add_generation_prompt || !last)) {
            out.put(thinking && (!drop || i + 1 >= after_last_user) ? "<｜Assistant｜><think>"
                                                                    : "<｜Assistant｜></think>");
        }
    }
    // The opening is a reply's own text: it stands where a reply without reasoning would begin.
    const size_t before = out.size;
    if (variables.opens_calls && (thinking || !prompted)) {
        out.refuse(Dsv41ChatError::opened_calls);
    }
    if (variables.opens_calls) {
        out.open_calls(variables.call_name);
    }
    if (dsv41_chat_opens_object(request, variables)) {
        out.put(dsv41_object_opening);
    }
    const bool whole = out.error == Dsv41ChatError::none;
    return {out.error, whole ? out.size : 0, whole ? out.size - before : 0};
}

const char *dsv41_reply_error_name(Dsv41ReplyError error) {
    constexpr const char *names[] = {
        "none",
        "no </think> ends the reasoning",
        "no end token ends the content",
        "a tool block whose tags do not follow each other on their lines",
        "a tool block that does not close",
        "a tool call without a name line, or with an empty name or namespace",
        "a tool call's parameter that is not in its form",
        "a tool call with two parameters of one name",
        "text between the tool block and the end token",
        "text after the end token",
        "a special token's text in the content or the reasoning",
        "more tool calls than the server takes",
        "the reply's calls are larger than the server's working memory",
    };
    return names[size_t(error)];
}

namespace {

// A text a walk forward over a reply stops at, with its next place: sought again only when the walk has passed
// it, so a walk costs each stop one pass over the reply.
struct Stop {
    std::string_view token;
    size_t found = 0;
    bool sought = false;

    // The first place of the token at or after `index`, or npos. `index` never moves back.
    size_t next(std::string_view text, size_t index) {
        if (!sought || (found != std::string_view::npos && found < index)) {
            found = text.find(token, index);
            sought = true;
        }
        return found;
    }
};

struct Read {
    std::string_view content;
    const Stop *stop; // What the content ends at; null: the reply's end.
};

// _read_until_stop: the text from `index` to the first of the stops (`second` may be null), `first` when both
// stand at one place, with `index` moved past that stop; without one, the rest of the reply.
Read read_until(std::string_view text, size_t &index, Stop *first, Stop *second) {
    size_t best = text.size();
    const Stop *matched = nullptr;
    for (Stop *stop : {first, second}) {
        const size_t at = stop ? stop->next(text, index) : std::string_view::npos;
        if (at != std::string_view::npos && at < best) {
            best = at;
            matched = stop;
        }
    }
    const std::string_view content = text.substr(index, best - index);
    index = matched ? best + matched->token.size() : text.size();
    return {content, matched};
}

// Python's `$` without MULTILINE: cuts `suffix` off `text` where it ends the text or stands before its final
// newline, and says whether it did.
bool cut_at_end(std::string_view &text, std::string_view suffix) {
    if (text.ends_with('\n') && text.substr(0, text.size() - 1).ends_with(suffix)) {
        text.remove_suffix(1);
    }
    if (!text.ends_with(suffix)) {
        return false;
    }
    text.remove_suffix(suffix.size());
    return true;
}

// ^\s*name="(.*?)">\n$ over the text after an invoke tag: the name. The white space is ASCII's, where Python's \s
// takes more.
bool invoke_name(std::string_view head, std::string_view &name) {
    constexpr std::string_view spaces = " \t\n\r\f\v";
    const size_t at = head.find_first_not_of(spaces);
    name = head.substr(at == std::string_view::npos ? head.size() : at);
    if (!name.starts_with("name=\"")) {
        return false;
    }
    name.remove_prefix(6);
    return cut_at_end(name, "\">\n");
}

// ^ name="(.*?)" string="(true|false)">(.*?)<$ over the text after a parameter tag: the shortest name, then all
// that follows its marker.
bool parameter_parts(std::string_view line, std::string_view &name, std::string_view &value, bool &string) {
    constexpr std::string_view is_string = "\" string=\"true\">", is_json = "\" string=\"false\">";
    if (!line.starts_with(" name=\"")) {
        return false;
    }
    line.remove_prefix(7);
    if (!cut_at_end(line, "<")) {
        return false;
    }
    const size_t at_string = line.find(is_string);
    const size_t at_json = line.find(is_json);
    if (at_string == at_json) {
        return false;
    }
    string = at_string < at_json;
    name = line.substr(0, std::min(at_string, at_json));
    value = line.substr(name.size() + (string ? is_string : is_json).size());
    return true;
}

// A text being written into `capacity` bytes at `data`, or only measured when `data` is null.
struct Text {
    char *data;
    size_t capacity;
    size_t size = 0;
    bool full = false; // A put did not fit: nothing is stored from then on.

    void put(std::string_view bytes) {
        if (full || bytes.size() > capacity - size) {
            full = true;
            return;
        }
        if (data) {
            std::copy(bytes.begin(), bytes.end(), data + size);
        }
        size += bytes.size();
    }

    // The text as Python's json.dumps writes it, with its quotes.
    void python_string(std::string_view plain_text) {
        put("\"");
        python_text(plain_text, [&](std::string_view bytes) { put(bytes); });
        put("\"");
    }
};

// A member of `value` where it is an object; nothing where it is none or holds no such member.
std::string_view member_of(std::string_view value, std::string_view key) {
    return is(value, JsonKind::object) ? json_member(value, key) : std::string_view();
}

// The properties a request's `tools` declare for the function `name`; nothing where they declare none.
std::string_view declared_properties(std::string_view tools, std::string_view name) {
    for (JsonItems declared(is(tools, JsonKind::array) ? tools : std::string_view("[]")); declared.next();) {
        const std::string_view function = member_of(declared.value, "function");
        const std::string_view written = member_of(function, "name");
        if (is(written, JsonKind::string) && json_string_is(written, name)) {
            return member_of(member_of(function, "parameters"), "properties");
        }
    }
    return {};
}

// Whether `value` is JSON. One nested past `depth` is not read through and counts as JSON.
bool is_json(std::string_view value, int depth) {
    const JsonError error = value.empty() ? JsonError::end_of_text : json_check(value, depth).error;
    return error == JsonError::none || error == JsonError::too_deep;
}

// Whether the JSON `value` is of the type a schema names as `type`, which is not "string".
bool of_type(std::string_view type, std::string_view value) {
    const JsonKind kind = json_kind(value);
    const bool whole = value.find_first_of(".eE") == std::string_view::npos;
    return (type == "\"number\"" && kind == JsonKind::number) ||
           (type == "\"integer\"" && kind == JsonKind::number && whole) ||
           (type == "\"boolean\"" && kind == JsonKind::boolean) || (type == "\"null\"" && kind == JsonKind::null) ||
           (type == "\"array\"" && kind == JsonKind::array) || (type == "\"object\"" && kind == JsonKind::object);
}

// The JSON value `text` is but for the white space around it; nothing where it is none, or one nested past `depth`.
std::string_view json_in(std::string_view text, int depth) {
    const JsonChecked checked = text.empty() ? JsonChecked{JsonError::end_of_text, 0} : json_check(text, depth);
    return checked.error == JsonError::none ? json_value(text, checked) : std::string_view();
}

// Whether the JSON `written` is what a parameter's `schema` asks: the schema names its types (a type, a list of
// types, or an anyOf whose every way names its own), "string" is none of them, and `written` is of one. A schema
// that names no type asks no retyping.
bool asked(std::string_view schema, std::string_view written) {
    bool string = false, fits = false;
    // Takes the types `type` names; false where it names none.
    const auto named = [&](std::string_view type) {
        const bool listed = is(type, JsonKind::array);
        for (JsonItems types(listed ? type : std::string_view("[]")); types.next();) {
            string = string || types.value == "\"string\"";
            fits = fits || of_type(types.value, written);
        }
        string = string || type == "\"string\"";
        fits = fits || of_type(type, written);
        return listed || is(type, JsonKind::string);
    };
    if (named(member_of(schema, "type"))) {
        return !string && fits;
    }
    const std::string_view ways = member_of(schema, "anyOf");
    bool all = is(ways, JsonKind::array);
    for (JsonItems way(all ? ways : std::string_view("[]")); way.next();) {
        all = named(member_of(way.value, "type")) && all;
    }
    return all && !string && fits;
}

// The JSON a parameter's `schema` asks, read out of a reply's `value`: the value where it is that JSON, and the
// content of a JSON string where that content is, as a model writes a boolean it was asked "as a string" (a string
// with no escape, whose content is its text). Nothing where the value holds none.
std::string_view retyped(std::string_view schema, std::string_view value, int depth) {
    const std::string_view written = json_in(value, depth);
    if (written.empty()) {
        return {};
    }
    if (asked(schema, written)) {
        return value;
    }
    const bool plain = is(written, JsonKind::string) && written.find('\\') == std::string_view::npos;
    const std::string_view content = plain ? json_in(written.substr(1, written.size() - 2), depth) : std::string_view();
    return !content.empty() && asked(schema, content) ? content : std::string_view();
}

// What a walk over a reply's calls lays: the calls, each call's arguments as the JSON object
// decode_dsml_to_arguments writes, one after another in one text, and the parameter names of the call being read.
// With null targets a walk only counts, for the exact takes of the walk that fills.
struct ReplyCalls {
    Dsv41Call *calls;
    size_t call_limit;
    std::string_view *names;
    size_t name_limit;
    Text arguments;
    std::string_view tools; // The request's declarations as written; empty: a reply is read as the release reads it.
    int json_depth;
    std::string_view properties; // Of the call being read: what its tool declares.
    size_t call_count = 0;
    size_t name_count = 0;   // Of the call being read.
    size_t most_names = 0;   // Of any call.
    size_t arguments_at = 0; // Where the arguments of the call being read begin.

    // _split_tool_name: a call of `name`, which may be "namespace::name".
    Dsv41ReplyError begin(std::string_view name) {
        const size_t split = name.find("::");
        const std::string_view ns = split == std::string_view::npos ? std::string_view() : name.substr(0, split);
        name = split == std::string_view::npos ? name : name.substr(split + 2);
        // The release takes an empty name and an empty namespace.
        if (name.empty() || name.find("::") != std::string_view::npos ||
            (split != std::string_view::npos && ns.empty())) {
            return Dsv41ReplyError::call_name;
        }
        if (call_count == call_limit) {
            return Dsv41ReplyError::too_many_calls;
        }
        if (calls) {
            calls[call_count] = {{}, name, ns, {}};
        }
        ++call_count;
        name_count = 0;
        arguments_at = arguments.size;
        arguments.put("{");
        properties = ns.empty() ? declared_properties(tools, name) : std::string_view();
        return Dsv41ReplyError::none;
    }

    // A parameter of the call being read: a string as JSON writes it, any other value as the reply wrote it. Under
    // a request's declarations the two flags a reply sets wrong are read right, so that the arguments are JSON of
    // the declared types: a string that is the JSON its declared type asks is that JSON, a JSON string that holds it
    // under either flag likewise (retyped), and a value flagged JSON that is none is the string it is.
    Dsv41ReplyError parameter(std::string_view name, std::string_view value, bool string) {
        if (names && name_count == name_limit) {
            return Dsv41ReplyError::arena_full;
        }
        if (names) {
            names[name_count] = name;
        }
        arguments.put(name_count++ ? ", " : "");
        arguments.python_string(name);
        arguments.put(": ");
        const bool declared = !tools.empty();
        const std::string_view typed =
            declared ? retyped(member_of(properties, name), value, json_depth) : std::string_view();
        if (!typed.empty()) {
            arguments.put(typed);
        } else if (!string && (!declared || is_json(value, json_depth))) {
            arguments.put(value);
        } else {
            arguments.python_string(value);
        }
        return Dsv41ReplyError::none;
    }

    // The call being read ends: its arguments close, and two parameters of one name refuse it.
    Dsv41ReplyError end() {
        arguments.put("}");
        most_names = std::max(most_names, name_count);
        if (!calls || !names || arguments.full) {
            return arguments.full ? Dsv41ReplyError::arena_full : Dsv41ReplyError::none;
        }
        calls[call_count - 1].arguments = {arguments.data + arguments_at, arguments.size - arguments_at};
        std::sort(names, names + name_count);
        const bool repeated = std::adjacent_find(names, names + name_count) != names + name_count;
        return repeated ? Dsv41ReplyError::repeated_parameter : Dsv41ReplyError::none;
    }
};

// parse_tool_calls: a reply's tool block from `index`, which is past the block's start and ends past its end.
// Stricter than the release, whose loop also ends where the reply does: a block cut short is no call.
Dsv41ReplyError walk_calls(std::string_view text, size_t &index, ReplyCalls &laid) {
    Stop invoke{"<｜DSML｜ invoke"}, block_end{"</｜DSML｜ calls>"}, invoke_end{"</｜DSML｜ invoke"};
    Stop parameter{"<｜DSML｜ parameter"}, parameter_end{"/｜DSML｜ parameter"};
    while (index < text.size()) {
        Read read = read_until(text, index, &invoke, &block_end);
        if (read.content != ">\n") {
            return Dsv41ReplyError::call_format;
        }
        if (read.stop == &block_end) {
            return Dsv41ReplyError::none;
        }
        if (!read.stop) {
            break;
        }
        read = read_until(text, index, &parameter, &invoke_end);
        std::string_view name;
        std::string_view value;
        bool string = false;
        Dsv41ReplyError error = invoke_name(read.content, name) ? laid.begin(name) : Dsv41ReplyError::call_name;
        while (error == Dsv41ReplyError::none && read.stop == &parameter) {
            read = read_until(text, index, &parameter_end, nullptr);
            if (!parameter_parts(read.content, name, value, string)) {
                return Dsv41ReplyError::parameter;
            }
            error = laid.parameter(name, value, string);
            read = read_until(text, index, &parameter, &invoke_end);
            if (read.content != ">\n") {
                return Dsv41ReplyError::parameter;
            }
        }
        error = error == Dsv41ReplyError::none ? laid.end() : error;
        if (error != Dsv41ReplyError::none) {
            return error;
        }
    }
    return Dsv41ReplyError::unclosed_calls;
}

} // namespace

Dsv41Reply dsv41_reply_parse(std::string_view text, bool thinking, std::string_view tools,
                             const Dsv41ChatLimits &limits, Dsv41Arena &arena) {
    const size_t mark = arena.used();
    const auto refused = [&](Dsv41ReplyError error) {
        arena.rewind(mark);
        return Dsv41Reply{error, {}, {}, nullptr, 0};
    };
    Stop think_end{"</think>"}, block{dsv41_calls_start}, end{eos_text};
    Dsv41Reply reply{};
    size_t index = 0;
    if (thinking) {
        const Read read = read_until(text, index, &think_end, &block);
        if (read.stop != &think_end) {
            return refused(Dsv41ReplyError::no_think_end);
        }
        reply.reasoning = read.content;
    }
    const Read read = read_until(text, index, &end, &block);
    if (!read.stop) {
        return refused(Dsv41ReplyError::no_end);
    }
    reply.content = read.content;
    if (read.stop == &block) {
        size_t counted = index;
        ReplyCalls count{nullptr, limits.calls, nullptr, 0, {nullptr, SIZE_MAX}, tools, limits.json_depth, {}};
        const Dsv41ReplyError malformed = walk_calls(text, counted, count);
        if (malformed != Dsv41ReplyError::none) {
            return refused(malformed);
        }
        // What stays, the calls and their arguments' text, then the working memory, which is given back.
        Dsv41Call *calls = arena.take<Dsv41Call>(count.call_count);
        char *arguments = arena.take<char>(count.arguments.size);
        const size_t kept = arena.used();
        std::string_view *names = arena.take<std::string_view>(count.most_names);
        if (count.call_count && (!calls || !arguments || (count.most_names && !names))) {
            return refused(Dsv41ReplyError::arena_full);
        }
        ReplyCalls fill{calls, count.call_count,  names, count.most_names, {arguments, count.arguments.size},
                        tools, limits.json_depth, {}};
        const Dsv41ReplyError error = count.call_count ? walk_calls(text, index, fill) : Dsv41ReplyError::none;
        if (error != Dsv41ReplyError::none) {
            return refused(error);
        }
        arena.rewind(kept);
        index = counted;
        reply.calls = calls;
        reply.call_count = count.call_count;
        if (!read_until(text, index, &end, nullptr).content.empty()) {
            return refused(Dsv41ReplyError::after_calls);
        }
    }
    if (index != text.size()) {
        return refused(Dsv41ReplyError::after_end);
    }
    for (const std::string_view token :
         {std::string_view(bos_text), std::string_view(eos_text), std::string_view("<think>"),
          std::string_view("</think>"), std::string_view(dsml)}) {
        if (reply.content.find(token) != std::string_view::npos ||
            reply.reasoning.find(token) != std::string_view::npos) {
            return refused(Dsv41ReplyError::special_token);
        }
    }
    return reply;
}

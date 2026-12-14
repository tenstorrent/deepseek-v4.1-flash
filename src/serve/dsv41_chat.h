// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/json_scan.h"

#include <cstddef>
#include <cstdint>
#include <new>
#include <string_view>
#include <vector>

// The chat template's variables.
struct Dsv41Template {
    bool thinking = true;      // thinking_mode "thinking"; false is "chat" (enable_thinking=false)
    int reasoning_effort = 75; // The budget, 1-100; dsv41_reasoning_effort maps the template's names.
    bool drop_thinking = true; // Reasoning before the last user turn is not rendered.
    bool add_generation_prompt = true;
    // The reply must call a tool: the prompt ends, behind its generation prompt, with a call block's opening as the
    // encoding writes one, to the first call's name, and the reply goes on from there.
    bool opens_calls = false;
    // With opens_calls, the one function the reply calls, a JSON string as written: the opening holds its name line.
    std::string_view call_name;
    // The reply must be a JSON object, with no call block in its stead: where its prompt ends with the generation
    // prompt of a reply without reasoning, the object's opening (dsv41_object_opening) ends it and the reply goes on
    // inside the object (dsv41_chat_opens_object). Any other prompt is rendered as without it.
    bool opens_object = false;
};

// The budget for the reasoning_effort name low, medium, high or max; 0, which the render refuses, for any other.
int dsv41_reasoning_effort(std::string_view name);

// The start of a reply's DSML call block.
inline constexpr std::string_view dsv41_calls_start = "\n\n<｜DSML｜ calls";

// A JSON object's opening as a prompt holds it (Dsv41Template's opens_object): the brace and a line end, one token of
// the release's tokenizer and the one a pretty-printed object begins with. The encoder parts a text behind a mark's
// line ends, so the prompt of the next turn, which holds the reply as its client sends it back, goes on from the same
// ids unless the reply went on with a further line end. Behind the brace alone it would not: the brace with a quote,
// with its closing brace and with a line end are tokens of their own.
inline constexpr std::string_view dsv41_object_opening = "{\n";

// A code fence's opening line, which a model begins a JSON reply with of itself where its prompt does not hold the
// object's opening: the fence and one of these behind it. A reply's form takes the line before its value
// (Dsv41GrammarAsk's format) and a server takes it out of the content (dsv41_json_fence).
inline constexpr std::string_view dsv41_fence = "```";
inline constexpr std::string_view dsv41_fence_lines[] = {"\n", "json\n"};

// The bytes at the start of a JSON reply's content that are no part of its value: a code fence's opening line and
// the white space before it; 0 where the content begins with no fence. npos: not yet told, the content so far being
// white space or a fence's line without its end.
// With `openers`, the bytes a value may begin with where its form takes text before it (dsv41_grammar_openers): a
// content that begins with neither an opener nor a fence is text to its first line that begins with one, and the
// bytes are that text and the fence's line. npos until such a line has come, whole where it is a fence's.
[[nodiscard]] size_t dsv41_json_fence(std::string_view content, std::string_view openers);

// A request's bounds, laid at startup. A request past one is refused by the bound's error.
struct Dsv41ChatLimits {
    size_t arena_bytes; // A request's turns, blocks and calls, its strings that were written with escapes, and the
                        // render's and the parse's working text: the request's bytes and 1 MB hold any of them.
    size_t messages;
    size_t tools;   // Declarations, a request.
    size_t calls;   // Tool calls, in all of a request's messages and in a reply.
    int json_depth; // Arrays and objects nested in a request's JSON.
    size_t images;  // Image blocks, a request; 0: image input is not served.
};

// Memory for one request, allocated once: what is taken from it lives until reset.
class Dsv41Arena {
  public:
    explicit Dsv41Arena(size_t bytes) : memory_(bytes) {}

    void reset() {
        used_ = 0;
    }
    size_t used() const {
        return used_;
    }
    // Gives back what was taken since used() was `mark`.
    void rewind(size_t mark) {
        used_ = mark;
    }
    // `count` values of T, or null when they do not fit.
    template<class T> T *take(size_t count) {
        const size_t begin = (used_ + alignof(T) - 1) / alignof(T) * alignof(T);
        if (begin > memory_.size() || count > (memory_.size() - begin) / sizeof(T)) {
            return nullptr;
        }
        used_ = begin + count * sizeof(T);
        return new (memory_.data() + begin) T[count]();
    }
    // The bytes not taken, to write into; keep() then takes the first `bytes` of them.
    char *rest(size_t &capacity) {
        capacity = memory_.size() - used_;
        return memory_.data() + used_;
    }
    void keep(size_t bytes) {
        used_ += bytes;
    }

  private:
    std::vector<char> memory_;
    size_t used_ = 0;
};

// Why a request or a reply is refused: a server answers with the name.
enum class Dsv41ChatError {
    none,
    json,         // The text is not JSON: Dsv41Loaded says what and where.
    not_messages, // `messages` is not an array of objects.
    no_messages,
    too_many_messages,
    field_type,     // A field of a message, a block or a call has a type the encoding does not take.
    encoding_field, // content_blocks, or wo_eos anywhere but as an open reply: the release's own message fields.
    unknown_role,
    unknown_task,
    image_input,     // An image block: image input is not served.
    image_token,     // The image placeholder written in a text.
    image_source,    // An image block with no source, or with one that is no text.
    too_many_images, // More image blocks than the server takes.
    tools_not_array,
    too_many_tools,
    tool_declaration, // A tool declaration the encoding cannot render.
    tool_call,        // A tool call without a function, a name it can render or arguments.
    too_many_calls,
    tool_choice,  // A tool_choice other than "auto": not served yet.
    effort,       // A reasoning effort outside 1 to 100.
    number_range, // A number in a tool declaration or in arguments that no double holds.
    arena_full,
    prompt_full, // The rendered prompt is longer than the caller's buffer.
    // A call block's opening (Dsv41Template's opens_calls) on a prompt with no generation prompt of a reply without
    // reasoning to stand behind: thinking, a task, or a last message that asks no reply.
    opened_calls,
};
const char *dsv41_chat_error_name(Dsv41ChatError error);

enum class Dsv41Role : uint8_t {
    system,
    user,
    assistant,
    latest_reminder,
};

// A quick-instruction task of the release's encoding; `unknown` is refused where the encoding would use it.
enum class Dsv41Task : uint8_t {
    none,
    action,
    query,
    authority,
    domain,
    title,
    read_url,
    unknown,
};

// The image placeholder as the release's encoding writes it: an image block's place in a prompt's text, one id of
// the tokenizer's.
inline constexpr std::string_view dsv41_chat_image_text = "<｜deepseek_image｜>";

// An image block's source as written (the release's _extract_image and load_image_bytes): base64 data, or a URL
// when it has none. The release reads data first.
struct Dsv41Image {
    std::string_view data, url;
};

// The images of a text the load joined of content blocks: `count` of the load's, from `first`, in the text's order.
struct Dsv41ImageRange {
    size_t first, count;
};

// A part of a user turn: a text, a tool's result, or a content block of a type the encoding names and skips. An
// image block is a text, the image placeholder, as the release's process_image_messages makes it.
struct Dsv41Part {
    enum class Kind : uint8_t {
        text,
        tool_result,
        unsupported,
    };
    Kind kind;
    std::string_view text; // The text, the result's content, or the unsupported block's type.
    std::string_view tool_use_id;
    Dsv41ImageRange images; // Its own image, or those in a result's content.
};

// A tool call of an assistant turn. `arguments` is JSON as the request wrote it, a string or any other value; in
// a parsed reply it is the JSON object the release's decode_dsml_to_arguments builds.
struct Dsv41Call {
    std::string_view id, name, ns, arguments;
};

// A turn of the prompt: a system, assistant or reminder message, or a user turn of the blocks of consecutive user
// and tool messages, as the release's merge_tool_messages forms it.
struct Dsv41Turn {
    Dsv41Role role;
    Dsv41Task task;
    // The content is blocks and none of them a text (a user turn of tool results, a system message of blocks of
    // other types): the release does not count it as a turn of the user's when it drops earlier reasoning.
    bool no_text;
    // An open reply (the release's wo_eos): an assistant turn with no end token after it, which the request's reply
    // continues. The request's last turn alone.
    bool open;
    std::string_view content, reasoning;
    const Dsv41Part *parts;
    size_t part_count;
    const Dsv41Call *calls;
    size_t call_count;
    const std::string_view *tools; // Declarations, each a JSON object as written.
    size_t tool_count;
    std::string_view response_format; // JSON as written; empty: none.
    Dsv41ImageRange images;           // Those in the content of a turn that is not the user's.
};

struct Dsv41Request {
    const Dsv41Turn *turns;
    size_t turn_count;
    // The image blocks in the prompt's order: the prompt's k-th image placeholder is the k-th's.
    const Dsv41Image *images;
    size_t image_count;
};

struct Dsv41Loaded {
    Dsv41ChatError error;
    JsonChecked json; // With the error json: what is wrong in `messages`, `tools` or `tool_choice`, and at which byte.
};

// Lays an OpenAI chat request on `arena` as the release's encoding takes it: `messages` and `tools` are the JSON of
// those two fields (`tools` empty when the request has none) and `tool_choice` that field's (empty: absent). The
// tools go where the release's chat template puts them: on the first message when it is a system message, else on
// an empty system message before it. A message of the role `developer` is a system message in every respect, where
// the release refuses the role. A message may also carry `tools` and `response_format` of its own (system),
// `reasoning_content` (or `reasoning`, vLLM's name of it), `tool_calls` with `arguments` as a JSON string or as an
// object, `tool_call_id`, `task`.
// A last message that is the assistant's may carry `wo_eos` true: an open reply. Refused where the release takes
// them: no messages, a tool_choice other than "auto", the encoding's own `content_blocks`, its
// `wo_eos` with any other value or on any other message, a `latest_reminder` without content, an empty namespace, and a
// number, boolean or object where the release writes Python's str() of it (content, reasoning, an id). An image
// block (`image_url`, or `image` with a source, a url or data) in any content list stands in its text as the image
// placeholder and is listed in the request's images; with limits.images 0 it is refused. The turns
// keep views of the three texts, which must outlive them. Allocates nothing.
[[nodiscard]] Dsv41Loaded dsv41_chat_load(std::string_view messages, std::string_view tools,
                                          std::string_view tool_choice, const Dsv41ChatLimits &limits,
                                          Dsv41Arena &arena, Dsv41Request &request);

// A refusal of a request's reply form by its messages, a 400. `code` null: none.
struct Dsv41FormRefusal {
    const char *code;
    std::string_view message, param; // `param`: the request's field the refusal is of.
    bool messages;                   // The messages' own refusal (their arena has no room), not the form's.
};

// Holds a loaded request to its reply's form as far as its messages go, before its prompt is rendered. A front and
// a server both call it: what a server refuses here, a front refuses by the same name before a state is made.
// `form_field` is the request's field that asks a form of every reply (dsv41_sampling_formed), `response_format` or
// `tool_choice`, and empty where none does. Such a form holds from the reply's first byte, and an open reply's
// first bytes are the prompt's: `form_on_open_reply`.
// `schema` is the request's response schema, empty with none. It is laid where the release's template has a system
// message's own response_format: on the first turn when it is a system turn, else on an empty system turn before
// it, as the load does with a request's tools; the turns keep a view of it. A system message whose own
// response_format the template renders (Python's truth of it, as dsv41_chat_render reads it) is `schema_twice`; one
// it does not render (null, false, 0, an empty string, list or object) gives way to the schema.
// Allocates nothing.
[[nodiscard]] Dsv41FormRefusal dsv41_chat_lay_form(Dsv41Request &request, std::string_view form_field,
                                                   std::string_view schema, Dsv41Arena &arena);

struct Dsv41Rendered {
    Dsv41ChatError error;
    size_t size; // The prompt's bytes; 0 with an error.
    // The prompt's last bytes that are a call block's opening (Dsv41Template's opens_calls): the first of the reply's
    // text, as its parse reads it. 0 with none. A JSON object's opening (opens_object) likewise: the first of the
    // reply's content.
    size_t opened;
};

// Whether the prompt of `request` ends with a JSON object's opening: the variables ask one (opens_object) and no call
// block's, the reply has no reasoning, and a generation prompt ends the prompt (its last turn asks a reply and is no
// task's). dsv41_chat_render lays the opening by this rule; a server that holds the reply to a form asks it of the
// request as the render takes it (behind dsv41_chat_lay_form), so that the form begins where the prompt ends.
[[nodiscard]] bool dsv41_chat_opens_object(const Dsv41Request &request, const Dsv41Template &variables);

// Writes the prompt of a loaded request to `prompt`, the release's encoding (encoding/encoding.py encode_messages,
// without context) byte for byte: tools as the DSML block on their system turn, each declaration as Python's
// json.dumps writes it, calls with their arguments as DSML parameters, results in their user turns, the thinking
// rules (reasoning before the last turn of the user's dropped unless a turn has tools), tasks, and the generation
// prompt after a last turn of the user's when add_generation_prompt. An open reply ends the prompt at its content,
// with no end token and no generation prompt after it. With the variables' opens_calls a call block's opening, which
// the encoding writes of a reply and never of a prompt, ends the prompt behind its generation prompt: refused
// (opened_calls) where no generation prompt of a reply without reasoning stands there. With their opens_object a
// JSON object's opening ends it there instead, and nothing where none stands there (dsv41_chat_opens_object).
// `arena` is the one the request lies on and
// `limits` the ones it was loaded under: working memory is taken past the request and given back. Refused where
// the release renders: an open reply with thinking, whose reply a server could not tell from reasoning
// (encoding_field), a number no double holds or an integer past Python's 4,300 digits (number_range), an empty
// tool name or namespace, a namespace that is no text or object with a name (tool_declaration, tool_call), and
// arguments in a JSON string that Python's json.loads may read and json_check does not (tool_call). Allocates
// nothing.
[[nodiscard]] Dsv41Rendered dsv41_chat_render(const Dsv41Request &request, const Dsv41Template &variables,
                                              const Dsv41ChatLimits &limits, Dsv41Arena &arena, char *prompt,
                                              size_t capacity);

// Why a reply is refused: it is not in the form the release's parse takes.
enum class Dsv41ReplyError {
    none,
    no_think_end,       // Thinking mode, and no </think> before the content or a tool block.
    no_end,             // Neither the end token nor a tool block ends the content.
    call_format,        // What stands between two tags of the tool block is not ">" and a newline.
    unclosed_calls,     // The tool block does not close: a reply cut short is no call.
    call_name,          // A call's name line is not in its form, or the name or its namespace is empty.
    parameter,          // A parameter is not in its form.
    repeated_parameter, // Two parameters of one call have one name.
    after_calls,        // Text between the tool block and the end token.
    after_end,          // Text after the end token.
    special_token,      // A special token's text in the content or the reasoning.
    too_many_calls,
    arena_full,
};
const char *dsv41_reply_error_name(Dsv41ReplyError error);

struct Dsv41Reply {
    Dsv41ReplyError error;
    std::string_view content, reasoning; // Views of the reply.
    const Dsv41Call *calls;              // Names and namespaces are views of the reply; no ids.
    size_t call_count;
};

// A reply's text parsed as the release's parse_message_from_completion_text: the reasoning (thinking mode) up to
// </think>, the content up to the end token or the tool block "\n\n<｜DSML｜ calls", the block's calls, each with
// its arguments as the JSON object text decode_dsml_to_arguments writes (a parameter that is no string stands in it
// as the reply wrote it: the text need not be JSON), then the end token or the reply's end. A reply is model output
// and may be cut anywhere: no index is taken past its end. The calls and their arguments' text are taken from
// `arena` past what it holds and stay, for the caller to rewind; with an error nothing stays. At most
// `limits.calls` calls. Stricter than the release: a tool block that does not close, an empty name or namespace,
// and white space before a call's name that is not ASCII's. Allocates nothing.
// `tools` is the request's tools array as written, or empty for the release's reading. Under it a parameter whose
// string flag the reply set wrong is read right, so that a call's arguments are JSON of its tool's declared types:
// one flagged a string whose declared type names no string and whose text is JSON of that type stands as that JSON
// (a number asked as "50" is 50), and one flagged JSON whose text is none stands as the string it is. Under either
// flag a text that is a JSON string, written with no escape, whose content is JSON of such a declared type stands
// as that content (a boolean written "true" with its quotes is true).
[[nodiscard]] Dsv41Reply dsv41_reply_parse(std::string_view text, bool thinking, std::string_view tools,
                                           const Dsv41ChatLimits &limits, Dsv41Arena &arena);

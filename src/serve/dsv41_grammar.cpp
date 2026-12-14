// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_grammar.h"

#include "serve/dsv41_chat.h"
#include "common/json_scan.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <stdexcept>

namespace {

using Error = Dsv41GrammarError;

constexpr const char *error_names[dsv41_grammar_errors] = {
    "none",
    "limits",
    "schema_json",
    "schema_bytes",
    "schema_depth",
    "schema_properties",
    "enum_values",
    "schema_not_supported",
    "schema_not_enforced",
    "schema_recursive",
    "name",
    "no_tools",
    "tool_not_declared",
    "grammar_states",
    "grammar_masks",
    "grammar_bytes",
    "dead_state",
    "lost_keyword",
    "opened",
};

constexpr uint8_t node_free = 1, node_ended = 2;
// The arrays and objects nested in a value of a call without strict that no schema closes, at most, and in a
// json_object reply's value past the depth it is held to as JSON.
constexpr size_t nested_levels = 16;

// A call block's texts as the release's encoding writes them and dsv41_reply_parse reads them, the DSML tag as its
// symbol.
constexpr std::string_view block_open = "\n\n<", block_calls = " calls>\n", block_close = "</\xFF calls>";
// What a preface before a call block does not take (Dsv41GrammarAsk's format): a JSON value's brackets, and the DSML
// tag anywhere but at the block's opening.
constexpr std::string_view preface_barred = "{[\xFF";
constexpr std::string_view invoke_open = "<\xFF invoke name=\"", invoke_named = "\">\n",
                           invoke_close = "</\xFF invoke>";
constexpr std::string_view parameter_open = "<\xFF parameter name=\"", parameter_named = "\" string=\"";
constexpr std::string_view parameter_string = "true\">", parameter_json = "false\">";
constexpr std::string_view parameter_tail = " parameter>", parameter_close = "</\xFF parameter>";
// The tag's own text: spelled by other tokens after a slash it would read as a tag's end.
constexpr std::string_view dsml_text = "\xEF\xBD\x9C"
                                       "DSML"
                                       "\xEF\xBD\x9C";

constexpr std::string_view served_keywords[] = {"type",  "properties", "required",   "additionalProperties",
                                                "items", "enum",       "const",      "anyOf",
                                                "$ref",  "$defs",      "definitions"};
constexpr std::string_view ignored_keywords[] = {"title", "description", "default",    "examples", "$schema",
                                                 "$id",   "$comment",    "deprecated", "readOnly", "writeOnly"};
static_assert(std::size(dsv41_unenforced_keywords) <= 32);

void store32(uint8_t *at, uint32_t value) {
    for (size_t i = 0; i < 4; ++i) {
        at[i] = uint8_t(value >> 8 * i);
    }
}

uint32_t load32(const uint8_t *at) {
    return uint32_t(at[0]) | uint32_t(at[1]) << 8 | uint32_t(at[2]) << 16 | uint32_t(at[3]) << 24;
}

std::string_view inner(std::string_view written) {
    return written.substr(1, written.size() - 2);
}

bool is(std::string_view value, JsonKind kind) {
    return !value.empty() && json_kind(value) == kind;
}

// Whether `text` is one JSON string as written, from its quote to its quote.
bool is_written_string(std::string_view text) {
    const JsonChecked checked = json_check(text, 0);
    return checked.error == JsonError::none && checked.at == text.size() && text[0] == '"';
}

size_t align64(size_t bytes) {
    return (bytes + 63) / 64 * 64;
}

} // namespace

const char *dsv41_grammar_error_name(Dsv41GrammarError error) {
    return size_t(error) < dsv41_grammar_errors ? error_names[size_t(error)] : error_names[0];
}

Dsv41GrammarVocab::Dsv41GrammarVocab(const Dsv41Tokenizer &tokenizer, int32_t end_token, int32_t think_end,
                                     int32_t dsml)
    : table_(tokenizer.size() * dsv41_piece_bytes), node_symbol_(1), node_child_(1), node_sibling_(1),
      node_token_(1, -1), token_next_(tokenizer.size(), -1), dsml_(dsml) {
    const size_t count = tokenizer.size();
    const auto token_of = [&](int32_t mark) { return mark >= 0 && size_t(mark) < count; };
    if (!token_of(end_token) || !token_of(think_end) || !token_of(dsml) || end_token == think_end ||
        end_token == dsml || think_end == dsml) {
        throw std::invalid_argument("the grammar's vocabulary: three marks that are three tokens of the tokenizer");
    }
    if (count == 0 || count % (dsv41_grammar_places * 8) != 0 ||
        count / dsv41_grammar_places / 8 > dsv41_mask_slice_bytes) {
        throw std::invalid_argument("the grammar's vocabulary: whole bytes of mask a place, within a slice");
    }
    std::vector<char> piece(1 << 16);
    std::vector<uint8_t> symbols;
    for (size_t token = 0; token < count; ++token) {
        symbols.clear();
        const int32_t id = int32_t(token);
        const Dsv41Decoded decoded = tokenizer.decode_to(id, piece.data(), piece.size(), false);
        if (decoded.error != Dsv41DecodeError::none) {
            throw std::invalid_argument("the grammar's vocabulary: a token the tokenizer does not decode");
        }
        const bool marked = id == end_token || id == think_end || id == dsml || decoded.size == 0;
        if (marked) {
            symbols.push_back(id == end_token   ? dsv41_symbol_end
                              : id == think_end ? dsv41_symbol_think_end
                              : id == dsml      ? dsv41_symbol_dsml
                                                : dsv41_symbol_mark);
        }
        for (size_t i = 0; !marked && i < decoded.size; ++i) {
            const uint8_t byte = uint8_t(piece[i]);
            symbols.push_back(byte == 0xC0 || byte == 0xC1 || byte >= 0xF5 ? dsv41_symbol_bad : byte);
        }
        const bool is_long = symbols.size() > dsv41_piece_symbols;
        const size_t kept = std::min(symbols.size(), dsv41_piece_symbols);
        uint8_t *line = &table_[token * dsv41_piece_bytes];
        line[0] = uint8_t(kept);
        line[1] = is_long;
        std::copy(symbols.end() - ptrdiff_t(kept), symbols.end(), line + 2);
        long_tokens_ += is_long;
        if (is_long) {
            long_token_.push_back(token);
            long_begin_.push_back(long_symbols_.size());
            long_symbols_.insert(long_symbols_.end(), symbols.begin(), symbols.end());
            continue;
        }
        uint32_t at = 0;
        for (const uint8_t symbol : symbols) {
            uint32_t child = node_child_[at];
            while (child != 0 && node_symbol_[child] != symbol) {
                child = node_sibling_[child];
            }
            if (child == 0) {
                child = uint32_t(node_symbol_.size());
                node_symbol_.push_back(symbol);
                node_child_.push_back(0);
                node_sibling_.push_back(node_child_[at]);
                node_token_.push_back(-1);
                node_child_[at] = child;
            }
            at = child;
        }
        token_next_[token] = node_token_[at];
        node_token_[at] = id;
    }
    long_begin_.push_back(long_symbols_.size());
}

Dsv41GrammarScratch::Dsv41GrammarScratch(const Dsv41GrammarLimits &limits, const Dsv41GrammarVocab &vocab)
    : limits_(limits) {
    if (limits.schema_bytes == 0 || limits.schema_bytes > (1u << 24) || limits.schema_depth == 0 ||
        limits.schema_depth > 64 || limits.schema_properties == 0 || limits.schema_properties > 4096 ||
        limits.enum_values == 0 || limits.enum_values > (1u << 16) || limits.any_depth > 12 ||
        limits.json_object_depth > 12 || limits.grammar_states < 2 || limits.grammar_states > 65535 ||
        limits.grammar_masks == 0 || limits.grammar_masks > 65535 ||
        limits.grammar_bytes < dsv41_grammar_header_bytes + 2 * (dsv41_row_bytes + dsv41_info_bytes)) {
        throw std::invalid_argument(
            "the grammar's limits: schema_bytes to 16 MB, schema_depth to 64, schema_properties to 4,096, "
            "enum_values to 65,536, any_depth and json_object_depth to 12, grammar_states of 2 to 65,535, "
            "grammar_masks to 65,535, grammar_bytes of two states at least");
    }
    const size_t nodes = 4 * limits.grammar_states + 1024;
    node_edge_.resize(nodes);
    node_flags_.resize(nodes);
    edges_.resize(6 * nodes);
    stamp_.resize(nodes);
    stack_.resize(nodes);
    gathered_.resize(nodes);
    items_.resize(8 * limits.grammar_states + nodes);
    set_begin_.resize(limits.grammar_states + 2);
    set_table_.resize(std::bit_ceil(2 * limits.grammar_states));
    text_.resize(8 * limits.schema_bytes + 64);
    mask_.resize(vocab.size() / 8);
    mask_hash_.resize(limits.grammar_masks);
    mask_table_.resize(std::bit_ceil(2 * limits.grammar_masks));
    walk_.resize(2 * (dsv41_piece_symbols * 256 + 256));
    open_refs_.resize(limits.schema_depth + 1);
    members_.resize(limits.schema_properties);
}

// One compile: the request's form as a graph of nodes whose edges take a range of symbols or none, then the graph's
// states by subsets, each state's row, and each state's mask by a walk of the vocabulary's trie.
struct Dsv41GrammarCompile {
    using Member = Dsv41GrammarScratch::Member;

    // A schema's keywords that shape its value.
    struct Shape {
        std::string_view type, properties, required, additional, items, values, constant, any_of, ref;
    };

    const Dsv41GrammarAsk &ask;
    const Dsv41GrammarVocab &vocab;
    Dsv41GrammarScratch &s;
    uint8_t *tables;
    size_t capacity;
    const Dsv41GrammarLimits &limits;
    Dsv41Compiled out{};
    std::string_view root; // The schema a reference is read in.
    const char *origin = nullptr;
    int32_t tool = -1;
    bool in_call = false;
    // In a call of a tool without strict: the call's syntax holds and of its schema what closes it (relaxed_invoke).
    bool relaxed = false;
    // In a json_object reply: past its depth a value's arrays and objects are their brackets, counted (nested).
    bool counted_past = false;
    // In a response schema's value under the ask's unordered: an object's members in any order (members).
    bool unordered = false;
    uint32_t open_invoke_at = 0; // The block's call whose parameters no schema holds (open_invoke); 0: none yet.
    size_t properties = 0, member_count = 0, open_refs = 0, stamp = 0;
    uint32_t states = 0, masks = 0;
    uint32_t past_opening = 0; // Where a call block goes on behind the opening its prompt holds (the ask's opened).

    Dsv41GrammarCompile(const Dsv41GrammarAsk &ask_, const Dsv41GrammarVocab &vocab_, Dsv41GrammarScratch &scratch,
                        uint8_t *tables_, size_t capacity_)
        : ask(ask_), vocab(vocab_), s(scratch), tables(tables_), capacity(capacity_), limits(scratch.limits_) {
        out.tool = -1;
    }

    bool failed() const {
        return out.error != Error::none;
    }

    uint32_t fail(Error error, std::string_view keyword = {}, const char *where = nullptr) {
        if (!failed()) {
            out.error = error;
            out.keyword = keyword;
            out.tool = tool;
            out.at = where && origin ? size_t(where - origin) : 0;
        }
        return 0;
    }

    // The graph.

    uint32_t node(uint8_t flags = 0) {
        if (failed() || s.nodes_ == s.node_edge_.size()) {
            return fail(Error::grammar_states);
        }
        s.node_edge_[s.nodes_] = 0;
        s.node_flags_[s.nodes_] = flags;
        return uint32_t(s.nodes_++);
    }

    // An edge to no node is no edge: the symbols are not taken.
    void edge(uint32_t from, uint8_t low, uint8_t high, uint32_t to, bool empty = false) {
        if (failed() || from == 0 || to == 0) {
            return;
        }
        if (s.edge_count_ == s.edges_.size()) {
            fail(Error::grammar_states);
            return;
        }
        s.edges_[s.edge_count_] = {to, s.node_edge_[from], low, high, empty};
        s.node_edge_[from] = uint32_t(s.edge_count_++);
    }

    void way(uint32_t from, uint32_t to) {
        edge(from, 0, 0, to, true);
    }

    // A node's edges from its next node by symbol, runs of one target as one edge.
    void lay(uint32_t from, const uint32_t *next) {
        for (size_t low = 0; low < 256;) {
            size_t high = low;
            while (high + 1 < 256 && next[high + 1] == next[low]) {
                ++high;
            }
            edge(from, uint8_t(low), uint8_t(high), next[low]);
            low = high + 1;
        }
    }

    uint32_t lit(std::string_view bytes, uint32_t next) {
        for (size_t i = bytes.size(); i-- != 0;) {
            const uint32_t at = node();
            edge(at, uint8_t(bytes[i]), uint8_t(bytes[i]), next);
            next = at;
        }
        return next;
    }

    uint32_t either(std::initializer_list<uint32_t> ways) {
        const uint32_t at = node();
        for (const uint32_t to : ways) {
            way(at, to);
        }
        return at;
    }

    // The node an edge of `from` takes `symbol` to; 0 with none.
    uint32_t taken(uint32_t from, uint8_t symbol) {
        uint32_t to = 0;
        for (uint32_t e = s.node_edge_[from]; e != 0; e = s.edges_[e].next) {
            const auto &edge = s.edges_[e];
            to = !edge.empty && edge.low <= symbol && symbol <= edge.high ? edge.to : to;
        }
        return to;
    }

    // Where a form goes on behind `opening`, which its prompt holds (the ask's opened), from the node that begins
    // it. An opening the form does not begin with is the caller's fault.
    uint32_t behind(uint32_t at, std::string_view opening) {
        for (size_t i = 0; i < opening.size() && !failed(); ++i) {
            at = taken(at, uint8_t(opening[i]));
        }
        return at != 0 ? at : fail(Error::opened);
    }

    // JSON's values.

    // A string. In a call block it never holds the DSML tag's own text after a slash, which the block's parse
    // would take for a tag's end: the bytes of the tag's first character and a D are not taken there.
    uint32_t json_string(uint32_t next) {
        const uint32_t open = node(), body = node(), escape = node(), one = node(), two = node(), three = node();
        const uint32_t e0 = node(), ed = node(), f0 = node(), f4 = node();
        const uint32_t slash = in_call ? node() : body, bar1 = in_call ? node() : two;
        const uint32_t bar2 = in_call ? node() : one, barred = in_call ? node() : body;
        uint32_t hex[5] = {node(), node(), node(), node(), body};
        edge(open, '"', '"', body);
        uint32_t to[256] = {};
        std::fill(to + 0x20, to + 0x80, body);
        to[uint8_t('"')] = next;
        to[uint8_t('\\')] = escape;
        to[uint8_t('/')] = slash;
        std::fill(to + 0xC2, to + 0xE0, one);
        to[0xE0] = e0;
        std::fill(to + 0xE1, to + 0xF0, two);
        to[0xED] = ed;
        to[0xF0] = f0;
        std::fill(to + 0xF1, to + 0xF4, three);
        to[0xF4] = f4;
        lay(body, to);
        if (in_call) {
            const uint8_t first = uint8_t(dsml_text[0]);
            to[first] = bar1;
            lay(slash, to);
            to[first] = two;
            to[uint8_t(dsml_text[3])] = 0;
            lay(barred, to);
        }
        for (const char plain : std::string_view("\"\\bfnrt")) {
            edge(escape, uint8_t(plain), uint8_t(plain), body);
        }
        edge(escape, '/', '/', slash);
        edge(escape, 'u', 'u', hex[0]);
        for (size_t i = 0; i < 4; ++i) {
            edge(hex[i], '0', '9', hex[i + 1]);
            edge(hex[i], 'a', 'f', hex[i + 1]);
            edge(hex[i], 'A', 'F', hex[i + 1]);
        }
        edge(one, 0x80, 0xBF, body);
        edge(two, 0x80, 0xBF, one);
        edge(three, 0x80, 0xBF, two);
        edge(e0, 0xA0, 0xBF, one);
        edge(ed, 0x80, 0x9F, one);
        edge(f0, 0x90, 0xBF, two);
        edge(f4, 0x80, 0x8F, two);
        if (in_call) {
            const uint8_t second = uint8_t(dsml_text[1]), third = uint8_t(dsml_text[2]);
            edge(bar1, 0x80, uint8_t(second - 1), one);
            edge(bar1, second, second, bar2);
            edge(bar1, uint8_t(second + 1), 0xBF, one);
            edge(bar2, 0x80, uint8_t(third - 1), body);
            edge(bar2, third, third, barred);
            edge(bar2, uint8_t(third + 1), 0xBF, body);
        }
        return open;
    }

    uint32_t json_number(uint32_t next, bool integer) {
        const uint32_t sign = node(), lead = node(), zero = node(), digits = node();
        edge(sign, '-', '-', lead);
        for (const uint32_t at : {sign, lead}) {
            edge(at, '0', '0', zero);
            edge(at, '1', '9', digits);
        }
        edge(digits, '0', '9', digits);
        way(zero, next);
        way(digits, next);
        if (integer) {
            return sign;
        }
        const uint32_t point = node(), fraction = node(), power = node(), power_sign = node(), power_digits = node();
        edge(zero, '.', '.', point);
        edge(digits, '.', '.', point);
        edge(point, '0', '9', fraction);
        edge(fraction, '0', '9', fraction);
        way(fraction, next);
        for (const uint32_t at : {zero, digits, fraction}) {
            edge(at, 'e', 'e', power);
            edge(at, 'E', 'E', power);
        }
        edge(power, '+', '+', power_sign);
        edge(power, '-', '-', power_sign);
        for (const uint32_t at : {power, power_sign, power_digits}) {
            edge(at, '0', '9', power_digits);
        }
        way(power_digits, next);
        return sign;
    }

    // The white space of a JSON value, in one place: any run of JSON's own (RFC 8259: space, tab, line feed, carriage
    // return) goes on at `at`. It lies where a JSON text takes it: around a comma and a colon, behind an opening
    // bracket, before a closing one, and around a reply's whole value. A pretty-printed value is taken as a compact
    // one is, in a reply's content and in a call block's JSON.
    void spaced(uint32_t at) {
        edge(at, '\t', '\n', at);
        edge(at, '\r', '\r', at);
        edge(at, ' ', ' ', at);
    }

    // A comma or a colon (`mark`) and the white space around it.
    uint32_t parted(char mark, uint32_t next) {
        const uint32_t at = node(), marked = either({next});
        edge(at, uint8_t(mark), uint8_t(mark), marked);
        spaced(at);
        spaced(marked);
        return at;
    }

    // Items between brackets: none, or `item`s parted by a comma, the last going on to `more`, which this lays.
    uint32_t listed(char open, char close, uint32_t item, uint32_t more, uint32_t next) {
        const uint32_t opened = node(), first = either({item});
        edge(opened, uint8_t(open), uint8_t(open), first);
        for (const uint32_t at : {first, more}) {
            spaced(at);
            edge(at, uint8_t(close), uint8_t(close), next);
        }
        way(more, parted(',', item));
        return opened;
    }

    // Any value, arrays and objects nested `depth` deep in it at most. In a call without strict the form holds no
    // value's nesting: its arrays and objects are their brackets, counted (nested).
    uint32_t any_value(size_t depth, uint32_t next) {
        const uint32_t at = either(
            {json_string(next), json_number(next, false), lit("true", next), lit("false", next), lit("null", next)});
        if (relaxed) {
            way(at, nested("[{", next));
            return at;
        }
        if (depth == 0 && counted_past) {
            way(at, nested("[{", next));
        }
        if (depth != 0) {
            way(at, any_array(depth - 1, next));
            way(at, any_object(depth - 1, next));
        }
        return at;
    }

    // An array or an object of a call without strict that no schema closes, or of a json_object reply past its depth,
    // from one of the brackets `opens`: its brackets counted nested_levels deep and not matched by their kind. In a
    // level JSON's values come, a string, a number, true, false, null or a bracket's level, with a comma or a colon
    // between two: an array's items and an object's members are not told apart. A level costs its scalars' states,
    // where a level of a value held as JSON doubles the value's.
    uint32_t nested(std::string_view opens, uint32_t next) {
        // A level behind its bracket, behind a comma or a colon, and behind a value.
        struct Level {
            uint32_t first, wants, after;
        };
        Level level[nested_levels];
        for (Level &at : level) {
            at = {node(), node(), node()};
        }
        for (size_t i = 0; i < nested_levels; ++i) {
            const Level at = level[i];
            const uint32_t outer = i == 0 ? next : level[i - 1].after;
            const uint32_t inner = i + 1 < nested_levels ? level[i + 1].first : 0u;
            const uint32_t item = either({json_string(at.after), json_number(at.after, false), lit("true", at.after),
                                          lit("false", at.after), lit("null", at.after)});
            for (const char open : std::string_view("[{")) {
                edge(item, uint8_t(open), uint8_t(open), inner);
            }
            for (const char close : std::string_view("]}")) {
                edge(at.first, uint8_t(close), uint8_t(close), outer);
                edge(at.after, uint8_t(close), uint8_t(close), outer);
            }
            for (const char mark : std::string_view(",:")) {
                edge(at.after, uint8_t(mark), uint8_t(mark), at.wants);
            }
            for (const uint32_t place : {at.first, at.wants, at.after}) {
                spaced(place);
            }
            way(at.first, item);
            way(at.wants, item);
        }
        const uint32_t opened = node();
        for (const char open : opens) {
            edge(opened, uint8_t(open), uint8_t(open), level[0].first);
        }
        return opened;
    }

    uint32_t any_array(size_t depth, uint32_t next) {
        if (relaxed) {
            return nested("[", next);
        }
        const uint32_t more = node();
        return listed('[', ']', any_value(depth, more), more, next);
    }

    uint32_t any_object(size_t depth, uint32_t next) {
        if (relaxed) {
            return nested("{", next);
        }
        const uint32_t more = node();
        return listed('{', '}', json_string(parted(':', any_value(depth, more))), more, next);
    }

    // A string parameter's text in a call block, to its closing tag: anything but the DSML tag before that, and
    // not the tag's own text spelled after a slash (json_string).
    uint32_t raw_text(uint32_t next) {
        const uint32_t body = node(), less = node(), closing = node(), slash = node();
        const uint32_t bar1 = node(), bar2 = node(), barred = node();
        const uint32_t tail = lit(parameter_tail, next);
        for (const uint32_t at : {body, less, closing, slash, bar1, bar2, barred}) {
            uint32_t to[256] = {};
            std::fill(to, to + 0xF5, body);
            to[0xC0] = to[0xC1] = 0;
            to[uint8_t('<')] = less;
            to[uint8_t('/')] = at == less ? closing : slash;
            if (at == closing) {
                to[dsv41_symbol_dsml] = tail;
            }
            if (at == closing || at == slash) {
                to[uint8_t(dsml_text[0])] = bar1;
            }
            if (at == bar1) {
                to[uint8_t(dsml_text[1])] = bar2;
            }
            if (at == bar2) {
                to[uint8_t(dsml_text[2])] = barred;
            }
            if (at == barred) {
                to[uint8_t(dsml_text[3])] = 0;
            }
            lay(at, to);
        }
        return body;
    }

    // A request's texts.

    // The bytes a JSON string as written stands for, in the scratch's text from `from` on.
    std::string_view decoded(std::string_view written, size_t from = 0) {
        if (written.size() > limits.schema_bytes) {
            fail(Error::schema_bytes, {}, written.data());
            return {};
        }
        char *room = (char *)s.text_.data() + from;
        return {room, ::json_string(written, room)};
    }

    bool same_string(std::string_view written, std::string_view other) {
        if (written.find('\\') == std::string_view::npos && other.find('\\') == std::string_view::npos) {
            return inner(written) == inner(other);
        }
        const std::string_view first = decoded(written);
        return !failed() && first == decoded(other, limits.schema_bytes);
    }

    // A string's nodes as json.dumps writes it without ensure_ascii, from the string as a request wrote it.
    uint32_t json_literal(std::string_view written, uint32_t next) {
        constexpr std::string_view short_escapes = "\"\\\b\f\n\r\t", short_names = "\"\\bfnrt",
                                   hex = "0123456789abcdef";
        const std::string_view plain = decoded(written);
        if (failed()) {
            return 0;
        }
        char *text = (char *)s.text_.data() + limits.schema_bytes;
        size_t size = 0;
        text[size++] = '"';
        for (const char c : plain) {
            const size_t named = short_escapes.find(c);
            if (named != std::string_view::npos) {
                text[size++] = '\\';
                text[size++] = short_names[named];
            } else if (uint8_t(c) < 0x20) {
                for (const char escape : {'\\', 'u', '0', '0', hex[uint8_t(c) >> 4], hex[uint8_t(c) & 15]}) {
                    text[size++] = escape;
                }
            } else {
                text[size++] = c;
            }
        }
        text[size++] = '"';
        return lit({text, size}, next);
    }

    // A tool's or a parameter's name as a call block's tag holds it: the string's bytes as they are.
    uint32_t tag_name(std::string_view written, uint32_t next) {
        const std::string_view name = decoded(written);
        const bool held = !name.empty() && name.find(dsml_text.substr(0, 3)) == std::string_view::npos &&
                          std::none_of(name.begin(), name.end(), [](char c) {
                              return uint8_t(c) < 0x20 || c == '"' || c == '<' || c == '>' || uint8_t(c) == 0xC0 ||
                                     uint8_t(c) == 0xC1 || uint8_t(c) >= 0xF5;
                          });
        if (failed() || !held) {
            return fail(Error::name, {}, written.data());
        }
        return lit(name, next);
    }

    // A schema.

    // Reads a schema's keywords: the ones that shape its value into `shape`, the ones not enforced counted, any
    // other but an ignored one refused by its name.
    bool read(std::string_view schema, Shape &shape) {
        for (JsonItems members(schema); !failed() && members.next();) {
            const std::string_view key = inner(members.key), value = members.value;
            const auto place = std::find(std::begin(served_keywords), std::end(served_keywords), key);
            const auto loose =
                std::find(std::begin(dsv41_unenforced_keywords), std::end(dsv41_unenforced_keywords), key);
            if (loose != std::end(dsv41_unenforced_keywords)) {
                out.unenforced |= 1u << (loose - std::begin(dsv41_unenforced_keywords));
                if (ask.strict && tool < 0) {
                    fail(Error::schema_not_enforced, key, key.data());
                }
                continue;
            }
            if (place == std::end(served_keywords)) {
                if (std::find(std::begin(ignored_keywords), std::end(ignored_keywords), key) ==
                    std::end(ignored_keywords)) {
                    fail(Error::schema_not_supported, key, key.data());
                }
                continue;
            }
            constexpr JsonKind kinds[] = {JsonKind::string, JsonKind::object, JsonKind::array, JsonKind::boolean,
                                          JsonKind::object, JsonKind::array,  JsonKind::null,  JsonKind::array,
                                          JsonKind::string, JsonKind::object, JsonKind::object};
            std::string_view *const fields[] = {&shape.type,  &shape.properties, &shape.required, &shape.additional,
                                                &shape.items, &shape.values,     &shape.constant, &shape.any_of,
                                                &shape.ref,   nullptr,           nullptr};
            const size_t index = size_t(place - std::begin(served_keywords));
            const bool any_kind = key == "const" || (key == "type" && is(value, JsonKind::array)) ||
                                  (key == "additionalProperties" && is(value, JsonKind::object));
            if (!any_kind && !is(value, kinds[index])) {
                fail(Error::schema_json, key, value.data());
            }
            if (fields[index]) {
                *fields[index] = value;
            }
        }
        return !failed();
    }

    // The schema a reference names: one of the root's definitions, which the value being compiled does not lie in.
    std::string_view referred(std::string_view ref) {
        const std::string_view path = decoded(ref);
        for (const std::string_view home : {std::string_view("$defs"), std::string_view("definitions")}) {
            const std::string_view lead = path.substr(0, std::min(path.size(), home.size() + 3));
            if (failed() || lead.size() != home.size() + 3 || lead.substr(0, 2) != "#/" ||
                lead.substr(2, home.size()) != home || lead.back() != '/') {
                continue;
            }
            const std::string_view name = path.substr(lead.size());
            const std::string_view definitions = root.empty() ? root : json_member(root, home);
            if (name.find_first_of("/~") != std::string_view::npos || !is(definitions, JsonKind::object)) {
                break;
            }
            std::string_view found;
            for (JsonItems members(definitions); members.next();) {
                const std::string_view key = members.key;
                const bool same = key.find('\\') == std::string_view::npos ? inner(key) == name
                                                                           : decoded(key, limits.schema_bytes) == name;
                found = same ? members.value : found;
            }
            if (found.empty() || failed()) {
                break;
            }
            return found;
        }
        fail(path == "#" ? Error::schema_recursive : Error::schema_not_supported, "$ref", ref.data());
        return {};
    }

    // The declared properties of a schema onto the scratch's members, in order, each marked required or not.
    // Their count; they are given back by the caller.
    size_t declared(const Shape &shape) {
        const size_t first = member_count;
        for (JsonItems members(shape.properties.empty() ? std::string_view("{}") : shape.properties);
             !failed() && members.next();) {
            if (properties == limits.schema_properties) {
                fail(Error::schema_properties, {}, members.key.data());
                break;
            }
            for (size_t i = first; i < member_count; ++i) {
                if (same_string(s.members_[i].key, members.key)) {
                    fail(Error::name, {}, members.key.data());
                }
            }
            ++properties;
            s.members_[member_count++] = {members.key, members.value, false};
        }
        size_t required = 0;
        for (JsonItems names(shape.required.empty() ? std::string_view("[]") : shape.required);
             !failed() && names.next();) {
            bool found = false;
            for (size_t i = first; is(names.value, JsonKind::string) && i < member_count; ++i) {
                found = found || same_string(s.members_[i].key, names.value);
                s.members_[i].required = s.members_[i].required || found;
                if (found) {
                    break;
                }
            }
            // A required name twice, or one that is no property: more names than properties ends it.
            if (!found || ++required > member_count - first) {
                fail(Error::schema_not_supported, "required", names.value.data());
            }
        }
        return member_count - first;
    }

    // Whether a schema says its object takes properties beyond the declared ones.
    static bool takes_more(const Shape &shape) {
        return !shape.additional.empty() && shape.additional != "false";
    }

    // An object of a schema: its declared properties in their order, one that is not required left out or not.
    uint32_t object(const Shape &shape, size_t depth, uint32_t next) {
        const size_t first = member_count, count = declared(shape);
        if (count == 0 && shape.additional != "false") {
            return any_object(limits.any_depth, next);
        }
        if (relaxed) {
            return relaxed_object(shape, first, count, depth, next);
        }
        out.closed += takes_more(shape);
        if (unordered) {
            return members(first, count, depth, next);
        }
        // After property i with one written before it or none: the next property, or the end.
        uint32_t after_some = node(), after_none = after_some;
        edge(after_some, '}', '}', next);
        spaced(after_some);
        for (size_t i = count; i-- != 0 && !failed();) {
            const Member member = s.members_[first + i];
            const uint32_t held = value(member.value, depth + 1, after_some, false);
            const uint32_t written = json_literal(member.key, parted(':', held));
            const uint32_t some = node(), none = node();
            way(some, parted(',', written));
            way(none, written);
            if (!member.required) {
                way(some, after_some);
                way(none, after_none);
            }
            after_some = some;
            after_none = none;
        }
        member_count = first;
        const uint32_t open = node(), opened = either({after_none});
        edge(open, '{', '{', opened);
        spaced(opened);
        return open;
    }

    // An object of a call without strict whose schema closes it: its declared members in any order, each value
    // held. A member twice and a required one left out are not held. One the schema does not close is any object
    // (any_object): a member of any key would take a declared key's value too.
    uint32_t relaxed_object(const Shape &shape, size_t first, size_t count, size_t depth, uint32_t next) {
        if (shape.additional != "false") {
            member_count = first;
            return any_object(limits.any_depth, next);
        }
        return members(first, count, depth, next);
    }

    // An object's declared members in any order, each value held. A member twice and a required one left out are
    // not held.
    uint32_t members(size_t first, size_t count, size_t depth, uint32_t next) {
        const uint32_t more = node(), member = node();
        for (size_t i = 0; i < count && !failed(); ++i) {
            const Member one = s.members_[first + i];
            way(member, json_literal(one.key, parted(':', held(one.value, depth + 1, more, false))));
        }
        member_count = first;
        return listed('{', '}', member, more, next);
    }

    uint32_t array(const Shape &shape, size_t depth, uint32_t next) {
        const uint32_t more = node();
        const uint32_t item =
            shape.items.empty() ? any_value(limits.any_depth, more) : held(shape.items, depth + 1, more, false);
        return listed('[', ']', item, more, next);
    }

    // A value of one type of a schema. In a parameter (`tag`) it begins past the tag's `string="`: a string is the
    // tag's text, any other value JSON, each to the closing tag.
    uint32_t typed(const Shape &shape, std::string_view type, size_t depth, uint32_t next, bool tag) {
        if (tag && type == "string") {
            return lit(parameter_string, raw_text(next));
        }
        const uint32_t end = tag ? lit(parameter_close, next) : next;
        const uint32_t body = type == "string"    ? json_string(end)
                              : type == "integer" ? json_number(end, true)
                              : type == "number"  ? json_number(end, false)
                              : type == "boolean" ? either({lit("true", end), lit("false", end)})
                              : type == "null"    ? lit("null", end)
                              : type == "array"   ? array(shape, depth, end)
                              : type == "object"  ? object(shape, depth, end)
                                                  : fail(Error::schema_not_supported, "type", shape.type.data());
        return tag ? lit(parameter_json, body) : body;
    }

    // One of an enum's values, a scalar: a string as JSON writes it, or in a parameter as it is; any other as the
    // schema wrote it.
    uint32_t scalar(std::string_view written, uint32_t next, bool tag) {
        if (written.empty() || is(written, JsonKind::array) || is(written, JsonKind::object)) {
            return fail(Error::schema_not_supported, "enum", written.data());
        }
        if (!tag) {
            return is(written, JsonKind::string) ? json_literal(written, next) : lit(written, next);
        }
        if (!is(written, JsonKind::string)) {
            return lit(parameter_json, lit(written, lit(parameter_close, next)));
        }
        const std::string_view text = decoded(written);
        if (failed() || text.find(dsml_text) != std::string_view::npos ||
            std::any_of(text.begin(), text.end(),
                        [](char c) { return uint8_t(c) == 0xC0 || uint8_t(c) == 0xC1 || uint8_t(c) >= 0xF5; })) {
            return fail(Error::schema_not_supported, "enum", written.data());
        }
        return lit(parameter_string, lit(text, lit(parameter_close, next)));
    }

    // A value of a schema; `tag` as typed takes it.
    uint32_t value(std::string_view schema, size_t depth, uint32_t next, bool tag) {
        Shape shape;
        if (failed() || depth > limits.schema_depth) {
            return fail(Error::schema_depth, {}, schema.data());
        }
        if (schema == "true") {
            schema = "{}";
        }
        if (!is(schema, JsonKind::object)) {
            return fail(Error::schema_json, {}, schema.data());
        }
        if (!read(schema, shape)) {
            return 0;
        }
        if (!shape.ref.empty()) {
            const std::string_view target = referred(shape.ref);
            const auto open = s.open_refs_.begin() + ptrdiff_t(open_refs);
            if (failed() || std::find(s.open_refs_.begin(), open, target.data()) != open) {
                return fail(Error::schema_recursive, "$ref", shape.ref.data());
            }
            s.open_refs_[open_refs++] = target.data();
            const uint32_t at = value(target, depth + 1, next, tag);
            --open_refs;
            return at;
        }
        const bool one = !shape.constant.empty();
        if (one || !shape.values.empty()) {
            const uint32_t at = node();
            size_t count = 0;
            for (JsonItems values(one ? std::string_view("[]") : shape.values); !failed() && values.next();) {
                if (count++ == limits.enum_values) {
                    return fail(Error::enum_values, "enum", values.value.data());
                }
                way(at, scalar(values.value, next, tag));
            }
            if (one) {
                way(at, scalar(shape.constant, next, tag));
            }
            return count != 0 || one ? at : fail(Error::schema_not_supported, "enum", shape.values.data());
        }
        const bool listed_types = is(shape.type, JsonKind::array);
        if (!shape.any_of.empty() || listed_types) {
            const uint32_t at = node();
            size_t count = 0;
            for (JsonItems ways(listed_types ? shape.type : shape.any_of); !failed() && ways.next();) {
                if (count++ == limits.enum_values) {
                    return fail(Error::enum_values, listed_types ? "type" : "anyOf", ways.value.data());
                }
                if (listed_types && !is(ways.value, JsonKind::string)) {
                    return fail(Error::schema_json, "type", ways.value.data());
                }
                way(at, listed_types ? typed(shape, inner(ways.value), depth, next, tag)
                                     : value(ways.value, depth + 1, next, tag));
            }
            return count != 0 ? at : fail(Error::schema_not_supported, listed_types ? "type" : "anyOf", schema.data());
        }
        if (!shape.type.empty()) {
            return typed(shape, inner(shape.type), depth, next, tag);
        }
        if (!shape.properties.empty() || !shape.items.empty()) {
            return typed(shape, shape.properties.empty() ? "array" : "object", depth, next, tag);
        }
        return open_value(next, tag);
    }

    // A value no schema shapes; in a parameter (`tag`, as typed takes it) the tag's text or any JSON.
    uint32_t open_value(uint32_t next, bool tag) {
        if (!tag) {
            return any_value(limits.any_depth, next);
        }
        return either({lit(parameter_string, raw_text(next)),
                       lit(parameter_json, any_value(limits.any_depth, lit(parameter_close, next)))});
    }

    // What a compile has laid and counted, to take a part of it back.
    struct Mark {
        size_t nodes, edges, properties, members, refs;
        uint32_t unenforced, closed;
    };

    Mark mark() const {
        return {s.nodes_, s.edge_count_, properties, member_count, open_refs, out.unenforced, out.closed};
    }

    // Whether the compile since `from` failed by the request's schema (a keyword or a shape the form does not serve,
    // a name a block cannot hold), which a call without strict is served past: the failure and what was laid for
    // the part are taken back, and the caller lays the part unheld. A limit's failure stands. No node laid before
    // `from` has an edge to the part: a part is joined to its caller's nodes behind its return.
    bool unserved(const Mark &from) {
        constexpr Error schema[] = {Error::schema_json,          Error::schema_depth,     Error::enum_values,
                                    Error::schema_not_supported, Error::schema_recursive, Error::name};
        if (!relaxed || std::find(std::begin(schema), std::end(schema), out.error) == std::end(schema)) {
            return false;
        }
        s.nodes_ = from.nodes;
        s.edge_count_ = from.edges;
        properties = from.properties;
        member_count = from.members;
        open_refs = from.refs;
        out.unenforced = from.unenforced;
        out.closed = from.closed;
        out.error = Error::none;
        out.json = JsonError::none;
        out.keyword = {};
        out.tool = -1;
        out.at = 0;
        return true;
    }

    // A value of a schema, and in a call without strict any value where the form does not serve the schema.
    uint32_t held(std::string_view schema, size_t depth, uint32_t next, bool tag) {
        const Mark from = mark();
        const uint32_t at = value(schema, depth, next, tag);
        return unserved(from) ? open_value(next, tag) : at;
    }

    // A call block.

    // A tool's call from past its name line: its parameters in declared order, a line each, to the invoke's end, as
    // dsv41_chat_render writes a call.
    uint32_t invoke(std::string_view parameters, uint32_t next) {
        if (relaxed) {
            return relaxed_invoke(parameters, next);
        }
        Shape shape;
        root = parameters;
        if (parameters.size() > limits.schema_bytes) {
            return fail(Error::schema_bytes, {}, parameters.data());
        }
        if (!parameters.empty() && (!is(parameters, JsonKind::object) || !read(parameters, shape))) {
            return fail(Error::schema_json, {}, parameters.data());
        }
        if (!shape.ref.empty() || !shape.any_of.empty() || !shape.values.empty() || !shape.constant.empty() ||
            (!shape.type.empty() && shape.type != "\"object\"")) {
            return fail(Error::schema_not_supported, "parameters", parameters.data());
        }
        const size_t first = member_count, count = declared(shape);
        out.closed += takes_more(shape);
        // After parameter i with one written before it or none: the next parameter, or the invoke's end, which
        // the release's render writes on a line of its own where no parameter is.
        uint32_t after_some = lit(invoke_close, next), after_none = lit("\n", after_some);
        for (size_t i = count; i-- != 0 && !failed();) {
            const Member member = s.members_[first + i];
            const uint32_t held = value(member.value, 1, lit("\n", after_some), true);
            const uint32_t written = lit(parameter_open, tag_name(member.key, lit(parameter_named, held)));
            const uint32_t some = either({written}), none = either({written});
            if (!member.required) {
                way(some, after_some);
                way(none, after_none);
            }
            after_some = some;
            after_none = none;
        }
        member_count = first;
        return after_none;
    }

    // The declared parameters of a call without strict onto the scratch's members; their count. Parameters whose
    // schema is not an object's the form serves declare none and close nothing.
    size_t relaxed_declared(std::string_view parameters, Shape &shape) {
        if (parameters.size() > limits.schema_bytes) {
            fail(Error::schema_bytes, {}, parameters.data());
            return 0;
        }
        const Mark from = mark();
        const bool shaped = parameters.empty() || (is(parameters, JsonKind::object) && read(parameters, shape));
        const bool plain = shape.ref.empty() && shape.any_of.empty() && shape.values.empty() &&
                           shape.constant.empty() && (shape.type.empty() || shape.type == "\"object\"");
        if (!failed() && (!shaped || !plain)) {
            fail(Error::schema_not_supported, "parameters", parameters.data());
        }
        const size_t count = failed() ? 0 : declared(shape);
        if (unserved(from)) {
            shape = Shape{};
            return 0;
        }
        return count;
    }

    // A call of a tool without strict from past its name line: its syntax must hold, and of its schema what closes
    // it. Where the schema closes the parameters, the declared ones come in any order, a line each, each value
    // held. Where it does not, any parameters come (open_invoke): one of any name would take a declared name's
    // value too. A parameter twice and a required one left out are not held: an automaton that held them is one
    // of every set of parameters written, and a host that validates would fail a call its request's client could
    // have used.
    uint32_t relaxed_invoke(std::string_view parameters, uint32_t next) {
        Shape shape;
        root = parameters;
        const size_t first = member_count, count = relaxed_declared(parameters, shape);
        if (failed() || shape.additional != "false") {
            member_count = first;
            return open_invoke(next);
        }
        const uint32_t some = node(), none = node(), parameter = node();
        way(some, lit(invoke_close, next));
        way(none, lit("\n", lit(invoke_close, next)));
        way(some, parameter);
        way(none, parameter);
        for (size_t i = 0; i < count && !failed(); ++i) {
            const Member member = s.members_[first + i];
            const Mark from = mark();
            const uint32_t laid = held(member.value, 1, lit("\n", some), true);
            const uint32_t written = lit(parameter_open, tag_name(member.key, lit(parameter_named, laid)));
            if (!unserved(from)) {
                way(parameter, written);
            }
        }
        member_count = first;
        return none;
    }

    // A call from past its name line whose parameters no schema holds: of any name, a line each, each value the
    // tag's text or any JSON, to the invoke's end. Laid once a block: every such call goes on alike.
    uint32_t open_invoke(uint32_t next) {
        if (open_invoke_at != 0) {
            return open_invoke_at;
        }
        const uint32_t some = node(), none = node();
        const uint32_t parameter =
            lit(parameter_open, other_name(lit(parameter_named, open_value(lit("\n", some), true))));
        way(some, lit(invoke_close, next));
        way(none, lit("\n", lit(invoke_close, next)));
        way(some, parameter);
        way(none, parameter);
        open_invoke_at = none;
        return none;
    }

    // A parameter's name that need not be a declared one: the bytes a tag holds a declared name in (tag_name).
    uint32_t other_name(uint32_t next) {
        const uint32_t first = node(), rest = either({next});
        for (const uint32_t at : {first, rest}) {
            uint32_t to[256] = {};
            std::fill(to + 0x20, to + 0xF5, rest);
            for (const uint8_t barred : {uint8_t('"'), uint8_t('<'), uint8_t('>'), uint8_t(0xC0), uint8_t(0xC1)}) {
                to[barred] = 0;
            }
            lay(at, to);
        }
        return first;
    }

    // A call of any declared tool, or of the one named, from the invoke's tag.
    uint32_t invokes(uint32_t next) {
        const bool named = ask.tool_choice == Dsv41ToolChoice::named;
        if (named && !is_written_string(ask.tool)) {
            return fail(Error::tool_not_declared);
        }
        const uint32_t names = node();
        int32_t count = 0;
        bool found = false;
        in_call = true;
        open_invoke_at = 0;
        for (JsonItems tools(ask.tools.empty() ? std::string_view("[]") : ask.tools); !failed() && tools.next();) {
            tool = count++;
            origin = tools.value.data();
            const std::string_view function =
                is(tools.value, JsonKind::object) ? json_member(tools.value, "function") : std::string_view();
            const std::string_view name = is(function, JsonKind::object) ? json_member(function, "name") : function;
            if (!is(function, JsonKind::object) || !is(name, JsonKind::string)) {
                return fail(Error::schema_json, {}, tools.value.data());
            }
            if (!json_member(function, "namespace").empty()) {
                return fail(Error::schema_not_supported, "namespace", function.data());
            }
            if (named && !same_string(name, ask.tool)) {
                continue;
            }
            found = true;
            const std::string_view parameters = json_member(function, "parameters");
            relaxed = json_member(function, "strict") != "true";
            const uint32_t held = invoke(parameters, next);
            relaxed = false;
            way(names, tag_name(name, lit(invoke_named, held)));
            past_opening = named ? held : names;
        }
        tool = -1;
        origin = nullptr;
        in_call = false;
        if (!found) {
            return fail(count == 0 ? Error::no_tools : Error::tool_not_declared);
        }
        return lit(invoke_open, names);
    }

    // A call block from past its opening tag: one call or, unless calls are serial, more, a named tool's of that
    // tool alone, then the block's end and the reply's.
    uint32_t block(uint32_t ended) {
        const uint32_t after = node(), more = node(), end = node();
        edge(end, dsv41_symbol_end, dsv41_symbol_end, ended);
        const uint32_t call = invokes(after);
        edge(after, '\n', '\n', more);
        way(more, lit(block_close, end));
        if (!ask.serial_calls) {
            way(more, call);
        }
        return lit(block_calls, call);
    }

    // A free span: every symbol goes on in it but the end token and `out`, which leaves to `to`. A `barred` span
    // never takes the DSML tag.
    void span(uint32_t at, uint32_t ended, uint8_t leave, uint32_t to, bool barred) {
        uint32_t next[256];
        std::fill(next, next + 256, at);
        next[dsv41_symbol_end] = ended;
        next[dsv41_symbol_dsml] = barred ? 0u : at;
        next[leave] = to;
        lay(at, next);
    }

    // Text and a call block behind it, from the text's first node; the block's reply ends at `ended`. Every symbol
    // goes on in the text but the `barred` ones, which are not taken, and the end token, which leaves to
    // `text_ended`. Two newlines, a "<" and the DSML tag open the block.
    uint32_t text_to_block(uint8_t flags, uint32_t ended, uint32_t text_ended, std::string_view barred) {
        uint32_t at[4];
        for (uint32_t &one : at) {
            one = node(flags);
        }
        const uint32_t opened = block(ended);
        for (size_t i = 0; i < 4; ++i) {
            uint32_t next[256];
            std::fill(next, next + 256, at[0]);
            for (const char symbol : barred) {
                next[uint8_t(symbol)] = 0;
            }
            next[dsv41_symbol_end] = text_ended;
            next[uint8_t('\n')] = at[std::min<size_t>(i + 1, 2)];
            if (i == 3) {
                next[uint8_t('\n')] = at[1];
                next[dsv41_symbol_dsml] = opened;
            }
            if (i == 2) {
                next[uint8_t('<')] = at[3];
            }
            lay(at[i], next);
        }
        return at[0];
    }

    // Text before a JSON reply's value, from the content's first node `at`, the fence's lines at `lines`: a first
    // line that begins, past the content's white space, with neither the fence nor one of `openers`, and lines to
    // the first that begins with one of them. That one is the fence's line or the value's first, not text: a
    // backtick or two at a line's start are text, a third is the fence's.
    void introduced(uint32_t at, uint32_t value, uint32_t lines, std::string_view openers) {
        const uint32_t text = node(), line = node(), tick = node(), ticks = node();
        uint32_t next[256];
        std::fill(next, next + 256, text);
        next[dsv41_symbol_end] = next[dsv41_symbol_dsml] = 0;
        next[uint8_t('\n')] = line;
        lay(text, next);
        next[uint8_t('`')] = ticks;
        lay(tick, next);
        next[uint8_t('`')] = lines;
        lay(ticks, next);
        next[uint8_t('`')] = tick;
        for (const char opener : openers) {
            next[uint8_t(opener)] = 0;
        }
        lay(line, next);
        way(line, value);
        for (const char space : std::string_view(" \t\r\n")) {
            next[uint8_t(space)] = 0;
        }
        lay(at, next);
    }

    // A JSON reply's content to its `value`: white space, and before it or not a code fence's opening line
    // (dsv41_fence_lines), which a model writes of itself. The fence's closing is no part of the form: the reply is
    // whole before it (dsv41_grammar_whole). With `openers`, text may come before the value or the fence
    // (introduced).
    uint32_t fenced(uint32_t value, std::string_view openers) {
        const uint32_t bare = either({value}), lines = node(), at = either({value, lit(dsv41_fence, lines)});
        for (const std::string_view line : dsv41_fence_lines) {
            way(lines, lit(line, bare));
        }
        spaced(bare);
        spaced(at);
        if (!openers.empty()) {
            introduced(at, value, lines, openers);
        }
        return at;
    }

    // The reply's form as a graph. Returns its first node, 0 where the ask holds the reply to nothing.
    uint32_t reply() {
        const bool tools = !ask.tools.empty() && JsonItems(ask.tools).next();
        const Dsv41ToolChoice choice = ask.tool_choice;
        const bool must_call = choice == Dsv41ToolChoice::required || choice == Dsv41ToolChoice::named;
        const bool may_call = tools && choice == Dsv41ToolChoice::automatic;
        const bool json = ask.format != Dsv41Format::text && !must_call;
        if (must_call && !tools) {
            return fail(Error::no_tools);
        }
        if (ask.opened && (ask.thinking || !(must_call || (json && !may_call)))) {
            return fail(Error::opened);
        }
        if (!json && !must_call && !(may_call && ask.call_form) && !(tools && choice == Dsv41ToolChoice::none)) {
            return 0;
        }
        const uint32_t ended = node(node_ended), end = node();
        edge(end, dsv41_symbol_end, dsv41_symbol_end, ended);
        uint32_t content = 0;
        if (must_call) {
            const uint32_t whole = lit(block_open, lit("\xFF", block(ended)));
            content = ask.opened ? past_opening : whole;
        } else if (json) {
            root = ask.schema;
            origin = ask.schema.data();
            if (ask.format == Dsv41Format::json_schema && ask.schema.size() > limits.schema_bytes) {
                return fail(Error::schema_bytes);
            }
            const bool any = ask.format == Dsv41Format::json_object;
            counted_past = any;
            unordered = ask.unordered;
            const uint32_t held = any ? any_object(limits.json_object_depth, end) : value(ask.schema, 1, end, false);
            unordered = false;
            // Any JSON object with no opening in its prompt is an array as well: a model asked a list writes one,
            // and it is the JSON a client parses.
            const uint32_t top = any && !ask.opened ? either({held, any_array(limits.json_object_depth, end)}) : held;
            counted_past = false;
            spaced(end);
            origin = nullptr;
            content = ask.opened ? behind(held, dsv41_object_opening) : fenced(top, dsv41_grammar_openers(ask));
            if (may_call) {
                const bool prefaced = !ask.thinking && (any || dsv41_schema_opens_object(ask.schema));
                const uint32_t calls =
                    prefaced ? text_to_block(0, ended, 0, preface_barred) : lit(block_open, lit("\xFF", block(ended)));
                content = either({content, calls});
            }
        } else if (may_call) {
            // Free text; two newlines, a "<" and the DSML tag open the block.
            content = text_to_block(node_free, ended, ended, {});
        } else {
            // Tools and none of them to be called: the DSML tag is never taken.
            content = node();
            span(content, ended, dsv41_symbol_dsml, 0u, true);
        }
        if (!ask.thinking) {
            return content;
        }
        // With none of the tools to be called the tag is not taken in the reasoning either: one ban of its token
        // holds from the reply's first position.
        const bool no_call = tools && choice == Dsv41ToolChoice::none;
        const uint32_t reasoning = node(no_call ? uint8_t(0) : node_free);
        span(reasoning, ended, dsv41_symbol_think_end, content, no_call);
        return reasoning;
    }

    // The states.

    uint8_t *row(uint32_t state) {
        return tables + dsv41_grammar_header_bytes + size_t(state) * dsv41_row_bytes;
    }

    // Adds what `at` reaches without a symbol to the set being made: the nodes that take a symbol or end.
    void reach(uint32_t at, size_t &count) {
        size_t depth = 0;
        s.stack_[depth++] = at;
        s.stamp_[at] = uint32_t(stamp);
        while (depth != 0) {
            const uint32_t top = s.stack_[--depth];
            bool takes = (s.node_flags_[top] & node_ended) != 0;
            for (uint32_t e = s.node_edge_[top]; e != 0; e = s.edges_[e].next) {
                const Dsv41GrammarScratch::Edge &edge = s.edges_[e];
                takes = takes || !edge.empty;
                if (edge.empty && s.stamp_[edge.to] != stamp) {
                    s.stamp_[edge.to] = uint32_t(stamp);
                    s.stack_[depth++] = edge.to;
                }
            }
            if (takes) {
                s.gathered_[count++] = top;
            }
        }
    }

    // The state of the set gathered, a new one where no state has it; 0 on a set of no node, or past a limit.
    uint32_t state_of(size_t count) {
        if (count == 0) {
            return 0;
        }
        uint32_t *set = s.gathered_.data();
        std::sort(set, set + count);
        uint64_t hash = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < count; ++i) {
            hash = (hash ^ set[i]) * 0x100000001b3ull;
        }
        const size_t mask = s.set_table_.size() - 1;
        size_t slot = size_t(hash) & mask;
        for (; s.set_table_[slot] != 0; slot = (slot + 1) & mask) {
            const uint32_t state = s.set_table_[slot];
            const uint32_t *held = &s.items_[s.set_begin_[state]];
            if (s.set_begin_[state + 1] - s.set_begin_[state] == count && std::equal(set, set + count, held)) {
                return state;
            }
        }
        const size_t begin = s.set_begin_[states];
        if (states == limits.grammar_states || count > s.items_.size() - begin) {
            return fail(Error::grammar_states);
        }
        if (dsv41_grammar_header_bytes + (size_t(states) + 1) * (dsv41_row_bytes + dsv41_info_bytes) >
            std::min(capacity, limits.grammar_bytes)) {
            return fail(Error::grammar_bytes);
        }
        std::copy(set, set + count, &s.items_[begin]);
        s.set_begin_[states + 1] = uint32_t(begin + count);
        s.set_table_[slot] = states;
        std::memset(row(states), 0, dsv41_row_bytes);
        return states++;
    }

    // A state's row: between the bounds of its nodes' edges one set of nodes is reached.
    void expand(uint32_t state) {
        bool bound[257] = {};
        const uint32_t *set = &s.items_[s.set_begin_[state]];
        const size_t size = s.set_begin_[state + 1] - s.set_begin_[state];
        for (size_t i = 0; i < size; ++i) {
            for (uint32_t e = s.node_edge_[set[i]]; e != 0; e = s.edges_[e].next) {
                if (!s.edges_[e].empty) {
                    bound[s.edges_[e].low] = bound[s.edges_[e].high + 1u] = true;
                }
            }
        }
        for (size_t low = 0; low < 256 && !failed();) {
            size_t high = low + 1;
            while (high < 256 && !bound[high]) {
                ++high;
            }
            size_t count = 0;
            ++stamp;
            for (size_t i = 0; i < size; ++i) {
                for (uint32_t e = s.node_edge_[set[i]]; e != 0; e = s.edges_[e].next) {
                    const Dsv41GrammarScratch::Edge &edge = s.edges_[e];
                    if (!edge.empty && edge.low <= low && low <= edge.high && s.stamp_[edge.to] != stamp) {
                        reach(edge.to, count);
                    }
                }
            }
            const uint32_t to = state_of(count);
            // state_of may move nothing: the set's items lie before the new state's.
            for (size_t symbol = low; symbol < high; ++symbol) {
                row(state)[symbol * 2] = uint8_t(to);
                row(state)[symbol * 2 + 1] = uint8_t(to >> 8);
            }
            low = high;
        }
    }

    uint8_t node_flag(uint32_t state) const {
        const size_t begin = s.set_begin_[state];
        return s.set_begin_[state + 1] - begin == 1 ? s.node_flags_[s.items_[begin]] : uint8_t(0);
    }

    // The masks.

    // The tokens `state` takes, into the scratch's mask: their count, the last of them in `last`.
    size_t allowed(uint32_t state, uint32_t &last) {
        std::fill(s.mask_.begin(), s.mask_.end(), uint8_t(0));
        size_t count = 0, depth = 0;
        s.walk_[depth++] = 0;
        s.walk_[depth++] = state;
        while (depth != 0) {
            const uint32_t from = s.walk_[--depth], at = s.walk_[--depth];
            for (uint32_t child = vocab.node_child_[at]; child != 0; child = vocab.node_sibling_[child]) {
                const uint32_t to = dsv41_grammar_word(row(from) + vocab.node_symbol_[child] * 2u);
                if (to == 0) {
                    continue;
                }
                for (int32_t token = vocab.node_token_[child]; token >= 0; token = vocab.token_next_[size_t(token)]) {
                    s.mask_[size_t(token) / 8] |= uint8_t(1u << token % 8);
                    last = uint32_t(token);
                    ++count;
                }
                if (vocab.node_child_[child] != 0) {
                    s.walk_[depth++] = child;
                    s.walk_[depth++] = to;
                }
            }
        }
        return count;
    }

    // The index of the scratch's mask among the masks laid, laid as a new one where none is equal.
    uint32_t mask_of(size_t masks_at) {
        const size_t slice = s.mask_.size() / dsv41_grammar_places;
        uint64_t hash = 0xcbf29ce484222325ull;
        for (size_t i = 0; i + 8 <= s.mask_.size(); i += 8) {
            uint64_t word;
            std::memcpy(&word, &s.mask_[i], 8);
            hash = (hash ^ word) * 0x100000001b3ull;
        }
        const auto laid = [&](uint32_t mask, size_t place) {
            return tables + masks_at + (size_t(mask) * dsv41_grammar_places + place) * dsv41_mask_slice_bytes;
        };
        const size_t table_mask = s.mask_table_.size() - 1;
        size_t slot = size_t(hash) & table_mask;
        for (; s.mask_table_[slot] != 0; slot = (slot + 1) & table_mask) {
            const uint32_t mask = s.mask_table_[slot] - 1;
            bool same = s.mask_hash_[mask] == hash;
            for (size_t place = 0; same && place < dsv41_grammar_places; ++place) {
                same = std::memcmp(laid(mask, place), &s.mask_[place * slice], slice) == 0;
            }
            if (same) {
                return mask;
            }
        }
        if (masks == limits.grammar_masks) {
            fail(Error::grammar_masks);
            return 0;
        }
        const size_t end = masks_at + (size_t(masks) + 1) * dsv41_grammar_places * dsv41_mask_slice_bytes;
        if (end > std::min(capacity, limits.grammar_bytes)) {
            fail(Error::grammar_bytes);
            return 0;
        }
        for (size_t place = 0; place < dsv41_grammar_places; ++place) {
            std::memset(laid(masks, place), 0, dsv41_mask_slice_bytes);
            std::memcpy(laid(masks, place), &s.mask_[place * slice], slice);
        }
        s.mask_hash_[masks] = hash;
        s.mask_table_[slot] = masks + 1;
        return masks++;
    }

    Dsv41Compiled run() {
        s.nodes_ = 1;
        s.edge_count_ = 1;
        std::fill(s.stamp_.begin(), s.stamp_.end(), 0u);
        std::fill(s.set_table_.begin(), s.set_table_.end(), 0u);
        std::fill(s.mask_table_.begin(), s.mask_table_.end(), 0u);
        if (capacity < dsv41_grammar_header_bytes + 2 * (dsv41_row_bytes + dsv41_info_bytes)) {
            fail(Error::grammar_bytes);
            return out;
        }
        const int json_depth = int(limits.schema_depth) * 3 + 8;
        const std::string_view schema = ask.format == Dsv41Format::json_schema ? ask.schema : std::string_view();
        for (const std::string_view text : {schema, ask.tools}) {
            const JsonChecked checked = text.empty() ? JsonChecked{JsonError::none, 0} : json_check(text, json_depth);
            const bool listed = checked.error == JsonError::none && text.data() == ask.tools.data() && !text.empty();
            if (checked.error != JsonError::none || (listed && !is(json_value(text, checked), JsonKind::array))) {
                out.error = Error::schema_json;
                out.json = checked.error;
                out.tool = text.data() == ask.tools.data() ? -2 : -1;
                out.at = checked.at;
                return out;
            }
        }
        const uint32_t first = reply();
        if (failed() || first == 0) {
            return out;
        }
        // State 0 is the dead state, of no node.
        s.set_begin_[0] = s.set_begin_[1] = 0;
        states = 1;
        std::memset(row(0), 0, dsv41_row_bytes);
        size_t count = 0;
        ++stamp;
        reach(first, count);
        out.start = state_of(count);
        for (uint32_t state = 1; state < states && !failed(); ++state) {
            expand(state);
        }
        if (failed()) {
            return out;
        }
        const size_t info_at = dsv41_grammar_header_bytes + size_t(states) * dsv41_row_bytes;
        const size_t masks_at = align64(info_at + size_t(states) * dsv41_info_bytes);
        if (masks_at > std::min(capacity, limits.grammar_bytes)) {
            fail(Error::grammar_bytes);
            return out;
        }
        std::memset(tables + info_at, 0, masks_at - info_at);
        for (uint32_t state = 0; state < states && !failed(); ++state) {
            uint8_t *info = tables + info_at + size_t(state) * dsv41_info_bytes;
            const uint8_t flag = state == 0 ? uint8_t(0) : node_flag(state);
            uint32_t mask = dsv41_no_mask, token = UINT32_MAX;
            uint16_t flags =
                uint16_t((flag & node_free ? dsv41_state_free : 0) | (flag & node_ended ? dsv41_state_ended : 0));
            if (flag == 0 && state != 0) {
                const size_t tokens = allowed(state, token);
                if (tokens == 0) {
                    fail(Error::dead_state);
                }
                flags = uint16_t(flags | (tokens == 1 ? dsv41_state_forced : 0));
                token = tokens == 1 ? token : UINT32_MAX;
                mask = mask_of(masks_at);
            }
            info[0] = uint8_t(mask);
            info[1] = uint8_t(mask >> 8);
            info[2] = uint8_t(flags);
            info[3] = uint8_t(flags >> 8);
            store32(info + 4, token);
        }
        if (failed()) {
            return out;
        }
        out.bytes = masks_at + size_t(masks) * dsv41_grammar_places * dsv41_mask_slice_bytes;
        out.states = states;
        out.masks = masks;
        std::memset(tables, 0, dsv41_grammar_header_bytes);
        const uint32_t header[] = {dsv41_grammar_magic,
                                   dsv41_grammar_version,
                                   states,
                                   masks,
                                   out.start,
                                   uint32_t(info_at),
                                   uint32_t(masks_at),
                                   uint32_t(out.bytes),
                                   uint32_t(vocab.size()),
                                   out.unenforced,
                                   out.closed};
        for (size_t i = 0; i < std::size(header); ++i) {
            store32(tables + 4 * i, header[i]);
        }
        return out;
    }
};

namespace {

// A written string's text: as written between its quotes where it holds no escape, decoded where that fits the
// room, and else the string as written, which is no other string's text.
struct Plain {
    explicit Plain(std::string_view written) {
        const bool escaped = written.find('\\') != std::string_view::npos;
        const bool fits = escaped && json_string(written, nullptr) <= sizeof(room);
        text = fits ? std::string_view(room, json_string(written, room)) : escaped ? written : inner(written);
    }
    char room[256];
    std::string_view text;
};

// A member of `value` where it is an object; nothing where it is none or holds no such member.
std::string_view member_of(std::string_view value, std::string_view key) {
    return is(value, JsonKind::object) ? json_member(value, key) : std::string_view();
}

// The value of the first member of `object` whose key's text is `name`; nothing with none.
std::string_view member_named(std::string_view object, std::string_view name) {
    for (JsonItems members(is(object, JsonKind::object) ? object : std::string_view("{}")); members.next();) {
        if (Plain(members.key).text == name) {
            return members.value;
        }
    }
    return {};
}

// The value of the member of `object` whose key is `key`, a string as written; nothing with none.
std::string_view keyed(std::string_view object, std::string_view key) {
    const Plain plain(key);
    return member_named(object, plain.text);
}

// Whether no member of `object` before the one whose key lies at `key` has that key.
bool first_of_its_key(std::string_view object, std::string_view key) {
    const Plain plain(key);
    for (JsonItems earlier(object); earlier.next() && earlier.key.data() != key.data();) {
        if (Plain(earlier.key).text == plain.text) {
            return false;
        }
    }
    return true;
}

// The schema a reference names among the root's definitions, as the compile read it; nothing where it names none.
std::string_view referred_of(std::string_view root, std::string_view ref) {
    const Plain path(ref);
    for (const std::string_view home : {std::string_view("#/$defs/"), std::string_view("#/definitions/")}) {
        if (path.text.starts_with(home)) {
            return member_named(member_of(root, home.substr(2, home.size() - 3)), path.text.substr(home.size()));
        }
    }
    return {};
}

bool holds(std::string_view schema, std::string_view root, std::string_view value);

// Whether an object's members are its schema's: each declared, once, its value held, and every required one there.
// A schema that declares none shapes none.
bool members_hold(std::string_view schema, std::string_view root, std::string_view object) {
    const std::string_view properties = member_of(schema, "properties"), required = member_of(schema, "required");
    if (!is(properties, JsonKind::object) || !JsonItems(properties).next()) {
        return true;
    }
    for (JsonItems members(object); members.next();) {
        const std::string_view declared = keyed(properties, members.key);
        if (declared.empty() || !first_of_its_key(object, members.key) || !holds(declared, root, members.value)) {
            return false;
        }
    }
    for (JsonItems names(is(required, JsonKind::array) ? required : std::string_view("[]")); names.next();) {
        if (keyed(object, names.value).empty()) {
            return false;
        }
    }
    return true;
}

bool items_hold(std::string_view schema, std::string_view root, std::string_view array) {
    const std::string_view items = member_of(schema, "items");
    for (JsonItems each(array); !items.empty() && each.next();) {
        if (!holds(items, root, each.value)) {
            return false;
        }
    }
    return true;
}

// Whether `value` is of the type a schema names as `type`, an object's members and an array's items held.
bool typed_holds(std::string_view schema, std::string_view root, std::string_view type, std::string_view value) {
    const JsonKind kind = json_kind(value);
    const bool number = type == "\"integer\"" || type == "\"number\"";
    return (type == "\"object\"" && kind == JsonKind::object && members_hold(schema, root, value)) ||
           (type == "\"array\"" && kind == JsonKind::array && items_hold(schema, root, value)) ||
           (type == "\"string\"" && kind == JsonKind::string) || (number && kind == JsonKind::number) ||
           (type == "\"boolean\"" && kind == JsonKind::boolean) || (type == "\"null\"" && kind == JsonKind::null);
}

// A value by its schema, read as Dsv41GrammarCompile::value reads one: a reference, an enum or a const, a list of
// types or an anyOf, a type, and the type its properties or items imply. A schema that shapes no value holds any.
bool holds(std::string_view schema, std::string_view root, std::string_view value) {
    if (!is(schema, JsonKind::object)) {
        return true;
    }
    const std::string_view ref = member_of(schema, "$ref");
    if (!ref.empty()) {
        return holds(referred_of(root, ref), root, value);
    }
    if (!member_of(schema, "const").empty() || !member_of(schema, "enum").empty()) {
        return !is(value, JsonKind::object) && !is(value, JsonKind::array);
    }
    const std::string_view type = member_of(schema, "type"), ways = member_of(schema, "anyOf");
    const bool listed = is(type, JsonKind::array);
    if (listed || is(ways, JsonKind::array)) {
        bool any = false;
        for (JsonItems way(listed ? type : ways); !any && way.next();) {
            any = listed ? typed_holds(schema, root, way.value, value) : holds(way.value, root, value);
        }
        return any;
    }
    const bool object = !member_of(schema, "properties").empty(), array = !member_of(schema, "items").empty();
    const std::string_view implied = object ? "\"object\"" : array ? "\"array\"" : std::string_view();
    const std::string_view kind = type.empty() ? implied : type;
    return kind.empty() || typed_holds(schema, root, kind, value);
}

} // namespace

bool dsv41_schema_holds(std::string_view schema, std::string_view value) {
    return holds(schema, schema, value);
}

bool dsv41_schema_opens_object(std::string_view schema) {
    constexpr std::string_view shaping[] = {"$ref", "enum", "const", "anyOf"};
    bool object = false, shaped = false;
    for (JsonItems members(is(schema, JsonKind::object) ? schema : std::string_view("{}")); members.next();) {
        const std::string_view key = inner(members.key);
        object = key == "type" ? members.value == "\"object\"" : object;
        shaped = shaped || std::find(std::begin(shaping), std::end(shaping), key) != std::end(shaping);
    }
    return object && !shaped;
}

std::string_view dsv41_grammar_openers(const Dsv41GrammarAsk &ask) {
    const bool must_call = ask.tool_choice == Dsv41ToolChoice::required || ask.tool_choice == Dsv41ToolChoice::named;
    if (!ask.thinking || must_call || ask.format == Dsv41Format::text) {
        return {};
    }
    if (ask.format == Dsv41Format::json_object) {
        return "{[";
    }
    return dsv41_schema_opens_object(ask.schema) ? std::string_view("{") : std::string_view();
}

Dsv41Compiled dsv41_grammar_compile(const Dsv41GrammarAsk &ask, const Dsv41GrammarVocab &vocab,
                                    Dsv41GrammarScratch &scratch, uint8_t *tables, size_t capacity) {
    return Dsv41GrammarCompile(ask, vocab, scratch, tables, capacity).run();
}

bool dsv41_grammar_open(const uint8_t *tables, size_t bytes, Dsv41Grammar &grammar) {
    if (bytes < dsv41_grammar_header_bytes || load32(tables) != dsv41_grammar_magic ||
        load32(tables + 4) != dsv41_grammar_version) {
        return false;
    }
    const uint32_t states = load32(tables + 8), masks = load32(tables + 12), start = load32(tables + 16);
    const size_t info_at = load32(tables + 20), masks_at = load32(tables + 24), laid = load32(tables + 28);
    if (states < 2 || states > 65535 || masks > 65535 || start == 0 || start >= states ||
        info_at != dsv41_grammar_header_bytes + size_t(states) * dsv41_row_bytes ||
        masks_at != align64(info_at + size_t(states) * dsv41_info_bytes) ||
        laid != masks_at + size_t(masks) * dsv41_grammar_places * dsv41_mask_slice_bytes || laid > bytes) {
        return false;
    }
    grammar = {tables, states, masks, start, dsv41_grammar_header_bytes, info_at, masks_at, load32(tables + 32)};
    return true;
}

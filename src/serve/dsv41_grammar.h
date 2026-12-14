// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A reply held to a form, for the DeepSeek V4.1 server: a JSON schema, any JSON
// object, a tool call's block. A served decode loop has no host between its steps, so the host compiles a request's
// form before its first step into tables the device reads: an automaton over the reply's bytes, and for each of its
// states the mask of the tokens whose bytes it takes from there. The device keeps a user's state, walks each
// committed token's bytes through the rows, and samples each row among its state's mask.
// This file is the compiler and the reference the device is held to bit for bit: the tables' bytes as laid, the
// walk (dsv41_grammar_next) and the mask (dsv41_grammar_allows). Nothing here allocates after the constructors.

#pragma once

#include "serve/dsv41_tokenizer.h"
#include "common/json_scan.h"
#include "common/sha256.h"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

// What a reply must be.
enum class Dsv41Format : uint8_t {
    text,
    json_object,
    json_schema,
};

enum class Dsv41ToolChoice : uint8_t {
    automatic,
    none,
    required,
    named,
};

// The automaton reads symbols: a token's bytes, but a byte no UTF-8 text holds reads as dsv41_symbol_bad, and four
// kinds of token are one symbol each, of values no byte of a text takes: the call block's DSML tag, the token that
// ends the reasoning, the end token, and any other special token.
inline constexpr uint8_t dsv41_symbol_bad = 0xC0;
inline constexpr uint8_t dsv41_symbol_mark = 0xFC;
inline constexpr uint8_t dsv41_symbol_end = 0xFD;
inline constexpr uint8_t dsv41_symbol_think_end = 0xFE;
inline constexpr uint8_t dsv41_symbol_dsml = 0xFF;

// A token's line of the vocabulary's table, which a load lays once on a chip: its count of symbols, a flag, its
// symbols. A token of more symbols is long: the line holds its last dsv41_piece_symbols, and it is allowed only in
// a free state, where the walk's end depends on no more than those.
inline constexpr size_t dsv41_piece_bytes = 64;
inline constexpr size_t dsv41_piece_symbols = 62;
// A mask is a bit a token, laid a place of the block at a time: a chip holds its own place's slice of each mask.
inline constexpr size_t dsv41_grammar_places = 8;
inline constexpr size_t dsv41_mask_slice_bytes = 2048;
inline constexpr size_t dsv41_row_bytes = 512;
inline constexpr size_t dsv41_info_bytes = 8;
inline constexpr size_t dsv41_grammar_header_bytes = 64;
inline constexpr uint32_t dsv41_grammar_magic = 0x31475344; // "DSG1"
inline constexpr uint32_t dsv41_grammar_version = 1;

// A state's flags, in its info.
inline constexpr uint16_t dsv41_state_free = 1;   // Every token is allowed: no mask is read.
inline constexpr uint16_t dsv41_state_ended = 2;  // The end token was taken: no token is allowed.
inline constexpr uint16_t dsv41_state_forced = 4; // One token is allowed: the info names it.
inline constexpr uint16_t dsv41_no_mask = 0xFFFF;
// State 0 is the dead state: what a walk reaches by a token its state does not allow.
inline constexpr uint32_t dsv41_state_dead = 0;

// The vocabulary as the automaton reads it, made once at startup.
class Dsv41GrammarVocab {
  public:
    // Throws std::invalid_argument when a mark is no token of the tokenizer, two marks are one token, or the
    // vocabulary is not whole bytes of mask a place.
    Dsv41GrammarVocab(const Dsv41Tokenizer &tokenizer, int32_t end_token, int32_t think_end, int32_t dsml);

    size_t size() const {
        return table_.size() / dsv41_piece_bytes;
    }
    // The table a load lays: size() lines of dsv41_piece_bytes.
    const std::vector<uint8_t> &table() const {
        return table_;
    }
    const uint8_t *symbols(size_t token) const {
        return &table_[token * dsv41_piece_bytes + 2];
    }
    size_t count(size_t token) const {
        return table_[token * dsv41_piece_bytes];
    }
    bool is_long(size_t token) const {
        return table_[token * dsv41_piece_bytes + 1] != 0;
    }
    size_t long_tokens() const {
        return long_tokens_;
    }
    // The token that opens a call block, the constructor's.
    int32_t dsml() const {
        return dsml_;
    }
    // A long token's symbols whole, which the table's line does not hold: a host that validates walks them
    // (dsv41_grammar_take). The host's alone, laid on no chip.
    std::pair<const uint8_t *, size_t> whole(size_t token) const {
        const size_t at = size_t(std::lower_bound(long_token_.begin(), long_token_.end(), token) - long_token_.begin());
        return {&long_symbols_[long_begin_[at]], long_begin_[at + 1] - long_begin_[at]};
    }

  private:
    friend struct Dsv41GrammarCompile;

    // A trie of the tokens that are not long, by their symbols: a node's symbol, its first child and next sibling,
    // and the first token that ends at it; tokens of one text are chained.
    std::vector<uint8_t> table_;
    std::vector<uint8_t> node_symbol_;
    std::vector<uint32_t> node_child_, node_sibling_;
    std::vector<int32_t> node_token_, token_next_;
    size_t long_tokens_ = 0;
    int32_t dsml_;
    // The long tokens in order, and each one's symbols whole from long_begin_ of long_symbols_ to the next's.
    std::vector<size_t> long_token_, long_begin_;
    std::vector<uint8_t> long_symbols_;
};

// A compile's bounds, laid at startup: a request past one is refused by the bound's name.
struct Dsv41GrammarLimits {
    size_t schema_bytes;      // A schema's text, a declaration's parameters' text and a name.
    size_t schema_depth;      // Schemas nested in a schema, a reference followed counting as one.
    size_t schema_properties; // Properties declared, over a request's schema and tools.
    size_t enum_values;       // Values of one enum.
    size_t any_depth;         // Arrays and objects nested in a value no schema shapes, in a schema or a strict tool.
    size_t json_object_depth; // Arrays and objects nested in a json_object reply, held as JSON; more by count.
    size_t grammar_states;    // At most 65,535: a state is 16 bits in a row.
    size_t grammar_masks;     // Distinct masks; at most 65,535.
    size_t grammar_bytes;     // The tables' bytes.
};

enum class Dsv41GrammarError {
    none,
    limits,      // Limits the compiler cannot keep.
    schema_json, // A schema or the tools are not JSON, or not the JSON a schema is.
    schema_bytes,
    schema_depth,
    schema_properties,
    enum_values,
    schema_not_supported, // A keyword that shapes a value in a way that is not built, or one not known.
    schema_not_enforced,  // With strict: a keyword that is accepted and not enforced.
    schema_recursive,     // A reference to a schema it lies in.
    name,                 // A tool's or a parameter's name a call block cannot hold, or one written twice.
    no_tools,             // A required or named tool, and no declaration.
    tool_not_declared,    // The named tool is no declaration's name, or the ask's `tool` is no JSON string.
    grammar_states,
    grammar_masks,
    grammar_bytes,
    dead_state, // A state no token leaves: the compiler's fault, never a request's.
    // A refusal's keyword lies in no text the compiler knows, so the forms' cache cannot keep its place: the
    // compiler's fault, never a request's.
    lost_keyword,
    // An ask's `opened` with no call required or behind a reasoning: the caller's fault, never a request's. A JSON
    // object's alike: behind a reasoning, beside tools the reply may call, or of a form that does not begin with the
    // object's opening.
    opened,
};
inline constexpr size_t dsv41_grammar_errors = 19;
const char *dsv41_grammar_error_name(Dsv41GrammarError error);

// The keywords accepted and not enforced, a bit each in Dsv41Compiled::unenforced, in this order.
inline constexpr std::string_view dsv41_unenforced_keywords[] = {
    "minLength",  "maxLength", "minimum", "maximum",  "exclusiveMinimum", "exclusiveMaximum",
    "multipleOf", "format",    "pattern", "minItems", "maxItems",         "uniqueItems",
};

// What a request asks of its reply's form. The views are of the request's body and are JSON as written.
// A call of a tool whose function says strict true is held to its schema, its parameters in declared order. A call
// of any other tool is held to its syntax: parameters in any order, of declared names and their schemas' values
// where the schema says additionalProperties false, of any name and value where it does not; a value whose schema
// the form does not serve is any value, and an array or an object no schema closes is its brackets, counted.
struct Dsv41GrammarAsk {
    // The reply begins with its reasoning, free to the token that ends it; with tools and none of them to be called
    // it takes anything but the call block's tag.
    bool thinking;
    // With json_object or json_schema and no opening in the prompt (opened): the content may begin with a code
    // fence's opening line before the value (dsv41_fence_lines), as a model writes one of itself. A json_object's
    // value with no opening is an object or an array; opened, an object. Beside tools the reply may call, of an
    // object the prompt could have opened (a json_object, or dsv41_schema_opens_object) and with no reasoning, the
    // call block may follow a preface in the value's place: text that holds no "{" and no "[", and does not end
    // the reply. The form does not bound it: its server does (dsv41_preface_tokens).
    // Behind a reasoning, of such an object, text may come before the value or its fence, as a model writes a
    // sentence there: to the first line that begins with the fence or with a byte the value may begin with
    // (dsv41_grammar_openers). The text takes no DSML tag and does not end the reply, and its server bounds it
    // (dsv41_text_tokens).
    Dsv41Format format;
    std::string_view schema; // With json_schema: the schema object.
    bool strict;             // With json_schema: a keyword that is not enforced refuses the request.
    Dsv41ToolChoice tool_choice;
    std::string_view tool;  // With named: the function's name, a string as written.
    bool serial_calls;      // A call block holds one call. A named tool's holds calls of that tool alone.
    bool call_form;         // Under automatic: a call block the model opens is held to the tools' schemas.
    std::string_view tools; // The request's tools array; empty: none.
    // With a required or named tool and no reasoning: the prompt holds the call block's opening (dsv41_chat_render,
    // by Dsv41Template's opens_calls), to the first call's name or with a named tool past its name line, and the
    // form begins behind it. With a JSON object or a schema, no reasoning and no tool the reply may call: the prompt
    // holds the object's opening (dsv41_object_opening, by the template's opens_object), and the form begins behind
    // it.
    bool opened;
    // With json_schema: an object takes its declared members in any order, as JSON Schema does, and neither a
    // required one left out nor one written twice is held: an automaton that held them is one of every set of
    // members written. For a device that holds a form by validation, whose server asks dsv41_schema_holds of the
    // reply's value at its end. Without it the members come in declared order, which a device that samples under
    // the masks writes and which holds them.
    bool unordered = false;
};

// Whether `value`, JSON that a schema's form took with its members in any order (the ask's unordered), holds what
// that form does not: of every object the schema shapes each required member, no member twice and none the schema
// does not declare. `value` is one JSON value as json_check took it, with no white space around it. A key written
// with escapes that decodes to more than 256 bytes is compared as written. Allocates nothing.
[[nodiscard]] bool dsv41_schema_holds(std::string_view schema, std::string_view value);

// Whether a response schema's value is an object whatever else it says: its type is "object" alone, and none of the
// keywords the compile reads before a type (a reference, an enum, a const, anyOf) shapes it. Such a schema's form
// begins with a brace, as the JSON object's does that a schema without strict falls back to.
[[nodiscard]] bool dsv41_schema_opens_object(std::string_view schema);

// The bytes a JSON reply's value may begin with where its form takes text before the value (Dsv41GrammarAsk's
// format): behind a reasoning, a brace and a bracket for a json_object, a brace for a schema whose value is an
// object. Empty: the form takes no text there.
[[nodiscard]] std::string_view dsv41_grammar_openers(const Dsv41GrammarAsk &ask);

struct Dsv41Compiled {
    Dsv41GrammarError error;
    // With schema_json: what is wrong, at `at`. With a keyword's refusal: the keyword as the request wrote it.
    JsonError json;
    std::string_view keyword;
    int32_t tool; // The declaration the error lies in, 0 the first; -1: the schema; -2: the tools as a whole.
    size_t at;    // The byte of that text.
    // Without an error. No table and bytes of 0: the ask holds the reply to nothing.
    size_t bytes;
    uint32_t states, masks, start;
    uint32_t unenforced; // Of dsv41_unenforced_keywords.
    uint32_t closed;     // Objects whose additionalProperties was not false, served as their declared properties alone.
};

// A compile's working memory, a worker's, sized by the limits at startup.
class Dsv41GrammarScratch {
  public:
    // Throws std::invalid_argument on limits the compiler cannot keep.
    Dsv41GrammarScratch(const Dsv41GrammarLimits &limits, const Dsv41GrammarVocab &vocab);

  private:
    friend struct Dsv41GrammarCompile;

    struct Member {
        std::string_view key, value; // As written.
        bool required;
    };
    struct Edge {
        uint32_t to, next;
        uint8_t low, high;
        bool empty; // Taken without a symbol.
    };
    Dsv41GrammarLimits limits_;
    std::vector<uint32_t> node_edge_; // A node's first edge, 0 for none; node 0 is no node.
    std::vector<uint8_t> node_flags_;
    std::vector<Edge> edges_;
    size_t nodes_ = 0, edge_count_ = 0;
    std::vector<uint32_t> stamp_, stack_;        // By node: the closure's marks and its walk.
    std::vector<uint32_t> items_, set_begin_;    // The nodes of each state's set, in order.
    std::vector<uint32_t> set_table_, gathered_; // States by their set's hash; the set being made.
    std::vector<uint8_t> text_;                  // A name or a literal being written.
    std::vector<uint8_t> mask_;                  // The mask being made, a bit a token.
    std::vector<uint64_t> mask_hash_;            // Of each mask laid.
    std::vector<uint32_t> mask_table_;           // Masks by their hash, each one more than its index.
    std::vector<Member> members_;                // The properties of the objects being compiled.
    std::vector<uint32_t> walk_;                 // The trie's walk: a node and a state.
    std::vector<const char *> open_refs_;        // The references being followed.
};

// A compiled grammar's tables, for the reference's calls: `tables` are dsv41_grammar_compile's.
struct Dsv41Grammar {
    const uint8_t *tables;
    uint32_t states, masks, start;
    size_t rows_at, info_at, masks_at;
    size_t tokens; // The vocabulary's tokens the tables were compiled for: who walks them holds as many.
};
// Reads a header. False on bytes that are no tables of this version or do not hold what their header says.
[[nodiscard]] bool dsv41_grammar_open(const uint8_t *tables, size_t bytes, Dsv41Grammar &grammar);

// Compiles `ask` into `tables`: a header, each state's row (the next state by symbol, 16 bits each) and info (its
// mask's index, its flags, its one allowed token), then the distinct masks, each as dsv41_grammar_places slices.
// A chip of place p holds the header, the rows, the infos and slice p of every mask. Allocates nothing.
[[nodiscard]] Dsv41Compiled dsv41_grammar_compile(const Dsv41GrammarAsk &ask, const Dsv41GrammarVocab &vocab,
                                                  Dsv41GrammarScratch &scratch, uint8_t *tables, size_t capacity);

inline uint16_t dsv41_grammar_word(const uint8_t *at) {
    return uint16_t(at[0] | at[1] << 8);
}
inline uint16_t dsv41_grammar_flags(const Dsv41Grammar &grammar, uint32_t state) {
    return dsv41_grammar_word(grammar.tables + grammar.info_at + state * dsv41_info_bytes + 2);
}
inline uint16_t dsv41_grammar_mask(const Dsv41Grammar &grammar, uint32_t state) {
    return dsv41_grammar_word(grammar.tables + grammar.info_at + state * dsv41_info_bytes);
}
// The one token a forced state allows.
inline uint32_t dsv41_grammar_forced(const Dsv41Grammar &grammar, uint32_t state) {
    const uint8_t *at = grammar.tables + grammar.info_at + state * dsv41_info_bytes + 4;
    return uint32_t(at[0]) | uint32_t(at[1]) << 8 | uint32_t(at[2]) << 16 | uint32_t(at[3]) << 24;
}

// The state after `count` symbols from `state`, by the rows.
inline uint32_t dsv41_grammar_walk(const Dsv41Grammar &grammar, uint32_t state, const uint8_t *symbols, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        state = dsv41_grammar_word(grammar.tables + grammar.rows_at + state * dsv41_row_bytes + symbols[i] * 2u);
    }
    return state;
}

// The device's walk: the state after `token` from `state`, the dead state where the token is not allowed. A long
// token is walked by the symbols its line holds, from a free state alone.
inline uint32_t dsv41_grammar_next(const Dsv41Grammar &grammar, const Dsv41GrammarVocab &vocab, uint32_t state,
                                   size_t token) {
    if (vocab.is_long(token) && (dsv41_grammar_flags(grammar, state) & dsv41_state_free) == 0) {
        return dsv41_state_dead;
    }
    return dsv41_grammar_walk(grammar, state, vocab.symbols(token), vocab.count(token));
}

// The device's mask: whether a row in `state` may sample `token`.
inline bool dsv41_grammar_allows(const Dsv41Grammar &grammar, const Dsv41GrammarVocab &vocab, uint32_t state,
                                 size_t token) {
    const uint16_t flags = dsv41_grammar_flags(grammar, state);
    if ((flags & (dsv41_state_free | dsv41_state_ended)) != 0 || state == dsv41_state_dead) {
        return (flags & dsv41_state_free) != 0;
    }
    const size_t place_tokens = vocab.size() / dsv41_grammar_places, place = token / place_tokens;
    const size_t bit = token % place_tokens;
    const uint8_t *slice =
        grammar.tables + grammar.masks_at +
        (size_t(dsv41_grammar_mask(grammar, state)) * dsv41_grammar_places + place) * dsv41_mask_slice_bytes;
    return (slice[bit / 8] >> bit % 8 & 1) != 0;
}

// The walk of a host that validates what a device sampled free: whether `state` allows `token`, and where it does
// the state after it. A token the vocabulary does not hold is allowed nowhere. The masks leave a long token out of
// every state that is not free, where a chip's line cannot walk it; a free sample commits one all the same (a run
// of spaces, a rule of dashes), so the host walks its symbols whole and it is allowed where they do not end dead.
inline bool dsv41_grammar_take(const Dsv41Grammar &grammar, const Dsv41GrammarVocab &vocab, uint32_t &state,
                               int32_t token) {
    if (token < 0 || size_t(token) >= vocab.size()) {
        return false;
    }
    const bool masked = (dsv41_grammar_flags(grammar, state) & dsv41_state_free) == 0;
    if (masked && vocab.is_long(size_t(token))) {
        const auto [symbols, count] = vocab.whole(size_t(token));
        const uint32_t next = dsv41_grammar_walk(grammar, state, symbols, count);
        state = next == dsv41_state_dead ? state : next;
        return next != dsv41_state_dead;
    }
    if (!dsv41_grammar_allows(grammar, vocab, state, size_t(token))) {
        return false;
    }
    state = dsv41_grammar_next(grammar, vocab, state, size_t(token));
    return true;
}

// Whether a reply is whole at `state`: the form takes the end token there and nothing else but JSON's white space,
// so it holds no more than the reply's end. A host that validates ends a reply there as one that stopped
// (Dsv41Finish::whole) when its next token is out of the form, which under a mask could not have come: text behind
// a JSON value or behind a call block, a code fence's closing. Anywhere else such a token breaks the reply
// (Dsv41Finish::form): inside a value or a block, and in a text that takes the end token and bars a token.
inline bool dsv41_grammar_whole(const Dsv41Grammar &grammar, uint32_t state) {
    const uint8_t *row = grammar.tables + grammar.rows_at + size_t(state) * dsv41_row_bytes;
    for (size_t symbol = 0; symbol < 256; ++symbol) {
        const bool taken = dsv41_grammar_word(row + symbol * 2) != dsv41_state_dead;
        const bool space = symbol == ' ' || symbol == '\t' || symbol == '\n' || symbol == '\r';
        if (symbol == dsv41_symbol_end ? !taken : taken && !space) {
            return false;
        }
    }
    return true;
}

// Whether a reply held to `grammar` may begin its content with an object's brace, behind its reasoning where it has
// one (`thinking`). A response schema's form that takes none holds a value the model does not write: under the
// release's template it writes an object whatever the schema says.
inline bool dsv41_grammar_takes_object(const Dsv41Grammar &grammar, bool thinking) {
    const uint8_t leave = dsv41_symbol_think_end, brace = '{';
    const uint32_t content = thinking ? dsv41_grammar_walk(grammar, grammar.start, &leave, 1) : grammar.start;
    return dsv41_grammar_walk(grammar, content, &brace, 1) != dsv41_state_dead;
}

// The keywords a refusal names in the compiler's own words, where it names none as the request wrote it.
inline constexpr std::string_view dsv41_own_keywords[] = {"$ref",       "anyOf",    "enum", "namespace",
                                                          "parameters", "required", "type"};

// Where a refusal's keyword lies. The forms' cache keeps this and never a view: a place holds no byte of a request
// and outlives it.
struct Dsv41KeywordPlace {
    enum class Home : uint8_t {
        none,   // The refusal names no keyword.
        own,    // dsv41_own_keywords[at].
        schema, // From byte `at` of the ask's schema, of its named tool or of its tools.
        tool,
        tools,
        unknown, // In none of them.
    };
    Home home = Home::none;
    size_t at = 0;
};

inline bool dsv41_lies_in(std::string_view view, std::string_view text) {
    const std::less_equal<const char *> ordered;
    return !text.empty() && ordered(text.data(), view.data()) &&
           ordered(view.data() + view.size(), text.data() + text.size());
}

// The compiled forms of the requests in flight and of earlier ones, each under the SHA-256 of its tenant's key and
// of what it was compiled from. The tables lie in one pool laid at startup, each at the lowest place that holds it.
// An entry no request holds gives way, the least lately taken first, when an entry or the pool's room is wanted. A
// compile that fails is kept as its refusal, so that the same tools are not compiled again for each request.
class Dsv41GrammarCache {
  public:
    struct Entry {
        enum class State : uint8_t {
            free,
            compiling, // A worker makes it: who else wants it waits.
            ready,
        };
        State state = State::free;
        unsigned char key[32] = {};
        uint32_t holds = 0;
        uint64_t taken = 0;
        size_t at = 0, bytes = 0; // Its tables in the pool; a refusal and a form that holds nothing have none.
        Dsv41Compiled result{};   // Without its keyword, which was a view of the request that compiled.
        Dsv41KeywordPlace keyword{};
        size_t keyword_size = 0;
        Dsv41Grammar grammar{};
        // SHA-256 of its tables, made once by finish(): what another host's compile of the same ask is held to.
        // Zeros with no tables.
        unsigned char tables_hash[32] = {};
    };

    Dsv41GrammarCache(size_t entries, size_t pool_bytes) : entries_(entries), pool_(pool_bytes) {}

    // The entry of `key`, held once more: one that is ready, or with `fresh` a new one, which the caller compiles
    // and finishes. -1: every entry is held by a request.
    int32_t take(const unsigned char *key, bool &fresh) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (Entry *found = find(key); found; found = find(key)) {
            if (found->state == Entry::State::ready) {
                ++found->holds;
                found->taken = ++clock_;
                fresh = false;
                return int32_t(found - entries_.data());
            }
            made_.wait(lock);
        }
        Entry *room = unheld([](const Entry &entry) { return entry.state == Entry::State::free; });
        room = room ? room : unheld([](const Entry &entry) { return entry.state == Entry::State::ready; });
        if (!room) {
            return -1;
        }
        *room = Entry{};
        room->state = Entry::State::compiling;
        std::copy_n(key, sizeof(room->key), room->key);
        room->holds = 1;
        room->taken = ++clock_;
        fresh = true;
        return int32_t(room - entries_.data());
    }

    // Lays a fresh entry's result and copies its tables into the pool. A refusal whose keyword has no known place
    // is kept as lost_keyword. False: the pool has no room for the tables beside those requests hold; the entry is
    // given up.
    bool finish(int32_t index, const Dsv41Compiled &result, const Dsv41KeywordPlace &keyword, const uint8_t *tables) {
        std::unique_lock<std::mutex> lock(mutex_);
        Entry &entry = entries_[size_t(index)];
        entry.result = result;
        entry.keyword = keyword;
        entry.keyword_size = result.keyword.size();
        entry.result.keyword = {};
        if (keyword.home == Dsv41KeywordPlace::Home::unknown) {
            entry.result.error = Dsv41GrammarError::lost_keyword;
        }
        const size_t bytes = result.error == Dsv41GrammarError::none ? result.bytes : 0;
        size_t at = bytes != 0 ? gap(bytes) : 0;
        while (at == no_gap) {
            Entry *old = unheld([](const Entry &one) { return one.state == Entry::State::ready && one.bytes != 0; });
            if (!old) {
                entry = Entry{};
                made_.notify_all();
                return false;
            }
            *old = Entry{};
            at = gap(bytes);
        }
        entry.at = at;
        entry.bytes = bytes;
        if (bytes != 0) {
            // The entry is not ready and its room is taken: nobody reads or moves it while the lock is away.
            lock.unlock();
            std::memcpy(pool_.data() + at, tables, bytes);
            Sha256 sha;
            sha.add(pool_.data() + at, bytes);
            const Sha256::Digest hash = sha.finish();
            lock.lock();
            std::copy(hash.begin(), hash.end(), entry.tables_hash);
            if (!dsv41_grammar_open(pool_.data() + at, bytes, entry.grammar)) {
                entry.result.error = Dsv41GrammarError::dead_state;
            }
        }
        entry.state = Entry::State::ready;
        made_.notify_all();
        return true;
    }

    void release(int32_t index) {
        const std::lock_guard<std::mutex> lock(mutex_);
        --entries_[size_t(index)].holds;
    }

    // The holds not yet released.
    size_t held() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        size_t holds = 0;
        for (const Entry &entry : entries_) {
            holds += entry.holds;
        }
        return holds;
    }

    // An entry its caller holds: it does not change until the release.
    const Entry &entry(int32_t index) const {
        return entries_[size_t(index)];
    }

  private:
    static constexpr size_t no_gap = SIZE_MAX;

    Entry *find(const unsigned char *key) {
        for (Entry &entry : entries_) {
            if (entry.state != Entry::State::free && std::equal(key, key + sizeof(entry.key), entry.key)) {
                return &entry;
            }
        }
        return nullptr;
    }

    // The entry no request holds that `wanted` takes, the least lately taken of them.
    template<class Wanted> Entry *unheld(Wanted wanted) {
        Entry *least = nullptr;
        for (Entry &entry : entries_) {
            if (entry.holds == 0 && wanted(entry) && (!least || entry.taken < least->taken)) {
                least = &entry;
            }
        }
        return least;
    }

    // The lowest place of `bytes` free bytes among the tables laid. A pass moves past one table at least, so the
    // passes are the entries at most: the limit `grammars` bounds their square.
    size_t gap(size_t bytes) const {
        size_t at = 0;
        for (bool moved = true; moved;) {
            moved = false;
            for (const Entry &entry : entries_) {
                if (entry.bytes != 0 && at < entry.at + entry.bytes && entry.at < at + bytes) {
                    at = entry.at + entry.bytes;
                    moved = true;
                }
            }
        }
        return bytes <= pool_.size() && at <= pool_.size() - bytes ? at : no_gap;
    }

    mutable std::mutex mutex_;
    std::condition_variable made_;
    std::vector<Entry> entries_;
    std::vector<uint8_t> pool_;
    uint64_t clock_ = 0;
};

inline Dsv41KeywordPlace dsv41_keyword_place(std::string_view keyword, const Dsv41GrammarAsk &ask) {
    using Home = Dsv41KeywordPlace::Home;
    if (keyword.empty()) {
        return {Home::none, 0};
    }
    const std::pair<Home, std::string_view> texts[] = {
        {Home::schema, ask.schema}, {Home::tool, ask.tool}, {Home::tools, ask.tools}};
    for (const auto &[home, text] : texts) {
        if (dsv41_lies_in(keyword, text)) {
            return {home, size_t(keyword.data() - text.data())};
        }
    }
    const auto own = std::find(std::begin(dsv41_own_keywords), std::end(dsv41_own_keywords), keyword);
    return own != std::end(dsv41_own_keywords) ? Dsv41KeywordPlace{Home::own, size_t(own - dsv41_own_keywords)}
                                               : Dsv41KeywordPlace{Home::unknown, 0};
}

// A kept refusal's keyword: the compiler's own, or the one in the text of the request in hand, which is the text
// that was compiled, byte for byte.
inline std::string_view dsv41_keyword_of(const Dsv41GrammarCache::Entry &entry, const Dsv41GrammarAsk &ask) {
    using Home = Dsv41KeywordPlace::Home;
    const Dsv41KeywordPlace &place = entry.keyword;
    if (place.home == Home::own) {
        return place.at < std::size(dsv41_own_keywords) ? dsv41_own_keywords[place.at] : std::string_view();
    }
    const std::string_view text = place.home == Home::schema  ? ask.schema
                                  : place.home == Home::tool  ? ask.tool
                                  : place.home == Home::tools ? ask.tools
                                                              : std::string_view();
    return place.at <= text.size() ? text.substr(place.at, entry.keyword_size) : std::string_view();
}

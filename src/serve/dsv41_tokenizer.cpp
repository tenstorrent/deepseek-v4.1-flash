// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_tokenizer.h"

#include "common/json.h"
#include "common/unicode_tables.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

// The codepoint at `offset`, advancing it; invalid bytes decode to U+FFFD.
uint32_t next_utf8(std::string_view text, size_t &offset) {
    const uint8_t first = uint8_t(text[offset++]);
    if (first < 0x80) {
        return first;
    }
    int extra = 0;
    uint32_t result = 0;
    if ((first & 0xe0) == 0xc0) {
        extra = 1;
        result = first & 0x1f;
    } else if ((first & 0xf0) == 0xe0) {
        extra = 2;
        result = first & 0x0f;
    } else if ((first & 0xf8) == 0xf0) {
        extra = 3;
        result = first & 0x07;
    } else {
        return 0xfffd;
    }
    if (offset + size_t(extra) > text.size()) {
        offset = text.size();
        return 0xfffd;
    }
    for (int i = 0; i < extra; ++i) {
        const uint8_t byte = uint8_t(text[offset]);
        if ((byte & 0xc0) != 0x80) {
            return 0xfffd;
        }
        ++offset;
        result = (result << 6) | (byte & 0x3f);
    }
    return result;
}

// The character the ByteLevel pre-tokenizer writes for `byte`: itself when printable, else 256 and up in byte order.
uint32_t byte_codepoint(uint8_t byte) {
    if ((byte >= '!' && byte <= '~') || (byte >= 0xa1 && byte <= 0xac) || (byte >= 0xae)) {
        return byte;
    }
    uint32_t extra = 0;
    for (uint32_t b = 0; b < byte; ++b) {
        if (!((b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || b >= 0xae)) {
            ++extra;
        }
    }
    return 256 + extra;
}

std::string read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open " + path);
    }
    std::ostringstream out;
    out << file.rdbuf();
    if (!file && !file.eof()) {
        throw std::runtime_error("cannot read " + path);
    }
    return out.str();
}

// The Split pre-tokenizers of the DeepSeek-V4.1 tokenizer.json, in order, each isolating its matches.
constexpr std::string_view dsv41_split_patterns[3] = {
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| "
    "?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
};

// The offset of the first byte of `text` that is not well-formed UTF-8 (an overlong form, a surrogate and a codepoint
// past U+10FFFF are not), or its size.
size_t utf8_prefix(std::string_view text) {
    size_t i = 0;
    while (i < text.size()) {
        const uint8_t lead = uint8_t(text[i]);
        if (lead < 0x80) {
            ++i;
            continue;
        }
        size_t extra = 0;
        uint8_t low = 0x80;
        uint8_t high = 0xbf;
        if (lead >= 0xc2 && lead <= 0xdf) {
            extra = 1;
        } else if (lead >= 0xe0 && lead <= 0xef) {
            extra = 2;
            low = lead == 0xe0 ? 0xa0 : 0x80;
            high = lead == 0xed ? 0x9f : 0xbf;
        } else if (lead >= 0xf0 && lead <= 0xf4) {
            extra = 3;
            low = lead == 0xf0 ? 0x90 : 0x80;
            high = lead == 0xf4 ? 0x8f : 0xbf;
        } else {
            return i;
        }
        if (text.size() - i <= extra || uint8_t(text[i + 1]) < low || uint8_t(text[i + 1]) > high) {
            return i;
        }
        for (size_t k = 2; k <= extra; ++k) {
            if ((uint8_t(text[i + k]) & 0xc0) != 0x80) {
                return i;
            }
        }
        i += extra + 1;
    }
    return i;
}

constexpr UnicodeClass unicode_class(uint32_t codepoint) {
    size_t low = 0;
    size_t high = std::size(unicode_classes);
    while (high - low > 1) {
        const size_t middle = (low + high) / 2;
        if (unicode_classes[middle].first <= codepoint) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return unicode_classes[low].value;
}

constexpr std::array<UnicodeClass, 128> ascii_classes = [] {
    std::array<UnicodeClass, 128> classes{};
    for (uint32_t c = 0; c < classes.size(); ++c) {
        classes[c] = unicode_class(c);
    }
    return classes;
}();

struct Character {
    uint32_t codepoint;
    uint32_t bytes;
    UnicodeClass value;
};

// The character at byte `i` of well-formed UTF-8. Inlined at every call: returned as a call's value its fields go
// through the stack in stores of unlike widths, and the loads behind them wait those out (4 of 5 of an encode).
[[gnu::always_inline]] inline Character character_at(std::string_view text, size_t i) {
    const uint8_t lead = uint8_t(text[i]);
    if (lead < 0x80) {
        return {lead, 1, ascii_classes[lead]};
    }
    const uint32_t bytes = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    uint32_t codepoint = lead & (0x7fu >> bytes);
    for (uint32_t k = 1; k < bytes; ++k) {
        codepoint = codepoint << 6 | (uint8_t(text[i + k]) & 0x3f);
    }
    return {codepoint, bytes, unicode_class(codepoint)};
}

bool number(const Character &c) {
    return c.value == UnicodeClass::number;
}

bool cjk(const Character &c) {
    return (c.codepoint >= 0x4e00 && c.codepoint <= 0x9fa5) || (c.codepoint >= 0x3040 && c.codepoint <= 0x30ff);
}

bool letter_or_mark(const Character &c) {
    return c.value == UnicodeClass::letter || c.value == UnicodeClass::mark;
}

bool punctuation_or_symbol(const Character &c) {
    return c.value == UnicodeClass::punctuation || c.value == UnicodeClass::symbol;
}

bool line_break(const Character &c) {
    return c.codepoint == '\r' || c.codepoint == '\n';
}

bool ascii_letter(const Character &c) {
    return (c.codepoint >= 'A' && c.codepoint <= 'Z') || (c.codepoint >= 'a' && c.codepoint <= 'z');
}

bool ascii_punctuation(const Character &c) {
    const uint32_t x = c.codepoint;
    return (x >= 0x21 && x <= 0x2f) || (x >= 0x3a && x <= 0x40) || (x >= 0x5b && x <= 0x60) || (x >= 0x7b && x <= 0x7e);
}

// The byte after the run of at most `limit` characters from `i` that `in_run` holds for.
template<class Predicate> size_t run_end(std::string_view piece, size_t i, Predicate in_run, size_t limit = SIZE_MAX) {
    for (size_t count = 0; i < piece.size() && count < limit; ++count) {
        const Character c = character_at(piece, i);
        if (!in_run(c)) {
            break;
        }
        i += c.bytes;
    }
    return i;
}

// Each matcher returns the byte after the pattern's match at byte `i` of a piece, or `i` when there is none.
size_t match_numbers(std::string_view piece, size_t i) {
    return run_end(piece, i, number, 3);
}

size_t match_cjk(std::string_view piece, size_t i) {
    return run_end(piece, i, cjk);
}

// The third pattern's alternatives in order; the lookahead sees the end of the piece as the end of the text.
size_t match_words(std::string_view piece, size_t i) {
    const Character c = character_at(piece, i);
    const size_t second = i + c.bytes;
    // The character after `c`, or one no alternative takes.
    const Character d = second < piece.size() ? character_at(piece, second) : Character{0, 0, UnicodeClass::other};
    if (ascii_punctuation(c) && ascii_letter(d)) {
        return run_end(piece, second, ascii_letter);
    }
    const bool prefix = !line_break(c) && c.value != UnicodeClass::letter && !punctuation_or_symbol(c);
    if (prefix && letter_or_mark(d)) {
        return run_end(piece, second, letter_or_mark);
    }
    if (letter_or_mark(c)) {
        return run_end(piece, i, letter_or_mark);
    }
    if (punctuation_or_symbol(c) || (c.codepoint == ' ' && punctuation_or_symbol(d))) {
        const size_t symbols = run_end(piece, punctuation_or_symbol(c) ? i : second, punctuation_or_symbol);
        return run_end(piece, symbols, line_break);
    }
    // \s*[\r\n]+ ends after the run's last line break; then \s+(?!\S) leaves the last space before a non-space.
    size_t n = i;
    size_t last = i;
    size_t after_break = 0;
    while (n < piece.size()) {
        const Character s = character_at(piece, n);
        if (s.value != UnicodeClass::space) {
            break;
        }
        last = n;
        n += s.bytes;
        if (line_break(s)) {
            after_break = n;
        }
    }
    if (after_break) {
        return after_break;
    }
    return n < piece.size() && last > i ? last : n;
}

// Calls `emit` on the pieces of `text` in order, each match of `match` and the text between two matches, as a Split
// pre-tokenizer with Isolated behavior.
template<class Match, class Emit> void split_isolated(std::string_view text, Match match, Emit emit) {
    size_t gap = 0;
    size_t i = 0;
    while (i < text.size()) {
        const size_t n = match(text, i);
        if (n == i) {
            i += character_at(text, i).bytes;
            continue;
        }
        if (gap < i) {
            emit(text.substr(gap, i - gap));
        }
        emit(text.substr(i, n - i));
        i = n;
        gap = n;
    }
    if (gap < text.size()) {
        emit(text.substr(gap));
    }
}

// HF's merge queue order: the lowest rank first, then the leftmost position.
struct BpeLater {
    bool operator()(const Dsv41Merge &a, const Dsv41Merge &b) const {
        return a.rank > b.rank || (a.rank == b.rank && a.position > b.position);
    }
};

uint64_t pair_key(int32_t left, int32_t right) {
    return uint64_t(uint32_t(left)) << 32 | uint32_t(right);
}

// The memo's slot of `piece` (FNV-1a of its bytes); none without a memo or for a piece longer than a slot holds.
Dsv41PieceMemo *memo_slot(std::vector<Dsv41PieceMemo> &memo, std::string_view piece) {
    if (memo.empty() || piece.size() > Dsv41PieceMemo::most_bytes) {
        return nullptr;
    }
    uint64_t hash = 0xcbf29ce484222325ull;
    for (const char c : piece) {
        hash = (hash ^ uint8_t(c)) * 0x100000001b3ull;
    }
    return &memo[hash & (memo.size() - 1)];
}

bool memo_holds(const Dsv41PieceMemo &memo, std::string_view piece) {
    return memo.bytes == piece.size() && std::memcmp(memo.piece, piece.data(), piece.size()) == 0;
}

// Keeps `piece`'s merged ids (the list from 0 by `next`) in `memo`, which a piece of more ids leaves empty.
void memo_keep(Dsv41PieceMemo &memo, std::string_view piece, const int32_t *ids, const int32_t *next) {
    memo.bytes = 0;
    size_t count = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) {
        if (count == Dsv41PieceMemo::most_ids) {
            return;
        }
        memo.ids[count++] = ids[i];
    }
    memo.count = uint8_t(count);
    memo.bytes = uint8_t(piece.size());
    std::memcpy(memo.piece, piece.data(), piece.size());
}

const Json &field_of(const Json &object, std::string_view key) {
    const Json *value = object.type == Json::Type::object ? object.find(key) : nullptr;
    if (!value) {
        throw std::runtime_error("tokenizer.json: missing field " + std::string(key));
    }
    return *value;
}

void expect(bool condition, const std::string &what) {
    if (!condition) {
        throw std::runtime_error("tokenizer.json: unsupported " + what);
    }
}

bool is_null(const Json &value) {
    return value.type == Json::Type::null;
}

bool is_false(const Json &value) {
    return value.type == Json::Type::boolean && !value.boolean;
}

bool has_type(const Json &value, std::string_view type) {
    const Json *found = value.type == Json::Type::object ? value.find("type") : nullptr;
    return found && found->type == Json::Type::string && found->text == type;
}

void check_components(const Json &doc) {
    expect(is_null(field_of(doc, "truncation")) && is_null(field_of(doc, "padding")), "truncation or padding");
    const Json &normalizer = field_of(doc, "normalizer");
    expect(is_null(normalizer) || (has_type(normalizer, "Sequence") &&
                                   json_field(normalizer, "normalizers", Json::Type::array).items.empty()),
           "normalizer");
    const Json &pre = field_of(doc, "pre_tokenizer");
    expect(has_type(pre, "Sequence"), "pre_tokenizer");
    const std::vector<Json> &steps = json_field(pre, "pretokenizers", Json::Type::array).items;
    expect(steps.size() == 4, "pre_tokenizer sequence");
    for (size_t i = 0; i < 3; ++i) {
        const Json &step = steps[i];
        const Json &pattern = json_field(step, "pattern", Json::Type::object);
        const Json *regex = pattern.find("Regex");
        expect(has_type(step, "Split") && pattern.fields.size() == 1 && regex && regex->type == Json::Type::string &&
                   regex->text == dsv41_split_patterns[i] &&
                   json_field(step, "behavior", Json::Type::string).text == "Isolated" &&
                   is_false(field_of(step, "invert")),
               "pre_tokenizer split " + std::to_string(i));
    }
    expect(has_type(steps[3], "ByteLevel") && is_false(field_of(steps[3], "add_prefix_space")) &&
               is_false(field_of(steps[3], "use_regex")),
           "pre_tokenizer byte level");
    // The ByteLevel post-processor only adjusts offsets.
    const Json &post = field_of(doc, "post_processor");
    expect(is_null(post) || has_type(post, "ByteLevel"), "post_processor");
    expect(has_type(field_of(doc, "decoder"), "ByteLevel"), "decoder");
    const Json &model = field_of(doc, "model");
    const Json *ignore_merges = model.find("ignore_merges");
    expect(has_type(model, "BPE") && is_null(field_of(model, "dropout")) && is_null(field_of(model, "unk_token")) &&
               is_null(field_of(model, "continuing_subword_prefix")) &&
               is_null(field_of(model, "end_of_word_suffix")) && is_false(field_of(model, "fuse_unk")) &&
               is_false(field_of(model, "byte_fallback")) && (!ignore_merges || is_false(*ignore_merges)),
           "model options");
}

} // namespace

Dsv41Tokenizer::Dsv41Tokenizer(const std::string &path) : Dsv41Tokenizer(parse_json(read_file(path))) {}

Dsv41Tokenizer::Dsv41Tokenizer(const Json &doc) {
    check_components(doc);
    const Json &model = field_of(doc, "model");
    const Json &vocab = json_field(model, "vocab", Json::Type::object);
    const std::vector<Json> &added = json_field(doc, "added_tokens", Json::Type::array).items;

    // Ids must be dense; an added token takes precedence over a model token with its id, as in HF's decode.
    std::unordered_map<std::string, int32_t> ids;
    ids.reserve(vocab.fields.size());
    std::vector<std::string_view> model_tokens;
    for (const auto &[token, value] : vocab.fields) {
        const int32_t id = int32_t(json_integer(value, 0, std::numeric_limits<int32_t>::max() - 1));
        if (!ids.emplace(token, id).second) {
            throw std::runtime_error("tokenizer.json: duplicate vocab token");
        }
        if (size_t(id) >= model_tokens.size()) {
            model_tokens.resize(size_t(id) + 1);
        }
        model_tokens[size_t(id)] = token;
    }
    size_t count = model_tokens.size();
    for (const Json &token : added) {
        count = std::max(count, size_t(json_integer(json_field(token, "id", Json::Type::number), 0,
                                                    std::numeric_limits<int32_t>::max() - 1)) +
                                    1);
    }
    std::array<int16_t, 512> byte_of;
    byte_of.fill(-1);
    for (uint32_t byte = 0; byte < 256; ++byte) {
        const uint32_t codepoint = byte_codepoint(uint8_t(byte));
        byte_of[codepoint] = int16_t(byte);
        std::string symbol;
        append_utf8(symbol, codepoint);
        const auto found = ids.find(symbol);
        if (found == ids.end()) {
            throw std::runtime_error("tokenizer.json: a byte has no token");
        }
        byte_ids_[byte] = found->second;
    }
    // The ByteLevel decoder maps a token's characters back to bytes, or keeps its UTF-8 when one has no byte.
    auto decoded = [&](std::string_view token) {
        std::string out;
        for (size_t offset = 0; offset < token.size();) {
            const uint32_t codepoint = next_utf8(token, offset);
            if (codepoint >= byte_of.size() || byte_of[codepoint] < 0) {
                return std::string(token);
            }
            out.push_back(char(byte_of[codepoint]));
        }
        return out;
    };
    pieces_.resize(count);
    special_.assign(count, 0);
    std::vector<uint8_t> present(count, 0);
    for (size_t id = 0; id < model_tokens.size(); ++id) {
        if (!model_tokens[id].empty()) {
            pieces_[id] = decoded(model_tokens[id]);
            present[id] = 1;
        }
    }
    for (const Json &token : added) {
        const size_t id = size_t(json_integer(json_field(token, "id", Json::Type::number), 0, int64_t(count)));
        const std::string &content = json_field(token, "content", Json::Type::string).text;
        expect(!content.empty() && is_false(field_of(token, "single_word")) && is_false(field_of(token, "lstrip")) &&
                   is_false(field_of(token, "rstrip")),
               "added token options");
        // HF decodes an added token through the ByteLevel decoder in some versions and as written in others.
        expect(decoded(content) == content, "added token with byte-level characters");
        pieces_[id] = content;
        present[id] = 1;
        special_[id] = json_field(token, "special", Json::Type::boolean).boolean ? 1 : 0;
        AddedTrie &trie = json_field(token, "normalized", Json::Type::boolean).boolean ? normalized_added_ : raw_added_;
        uint32_t node = 0;
        for (const char c : content) {
            const auto [edge, inserted] =
                trie.edges.emplace(uint64_t(node) << 8 | uint8_t(c), uint32_t(trie.ids.size()));
            if (inserted) {
                trie.ids.push_back(-1);
            }
            node = edge->second;
        }
        trie.begins[uint8_t(content.front())] = 1;
        if (trie.ids[node] >= 0) {
            throw std::runtime_error("tokenizer.json: duplicate added token " + content);
        }
        trie.ids[node] = int32_t(id);
    }
    if (std::find(present.begin(), present.end(), 0) != present.end()) {
        throw std::runtime_error("tokenizer.json: token ids are not dense");
    }

    // A later duplicate pair overwrites an earlier one, as in HF's merge map.
    const std::vector<Json> &merges = json_field(model, "merges", Json::Type::array).items;
    merges_.reserve(merges.size());
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        std::string left, right;
        if (merges[rank].type == Json::Type::string) {
            const std::string &text = merges[rank].text;
            const size_t space = text.find(' ');
            expect(space != std::string::npos && text.find(' ', space + 1) == std::string::npos, "merge " + text);
            left = text.substr(0, space);
            right = text.substr(space + 1);
        } else {
            expect(merges[rank].type == Json::Type::array && merges[rank].items.size() == 2 &&
                       merges[rank].items[0].type == Json::Type::string &&
                       merges[rank].items[1].type == Json::Type::string,
                   "merge entry");
            left = merges[rank].items[0].text;
            right = merges[rank].items[1].text;
        }
        const auto a = ids.find(left);
        const auto b = ids.find(right);
        const auto merged = ids.find(left + right);
        if (a == ids.end() || b == ids.end() || merged == ids.end()) {
            throw std::runtime_error("tokenizer.json: merge " + left + " " + right + " has no token");
        }
        merges_.insert_or_assign(pair_key(a->second, b->second), std::pair(int32_t(rank), merged->second));
    }
}

Dsv41TokenizerScratch::Dsv41TokenizerScratch(size_t piece_bytes_) : piece_bytes(piece_bytes_) {
    if (piece_bytes == 0 || piece_bytes > size_t(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("a tokenizer scratch holds a piece of 1 byte to 2 GB");
    }
    ids.resize(piece_bytes);
    previous.resize(piece_bytes);
    next.resize(piece_bytes);
    queue.resize(3 * piece_bytes);
}

Dsv41TokenizerScratch::Dsv41TokenizerScratch(size_t piece_bytes_, size_t memo_pieces)
    : Dsv41TokenizerScratch(piece_bytes_) {
    if (!std::has_single_bit(memo_pieces)) {
        throw std::runtime_error("a tokenizer scratch's memo holds a power of two of pieces");
    }
    memo.resize(memo_pieces);
}

const char *dsv41_encode_error_name(Dsv41EncodeError error) {
    switch (error) {
        case Dsv41EncodeError::none:
            return "none";
        case Dsv41EncodeError::not_utf8:
            return "the text is not UTF-8";
        case Dsv41EncodeError::ids_full:
            return "the text has more tokens than the ids buffer holds";
        case Dsv41EncodeError::piece_too_long:
            return "the text has an unbroken run longer than the tokenizer's scratch";
    }
    return "unknown";
}

// An encode in progress: where its ids go, and the first thing it refused.
struct Dsv41Tokenizer::Encode {
    int32_t *ids;
    size_t capacity;
    Dsv41TokenizerScratch &scratch;
    size_t count = 0;
    Dsv41EncodeError error = Dsv41EncodeError::none;

    Dsv41SpanMemo *memo = nullptr;
    uint64_t tenant = 0;

    void push(int32_t id) {
        if (count == capacity) {
            error = Dsv41EncodeError::ids_full;
            return;
        }
        ids[count++] = id;
    }
};

Dsv41SpanMemo::Dsv41SpanMemo(const Dsv41Tokenizer &tokenizer, Dsv41TokenizerScratch &scratch)
    : tokenizer_(tokenizer), scratch_(scratch), slots_(4096), data_(slots_.size() * words_per_slot) {}

Dsv41Encoded Dsv41SpanMemo::encode(uint64_t tenant, std::string_view text, int32_t *ids, size_t capacity) {
    hits = reused = 0;
    const size_t valid = utf8_prefix(text);
    if (valid != text.size()) return {Dsv41EncodeError::not_utf8, 0, valid};
    Dsv41Tokenizer::Encode run{ids, capacity, scratch_};
    run.memo = this;
    run.tenant = tenant;
    tokenizer_.encode_added(text, false, run);
    return {run.error, run.count, 0};
}

Dsv41Encoded Dsv41Tokenizer::encode(std::string_view text, int32_t *ids, size_t capacity,
                                    Dsv41TokenizerScratch &scratch) const {
    const size_t valid = utf8_prefix(text);
    if (valid != text.size()) {
        return {Dsv41EncodeError::not_utf8, 0, valid};
    }
    Encode run{ids, capacity, scratch};
    encode_added(text, false, run);
    return {run.error, run.count, 0};
}

// Splits `text` at the leftmost-longest matches of the raw added tokens, then the rest at the normalized ones (the
// normalizer is the identity), then pre-tokenizes and encodes the text between them.
void Dsv41Tokenizer::encode_added(std::string_view text, bool normalized, Encode &run) const {
    const AddedTrie &trie = normalized ? normalized_added_ : raw_added_;
    const auto between = [&](std::string_view gap) {
        if (normalized) {
            encode_ordinary(gap, run);
        } else {
            encode_added(gap, true, run);
        }
    };
    size_t gap = 0;
    size_t i = 0;
    while (i < text.size()) {
        if (!trie.begins[uint8_t(text[i])]) {
            ++i;
            continue;
        }
        uint32_t node = 0;
        size_t match_end = 0;
        int32_t match_id = -1;
        for (size_t j = i; j < text.size(); ++j) {
            const auto edge = trie.edges.find(uint64_t(node) << 8 | uint8_t(text[j]));
            if (edge == trie.edges.end()) {
                break;
            }
            node = edge->second;
            if (trie.ids[node] >= 0) {
                match_end = j + 1;
                match_id = trie.ids[node];
            }
        }
        if (match_id < 0) {
            ++i;
            continue;
        }
        if (gap < i) {
            between(text.substr(gap, i - gap));
        }
        run.push(match_id);
        i = match_end;
        gap = match_end;
    }
    if (gap < text.size()) {
        between(text.substr(gap));
    }
}

void Dsv41Tokenizer::encode_ordinary(std::string_view text, Encode &run) const {
    // After both added-token passes, use only guaranteed boundaries.
    // A digit after ASCII non-number begins match_numbers. A space after
    // an ASCII letter cannot be part of that letter's match_words run.
    // Keep the space with the suffix, including its original lookahead.
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    const auto letter = [](char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); };
    if (run.memo) {
        size_t start = 0;
        for (size_t i = 3072; i < text.size(); ++i) {
            if ((text[i] == ' ' && letter(text[i - 1])) ||
                (digit(text[i]) && uint8_t(text[i - 1]) < 128 && !digit(text[i - 1]))) {
                encode_span(text.substr(start, i - start), run);
                start = i;
                i += 3071;
            }
        }
        text.remove_prefix(start);
    }
    encode_span(text, run);
}

void Dsv41Tokenizer::encode_span(std::string_view text, Encode &run) const {
    Dsv41SpanMemo::Slot *slot = nullptr;
    int32_t *base = nullptr;
    constexpr size_t space = Dsv41SpanMemo::words_per_slot;
    const size_t before = run.count, text_words = (text.size() + 3u) / 4u;
    if (run.memo && run.error == Dsv41EncodeError::none && text.size() >= 128u && text_words < space) {
        constexpr size_t ways = Dsv41SpanMemo::ways;
        const size_t hash = std::hash<std::string_view>{}(text) ^ run.tenant;
        const size_t first = (hash % (run.memo->slots_.size() / ways)) * ways;
        for (size_t i = first; i < first + ways; ++i) {
            auto &entry = run.memo->slots_[i];
            int32_t *data = run.memo->data_.data() + i * space;
            if (entry.tenant == run.tenant && entry.bytes == text.size() &&
                std::memcmp(data, text.data(), text.size()) == 0) {
                if (entry.count <= run.capacity - before) {
                    std::copy_n(data + text_words, entry.count, run.ids + before);
                    run.count += entry.count;
                    ++run.memo->hits;
                    run.memo->reused += entry.count;
                    entry.used = ++run.memo->access_;
                    return;
                }
                slot = nullptr;
                break;
            }
            if (!slot || entry.used < slot->used) {
                slot = &entry;
                base = data;
            }
        }
    }
    const auto word = [&](std::string_view piece) { encode_word(piece, run); };
    const auto words = [&](std::string_view piece) { split_isolated(piece, match_words, word); };
    const auto cjk_runs = [&](std::string_view piece) { split_isolated(piece, match_cjk, words); };
    split_isolated(text, match_numbers, cjk_runs);
    if (slot && run.error == Dsv41EncodeError::none && run.count - before <= space - text_words) {
        std::memcpy(base, text.data(), text.size());
        std::copy(run.ids + before, run.ids + run.count, base + text_words);
        *slot = {run.tenant, ++run.memo->access_, text.size(), run.count - before};
    }
}

// HF's BPE merge loop over the piece's bytes: pop the lowest (rank, position) pair, skip it when stale, merge it and
// queue the new pairs on either side.
void Dsv41Tokenizer::encode_word(std::string_view word, Encode &run) const {
    Dsv41TokenizerScratch &scratch = run.scratch;
    if (run.error != Dsv41EncodeError::none) {
        return;
    }
    if (word.size() > scratch.piece_bytes) {
        run.error = Dsv41EncodeError::piece_too_long;
        return;
    }
    Dsv41PieceMemo *memo = memo_slot(scratch.memo, word);
    if (memo != nullptr && memo_holds(*memo, word)) {
        for (size_t i = 0; i < memo->count; ++i) {
            run.push(memo->ids[i]);
        }
        return;
    }
    const int32_t n = int32_t(word.size());
    int32_t *ids = scratch.ids.data();
    int32_t *previous = scratch.previous.data();
    int32_t *next = scratch.next.data();
    Dsv41Merge *queue = scratch.queue.data();
    size_t queued = 0;
    for (int32_t i = 0; i < n; ++i) {
        ids[i] = byte_ids_[uint8_t(word[size_t(i)])];
        previous[i] = i - 1;
        next[i] = i + 1 < n ? i + 1 : -1;
    }
    auto push = [&](int32_t position) {
        const auto found = merges_.find(pair_key(ids[position], ids[next[position]]));
        if (found != merges_.end()) {
            queue[queued++] = {found->second.first, position, found->second.second};
            std::push_heap(queue, queue + queued, BpeLater());
        }
    };
    for (int32_t i = 0; i + 1 < n; ++i) {
        push(i);
    }
    while (queued) {
        std::pop_heap(queue, queue + queued, BpeLater());
        const Dsv41Merge top = queue[--queued];
        const int32_t at = top.position;
        // A merged-away byte holds -1.
        if (ids[at] < 0 || next[at] < 0) {
            continue;
        }
        const int32_t right = next[at];
        const auto found = merges_.find(pair_key(ids[at], ids[right]));
        if (found == merges_.end() || found->second.second != top.id) {
            continue;
        }
        ids[at] = top.id;
        ids[right] = -1;
        next[at] = next[right];
        if (next[at] >= 0) {
            previous[next[at]] = at;
        }
        if (previous[at] >= 0) {
            push(previous[at]);
        }
        if (next[at] >= 0) {
            push(at);
        }
    }
    for (int32_t i = 0; i >= 0; i = next[i]) {
        run.push(ids[i]);
    }
    if (memo != nullptr) {
        memo_keep(*memo, word, ids, next);
    }
}

const char *dsv41_decode_error_name(Dsv41DecodeError error) {
    switch (error) {
        case Dsv41DecodeError::none:
            return "none";
        case Dsv41DecodeError::unknown_token:
            return "the id is not a token of the vocabulary";
        case Dsv41DecodeError::output_full:
            return "the token has more bytes than the output buffer holds";
    }
    return "unknown";
}

Dsv41Decoded Dsv41Tokenizer::decode_to(int32_t token, char *output, size_t capacity, bool render_special) const {
    if (token < 0 || size_t(token) >= pieces_.size()) {
        return {Dsv41DecodeError::unknown_token, 0};
    }
    if (special_[size_t(token)] && !render_special) {
        return {Dsv41DecodeError::none, 0};
    }
    const std::string &piece = pieces_[size_t(token)];
    if (piece.size() > capacity) {
        return {Dsv41DecodeError::output_full, 0};
    }
    std::memcpy(output, piece.data(), piece.size());
    return {Dsv41DecodeError::none, piece.size()};
}

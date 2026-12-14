// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/json.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// A queued merge of two neighbours of a piece.
struct Dsv41Merge {
    int32_t rank;
    int32_t position;
    int32_t id;
};

// A piece an encode met and the ids its merges gave: a piece's ids are its bytes' alone, so a text's repeated pieces
// are merged once. `bytes` 0 is an empty slot.
struct Dsv41PieceMemo {
    static constexpr size_t most_bytes = 22, most_ids = 10;
    uint8_t bytes = 0, count = 0;
    char piece[most_bytes];
    int32_t ids[most_ids];
};

// An encode's working memory, allocated once at startup: the merge state of one pre-tokenized piece (an unbroken run
// of letters, digits, punctuation or spaces) of up to `piece_bytes` bytes, 48 bytes a byte. A text with a longer
// piece is refused, so a scratch as long as the longest text refuses none.
struct Dsv41TokenizerScratch {
    explicit Dsv41TokenizerScratch(size_t piece_bytes);
    // With a memo of `memo_pieces` pieces, a power of two, direct-mapped by a piece's hash.
    Dsv41TokenizerScratch(size_t piece_bytes, size_t memo_pieces);

    size_t piece_bytes;
    std::vector<int32_t> ids, previous, next; // By byte of the piece: its token and its neighbours.
    std::vector<Dsv41Merge> queue;            // A heap of at most three merges a byte.
    std::vector<Dsv41PieceMemo> memo;         // None without a memo.
};

// Why an encode refused its text: a request's fault, for a server to answer by name.
enum class Dsv41EncodeError {
    none,
    not_utf8,
    ids_full,
    piece_too_long,
};
const char *dsv41_encode_error_name(Dsv41EncodeError error);

struct Dsv41Encoded {
    Dsv41EncodeError error;
    size_t count; // The ids written: all of the text's without an error.
    size_t at;    // not_utf8: the offset of the first byte that is not.
};

// Why a decode refused its token.
enum class Dsv41DecodeError {
    none,
    unknown_token, // An id the vocabulary does not hold.
    output_full,   // The token's bytes are more than the buffer holds.
};
const char *dsv41_decode_error_name(Dsv41DecodeError error);

struct Dsv41Decoded {
    Dsv41DecodeError error;
    size_t size; // The bytes written; 0 with an error.
};

// The HF tokenizer.json of DeepSeek-V4.1-Flash: added tokens, no normalizer, three isolating regex splits, byte-level
// BPE and decoder, token for token as HF tokenizers encodes (no tokens added around the text) and decodes. The
// constructor rejects any component or option it does not implement exactly.
class Dsv41Tokenizer {
  public:
    explicit Dsv41Tokenizer(const std::string &path);
    // From the parsed file.
    explicit Dsv41Tokenizer(const Json &doc);

    // Writes the ids of `text` to `ids` and allocates nothing. HF's string input cannot hold invalid UTF-8: it is
    // refused.
    [[nodiscard]] Dsv41Encoded encode(std::string_view text, int32_t *ids, size_t capacity,
                                      Dsv41TokenizerScratch &scratch) const;
    // Writes the token's bytes to `output`; a special token's only when `render_special` (HF's skip_special_tokens
    // is the opposite). With an error nothing is written. Allocates nothing.
    [[nodiscard]] Dsv41Decoded decode_to(int32_t token, char *output, size_t capacity,
                                         bool render_special = true) const;
    size_t size() const {
        return pieces_.size();
    }

  private:
    // A byte trie of added tokens: edges by (node << 8 | byte), the token id ending at each node or -1, and the
    // bytes an added token begins with.
    struct AddedTrie {
        std::unordered_map<uint64_t, uint32_t> edges;
        std::vector<int32_t> ids{-1};
        std::array<uint8_t, 256> begins{};
    };
    friend class Dsv41SpanMemo;
    struct Encode;

    std::vector<std::string> pieces_; // Each token's decoded bytes.
    std::vector<uint8_t> special_;
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_; // (left << 32 | right) -> (rank, merged id).
    std::array<int32_t, 256> byte_ids_;
    AddedTrie raw_added_, normalized_added_;

    void encode_added(std::string_view text, bool normalized, Encode &run) const;
    void encode_ordinary(std::string_view text, Encode &run) const;
    void encode_span(std::string_view text, Encode &run) const;
    void encode_word(std::string_view word, Encode &run) const;
};

// One front loop, one tokenizer and one scratch limit. Records are
// ordinary spans after both added-token passes, never arbitrary byte cuts.
// A fixed set of slots bounds space. Encoding itself allocates nothing.
class Dsv41SpanMemo {
  public:
    Dsv41SpanMemo(const Dsv41Tokenizer &tokenizer, Dsv41TokenizerScratch &scratch);
    Dsv41Encoded encode(uint64_t tenant, std::string_view text, int32_t *ids, size_t capacity);
    size_t hits = 0, reused = 0;

  private:
    friend class Dsv41Tokenizer;
    const Dsv41Tokenizer &tokenizer_;
    Dsv41TokenizerScratch &scratch_;
    uint64_t access_ = 0;
    static constexpr size_t ways = 8;
    struct Slot {
        uint64_t tenant = 0, used = 0;
        size_t bytes = 0, count = 0;
    };
    static constexpr size_t words_per_slot = 4096u;
    std::vector<Slot> slots_;
    std::vector<int32_t> data_;
};

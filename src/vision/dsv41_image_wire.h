// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An image of a prompt on the host's wires: the ids its span's positions have
// among a prompt's ids, the span's rows as they travel behind the ids, and what the front asks the tower's server.

#pragma once

#include "vision/dsv41_tower_shape.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

static_assert(std::endian::native == std::endian::little);

// An image's span behind a prompt's ids: this, then `rows` rows of TT_TOWER_ROW BF16, the span's positions in
// their order (dsv41_tower.h: a start, each grid row and its newline, an end).
struct Dsv41ImageSpan {
    uint32_t magic;
    uint32_t t_h, t_w; // The token grid.
    uint32_t rows;     // dsv41_tower_span_tokens(t_h, t_w).
    uint8_t hash[32];  // The SHA-256 of the image's bytes.
    uint8_t spare[16]; // Zeros.
};
static_assert(sizeof(Dsv41ImageSpan) == 64);
inline constexpr uint32_t dsv41_image_span_magic = 0x49313444u; // "D41I"
inline constexpr size_t dsv41_image_row_bytes = size_t(TT_TOWER_ROW) * sizeof(uint16_t);

constexpr uint32_t dsv41_image_span_rows(uint32_t t_h, uint32_t t_w) {
    return t_h * (t_w + 1u) + 2u;
}
// Whether a span's header is one a tower lays: its magic, a grid within the largest image's and its rows.
constexpr bool dsv41_image_span_held(const Dsv41ImageSpan &span) {
    return span.magic == dsv41_image_span_magic && span.t_h != 0u && span.t_w != 0u &&
           span.t_h <= TT_TOWER_MAX_TOKENS && span.t_w <= TT_TOWER_MAX_TOKENS &&
           dsv41_image_span_rows(span.t_h, span.t_w) <= TT_TOWER_MAX_TOKENS &&
           span.rows == dsv41_image_span_rows(span.t_h, span.t_w);
}

// A span position's id wherever a prompt's ids go on the host: an image word, bit 31 and 31 bits of the image's
// hash, its grid and the position's index in the span, so equal ids are equal prompts with their images. No
// vocabulary id has the bit; a word is never -1.
constexpr bool dsv41_image_word_is(int32_t id) {
    return id < 0;
}
// A served state's positions are whole quads of rows: the scan of a turn from a resident state starts at one.
constexpr size_t dsv41_pf_serve_quad = 4u;

// The positions of the state a prompt of `count` ids `ids` gets, its last quad's; 0 for a prompt under a quad of
// them. Where an image word lies past that quad and before the prompt's last id, the positions through the last
// such word, a part step of under a quad's rows: decode forces tokens, and an image's row is a launch's alone.
constexpr size_t dsv41_pf_serve_end(const int32_t *ids, size_t count) {
    const size_t quads = count == 0u ? 0u : (count - 1u) / dsv41_pf_serve_quad * dsv41_pf_serve_quad;
    size_t end = quads;
    for (size_t p = quads; quads != 0u && p + 1u < count; ++p) {
        end = dsv41_image_word_is(ids[p]) ? p + 1u : end;
    }
    return end;
}
constexpr int32_t dsv41_pf_serve_end_made[8] = {1, 1, 1, 1, 1, -2, -2, 1};
static_assert(dsv41_pf_serve_end(dsv41_pf_serve_end_made, 4u) == 0u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 5u) == 4u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 6u) == 4u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 7u) == 6u &&
              dsv41_pf_serve_end(dsv41_pf_serve_end_made, 8u) == 7u);
inline int32_t dsv41_image_word(const Dsv41ImageSpan &span, uint32_t index) {
    uint64_t x;
    std::memcpy(&x, span.hash, sizeof(x));
    // splitmix64's finish over the hash's first word, the grid and the index.
    x ^= uint64_t(span.t_h) << 48 ^ uint64_t(span.t_w) << 32 ^ uint64_t(index);
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ x >> 27) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    const uint32_t low = uint32_t(x) & 0x7FFFFFFFu;
    return int32_t(0x80000000u | (low == 0x7FFFFFFFu ? 0u : low));
}

// The rows of a prompt's image words in its spans' bytes (`images` spans, each a Dsv41ImageSpan and its rows, `size`
// bytes in all, at an address a row's values align to): rows[p] is position p's row, TT_TOWER_ROW BF16, where
// ids[p] is an image word, and null where it is not. False: the bytes are not the spans', or the words among the
// ids are not the spans' own, each span's whole, once and in the spans' order.
inline bool dsv41_image_word_rows(const int32_t *ids, size_t count, const unsigned char *spans, size_t size,
                                  uint32_t images, const uint16_t **rows) {
    Dsv41ImageSpan span{};
    size_t next = 0;
    uint32_t taken = 0, index = 0;
    const unsigned char *row = nullptr;
    for (size_t p = 0; p < count; ++p) {
        rows[p] = nullptr;
        const bool word = dsv41_image_word_is(ids[p]), inside = index != span.rows;
        if (!word && !inside) {
            continue;
        }
        if (!word || (!inside && (taken == images || size - next < sizeof(span)))) {
            return false;
        }
        if (!inside) {
            std::memcpy(&span, spans + next, sizeof(span));
            row = spans + next + sizeof(span);
            index = 0;
            ++taken;
            if (!dsv41_image_span_held(span) || size - next - sizeof(span) < span.rows * dsv41_image_row_bytes ||
                (uintptr_t)row % alignof(uint16_t) != 0u) {
                return false;
            }
            next += sizeof(span) + span.rows * dsv41_image_row_bytes;
        }
        if (ids[p] != dsv41_image_word(span, index)) {
            return false;
        }
        rows[p] = (const uint16_t *)(row + index * dsv41_image_row_bytes);
        ++index;
    }
    return index == span.rows && taken == images && next == size;
}

// The release's image_token_id: the image placeholder's id in a prompt as encoded, one an image, and every span
// position's id in the release's own ids.
inline constexpr int32_t dsv41_image_token = 129264;

// What the front asks the tower's server (dsv41_tower_serve.h). An ask's bytes: a Dsv41TowerAsk, then a
// Dsv41TowerSource an image with its text behind it, the image block's base64 data or its url as the request wrote
// it. The answer's: a Dsv41TowerTold an image in the ask's order, each as its image is done; then, when none was
// refused, each image's span (Dsv41ImageSpan and its rows). A refused image's told is the answer's last, and the
// connection closes behind it.
inline constexpr uint32_t dsv41_tower_ask_magic = 0x41313444u;  // "D41A"
inline constexpr uint32_t dsv41_tower_told_magic = 0x54313444u; // "D41T"

struct Dsv41TowerAsk {
    uint32_t magic;
    uint32_t images;
    uint64_t tenant; // The request's tenant's word: a span kept for one tenant answers no other's ask.
};
static_assert(sizeof(Dsv41TowerAsk) == 16);
enum class Dsv41TowerSourceKind : uint32_t {
    data, // An image block's base64.
    url,  // Its url: a data URL of base64, any other is refused (dsv41_image_bytes).
    count,
};
struct Dsv41TowerSource {
    uint32_t kind;
    uint32_t bytes; // Of its text, which follows.
};
struct Dsv41TowerTold {
    uint32_t magic;
    uint32_t error;      // A Dsv41ImageError; none: `span` is the image's.
    char what[88];       // With an error: what was met, a constant text with nothing of the image in it.
    Dsv41ImageSpan span; // Its header alone: the grid, the rows' count and the image's hash.
};
static_assert(sizeof(Dsv41TowerTold) == 160);

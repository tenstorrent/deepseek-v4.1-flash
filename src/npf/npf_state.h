// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A pipeline's stream as a decode user's state: a state's parts in its own
// bytes (tt_dsv41.cpp, Dsv41UserState) from what the host reads off the chips. Host only, no device, and no
// allocation: each part goes into its caller's bytes.
//
// The parts of positions [from, to) of a stream of `count`: of a source at `ratio` its main KV entries
// [from / ratio, to / ratio) and their index keys, an entry after another (npf_state_source), and of a layer its
// window ring at `to` (npf_state_ring). A range is whole chunks of npf_copy_tokens positions, as a stream's end and
// a copy's tokens are: whole main KV chunks at either ratio and whole pairs at ratio 2, so no source has a pending
// pair at `to` and its compressor's state ring there is the empty one. A range that is not is refused, never
// rounded. An index K chunk is twice a main KV chunk's entries, so a range may begin or end inside one.
#pragma once

#include <stdexcept>
#include <stdint.h>
#include <string.h>
#include <string>

#include "npf/npf.h"

constexpr uint32_t npf_state_key_bytes = TT_DSV41_INDEX_CHUNKS * (1u + TT_DSV41_INDEX_KEY_DATUMS);

// Index key `n` of an index K chunk as a user's state holds a key (its chunks' exponents, then their datums): what
// dsv41_index_key_into lays.
inline void npf_state_key(const uint8_t *chunk, uint32_t n, uint8_t *key) {
    constexpr uint32_t dims = TT_DSV41_INDEX_CHUNKS, tiles = TT_DSV41_INDEX_CHUNK_TILES;
    for (uint32_t d = 0; d < dims; ++d) {
        const uint32_t row = (d * tiles + n / TT_MVMUL_TILE_DIM) * TT_MVMUL_TILE_DIM + n % TT_MVMUL_TILE_DIM;
        key[d] = chunk[row];
        memcpy(&key[dims + d * 8u], &chunk[dims * tiles * TT_MVMUL_TILE_DIM + row * 8u], 8u);
    }
}
// A state's key into place `n` of an index K chunk (npf_state_key's inverse).
inline void npf_state_key_put(uint8_t *chunk, uint32_t n, const uint8_t *key) {
    constexpr uint32_t dims = TT_DSV41_INDEX_CHUNKS, tiles = TT_DSV41_INDEX_CHUNK_TILES;
    for (uint32_t d = 0; d < dims; ++d) {
        const uint32_t row = (d * tiles + n / TT_MVMUL_TILE_DIM) * TT_MVMUL_TILE_DIM + n % TT_MVMUL_TILE_DIM;
        chunk[row] = key[d];
        memcpy(&chunk[dims * tiles * TT_MVMUL_TILE_DIM + row * 8u], &key[dims + d * 8u], 8u);
    }
}

// A layer's window ring as a state holds it at `end` positions (TT_DSV41_WINDOW_BYTES), of the chip's ring there:
// the slots of the last TT_DSV41_WINDOW positions (slot = position mod TT_DSV41_WINDOW_SLOTS) and zeros elsewhere.
inline void npf_state_ring(const uint8_t *ring, uint32_t end, uint8_t *state) {
    memset(state, 0, TT_DSV41_WINDOW_BYTES);
    for (uint32_t p = end > TT_DSV41_WINDOW ? end - TT_DSV41_WINDOW : 0u; p < end; ++p) {
        const uint32_t slot = p % TT_DSV41_WINDOW_SLOTS;
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            state[dsv41_window_exp_at(c, slot)] = ring[dsv41_window_exp_at(c, slot)];
            memcpy(&state[dsv41_window_datums_at(c, slot)], &ring[dsv41_window_datums_at(c, slot)], 16u);
        }
    }
}

// A window entry (TT_DSV41_WINDOW_ENTRY_BYTES: its chunks' exponents, then their datums) into slot `slot` of a
// state's ring, and that slot's entry out of it.
inline void npf_state_ring_put(uint8_t *state, uint32_t slot, const uint8_t *entry) {
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        state[dsv41_window_exp_at(c, slot)] = entry[c];
        memcpy(&state[dsv41_window_datums_at(c, slot)], &entry[TT_DSV41_ATTN_CHUNKS + c * 16u], 16u);
    }
}
inline void npf_state_ring_entry(const uint8_t *state, uint32_t slot, uint8_t *entry) {
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        entry[c] = state[dsv41_window_exp_at(c, slot)];
        memcpy(&entry[TT_DSV41_ATTN_CHUNKS + c * 16u], &state[dsv41_window_datums_at(c, slot)], 16u);
    }
}

// Where the host's copy of a stream's pages holds page `page`'s part of DRAM channel `channel`, each `bytes`: a
// channel after another, a page after another (tt_npf.cpp, npf_caches_jobs).
constexpr size_t npf_stripe_at(size_t page, uint32_t channel, uint32_t bytes) {
    return (page * TT_BH_DRAM_CHANNELS + channel) * bytes;
}
// A stream's caches of a source as the host read them off the chip that makes them (tt_npf.cpp, NpfSpilledGroup),
// with the page words they were read by, in the stream's entries' order (NpfPromptCaches): of each main KV page the
// stripe of TT_DSV41_KV_STRIPE_BYTES every channel holds at the word's address (dsv41_kv_chunk), and of each index
// K page the TT_DSV41_INDEX_PAGE_BYTES every channel holds there (dsv41_index_page_chunk).
struct NpfStripes {
    const uint32_t *kv_pages, *index_pages;
    uint32_t kv_count, index_count;
    const uint8_t *kv, *index;
};
// The stream's main KV entry `e` (TT_DSV41_KV_ENTRY_BYTES: its exponents, then its datums), and its index K chunk `n`.
inline void npf_stripes_entry(const NpfStripes &stripes, uint32_t e, uint8_t *entry) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    const uint32_t page = e / TT_DSV41_KV_PAGE_ENTRIES, word = stripes.kv_pages[page];
    const TtDsv41DramChunk at = dsv41_kv_chunk(word, e);
    const uint8_t *chunk =
        stripes.kv + npf_stripe_at(page, at.channel, TT_DSV41_KV_STRIPE_BYTES) + (at.addr - (word & ~0xFFFu));
    const uint32_t slot = e % TT_DSV41_KV_CHUNK_ENTRIES;
    memcpy(entry, chunk + slot * exps, exps);
    memcpy(entry + exps, chunk + TT_DSV41_KV_CHUNK_ENTRIES * exps + slot * datums, datums);
}
inline const uint8_t *npf_stripes_index_chunk(const NpfStripes &stripes, uint32_t n) {
    const uint32_t page = n * TT_DSV41_INDEX_CHUNK_KEYS / TT_NPF_INDEX_PAGE_KEYS, word = stripes.index_pages[page];
    const TtDsv41DramChunk at = dsv41_index_page_chunk(word, n);
    return stripes.index + npf_stripe_at(page, at.channel, TT_DSV41_INDEX_PAGE_BYTES) + (at.addr - (word & ~63u));
}

// Throws unless [from, to) is positions of a stream of `count` that a state's parts are cut at.
inline void npf_state_range(uint32_t count, uint32_t from, uint32_t to) {
    const bool chunks = from % npf_copy_tokens == 0u && to % npf_copy_tokens == 0u;
    if (chunks && from < to && to <= count) {
        return;
    }
    throw std::runtime_error("npf state: positions [" + std::to_string(from) + ", " + std::to_string(to) +
                             (chunks ? ") are not a range of a stream of " + std::to_string(count)
                                     : ") are not whole chunks of " + std::to_string(npf_copy_tokens)));
}
// The bytes of a source's entries of positions [from, to) at `ratio`, and of their keys.
constexpr size_t npf_state_entries_bytes(uint32_t ratio, uint32_t from, uint32_t to) {
    return size_t(to / ratio - from / ratio) * TT_DSV41_KV_ENTRY_BYTES;
}
constexpr size_t npf_state_keys_bytes(uint32_t ratio, uint32_t from, uint32_t to) {
    return size_t(to / ratio - from / ratio) * npf_state_key_bytes;
}
// A source's parts of positions [from, to) of a stream of `count`, from its stripes: its entries into `entries`
// (npf_state_entries_bytes) and their index keys into `keys` (npf_state_keys_bytes). `ratio` is the source's: 2,
// or the cache layer's 1.
inline void npf_state_source(const NpfStripes &stripes, uint32_t ratio, uint32_t count, uint32_t from, uint32_t to,
                             uint8_t *entries, uint8_t *keys) {
    if (ratio != 1u && ratio != 2u) {
        throw std::runtime_error("npf state: a source at ratio " + std::to_string(ratio));
    }
    npf_state_range(count, from, to);
    const uint32_t first = from / ratio, last = to / ratio;
    if (last > uint64_t(stripes.kv_count) * TT_DSV41_KV_PAGE_ENTRIES ||
        last > uint64_t(stripes.index_count) * TT_NPF_INDEX_PAGE_KEYS) {
        throw std::runtime_error("npf state: stripes of " + std::to_string(stripes.kv_count) + " main KV pages and " +
                                 std::to_string(stripes.index_count) + " index K pages are short of " +
                                 std::to_string(last) + " entries");
    }
    for (uint32_t e = first; e < last; ++e) {
        npf_stripes_entry(stripes, e, entries + size_t(e - first) * TT_DSV41_KV_ENTRY_BYTES);
        npf_state_key(npf_stripes_index_chunk(stripes, e / TT_DSV41_INDEX_CHUNK_KEYS), e % TT_DSV41_INDEX_CHUNK_KEYS,
                      keys + size_t(e - first) * npf_state_key_bytes);
    }
}

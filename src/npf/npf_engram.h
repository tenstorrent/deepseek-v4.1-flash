// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Engram's lookups in place: where the tables
// lie over a Galaxy's chips in halves, the blocks a chip's halves make of a chunk's positions for the homes, and
// what a home takes from them. One source for the tiles and for the host, which runs it to check a bench:
// freestanding, no allocation.
#pragma once

#include "npf/npf.h"

// A lookup's table in two halves, part 0 its rows under npf_engram_half_split of its prime and part 1 the rest,
// so that 32 chips hold three halves each. Half (module, lookup, part) is number npf_engram_half, on chip
// number % TT_EP32_CHIPS in that chip's place number / TT_EP32_CHIPS of TT_NPF_ENGRAM_HALF_PLACES,
// TT_NPF_ENGRAM_HALF_BYTES a channel: its row g in channel g % 8 at npf_engram_half_at from the place's start.
#define TT_NPF_ENGRAM_HALVES (TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS * 2u)
#define TT_NPF_ENGRAM_HALF_PLACES (TT_NPF_ENGRAM_HALVES / TT_EP32_CHIPS)
#define TT_NPF_ENGRAM_HALF_BYTES 0x10800000u
constexpr uint32_t npf_engram_half(uint32_t module, uint32_t lookup, uint32_t part) {
    return (module * TT_DSV41_ENGRAM_LOOKUPS + lookup) * 2u + part;
}
constexpr uint32_t npf_engram_half_split(uint32_t prime) {
    return prime / 2u / TT_BH_DRAM_CHANNELS * TT_BH_DRAM_CHANNELS;
}
// The part a lookup's row lies in, a part's first row and its rows in channel `channel`.
constexpr uint32_t npf_engram_half_part(uint32_t prime, uint32_t row) {
    return row < npf_engram_half_split(prime) ? 0u : 1u;
}
constexpr uint32_t npf_engram_half_first(uint32_t prime, uint32_t part) {
    return part ? npf_engram_half_split(prime) : 0u;
}
constexpr uint32_t npf_engram_half_rows(uint32_t prime, uint32_t part, uint32_t channel) {
    const uint32_t end = part ? prime : npf_engram_half_split(prime);
    return (end + TT_BH_DRAM_CHANNELS - 1u - channel) / TT_BH_DRAM_CHANNELS -
           npf_engram_half_first(prime, part) / TT_BH_DRAM_CHANNELS;
}
constexpr uint32_t npf_engram_half_at(uint32_t prime, uint32_t part, uint32_t row) {
    return (row - npf_engram_half_first(prime, part)) / TT_BH_DRAM_CHANNELS * TT_DSV41_ENGRAM_ROW_BYTES;
}
static_assert(TT_NPF_ENGRAM_HALVES % TT_EP32_CHIPS == 0u);

// A position's ids as the host posts them with a chunk (the device has no pad rule and no token map): the
// compressed ids of its token and of the three before it, nearest first, TT_NPF_ENGRAM_IDS_BYTES a position in
// the first channel. A position past a short last chunk's end has TT_NPF_ENGRAM_NO_ID first and no row of any
// half.
#define TT_NPF_ENGRAM_IDS_BYTES (TT_DSV41_ENGRAM_NGRAM * 4u)
#define TT_NPF_ENGRAM_NO_ID 0xFFFFFFFFu

// A position's row of lookup `lookup` alone, for a tile of one half: the tree's hash (dsv41_engram_rows) run to
// the lookup's n-gram and its one mod.
template<typename Hash, typename Ids>
constexpr uint32_t npf_engram_row(const Hash &hash, const Ids &ids, uint32_t lookup) {
    uint32_t lo = 0, hi = 0;
    for (uint32_t back = 0; back <= lookup / TT_DSV41_ENGRAM_HEADS + 1u; ++back) {
        const uint32_t id = ids[back];
        const uint64_t low = uint64_t(id) * hash.multiplier[back][0];
        lo ^= uint32_t(low);
        hi ^= uint32_t(low >> 32) + id * hash.multiplier[back][1];
    }
    return dsv41_engram_mod(lo, hi, hash.prime[lookup], hash.magic[lookup][0], hash.magic[lookup][1]);
}

// A home's rows of a lookup come to it in two blocks, one from each half's chip. A block is a piece a
// TT_NPF_ENGRAM_PIECE_ROWS rows of the home, whole lines and one piece of a cast: a line whose first word has
// bit r set where the piece's row r is the half's, then the rows (TT_DSV41_ENGRAM_ROW_BYTES each), a row that is
// not the half's left as it was. So a home's row of a lookup is in the block whose mark is set, one of the two.
#define TT_NPF_ENGRAM_PIECE_ROWS 16u
#define TT_NPF_ENGRAM_PIECE_BYTES (64u + TT_NPF_ENGRAM_PIECE_ROWS * TT_DSV41_ENGRAM_ROW_BYTES)
constexpr uint32_t npf_engram_block_bytes(uint32_t rows) {
    return rows / TT_NPF_ENGRAM_PIECE_ROWS * TT_NPF_ENGRAM_PIECE_BYTES;
}
// Where a block's row `row` lies in it, and the word and bit of its mark.
constexpr uint32_t npf_engram_block_row(uint32_t row) {
    return row / TT_NPF_ENGRAM_PIECE_ROWS * TT_NPF_ENGRAM_PIECE_BYTES + 64u +
           row % TT_NPF_ENGRAM_PIECE_ROWS * TT_DSV41_ENGRAM_ROW_BYTES;
}
constexpr uint32_t npf_engram_block_mark(uint32_t row) {
    return row / TT_NPF_ENGRAM_PIECE_ROWS * TT_NPF_ENGRAM_PIECE_BYTES;
}
// A chip stages the blocks of its halves of a module (two at the most) for every home, block slot * 32 + home in
// channel block % 8, TT_NPF_ENGRAM_OUT_BYTES a channel; a home holds a module's blocks, block 2 * lookup + part in
// channel block % 8, TT_NPF_ENGRAM_IN_BYTES a channel a module. Where block `block` lies in its channel: a block's
// place is that of a home's rows at the most, TT_NPF_ENGRAM_HOME_ROWS.
#define TT_NPF_ENGRAM_OUT_BYTES 0x90000u
#define TT_NPF_ENGRAM_IN_BYTES 0x68000u
#define TT_NPF_ENGRAM_HOME_ROWS 256u
constexpr uint32_t npf_engram_block_at(uint32_t block) {
    return block / TT_BH_DRAM_CHANNELS * npf_engram_block_bytes(TT_NPF_ENGRAM_HOME_ROWS);
}
static_assert(TT_NPF_ENGRAM_PIECE_BYTES % 64u == 0u && TT_NPF_ENGRAM_PIECE_BYTES <= TT_NPF_ROW_BYTES &&
                  TT_NPF_ENGRAM_PIECE_ROWS <= 32u &&
                  npf_engram_block_at(2u * TT_EP32_CHIPS) <= TT_NPF_ENGRAM_OUT_BYTES &&
                  npf_engram_block_at(2u * TT_DSV41_ENGRAM_LOOKUPS) <= TT_NPF_ENGRAM_IN_BYTES,
              "a piece is a cast's, and a home's rows' blocks fit their places");

// A halves tile (TT_EP32_KIND_NPF_HALVES, BRISC), a lookups' turn's on a chip in place: for each of `homes` homes
// of the request from `first` in its order, and each of the chip's `count` halves of the lap's module
// (TT_NPF_ENGRAM_MODULE_HALVES at the most), the home's block of the half, a piece at a time. A home is `rows`
// rows, whole pieces,
// TT_NPF_ENGRAM_HOME_ROWS at the most; home h's positions' ids are in the first channel at ids_addr +
// h * rows * TT_NPF_ENGRAM_IDS_BYTES. A row's row of the half's lookup by the module's hash (TtDsv41EngramHash at
// hash_addr, npf_engram_row) is read where its part is the half's, a slot at its line of the half's place
// (`addr`, npf_engram_half_at), and laid in its piece with its mark; the piece goes to the staging at out_addr,
// block `slot` * TT_EP32_CHIPS + h (npf_engram_block_at), or for the chip's own home `own` straight to its blocks
// of the module at in_addr, block 2 * lookup + part. Every request is on NoC 0, the reads through the
// stores' read endpoints (TtNpfStores at stores_addr) and the writes, acknowledged, through its write endpoints.
// An id that is neither TT_NPF_ENGRAM_NO_ID nor a compressed id fails the job. work_addr is
// npf_halves_work_bytes of L1. cycles_addr takes the job's cycles, then those it waited for reads, those of its
// hashes, of its lay-out and of its writes, and the rows it read.
#define TT_NPF_ENGRAM_MODULE_HALVES 2u
struct TtNpfHalf {
    uint32_t lookup;
    uint32_t part;
    uint32_t addr;
    uint32_t slot;
};
struct TtNpfHalvesJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t homes;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t hash_addr;
    uint32_t ids_addr;
    uint32_t out_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t own;
    uint32_t in_addr;
    uint32_t count;
    TtNpfHalf half[TT_NPF_ENGRAM_MODULE_HALVES];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfHalvesJob) && sizeof(TtNpfHalvesJob) <= TT_EP32_JOB_BYTES);
// A halves tile's work area: a home's ids, a piece's rows' slots, and two pieces, one leaving while the next is
// made.
constexpr uint32_t npf_halves_ids_bytes = TT_NPF_ENGRAM_HOME_ROWS * TT_NPF_ENGRAM_IDS_BYTES;
constexpr uint32_t npf_halves_slots_at(uint32_t work) {
    return work + npf_halves_ids_bytes;
}
constexpr uint32_t npf_halves_pieces_at(uint32_t work) {
    return npf_halves_slots_at(work) + TT_NPF_ENGRAM_PIECE_ROWS * TT_DSV41_ENGRAM_ROW_SLOT_BYTES;
}
constexpr uint32_t npf_halves_work_bytes = npf_halves_pieces_at(0u) + 2u * TT_NPF_ENGRAM_PIECE_BYTES;
static_assert(npf_halves_ids_bytes % 64u == 0u && npf_halves_ids_bytes <= TT_NOC_MAX_BULK_BYTES &&
                  TT_NPF_ENGRAM_PIECE_BYTES <= TT_NOC_MAX_BULK_BYTES && npf_halves_work_bytes % 64u == 0u &&
                  TT_NPF_ENGRAM_HOME_ROWS % TT_NPF_ENGRAM_PIECE_ROWS == 0u &&
                  48u + TT_DSV41_ENGRAM_ROW_BYTES <= TT_DSV41_ENGRAM_ROW_SLOT_BYTES &&
                  TT_DSV41_ENGRAM_ROW_BYTES % 16u == 0u && TT_NPF_ENGRAM_HALF_BYTES % 64u == 0u,
              "a home's ids are one read, a piece one write, and a row lies in its slot at its line's offset");

// A lookups' turn on the chip that holds half `part` of lookup `lookup` (its hash `hash`), for one home's `rows`
// rows: row r's ids are ids_of(r) (TT_DSV41_ENGRAM_NGRAM words), and where its row of the lookup lies in the half,
// row_of(g) (the table's row g, TT_DSV41_ENGRAM_ROW_BYTES) goes to its place of `block` with its mark set. The
// block's marks are cleared first; its other rows are left.
template<typename Hash, typename IdsOf, typename RowOf>
constexpr void npf_engram_block_fill(const Hash &hash, uint32_t lookup, uint32_t part, uint32_t rows, IdsOf ids_of,
                                     RowOf row_of, uint8_t *block) {
    for (uint32_t r = 0; r < rows; r += TT_NPF_ENGRAM_PIECE_ROWS) {
        for (uint32_t i = 0; i < 64u; ++i) {
            block[npf_engram_block_mark(r) + i] = 0u;
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t *ids = ids_of(r);
        uint32_t table_rows[TT_DSV41_ENGRAM_LOOKUPS] = {};
        if (ids[0] == TT_NPF_ENGRAM_NO_ID) {
            continue;
        }
        dsv41_engram_rows(hash, ids, table_rows);
        const uint32_t g = table_rows[lookup];
        if (npf_engram_half_part(hash.prime[lookup], g) != part) {
            continue;
        }
        const uint8_t *row = row_of(g);
        for (uint32_t i = 0; i < TT_DSV41_ENGRAM_ROW_BYTES; ++i) {
            block[npf_engram_block_row(r) + i] = row[i];
        }
        const uint32_t bit = r % TT_NPF_ENGRAM_PIECE_ROWS;
        block[npf_engram_block_mark(r) + bit / 8u] |= uint8_t(1u << bit % 8u);
    }
}
// A home's row `row` of a lookup from the lookup's two blocks (part 0's, part 1's): the one whose mark is set, or
// null where neither or both are (a position past the chunk's end, or a fault).
constexpr const uint8_t *npf_engram_block_take(const uint8_t *const blocks[2], uint32_t row) {
    const uint32_t bit = row % TT_NPF_ENGRAM_PIECE_ROWS, at = npf_engram_block_mark(row) + bit / 8u;
    const bool in[2] = {(blocks[0][at] >> bit % 8u & 1u) != 0u, (blocks[1][at] >> bit % 8u & 1u) != 0u};
    return in[0] == in[1] ? nullptr : blocks[in[1] ? 1u : 0u] + npf_engram_block_row(row);
}

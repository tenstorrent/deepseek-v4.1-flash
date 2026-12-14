// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's DRAM map of 40 layers and the drafter's 3 stages:
// where a chip's channels hold what a layer's pass reads, one helper a region, so a
// region moves in one place, and the one list of a channel's regions that the loader, the step bench
// (src/decode/tt_dsv41.cpp) and the firmware's constants (dsv41.h) take their addresses from. The firmware takes q_norm's address from it.
#pragma once

#include "decode/dsv41.h"

#include <stdint.h>

constexpr uint32_t dsv41_dram_layers = TT_DSV41_BACKBONE_LAYERS;
// The map's layer slots: the backbone's layers', then the drafter's stages', stage s (mtp.s) as layer
// dsv41_dram_layers + s.
constexpr uint32_t dsv41_dram_slots = TT_DSV41_TABLE_LAYERS;
constexpr uint32_t dsv41_dram_channels = 8;

// The pairing of a layer's slot, as the step reads it: slot l holds layer l's expert strips and what the attention
// after them takes, the job sections and the tables' rows (dsv41_dram_table_row) of the next layer, the last
// slot's the first layer's (the next token's step starts there). The stages' slots pair the same way in a cycle of
// their own (dsv41_slot_cycle): the last stage's slot holds the first stage's attention, where a draft step starts.
constexpr uint32_t dsv41_dram_slot_attention(uint32_t slot) {
    return dsv41_slot_after(slot, 1u);
}
constexpr uint32_t dsv41_dram_attention_slot(uint32_t layer) {
    return dsv41_slot_after(layer, dsv41_slot_cycle(layer).slots - 1u);
}
static_assert(dsv41_dram_slot_attention(dsv41_dram_layers - 1u) == 0u &&
              dsv41_dram_attention_slot(dsv41_dram_slot_attention(7u)) == 7u &&
              dsv41_dram_slot_attention(dsv41_dram_slots - 1u) == dsv41_dram_layers &&
              dsv41_dram_attention_slot(dsv41_dram_layers) == dsv41_dram_slots - 1u &&
              dsv41_dram_attention_slot(dsv41_dram_slot_attention(41u)) == 41u);

// Bytes [addr, end) of a channel.
struct Dsv41DramRange {
    uint64_t addr;
    uint64_t end;
};

// A channel's regions in address order, each from its base to the next's, the last to the end of the channel's
// memory.
enum Dsv41DramRegion : uint32_t {
    dsv41_dram_region_embedding,      // Then the head's share and the drafter's Markov tables.
    dsv41_dram_region_hc,             // The hc_fn slots.
    dsv41_dram_region_rows,           // The rows' entries, a source's set after another.
    dsv41_dram_region_windows,        // The users' window rings.
    dsv41_dram_region_tables,         // The layer tables, then Engram's gate weights.
    dsv41_dram_region_router,         // The router tiles' weights.
    dsv41_dram_region_unit_debug,     // Check launches' copies of the units' areas.
    dsv41_dram_region_scan_debug,     // Check launches' copies of the scanners', dsv41_scan_debug_bytes each.
    dsv41_dram_region_compress,       // The compressors' wk and norms.
    dsv41_dram_region_kv,             // The main KV pool, dsv41_kv_pool_pages pages.
    dsv41_dram_region_index,          // The index K pool.
    dsv41_dram_region_scans,          // The scanners' descriptors.
    dsv41_dram_region_rope,           // The YaRN RoPE table and the step's schedule.
    dsv41_dram_region_compress_rings, // The compressors' state rings and blocks.
    dsv41_dram_region_scan_spill,     // The scanners' spill areas.
    dsv41_dram_region_engram_tables,  // Engram's buckets, a module after another.
    dsv41_dram_region_engram_x,       // Engram's x sections.
    dsv41_dram_region_free,           // Engram's park, the token map (Engram owns their layouts), the experts' park.
    dsv41_dram_region_weights,        // The layer weights, under a plain RoPE tile on four channels.
    dsv41_dram_regions,
};
constexpr uint32_t dsv41_scan_debug_bytes = 0x40000u;
constexpr uint32_t dsv41_kv_pool_pages = 2208u;
constexpr uint64_t dsv41_dram_scan_debug_base = 0x1C200000u, dsv41_dram_kv_base = 0x20000000u;
constexpr uint64_t dsv41_dram_region_base[dsv41_dram_regions + 1u] = {
    0x00000000u,
    0x10000000u,
    TT_DSV41_ROWS_DRAM_ADDR,
    0x18000000u,
    0x19000000u,
    0x19400000u,
    0x1A000000u,
    dsv41_dram_scan_debug_base,
    dsv41_dram_scan_debug_base + uint64_t(TT_DSV41_MAX_SCANNERS) * dsv41_scan_debug_bytes,
    dsv41_dram_kv_base,
    dsv41_dram_kv_base + uint64_t(dsv41_kv_pool_pages) * TT_DSV41_KV_STRIPE_BYTES,
    TT_DSV41_SCANS_DRAM_ADDR,
    0x40000000u,
    0x50100000u,
    0x51000000u,
    TT_DSV41_ENGRAM_TABLE_DRAM_ADDR,
    TT_DSV41_ENGRAM_X_DRAM_ADDR,
    TT_DSV41_ENGRAM_X_DRAM_ADDR + uint64_t(TT_DSV41_ENGRAM_MODULES) *
                                      TT_DSV41_ENGRAM_MAX_GROUPS *(TT_DSV41_ENGRAM_LOOKUPS / TT_BH_DRAM_CHANNELS) *
                                      TT_DSV41_ENGRAM_X_SECTION_BYTES,
    0xA0000000u,
    TT_BH_DRAM_CHANNEL_BYTES,
};
constexpr Dsv41DramRange dsv41_dram_region(uint32_t region) {
    return {dsv41_dram_region_base[region], dsv41_dram_region_base[region + 1u]};
}
constexpr uint32_t dsv41_dram_base(uint32_t region) {
    return uint32_t(dsv41_dram_region_base[region]);
}
constexpr bool dsv41_dram_regions_ordered() {
    for (uint32_t r = 0; r < dsv41_dram_regions; ++r) {
        if (dsv41_dram_region_base[r] % 64u || dsv41_dram_region_base[r] >= dsv41_dram_region_base[r + 1u]) {
            return false;
        }
    }
    return true;
}
static_assert(dsv41_dram_regions_ordered(), "a channel's regions in order, apart, to the end of its memory");
constexpr bool dsv41_dram_inside(Dsv41DramRange range, uint32_t region) {
    return dsv41_dram_region(region).addr <= range.addr && range.addr <= range.end &&
           range.end <= dsv41_dram_region(region).end;
}
// The leaf benches' scratch (the scan's index K and spills, the compressor's state, wk and index chunks) in the
// pools, on a chip whose pools hold no user.
constexpr uint64_t dsv41_dram_leaf_scratch = 0x30000000u;
static_assert(dsv41_dram_kv_base < dsv41_dram_leaf_scratch && dsv41_dram_leaf_scratch < TT_DSV41_SCANS_DRAM_ADDR);

// The embedding: row r on channel r mod 8, BF16. The drafter's blocks and the head's share follow it below the hc
// slots (the head and the drafter own their layouts).
constexpr uint32_t dsv41_dram_vocab = 129280;
constexpr uint64_t dsv41_dram_embedding_row_bytes = uint64_t(TT_DSV41_DIM) * 2u;
constexpr uint32_t dsv41_dram_embedding_channel(uint32_t row) {
    return row % dsv41_dram_channels;
}
constexpr uint64_t dsv41_dram_embedding_addr(uint32_t row) {
    return row / dsv41_dram_channels * dsv41_dram_embedding_row_bytes;
}
constexpr Dsv41DramRange dsv41_dram_embedding() {
    return {0, (dsv41_dram_vocab + dsv41_dram_channels - 1u) / dsv41_dram_channels * dsv41_dram_embedding_row_bytes};
}

// The head's weights follow the embedding on every channel: the chip's share, the vocabulary's rows
// of its place in its block (dsv41_dram_head_tiles tiles of 16), as BF16 and then as BFP8. A set is whole units, a
// tile's part each (TT_DSV41_LOGITS_PART_CHUNKS K chunks of the tile), an eighth of the chip's a channel, the
// members' sections laid in them by their records (TtDsv41HeadMember). The fill's signature follows on channel 0.
constexpr uint32_t dsv41_dram_head_tiles = dsv41_dram_vocab / TT_DSV41_BLOCK_CHIPS / TT_MVMUL_TILE_DIM;
constexpr uint64_t dsv41_dram_head_base = 0x0A000000u;
constexpr uint32_t dsv41_dram_head_unit_bytes(uint32_t format) {
    return TT_DSV41_LOGITS_PART_CHUNKS * dsv41_logits_tile_bytes(format);
}
constexpr Dsv41DramRange dsv41_dram_head(uint32_t format) {
    const uint64_t bf16 = uint64_t(dsv41_dram_head_tiles) * dsv41_dram_head_unit_bytes(TT_EP32_WEIGHTS_BF16);
    const uint64_t addr = dsv41_dram_head_base + (format == TT_EP32_WEIGHTS_BF16 ? 0u : bf16);
    return {addr, addr + uint64_t(dsv41_dram_head_tiles) * dsv41_dram_head_unit_bytes(format)};
}
constexpr Dsv41DramRange dsv41_dram_head_signature() {
    return {dsv41_dram_head(TT_EP32_WEIGHTS_BFP8).end, dsv41_dram_head(TT_EP32_WEIGHTS_BFP8).end + 64u};
}
// Where section `section` of the share `m` lies in the `format` set: its lane's channel and endpoint, and its address.
struct Dsv41DramHeadSection {
    uint32_t channel, endpoint, addr;
};
constexpr Dsv41DramHeadSection dsv41_dram_head_section(const TtDsv41HeadMember &m, uint32_t format, uint32_t section) {
    const uint32_t lane = m.lane[section % m.lanes];
    const uint32_t unit = (lane & 1023u) + section / m.lanes * dsv41_logits_bank_tiles(m.tiles);
    return {lane >> 10 & 7u, lane >> 13,
            uint32_t(dsv41_dram_head(format).addr) + unit * dsv41_dram_head_unit_bytes(format)};
}
static_assert(dsv41_dram_vocab % (TT_DSV41_BLOCK_CHIPS * TT_MVMUL_TILE_DIM) == 0u && dsv41_dram_head_tiles <= 1024u &&
                  dsv41_dram_embedding().end <= dsv41_dram_head_base && dsv41_dram_head_base % 64u == 0u &&
                  dsv41_dram_head_unit_bytes(TT_EP32_WEIGHTS_BF16) % 64u == 0u &&
                  dsv41_dram_head_unit_bytes(TT_EP32_WEIGHTS_BFP8) % 64u == 0u &&
                  dsv41_dram_head_signature().end <= dsv41_dram_region(dsv41_dram_region_embedding).end,
              "the head's sets and their signature after the embedding, below the hc slots");

// Held for image input's staged rows (not built, nothing is laid): the row
// slots between the embedding and the head's sets, dsv41_dram_embedding_addr's of the ids from dsv41_dram_vocab.
constexpr uint32_t dsv41_dram_staged_rows = 1792;
constexpr Dsv41DramRange dsv41_dram_staged() {
    return {dsv41_dram_embedding().end, dsv41_dram_embedding_addr(dsv41_dram_vocab + dsv41_dram_staged_rows)};
}
static_assert(dsv41_dram_embedding_addr(dsv41_dram_vocab) == dsv41_dram_embedding().end &&
                  dsv41_dram_staged_rows % dsv41_dram_channels == 0u && dsv41_dram_staged().end <= dsv41_dram_head_base,
              "the staged rows' slots behind the embedding, below the head's sets");
// Decode's of them (a prompt's tail): a user's forced tail and its step's token hold
// dsv41_dram_tail_rows image rows at most, which the host lays at the user's own staged ids on its block's 8 chips
// before the begin whose ask forces them: the launch's user `user`'s k-th row at this id. A row's id is its source,
// its router's bias_vl and its Engram rules on the device as a prefill launch's staged id is.
constexpr uint32_t dsv41_dram_tail_rows = 3;
constexpr uint32_t dsv41_dram_tail_id(uint32_t user, uint32_t k) {
    return dsv41_dram_vocab + user * dsv41_dram_tail_rows + k;
}
// Whether `token` is a staged id: an image's row, not a lookup.
constexpr bool dsv41_dram_staged_id(uint32_t token) {
    return token - dsv41_dram_vocab < dsv41_dram_staged_rows;
}
// The token a Markov turn reads markov.embed's row of, of a line's token `token`: a staged id has no row there and
// reads the pad's, its drafts a guess as any (the accept holds a draft to the rows); the host's proxy reads the same.
constexpr uint32_t dsv41_markov_token(uint32_t token) {
    return dsv41_dram_staged_id(token) ? TT_DSV41_ENGRAM_PAD_TOKEN : token;
}
// Whether `token` may be a user's anchor at an accept: a token of the vocabulary, or a staged id, a forced position's
// image row (dsv41_accept_token) that the next step's row 0 runs on.
constexpr bool dsv41_anchor_served(uint32_t token) {
    return token < dsv41_dram_vocab || dsv41_dram_staged_id(token);
}
static_assert(dsv41_dram_tail_id(TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS * TT_DSV41_MAX_BLOCK_ROWS /
                                     TT_DSV41_MIN_USER_ROWS,
                                 0u) <= dsv41_dram_vocab + dsv41_dram_staged_rows &&
                  dsv41_dram_staged_id(dsv41_dram_tail_id(0u, 0u)) && !dsv41_dram_staged_id(dsv41_dram_vocab - 1u) &&
                  !dsv41_dram_staged_id(dsv41_dram_vocab + dsv41_dram_staged_rows) &&
                  dsv41_markov_token(dsv41_dram_tail_id(1u, 2u)) == TT_DSV41_ENGRAM_PAD_TOKEN &&
                  dsv41_markov_token(7u) == 7u && dsv41_anchor_served(dsv41_dram_tail_id(0u, 0u)) &&
                  !dsv41_anchor_served(dsv41_dram_vocab + dsv41_dram_staged_rows),
              "every user of a launch has its tail rows' slots among the staged rows, which a Markov turn reads as "
              "the pad and an accept takes as an anchor");

// The drafter's Markov head's tables (mtp.2.markov_head, BF16 as released)
// follow the signature's line on every channel. head is the head's third set, the chip's share of the vocabulary: a
// unit a tile's whole K, and a member's section of bank b lies where its head section of part 0 and bank b does
// (dsv41_dram_head_section), [K chunk][bank tile][vocabulary row][k], so a member reads it through its record's
// lanes; the units of its other parts' sections hold nothing. embed follows it, whole on every chip, by token as the
// embedding: row t on channel t mod 8.
constexpr uint32_t dsv41_dram_markov_rank = 256;
constexpr uint32_t dsv41_dram_markov_chunks = dsv41_dram_markov_rank / TT_MVMUL_TILE_DIM;
constexpr uint32_t dsv41_dram_markov_head_unit_bytes =
    dsv41_dram_markov_chunks * dsv41_logits_tile_bytes(TT_EP32_WEIGHTS_BF16);
constexpr Dsv41DramRange dsv41_dram_markov_head() {
    return {dsv41_dram_head_signature().end,
            dsv41_dram_head_signature().end + uint64_t(dsv41_dram_head_tiles) * dsv41_dram_markov_head_unit_bytes};
}
constexpr Dsv41DramHeadSection dsv41_dram_markov_head_section(const TtDsv41HeadMember &m, uint32_t bank) {
    constexpr uint32_t format = TT_EP32_WEIGHTS_BF16;
    const Dsv41DramHeadSection head = dsv41_dram_head_section(m, format, bank);
    const uint32_t unit = (head.addr - uint32_t(dsv41_dram_head(format).addr)) / dsv41_dram_head_unit_bytes(format);
    return {head.channel, head.endpoint,
            uint32_t(dsv41_dram_markov_head().addr) + unit * dsv41_dram_markov_head_unit_bytes};
}
constexpr uint64_t dsv41_dram_markov_embed_row_bytes = dsv41_dram_markov_rank * 2u;
constexpr Dsv41DramRange dsv41_dram_markov_embed() {
    return {dsv41_dram_markov_head().end, dsv41_dram_markov_head().end + (dsv41_dram_vocab + dsv41_dram_channels - 1u) /
                                                                             dsv41_dram_channels *
                                                                             dsv41_dram_markov_embed_row_bytes};
}
constexpr uint64_t dsv41_dram_markov_embed_addr(uint32_t row) {
    return dsv41_dram_markov_embed().addr + row / dsv41_dram_channels * dsv41_dram_markov_embed_row_bytes;
}
static_assert(dsv41_dram_markov_head().addr == 0x0BE34D40u && dsv41_dram_markov_embed().addr == 0x0C618D40u &&
                  dsv41_dram_markov_embed().end == 0x0CDFCD40u && dsv41_dram_markov_head().addr % 64u == 0u &&
                  dsv41_dram_markov_head_unit_bytes % 64u == 0u && dsv41_dram_markov_embed_row_bytes % 64u == 0u &&
                  dsv41_dram_markov_embed().end <= dsv41_dram_region(dsv41_dram_region_embedding).end &&
                  dsv41_dram_markov_embed().end <= 0xFF000000u,
              "the Markov tables behind the head's signature on lines of 64 B, below the hc slots");

// hc_fn slots: a chip's TT_DSV41_HC_SLOTS a site a layer, slot k on channel k mod 8, the layers' and sites' in turn.
constexpr uint64_t dsv41_dram_hc_base = dsv41_dram_region_base[dsv41_dram_region_hc];
constexpr uint64_t dsv41_dram_hc_site_bytes =
    uint64_t(TT_DSV41_HC_SLOTS + TT_DSV41_HC_CHANNELS - 1u) / TT_DSV41_HC_CHANNELS * TT_DSV41_HC_SLOT_BYTES;
constexpr uint64_t dsv41_dram_hc_addr(uint32_t layer, uint32_t site) {
    return dsv41_dram_hc_base + (2u * layer + site) * dsv41_dram_hc_site_bytes;
}
constexpr Dsv41DramRange dsv41_dram_hc() {
    return {dsv41_dram_hc_base, dsv41_dram_hc_addr(dsv41_dram_slots, 0)};
}
// A layer's sets and mix params are its attention site's and then its FFN site's, and a pass on layer slot `slot`
// is that layer's FFN and its attention's layer's (dsv41_dram_slot_attention) attention: the layer and the index
// in it of the pass's site `site`.
constexpr uint32_t dsv41_dram_site_layer(uint32_t slot, uint32_t site) {
    return site == TT_DSV41_SITE_ATTENTION ? dsv41_dram_slot_attention(slot) : slot;
}
constexpr uint32_t dsv41_dram_site_index(uint32_t site) {
    return site == TT_DSV41_SITE_ATTENTION ? 0u : 1u;
}
// Where a pass on layer slot `slot` reads its site's slots.
constexpr uint32_t dsv41_dram_slot_hc_addr(uint32_t slot, uint32_t site) {
    return uint32_t(dsv41_dram_hc_addr(dsv41_dram_site_layer(slot, site), dsv41_dram_site_index(site)));
}
static_assert(dsv41_dram_hc().end <= UINT32_MAX &&
              dsv41_dram_slot_hc_addr(7u, TT_DSV41_SITE_FFN) == dsv41_dram_hc_addr(7u, 1u) &&
              dsv41_dram_slot_hc_addr(7u, TT_DSV41_SITE_ATTENTION) == dsv41_dram_hc_addr(8u, 0u) &&
              dsv41_dram_slot_hc_addr(dsv41_dram_layers - 1u, TT_DSV41_SITE_ATTENTION) == dsv41_dram_hc_base);

// The layer tables, on every channel: each table's rows in turn, a row a layer slot, the tables one after another.
enum Dsv41DramTable : uint32_t {
    dsv41_dram_sinks,
    dsv41_dram_kv_norm,
    dsv41_dram_site_norms,  // The place's slice of attn_norm's and ffn_norm's weights.
    dsv41_dram_mix_params,  // The two sites' TtDsv41MhcParams.
    dsv41_dram_router_bias, // Every expert's.
    dsv41_dram_q_norm,
    dsv41_dram_tables,
};
constexpr uint64_t dsv41_dram_tables_base = dsv41_dram_region_base[dsv41_dram_region_tables];
constexpr uint32_t dsv41_dram_table_bytes[dsv41_dram_tables] = {
    TT_DSV41_SINKS_LAYER_BYTES,    TT_DSV41_KV_NORM_LAYER_BYTES, 2u * TT_DSV41_SLICE * 4u,
    2u * sizeof(TtDsv41MhcParams), TT_DSV41_EXPERTS * 4u,        TT_DSV41_Q_NORM_LAYER_BYTES,
};
// A table's rows take whole 64 B lines, so each table starts on a line: its readers land a row by its place in its
// line.
constexpr uint64_t dsv41_dram_table_addr(uint32_t table, uint32_t layer) {
    uint64_t addr = dsv41_dram_tables_base;
    for (uint32_t t = 0; t < table; ++t) {
        addr += (uint64_t(dsv41_dram_slots) * dsv41_dram_table_bytes[t] + 63u) / 64u * 64u;
    }
    return addr + uint64_t(layer) * dsv41_dram_table_bytes[table];
}
static_assert(dsv41_dram_table_addr(dsv41_dram_router_bias, 0) % 64u == 0u &&
                  dsv41_dram_table_addr(dsv41_dram_q_norm, 0) % 64u == 0u &&
                  dsv41_dram_table_addr(dsv41_dram_q_norm, dsv41_dram_slots) % 64u == 0u &&
                  dsv41_dram_table_bytes[dsv41_dram_mix_params] % 64u != 0u,
              "the tables after the mix params' rows, which are no whole lines, and what follows the tables on a line");
// The mix params (TtDsv41MhcParams) of a pass on layer slot `slot`'s site, in the row of the layer its hc_fn slots
// are (dsv41_dram_slot_hc_addr).
constexpr uint32_t dsv41_dram_slot_params_addr(uint32_t slot, uint32_t site) {
    return uint32_t(dsv41_dram_table_addr(dsv41_dram_mix_params, dsv41_dram_site_layer(slot, site)) +
                    dsv41_dram_site_index(site) * sizeof(TtDsv41MhcParams));
}
static_assert(dsv41_dram_table_addr(dsv41_dram_mix_params, dsv41_dram_slots) <= UINT32_MAX);
// The two sites' norm weights of a pass on layer slot `slot`, the place's slices: the row of the layer whose
// attention the slot holds, whose attn_norm the pass's FFN site collapses under and whose ffn_norm its attention
// site does.
constexpr uint32_t dsv41_dram_slot_norms_addr(uint32_t slot) {
    return uint32_t(dsv41_dram_table_addr(dsv41_dram_site_norms, dsv41_dram_slot_attention(slot)));
}
// The row that holds layer `layer`'s part of table `table`. The attention's tables (sinks, kv_norm, q_norm) are
// read by the pass, and pass l's attention is the next layer's (dsv41_dram_slot_attention): theirs is the row of
// the slot before the layer's.
constexpr uint32_t dsv41_dram_table_row(uint32_t table, uint32_t layer) {
    const bool attention = table == dsv41_dram_sinks || table == dsv41_dram_kv_norm || table == dsv41_dram_q_norm;
    return attention ? dsv41_dram_attention_slot(layer) : layer;
}
constexpr Dsv41DramRange dsv41_dram_layer_tables() {
    return {dsv41_dram_tables_base, dsv41_dram_table_addr(dsv41_dram_tables - 1u, dsv41_dram_slots)};
}
// Where the q_a jobs' firmware reads q_norm's first layer.
constexpr uint32_t dsv41_dram_q_norm_addr = uint32_t(dsv41_dram_table_addr(dsv41_dram_q_norm, 0));
static_assert(dsv41_dram_slots == dsv41_dram_layers + TT_DSV41_DRAFT_STAGES,
              "the firmware refuses a launch's passes past its slots' cycle");

// Engram's gate weights follow the layer tables on every channel: a module's q_weight times k_weight (the release
// uses them only as that product), F32, the place's slice in the summers' order ([chunk][stream][128]).
constexpr uint32_t dsv41_dram_engram_modules = 2;
constexpr uint64_t dsv41_dram_engram_gate_bytes = TT_DSV41_HC_K * 4u;
constexpr uint64_t dsv41_dram_engram_gate_addr(uint32_t module) {
    return dsv41_dram_layer_tables().end + module * dsv41_dram_engram_gate_bytes;
}
constexpr Dsv41DramRange dsv41_dram_engram_gates() {
    return {dsv41_dram_engram_gate_addr(0), dsv41_dram_engram_gate_addr(dsv41_dram_engram_modules)};
}
// The final norm's weight follows them on every channel: F32, the place's slice in column order, which a step's
// end's summers read over their FFN site's norm row (TT_DSV41_STEP_END).
constexpr uint64_t dsv41_dram_final_norm_bytes = TT_DSV41_SLICE * 4u;
constexpr Dsv41DramRange dsv41_dram_final_norm() {
    return {dsv41_dram_engram_gates().end, dsv41_dram_engram_gates().end + dsv41_dram_final_norm_bytes};
}
// The drafter's end's norm's weight (mtp.2.norm) follows it on every channel, in the final norm's form: a draft
// step's end's summers read it where a step's end's read the final norm's (TT_DSV41_STEP_DRAFT).
constexpr Dsv41DramRange dsv41_dram_draft_final_norm() {
    return {dsv41_dram_final_norm().end, dsv41_dram_final_norm().end + dsv41_dram_final_norm_bytes};
}
// The row of the norm that ends layer slot `slot`'s cycle (dsv41_slot_cycle).
constexpr Dsv41DramRange dsv41_dram_end_norm(uint32_t slot) {
    return slot < dsv41_dram_layers ? dsv41_dram_final_norm() : dsv41_dram_draft_final_norm();
}
// Held for image input's second router bias row a layer slot (the release's gate.bias_vl;
// not built, nothing is laid): dsv41_dram_router_bias's rows again, after the norms on every channel.
constexpr Dsv41DramRange dsv41_dram_router_bias_vl() {
    return {dsv41_dram_draft_final_norm().end,
            dsv41_dram_draft_final_norm().end +
                uint64_t(dsv41_dram_slots) * dsv41_dram_table_bytes[dsv41_dram_router_bias]};
}
// The drafter's stage `stage`'s kv_norm weights: its layer's row of dsv41_dram_kv_norm,
// which the ring rows' writer makes the stage's window entries with and a draft pass its block rows'.
constexpr uint64_t dsv41_dram_draft_kv_norm_addr(uint32_t stage) {
    return dsv41_dram_table_addr(dsv41_dram_kv_norm,
                                 dsv41_dram_table_row(dsv41_dram_kv_norm, dsv41_dram_layers + stage));
}
static_assert(dsv41_dram_draft_kv_norm_addr(0u) == dsv41_dram_table_addr(dsv41_dram_kv_norm, 42u) &&
                  dsv41_dram_draft_kv_norm_addr(1u) == dsv41_dram_table_addr(dsv41_dram_kv_norm, 40u) &&
                  dsv41_dram_draft_kv_norm_addr(2u) == dsv41_dram_table_addr(dsv41_dram_kv_norm, 41u) &&
                  dsv41_dram_table_addr(dsv41_dram_kv_norm, 0u) % 64u == 0u && TT_DSV41_KV_NORM_LAYER_BYTES % 64u == 0u,
              "a stage's kv_norm row its attention's slot's, each from a line of 64 B");

// Free below the layer weights: Engram's park and the token map go here (Engram owns their layouts), under the
// resident weights' signature.
constexpr Dsv41DramRange dsv41_dram_free() {
    return dsv41_dram_region(dsv41_dram_region_free);
}

// Engram's park (dsv41_engram_park) at the free region's start, on every channel.
constexpr Dsv41DramRange dsv41_dram_engram_park() {
    return {TT_DSV41_ENGRAM_PARK_DRAM_ADDR, uint64_t(TT_DSV41_ENGRAM_PARK_DRAM_ADDR) + TT_DSV41_ENGRAM_PARK_DRAM_BYTES};
}

// Reserved after it on every channel: the expert stage's first park's bytes, the home park in their first
// (dsv41_home_park_dram): a launch's scratch, no load's.
constexpr Dsv41DramRange dsv41_dram_park_reserved() {
    return {TT_DSV41_PARK_RESERVED_DRAM_ADDR,
            uint64_t(TT_DSV41_PARK_RESERVED_DRAM_ADDR) + TT_DSV41_PARK_RESERVED_DRAM_BYTES};
}

// wkv's sections and the token map after it: the sections on every channel, the map on channel 0.
constexpr Dsv41DramRange dsv41_dram_engram_wkv() {
    return {TT_DSV41_ENGRAM_WKV_DRAM_ADDR, uint64_t(TT_DSV41_ENGRAM_WKV_DRAM_ADDR) + TT_DSV41_ENGRAM_WKV_DRAM_BYTES};
}
constexpr Dsv41DramRange dsv41_dram_token_map() {
    return {TT_DSV41_ENGRAM_MAP_DRAM_ADDR, uint64_t(TT_DSV41_ENGRAM_MAP_DRAM_ADDR) + TT_DSV41_ENGRAM_MAP_DRAM_BYTES};
}

// The expert stage's park (dsv41_park_dram) past the token map, on every channel: a launch's scratch, no load's.
constexpr Dsv41DramRange dsv41_dram_park() {
    return {TT_DSV41_PARK_DRAM_ADDR, uint64_t(TT_DSV41_PARK_DRAM_ADDR) + TT_DSV41_PARK_DRAM_BYTES};
}

// The drafter's means' x sections (dsv41_means_x_dram) after it, on every channel: a
// launch's scratch too.
constexpr Dsv41DramRange dsv41_dram_means_x() {
    return {TT_DSV41_MEANS_X_DRAM_ADDR, uint64_t(TT_DSV41_MEANS_X_DRAM_ADDR) + TT_DSV41_MEANS_X_DRAM_BYTES};
}

// The drafter's ring matrices (dsv41_rings_w_dram) after them on every channel, and then the ring rows' kv park
// (dsv41_rings_park), a launch's scratch.
constexpr Dsv41DramRange dsv41_dram_rings_w() {
    return {TT_DSV41_RINGS_W_DRAM_ADDR, uint64_t(TT_DSV41_RINGS_W_DRAM_ADDR) + TT_DSV41_RINGS_W_DRAM_BYTES};
}
constexpr Dsv41DramRange dsv41_dram_rings_park() {
    return {TT_DSV41_RINGS_PARK_DRAM_ADDR, uint64_t(TT_DSV41_RINGS_PARK_DRAM_ADDR) + TT_DSV41_RINGS_PARK_DRAM_BYTES};
}

// A chip's own rows of it from its block's parks (dsv41_rings_home_dram) after that on every channel, a place a
// channel: a launch's scratch, which no load writes.
constexpr Dsv41DramRange dsv41_dram_rings_home() {
    return {TT_DSV41_RINGS_HOME_DRAM_ADDR, uint64_t(TT_DSV41_RINGS_HOME_DRAM_ADDR) + TT_DSV41_RINGS_HOME_DRAM_BYTES};
}

// The resident weights' signature (tt_dsv41_load.cpp, dsv41_resident_signature): channel 0's last 64 B below the
// layer weights.
constexpr Dsv41DramRange dsv41_dram_signature() {
    return {dsv41_dram_free().end - 64u, dsv41_dram_free().end};
}

// The router tiles' weights: tile q's on channel q, a layer after another.
constexpr uint64_t dsv41_dram_router_base = dsv41_dram_region_base[dsv41_dram_region_router];
constexpr uint64_t dsv41_dram_router_layer_bytes = uint64_t(TT_DSV41_ROUTER_EXPERTS) * TT_DSV41_SLICE * 2u;
constexpr uint64_t dsv41_dram_router_addr(uint32_t layer) {
    return dsv41_dram_router_base + layer * dsv41_dram_router_layer_bytes;
}
constexpr Dsv41DramRange dsv41_dram_router() {
    return {dsv41_dram_router_base, dsv41_dram_router_addr(dsv41_dram_slots)};
}

// The compressors' wk and norms, on every channel: a row a layer slot, its attention's layer's
// (dsv41_dram_slot_attention) where that layer ships a compressor, so a pass's compressors read their pass's row
// (TtDsv41CompressStep). The slots' wk in turn (indexer.wk, BF16 strips of 16 index dims), then their norms
// (compressor.norm then indexer.k_norm, F32).
constexpr uint64_t dsv41_dram_compress_base = dsv41_dram_region_base[dsv41_dram_region_compress];
constexpr uint64_t dsv41_dram_compress_wk_bytes =
    uint64_t(TT_DSV41_INDEX_DIM / TT_MVMUL_TILE_DIM) * TT_DSV41_COMPRESS_WK_STRIP_BYTES;
constexpr uint64_t dsv41_dram_compress_wk_addr(uint32_t slot) {
    return dsv41_dram_compress_base + slot * dsv41_dram_compress_wk_bytes;
}
constexpr uint64_t dsv41_dram_compress_norms_addr(uint32_t slot) {
    return dsv41_dram_compress_wk_addr(dsv41_dram_slots) + uint64_t(slot) * TT_DSV41_COMPRESS_WEIGHTS_BYTES;
}
constexpr Dsv41DramRange dsv41_dram_compress() {
    return {dsv41_dram_compress_base, dsv41_dram_compress_norms_addr(dsv41_dram_slots)};
}

// The plain RoPE table (layers 0, 1 and the drafter): one copy, a tile at the end of each of the four channels
// whose layer weights leave the most room. The chip's plan chooses them (tt_dsv41_load.cpp).
constexpr uint32_t dsv41_dram_plain_rope_tiles = TT_DSV41_SHARED_TILES;
constexpr Dsv41DramRange dsv41_dram_plain_rope() {
    return {TT_BH_DRAM_CHANNEL_BYTES - TT_DSV41_ROPE_TILE_BYTES, TT_BH_DRAM_CHANNEL_BYTES};
}

// Layer weights. First the experts' strips, the same on every channel (dsv41.h, an expert's strips over a chip's
// DRAM channels): a layer's 12 experts' lanes in turn, the backbone's layers a stride apart, then the drafter's
// stages' own experts' (dsv41_dram_draft_expert_addr). Then the members' jobs' sections: a member's layer slots a
// stride apart, the channel's members one after another. A stride is the largest layer in whole
// dsv41_dram_stride_unit, so TtDsv41Base's and TtDsv41MoeJob's addresses and strides reach every slot.
constexpr uint64_t dsv41_dram_weights_base = dsv41_dram_region_base[dsv41_dram_region_weights];
constexpr uint64_t dsv41_dram_stride_unit = 0x10000u;
constexpr uint64_t dsv41_dram_member_stride(uint64_t largest_layer_bytes) {
    return (largest_layer_bytes + dsv41_dram_stride_unit - 1u) / dsv41_dram_stride_unit * dsv41_dram_stride_unit;
}
constexpr uint64_t dsv41_dram_expert_stride =
    dsv41_dram_member_stride(uint64_t(TT_DSV41_CHIP_EXPERTS) * TT_DSV41_EXPERT_LANE_BYTES);
constexpr uint64_t dsv41_dram_expert_addr(uint32_t expert, uint32_t slot) {
    return dsv41_dram_weights_base + slot * dsv41_dram_expert_stride + uint64_t(expert) * TT_DSV41_EXPERT_LANE_BYTES;
}
// A stage's own experts (the release's 128 a stage) are dsv41_dram_draft_chip_experts a chip: their lanes in
// turn at the stage's slot, the stages a stride apart after the backbone's layers'. A launch reads a stage's from a
// base of its own (TtDsv41Base), dsv41_dram_layers of these strides before stage 0's.
constexpr uint32_t dsv41_dram_draft_experts = TT_DSV41_DRAFT_EXPERTS;
constexpr uint32_t dsv41_dram_draft_chip_experts = TT_DSV41_DRAFT_CHIP_EXPERTS;
constexpr uint64_t dsv41_dram_draft_expert_stride =
    dsv41_dram_member_stride(uint64_t(dsv41_dram_draft_chip_experts) * TT_DSV41_EXPERT_LANE_BYTES);
constexpr uint64_t dsv41_dram_draft_expert_addr(uint32_t expert, uint32_t stage) {
    return dsv41_dram_expert_addr(0, dsv41_dram_layers) + stage * dsv41_dram_draft_expert_stride +
           uint64_t(expert) * TT_DSV41_EXPERT_LANE_BYTES;
}
// A draft launch's base of the chip's stage expert `expert` (TtDsv41Base's addr, the stages
// dsv41_dram_draft_expert_stride apart): the backbone's layers of those strides before stage 0's, so a pass reads
// its layer slot's stage (dsv41_pass_slot).
constexpr uint64_t dsv41_dram_draft_expert_base(uint32_t expert) {
    return dsv41_dram_draft_expert_addr(expert, 0) - dsv41_dram_layers * dsv41_dram_draft_expert_stride;
}
constexpr uint64_t dsv41_dram_sections_base = dsv41_dram_draft_expert_addr(0, TT_DSV41_DRAFT_STAGES);
static_assert(dsv41_dram_draft_experts % TT_EP32_CHIPS == 0u && dsv41_dram_draft_chip_experts == 4u &&
              dsv41_dram_draft_expert_addr(0, 0) >= dsv41_dram_layers * dsv41_dram_draft_expert_stride &&
              dsv41_dram_draft_expert_base(1) + (dsv41_dram_layers + 2u) * dsv41_dram_draft_expert_stride ==
                  dsv41_dram_draft_expert_addr(1, 2));
constexpr Dsv41DramRange dsv41_dram_layer_weights(bool plain_rope) {
    return {dsv41_dram_weights_base, plain_rope ? dsv41_dram_plain_rope().addr : TT_BH_DRAM_CHANNEL_BYTES};
}

// The prefill image's copies of experts past a chip's teams' own (dsv41_prefill_map.h, dsv41_pf_copy_dram), on every
// channel of a chain's chip of a prefill load: Engram's tables' span by halves, half h the slot of module h's bucket
// up to that bucket's signature line. A half holds copies only on a chip that holds no bucket there; no region of
// the list moves for them.
constexpr uint32_t dsv41_dram_pf_copy_halves = TT_DSV41_ENGRAM_MODULES;
constexpr Dsv41DramRange dsv41_dram_pf_copy_half(uint32_t half) {
    return {TT_DSV41_ENGRAM_TABLE_DRAM_ADDR + uint64_t(half) * TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES,
            TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(half)};
}
static_assert(dsv41_dram_inside(dsv41_dram_pf_copy_half(0u), dsv41_dram_region_engram_tables) &&
                  dsv41_dram_inside(dsv41_dram_pf_copy_half(dsv41_dram_pf_copy_halves - 1u),
                                    dsv41_dram_region_engram_tables) &&
                  dsv41_dram_pf_copy_half(0u).end < dsv41_dram_pf_copy_half(1u).addr &&
                  dsv41_dram_pf_copy_half(0u).addr % 64u == 0u && dsv41_dram_pf_copy_half(1u).addr % 64u == 0u,
              "the copies' halves apart, from 64 B lines, inside Engram's tables' span");

static_assert(dsv41_dram_inside(dsv41_dram_embedding(), dsv41_dram_region_embedding) &&
                  dsv41_dram_inside(dsv41_dram_hc(), dsv41_dram_region_hc) &&
                  dsv41_dram_inside({dsv41_dram_layer_tables().addr, dsv41_dram_draft_final_norm().end},
                                    dsv41_dram_region_tables) &&
                  dsv41_dram_final_norm().addr % 64u == 0u && dsv41_dram_final_norm_bytes % 64u == 0u &&
                  dsv41_dram_draft_final_norm().end <= dsv41_dram_router_base &&
                  dsv41_dram_router_bias_vl().end - dsv41_dram_router_bias_vl().addr == 66048u &&
                  dsv41_dram_inside(dsv41_dram_router_bias_vl(), dsv41_dram_region_tables) &&
                  dsv41_dram_router_bias_vl().end <= dsv41_dram_router_base &&
                  dsv41_dram_inside(dsv41_dram_router(), dsv41_dram_region_router) &&
                  dsv41_dram_inside(dsv41_dram_compress(), dsv41_dram_region_compress) &&
                  dsv41_dram_inside(dsv41_dram_engram_park(), dsv41_dram_region_free) &&
                  dsv41_dram_engram_park().end <= dsv41_dram_park_reserved().addr &&
                  dsv41_dram_park_reserved().end <= dsv41_dram_engram_wkv().addr &&
                  dsv41_dram_engram_wkv().end <= dsv41_dram_token_map().addr &&
                  dsv41_dram_token_map().end <= dsv41_dram_park().addr &&
                  dsv41_dram_inside(dsv41_dram_park(), dsv41_dram_region_free) &&
                  dsv41_dram_park().end <= dsv41_dram_means_x().addr &&
                  dsv41_dram_means_x().end <= dsv41_dram_rings_w().addr &&
                  dsv41_dram_rings_w().end <= dsv41_dram_rings_park().addr &&
                  dsv41_dram_rings_park().end <= dsv41_dram_rings_home().addr &&
                  dsv41_dram_rings_home().end <= dsv41_dram_signature().addr &&
                  dsv41_dram_inside(dsv41_dram_plain_rope(), dsv41_dram_region_weights),
              "each of the map's regions inside its place in the list");

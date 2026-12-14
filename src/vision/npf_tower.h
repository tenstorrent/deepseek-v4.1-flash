// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's image tower and aligner (the release's inference/vision.py) on one chip, for next prefill's
// image rows: what the host proxy and the device's kernels share.
#pragma once

#include <stdint.h>

#include "vision/dsv41_tower_shape.h"
#include "runtime/ep32.h"

// The attention's score scale, 1 / sqrt(64), FP32 bits.
#define TT_TOWER_SCORE_SCALE_BITS 0x3E000000u

// A key past an image's patches scores this (BF16), through the score matmul's last K tile against an x of one:
// its exp is exactly zero.
#define TT_TOWER_KEY_MASK_BF16 0xC700u

// GELU as the SFPU computes it, x sigmoid(x (c1 + c3 x x)): the tanh form, c1 = 2 sqrt(2 / pi) and c3 = 0.044715 c1
// (FP32 bits), the sigmoid the tree's (kernels.sfpu sigmoid_parts).
#define TT_TOWER_GELU_C1_BITS 0x3FCC422Au
#define TT_TOWER_GELU_C3_BITS 0x3D922279u

static_assert(TT_TOWER_HEADS * TT_TOWER_HEAD_DIM == TT_TOWER_DIM && TT_TOWER_HIDDEN % 32u == 0u &&
              TT_TOWER_ROW % 64u == 0u && TT_TOWER_DIM % 64u == 0u);

// The device's layouts (one chip, its DRAM the tower's alone). Rows go in units of TT_NPF_TOWER_UNIT_ROWS, the
// column matmul's four blocks of 16; a unit's rows of a matrix are a record, [16 columns][row][16] BF16 (a chunk of
// 16 columns TT_NPF_TOWER_CHUNK_BYTES): what the packer leaves of a Dst tile, and the next matmul's spans as they
// are. A matrix's weights are records of a bank, 4 strips of 16 outputs: [K tile][strip][16 K][16 outputs] BF16
// (tt_matvec_bf16's tile), a bias a last K tile with it at its first K position. Record i of an array at `addr` of
// `bytes` each is in DRAM channel i % 8 at addr + i / 8 * bytes: whole 64 B lines.
#define TT_NPF_TOWER_UNIT_ROWS 64u
#define TT_NPF_TOWER_BANK_STRIPS 4u
#define TT_NPF_TOWER_CHUNK_BYTES (TT_NPF_TOWER_UNIT_ROWS * 32u)
#define TT_NPF_TOWER_K_TILE_BYTES (TT_NPF_TOWER_BANK_STRIPS * 512u)
// The K tiles a matmul takes from DRAM at a time, of its weights and of its x: an unpacker reaches 65,536 datums
// past its base.
#define TT_NPF_TOWER_SECTION 32u
constexpr uint32_t npf_tower_record_channel(uint32_t i) {
    return i % 8u;
}
constexpr uint32_t npf_tower_record_addr(uint32_t addr, uint32_t bytes, uint32_t i) {
    return addr + i / 8u * bytes;
}
constexpr uint32_t npf_tower_units(uint32_t rows) {
    return (rows + TT_NPF_TOWER_UNIT_ROWS - 1u) / TT_NPF_TOWER_UNIT_ROWS;
}
// The tower's rows as the aligner's gather reads them: a patch's 1,024 values row-major, a record.
#define TT_NPF_TOWER_PATCH_BYTES (TT_TOWER_DIM * 2u)
static_assert(TT_NPF_TOWER_SECTION * TT_NPF_TOWER_K_TILE_BYTES / 2u <= 65536u &&
              TT_NPF_TOWER_SECTION * TT_NPF_TOWER_CHUNK_BYTES / 2u <= 65536u && TT_NPF_TOWER_CHUNK_BYTES % 64u == 0u);

// A tower job's turn among the chip's tiles: before its work it waits for the word at wait_addr of the tile
// wait_coord to reach wait_count (none with a count of 0), and after it adds one to the word at done_addr of the
// tile done_coord (none with a coord of 0). A stage's jobs count at one word, which the next stage's wait for.
struct TtNpfTowerTurn {
    uint32_t wait_coord;
    uint32_t wait_addr;
    uint32_t wait_count;
    uint32_t done_coord;
    uint32_t done_addr;
};

#define TT_EP32_KIND_NPF_TOWER_DENSE 95u

// What a dense job does past its matmul: a bias (the weights' last K tile against an x of one), the GELU on Dst
// before the pack, the pack onto the rows the output's records hold (the packer's accumulation: a residual), the
// SwiGLU of a bank whose first two strips are a gate's and whose last two the same columns' up (the bank leaves 32
// columns, chunks 2 bank on), and the RoPE of its first rope_banks banks, each a head (its first 32 columns x, its
// last y): the bank leaves Dst in FP32 and the core rotates it by the unit's rows' cosines and sines, the unit's
// record at rope_addr ([row][32 cosines][32 sines] FP32), and rounds it to BF16 as the packer does. The exp and the
// max are the attention job's: exp(Dst / 8) of a nonpositive score, and the bank's four tiles' largest by column
// over the first.
#define TT_NPF_TOWER_BIAS 1u
#define TT_NPF_TOWER_GELU 2u
#define TT_NPF_TOWER_ADD 4u
#define TT_NPF_TOWER_SWIGLU 8u
#define TT_NPF_TOWER_ROPE 16u
#define TT_NPF_TOWER_EXP 32u
#define TT_NPF_TOWER_MAX 64u
#define TT_NPF_TOWER_ROPE_BYTES (TT_NPF_TOWER_UNIT_ROWS * TT_TOWER_HEAD_DIM * 4u)
// A unit's rows of the tower's width as a record, and of a block's q, k and v in turn.
#define TT_NPF_TOWER_STREAM_BYTES (TT_TOWER_DIM / 16u * TT_NPF_TOWER_CHUNK_BYTES)
#define TT_NPF_TOWER_QKV_BYTES (3u * TT_NPF_TOWER_STREAM_BYTES)

// A dense tile (BRISC and TRISC1): the column matmul of `units` units of rows from first_unit against `banks`
// banks of a matrix from first_bank, a unit and a bank at a time. The unit's x is its record at x_addr (k_tiles
// chunks), the bank's weights its record at w_addr (k_tiles K tiles and the bias's), both read a section of
// TT_NPF_TOWER_SECTION K tiles at a time; each K tile all four fidelity phases, so the products of the BF16
// weights and the BF16 x are exact. The bank's 64 columns of the unit's rows leave BF16 for the unit's record at
// out_addr (out_unit_bytes), chunks 4 bank on. A channel is read through read[channel] and written through
// write[channel]. work_addr is npf_tower_dense_work_bytes of L1. cycles_addr takes the job's cycles from its turn, then
// those it waited for DRAM's reads, those of its matmuls and those of its packs and writes.
struct TtNpfTowerDenseJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first_unit;
    uint32_t units;
    uint32_t first_bank;
    uint32_t banks;
    uint32_t k_tiles;
    uint32_t flags;
    uint32_t x_addr;
    uint32_t w_addr;
    uint32_t out_addr;
    uint32_t out_unit_bytes;
    uint32_t rope_addr;
    uint32_t rope_banks;
    uint32_t work_addr;
    uint32_t cycles_addr;
    TtNpfTowerTurn turn;
    uint32_t read[8];
    uint32_t write[8];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfTowerDenseJob) && sizeof(TtNpfTowerDenseJob) <= TT_EP32_JOB_BYTES);
// A dense tile's work area: a section of weights, the bias's K tile, a section of x, a span of ones a block, the
// bank's columns as packed, the same in FP32 and a unit's cosines and sines.
constexpr uint32_t npf_tower_dense_work_bytes =
    TT_NPF_TOWER_SECTION * TT_NPF_TOWER_K_TILE_BYTES + TT_NPF_TOWER_K_TILE_BYTES +
    TT_NPF_TOWER_SECTION * TT_NPF_TOWER_CHUNK_BYTES + TT_NPF_TOWER_CHUNK_BYTES +
    3u * TT_NPF_TOWER_BANK_STRIPS * TT_NPF_TOWER_CHUNK_BYTES + TT_NPF_TOWER_ROPE_BYTES;

#define TT_EP32_KIND_NPF_TOWER_GATHER 96u

// The aligner's gather tile (one core): `units` units of the token grid's rows from first_unit (the grid t_w wide,
// `tokens` tokens, row-major; a unit's rows past them zeros), each token's x its 3 by 3 patches' rows of the tower's
// output in turn (the patch grid n_h by n_w; zeros past it), a patch's row its record at f_addr
// (TT_NPF_TOWER_PATCH_BYTES). A unit's x goes to its record at x_addr as a dense job reads it. work_addr is
// npf_tower_gather_work_bytes of L1. cycles_addr takes the job's cycles from its turn.
struct TtNpfTowerGatherJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first_unit;
    uint32_t units;
    uint32_t tokens;
    uint32_t t_w;
    uint32_t n_h;
    uint32_t n_w;
    uint32_t f_addr;
    uint32_t x_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    TtNpfTowerTurn turn;
    uint32_t read[8];
    uint32_t write[8];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfTowerGatherJob) && sizeof(TtNpfTowerGatherJob) <= TT_EP32_JOB_BYTES);
// A gather tile's work area: a unit's rows of one patch as read, and as chunks.
constexpr uint32_t npf_tower_gather_work_bytes =
    TT_NPF_TOWER_UNIT_ROWS * TT_NPF_TOWER_PATCH_BYTES + TT_TOWER_DIM / 16u * TT_NPF_TOWER_CHUNK_BYTES;

#define TT_EP32_KIND_NPF_TOWER_NORM 97u

// The norm's output as the aligner's gather reads it: a patch's row a record (TT_NPF_TOWER_PATCH_BYTES).
#define TT_NPF_TOWER_NORM_ROWS 1u

// A norm tile (one core, in float): `units` units of rows from first_unit, each row of a unit's record at x_addr
// (TT_NPF_TOWER_STREAM_BYTES) times its inverse RMS and its column's weight (1,024 BF16 at w_addr of channel 0), to
// the unit's record at out_addr. A row's squares add in column order by fused multiply-adds from zero; its scale is
// the core's rsqrt approximation of fma(sum, 1 / 1024, TT_TOWER_NORM_EPS); a value is (x scale) weight rounded to
// BF16 as the packer rounds. work_addr is npf_tower_norm_work_bytes of L1.
struct TtNpfTowerNormJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first_unit;
    uint32_t units;
    uint32_t flags;
    uint32_t x_addr;
    uint32_t w_addr;
    uint32_t out_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    TtNpfTowerTurn turn;
    uint32_t read[8];
    uint32_t write[8];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfTowerNormJob) && sizeof(TtNpfTowerNormJob) <= TT_EP32_JOB_BYTES);
constexpr uint32_t npf_tower_norm_work_bytes = TT_NPF_TOWER_PATCH_BYTES + 2u * TT_NPF_TOWER_STREAM_BYTES;

// A unit of 64 keys as the attention's matmuls take them, a head at a time. Its keys are a bank of the scores'
// matmul, the keys the outputs: [K tile][4 strips][16 K][16 keys] BF16, 4 K tiles of the head's 64 values and a
// last one whose first K position is a key's mask (TT_TOWER_KEY_MASK_BF16 for a key past the image, else zero) and
// whose second is one (against a query's shift). Its values are a bank of the outputs' matmul, the keys the K:
// [16 keys][4 strips][16 keys][16 values], 4 K tiles. A key past the image has zeros for both.
#define TT_NPF_TOWER_KEY_K_TILES (TT_TOWER_HEAD_DIM / 16u + 1u)
#define TT_NPF_TOWER_KEYS_BYTES (TT_TOWER_HEADS * TT_NPF_TOWER_KEY_K_TILES * TT_NPF_TOWER_K_TILE_BYTES)
#define TT_NPF_TOWER_VALUES_BYTES (TT_TOWER_HEADS * TT_NPF_TOWER_UNIT_ROWS / 16u * TT_NPF_TOWER_K_TILE_BYTES)

#define TT_EP32_KIND_NPF_TOWER_KEYS 98u

// A keys tile (one core): `units` units of rows from first_unit of a block's k and v (the unit's record at qkv_addr,
// TT_NPF_TOWER_QKV_BYTES) laid as the attention takes them, the unit's records at keys_addr
// (TT_NPF_TOWER_KEYS_BYTES) and at values_addr (TT_NPF_TOWER_VALUES_BYTES); the image has `keys` rows. work_addr is
// npf_tower_keys_work_bytes of L1.
struct TtNpfTowerKeysJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first_unit;
    uint32_t units;
    uint32_t keys;
    uint32_t qkv_addr;
    uint32_t keys_addr;
    uint32_t values_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    TtNpfTowerTurn turn;
    uint32_t read[8];
    uint32_t write[8];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfTowerKeysJob) && sizeof(TtNpfTowerKeysJob) <= TT_EP32_JOB_BYTES);
constexpr uint32_t npf_tower_keys_work_bytes = TT_NPF_TOWER_STREAM_BYTES + TT_NPF_TOWER_KEYS_BYTES;

#define TT_EP32_KIND_NPF_TOWER_ATTN 99u

// An attention tile (BRISC and TRISC1): `units` units of query rows from first_unit against the image's key_units
// units of keys, `heads` heads from first_head, a unit and a head at a time. A unit of keys' scores are a matmul of
// the head's q (4 chunks of the unit's record at qkv_addr, and a last span of one and the row's shift) against the
// keys' bank, 64 keys of 64 rows in Dst. In a first pass over the keys the SFPU takes the four tiles' largest by
// column, packed in FP32, and the core each row's largest of those; the row's shift is minus that, rounded up to
// 7 significant bits. A second pass has the scores less the shift, exp(score / 8) on the SFPU packed BF16 (P), then
// P against a bank of ones (a row's sum of P) and against the keys'
// values, each packed in FP32 onto the units of keys before (the packer's accumulation). The core then multiplies a
// row's outputs by the reciprocal of its sum (an approximation and four Newton steps) and rounds to BF16 as the
// packer does: the head's 4 chunks of the unit's record at out_addr (TT_NPF_TOWER_STREAM_BYTES). work_addr is
// npf_tower_attn_work_bytes of L1.
struct TtNpfTowerAttnJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first_unit;
    uint32_t units;
    uint32_t first_head;
    uint32_t heads;
    uint32_t key_units;
    uint32_t qkv_addr;
    uint32_t keys_addr;
    uint32_t values_addr;
    uint32_t out_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    TtNpfTowerTurn turn;
    uint32_t read[8];
    uint32_t write[8];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfTowerAttnJob) && sizeof(TtNpfTowerAttnJob) <= TT_EP32_JOB_BYTES);
// An attention tile's work area: the head's q and its last span, a unit of keys' two banks, a bank of ones, a tile
// of scores and one of sums in FP32, P, the outputs in FP32 and as packed.
constexpr uint32_t npf_tower_attn_work_bytes = 2u * TT_NPF_TOWER_KEY_K_TILES * TT_NPF_TOWER_K_TILE_BYTES +
                                               7u * TT_NPF_TOWER_BANK_STRIPS * TT_NPF_TOWER_CHUNK_BYTES;

#define TT_EP32_KIND_NPF_TOWER_PROGRAM 100u

// A tile's stages of an image in one launch: `count` of the tower's jobs above, a table at table_addr of
// TT_NPF_TOWER_ENTRY_BYTES each, run one after another, each after its turn. cycles_addr takes the tile's cycles
// over all of them.
#define TT_NPF_TOWER_ENTRY_BYTES 256u
struct TtNpfTowerProgramJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t count;
    uint32_t table_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfTowerProgramJob) && sizeof(TtNpfTowerDenseJob) <= TT_NPF_TOWER_ENTRY_BYTES &&
              sizeof(TtNpfTowerGatherJob) <= TT_NPF_TOWER_ENTRY_BYTES &&
              sizeof(TtNpfTowerNormJob) <= TT_NPF_TOWER_ENTRY_BYTES &&
              sizeof(TtNpfTowerKeysJob) <= TT_NPF_TOWER_ENTRY_BYTES &&
              sizeof(TtNpfTowerAttnJob) <= TT_NPF_TOWER_ENTRY_BYTES);

constexpr bool npf_tower_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_NPF_TOWER_DENSE || kind == TT_EP32_KIND_NPF_TOWER_GATHER ||
           kind == TT_EP32_KIND_NPF_TOWER_NORM || kind == TT_EP32_KIND_NPF_TOWER_KEYS ||
           kind == TT_EP32_KIND_NPF_TOWER_ATTN || kind == TT_EP32_KIND_NPF_TOWER_PROGRAM;
}

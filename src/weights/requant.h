// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "gpt_oss/gguf.h"

#include <cstddef>
#include <cstdint>

constexpr uint32_t ttq_format_bf16_linear = 1;
constexpr uint32_t ttq_format_bf16_tensix = 2;
constexpr uint32_t ttq_format_bfp4_strip = 3;
// Format 4 used output-row shared exponents. Format 5 transposes each 16x16 tile:
// exponents[k_tile * 16 + row], data[k_tile * 256 + row * 16 + column].
constexpr uint32_t ttq_format_bfp8_strip = 5;
// DeepSeek V4.1's shares (dsv41_weights.h): a routed expert's matrix as its strips in turn ([strips][strip bytes],
// dsv41_expert_strip's), and a column job's weight sections ([1][bytes], dsv41_job_sections').
constexpr uint32_t ttq_format_dsv41_strips = 6;
constexpr uint32_t ttq_format_dsv41_sections = 7;
// A table as the device holds it: [parts][bytes], the bytes of its DRAM region in order.
constexpr uint32_t ttq_format_dsv41_table = 8;
constexpr uint32_t ttq_model_dsv41 = 41;
constexpr size_t ttq_name_bytes = 128;
constexpr size_t ttq_payload_alignment = 64;

constexpr size_t requant_bfp4_strip_columns = 2880;
constexpr size_t requant_bfp4_strip_rows = 16;
constexpr size_t requant_bfp4_strip_exponent_bytes = requant_bfp4_strip_columns;
constexpr size_t requant_bfp4_strip_data_bytes = requant_bfp4_strip_columns * requant_bfp4_strip_rows / 2;
constexpr size_t requant_bfp4_strip_bytes = requant_bfp4_strip_exponent_bytes + requant_bfp4_strip_data_bytes;
constexpr size_t requant_bfp8_strip_columns = 2880;
constexpr size_t requant_bfp8_strip_rows = 16;
constexpr size_t requant_bfp8_strip_exponent_bytes = requant_bfp8_strip_columns;
constexpr size_t requant_bfp8_strip_data_bytes = requant_bfp8_strip_columns * requant_bfp8_strip_rows;
constexpr size_t requant_bfp8_strip_bytes = requant_bfp8_strip_exponent_bytes + requant_bfp8_strip_data_bytes;

struct TtqHeader {
    char magic[8];
    uint32_t version;
    uint32_t model;
    uint32_t tensor_count;
    uint32_t reserved;
    uint64_t directory_offset;
    uint64_t data_offset;
    uint32_t layer_count;
    uint32_t expert_count;
    uint32_t dim;
    uint32_t vocab;
};

struct TtqRecord {
    char name[ttq_name_bytes];
    uint32_t format;
    uint32_t rank;
    uint64_t shape[4];
    uint64_t offset;
    uint64_t size;
};

uint16_t fp32_to_bf16(float value);
uint8_t pack_bfp4_value(float value, uint8_t exponent);
uint8_t pack_bfp8_value(float value, uint8_t exponent);
void pack_bfp4_section(const float *values, uint8_t *exponent, uint8_t *bfp4_data);
void pack_bfp8_section(const float *values, uint8_t *exponent, uint8_t *bfp8_data);
void write_requant(const char *output_path, const GgufFile &file);

// DeepSeek V4.1 Flash (tt-lab requant --dsv41): the release's element formats, their exact values, and BFP sections
// (16 consecutive K values of one weight row under one exponent) made from them.

constexpr uint32_t bfp4_magnitude_bits = 3;
constexpr uint32_t bfp8_magnitude_bits = 7;
constexpr size_t bfp_section = 16;

enum ShippedFormat : uint32_t {
    shipped_bf16,
    shipped_f32,
    shipped_fp8,      // E4M3, one UE8M0 scale a 32x32 block
    shipped_fp8_rows, // E4M3, one UE8M0 scale a 32 along K of each row (Engram table rows)
    shipped_fp4,      // two E2M1 a byte (low nibble first), one E8M0 scale a 32 along K of each row
};

float e4m3_to_f32(uint8_t bits);   // 0x7f and 0xff are NaN
float e8m0_to_f32(uint8_t bits);   // 2^(bits - 127); 0xff is NaN
float e2m1_to_f32(uint8_t nibble); // throws above 15
float bf16_to_f32(uint16_t bits);

// A shipped matrix in host memory, [rows][columns] logical (FP4: unpacked columns). FP8 scales are
// [rows / 32][columns / 32]; FP8 row and FP4 scales [rows][columns / 32]. `name` and `first_row` (the tensor's row
// its row 0 is) are for error messages.
struct ShippedMatrix {
    uint32_t format;
    const uint8_t *data;
    const uint8_t *scale;
    size_t rows;
    size_t columns;
    const char *name;
    size_t first_row;
};

// Throws, naming the tensor, its row and the column, unless `count` values of `row` from column `k0` are finite.
void require_finite(const ShippedMatrix &matrix, size_t row, size_t k0, const float *values, size_t count);

// The exact F32 values (as the release's convert.py and kernel.py dequantize them) of `count` columns of `row` from
// column `k0`.
void shipped_row_f32(const ShippedMatrix &matrix, size_t row, size_t k0, size_t count, float *values);

size_t bfp_section_bytes(uint32_t magnitude_bits);
void pack_bfp_section(const float *values, uint32_t magnitude_bits, uint8_t *exponent, uint8_t *data);
void unpack_bfp_section(const uint8_t *data, uint8_t exponent, uint32_t magnitude_bits, float *values);

// The BFP section of 16 shipped values under shipped scale `scale`, bit for bit what pack_bfp_section makes of their
// exact F32 values, from integer arithmetic. Valid for the scales the fast_scale functions accept.
// Against the source a section is exact only when every value is a multiple of its unit, 2^(exponent - 127 - (bits
// - 1)), and none clamps:
// - FP4 to BFP4 (8 code bytes in, 8 out, returns the exponent) is exact when the section's largest magnitude is at
//   most 3.0 scales, or when it holds no 0.5 and no 1.5. With a 4.0 or a 6.0 the unit is one scale: 0.5 becomes 1.0
//   and 1.5 becomes 2.0 (ties round away from zero). When the 0.5s and 1.5s outnumber the 4.0s and there is no 6.0,
//   the smaller exponent wins and every 4.0 clamps to 3.5.
// - FP8 to BFP8 (16 in, 16 out) keeps the values within 3 binades of the section's largest when the larger exponent
//   is taken; smaller ones round. False, with nothing written, on a NaN code.
bool fp4_fast_scale(uint8_t scale);
bool fp8_fast_scale(uint8_t scale);
uint8_t pack_fp4_section_bfp4(const uint8_t *codes, uint8_t scale, uint8_t *data);
bool pack_fp8_section_bfp8(const uint8_t *codes, uint8_t scale, uint8_t *exponent, uint8_t *data);

// The BFP section of `row`'s 16 values from column `k0` (a multiple of 16). FP4 to BFP4 and FP8 to BFP8 take the
// integer fast paths unless `generic` or the scale is outside their range; every other pair goes through F32. Throws
// on a value that is not finite.
void pack_shipped_section(const ShippedMatrix &matrix, size_t row, size_t k0, uint32_t magnitude_bits, bool generic,
                          uint8_t *exponent, uint8_t *data);

// A BFP packing rule: the converter's for a class one multiplier phase reads, and the levers its errors are compared
// under. pack_bfp_section is {2, false, 0}.
struct BfpRule {
    uint32_t exponents;   // Candidates from the largest value's exponent down; the least squared error is taken.
    bool ties_even;       // A tie goes to the even magnitude, else away from zero.
    uint32_t significant; // Magnitudes are rounded to this many significant bits; 0 keeps them all.
};
void pack_bfp_section_rule(const float *values, uint32_t magnitude_bits, const BfpRule &rule, uint8_t *exponent,
                           uint8_t *data);
// pack_shipped_section through F32 under `rule`.
void pack_shipped_section_rule(const ShippedMatrix &matrix, size_t row, size_t k0, uint32_t magnitude_bits,
                               const BfpRule &rule, uint8_t *exponent, uint8_t *data);

// One LoFi multiplier phase keeps a SrcA datum's top 5 significant bits and drops the rest
// (src/runtime/tt_matvec.cpp). A BFP8 section's data as that phase multiplies them, in place.
constexpr uint32_t lofi_significant_bits = 5;
void lofi_truncate_section(uint8_t *data);

// Error of packed values against their exact source, summed over a tensor.
struct QuantError {
    double error2 = 0.0;
    double reference2 = 0.0;
    double max_abs = 0.0;
    double magnitude = 0.0;       // The sum of the source's magnitudes.
    double magnitude_error = 0.0; // The sum of packed magnitude less source magnitude: its sign is the bias.
    uint64_t values = 0;
    uint64_t flushed = 0; // Nonzero values packed as zero.
    uint64_t clamped = 0; // Values past the section's largest magnitude.
    uint64_t sections = 0;
    uint64_t inexact_sections = 0;

    void add(const float *reference, const float *packed, size_t count);
    // A section's 16 source values against its packed bytes.
    void add_section(const float *reference, const uint8_t *data, uint8_t exponent, uint32_t magnitude_bits);
    void merge(const QuantError &other);
    double relative_rms() const;
    // The mean signed magnitude error over the mean magnitude.
    double relative_bias() const;
};

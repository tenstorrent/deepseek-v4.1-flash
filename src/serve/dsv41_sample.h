// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A row's token under a request's sampling filters, for the DeepSeek V4.1 server:
// the penalties, top_k and top_p. This file is the reference a device is held to bit for bit, and what the
// fake device samples by. It takes a row as the head holds it: each token's logit as FP32 bits in the head's own
// units, the row's words, the user's counts, and round 1's noised value as a function the caller brings (on a
// device the head kernel's own; the noise is not this file's).
//
// No tile can sort a row, so a pick is tested and the row is never sorted. Round 1's candidate is the greatest
// noised value. A candidate stands when fewer than top_k logits lie above its own and their mass is under top_p of
// the row's: two tests, each on the whole row. One that fails gives way to the same noise's best among the logits
// above it, three candidates at most; where the third fails too the row takes its top, which always stands. So a
// row's token is one both tests keep.
//
// What is exact: the mask, the counts, the order and every sum. A mass is a sum of integer weights, so no order of
// the sum exists for a device to mirror. What is rounded: a penalised logit and a weight, a token at a time, in
// operations that are each one IEEE binary32 multiply or one add to nearest even with a denormal result zero,
// never fused: the SFPU's multiply-add gives exactly that for a product alone and for a sum alone.
// Nothing here allocates.

#pragma once

#include <cstddef>
#include <cstdint>

// A weight is at most 2^23, the top logit's own: its two 12-bit digits, at most 2,048 and 4,095, sum exactly in
// FP32 over 4,096 tokens.
inline constexpr uint32_t dsv41_filter_weight_bits = 23;
// A row's tokens at most: a row of them, each of the top's weight, keeps both sides of the mass test under 2^64.
inline constexpr size_t dsv41_filter_tokens_most = size_t(1) << 17;
inline constexpr uint32_t dsv41_filter_count_most = 65535;
// 2^-f on [0, 1) as 1 + f (q0 + f (q1 + f (q2 + f q3))), FP32 bits from q0: the minimax fit, within 2.2e-6.
inline constexpr uint32_t dsv41_filter_pow[4] = {0xBF316DA1u, 0x3E754BD1u, 0xBD5AA045u, 0x3BE269FFu};

// FP32 bits in the SFPU's total order: sign and magnitude, -0 below +0.
constexpr int32_t dsv41_filter_order(uint32_t bits) {
    return (bits & 0x80000000u) != 0 ? int32_t(bits ^ 0x7FFFFFFFu) : int32_t(bits);
}

// One FP32 multiply and one FP32 add, on bits: to nearest even, a denormal operand read as zero and a denormal
// result given as zero, a NaN as 0x7FC00000.
[[nodiscard]] uint32_t dsv41_filter_mul(uint32_t a, uint32_t b);
[[nodiscard]] uint32_t dsv41_filter_add(uint32_t a, uint32_t b);

// A token's logit under the penalties: logit - (frequency x count + presence) where the reply has committed the
// token `count` times, as a multiply, an add and a subtract in that order; the logit's own bits where it has not.
// The two penalties are the request's over the logits' scale.
[[nodiscard]] uint32_t dsv41_filter_penalised(uint32_t logit, uint32_t count, uint32_t presence, uint32_t frequency);

// A token's weight against the row's greatest logit: floor(2^23 x 2^-y), y = (top - logit) x rtau, rtau the
// reciprocal of the row's tau. A subtract and a multiply, y's integer part split off exactly, 2^-fraction as
// 1 + f (q0 + f (q1 + f (q2 + f q3))) in four multiplies and four adds, within 2.2e-6 of it, then an exact scaling
// and floor. 2^23 for the top itself, 0 from y = 24 on.
[[nodiscard]] uint32_t dsv41_filter_weight(uint32_t logit, uint32_t top, uint32_t rtau);

// floor(2^23 x top_p) for a top_p under 1, 2^23 for 1 and over, 0 for one that is not above 0.
[[nodiscard]] uint32_t dsv41_filter_share(uint32_t top_p);

// A row's words, FP32 bits, as its user's request and its logits' scale give them.
struct Dsv41FilterWords {
    uint32_t tau;      // ln 2 x max(temperature, 1e-5) over the scale; 0: a greedy row.
    uint32_t rtau;     // 1 / tau; not read on a greedy row.
    uint32_t presence; // The penalties over the scale.
    uint32_t frequency;
};
// The words of a row whose logits have a scale of 1, which is every row of a host without a device.
[[nodiscard]] Dsv41FilterWords dsv41_filter_words(float temperature, float presence_penalty, float frequency_penalty);

struct Dsv41FilterRow {
    const uint32_t *logits; // A token's logit, FP32 bits.
    size_t tokens;
    const uint16_t *counts; // How often the reply has committed a token; null: no token is penalised.
    Dsv41FilterWords words;
    uint32_t top_k; // 0, or at least the tokens allowed: no count test.
    uint32_t top_p; // FP32 bits; 1 or more: no mass test, and no mass is made.
    // Whether the reply's form allows a token; null: every token. A token not allowed is not in the row.
    bool (*allowed)(const void *context, uint32_t token);
    // Round 1's value of a token from its penalised logit, FP32 bits. Not called on a greedy row.
    uint32_t (*noised)(const void *context, uint32_t token, uint32_t logit);
    const void *context;
};

enum class Dsv41FilterError : uint8_t {
    none,
    tokens,   // No token, or more than dsv41_filter_tokens_most.
    no_token, // The form allows none.
};

// A candidate and what its test read.
struct Dsv41FilterCandidate {
    uint32_t token;
    uint32_t logit; // Penalised.
    uint32_t above; // The allowed tokens whose penalised logit is above it.
    uint64_t mass;  // Their weights' sum; 0 where no mass test is run.
};

struct Dsv41Filtered {
    Dsv41FilterError error;
    uint32_t token;
    uint32_t candidates; // 1 to 3: the candidate taken is the last of them, unless the row fell.
    bool fell;           // The third candidate failed too: the token is the top's.
    Dsv41FilterCandidate candidate[3];
    uint32_t allowed;   // The tokens in the row.
    uint32_t top;       // The greatest penalised logit among them.
    uint32_t top_token; // Its token, the lowest among equals.
    uint64_t whole;     // The row's weights' sum; 0 where no mass test is run.
};

// The row's token. A greedy row's is its greatest penalised logit's, the lowest token among equals; a row with
// neither test on gives round 1's candidate.
[[nodiscard]] Dsv41Filtered dsv41_filter_pick(const Dsv41FilterRow &row);

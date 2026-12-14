// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_sample.h"

#include <algorithm>
#include <bit>

// Every float operation of the reference is dsv41_filter_mul's one multiply or dsv41_filter_add's one add, and none
// may be fused into a multiply-add: an SFPU's fused form rounds otherwise than IEEE's. The two are never inlined, so
// a product is a call's result, flushed on its bits, before anything adds to it, whatever the build's flags say of
// contraction.

namespace {

constexpr uint32_t sign_bit = 0x80000000u;
constexpr uint32_t one = 0x3F800000u;
constexpr uint32_t ln2 = 0x3F317218u;
// A weight is 0 from this many halvings on.
constexpr float halvings_most = float(dsv41_filter_weight_bits + 1);

constexpr uint32_t bits_of(float value) {
    return std::bit_cast<uint32_t>(value);
}

// A denormal as the zero of its sign.
constexpr uint32_t flushed(uint32_t bits) {
    return (bits & 0x7F800000u) != 0 ? bits : bits & sign_bit;
}

// An operation's result: a denormal as zero, any NaN as the one NaN.
constexpr uint32_t result_of(float value) {
    const uint32_t bits = bits_of(value);
    return (bits & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC00000u : flushed(bits);
}

// What one pass over a row reads against a candidate's logit.
struct Pass {
    uint32_t above = 0;
    uint64_t mass = 0, whole = 0;
    // The best noised value among the tokens above, the lowest token among equals.
    uint32_t next_token = 0, next_logit = 0, next_value = 0;
};

bool in_row(const Dsv41FilterRow &row, uint32_t token) {
    return !row.allowed || row.allowed(row.context, token);
}

uint32_t logit_of(const Dsv41FilterRow &row, uint32_t token) {
    return row.counts
               ? dsv41_filter_penalised(row.logits[token], row.counts[token], row.words.presence, row.words.frequency)
               : row.logits[token];
}

Pass pass_over(const Dsv41FilterRow &row, uint32_t logit, uint32_t top, bool masses) {
    Pass pass;
    for (uint32_t token = 0; token < row.tokens; ++token) {
        if (!in_row(row, token)) {
            continue;
        }
        const uint32_t own = logit_of(row, token);
        const uint32_t weight = masses ? dsv41_filter_weight(own, top, row.words.rtau) : 0;
        pass.whole += weight;
        if (dsv41_filter_order(own) <= dsv41_filter_order(logit)) {
            continue;
        }
        const uint32_t value = row.noised(row.context, token, own);
        if (pass.above == 0 || dsv41_filter_order(value) > dsv41_filter_order(pass.next_value)) {
            pass.next_token = token;
            pass.next_logit = own;
            pass.next_value = value;
        }
        ++pass.above;
        pass.mass += weight;
    }
    return pass;
}

} // namespace

[[gnu::noinline]] uint32_t dsv41_filter_mul(uint32_t a, uint32_t b) {
    return result_of(std::bit_cast<float>(flushed(a)) * std::bit_cast<float>(flushed(b)));
}

[[gnu::noinline]] uint32_t dsv41_filter_add(uint32_t a, uint32_t b) {
    return result_of(std::bit_cast<float>(flushed(a)) + std::bit_cast<float>(flushed(b)));
}

uint32_t dsv41_filter_penalised(uint32_t logit, uint32_t count, uint32_t presence, uint32_t frequency) {
    if (count == 0) {
        return logit;
    }
    const uint32_t times = bits_of(float(std::min(count, dsv41_filter_count_most)));
    const uint32_t penalty = dsv41_filter_add(dsv41_filter_mul(frequency, times), presence);
    return dsv41_filter_add(logit, penalty ^ sign_bit);
}

uint32_t dsv41_filter_weight(uint32_t logit, uint32_t top, uint32_t rtau) {
    const uint32_t y = dsv41_filter_mul(dsv41_filter_add(top, logit ^ sign_bit), rtau);
    const float halvings = std::bit_cast<float>(y);
    // The top's own weight for a logit not under it; none for a NaN and from halvings_most on.
    if (halvings <= 0.0f) {
        return uint32_t(1) << dsv41_filter_weight_bits;
    }
    if (!(halvings < halvings_most)) {
        return 0;
    }
    const uint32_t whole = uint32_t(halvings);
    const uint32_t f = dsv41_filter_add(y, bits_of(float(whole)) ^ sign_bit);
    uint32_t m = dsv41_filter_add(dsv41_filter_mul(dsv41_filter_pow[3], f), dsv41_filter_pow[2]);
    m = dsv41_filter_add(dsv41_filter_mul(m, f), dsv41_filter_pow[1]);
    m = dsv41_filter_add(dsv41_filter_mul(m, f), dsv41_filter_pow[0]);
    m = dsv41_filter_add(dsv41_filter_mul(m, f), one);
    // m is in (0.49, 1]: its 24 bits of mantissa, less the bits its exponent and the halvings shift out.
    const uint32_t shift = 127u + whole - (m >> 23 & 0xFFu);
    return shift < 24 ? ((m & 0x7FFFFFu) | 0x800000u) >> shift : 0;
}

uint32_t dsv41_filter_share(uint32_t top_p) {
    const uint32_t exponent = top_p >> 23 & 0xFFu;
    if ((top_p & sign_bit) != 0 || exponent >= 127) {
        return exponent >= 127 && (top_p & sign_bit) == 0 ? uint32_t(1) << dsv41_filter_weight_bits : 0;
    }
    const uint32_t shift = 127u - exponent;
    return shift < 24 ? ((top_p & 0x7FFFFFu) | 0x800000u) >> shift : 0;
}

Dsv41FilterWords dsv41_filter_words(float temperature, float presence_penalty, float frequency_penalty) {
    Dsv41FilterWords words{0, 0, bits_of(presence_penalty), bits_of(frequency_penalty)};
    if (temperature != 0.0f) {
        words.tau = dsv41_filter_mul(ln2, bits_of(std::max(temperature, 1e-5f)));
        words.rtau = bits_of(1.0f / std::bit_cast<float>(words.tau));
    }
    return words;
}

Dsv41Filtered dsv41_filter_pick(const Dsv41FilterRow &row) {
    Dsv41Filtered out{};
    if (row.tokens == 0 || row.tokens > dsv41_filter_tokens_most) {
        out.error = Dsv41FilterError::tokens;
        return out;
    }
    // Round 1: the row's greatest logit and, unless the row is greedy, its greatest noised value; the lowest token
    // among equals in both.
    const bool greedy = row.words.tau == 0;
    Dsv41FilterCandidate first{};
    uint32_t top = 0, top_token = 0, first_value = 0;
    for (uint32_t token = 0; token < row.tokens; ++token) {
        if (!in_row(row, token)) {
            continue;
        }
        const uint32_t own = logit_of(row, token);
        if (out.allowed == 0 || dsv41_filter_order(own) > dsv41_filter_order(top)) {
            top = own;
            top_token = token;
        }
        const uint32_t value = greedy ? own : row.noised(row.context, token, own);
        if (out.allowed == 0 || dsv41_filter_order(value) > dsv41_filter_order(first_value)) {
            first = {token, own, 0, 0};
            first_value = value;
        }
        ++out.allowed;
    }
    if (out.allowed == 0) {
        out.error = Dsv41FilterError::no_token;
        return out;
    }
    out.top = top;
    out.top_token = top_token;
    out.candidate[0] = first;
    out.candidates = 1;
    out.token = first.token;
    const bool counted = row.top_k != 0 && row.top_k < out.allowed;
    const bool masses = dsv41_filter_order(row.top_p) < dsv41_filter_order(one);
    if (greedy || (!counted && !masses)) {
        return out;
    }
    const uint64_t share = dsv41_filter_share(row.top_p);
    for (uint32_t round = 0; round < 3; ++round) {
        Dsv41FilterCandidate &candidate = out.candidate[round];
        const Pass pass = pass_over(row, candidate.logit, top, masses);
        candidate.above = pass.above;
        candidate.mass = pass.mass;
        out.whole = pass.whole;
        const bool few = !counted || pass.above < row.top_k;
        const bool light = !masses || pass.mass << dsv41_filter_weight_bits < share * pass.whole;
        if (pass.above == 0 || (few && light)) {
            return out;
        }
        if (round == 2) {
            break;
        }
        out.candidate[round + 1] = {pass.next_token, pass.next_logit, 0, 0};
        out.candidates = round + 2;
        out.token = pass.next_token;
    }
    out.fell = true;
    out.token = top_token;
    return out;
}

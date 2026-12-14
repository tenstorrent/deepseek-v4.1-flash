// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's Engram: the release's shapes and hash, a table row as the
// device holds it, the synthetic tables' rows and the gate, shared by the host, the image and the tests.
// It includes nothing of the firmware's, and its device arithmetic is 32-bit (the image links no 64-bit division).
#pragma once

#include <bit>
#include <stdint.h>

// The release's config.json (text only): the Engram modules before layers TT_DSV41_ENGRAM_LAYERS, each hashing a
// position's 2- to TT_DSV41_ENGRAM_NGRAM-grams of compressed token ids into TT_DSV41_ENGRAM_HEADS buckets an n-gram
// size, a bucket a prime number of rows from TT_DSV41_ENGRAM_BUCKET_START up, no prime twice.
#define TT_DSV41_VOCAB 129280u
#define TT_DSV41_ENGRAM_MODULES 2u
#define TT_DSV41_ENGRAM_LAYERS {1u, 14u}
#define TT_DSV41_ENGRAM_NGRAM 4u
#define TT_DSV41_ENGRAM_HEADS 8u
#define TT_DSV41_ENGRAM_LOOKUPS ((TT_DSV41_ENGRAM_NGRAM - 1u) * TT_DSV41_ENGRAM_HEADS)
#define TT_DSV41_ENGRAM_BUCKET_START 16000000u
#define TT_DSV41_ENGRAM_COMPRESSED_VOCAB 99092u
#define TT_DSV41_ENGRAM_PAD_TOKEN 2u
#define TT_DSV41_ENGRAM_ROW_VALUES 256u
// A position's x: its lookups' rows side by side, wkv's K.
#define TT_DSV41_ENGRAM_K (TT_DSV41_ENGRAM_LOOKUPS * TT_DSV41_ENGRAM_ROW_VALUES)
// A module's rows (engram_num_embeddings): its buckets' primes' sum.
constexpr uint32_t dsv41_engram_table_rows[TT_DSV41_ENGRAM_MODULES] = {384006168u, 384016682u};
// The hash multipliers by lookback (engram.py's compute_hash_multipliers, from tools/dsv41_engram_constants.py): odd,
// below 2^63 / the compressed vocab, so an id's product is below 2^63.
constexpr uint64_t dsv41_engram_multipliers[TT_DSV41_ENGRAM_MODULES][TT_DSV41_ENGRAM_NGRAM] = {
    {76632096046245ull, 4839876093313ull, 35959672319349ull, 73987337458391ull},
    {67716810739261ull, 51510806800915ull, 30921347202721ull, 82619226485591ull},
};

// A module's hash as the device takes it: each multiplier's words (low, high), and each lookup's (n-gram size, then
// head) prime and its magic floor(2^64 / prime), words (low, high).
struct TtDsv41EngramHash {
    uint32_t multiplier[TT_DSV41_ENGRAM_NGRAM][2];
    uint32_t prime[TT_DSV41_ENGRAM_LOOKUPS];
    uint32_t magic[TT_DSV41_ENGRAM_LOOKUPS][2];
};

// x mod prime for x = hi 2^32 + lo below 2^63: Barrett's quotient floor(x magic / 2^64) is the quotient or one less.
constexpr uint32_t dsv41_engram_mod(uint32_t lo, uint32_t hi, uint32_t prime, uint32_t magic_lo, uint32_t magic_hi) {
    const uint64_t a = uint64_t(hi) * magic_lo, b = uint64_t(lo) * magic_hi;
    const uint64_t middle = uint64_t(uint32_t(a)) + uint32_t(b) + uint32_t(uint64_t(lo) * magic_lo >> 32);
    const uint32_t quotient = hi * magic_hi + uint32_t(a >> 32) + uint32_t(b >> 32) + uint32_t(middle >> 32);
    const uint32_t rest = lo - quotient * prime;
    return rest >= prime ? rest - prime : rest;
}

// The token a position gives Engram's lookups, its own row's and the rows' behind it that look back to it: its own,
// or the pad token where the position is an image's (engram.py's dead token: a lookback stops at one, and a span is
// 4 positions or more, so no row looks past one; a span's own rows add nothing).
constexpr uint32_t dsv41_engram_lookup_token(uint32_t token, bool image) {
    return image ? TT_DSV41_ENGRAM_PAD_TOKEN : token;
}

// A position's bucket rows (engram.py's NgramHashState): `ids` its compressed id and then those of the 3 positions
// before it (the pad's before the sequence's start). The running XOR of id times multiplier over lookbacks 0 to n - 1
// is the n-gram's hash; lookup (n - 2) heads + head is its row in that bucket.
template<typename Hash, typename Ids, typename Rows>
constexpr void dsv41_engram_rows(const Hash &hash, const Ids &ids, Rows &rows) {
    uint32_t lo = 0, hi = 0;
    for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
        const uint32_t id = ids[back];
        const uint64_t low = uint64_t(id) * hash.multiplier[back][0];
        lo ^= uint32_t(low);
        hi ^= uint32_t(low >> 32) + id * hash.multiplier[back][1];
        for (uint32_t head = 0; back && head < TT_DSV41_ENGRAM_HEADS; ++head) {
            const uint32_t lookup = (back - 1u) * TT_DSV41_ENGRAM_HEADS + head;
            rows[lookup] = dsv41_engram_mod(lo, hi, hash.prime[lookup], hash.magic[lookup][0], hash.magic[lookup][1]);
        }
    }
}

// A table row as the device holds it, the one place its format lives: BFP8, its values in TT_DSV41_ENGRAM_ROW_CHUNKS
// chunks of 16 (a lookup's K chunks), each chunk's exponent and then the chunks' datums, which is an unpacker's tile of
// 16 rows of 16. Rows lie back to back from their bucket's start.
#define TT_DSV41_ENGRAM_ROW_CHUNKS (TT_DSV41_ENGRAM_ROW_VALUES / 16u)
#define TT_DSV41_ENGRAM_ROW_BYTES (TT_DSV41_ENGRAM_ROW_CHUNKS + TT_DSV41_ENGRAM_ROW_VALUES)
constexpr uint32_t dsv41_engram_row_exponent(uint32_t chunk) {
    return chunk;
}
constexpr uint32_t dsv41_engram_row_datums(uint32_t chunk) {
    return TT_DSV41_ENGRAM_ROW_CHUNKS + chunk * 16u;
}
static_assert(TT_DSV41_ENGRAM_ROW_BYTES % 4u == 0u && TT_DSV41_ENGRAM_K == 6144u);

// The synthetic tables: word `word` (little-endian, of TT_DSV41_ENGRAM_ROW_BYTES / 4) of row `row` of bucket `bucket`
// (module lookups + lookup), a function of the three so that any row is made without the table. Exponents from 120 to
// 127, datums any but -0 (as the packer leaves none).
constexpr uint32_t dsv41_engram_synthetic_word(uint32_t bucket, uint32_t row, uint32_t word) {
    uint32_t x = (row * 0x9E3779B1u) ^ (word * 0x85EBCA77u) ^ (bucket * 0xC2B2AE3Du);
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    x *= 0x297A2D39u;
    x ^= x >> 15;
    if (word < TT_DSV41_ENGRAM_ROW_CHUNKS / 4u) {
        return (x & 0x07070707u) + 0x78787878u;
    }
    // Bit 7 of each byte that is 0x80.
    const uint32_t y = x ^ 0x80808080u;
    const uint32_t minus_zero = ~(((y & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | y | 0x7F7F7F7Fu);
    return x & ~minus_zero;
}

// The synthetic token map: a token's compressed id, several tokens to an id as in the release's.
constexpr uint32_t dsv41_engram_synthetic_map(uint32_t token) {
    uint32_t x = token * 0x9E3779B1u;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    return x % TT_DSV41_ENGRAM_COMPRESSED_VOCAB;
}

// The gate of a stream from its row's sum of h w key over the model's dim and the inverse RMS of the stream and of
// the key (the norms' dsv41_inverse_rms of their sums of squares): the dot of the normed stream and key, times the
// gate weights, over sqrt(dim); sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)), as the release's, so a dot of +0 or -0
// takes its sign bit's side of the floor. `Ops` gives fma, mul and rsqrt on F32 as the core computes them (the host's
// are its proxies), so both sides share this arithmetic: every add is an fma's, and no product feeds a separate add,
// which a compiler may fuse.
#define TT_DSV41_ENGRAM_DIM 5120u
#define TT_DSV41_ENGRAM_DOT_FLOOR_BITS 0x358637BDu // 1e-6
constexpr uint32_t dsv41_engram_f32_bits(float value) {
    return std::bit_cast<uint32_t>(value);
}
constexpr float dsv41_engram_f32(uint32_t bits) {
    return std::bit_cast<float>(bits);
}

// e^z for z <= 0: z = n ln2 + r, then 2^n times a degree-6 polynomial of r; 0 below -87.
template<typename Ops> constexpr float dsv41_engram_exp_negative(float z) {
    if (dsv41_engram_f32_bits(z) >= 0xC2AE0000u) {
        return 0.0f;
    }
    // The nearest integer to z / ln2 in the low bits of a float of exponent 23.
    const float k = Ops::fma(z, 1.44269504f, 12582912.0f);
    const int32_t n = int32_t(dsv41_engram_f32_bits(k) - dsv41_engram_f32_bits(12582912.0f));
    const float whole = Ops::fma(k, 1.0f, -12582912.0f);
    float r = Ops::fma(whole, -0.693145751953125f, z);
    r = Ops::fma(whole, -1.428606765330187e-06f, r);
    float p = Ops::fma(r, 1.0f / 720.0f, 1.0f / 120.0f);
    p = Ops::fma(p, r, 1.0f / 24.0f);
    p = Ops::fma(p, r, 1.0f / 6.0f);
    p = Ops::fma(p, r, 0.5f);
    p = Ops::fma(p, r, 1.0f);
    p = Ops::fma(p, r, 1.0f);
    return Ops::mul(p, dsv41_engram_f32(uint32_t(n + 127) << 23));
}

template<typename Ops> constexpr float dsv41_engram_gate(float hwk, float rh, float rk) {
    // 1 / sqrt(dim).
    const float dot = Ops::mul(Ops::mul(hwk, Ops::mul(rh, rk)), 0.013975424859373685f);
    const uint32_t magnitude = dsv41_engram_f32_bits(dot) & 0x7FFFFFFFu;
    const float m =
        dsv41_engram_f32(magnitude < TT_DSV41_ENGRAM_DOT_FLOOR_BITS ? TT_DSV41_ENGRAM_DOT_FLOOR_BITS : magnitude);
    const float root = Ops::mul(m, Ops::rsqrt(m));
    const float e = dsv41_engram_exp_negative<Ops>(dsv41_engram_f32(dsv41_engram_f32_bits(root) | 0x80000000u));
    // 1 / (1 + e), 1 + e in [1, 2]: four Newton steps from a linear guess.
    const float d = Ops::fma(e, 1.0f, 1.0f);
    float s = dsv41_engram_f32(0x7EF311C3u - dsv41_engram_f32_bits(d));
    const float minus_d = dsv41_engram_f32(dsv41_engram_f32_bits(d) ^ 0x80000000u);
    for (uint32_t i = 0; i < 4u; ++i) {
        s = Ops::mul(s, Ops::fma(minus_d, s, 2.0f));
    }
    return dsv41_engram_f32_bits(dot) >> 31 ? Ops::mul(e, s) : s;
}

#if !defined(__riscv)
#include <array>
#include <stdexcept>
#include <string>

// A module's hash and each lookup's bucket's first row in the module's table (the release's row ids are these plus the
// bucket rows). engram.py's EngramLayout hands every (module, n-gram size, head) the next prime from the bucket start
// not yet handed out: the primes from there in order. Throws unless they sum to the module's rows.
struct Dsv41EngramLayout {
    TtDsv41EngramHash hash[TT_DSV41_ENGRAM_MODULES];
    uint32_t offset[TT_DSV41_ENGRAM_MODULES][TT_DSV41_ENGRAM_LOOKUPS];
};
inline Dsv41EngramLayout dsv41_engram_layout() {
    const auto prime = [](uint32_t n) {
        for (uint32_t d = 2; d * d <= n; ++d) {
            if (n % d == 0u) {
                return false;
            }
        }
        return true;
    };
    Dsv41EngramLayout layout{};
    uint32_t candidate = TT_DSV41_ENGRAM_BUCKET_START;
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
            layout.hash[m].multiplier[back][0] = uint32_t(dsv41_engram_multipliers[m][back]);
            layout.hash[m].multiplier[back][1] = uint32_t(dsv41_engram_multipliers[m][back] >> 32);
        }
        uint32_t rows = 0;
        for (uint32_t lookup = 0; lookup < TT_DSV41_ENGRAM_LOOKUPS; ++lookup, ++candidate) {
            while (!prime(candidate)) {
                ++candidate;
            }
            // floor(2^64 / p) = floor((2^64 - 1) / p): p is odd, so it does not divide 2^64.
            const uint64_t magic = ~0ull / candidate;
            layout.hash[m].prime[lookup] = candidate;
            layout.hash[m].magic[lookup][0] = uint32_t(magic);
            layout.hash[m].magic[lookup][1] = uint32_t(magic >> 32);
            layout.offset[m][lookup] = rows;
            rows += candidate;
        }
        if (rows != dsv41_engram_table_rows[m]) {
            throw std::runtime_error("dsv41 engram: module " + std::to_string(m) + "'s primes sum to " +
                                     std::to_string(rows) + " rows, the release's table has " +
                                     std::to_string(dsv41_engram_table_rows[m]));
        }
    }
    return layout;
}

// Row `row` of bucket `bucket` of the synthetic tables.
inline std::array<uint8_t, TT_DSV41_ENGRAM_ROW_BYTES> dsv41_engram_synthetic_row(uint32_t bucket, uint32_t row) {
    std::array<uint8_t, TT_DSV41_ENGRAM_ROW_BYTES> bytes;
    for (uint32_t word = 0; word < TT_DSV41_ENGRAM_ROW_BYTES / 4u; ++word) {
        const uint32_t value = dsv41_engram_synthetic_word(bucket, row, word);
        for (uint32_t b = 0; b < 4u; ++b) {
            bytes[word * 4u + b] = uint8_t(value >> (8u * b));
        }
    }
    return bytes;
}
#endif

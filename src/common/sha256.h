// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// SHA-256 (FIPS 180-4) of a stream of bytes, for file digests and the resident weights' signature.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

class Sha256 {
  public:
    using Digest = std::array<uint8_t, 32>;

    void add(const void *data, size_t bytes) {
        const uint8_t *in = (const uint8_t *)data;
        length_ += bytes;
        while (bytes) {
            if (filled_ == 0 && bytes >= sizeof(block_)) {
                compress(in);
                in += sizeof(block_);
                bytes -= sizeof(block_);
                continue;
            }
            const size_t take = std::min(bytes, sizeof(block_) - filled_);
            std::memcpy(block_ + filled_, in, take);
            filled_ += take;
            in += take;
            bytes -= take;
            if (filled_ == sizeof(block_)) {
                compress(block_);
                filled_ = 0;
            }
        }
    }

    // The digest of everything added. The object is spent.
    Digest finish() {
        const uint64_t bits = length_ * 8u;
        const uint8_t one = 0x80;
        const uint8_t zeros[64] = {};
        add(&one, 1);
        add(zeros, (sizeof(block_) + 56u - filled_) % sizeof(block_));
        uint8_t size[8];
        for (uint32_t i = 0; i < 8u; ++i) {
            size[i] = uint8_t(bits >> (56u - 8u * i));
        }
        add(size, sizeof(size));
        Digest digest;
        for (uint32_t i = 0; i < 32u; ++i) {
            digest[i] = uint8_t(state_[i / 4u] >> (24u - 8u * (i % 4u)));
        }
        return digest;
    }

    // Overwrites what the object holds of the bytes added, its state and its block, after a secret was hashed. The
    // stores go through volatile pointers, which a compiler may not drop. The object is spent.
    void wipe() {
        volatile uint32_t *state = state_;
        for (size_t i = 0; i < std::size(state_); ++i) {
            state[i] = 0;
        }
        volatile uint8_t *block = block_;
        for (size_t i = 0; i < sizeof(block_); ++i) {
            block[i] = 0;
        }
        filled_ = 0;
        length_ = 0;
    }

    static std::string hex(const Digest &digest) {
        constexpr char digits[] = "0123456789abcdef";
        std::string text;
        for (const uint8_t byte : digest) {
            text += digits[byte >> 4];
            text += digits[byte & 15u];
        }
        return text;
    }

  private:
    static constexpr uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };

#if defined(__x86_64__)
    // One block by the SHA extensions, for the hashes of whole states and share files.
    __attribute__((target("sha,sse4.1"))) void compress_sha(const uint8_t *block) {
        const __m128i bytes = _mm_set_epi64x(0x0c0d0e0f08090a0bll, 0x0405060700010203ll);
        const __m128i dcba = _mm_loadu_si128((const __m128i *)state_);
        const __m128i hgfe = _mm_loadu_si128((const __m128i *)(state_ + 4));
        const __m128i cdab = _mm_shuffle_epi32(dcba, 0xB1), efgh = _mm_shuffle_epi32(hgfe, 0x1B);
        __m128i abef = _mm_alignr_epi8(cdab, efgh, 8), cdgh = _mm_blend_epi16(efgh, cdab, 0xF0);
        const __m128i abef_in = abef, cdgh_in = cdgh;
        __m128i w[4];
        for (uint32_t i = 0; i < 4u; ++i) {
            w[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(block + 16u * i)), bytes);
        }
        for (uint32_t i = 0; i < 16u; ++i) {
            __m128i &now = w[i % 4u];
            if (i >= 4u) {
                const __m128i last = w[(i + 3u) % 4u];
                const __m128i sum = _mm_add_epi32(_mm_sha256msg1_epu32(now, w[(i + 1u) % 4u]),
                                                  _mm_alignr_epi8(last, w[(i + 2u) % 4u], 4));
                now = _mm_sha256msg2_epu32(sum, last);
            }
            const __m128i add = _mm_add_epi32(now, _mm_loadu_si128((const __m128i *)(k + 4u * i)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, add);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(add, 0x0E));
        }
        abef = _mm_add_epi32(abef, abef_in);
        cdgh = _mm_add_epi32(cdgh, cdgh_in);
        const __m128i feba = _mm_shuffle_epi32(abef, 0x1B), dchg = _mm_shuffle_epi32(cdgh, 0xB1);
        _mm_storeu_si128((__m128i *)state_, _mm_blend_epi16(feba, dchg, 0xF0));
        _mm_storeu_si128((__m128i *)(state_ + 4), _mm_alignr_epi8(dchg, feba, 8));
    }
#endif

    void compress(const uint8_t *block) {
#if defined(__x86_64__)
        static const bool extended = __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
        if (extended) {
            compress_sha(block);
            return;
        }
#endif
        uint32_t w[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            w[i] = uint32_t(block[4u * i]) << 24 | uint32_t(block[4u * i + 1u]) << 16 |
                   uint32_t(block[4u * i + 2u]) << 8 | block[4u * i + 3u];
        }
        for (uint32_t i = 16; i < 64u; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15u], 7) ^ std::rotr(w[i - 15u], 18) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = std::rotr(w[i - 2u], 17) ^ std::rotr(w[i - 2u], 19) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t v[8];
        std::memcpy(v, state_, sizeof(v));
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = std::rotr(v[4], 6) ^ std::rotr(v[4], 11) ^ std::rotr(v[4], 25);
            const uint32_t choose = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const uint32_t t1 = v[7] + s1 + choose + k[i] + w[i];
            const uint32_t s0 = std::rotr(v[0], 2) ^ std::rotr(v[0], 13) ^ std::rotr(v[0], 22);
            const uint32_t majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            std::memmove(v + 1, v, 7u * sizeof(uint32_t));
            v[4] += t1;
            v[0] = t1 + s0 + majority;
        }
        for (uint32_t i = 0; i < 8u; ++i) {
            state_[i] += v[i];
        }
    }

    uint32_t state_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t block_[64];
    size_t filled_ = 0;
    uint64_t length_ = 0;
};

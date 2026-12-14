// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "vision/dsv41_image.h"

#include "common/sha256.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t patch = 14, token_patches = TT_TOWER_RATIO, max_span_tokens = TT_TOWER_MAX_TOKENS;
constexpr uint32_t min_pixels = 295936;

// An image's working memory, a piece after another; a decode starts it again.
struct Arena {
    std::unique_ptr<uint8_t[]> memory;
    size_t size = 0, used = 0;

    // `count` values of T, not cleared; null when they do not fit.
    template<typename T> T *take(size_t count) {
        const size_t begin = (used + 63u) / 64u * 64u;
        if (begin > size || count > (size - begin) / sizeof(T)) {
            return nullptr;
        }
        used = begin + count * sizeof(T);
        return (T *)(memory.get() + begin);
    }
};

// A decode's memory and its first failure.
struct Work {
    Arena &arena;
    size_t pixels;
    Dsv41ImageError error = Dsv41ImageError::none;
    const char *what = "";

    bool fail(Dsv41ImageError e, const char *text) {
        if (error == Dsv41ImageError::none) {
            error = e;
            what = text;
        }
        return false;
    }
    template<typename T> T *take(size_t count) {
        T *taken = arena.take<T>(count);
        if (!taken) {
            fail(Dsv41ImageError::too_large, "the image's working memory");
        }
        return taken;
    }
    // Whether an image of this size is one the memory was taken for.
    bool sized(uint64_t width, uint64_t height) {
        if (width == 0u || height == 0u) {
            return fail(Dsv41ImageError::corrupt, "an image of no pixel");
        }
        return width * height <= pixels || fail(Dsv41ImageError::too_large, "the image's pixels");
    }
};

uint32_t be16(const uint8_t *p) {
    return uint32_t(p[0]) << 8 | p[1];
}
uint32_t be32(const uint8_t *p) {
    return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3];
}

// --- zlib's inflate (RFC 1950, 1951), for a PNG's data.

struct InflateBits {
    const uint8_t *at, *end;
    uint64_t buffer = 0;
    uint32_t count = 0;
    // Bits past the stream's end, read as zeros.
    uint32_t past = 0;

    void fill() {
        while (count <= 56u) {
            if (at < end) {
                buffer |= uint64_t(*at++) << count;
            } else {
                past += 8u;
            }
            count += 8u;
        }
    }
    uint32_t take(uint32_t bits) {
        fill();
        const uint32_t value = uint32_t(buffer & ((uint64_t(1) << bits) - 1u));
        buffer >>= bits;
        count -= bits;
        return value;
    }
    // Whether a bit past the stream's end was used.
    bool overran() const {
        return past > count;
    }
};

// A canonical Huffman code: the codes of 10 bits or fewer by their bits as read, (symbol << 4 | length), and every
// code by its length's count and its symbols in order.
struct InflateCode {
    static constexpr uint32_t fast_bits = 10;
    uint16_t fast[1u << fast_bits];
    uint16_t count[16];
    uint16_t symbol[288];
};

bool inflate_code(InflateCode &code, const uint8_t *lengths, uint32_t symbols) {
    std::fill(std::begin(code.fast), std::end(code.fast), uint16_t(0));
    std::fill(std::begin(code.count), std::end(code.count), uint16_t(0));
    for (uint32_t s = 0; s < symbols; ++s) {
        ++code.count[lengths[s]];
    }
    code.count[0] = 0;
    uint32_t next[16] = {}, offset[16] = {};
    int32_t left = 1;
    for (uint32_t len = 1; len < 16u; ++len) {
        left = left * 2 - int32_t(code.count[len]);
        if (left < 0) {
            return false;
        }
        next[len] = len == 1u ? 0u : (next[len - 1u] + code.count[len - 1u]) << 1;
        offset[len] = len == 1u ? 0u : offset[len - 1u] + code.count[len - 1u];
    }
    for (uint32_t s = 0; s < symbols; ++s) {
        const uint32_t len = lengths[s];
        if (len == 0u) {
            continue;
        }
        code.symbol[offset[len]++] = uint16_t(s);
        const uint32_t bits = next[len]++;
        if (len > InflateCode::fast_bits) {
            continue;
        }
        uint32_t reversed = 0;
        for (uint32_t b = 0; b < len; ++b) {
            reversed |= (bits >> b & 1u) << (len - 1u - b);
        }
        for (uint32_t i = reversed; i < 1u << InflateCode::fast_bits; i += 1u << len) {
            code.fast[i] = uint16_t(s << 4 | len);
        }
    }
    return true;
}

// The next symbol, or -1 for bits that are no code.
int32_t inflate_symbol(InflateBits &bits, const InflateCode &code) {
    bits.fill();
    const uint16_t fast = code.fast[bits.buffer & ((1u << InflateCode::fast_bits) - 1u)];
    if (fast) {
        bits.buffer >>= fast & 15u;
        bits.count -= fast & 15u;
        return fast >> 4;
    }
    int32_t value = 0, first = 0, index = 0;
    for (uint32_t len = 1; len < 16u; ++len) {
        value |= int32_t(bits.buffer >> (len - 1u) & 1u);
        const int32_t count = code.count[len];
        if (value - count < first) {
            bits.buffer >>= len;
            bits.count -= len;
            return code.symbol[index + (value - first)];
        }
        index += count;
        first = (first + count) << 1;
        value <<= 1;
    }
    return -1;
}

constexpr uint16_t inflate_length_base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                              31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t inflate_length_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                              2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t inflate_distance_base[30] = {1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
                                                33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
                                                1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t inflate_distance_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                                6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

struct Inflate {
    InflateBits bits;
    uint8_t *out;
    size_t size, at = 0;
    InflateCode lengths, distances;
};

// A block's symbols under the two codes, to its end symbol.
bool inflate_block(Inflate &z) {
    for (;;) {
        const int32_t symbol = inflate_symbol(z.bits, z.lengths);
        if (symbol < 0 || symbol > 285 || z.bits.overran()) {
            return false;
        }
        if (symbol == 256) {
            return true;
        }
        if (symbol < 256) {
            if (z.at == z.size) {
                return false;
            }
            z.out[z.at++] = uint8_t(symbol);
            continue;
        }
        const size_t length = inflate_length_base[symbol - 257] + z.bits.take(inflate_length_extra[symbol - 257]);
        const int32_t d = inflate_symbol(z.bits, z.distances);
        if (d < 0 || d > 29) {
            return false;
        }
        const size_t distance = inflate_distance_base[d] + z.bits.take(inflate_distance_extra[d]);
        if (distance > z.at || length > z.size - z.at) {
            return false;
        }
        for (size_t i = 0; i < length; ++i, ++z.at) {
            z.out[z.at] = z.out[z.at - distance];
        }
    }
}

bool inflate_stored(Inflate &z) {
    z.bits.take(z.bits.count % 8u);
    const uint32_t length = z.bits.take(16), check = z.bits.take(16);
    if ((length ^ check) != 0xFFFFu || length > z.size - z.at) {
        return false;
    }
    for (uint32_t i = 0; i < length; ++i) {
        z.out[z.at++] = uint8_t(z.bits.take(8));
    }
    return !z.bits.overran();
}

bool inflate_fixed(Inflate &z) {
    uint8_t lengths[288], distances[30];
    for (uint32_t s = 0; s < 288u; ++s) {
        lengths[s] = s < 144u ? 8 : s < 256u ? 9 : s < 280u ? 7 : 8;
    }
    std::fill(std::begin(distances), std::end(distances), uint8_t(5));
    return inflate_code(z.lengths, lengths, 288u) && inflate_code(z.distances, distances, 30u) && inflate_block(z);
}

bool inflate_dynamic(Inflate &z) {
    constexpr uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    const uint32_t literals = z.bits.take(5) + 257u, distances = z.bits.take(5) + 1u, codes = z.bits.take(4) + 4u;
    uint8_t lengths[288 + 32] = {};
    for (uint32_t i = 0; i < codes; ++i) {
        lengths[order[i]] = uint8_t(z.bits.take(3));
    }
    InflateCode code;
    if (literals > 286u || distances > 30u || !inflate_code(code, lengths, 19u)) {
        return false;
    }
    std::fill(std::begin(lengths), std::end(lengths), uint8_t(0));
    for (uint32_t i = 0; i < literals + distances;) {
        const int32_t symbol = inflate_symbol(z.bits, code);
        if (symbol < 0 || symbol > 18 || (symbol == 16 && i == 0u)) {
            return false;
        }
        if (symbol < 16) {
            lengths[i++] = uint8_t(symbol);
            continue;
        }
        const uint8_t value = symbol == 16 ? lengths[i - 1u] : 0;
        const uint32_t repeat = symbol == 16   ? 3u + z.bits.take(2)
                                : symbol == 17 ? 3u + z.bits.take(3)
                                               : 11u + z.bits.take(7);
        if (repeat > literals + distances - i) {
            return false;
        }
        std::fill_n(lengths + i, repeat, value);
        i += repeat;
    }
    return lengths[256] != 0u && inflate_code(z.lengths, lengths, literals) &&
           inflate_code(z.distances, lengths + literals, distances) && inflate_block(z);
}

// A zlib stream's `size` bytes at `out`; false when it is not that, whole and with its sum.
bool inflate(const uint8_t *in, size_t bytes, uint8_t *out, size_t size) {
    if (bytes < 6u || (in[0] & 15u) != 8u || (in[0] >> 4) > 7u || be16(in) % 31u || (in[1] & 32u)) {
        return false;
    }
    Inflate z{{in + 2, in + bytes}, out, size, 0, {}, {}};
    for (bool last = false; !last;) {
        last = z.bits.take(1) != 0u;
        const uint32_t kind = z.bits.take(2);
        const bool held = kind == 0u   ? inflate_stored(z)
                          : kind == 1u ? inflate_fixed(z)
                                       : kind == 2u && inflate_dynamic(z);
        if (!held || z.bits.overran()) {
            return false;
        }
    }
    z.bits.take(z.bits.count % 8u);
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < size; ++i) {
        a = (a + out[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 4u; ++i) {
        sum = sum << 8 | z.bits.take(8);
    }
    return z.at == size && !z.bits.overran() && sum == (b << 16 | a);
}

// --- PNG.

struct Png {
    uint32_t width = 0, height = 0, depth = 0, colour = 0, interlace = 0, channels = 0;
    const uint8_t *palette = nullptr;
    uint32_t palette_entries = 0;
};

constexpr uint8_t png_signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};

// A scanline's bytes of `width` pixels.
size_t png_row_bytes(const Png &png, uint32_t width) {
    return (size_t(width) * png.channels * png.depth + 7u) / 8u;
}

// Adam7's pass p of an interlaced image, or the whole of one that is not: its first pixel and its steps.
struct PngPass {
    uint32_t x0, y0, dx, dy;
};
PngPass png_pass(const Png &png, uint32_t p) {
    constexpr PngPass adam7[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4},
                                  {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
    return png.interlace ? adam7[p] : PngPass{0, 0, 1, 1};
}
uint32_t png_pass_size(uint32_t size, uint32_t first, uint32_t step) {
    return first >= size ? 0u : (size - first + step - 1u) / step;
}

// A scanline's filter undone in place: `row` behind its filter byte, `before` the scanline above or null.
bool png_unfilter(uint8_t filter, uint8_t *row, const uint8_t *before, size_t bytes, size_t pixel_bytes) {
    for (size_t i = 0; i < bytes; ++i) {
        const int32_t left = i >= pixel_bytes ? row[i - pixel_bytes] : 0, up = before ? before[i] : 0;
        const int32_t corner = before && i >= pixel_bytes ? before[i - pixel_bytes] : 0;
        const int32_t estimate = left + up - corner;
        const int32_t pl = std::abs(estimate - left), pu = std::abs(estimate - up), pc = std::abs(estimate - corner);
        const int32_t paeth = pl <= pu && pl <= pc ? left : pu <= pc ? up : corner;
        const int32_t add[5] = {0, left, up, (left + up) / 2, paeth};
        row[i] = uint8_t(row[i] + add[std::min<uint8_t>(filter, 4)]);
    }
    return filter <= 4u;
}

// Pixel x of a scanline as Pillow's convert("RGB") has it: alpha dropped, a 16-bit colour sample's high byte, a
// 16-bit grey clipped at 255, a grey of fewer bits spread over 0 to 255.
bool png_pixel(const Png &png, const uint8_t *row, uint32_t x, uint8_t *rgb) {
    const auto sample = [&](uint32_t channel) -> uint32_t {
        const size_t at = (size_t(x) * png.channels + channel) * png.depth;
        if (png.depth == 16u) {
            return be16(row + at / 8u);
        }
        return uint32_t(row[at / 8u] >> (8u - png.depth - at % 8u)) & ((1u << png.depth) - 1u);
    };
    if (png.colour == 3u) {
        const uint32_t index = sample(0);
        if (index >= png.palette_entries) {
            return false;
        }
        std::copy_n(png.palette + index * 3u, 3u, rgb);
        return true;
    }
    const bool grey = png.colour == 0u || png.colour == 4u;
    for (uint32_t c = 0; c < 3u; ++c) {
        const uint32_t v = sample(grey ? 0u : c);
        const uint32_t deep = grey && png.colour == 0u ? std::min(v, 255u) : v >> 8;
        rgb[c] = uint8_t(png.depth == 16u ? deep : v * 255u / ((1u << png.depth) - 1u));
    }
    return true;
}

Dsv41ImagePixels png_decode(Work &work, std::span<const uint8_t> file) {
    const auto failed = [&](Dsv41ImageError e, const char *what) {
        work.fail(e, what);
        return Dsv41ImagePixels{work.error, work.what, 0, 0, nullptr};
    };
    Png png;
    uint8_t *data = work.take<uint8_t>(file.size());
    if (!data) {
        return failed(Dsv41ImageError::too_large, "");
    }
    size_t data_bytes = 0;
    bool ended = false;
    for (size_t at = 8; !ended;) {
        if (file.size() - at < 12u || be32(file.data() + at) > file.size() - at - 12u) {
            return failed(Dsv41ImageError::corrupt, "a PNG chunk past the file's end");
        }
        const uint32_t length = be32(file.data() + at);
        const uint8_t *body = file.data() + at + 8u;
        const std::string_view kind((const char *)file.data() + at + 4u, 4u);
        if ((kind == "IHDR") != (at == 8u) || (kind == "IHDR" && length != 13u)) {
            return failed(Dsv41ImageError::corrupt, "a PNG's header chunk");
        }
        if (kind == "IHDR") {
            png = {be32(body), be32(body + 4), body[8], body[9], body[12], 0, nullptr, 0};
            constexpr uint8_t channels[7] = {1, 0, 3, 1, 2, 0, 4};
            png.channels = png.colour < 7u ? channels[png.colour] : 0u;
            const bool deep = png.depth == 8u || png.depth == 16u,
                       shallow = png.depth == 1u || png.depth == 2u || png.depth == 4u;
            const bool depth_held = png.colour == 0u   ? deep || shallow
                                    : png.colour == 3u ? shallow || png.depth == 8u
                                                       : deep;
            if (png.channels == 0u || !depth_held || body[10] || body[11] || png.interlace > 1u) {
                return failed(Dsv41ImageError::corrupt, "a PNG's header");
            }
            if (!work.sized(png.width, png.height)) {
                return failed(work.error, work.what);
            }
        }
        if (kind == "PLTE") {
            png.palette = body;
            png.palette_entries = length / 3u;
        }
        if (kind == "IDAT") {
            std::copy_n(body, length, data + data_bytes);
            data_bytes += length;
        }
        ended = kind == "IEND";
        at += size_t(length) + 12u;
    }
    if (png.colour == 3u && png.palette_entries == 0u) {
        return failed(Dsv41ImageError::corrupt, "a PNG of palette indices with no palette");
    }
    const uint32_t passes = png.interlace ? 7u : 1u;
    size_t raw_bytes = 0;
    for (uint32_t p = 0; p < passes; ++p) {
        const PngPass pass = png_pass(png, p);
        const uint32_t w = png_pass_size(png.width, pass.x0, pass.dx), h = png_pass_size(png.height, pass.y0, pass.dy);
        raw_bytes += w ? size_t(h) * (png_row_bytes(png, w) + 1u) : 0u;
    }
    uint8_t *raw = work.take<uint8_t>(raw_bytes), *rgb = work.take<uint8_t>(size_t(png.width) * png.height * 3u);
    if (!raw || !rgb) {
        return failed(Dsv41ImageError::too_large, "");
    }
    if (!inflate(data, data_bytes, raw, raw_bytes)) {
        return failed(Dsv41ImageError::corrupt, "a PNG's compressed data");
    }
    const size_t pixel_bytes = std::max<size_t>(1u, png.channels * png.depth / 8u);
    uint8_t *line = raw;
    for (uint32_t p = 0; p < passes; ++p) {
        const PngPass pass = png_pass(png, p);
        const uint32_t w = png_pass_size(png.width, pass.x0, pass.dx), h = png_pass_size(png.height, pass.y0, pass.dy);
        const size_t bytes = png_row_bytes(png, w);
        for (uint32_t y = 0; w && y < h; ++y, line += bytes + 1u) {
            if (!png_unfilter(line[0], line + 1, y ? line - bytes : nullptr, bytes, pixel_bytes)) {
                return failed(Dsv41ImageError::corrupt, "a PNG scanline's filter");
            }
            uint8_t *to = rgb + (size_t(pass.y0 + y * pass.dy) * png.width + pass.x0) * 3u;
            for (uint32_t x = 0; x < w; ++x) {
                if (!png_pixel(png, line + 1, x, to + size_t(x) * pass.dx * 3u)) {
                    return failed(Dsv41ImageError::corrupt, "a PNG's palette index past its palette");
                }
            }
        }
    }
    return {Dsv41ImageError::none, "", png.width, png.height, rgb};
}

// --- JPEG, in libjpeg's arithmetic.

constexpr uint8_t jpeg_natural[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                                      12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                      35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                      58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

struct JpegCode {
    static constexpr uint32_t fast_bits = 9;
    uint8_t values[256];
    uint16_t fast[1u << fast_bits]; // (value << 4 | length), 0 for a longer code.
    int32_t least[17], most[18], first[17];
    bool defined = false;
};

// A code from a DHT segment's 16 counts and its values.
bool jpeg_code(JpegCode &code, const uint8_t *counts, const uint8_t *values, uint32_t total) {
    std::fill(std::begin(code.fast), std::end(code.fast), uint16_t(0));
    std::copy_n(values, total, code.values);
    int32_t next = 0, index = 0;
    for (uint32_t len = 1; len <= 16u; ++len) {
        code.first[len] = index;
        code.least[len] = next;
        if (next + counts[len - 1u] > 1 << len) {
            return false;
        }
        for (uint32_t i = 0; i < counts[len - 1u]; ++i, ++next, ++index) {
            for (uint32_t fill = 0; len <= JpegCode::fast_bits && fill < 1u << (JpegCode::fast_bits - len); ++fill) {
                code.fast[(uint32_t(next) << (JpegCode::fast_bits - len)) + fill] = uint16_t(values[index] << 4 | len);
            }
        }
        code.most[len] = counts[len - 1u] ? next - 1 : -1;
        next <<= 1;
    }
    code.most[17] = INT32_MAX;
    code.defined = true;
    return true;
}

// A scan's bits, most significant first: a stuffed zero behind 0xFF is dropped, and a marker ends the bits (zeros
// are read behind it, as libjpeg reads them).
struct JpegBits {
    const uint8_t *at, *end;
    uint32_t buffer = 0;
    int32_t count = 0;
    bool marker = false, past = false;

    void fill() {
        for (; count <= 24; count += 8) {
            const bool data = !marker && at < end && !(at[0] == 0xFF && (at + 1 == end || at[1] != 0u));
            marker = marker || (at < end && !data);
            past = past || (!marker && at >= end);
            const uint32_t byte = data ? *at : 0u;
            at += !data ? 0 : byte == 0xFF ? 2 : 1;
            buffer |= byte << (24 - count);
        }
    }
    int32_t take(int32_t bits) {
        fill();
        const uint32_t value = buffer >> (32 - bits);
        buffer <<= bits;
        count -= bits;
        return int32_t(value);
    }
    // A Huffman value, or -1.
    int32_t value(const JpegCode &code) {
        fill();
        const uint16_t fast = code.fast[buffer >> (32u - JpegCode::fast_bits)];
        if (fast) {
            buffer <<= fast & 15u;
            count -= fast & 15;
            return fast >> 4;
        }
        int32_t len = JpegCode::fast_bits + 1;
        while (len <= 16 && int32_t(buffer >> (32 - len)) > code.most[len]) {
            ++len;
        }
        if (len > 16) {
            return -1;
        }
        const int32_t bits = take(len);
        return code.values[code.first[len] + bits - code.least[len]];
    }
    // `bits` bits as a signed value of that size (the standard's EXTEND).
    int32_t extended(int32_t bits) {
        if (bits == 0) {
            return 0;
        }
        const int32_t v = take(bits);
        return v < 1 << (bits - 1) ? v - (1 << bits) + 1 : v;
    }
};

struct JpegComponent {
    uint32_t id = 0, h = 0, v = 0, table = 0;
    // Its blocks, whole MCUs' (a scan of it alone takes blocks_w by blocks_h of them); its samples, 8 a block.
    uint32_t mcu_w = 0, mcu_h = 0, blocks_w = 0, blocks_h = 0, width = 0, height = 0;
    int16_t *blocks = nullptr;
    uint8_t *samples = nullptr;
    int32_t predicted = 0;
    const JpegCode *dc = nullptr, *ac = nullptr;
};

struct Jpeg {
    uint32_t width = 0, height = 0, components = 0, h_max = 1, v_max = 1, mcus_w = 0, mcus_h = 0;
    bool progressive = false, jfif = false, adobe = false;
    uint32_t adobe_transform = 0, restart = 0;
    JpegComponent component[3];
    uint16_t quant[4][64] = {};
    JpegCode dc[4], ac[4];
};

// A scan: its components, its band of coefficients and its bit positions.
struct JpegScan {
    uint32_t count = 0;
    JpegComponent *component[3] = {};
    int32_t first = 0, last = 0, high = 0, low = 0, run = 0;
};

// A block's coefficients of a scan, each kind in libjpeg's order of reads; false at bits that are no code.
bool jpeg_block_sequential(JpegBits &bits, JpegScan &, JpegComponent &c, int16_t *block) {
    const int32_t size = bits.value(*c.dc);
    if (size < 0 || size > 15) {
        return false;
    }
    c.predicted += bits.extended(size);
    block[0] = int16_t(c.predicted);
    for (int32_t k = 1; k < 64;) {
        const int32_t symbol = bits.value(*c.ac), run = symbol >> 4, bits_of = symbol & 15;
        if (symbol < 0) {
            return false;
        }
        if (bits_of == 0 && run != 15) {
            return true;
        }
        k += run;
        if (bits_of == 0) {
            ++k;
            continue;
        }
        if (k > 63) {
            return false;
        }
        block[jpeg_natural[k++]] = int16_t(bits.extended(bits_of));
    }
    return true;
}

bool jpeg_block_dc_first(JpegBits &bits, JpegScan &scan, JpegComponent &c, int16_t *block) {
    const int32_t size = bits.value(*c.dc);
    if (size < 0 || size > 15) {
        return false;
    }
    c.predicted += bits.extended(size);
    block[0] = int16_t(c.predicted * (1 << scan.low));
    return true;
}

bool jpeg_block_dc_refine(JpegBits &bits, JpegScan &scan, JpegComponent &, int16_t *block) {
    block[0] = int16_t(block[0] | bits.take(1) << scan.low);
    return true;
}

bool jpeg_block_ac_first(JpegBits &bits, JpegScan &scan, JpegComponent &c, int16_t *block) {
    if (scan.run > 0) {
        --scan.run;
        return true;
    }
    for (int32_t k = scan.first; k <= scan.last; ++k) {
        const int32_t symbol = bits.value(*c.ac), run = symbol >> 4, bits_of = symbol & 15;
        if (symbol < 0) {
            return false;
        }
        if (bits_of == 0 && run != 15) {
            scan.run = (1 << run) + (run ? bits.take(run) : 0) - 1;
            return true;
        }
        k += run;
        if (bits_of == 0) {
            continue;
        }
        if (k > scan.last) {
            return false;
        }
        block[jpeg_natural[k]] = int16_t(bits.extended(bits_of) * (1 << scan.low));
    }
    return true;
}

// A correction bit of a coefficient already not zero.
void jpeg_refine(JpegBits &bits, int16_t &coefficient, int32_t bit) {
    if (bits.take(1) && (coefficient & bit) == 0) {
        coefficient = int16_t(coefficient + (coefficient >= 0 ? bit : -bit));
    }
}

bool jpeg_block_ac_refine(JpegBits &bits, JpegScan &scan, JpegComponent &c, int16_t *block) {
    const int32_t bit = 1 << scan.low;
    int32_t k = scan.first;
    for (; scan.run == 0 && k <= scan.last; ++k) {
        const int32_t symbol = bits.value(*c.ac);
        int32_t run = symbol >> 4, value = 0;
        if (symbol < 0) {
            return false;
        }
        if ((symbol & 15) != 0) {
            value = bits.take(1) ? bit : -bit;
        } else if (run != 15) {
            scan.run = (1 << run) + (run ? bits.take(run) : 0);
            break;
        }
        for (; k <= scan.last; ++k) {
            int16_t &coefficient = block[jpeg_natural[k]];
            if (coefficient != 0) {
                jpeg_refine(bits, coefficient, bit);
                continue;
            }
            if (--run < 0) {
                break;
            }
        }
        if (value != 0 && k <= scan.last) {
            block[jpeg_natural[k]] = int16_t(value);
        }
    }
    if (scan.run == 0) {
        return true;
    }
    for (; k <= scan.last; ++k) {
        int16_t &coefficient = block[jpeg_natural[k]];
        if (coefficient != 0) {
            jpeg_refine(bits, coefficient, bit);
        }
    }
    --scan.run;
    return true;
}

using JpegBlock = bool (*)(JpegBits &, JpegScan &, JpegComponent &, int16_t *);

JpegBlock jpeg_block_kind(const Jpeg &jpeg, const JpegScan &scan) {
    if (!jpeg.progressive) {
        return jpeg_block_sequential;
    }
    if (scan.first == 0) {
        return scan.high == 0 ? jpeg_block_dc_first : jpeg_block_dc_refine;
    }
    return scan.high == 0 ? jpeg_block_ac_first : jpeg_block_ac_refine;
}

// MCU `mcu` of a scan: a block of its one component in raster order, or each component's h by v blocks.
bool jpeg_mcu(const Jpeg &jpeg, JpegBits &bits, JpegScan &scan, JpegBlock decode, uint32_t mcu) {
    if (scan.count == 1u) {
        JpegComponent &c = *scan.component[0];
        const uint32_t x = mcu % c.blocks_w, y = mcu / c.blocks_w;
        return decode(bits, scan, c, c.blocks + (size_t(y) * c.mcu_w + x) * 64u);
    }
    const uint32_t mx = mcu % jpeg.mcus_w, my = mcu / jpeg.mcus_w;
    for (uint32_t i = 0; i < scan.count; ++i) {
        JpegComponent &c = *scan.component[i];
        for (uint32_t b = 0; b < c.h * c.v; ++b) {
            const size_t at = size_t(my * c.v + b / c.h) * c.mcu_w + mx * c.h + b % c.h;
            if (!decode(bits, scan, c, c.blocks + at * 64u)) {
                return false;
            }
        }
    }
    return true;
}

// A scan's entropy-coded data from `data`; where it ends, or null.
const uint8_t *jpeg_scan(const Jpeg &jpeg, JpegScan &scan, const uint8_t *data, const uint8_t *end) {
    JpegBits bits{data, end};
    const JpegBlock decode = jpeg_block_kind(jpeg, scan);
    const uint32_t mcus =
        scan.count == 1u ? scan.component[0]->blocks_w * scan.component[0]->blocks_h : jpeg.mcus_w * jpeg.mcus_h;
    for (uint32_t mcu = 0; mcu < mcus; ++mcu) {
        if (jpeg.restart && mcu && mcu % jpeg.restart == 0u) {
            bits.fill();
            if (!bits.marker || bits.end - bits.at < 2 || (bits.at[1] & 0xF8u) != 0xD0u) {
                return nullptr;
            }
            bits = JpegBits{bits.at + 2, end};
            scan.run = 0;
            for (uint32_t i = 0; i < scan.count; ++i) {
                scan.component[i]->predicted = 0;
            }
        }
        if (!jpeg_mcu(jpeg, bits, scan, decode, mcu) || bits.past) {
            return nullptr;
        }
    }
    // The bits left in the buffer are the scan's padding; the data behind them runs to the next marker.
    const uint8_t *at = bits.at;
    while (at < end && !(at[0] == 0xFF && at + 1 < end && at[1] != 0u && (at[1] & 0xF8u) != 0xD0u)) {
        ++at;
    }
    return at;
}

// libjpeg's sample range limit behind an IDCT: 128 more, held to 0 to 255, of the low 10 bits.
uint8_t jpeg_limit(int32_t v) {
    const int32_t x = v & 1023;
    return uint8_t(x < 128 ? x + 128 : x < 512 ? 255 : x < 896 ? 0 : x - 896);
}

// The eight values of libjpeg's slow integer IDCT in one dimension (jidctint.c): the even and the odd part, their
// sums and differences left for the caller's shift.
struct JpegIdct {
    int64_t even[4], odd[4];
};
// 64 bits wide, as libjpeg's on this machine: a file's coefficients may be anything.
JpegIdct jpeg_idct_1d(const int64_t in[8]) {
    constexpr int64_t f0298 = 2446, f0390 = 3196, f0541 = 4433, f0765 = 6270, f0899 = 7373, f1175 = 9633;
    constexpr int64_t f1501 = 12299, f1847 = 15137, f1961 = 16069, f2053 = 16819, f2562 = 20995, f3072 = 25172;
    const int64_t z1 = (in[2] + in[6]) * f0541;
    const int64_t t2 = z1 - in[6] * f1847, t3 = z1 + in[2] * f0765;
    const int64_t t0 = (in[0] + in[4]) * 8192, t1 = (in[0] - in[4]) * 8192;
    const int64_t y1 = in[7] + in[1], y2 = in[5] + in[3], y5 = (in[7] + in[3] + in[5] + in[1]) * f1175;
    const int64_t y3 = (in[7] + in[3]) * -f1961 + y5, y4 = (in[5] + in[1]) * -f0390 + y5;
    const int64_t o0 = in[7] * f0298 + y1 * -f0899 + y3, o1 = in[5] * f2053 + y2 * -f2562 + y4;
    const int64_t o2 = in[3] * f3072 + y2 * -f2562 + y3, o3 = in[1] * f1501 + y1 * -f0899 + y4;
    return {{t0 + t3, t1 + t2, t1 - t2, t0 - t3}, {o3, o2, o1, o0}};
}

// A block's samples from its coefficients and its quantization table, at `out` with rows `stride` apart.
void jpeg_idct(const int16_t *block, const uint16_t *quant, uint8_t *out, size_t stride) {
    int64_t work[64];
    for (uint32_t x = 0; x < 8u; ++x) {
        int64_t in[8];
        for (uint32_t y = 0; y < 8u; ++y) {
            in[y] = int64_t(block[y * 8u + x]) * quant[y * 8u + x];
        }
        const JpegIdct v = jpeg_idct_1d(in);
        for (uint32_t i = 0; i < 4u; ++i) {
            work[i * 8u + x] = (v.even[i] + v.odd[i] + 1024) >> 11;
            work[(7u - i) * 8u + x] = (v.even[i] - v.odd[i] + 1024) >> 11;
        }
    }
    for (uint32_t y = 0; y < 8u; ++y) {
        const JpegIdct v = jpeg_idct_1d(work + y * 8u);
        for (uint32_t i = 0; i < 4u; ++i) {
            out[y * stride + i] = jpeg_limit(int32_t((v.even[i] + v.odd[i] + 131072) >> 18 & 1023));
            out[y * stride + 7u - i] = jpeg_limit(int32_t((v.even[i] - v.odd[i] + 131072) >> 18 & 1023));
        }
    }
}

// A chroma row at the image's width from the component's row `y`'s and, where rows are halved, its nearer
// neighbour's (libjpeg's fancy upsampling, jdsample.c): three quarters of the nearer sample and a quarter of the
// further, each way that is halved; a halved component of 2 samples or fewer across is repeated both ways.
void jpeg_chroma_row(const JpegComponent &c, uint32_t h_ratio, uint32_t v_ratio, uint32_t y, uint8_t *out) {
    const uint32_t row = y / v_ratio, below = std::min(row + 1u, c.height - 1u), above = row ? row - 1u : 0u;
    const bool lower = y % v_ratio != 0u, fancy = h_ratio == 2u && c.width > 2u, tall = fancy && v_ratio == 2u;
    const uint8_t *near = c.samples + size_t(row) * c.mcu_w * 8u;
    const uint8_t *far = c.samples + size_t(lower ? below : above) * c.mcu_w * 8u;
    if (!fancy) {
        for (uint32_t x = 0; x < c.width * h_ratio; ++x) {
            out[x] = near[x / h_ratio];
        }
        return;
    }
    // A column's sum of sixteenths: without a vertical neighbour 4 times its sample, and the biases 4 times the
    // one-way filter's 1 and 2, so one form serves both.
    const auto column = [&](uint32_t x) { return tall ? near[x] * 3 + far[x] : near[x] * 4; };
    const int32_t left_bias = tall ? 8 : 4, right_bias = tall ? 7 : 8, edge_left = tall ? 8 : 0,
                  edge_right = tall ? 7 : 0;
    for (uint32_t x = 0; x < c.width; ++x) {
        const int32_t here = column(x), left = column(x ? x - 1u : 0u), right = column(std::min(x + 1u, c.width - 1u));
        out[2u * x] = uint8_t((x == 0u ? here * 4 + edge_left : here * 3 + left + left_bias) >> 4);
        out[2u * x + 1u] = uint8_t((x + 1u == c.width ? here * 4 + edge_right : here * 3 + right + right_bias) >> 4);
    }
}

uint8_t jpeg_clamp(int32_t v) {
    return uint8_t(std::clamp(v, 0, 255));
}

// libjpeg's YCbCr to RGB (jdcolor.c): 16 bits of fraction, the red and blue terms rounded by themselves.
void jpeg_rgb(int32_t y, int32_t cb, int32_t cr, uint8_t *rgb) {
    cb -= 128;
    cr -= 128;
    rgb[0] = jpeg_clamp(y + ((91881 * cr + 32768) >> 16));
    rgb[1] = jpeg_clamp(y + ((-22554 * cb + 32768 - 46802 * cr) >> 16));
    rgb[2] = jpeg_clamp(y + ((116130 * cb + 32768) >> 16));
}

bool jpeg_frame(Work &work, Jpeg &jpeg, const uint8_t *body, uint32_t length) {
    if (length < 6u || body[0] != 8u) {
        return work.fail(Dsv41ImageError::unsupported, "a JPEG that is not of 8-bit samples");
    }
    jpeg.height = be16(body + 1);
    jpeg.width = be16(body + 3);
    jpeg.components = body[5];
    if (jpeg.components != 1u && jpeg.components != 3u) {
        return work.fail(Dsv41ImageError::unsupported, "a JPEG that is not of one or three components");
    }
    if (length != 6u + jpeg.components * 3u || !work.sized(jpeg.width, jpeg.height)) {
        return work.fail(Dsv41ImageError::corrupt, "a JPEG's frame header");
    }
    for (uint32_t i = 0; i < jpeg.components; ++i) {
        JpegComponent &c = jpeg.component[i];
        const uint8_t *at = body + 6u + i * 3u;
        c = {at[0], uint32_t(at[1] >> 4), uint32_t(at[1] & 15u), at[2]};
        // A frame of one component is of whole samples whatever its factors say.
        c.h = jpeg.components == 1u ? 1u : c.h;
        c.v = jpeg.components == 1u ? 1u : c.v;
        const bool luma = i == 0u && (c.h == 1u || c.h == 2u) && (c.v == 1u || (c.v == 2u && c.h == 2u));
        if (c.table > 3u || !(luma || (i && c.h == 1u && c.v == 1u))) {
            return work.fail(Dsv41ImageError::unsupported, "a JPEG whose chroma is not 4:4:4, 4:2:2 or 4:2:0");
        }
    }
    jpeg.h_max = jpeg.component[0].h;
    jpeg.v_max = jpeg.component[0].v;
    jpeg.mcus_w = (jpeg.width + 8u * jpeg.h_max - 1u) / (8u * jpeg.h_max);
    jpeg.mcus_h = (jpeg.height + 8u * jpeg.v_max - 1u) / (8u * jpeg.v_max);
    for (uint32_t i = 0; i < jpeg.components; ++i) {
        JpegComponent &c = jpeg.component[i];
        c.mcu_w = jpeg.mcus_w * c.h;
        c.mcu_h = jpeg.mcus_h * c.v;
        c.width = (jpeg.width * c.h + jpeg.h_max - 1u) / jpeg.h_max;
        c.height = (jpeg.height * c.v + jpeg.v_max - 1u) / jpeg.v_max;
        c.blocks_w = (c.width + 7u) / 8u;
        c.blocks_h = (c.height + 7u) / 8u;
        c.blocks = work.take<int16_t>(size_t(c.mcu_w) * c.mcu_h * 64u);
        c.samples = work.take<uint8_t>(size_t(c.mcu_w) * c.mcu_h * 64u);
        if (!c.blocks || !c.samples) {
            return false;
        }
        std::fill_n(c.blocks, size_t(c.mcu_w) * c.mcu_h * 64u, int16_t(0));
    }
    return true;
}

bool jpeg_tables(Work &work, Jpeg &jpeg, uint32_t marker, const uint8_t *body, uint32_t length) {
    for (uint32_t at = 0; marker == 0xDBu && at < length;) {
        const uint32_t wide = body[at] >> 4, table = body[at] & 15u, bytes = 64u * (wide + 1u);
        if (wide > 1u || table > 3u || length - at - 1u < bytes) {
            return work.fail(Dsv41ImageError::corrupt, "a JPEG's quantization table");
        }
        for (uint32_t k = 0; k < 64u; ++k) {
            const uint8_t *v = body + at + 1u + k * (wide + 1u);
            jpeg.quant[table][jpeg_natural[k]] = uint16_t(wide ? be16(v) : v[0]);
        }
        at += 1u + bytes;
    }
    for (uint32_t at = 0; marker == 0xC4u && at < length;) {
        uint32_t total = 0;
        for (uint32_t i = 0; length - at >= 17u && i < 16u; ++i) {
            total += body[at + 1u + i];
        }
        const uint32_t kind = body[at] >> 4, table = body[at] & 15u;
        JpegCode &code = kind ? jpeg.ac[table & 3u] : jpeg.dc[table & 3u];
        if (length - at < 17u + total || kind > 1u || table > 3u || total > 256u ||
            !jpeg_code(code, body + at + 1u, body + at + 17u, total)) {
            return work.fail(Dsv41ImageError::corrupt, "a JPEG's Huffman table");
        }
        at += 17u + total;
    }
    if (marker == 0xDDu) {
        jpeg.restart = length >= 2u ? be16(body) : 0u;
    }
    jpeg.jfif = jpeg.jfif || (marker == 0xE0u && length >= 5u && std::memcmp(body, "JFIF", 5u) == 0);
    if (marker == 0xEEu && length >= 12u && std::memcmp(body, "Adobe", 5u) == 0) {
        jpeg.adobe = true;
        jpeg.adobe_transform = body[11];
    }
    return true;
}

bool jpeg_scan_header(Work &work, Jpeg &jpeg, JpegScan &scan, const uint8_t *body, uint32_t length) {
    scan.count = length ? body[0] : 0u;
    if (scan.count == 0u || scan.count > jpeg.components || length != 4u + 2u * scan.count) {
        return work.fail(Dsv41ImageError::corrupt, "a JPEG's scan header");
    }
    for (uint32_t i = 0; i < scan.count; ++i) {
        const uint8_t *at = body + 1u + i * 2u;
        JpegComponent *found = std::find_if(jpeg.component, jpeg.component + jpeg.components,
                                            [&](const JpegComponent &c) { return c.id == at[0]; });
        if (found == jpeg.component + jpeg.components || (at[1] >> 4) > 3u || (at[1] & 15u) > 3u) {
            return work.fail(Dsv41ImageError::corrupt, "a JPEG scan's component");
        }
        found->dc = &jpeg.dc[at[1] >> 4];
        found->ac = &jpeg.ac[at[1] & 15u];
        found->predicted = 0;
        scan.component[i] = found;
    }
    const uint8_t *band = body + 1u + scan.count * 2u;
    scan.first = band[0];
    scan.last = band[1];
    scan.high = band[2] >> 4;
    scan.low = band[2] & 15;
    const bool band_held = jpeg.progressive ? scan.first <= scan.last && scan.last <= 63 && scan.low <= 13 &&
                                                  (scan.first == 0 ? scan.last == 0 : scan.count == 1u)
                                            : scan.first == 0 && scan.last == 63;
    if (!band_held) {
        return work.fail(Dsv41ImageError::corrupt, "a JPEG scan's band");
    }
    for (uint32_t i = 0; i < scan.count; ++i) {
        const bool dc_needed = scan.first == 0 && scan.high == 0, ac_needed = scan.last > 0;
        if ((dc_needed && !scan.component[i]->dc->defined) || (ac_needed && !scan.component[i]->ac->defined)) {
            return work.fail(Dsv41ImageError::corrupt, "a JPEG scan with no Huffman table");
        }
    }
    return true;
}

// The decoded components as RGB: grey repeated, YCbCr by libjpeg's conversion, RGB (an Adobe marker's transform 0,
// or components named R, G and B) as it is.
uint8_t *jpeg_pixels(Work &work, const Jpeg &jpeg) {
    for (uint32_t i = 0; i < jpeg.components; ++i) {
        const JpegComponent &c = jpeg.component[i];
        for (size_t b = 0; b < size_t(c.mcu_w) * c.mcu_h; ++b) {
            jpeg_idct(c.blocks + b * 64u, jpeg.quant[c.table],
                      c.samples + (b / c.mcu_w * 8u * c.mcu_w + b % c.mcu_w) * 8u, size_t(c.mcu_w) * 8u);
        }
    }
    const size_t row_bytes = size_t(jpeg.mcus_w) * jpeg.h_max * 8u;
    uint8_t *rgb = work.take<uint8_t>(size_t(jpeg.width) * jpeg.height * 3u),
            *rows = work.take<uint8_t>(2u * row_bytes);
    if (!rgb || !rows) {
        return nullptr;
    }
    const JpegComponent *c = jpeg.component;
    const bool named_rgb = c[0].id == 'R' && c[1].id == 'G' && c[2].id == 'B';
    const bool ycc = jpeg.jfif || (jpeg.adobe ? jpeg.adobe_transform != 0u : !named_rgb);
    for (uint32_t y = 0; y < jpeg.height; ++y) {
        const uint8_t *luma = c[0].samples + size_t(y) * c[0].mcu_w * 8u;
        uint8_t *to = rgb + size_t(y) * jpeg.width * 3u;
        if (jpeg.components == 1u) {
            for (uint32_t x = 0; x < jpeg.width * 3u; ++x) {
                to[x] = luma[x / 3u];
            }
            continue;
        }
        jpeg_chroma_row(c[1], jpeg.h_max, jpeg.v_max, y, rows);
        jpeg_chroma_row(c[2], jpeg.h_max, jpeg.v_max, y, rows + row_bytes);
        for (uint32_t x = 0; x < jpeg.width; ++x) {
            const uint8_t as_is[3] = {luma[x], rows[x], rows[row_bytes + x]};
            if (ycc) {
                jpeg_rgb(luma[x], rows[x], rows[row_bytes + x], to + x * 3u);
            } else {
                std::copy_n(as_is, 3u, to + x * 3u);
            }
        }
    }
    return rgb;
}

Dsv41ImagePixels jpeg_decode(Work &work, std::span<const uint8_t> file) {
    const auto failed = [&](Dsv41ImageError e, const char *what) {
        work.fail(e, what);
        return Dsv41ImagePixels{work.error, work.what, 0, 0, nullptr};
    };
    // The codes are 5 KB each: the frame's state lies in the image's memory, not on a request thread's stack.
    Jpeg *taken = work.take<Jpeg>(1u);
    if (!taken) {
        return failed(work.error, work.what);
    }
    Jpeg &jpeg = *new (taken) Jpeg();
    const uint8_t *at = file.data() + 2, *end = file.data() + file.size();
    bool framed = false, scanned = false;
    for (bool ended = false; !ended;) {
        while (at < end && *at != 0xFF) {
            ++at;
        }
        while (at < end && *at == 0xFF) {
            ++at;
        }
        if (at >= end) {
            break;
        }
        const uint32_t marker = *at++;
        if (marker == 0xD9u) {
            break;
        }
        if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD8u)) {
            continue;
        }
        if (end - at < 2 || be16(at) < 2u || be16(at) > size_t(end - at)) {
            return failed(Dsv41ImageError::corrupt, "a JPEG segment past the file's end");
        }
        const uint32_t length = be16(at) - 2u;
        const uint8_t *body = at + 2;
        at = body + length;
        const bool frame = marker == 0xC0u || marker == 0xC1u || marker == 0xC2u;
        if (marker >= 0xC0u && marker <= 0xCFu && !frame && marker != 0xC4u && marker != 0xC8u) {
            return failed(Dsv41ImageError::unsupported, "a JPEG that is lossless, hierarchical or arithmetic coded");
        }
        if (frame && framed) {
            return failed(Dsv41ImageError::corrupt, "a JPEG of two frames");
        }
        if (frame) {
            jpeg.progressive = marker == 0xC2u;
            if (!jpeg_frame(work, jpeg, body, length)) {
                return failed(work.error, work.what);
            }
            framed = true;
            continue;
        }
        if (marker != 0xDAu) {
            if (!jpeg_tables(work, jpeg, marker, body, length)) {
                return failed(work.error, work.what);
            }
            continue;
        }
        JpegScan scan;
        if (!framed || !jpeg_scan_header(work, jpeg, scan, body, length)) {
            return failed(Dsv41ImageError::corrupt, "a JPEG scan before its frame");
        }
        at = jpeg_scan(jpeg, scan, at, end);
        if (!at) {
            return failed(Dsv41ImageError::corrupt, "a JPEG scan's data");
        }
        scanned = true;
    }
    if (!scanned) {
        return failed(Dsv41ImageError::corrupt, "a JPEG of no scan");
    }
    for (uint32_t i = 0; i < jpeg.components; ++i) {
        if (std::all_of(jpeg.quant[jpeg.component[i].table], jpeg.quant[jpeg.component[i].table] + 64,
                        [](uint16_t q) { return q == 0u; })) {
            return failed(Dsv41ImageError::corrupt, "a JPEG component with no quantization table");
        }
    }
    const uint8_t *rgb = jpeg_pixels(work, jpeg);
    if (!rgb) {
        return failed(work.error, work.what);
    }
    return {Dsv41ImageError::none, "", jpeg.width, jpeg.height, rgb};
}

// --- Pillow's resize (Resample.c, the bicubic filter on 8-bit channels) and ImageOps.pad.

constexpr int32_t resample_bits = 32 - 8 - 2;

double bicubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    }
    if (x < 2.0) {
        return (((x - 5) * x + 8) * x - 4) * a;
    }
    return 0.0;
}

// An axis's weights: output i is the sum of count[i] inputs from first[i], weights[i * taps] on, in 22 bits of
// fraction.
struct Resample {
    int32_t taps = 0;
    int32_t *first = nullptr, *count = nullptr, *weights = nullptr;
};

bool resample(Work &work, Resample &r, int32_t in_size, int32_t out_size) {
    const double scale = double(in_size) / out_size, filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    r.taps = int32_t(std::ceil(support)) * 2 + 1;
    r.first = work.take<int32_t>(size_t(out_size));
    r.count = work.take<int32_t>(size_t(out_size));
    r.weights = work.take<int32_t>(size_t(out_size) * size_t(r.taps));
    double *k = work.take<double>(size_t(r.taps));
    if (!r.first || !r.count || !r.weights || !k) {
        return false;
    }
    for (int32_t i = 0; i < out_size; ++i) {
        const double center = (i + 0.5) * scale, ss = 1.0 / filter_scale;
        const int32_t first = std::max(int32_t(center - support + 0.5), 0);
        const int32_t count = std::min(int32_t(center + support + 0.5), in_size) - first;
        double sum = 0.0;
        for (int32_t x = 0; x < count; ++x) {
            k[x] = bicubic((x + first - center + 0.5) * ss);
            sum += k[x];
        }
        for (int32_t x = 0; x < r.taps; ++x) {
            const double w = x < count ? (sum != 0.0 ? k[x] / sum : k[x]) : 0.0;
            r.weights[size_t(i) * size_t(r.taps) + size_t(x)] =
                w < 0 ? int32_t(-0.5 + w * (1 << resample_bits)) : int32_t(0.5 + w * (1 << resample_bits));
        }
        r.first[i] = first;
        r.count[i] = count;
    }
    return true;
}

// Output i of an axis from the samples `stride` apart behind `in`'s first.
uint8_t resampled(const Resample &r, int32_t i, const uint8_t *in, size_t stride) {
    int32_t sum = 1 << (resample_bits - 1);
    for (int32_t x = 0; x < r.count[i]; ++x) {
        sum += in[size_t(r.first[i] + x) * stride] * r.weights[size_t(i) * size_t(r.taps) + size_t(x)];
    }
    return uint8_t(std::clamp(sum >> resample_bits, 0, 255));
}

// The image resized to `width` by `height`: across, over the rows the second pass reads, then down.
const uint8_t *resized(Work &work, const uint8_t *rgb, uint32_t in_w, uint32_t in_h, uint32_t width, uint32_t height) {
    if (in_w == width && in_h == height) {
        return rgb;
    }
    Resample across, down;
    if (!resample(work, across, int32_t(in_w), int32_t(width)) ||
        !resample(work, down, int32_t(in_h), int32_t(height))) {
        return nullptr;
    }
    const int32_t top = down.first[0], bottom = down.first[height - 1u] + down.count[height - 1u];
    const uint8_t *from = rgb;
    if (in_w != width) {
        uint8_t *wide = work.take<uint8_t>(size_t(bottom - top) * width * 3u);
        if (!wide) {
            return nullptr;
        }
        for (size_t i = 0; i < size_t(bottom - top) * width * 3u; ++i) {
            const size_t y = i / (size_t(width) * 3u), x = i / 3u % width, c = i % 3u;
            wide[i] = resampled(across, int32_t(x), rgb + (y + size_t(top)) * in_w * 3u + c, 3u);
        }
        from = wide;
    }
    if (in_h == height) {
        return from;
    }
    // Behind a first pass the rows read are counted from its first.
    for (uint32_t y = 0; in_w != width && y < height; ++y) {
        down.first[y] -= top;
    }
    uint8_t *out = work.take<uint8_t>(size_t(width) * height * 3u);
    if (!out) {
        return nullptr;
    }
    for (size_t i = 0; i < size_t(width) * height * 3u; ++i) {
        const size_t y = i / (size_t(width) * 3u), at = i % (size_t(width) * 3u);
        out[i] = resampled(down, int32_t(y), from + at, size_t(width) * 3u);
    }
    return out;
}

// ImageOps.pad to the plan's size: the image resized to fit it with its aspect kept (ImageOps.contain), centred on
// grey 127. Null with an error; an image so thin that its fitted size has no pixel is refused, as Pillow raises.
const uint8_t *padded(Work &work, const Dsv41ImagePixels &image, const Dsv41ImagePlan &plan) {
    uint32_t width = plan.width, height = plan.height;
    const double ratio = double(image.width) / image.height, wanted = double(width) / height;
    if (ratio > wanted) {
        height = uint32_t(std::nearbyint(double(image.height) / image.width * width));
    }
    if (ratio < wanted) {
        width = uint32_t(std::nearbyint(double(image.width) / image.height * height));
    }
    if (width == 0u || height == 0u) {
        work.fail(Dsv41ImageError::unsupported, "an image too thin to resize");
        return nullptr;
    }
    const uint8_t *fitted = resized(work, image.rgb, image.width, image.height, width, height);
    if (!fitted || (width == plan.width && height == plan.height)) {
        return fitted;
    }
    uint8_t *out = work.take<uint8_t>(size_t(plan.width) * plan.height * 3u);
    if (!out) {
        return nullptr;
    }
    std::fill_n(out, size_t(plan.width) * plan.height * 3u, uint8_t(127));
    const bool across = width != plan.width;
    const uint32_t x0 = across ? uint32_t(std::nearbyint((plan.width - width) * 0.5)) : 0u;
    const uint32_t y0 = across ? 0u : uint32_t(std::nearbyint((plan.height - height) * 0.5));
    for (uint32_t y = 0; y < std::min(height, plan.height - y0); ++y) {
        std::copy_n(fitted + size_t(y) * width * 3u, size_t(std::min(width, plan.width - x0)) * 3u,
                    out + (size_t(y0 + y) * plan.width + x0) * 3u);
    }
    return out;
}

// The release's token grid of a padded size (llm_grid) and its span's tokens.
struct Grid {
    uint32_t t_h, t_w;
    uint32_t tokens() const {
        return t_h * (t_w + 1u) + 2u;
    }
};
Grid token_grid(uint32_t height, uint32_t width) {
    return {(height / patch + token_patches - 1u) / token_patches,
            (width / patch + token_patches - 1u) / token_patches};
}

uint16_t bf16_nearest(float v) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return uint16_t((bits + 0x7FFFu + (bits >> 16 & 1u)) >> 16);
}

bool png_file(std::span<const uint8_t> bytes) {
    return bytes.size() >= 8u && std::memcmp(bytes.data(), png_signature, 8u) == 0;
}
bool jpeg_file(std::span<const uint8_t> bytes) {
    return bytes.size() >= 4u && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF;
}

} // namespace

const char *dsv41_image_error_name(Dsv41ImageError error) {
    constexpr const char *names[] = {"none",           "image_url",    "image_base64",      "image_webp",
                                     "image_gif",      "image_format", "image_unsupported", "image_corrupt",
                                     "image_too_large"};
    static_assert(std::size(names) == size_t(Dsv41ImageError::count));
    return names[size_t(error)];
}

namespace {

constexpr uint8_t no_base64 = 64;
constexpr auto base64_values = [] {
    std::array<uint8_t, 256> values;
    values.fill(no_base64);
    const std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < alphabet.size(); ++i) {
        values[uint8_t(alphabet[i])] = uint8_t(i);
    }
    return values;
}();

// binascii.a2b_base64 as b64decode calls it (not strict): a byte is written as its bits are whole.
Dsv41ImageBytes base64_bytes(std::string_view text, std::span<uint8_t> out) {
    if (out.size() < dsv41_image_bytes_room(text.size())) {
        return {Dsv41ImageError::too_large, "the image's bytes", 0};
    }
    uint32_t open = 0, left = 0, pads = 0;
    size_t count = 0;
    for (const char c : text) {
        // The padding that completes a group of 2 or 3 characters ends the data; any other is skipped.
        if (c == '=' && open >= 2u && open + ++pads >= 4u) {
            return {Dsv41ImageError::none, "", count};
        }
        const uint32_t value = base64_values[uint8_t(c)];
        if (value == no_base64) {
            continue;
        }
        pads = 0;
        if (open != 0u) {
            out[count++] = uint8_t(left << (2u * open) | value >> (6u - 2u * open));
        }
        left = value;
        open = (open + 1u) % 4u;
    }
    if (open != 0u) {
        return {Dsv41ImageError::base64, "base64 that ends inside a group", 0};
    }
    return {Dsv41ImageError::none, "", count};
}

} // namespace

Dsv41ImageBytes dsv41_image_bytes(std::string_view data, std::string_view url, std::span<uint8_t> out) {
    if (!data.empty()) {
        return base64_bytes(data, out);
    }
    if (!url.starts_with("data:")) {
        return {Dsv41ImageError::source, "an image URL that is no data URL", 0};
    }
    const size_t comma = std::min(url.find(','), url.size());
    if (url.substr(0, comma).find(";base64") == std::string_view::npos) {
        return {Dsv41ImageError::source, "a data URL that is not of base64", 0};
    }
    return base64_bytes(url.substr(std::min(comma + 1u, url.size())), out);
}

Dsv41ImagePlan dsv41_image_plan(uint32_t image_width, uint32_t image_height) {
    double width = image_width, height = image_height;
    if (width * height > 0 && width * height < min_pixels) {
        const double ratio = std::pow(min_pixels / (width * height), 0.5);
        width = std::trunc(width * ratio);
        height = std::trunc(height * ratio);
    }
    uint32_t best_w = uint32_t(std::ceil(width / patch)) * patch, best_h = uint32_t(std::ceil(height / patch)) * patch;
    if (token_grid(best_h, best_w).tokens() > max_span_tokens) {
        // solve_resize_ratio: the largest size of the image's aspect whose span fits.
        constexpr double cell = patch * token_patches;
        const double r = height / width, max_w = std::sqrt((max_span_tokens - 2u) / r + 0.25) - 0.5, max_h = max_w * r;
        const double beta = std::min(std::floor(max_w) * cell / width, std::floor(max_h) * cell / height);
        best_h = uint32_t(std::floor(height * beta / patch)) * patch;
        best_w = uint32_t(std::floor(width * beta / patch)) * patch;
        if (max_w < 1.0) {
            best_h = (max_span_tokens - 2u) / 2u * uint32_t(cell);
            best_w = uint32_t(cell);
        } else if (max_h < 1.0) {
            best_h = uint32_t(cell);
            best_w = (max_span_tokens - 3u) * uint32_t(cell);
        }
    }
    const Grid grid = token_grid(best_h, best_w);
    return {best_w, best_h, best_h / patch, best_w / patch, grid.t_h, grid.t_w};
}

struct Dsv41ImageWork::State {
    Arena arena;
    size_t pixels;
    uint16_t value[256];
};

// A PNG's data, its inflated scanlines at 8 bytes a pixel and its pixels, or a JPEG's coefficients and samples in
// whole MCUs and its pixels; the resize's first pass and the padded image, a largest patch grid's.
Dsv41ImageWork::Dsv41ImageWork(size_t pixels) : state_(std::make_unique<State>()) {
    constexpr size_t padded_bytes = size_t(TT_TOWER_MAX_PATCHES) * patch * patch * 3u;
    state_->pixels = pixels;
    state_->arena.size = pixels * 24u + 4u * padded_bytes + (size_t(1) << 22);
    // Not cleared: a page is touched when an image first reaches it.
    state_->arena.memory.reset(new uint8_t[state_->arena.size]);
    for (uint32_t v = 0; v < 256u; ++v) {
        state_->value[v] = bf16_nearest((float(v) / 255.0f - 0.5f) / 0.5f);
    }
}

Dsv41ImageWork::~Dsv41ImageWork() = default;

Dsv41ImagePixels Dsv41ImageWork::decode(std::span<const uint8_t> bytes) {
    state_->arena.used = 0;
    Work work{state_->arena, state_->pixels};
    if (png_file(bytes)) {
        return png_decode(work, bytes);
    }
    if (jpeg_file(bytes)) {
        return jpeg_decode(work, bytes);
    }
    const std::string_view head((const char *)bytes.data(), std::min<size_t>(bytes.size(), 12u));
    if (head.size() == 12u && head.starts_with("RIFF") && head.ends_with("WEBP")) {
        return {Dsv41ImageError::webp, "a WebP file", 0, 0, nullptr};
    }
    if (head.starts_with("GIF87a") || head.starts_with("GIF89a")) {
        return {Dsv41ImageError::gif, "a GIF file", 0, 0, nullptr};
    }
    return {Dsv41ImageError::format, "neither a PNG nor a JPEG", 0, 0, nullptr};
}

Dsv41ImagePatches Dsv41ImageWork::patches(std::span<const uint8_t> bytes, uint16_t *patches) {
    const Dsv41ImagePixels image = decode(bytes);
    if (image.error != Dsv41ImageError::none) {
        return {image.error, image.what, 0, 0, {}};
    }
    const Dsv41ImagePlan plan = dsv41_image_plan(image.width, image.height);
    Work work{state_->arena, state_->pixels};
    const uint8_t *rgb = padded(work, image, plan);
    if (!rgb) {
        return {work.error, work.what, image.width, image.height, plan};
    }
    constexpr size_t plane = size_t(patch) * patch;
    for (size_t i = 0; i < size_t(plan.n_h) * plan.n_w * TT_TOWER_PATCH_VALUES; ++i) {
        const size_t p = i / TT_TOWER_PATCH_VALUES, c = i % TT_TOWER_PATCH_VALUES / plane, at = i % plane;
        const size_t y = p / plan.n_w * patch + at / patch, x = p % plan.n_w * patch + at % patch;
        patches[i] = state_->value[rgb[(y * plan.width + x) * 3u + c]];
    }
    return {Dsv41ImageError::none, "", image.width, image.height, plan};
}

namespace {

std::string sha256_hex(const uint8_t *bytes, size_t count) {
    Sha256 sha;
    sha.add(bytes, count);
    return Sha256::hex(sha.finish());
}

std::vector<uint8_t> file_bytes(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("image check: cannot read " + path);
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

} // namespace

int dsv41_image_check_main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(
            stderr,
            "usage: %s dsv41-image-check DIR\n"
            "  The images of DIR/cases.txt (tools/dsv41_image_ref.py makes both) through the image decode,\n"
            "  resize and patches, each held to the release's: a line a case, its file, its size, the\n"
            "  SHA-256 of its pixels as Pillow's convert(\"RGB\") has them, its patch and token grids, and the\n"
            "  SHA-256 of its patches as the release's load_image lays them.\n",
            argv[0]);
        return 2;
    }
    try {
        const std::string dir = argv[2];
        std::ifstream cases(dir + "/cases.txt");
        if (!cases) {
            throw std::runtime_error("image check: no " + dir + "/cases.txt");
        }
        Dsv41ImageWork work(size_t(1) << 25);
        std::vector<uint16_t> patches(size_t(TT_TOWER_MAX_PATCHES) * TT_TOWER_PATCH_VALUES);
        size_t held = 0, count = 0;
        for (std::string line; std::getline(cases, line); ++count) {
            std::istringstream fields(line);
            std::string name;
            uint32_t width, height, n_h, n_w, t_h, t_w;
            std::string pixels_hash, patches_hash;
            fields >> name >> width >> height >> pixels_hash >> n_h >> n_w >> t_h >> t_w >> patches_hash;
            if (!fields) {
                throw std::runtime_error("image check: a line of cases.txt is not a case: " + line);
            }
            const std::vector<uint8_t> bytes = file_bytes(dir + "/" + name);
            const Dsv41ImagePixels image = work.decode(bytes);
            const bool pixels = image.error == Dsv41ImageError::none && image.width == width &&
                                image.height == height &&
                                sha256_hex(image.rgb, size_t(width) * height * 3u) == pixels_hash;
            const Dsv41ImagePatches laid = work.patches(bytes, patches.data());
            const Dsv41ImagePlan &plan = laid.plan;
            const bool planned = laid.error == Dsv41ImageError::none && plan.n_h == n_h && plan.n_w == n_w &&
                                 plan.t_h == t_h && plan.t_w == t_w;
            const bool same = planned && sha256_hex((const uint8_t *)patches.data(),
                                                    size_t(n_h) * n_w * TT_TOWER_PATCH_VALUES * 2u) == patches_hash;
            held += pixels && same;
            if (!pixels || !same) {
                std::printf("dsv41 image check: %s: %s%s%s%s (%s: %s)\n", name.c_str(), pixels ? "" : "pixels differ ",
                            planned ? "" : "plan differs ", same || !planned ? "" : "patches differ",
                            image.error == Dsv41ImageError::none ? "" : "not decoded",
                            dsv41_image_error_name(laid.error), laid.what);
            }
        }
        std::printf("dsv41 image check: %zu of %zu cases are the release's pixels, plan and patches\n", held, count);
        return held == count && count ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

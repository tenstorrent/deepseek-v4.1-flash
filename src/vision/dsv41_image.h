// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An image of a request as the image tower takes it: the release's
// inference/image_processor.py load_image over a PNG's or a JPEG's bytes, with no library. The release reads an
// image through Pillow (Image.open, convert("RGB"), ImageOps.pad with its bicubic resize); this is held to Pillow
// 12.3's pixels and to the release's patches bit for bit on made images (tools/dsv41_image_ref.py), so a JPEG is
// decoded in libjpeg's arithmetic (its slow integer IDCT, its fancy upsampling, its colour tables). All working
// memory is taken at startup.

#pragma once

#include "vision/dsv41_tower_shape.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

// Why an image is refused: a server answers with the name.
enum class Dsv41ImageError {
    none,
    source,      // A URL that is no data URL of base64: nothing is fetched and no file is read.
    base64,      // Base64 that Python's b64decode raises on.
    webp,        // A WebP file: not decoded.
    gif,         // A GIF file: not decoded.
    format,      // Neither a PNG nor a JPEG.
    unsupported, // A PNG or a JPEG of a form not decoded; the result says which.
    corrupt,     // Not a whole, valid file; the result says where.
    too_large,   // More pixels than the worker's memory was taken for.
    count,
};
const char *dsv41_image_error_name(Dsv41ImageError error);

// The bytes of an image block's source as the release's load_image_bytes reads it: `data`, base64, when there is
// any, else `url`, a data URL of base64. The release fetches an http(s) URL and opens any other as a file; here
// both are refused. Base64 is Python's b64decode: a character outside the alphabet is skipped, the padding that
// completes a group ends the data, and a group left open is refused.
struct Dsv41ImageBytes {
    Dsv41ImageError error;
    const char *what;
    size_t count;
};
// The room that holds the bytes of any source of `text` characters.
constexpr size_t dsv41_image_bytes_room(size_t text) {
    return text / 4u * 3u + 3u;
}
Dsv41ImageBytes dsv41_image_bytes(std::string_view data, std::string_view url, std::span<uint8_t> out);

// The release's resize plan of an image of `width` by `height` pixels (plan_image_grid with no largest aspect
// ratio, as the release's config has it): the padded size in pixels, a multiple of the patch's 14 each way, its
// patch grid and its token grid. A small image is scaled up to 295,936 pixels; one of more than 1,024 span tokens
// is shrunk to them.
struct Dsv41ImagePlan {
    uint32_t width, height;
    uint32_t n_h, n_w;
    uint32_t t_h, t_w;
};
Dsv41ImagePlan dsv41_image_plan(uint32_t width, uint32_t height);

// A decoded image: 8-bit RGB, row-major, 3 bytes a pixel, in the worker's memory until its next call.
struct Dsv41ImagePixels {
    Dsv41ImageError error;
    const char *what; // With an error: what was met, a constant text with nothing of the image in it.
    uint32_t width, height;
    const uint8_t *rgb;
};

struct Dsv41ImagePatches {
    Dsv41ImageError error;
    const char *what;
    uint32_t width, height; // The image's own size.
    Dsv41ImagePlan plan;
};

// One image at a time, in memory taken once for images of `pixels` pixels at most.
class Dsv41ImageWork {
  public:
    explicit Dsv41ImageWork(size_t pixels);
    ~Dsv41ImageWork();

    // The image as Pillow's Image.open(bytes).convert("RGB") gives it. A PNG of any colour type, depth and
    // interlace (alpha dropped, 16-bit colour by its high byte, 16-bit grey clipped at 255, as Pillow); a JPEG of
    // one or three components, baseline or progressive, Huffman coded, 8 bits, its chroma 4:4:4, 4:2:2 or 4:2:0.
    Dsv41ImagePixels decode(std::span<const uint8_t> bytes);

    // The release's patches of the image: [plan.n_h plan.n_w][TT_TOWER_PATCH_VALUES] BF16 at `patches`, room for
    // TT_TOWER_MAX_PATCHES of them: the image resized by Pillow's bicubic filter to fit the plan's size, centred
    // on grey 127, each value (v / 255 - 0.5) / 0.5, a patch its three channels' 14 by 14 in turn.
    Dsv41ImagePatches patches(std::span<const uint8_t> bytes, uint16_t *patches);

  private:
    struct State;
    std::unique_ptr<State> state_;
};

// tt-lab dsv41-image-check: images against the release's own pixels, plans and patches.
int dsv41_image_check_main(int argc, char **argv);

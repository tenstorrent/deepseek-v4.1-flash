// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "runtime/dsv41_images.h"

#include "decode/dsv41.h"
#include "prefill/dsv41_prefill_map.h"

#include <cstddef>

namespace {

// The dsv41 image (TT_FW_DSV41): the pump hub's and DeepSeek V4.1's jobs only, built once a rows-a-user (rules.py):
// each holds the scan slot's code for its kept rows alone, and every tile of a launch loads the one of the launch's
// rows (dsv41_launch_rows).
constexpr uint8_t program[] = {
#include "dsv41.inc"
};
constexpr uint8_t rows6_program[] = {
#include "dsv41_rows6.inc"
};
// dsv41 with the step bench's controls' switches (TT_FW_STEP_CONTROL): the bench's alone.
constexpr uint8_t ctl_program[] = {
#include "dsv41_ctl.inc"
};
// dsv41 with the low-latency track's code (TT_FW_LOWLAT): an unrouted launch's alone.
constexpr uint8_t ll_program[] = {
#include "dsv41_ll.inc"
};
// That image for a routed launch of pairs (TT_FW_PAIRS), with none of an unrouted launch's code.
constexpr uint8_t pairs_program[] = {
#include "dsv41_pairs.inc"
};
constexpr uint8_t prefill_program[] = {
#include "dsv41_prefill_image.inc"
};
constexpr uint8_t prefill_u64_program[] = {
#include "dsv41_prefill_u64.inc"
};

// Whether a file ends in its last part, which lies in it from `part` and has `bytes` of L1.
template<size_t N> constexpr bool dsv41_image_file_ok(const uint8_t (&)[N], uint32_t part, uint32_t bytes) {
    return N > part && N - part <= bytes;
}
static_assert(dsv41_image_file_ok(program, TT_DSV41_BENCH_PART_FILE, TT_DSV41_BENCH_PART_BYTES) &&
                  dsv41_image_file_ok(rows6_program, TT_DSV41_BENCH_PART_FILE, TT_DSV41_BENCH_PART_BYTES) &&
                  dsv41_image_file_ok(ctl_program, TT_DSV41_BENCH_PART_FILE, TT_DSV41_BENCH_PART_BYTES) &&
                  dsv41_image_file_ok(ll_program, TT_DSV41_BENCH_PART_FILE, TT_DSV41_BENCH_PART_BYTES) &&
                  dsv41_image_file_ok(pairs_program, TT_DSV41_BENCH_PART_FILE, TT_DSV41_BENCH_PART_BYTES),
              "a dsv41 image's file has a benches' part past its high and owners' parts that fits the L1 for it");
static_assert(dsv41_image_file_ok(prefill_program, TT_DSV41_PF_HOME_PART_FILE, TT_DSV41_PF_HOME_PART_BYTES) &&
                  dsv41_image_file_ok(prefill_u64_program, TT_DSV41_PF_HOME_PART_FILE, TT_DSV41_PF_HOME_PART_BYTES),
              "a prefill image's file has a home part past its benches' part that fits the L1 for it");

} // namespace

constinit const std::span<const uint8_t> dsv41_program{program}, dsv41_rows6_program{rows6_program};
constinit const std::span<const uint8_t> dsv41_ctl_program{ctl_program};
constinit const std::span<const uint8_t> dsv41_ll_program{ll_program}, dsv41_pairs_program{pairs_program};
constinit const std::span<const uint8_t> dsv41_prefill_program{prefill_program},
    dsv41_prefill_u64_program{prefill_u64_program};

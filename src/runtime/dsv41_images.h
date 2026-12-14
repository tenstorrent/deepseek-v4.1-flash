// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

// The dsv41 images' files, one a rows-a-user (rules.py), in an object of their own (dsv41_images.cpp): a firmware
// change links tt-lab again without compiling the backend.
extern const std::span<const uint8_t> dsv41_program, dsv41_rows6_program;
// The 4-row image with the step bench's controls' switches (TT_FW_STEP_CONTROL), which `dsv41-step-bench --control`
// alone loads.
extern const std::span<const uint8_t> dsv41_ctl_program;
// The 4-row image with the low-latency track's code (TT_FW_LOWLAT), which an unrouted launch alone loads.
extern const std::span<const uint8_t> dsv41_ll_program;
// That image for a routed launch whose users are pairs (TT_FW_PAIRS), which such a launch alone loads.
extern const std::span<const uint8_t> dsv41_pairs_program;
// The prefill image (TT_FW_PREFILL): decode's jobs and prefill's own (dsv41_prefill_map.h), built once a unit's rows
// of the expert stage: for 32, and for 64 (TT_FW_UNIT_ROWS).
extern const std::span<const uint8_t> dsv41_prefill_program, dsv41_prefill_u64_program;

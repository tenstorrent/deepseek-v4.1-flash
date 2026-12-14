// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The resident DSL firmware: every DSL kernel linked into one image, run as lists of calls (dsl/abi.h).

#include "dsl/hal.h"
#include "dsl/kernels.inc"

static_assert(sizeof(dsl_kernels) / sizeof(dsl_kernels[0]) < 0xFFFFu);

namespace {

volatile DslCtrl *const ctrl = (volatile DslCtrl *)DSL_CTRL_ADDR;
uint32_t current_go;
uint32_t current_call;
uint64_t launch_start;

void finish(uint32_t result) {
    dsl::noc_drain();
    ctrl->cycles = uint32_t(dsl::wall_clock() - launch_start);
    ctrl->result = result;
    ctrl->failed_call = current_call;
    dsl::fence();
    ctrl->done = current_go;
}

} // namespace

[[noreturn]] void dsl::fail(uint32_t line) {
    finish(DSL_FAIL | (line & 0xFFFFu));
    for (;;) {
        dsl::pause();
    }
}

extern "C" void brisc_main() {
    uint32_t last = 0;
    for (;;) {
        uint32_t go;
        while ((go = ctrl->go) == last) {
            dsl::pause();
        }
        last = go;
        current_go = go;
        dsl::launch_go = go;
        launch_start = dsl::wall_clock();
        dsl::noc_init();
        uint32_t result = 0;
        const uint32_t calls = ctrl->calls;
        DSL_CHECK(calls <= DSL_MAX_CALLS);
        for (current_call = 0; current_call < calls && result == 0; ++current_call) {
            const uint32_t kernel = ctrl->call[current_call].kernel;
            const uint32_t first = ctrl->call[current_call].first;
            const uint32_t count = ctrl->call[current_call].count;
            DSL_CHECK(kernel < sizeof(dsl_kernels) / sizeof(dsl_kernels[0]));
            DSL_CHECK(first <= sizeof(ctrl->args) / 4 && count <= sizeof(ctrl->args) / 4 - first);
            result = dsl_kernels[kernel]((const uint32_t *)&ctrl->args[first], count);
        }
        if (result != 0) {
            --current_call;
        }
        finish(result);
    }
}

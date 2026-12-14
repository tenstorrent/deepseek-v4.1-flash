// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The proxy of a prefill launch's scan and select. The pass bench's proxy takes
// a row's selections past the select-all rule from here, and the launch's own scan's in the home chip's selections'
// range are compared with them (tt_dsv41_prefill_layer.cpp, dsv41_pf_selections_differ). Included by tt_backend.cpp
// after tt_dsv41_march.cpp, whose select this is.

namespace {

// A row's top TT_DSV41_SELECT_TOP of the `entries` entries it sees, by the row march's select (dsv41_march_select:
// decode's scan proxy on every group of the keys, then decode's select's rule) on the row's index q groups
// (dsv41_index_q_expected's of one row) and weights and the stream's keys (dsv41_state_key_bytes each), every
// candidate block kept. In ascending order of position: a row's units take their slices of its selections as the
// words lie, and a device select's emit order is its form's own (by place and region), so the one order every form
// can state is the positions'.
std::vector<uint32_t> dsv41_pf_stand_in_selects(std::span<const uint8_t> index_q, const uint32_t *index_w,
                                                uint32_t entries, const uint8_t *keys) {
    Dsv41RowQkv a{};
    a.index_q.assign(index_q.begin(), index_q.end());
    a.index_w.assign(index_w, index_w + TT_DSV41_INDEX_HEADS);
    std::vector<uint32_t> top =
        dsv41_march_select(
            a, entries,
            [&](uint32_t e) {
                return std::span<const uint8_t>(keys + size_t(e) * dsv41_state_key_bytes, dsv41_state_key_bytes);
            },
            nullptr)
            .top;
    std::sort(top.begin(), top.end());
    return top;
}

} // namespace

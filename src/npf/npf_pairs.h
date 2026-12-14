// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// In-place prefill's pairs between chips (npf.h, TtNpfCastPlanJob): a home's list of the pairs it asks of a chip, as
// its dispatch makes it and as that chip's pacer and combine read it. One source for the tiles and for the host's
// test: freestanding, no allocation.
#pragma once

#include "npf/npf.h"

// A list in words: its line, then its pairs.
constexpr uint32_t npf_pair_words = uint32_t(sizeof(TtNpfPair)) / 4u;
constexpr uint32_t npf_pair_word(uint32_t pair) {
    return 16u + pair * npf_pair_words;
}

// The lines of a list that hold its pairs [first, first + count): `lines` of them from line `line`, the first of
// those pairs `offset` bytes into them. From pair 0 they start at the list's line, so a list's first part is one
// read with its count and mark.
struct NpfPairsPart {
    uint32_t line, lines, offset;
};
constexpr NpfPairsPart npf_pairs_part(uint32_t first, uint32_t count) {
    const uint32_t at = npf_pair_word(first) * 4u, line = first ? at / 64u : 0u;
    return {line, (at + count * uint32_t(sizeof(TtNpfPair)) + 63u) / 64u - line, at - line * 64u};
}
// A piece's pairs from any pair on are a piece's lines at the most, wherever in a line the first lies.
static_assert(npf_pairs_part(0u, TT_NPF_PAIRS_MAX).lines * 64u == TT_NPF_ROW_BYTES &&
              60u + TT_NPF_PAIRS_MAX * sizeof(TtNpfPair) <= TT_NPF_ROW_BYTES);

// A dispatch's lists as it makes them from its rows' routes: a slot a chip at `slots` (TT_NPF_ROW_BYTES each), the
// list's line and its first `cut` pairs, and the pairs past them in the order they came at `spill` (TtNpfSpill).
struct NpfPairLists {
    volatile uint32_t *slots;
    volatile TtNpfSpill *spill;
    uint32_t cut;
    uint32_t spilled = 0;
    volatile uint32_t *slot(uint32_t chip) const {
        return slots + chip * (TT_NPF_ROW_BYTES / 4u);
    }
    // The place of chip `chip`'s list's next pair, which the caller fills.
    volatile TtNpfPair &add(uint32_t chip) {
        volatile uint32_t *list = slot(chip);
        const uint32_t held = list[0];
        list[0] = held + 1u;
        if (held < cut) {
            return ((volatile TtNpfPair *)(list + 16u))[held];
        }
        volatile TtNpfSpill &spilt = spill[spilled++];
        spilt.chip = chip;
        return spilt.pair;
    }
    // The whole lines of a cut list that its slot holds, which leave from there.
    uint32_t head_lines() const {
        return npf_pair_word(cut) / 16u;
    }
    // The rest of chip `chip`'s cut list to `tail`, the list from its line head_lines() on: the slot's words past
    // its whole lines, then the chip's spilt pairs. Returns its words.
    uint32_t tail(uint32_t chip, volatile uint32_t *tail) const {
        const volatile uint32_t *list = slot(chip);
        const volatile TtNpfSpill *spilt = spill;
        uint32_t words = 0;
        for (uint32_t w = head_lines() * 16u; w < npf_pair_word(cut); ++w) {
            tail[words++] = list[w];
        }
        for (uint32_t i = 0; i < spilled; ++i) {
            if (spilt[i].chip != chip) {
                continue;
            }
            tail[words++] = spilt[i].pair.row;
            tail[words++] = spilt[i].pair.expert;
            tail[words++] = spilt[i].pair.weight;
        }
        return words;
    }
};

// A combine's order over the lists the homes of the mask `asked` sent chip `chip`, home s's of count[s] pairs: a
// pair a home in turn, from the home after the chip on, so that no home's records leave every chip at once. The
// lists come `cut` pairs at a time: wave(first) before the pairs [first, first + cut) of every list, then
// each(home, pair) for each of them.
template<typename Wave, typename Each>
static inline void npf_pairs_order(uint32_t chip, uint32_t asked, const uint32_t *count, uint32_t cut, Wave &&wave,
                                   Each &&each) {
    uint32_t most = 0;
    for (uint32_t left = asked; left; left &= left - 1u) {
        const uint32_t held = count[__builtin_ctz(left)];
        most = held > most ? held : most;
    }
    for (uint32_t first = 0; first < most; first += cut) {
        wave(first);
        const uint32_t end = most - first < cut ? most : first + cut;
        for (uint32_t n = first * TT_EP32_CHIPS; n < end * TT_EP32_CHIPS; ++n) {
            const uint32_t s = (n + chip) % TT_EP32_CHIPS, i = n / TT_EP32_CHIPS;
            if ((asked >> s & 1u) && i < count[s]) {
                each(s, i);
            }
        }
    }
}

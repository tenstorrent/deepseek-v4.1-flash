#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Engram hash multipliers of DeepSeek-V4.1-Flash (Python standard library only).

Usage: python3 tools/dsv41_engram_constants.py [COMPRESSED_VOCAB LAYER...]   (default 99092 1 14)

Prints each layer's multipliers, the values of dsv41_engram_multipliers in src/dsv41_engram.h. The release's
engram.py compute_hash_multipliers draws them as
    np.random.default_rng(10007 * layer).integers(0, (2**63 - 1) // vocab // 2, size=4, dtype=np.int64) * 2 + 1
which this script reproduces without numpy: SeedSequence (numpy/random/bit_generator.pyx), PCG64 seeded from four
of its words (pcg64.c pcg64_set_seed) and Lemire's bounded 64-bit draw (distributions.c bounded_lemire_uint64).
"""

import sys

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1
PCG_MULTIPLIER = (2549297995355413924 << 64) + 4865540595714422341


def hashmix(value, constant):
    value ^= constant[0]
    constant[0] = constant[0] * 0x931E8875 & MASK32
    value = value * constant[0] & MASK32
    return value ^ value >> 16


def mix(x, y):
    result = (0xCA01F9DD * x - 0x4973F715 * y) & MASK32
    return result ^ result >> 16


def seed_sequence_state(seed, words):
    """SeedSequence(seed).generate_state(words, np.uint64) for a seed below 2**32."""
    entropy = [seed]
    constant = [0x43B0D7E5]
    pool = [hashmix(entropy[i] if i < len(entropy) else 0, constant) for i in range(4)]
    for source in range(4):
        for target in range(4):
            if source != target:
                pool[target] = mix(pool[target], hashmix(pool[source], constant))
    state = []
    constant = 0x8B51F9DD
    for i in range(words * 2):
        value = pool[i % 4] ^ constant
        constant = constant * 0x58F38DED & MASK32
        value = value * constant & MASK32
        state.append(value ^ value >> 16)
    return [state[2 * i] | state[2 * i + 1] << 32 for i in range(words)]


class Pcg64:
    def __init__(self, seed):
        words = seed_sequence_state(seed, 4)
        initial = words[0] << 64 | words[1]
        self.increment = (words[2] << 64 | words[3]) << 1 & MASK128 | 1
        self.state = 0
        self.step()
        self.state = (self.state + initial) & MASK128
        self.step()

    def step(self):
        self.state = (self.state * PCG_MULTIPLIER + self.increment) & MASK128

    def next64(self):
        self.step()
        rotation = self.state >> 122
        value = (self.state >> 64 ^ self.state) & MASK64
        return (value >> rotation | value << (64 - rotation)) & MASK64


def bounded(generator, high):
    """Generator.integers(0, high) for one int64 draw with high above 2**32."""
    exclusive = high
    product = generator.next64() * exclusive
    if product & MASK64 < exclusive:
        threshold = (MASK64 - (exclusive - 1)) % exclusive
        while product & MASK64 < threshold:
            product = generator.next64() * exclusive
    return product >> 64


def multipliers(layer, vocab, ngrams=4):
    bound = max(1, ((2**63 - 1) // vocab) // 2)
    if bound <= 1 << 32:
        raise SystemExit('the bound needs numpy\'s 32-bit draw, which this script does not reproduce')
    generator = Pcg64(10007 * layer)
    return [bounded(generator, bound) * 2 + 1 for _ in range(ngrams)]


def main():
    vocab = int(sys.argv[1]) if len(sys.argv) > 1 else 99092
    layers = [int(arg) for arg in sys.argv[2:]] or [1, 14]
    for layer in layers:
        values = ', '.join(str(value) for value in multipliers(layer, vocab))
        print(f'    {{{layer}, {vocab}, {{{values}}}}},')


if __name__ == '__main__':
    main()

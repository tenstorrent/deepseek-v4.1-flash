// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The 64-row unit of the prefill image's expert stage (dsv41_pf_unit.h): its
// host proxy and its leaf on one core.

// A row's Dst words of one BFP4 strip under the unit's column kernel: its K tiles in turn into one chain, one LoFi
// phase each (where ep32_strip_chain folds four chains), FP32 bits. `b_values` the row's x as SrcB holds it.
std::array<uint32_t, TT_MVMUL_TILE_DIM> dsv41_pf_unit_words(const uint8_t *strip, uint32_t k_tiles,
                                                            const uint32_t *b_values) {
    uint32_t chain[1][TT_MVMUL_TILE_DIM] = {};
    tt_matvec_bfp4(strip, b_values, k_tiles, chain, 1u);
    std::array<uint32_t, TT_MVMUL_TILE_DIM> words;
    for (uint32_t j = 0; j < TT_MVMUL_TILE_DIM; ++j) {
        words[j] = dst_decode_fp32_proxy(chain[0][j]);
    }
    return words;
}

// A row's BF16 outputs of a bank (dsv41_pf_unit.h) from its tiles' Dst words ([tile][16], an absent tile's unread),
// [out tile][16]: a HIDDEN's chunks by the dense jobs' SwiGLU on the words times the row's scale
// (dsv41_shared_hidden_expected), a DOWN's columns the words packed.
std::array<uint16_t, TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM>
dsv41_pf_unit_out(uint32_t output, const std::array<uint32_t, TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM> &words,
                  float scale) {
    std::array<uint16_t, TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM> out{};
    if (output == TT_DSV41_PF_UNIT_OUT_HIDDEN) {
        const std::array<uint16_t, TT_DSV41_SHARED_HIDDEN> hidden = dsv41_shared_hidden_expected(words, scale);
        std::copy(hidden.begin(), hidden.end(), out.begin());
        return out;
    }
    for (uint32_t i = 0; i < out.size(); ++i) {
        out[i] = pack_dst_bf16_proxy(dst_encode_fp32_proxy(words[i]));
    }
    return out;
}

// The unit's leaf on one core of `chip` (TtDsv41PfUnitLeafJob, on the prefill image): random BFP4 strips as DRAM
// holds them against random x of 16 to 64 rows, a bank of two hidden chunks, of one, and of four down strips. Every
// byte each bank packs against the proxy, and the matmuls' cycles a pass against the MVMULs issued.
void dsv41_pf_unit_leaf_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t passes = 4, tiles = TT_DSV41_SHARED_TILES, dim = TT_MVMUL_TILE_DIM;
    constexpr uint32_t x_section = TT_DSV41_PF_UNIT_X_SECTION_CHUNKS;
    const uint32_t coord = chip_workers(api, chip).front().coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    std::mt19937 random(6464u);
    hold_ep32_worker(api, chip, coord);
    struct Case {
        const char *what;
        uint32_t output, bank;
    };
    const Case cases[] = {
        {"gate/up, two hidden chunks", TT_DSV41_PF_UNIT_OUT_HIDDEN, 0xFu},
        {"gate/up, one hidden chunk", TT_DSV41_PF_UNIT_OUT_HIDDEN, 0x5u},
        {"down, four strips", TT_DSV41_PF_UNIT_OUT_DOWN, 0xFu},
    };
    for (const Case &k : cases) {
        const bool hidden = k.output == TT_DSV41_PF_UNIT_OUT_HIDDEN;
        const uint32_t k_tiles = dsv41_pf_unit_k_tiles(k.output), section_tiles = TT_STRIP_SECTION_K_TILES(k_tiles);
        const uint32_t strip_bytes = k_tiles * TT_MVMUL_BFP4_TILE_BYTES;
        const uint32_t exps = section_tiles * TT_MVMUL_BFP4_TILE_EXP_BYTES;
        // A strip's sections, each its tiles' exponents (from 118 to 126) and then their datums, no nibble a negative
        // zero.
        std::vector<uint8_t> strips(tiles * strip_bytes);
        for (size_t i = 0; i < strips.size(); ++i) {
            const uint8_t datum = uint8_t(random());
            const uint8_t nibbles = uint8_t(((datum & 0x0Fu) == 0x08u ? 0u : datum & 0x0Fu) |
                                            ((datum & 0xF0u) == 0x80u ? 0u : datum & 0xF0u));
            strips[i] = i % strip_bytes % (section_tiles * TT_MVMUL_BFP4_TILE_BYTES) < exps
                            ? uint8_t(118u + random() % 9u)
                            : nibbles;
        }
        const uint32_t x_addr = TT_EP32_INPUT_ADDR + uint32_t(strips.size());
        write_tile_bytes(api, chip, coord, TT_EP32_INPUT_ADDR, strips.data(), strips.size());
        for (uint32_t rows : {16u, 32u, 48u, 64u}) {
            const uint32_t blocks = rows / dim, sections = (k_tiles + x_section - 1u) / x_section;
            const uint32_t x_bytes = dsv41_pf_unit_x_section_bytes(k.output, blocks);
            // Row `row`'s BF16 values of the K, [k]: the tokens' from random BFP8 sections (exponents from 119), the
            // hidden layer's random BF16 of exponents 119 to 127.
            std::vector<uint8_t> x(sections * x_bytes);
            std::vector<uint16_t> values(size_t(rows) * k_tiles * dim);
            for (size_t i = 0; hidden && i < x.size(); ++i) {
                const uint8_t datum = uint8_t(random());
                x[i] = i % x_bytes < x_section * blocks * dim ? uint8_t(119u + random() % 9u)
                       : datum == 0x80u                       ? 0u
                                                              : datum;
            }
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t c = 0; c < k_tiles; ++c) {
                    uint8_t *section = x.data() + c / x_section * x_bytes;
                    for (uint32_t i = 0; i < dim; ++i) {
                        uint16_t &value = values[(size_t(row) * k_tiles + c) * dim + i];
                        if (hidden) {
                            value = dsv41_bfp8_value(
                                section[dsv41_shared_x_exponent(blocks, c % x_section, row)],
                                section[dsv41_shared_x_datums(x_section, blocks, c % x_section, row) + i]);
                            continue;
                        }
                        value = uint16_t(random() % 2u << 15 | (119u + random() % 9u) << 7 | random() % 128u);
                        std::memcpy(section + dsv41_pf_unit_hidden_values(blocks, c % x_section, row) + 2u * i, &value,
                                    sizeof(value));
                    }
                }
            }
            std::vector<float> scales(rows);
            for (float &s : scales) {
                s = 0.5f + float(random() % 4096u) / 4096.0f;
            }
            const uint32_t output_addr = x_addr + uint32_t(x.size()), out_bytes = tiles * rows * dim * 2u;
            const uint32_t scales_addr = output_addr + out_bytes, cycles_addr = scales_addr + rows * 4u;
            if (x_addr % 64u || output_addr % 64u || cycles_addr + 8u > TT_EP32_OUTPUT_END) {
                throw std::runtime_error("unit leaf: the operands are off a 64 B line or pass the end of L1");
            }
            write_tile_bytes(api, chip, coord, x_addr, x.data(), x.size());
            write_tile_bytes(api, chip, coord, scales_addr, scales.data(), scales.size() * 4u);
            TtDsv41PfUnitLeafJob job{ep32_nonce(), 0,           TT_EP32_KIND_DSV41_PF_UNIT_LEAF,
                                     rows,         k.output,    k.bank,
                                     passes,       {},          x_addr,
                                     output_addr,  scales_addr, cycles_addr};
            for (uint32_t t = 0; t < tiles; ++t) {
                job.strip_addr[t] = TT_EP32_INPUT_ADDR + t * strip_bytes;
            }
            (void)run_ep32_job(api, chip, coord, mhz, job, "unit leaf");
            uint32_t cycles[2];
            read_tile_bytes(api, chip, coord, cycles_addr, cycles, sizeof(cycles));
            std::vector<uint16_t> got(out_bytes / 2u);
            read_tile_bytes(api, chip, coord, output_addr, got.data(), out_bytes);
            const uint32_t out_tiles = dsv41_pf_unit_out_tiles(k.output, k.bank);
            std::vector<uint32_t> b_values(k_tiles * dim);
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t i = 0; i < b_values.size(); ++i) {
                    b_values[i] = src_from_bf16_proxy(values[size_t(row) * k_tiles * dim + i]);
                }
                std::array<uint32_t, tiles * dim> words{};
                for (uint32_t t = 0; t < tiles; ++t) {
                    if (!(k.bank >> t & 1u)) {
                        continue;
                    }
                    const auto tile = dsv41_pf_unit_words(strips.data() + t * strip_bytes, k_tiles, b_values.data());
                    std::copy(tile.begin(), tile.end(), words.begin() + t * dim);
                }
                const auto want = dsv41_pf_unit_out(k.output, words, scales[row]);
                for (uint32_t i = 0; i < tiles * dim; ++i) {
                    const uint32_t t = i / dim, value = got[(t * rows + row) * dim + i % dim];
                    if ((out_tiles >> t & 1u) && value != want[i]) {
                        throw std::runtime_error(std::string("unit leaf, ") + k.what + ", " + std::to_string(rows) +
                                                 " rows: row " + std::to_string(row) + " tile " + std::to_string(t) +
                                                 " column " + std::to_string(i % dim) + " is " + std::to_string(value) +
                                                 ", the proxy has " + std::to_string(want[i]));
                    }
                }
            }
            const double pass = double(cycles[0]) / passes, math = double(cycles[1]) / passes;
            const double mvmuls = 2.0 * tiles * blocks * k_tiles;
            std::printf("unit column kernel, %s, %u rows over K %u: %.0f cycles a pass (%.2f us at %.0f MHz), its "
                        "matmul%s %.0f, %.2f MVMULs a cycle of %.0f issued; bit-exact\n",
                        k.what, rows, k_tiles * dim, pass, pass / mhz, mhz, hidden ? " and SwiGLU" : "", math,
                        mvmuls / math, mvmuls);
        }
    }
}

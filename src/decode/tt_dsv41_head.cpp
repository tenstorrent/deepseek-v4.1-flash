// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's head: host side. Included by tt_backend.cpp after
// tt_dsv41.cpp, whose proxies it builds on.

static_assert(dsv41_logits_bank_tiles(8u) == 4u && dsv41_logits_bank_tiles(9u) == 3u &&
              dsv41_logits_bank_tiles(12u) == 4u && dsv41_logits_bank_tiles(10u) == 0u &&
              dsv41_logits_bank_tiles(2u) == 0u);

// A head matmul's operands as a member holds them (TtDsv41LogitsJob): its weight sections' ring slots and its x
// parts'.
struct Dsv41Logits {
    uint32_t rows, tiles, format, weight_slots, x_slots;
    std::vector<uint8_t> w, x;
};

// The weight of vocabulary row `row` at k `k` of the bank's tile `tile` of K chunk `chunk` in the weight section at
// `section`, as BF16.
static uint16_t dsv41_logits_weight(const Dsv41Logits &l, const uint8_t *section, uint32_t chunk, uint32_t tile,
                                    uint32_t row, uint32_t k) {
    const uint32_t tiles = dsv41_logits_bank_tiles(l.tiles), at = chunk * tiles + tile;
    if (l.format == TT_EP32_WEIGHTS_BF16) {
        uint16_t value;
        std::memcpy(&value, section + (at * 256u + row * 16u + k) * 2u, sizeof(value));
        return value;
    }
    const uint32_t exps = TT_DSV41_LOGITS_PART_CHUNKS * tiles * TT_MVMUL_BFP8_TILE_EXP_BYTES;
    return dsv41_bfp8_value(section[at * TT_MVMUL_BFP8_TILE_EXP_BYTES + row],
                            section[exps + at * TT_MVMUL_BFP8_TILE_DATUM_BYTES + row * 16u + k]);
}

// Value `i` of block row `row`'s K chunk `chunk` of the x part at `part`, as BF16.
static uint16_t dsv41_logits_x(const Dsv41Logits &l, const uint8_t *part, uint32_t row, uint32_t chunk, uint32_t i) {
    constexpr uint32_t section = TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS;
    const Dsv41SpanRow at = dsv41_row_in_half(l.rows, row);
    const uint32_t blocks = at.rows / TT_MVMUL_TILE_DIM;
    const uint8_t *bytes = part + (2u * at.span + chunk / section) * dsv41_logits_x_section_bytes(l.rows);
    return dsv41_bfp8_value(bytes[dsv41_shared_x_exponent(blocks, chunk % section, at.row)],
                            bytes[dsv41_shared_x_datums(section, blocks, chunk % section, at.row) + i]);
}

static const uint8_t *dsv41_logits_w_section(const Dsv41Logits &l, uint32_t part, uint32_t bank) {
    const uint32_t slot = (part * dsv41_logits_banks(l.tiles) + bank) % l.weight_slots;
    return l.w.data() + slot * dsv41_logits_w_section_bytes(l.format, dsv41_logits_bank_tiles(l.tiles));
}

static const uint8_t *dsv41_logits_x_part(const Dsv41Logits &l, uint32_t part) {
    return l.x.data() + part % l.x_slots * dsv41_logits_x_part_bytes(l.rows);
}

// A part's sums of a row against a tile of 16 vocabulary rows as they leave Dst (FP32 bits), from the tile's weights
// `weight`(K chunk, vocabulary row, k) and the row's x `x`(K chunk, i), both BF16: the part's `chunks` K chunks
// summed in Dst from zero, a chunk over two fidelity phases.
template<typename Weight, typename X>
static std::array<uint32_t, 16> dsv41_logits_part_proxy(uint32_t chunks, Weight weight, X x) {
    uint32_t dst[16] = {}, a[16][16], b[16];
    for (uint32_t c = 0; c < chunks; ++c) {
        for (uint32_t i = 0; i < 256u; ++i) {
            a[i % 16u][i / 16u] = src_from_bf16_proxy(weight(c, i / 16u, i % 16u));
        }
        for (uint32_t i = 0; i < 16u; ++i) {
            b[i] = src_from_bf16_proxy(x(c, i));
        }
        tt_mvmul_row((const uint32_t (*)[16])a, b, 0u, dst);
        tt_mvmul_row((const uint32_t (*)[16])a, b, 1u, dst);
    }
    std::array<uint32_t, 16> sums;
    std::transform(dst, dst + 16u, sums.begin(), dst_decode_fp32_proxy);
    return sums;
}

// A row's logits of a tile of 16 vocabulary rows as the device makes them (FP32 bits), from the tile's weights
// `weight`(part, K chunk, vocabulary row, k) and the row's x `x`(part, K chunk, i), both BF16: each part's sums
// (dsv41_logits_part_proxy), added in part order as the packer accumulates them onto L1.
template<typename Weight, typename X> static std::array<uint32_t, 16> dsv41_logits_proxy(Weight weight, X x) {
    std::array<uint32_t, 16> logits{};
    for (uint32_t part = 0; part < TT_DSV41_LOGITS_PARTS; ++part) {
        const std::array<uint32_t, 16> sums = dsv41_logits_part_proxy(
            TT_DSV41_LOGITS_PART_CHUNKS, [&](uint32_t c, uint32_t row, uint32_t k) { return weight(part, c, row, k); },
            [&](uint32_t c, uint32_t i) { return x(part, c, i); });
        for (uint32_t j = 0; j < 16u; ++j) {
            logits[j] = part ? pack_l1_acc_fp32_proxy(logits[j], sums[j]) : sums[j];
        }
    }
    return logits;
}

// Block row `row`'s logits of the member's tile `tile` (dsv41_logits_proxy on its operands).
static std::array<uint32_t, 16> dsv41_logits_expected(const Dsv41Logits &l, uint32_t tile, uint32_t row) {
    const uint32_t tiles = dsv41_logits_bank_tiles(l.tiles);
    return dsv41_logits_proxy(
        [&](uint32_t part, uint32_t c, uint32_t vocabulary_row, uint32_t k) {
            return dsv41_logits_weight(l, dsv41_logits_w_section(l, part, tile / tiles), c, tile % tiles,
                                       vocabulary_row, k);
        },
        [&](uint32_t part, uint32_t c, uint32_t i) {
            return dsv41_logits_x(l, dsv41_logits_x_part(l, part), row, c, i);
        });
}

// Random operands: BF16 weights about 0.05, or BFP8 with exponents from 118 to 126; x BFP8 with exponents from 119 to
// 127.
static Dsv41Logits dsv41_logits_random(std::mt19937 &random, uint32_t rows, uint32_t tiles, uint32_t format,
                                       uint32_t weight_slots, uint32_t x_slots) {
    const uint32_t bank_tiles = dsv41_logits_bank_tiles(tiles);
    if (bank_tiles == 0u || dsv41_logits_tile_bytes(format) == 0u) {
        throw std::runtime_error("head logits: " + std::to_string(tiles) + " tiles of format " +
                                 std::to_string(format) + " are not a member's");
    }
    const uint32_t w_bytes = dsv41_logits_w_section_bytes(format, bank_tiles);
    Dsv41Logits l{rows, tiles, format, weight_slots, x_slots, {}, {}};
    l.w.resize(weight_slots * w_bytes);
    l.x.resize(x_slots * dsv41_logits_x_part_bytes(rows));
    const auto bfp8 = [&](std::vector<uint8_t> &bytes, uint32_t section_bytes, uint32_t exps, uint32_t base) {
        for (size_t i = 0; i < bytes.size(); ++i) {
            const uint8_t datum = uint8_t(random());
            bytes[i] = i % section_bytes < exps ? uint8_t(base + random() % 9u) : datum == 0x80u ? 0u : datum;
        }
    };
    if (format == TT_EP32_WEIGHTS_BF16) {
        Ep32Normal normal(random, 1.0f);
        for (size_t i = 0; i < l.w.size(); i += 2u) {
            const uint16_t value = fp32_to_bf16(0.05f * normal());
            std::memcpy(l.w.data() + i, &value, sizeof(value));
        }
    } else {
        bfp8(l.w, w_bytes, w_bytes / 17u, 118u);
    }
    const uint32_t x_bytes = dsv41_logits_x_section_bytes(rows);
    bfp8(l.x, x_bytes, x_bytes / 17u, 119u);
    return l;
}

// Every logit of the member, [tile][row][16].
static std::vector<uint32_t> dsv41_logits_expected(const Dsv41Logits &l) {
    std::vector<uint32_t> all(l.tiles * l.rows * 16u);
    host_parallel(l.tiles * l.rows, [&](size_t i) {
        const std::array<uint32_t, 16> logits = dsv41_logits_expected(l, uint32_t(i / l.rows), uint32_t(i % l.rows));
        std::copy(logits.begin(), logits.end(), all.begin() + ptrdiff_t(i * 16u));
    });
    return all;
}

// Where a head matmul's x, logits and cycles lie in the worker's L1, its weights at TT_EP32_INPUT_ADDR; `end` is the
// first byte past its probe's scratch.
struct Dsv41LogitsPlace {
    uint32_t x_addr, output_addr, cycles_addr, end;
};

// Writes l's operands to the worker's L1.
static Dsv41LogitsPlace dsv41_logits_place(TtSimApi &api, size_t chip, uint32_t coord, const Dsv41Logits &l) {
    const uint32_t x_addr = TT_EP32_INPUT_ADDR + uint32_t(l.w.size()), output_addr = x_addr + uint32_t(l.x.size());
    const uint32_t cycles_addr = output_addr + l.tiles * l.rows * 64u;
    const Dsv41LogitsPlace at{x_addr, output_addr, cycles_addr,
                              cycles_addr + TT_DSV41_LOGITS_SCRATCH_AT + TT_DSV41_LOGITS_SCRATCH_BYTES};
    if (at.end > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("head logits: the operands pass the end of L1");
    }
    write_tile_bytes(api, chip, coord, TT_EP32_INPUT_ADDR, l.w.data(), l.w.size());
    write_tile_bytes(api, chip, coord, x_addr, l.x.data(), l.x.size());
    return at;
}

static TtDsv41LogitsJob dsv41_logits_job(const Dsv41Logits &l, const Dsv41LogitsPlace &at, uint32_t passes) {
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_DSV41_LOGITS,
            l.rows,
            l.tiles,
            l.format,
            passes,
            TT_EP32_INPUT_ADDR,
            l.weight_slots,
            at.x_addr,
            l.x_slots,
            at.output_addr,
            at.cycles_addr};
}

// The head's matmul on one core of `chip` (TtDsv41LogitsJob): a member's 9 tiles (and 8) of random BF16
// and BFP8 weights, their sections cycling through ring slots, against random BFP8 x of 16 to 256 rows, K 5,120 in 8
// parts. Every logit of every row against the proxy, after one pass and after four back to back; a pass's cycles
// alone (its threads' launch and its last load's packs in them) against its MVMULs, two fidelity phases, those of a
// pass back to back, and those of adding a load to L1 with nothing else running.
void dsv41_logits_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t weight_slots = 5, k_chunks = TT_DSV41_LOGITS_PARTS * TT_DSV41_LOGITS_PART_CHUNKS;
    const uint32_t coord = chip_workers(api, chip).front().coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    std::mt19937 random(1010u);
    hold_ep32_worker(api, chip, coord);
    for (const auto &[tiles, format, rows] : {std::array{9u, TT_EP32_WEIGHTS_BF16, 16u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 32u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 48u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 64u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 96u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 128u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 192u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 256u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 16u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 32u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 48u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 64u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 96u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 128u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 192u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 256u},
                                              {8u, TT_EP32_WEIGHTS_BF16, 32u},
                                              {8u, TT_EP32_WEIGHTS_BF16, 256u},
                                              {8u, TT_EP32_WEIGHTS_BFP8, 192u}}) {
        const Dsv41Logits l = dsv41_logits_random(random, rows, tiles, format, weight_slots, rows > 128u ? 2u : 3u);
        const Dsv41LogitsPlace at = dsv41_logits_place(api, chip, coord, l);
        const std::vector<uint32_t> want = dsv41_logits_expected(l);
        // The cycles of `passes` passes and of the probe.
        const auto run = [&](uint32_t passes) {
            (void)run_ep32_job(api, chip, coord, mhz, dsv41_logits_job(l, at, passes), "head logits");
            std::vector<uint32_t> got(want.size());
            read_tile_bytes(api, chip, coord, at.output_addr, got.data(), got.size() * 4u);
            const auto [g, w] = std::mismatch(got.begin(), got.end(), want.begin());
            if (g != got.end()) {
                const uint32_t i = uint32_t(g - got.begin()) / 16u;
                throw std::runtime_error("head logits: " + std::to_string(rows) + " rows, " + std::to_string(passes) +
                                         " pass(es), tile " + std::to_string(i / rows) + " row " +
                                         std::to_string(i % rows) + " differs from the proxy");
            }
            std::array<uint32_t, 2> cycles;
            read_tile_bytes(api, chip, coord, at.cycles_addr, cycles.data(), sizeof(cycles));
            return cycles;
        };
        const std::array<uint32_t, 2> alone = run(1u), four = run(4u);
        const double mvmuls = 2.0 * k_chunks * tiles * rows / 8u;
        std::printf("head logits, %u tiles of %s weights, K %u in %u parts, %3u rows: %.0f MVMULs, a pass alone %u "
                    "cycles (%.2f us at %.0f MHz, %.2f MVMULs a cycle), back to back %.0f (%.2f a cycle); a load of "
                    "%u rows added to L1 in %u cycles; bit-exact\n",
                    tiles, format == TT_EP32_WEIGHTS_BF16 ? "BF16" : "BFP8", k_chunks * 16u, TT_DSV41_LOGITS_PARTS,
                    rows, mvmuls, alone[0], alone[0] / mhz, mhz, mvmuls / alone[0], four[0] / 4.0,
                    mvmuls * 4.0 / four[0], dsv41_logits_bank_tiles(tiles) * dsv41_logits_load_rows(rows), four[1]);
    }
}

// The polynomial Q of TT_DSV41_NOISE_Q0 at `x`, as the kernel's three SFPMADs make it (FP32 bits).
static uint32_t dsv41_noise_poly(uint32_t x) {
    const uint32_t q = sfpu_mad_bh(sfpu_mad_bh(TT_DSV41_NOISE_Q3, x, TT_DSV41_NOISE_Q2), x, TT_DSV41_NOISE_Q1);
    return sfpu_mad_bh(q, x, TT_DSV41_NOISE_Q0);
}

// 1 - m for the mantissa m in [1/2, 1) of the FP32 `bits`.
static uint32_t dsv41_noise_below_one(uint32_t bits) {
    return sfpu_mad_bh((bits & 0x007FFFFFu) | 126u << 23 | 0x80000000u, 0x3F800000u, 0x3F800000u);
}

// The noise G of a token's noise bits as the kernel makes it (FP32 bits): 126 + log2(-log2(uniform)), the uniform
// (2 bits + 1) / 2^24. -log2(uniform) is the uniform's leading zeros of 24 bits plus x Q(x), x its mantissa's
// distance below 1, and that value's log2 is its exponent less the same of its own mantissa.
static uint32_t dsv41_noise_proxy(uint32_t bits) {
    const uint32_t uniform = 2u * bits + 1u;
    const uint32_t zeros = std::bit_cast<uint32_t>(float(std::countl_zero(uniform << 8)));
    uint32_t x = dsv41_noise_below_one(std::bit_cast<uint32_t>(float(uniform)));
    const uint32_t e = sfpu_mad_bh(dsv41_noise_poly(x), x, zeros);
    x = dsv41_noise_below_one(e);
    return sfpu_mad_bh(dsv41_noise_poly(x) ^ 0x80000000u, x, std::bit_cast<uint32_t>(float(e >> 23 & 0xFFu)));
}

// A row's sampling state (TtDsv41SampleJob): tau as FP32 bits and the noise key.
struct Dsv41SampleRow {
    uint32_t tau;
    TtDsv41NoiseKey key;
};

// A row's tau (FP32 bits) of its user's temperature and its norm scale, as the last part's holder makes it
// (head_row_keys, head_row_table; dsv41.h, TtDsv41HeadUser).
static uint32_t dsv41_sample_tau(float temperature, float scale) {
    if (temperature == 0.0f) {
        return 0u;
    }
    const float base = rv32f_mul_value(TT_DSV41_SAMPLE_LN2, std::max(temperature, TT_DSV41_SAMPLE_MIN_TEMPERATURE));
    return std::bit_cast<uint32_t>(rv32f_mul_value(base, attention_recip_approx(scale)));
}

static Dsv41SampleRow dsv41_sample_row(float temperature, float scale, uint64_t seed, uint32_t position) {
    return {dsv41_sample_tau(temperature, scale), dsv41_noise_key(seed, position)};
}

// Row `j` of a user's rows in the row table (TtDsv41HeadRow) from the user's sampling state and the row's norm scale
// (FP32 bits): it samples the token of the user's position + 1 + j.
static TtDsv41HeadRow dsv41_head_user_row(const TtDsv41HeadUser &user, uint32_t j, uint32_t scale) {
    const Dsv41SampleRow s = dsv41_sample_row(std::bit_cast<float>(user.temperature), std::bit_cast<float>(scale),
                                              user.seed, user.position + 1u + j);
    return {scale, s.tau, s.key.k0, s.key.k1};
}

// A token's value as the kernel makes it: its logit - tau G.
static uint32_t dsv41_sample_value(uint32_t logit, const Dsv41SampleRow &row, uint32_t token) {
    return sfpu_mad_bh(dsv41_noise_proxy(dsv41_noise_bits(row.key, token)) ^ 0x80000000u, row.tau, logit);
}

// A row's best of the `tokens` tokens from `first`, logit(i) the FP32 bits of token first + i's: what the member's
// lanes and their merge leave.
template<class Logit>
static TtDsv41Sample dsv41_sample_best(uint32_t tokens, uint32_t first, const Dsv41SampleRow &row, Logit logit) {
    TtDsv41Sample best{0xFFFF0000u, first};
    for (uint32_t i = 0; i < tokens; ++i) {
        const TtDsv41Sample sample{dsv41_sample_value(logit(i), row, first + i), first + i};
        if (dsv41_sample_better(sample, best)) {
            best = sample;
        }
    }
    return best;
}

// The greatest of the `tokens` logits from token `first` and its token, the lowest among equals: a greedy row's best.
template<class Logit> static TtDsv41Sample dsv41_logits_top(uint32_t tokens, uint32_t first, Logit logit) {
    TtDsv41Sample top{0xFFFF0000u, first};
    for (uint32_t i = 0; i < tokens; ++i) {
        const TtDsv41Sample sample{logit(i), first + i};
        top = dsv41_sample_better(sample, top) ? sample : top;
    }
    return top;
}

// A row's two greatest logits, the greatest first and the lowest token first among equals; no token
// (dsv41_sample_none) where fewer were taken.
using Dsv41TopTwo = std::array<TtDsv41Sample, 2>;
constexpr Dsv41TopTwo dsv41_top_two_none{dsv41_sample_none, dsv41_sample_none};
static void dsv41_top_two_take(Dsv41TopTwo &top, TtDsv41Sample sample) {
    if (dsv41_sample_better(sample, top[0])) {
        top = {sample, top[0]};
        return;
    }
    if (dsv41_sample_better(sample, top[1])) {
        top[1] = sample;
    }
}
template<class Logit> static Dsv41TopTwo dsv41_logits_top_two(uint32_t tokens, uint32_t first, Logit logit) {
    Dsv41TopTwo top = dsv41_top_two_none;
    for (uint32_t i = 0; i < tokens; ++i) {
        dsv41_top_two_take(top, {logit(i), first + i});
    }
    return top;
}

// A row's edits: at most two tokens, each read by the row's sampling at a set
// value in its logit's place. A ban's value is below every logit and a force's above every value the sampling makes:
// a value is its logit less tau G, and tau G would have to reach 2^76, half a unit of 2^100's last place, to move
// either, where tau is ln 2 T over the row's scale and G is under 2^8.
constexpr uint32_t dsv41_edit_ban = TT_DSV41_EDIT_BAN, dsv41_edit_force = TT_DSV41_EDIT_FORCE;
struct Dsv41RowEdits {
    uint32_t count = 0;
    std::array<TtDsv41Sample, 2> edits{};
};

// The edits of a row whose user bans and forces `flags`' tokens: the ban first.
static Dsv41RowEdits dsv41_row_edits(const Dsv41StateEdits &flags) {
    Dsv41RowEdits edits;
    if (flags.ban) {
        edits.edits[edits.count++] = {dsv41_edit_ban, *flags.ban};
    }
    if (flags.force) {
        edits.edits[edits.count++] = {dsv41_edit_force, *flags.force};
    }
    return edits;
}

// A request line under a row's edits (dsv41.h, TtDsv41UserRequest): their count and entries, the entries past the
// count zero; and the edits a request line lays for its user's rows.
static TtDsv41UserRequest dsv41_request_edited(TtDsv41UserRequest request, const Dsv41RowEdits &edits) {
    request.edits = edits.count;
    for (uint32_t i = 0; i < TT_DSV41_ROW_EDITS; ++i) {
        request.edit[i] = i < edits.count ? edits.edits[i] : TtDsv41Sample{0u, 0u};
    }
    return request;
}
static Dsv41RowEdits dsv41_request_edits(const TtDsv41UserRequest &request) {
    Dsv41RowEdits edits;
    edits.count = std::min(request.edits, TT_DSV41_ROW_EDITS);
    std::copy_n(request.edit, edits.count, edits.edits.begin());
    return edits;
}

// A request line's edits with a near tie's entry of gap `gap` (FP32 bits) behind them, which stands from its
// line's position `first` on (dsv41.h, TT_DSV41_EDIT_NEAR).
static Dsv41RowEdits dsv41_edits_near(Dsv41RowEdits edits, uint32_t gap, uint32_t first) {
    if (edits.count == TT_DSV41_ROW_EDITS) {
        throw std::runtime_error("dsv41 step: a request line that holds a ban and a force has no entry for a near "
                                 "tie's");
    }
    edits.edits[edits.count++] = {gap, TT_DSV41_EDIT_NEAR | first};
    return edits;
}

// The entries of a row's edits that a member's logits hold at their own values: a near tie's is added to its
// token's logit and stands at no value of its own.
static Dsv41RowEdits dsv41_edits_stored(const Dsv41RowEdits &edits) {
    Dsv41RowEdits stored;
    for (uint32_t i = 0; i < edits.count; ++i) {
        if (!(edits.edits[i].token & TT_DSV41_EDIT_NEAR)) {
            stored.edits[stored.count++] = edits.edits[i];
        }
    }
    return stored;
}

// Whether a row's edits hold a near tie's entry of a token of the tile from token `first`.
static bool dsv41_edits_near_tile(const Dsv41RowEdits &edits, uint32_t first) {
    return std::any_of(edits.edits.begin(), edits.edits.begin() + edits.count, [&](const TtDsv41Sample &edit) {
        return dsv41_near_entry(edit.token) && (edit.token & ~TT_DSV41_EDIT_NEAR) - first < TT_MVMUL_TILE_DIM;
    });
}

// Token `token`'s logit as a row under `edits` samples it, the entries taken in their order as a member takes them
// (sample_edits): a ban's or a force's value in the logit's place, a near tie's added to it.
static uint32_t dsv41_edited_logit(const Dsv41RowEdits &edits, uint32_t token, uint32_t logit) {
    for (uint32_t i = 0; i < edits.count; ++i) {
        const TtDsv41Sample &edit = edits.edits[i];
        if ((edit.token & ~TT_DSV41_EDIT_NEAR) != token) {
            continue;
        }
        const float raised = rv32f_add_value(std::bit_cast<float>(logit), std::bit_cast<float>(edit.value));
        logit = edit.token & TT_DSV41_EDIT_NEAR ? std::bit_cast<uint32_t>(raised) : edit.value;
    }
    return logit;
}

// A tile's logits from token `first` as a row under `edits` samples them.
static std::array<uint32_t, 16> dsv41_edited_logits(const Dsv41RowEdits &edits, uint32_t first,
                                                    std::array<uint32_t, 16> logits) {
    for (uint32_t i = 0; i < logits.size(); ++i) {
        logits[i] = dsv41_edited_logit(edits, first + i, logits[i]);
    }
    return logits;
}

// The sampling filters on the device: a
// filtered row's test rounds as its tiles make them, which dsv41_filter_test holds to the reference
// (dsv41_filter_pick).

// A row's rtau (FP32 bits) as the last part's holder makes it of the row's tau: the firmware's approximate
// reciprocal. A greedy row has none.
static uint32_t dsv41_sample_rtau(uint32_t tau) {
    return tau ? std::bit_cast<uint32_t>(attention_recip_approx(std::bit_cast<float>(tau))) : 0u;
}

// A request line's two cut words (dsv41.h, TtDsv41UserRequest) of a request's top_k and top_p: top_k as it is, 0
// for no count test, and what top_p cuts off 2^23, 0 for no mass test.
struct Dsv41RequestCut {
    uint32_t top_k, mass;
};
static Dsv41RequestCut dsv41_request_cut(uint32_t top_k, float top_p) {
    return {top_k, (1u << dsv41_filter_weight_bits) - dsv41_filter_share(std::bit_cast<uint32_t>(top_p))};
}
// `request` under the cut words `cut`.
static TtDsv41UserRequest dsv41_request_under(TtDsv41UserRequest request, const Dsv41RequestCut &cut) {
    request.cut[0] = cut.top_k;
    request.cut[1] = cut.mass;
    return request;
}

// The two tests a row of `tokens` tokens runs under its cut words: the count test under a top_k below its tokens,
// the mass test under a cut.
struct Dsv41FilterTests {
    bool counted, masses;
};
static Dsv41FilterTests dsv41_filter_tests(const Dsv41RequestCut &cut, uint32_t tokens) {
    return {dsv41_cut_counts(cut.top_k, tokens), cut.mass != 0u};
}

// A token's weight against its row's greatest logit as the test kernel makes it, an SFPMAD an operation
// (dsv41_filter_weight's sequence): the halvings y = (top - logit) rtau, their whole part off y's mantissa, 2^-f of
// the rest by the polynomial, and that value's mantissa shifted down. No logit is above the top, so y is never
// under 0.
static uint32_t dsv41_weight_proxy(uint32_t logit, uint32_t top, uint32_t rtau) {
    constexpr uint32_t sign = 0x80000000u, one = 0x3F800000u, most = 0x41C00000u;
    const auto sum = [](uint32_t a, uint32_t b) { return sfpu_mad_bh(a, one, b); };
    const auto product = [](uint32_t a, uint32_t b) { return sfpu_mad_bh(a, b, 0u); };
    const uint32_t y = product(sum(logit ^ sign, top), rtau);
    if ((y & sign) != 0u && (y << 1) != 0u) {
        char text[160];
        std::snprintf(text, sizeof(text), "dsv41 head: a weight of logit %08x above its row's top %08x (rtau %08x)",
                      logit, top, rtau);
        throw std::runtime_error(text);
    }
    // From 24 halvings on, and for a NaN: no weight.
    if ((y & ~sign) >= most) {
        return 0u;
    }
    const uint32_t exponent = y >> 23 & 0xFFu;
    const uint32_t whole = exponent < 127u ? 0u : ((y & 0x7FFFFFu) | 0x800000u) >> (150u - exponent);
    const uint32_t f = sum(std::bit_cast<uint32_t>(float(whole)) ^ sign, y);
    uint32_t m = sum(product(dsv41_filter_pow[3], f), dsv41_filter_pow[2]);
    m = sum(product(m, f), dsv41_filter_pow[1]);
    m = sum(product(m, f), dsv41_filter_pow[0]);
    m = sum(product(m, f), one);
    const uint32_t shift = 127u + whole - (m >> 23 & 0xFFu);
    return shift < 24u ? ((m & 0x7FFFFFu) | 0x800000u) >> shift : 0u;
}

static_assert(dsv41_filter_pow[0] == TT_DSV41_FILTER_Q0 && dsv41_filter_pow[1] == TT_DSV41_FILTER_Q1 &&
              dsv41_filter_pow[2] == TT_DSV41_FILTER_Q2 && dsv41_filter_pow[3] == TT_DSV41_FILTER_Q3);

// A member's part of a test round: of its `tokens` tokens from `first`, logit(i) the FP32 bits of token first + i's,
// against the candidate's logit `candidate` in the row `row` of greatest logit `top`. Its lanes sum the weights as
// integers, so a member's sums stay under an LReg's 2^31.
template<class Logit>
static TtDsv41FilterPart dsv41_filter_member_part(uint32_t tokens, uint32_t first, const Dsv41SampleRow &row,
                                                  uint32_t rtau, uint32_t top, uint32_t candidate, Logit logit) {
    TtDsv41FilterPart part = dsv41_filter_part_none;
    for (uint32_t i = 0; i < tokens; ++i) {
        const uint32_t own = logit(i), weight = dsv41_weight_proxy(own, top, rtau);
        part.whole += weight;
        if (dsv41_sample_order(own) <= dsv41_sample_order(candidate)) {
            continue;
        }
        ++part.above;
        part.mass += weight;
        const TtDsv41Sample sample{dsv41_sample_value(own, row, first + i), first + i};
        if (dsv41_sample_better(sample, part.next)) {
            part.next = sample;
            part.next_logit = own;
        }
    }
    if (part.whole >> 31) {
        throw std::runtime_error("dsv41 head: a member's weights of " + std::to_string(tokens) +
                                 " tokens sum past an LReg's integer");
    }
    return part;
}

// The sampling state a test pass reads a row of state `row` by under its round's row: without its noise where the
// round reads it greedy.
static Dsv41SampleRow dsv41_filter_read_row(const TtDsv41FilterRow &round, const Dsv41SampleRow &row) {
    return {round.greedy ? 0u : row.tau, row.key};
}

// Whether a row's candidate stands on its test round's part, as its column owner decides it (dsv41_part_stands).
static bool dsv41_filter_stands(const TtDsv41FilterPart &part, const Dsv41RequestCut &cut, uint32_t tokens) {
    static_assert(dsv41_filter_weight_bits == 23u);
    return dsv41_part_stands(part, cut.top_k, cut.mass, tokens);
}

// A row's rounds as its column owner drives them: round 1's candidate `first` with its logit, then a test round a
// candidate (round(logit): the block's part against that logit), three at most; a candidate that fails gives way to
// its round's best above it, and the third to the row's top, `top_token`. A greedy row and a row with neither test
// on keep round 1's candidate and run no test round.
struct Dsv41FilterRounds {
    uint32_t token, candidates;
    bool fell;
    TtDsv41Sample candidate[3];
    uint32_t logit[3];
    TtDsv41FilterPart part[3];
};
template<class Round>
static Dsv41FilterRounds dsv41_filter_rounds(TtDsv41Sample first, uint32_t first_logit, uint32_t top_token,
                                             const Dsv41RequestCut &cut, uint32_t tokens, bool greedy, Round round) {
    Dsv41FilterRounds out{first.token, 1u, false, {first}, {first_logit}, {}};
    const Dsv41FilterTests tests = dsv41_filter_tests(cut, tokens);
    if (greedy || (!tests.counted && !tests.masses)) {
        return out;
    }
    for (uint32_t r = 0; r < 3u; ++r) {
        out.part[r] = round(out.logit[r]);
        if (dsv41_filter_stands(out.part[r], cut, tokens)) {
            return out;
        }
        if (r == 2u) {
            break;
        }
        out.candidate[r + 1u] = out.part[r].next;
        out.logit[r + 1u] = out.part[r].next_logit;
        out.candidates = r + 2u;
        out.token = out.part[r].next.token;
    }
    out.fell = true;
    out.token = top_token;
    return out;
}

// The rows' table as the job reads it (TtDsv41HeadRow, the scale not read).
static std::vector<TtDsv41HeadRow> dsv41_sample_table(const std::vector<Dsv41SampleRow> &rows) {
    std::vector<TtDsv41HeadRow> table;
    for (const Dsv41SampleRow &row : rows) {
        table.push_back({0u, row.tau, row.key.k0, row.key.k1});
    }
    return table;
}

// The head's sampling epilogue on one core of `chip` (TtDsv41SampleJob) for the logits [tile][row][16]
// at `logits_addr` of the worker's L1 (`logits` their bits), its own regions from `free_addr`: every row's best
// against the proxy, after one pass and after four. Returns the cycles of a pass alone, of the four, of the
// windows' laying and read back alone, and of laying one window.
static std::array<uint32_t, 4> dsv41_sample_run(TtSimApi &api, size_t chip, uint32_t coord, double mhz, uint32_t rows,
                                                uint32_t tiles, uint32_t first_token,
                                                const std::vector<uint32_t> &logits, uint32_t logits_addr,
                                                uint32_t free_addr, const std::vector<Dsv41SampleRow> &state) {
    const std::vector<TtDsv41HeadRow> table = dsv41_sample_table(state);
    const uint32_t windows_addr = (free_addr + 63u) & ~63u, lanes_addr = windows_addr + TT_DSV41_SAMPLE_WINDOWS_BYTES;
    const uint32_t output_addr = lanes_addr + rows * 64u,
                   table_addr = output_addr + rows * uint32_t(sizeof(TtDsv41Sample)),
                   cycles_addr = table_addr + rows * uint32_t(sizeof(TtDsv41HeadRow));
    if (cycles_addr + 8u > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("head sample: the regions pass the end of L1");
    }
    write_tile_bytes(api, chip, coord, table_addr, table.data(), table.size() * sizeof(TtDsv41HeadRow));
    std::array<uint32_t, 4> cycles;
    for (const auto &[i, passes, probe] : {std::array{0u, 1u, 0u}, {1u, 4u, 0u}, {2u, 1u, 1u}}) {
        const TtDsv41SampleJob job{ep32_nonce(),
                                   0,
                                   TT_EP32_KIND_DSV41_SAMPLE,
                                   rows,
                                   tiles,
                                   passes,
                                   probe,
                                   first_token,
                                   logits_addr,
                                   table_addr,
                                   windows_addr,
                                   lanes_addr,
                                   output_addr,
                                   cycles_addr,
                                   0u};
        std::vector<TtDsv41Sample> got(rows);
        write_tile_bytes(api, chip, coord, output_addr, got.data(), got.size() * sizeof(TtDsv41Sample));
        (void)run_ep32_job(api, chip, coord, mhz, job, "head sample");
        read_tile_bytes(api, chip, coord, cycles_addr, &cycles[i], sizeof(uint32_t));
        read_tile_bytes(api, chip, coord, cycles_addr + 4u, &cycles[3], sizeof(uint32_t));
        if (probe) {
            continue;
        }
        read_tile_bytes(api, chip, coord, output_addr, got.data(), got.size() * sizeof(TtDsv41Sample));
        for (uint32_t r = 0; r < rows; ++r) {
            const TtDsv41Sample want = dsv41_sample_best(tiles * 16u, first_token, state[r], [&](uint32_t t) {
                return logits[(t / 16u * rows + r) * 16u + t % 16u];
            });
            if (got[r].value != want.value || got[r].token != want.token) {
                char text[160];
                std::snprintf(text, sizeof(text),
                              "head sample: %u rows, %u pass(es), row %u is token %u at %08x, the proxy's %u at %08x",
                              rows, passes, r, got[r].token, got[r].value, want.token, want.value);
                throw std::runtime_error(text);
            }
        }
    }
    return cycles;
}

// The sampling filters' test pass on one core of `chip` (TtDsv41SampleJob with a round_addr) over the logits
// [tile][row][16] at `logits_addr` of the worker's L1 (`logits` their bits), its own regions from `free_addr`. The
// rows' rounds are made here: the row's top the member's greatest logit, or 2 above it as where another member
// holds the row's; the candidate below every logit, the member's greatest itself (nothing above), or a token's of the
// member's; every seventh row from 3 a step's round 0's, read greedy under a top over every logit. Every row's part
// against dsv41_filter_member_part, after one pass and after four. Returns the cycles of a pass alone and of the four;
// `partial` takes the weights that are neither 0 nor the top's own.
static std::array<uint32_t, 2> dsv41_filter_run(TtSimApi &api, size_t chip, uint32_t coord, double mhz, uint32_t rows,
                                                uint32_t tiles, uint32_t first_token,
                                                const std::vector<uint32_t> &logits, uint32_t logits_addr,
                                                uint32_t free_addr, const std::vector<Dsv41SampleRow> &state,
                                                size_t &partial) {
    const uint32_t tokens = tiles * 16u;
    const auto logit = [&](uint32_t r, uint32_t t) { return logits[(t / 16u * rows + r) * 16u + t % 16u]; };
    const std::vector<TtDsv41HeadRow> table = dsv41_sample_table(state);
    std::vector<TtDsv41FilterRow> round(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t greatest = dsv41_logits_top(tokens, first_token, [&](uint32_t t) { return logit(r, t); }).value;
        const uint32_t top = r % 3u == 1u ? std::bit_cast<uint32_t>(std::bit_cast<float>(greatest) + 2.0f) : greatest;
        const uint32_t candidate = r % 5u == 0u   ? TT_DSV41_FILTER_BELOW
                                   : r % 5u == 1u ? greatest
                                                  : logit(r, (37u * r + 90u * (r % 5u)) % tokens);
        round[r] = r % 7u == 3u ? dsv41_filter_round_row(0u, false, 0u, 0u)
                                : TtDsv41FilterRow{candidate, top, dsv41_sample_rtau(state[r].tau), 0u};
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t weight = dsv41_weight_proxy(logit(r, t), round[r].top, round[r].rtau);
            partial += weight != 0u && weight != 1u << dsv41_filter_weight_bits;
        }
    }
    const uint32_t windows_addr = (free_addr + 63u) & ~63u, lanes_addr = windows_addr + TT_DSV41_FILTER_WINDOWS_BYTES;
    const uint32_t output_addr = lanes_addr + TT_DSV41_FILTER_LANES_BYTES,
                   table_addr = output_addr + rows * uint32_t(sizeof(TtDsv41FilterPart)),
                   round_addr = table_addr + rows * uint32_t(sizeof(TtDsv41HeadRow)),
                   cycles_addr = round_addr + rows * uint32_t(sizeof(TtDsv41FilterRow));
    if (cycles_addr + 8u > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("head filter: the regions pass the end of L1");
    }
    write_tile_bytes(api, chip, coord, table_addr, table.data(), table.size() * sizeof(TtDsv41HeadRow));
    write_tile_bytes(api, chip, coord, round_addr, round.data(), round.size() * sizeof(TtDsv41FilterRow));
    std::array<uint32_t, 2> cycles;
    for (const auto &[i, passes] : {std::array{0u, 1u}, {1u, 4u}}) {
        const TtDsv41SampleJob job{ep32_nonce(),
                                   0,
                                   TT_EP32_KIND_DSV41_SAMPLE,
                                   rows,
                                   tiles,
                                   passes,
                                   0u,
                                   first_token,
                                   logits_addr,
                                   table_addr,
                                   windows_addr,
                                   lanes_addr,
                                   output_addr,
                                   cycles_addr,
                                   round_addr};
        std::vector<TtDsv41FilterPart> got(rows);
        write_tile_bytes(api, chip, coord, output_addr, got.data(), got.size() * sizeof(TtDsv41FilterPart));
        (void)run_ep32_job(api, chip, coord, mhz, job, "head filter");
        read_tile_bytes(api, chip, coord, cycles_addr, &cycles[i], sizeof(uint32_t));
        read_tile_bytes(api, chip, coord, output_addr, got.data(), got.size() * sizeof(TtDsv41FilterPart));
        for (uint32_t r = 0; r < rows; ++r) {
            const TtDsv41FilterPart want =
                dsv41_filter_member_part(tokens, first_token, dsv41_filter_read_row(round[r], state[r]), round[r].rtau,
                                         round[r].top, round[r].candidate, [&](uint32_t t) { return logit(r, t); });
            if (std::memcmp(&got[r], &want, sizeof(want)) != 0) {
                char text[400];
                std::snprintf(text, sizeof(text),
                              "head filter: %u rows, %u pass(es), row %u against %08x under a top of %08x at rtau "
                              "%08x: %u above of mass %llu in a whole of %llu, the best above token %u at %08x of "
                              "logit %08x; the proxy's %u, %llu, %llu, %u, %08x, %08x",
                              rows, passes, r, round[r].candidate, round[r].top, round[r].rtau, got[r].above,
                              (unsigned long long)got[r].mass, (unsigned long long)got[r].whole, got[r].next.token,
                              got[r].next.value, got[r].next_logit, want.above, (unsigned long long)want.mass,
                              (unsigned long long)want.whole, want.next.token, want.next.value, want.next_logit);
                throw std::runtime_error(text);
            }
        }
    }
    return cycles;
}

// Rows of mixed temperatures (every fourth greedy), scales and keys.
static std::vector<Dsv41SampleRow> dsv41_sample_rows(std::mt19937 &random, uint32_t rows) {
    std::vector<Dsv41SampleRow> state(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const float temperature = r % 4u == 0u ? 0.0f : 0.25f * float(1u + random() % 8u);
        const uint64_t seed = uint64_t(random()) << 32 | random();
        state[r] = dsv41_sample_row(temperature, 0.5f + float(random() % 1024u) / 512.0f, seed, random() % 1048576u);
    }
    return state;
}

// The head's sampling epilogue on one core of `chip`: on the matmul's logits of head bench cases (the
// logits job run first, the epilogue on what it left in L1), then on logits with equal maxima in a row (all equal,
// and pairs across lanes and tiles), sampled and greedy. After each, the sampling filters' test pass on the same
// logits and rows (dsv41_filter_run), and last on logits a grid of halvings under their row's top.
void dsv41_sample_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t first_token = 71104u;
    const uint32_t coord = chip_workers(api, chip).front().coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    std::mt19937 random(1012u);
    hold_ep32_worker(api, chip, coord);
    const auto report = [&](const char *what, uint32_t tiles, uint32_t rows, const std::array<uint32_t, 4> &cycles) {
        const double logits = tiles * rows * 16.0;
        std::printf("head sample, %u tiles of %s, %3u rows: %.0f logits, a pass alone %u cycles (%.2f us at %.0f MHz, "
                    "%.3f cycles a logit), back to back %.0f (%.3f a logit); the laying and read back alone %u (%.3f "
                    "a logit), a window's laying %u; bit-exact\n",
                    tiles, what, rows, logits, cycles[0], cycles[0] / mhz, mhz, cycles[0] / logits, cycles[1] / 4.0,
                    cycles[1] / 4.0 / logits, cycles[2], cycles[2] / logits, cycles[3]);
    };
    const auto tested = [&](const char *what, uint32_t tiles, uint32_t rows, const std::vector<uint32_t> &logits,
                            uint32_t logits_addr, uint32_t free_addr, const std::vector<Dsv41SampleRow> &state) {
        size_t partial = 0;
        const std::array<uint32_t, 2> cycles = dsv41_filter_run(api, chip, coord, mhz, rows, tiles, first_token, logits,
                                                                logits_addr, free_addr, state, partial);
        const double count = tiles * rows * 16.0;
        std::printf("head filter, %u tiles of %s, %3u rows: a test pass alone %u cycles (%.2f us at %.0f MHz, %.3f "
                    "cycles a logit), back to back %.0f (%.3f a logit); every row's part (count, mass, whole, the "
                    "best above and its logit) bit-exact with the proxy, %zu of the %.0f weights neither 0 nor the "
                    "top's own\n",
                    tiles, what, rows, cycles[0], cycles[0] / mhz, mhz, cycles[0] / count, cycles[1] / 4.0,
                    cycles[1] / 4.0 / count, partial, count);
    };
    for (const auto &[tiles, format, rows] : {std::array{9u, TT_EP32_WEIGHTS_BF16, 16u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 32u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 64u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 128u},
                                              {9u, TT_EP32_WEIGHTS_BF16, 256u},
                                              {9u, TT_EP32_WEIGHTS_BFP8, 48u},
                                              {8u, TT_EP32_WEIGHTS_BFP8, 192u},
                                              {8u, TT_EP32_WEIGHTS_BF16, 256u}}) {
        const Dsv41Logits l = dsv41_logits_random(random, rows, tiles, format, 5u, rows > 128u ? 2u : 3u);
        const Dsv41LogitsPlace at = dsv41_logits_place(api, chip, coord, l);
        (void)run_ep32_job(api, chip, coord, mhz, dsv41_logits_job(l, at, 1u), "head logits");
        const char *what = format == TT_EP32_WEIGHTS_BF16 ? "the matmul's BF16 logits" : "the matmul's BFP8 logits";
        const std::vector<uint32_t> logits = dsv41_logits_expected(l);
        const std::vector<Dsv41SampleRow> state = dsv41_sample_rows(random, rows);
        report(
            what, tiles, rows,
            dsv41_sample_run(api, chip, coord, mhz, rows, tiles, first_token, logits, at.output_addr, at.end, state));
        tested(what, tiles, rows, logits, at.output_addr, at.end, state);
    }
    for (const auto &[tiles, rows] : {std::array{9u, 32u}, {12u, 16u}}) {
        std::vector<uint32_t> logits(tiles * rows * 16u);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t high = std::bit_cast<uint32_t>(1.5f + float(r));
            for (uint32_t t = 0; t < tiles * 16u; ++t) {
                const bool top =
                    r % 3u == 0u || t == (7u * r + 3u) % (tiles * 16u) || t == (37u * r + 90u) % (tiles * 16u);
                logits[(t / 16u * rows + r) * 16u + t % 16u] =
                    top ? high : std::bit_cast<uint32_t>(-2.0f + float(t % 5u));
            }
        }
        write_tile_bytes(api, chip, coord, TT_EP32_INPUT_ADDR, logits.data(), logits.size() * 4u);
        const uint32_t free_addr = TT_EP32_INPUT_ADDR + uint32_t(logits.size()) * 4u;
        const std::vector<Dsv41SampleRow> state = dsv41_sample_rows(random, rows);
        report("logits with equal maxima", tiles, rows,
               dsv41_sample_run(api, chip, coord, mhz, rows, tiles, first_token, logits, TT_EP32_INPUT_ADDR, free_addr,
                                state));
        tested("logits with equal maxima", tiles, rows, logits, TT_EP32_INPUT_ADDR, free_addr, state);
    }
    // A row's logits from its top down in steps of an eighth of a halving at the row's rtau, every seventh token's
    // the token's before it: weights at every whole part from 0 to past 24, and ties.
    for (const auto &[tiles, rows] : {std::array{9u, 64u}, {12u, 16u}}) {
        const std::vector<Dsv41SampleRow> state = dsv41_sample_rows(random, rows);
        std::vector<uint32_t> logits(tiles * rows * 16u);
        for (uint32_t r = 0; r < rows; ++r) {
            const float tau = state[r].tau ? std::bit_cast<float>(state[r].tau) : 1.0f;
            for (uint32_t t = 0; t < tiles * 16u; ++t) {
                const uint32_t step = (t - (t % 7u == 6u ? 1u : 0u)) * 37u % (tiles * 16u);
                logits[(t / 16u * rows + r) * 16u + t % 16u] =
                    std::bit_cast<uint32_t>(float(r) - 0.125f * float(step) * tau);
            }
        }
        write_tile_bytes(api, chip, coord, TT_EP32_INPUT_ADDR, logits.data(), logits.size() * 4u);
        tested("logits a grid of halvings", tiles, rows, logits, TT_EP32_INPUT_ADDR,
               TT_EP32_INPUT_ADDR + uint32_t(logits.size()) * 4u, state);
    }
}

static_assert(dsv41_noise_key(1u, 0u).k0 == 0x025CC1u && dsv41_noise_key(1u, 0u).k1 == 0x5BD913u &&
              dsv41_noise_bits(dsv41_noise_key(1u, 0u), 0u) == 0x0ADBE0u && dsv41_noise_key(0u, 1u).k0 == 0x3965F4u &&
              dsv41_noise_key(0u, 1u).k1 == 0x7CD543u && dsv41_noise_bits(dsv41_noise_key(0u, 1u), 0u) == 0x51558Au &&
              dsv41_noise_bits(dsv41_noise_key(0u, 0u), 1u) == 0x75C776u &&
              dsv41_noise_key(0x0123456789ABCDEFull, 95000u).k0 == 0x017292u &&
              dsv41_noise_key(0x0123456789ABCDEFull, 95000u).k1 == 0x57FDEFu &&
              dsv41_noise_bits(dsv41_noise_key(0x0123456789ABCDEFull, 95000u), 129279u) == 0x538F7Du &&
              dsv41_noise_bits(dsv41_noise_key(42u, 1048575u), 65536u) == 0x64ECACu);

// The noise proxy against -log2(-log2(uniform)) in double precision: the uniform's ends (2^-24 and 1 - 2^-24, so no
// log of 0 or of 1), the noise never rising with the uniform's bits, and within 6e-4 of the exact value in natural
// units (ln 2 G) over every 61st of the 2^23 bits and the 4,096 at each end.
static void dsv41_noise_test() {
    const auto exact = [](uint32_t bits) { return 126.0 + std::log2(-std::log2((2.0 * bits + 1.0) / 16777216.0)); };
    double worst = 0.0;
    float before = std::numeric_limits<float>::infinity();
    for (uint32_t bits = 0; bits < 1u << 23; bits += bits < 4096u || bits >= (1u << 23) - 4097u ? 1u : 61u) {
        const float noise = std::bit_cast<float>(dsv41_noise_proxy(bits));
        if (!(noise <= before)) {
            throw std::runtime_error("head test: the noise rises at bits " + std::to_string(bits));
        }
        before = noise;
        worst = std::max(worst, std::fabs(double(noise) - exact(bits)) * M_LN2);
    }
    const float low = std::bit_cast<float>(dsv41_noise_proxy(0u)),
                high = std::bit_cast<float>(dsv41_noise_proxy(0x7FFFFFu));
    if (worst > 6e-4 || std::fabs(low - exact(0u)) > 1e-3 || std::fabs(high - exact(0x7FFFFFu)) > 1e-3) {
        throw std::runtime_error("head test: the noise is " + std::to_string(worst) + " from -ln(-ln(uniform)), " +
                                 std::to_string(low) + " and " + std::to_string(high) + " at the uniform's ends");
    }
    std::printf("dsv41 head test: the noise within %.2e of -ln(-ln(uniform)), %.4f at uniform 2^-24 and %.4f at 1 - "
                "2^-24 (126 + log2(-log2))\n",
                worst, low, high);
}

// The sampling proxy's distribution through a user's state (TtDsv41HeadUser) and its greedy rows. 16 tokens whose
// logits under a norm scale s are fixed (the kernel's are theirs / s, as the head's are before a row's scale), 2^17
// draws: over users' seeds at T 0.8 and s 1, and over one user's rows as its position advances 4 rows a step at T
// 1.25 and s 0.005, the size of the synthetic end's. The chi-square of the sampled tokens' counts against
// softmax(logits / T) under 44.3 (15 degrees of freedom, 1e-4 exceeds it by chance) and every frequency within 4
// standard deviations. A row's tau within 1e-6 of ln 2 max(T, the floor) / s over scales 2^-12 to 2^12, and row j of
// a user at position p with the tau and key of row 0 at p + j: what a drafter's turn shares with its verify row. A
// greedy user's row returns the greatest logit unchanged, the lowest token among equals.
static void dsv41_sample_test() {
    constexpr uint32_t tokens = 16, first = 50000, draws = 1u << 17, user_rows = 4;
    constexpr float logits[tokens] = {1.5f,  0.25f, -0.5f, 2.0f,  0.0f,  1.0f,   -3.0f, 0.75f,
                                      -1.0f, 2.0f,  0.5f,  -2.0f, 1.25f, -0.25f, 1.75f, -1.5f};
    std::array<uint32_t, tokens> raw;
    const auto logit = [&](uint32_t i) { return raw[i]; };
    const auto best = [&](const TtDsv41HeadRow &row) {
        return dsv41_sample_best(tokens, first, {row.tau, {row.k0, row.k1}}, logit);
    };
    for (const auto &[temperature, scale, over_seeds] : {std::tuple{0.8f, 1.0f, true}, {1.25f, 0.005f, false}}) {
        const uint32_t t = std::bit_cast<uint32_t>(temperature), s = std::bit_cast<uint32_t>(scale);
        for (uint32_t i = 0; i < tokens; ++i) {
            raw[i] = std::bit_cast<uint32_t>(logits[i] / scale);
        }
        std::array<uint32_t, tokens> counts{};
        for (uint32_t i = 0; i < draws; ++i) {
            const TtDsv41HeadRow row = over_seeds
                                           ? dsv41_head_user_row({t, 6u, i}, 0u, s)
                                           : dsv41_head_user_row({t, i - i % user_rows, 1234u}, i % user_rows, s);
            ++counts[best(row).token - first];
        }
        const auto weight = [&](uint32_t i) {
            return std::exp(double(std::bit_cast<float>(raw[i])) * double(scale) / temperature);
        };
        double total = 0.0, chi = 0.0, deviation = 0.0;
        for (uint32_t i = 0; i < tokens; ++i) {
            total += weight(i);
        }
        for (uint32_t i = 0; i < tokens; ++i) {
            const double p = weight(i) / total, expected = p * draws;
            chi += (counts[i] - expected) * (counts[i] - expected) / expected;
            deviation = std::max(deviation, std::fabs(counts[i] - expected) / std::sqrt(expected * (1.0 - p)));
        }
        if (chi > 44.3 || deviation > 4.0) {
            throw std::runtime_error("head test: sampling at T " + std::to_string(temperature) +
                                     " is not softmax: chi-square " + std::to_string(chi) + ", worst frequency " +
                                     std::to_string(deviation) + " sigma");
        }
        std::printf("dsv41 head test: %u draws over %s at T %.2f and norm scale %.3f against softmax(scale logits / "
                    "T): chi-square %.1f of 15 degrees, worst frequency %.2f sigma\n",
                    draws, over_seeds ? "users' seeds" : "a user's rows and positions", temperature, scale, chi,
                    deviation);
    }
    double worst = 0.0;
    for (int e = -12; e <= 12; ++e) {
        for (const float temperature : {0.5f * TT_DSV41_SAMPLE_MIN_TEMPERATURE, 0.7f, 1.0f, 2.0f}) {
            for (const float mantissa : {1.0f, 1.3f, 1.999f}) {
                const float scale = std::ldexp(mantissa, e);
                const double floored = std::max(temperature, TT_DSV41_SAMPLE_MIN_TEMPERATURE);
                const double tau = std::bit_cast<float>(dsv41_sample_tau(temperature, scale));
                worst = std::max(worst, std::fabs(tau * double(scale) / (M_LN2 * floored) - 1.0));
            }
        }
    }
    if (worst > 1e-6 || dsv41_sample_tau(0.0f, 0.005f) != 0u) {
        throw std::runtime_error("head test: a row's tau is " + std::to_string(worst) +
                                 " (relative) from ln 2 max(T, the floor) / scale, or a greedy row's is not 0");
    }
    const uint32_t s = std::bit_cast<uint32_t>(0.005f);
    for (uint32_t i = 0; i < 64u * TT_DSV41_COMMIT_TOKENS; ++i) {
        const uint32_t j = i % TT_DSV41_COMMIT_TOKENS;
        const TtDsv41HeadUser user{std::bit_cast<uint32_t>(0.25f * float(1u + i % 8u)), 16411u * i, 77u + i};
        const TtDsv41HeadRow row = dsv41_head_user_row(user, j, s),
                             ahead = dsv41_head_user_row({user.temperature, user.position + j, user.seed}, 0u, s);
        if (row.tau != ahead.tau || row.k0 != ahead.k0 || row.k1 != ahead.k1) {
            throw std::runtime_error("head test: row " + std::to_string(j) + " of a user at position " +
                                     std::to_string(user.position) + " does not draw row 0's noise at position " +
                                     std::to_string(user.position + j));
        }
    }
    std::printf("dsv41 head test: a row's tau within %.1e of ln 2 max(T, %.0e) / scale; row j of a user draws the "
                "noise of row 0 at j positions on\n",
                worst, double(TT_DSV41_SAMPLE_MIN_TEMPERATURE));
    for (uint32_t i = 0; i < tokens; ++i) {
        raw[i] = std::bit_cast<uint32_t>(logits[i]);
    }
    for (uint32_t i = 0; i < 64u; ++i) {
        const TtDsv41Sample top = best(dsv41_head_user_row({0u, i, i}, i % user_rows, s));
        if (top.token != first + 3u || top.value != logit(3u)) {
            throw std::runtime_error("head test: a greedy row's best is token " + std::to_string(top.token));
        }
    }
    std::printf("dsv41 head test: greedy rows return the greatest logit, the lowest token among equals\n");
}

// A row's edits through the sampling proxy, on a member's 144 tokens whose logits under a norm scale s are fixed
// (the kernel's are theirs / s), one of them 50 over every other and one 50 under: at T 2.0, the highest a request
// takes, over 4,096 seeds at each scale of 2^-12, 0.005 (the synthetic end's), 1 and 2^12, and on a greedy row. The
// row with no edit takes the greatest token at most seeds, so its ban is no empty check. Banned, that token is never
// the row's best, and where the row took another token its best does not move. The least token forced is the best
// at every seed, at the force's own value, with the ban beside it too. The greatest logit (dsv41_logits_top) moves
// the same way. Edits of tokens the member does not hold change no best.
static void dsv41_edit_test() {
    constexpr uint32_t tokens = 144, first = 71104, seeds = 4096, great = 37, least = 101;
    std::mt19937 random(1013u);
    std::array<float, tokens> logits;
    for (float &logit : logits) {
        logit = float(random() % 4096u) / 128.0f - 16.0f;
    }
    logits[great] = 66.0f;
    logits[least] = -66.0f;
    std::array<uint32_t, tokens> raw;
    const Dsv41RowEdits none{}, ban = dsv41_row_edits({first + great, std::nullopt, std::nullopt}),
                                force = dsv41_row_edits({std::nullopt, first + least, std::nullopt}),
                                both = dsv41_row_edits({first + great, first + least, std::nullopt}),
                                away = dsv41_row_edits({first + tokens, first - 1u, std::nullopt});
    const auto best = [&](const TtDsv41HeadRow &row, const Dsv41RowEdits &edits) {
        return dsv41_sample_best(tokens, first, {row.tau, {row.k0, row.k1}},
                                 [&](uint32_t i) { return dsv41_edited_logit(edits, first + i, raw[i]); });
    };
    const auto same = [](TtDsv41Sample a, TtDsv41Sample b) { return a.value == b.value && a.token == b.token; };
    const auto fail = [](const char *what, float scale, uint32_t seed) {
        throw std::runtime_error(std::string("head test: a row's edits: ") + what + " at scale " +
                                 std::to_string(scale) + ", seed " + std::to_string(seed));
    };
    size_t took_great = 0, rows = 0;
    for (const float scale : {0x1p-12f, 0.005f, 1.0f, 0x1p12f}) {
        for (uint32_t i = 0; i < tokens; ++i) {
            raw[i] = std::bit_cast<uint32_t>(logits[i] / scale);
        }
        for (uint32_t seed = 0; seed <= seeds; ++seed) {
            // The last row of a scale is greedy.
            const uint32_t temperature = std::bit_cast<uint32_t>(seed == seeds ? 0.0f : 2.0f);
            const TtDsv41HeadRow row = dsv41_head_user_row({temperature, 16411u * seed, 77u + seed}, seed % 4u,
                                                           std::bit_cast<uint32_t>(scale));
            const TtDsv41Sample plain = best(row, none), banned = best(row, ban), forced = best(row, force);
            took_great += plain.token == first + great;
            ++rows;
            if (seed == seeds && plain.token != first + great) {
                fail("a greedy row with no edit does not take its greatest logit", scale, seed);
            }
            if (banned.token == first + great || (plain.token != first + great && !same(banned, plain))) {
                fail("a banned token is the row's best, or its ban moves another token's best", scale, seed);
            }
            if (!same(forced, {dsv41_edit_force, first + least}) || !same(best(row, both), forced)) {
                fail("a forced token is not the row's best at the force's value, alone or beside a ban", scale, seed);
            }
            if (!same(best(row, away), plain)) {
                fail("edits of tokens the member does not hold move its best", scale, seed);
            }
        }
        const auto top = [&](const Dsv41RowEdits &edits) {
            return dsv41_logits_top(tokens, first,
                                    [&](uint32_t i) { return dsv41_edited_logit(edits, first + i, raw[i]); });
        };
        if (top(none).token != first + great || top(ban).token == first + great ||
            !same(top(both), {dsv41_edit_force, first + least}) || !same(top(away), top(none))) {
            fail("the greatest logit under a row's edits", scale, seeds);
        }
        // A near tie's entry: a token a quarter of a logit under the greatest is a greedy row's best under a gap of
        // a half, at its logit raised by the gap over the scale, and is not under a gap of an eighth.
        constexpr uint32_t close = 5;
        raw[close] = std::bit_cast<uint32_t>((logits[great] - 0.25f) / scale);
        const auto drafted = [&](float gap) {
            return Dsv41RowEdits{1u, {{{std::bit_cast<uint32_t>(gap / scale), TT_DSV41_EDIT_NEAR | (first + close)}}}};
        };
        const TtDsv41HeadRow greedy = dsv41_head_user_row({0u, 0u, 0u}, 0u, std::bit_cast<uint32_t>(scale));
        const uint32_t raised =
            std::bit_cast<uint32_t>(rv32f_add_value(std::bit_cast<float>(raw[close]), 0.5f / scale));
        if (!same(best(greedy, drafted(0.5f)), {raised, first + close}) ||
            best(greedy, drafted(0.125f)).token != first + great || dsv41_edits_stored(drafted(0.5f)).count != 0u ||
            !dsv41_edits_near_tile(drafted(0.5f), first) ||
            dsv41_edits_near_tile(drafted(0.5f), first + TT_MVMUL_TILE_DIM)) {
            fail("a near tie's entry does not raise its token's logit by its value, alone", scale, seeds);
        }
    }
    if (took_great * 2u < rows) {
        throw std::runtime_error("head test: a row's edits: the rows with no edit took the token the test bans at " +
                                 std::to_string(took_great) + " of " + std::to_string(rows) + " rows only");
    }
    std::printf("dsv41 head test: a row's edits at T 2.0 over %u seeds a scale of 2^-12, 0.005, 1 and 2^12, and "
                "greedy: a forced token is every row's best at %08x, a banned one no row's (%zu of %zu rows with no "
                "edit took it), and a ban moves no other token's best\n",
                seeds, dsv41_edit_force, took_great, rows);
}

// Round 1's noised value of a row's token for the reference (Dsv41FilterRow::noised): the kernel's own, the context
// the row's sampling state.
static uint32_t dsv41_filter_noised(const void *context, uint32_t token, uint32_t logit) {
    return dsv41_sample_value(logit, *(const Dsv41SampleRow *)context, token);
}

// The sampling filters' test rounds as the device makes them, against the reference. The weight
// (dsv41_weight_proxy) is dsv41_filter_weight's word on made operands and at the halvings' ends. Then made rows, a
// row's logits over a norm scale as a head's are, its tau and rtau the holder's: its tokens dealt to members of 1
// to 9 tiles, round 1's candidate and the row's top merged from the members' as the tree does, each test round's
// part summed from the members' in a shuffled order, the rounds driven as the owner drives them
// (dsv41_filter_rounds) on the request line's cut words. Equal to dsv41_filter_pick on the same row: the token, the
// candidates and their logits, whether the row fell, the top and its token, each tested candidate's count, and with
// the mass test on its mass and the whole. Rows of the vocabulary's size among them, the first at temperature 0.6
// with top_p 0.95 and top_k 40.
static void dsv41_filter_test() {
    constexpr uint32_t sign = 0x80000000u, one = 0x3F800000u;
    std::mt19937 random(1021u);
    const auto draw = [&](uint32_t count) { return uint32_t(random() % count); };
    const auto bits = [](float value) { return std::bit_cast<uint32_t>(value); };
    const auto same_weight = [](uint32_t logit, uint32_t top, uint32_t rtau) {
        const uint32_t got = dsv41_weight_proxy(logit, top, rtau), want = dsv41_filter_weight(logit, top, rtau);
        if (got != want) {
            char text[200];
            std::snprintf(text, sizeof(text),
                          "head test: the kernel's weight of logit %08x under a top of %08x at rtau %08x is %u, the "
                          "reference's %u",
                          logit, top, rtau, got, want);
            throw std::runtime_error(text);
        }
    };
    // At an rtau of 1 under a top of 0 the halvings are the logit's magnitude: 0, the least normal, either side of
    // 1, 2 and 24, and past every shift.
    const uint32_t ends[] = {0u,          0x00800000u, 0x358637BDu, 0x3F7FFFFEu, 0x3F7FFFFFu, one,
                             0x3F800001u, 0x3FFFFFFFu, 0x40000000u, 0x41B80000u, 0x41BFFFFFu, 0x41C00000u,
                             0x41C00001u, 0x42000000u, 0x4B800000u, 0x7149F2CAu, 0x7F800000u};
    for (const uint32_t y : ends) {
        same_weight(y ^ sign, 0u, one);
    }
    constexpr uint32_t weights = 1u << 18;
    for (uint32_t i = 0; i < weights; ++i) {
        const float temperature = i % 16u == 0u ? 1e-5f : 0.03125f * float(1u + draw(64u));
        const float scale = std::ldexp(1.0f + float(draw(4096u)) / 4096.0f, int(draw(17u)) - 8);
        const uint32_t rtau = dsv41_sample_rtau(dsv41_sample_tau(temperature, scale));
        const float top = (float(draw(8192u)) / 128.0f - 16.0f) / scale;
        // Up to 26 halvings under the top, one in four within a halving of it.
        const float halvings = float(draw(1u << 20)) / float(1u << 20) * (i % 4u == 0u ? 1.0f : 26.0f);
        same_weight(bits(top - halvings / std::bit_cast<float>(rtau)), bits(top), rtau);
    }
    std::printf("dsv41 head test: the test kernel's weight is the reference's word on %u made operands and at %zu "
                "ends of the halvings\n",
                weights, std::size(ends));

    struct Reach {
        size_t rows = 0, plain = 0, greedy = 0, second = 0, third = 0, fell = 0, massed = 0, parts = 0;
    } reach;
    const auto row_test = [&](uint32_t tokens, float temperature, uint32_t top_k, float top_p) {
        const float scale = std::ldexp(1.0f + float(draw(1024u)) / 1024.0f, int(draw(9u)) - 6);
        const Dsv41SampleRow row =
            dsv41_sample_row(temperature, scale, uint64_t(random()) << 32 | random(), uint32_t(random()));
        const uint32_t rtau = dsv41_sample_rtau(row.tau);
        // About 4 tokens within 2 of the top and 32 within 10, the others 10 to 40 under, on a grid that ties.
        std::vector<uint32_t> logits(tokens);
        for (uint32_t &logit : logits) {
            const uint32_t near = draw(tokens);
            const uint32_t steps = near < 4u ? draw(17u) : near < 36u ? draw(81u) : 80u + draw(241u);
            logit = bits(-0.125f * float(steps) / scale);
        }
        // The members' shares: runs of 1 to 9 tiles.
        std::vector<std::array<uint32_t, 2>> members;
        for (uint32_t first = 0; first < tokens;) {
            const uint32_t count = std::min(tokens - first, 16u * (1u + draw(9u)));
            members.push_back({first, count});
            first += count;
        }
        TtDsv41Sample first = dsv41_sample_none, top = dsv41_sample_none;
        for (const auto &[at, count] : members) {
            const auto logit = [&, at = at](uint32_t i) { return logits[at + i]; };
            const TtDsv41Sample best = dsv41_sample_best(count, at, row, logit);
            const TtDsv41Sample greatest = dsv41_logits_top(count, at, logit);
            first = dsv41_sample_better(best, first) ? best : first;
            top = dsv41_sample_better(greatest, top) ? greatest : top;
        }
        const Dsv41RequestCut cut = dsv41_request_cut(top_k, top_p);
        const Dsv41FilterRounds rounds = dsv41_filter_rounds(
            first, logits[first.token], top.token, cut, tokens, row.tau == 0u, [&](uint32_t candidate) {
                std::vector<TtDsv41FilterPart> parts;
                for (const auto &[at, count] : members) {
                    parts.push_back(dsv41_filter_member_part(count, at, row, rtau, top.value, candidate,
                                                             [&, at = at](uint32_t i) { return logits[at + i]; }));
                }
                std::shuffle(parts.begin(), parts.end(), random);
                TtDsv41FilterPart sum = dsv41_filter_part_none;
                for (const TtDsv41FilterPart &part : parts) {
                    dsv41_filter_part_add(sum, part);
                }
                reach.parts += parts.size();
                return sum;
            });
        const Dsv41FilterRow asked{logits.data(), tokens,      nullptr, {row.tau, rtau, 0u, 0u},
                                   top_k,         bits(top_p), nullptr, dsv41_filter_noised,
                                   &row};
        const Dsv41Filtered picked = dsv41_filter_pick(asked);
        const Dsv41FilterTests tests = dsv41_filter_tests(cut, tokens);
        const bool tested = row.tau != 0u && (tests.counted || tests.masses);
        bool same = picked.error == Dsv41FilterError::none && picked.token == rounds.token &&
                    picked.candidates == rounds.candidates && picked.fell == rounds.fell && picked.top == top.value &&
                    picked.top_token == top.token;
        for (uint32_t c = 0; same && c < rounds.candidates; ++c) {
            const bool massed = tested && tests.masses;
            same = picked.candidate[c].token == rounds.candidate[c].token &&
                   picked.candidate[c].logit == rounds.logit[c] &&
                   picked.candidate[c].above == (tested ? rounds.part[c].above : 0u) &&
                   picked.candidate[c].mass == (massed ? rounds.part[c].mass : 0u) &&
                   picked.whole == (massed ? rounds.part[c].whole : 0u);
        }
        if (!same) {
            char text[320];
            std::snprintf(text, sizeof(text),
                          "head test: a row of %u tokens at temperature %g, top_k %u and top_p %g: the device's rounds "
                          "give token %u of %u candidates (fell %d), the reference token %u of %u (fell %d)",
                          tokens, double(temperature), top_k, double(top_p), rounds.token, rounds.candidates,
                          rounds.fell, picked.token, picked.candidates, picked.fell);
            throw std::runtime_error(text);
        }
        ++reach.rows;
        reach.greedy += row.tau == 0u;
        reach.plain += row.tau != 0u && !tested;
        reach.second += rounds.candidates == 2u;
        reach.third += rounds.candidates == 3u && !rounds.fell;
        reach.fell += rounds.fell;
        reach.massed += tested && tests.masses;
        return rounds;
    };
    const Dsv41FilterRounds proof = row_test(TT_DSV41_VOCAB, 0.6f, 40u, 0.95f);
    (void)row_test(TT_DSV41_VOCAB, 1.0f, 0u, 0.01f);
    (void)row_test(TT_DSV41_VOCAB, 1.0f, 20u, 1.0f);
    (void)row_test(TT_DSV41_VOCAB, 0.0f, 40u, 0.95f);
    const float shares[] = {1.0f, 0.999f, 0.95f, 0.9f, 0.5f, 0.01f};
    for (uint32_t i = 0; i < 1500u; ++i) {
        const uint32_t tokens = 16u * (1u + draw(64u));
        const uint32_t counts[] = {0u, 1u, 2u, 5u, 20u, 40u, tokens, tokens + 7u};
        const float temperature = i % 8u == 0u ? 0.0f : i % 8u == 1u ? 0.6f : 0.25f * float(1u + draw(8u));
        (void)row_test(tokens, temperature, counts[draw(uint32_t(std::size(counts)))],
                       shares[draw(uint32_t(std::size(shares)))]);
    }
    if (reach.plain < 20u || reach.greedy < 100u || reach.second < 50u || reach.third < 20u || reach.fell < 20u ||
        reach.massed < 500u) {
        throw std::runtime_error(
            "head test: the filters' made rows do not reach every way out: " + std::to_string(reach.plain) +
            " with no test, " + std::to_string(reach.greedy) + " greedy, " + std::to_string(reach.second) +
            " second candidates, " + std::to_string(reach.third) + " third, " + std::to_string(reach.fell) + " fell");
    }
    std::printf("dsv41 head test: the filters' test rounds as the device makes them are the reference's pick on %zu "
                "made rows, 4 of them the vocabulary's %u tokens (%zu members' parts summed in a shuffled order): "
                "token, candidates, counts, masses, whole and top; %zu rows ran no test, %zu were greedy, %zu took a "
                "second candidate, %zu a third, %zu fell to their top, %zu ran the mass test; the row at "
                "temperature 0.6 with top_p 0.95 and top_k 40 took token %u as candidate %u%s\n",
                reach.rows, TT_DSV41_VOCAB, reach.parts, reach.plain, reach.greedy, reach.second, reach.third,
                reach.fell, reach.massed, proof.token, proof.candidates, proof.fell ? " and fell" : "");
}

static void dsv41_bench_sampling_test();
static void dsv41_request_digest_test();
static void dsv41_request_edits_test();
static void dsv41_accept_forced_test();

// tt-lab dsv41-head-bench --test: the head's proxy on the host. A member's logits of random operands in both formats
// against their exact sums of products: within 2^-12 of each sum's absolute terms (FP32 accumulations of products the
// two phases take exactly).
void dsv41_head_test() {
    std::mt19937 random(1011u);
    for (const auto &[tiles, format, rows] :
         {std::array{9u, TT_EP32_WEIGHTS_BF16, 16u}, {8u, TT_EP32_WEIGHTS_BFP8, 192u}}) {
        const Dsv41Logits l = dsv41_logits_random(random, rows, tiles, format, 5u, 2u);
        const uint32_t bank_tiles = dsv41_logits_bank_tiles(tiles);
        for (uint32_t i = 0; i < tiles * rows; i += 7u) {
            const uint32_t tile = i / rows, row = i % rows;
            const std::array<uint32_t, 16> got = dsv41_logits_expected(l, tile, row);
            for (uint32_t j = 0; j < 16u; ++j) {
                double sum = 0.0, terms = 0.0;
                for (uint32_t k = 0; k < TT_DSV41_DIM; ++k) {
                    const uint32_t part = k / TT_DSV41_SLICE, c = k % TT_DSV41_SLICE / 16u;
                    const double w = bf16_to_fp32(dsv41_logits_weight(
                        l, dsv41_logits_w_section(l, part, tile / bank_tiles), c, tile % bank_tiles, j, k % 16u));
                    const double x = bf16_to_fp32(dsv41_logits_x(l, dsv41_logits_x_part(l, part), row, c, k % 16u));
                    sum += w * x;
                    terms += std::fabs(w * x);
                }
                if (std::fabs(double(std::bit_cast<float>(got[j])) - sum) > terms / 4096.0) {
                    throw std::runtime_error("head test: tile " + std::to_string(tile) + " row " + std::to_string(row) +
                                             " logit " + std::to_string(j) + " is " +
                                             std::to_string(std::bit_cast<float>(got[j])) + ", the exact sum " +
                                             std::to_string(sum));
                }
            }
        }
    }
    std::printf("dsv41 head test: the logits proxy within 2^-12 of the exact sums' terms, BF16 and BFP8\n");
    dsv41_noise_test();
    dsv41_sample_test();
    dsv41_edit_test();
    dsv41_filter_test();
    dsv41_bench_sampling_test();
    dsv41_request_digest_test();
    dsv41_request_edits_test();
    dsv41_accept_forced_test();
}

// The head's layouts (--head-table): the DRAM channels and endpoints a member's sections are read through. A read's
// response runs along its endpoint's row and then down the reader's column (noc0_hops).
enum Dsv41HeadTable : uint32_t {
    // The strips' places by rows (dsv41_member_rows): a member's sections on one pair of channels through the endpoint
    // of its own row, but for the pair whose rows hold no member; a member of two places takes half from each.
    dsv41_head_table_strips,
    // An eighth of every member's sections a channel, each pair through its nearest endpoint up the member's column.
    dsv41_head_table_even,
    dsv41_head_tables,
};

// The places member `n` of the plan reads its sections from, an equal share of them each.
static std::vector<Dsv41RowPlace> dsv41_head_places(const Dsv41MoePlan &plan, uint32_t table, uint32_t n) {
    if (table == dsv41_head_table_strips) {
        const Dsv41MemberRows &rows = dsv41_rows_of(plan.team, plan.members[n].member);
        const bool two = rows.place[0].pair != rows.place[1].pair || rows.place[0].endpoint != rows.place[1].endpoint;
        return two ? std::vector{rows.place[0], rows.place[1]} : std::vector{rows.place[0]};
    }
    if (table != dsv41_head_table_even) {
        throw std::runtime_error("head layout: no table " + std::to_string(table));
    }
    // A worker's translated row is its physical one (chip_workers checks it).
    const uint32_t y = plan.members[n].coord >> 6;
    const auto up = [&](uint32_t pair, uint32_t e) {
        return (y + bh_noc_rows - dram_endpoint(pair, e).y) % bh_noc_rows;
    };
    std::vector<Dsv41RowPlace> places;
    for (uint32_t pair = 0; pair < TT_BH_DRAM_CHANNELS / 2u; ++pair) {
        uint32_t best = 0;
        for (uint32_t e = 1; e < TT_BH_DRAM_ENDPOINTS; ++e) {
            best = up(pair, e) < up(pair, best) ? e : best;
        }
        places.push_back({uint8_t(pair), uint8_t(best)});
    }
    return places;
}

// A chip's members' shares of the head (TtDsv41HeadMember, as the plan's members), and what the layout puts on the
// busiest vertical link of a column, in eighths of a member's stream.
struct Dsv41HeadLayout {
    std::vector<TtDsv41HeadMember> members;
    uint32_t link_eighths = 0;
};

// The chip's 1,010 tiles 8 or 9 a member, the 9s spread evenly along each row so the rows hold equal shares; each
// member's sections in lanes by `table`, a lane's back to back on its channel in the plan's order. Every channel must
// come out holding an eighth of the chip's units.
Dsv41HeadLayout dsv41_head_layout(const Dsv41MoePlan &plan, uint32_t table) {
    const uint32_t count = uint32_t(plan.members.size()), tiles = dsv41_dram_head_tiles;
    if (count == 0u || 8u * count > tiles || 9u * count < tiles) {
        throw std::runtime_error("head layout: " + std::to_string(count) + " members cannot share " +
                                 std::to_string(tiles) + " tiles 8 or 9 each");
    }
    const auto row = [&](uint32_t n) { return plan.members[n].coord >> 6; };
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return row(a) < row(b); });
    Dsv41HeadLayout layout;
    layout.members.resize(count);
    const uint32_t extra = tiles - 8u * count;
    for (uint32_t k = 0; k < count; ++k) {
        layout.members[order[k]].tiles = uint8_t(8u + (k + 1u) * extra / count - k * extra / count);
    }
    std::array<uint32_t, bh_dram_channels> next{};
    std::map<uint32_t, std::array<uint32_t, bh_noc_rows>> links;
    uint32_t first = 0;
    for (uint32_t n = 0; n < count; ++n) {
        TtDsv41HeadMember &m = layout.members[n];
        const std::vector<Dsv41RowPlace> places = dsv41_head_places(plan, table, n);
        const uint32_t v = uint32_t(places.size());
        m.first = uint16_t(first);
        m.lanes = uint8_t(2u * v);
        first += m.tiles;
        if (!dsv41_head_member_ok(m)) {
            throw std::runtime_error("head layout: member " + std::to_string(n) + "'s " + std::to_string(m.tiles) +
                                     " tiles do not go in " + std::to_string(m.lanes) + " lanes");
        }
        const uint32_t units =
            TT_DSV41_LOGITS_PARTS * dsv41_logits_banks(m.tiles) / m.lanes * dsv41_logits_bank_tiles(m.tiles);
        for (uint32_t j = 0; j < m.lanes; ++j) {
            const Dsv41RowPlace &place = places[(j + n) % v];
            const uint32_t channel = place.pair + TT_BH_DRAM_CHANNELS / 2u * ((j / v + n) % 2u);
            m.lane[j] = dsv41_head_lane(next[channel], channel, place.endpoint);
            next[channel] += units;
            for (uint32_t r = dram_endpoint(channel, place.endpoint).y; r != row(n); r = (r + 1u) % bh_noc_rows) {
                links[plan.members[n].coord & 63u][r] += 8u / m.lanes;
            }
        }
    }
    for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
        if (next[channel] != tiles) {
            throw std::runtime_error("head layout: table " + std::to_string(table) + " puts " +
                                     std::to_string(next[channel]) + " units on DRAM channel " +
                                     std::to_string(channel) + ", not its " + std::to_string(tiles));
        }
    }
    for (const auto &[x, column] : links) {
        layout.link_eighths = std::max(layout.link_eighths, *std::max_element(column.begin(), column.end()));
    }
    return layout;
}

// Section `section` of the share `m` of a chip whose tiles begin at the vocabulary's tile `tile`, as the synthetic
// head has it in `format`.
static std::vector<uint8_t> dsv41_head_section_bytes(const TtDsv41HeadMember &m, uint32_t format, uint32_t tile,
                                                     uint32_t section) {
    const uint32_t tiles = dsv41_logits_bank_tiles(m.tiles), banks = dsv41_logits_banks(m.tiles);
    std::vector<uint8_t> bytes(dsv41_logits_w_section_bytes(format, tiles));
    for (uint32_t w = 0; w < bytes.size() / 4u; ++w) {
        const uint32_t word =
            dsv41_head_synthetic_word(format, tiles, tile + m.first + section % banks * tiles, section / banks, w);
        std::memcpy(bytes.data() + 4u * w, &word, sizeof(word));
    }
    return bytes;
}

// Every section of the share `m` of a chip whose tiles begin at the vocabulary's tile `tile`, in the sections' order,
// as a load holds them (the loader's dsv41_vocabulary_extents): BF16 from a set's tiles (`tiles`: a tile's [part]
// [K chunk][vocabulary row][k], `parts` parts of `chunks` K chunks), a section [K chunk][bank tile][vocabulary row]
// [k].
std::vector<uint8_t> dsv41_vocabulary_set_bytes(const TtDsv41HeadMember &m, uint32_t tile, const Dsv41HeadTiles &tiles,
                                                uint32_t parts, uint32_t chunks) {
    constexpr uint32_t chunk_bytes = dsv41_logits_tile_bytes(TT_EP32_WEIGHTS_BF16);
    const uint32_t banks = dsv41_logits_banks(m.tiles), bank_tiles = dsv41_logits_bank_tiles(m.tiles);
    std::vector<std::vector<uint16_t>> held;
    for (uint32_t t = 0; t < m.tiles; ++t) {
        held.push_back(tiles(tile + m.first + t));
        if (held.back().size() * 2u != size_t(parts) * chunks * chunk_bytes) {
            throw std::runtime_error("dsv41 step: a vocabulary set holds " + std::to_string(held.back().size()) +
                                     " weights of vocabulary tile " + std::to_string(tile + m.first + t) + ", not " +
                                     std::to_string(parts) + " parts of " + std::to_string(chunks) + " K chunks");
        }
    }
    std::vector<uint8_t> bytes(size_t(parts) * m.tiles * chunks * chunk_bytes);
    for (uint32_t at = 0; at < parts * m.tiles * chunks; ++at) {
        const uint32_t part = at / (m.tiles * chunks), t = at / chunks % m.tiles, chunk = at % chunks;
        const size_t section = part * banks + t / bank_tiles;
        std::memcpy(&bytes[((section * chunks + chunk) * bank_tiles + t % bank_tiles) * chunk_bytes],
                    (const uint8_t *)held[t].data() + (part * chunks + chunk) * chunk_bytes, chunk_bytes);
    }
    return bytes;
}

// The head's (the set's tile [part][K chunk][vocabulary row][k]).
std::vector<uint8_t> dsv41_head_set_bytes(const TtDsv41HeadMember &m, uint32_t tile, const Dsv41HeadTiles &tiles) {
    return dsv41_vocabulary_set_bytes(m, tile, tiles, TT_DSV41_LOGITS_PARTS, TT_DSV41_LOGITS_PART_CHUNKS);
}

// The drafter's Markov head's (dsv41_dram_markov_head): a section a bank, the head's K one part.
std::vector<uint8_t> dsv41_markov_set_bytes(const TtDsv41HeadMember &m, uint32_t tile, const Dsv41HeadTiles &tiles) {
    return dsv41_vocabulary_set_bytes(m, tile, tiles, 1u, dsv41_dram_markov_chunks);
}

// What the host leaves after a filled head (dsv41_dram_head_signature): the chip's first tile, its layout's records
// and three words of the synthetic head, one of each kind of copied tile (dsv41_head_synthetic_tile), so another
// place's, layout's or rule's fill is refilled.
static std::array<uint32_t, 16> dsv41_head_signature(const Dsv41HeadLayout &layout, uint32_t tile) {
    uint32_t hash = 2166136261u;
    for (const TtDsv41HeadMember &m : layout.members) {
        const uint8_t *bytes = (const uint8_t *)&m;
        for (size_t i = 0; i < sizeof(m); ++i) {
            hash = (hash ^ bytes[i]) * 16777619u;
        }
    }
    return {0x44414548u,
            tile,
            uint32_t(layout.members.size()),
            hash,
            dsv41_head_synthetic_word(TT_EP32_WEIGHTS_BF16, 3u, 19u, 1u, 77u),
            dsv41_head_synthetic_word(TT_EP32_WEIGHTS_BFP8, 4u, 1003u, 1u, 7777u),
            dsv41_head_synthetic_word(TT_EP32_WEIGHTS_BF16, 3u, 5u * TT_DSV41_HEAD_PLACE_TILES + 9u, 1u, 77u)};
}

// Whether the chip's DRAM holds its head: in both formats and on every channel, the channel's first, middle and last
// sections against the synthetic head, each section's first and last `edge` bytes (the whole of one no longer).
// Returns the bytes compared, 0 when one differs.
static size_t dsv41_head_holds(TtSimApi &api, size_t chip, const Dsv41HeadLayout &layout, uint32_t tile, size_t edge) {
    struct At {
        uint32_t addr, member, section;
    };
    size_t compared = 0;
    for (const uint32_t format : {TT_EP32_WEIGHTS_BF16, TT_EP32_WEIGHTS_BFP8}) {
        std::array<std::vector<At>, bh_dram_channels> sections;
        for (uint32_t n = 0; n < layout.members.size(); ++n) {
            const TtDsv41HeadMember &m = layout.members[n];
            for (uint32_t s = 0; s < TT_DSV41_LOGITS_PARTS * dsv41_logits_banks(m.tiles); ++s) {
                const Dsv41DramHeadSection at = dsv41_dram_head_section(m, format, s);
                sections[at.channel].push_back({at.addr, n, s});
            }
        }
        for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
            std::vector<At> &all = sections[channel];
            std::sort(all.begin(), all.end(), [](const At &a, const At &b) { return a.addr < b.addr; });
            for (const size_t i : {size_t(0), all.size() / 2u, all.size() - 1u}) {
                const TtDsv41HeadMember &m = layout.members[all[i].member];
                const std::vector<uint8_t> want = dsv41_head_section_bytes(m, format, tile, all[i].section);
                const uint32_t coord =
                    dram_endpoint(channel, dsv41_dram_head_section(m, format, all[i].section).endpoint).coord;
                const size_t n = std::min(edge, want.size() / 2u);
                std::vector<uint8_t> got(want.size());
                read_tile_bytes(api, chip, coord, all[i].addr, got.data(), n);
                read_tile_bytes(api, chip, coord, uint32_t(all[i].addr + want.size() - n), got.data() + want.size() - n,
                                n);
                if (!std::equal(got.begin(), got.begin() + n, want.begin()) ||
                    !std::equal(got.end() - n, got.end(), want.end() - n)) {
                    return 0;
                }
                compared += 2u * n;
            }
        }
    }
    return compared;
}

// The chip's head filled on device (TtDsv41HeadFillJob): each member's tile makes and writes its own share, a format
// after the other. Returns the slowest tile's cycles.
static uint32_t dsv41_head_fill(TtSimApi &api, size_t chip, double mhz, const Dsv41MoePlan &plan,
                                const Dsv41HeadLayout &layout, uint32_t tile) {
    constexpr uint32_t stage_addr = TT_EP32_INPUT_ADDR,
                       cycles_addr = stage_addr + dsv41_logits_w_section_bytes(TT_EP32_WEIGHTS_BF16, 4u);
    uint32_t slowest = 0;
    for (const uint32_t format : {TT_EP32_WEIGHTS_BF16, TT_EP32_WEIGHTS_BFP8}) {
        std::vector<uint32_t> coords, nonces;
        for (size_t n = 0; n < layout.members.size(); ++n) {
            const TtDsv41HeadFillJob job{ep32_nonce(), 0,          TT_EP32_KIND_DSV41_HEAD_FILL,
                                         format,       tile,       layout.members[n],
                                         stage_addr,   cycles_addr};
            hold_ep32_worker(api, chip, plan.members[n].coord);
            load_ep32_job(api, chip, plan.members[n].coord, job);
            coords.push_back(plan.members[n].coord);
            nonces.push_back(job.nonce);
        }
        start_ep32_jobs(api, chip, coords,
                        wall_clock_at(api, chip, coords.front(), mhz,
                                      std::chrono::steady_clock::now() + std::chrono::milliseconds(20)));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        for (size_t i = 0; i < coords.size(); ++i) {
            (void)finish_ep32_job(api, chip, coords[i], nonces[i], deadline, "head fill");
            uint32_t cycles;
            read_tile_bytes(api, chip, coords[i], cycles_addr, &cycles, sizeof(cycles));
            slowest = std::max(slowest, cycles);
        }
    }
    return slowest;
}

// Every chip's share of the synthetic head in its DRAM, both formats, laid by `table`: filled on
// device where the signature or a sampled section's edge is not there (or `refill`), then sampled sections whole.
void dsv41_head_weights(TtSimApi &api, const Dsv41Step &step, uint32_t table, bool refill) {
    const uint32_t signature_coord = dram_endpoint(0u, 0u).coord,
                   signature_addr = uint32_t(dsv41_dram_head_signature().addr);
    std::atomic<size_t> filled = 0, compared = 0;
    std::atomic<uint32_t> slowest = 0, link_eighths = 0;
    const auto begin = std::chrono::steady_clock::now();
    host_parallel(step.chips.size(), [&](size_t chip) {
        dsv41_pf_refuse_head_fill(api, chip);
        const Dsv41StepChip &c = step.chips[chip];
        const Dsv41HeadLayout layout = dsv41_head_layout(c.plan, table);
        const uint32_t tile = step.places[chip] % TT_DSV41_BLOCK_CHIPS * dsv41_dram_head_tiles;
        const std::array<uint32_t, 16> signature = dsv41_head_signature(layout, tile);
        std::array<uint32_t, 16> found;
        read_tile_bytes(api, chip, signature_coord, signature_addr, found.data(), sizeof(found));
        link_eighths = std::max(link_eighths.load(), layout.link_eighths);
        if (!refill && found == signature && dsv41_head_holds(api, chip, layout, tile, 256u)) {
            return;
        }
        // The synthetic head lies where a load's would, so the chip's mark goes first (dsv41_write_step_layers' rule).
        dsv41_clear_resident(api, chip);
        const std::array<uint32_t, 16> none{};
        write_tile_bytes(api, chip, signature_coord, signature_addr, none.data(), sizeof(none));
        slowest = std::max(slowest.load(), uint32_t(dsv41_head_fill(api, chip, c.mhz, c.plan, layout, tile) / c.mhz));
        const size_t held = dsv41_head_holds(api, chip, layout, tile, SIZE_MAX);
        if (!held) {
            throw std::runtime_error("head fill: chip " + std::to_string(chip) +
                                     "'s sampled sections do not read back as the synthetic head");
        }
        write_tile_bytes(api, chip, signature_coord, signature_addr, signature.data(), sizeof(signature));
        compared += held;
        ++filled;
    });
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const double set_mb = double(bh_dram_channels) * dsv41_dram_head_tiles / 1e6;
    std::printf("dsv41 head: layout table %u, %.3f members' streams on a column's busiest vertical link; ", table,
                link_eighths / 8.0);
    if (filled) {
        std::printf("%zu chips' shares (%.1f MB BF16 and %.1f MB BFP8 a chip) filled on device by their members, the "
                    "slowest tile %.1f ms a format; %.1f MB of sampled sections (3 a channel a format) read back as "
                    "the synthetic head; %.1f s in all\n",
                    filled.load(), set_mb * dsv41_dram_head_unit_bytes(TT_EP32_WEIGHTS_BF16),
                    set_mb * dsv41_dram_head_unit_bytes(TT_EP32_WEIGHTS_BFP8), slowest / 1e3, double(compared) / 1e6,
                    seconds);
    } else {
        std::printf("every chip's signature and sampled sections' edges hold (%.1f s)\n", seconds);
    }
}

// The position at the step of block `block`'s row `row`, at `users` rows a chip (dsv41_row_position of its home: the
// launch's, moved by its user's commits in a looped launch's chain).
static uint32_t dsv41_head_row_position(const std::array<uint8_t, TT_EP32_CHIPS> &block_chips, uint32_t users,
                                        uint32_t block, uint32_t row) {
    const Dsv41RowHome home = dsv41_row_home(dsv41_shape(users), row);
    return dsv41_row_position(block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place], home.chip_row);
}

// The bench's temperature (FP32 bits) and seed of block `block`'s user `user`: every fourth user greedy, as --state's
// user (`state`) is (the reference's token is its argmax), one in 16 under the temperature's floor, the others at 0.25
// to 2; its seed by the user. --state's user takes `given` instead where its line gives one (--state-temperature,
// --state-seed).
struct Dsv41UserSampling {
    uint32_t temperature;
    uint64_t seed;
};
static Dsv41UserSampling dsv41_bench_sampling(uint32_t block, uint32_t user, bool state,
                                              const std::optional<Dsv41StateSampling> &given) {
    if (state && given) {
        return {std::bit_cast<uint32_t>(given->temperature), given->seed};
    }
    const bool greedy = user % 4u == 0u || state;
    std::mt19937 random(1013u + block * TT_DSV41_MAX_BLOCK_ROWS + user);
    const float sampled = user % 16u == 5u ? 0.5f * TT_DSV41_SAMPLE_MIN_TEMPERATURE : 0.25f * float(1u + random() % 8u);
    const uint64_t high = random(), low = random();
    return {std::bit_cast<uint32_t>(greedy ? 0.0f : sampled), high << 32 | low};
}

// --state's user is greedy under the bench's seed without a given sampling and takes the given one's bits whole with
// it; no other user's sampling moves with it.
static void dsv41_bench_sampling_test() {
    const Dsv41StateSampling given{0.7f, 20261114u};
    const auto same = [](const Dsv41UserSampling &a, const Dsv41UserSampling &b) {
        return a.temperature == b.temperature && a.seed == b.seed;
    };
    for (uint32_t i = 0; i < 4u * 64u; ++i) {
        const uint32_t block = i / 64u, user = i % 64u;
        const Dsv41UserSampling drawn = dsv41_bench_sampling(block, user, false, std::nullopt);
        const Dsv41UserSampling state = dsv41_bench_sampling(block, user, true, std::nullopt);
        if (!same(drawn, dsv41_bench_sampling(block, user, false, given)) || state.temperature != 0u ||
            state.seed != drawn.seed || (user % 4u == 0u) != (drawn.temperature == 0u) ||
            !same(dsv41_bench_sampling(block, user, true, given), {std::bit_cast<uint32_t>(0.7f), 20261114u})) {
            throw std::runtime_error("head test: the bench's sampling of block " + std::to_string(block) + "'s user " +
                                     std::to_string(user) +
                                     " is not the rule's, or --state's user's given one is not taken whole");
        }
    }
    std::printf("dsv41 head test: --state's user is greedy by rule and takes a given temperature and seed whole; no "
                "other user's sampling moves with them\n");
}

// Whether --head-filters tests block `block`'s user `user`: every fourth user from user 1, and no state's user.
static bool dsv41_bench_filtered(uint32_t block, uint32_t user) {
    return dsv41_bench_head.filters && user % 4u == 1u && !dsv41_state_of_block(block, user);
}

// The cut words of that user's request line in a looped launch (dsv41_request_cut), none for an untested user.
static Dsv41RequestCut dsv41_bench_cut(uint32_t block, uint32_t user) {
    return dsv41_bench_filtered(block, user)
               ? dsv41_request_cut(dsv41_bench_head.filters->top_k, dsv41_bench_head.filters->top_p)
               : Dsv41RequestCut{0u, 0u};
}

// The test rounds a head's launch runs past the head's own exchange (dsv41.h, TT_DSV41_FILTER_ROUNDS): a looped
// launch's verify's under --head-filters. A launch without a loop lays no sampling mode.
static uint32_t dsv41_head_filter_rounds() {
    const bool looped = !dsv41_bench_token_chain.lines.empty();
    return dsv41_bench_head.filters && looped && !dsv41_bench_draft ? TT_DSV41_FILTER_ROUNDS : 0u;
}

// The bench's sampling state of block `block`'s user `user` (TtDsv41HeadUser, the owners' sampling lines): its
// temperature and seed the bench's (dsv41_bench_sampling), a tested user's temperature --head-filters' where it
// gives one; its position the step's, its rows at consecutive positions from it.
static TtDsv41HeadUser dsv41_head_user(const std::array<uint8_t, TT_EP32_CHIPS> &block_chips, uint32_t users,
                                       uint32_t block, uint32_t user) {
    const uint32_t user_rows = dsv41_shape(users).user_rows;
    const Dsv41RowHome home = dsv41_row_home(dsv41_shape(users), user * user_rows);
    // A turn's seated home samples as a state's user: it stands on a state.
    const bool state =
        dsv41_state_row_token(block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place] * users + home.chip_row)
            .has_value() ||
        dsv41_turn_seated(block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place]);
    const uint32_t position = dsv41_head_row_position(block_chips, users, block, user * user_rows);
    // A pair's second user samples as its first: the pair's rows are one user's.
    const uint32_t sampled = dsv41_pair_follows(dsv41_bench_pairs(), user) ? user - 1u : user;
    for (uint32_t j = 1; j < user_rows; ++j) {
        if (dsv41_head_row_position(block_chips, users, block, user * user_rows + j) != position + j) {
            throw std::runtime_error("dsv41 step: the head's block " + std::to_string(block) + "'s user " +
                                     std::to_string(user) + "'s row " + std::to_string(j) + " is not at position " +
                                     std::to_string(position + j));
        }
    }
    // In a looped launch's chain a user's sampling is its chain's line's, which a latch's continuation moves.
    const uint32_t home_chip = block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place];
    if (const TtDsv41UserLine *line = dsv41_token_chain_line(home_chip, home.chip_row / user_rows)) {
        return {line->temperature, position, line->seed};
    }
    // A served line's empty seat samples as block 0's first user, greedy: its drafts go by its draws alone
    // (dsv41_drawn).
    const bool empty = !state && dsv41_step_serves();
    const Dsv41UserSampling sampling =
        dsv41_bench_sampling(empty ? 0u : block, empty ? 0u : sampled, state, dsv41_bench_head.state_sampling);
    const std::optional<float> tested =
        dsv41_bench_filtered(block, user) ? dsv41_bench_head.filters->temperature : std::nullopt;
    return {tested ? std::bit_cast<uint32_t>(*tested) : sampling.temperature, position, sampling.seed};
}

// What the bench's looped launch's verifies serve of its request lines, as sampling mode bits (dsv41.h,
// TT_DSV41_SAMPLING_*): the test rounds under --head-filters, their rows' edits under --state-ban, --state-force or
// --head-edits.
static uint32_t dsv41_bench_launch_sampling() {
    const bool edits = dsv41_bench_head.state_edits || dsv41_bench_head.edits;
    return (dsv41_bench_head.filters ? TT_DSV41_SAMPLING_FILTERS : TT_DSV41_SAMPLING_PLAIN) |
           (edits ? TT_DSV41_SAMPLING_EDITS : TT_DSV41_SAMPLING_PLAIN);
}
// The sampling mode of the bench's launch's step at hand: a looped launch's verify's is its launch's. A launch
// without a loop lays none.
static uint32_t dsv41_head_sampling() {
    const bool verify = !dsv41_bench_token_chain.lines.empty() && !dsv41_bench_draft;
    return verify ? dsv41_bench_launch_sampling() : TT_DSV41_SAMPLING_PLAIN;
}

// The edits block `block`'s user `user`'s request line lays in a verify's head whose rows take them
// (dsv41_head_sampling): its line's in the launch's chain, which holds --state-ban's and --state-force's for their
// user and --state-near's for every user (dsv41_bench_state_edits); none in any other step.
static Dsv41RowEdits dsv41_bench_user_edits(uint32_t block, uint32_t user) {
    const Dsv41TokenChain &chain = dsv41_bench_token_chain;
    if (!(dsv41_head_sampling() & TT_DSV41_SAMPLING_EDITS)) {
        return {};
    }
    return dsv41_request_edits(chain.requests.at(chain.block_at.at(block * size_t(chain.block_users) + user)));
}

// The token block `block`'s row `row`'s stream drafted for the position the row samples, as the last part's holder
// reads it of its users' lines (head_row_draft): the stream's next row's in the chain's lines, no token's for a
// stream's last row.
static uint32_t dsv41_bench_row_draft(uint32_t block, uint32_t row, uint32_t user_rows) {
    const Dsv41TokenChain &chain = dsv41_bench_token_chain;
    const bool pairs = dsv41_bench_pairs();
    const uint32_t user = row / user_rows, first = pairs ? user & ~1u : user, next = row - first * user_rows + 1u;
    if (next >= dsv41_stream_accept_rows(pairs, user_rows)) {
        return dsv41_sample_none.token;
    }
    const size_t at = block * size_t(chain.block_users) + first;
    const TtDsv41UserLine lines[2] = {chain.lines.at(chain.block_at.at(at)),
                                      chain.lines.at(chain.block_at.at(at + (pairs ? 1u : 0u)))};
    return pairs ? dsv41_pair_token(lines, user_rows, next) : lines[0].token[next];
}

// A row's entry of its user's request line's near tie's entry `asked`, as the last part's holder makes it
// (head_row_edits, head_row_nears): dsv41_near_row of the row's user's line's position and the row's draft, its
// value the gap over the row's scale `scale` by the firmware's approximate reciprocal.
static TtDsv41Sample dsv41_bench_row_near(TtDsv41Sample asked, uint32_t block, uint32_t row, uint32_t user_rows,
                                          uint32_t scale) {
    const Dsv41TokenChain &chain = dsv41_bench_token_chain;
    const uint32_t position =
        chain.lines.at(chain.block_at.at(block * size_t(chain.block_users) + row / user_rows)).position;
    const TtDsv41Sample made = dsv41_near_row(asked, position, dsv41_bench_row_draft(block, row, user_rows));
    const float value =
        rv32f_mul_value(std::bit_cast<float>(made.value), attention_recip_approx(std::bit_cast<float>(scale)));
    return dsv41_near_entry(made.token) ? TtDsv41Sample{std::bit_cast<uint32_t>(value), made.token} : dsv41_sample_none;
}

// The edits of block `block`'s row `row` in a verify's head: its user's (dsv41_bench_user_edits), a near tie's entry
// made the row's own (dsv41_bench_row_near, `scale` the row's) and left out of a row it does not stand at.
static Dsv41RowEdits dsv41_bench_row_edits(uint32_t block, uint32_t row, uint32_t user_rows, uint32_t scale) {
    const Dsv41RowEdits asked = dsv41_bench_user_edits(block, row / user_rows);
    Dsv41RowEdits edits;
    for (uint32_t e = 0; e < asked.count; ++e) {
        const bool near = (asked.edits[e].token & TT_DSV41_EDIT_NEAR) != 0u;
        const TtDsv41Sample entry =
            near ? dsv41_bench_row_near(asked.edits[e], block, row, user_rows, scale) : asked.edits[e];
        if (!near || dsv41_near_entry(entry.token)) {
            edits.edits[edits.count++] = entry;
        }
    }
    return edits;
}

// A verify's head's rows' edits as its members' logits held them: `stored` entries read at their values, each at the
// one member that holds its token, are every ban and force of every edited user's rows; and `neared` near ties'
// entries, each read as the proxy's logit of its token raised by its value, are the `near_rows` the checked rows
// hold (dsv41_bench_row_edits).
static void dsv41_head_edits_report(uint32_t users, size_t stored, size_t neared, size_t near_rows) {
    if (!(dsv41_head_sampling() & TT_DSV41_SAMPLING_EDITS)) {
        return;
    }
    size_t laid = 0;
    for (const TtDsv41UserRequest &request : dsv41_bench_token_chain.requests) {
        laid += size_t(dsv41_edits_stored(dsv41_request_edits(request)).count) * dsv41_shape(users).user_rows;
    }
    if (stored != laid) {
        throw std::runtime_error("dsv41 step: the head's edits: " + std::to_string(stored) +
                                 " entries read at their "
                                 "values in the members' logits, of the " +
                                 std::to_string(laid) + " the request lines lay for their users' rows");
    }
    if (neared != near_rows) {
        throw std::runtime_error("dsv41 step: the head's near ties: " + std::to_string(neared) +
                                 " entries read as their tokens' logits raised by their values, of the " +
                                 std::to_string(near_rows) + " the checked rows hold of their streams' drafts");
    }
    std::printf("dsv41 step: the head's edits: the %zu entries the request lines lay for their users' rows each read "
                "at its value in its token's logit, at the one member that holds the token; the %zu near ties' "
                "entries of the checked rows' drafts each read as the proxy's logit of its token raised by its value\n",
                laid, near_rows);
}

// Whether the bench leaves block `block`'s user `user` a ring with no room for a step's rows: one user in 11 of its
// draws, and no state's user or turn block's (a turn's home commits its prompt's last rows).
static bool dsv41_bench_stalled(uint32_t block, uint32_t user) {
    if (dsv41_bench_turn && block - dsv41_turn_first < dsv41_turn_blocks) {
        return false;
    }
    return (block * 5u + user) % 11u == 3u && !dsv41_state_of_block(block, user);
}

// A read position that leaves the ring of a user at `position` room for a step's `user_rows` rows, or none
// (dsv41_ring_room).
static uint32_t dsv41_bench_read(uint32_t position, uint32_t user_rows, bool room) {
    return room ? position + 1u : position + user_rows - TT_DSV41_RING_TOKENS;
}

// The bench's line of block `block`'s user `user` as chip `chip` holds it when a launch under `nonce` begins: its
// rows' tokens (dsv41_bench_token), its history (dsv41_step_history of its home chip's user), its position, and with
// a head its sampling state (dsv41_head_user). Before a draft launch (dsv41_bench_draft) its rows' tokens are all its
// anchor's, as the accept before it leaves a line: a draft step's start takes the anchor from the line and the noise
// token for the rows past it itself. Its read position is right at its home chip (room, or none for
// dsv41_bench_stalled's users) and the opposite at the block's other chips, where it does not count. In a looped
// launch's chain the line is the chain's (dsv41_token_chain_line) under that step word and read position: the read
// position stays where the launch's first position put it, but for the slots the host has read on at the home chip
// (dsv41_token_chain_read).
TtDsv41UserLine dsv41_bench_user_line(const std::array<uint8_t, TT_EP32_CHIPS> &block_chips, uint32_t users,
                                      uint32_t block, uint32_t user, size_t chip, uint32_t nonce) {
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t first = user * shape.user_rows;
    const Dsv41RowHome home = dsv41_row_home(shape, first);
    const uint32_t home_chip = block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place];
    const uint32_t chip_user = home.chip_row / shape.user_rows;
    const uint32_t position = dsv41_head_row_position(block_chips, users, block, first);
    const uint32_t launched = position - uint32_t(dsv41_token_chain_committed(home_chip, chip_user).size());
    const std::optional<size_t> at = dsv41_token_chain_at(home_chip, chip_user);
    TtDsv41UserLine line = at ? dsv41_bench_token_chain.lines.at(*at) : TtDsv41UserLine{};
    line.step = nonce;
    line.read = dsv41_bench_read(launched, shape.user_rows, dsv41_bench_stalled(block, user) != (chip == home_chip)) +
                (at && chip == home_chip ? dsv41_bench_token_chain.read.at(*at) : 0u);
    if (at) {
        return line;
    }
    line.position = position;
    if (dsv41_bench_head.on) {
        const TtDsv41HeadUser state = dsv41_head_user(block_chips, users, block, user);
        line.temperature = state.temperature;
        line.seed = state.seed;
    }
    std::fill(std::begin(line.token), std::end(line.token), dsv41_sample_none.token);
    // A pair's first user's line holds the pair's rows' tokens it has room for, which follow each other on its chip.
    const uint32_t tokens = dsv41_pair_follows(dsv41_bench_pairs(), user)
                                ? shape.user_rows
                                : std::min(dsv41_bench_accept_rows(), TT_DSV41_MAX_USER_ROWS);
    for (uint32_t j = 0; j < tokens; ++j) {
        line.token[j] = dsv41_bench_token(home_chip * users + home.chip_row + (dsv41_bench_draft ? 0u : j));
    }
    for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
        line.history[k] = dsv41_step_history(home_chip, home.chip_row / shape.user_rows, k);
    }
    return line;
}

// The request line of a running user that may commit up to position `limit`, with no stop token.
static TtDsv41UserRequest dsv41_request_running(uint32_t limit) {
    TtDsv41UserRequest request{};
    request.limit = limit;
    std::fill(std::begin(request.stop), std::end(request.stop), dsv41_sample_none.token);
    return request;
}

// The request line of a user at `position` asked `limit` tokens with the one stop token `stop`: what the serving
// seam lays for a served request with its end token alone (dsv41_galaxy_request).
static TtDsv41UserRequest dsv41_request_asked(uint32_t position, uint32_t limit, uint32_t stop) {
    TtDsv41UserRequest request = dsv41_request_running(position + limit);
    request.stop[0] = stop;
    return request;
}

// dsv41_request_digest is FNV-1a's step by word over a request line's 16 words, then its line's temperature and its
// seed's low and high words, and moves with any one of the 19.
static void dsv41_request_digest_test() {
    constexpr uint32_t count = TT_DSV41_REQUEST_DIGEST_WORDS, line = TT_DSV41_REQUEST_WORDS;
    std::mt19937 random(1019u);
    for (uint32_t i = 0; i < 64u * count; ++i) {
        std::array<uint32_t, count> words;
        std::generate(words.begin(), words.end(), std::ref(random));
        const auto digest = [&] {
            TtDsv41UserRequest request;
            std::memcpy(&request, words.data(), sizeof(request));
            return dsv41_request_digest(request, words[line], uint64_t(words[line + 2u]) << 32 | words[line + 1u]);
        };
        uint32_t want = 0x811C9DC5u;
        for (const uint32_t word : words) {
            want = (want ^ word) * 0x01000193u;
        }
        const uint32_t got = digest();
        words[i % count] ^= 1u << random() % 32u;
        if (got != want || digest() == got) {
            throw std::runtime_error("head test: a request line's digest is not FNV-1a's step over its 16 words and "
                                     "its line's temperature and seed, or does not move with word " +
                                     std::to_string(i % count));
        }
    }
    std::printf("dsv41 head test: a request line's digest is FNV-1a's step by word over its 16 words, its line's "
                "temperature and its seed's two words, and moves with each of the %u\n",
                count);
}

// A request line's edits against the accept's rule (dsv41.h, dsv41_request_served): a ban, a force and both are
// served where a step's rows take their edits and nowhere else, and each line that breaks the rule in one way is
// refused there; the launch stages for a continuation what its verifies serve; an edit moves the line's digest.
static void dsv41_request_edits_test() {
    constexpr uint32_t position = 100u, plain = TT_DSV41_SAMPLING_PLAIN, filters = TT_DSV41_SAMPLING_FILTERS,
                       edits = TT_DSV41_SAMPLING_EDITS;
    const TtDsv41UserRequest running = dsv41_request_running(position + 8u);
    const auto under = [&](const Dsv41StateEdits &flags) {
        return dsv41_request_edited(running, dsv41_row_edits(flags));
    };
    const TtDsv41UserRequest banned = under({7u, std::nullopt, std::nullopt}),
                             forced = under({std::nullopt, 9u, std::nullopt}), both = under({7u, 9u, std::nullopt});
    size_t checked = 0;
    const auto require = [&](bool held, const char *what) {
        ++checked;
        if (!held) {
            throw std::runtime_error(std::string("head test: a request line's edits: ") + what);
        }
    };
    require(banned.edits == 1u && banned.edit[0].value == TT_DSV41_EDIT_BAN && banned.edit[0].token == 7u &&
                forced.edits == 1u && forced.edit[0].value == TT_DSV41_EDIT_FORCE && forced.edit[0].token == 9u &&
                both.edits == 2u && both.edit[1].value == TT_DSV41_EDIT_FORCE && both.edit[1].token == 9u &&
                dsv41_request_edits(both).count == 2u && dsv41_request_edits(both).edits[0].token == 7u,
            "a ban and a force are not the line's count and entries, the ban first");
    for (const TtDsv41UserRequest &line : {banned, forced, both}) {
        require(dsv41_request_served(line, position, edits), "a ban, a force or both is refused where rows take them");
        require(!dsv41_request_served(line, position, plain) && !dsv41_request_served(line, position, filters),
                "an edit is served in a plain step or under the test rounds");
        require(dsv41_latch_stages(line, edits) && !dsv41_latch_stages(line, plain) &&
                    !dsv41_latch_stages(line, filters),
                "a launch does not stage for a continuation the edits its verifies serve, and those alone");
        require(dsv41_request_digest(line, 0u, 0u) != dsv41_request_digest(running, 0u, 0u),
                "an edit does not move its line's digest");
    }
    require(dsv41_request_served(running, position, edits) && dsv41_request_served(running, position, plain) &&
                running.edits == 0u,
            "a line with no edit is refused");
    struct Wrong {
        const char *what;
        TtDsv41UserRequest line;
    };
    std::vector<Wrong> wrong;
    const auto broken = [&](const char *what, TtDsv41UserRequest line, const auto &change) {
        change(line);
        wrong.push_back({what, line});
    };
    broken("a count of 3", both, [](TtDsv41UserRequest &r) { r.edits = 3u; });
    broken("a token past the vocabulary", banned, [](TtDsv41UserRequest &r) { r.edit[0].token = TT_DSV41_VOCAB; });
    broken("a second token past the vocabulary", both, [](TtDsv41UserRequest &r) { r.edit[1].token = UINT32_MAX; });
    broken("a value that is neither", banned, [](TtDsv41UserRequest &r) { r.edit[0].value = TT_DSV41_FILTER_BELOW; });
    broken("a value of zero", forced, [](TtDsv41UserRequest &r) { r.edit[0].value = 0u; });
    broken("a token past the count", banned, [](TtDsv41UserRequest &r) { r.edit[1].token = 5u; });
    broken("a value past the count", banned, [](TtDsv41UserRequest &r) { r.edit[1].value = TT_DSV41_EDIT_BAN; });
    broken("an entry kept under a count of 1", both, [](TtDsv41UserRequest &r) { r.edits = 1u; });
    broken("an entry under a count of 0", banned, [](TtDsv41UserRequest &r) { r.edits = 0u; });
    broken("one token twice", both, [](TtDsv41UserRequest &r) { r.edit[1].token = r.edit[0].token; });
    broken("a kept word", banned, [](TtDsv41UserRequest &r) { r.penalty[1] = 1u; });
    for (const Wrong &w : wrong) {
        require(!dsv41_request_served(w.line, position, edits) && !dsv41_latch_stages(w.line, edits), w.what);
    }
    for (const TtDsv41UserRequest &line : {banned, forced, both}) {
        const TtDsv41UserRequest cut = dsv41_request_under(line, dsv41_request_cut(40u, 0.95f));
        require(dsv41_request_served(cut, position, edits | filters) && dsv41_latch_stages(cut, edits | filters) &&
                    dsv41_request_served(line, position, edits | filters),
                "an edit, with cut words or without, is refused where a step runs the test rounds on edited rows");
        require(!dsv41_request_served(cut, position, edits) && !dsv41_request_served(cut, position, filters) &&
                    !dsv41_latch_stages(cut, edits) && !dsv41_latch_stages(cut, filters),
                "an edit with cut words is served where a step runs one of the two alone");
    }
    require(dsv41_sampling_served(edits, false) && dsv41_sampling_served(filters, false) &&
                dsv41_sampling_served(edits | filters, false) && !dsv41_sampling_served(edits, true) &&
                !dsv41_sampling_served(edits | filters, true) && !dsv41_sampling_served(4u, false),
            "a verify does not run its rows' edits, its test rounds or both, or a draft step runs edits");
    std::printf("dsv41 head test: a request line's ban, force and both are served where a step's rows take their "
                "edits and nowhere else, staged for a continuation by the same rule, and move the digest; %zu lines "
                "that break the rule one way each are refused; %zu checks\n",
                wrong.size(), checked);
}

static std::string dsv41_request_text(const TtDsv41UserRequest &request) {
    const uint32_t *words = (const uint32_t *)&request;
    std::string text =
        "state " + std::to_string(request.state) + ", limit " + std::to_string(request.limit) + ", stops";
    for (const uint32_t token : request.stop) {
        text += token == dsv41_sample_none.token ? " -" : " " + std::to_string(token);
    }
    text += ", kept words";
    for (uint32_t i = TT_DSV41_REQUEST_SERVED_WORDS; i < TT_DSV41_REQUEST_WORDS; ++i) {
        text += " " + std::to_string(words[i]);
    }
    return text;
}

// The limit the bench lays for a user with none of its own, its launch's bound: the first position past any the
// launch's steps can commit for a user whose line is at `position` when it begins. The firmware has no value for no
// limit.
static uint32_t dsv41_bench_limit(uint32_t position, uint32_t user_rows) {
    return position + std::max(1u, dsv41_bench_head.steps) * dsv41_stream_accept_rows(dsv41_bench_pairs(), user_rows) +
           1u;
}

// The bench's request line of block `block`'s user `user` as a launch begins, the same at its block's 8 chips: in a
// looped launch's chain the chain's, with the state its accepts latched and, under --head-filters, a tested user's
// cut words (dsv41_bench_cut; a launch without a loop serves none), a served launch's chain holding its requests'
// own; else the one the bench aimed
// (dsv41_bench_requests), or with no aim a running user's to the launch's bound (dsv41_bench_limit).
TtDsv41UserRequest dsv41_bench_user_request(const std::array<uint8_t, TT_EP32_CHIPS> &block_chips, uint32_t users,
                                            uint32_t block, uint32_t user) {
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t first = user * shape.user_rows;
    const Dsv41RowHome home = dsv41_row_home(shape, first);
    const uint32_t home_chip = block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place];
    if (const std::optional<size_t> at = dsv41_token_chain_at(home_chip, home.chip_row / shape.user_rows)) {
        const TtDsv41UserRequest &request = dsv41_bench_token_chain.requests.at(*at);
        return dsv41_bench_head.filters ? dsv41_request_under(request, dsv41_bench_cut(block, user)) : request;
    }
    if (!dsv41_bench_requests.empty()) {
        return dsv41_bench_requests.at(block * size_t(dsv41_shape(users).block_rows / shape.user_rows) + user);
    }
    return dsv41_request_running(
        dsv41_bench_limit(dsv41_head_row_position(block_chips, users, block, first), shape.user_rows));
}

// The bench's ring of block `block`'s user `user` as the host lays it when a launch begins, the same at its block's 8
// chips: a looped launch's chain's (dsv41_token_chain_ring), the tokens its request line forces. Null for a user
// whose request forces none.
const uint32_t *dsv41_bench_user_ring(const std::array<uint8_t, TT_EP32_CHIPS> &block_chips, uint32_t users,
                                      uint32_t block, uint32_t user) {
    const Dsv41Shape shape = dsv41_shape(users);
    const Dsv41RowHome home = dsv41_row_home(shape, user * shape.user_rows);
    return dsv41_token_chain_ring(block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place],
                                  home.chip_row / shape.user_rows);
}

// Whether that ring stands on the device but for its forced positions when a launch begins: a served user's in a
// looped launch's chain (dsv41_token_chain_ring_stands).
bool dsv41_bench_user_ring_stands(const std::array<uint8_t, TT_EP32_CHIPS> &block_chips, uint32_t users, uint32_t block,
                                  uint32_t user) {
    const Dsv41Shape shape = dsv41_shape(users);
    const Dsv41RowHome home = dsv41_row_home(shape, user * shape.user_rows);
    return dsv41_token_chain_ring_stands(block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place],
                                         home.chip_row / shape.user_rows);
}

// The members' shares of the head as a launch writes them: the layout's, or with --head-alone member M's alone.
static std::vector<TtDsv41HeadMember> dsv41_head_shares(const Dsv41MoePlan &plan, const Dsv41HeadOptions &head) {
    std::vector<TtDsv41HeadMember> shares = dsv41_head_layout(plan, head.table).members;
    if (head.alone != UINT32_MAX && head.alone >= shares.size()) {
        throw std::runtime_error("dsv41 step: --head-alone " + std::to_string(head.alone) + " of a chip's " +
                                 std::to_string(shares.size()) + " members");
    }
    for (size_t n = 0; n < shares.size() && head.alone != UINT32_MAX; ++n) {
        shares[n].tiles = n == head.alone ? shares[n].tiles : uint8_t(0);
    }
    return shares;
}

// The head's part of chip `chip`'s load (TT_DSV41_STEP_HEAD): every member's head state and flags, row table, bests,
// their flag and its team's flags and line cleared, so an earlier launch's cannot pass; its share of the head; and
// each column owner's teams' lines, flags, rows' bests, state and commit line cleared, its users' rings holding no
// token. The x slots and the logits are left as they are: a part's x is read behind its flag (dsv41_head_flag) and a
// pass's first part stores the logits it makes (logits_packs), as a looped launch's every step finds them.
void dsv41_head_load(TtSimApi &api, size_t chip, const Dsv41MoePlan &plan, const Dsv41Forward &forward,
                     const Dsv41HeadOptions &head) {
    const uint32_t block_rows = dsv41_shape(forward.users).block_rows;
    const std::vector<uint8_t> state(dsv41_head_flag(TT_DSV41_LOGITS_PARTS, 0u) - TT_DSV41_HEAD_STATE_ADDR),
        table(TT_DSV41_HEAD_TABLE_END - TT_DSV41_HEAD_TABLE_ADDR),
        bests(TT_DSV41_HEAD_USERS_END - TT_DSV41_HEAD_BESTS_ADDR);
    static_assert(TT_DSV41_HEAD_TEAM_FLAGS_ADDR == TT_DSV41_HEAD_BESTS_END &&
                  TT_DSV41_HEAD_USERS_ADDR == TT_DSV41_HEAD_TEAM_END);
    if (block_rows % TT_DSV41_SAMPLE_WINDOW_ROWS != 0u) {
        throw std::runtime_error("dsv41 step: the head samples whole windows of " +
                                 std::to_string(TT_DSV41_SAMPLE_WINDOW_ROWS) + " rows, not a block of " +
                                 std::to_string(block_rows));
    }
    if (!dsv41_head_team_fits(plan.team, block_rows)) {
        throw std::runtime_error("dsv41 step: the lines of a team of " + std::to_string(plan.team) + " members at " +
                                 std::to_string(block_rows) + " rows a block do not fit its last member's pull");
    }
    const std::vector<TtDsv41HeadMember> shares = dsv41_head_shares(plan, head);
    for (size_t n = 0; n < plan.members.size(); ++n) {
        const Dsv41Member &m = plan.members[n];
        write_tile_bytes(api, chip, m.coord, TT_DSV41_HEAD_STATE_ADDR, state.data(), state.size());
        write_tile_bytes(api, chip, m.coord, TT_DSV41_HEAD_MEMBER_ADDR, &shares[n], sizeof(shares[n]));
        write_tile_bytes(api, chip, m.coord, TT_DSV41_HEAD_TABLE_ADDR, table.data(), table.size());
        write_tile_bytes(api, chip, m.coord, TT_DSV41_HEAD_BESTS_ADDR, bests.data(), bests.size());
    }
    static_assert(TT_DSV41_OWNER_RINGS_ADDR >= TT_DSV41_OWNER_HEAD_END);
    const std::vector<uint8_t> owner(TT_DSV41_OWNER_RINGS_ADDR - TT_DSV41_OWNER_HEAD_TEAMS_ADDR),
        commits(TT_DSV41_OWNER_COMMIT_END - TT_DSV41_OWNER_COMMIT_ADDR);
    const std::vector<uint32_t> rings((TT_DSV41_OWNER_RINGS_END - TT_DSV41_OWNER_RINGS_ADDR) / 4u,
                                      dsv41_sample_none.token);
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        write_tile_bytes(api, chip, forward.owners[o], TT_DSV41_OWNER_HEAD_TEAMS_ADDR, owner.data(), owner.size());
        write_tile_bytes(api, chip, forward.owners[o], TT_DSV41_OWNER_COMMIT_ADDR, commits.data(), commits.size());
        write_tile_bytes(api, chip, forward.owners[o], TT_DSV41_OWNER_RINGS_ADDR, rings.data(), rings.size() * 4u);
    }
}

// A chip's attention holders in the head: member `at` of its plan is holder (index / 8, index % 8).
static std::map<uint32_t, uint32_t> dsv41_head_holders(const Dsv41MoePlan &plan, uint32_t users) {
    std::map<uint32_t, uint32_t> holders;
    for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
        if (r.role == TT_DSV41_SHARED_ATTN_HOLDER) {
            holders[r.at] = r.index;
        }
    }
    return holders;
}

// The turns of the Markov head a head's launch runs past the head's own (dsv41.h, dsv41_markov_flag): a draft
// launch's, the draft benches'.
static uint32_t dsv41_head_later_turns() {
    return dsv41_bench_draft ? dsv41_turns_run(dsv41_bench_pairs()) - 1u : 0u;
}

// The layer nonce a head's launch's last lines are flagged with (its members' rows' bests, its teams' lines), the
// end's layer `layer` as the router tiles show it: under a draft launch's turns its last turn's.
static uint32_t dsv41_head_lines_layer(uint32_t layer) {
    return tt_nonce_add(layer, dsv41_head_later_turns());
}

// The turn of a draft launch's head chip `chip`'s column owner `owner` is in, by its turn word (0 before it has
// written one), the end's layer `layer`.
static uint32_t dsv41_head_owner_turn(TtSimApi &api, size_t chip, uint32_t owner, uint32_t layer) {
    uint32_t word;
    read_tile_bytes(api, chip, owner, TT_DSV41_OWNER_HEAD_TURN_ADDR, &word, sizeof(word));
    return word ? (word - layer) & TT_NONCE_COUNT_MASK : 0u;
}

// Chip `chip`'s members with a share of the head whose rows' bests are not flagged with `layer` (the end's, or in a
// draft launch's head the nonce of the turn its owners are in), once every
// member has counted the last part, and its teams whose line is not whole, with the members whose flags the team's
// last member waits for: none for a chip whose head is whole.
static std::string dsv41_head_bests_report(TtSimApi &api, size_t chip, const Dsv41StepChip &c, uint32_t layer) {
    uint32_t behind = 0;
    std::string first;
    for (size_t i = 0; i < c.plan.members.size(); ++i) {
        const uint32_t coord = c.plan.members[i].coord;
        TtDsv41HeadMember share;
        uint32_t flag;
        read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_MEMBER_ADDR, &share, sizeof(share));
        read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_BESTS_FLAG_ADDR, &flag, sizeof(flag));
        if (share.tiles == 0u || flag == layer) {
            continue;
        }
        first += behind++ < 4u ? " " + std::to_string(i) + " (" + worker_name(chip, coord) + ")" : "";
    }
    std::string report =
        behind ? "\n  chip " + std::to_string(chip) + " head: every part counted, " + std::to_string(behind) +
                     " members with a share have not flagged their rows' bests (in their last loads' packs, a "
                     "draft step's Markov part or their sampling pass), the first:" +
                     first
               : "";
    // A team whose line is not whole: the members whose flags its last member still waits for.
    for (uint32_t team = 0; team < TT_DSV41_CHIP_EXPERTS; ++team) {
        const uint32_t last = c.plan.members[(team + 1u) * c.plan.team - 1u].coord;
        std::vector<uint32_t> flags(4u * c.plan.team);
        uint32_t whole;
        read_tile_bytes(api, chip, last, TT_DSV41_HEAD_TEAM_FLAG_ADDR, &whole, sizeof(whole));
        read_tile_bytes(api, chip, last, TT_DSV41_HEAD_TEAM_FLAGS_ADDR, flags.data(), flags.size() * 4u);
        if (whole == layer) {
            continue;
        }
        std::string waits;
        for (uint32_t i = 0; i < c.plan.team; ++i) {
            const size_t n = team * c.plan.team + i;
            waits += flags[4u * i] == layer
                         ? ""
                         : " " + std::to_string(n) + " (" + worker_name(chip, c.plan.members[n].coord) + ")";
        }
        report += "\n  chip " + std::to_string(chip) + " head: team " + std::to_string(team) +
                  "'s line is not whole at its last member (" + worker_name(chip, last) + "): " +
                  (waits.empty() ? "every member's flag is in, it pulls or merges their lines"
                                 : "it waits for the flags of members" + waits);
    }
    return report;
}

// A draft step's head on chip `chip` once every member has counted the last part, its owners in turn
// `turn` of nonce `layer`: its members that have not read that turn's Markov part's x, the first few with the halves
// whose flag (`layer`) they lack, each holder's step and the places whose shares a last part's holder lacks
// (dsv41_markov_helper_flag). None for a chip whose members have all read it.
static std::string dsv41_head_markov_report(TtSimApi &api, size_t chip, const Dsv41StepChip &c, uint32_t users,
                                            uint32_t turn, uint32_t layer) {
    const uint32_t halves = dsv41_shared_halves(dsv41_shape(users).block_rows);
    uint32_t behind = 0;
    std::string first;
    for (size_t i = 0; i < c.plan.members.size(); ++i) {
        const uint32_t coord = c.plan.members[i].coord;
        uint32_t counted, flags[2u * 4u];
        read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_STATE_ADDR, &counted, sizeof(counted));
        read_tile_bytes(api, chip, coord, dsv41_markov_flag(0u), flags, sizeof(flags));
        if (counted != TT_DSV41_LOGITS_PARTS + turn || behind++ >= 4u) {
            continue;
        }
        std::string lacks;
        for (uint32_t h = 0; h < halves; ++h) {
            lacks += flags[4u * h] == layer ? "" : " " + std::to_string(h);
        }
        first += " " + std::to_string(i) + " (" + worker_name(chip, coord) + ")" +
                 (lacks.empty() ? " has every half's flag and is in the part's unpacks"
                                : " waits for the Markov x of half" + lacks) +
                 ";";
    }
    if (behind == 0u) {
        return "";
    }
    std::string report =
        "\n  chip " + std::to_string(chip) + " head: " + std::to_string(behind) + " members have not read turn " +
        std::to_string(turn) + "'s Markov part's x, the first:" + first + " the holders (half.place at member: step; " +
        std::to_string(TT_DSV41_HEAD_HOLDER_MARKOV) +
        ": its users' embed rows or its own parts' packs awaited, or its share being made and sent, the last " +
        "part's the other shares or part " + std::to_string(TT_DSV41_LOGITS_PARTS - TT_DSV41_HEAD_X_SLOTS) +
        "'s count awaited or its x being cast; " + std::to_string(TT_DSV41_HEAD_HOLDER_TURN) +
        ": a later turn's, its chip's column owners' turn words awaited, or as before):";
    for (const auto &[at, index] : dsv41_head_holders(c.plan, users)) {
        const uint32_t coord = c.plan.members[at].coord, q = index % TT_DSV41_BLOCK_CHIPS;
        uint32_t state[2];
        read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_STATE_ADDR, state, sizeof(state));
        report += " " + std::to_string(index / TT_DSV41_BLOCK_CHIPS) + "." + std::to_string(q) + " at " +
                  std::to_string(at) + ": " + std::to_string(state[1]);
        if (q + 1u != TT_DSV41_LOGITS_PARTS) {
            continue;
        }
        uint32_t shares[(TT_DSV41_LOGITS_PARTS - 1u) * 4u];
        read_tile_bytes(api, chip, coord, dsv41_markov_helper_flag(0u), shares, sizeof(shares));
        std::string lacks;
        for (uint32_t part = 0; part + 1u < TT_DSV41_LOGITS_PARTS; ++part) {
            lacks += shares[4u * part] == layer ? "" : " " + std::to_string(part);
        }
        report += lacks.empty() ? " (every share in)" : " (lacks the shares of places" + lacks + ")";
    }
    return report;
}

// A looped launch's tile at `coord` on `chip`'s kinds' sampling modes as one, as its firmware reads its kinds' stores
// (dsv41_launch_sampling). A launch without a loop lays no store, no cut word and no edit.
static uint32_t dsv41_tile_sampling(TtSimApi &api, size_t chip, uint32_t coord) {
    uint32_t sampling = TT_DSV41_SAMPLING_PLAIN;
    for (uint32_t kind = 0; kind < TT_DSV41_STEP_KINDS; ++kind) {
        uint32_t mode = 0;
        read_tile_bytes(api, chip, coord, dsv41_kind_store(kind) + uint32_t(offsetof(TtDsv41KindStore, sampling_mode)),
                        &mode, sizeof(mode));
        sampling |= mode;
    }
    return sampling;
}

// The request lines of the column owner at `coord` on `chip` that an accept does not serve (dsv41_request_served on
// its users' lines' positions, its cut words and edits by the tile's own modes), for a launch that did not finish;
// none where
// it serves them all.
static std::string dsv41_requests_report(TtSimApi &api, size_t chip, uint32_t coord, uint32_t users) {
    std::vector<TtDsv41UserLine> lines(dsv41_column_rows(dsv41_shape(users)) / dsv41_shape(users).user_rows);
    std::vector<TtDsv41UserRequest> requests(lines.size());
    read_tile_bytes(api, chip, coord, dsv41_owner_user_line(0u), lines.data(), lines.size() * sizeof(TtDsv41UserLine));
    read_tile_bytes(api, chip, coord, dsv41_owner_request(0u), requests.data(),
                    requests.size() * sizeof(TtDsv41UserRequest));
    const uint32_t sampling = dsv41_tile_sampling(api, chip, coord);
    std::string report;
    for (size_t u = 0; u < lines.size(); ++u) {
        report += dsv41_request_served(requests[u], lines[u].position, sampling)
                      ? ""
                      : "; its user " + std::to_string(u) + " at position " + std::to_string(lines[u].position) +
                            " has the request line " + dsv41_request_text(requests[u]) + ", which it does not serve";
    }
    return report;
}

// Chip `chip`'s column owners whose head is not whole, at `users` rows a chip, the chip at place `place` of its
// block: the teams whose lines an owner waits for, or the other places whose records of the exchange (and which of
// their pieces), or its accept, which waits for nothing. None for a chip whose owners are done.
static std::string dsv41_head_owners_report(TtSimApi &api, size_t chip, const Dsv41StepChip &c, uint32_t users,
                                            uint32_t place) {
    const uint32_t pieces = dsv41_table_pieces(dsv41_hc_table, dsv41_column_rows(dsv41_shape(users)));
    uint32_t layer;
    read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_ATTN_DONE_ADDR, &layer, sizeof(layer));
    std::string report;
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        uint32_t state[4], flags[TT_DSV41_CHIP_EXPERTS * 4u];
        read_tile_bytes(api, chip, c.owners[o], TT_DSV41_OWNER_HEAD_STATE_ADDR, state, sizeof(state));
        read_tile_bytes(api, chip, c.owners[o], TT_DSV41_OWNER_HEAD_FLAGS_ADDR, flags, sizeof(flags));
        if (state[0] == layer) {
            continue;
        }
        const uint32_t turn = dsv41_head_owner_turn(api, chip, c.owners[o], layer);
        std::string waits;
        for (uint32_t team = 0; team < TT_DSV41_CHIP_EXPERTS && state[1] == TT_DSV41_OWNER_HEAD_TEAMS; ++team) {
            waits += flags[4u * team] == tt_nonce_add(layer, turn) ? "" : " " + std::to_string(team);
        }
        for (uint32_t i = 0; i < pieces * TT_DSV41_BLOCK_CHIPS && state[1] == TT_DSV41_OWNER_HEAD_PLACES; ++i) {
            const uint32_t piece = i / TT_DSV41_BLOCK_CHIPS, from = i % TT_DSV41_BLOCK_CHIPS;
            uint32_t flag;
            read_tile_bytes(api, chip, c.owners[o], dsv41_owner_piece_flag(state[3], piece, from), &flag, sizeof(flag));
            waits += from == place || flag == state[2] ? "" : " " + std::to_string(from) + "." + std::to_string(piece);
        }
        report +=
            "\n  chip " + std::to_string(chip) + " head: column owner " + std::to_string(o) + " (" +
            worker_name(chip, c.owners[o]) + ") " +
            (turn ? "in turn " + std::to_string(turn) + " of a draft step's Markov head " : "") +
            (state[1] == TT_DSV41_OWNER_HEAD_ACCEPT
                 ? "has its rows' bests and not its commit line: its accept waits for nothing (its own token "
                   "line, request lines and rows' bests), so it is in it or it failed its job: at an anchor past the "
                   "vocabulary, at request lines its block's chips do not hold alike (its failure's line), or at one "
                   "it does not serve" +
                       dsv41_requests_report(api, chip, c.owners[o], users)
                 : "has not its rows' bests: " +
                       (state[1] == TT_DSV41_OWNER_HEAD_TEAMS ? "it waits for the lines of teams" + waits
                        : state[1] == TT_DSV41_OWNER_HEAD_PLACES
                            ? "its records are out, it waits for the records of (place.piece)" + waits
                            : "it is at step " + std::to_string(state[1]) + " (0: its routes or passes not done)"));
    }
    return report;
}

// Where a launch with a head that did not finish stands in it (none for a launch without): how many chips' members
// have all counted the last part and which of theirs have not flagged their rows' bests, and of each other chip
// router tile 0's counts (the chip's members in the head and
// done with each part of the end's x), the members by the parts they have counted, the first few behind the most
// with the parts whose flags they hold, and each holder's step (TT_DSV41_HEAD_HOLDER_*: 1 its router tile's relay
// awaited, 2 its part's count awaited, 3 the last part's holder waiting for every tile's relay, 4 casting, 5 done, 6
// a draft step's holder at its share of the Markov x). A draft step's members that have not read their Markov part's
// x are named with the halves whose flag they lack (dsv41_head_markov_report).
std::string dsv41_head_report(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    std::string report;
    uint32_t done = 0;
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        const Dsv41StepChip &c = step.chips[chip];
        TtDsv41RouterTile tile;
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_TILE_ADDR, &tile, sizeof(tile));
        if (!(tile.step_ends & TT_DSV41_STEP_HEAD)) {
            continue;
        }
        uint32_t counts[(1u + TT_DSV41_LOGITS_PARTS) * 4u];
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_HEAD_IN_ADDR, counts, sizeof(counts));
        if (counts[4u * TT_DSV41_LOGITS_PARTS] == c.plan.members.size()) {
            ++done;
            uint32_t layer;
            read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_ATTN_DONE_ADDR, &layer, sizeof(layer));
            // A draft launch's head: the turn the chip's owners are in, the later of theirs, is the one its members
            // may be behind in.
            uint32_t turn = 0;
            for (uint32_t o = 0; dsv41_head_later_turns() && o < TT_DSV41_CHIP_OWNERS; ++o) {
                turn = std::max(turn, dsv41_head_owner_turn(api, chip, c.owners[o], layer));
            }
            if (dsv41_head_later_turns()) {
                report += dsv41_head_markov_report(api, chip, c, users, turn, tt_nonce_add(layer, turn));
            }
            report += dsv41_head_bests_report(api, chip, c, tt_nonce_add(layer, turn)) +
                      dsv41_head_owners_report(api, chip, c, users, step.places[chip] % TT_DSV41_BLOCK_CHIPS);
            continue;
        }
        report += "\n  chip " + std::to_string(chip) + " head: of " + std::to_string(c.plan.members.size()) +
                  " members, " + std::to_string(counts[0]) + " in the head; done with parts 0 to 7:";
        for (uint32_t p = 0; p < TT_DSV41_LOGITS_PARTS; ++p) {
            report += " " + std::to_string(counts[4u * (1u + p)]);
        }
        const std::map<uint32_t, uint32_t> holders = dsv41_head_holders(c.plan, users);
        std::map<uint32_t, uint32_t> by_counted;
        std::vector<std::array<uint32_t, 3>> states(c.plan.members.size());
        uint32_t in = 0, shares = 0;
        for (size_t i = 0; i < states.size(); ++i) {
            TtDsv41HeadMember share;
            read_tile_bytes(api, chip, c.plan.members[i].coord, TT_DSV41_HEAD_STATE_ADDR, states[i].data(), 12u);
            read_tile_bytes(api, chip, c.plan.members[i].coord, TT_DSV41_HEAD_MEMBER_ADDR, &share, sizeof(share));
            ++by_counted[states[i][0]];
            in += states[i][2];
            shares += share.tiles != 0u;
        }
        report += "; " + std::to_string(in) + " members say they are in, " + std::to_string(shares) +
                  " have a share of the head (a member behind with the next part's flags in waits for its weights "
                  "or its matmul); members by parts counted:";
        for (const auto &[counted, n] : by_counted) {
            report += " " + std::to_string(counted) + "x" + std::to_string(n);
        }
        const uint32_t most = by_counted.rbegin()->first;
        uint32_t listed = 0;
        for (size_t i = 0; i < states.size() && listed < 4u; ++i) {
            if (states[i][0] == most) {
                continue;
            }
            uint32_t flags[TT_DSV41_LOGITS_PARTS * 2u * 4u];
            read_tile_bytes(api, chip, c.plan.members[i].coord, TT_DSV41_HEAD_FLAGS_ADDR, flags, sizeof(flags));
            report += "; member " + std::to_string(i) + " (" + worker_name(chip, c.plan.members[i].coord) +
                      ") counted " + std::to_string(states[i][0]) + ", flags in (part.half):";
            for (uint32_t k = 0; k < TT_DSV41_LOGITS_PARTS * 2u; ++k) {
                report += flags[4u * k] ? " " + std::to_string(k / 2u) + "." + std::to_string(k % 2u) : "";
            }
            ++listed;
        }
        report += "; holders (half.place at member: step):";
        for (const auto &[at, index] : holders) {
            report += " " + std::to_string(index / TT_DSV41_BLOCK_CHIPS) + "." +
                      std::to_string(index % TT_DSV41_BLOCK_CHIPS) + " at " + std::to_string(at) + ": " +
                      std::to_string(states[at][1]);
        }
    }
    return done ? "\n  the head's last part counted by every member on " + std::to_string(done) + " chips" + report
                : report;
}

// Where the checked rows of a block lie in an x part (TtDsv41LogitsJob's layout, a router tile's spans'): `want` the
// part's bytes of those rows and `mask` 0xFF at them.
struct Dsv41HeadPart {
    std::vector<uint8_t> want, mask;
};

// Block row `row`'s place slice `values` (BF16) into `part`, each K chunk's exponent and datums as the packer rounds
// them (check_dsv41_spans_row's layout).
static void dsv41_head_part_row(Dsv41HeadPart &part, uint32_t block_rows, uint32_t row, const uint16_t *values) {
    constexpr uint32_t section = TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS;
    const uint32_t h = dsv41_row_half(block_rows, row), r = row - dsv41_half_first(block_rows, h);
    const uint32_t blocks = dsv41_shared_half_rows(block_rows) / TT_MVMUL_TILE_DIM;
    const uint32_t x_bytes = dsv41_logits_x_section_bytes(block_rows), exps = section * blocks * 16u;
    for (uint32_t c = 0; c < TT_DSV41_ROUTER_CHUNKS; ++c) {
        const uint32_t base = (2u * h + c / section) * x_bytes, at = (c % section * blocks + r / 16u) * 16u + r % 16u;
        dsv41_bfp8_pack16(values + 16u * c, &part.want[base + at], &part.want[base + exps + at * 16u]);
        part.mask[base + at] = 0xFFu;
        std::fill_n(part.mask.begin() + base + exps + at * 16u, 16u, uint8_t(0xFFu));
    }
}

// Block row `row`'s x of a draft step's Markov part into `part`, x slot 0's bytes of the part's sections
// (dsv41_markov_x_section_bytes): `values` are BF16, [K chunk][16], a chunk's BFP8 under one exponent.
static void dsv41_head_markov_row(Dsv41HeadPart &part, uint32_t block_rows, uint32_t row, const uint16_t *values) {
    constexpr uint32_t section = TT_DSV41_MARKOV_SECTION_CHUNKS;
    const uint32_t h = dsv41_row_half(block_rows, row), r = row - dsv41_half_first(block_rows, h);
    const uint32_t blocks = dsv41_shared_half_rows(block_rows) / TT_MVMUL_TILE_DIM;
    for (uint32_t c = 0; c < TT_DSV41_MARKOV_CHUNKS; ++c) {
        const uint32_t base = (2u * h + c / section) * dsv41_markov_x_section_bytes(block_rows);
        const uint32_t exponent = base + dsv41_shared_x_exponent(blocks, c % section, r),
                       datums = base + dsv41_shared_x_datums(section, blocks, c % section, r);
        dsv41_bfp8_exact16(values + 16u * c, &part.want[exponent], &part.want[datums]);
        part.mask[exponent] = 0xFFu;
        std::fill_n(part.mask.begin() + datums, 16u, uint8_t(0xFFu));
    }
}

static double dsv41_head_median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return dsv41_median(v, "the head's times");
}

// Each state's user's rows' two greatest logits of a launch's head (`tops`: [chip][block row], each chip's members'
// as read), merged over its block's chips: what a greedy row's token won by. A member's value is its row's logit
// before the row's norm scale (`tables`: the blocks' row tables), told beside it.
static void dsv41_head_tops_report(const Dsv41Step &step, uint32_t users,
                                   const std::vector<std::vector<Dsv41TopTwo>> &tops,
                                   const std::vector<std::vector<TtDsv41HeadRow>> &tables) {
    const uint32_t user_rows = dsv41_shape(users).user_rows;
    for (size_t at = 0; at < dsv41_bench_states.size(); ++at) {
        const Dsv41BenchState &state = dsv41_bench_states[at];
        if (!state.placed) {
            continue;
        }
        std::string text;
        for (uint32_t j = 0; j < user_rows; ++j) {
            Dsv41TopTwo top = dsv41_top_two_none;
            for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
                const Dsv41TopTwo &held =
                    tops[step.block_chips[state.block * TT_DSV41_BLOCK_CHIPS + p]][state.block_user * user_rows + j];
                dsv41_top_two_take(top, held[0]);
                dsv41_top_two_take(top, held[1]);
            }
            char row[144];
            std::snprintf(row, sizeof(row), "%s row %u: %u at %08x (%.6f), %u at %08x (%.6f), scale %.6g", j ? ";" : "",
                          j, top[0].token, top[0].value, double(std::bit_cast<float>(top[0].value)), top[1].token,
                          top[1].value, double(std::bit_cast<float>(top[1].value)),
                          double(std::bit_cast<float>(tables[state.block][state.block_user * user_rows + j].scale)));
            text += row;
        }
        std::printf("dsv41 state: entry %zu, chip %u's user %u, its rows' two greatest logits at the members after "
                    "this launch's head, token at FP32 bits (value), then the row's norm scale:%s\n",
                    at, state.chip, state.chip_user, text.c_str());
    }
}

// The tested rows of a verify's head under --head-filters, [block][block row]: a tested row's logits by token as its
// block's members hold them (dsv41_check_head_logits fills them), none for an untested row. A row is tested as its
// column owner decides it: a tested user's sampled row whose cut words ask a test (dsv41_cut_tests).
using Dsv41FilterLogits = std::vector<std::vector<std::vector<uint32_t>>>;
constexpr uint32_t dsv41_filter_no_logit = 0xFFFFFFFFu;
static Dsv41FilterLogits dsv41_filter_logits(uint32_t users, const std::vector<std::vector<TtDsv41HeadRow>> &tables) {
    const uint32_t block_rows = dsv41_shape(users).block_rows, user_rows = dsv41_shape(users).user_rows;
    Dsv41FilterLogits tested(tables.size(), std::vector<std::vector<uint32_t>>(block_rows));
    for (size_t i = 0; dsv41_head_filter_rounds() != 0u && i < tables.size() * block_rows; ++i) {
        const uint32_t block = uint32_t(i / block_rows), row = uint32_t(i % block_rows);
        const Dsv41RequestCut cut = dsv41_bench_cut(block, row / user_rows);
        if (tables[block][row].tau != 0u && dsv41_cut_tests(cut.top_k, cut.mass, TT_DSV41_VOCAB)) {
            tested[block][row].assign(TT_DSV41_VOCAB, dsv41_filter_no_logit);
        }
    }
    return tested;
}

// What a tested row's rounds leave at its column owners, by the proxy on the row's logits: each round's part of the
// block's vocabulary, the test that stood (TT_DSV41_FILTER_TESTS: none, the row fell to its top) and the row's token.
struct Dsv41FilterWant {
    uint32_t block, row;
    std::array<TtDsv41FilterPart, TT_DSV41_FILTER_ROUNDS> part;
    uint32_t stood, token;
};

// A tested row's rounds as its block's tiles make them (dsv41.h, TT_DSV41_FILTER_ROUNDS) on its logits `logits`,
// its table's row `state` and its request's cut words: each round's row as the owners lay it
// (dsv41_filter_round_row) with the holder's rtau, its part the proxy's parts of runs of a member's tiles as one.
// Held to the reference on the same logits (dsv41_filter_pick under --head-filters' top_k and top_p): the token,
// the top, each candidate with its logit, its count above and their mass, and the whole.
static Dsv41FilterWant dsv41_filter_want(uint32_t block, uint32_t row, const TtDsv41HeadRow &state,
                                         const Dsv41RequestCut &cut, const std::vector<uint32_t> &logits) {
    constexpr uint32_t run = TT_DSV41_HEAD_MAX_TILES * TT_MVMUL_TILE_DIM, tests = TT_DSV41_FILTER_TESTS;
    const auto fail = [&](const std::string &what) {
        throw std::runtime_error("dsv41 step: the head's test rounds of block " + std::to_string(block) + "'s row " +
                                 std::to_string(row) + ": " + what);
    };
    if (std::find(logits.begin(), logits.end(), dsv41_filter_no_logit) != logits.end()) {
        fail("no member's share holds one of its tokens' logits");
    }
    const Dsv41SampleRow sampled{state.tau, {state.k0, state.k1}};
    const uint32_t rtau = dsv41_sample_rtau(state.tau);
    Dsv41FilterWant want{block, row, {}, 0u, 0u};
    for (uint32_t r = 0; r < TT_DSV41_FILTER_ROUNDS; ++r) {
        TtDsv41FilterRow of =
            dsv41_filter_round_row(r, true, r ? want.part[0].next_logit : 0u, r ? want.part[r - 1u].next_logit : 0u);
        of.rtau = of.greedy ? 0u : rtau;
        want.part[r] = dsv41_filter_part_none;
        for (uint32_t first = 0; first < TT_DSV41_VOCAB; first += run) {
            dsv41_filter_part_add(
                want.part[r], dsv41_filter_member_part(std::min(run, TT_DSV41_VOCAB - first), first,
                                                       dsv41_filter_read_row(of, sampled), of.rtau, of.top,
                                                       of.candidate, [&](uint32_t i) { return logits[first + i]; }));
        }
    }
    while (want.stood < tests && !dsv41_filter_stands(want.part[2u + want.stood], cut, TT_DSV41_VOCAB)) {
        ++want.stood;
    }
    const bool fell = want.stood == tests, massed = cut.mass != 0u;
    want.token = want.part[fell ? 0u : 1u + want.stood].next.token;
    const Dsv41HeadFilters &asked = *dsv41_bench_head.filters;
    const Dsv41FilterRow reference{logits.data(), TT_DSV41_VOCAB,
                                   nullptr,       {state.tau, rtau, 0u, 0u},
                                   asked.top_k,   std::bit_cast<uint32_t>(asked.top_p),
                                   nullptr,       dsv41_filter_noised,
                                   &sampled};
    const Dsv41Filtered picked = dsv41_filter_pick(reference);
    bool same = picked.error == Dsv41FilterError::none && picked.token == want.token && picked.fell == fell &&
                picked.candidates == (fell ? tests : want.stood + 1u) && picked.top == want.part[0].next_logit &&
                picked.top_token == want.part[0].next.token;
    for (uint32_t c = 0; same && c < picked.candidates; ++c) {
        const TtDsv41FilterPart &from = want.part[1u + c], &test = want.part[2u + c];
        same = picked.candidate[c].token == from.next.token && picked.candidate[c].logit == from.next_logit &&
               picked.candidate[c].above == test.above && picked.candidate[c].mass == (massed ? test.mass : 0u) &&
               picked.whole == (massed ? test.whole : 0u);
    }
    if (!same) {
        fail("the tiles' rounds give token " + std::to_string(want.token) + " (test " + std::to_string(want.stood) +
             " stood, " + std::to_string(tests) + ": none), the reference token " + std::to_string(picked.token) +
             " of " + std::to_string(picked.candidates) + " candidates (fell " + std::to_string(picked.fell) +
             "), or a candidate, its count, its mass or the whole differs");
    }
    return want;
}

// Every tested row's rounds by the proxy (dsv41_filter_want), on `tested`, the rows' logits.
static std::vector<Dsv41FilterWant> dsv41_filter_wants(uint32_t users,
                                                       const std::vector<std::vector<TtDsv41HeadRow>> &tables,
                                                       const Dsv41FilterLogits &tested) {
    const uint32_t user_rows = dsv41_shape(users).user_rows;
    std::vector<Dsv41FilterWant> wants;
    for (uint32_t block = 0; block < tested.size(); ++block) {
        for (uint32_t row = 0; row < tested[block].size(); ++row) {
            if (!tested[block][row].empty()) {
                wants.push_back({block, row, {}, 0u, 0u});
            }
        }
    }
    host_parallel(wants.size(), [&](size_t i) {
        const uint32_t block = wants[i].block, row = wants[i].row;
        wants[i] = dsv41_filter_want(block, row, tables[block][row], dsv41_bench_cut(block, row / user_rows),
                                     tested[block][row]);
    });
    return wants;
}

// A tested row's edits in its rounds `want`, which read its logits with the edits' values in them: a banned token
// is no round's best above and not the row's token; a forced one is the row's top, its first candidate and its
// token. Returns the entries held so.
static size_t dsv41_filter_edits_held(const Dsv41FilterWant &want, const Dsv41RowEdits &edits) {
    for (uint32_t e = 0; e < edits.count; ++e) {
        const uint32_t token = edits.edits[e].token;
        const bool best = std::any_of(want.part.begin(), want.part.end(),
                                      [&](const TtDsv41FilterPart &part) { return part.next.token == token; });
        const bool forced = edits.edits[e].value == dsv41_edit_force;
        const bool tops = want.token == token && want.part[0].next.token == token && want.part[1].next.token == token;
        if (forced ? !tops : best || want.token == token) {
            throw std::runtime_error("dsv41 step: the head's test rounds of block " + std::to_string(want.block) +
                                     "'s row " + std::to_string(want.row) + ": its " +
                                     (forced ? "forced token " : "banned token ") + std::to_string(token) +
                                     (forced ? " is not its top, its first candidate and its token (token "
                                             : " is a round's best above or its token (token ") +
                                     std::to_string(want.token) + ")");
        }
    }
    return edits.count;
}

// A verify's test rounds at the column owners (dsv41.h, TT_DSV41_OWNER_FILTER_ROUND_ADDR), after its launch: at
// every chip of a tested row's block, the row's owner's kept part of each round against the proxy's (`wants`), bit
// for bit. The row's token is held with its best (dsv41_check_head_owners). Returns the values compared; prints
// what the rounds met.
static size_t dsv41_check_head_filters(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                       const std::vector<Dsv41FilterWant> &wants) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, rounds = TT_DSV41_FILTER_ROUNDS, owners = TT_DSV41_CHIP_OWNERS;
    if (dsv41_head_filter_rounds() == 0u) {
        return 0u;
    }
    const uint32_t column_rows = dsv41_column_rows(dsv41_shape(users)), user_rows = dsv41_shape(users).user_rows;
    host_parallel(step.chips.size(), [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        std::vector<TtDsv41FilterPart> kept(size_t(owners) * rounds * TT_DSV41_COLUMN_ROWS);
        for (uint32_t o = 0; o < owners; ++o) {
            read_tile_bytes(api, chip, c.owners[o], dsv41_owner_filter_part(0u, 0u),
                            kept.data() + size_t(o) * rounds * TT_DSV41_COLUMN_ROWS,
                            size_t(rounds) * TT_DSV41_COLUMN_ROWS * sizeof(TtDsv41FilterPart));
        }
        for (size_t i = 0; i < wants.size() * rounds; ++i) {
            const Dsv41FilterWant &want = wants[i / rounds];
            const uint32_t round = uint32_t(i % rounds), o = want.row / column_rows;
            const TtDsv41FilterPart
                &got = kept[(size_t(o) * rounds + round) * TT_DSV41_COLUMN_ROWS + want.row % column_rows],
                &proxy = want.part[round];
            if (want.block != step.places[chip] / places || std::memcmp(&got, &proxy, sizeof(proxy)) == 0) {
                continue;
            }
            char text[480];
            std::snprintf(text, sizeof(text),
                          "dsv41 step: the head's test rounds at chip %zu's column owner %u: round %u of block %u's "
                          "row %u kept %u above of mass %llu in a whole of %llu, the best above token %u at %08x of "
                          "logit %08x; the proxy has %u, %llu, %llu, %u, %08x, %08x",
                          chip, o, round, want.block, want.row, got.above, (unsigned long long)got.mass,
                          (unsigned long long)got.whole, got.next.token, got.next.value, got.next_logit, proxy.above,
                          (unsigned long long)proxy.mass, (unsigned long long)proxy.whole, proxy.next.token,
                          proxy.next.value, proxy.next_logit);
            throw std::runtime_error(text);
        }
    });
    std::array<size_t, TT_DSV41_FILTER_TESTS + 1u> stood{};
    size_t moved = 0, edited = 0;
    for (const Dsv41FilterWant &want : wants) {
        ++stood[want.stood];
        moved += want.token != want.part[1].next.token;
        edited += dsv41_filter_edits_held(want, dsv41_bench_user_edits(want.block, want.row / user_rows));
    }
    const Dsv41HeadFilters &asked = *dsv41_bench_head.filters;
    const size_t values = wants.size() * places * rounds * 6u;
    std::printf("dsv41 step: the head's test rounds (top_k %u, top_p %g%s): %zu tested rows a Galaxy; at each row's "
                "column owner on its block's 8 chips each of the %u rounds' parts (the count above, their mass, the "
                "whole, the best above, its token and its logit) is the proxy's bit for bit, %zu values, and the "
                "proxy's rounds on the members' logits equal the reference's pick (token, top, candidates, counts, "
                "masses); the first candidate stood in %zu rows, the second in %zu, the third in %zu, %zu fell to "
                "their top; %zu rows' token is not round 1's; %zu edits of tested rows held in their rounds (a "
                "banned token no round's best above nor the row's token, a forced one its top, first candidate and "
                "token)\n",
                asked.top_k, double(asked.top_p),
                asked.temperature ? (", temperature " + std::to_string(*asked.temperature)).c_str() : "", wants.size(),
                rounds, values, stood[0], stood[1], stood[2], stood[3], moved, edited);
    return values;
}

// A count of rows by their sampling: greedy (tau 0) and sampled.
struct Dsv41HeadRows {
    size_t greedy = 0, sampled = 0;

    // Sampled rows whose token is not their greatest logit's: the noise decided.
    size_t moved = 0;
    // The rows' edits read at their values in their tokens' logits, each at the one member that holds its token.
    size_t edited = 0;
    // The rows' near ties' entries read as the proxy's logit of their token raised by their value, each at the one
    // member that holds its token.
    size_t neared = 0;

    void add(uint32_t tau) {
        ++(tau ? sampled : greedy);
    }
};

// A checked row's logits of vocabulary tile `tile` as its members keep them after a draft launch's Markov turns
// (dsv41.h, dsv41_markov_flag), from `logits`, the head's parts' sums: each turn's part's sums added by the packer in
// turn, the sums of the row's own turn's x `x` in the turn of its row of its user and a zero x's (`zero`) in the
// others. The row function adds the own turn's alone: `turn.own` takes that form, which must differ from the device's
// only where a logit is a zero of the other sign, counted into `signs`. A row past the turns run
// (TT_DSV41_MARKOV_TURNS_RUN) takes zero sums alone, and its own form is the head's logits, not `turn.own`'s.
static std::array<uint32_t, 16> dsv41_head_turns_kept(const Dsv41HeadTurn &turn, uint32_t block, uint32_t row,
                                                      uint32_t tile, const std::array<uint32_t, 16> &logits,
                                                      const std::vector<uint16_t> &x,
                                                      const std::array<uint32_t, 16> &zero, size_t &signs) {
    // The row's own turn is its row among its stream's (dsv41_turn_row), where a turn runs on it.
    const uint32_t turns = dsv41_turns_run(dsv41_bench_pairs());
    const uint32_t mine = dsv41_stream_row(dsv41_bench_pairs(), TT_DSV41_MARKOV_USER_ROWS, row);
    const bool runs = mine < turns;
    const std::array<uint32_t, 16> own = runs ? turn.sums(tile, x) : zero;
    std::array<uint32_t, 16> kept = logits, alone = logits;
    for (uint32_t t = 0; t < turns; ++t) {
        const std::array<uint32_t, 16> &sums = t == mine ? own : zero;
        std::transform(kept.begin(), kept.end(), sums.begin(), kept.begin(), pack_l1_acc_fp32_proxy);
    }
    if (runs) {
        std::transform(logits.begin(), logits.end(), own.begin(), alone.begin(), pack_l1_acc_fp32_proxy);
    }
    for (uint32_t i = 0; i < kept.size(); ++i) {
        if (kept[i] == alone[i]) {
            continue;
        }
        if ((kept[i] | alone[i]) << 1) {
            char text[240];
            std::snprintf(text, sizeof(text),
                          "dsv41 draft: the zero adds of the turns block %u's row %u does not own change its kept "
                          "logit %u of vocabulary tile %u from %08x to %08x: more than a zero's sign",
                          block, row, i, tile, alone[i], kept[i]);
            throw std::runtime_error(text);
        }
        ++signs;
    }
    if (turn.own && runs) {
        turn.own(block, row, tile, alone);
    }
    return kept;
}

// The members' logits and bests after a head's launch of `passes` passes, against the proxy on the end's x (`parts`:
// each block's 8 parts of x, the checked rows' bytes in them; `scaled`: those rows) and the launch's head (the
// synthetic one, or on a load's slots the set's, dsv41_bench_head_tiles): at every
// member with a share one tile's logits of one checked row, and at a sample of each chip's (its first member of 9
// tiles and of 8, its first attention holder and its first summer; every member of a block of one user a chip) every
// tile's of every checked row. Then at every member with a share each block row's best (`tables`: the blocks' row
// tables) against the sampling proxy on the member's logits as read under the row's edits (dsv41_bench_row_edits),
// which at a member of the sample are the proxy's for the checked rows, and the layer of the launch's last lines in the
// line's flag (dsv41_head_lines_layer). `lines` takes those lines as checked ([chip][member][block row], a member with
// no share's of no token), `tested` each tested row's logits by token (dsv41_filter_logits). With `turn`, a draft
// launch's Markov turns, the logits are those the turns' parts leave (dsv41_head_turns_kept on `turn_x`, each block's
// checked rows' own turns' x) and every member is of the sample. Returns the values compared; prints the pass's times.
static size_t dsv41_check_head_logits(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                      const Dsv41HeadOptions &head,
                                      const std::vector<std::array<Dsv41HeadPart, TT_DSV41_LOGITS_PARTS>> &parts,
                                      const std::vector<std::vector<bool>> &scaled,
                                      const std::vector<std::vector<TtDsv41HeadRow>> &tables,
                                      std::vector<std::vector<TtDsv41Sample>> &lines, const Dsv41HeadTurn *turn,
                                      const std::vector<std::vector<std::vector<uint16_t>>> &turn_x,
                                      Dsv41FilterLogits &tested) {
    constexpr uint32_t stamp_words = 4u * TT_DSV41_MEMBER_JOBS;
    const uint32_t block_rows = dsv41_shape(users).block_rows;
    const uint32_t format = head.bfp8 ? TT_EP32_WEIGHTS_BFP8 : TT_EP32_WEIGHTS_BF16;
    const bool every = turn || block_rows == dsv41_block_rows(TT_DSV41_MIN_USER_ROWS);
    const size_t chips = step.chips.size();
    struct Times {
        std::vector<double> pass, x_wait, w_wait, ahead, last, logits, bests, sampling;
        std::array<std::vector<double>, bh_noc_rows> row_wait;
        double chip = 0, after = 0, one_slot = 0, bytes = 0, seconds = 0, done = 0;
    };
    std::vector<Times> times(chips);
    std::vector<size_t> compared(chips), whole(chips), shares(chips), rows_checked(chips), zero_signs(chips);
    std::vector<Dsv41HeadRows> bests(chips), proxied(chips);
    const std::vector<uint16_t> zero_x(dsv41_dram_markov_rank);
    // [chip][block row]: a state's user's rows' two greatest logits of the chip's members (dsv41_head_tops_report).
    const bool tells_tops = !turn && dsv41_step_tells_ids();
    const uint32_t user_rows = dsv41_shape(users).user_rows;
    std::vector<std::vector<Dsv41TopTwo>> tops(chips, std::vector<Dsv41TopTwo>(block_rows, dsv41_top_two_none));
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS,
                       tile = step.places[chip] % TT_DSV41_BLOCK_CHIPS * dsv41_dram_head_tiles;
        const std::vector<TtDsv41HeadMember> members = dsv41_head_shares(c.plan, head);
        lines[chip].assign(members.size() * block_rows, dsv41_sample_none);
        std::vector<uint32_t> rows;
        for (uint32_t row = 0; row < block_rows; ++row) {
            if (scaled[block][row]) {
                rows.push_back(row);
            }
        }
        rows_checked[chip] = rows.size();
        Dsv41Logits l{block_rows, 0u, format, 0u, TT_DSV41_LOGITS_PARTS, {}, {}};
        for (const Dsv41HeadPart &part : parts[block]) {
            l.x.insert(l.x.end(), part.want.begin(), part.want.end());
        }
        const std::map<uint32_t, uint32_t> holders = dsv41_head_holders(c.plan, users);
        const Dsv41Summers summers = dsv41_summers(c.plan, users);
        std::set<size_t> sample;
        const auto first = [&](const auto &is) {
            for (size_t n = 0; n < members.size(); ++n) {
                if (members[n].tiles != 0u && is(n)) {
                    sample.insert(n);
                    return;
                }
            }
        };
        first([&](size_t n) { return members[n].tiles == 9u; });
        first([&](size_t n) { return members[n].tiles == 8u; });
        first([&](size_t n) { return holders.count(uint32_t(n)) != 0u; });
        first([&](size_t n) {
            const auto end = summers.coords.begin() + summers.count;
            return std::find(summers.coords.begin(), end, c.plan.members[n].coord) != end;
        });
        uint32_t relay_first = UINT32_MAX, begin_first = UINT32_MAX, end_last = 0, landed_last = 0,
                 x_first = UINT32_MAX, bests_last = 0;
        for (const uint32_t router : c.routers) {
            uint32_t stamp;
            read_tile_bytes(api, chip, router, TT_DSV41_ROUTER_HEAD_STAMPS_ADDR, &stamp, sizeof(stamp));
            relay_first = std::min(relay_first, stamp);
        }
        // The end's layer, as the router tiles show it once they have relayed its x, on to the last lines'.
        uint32_t layer;
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_ATTN_DONE_ADDR, &layer, sizeof(layer));
        layer = dsv41_head_lines_layer(layer);
        // Each part's longest work at a member: from the later of its x seen and the part before counted to its count.
        std::array<uint32_t, TT_DSV41_LOGITS_PARTS> longest{};
        std::vector<uint32_t> got;
        std::vector<TtDsv41Sample> line(block_rows);
        for (size_t n = 0; n < members.size(); ++n) {
            const TtDsv41HeadMember &m = members[n];
            if (m.tiles == 0u) {
                continue;
            }
            const uint32_t coord = c.plan.members[n].coord,
                           sections = TT_DSV41_LOGITS_PARTS * dsv41_logits_banks(m.tiles);
            l.tiles = m.tiles;
            l.weight_slots = sections;
            l.w =
                dsv41_bench_head_tiles ? dsv41_head_set_bytes(m, tile, dsv41_bench_head_tiles) : std::vector<uint8_t>{};
            for (uint32_t s = 0; !dsv41_bench_head_tiles && s < sections; ++s) {
                const std::vector<uint8_t> bytes = dsv41_head_section_bytes(m, format, tile, s);
                l.w.insert(l.w.end(), bytes.begin(), bytes.end());
            }
            got.resize(size_t(m.tiles) * block_rows * 16u);
            read_tile_bytes(api, chip, coord, TT_DSV41_MOE_WINDOW_ADDR, got.data(), got.size() * 4u);
            const bool all = every || sample.count(n) != 0u;
            std::array<uint32_t, 16> zero_sums{};
            for (uint32_t i = 0; i < m.tiles * rows.size(); ++i) {
                const uint32_t t = i / uint32_t(rows.size()), row = rows[i % rows.size()];
                const uint32_t tile_first = (tile + m.first + t) * TT_MVMUL_TILE_DIM;
                const Dsv41RowEdits edits =
                    turn ? Dsv41RowEdits{} : dsv41_bench_row_edits(block, row, user_rows, tables[block][row].scale);
                // A near tie's token's tile is compared at every member: its logit there is the proxy's, raised.
                const bool near = dsv41_edits_near_tile(edits, tile_first);
                if (!all && !near && (t != n % m.tiles || row != rows[n % rows.size()])) {
                    continue;
                }
                if (turn && i % rows.size() == 0u) {
                    zero_sums = turn->sums(tile + m.first + t, zero_x);
                }
                const std::array<uint32_t, 16> parts_sums = dsv41_logits_expected(l, t, row);
                // A verify's member stores a row's edits' values over its logits ahead of its sampling.
                const std::array<uint32_t, 16> want =
                    turn ? dsv41_head_turns_kept(*turn, block, row, tile + m.first + t, parts_sums, turn_x[block][row],
                                                 zero_sums, zero_signs[chip])
                         : dsv41_edited_logits(edits, tile_first, parts_sums);
                const uint32_t *have = got.data() + (size_t(t) * block_rows + row) * 16u;
                const auto [w, h] = std::mismatch(want.begin(), want.end(), have);
                if (w != want.end()) {
                    const size_t at = size_t(w - want.begin());
                    char text[320];
                    std::snprintf(text, sizeof(text),
                                  "dsv41 step: the head's logits at chip %zu's member %zu (%u tiles from the chip's "
                                  "%u): tile %u's row %u, logit %zu is %08x, the proxy has %08x%s%08x",
                                  chip, n, m.tiles, m.first, t, row, at, *h, *w,
                                  turn ? " after the Markov turns' parts, its head's parts' sums " : " of ",
                                  parts_sums[at]);
                    throw std::runtime_error(text);
                }
                compared[chip] += 16u;
                bests[chip].neared += near;
            }
            uint32_t flag;
            read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_BESTS_FLAG_ADDR, &flag, sizeof(flag));
            read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_BESTS_ADDR, line.data(),
                            line.size() * sizeof(TtDsv41Sample));
            const uint32_t first_token = (tile + m.first) * TT_MVMUL_TILE_DIM;
            for (uint32_t row = 0; row < block_rows; ++row) {
                const TtDsv41HeadRow &state = tables[block][row];
                // A verify's row samples its logits under its edits; a draft turn's takes none. The logits as read
                // hold a near tie's add already.
                const Dsv41RowEdits edits =
                    turn ? Dsv41RowEdits{}
                         : dsv41_edits_stored(dsv41_bench_row_edits(block, row, user_rows, state.scale));
                const auto logit = [&](uint32_t t) {
                    return dsv41_edited_logit(edits, first_token + t,
                                              got[(size_t(t / 16u) * block_rows + row) * 16u + t % 16u]);
                };
                const uint32_t tokens = m.tiles * TT_MVMUL_TILE_DIM;
                const TtDsv41Sample want =
                    dsv41_sample_best(tokens, first_token, {state.tau, {state.k0, state.k1}}, logit);
                for (uint32_t e = 0; e < edits.count; ++e) {
                    const uint32_t t = edits.edits[e].token - first_token;
                    if (t >= tokens) {
                        continue;
                    }
                    const uint32_t stored = got[(size_t(t / 16u) * block_rows + row) * 16u + t % 16u];
                    if (stored != edits.edits[e].value) {
                        char text[200];
                        std::snprintf(text, sizeof(text),
                                      "dsv41 step: the head's edits at chip %zu's member %zu: row %u's token %u holds "
                                      "the logit %08x, not its edit's value %08x",
                                      chip, n, row, edits.edits[e].token, stored, edits.edits[e].value);
                        throw std::runtime_error(text);
                    }
                    ++bests[chip].edited;
                }
                if (flag != layer || line[row].value != want.value || line[row].token != want.token) {
                    char text[280];
                    std::snprintf(text, sizeof(text),
                                  "dsv41 step: the head's bests at chip %zu's member %zu (%u tiles from token %u), "
                                  "their flag %08x at the last lines' layer %08x: row %u (tau %08x) is token %u at "
                                  "%08x, the proxy has %u at %08x",
                                  chip, n, m.tiles, first_token, flag, layer, row, state.tau, line[row].token,
                                  line[row].value, want.token, want.value);
                    throw std::runtime_error(text);
                }
                lines[chip][n * block_rows + row] = want;
                // A block's chips hold its vocabulary's places apart: each writes its own tokens of the row.
                std::vector<uint32_t> &kept = tested[block][row];
                for (uint32_t t = 0; !kept.empty() && t < tokens; ++t) {
                    kept[first_token + t] = logit(t);
                }
                bests[chip].add(state.tau);
                bests[chip].moved += want.token != dsv41_logits_top(tokens, first_token, logit).token;
                if (tells_tops && dsv41_state_of_block(block, row / user_rows)) {
                    const Dsv41TopTwo member_top = dsv41_logits_top_two(tokens, first_token, logit);
                    dsv41_top_two_take(tops[chip][row], member_top[0]);
                    dsv41_top_two_take(tops[chip][row], member_top[1]);
                }
                if (all && scaled[block][row]) {
                    proxied[chip].add(state.tau);
                }
            }
            whole[chip] += all;
            ++shares[chip];
            uint32_t s[stamp_words];
            read_tile_bytes(api, chip, coord,
                            TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                                2u * TT_DSV41_MEMBER_JOBS * 4u * ((passes - 1u) % TT_DSV41_MOE_PROFILE_PASSES),
                            s, sizeof(s));
            const uint32_t begin = s[0], end = s[TT_DSV41_HEAD_STAMP_END];
            Times &t = times[chip];
            t.pass.push_back(double(end - begin) / c.mhz);
            t.x_wait.push_back(s[TT_DSV41_HEAD_STAMP_X_WAIT] / c.mhz);
            t.w_wait.push_back(s[TT_DSV41_HEAD_STAMP_W_WAIT] / c.mhz);
            t.row_wait[coord >> 6].push_back(s[TT_DSV41_HEAD_STAMP_W_WAIT] / c.mhz);
            t.ahead.push_back(s[TT_DSV41_HEAD_STAMP_AHEAD]);
            t.last.push_back(double(int32_t(s[TT_DSV41_HEAD_STAMP_W_LAST] - begin)) / c.mhz);
            t.logits.push_back(double(end - relay_first) / c.mhz);
            t.bests.push_back(double(s[TT_DSV41_HEAD_STAMP_BESTS] - relay_first) / c.mhz);
            t.sampling.push_back(double(s[TT_DSV41_HEAD_STAMP_BESTS] - end) / c.mhz);
            t.bytes += double(sections - s[TT_DSV41_HEAD_STAMP_AHEAD]) *
                       dsv41_logits_w_section_bytes(format, dsv41_logits_bank_tiles(m.tiles));
            begin_first = std::min(begin_first, begin);
            end_last = std::max(end_last, end);
            bests_last = std::max(bests_last, s[TT_DSV41_HEAD_STAMP_BESTS]);
            landed_last = std::max(landed_last, s[TT_DSV41_HEAD_STAMP_W_LAST]);
            x_first = std::min(x_first, s[TT_DSV41_HEAD_STAMP_X]);
            for (uint32_t p = 0; p < TT_DSV41_LOGITS_PARTS; ++p) {
                const uint32_t seen = s[TT_DSV41_HEAD_STAMP_X + p],
                               from = p ? std::max(seen, s[TT_DSV41_HEAD_STAMP_PARTS + p - 1u]) : seen;
                longest[p] = std::max(longest[p], s[TT_DSV41_HEAD_STAMP_PARTS + p] - from);
            }
        }
        if (shares[chip] == 0u) {
            return;
        }
        Times &t = times[chip];
        t.chip = double(end_last - relay_first) / c.mhz;
        t.done = double(bests_last - relay_first) / c.mhz;
        t.after = double(end_last - begin_first) / c.mhz;
        t.seconds = double(landed_last - begin_first) / c.mhz * 1e-6;
        t.one_slot =
            (double(std::accumulate(longest.begin(), longest.end(), uint64_t(0))) - double(end_last - x_first)) / c.mhz;
    });
    std::vector<double> pass, x_wait, w_wait, ahead, last, chip, after, one_slot, rate, logits, best, sampling, done;
    std::array<std::vector<double>, bh_noc_rows> row_wait;
    double bytes = 0;
    for (const Times &t : times) {
        if (t.pass.empty()) {
            continue;
        }
        pass.insert(pass.end(), t.pass.begin(), t.pass.end());
        logits.insert(logits.end(), t.logits.begin(), t.logits.end());
        best.insert(best.end(), t.bests.begin(), t.bests.end());
        sampling.insert(sampling.end(), t.sampling.begin(), t.sampling.end());
        x_wait.insert(x_wait.end(), t.x_wait.begin(), t.x_wait.end());
        w_wait.insert(w_wait.end(), t.w_wait.begin(), t.w_wait.end());
        ahead.insert(ahead.end(), t.ahead.begin(), t.ahead.end());
        last.insert(last.end(), t.last.begin(), t.last.end());
        for (size_t row = 0; row < row_wait.size(); ++row) {
            row_wait[row].insert(row_wait[row].end(), t.row_wait[row].begin(), t.row_wait[row].end());
        }
        chip.push_back(t.chip);
        done.push_back(t.done);
        after.push_back(t.after);
        one_slot.push_back(t.one_slot);
        rate.push_back(t.bytes / t.seconds * 1e-9);
        bytes += t.bytes;
    }
    if (pass.empty()) {
        throw std::runtime_error("dsv41 step: no member has a share of the head");
    }
    const size_t values = std::accumulate(compared.begin(), compared.end(), size_t(0));
    std::string by_row;
    for (size_t row = 0; row < row_wait.size(); ++row) {
        if (!row_wait[row].empty()) {
            char text[32];
            std::snprintf(text, sizeof(text), " %zu: %.0f", row, dsv41_head_median(row_wait[row]));
            by_row += text;
        }
    }
    const auto most = [](const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); };
    const auto least = [](const std::vector<double> &v) { return *std::min_element(v.begin(), v.end()); };
    std::printf(
        "dsv41 step: the head's logits at the members: %zu values at %zu members with a share match the proxy on the "
        "end's x and %s head's %s weights (layout table %u)%s: one tile's logits of a checked row at each, "
        "and every tile's of the %zu checked rows of its block at %zu of them (%s); medians over the members (most), "
        "us: its head from "
        "its passes' end to its logits %.1f (%.1f), of that waiting for x %.1f (%.1f) and for weight sections %.1f "
        "(%.1f), the median of that by the member's NoC row%s; its sections read ahead before its "
        "head %.0f "
        "(%.0f), its last section in %.1f (%.1f) after it began; medians over the chips (most): every member's logits "
        "%.1f (%.1f) us after the first place's x_attn "
        "pieces of the end in at a router tile and %.1f (%.1f) after its first member's head began; the chip's "
        "sections not read ahead (%.1f MB a chip) from then to the last in at %.0f GB/s (least %.0f, most %.0f; the "
        "DRAM's 512); a part's longest work at a member, summed over the parts, is %.1f (%.1f) us more than the "
        "chip's pass from its first part seen: what one x slot would add at most\n",
        values, std::accumulate(shares.begin(), shares.end(), size_t(0)),
        dsv41_bench_head_tiles ? "the load's" : "the synthetic", head.bfp8 ? "BFP8" : "BF16", head.table,
        turn ? ", then a draft step's Markov turns' parts on every row (a row takes a zero x's sums in the turns it "
               "does not own)"
             : "",
        *std::max_element(rows_checked.begin(), rows_checked.end()),
        std::accumulate(whole.begin(), whole.end(), size_t(0)),
        turn    ? "every member, a draft launch's"
        : every ? "every member, a block of one user a chip"
                : "a chip's first member of 9 tiles and of 8, its first attention holder and its first summer",
        dsv41_head_median(pass), most(pass), dsv41_head_median(x_wait), most(x_wait), dsv41_head_median(w_wait),
        most(w_wait), by_row.c_str(), dsv41_head_median(ahead), most(ahead), dsv41_head_median(last), most(last),
        dsv41_head_median(chip), most(chip), dsv41_head_median(after), most(after), bytes / double(chip.size()) * 1e-6,
        dsv41_head_median(rate), least(rate), most(rate), dsv41_head_median(one_slot), most(one_slot));
    if (turn) {
        std::printf("dsv41 draft: the Markov turns' zero adds: a checked row's kept logits take %u parts' sums, a zero "
                    "x's in the %u turns it does not own, those before its own turn first (a block row past the "
                    "turns run a zero x's in all); of the %zu values compared "
                    "%zu differ from the row's own turn's add alone (the row function's form), each of them -0 "
                    "against +0\n",
                    TT_DSV41_MARKOV_TURNS_RUN, TT_DSV41_MARKOV_TURNS_RUN - 1u, values,
                    std::accumulate(zero_signs.begin(), zero_signs.end(), size_t(0)));
    }
    Dsv41HeadRows all, end_to_end;
    for (size_t i = 0; i < chips; ++i) {
        all.greedy += bests[i].greedy;
        all.sampled += bests[i].sampled;
        all.moved += bests[i].moved;
        all.edited += bests[i].edited;
        all.neared += bests[i].neared;
        end_to_end.greedy += proxied[i].greedy;
        end_to_end.sampled += proxied[i].sampled;
    }
    const auto spread = [&](std::vector<double> &v) {
        std::sort(v.begin(), v.end());
        return std::array{v[v.size() / 2u], v[v.size() * 9u / 10u], v.back()};
    };
    const std::array<double, 3> l = spread(logits), b = spread(best), s = spread(sampling);
    std::printf(
        "dsv41 step: the head's bests at the members: every block row's best of the member's share (value and token) "
        "at %zu members matches the sampling proxy on the member's logits, %zu greedy rows and %zu sampled over the "
        "members (%zu of the sampled not at their greatest logit: the noise decided), the end's layer in each line's "
        "flag; of them %zu greedy and %zu sampled are the checked rows at the "
        "%zu members whose every logit of those rows matches the proxy on the end's x; the head pass at a member, us "
        "from the first place's x_attn pieces of the end in at a router tile of its chip, median, p90 and most over "
        "the members: its logits %.1f, %.1f, %.1f; its rows' bests %.1f, %.1f, %.1f; of that its sampling pass%s "
        "%.1f, %.1f, %.1f; median over the chips (most): every member's bests %.1f (%.1f)\n",
        std::accumulate(shares.begin(), shares.end(), size_t(0)), all.greedy, all.sampled, all.moved, end_to_end.greedy,
        end_to_end.sampled, std::accumulate(whole.begin(), whole.end(), size_t(0)), l[0], l[1], l[2], b[0], b[1], b[2],
        turn ? " with turn 0's Markov part before it" : "", s[0], s[1], s[2], dsv41_head_median(done), most(done));
    if (tells_tops) {
        dsv41_head_tops_report(step, users, tops, tables);
    }
    // The near ties' entries the checked rows hold: one a row whose stream drafted a token for its position.
    size_t near_rows = 0;
    for (size_t at = 0; !turn && at < tables.size() * block_rows; ++at) {
        const uint32_t block = uint32_t(at / block_rows), row = uint32_t(at % block_rows);
        const Dsv41RowEdits edits = dsv41_bench_row_edits(block, row, user_rows, tables[block][row].scale);
        near_rows += scaled[block][row] ? edits.count - dsv41_edits_stored(edits).count : 0u;
    }
    dsv41_head_edits_report(users, all.edited, all.neared, near_rows);
    return values + 2u * (all.greedy + all.sampled);
}

// The proxy's merge of a row's bests (dsv41_sample_better), and whether two of them held the best's value at two
// tokens: a tie, which the lowest token took.
struct Dsv41HeadMerge {
    TtDsv41Sample best = dsv41_sample_none;
    bool tied = false;

    void add(TtDsv41Sample s) {
        const bool equal = s.value == best.value && s.token != best.token;
        const bool better = dsv41_sample_better(s, best);
        tied = better ? equal : tied || equal;
        best = better ? s : best;
    }
};

// The teams' lines of a head's launch and what was compared of them.
struct Dsv41HeadTeams {
    std::vector<std::vector<TtDsv41Sample>> lines; // [chip][team][block row]
    size_t values = 0;
};

// The teams' merges after a head's launch of `passes` passes: at each team's last member the team's
// best of every block row against the proxy's merge of its members' lines (`lines`, as dsv41_check_head_logits
// checked them), the end's layer in the line's flag, and each member's flag as its cast left it there: the layer and
// the member's coordinate. `tables` are the blocks' row tables. Prints the merges' times and the ties they met.
static Dsv41HeadTeams dsv41_check_head_teams(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                             const std::vector<std::vector<TtDsv41HeadRow>> &tables,
                                             const std::vector<std::vector<TtDsv41Sample>> &lines) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS, stamp_words = 4u * TT_DSV41_MEMBER_JOBS;
    const uint32_t block_rows = dsv41_shape(users).block_rows;
    const size_t chips = step.chips.size();
    Dsv41HeadTeams out{std::vector<std::vector<TtDsv41Sample>>(chips), 0u};
    struct Chip {
        std::vector<double> wait, pull, merge;
        double whole = 0;
        size_t ties = 0, greedy_ties = 0;
    };
    std::vector<Chip> chip_times(chips);
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t team = c.plan.team, block = step.places[chip] / TT_DSV41_BLOCK_CHIPS;
        uint32_t layer, relay_first = UINT32_MAX, whole_last = 0;
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_ATTN_DONE_ADDR, &layer, sizeof(layer));
        layer = dsv41_head_lines_layer(layer);
        for (const uint32_t router : c.routers) {
            uint32_t stamp;
            read_tile_bytes(api, chip, router, TT_DSV41_ROUTER_HEAD_STAMPS_ADDR, &stamp, sizeof(stamp));
            relay_first = std::min(relay_first, stamp);
        }
        out.lines[chip].resize(size_t(teams) * block_rows);
        std::vector<TtDsv41Sample> got(block_rows);
        std::vector<uint32_t> flags(4u * team);
        for (uint32_t e = 0; e < teams; ++e) {
            const size_t first = size_t(e) * team;
            const uint32_t last = c.plan.members[first + team - 1u].coord;
            const auto fail = [&](const std::string &what) {
                throw std::runtime_error("dsv41 step: the head's team line at chip " + std::to_string(chip) +
                                         "'s team " + std::to_string(e) + " (its last member " +
                                         worker_name(chip, last) + "): " + what);
            };
            uint32_t whole, s[stamp_words];
            read_tile_bytes(api, chip, last, TT_DSV41_HEAD_TEAM_FLAG_ADDR, &whole, sizeof(whole));
            read_tile_bytes(api, chip, last, TT_DSV41_HEAD_TEAM_FLAGS_ADDR, flags.data(), flags.size() * 4u);
            read_tile_bytes(api, chip, last, TT_DSV41_HEAD_TEAM_BESTS_ADDR, got.data(),
                            got.size() * sizeof(TtDsv41Sample));
            if (whole != layer) {
                char text[120];
                std::snprintf(text, sizeof(text), "its flag is %08x, the last lines' layer %08x", whole, layer);
                fail(text);
            }
            for (uint32_t i = 0; i < team; ++i) {
                const Dsv41Member &m = c.plan.members[first + i];
                if (m.expert != e || m.member != i || flags[4u * i] != layer || flags[4u * i + 1u] != m.coord) {
                    char text[200];
                    std::snprintf(text, sizeof(text),
                                  "member %u's flag is layer %08x from coordinate %03x, not %08x from %03x (the "
                                  "plan's member %u of team %u)",
                                  i, flags[4u * i], flags[4u * i + 1u], layer, m.coord, m.member, m.expert);
                    fail(text);
                }
            }
            for (uint32_t row = 0; row < block_rows; ++row) {
                Dsv41HeadMerge merge;
                for (uint32_t i = 0; i < team; ++i) {
                    merge.add(lines[chip][(first + i) * block_rows + row]);
                }
                if (got[row].value != merge.best.value || got[row].token != merge.best.token) {
                    char text[200];
                    std::snprintf(text, sizeof(text),
                                  "row %u (tau %08x) is token %u at %08x, the proxy's merge of its members' lines "
                                  "has %u at %08x%s",
                                  row, tables[block][row].tau, got[row].token, got[row].value, merge.best.token,
                                  merge.best.value, merge.tied ? " (a tie)" : "");
                    fail(text);
                }
                out.lines[chip][size_t(e) * block_rows + row] = merge.best;
                chip_times[chip].ties += merge.tied;
                chip_times[chip].greedy_ties += merge.tied && tables[block][row].tau == 0u;
            }
            read_tile_bytes(api, chip, last,
                            TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                                2u * TT_DSV41_MEMBER_JOBS * 4u * ((passes - 1u) % TT_DSV41_MOE_PROFILE_PASSES),
                            s, sizeof(s));
            const uint32_t *t = s + TT_DSV41_HEAD_STAMP_TEAM;
            // A last member with no share stamps no bests: its wait is from its head's end.
            const uint32_t own =
                s[TT_DSV41_HEAD_STAMP_BESTS] ? s[TT_DSV41_HEAD_STAMP_BESTS] : s[TT_DSV41_HEAD_STAMP_END];
            chip_times[chip].wait.push_back(double(t[0] - own) / c.mhz);
            chip_times[chip].pull.push_back(double(t[1] - t[0]) / c.mhz);
            chip_times[chip].merge.push_back(double(t[2] - t[1]) / c.mhz);
            whole_last = std::max(whole_last, t[2]);
        }
        chip_times[chip].whole = double(whole_last - relay_first) / c.mhz;
    });
    std::vector<double> wait, pull, merge, whole;
    size_t ties = 0, greedy_ties = 0;
    for (const Chip &t : chip_times) {
        wait.insert(wait.end(), t.wait.begin(), t.wait.end());
        pull.insert(pull.end(), t.pull.begin(), t.pull.end());
        merge.insert(merge.end(), t.merge.begin(), t.merge.end());
        whole.push_back(t.whole);
        ties += t.ties;
        greedy_ties += t.greedy_ties;
    }
    const auto most = [](const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); };
    out.values = chips * teams * (2u * size_t(block_rows) + 1u + 2u * step.chips[0].plan.team);
    std::printf(
        "dsv41 step: the head's team lines: every block row's best of the team (value and token) at %zu teams' last "
        "members matches the proxy's merge of its members' lines, %zu values with each member's flag and coordinate "
        "there and the end's layer in the line's flag; %zu of the %zu team rows met a tie (equal values at two "
        "members' tokens, the lowest taken), %zu of them greedy rows; a last member, us, median (most) over the "
        "teams: from its own bests to its team's flags all in and their lines asked %.1f (%.1f), the lines in %.1f "
        "(%.1f), its merge %.1f (%.1f); median over the chips (most): every team's line %.1f (%.1f) us after the "
        "first place's x_attn pieces of the end in at a router tile\n",
        chips * teams, out.values, ties, chips * teams * size_t(block_rows), greedy_ties, dsv41_head_median(wait),
        most(wait), dsv41_head_median(pull), most(pull), dsv41_head_median(merge), most(merge),
        dsv41_head_median(whole), most(whole));
    return out;
}

// The rows' bests of a head's launch, the tokens' values with them, and what was compared for them.
struct Dsv41HeadTokens {
    std::vector<std::vector<TtDsv41Sample>> rows; // [block][block row]
    size_t values = 0;
};

// The column owners' merge and the exchange after a head's launch of `passes` passes, at both column
// owners of every chip: its 12 teams' lines of its column rows as their last members wrote them and their flags
// (`teams`: the proxy's team lines, dsv41_check_head_teams'), the 8 places' records of each of its column rows in its
// partials table (its own place's, the proxy's merge of its teams' lines; the others', what the exchange brought:
// that place's chip's own; a user's first row's with the digest of its request line and its line's temperature and
// seed as its step began, dsv41_request_digest), and each column row's best of the 8 against the proxy's merge of
// them, with the owner's state. Then every chip's rows' bests against those of its block's place 0, device against
// device. `tables` are the blocks' row tables. Prints the times and the ties the two merges met.
static Dsv41HeadTokens dsv41_check_head_owners(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                               const std::vector<std::vector<TtDsv41HeadRow>> &tables,
                                               const std::vector<std::vector<TtDsv41Sample>> &teams,
                                               const std::vector<Dsv41FilterWant> &wants) {
    constexpr uint32_t owners = TT_DSV41_CHIP_OWNERS, places = TT_DSV41_BLOCK_CHIPS, team_count = TT_DSV41_CHIP_EXPERTS;
    const uint32_t block_rows = dsv41_shape(users).block_rows, column_rows = dsv41_column_rows(dsv41_shape(users));
    const uint32_t user_rows = dsv41_shape(users).user_rows, block_users = block_rows / user_rows;
    // The head's exchange follows the summers' of a launch with an end, and a draft launch's later turns' it: the
    // records are the last's. A verify's test rounds' exchanges follow the head's own, whose buffer keeps its
    // records: the owner's state shows the last round's.
    const uint32_t buffer = (dsv41_bench_exchange(passes, TT_DSV41_SITE_FFN) - 1u + dsv41_head_later_turns()) % 2u;
    const uint32_t last_buffer = (buffer + dsv41_head_filter_rounds()) % 2u;
    const size_t chips = step.chips.size(), blocks = chips / places;
    // Each block user's digest as its step began (dsv41_request_digest), the same at its block's 8 chips.
    std::vector<uint32_t> digests(blocks * block_users);
    for (size_t i = 0; i < digests.size(); ++i) {
        const uint32_t b = uint32_t(i / block_users), k = uint32_t(i % block_users);
        const TtDsv41UserLine line =
            dsv41_bench_user_line(step.block_chips, users, b, k, step.block_chips[b * places], 0u);
        const TtDsv41UserRequest request = dsv41_bench_user_request(step.block_chips, users, b, k);
        digests[i] = dsv41_request_digest(request, line.temperature, line.seed);
    }
    // Each chip's place's best of each block row, and the ties its owners' merges met.
    std::vector<std::vector<TtDsv41Sample>> place_bests(chips, std::vector<TtDsv41Sample>(block_rows));
    std::vector<size_t> place_ties(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t row = 0; row < block_rows; ++row) {
            Dsv41HeadMerge merge;
            for (uint32_t e = 0; e < team_count; ++e) {
                merge.add(teams[chip][size_t(e) * block_rows + row]);
            }
            place_bests[chip][row] = merge.best;
            place_ties[chip] += merge.tied;
        }
    }
    Dsv41HeadTokens out{std::vector<std::vector<TtDsv41Sample>>(blocks, std::vector<TtDsv41Sample>(block_rows)), 0u};
    size_t exchange_ties = 0, greedy = 0, sampled = 0;
    for (size_t b = 0; b < blocks; ++b) {
        for (uint32_t row = 0; row < block_rows; ++row) {
            Dsv41HeadMerge merge;
            for (uint32_t p = 0; p < places; ++p) {
                merge.add(place_bests[step.block_chips[b * places + p]][row]);
            }
            out.rows[b][row] = merge.best;
            exchange_ties += merge.tied;
            ++(tables[b][row].tau ? sampled : greedy);
        }
    }
    // A tested row's best keeps the head's own value and takes its rounds' token.
    for (const Dsv41FilterWant &want : wants) {
        out.rows[want.block][want.row].token = want.token;
    }
    struct Times {
        std::array<double, owners> teams_in, merge, exchange, best, done;
    };
    std::vector<Times> times(chips);
    std::vector<std::vector<TtDsv41Sample>> device(chips, std::vector<TtDsv41Sample>(block_rows));
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const size_t block = step.places[chip] / places;
        uint32_t layer, relay_first = UINT32_MAX;
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_ATTN_DONE_ADDR, &layer, sizeof(layer));
        for (const uint32_t router : c.routers) {
            uint32_t stamp;
            read_tile_bytes(api, chip, router, TT_DSV41_ROUTER_HEAD_STAMPS_ADDR, &stamp, sizeof(stamp));
            relay_first = std::min(relay_first, stamp);
        }
        std::vector<TtDsv41Sample> lines(size_t(team_count) * TT_DSV41_COLUMN_ROWS);
        std::vector<uint32_t> records(size_t(column_rows) * TT_DSV41_HC_PARTIAL_WORDS);
        for (uint32_t o = 0; o < owners; ++o) {
            const uint32_t coord = c.owners[o], first = o * column_rows;
            const auto fail = [&](const std::string &what) {
                throw std::runtime_error("dsv41 step: the head at chip " + std::to_string(chip) + "'s column owner " +
                                         std::to_string(o) + " (" + worker_name(chip, coord) + "): " + what);
            };
            const auto differs = [&](const char *what, uint32_t row, TtDsv41Sample got, TtDsv41Sample want) {
                if (got.value == want.value && got.token == want.token) {
                    return;
                }
                char text[240];
                std::snprintf(text, sizeof(text),
                              "%s of block row %u (tau %08x) is token %u at %08x, the proxy has %u "
                              "at %08x",
                              what, row, tables[block][row].tau, got.token, got.value, want.token, want.value);
                fail(text);
            };
            uint32_t state[8], flags[team_count * 4u];
            read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_HEAD_STATE_ADDR, state, sizeof(state));
            read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_HEAD_FLAGS_ADDR, flags, sizeof(flags));
            read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_HEAD_TEAMS_ADDR, lines.data(),
                            lines.size() * sizeof(TtDsv41Sample));
            if (state[0] != layer || state[1] != TT_DSV41_OWNER_HEAD_DONE || state[3] != last_buffer) {
                char text[200];
                std::snprintf(text, sizeof(text),
                              "its state is layer %08x, step %u, buffer %u; the end's layer is %08x, the head's last "
                              "exchange's buffer %u",
                              state[0], state[1], state[3], layer, last_buffer);
                fail(text);
            }
            for (uint32_t e = 0; e < team_count; ++e) {
                if (flags[4u * e] != dsv41_head_lines_layer(layer)) {
                    fail("team " + std::to_string(e) + "'s flag does not show the last lines' layer");
                }
                for (uint32_t r = 0; r < column_rows; ++r) {
                    const std::string what = "team " + std::to_string(e) + "'s line";
                    differs(what.c_str(), first + r, lines[size_t(e) * TT_DSV41_COLUMN_ROWS + r],
                            teams[chip][size_t(e) * block_rows + first + r]);
                }
            }
            for (uint32_t p = 0; p < places; ++p) {
                const size_t from = step.block_chips[block * places + p];
                read_tile_bytes(api, chip, coord, dsv41_owner_partials(buffer, p, 0u), records.data(),
                                records.size() * 4u);
                for (uint32_t r = 0; r < column_rows; ++r) {
                    const std::string what = "place " + std::to_string(p) + "'s record";
                    const uint32_t *record = records.data() + size_t(r) * TT_DSV41_HC_PARTIAL_WORDS;
                    differs(what.c_str(), first + r, {record[0], record[1]}, place_bests[from][first + r]);
                }
                for (uint32_t r = 0; r < column_rows; r += user_rows) {
                    const uint32_t got =
                        records[size_t(r) * TT_DSV41_HC_PARTIAL_WORDS + TT_DSV41_HEAD_RECORD_REQUEST / 4u];
                    const uint32_t want = digests[block * block_users + (first + r) / user_rows];
                    if (got == want) {
                        continue;
                    }
                    char text[200];
                    std::snprintf(text, sizeof(text),
                                  "place %u's record of block row %u holds the digest %08x of its user's request "
                                  "line, temperature and seed, the proxy has %08x",
                                  p, first + r, got, want);
                    fail(text);
                }
            }
            read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_HEAD_BESTS_ADDR, device[chip].data() + first,
                            column_rows * sizeof(TtDsv41Sample));
            for (uint32_t r = 0; r < column_rows; ++r) {
                differs("the best of the 8 places' records", first + r, device[chip][first + r],
                        out.rows[block][first + r]);
            }
            const uint32_t *t = state + TT_DSV41_OWNER_HEAD_STAMPS;
            times[chip].teams_in[o] = double(t[0] - relay_first) / c.mhz;
            times[chip].merge[o] = double(t[1] - t[0]) / c.mhz;
            times[chip].exchange[o] = double(t[2] - t[1]) / c.mhz;
            times[chip].best[o] = double(t[3] - t[2]) / c.mhz;
            times[chip].done[o] = double(t[3] - relay_first) / c.mhz;
        }
    });
    // The block's chips against its place 0's, as read.
    size_t same = 0;
    for (size_t chip = 0; chip < chips; ++chip) {
        const size_t block = step.places[chip] / places, zero = step.block_chips[block * places];
        for (uint32_t row = 0; row < block_rows; ++row) {
            if (device[chip][row].value != device[zero][row].value ||
                device[chip][row].token != device[zero][row].token) {
                throw std::runtime_error("dsv41 step: the head's token of block " + std::to_string(block) + "'s row " +
                                         std::to_string(row) + " is " + std::to_string(device[chip][row].token) +
                                         " at chip " + std::to_string(chip) + " and " +
                                         std::to_string(device[zero][row].token) + " at chip " + std::to_string(zero));
            }
            ++same;
        }
    }
    std::vector<double> teams_in, merge, exchange, best, done;
    for (const Times &t : times) {
        teams_in.insert(teams_in.end(), t.teams_in.begin(), t.teams_in.end());
        merge.insert(merge.end(), t.merge.begin(), t.merge.end());
        exchange.insert(exchange.end(), t.exchange.begin(), t.exchange.end());
        best.insert(best.end(), t.best.begin(), t.best.end());
        done.insert(done.end(), t.done.begin(), t.done.end());
    }
    const auto most = [](const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); };
    // An owner's teams' lines and flags, the 8 places' records and its rows' bests, value and token, and its state.
    out.values = chips * owners * (size_t(column_rows) * 2u * (team_count + places + 1u) + team_count + 3u) + 2u * same;
    std::printf(
        "dsv41 step: the head's column owners: at %zu column owners on %zu chips the 12 teams' lines of its column "
        "rows, the 8 places' records of the head's exchange and each column row's best of them (value and token) "
        "match the proxy's merges, %zu values, and a user's first row's records hold the proxy's digest of its "
        "request line, temperature and seed, %zu digests; %zu block rows hold the same best at their block's 8 chips, "
        "device against device (%zu greedy rows and %zu sampled a Galaxy); ties met (equal values at two tokens, the "
        "lowest taken): %zu of the %zu place rows in the owners' merges of their teams, %zu of the %zu rows in the "
        "merges of the 8 places; an owner, us, median (most): its teams' lines in %.1f (%.1f) after the first place's "
        "x_attn pieces of the end in at a router tile of its chip, its merge and records out %.1f (%.1f), the other "
        "7 places' records in %.1f (%.1f) after that, its rows' bests of the 8 %.1f (%.1f); its rows' bests whole "
        "%.1f (%.1f) after the pieces\n",
        chips * owners, chips, out.values, chips * size_t(block_users) * places, same, greedy, sampled,
        std::accumulate(place_ties.begin(), place_ties.end(), size_t(0)), chips * size_t(block_rows), exchange_ties,
        blocks * size_t(block_rows), dsv41_head_median(teams_in), most(teams_in), dsv41_head_median(merge), most(merge),
        dsv41_head_median(exchange), most(exchange), dsv41_head_median(best), most(best), dsv41_head_median(done),
        most(done));
    return out;
}

// The global row of block `block`'s row `row`, at `users` rows a chip.
static uint32_t dsv41_head_global_row(const Dsv41Step &step, uint32_t users, uint32_t block, uint32_t row) {
    const Dsv41RowHome home = dsv41_row_home(dsv41_shape(users), row);
    return uint32_t(step.block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place]) * users + home.chip_row;
}

// The tokens of block `block`'s rows as a head's launch left them at the column owners of its place 0.
static std::vector<uint32_t> dsv41_head_block_tokens(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                                     uint32_t block) {
    const uint32_t column_rows = dsv41_column_rows(dsv41_shape(users));
    const size_t zero = step.block_chips[block * TT_DSV41_BLOCK_CHIPS];
    std::vector<TtDsv41Sample> bests(dsv41_shape(users).block_rows);
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        read_tile_bytes(api, zero, step.chips[zero].owners[o], TT_DSV41_OWNER_HEAD_BESTS_ADDR,
                        bests.data() + o * column_rows, column_rows * sizeof(TtDsv41Sample));
    }
    std::vector<uint32_t> tokens;
    for (const TtDsv41Sample &best : bests) {
        if (best.token >= TT_DSV41_VOCAB) {
            throw std::runtime_error("dsv41 step: the head's first launch left block " + std::to_string(block) +
                                     "'s row " + std::to_string(tokens.size()) + " no token at chip " +
                                     std::to_string(zero) + "'s column owners");
        }
        tokens.push_back(best.token);
    }
    return tokens;
}

// The accept lengths the bench aims a launch's users at, 0 up: every length a user's rows (a pair's) give, or on a
// block alone (an unrouted launch) with the lookups 0 and 1 alone. A laid draft moves its row's token, which that
// row's lookups and the later rows' take, so a draft past the first is met only now and then, and a block's users
// are one or two a length: the cover of every length aimed at would fail by a row's luck.
static uint32_t dsv41_bench_aims() {
    const bool lookups = dsv41_bench_step_ends & TT_DSV41_STEP_ENGRAM;
    return dsv41_bench_unrouted && lookups ? 2u : dsv41_bench_accept_rows();
}

// The bench's drafts for a head's compared launch, from the rows' tokens the launch before left: user k of block b is
// aimed at the accept length (b + k) % the lengths aimed at (dsv41_bench_aims), its drafts 1 to that length the
// tokens of its rows before them. A
// draft that is another row's token is not placed and the user's run ends there: the synthetic embedding names a row
// of x by its token, so two rows cannot share one. The rows' tokens go into dsv41_bench_tokens, which the next
// launch's user lines, embedding rows and lookups take, so its rows of x are the launch before's.
Dsv41HeadDrafts dsv41_head_drafts(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    const uint32_t user_rows = dsv41_shape(users).user_rows, block_users = dsv41_shape(users).block_rows / user_rows;
    const size_t blocks = step.chips.size() / TT_DSV41_BLOCK_CHIPS;
    std::vector<uint32_t> tokens(step.chips.size() * users);
    std::set<uint32_t> named;
    for (size_t g = 0; g < tokens.size(); ++g) {
        tokens[g] = dsv41_bench_token(uint32_t(g));
        named.insert(tokens[g]);
    }
    Dsv41HeadDrafts drafts{std::vector<uint8_t>(blocks * block_users), std::vector<uint8_t>(blocks * block_users)};
    std::vector<uint32_t> left;
    for (size_t i = 0; i < drafts.aimed.size(); ++i) {
        const uint32_t b = uint32_t(i / block_users), k = uint32_t(i % block_users), first = k * user_rows;
        if (k == 0u) {
            left = dsv41_head_block_tokens(api, step, users, b);
        }
        // A pair is aimed at as its first user, over the pair's rows, which follow each other in the block.
        if (dsv41_pair_follows(dsv41_bench_pairs(), k)) {
            drafts.aimed[i] = drafts.aimed[i - 1u];
            drafts.unplaced[i] = drafts.unplaced[i - 1u];
            continue;
        }
        const uint32_t aimed = (b + (dsv41_bench_pairs() ? k / 2u : k)) % dsv41_bench_aims();
        uint32_t placed = 0;
        while (placed < aimed && named.insert(left[first + placed]).second) {
            tokens[dsv41_head_global_row(step, users, b, first + placed + 1u)] = left[first + placed];
            ++placed;
        }
        drafts.aimed[i] = uint8_t(aimed);
        drafts.unplaced[i] = placed < aimed;
    }
    dsv41_bench_tokens = tokens;
    return drafts;
}

static std::string dsv41_finishes_text(const Dsv41Finishes &f) {
    const auto counts = [](const std::vector<size_t> &by_row) {
        std::string text;
        for (const size_t count : by_row) {
            text += (text.empty() ? "" : ", ") + std::to_string(count);
        }
        return text;
    };
    return "users whose turn ended in the step on a stop token, by the row that committed it, 0 up: " + counts(f.stop) +
           "; at their limit: " + counts(f.limit) + "; of them short of where their drafts ran on " +
           std::to_string(f.short_stop) + " and " + std::to_string(f.short_limit) + ", " + std::to_string(f.both) +
           " on a stop token at the limit (a stop); " + std::to_string(f.rejected) +
           " users run on with a stop token in a rejected row; " + std::to_string(f.ended) +
           " users' turns had ended before the step (no token, no ring slot, their lines standing)";
}

// The bench's request lines for a head's compared launch under --finish-aims, by block and block user, and into
// `drafts`' finishes what they aim at. A drafted row's token is not the one the launch that left the drafts gave it:
// Engram's lookups take a row's own token and its user's rows' before it, so its adds differ and a run passes each
// further row only now and then. So the launch before this one ran on these same lines, uncompared, and the compared
// launch samples its rows' tokens again: the aims go by them (those rows' bests at the owners) and by each user's run
// of accepted drafts in them. One user a case, the first free one in block order whose run fits, the cases with the
// longest runs first: a stop token, then a limit, at the last row of a run of each length; a stop token and a limit
// a row short of a run; both at a run's last row; and for a user with no draft accepted its rejected row 1's token as
// a stop token, which must not end its turn, with its limit two tokens on, which a looped launch's third step meets.
// The others run to the launch's bound (dsv41_bench_limit), chip 0's first user and those with no room in their
// rings among them. A launch whose runs leave a case past row 1 unaimed says so; one that leaves another unaimed is
// refused.
std::vector<TtDsv41UserRequest> dsv41_head_finishes(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                                    Dsv41HeadDrafts &drafts) {
    const uint32_t user_rows = dsv41_shape(users).user_rows, block_users = dsv41_shape(users).block_rows / user_rows;
    enum Kind : uint32_t {
        stop_end,
        limit_end,
        short_stop,
        short_limit,
        both,
        rejected
    };
    struct Aim {
        Kind kind;
        uint32_t row;
        bool aimed;
    };
    std::vector<Aim> aims;
    for (uint32_t row = user_rows; row-- > 2u;) {
        aims.insert(aims.end(), {{stop_end, row, false}, {limit_end, row, false}});
    }
    aims.insert(aims.end(), {{short_stop, 0u, false},
                             {short_limit, 0u, false},
                             {stop_end, 1u, false},
                             {limit_end, 1u, false},
                             {both, 0u, false},
                             {rejected, 0u, false},
                             {stop_end, 0u, false},
                             {limit_end, 0u, false}});
    std::vector<TtDsv41UserRequest> requests(drafts.aimed.size());
    Dsv41Finishes &aimed = drafts.finishes = {std::vector<size_t>(user_rows), std::vector<size_t>(user_rows)};
    std::vector<size_t> by_run(user_rows);
    std::vector<uint32_t> left;
    for (size_t i = 0; i < requests.size(); ++i) {
        const uint32_t b = uint32_t(i / block_users), k = uint32_t(i % block_users), first = k * user_rows;
        if (k == 0u) {
            left = dsv41_head_block_tokens(api, step, users, b);
        }
        const uint32_t position = dsv41_head_row_position(step.block_chips, users, b, first);
        TtDsv41UserRequest &request = requests[i];
        request = dsv41_request_running(dsv41_bench_limit(position, user_rows));
        const Dsv41UserHome home = dsv41_block_user_home(step, users, i);
        if (dsv41_bench_stalled(b, k) || (home.chip == 0u && home.chip_row == 0u)) {
            continue;
        }
        uint32_t run = 0;
        while (run + 1u < user_rows &&
               dsv41_bench_token(dsv41_head_global_row(step, users, b, first + run + 1u)) == left[first + run]) {
            ++run;
        }
        ++by_run[run];
        // A row's token can be a stop token where no row before it of the user gave the same token.
        const auto stops = [&](uint32_t row) {
            return std::find(left.begin() + first, left.begin() + first + row, left[first + row]) ==
                   left.begin() + first + row;
        };
        const auto fits = [&](const Aim &aim) {
            return !aim.aimed && (aim.kind == stop_end      ? run == aim.row && stops(run)
                                  : aim.kind == limit_end   ? run == aim.row
                                  : aim.kind == short_stop  ? run != 0u && stops(run - 1u)
                                  : aim.kind == short_limit ? run != 0u
                                  : aim.kind == both        ? stops(run)
                                                            : run == 0u && stops(1u));
        };
        const auto aim = std::find_if(aims.begin(), aims.end(), fits);
        if (aim == aims.end()) {
            continue;
        }
        aim->aimed = true;
        const auto stop = [&](uint32_t row) { request.stop[(i + row) % TT_DSV41_REQUEST_STOPS] = left[first + row]; };
        const auto limit = [&](uint32_t row) { request.limit = position + 1u + row; };
        switch (aim->kind) {
            case stop_end:
                stop(run);
                ++aimed.stop[run];
                break;
            case limit_end:
                limit(run);
                ++aimed.limit[run];
                break;
            case short_stop:
                stop(run - 1u);
                ++aimed.stop[run - 1u];
                ++aimed.short_stop;
                break;
            case short_limit:
                limit(run - 1u);
                ++aimed.limit[run - 1u];
                ++aimed.short_limit;
                break;
            case both:
                stop(run);
                limit(run);
                ++aimed.stop[run];
                ++aimed.both;
                break;
            case rejected:
                stop(1u);
                limit(2u);
                ++aimed.rejected;
                break;
        }
    }
    std::string unaimed, runs;
    for (const Aim &a : aims) {
        if (a.aimed) {
            continue;
        }
        if ((a.kind != stop_end && a.kind != limit_end) || a.row < 2u) {
            throw std::runtime_error("dsv41 step: --finish-aims: the users' runs do not let the bench aim a stop "
                                     "token and a limit at rows 0 and 1, each a row short of a run, both at one row "
                                     "and a rejected row's stop token: " +
                                     dsv41_finishes_text(aimed));
        }
        unaimed += std::string(unaimed.empty() ? "" : ", ") + (a.kind == stop_end ? "a stop token" : "a limit") +
                   " at row " + std::to_string(a.row);
    }
    for (const size_t count : by_run) {
        runs += (runs.empty() ? "" : ", ") + std::to_string(count);
    }
    std::printf("dsv41 step: --finish-aims: on the launch before's tokens of these lines, its free users by run of "
                "accepted drafts 0 up: %s; aimed at: %s; not aimed, no free user's run ending there: %s\n",
                runs.c_str(), dsv41_finishes_text(aimed).c_str(), unaimed.empty() ? "none" : unaimed.c_str());
    return requests;
}

// The bench's request lines for a looped launch on a load's slots, whose rows no draft is aimed at. Of block 0's
// users with room in their rings that are not the state's, the first takes as a stop token its first row's token of
// the check launch, which the looped launch's first step samples again, and the second a limit two tokens on, which
// the second step meets. The others, the state's user among them, run to the launch's bound.
std::vector<TtDsv41UserRequest> dsv41_load_finishes(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    const uint32_t user_rows = dsv41_shape(users).user_rows, block_users = dsv41_shape(users).block_rows / user_rows;
    std::vector<TtDsv41UserRequest> requests(step.chips.size() / TT_DSV41_BLOCK_CHIPS * block_users);
    const auto position = [&](size_t i) {
        return dsv41_head_row_position(step.block_chips, users, uint32_t(i / block_users),
                                       uint32_t(i % block_users) * user_rows);
    };
    for (size_t i = 0; i < requests.size(); ++i) {
        requests[i] = dsv41_request_running(dsv41_bench_limit(position(i), user_rows));
    }
    std::vector<uint32_t> aimed;
    for (uint32_t k = 0; k < block_users; ++k) {
        const bool state = dsv41_state_of_block(0u, k) != nullptr;
        if (!state && !dsv41_bench_stalled(0u, k)) {
            aimed.push_back(k);
        }
    }
    requests.at(aimed.at(0u)).stop[0] = dsv41_head_block_tokens(api, step, users, 0u).at(aimed.at(0u) * user_rows);
    requests.at(aimed.at(1u)).limit = position(aimed.at(1u)) + 2u;
    return requests;
}

// The state --state-limit asks: the table's entry `ask` names, which holds one.
static const Dsv41BenchState &dsv41_bench_asked_state(const Dsv41StateAsk &ask) {
    for (const Dsv41BenchState &state : dsv41_bench_states) {
        if (state.entry == ask.entry) {
            return state;
        }
    }
    throw std::runtime_error("dsv41 step: --state-limit: the table's entry " + std::to_string(ask.entry) +
                             " holds no state");
}

// --state-limit K --state-stop TOKEN as a looped launch's chain begins: the asked entry's user's request line
// becomes a served request's at its line's position (dsv41_request_asked).
void dsv41_bench_state_ask(const Dsv41StateAsk &ask) {
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    const Dsv41BenchState &state = dsv41_bench_asked_state(ask);
    const size_t at = state.chip * chain.chip_users + state.chip_user;
    chain.requests.at(at) = dsv41_request_asked(chain.lines.at(at).position, ask.limit, ask.stop);
}

// The user of a looped launch's chain whose rows take --state-ban's and --state-force's edits, by its place in the
// chain: under --head-filters block 0's first tested user, whose rows' test rounds then read the edits; else the
// table's first entry's user, and on a line with no table block 0's first.
static size_t dsv41_bench_edited_at() {
    const Dsv41TokenChain &chain = dsv41_bench_token_chain;
    for (uint32_t user = 0; dsv41_bench_head.filters && user < chain.block_users; ++user) {
        if (dsv41_bench_filtered(0u, user)) {
            return chain.block_at.at(user);
        }
    }
    if (dsv41_bench_head.filters) {
        throw std::runtime_error("dsv41 step: --state-ban and --state-force under --head-filters: block 0 holds no "
                                 "tested user");
    }
    return dsv41_bench_state ? dsv41_bench_state->chip * chain.chip_users + dsv41_bench_state->chip_user
                             : chain.block_at.at(0u);
}

// --state-ban's and --state-force's edits into their user's request line of a looped launch's chain as it begins,
// and --state-near's entry into every user's behind them (dsv41_edits_near). A user's entry stands from 0 to 2
// positions past its line's, by its place in the chain: the lines of a block, and a pair's two, come to their
// entries at different verifies, so a row's entry is held to its own line's position.
void dsv41_bench_state_edits(const Dsv41StateEdits &flags) {
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    const size_t at = dsv41_bench_edited_at();
    chain.requests.at(at) = dsv41_request_edited(chain.requests.at(at), dsv41_row_edits(flags));
    for (size_t i = 0; flags.near && i < chain.requests.size(); ++i) {
        const uint32_t first = chain.lines.at(i).position + uint32_t(i % 3u);
        chain.requests[i] = dsv41_request_edited(
            chain.requests[i], dsv41_edits_near(dsv41_request_edits(chain.requests[i]), *flags.near, first));
    }
}

// The latch's continuation's request line for block `block`'s user `user` at `position`: running to the flags' K
// tokens past it, with --state-stop's stop token where the user's request is a served one's (--state-limit), under
// a tested user's cut words (dsv41_bench_cut) and the edits its request line `before` lays.
static TtDsv41UserRequest dsv41_bench_latch_request(uint32_t position, uint32_t block, uint32_t user,
                                                    const TtDsv41UserRequest &before) {
    const uint32_t limit = dsv41_bench_head.latch.value().limit;
    const std::optional<Dsv41StateAsk> &ask = dsv41_bench_head.state_ask;
    const TtDsv41UserRequest cut = dsv41_request_under(ask ? dsv41_request_asked(position, limit, ask->stop)
                                                           : dsv41_request_running(position + limit),
                                                       dsv41_bench_cut(block, user));
    return dsv41_request_edited(cut, dsv41_request_edits(before));
}

// The step bench's latch's user (--latch-limit, Dsv41LatchOptions), by block and block user, on the bench's request
// lines as a looped launch begins: the first user with room in its ring that is laid from no state, under
// --head-filters is a tested one (its continuation's line then holds cut words) and, under
// --finish-aims, is aimed at a limit alone (no stop token, a limit under the launch's bound), so its turn ends in the
// launch; without --finish-aims it runs to the launch's bound. Under --state-limit the asked entry's user, whose turn
// its request ends.
size_t dsv41_bench_latch_user(const Dsv41Step &step, uint32_t users) {
    const uint32_t user_rows = dsv41_shape(users).user_rows, block_users = dsv41_shape(users).block_rows / user_rows;
    if (dsv41_bench_head.state_ask) {
        const Dsv41BenchState &state = dsv41_bench_asked_state(*dsv41_bench_head.state_ask);
        return state.block * size_t(block_users) + state.block_user;
    }
    for (size_t i = 0; i < step.chips.size() / TT_DSV41_BLOCK_CHIPS * block_users; ++i) {
        const uint32_t b = uint32_t(i / block_users), k = uint32_t(i % block_users);
        const bool untested = dsv41_bench_head.filters && !dsv41_bench_filtered(b, k);
        if (dsv41_state_of_block(b, k) || dsv41_bench_stalled(b, k) || untested) {
            continue;
        }
        const TtDsv41UserRequest request = dsv41_bench_user_request(step.block_chips, users, b, k);
        const uint32_t bound =
            dsv41_bench_limit(dsv41_head_row_position(step.block_chips, users, b, k * user_rows), user_rows);
        const bool stops = std::any_of(std::begin(request.stop), std::end(request.stop),
                                       [](uint32_t token) { return token != dsv41_sample_none.token; });
        if (!dsv41_bench_head.finish_aims || (!stops && request.limit != bound)) {
            return i;
        }
    }
    throw std::runtime_error("dsv41 step: --latch-limit: no user with room in its ring for its continuation, under "
                             "--finish-aims none aimed at a limit alone");
}

// Whether --head-filters alone ends the latch's user's turn: --finish-aims aims by tokens no filter moved, and
// --state-limit lays its own line.
static bool dsv41_bench_latch_aimed() {
    return dsv41_bench_head.filters && !dsv41_bench_head.finish_aims && !dsv41_bench_head.state_ask;
}

// The latch's user `i`'s chain's request line where --head-filters alone ends its turn: its limit its first token's
// position, so the launch's first verify ends it whatever tokens its tested rows take.
void dsv41_bench_latch_aim(size_t i) {
    if (!dsv41_bench_latch_aimed()) {
        return;
    }
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    const size_t at = chain.block_at.at(i);
    chain.requests.at(at) = dsv41_request_running(chain.lines.at(at).position + 1u);
}

// A user's committed tokens of the positions past `from` to `to`, from its ring (dsv41_owner_ring) on its home chip
// `chip`'s owner `coord`, which holds it as user `held_user`.
static std::vector<uint32_t> dsv41_bench_ring_tokens(TtSimApi &api, size_t chip, uint32_t coord, uint32_t held_user,
                                                     uint32_t from, uint32_t to) {
    if (to - from > TT_DSV41_RING_TOKENS) {
        throw std::runtime_error("dsv41 step: a user's " + std::to_string(to - from) + " tokens past position " +
                                 std::to_string(from) + " are more than its ring holds");
    }
    std::vector<uint32_t> tokens(to - from);
    for (uint32_t t = 0; t < tokens.size(); ++t) {
        read_tile_bytes(api, chip, coord, dsv41_owner_ring(held_user, from + 1u + t), &tokens[t], sizeof(tokens[t]));
    }
    return tokens;
}

// --latch-seat beside the running launch `l`: the latch's user `i`, its first turn ended, is seated again at the
// position and from the state its lay laid: the latch's seat (dsv41_latch_seat), `write` the bench's write of its
// caches. Refused before any record where the continuation's temperature and seed are not its lay's line's: its
// second turn would not draw the first's tokens. Returns the lay's line.
static TtDsv41UserLine dsv41_bench_latch_seat(TtSimApi &api, const Dsv41Launch &l, Dsv41LatchHost &latch, size_t i,
                                              const Dsv41SeatWrite &write) {
    const Dsv41LatchOptions &o = dsv41_bench_head.latch.value();
    const uint32_t user_rows = dsv41_shape(l.users).user_rows,
                   block_users = dsv41_shape(l.users).block_rows / user_rows;
    const uint32_t block = uint32_t(i / block_users), user = uint32_t(i % block_users);
    const Dsv41UserHome home = dsv41_block_user_home(l.step, l.users, i);
    const TtDsv41UserLine laid = dsv41_bench_user_line(l.step.block_chips, l.users, block, user, home.chip, l.nonce);
    if (!write || laid.temperature != std::bit_cast<uint32_t>(o.temperature) ||
        (o.temperature != 0.0f && laid.seed != o.seed)) {
        throw std::runtime_error("dsv41 step: --latch-seat: block " + std::to_string(block) + "'s user " +
                                 std::to_string(user) +
                                 " is seated again by a line that writes a user's caches, "
                                 "under its lay's temperature " +
                                 std::to_string(std::bit_cast<float>(laid.temperature)) + " and, sampled, its seed " +
                                 std::to_string(laid.seed));
    }
    const auto begin = std::chrono::steady_clock::now();
    const Dsv41LatchSeated seated = dsv41_latch_seat(
        api, l, latch, {{block, user, laid}},
        [&](const std::vector<size_t> &) { write({dsv41_fresh_at(home.chip, home.chip_row / user_rows)}); },
        begin + std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::duration<double>(dsv41_launch_end_seconds(l))));
    const std::optional<Dsv41LatchTaken> &taken = seated.taken.front();
    if (!taken || taken->status != TT_DSV41_LATCH_APPLIED || !seated.whole) {
        throw std::runtime_error(
            "dsv41 step: --latch-seat: block " + std::to_string(block) + "'s user " + std::to_string(user) +
            "'s seat at position " + std::to_string(laid.position) + " was " +
            (!taken ? std::string("not taken: no edge followed its arm")
             : taken->status != TT_DSV41_LATCH_APPLIED
                 ? std::string(dsv41_latch_status_name(taken->status)) + " at step " + std::to_string(taken->step)
                 : "taken at step " + std::to_string(taken->step) +
                       " and its caches not written twice with a step of the launch's " +
                       std::to_string(l.launch.loop_steps) + " left (the writes behind " +
                       std::to_string(seated.written[0]) + " and " + std::to_string(seated.written[1]) + " steps)"));
    }
    std::printf("dsv41 step: the latch's seat beside the free launch: block %u's user %u, its turn ended, took the "
                "line its lay laid (position %u, its anchor and history) at step %u, its 8 owners alike and its turn "
                "left ended; its caches (main KV, windows, drafter's rings, state rings, index chunks) written by "
                "the host twice, behind %u and %u of the launch's %u steps, %.3f s in all\n",
                block, user, laid.position, taken->step, seated.written[0], seated.written[1], l.launch.loop_steps,
                seconds_since(begin, std::chrono::steady_clock::now()));
    return laid;
}

// The asked user `i`'s turn beside the free launch `l`, read on its home chip's owner until its request line shows
// the turn ended, the owner shows the launch's steps done or the launch's time is past: each move of its line's
// position by the steps the owner showed done then, "step:+tokens". Counts, no id. Returns the request line's state
// as last read.
static uint32_t
dsv41_bench_turn_trace(TtSimApi &api, const Dsv41Launch &l, size_t i,
                       std::chrono::time_point<std::chrono::steady_clock, std::chrono::duration<double>> deadline) {
    const uint32_t user_rows = dsv41_shape(l.users).user_rows,
                   block_users = dsv41_shape(l.users).block_rows / user_rows;
    const uint32_t held = dsv41_column_rows(dsv41_shape(l.users)) / user_rows, user = uint32_t(i % block_users);
    const Dsv41UserHome home = dsv41_block_user_home(l.step, l.users, i);
    const uint32_t coord = l.step.chips[home.chip].owners[user / held];
    const auto word = [&](uint32_t addr) {
        uint32_t value = 0;
        read_tile_bytes(api, home.chip, coord, addr, &value, sizeof(value));
        return value;
    };
    const uint32_t state_addr = dsv41_owner_request(user % held) + uint32_t(offsetof(TtDsv41UserRequest, state));
    const uint32_t position_addr = dsv41_owner_user_line(user % held) + uint32_t(offsetof(TtDsv41UserLine, position));
    const uint32_t done_addr = TT_DSV41_LOOP_ADDR + uint32_t(offsetof(TtDsv41Loop, done));
    std::string moves;
    uint32_t state = word(state_addr), position = word(position_addr);
    const uint32_t from = position;
    for (uint32_t done = 0;
         state == 0u && done < l.launch.loop_steps && std::chrono::steady_clock::now() <= deadline;) {
        done = word(done_addr);
        const uint32_t now = word(position_addr);
        if (now != position) {
            moves += " " + std::to_string(done) + ":+" + std::to_string(now - position);
            position = now;
        }
        state = word(state_addr);
    }
    const uint32_t last = word(position_addr);
    if (last != position) {
        moves += " end:+" + std::to_string(last - position);
    }
    std::printf("dsv41 step: the asked user's turn beside the free launch, from position %u to %u (state %u), each "
                "move of its line by the steps its home owner showed done:%s\n",
                from, last, state, moves.c_str());
    return state;
}

// --state-limit on a free line with no latch: the asked user's turn's trace (dsv41_bench_turn_trace).
void dsv41_bench_ask_free(TtSimApi &api, const Dsv41Launch &l, size_t i) {
    (void)dsv41_bench_turn_trace(
        api, l, i, std::chrono::steady_clock::now() + std::chrono::duration<double>(dsv41_launch_end_seconds(l)));
}

// --latch-limit on a free line, beside the running launch `l`: one continuation of the latch's user `i` by the
// step-edge latch's three calls. Under --finish-aims, --state-limit or --head-filters (dsv41_bench_latch_aim) once
// the user's request line on its home chip's
// owner shows its turn ended, else at once, the user running: a running request to K tokens past its line's position
// (dsv41_bench_latch_request) with the flags' temperature and seed. Prints what its 8 owners did with the record, by
// name, the step their edge released, and the steps the home owner showed done around the host's writes: the launch ran
// beside them.
void dsv41_bench_latch_free(TtSimApi &api, const Dsv41Launch &l, size_t i, const Dsv41SeatWrite &seat) {
    const Dsv41LatchOptions &o = dsv41_bench_head.latch.value();
    const uint32_t user_rows = dsv41_shape(l.users).user_rows,
                   block_users = dsv41_shape(l.users).block_rows / user_rows;
    const uint32_t held = dsv41_column_rows(dsv41_shape(l.users)) / user_rows;
    const uint32_t block = uint32_t(i / block_users), user = uint32_t(i % block_users);
    const Dsv41UserHome home = dsv41_block_user_home(l.step, l.users, i);
    const uint32_t coord = l.step.chips[home.chip].owners[user / held];
    const auto word = [&](uint32_t addr) {
        uint32_t value = 0;
        read_tile_bytes(api, home.chip, coord, addr, &value, sizeof(value));
        return value;
    };
    const uint32_t state_addr = dsv41_owner_request(user % held) + uint32_t(offsetof(TtDsv41UserRequest, state));
    const uint32_t done_addr = TT_DSV41_LOOP_ADDR + uint32_t(offsetof(TtDsv41Loop, done));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(dsv41_launch_end_seconds(l));
    const bool ends = dsv41_bench_head.finish_aims || dsv41_bench_head.state_ask || dsv41_bench_latch_aimed();
    uint32_t state = word(state_addr);
    while (ends && state == 0u) {
        if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error("dsv41 step: --latch-limit: block " + std::to_string(block) + "'s user " +
                                     std::to_string(user) + "'s turn did not end within the launch's time");
        }
        state = word(state_addr);
    }
    const uint32_t ended = word(dsv41_owner_user_line(user % held) + uint32_t(offsetof(TtDsv41UserLine, position)));
    Dsv41LatchHost latch;
    const uint32_t position = o.seat ? dsv41_bench_latch_seat(api, l, latch, i, seat).position : ended;
    const std::vector<uint32_t> first_turn =
        dsv41_bench_ring_tokens(api, home.chip, coord, user % held, position, o.seat ? ended : position);
    const uint32_t before = word(done_addr);
    const Dsv41TokenChain &chain = dsv41_bench_token_chain;
    dsv41_latch_stage(api, l, latch, block, user, std::bit_cast<uint32_t>(o.temperature), o.seed,
                      dsv41_bench_latch_request(position, block, user, chain.requests.at(chain.block_at.at(i))));
    const uint32_t staged = word(done_addr);
    dsv41_latch_arm(api, l, latch);
    const std::optional<Dsv41LatchTaken> answer = dsv41_latch_taken(
        api, l, latch, block, user,
        std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::duration<double>(dsv41_launch_end_seconds(l))));
    if (!answer) {
        throw std::runtime_error("dsv41 step: --latch-limit: block " + std::to_string(block) + "'s user " +
                                 std::to_string(user) + "'s record of epoch " + std::to_string(latch.armed) +
                                 " was not taken within the launch's time: no edge followed the arm");
    }
    const Dsv41LatchTaken taken = *answer;
    const uint32_t after = word(done_addr);
    std::printf("dsv41 step: the step-edge latch beside the free launch: block %u's user %u (home %s), its request "
                "line's state %u at position %u, was staged a running request to position %u at temperature %g and "
                "seed %llu under epoch %u: the record's %zu host bytes on its block's 8 owners read back whole, then "
                "the arm word. Its home owner showed %u of the launch's %u steps done before the stage, %u after the "
                "read-back and %u once the records were taken. The 8 owners' records: %s at step %u (taken at the "
                "edge before it), 8 of 8 alike\n",
                block, user, worker_name(home.chip, coord).c_str(), state, position, position + o.limit,
                double(o.temperature), (unsigned long long)o.seed, latch.armed,
                size_t(offsetof(TtDsv41LatchRecord, taken)), before, l.launch.loop_steps, staged, after,
                dsv41_latch_status_name(taken.status), taken.step);
    // The continued turn's trace, where the record was applied.
    state = taken.status == TT_DSV41_LATCH_APPLIED ? dsv41_bench_turn_trace(api, l, i, deadline) : 1u;
    if (!o.seat) {
        return;
    }
    // The seated user's second turn against its first: the tokens of the positions both committed.
    const uint32_t again = word(dsv41_owner_user_line(user % held) + uint32_t(offsetof(TtDsv41UserLine, position)));
    const uint32_t both = std::min(again, ended) - position;
    const std::vector<uint32_t> second_turn =
        dsv41_bench_ring_tokens(api, home.chip, coord, user % held, position, position + both);
    const size_t alike =
        size_t(std::mismatch(second_turn.begin(), second_turn.end(), first_turn.begin()).first - second_turn.begin());
    if (taken.status != TT_DSV41_LATCH_APPLIED || state == 0u || both == 0u || alike != both) {
        throw std::runtime_error("dsv41 step: --latch-seat: block " + std::to_string(block) + "'s user " +
                                 std::to_string(user) + ", seated again at position " + std::to_string(position) +
                                 ", had its continuation " + dsv41_latch_status_name(taken.status) + ", its turn's " +
                                 "state " + std::to_string(state) + " at position " + std::to_string(again) +
                                 " (its first turn's end " + std::to_string(ended) + "): the first " +
                                 std::to_string(alike) + " of " + std::to_string(both) +
                                 " tokens both turns committed are alike");
    }
    std::printf("dsv41 step: the seated user's second turn: from position %u it committed %u tokens to its turn's end "
                "(state %u), its first turn %u: the %u tokens both committed are alike, token for token\n",
                position, again - position, state, ended - position, both);
}

// --latch-limit on a paused line, at the pause before step --latch-step: the latch's user `i` continues as an applied
// record leaves it. Its chain's request line becomes a running one to K tokens past its line's position and its
// chain's line takes the flags' temperature and seed; the host writes both on its block's 8 owners, the request line
// whole and the line's temperature and seed words, where the device's latch copies a record's. A user whose turn has
// not ended or a limit not past its position is refused: the device's latch would answer RUNNING or UNSERVED.
void dsv41_bench_latch_paused(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t i) {
    static_assert(offsetof(TtDsv41UserLine, seed) == offsetof(TtDsv41UserLine, temperature) + 4u);
    constexpr uint32_t sampling_at = uint32_t(offsetof(TtDsv41UserLine, temperature)), sampling_bytes = 12u;
    const Dsv41LatchOptions &o = dsv41_bench_head.latch.value();
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    const uint32_t held = dsv41_column_rows(dsv41_shape(users)) / dsv41_shape(users).user_rows;
    const uint32_t block = uint32_t(i / chain.block_users), user = uint32_t(i % chain.block_users);
    const size_t at = chain.block_at.at(i);
    TtDsv41UserLine &line = chain.lines.at(at);
    const TtDsv41UserRequest request = dsv41_bench_latch_request(line.position, block, user, chain.requests.at(at));
    if (chain.requests.at(at).state == 0u ||
        !dsv41_request_served(request, line.position, dsv41_bench_launch_sampling())) {
        throw std::runtime_error(
            "dsv41 step: --latch-step " + std::to_string(o.step.value()) + ": block " + std::to_string(block) +
            "'s user " + std::to_string(user) + " at position " + std::to_string(line.position) + " has state " +
            std::to_string(chain.requests.at(at).state) + " and would get the limit " + std::to_string(request.limit) +
            ": a continuation is laid for a user whose turn has ended, to a limit past its "
            "position");
    }
    chain.requests.at(at) = request;
    line.temperature = std::bit_cast<uint32_t>(o.temperature);
    line.seed = o.seed;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        const size_t chip = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + p];
        const uint32_t coord = step.chips[chip].owners[user / held];
        write_tile_bytes(api, chip, coord, dsv41_owner_request(user % held), &request, sizeof(request));
        write_tile_bytes(api, chip, coord, dsv41_owner_user_line(user % held) + sampling_at, &line.temperature,
                         sampling_bytes);
    }
    std::printf("dsv41 step: --latch-step %u: at the pause before step %u the host laid block %u's user %u, at "
                "position %u with its turn ended, a running request to position %u and its line temperature %g and "
                "seed %llu on its block's 8 owners, as an applied record of the step-edge latch leaves them\n",
                o.step.value(), o.step.value(), block, user, line.position, request.limit, double(o.temperature),
                (unsigned long long)o.seed);
}

// The host reads on in a looped launch's chain, behind the go: each user whose ring had no room at the launch
// (dsv41_bench_stalled) a slot further, its read position stored in its line at its home chip alone, as a host
// reading the ring there would leave it. The block's chips take it from the home's record of the head's exchange.
void dsv41_token_chain_read(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    Dsv41TokenChain &chain = dsv41_bench_token_chain;
    const uint32_t user_rows = dsv41_shape(users).user_rows, block_users = dsv41_shape(users).block_rows / user_rows;
    const uint32_t held_users = dsv41_column_rows(dsv41_shape(users)) / user_rows;
    for (size_t i = 0; i < chain.lines.size(); ++i) {
        const uint32_t block = uint32_t(i / block_users), user = uint32_t(i % block_users);
        if (!dsv41_bench_stalled(block, user)) {
            continue;
        }
        const Dsv41UserHome home = dsv41_block_user_home(step, users, i);
        ++chain.read[home.chip * chain.chip_users + home.chip_row / user_rows];
        const TtDsv41UserLine line = dsv41_bench_user_line(step.block_chips, users, block, user, home.chip, 0u);
        write_u32(api,
                  open_tile_l1(api, home.chip, step.chips[home.chip].owners[user / held_users],
                               dsv41_owner_user_line(user % held_users) + offsetof(TtDsv41UserLine, read)),
                  line.read);
    }
}

// A user's line as the accept moves it on by a commit of rows 0 to n's tokens, the last of them `anchor`
// (accept_line): a row past the first whose token its request forces (`forced`) takes it from its ring `ring`.
// `tokens` are its stream's rows' tokens as the step began (a pair's two lines', dsv41_stream_tokens), and the line
// takes the rows it holds.
static TtDsv41UserLine dsv41_accept_line(TtDsv41UserLine line, const uint32_t *ring, uint32_t forced,
                                         uint32_t user_rows, const uint32_t *tokens, uint32_t n, uint32_t anchor) {
    const TtDsv41UserLine before = line;
    for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
        line.history[k] = k <= n ? tokens[n - k] : before.history[k - n - 1u];
    }
    line.n = n;
    line.position = before.position + n + 1u;
    line.token[0] = anchor;
    for (uint32_t j = 1; j < std::min(user_rows, TT_DSV41_MAX_USER_ROWS); ++j) {
        line.token[j] = dsv41_accept_token(ring, forced, line.position + j, anchor);
    }
    return line;
}

// A stream's `rows` rows' tokens of its line `first`, and under the pairs (`second`: its pair's second user's line)
// of the two lines (dsv41_pair_token).
static std::array<uint32_t, TT_DSV41_PAIR_ROWS> dsv41_stream_tokens(const TtDsv41UserLine &first,
                                                                    const TtDsv41UserLine *second, uint32_t rows) {
    constexpr uint32_t user_rows = TT_DSV41_STEP_USER_ROWS;
    if (rows > (second ? TT_DSV41_PAIR_ROWS : TT_DSV41_MAX_USER_ROWS)) {
        throw std::runtime_error("dsv41 step: an accept over " + std::to_string(rows) +
                                 " rows of a stream is past the rows its lines hold");
    }
    const TtDsv41UserLine lines[2] = {first, second ? *second : TtDsv41UserLine{}};
    std::array<uint32_t, TT_DSV41_PAIR_ROWS> tokens{};
    for (uint32_t r = 0; r < rows; ++r) {
        tokens[r] = second ? dsv41_pair_token(lines, user_rows, r) : first.token[r];
    }
    return tokens;
}

// The proxy's accept of a user (owner_accept's), on its line `before` and its request line `request` as its step
// began and its rows' tokens `rows`: its commit record but for the layer, and its two lines after it, the line but
// for its step word. The run of its rows whose token is the line's token of the row after, the draft that row
// verifies, cut at the first row whose token ends its turn (dsv41_request_finish), the reason then in the request's
// state and the record's n; no commit where its ring has no room for the step's rows or its turn had ended. A row's
// token is its ring `ring`'s, as the host laid it (dsv41_bench_user_ring), where its request forces it
// (dsv41_accept_token): a request that forces the token after its anchor's with no ring is refused. A pair's first
// user's is over the pair's rows, their tokens the two lines' (`second`: its second user's line as the step began).
struct Dsv41Accepted {
    TtDsv41Commit commit;
    TtDsv41UserLine line;
    TtDsv41UserRequest request;
};
static Dsv41Accepted dsv41_accept_commit(const TtDsv41UserLine &before, const TtDsv41UserRequest &request,
                                         const uint32_t *ring, uint32_t user_rows, const TtDsv41Sample *rows,
                                         const TtDsv41UserLine *second = nullptr) {
    Dsv41Accepted a{{}, before, request};
    TtDsv41Commit &c = a.commit;
    std::fill(std::begin(c.token), std::end(c.token), dsv41_sample_none.token);
    if (!dsv41_request_served(request, before.position, dsv41_head_sampling())) {
        throw std::runtime_error("dsv41 step: an accept does not serve the request line of a user at position " +
                                 std::to_string(before.position) + ": state " + std::to_string(request.state) +
                                 ", limit " + std::to_string(request.limit) + ", forced " +
                                 std::to_string(request.forced) + ", or a kept word not zero");
    }
    if (request.state != 0u) {
        c.n = dsv41_commit_finished(request.state, 0u);
        return a;
    }
    const uint32_t forced = request.forced;
    if (!ring && dsv41_forced_at(forced, before.position + 1u)) {
        throw std::runtime_error("dsv41 step: the request line of a user at position " +
                                 std::to_string(before.position) + " forces its tokens to position " +
                                 std::to_string(forced) + " and the proxy holds no ring of them");
    }
    if (!dsv41_ring_room(before.position, dsv41_accept_rows(user_rows, forced, before.position), before.read)) {
        c.n = TT_DSV41_COMMIT_STALLED;
        return a;
    }
    const std::array<uint32_t, TT_DSV41_PAIR_ROWS> tokens = dsv41_stream_tokens(before, second, user_rows);
    const uint32_t accept_milli = request.penalty[0];
    const bool synth = accept_milli != 0u && !dsv41_forced_at(forced, before.position + 1u);
    const uint32_t target = synth ? dsv41_forced_accept_drafts(before.position, accept_milli, user_rows) : 0u;
    uint32_t n = 0;
    c.token[0] = synth && target != 0u && user_rows > 1u && tokens[1] < TT_DSV41_VOCAB
                     ? tokens[1]
                     : dsv41_accept_token(ring, forced, before.position + 1u, rows[0].token);
    uint32_t finish = dsv41_request_finish(request, c.token[0], before.position + 1u);
    while (finish == 0u && n + 1u < user_rows && (!synth || n < target) && tokens[n + 1u] == c.token[n]) {
        ++n;
        c.token[n] = synth && n < target && n + 1u < user_rows && tokens[n + 1u] < TT_DSV41_VOCAB
                         ? tokens[n + 1u]
                         : dsv41_accept_token(ring, forced, before.position + 1u + n, rows[n].token);
        finish = dsv41_request_finish(request, c.token[n], before.position + 1u + n);
    }
    c.n = finish ? dsv41_commit_finished(finish, n + 1u) : n;
    a.line = dsv41_accept_line(before, ring, forced, user_rows, tokens.data(), n, c.token[n]);
    a.request.state = finish;
    return a;
}

// The proxy's accept of a pair's second user (owner_accept's, under the pairs), on its own lines `before` and
// `request` and its pair's first user's accept `first` over the pair's `rows` rows: the same commit, its line moved
// on by it at its own position and the turn's end in its request's state. Its own request line forces no token
// (owner_accept fails the job on one): a pair's forced tokens are its first user's (`forced` of that user's request
// line and its ring `ring`), and its rows (`user_rows` a user) take the pair's tokens past its first user's rows:
// the forced ones, else the anchor. Its history is the tokens before its rows, that user's rows' past the anchor.
static Dsv41Accepted dsv41_accept_follow(const TtDsv41UserLine &before, const TtDsv41UserRequest &request,
                                         uint32_t rows, uint32_t user_rows, const Dsv41Accepted &first,
                                         const uint32_t *ring, uint32_t forced) {
    if (request.forced) {
        throw std::runtime_error("dsv41 step: a pair's second user's request line forces tokens to position " +
                                 std::to_string(request.forced) + ": a pair's forced tokens are its first user's");
    }
    Dsv41Accepted a{first.commit, before, request};
    const uint32_t count = dsv41_commit_count(first.commit.n);
    if (count == 0u) {
        return a;
    }
    const uint32_t anchor = first.commit.token[count - 1u];
    // Its own history is laid below: the tokens before the commit do not reach its line.
    a.line = dsv41_accept_line(before, nullptr, 0u, rows, first.commit.token, count - 1u, anchor);
    for (uint32_t j = user_rows; j < rows; ++j) {
        a.line.token[j - user_rows] = dsv41_accept_token(ring, forced, first.line.position + j, anchor);
    }
    for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
        a.line.history[k] = first.line.token[user_rows - 1u - k];
    }
    a.request.state = dsv41_commit_reason(first.commit.n);
    return a;
}

// Counts into the finishes a compared accept met (Dsv41Finishes) a user that committed in the step (its line `before`
// and request `asked` as the step began, its record `c`, its rows' tokens `rows`, its stream's rows' tokens as the
// step began `tokens`).
static void dsv41_count_finish(Dsv41Finishes &f, const TtDsv41UserLine &before, const TtDsv41UserRequest &asked,
                               const TtDsv41Commit &c, uint32_t user_rows, const TtDsv41Sample *rows,
                               const uint32_t *tokens) {
    const uint32_t reason = dsv41_commit_reason(c.n), n = dsv41_commit_count(c.n) - 1u;
    const auto stops = [&](uint32_t token) {
        return std::find(std::begin(asked.stop), std::end(asked.stop), token) != std::end(asked.stop);
    };
    if (reason == 0u) {
        f.rejected +=
            std::any_of(rows + n + 1u, rows + user_rows, [&](const TtDsv41Sample &row) { return stops(row.token); });
        return;
    }
    const bool stop = reason == TT_DSV41_FINISH_STOP, cut = n + 1u < user_rows && tokens[n + 1u] == c.token[n];
    ++(stop ? f.stop : f.limit)[n];
    (stop ? f.short_stop : f.short_limit) += cut;
    f.both += stop && before.position + 1u + n == asked.limit;
}

static std::string dsv41_user_line_text(const TtDsv41UserLine &line) {
    char text[320];
    std::snprintf(text, sizeof(text),
                  "step %08x, n %u, position %u, T %08x, seed %016llx, tokens %u %u %u %u %u %u, history %u %u %u, "
                  "read %u",
                  line.step, line.n, line.position, line.temperature, (unsigned long long)line.seed, line.token[0],
                  line.token[1], line.token[2], line.token[3], line.token[4], line.token[5], line.history[0],
                  line.history[1], line.history[2], line.read);
    return text;
}

// Forced rows against the accept's rule (dsv41.h, the accept), on a user of rows' bests 5000 up whose ring holds
// token 3000 + q at each forced position q. A request line with a `forced` is served in every sampling mode, a
// running one whose limit is not past it refused. With the boundary at each row of a step and past it, a row whose
// best is of a forced position commits its ring's token whatever its best, the rows from the boundary their bests,
// and the line it leaves holds the forced tokens past its next anchor's; a draft the first sampled token rejects
// ends the run there, and a row past the first that did not run on its forced token ends it at row 0. A stop token
// among forced tokens ends no turn and the same line's first sampled row's stop token or limit ends it. A user with
// a forced token ahead commits with ring room for two steps' rows and no less. A request that forces no token past
// its user's anchor is the accept without one, ring or none.
static void dsv41_accept_forced_test() {
    constexpr uint32_t user_rows = TT_DSV41_STEP_USER_ROWS, position = 1000u, ahead = 3u * user_rows;
    constexpr uint32_t plain = TT_DSV41_SAMPLING_PLAIN, none = dsv41_sample_none.token;
    size_t checked = 0;
    const auto require = [&](bool held, const std::string &what) {
        ++checked;
        if (!held) {
            throw std::runtime_error("head test: forced rows: " + what);
        }
    };
    const auto text = [](uint32_t q) { return 3000u + q; };
    std::vector<uint32_t> ring(TT_DSV41_RING_TOKENS, none);
    for (uint32_t q = position + 1u; q <= position + ahead; ++q) {
        ring[q % TT_DSV41_RING_TOKENS] = text(q);
    }
    TtDsv41Sample rows[TT_DSV41_PAIR_ROWS];
    for (uint32_t j = 0; j < TT_DSV41_PAIR_ROWS; ++j) {
        rows[j] = {0u, 5000u + j};
    }
    // A line whose rows past the first hold the forced tokens to `forced` and then each the best of the row before.
    const auto line_of = [&](uint32_t forced) {
        TtDsv41UserLine line{};
        line.position = position;
        line.read = position + 1u;
        std::fill(std::begin(line.token), std::end(line.token), none);
        line.token[0] = 7u;
        for (uint32_t j = 1; j < user_rows; ++j) {
            line.token[j] = dsv41_forced_at(forced, position + j) ? text(position + j) : rows[j - 1u].token;
        }
        for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
            line.history[k] = 90u + k;
        }
        return line;
    };
    const auto request_of = [&](uint32_t forced) {
        TtDsv41UserRequest request = dsv41_request_running(position + 64u);
        request.forced = forced;
        return request;
    };
    const auto same = [](const Dsv41Accepted &a, const Dsv41Accepted &b) {
        return std::memcmp(&a.commit, &b.commit, sizeof(a.commit)) == 0 &&
               std::memcmp(&a.line, &b.line, sizeof(a.line)) == 0 && a.request.state == b.request.state;
    };

    for (const uint32_t sampling : {plain, TT_DSV41_SAMPLING_FILTERS, TT_DSV41_SAMPLING_EDITS}) {
        TtDsv41UserRequest request = request_of(position + 8u);
        require(dsv41_request_served(request, position, sampling), "a forced word is refused in a sampling mode");
        request.limit = request.forced;
        require(!dsv41_request_served(request, position, sampling),
                "a running user's limit at its last forced position is served");
        request.limit = request.forced + 1u;
        require(dsv41_request_served(request, position, sampling), "a limit a token past the forced ones is refused");
        request.limit = request.forced;
        request.state = TT_DSV41_FINISH_LIMIT;
        require(dsv41_request_served(request, position, sampling), "an ended user's forced word is refused");
    }
    const TtDsv41UserRequest unforced = request_of(0u), forced_on = request_of(position + 8u);
    require(dsv41_request_digest(forced_on, 0u, 0u) != dsv41_request_digest(unforced, 0u, 0u),
            "a forced word does not move its line's digest");

    // The boundary at row `b`: rows before it forced, its best the first sampled token; past the rows, all forced.
    for (uint32_t b = 0; b <= ahead; b += b < user_rows ? 1u : ahead - user_rows) {
        const uint32_t forced = position + b;
        const TtDsv41UserLine before = line_of(forced);
        const Dsv41Accepted made = dsv41_accept_commit(before, request_of(forced), ring.data(), user_rows, rows);
        TtDsv41UserLine want = before;
        want.n = user_rows - 1u;
        want.position = position + user_rows;
        for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
            want.history[k] = before.token[user_rows - 1u - k];
        }
        bool tokens = made.commit.n == user_rows - 1u && made.request.state == 0u;
        for (uint32_t j = 0; j < user_rows; ++j) {
            const uint32_t q = position + 1u + j;
            tokens = tokens && made.commit.token[j] == (q <= forced ? text(q) : rows[j].token);
        }
        want.token[0] = made.commit.token[user_rows - 1u];
        for (uint32_t j = 1; j < user_rows; ++j) {
            want.token[j] = want.position + j <= forced ? text(want.position + j) : want.token[0];
        }
        require(tokens && std::memcmp(&made.line, &want, sizeof(want)) == 0,
                "with " + std::to_string(b) + " forced tokens ahead the accept commits " +
                    dsv41_tokens_text(made.commit.token, user_rows) + " and leaves " + dsv41_user_line_text(made.line) +
                    "; the forced tokens then the rows' bests leave " + dsv41_user_line_text(want));
        // A draft the first sampled token rejects ends the run at the boundary's row.
        if (b + 1u < user_rows) {
            TtDsv41UserLine bent = before;
            ++bent.token[b + 1u];
            const Dsv41Accepted cut = dsv41_accept_commit(bent, request_of(forced), ring.data(), user_rows, rows);
            require(cut.commit.n == b && cut.commit.token[b] == rows[b].token && cut.commit.token[b + 1u] == none &&
                        cut.line.position == position + b + 1u &&
                        std::count(cut.line.token, cut.line.token + user_rows, rows[b].token) == ptrdiff_t(user_rows),
                    "a rejected draft past " + std::to_string(b) + " forced rows does not end the run at row " +
                        std::to_string(b) + " with every row its token");
        }
        // No forced token ahead: the accept without the word, ring or none.
        if (b == 0u) {
            require(same(made, dsv41_accept_commit(before, request_of(0u), nullptr, user_rows, rows)) &&
                        same(made, dsv41_accept_commit(before, request_of(position - 5u), nullptr, user_rows, rows)),
                    "a request that forces no token past its user's anchor moves the accept");
        }
    }

    const uint32_t all = position + ahead;
    // A row past the first that ran on another token than its forced one: the run ends at row 0, and the line takes
    // the forced tokens.
    TtDsv41UserLine anchors = line_of(all);
    std::fill_n(anchors.token, user_rows, anchors.token[0]);
    const Dsv41Accepted first = dsv41_accept_commit(anchors, request_of(all), ring.data(), user_rows, rows);
    require(first.commit.n == 0u && first.commit.token[0] == text(position + 1u) && first.commit.token[1] == none &&
                first.line.position == position + 1u && first.line.token[0] == text(position + 1u) &&
                first.line.token[1] == text(position + 2u) &&
                first.line.token[user_rows - 1u] == text(position + user_rows),
            "a line of anchors under forced tokens does not commit its first forced token alone and take the next");

    // A stop token among the forced tokens ends no turn; past them a stop token and the limit end it as ever.
    TtDsv41UserRequest stops = request_of(all);
    stops.stop[2] = text(position + 2u);
    const Dsv41Accepted run_on = dsv41_accept_commit(line_of(all), stops, ring.data(), user_rows, rows);
    require(run_on.commit.n == user_rows - 1u && run_on.request.state == 0u &&
                run_on.commit.token[1] == text(position + 2u),
            "a stop token among forced tokens ends its user's turn");
    TtDsv41UserRequest stopped = request_of(position + 1u);
    stopped.stop[2] = rows[1].token;
    const Dsv41Accepted stop = dsv41_accept_commit(line_of(position + 1u), stopped, ring.data(), user_rows, rows);
    require(stop.commit.n == dsv41_commit_finished(TT_DSV41_FINISH_STOP, 2u) &&
                stop.request.state == TT_DSV41_FINISH_STOP && stop.commit.token[0] == text(position + 1u) &&
                stop.commit.token[1] == rows[1].token && stop.line.position == position + 2u,
            "the first sampled row's stop token does not end the turn of a user whose forced tokens are behind it");
    TtDsv41UserRequest limited = request_of(position + 2u);
    limited.limit = limited.forced + 1u;
    const Dsv41Accepted limit = dsv41_accept_commit(line_of(position + 2u), limited, ring.data(), user_rows, rows);
    require(limit.commit.n == dsv41_commit_finished(TT_DSV41_FINISH_LIMIT, 3u) &&
                limit.request.state == TT_DSV41_FINISH_LIMIT && limit.commit.token[2] == rows[2].token &&
                limit.line.position == position + 3u,
            "a limit a token past the forced ones does not end the turn at the first sampled token");

    // Ring room: with a forced token ahead, two steps' rows; a step's with none.
    TtDsv41UserLine tight = line_of(all);
    tight.read = position + 1u + user_rows - TT_DSV41_RING_TOKENS;
    const Dsv41Accepted stalled = dsv41_accept_commit(tight, request_of(all), ring.data(), user_rows, rows);
    require(stalled.commit.n == TT_DSV41_COMMIT_STALLED && std::memcmp(&stalled.line, &tight, sizeof(tight)) == 0 &&
                dsv41_accept_commit(tight, request_of(position), ring.data(), user_rows, rows).commit.n == 0u &&
                dsv41_accept_commit(tight, request_of(0u), nullptr, user_rows, rows).commit.n == 0u,
            "a user with a forced token ahead commits with room for one step's rows, or one with none does not");
    tight.read += user_rows;
    require(dsv41_accept_commit(tight, request_of(all), ring.data(), user_rows, rows).commit.n == user_rows - 1u,
            "a user with a forced token ahead and room for two steps' rows does not commit");

    bool refused = false;
    try {
        (void)dsv41_accept_commit(line_of(all), request_of(all), nullptr, user_rows, rows);
    } catch (const std::runtime_error &error) {
        refused = std::string(error.what()).find("the proxy holds no ring of them") != std::string::npos;
    }
    require(refused, "a request that forces tokens with no ring is not refused by name");

    // A pair (dsv41.h, TT_DSV41_UNROUTED_PAIRS): its first user's request and ring force the pair's rows' tokens, its
    // second user's line holds the pair's tokens past the first's rows, forced or the anchor, and the first's the
    // rows it has room for.
    constexpr uint32_t pair_rows = TT_DSV41_PAIR_ROWS, held = TT_DSV41_MAX_USER_ROWS;
    for (uint32_t b = 0; b <= ahead; ++b) {
        const uint32_t forced = position + b;
        TtDsv41UserLine slot_a = line_of(forced), slot_b = line_of(0u);
        for (uint32_t j = user_rows; j < pair_rows; ++j) {
            const uint32_t token = dsv41_forced_at(forced, position + j) ? text(position + j) : rows[j - 1u].token;
            slot_b.token[j - user_rows] = token;
            if (j < held) {
                slot_a.token[j] = token;
            }
        }
        slot_b.position = position + user_rows;
        const Dsv41Accepted made =
            dsv41_accept_commit(slot_a, request_of(forced), ring.data(), pair_rows, rows, &slot_b);
        const Dsv41Accepted follow =
            dsv41_accept_follow(slot_b, request_of(0u), pair_rows, user_rows, made, ring.data(), forced);
        const uint32_t next = position + pair_rows;
        bool lines = made.commit.n == pair_rows - 1u && made.line.position == next &&
                     follow.line.position == next + user_rows &&
                     std::memcmp(&follow.commit, &made.commit, sizeof(made.commit)) == 0;
        for (uint32_t j = 0; j < pair_rows; ++j) {
            lines = lines && made.commit.token[j] ==
                                 (dsv41_forced_at(forced, position + 1u + j) ? text(position + 1u + j) : rows[j].token);
        }
        for (uint32_t j = 1; j < held; ++j) {
            lines = lines && made.line.token[j] == (next + j <= forced ? text(next + j) : made.line.token[0]);
        }
        for (uint32_t j = 0; j < user_rows; ++j) {
            const uint32_t q = next + user_rows + j;
            lines = lines && follow.line.token[j] == (q <= forced ? text(q) : made.line.token[0]);
        }
        for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
            lines = lines && follow.line.history[k] == made.line.token[user_rows - 1u - k];
        }
        require(lines, "with " + std::to_string(b) + " forced tokens ahead a pair's accept leaves " +
                           dsv41_user_line_text(made.line) + " and its second user's line " +
                           dsv41_user_line_text(follow.line) +
                           ": the forced tokens past the next anchor's over the pair's rows, the second user's rows' "
                           "from the first's line");
    }
    refused = false;
    try {
        const TtDsv41UserLine second = line_of(0u);
        const Dsv41Accepted made = dsv41_accept_commit(line_of(0u), request_of(0u), nullptr, pair_rows, rows, &second);
        (void)dsv41_accept_follow(second, request_of(all), pair_rows, user_rows, made, nullptr, 0u);
    } catch (const std::runtime_error &error) {
        refused = std::string(error.what()).find("a pair's forced tokens are its first user's") != std::string::npos;
    }
    require(refused, "a pair's second user's request that forces tokens is not refused by name");

    // Forced speculative-decoding acceptance length (penalty[0], accept_milli): exact floor/ceil draft counts per
    // verify cycle, real draft token commitment, bonus token at target, forced-tail precedence, and pairs up to 8.
    {
        auto req_al = [&](uint32_t lim, uint32_t milli) {
            TtDsv41UserRequest r = dsv41_request_running(lim);
            r.penalty[0] = milli;
            return r;
        };
        auto served_al = [&](uint32_t milli) {
            const TtDsv41UserRequest r = req_al(position + 100u, milli);
            return dsv41_request_served(r, position, TT_DSV41_SAMPLING_PLAIN);
        };
        require(!served_al(999u) && !served_al(TT_DSV41_COMMIT_TOKENS * 1000u + 1u) && served_al(1000u) &&
                    served_al(3710u),
                "accept_milli validation accepts 0 or [1000, commit_tokens*1000] and refuses out-of-range values");
        for (const uint32_t milli : {1000u, 2000u, 2500u, 3710u, 4000u}) {
            TtDsv41UserLine line = line_of(0u);
            line.position = 100u;
            line.read = 100u;
            uint32_t committed = 0;
            constexpr uint32_t steps = 100u;
            for (uint32_t s = 0; s < steps; ++s) {
                // Drafts differ from bests[0..3] so normal accept would commit 1 token; forced AL must override.
                for (uint32_t j = 0; j < user_rows; ++j) {
                    line.token[j] = 100u + j;
                }
                TtDsv41Sample step_rows[TT_DSV41_MAX_USER_ROWS];
                for (uint32_t j = 0; j < user_rows; ++j) {
                    step_rows[j] = {0u, 9000u + j};
                }
                const Dsv41Accepted a =
                    dsv41_accept_commit(line, req_al(line.position + 1000u, milli), nullptr, user_rows, step_rows);
                const uint32_t k = dsv41_commit_count(a.commit.n);
                require(k >= 1u && k <= user_rows, "forced accept length commits within [1, user_rows]");
                for (uint32_t j = 0; j + 1u < k; ++j) {
                    require(a.commit.token[j] == line.token[j + 1u],
                            "forced accepted draft commits the real draft token");
                }
                require(a.commit.token[k - 1u] == step_rows[k - 1u].token,
                        "last committed token in forced accept is the verifier bonus token");
                committed += k;
                line = a.line;
                line.read = line.position;
            }
            // After snapping on step 0, mean committed tokens over 100 steps matches milli / 1000 within 1 token.
            const uint32_t want = (steps * milli) / 1000u;
            require(committed + user_rows >= want && committed <= want + user_rows,
                    "mean acceptance length for milli " + std::to_string(milli) + " got " + std::to_string(committed) +
                        " vs " + std::to_string(want));
        }
        // Forced AL 1.0 (1000) rejects even when all drafts match bests[0..3].
        TtDsv41UserLine match_line = line_of(0u);
        match_line.position = 200u;
        match_line.read = 200u;
        for (uint32_t j = 0; j < user_rows; ++j) {
            match_line.token[j] = 500u + j;
        }
        TtDsv41Sample match_rows[TT_DSV41_MAX_USER_ROWS];
        for (uint32_t j = 0; j < user_rows; ++j) {
            match_rows[j] = {0u, 501u + j};
        }
        const Dsv41Accepted cap1 =
            dsv41_accept_commit(match_line, req_al(match_line.position + 100u, 1000u), nullptr, user_rows, match_rows);
        require(dsv41_commit_count(cap1.commit.n) == 1u && cap1.commit.token[0] == match_rows[0].token,
                "forced AL 1.0 caps acceptance at 1 token even when all drafts match");
    }
    std::printf("dsv41 head test: forced rows: a request's forced word is served in every sampling mode with its "
                "limit past it; with 0 to %u forced tokens ahead of a user of %u rows, and %u, its accept commits "
                "the ring's tokens of the forced positions whatever its rows' bests and then the bests, and leaves "
                "the forced tokens past its next anchor's in its line; a stop token among them ends no turn, the "
                "first sampled row's stop token or limit does; a forced user commits with ring room for two steps' "
                "rows; a request that forces nothing ahead is the accept without one; a pair's first user's "
                "request forces the pair's %u rows and its second user's line takes its rows' tokens from the "
                "first's; %zu checks\n",
                user_rows, user_rows, ahead, pair_rows, checked);
}

// The accept after a head's launch of `passes` passes (the step loop), at both column owners of every
// chip: each of its users' commit records, its line as the accept left it (the next step's nonce, its position, its
// rows' tokens the next anchor, its history; a user with no room in its ring only its step word moved) and the
// ring's slots at its rows' positions (its committed tokens, no token past them) against the proxy's accept on the
// rows' tokens (`rows`: dsv41_check_head_owners') and the bench's lines (dsv41_bench_user_line), and its state. The
// ring is compared from the launch's first position: no token there, then every token the user has committed in the
// launch (a looped launch's chain's, dsv41_token_chain_committed, and this step's), no token past them. Then
// every chip's records against those of its block's place 0, device against device. `tables` are the blocks' row
// tables, `drafts` what the bench aimed at. Returns the values compared and the proxy's accepts; prints the users by
// accept length and the accept's times. An accept length aimed at that no user of the launch has fails the check (the
// bench's drafts aim at every length; a load's launch has none and aims at 0; a verify whose rows a chain's drafter
// drafted aims at none, `drafts`' aims off), as does a launch with no user whose ring has no room. Each user's
// request line is compared whole against the proxy's after the accept (its state the
// reason the accept latched), and under --finish-aims the launch must have met every finish its request lines aim
// at (`drafts`' finishes, dsv41_head_finishes), a later step of such a launch a user whose turn had ended.
static Dsv41HeadChecked dsv41_check_head_accept(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                                const std::vector<std::vector<TtDsv41HeadRow>> &tables,
                                                const std::vector<std::vector<TtDsv41Sample>> &rows,
                                                const Dsv41HeadDrafts &drafts) {
    constexpr uint32_t owners = TT_DSV41_CHIP_OWNERS, places = TT_DSV41_BLOCK_CHIPS;
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t user_rows = shape.user_rows, block_rows = dsv41_shape(users).block_rows;
    const uint32_t column_rows = dsv41_column_rows(dsv41_shape(users)), block_users = block_rows / user_rows;
    const uint32_t held_users = column_rows / user_rows;
    const size_t chips = step.chips.size(), blocks = chips / places;
    if (drafts.aims && drafts.aimed.size() != blocks * block_users) {
        throw std::runtime_error("dsv41 step: the head's accept has no drafts to compare on");
    }
    // The proxy's: each block user's commit (its layer the chip's to say) and its line after it, its step word the
    // chip's to say, as its home chip holds it.
    std::vector<TtDsv41Commit> commits(blocks * block_users);
    std::vector<TtDsv41UserLine> before(commits.size()), after(commits.size());
    std::vector<TtDsv41UserRequest> requests(commits.size());
    // Each user's first position of the launch and the tokens it has committed from there, this step's last.
    std::vector<uint32_t> first_position(commits.size());
    std::vector<std::vector<uint32_t>> committed(commits.size()), tokens(commits.size());
    // Under the pairs a pair's first user's accept is over the pair's rows, and the user after it follows it.
    const bool pairs = dsv41_bench_pairs();
    const uint32_t accept_rows = dsv41_bench_accept_rows();
    Dsv41Accepted made;
    TtDsv41UserRequest pair_request{};
    const uint32_t *pair_ring = nullptr;
    std::optional<TtDsv41UserLine> pair_second;
    std::array<uint32_t, TT_DSV41_PAIR_ROWS> stream_tokens{};
    // The line of the user after block `b`'s user `k`, its pair's second, as its home chip holds it.
    const auto second_line = [&](uint32_t b, uint32_t k) {
        const size_t home = step.block_chips[b * places + dsv41_row_home(shape, (k + 1u) * user_rows).place];
        return dsv41_bench_user_line(step.block_chips, users, b, k + 1u, home, 0u);
    };
    std::vector<size_t> by_length(accept_rows), by_aim(accept_rows);
    // The lengths the bench's laid drafts aim its users at.
    std::vector<uint8_t> aims_laid;
    size_t unplaced = 0, accepted = 0, greedy_anchors = 0, stalled = 0, ring_slots = 0, earlier = 0;
    Dsv41Finishes finishes{std::vector<size_t>(accept_rows), std::vector<size_t>(accept_rows)};
    for (size_t i = 0; i < commits.size(); ++i) {
        const uint32_t b = uint32_t(i / block_users), k = uint32_t(i % block_users), first = k * user_rows;
        const Dsv41RowHome row_home = dsv41_row_home(shape, first);
        const size_t home = step.block_chips[b * places + row_home.place];
        before[i] = dsv41_bench_user_line(step.block_chips, users, b, k, home, 0u);
        const TtDsv41UserRequest asked = dsv41_bench_user_request(step.block_chips, users, b, k);
        // The line's position is the step's: the launch's and the user's commits since, as its rows run at.
        const uint32_t position = dsv41_head_row_position(step.block_chips, users, b, first);
        committed[i] = dsv41_token_chain_committed(home, row_home.chip_row / user_rows);
        earlier += committed[i].size();
        first_position[i] = position - uint32_t(committed[i].size());
        if (position != before[i].position) {
            throw std::runtime_error(
                "dsv41 step: the head's block " + std::to_string(b) + "'s user " + std::to_string(k) +
                "'s line is at position " + std::to_string(before[i].position) + " and its rows run from " +
                std::to_string(position) + " after " + std::to_string(committed[i].size()) + " commits");
        }
        ring_slots += places * (committed[i].size() + accept_rows + 1u);
        const bool follows = dsv41_pair_follows(pairs, k);
        // A user whose request forces tokens is aimed at no length: its rows' drafts are the forced tokens. A pair's
        // second user's aim is its first's.
        if (drafts.aims && !follows && !asked.forced) {
            aims_laid.push_back(drafts.aimed[i]);
        }
        // A pair's first user's accept is on the two users' lines, and its follower's on that user's request and ring.
        if (!follows) {
            pair_request = asked;
            pair_ring = dsv41_bench_user_ring(step.block_chips, users, b, k);
            pair_second = pairs ? std::optional(second_line(b, k)) : std::nullopt;
            stream_tokens = dsv41_stream_tokens(before[i], pair_second ? &*pair_second : nullptr, accept_rows);
        }
        const TtDsv41UserLine *second = pair_second ? &*pair_second : nullptr;
        made = follows
                   ? dsv41_accept_follow(before[i], asked, accept_rows, user_rows, made, pair_ring, pair_request.forced)
                   : dsv41_accept_commit(before[i], asked, pair_ring, accept_rows, &rows[b][first], second);
        const TtDsv41Commit &c = commits[i] = made.commit;
        after[i] = made.line;
        requests[i] = made.request;
        const uint32_t count = dsv41_commit_count(c.n);
        if (count == 0u) {
            ++(asked.state ? finishes.ended : stalled);
            continue;
        }
        const uint32_t n = count - 1u;
        tokens[i].assign(c.token, c.token + count);
        committed[i].insert(committed[i].end(), tokens[i].begin(), tokens[i].end());
        if (follows) {
            continue;
        }
        ++by_length[n];
        if (drafts.aims) {
            ++by_aim[drafts.aimed[i]];
            unplaced += drafts.unplaced[i];
        }
        accepted += n;
        greedy_anchors += tables[b][first + n].tau == 0u;
        dsv41_count_finish(finishes, before[i], asked, c, accept_rows, &rows[b][first], stream_tokens.data());
    }
    const auto text = [&](const TtDsv41Commit &c) {
        const uint32_t reason = dsv41_commit_reason(c.n), count = dsv41_commit_count(c.n);
        std::string s = c.n == TT_DSV41_COMMIT_STALLED ? "nothing (no room in its ring), tokens"
                        : reason ? "its turn's end (reason " + std::to_string(reason) + ") with " +
                                       std::to_string(count) + " tokens, tokens"
                                 : "n " + std::to_string(c.n) + ", tokens";
        for (const uint32_t token : c.token) {
            s += token == dsv41_sample_none.token ? " -" : " " + std::to_string(token);
        }
        return s;
    };
    struct Times {
        std::array<double, owners> accept, done;
    };
    std::vector<Times> times(chips);
    std::vector<std::vector<TtDsv41Commit>> device(chips, std::vector<TtDsv41Commit>(block_users));
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const size_t block = step.places[chip] / places;
        uint32_t layer, relay_first = UINT32_MAX;
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_ATTN_DONE_ADDR, &layer, sizeof(layer));
        for (const uint32_t router : c.routers) {
            uint32_t stamp;
            read_tile_bytes(api, chip, router, TT_DSV41_ROUTER_HEAD_STAMPS_ADDR, &stamp, sizeof(stamp));
            relay_first = std::min(relay_first, stamp);
        }
        std::vector<TtDsv41UserLine> lines(held_users);
        std::vector<TtDsv41UserRequest> asked(held_users);
        for (uint32_t o = 0; o < owners; ++o) {
            const uint32_t coord = c.owners[o];
            const auto fail = [&](const std::string &what) {
                throw std::runtime_error("dsv41 step: the head's accept at chip " + std::to_string(chip) +
                                         "'s column owner " + std::to_string(o) + " (" + worker_name(chip, coord) +
                                         "): " + what);
            };
            uint32_t state[TT_DSV41_OWNER_HEAD_STAMPS + 5u];
            TtDsv41Commit *got = device[chip].data() + o * held_users;
            read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_HEAD_STATE_ADDR, state, sizeof(state));
            read_tile_bytes(api, chip, coord, dsv41_owner_user_line(0u), lines.data(),
                            lines.size() * sizeof(TtDsv41UserLine));
            read_tile_bytes(api, chip, coord, dsv41_owner_request(0u), asked.data(),
                            asked.size() * sizeof(TtDsv41UserRequest));
            read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_COMMIT_ADDR, got, held_users * sizeof(TtDsv41Commit));
            if (state[0] != layer || state[1] != TT_DSV41_OWNER_HEAD_DONE) {
                char what[120];
                std::snprintf(what, sizeof(what), "its state is layer %08x, step %u; the end's layer is %08x", state[0],
                              state[1], layer);
                fail(what);
            }
            for (uint32_t u = 0; u < held_users; ++u) {
                TtDsv41Commit want = commits[block * block_users + o * held_users + u];
                want.layer = layer;
                if (std::memcmp(&got[u], &want, sizeof(want)) != 0) {
                    char layers[80];
                    std::snprintf(layers, sizeof(layers), " under layer %08x (the end's %08x)", got[u].layer, layer);
                    fail("its user " + std::to_string(u) + " (block rows from " +
                         std::to_string(o * column_rows + u * user_rows) + ") commits " + text(got[u]) + layers +
                         ", the proxy has " + text(want));
                }
            }
            for (uint32_t u = 0; u < held_users; ++u) {
                const size_t i = block * block_users + o * held_users + u;
                // The line's read position is the host's at this chip, its step word the launch's nonce a step on.
                TtDsv41UserLine want = after[i];
                want.read =
                    dsv41_bench_user_line(step.block_chips, users, uint32_t(block), o * held_users + u, chip, 0u).read;
                want.step = tt_nonce_add(layer, TT_DSV41_STEP_NONCES - passes);
                if (std::memcmp(&lines[u], &want, sizeof(want)) != 0) {
                    fail("its user " + std::to_string(u) + "'s line is " + dsv41_user_line_text(lines[u]) +
                         "; the proxy has " + dsv41_user_line_text(want));
                }
                if (std::memcmp(&asked[u], &requests[i], sizeof(TtDsv41UserRequest)) != 0) {
                    fail("its user " + std::to_string(u) + "'s request line is " + dsv41_request_text(asked[u]) +
                         "; the proxy has " + dsv41_request_text(requests[i]));
                }
                // The ring's slots from the launch's first position through the step's rows: no token at the first
                // (the launch began on an empty ring), the launch's committed tokens, no token past them but those
                // the host laid there, which the user's request forces.
                const TtDsv41Commit &commit = commits[i];
                const size_t held = before[i].position - first_position[i];
                const uint32_t *laid =
                    dsv41_bench_user_ring(step.block_chips, users, uint32_t(block), o * held_users + u);
                for (uint32_t j = 0; j <= held + accept_rows; ++j) {
                    uint32_t slot;
                    read_tile_bytes(api, chip, coord, dsv41_owner_ring(u, first_position[i] + j), &slot, sizeof(slot));
                    const uint32_t ahead =
                        laid ? laid[(first_position[i] + j) % TT_DSV41_RING_TOKENS] : dsv41_sample_none.token;
                    const uint32_t token = j && j <= committed[i].size() ? committed[i][j - 1u] : ahead;
                    if (slot != token) {
                        fail("its user " + std::to_string(u) + "'s ring holds " + std::to_string(slot) +
                             " at position " + std::to_string(first_position[i] + j) + ", the proxy has " +
                             std::to_string(token) + " (it commits " + text(commit) + " after " + std::to_string(held) +
                             " tokens of the launch)");
                    }
                }
            }
            const uint32_t *t = state + TT_DSV41_OWNER_HEAD_STAMPS;
            times[chip].accept[o] = double(t[4] - t[3]) / c.mhz;
            times[chip].done[o] = double(t[4] - relay_first) / c.mhz;
        }
    });
    // The block's chips against its place 0's, as read.
    for (size_t i = 0; i < chips * block_users; ++i) {
        const size_t chip = i / block_users, k = i % block_users;
        const size_t block = step.places[chip] / places, zero = step.block_chips[block * places];
        if (std::memcmp(&device[chip][k], &device[zero][k], sizeof(TtDsv41Commit)) != 0) {
            throw std::runtime_error("dsv41 step: the head's commit of block " + std::to_string(block) + "'s user " +
                                     std::to_string(k) + " is " + text(device[chip][k]) + " at chip " +
                                     std::to_string(chip) + " and " + text(device[zero][k]) + " at chip " +
                                     std::to_string(zero));
        }
    }
    std::string lengths, aims;
    for (uint32_t n = 0; n < accept_rows; ++n) {
        lengths += (n ? ", " : "") + std::to_string(by_length[n]);
        aims += (n ? ", " : "") + std::to_string(by_aim[n]);
    }
    const auto missed = [&](uint8_t aimed) { return by_length[aimed] == 0u; };
    // In a looped launch's chain the host reads on, and a step may find every ring with room (dsv41_check_end
    // counts the launch's).
    const bool chained = dsv41_bench_token_chain.chip_users != 0u;
    const bool aim_missed = std::any_of(aims_laid.begin(), aims_laid.end(), missed);
    // Under the pairs the bench's one user with no room (dsv41_bench_stalled) is a pair's second, which follows its
    // first's accept: no pair stalls.
    if (aim_missed || (stalled == 0u && !chained && !pairs)) {
        throw std::runtime_error("dsv41 step: the head's accept was not compared at every accept length aimed at and "
                                 "at a ring with no room: the users by length 0 to " +
                                 std::to_string(user_rows - 1u) + " are " + lengths + " (aimed at " + aims + "), " +
                                 std::to_string(stalled) + " with no room");
    }
    // Under --finish-aims every finish the launch's request lines aim at must have been met (dsv41_head_finishes),
    // and a step after one that committed compares a user whose turn had ended.
    const Dsv41Finishes &want = drafts.finishes;
    const auto short_of = [](const std::vector<size_t> &got, const std::vector<size_t> &aimed) {
        return !std::equal(aimed.begin(), aimed.end(), got.begin(), std::less_equal<size_t>());
    };
    const bool unmet = short_of(finishes.stop, want.stop) || short_of(finishes.limit, want.limit) ||
                       finishes.short_stop < want.short_stop || finishes.short_limit < want.short_limit ||
                       finishes.both < want.both || finishes.rejected < want.rejected;
    const std::string ends = dsv41_finishes_text(finishes);
    if (unmet || (earlier && !dsv41_bench_requests.empty() && finishes.ended == 0u)) {
        throw std::runtime_error("dsv41 step: the head's accept did not meet every finish --finish-aims aimed at (" +
                                 dsv41_finishes_text(want) +
                                 "), or past a looped launch's first step no user whose turn had ended: " + ends);
    }
    std::vector<double> accept, done;
    for (const Times &t : times) {
        accept.insert(accept.end(), t.accept.begin(), t.accept.end());
        done.insert(done.end(), t.done.begin(), t.done.end());
    }
    const auto most = [](const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); };
    constexpr size_t commit_words = sizeof(TtDsv41Commit) / 4u;
    // An owner's users' records, lines and ring slots and its state's layer and step; then the records device to
    // device.
    constexpr size_t line_words = (sizeof(TtDsv41UserLine) + sizeof(TtDsv41UserRequest)) / 4u;
    const size_t values = chips * owners * (held_users * (commit_words + line_words) + 2u) + ring_slots +
                          chips * block_users * commit_words;
    const size_t galaxy = commits.size() - stalled - finishes.ended, last = by_length[accept_rows - 1u];
    std::printf(
        "dsv41 step: the head's accept: at %zu column owners on %zu chips every user's commit record (the end's "
        "layer, n and its tokens), its line (the next step's nonce, its position past its commit, the next anchor in "
        "its rows, its history), its request line (its state the reason its turn ended for) and its ring from the "
        "launch's first position (every token it has committed in the launch, none past them) match the proxy's "
        "accept on the rows' tokens, %zu "
        "values; %zu users' records are the same at their block's 8 chips, device against device; %zu users have no "
        "room in their rings by their home chips' read positions (the block's other chips hold positions that say "
        "the opposite) and commit nothing; the Galaxy's other %zu users of %u rows by accept length 0 to %u: %s (the "
        "bench aimed at: %s; %zu users' runs end early, a draft of theirs another row's token and not placed); %zu "
        "drafts accepted; %zu correction tokens (users short of every draft) and %zu users with every draft accepted; "
        "the next anchor a greedy row's token for %zu users, a sampled row's for %zu; an owner, us, median (most): "
        "its accept %.1f (%.1f); its commit line whole %.1f (%.1f) after the first place's x_attn pieces of the end "
        "in at a router tile of its chip\n",
        chips * owners, chips, values, chips * block_users, stalled, galaxy, accept_rows, accept_rows - 1u,
        lengths.c_str(), drafts.aims ? aims.c_str() : "no length, the rows' drafts their draft step's", unplaced,
        accepted, galaxy - last, last, greedy_anchors, galaxy - greedy_anchors, dsv41_head_median(accept), most(accept),
        dsv41_head_median(done), most(done));
    std::printf("dsv41 step: the head's accept's turn ends: %s; %s is laid no stop token and the launch's bound as "
                "its limit, the first position past any its steps can commit (%u past its line's at the launch)\n",
                ends.c_str(),
                dsv41_bench_requests.empty() ? "no finish is aimed at (no --finish-aims): every user"
                                             : "--finish-aims: a user it aims at nothing",
                dsv41_bench_limit(0u, user_rows));
    return {values, {std::move(after), std::move(tokens), std::move(requests)}};
}

// The head's compare after the end's launch of `passes` passes (--head), against the proxy's end (`end`,
// every `stride`-th chip's users as dsv41_check_end has them). At router tile q of each chip of a user's block, place
// q's sum of squares of the user's row in the tile's line of the end's x_attn pieces, and the row's slice in the spans
// the tile relayed that x out as. At every member of every chip: the row table (every row's sampling state, made from
// its user's (dsv41_head_user) and its scale, the checked rows' scales the proxy's and the others' the device's own),
// the last part cast into each x slot (the checked rows' bytes), its count of the 8 parts, and
// at router tile 0 the parts' counts. Then the members' logits and bests (dsv41_check_head_logits) and the merges, to
// each row's token at its column owners. With `turn`, a draft launch's Markov turns: every member has counted each
// turn's part, its x slot 0 holds the last turn's x of the checked rows (the holders' steps done with
// it), and its logits are the turns'. Returns the values compared, the blocks' row tables and the rows' tokens;
// prints the casts' time.
struct Dsv41HeadCompared {
    size_t values;
    std::vector<std::vector<TtDsv41HeadRow>> tables;
    Dsv41HeadTokens tokens;
};

// A member's x slot 0's part as its end of a looped launch's step of nonce `step` leaves it (dsv41_member_end): each
// of its slots' tails' nonces back at the step's, whole, over the part's bytes there.
static Dsv41HeadPart dsv41_head_part_tailed(Dsv41HeadPart part, uint32_t step) {
    for (uint32_t at = TT_DSV41_MOE_SLOT_TAIL; at + 4u <= part.want.size(); at += TT_DSV41_MOE_SLOT_BYTES) {
        std::memcpy(&part.want[at], &step, 4u);
        std::fill_n(&part.mask[at], 4u, uint8_t(0xFF));
    }
    return part;
}
static Dsv41HeadCompared dsv41_check_head_tokens(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                                 size_t stride, const Dsv41EndExpected &end,
                                                 const Dsv41HeadOptions &head, const Dsv41HeadTurn *turn) {
    const Dsv41Shape shape = dsv41_shape(users);
    const size_t chips = step.chips.size();
    const uint32_t block_rows = dsv41_shape(users).block_rows, per_owner = users / TT_DSV41_CHIP_OWNERS;
    std::vector<uint16_t> values(size_t(users) * TT_DSV41_DIM);
    std::vector<uint8_t> spans(2u * dsv41_shared_halves(block_rows) * TT_DSV41_ROUTER_SPANS_BYTES);
    std::vector<uint32_t> squares(block_rows);
    // Each block's rows' table, the checked rows' scales in it (`scaled`), and its parts of x.
    const uint32_t blocks = uint32_t(chips) / TT_DSV41_BLOCK_CHIPS, part_bytes = dsv41_logits_x_part_bytes(block_rows);
    std::vector<std::vector<TtDsv41HeadRow>> tables(blocks, std::vector<TtDsv41HeadRow>(block_rows));
    std::vector<std::vector<bool>> scaled(blocks, std::vector<bool>(block_rows));
    std::vector<std::array<Dsv41HeadPart, TT_DSV41_LOGITS_PARTS>> parts(blocks);
    for (uint32_t b = 0; b < blocks; ++b) {
        for (Dsv41HeadPart &part : parts[b]) {
            part = {std::vector<uint8_t>(part_bytes), std::vector<uint8_t>(part_bytes)};
        }
    }
    size_t checked = 0;
    for (size_t chip = 0; chip < dsv41_home_chips(chips); chip += stride) {
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS,
                       place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        const size_t first = chip / stride * users;
        for (uint32_t local = 0; local < users; ++local) {
            const uint16_t *row_values = values.data() + size_t(local) * TT_DSV41_DIM;
            const uint32_t row = dsv41_block_row(shape, place, local / per_owner, local % per_owner);
            dsv41_row_values(end.rows.data() + (first + local) * TT_DSV41_ROW_BYTES,
                             values.data() + size_t(local) * TT_DSV41_DIM);
            tables[block][row].scale = std::bit_cast<uint32_t>(
                dsv41_norm_scale_expected(end.squares.data() + (first + local) * TT_DSV41_BLOCK_CHIPS));
            scaled[block][row] = true;
            for (uint32_t q = 0; q < TT_DSV41_LOGITS_PARTS; ++q) {
                dsv41_head_part_row(parts[block][q], block_rows, row, row_values + q * TT_DSV41_SLICE);
            }
        }
        for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * TT_DSV41_BLOCK_CHIPS; ++i) {
            const uint32_t p = i / TT_DSV41_BLOCK_CHIPS, q = i % TT_DSV41_BLOCK_CHIPS;
            const size_t at = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + p];
            const uint32_t router = step.chips[at].routers[q];
            read_tile_bytes(api, at, router, TT_DSV41_ROUTER_ATTN_SQUARES_ADDR, squares.data(), squares.size() * 4u);
            read_tile_bytes(api, at, router, TT_DSV41_ROUTER_SPANS_ADDR, spans.data(), spans.size());
            for (uint32_t local = 0; local < users; ++local) {
                const uint32_t g = uint32_t(chip) * users + local;
                const uint32_t row = dsv41_block_row(shape, place, local / per_owner, local % per_owner);
                const uint32_t want = std::bit_cast<uint32_t>(end.squares[(first + local) * TT_DSV41_BLOCK_CHIPS + q]);
                if (squares[row] != want) {
                    char text[200];
                    std::snprintf(text, sizeof(text),
                                  "dsv41 step: the head's sum of squares of user %u's place %u at chip %zu's router "
                                  "tile is %08x, the proxy has %08x",
                                  g, q, at, squares[row], want);
                    throw std::runtime_error(text);
                }
                check_dsv41_spans_row(spans, block_rows, row,
                                      values.data() + size_t(local) * TT_DSV41_DIM + q * TT_DSV41_SLICE, g, q);
            }
            checked += users * (1u + TT_DSV41_SLICE + TT_DSV41_SLICE_EXPONENTS);
        }
    }
    std::printf("dsv41 step: the head after the step's end: %zu values of the rows' sums of squares and of the end's x "
                "as spans at the router tiles match the proxy\n",
                checked);
    // A draft launch's Markov turns' x of the checked rows, each row's own turn's, and slot 0 as the last turn leaves
    // it: that turn's rows' x, zero in the others.
    const uint32_t last_turn = dsv41_turns_run(dsv41_bench_pairs()) - 1u;
    const std::vector<uint16_t> zero_x(dsv41_dram_markov_rank);
    std::vector<Dsv41HeadPart> markov(turn ? blocks : 0u,
                                      {std::vector<uint8_t>(part_bytes), std::vector<uint8_t>(part_bytes)});
    std::vector<std::vector<std::vector<uint16_t>>> turn_x(markov.size(),
                                                           std::vector<std::vector<uint16_t>>(block_rows));
    for (uint32_t at = 0; at < markov.size() * block_rows; ++at) {
        const uint32_t b = at / block_rows, row = at % block_rows;
        if (!scaled[b][row]) {
            continue;
        }
        turn_x[b][row] = turn->x(turn->before(b, row), std::bit_cast<float>(tables[b][row].scale));
        dsv41_head_markov_row(
            markov[b], block_rows, row,
            (dsv41_stream_row(dsv41_bench_pairs(), shape.user_rows, row) == last_turn ? turn_x[b][row] : zero_x)
                .data());
    }
    // Each row's sampling state from its user's and its scale: the proxy's for a checked row, for the others the
    // scale the first member of the block's place 0 holds, which every member's is then compared with.
    std::vector<TtDsv41HeadRow> device(block_rows);
    for (uint32_t b = 0; b < blocks; ++b) {
        const size_t zero = step.block_chips[b * TT_DSV41_BLOCK_CHIPS];
        read_tile_bytes(api, zero, step.chips[zero].plan.members[0].coord, TT_DSV41_HEAD_TABLE_ADDR, device.data(),
                        device.size() * sizeof(TtDsv41HeadRow));
        for (uint32_t row = 0; row < block_rows; ++row) {
            const TtDsv41HeadUser user = dsv41_head_user(step.block_chips, users, b, row / shape.user_rows);
            tables[b][row] = dsv41_head_user_row(user, row % shape.user_rows,
                                                 scaled[b][row] ? tables[b][row].scale : device[row].scale);
        }
    }
    // Every member of every chip, and the chip's times: from the first place's pieces in at a router tile to the last
    // place's (`spread`), to part 0 at the last member and to the last part there; a tile's relay, and each holder's
    // cast, wait for its part's count and row table.
    struct Times {
        double relay, spread, first, last;
        std::vector<double> cast, wait, table;
    };
    std::vector<Times> times(chips);
    std::vector<size_t> compared(chips), casters(chips);
    const auto fail = [](size_t chip, size_t member, const std::string &what) {
        throw std::runtime_error("dsv41 step: the head at chip " + std::to_string(chip) + "'s member " +
                                 std::to_string(member) + ": " + what);
    };
    const auto begin = std::chrono::steady_clock::now();
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS, members = uint32_t(c.plan.members.size());
        const std::map<uint32_t, uint32_t> holders = dsv41_head_holders(c.plan, users);
        uint32_t relay_begin = 0, relay_first = UINT32_MAX, relay_end = 0, first_in = 0, last_in = 0;
        for (const uint32_t router : c.routers) {
            uint32_t stamps[2];
            read_tile_bytes(api, chip, router, TT_DSV41_ROUTER_HEAD_STAMPS_ADDR, stamps, sizeof(stamps));
            relay_begin = std::max(relay_begin, stamps[0]);
            relay_first = std::min(relay_first, stamps[0]);
            relay_end = std::max(relay_end, stamps[1]);
        }
        // The members in the head, then those done with each part: the launch's counts, each of its steps'.
        uint32_t counts[(1u + TT_DSV41_LOGITS_PARTS) * 4u];
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_HEAD_IN_ADDR, counts, sizeof(counts));
        for (uint32_t k = 0; k <= TT_DSV41_LOGITS_PARTS; ++k) {
            if (counts[4u * k] != members * dsv41_bench_steps_done) {
                throw std::runtime_error(
                    "dsv41 step: the head's count " + std::to_string(k) + " at chip " + std::to_string(chip) +
                    "'s router tile 0 is " + std::to_string(counts[4u * k]) + " of its " + std::to_string(members) +
                    " members' over the launch's " + std::to_string(dsv41_bench_steps_done) + " steps");
            }
        }
        std::vector<TtDsv41HeadRow> table(block_rows);
        std::vector<uint8_t> got(part_bytes);
        for (size_t i = 0; i < members; ++i) {
            const uint32_t coord = c.plan.members[i].coord;
            const auto holder = holders.find(uint32_t(i));
            uint32_t state[2], stamps[2u * TT_DSV41_MEMBER_JOBS];
            read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_STATE_ADDR, state, sizeof(state));
            const uint32_t step_want = holder == holders.end() ? TT_DSV41_HEAD_HOLDER_NONE : TT_DSV41_HEAD_HOLDER_DONE;
            if (state[0] != TT_DSV41_LOGITS_PARTS + (turn ? last_turn + 1u : 0u) || state[1] != step_want) {
                fail(chip, i,
                     "it counted " + std::to_string(state[0]) + " parts and its holder is at step " +
                         std::to_string(state[1]));
            }
            read_tile_bytes(api, chip, coord, TT_DSV41_HEAD_TABLE_ADDR, table.data(),
                            table.size() * sizeof(TtDsv41HeadRow));
            for (uint32_t row = 0; row < block_rows; ++row) {
                const TtDsv41HeadRow &want = tables[block][row], &have = table[row];
                if (have.scale != want.scale || have.tau != want.tau || have.k0 != want.k0 || have.k1 != want.k1) {
                    char text[200];
                    std::snprintf(text, sizeof(text),
                                  "its table's row %u is scale %08x, tau %08x, key %06x %06x; the proxy has %08x, "
                                  "%08x, %06x %06x",
                                  row, have.scale, have.tau, have.k0, have.k1, want.scale, want.tau, want.k0, want.k1);
                    fail(chip, i, text);
                }
            }
            for (uint32_t slot = 0; slot < TT_DSV41_HEAD_X_SLOTS; ++slot) {
                const bool markov_x = turn && slot == 0u;
                const Dsv41HeadPart &cast =
                    markov_x ? markov[block] : parts[block][TT_DSV41_LOGITS_PARTS - TT_DSV41_HEAD_X_SLOTS + slot];
                // At a paused step's edge the member has ended the step: slot 0's bytes hold its slots' tails again.
                const bool tails = slot == 0u && dsv41_bench_tails_step;
                const Dsv41HeadPart tailed =
                    tails ? dsv41_head_part_tailed(cast, *dsv41_bench_tails_step) : Dsv41HeadPart{};
                const Dsv41HeadPart &part = tails ? tailed : cast;
                read_tile_bytes(api, chip, coord, dsv41_head_x(slot), got.data(), got.size());
                // A verify's test rounds leave their flags, rows and parts at slot 1's end.
                const uint32_t rounds_at = TT_DSV41_HEAD_ROUND_FLAGS_ADDR - dsv41_head_x(1u);
                const uint32_t kept =
                    slot == 1u && dsv41_head_filter_rounds() != 0u ? std::min(part_bytes, rounds_at) : part_bytes;
                for (uint32_t k = 0; k < kept; ++k) {
                    if ((got[k] ^ part.want[k]) & part.mask[k]) {
                        char text[160];
                        std::snprintf(text, sizeof(text),
                                      " differs from the proxy at byte %u of its slot: %02x, the "
                                      "proxy has %02x",
                                      k, got[k], part.want[k]);
                        fail(chip, i,
                             (markov_x
                                  ? "the last Markov turn's x"
                                  : "part " + std::to_string(TT_DSV41_LOGITS_PARTS - TT_DSV41_HEAD_X_SLOTS + slot) +
                                        " of x") +
                                 text);
                    }
                }
            }
            read_tile_bytes(api, chip, coord,
                            TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                                2u * TT_DSV41_MEMBER_JOBS * 4u * ((passes - 1u) % TT_DSV41_MOE_PROFILE_PASSES),
                            stamps, sizeof(stamps));
            first_in = std::max(first_in, stamps[TT_DSV41_HEAD_STAMP_PARTS]);
            last_in = std::max(last_in, stamps[TT_DSV41_HEAD_STAMP_PARTS + TT_DSV41_LOGITS_PARTS - 1u]);
            if (holder != holders.end()) {
                const uint32_t *h = stamps + TT_DSV41_HEAD_STAMP_HOLDER;
                times[chip].cast.push_back(double(h[3] - h[2]) / c.mhz);
                const uint32_t q = holder->second % TT_DSV41_BLOCK_CHIPS;
                const bool tabled = q + 1u == TT_DSV41_LOGITS_PARTS;
                const uint32_t waited = tabled ? stamps[TT_DSV41_HEAD_STAMP_TABLE] : h[2];
                if (q >= TT_DSV41_HEAD_X_SLOTS) {
                    times[chip].wait.push_back(double(waited - h[1]) / c.mhz);
                }
                if (tabled) {
                    times[chip].table.push_back(double(h[2] - waited) / c.mhz);
                }
                ++casters[chip];
            }
        }
        // A member's table's rows and its two slots' checked rows.
        const size_t rows_scaled = size_t(std::count(scaled[block].begin(), scaled[block].end(), true));
        compared[chip] =
            members * (3u * block_rows +
                       rows_scaled * (1u + TT_DSV41_HEAD_X_SLOTS * (TT_DSV41_SLICE + TT_DSV41_SLICE_EXPONENTS)));
        times[chip].relay = double(relay_end - relay_begin) / c.mhz;
        times[chip].spread = double(relay_begin - relay_first) / c.mhz;
        times[chip].first = double(first_in - relay_first) / c.mhz;
        times[chip].last = double(last_in - relay_first) / c.mhz;
    });
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::vector<double> relay, spread, first, last, cast, wait, table;
    for (const Times &t : times) {
        relay.push_back(t.relay);
        spread.push_back(t.spread);
        table.insert(table.end(), t.table.begin(), t.table.end());
        first.push_back(t.first);
        last.push_back(t.last);
        cast.insert(cast.end(), t.cast.begin(), t.cast.end());
        wait.insert(wait.end(), t.wait.begin(), t.wait.end());
    }
    const size_t member_values = std::accumulate(compared.begin(), compared.end(), size_t(0)),
                 held = std::accumulate(casters.begin(), casters.end(), size_t(0));
    size_t members = 0;
    for (const Dsv41StepChip &c : step.chips) {
        members += c.plan.members.size();
    }
    const auto most = [](const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); };
    std::printf(
        "dsv41 step: the head's x and row table at the members: %zu values at %zu members on %zu chips (%zu "
        "of them the casters, whose own slots hold their casts) match the proxy: the table's %u rows (a row's key "
        "of its user's seed and the position of the token it samples, its tau of the user's temperature and the "
        "row's scale; an unchecked row's scale is its block's place 0's), the "
        "checked rows' scales and those rows of parts %u and %u of x, and 8 parts counted (compared in %.1f s); "
        "medians over the chips (most), us from the first place's x_attn pieces of the end in at a router "
        "tile: the last place's in %.1f (%.1f), part 0 at every member %.1f (%.1f), part 7 and the row table "
        "%.1f (%.1f); a tile's relay %.1f (%.1f), a holder's cast %.1f (%.1f), its wait for its slot's part to "
        "be counted %.1f (%.1f), a row table made and cast %.1f (%.1f)\n",
        member_values, members, chips, held, block_rows, TT_DSV41_LOGITS_PARTS - TT_DSV41_HEAD_X_SLOTS,
        TT_DSV41_LOGITS_PARTS - 1u, seconds, dsv41_head_median(spread), most(spread), dsv41_head_median(first),
        most(first), dsv41_head_median(last), most(last), dsv41_head_median(relay), most(relay),
        dsv41_head_median(cast), most(cast), dsv41_head_median(wait), most(wait), dsv41_head_median(table),
        most(table));
    std::vector<std::vector<TtDsv41Sample>> lines(chips);
    Dsv41FilterLogits tested = dsv41_filter_logits(users, tables);
    const size_t logits =
        dsv41_check_head_logits(api, step, users, passes, head, parts, scaled, tables, lines, turn, turn_x, tested);
    const Dsv41HeadTeams teams = dsv41_check_head_teams(api, step, users, passes, tables, lines);
    const std::vector<Dsv41FilterWant> wants = dsv41_filter_wants(users, tables, tested);
    Dsv41HeadTokens tokens = dsv41_check_head_owners(api, step, users, passes, tables, teams.lines, wants);
    const size_t rounds = dsv41_check_head_filters(api, step, users, wants);
    return {checked + member_values + logits + teams.values + tokens.values + rounds, std::move(tables),
            std::move(tokens)};
}

// The head's compare after the end's launch of `passes` passes (--head): dsv41_check_head_tokens, then
// the accept on the launch's `drafts`. Returns the values compared and the proxy's accepts.
Dsv41HeadChecked dsv41_check_head(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes, size_t stride,
                                  const Dsv41EndExpected &end, const Dsv41HeadOptions &head,
                                  const Dsv41HeadDrafts &drafts) {
    const Dsv41HeadCompared c = dsv41_check_head_tokens(api, step, users, passes, stride, end, head, nullptr);
    Dsv41HeadChecked accepted = dsv41_check_head_accept(api, step, users, passes, c.tables, c.tokens.rows, drafts);
    accepted.values += c.values;
    return accepted;
}

// A draft launch's users' lines after its head's turns, at both column owners of every chip. Each user's line
// is the bench's line its launch began with (dsv41_bench_user_line) but for its drafts, a token a turn run past the
// anchor, the tokens of its rows before them (`rows`: each block row's token at its column owners,
// dsv41_check_head_owners'), and its step word, the next step's nonce (dsv41_next_step). A token its request forces
// takes no draft (dsv41_draft_taken). The owner's turn word shows
// the last turn run, and its two clocks that it stored the step words after the last turn's tokens: nothing reads a
// line during a draft launch, so the clocks are the order's only witness. Throws at the first that differs; returns the
// lines compared.
static size_t dsv41_check_draft_lines(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                      const std::vector<std::vector<TtDsv41Sample>> &rows) {
    const uint32_t user_rows = dsv41_shape(users).user_rows, held = dsv41_column_rows(dsv41_shape(users)) / user_rows;
    const bool pairs = dsv41_bench_pairs();
    const uint32_t turns = dsv41_turns_run(pairs);
    host_parallel(step.chips.size(), [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS;
        uint32_t layer;
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_ATTN_DONE_ADDR, &layer, sizeof(layer));
        const uint32_t next = dsv41_next_step(tt_nonce_add(layer, 0u - passes));
        std::vector<TtDsv41UserLine> lines(held);
        // The line wanted of the user before a pair's second, its first's, and that user's request's forced word.
        TtDsv41UserLine first{};
        uint32_t first_forced = 0;
        for (uint32_t at = 0; at < TT_DSV41_CHIP_OWNERS * held; ++at) {
            const uint32_t o = at / held, u = at % held, coord = c.owners[o];
            const auto fail = [&](const std::string &what) {
                throw std::runtime_error("dsv41 draft: the lines after the turns at chip " + std::to_string(chip) +
                                         "'s column owner " + std::to_string(o) + " (" + worker_name(chip, coord) +
                                         "): " + what);
            };
            if (u == 0u) {
                uint32_t state[16];
                read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_HEAD_STATE_ADDR, state, sizeof(state));
                read_tile_bytes(api, chip, coord, dsv41_owner_user_line(0u), lines.data(),
                                lines.size() * sizeof(TtDsv41UserLine));
                const int32_t after =
                    int32_t(state[TT_DSV41_OWNER_HEAD_NEXT_STAMP] - state[TT_DSV41_OWNER_HEAD_TOKENS_STAMP]);
                char text[240];
                if (state[TT_DSV41_OWNER_HEAD_TURN] != tt_nonce_add(layer, turns - 1u)) {
                    std::snprintf(text, sizeof(text), "its turn word is %08x, the last turn's nonce is %08x",
                                  state[TT_DSV41_OWNER_HEAD_TURN], tt_nonce_add(layer, turns - 1u));
                    fail(text);
                }
                if (after <= 0) {
                    std::snprintf(text, sizeof(text),
                                  "it stored its users' lines' step words %d cycles before the last turn's tokens "
                                  "were in the lines: the step word is a line's last store",
                                  -after);
                    fail(text);
                }
            }
            // A pair's first user's line takes the pair's rows' drafts, which follow each other in the block, and
            // the user after it those of its own rows.
            TtDsv41UserLine want = dsv41_bench_user_line(step.block_chips, users, block, at, chip, next);
            const uint32_t forced = dsv41_bench_user_request(step.block_chips, users, block, at).forced;
            const bool follows = dsv41_pair_follows(pairs, at);
            for (uint32_t j = 1; j <= std::min(turns, TT_DSV41_MAX_USER_ROWS - 1u) && !follows; ++j) {
                const bool taken = dsv41_draft_taken(forced, want.position, j);
                want.token[j] = taken ? rows[block][at * user_rows + j - 1u].token : want.token[j];
            }
            // A token the pair's first user's request forces stands in both lines.
            for (uint32_t j = user_rows; j <= turns && follows; ++j) {
                const bool taken = dsv41_draft_taken(first_forced, first.position, j);
                want.token[j - user_rows] =
                    taken ? rows[block][(at - 1u) * user_rows + j - 1u].token : want.token[j - user_rows];
            }
            for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY && follows; ++k) {
                want.history[k] = first.token[user_rows - 1u - k];
            }
            first = follows ? first : want;
            first_forced = follows ? first_forced : forced;
            if (std::memcmp(&lines[u], &want, sizeof(want)) != 0) {
                fail("its user " + std::to_string(u) + "'s line is " + dsv41_user_line_text(lines[u]) +
                     "; the line its launch began with, its rows' drafts in its tokens past the anchor and the next "
                     "step's nonce in its step word, is " +
                     dsv41_user_line_text(want));
            }
        }
    });
    return step.chips.size() * TT_DSV41_CHIP_OWNERS * held;
}

// What turn 0's Markov part added to a draft launch's head of `passes` passes, by the members' stamps
// (TT_DSV41_HEAD_STAMP_MARKOV, TT_DSV41_HEAD_STAMP_MARKOV_HOLDER): medians over the Galaxy's members, its holders
// and its last part's holders (most), us.
static void dsv41_head_markov_times(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes) {
    struct Times {
        std::vector<double> added, wait, part, begun, reads, scaling, sent, shares, cast;
    };
    const size_t chips = step.chips.size();
    std::vector<Times> times(chips);
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const std::map<uint32_t, uint32_t> holders = dsv41_head_holders(c.plan, users);
        for (size_t n = 0; n < c.plan.members.size(); ++n) {
            uint32_t s[TT_DSV41_HEAD_STAMPS];
            read_tile_bytes(api, chip, c.plan.members[n].coord,
                            TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                                2u * TT_DSV41_MEMBER_JOBS * 4u * ((passes - 1u) % TT_DSV41_MOE_PROFILE_PASSES),
                            s, sizeof(s));
            const uint32_t end = s[TT_DSV41_HEAD_STAMP_END], *member = s + TT_DSV41_HEAD_STAMP_MARKOV,
                           *holder = s + TT_DSV41_HEAD_STAMP_MARKOV_HOLDER;
            Times &t = times[chip];
            t.added.push_back(double(member[1] - end) / c.mhz);
            t.wait.push_back(double(member[0] - end) / c.mhz);
            t.part.push_back(double(member[1] - member[0]) / c.mhz);
            const auto held = holders.find(uint32_t(n));
            if (held == holders.end()) {
                continue;
            }
            const uint32_t sending = member[TT_DSV41_HEAD_STAMP_TURN_SHARES];
            t.begun.push_back(double(holder[1] - end) / c.mhz);
            t.reads.push_back(double(holder[1] - holder[0]) / c.mhz);
            t.scaling.push_back(double(holder[2] - holder[1]) / c.mhz);
            if (held->second % TT_DSV41_BLOCK_CHIPS + 1u != TT_DSV41_LOGITS_PARTS) {
                t.sent.push_back(double(holder[3] - sending) / c.mhz);
                continue;
            }
            t.shares.push_back(double(sending - holder[2]) / c.mhz);
            t.cast.push_back(double(holder[3] - sending) / c.mhz);
        }
    });
    Times all;
    for (const Times &t : times) {
        const auto join = [](std::vector<double> &to, const std::vector<double> &from) {
            to.insert(to.end(), from.begin(), from.end());
        };
        join(all.added, t.added);
        join(all.wait, t.wait);
        join(all.part, t.part);
        join(all.begun, t.begun);
        join(all.reads, t.reads);
        join(all.scaling, t.scaling);
        join(all.sent, t.sent);
        join(all.shares, t.shares);
        join(all.cast, t.cast);
    }
    const auto most = [](const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); };
    std::printf("dsv41 draft: turn 0's Markov part at %u rows a block, medians over %zu members, %zu holders and "
                "%zu last part's holders (most), us: a member from its logits' last pack to the part's last pack %.1f "
                "(%.1f), of it its wait for the halves' x %.1f (%.1f) and the part of %u K chunks %.1f (%.1f); a "
                "holder from its embed rows asked (its part's cast done) to its share begun (its own parts' packs "
                "out and the rows in) %.1f (%.1f), that %.1f (%.1f) after its logits' last pack; its "
                "users' rows scaled and packed, %u K chunks, %.1f (%.1f), its piece sent %.1f (%.1f); a last part's "
                "holder: every share in and part %u counted by every member %.1f (%.1f) after its own was packed, "
                "cast with the flag %.1f (%.1f)\n",
                dsv41_shape(users).block_rows, all.added.size(), all.reads.size(), all.cast.size(),
                dsv41_head_median(all.added), most(all.added), dsv41_head_median(all.wait), most(all.wait),
                TT_DSV41_MARKOV_CHUNKS, dsv41_head_median(all.part), most(all.part), dsv41_head_median(all.reads),
                most(all.reads), dsv41_head_median(all.begun), most(all.begun), TT_DSV41_MARKOV_HOLDER_CHUNKS,
                dsv41_head_median(all.scaling), most(all.scaling), dsv41_head_median(all.sent), most(all.sent),
                TT_DSV41_LOGITS_PARTS - TT_DSV41_HEAD_X_SLOTS, dsv41_head_median(all.shares), most(all.shares),
                dsv41_head_median(all.cast), most(all.cast));
}

// A draft launch's head's later turns' times, a line a turn past turn 0, by the stamps of the owners
// (TT_DSV41_OWNER_HEAD_TURN_STAMPS), the members and the holders (TT_DSV41_HEAD_STAMP_MARKOV, a turn's
// TT_DSV41_HEAD_STAMP_TURN words): medians (most), us. A chip's tiles' clocks are read as one.
static void dsv41_head_turn_times(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes) {
    struct Times {
        std::vector<double> turn, asked, reads, scaling, sent, shares, cast, wait, part, sampling, merges, exchange;
    };
    const size_t chips = step.chips.size();
    std::vector<std::array<Times, TT_DSV41_MARKOV_TURNS>> times(chips);
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        const std::map<uint32_t, uint32_t> holders = dsv41_head_holders(c.plan, users);
        // Each owner's rows' bests whole by turn: turn 0's, the head's, then the later turns'.
        std::array<std::array<uint32_t, TT_DSV41_MARKOV_TURNS>, TT_DSV41_CHIP_OWNERS> whole;
        for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
            uint32_t state[16];
            read_tile_bytes(api, chip, c.owners[o], TT_DSV41_OWNER_HEAD_STATE_ADDR, state, sizeof(state));
            whole[o][0] = state[TT_DSV41_OWNER_HEAD_STAMPS + 3u];
            std::copy_n(state + TT_DSV41_OWNER_HEAD_TURN_STAMPS, TT_DSV41_MARKOV_TURNS - 1u, whole[o].begin() + 1);
        }
        std::vector<std::array<uint32_t, TT_DSV41_HEAD_STAMPS>> stamps(c.plan.members.size());
        for (size_t n = 0; n < stamps.size(); ++n) {
            read_tile_bytes(api, chip, c.plan.members[n].coord,
                            TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                                2u * TT_DSV41_MEMBER_JOBS * 4u * ((passes - 1u) % TT_DSV41_MOE_PROFILE_PASSES),
                            stamps[n].data(), sizeof(stamps[n]));
        }
        for (uint32_t turn = 1; turn < TT_DSV41_MARKOV_TURNS_RUN; ++turn) {
            Times &t = times[chip][turn];
            // The later of the chip's owners' bests of the turn before, and the last of its members' merges.
            const auto later = [](uint32_t a, uint32_t b) { return int32_t(a - b) > 0 ? a : b; };
            uint32_t before = whole[0][turn - 1u];
            for (uint32_t o = 1; o < TT_DSV41_CHIP_OWNERS; ++o) {
                before = later(before, whole[o][turn - 1u]);
            }
            uint32_t merged = before;
            for (size_t n = 0; n < stamps.size(); ++n) {
                const uint32_t *mine = stamps[n].data() + TT_DSV41_HEAD_STAMP_MARKOV + turn * TT_DSV41_HEAD_STAMP_TURN;
                const uint32_t *holder = mine + TT_DSV41_HEAD_STAMP_MARKOV_HOLDER - TT_DSV41_HEAD_STAMP_MARKOV;
                t.wait.push_back(double(int32_t(mine[0] - before)) / c.mhz);
                t.part.push_back(double(mine[1] - mine[0]) / c.mhz);
                t.sampling.push_back(double(mine[2] - mine[1]) / c.mhz);
                t.merges.push_back(double(mine[3] - mine[2]) / c.mhz);
                merged = later(merged, mine[3]);
                const auto held = holders.find(uint32_t(n));
                if (held == holders.end()) {
                    continue;
                }
                const uint32_t sending = mine[TT_DSV41_HEAD_STAMP_TURN_SHARES];
                t.asked.push_back(double(int32_t(holder[0] - before)) / c.mhz);
                t.reads.push_back(double(holder[1] - holder[0]) / c.mhz);
                t.scaling.push_back(double(holder[2] - holder[1]) / c.mhz);
                if (held->second % TT_DSV41_BLOCK_CHIPS + 1u != TT_DSV41_LOGITS_PARTS) {
                    t.sent.push_back(double(holder[3] - sending) / c.mhz);
                    continue;
                }
                t.shares.push_back(double(sending - holder[2]) / c.mhz);
                t.cast.push_back(double(holder[3] - sending) / c.mhz);
            }
            for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
                t.turn.push_back(double(whole[o][turn] - whole[o][turn - 1u]) / c.mhz);
                t.exchange.push_back(double(int32_t(whole[o][turn] - merged)) / c.mhz);
            }
        }
    });
    const auto most = [](const std::vector<double> &v) { return *std::max_element(v.begin(), v.end()); };
    for (uint32_t turn = 1; turn < TT_DSV41_MARKOV_TURNS_RUN; ++turn) {
        Times all;
        for (const std::array<Times, TT_DSV41_MARKOV_TURNS> &chip : times) {
            const auto join = [](std::vector<double> &to, const std::vector<double> &from) {
                to.insert(to.end(), from.begin(), from.end());
            };
            const Times &t = chip[turn];
            join(all.turn, t.turn);
            join(all.asked, t.asked);
            join(all.reads, t.reads);
            join(all.scaling, t.scaling);
            join(all.sent, t.sent);
            join(all.shares, t.shares);
            join(all.cast, t.cast);
            join(all.wait, t.wait);
            join(all.part, t.part);
            join(all.sampling, t.sampling);
            join(all.merges, t.merges);
            join(all.exchange, t.exchange);
        }
        std::printf("dsv41 draft: turn %u of the Markov head at %u rows a block, medians (most), us: the turn, an "
                    "owner's rows' bests whole after the turn before's, %.1f (%.1f); a holder: from its "
                    "chip's owners' bests of the turn before to its users' lines pulled and embed rows asked %.1f "
                    "(%.1f), the rows in %.1f (%.1f), its share scaled and packed %.1f (%.1f), its piece sent %.1f "
                    "(%.1f); a last part's holder: every share in %.1f (%.1f) after its own was packed, cast with the "
                    "flag %.1f (%.1f); a member: every half's flag seen %.1f (%.1f) after the owners' bests, the part "
                    "of %u K "
                    "chunks %.1f (%.1f), its sampling pass %.1f (%.1f), its merges (a team's last member's: the "
                    "team's line pulled, merged and sent) %.1f (%.1f); an owner's bests whole after its chip's last "
                    "member's merges (its merge, the exchange and the best of 8) %.1f (%.1f)\n",
                    turn, dsv41_shape(users).block_rows, dsv41_head_median(all.turn), most(all.turn),
                    dsv41_head_median(all.asked), most(all.asked), dsv41_head_median(all.reads), most(all.reads),
                    dsv41_head_median(all.scaling), most(all.scaling), dsv41_head_median(all.sent), most(all.sent),
                    dsv41_head_median(all.shares), most(all.shares), dsv41_head_median(all.cast), most(all.cast),
                    dsv41_head_median(all.wait), most(all.wait), TT_DSV41_MARKOV_CHUNKS, dsv41_head_median(all.part),
                    most(all.part), dsv41_head_median(all.sampling), most(all.sampling), dsv41_head_median(all.merges),
                    most(all.merges), dsv41_head_median(all.exchange), most(all.exchange));
    }
}

// A draft step with the head on one clock, each chip's own: from its launch's go, the start its workers' jobs
// were posted with (start_ep32_jobs; read from an owner's job), to its summers' starts, its end's x out, each turn's
// rows' bests whole at its owners and their users' lines' step words stored, the step's end; each the last of the
// chip's tiles'. Medians over the chips (most), us, and the step's end's least.
static void dsv41_draft_step_times(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes) {
    constexpr size_t started = 0, x_out = 1, bests = 2, stored = bests + TT_DSV41_MARKOV_TURNS_RUN, parts = stored + 1u;
    const size_t chips = step.chips.size();
    std::vector<std::array<double, parts>> times(chips);
    host_parallel(chips, [&](size_t chip) {
        const Dsv41StepChip &c = step.chips[chip];
        uint32_t go = 0;
        read_tile_bytes(api, chip, c.owners[0], TT_EP32_JOB_ADDR + offsetof(TtEp32ExpertJob, start), &go, sizeof(go));
        std::array<int32_t, parts> last{};
        const auto take = [&](size_t part, uint32_t clock) { last[part] = std::max(last[part], int32_t(clock - go)); };
        const Dsv41Summers summers = dsv41_summers(c.plan, users);
        for (uint32_t i = 0; i < summers.count; ++i) {
            uint32_t p[8u * TT_DSV41_SUM_PROFILE_PASSES];
            read_tile_bytes(api, chip, summers.coords[i], TT_DSV41_MOE_SUM_PROFILE_ADDR, p, sizeof(p));
            take(started, p[0]);
            take(x_out, p[8u * (passes - 1u) + 2u]);
        }
        for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
            uint32_t state[16];
            read_tile_bytes(api, chip, c.owners[o], TT_DSV41_OWNER_HEAD_STATE_ADDR, state, sizeof(state));
            take(bests, state[TT_DSV41_OWNER_HEAD_STAMPS + 3u]);
            for (uint32_t turn = 1; turn < TT_DSV41_MARKOV_TURNS_RUN; ++turn) {
                take(bests + turn, state[TT_DSV41_OWNER_HEAD_TURN_STAMPS + turn - 1u]);
            }
            take(stored, state[TT_DSV41_OWNER_HEAD_NEXT_STAMP]);
        }
        std::transform(last.begin(), last.end(), times[chip].begin(), [&](int32_t cycles) { return cycles / c.mhz; });
    });
    std::string text;
    for (size_t part = 0; part < parts; ++part) {
        std::vector<double> v(chips);
        std::transform(times.begin(), times.end(), v.begin(),
                       [&](const std::array<double, parts> &t) { return t[part]; });
        const std::string name = part == started  ? "its summers' starts"
                                 : part == x_out  ? ", its end's x out"
                                 : part == stored ? ", its users' lines' step words stored, the step's end,"
                                                  : ", turn " + std::to_string(part - bests) + "'s rows' bests whole";
        char at[96];
        std::snprintf(at, sizeof(at), " %.1f (%.1f)", dsv41_head_median(v), *std::max_element(v.begin(), v.end()));
        text += name + at;
        if (part == stored) {
            std::snprintf(at, sizeof(at), ", the least chip's %.1f", *std::min_element(v.begin(), v.end()));
            text += at;
        }
    }
    std::printf("dsv41 draft: the draft step on one clock at %u rows a block, each chip's own from its launch's go "
                "(its jobs' posted start) to the last of its tiles', medians over %zu chips (most), us: %s\n",
                dsv41_shape(users).block_rows, chips, text.c_str());
}

// A draft launch's head's compare (TT_DSV41_STEP_DRAFT with the head): dsv41_check_head_tokens with its Markov
// turns `turn` to each row's token at its column owners after the last turn, a row's draft; then, as its
// owners run no accept, every user's line with its drafts and the next step's nonce (dsv41_check_draft_lines).
// Returns the values compared and each row's token at its column owners; prints the turns' times and the step's.
Dsv41DraftHead dsv41_check_draft_head(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                      size_t stride, const Dsv41EndExpected &end, const Dsv41HeadOptions &head,
                                      const Dsv41HeadTurn &turn) {
    Dsv41HeadCompared c = dsv41_check_head_tokens(api, step, users, passes, stride, end, head, &turn);
    const size_t lines = dsv41_check_draft_lines(api, step, users, passes, c.tokens.rows);
    std::printf(
        "dsv41 draft: the lines after the draft launch's turns: %zu users' lines at the column owners are "
        "the lines the launch began with, each row's token at its column owners in the token of the row "
        "after it (rows 0 to %u's drafts, a turn each; a row past them has no turn) and the next step's nonce in "
        "the step word, stored after the last turn's tokens by each owner's clocks; no accept ran\n",
        lines, TT_DSV41_MARKOV_TURNS_RUN - 1u);
    dsv41_head_markov_times(api, step, users, passes);
    dsv41_head_turn_times(api, step, users, passes);
    dsv41_draft_step_times(api, step, users, passes);
    return {c.values + lines, std::move(c.tokens.rows)};
}

// What a head's launch left of block `block`'s user `user`'s first row (Dsv41HeadRowOut), read back once the head's
// compare has passed: each tile's logits of the row at the block's chips' members ([tile][row][16] from
// TT_DSV41_MOE_WINDOW_ADDR), by token, times the row's norm scale as the row table of place 0's first member has it;
// the user's commit record at place 0's column owner; and those logits and that scale as read.
Dsv41HeadRowOut dsv41_head_row_out(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t block,
                                   uint32_t user) {
    const uint32_t block_rows = dsv41_shape(users).block_rows, user_rows = dsv41_shape(users).user_rows;
    const uint32_t row = user * user_rows, held_users = dsv41_column_rows(dsv41_shape(users)) / user_rows;
    const size_t zero = step.block_chips[block * TT_DSV41_BLOCK_CHIPS];
    TtDsv41HeadRow state;
    read_tile_bytes(api, zero, step.chips[zero].plan.members[0].coord,
                    TT_DSV41_HEAD_TABLE_ADDR + row * uint32_t(sizeof(state)), &state, sizeof(state));
    Dsv41HeadRowOut out{std::vector<float>(TT_DSV41_VOCAB), {}, std::vector<uint32_t>(TT_DSV41_VOCAB), state.scale};
    read_tile_bytes(api, zero, step.chips[zero].owners[user / held_users], dsv41_owner_commit(user % held_users),
                    &out.commit, sizeof(out.commit));
    host_parallel(TT_DSV41_BLOCK_CHIPS, [&](size_t place) {
        const size_t chip = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + place];
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        const std::vector<TtDsv41HeadMember> members = dsv41_head_shares(plan, dsv41_bench_head);
        for (uint32_t at = 0; at < members.size() * TT_DSV41_HEAD_MAX_TILES; ++at) {
            const TtDsv41HeadMember &m = members[at / TT_DSV41_HEAD_MAX_TILES];
            const uint32_t t = at % TT_DSV41_HEAD_MAX_TILES;
            if (t >= m.tiles) {
                continue;
            }
            float logits[TT_MVMUL_TILE_DIM];
            read_tile_bytes(api, chip, plan.members[at / TT_DSV41_HEAD_MAX_TILES].coord,
                            TT_DSV41_MOE_WINDOW_ADDR + (t * block_rows + row) * uint32_t(sizeof(logits)), logits,
                            sizeof(logits));
            const size_t first = (place * dsv41_dram_head_tiles + m.first + t) * TT_MVMUL_TILE_DIM;
            std::transform(logits, logits + TT_MVMUL_TILE_DIM, out.logits.begin() + ptrdiff_t(first),
                           [&](float v) { return v * std::bit_cast<float>(state.scale); });
            std::transform(logits, logits + TT_MVMUL_TILE_DIM, out.bits.begin() + ptrdiff_t(first),
                           [](float v) { return std::bit_cast<uint32_t>(v); });
        }
    });
    return out;
}

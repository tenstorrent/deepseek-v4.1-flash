// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A user's state at a position from the reference's prefill (tools/dsv41_state.py), in the device's bytes
// (Dsv41UserState): each layer's window ring, each source's main
// KV entries, index keys and pending pair, from the rows the reference recorded before its own cache formats, packed
// once by the packers the device's proxies use. Host only. Included by tt_backend.cpp after the row function, whose
// readers it shares, with its own entry point (dsv41_state_main).

#include "common/sha256.h"

#include <filesystem>

namespace {

// A layer's window ring of a user of `positions` tokens (Dsv41UserState's windows) from `rows`, its last
// TT_DSV41_WINDOW positions' kv after the norm and RoPE, position p's at p % TT_DSV41_WINDOW as the reference's ring
// orders them: each on its entry's grid at the slot the device holds its position in.
std::vector<uint8_t> dsv41_state_window(const std::vector<float> &rows, uint32_t positions) {
    if (rows.size() != size_t(TT_DSV41_WINDOW) * TT_DSV41_HEAD_DIM) {
        throw std::runtime_error("dsv41 state: a window of " + std::to_string(rows.size()) + " values, not " +
                                 std::to_string(TT_DSV41_WINDOW) + " rows of " + std::to_string(TT_DSV41_HEAD_DIM));
    }
    std::vector<uint8_t> window(TT_DSV41_WINDOW_BYTES);
    for (uint32_t p = positions > TT_DSV41_WINDOW ? positions - TT_DSV41_WINDOW : 0u; p < positions; ++p) {
        const uint32_t s = p % TT_DSV41_WINDOW_SLOTS;
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            float y[16];
            std::copy_n(&rows[size_t(p % TT_DSV41_WINDOW) * TT_DSV41_HEAD_DIM + c * 16u], 16u, y);
            dsv41_window_group(y, &window[dsv41_window_exp_at(c, s)], &window[dsv41_window_datums_at(c, s)]);
        }
    }
    return window;
}

// Position p's value d of a window ring.
float dsv41_state_window_value(const std::vector<uint8_t> &window, uint32_t p, uint32_t d) {
    const uint32_t s = p % TT_DSV41_WINDOW_SLOTS, c = d / 16u;
    return bf16_to_fp32(
        dsv41_bfp8_value(window[dsv41_window_exp_at(c, s)], window[dsv41_window_datums_at(c, s) + d % 16u]));
}

// Rows of `dims` values (a source's entries or index keys after the norm and RoPE) as the compressor packs them:
// a row's chunks' exponents, then their BFP4 datums, each chunk on its own grid.
std::vector<uint8_t> dsv41_state_bfp4(const std::vector<float> &rows, uint32_t dims) {
    const uint32_t chunks = dims / 16u, bytes = chunks * 9u;
    std::vector<uint8_t> out(rows.size() / dims * bytes);
    for (size_t at = 0; at < rows.size() / 16u; ++at) {
        const size_t row = at / chunks, c = at % chunks;
        uint32_t words[16];
        std::memcpy(words, &rows[at * 16u], sizeof(words));
        dsv41_index_group(words, &out[row * bytes + c], &out[row * bytes + chunks + c * 8u]);
    }
    return out;
}

// Value d of row `row` of such rows.
float dsv41_state_bfp4_value(const std::vector<uint8_t> &rows, uint32_t dims, size_t row, uint32_t d) {
    const uint32_t chunks = dims / 16u, c = d / 16u;
    const uint8_t *bytes = &rows[row * chunks * 9u];
    return bf16_to_fp32(dsv41_bfp4_value(bytes[c], bytes + chunks + c * 8u, d % 16u));
}

// TT_DSV41_HEAD_DIM FP32 values as a compressor's job unpacks its kv or gate block: BF16, then BFP8 a chunk.
std::vector<float> dsv41_state_block(const float *values) {
    std::vector<uint8_t> block(TT_DSV41_WINDOW_ENTRY_BYTES);
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        uint16_t bf16[16];
        for (uint32_t i = 0; i < 16u; ++i) {
            bf16[i] = pack_dst_bf16_proxy(dst_encode_fp32_proxy(std::bit_cast<uint32_t>(values[c * 16u + i])));
        }
        dsv41_bfp8_pack16(bf16, &block[c], &block[TT_DSV41_ATTN_CHUNKS + c * 16u]);
    }
    return dsv41_bfp8_block_floats(block.data());
}

// A ratio-2 source's state ring of a user of `positions` tokens: at an odd count the pair its last position began
// (`kv` and `gate`, that position's columns) in its slot, the other slots zero.
std::vector<float> dsv41_state_ring(const float *kv, const float *gate, uint32_t positions) {
    std::vector<float> ring(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u);
    if (positions % 2u == 0u) {
        return ring;
    }
    const auto slot = ring.begin() + dsv41_state_slot(positions - 1u) * 2u * TT_DSV41_HEAD_DIM;
    const std::vector<float> k = dsv41_state_block(kv), g = dsv41_state_block(gate);
    std::copy(k.begin(), k.end(), slot);
    std::copy(g.begin(), g.end(), slot + TT_DSV41_HEAD_DIM);
    return ring;
}

std::string dsv41_state_prefill(const std::string &directory, uint32_t layer) {
    return directory + "/prefill/L" + std::to_string(layer) + ".safetensors";
}

// The entries a source of the prefill's file holds, and its ratio from them.
struct Dsv41StateSource {
    uint64_t entries;
    uint32_t ratio;
};

Dsv41StateSource dsv41_state_source(const SafetensorsSet &prefill, uint32_t layer, uint32_t positions) {
    const SafetensorsTensor *entries = prefill.find("raw.entries");
    if (!entries || entries->rank != 2) {
        throw std::runtime_error("dsv41 state: layer " + std::to_string(layer) +
                                 " ships a compressor and its prefill file has no raw.entries");
    }
    for (const uint32_t ratio : {1u, 2u}) {
        if (entries->shape[0] == positions / ratio) {
            return {entries->shape[0], ratio};
        }
    }
    throw std::runtime_error("dsv41 state: layer " + std::to_string(layer) + " holds " +
                             std::to_string(entries->shape[0]) + " entries of " + std::to_string(positions) +
                             " positions, neither ratio 1's nor ratio 2's");
}

// The decode step's records of the state under `directory` under format set `set`. R2r is the device's: every cache
// as the device packs it.
std::string dsv41_state_decode(const std::string &directory, const char *set) {
    return directory + "/decode-" + set + ".safetensors";
}
constexpr const char *dsv41_state_device_set = "R2r";
// Whether the state under `directory` holds the reference's step in the device's set: one a device made holds its
// own bytes alone.
bool dsv41_state_referenced(const std::string &directory) {
    return std::filesystem::exists(dsv41_state_decode(directory, dsv41_state_device_set));
}

// A state in its own bytes under `directory`: the form of a state a device made (dsv41_write_state), which holds no
// rows before a format for the reference's files to carry. A file of counts in 32-bit words and the parts as they
// are, in Dsv41UserState's order, closed by the SHA-256 of what is before it. Three forms by the first bytes: a state
// with no drafter ring and no tail row ends at its sources' lists, one that brings rings and no tail row holds their
// count and each ring behind, and one that brings tail rows holds the rings' count (0 for none), each ring, and its
// tail rows' values (a kept state of an image tail, dsv41_handoff_kept, for a test or a replay).
std::string dsv41_state_packed(const std::string &directory) {
    return directory + "/state.bin";
}
constexpr size_t dsv41_state_magic_bytes = 8;
constexpr char dsv41_state_packed_magic[dsv41_state_magic_bytes] = {'d', 's', 'v', '4', '1', 'u', 's', '1'};
constexpr char dsv41_state_drafter_magic[dsv41_state_magic_bytes] = {'d', 's', 'v', '4', '1', 'u', 's', '2'};
constexpr char dsv41_state_tail_magic[dsv41_state_magic_bytes] = {'d', 's', 'v', '4', '1', 'u', 's', '3'};

// A packed state's bytes closed by the SHA-256 of what they hold.
void dsv41_state_close(std::vector<uint8_t> &bytes) {
    Sha256 sha;
    sha.add(bytes.data(), bytes.size());
    const Sha256::Digest digest = sha.finish();
    bytes.insert(bytes.end(), digest.begin(), digest.end());
}

void dsv41_write_state(const std::string &directory, const Dsv41UserState &state) {
    const bool tailed = !state.tail_rows.empty();
    const char *magic = tailed                  ? dsv41_state_tail_magic
                        : state.drafter.empty() ? dsv41_state_packed_magic
                                                : dsv41_state_drafter_magic;
    std::vector<uint8_t> bytes(magic, magic + dsv41_state_magic_bytes);
    const auto put = [&](const void *data, size_t size) {
        bytes.insert(bytes.end(), (const uint8_t *)data, (const uint8_t *)data + size);
    };
    const auto list = [&](const auto &values) {
        const uint32_t count = uint32_t(values.size());
        put(&count, sizeof(count));
        put(values.data(), values.size() * sizeof(values[0]));
    };
    const uint32_t layers = uint32_t(state.windows.size());
    list(state.tokens);
    put(&layers, sizeof(layers));
    for (const std::vector<uint8_t> &window : state.windows) {
        list(window);
    }
    list(state.sources);
    for (size_t s = 0; s < state.sources.size(); ++s) {
        list(state.entries.at(s));
        list(state.keys.at(s));
        list(state.rings.at(s));
    }
    const uint32_t drafter = uint32_t(state.drafter.size());
    if (drafter != 0u || tailed) {
        put(&drafter, sizeof(drafter));
    }
    for (const std::vector<uint8_t> &ring : state.drafter) {
        list(ring);
    }
    if (tailed) {
        list(state.tail_rows);
    }
    dsv41_state_close(bytes);
    std::filesystem::create_directories(directory);
    dsv41_write_file(dsv41_state_packed(directory), bytes, "a state's own bytes");
}

// The state dsv41_write_state left under `directory`. Throws on a file that is not one, whole.
Dsv41UserState dsv41_read_packed_state(const std::string &directory) {
    const std::string path = dsv41_state_packed(directory);
    const std::vector<uint8_t> bytes = dsv41_read_file(path, "a state's own bytes");
    const size_t magic = dsv41_state_magic_bytes, hashed = bytes.size() - std::min<size_t>(bytes.size(), 32u);
    Sha256 sha;
    sha.add(bytes.data(), hashed);
    const Sha256::Digest digest = sha.finish();
    const auto begins = [&](const char *with) {
        return hashed >= magic && std::equal(bytes.begin(), bytes.begin() + ptrdiff_t(magic), with);
    };
    const bool drafter = begins(dsv41_state_drafter_magic), tailed = begins(dsv41_state_tail_magic);
    if (!(drafter || tailed || begins(dsv41_state_packed_magic)) ||
        !std::equal(digest.begin(), digest.end(), bytes.begin() + ptrdiff_t(hashed))) {
        throw std::runtime_error("dsv41 state: " + path + " is not a state's own bytes under their hash");
    }
    size_t at = magic;
    const auto take = [&](void *data, size_t size) {
        if (size > hashed - at) {
            throw std::runtime_error("dsv41 state: " + path + " ends inside a part");
        }
        std::memcpy(data, &bytes[at], size);
        at += size;
    };
    const auto count = [&] {
        uint32_t n = 0;
        take(&n, sizeof(n));
        return n;
    };
    const auto list = [&](auto &values) {
        const size_t n = count();
        if (n > (hashed - at) / sizeof(values[0])) {
            throw std::runtime_error("dsv41 state: " + path + " ends inside a part");
        }
        values.resize(n);
        take(values.data(), n * sizeof(values[0]));
    };
    Dsv41UserState state{};
    list(state.tokens);
    state.windows.resize(count());
    for (std::vector<uint8_t> &window : state.windows) {
        list(window);
    }
    list(state.sources);
    state.entries.resize(state.sources.size());
    state.keys.resize(state.sources.size());
    state.rings.resize(state.sources.size());
    for (size_t s = 0; s < state.sources.size(); ++s) {
        list(state.entries[s]);
        list(state.keys[s]);
        list(state.rings[s]);
    }
    state.drafter.resize(drafter || tailed ? count() : 0u);
    for (std::vector<uint8_t> &ring : state.drafter) {
        list(ring);
    }
    if (tailed) {
        list(state.tail_rows);
    }
    const size_t rows = state.tail_rows.size() / TT_DSV41_DIM;
    const bool rows_held =
        !tailed || (rows != 0u && rows <= dsv41_dram_tail_rows && state.tail_rows.size() % TT_DSV41_DIM == 0u);
    if (at != hashed || state.tokens.size() < 2u || (drafter && state.drafter.empty()) || !rows_held) {
        throw std::runtime_error("dsv41 state: " + path + " holds " + std::to_string(hashed - at) +
                                 " bytes past its parts, no step's token, no ring where its form says the "
                                 "drafter's, or tail rows that are not 1 to " +
                                 std::to_string(dsv41_dram_tail_rows) +
                                 " of the model's rows where its form says them");
    }
    return state;
}

// The tail rows of the state under `directory` (Dsv41UserState tail_rows): its own bytes' where a device made it, and
// none of the reference's files, which hold none.
uint32_t dsv41_state_tail_rows(const std::string &directory) {
    if (!std::filesystem::exists(dsv41_state_packed(directory))) {
        return 0u;
    }
    return uint32_t(dsv41_read_packed_state(directory).tail_rows.size() / TT_DSV41_DIM);
}

// The step's tokens of the state under `directory`: the prefill's, then the step's. Its own bytes' where a device
// made it, as dsv41_read_state reads it, else the device's set's.
std::vector<uint32_t> dsv41_state_tokens(const std::string &directory) {
    if (std::filesystem::exists(dsv41_state_packed(directory))) {
        return dsv41_read_packed_state(directory).tokens;
    }
    const std::string path = dsv41_state_decode(directory, dsv41_state_device_set);
    const SafetensorsSet decode(path.c_str());
    const SafetensorsTensor *tokens = decode.find("tokens");
    if (!tokens || tokens->rank != 1 || tokens->shape[0] < 2) {
        throw std::runtime_error("dsv41 state: " + path + " has no tokens of a prefill and its step");
    }
    return dsv41_row_as<uint32_t>(dsv41_row_read(decode, "tokens", st_i32, {tokens->shape[0]}));
}

// The state under `directory`: its own bytes where a device made it (dsv41_write_state), else from
// tools/dsv41_state.py's files (prefill/L<layer>.safetensors and the device's set's tokens).
Dsv41UserState dsv41_read_state(const std::string &directory) {
    if (std::filesystem::exists(dsv41_state_packed(directory))) {
        return dsv41_read_packed_state(directory);
    }
    Dsv41UserState state{dsv41_state_tokens(directory), {}, {}, {}, {}, {}, {}};
    const uint32_t positions = uint32_t(state.tokens.size() - 1u);
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        const SafetensorsSet prefill(dsv41_state_prefill(directory, layer).c_str());
        state.windows.push_back(
            dsv41_state_window(dsv41_row_bf16(prefill, "raw.window", {TT_DSV41_WINDOW, TT_DSV41_HEAD_DIM}), positions));
        if (!dsv41_ships_compressor(layer)) {
            continue;
        }
        const Dsv41StateSource source = dsv41_state_source(prefill, layer, positions);
        state.sources.push_back(layer);
        state.entries.push_back(dsv41_state_bfp4(
            dsv41_row_bf16(prefill, "raw.entries", {source.entries, TT_DSV41_HEAD_DIM}), TT_DSV41_HEAD_DIM));
        state.keys.push_back(dsv41_state_bfp4(dsv41_row_bf16(prefill, "raw.keys", {source.entries, TT_DSV41_INDEX_DIM}),
                                              TT_DSV41_INDEX_DIM));
        if (source.ratio == 1u) {
            state.rings.push_back(dsv41_state_ring(nullptr, nullptr, 0u));
            continue;
        }
        const size_t pending = size_t((positions - 1u) % 2u) * TT_DSV41_HEAD_DIM;
        const std::vector<float> kv = dsv41_row_f32(prefill, "cache.attn.compressor.kv_state", {2, TT_DSV41_HEAD_DIM}),
                                 gate = dsv41_row_f32(prefill, "cache.attn.compressor.score_state",
                                                      {2, TT_DSV41_HEAD_DIM});
        state.rings.push_back(dsv41_state_ring(&kv[pending], &gate[pending], positions));
    }
    return state;
}

// How rows of the device's bytes compare with a decode set's cache record of the same rows.
struct Dsv41StateDiff {
    QuantError error;   // The device's values against the record's.
    uint64_t other = 0; // Values that are not the record's bits.
};

void dsv41_state_diff(Dsv41StateDiff &diff, const float *record, const float *device, size_t count) {
    diff.error.add(record, device, count);
    for (size_t i = 0; i < count; ++i) {
        diff.other += std::bit_cast<uint32_t>(record[i] + 0.0f) != std::bit_cast<uint32_t>(device[i] + 0.0f);
    }
}

void dsv41_state_line(const char *what, const Dsv41StateDiff &diff) {
    std::printf("%-58s %12" PRIu64 " %12" PRIu64 " %10.4f %10.4f %10.4f\n", what, diff.error.values, diff.other,
                100.0 * diff.error.relative_rms(), 100.0 * diff.error.relative_bias(), diff.error.max_abs);
}

// A device-made state against the reference's of the same prompt (the hook-up),
// printed part by part: the ids, then each kind of part's bytes that are not the reference's and its values, the
// device's against the reference's (the window rings' over the positions a ring holds, by the worst layer too). The
// two are made by two arithmetics, so a difference here is drift against the reference, tracked apart from a device
// against its proxy. Throws on states of unlike shapes: other ids, layers, sources or parts' sizes.
void dsv41_state_against(const Dsv41UserState &reference, const Dsv41UserState &device) {
    const auto sizes = [](const std::vector<std::vector<uint8_t>> &parts) {
        std::vector<size_t> of;
        for (const std::vector<uint8_t> &part : parts) {
            of.push_back(part.size());
        }
        return of;
    };
    if (reference.tokens != device.tokens || reference.sources != device.sources ||
        sizes(reference.windows) != sizes(device.windows) || sizes(reference.entries) != sizes(device.entries) ||
        sizes(reference.keys) != sizes(device.keys) || reference.rings.size() != device.rings.size()) {
        throw std::runtime_error(
            "dsv41 state: the device's state is not the reference's shape: " + std::to_string(device.tokens.size()) +
            " ids (" + (reference.tokens == device.tokens ? "the reference's" : "not the reference's") + "), " +
            std::to_string(device.windows.size()) + " window rings and " + std::to_string(device.sources.size()) +
            " sources against " + std::to_string(reference.tokens.size()) + " ids, " +
            std::to_string(reference.windows.size()) + " rings and " + std::to_string(reference.sources.size()) +
            " sources, or a part of another size");
    }
    const auto unlike = [](const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
        uint64_t bytes = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            bytes += a[i] != b[i];
        }
        return bytes;
    };
    const uint32_t positions = uint32_t(device.tokens.size() - 1u),
                   first = positions > TT_DSV41_WINDOW ? positions - TT_DSV41_WINDOW : 0u;
    std::printf("dsv41 state, a device's against the reference's: %u positions' ids and the step's token are the "
                "reference's; %zu layers' window rings, %zu sources\n",
                positions, device.windows.size(), device.sources.size());
    std::printf("%-58s %12s %12s %10s %10s %10s\n", "the device's against the reference's", "values", "other bits",
                "rms %", "bias %", "largest");
    std::vector<float> want(TT_DSV41_HEAD_DIM), got(TT_DSV41_HEAD_DIM);
    Dsv41StateDiff windows, worst;
    uint64_t window_bytes = 0, window_total = 0;
    uint32_t worst_layer = 0, same_layers = 0;
    std::string by_layer;
    for (uint32_t layer = 0; layer < device.windows.size(); ++layer) {
        Dsv41StateDiff of;
        for (uint32_t p = first; p < positions; ++p) {
            for (uint32_t d = 0; d < TT_DSV41_HEAD_DIM; ++d) {
                want[d] = dsv41_state_window_value(reference.windows[layer], p, d);
                got[d] = dsv41_state_window_value(device.windows[layer], p, d);
            }
            dsv41_state_diff(of, want.data(), got.data(), TT_DSV41_HEAD_DIM);
            dsv41_state_diff(windows, want.data(), got.data(), TT_DSV41_HEAD_DIM);
        }
        const uint64_t bytes = unlike(reference.windows[layer], device.windows[layer]);
        window_bytes += bytes;
        window_total += device.windows[layer].size();
        same_layers += bytes == 0u;
        char rms[16];
        std::snprintf(rms, sizeof(rms), " %.1f", 100.0 * of.error.relative_rms());
        by_layer += rms;
        if (layer == 0u || of.error.relative_rms() > worst.error.relative_rms()) {
            worst = of;
            worst_layer = layer;
        }
    }
    dsv41_state_line("window rows, every layer's", windows);
    dsv41_state_line(("window rows, the worst layer's (layer " + std::to_string(worst_layer) + ")").c_str(), worst);
    std::printf("  window rings: %" PRIu64 " of %" PRIu64
                " bytes are not the reference's; %u of %zu rings are, whole\n",
                window_bytes, window_total, same_layers, device.windows.size());
    std::printf("  window rows' rms %% by layer:%s\n", by_layer.c_str());
    for (size_t s = 0; s < device.sources.size(); ++s) {
        const std::string l = "layer " + std::to_string(device.sources[s]) + "'s source, ";
        const size_t count = device.entries[s].size() / TT_DSV41_KV_ENTRY_BYTES;
        Dsv41StateDiff entries, keys, pair;
        std::array<Dsv41StateDiff, 8> eighths{};
        for (size_t e = 0; e < count; ++e) {
            for (uint32_t d = 0; d < TT_DSV41_HEAD_DIM; ++d) {
                want[d] = dsv41_state_bfp4_value(reference.entries[s], TT_DSV41_HEAD_DIM, e, d);
                got[d] = dsv41_state_bfp4_value(device.entries[s], TT_DSV41_HEAD_DIM, e, d);
            }
            dsv41_state_diff(entries, want.data(), got.data(), TT_DSV41_HEAD_DIM);
            dsv41_state_diff(eighths[e * eighths.size() / count], want.data(), got.data(), TT_DSV41_HEAD_DIM);
            for (uint32_t d = 0; d < TT_DSV41_INDEX_DIM; ++d) {
                want[d] = dsv41_state_bfp4_value(reference.keys[s], TT_DSV41_INDEX_DIM, e, d);
                got[d] = dsv41_state_bfp4_value(device.keys[s], TT_DSV41_INDEX_DIM, e, d);
            }
            dsv41_state_diff(keys, want.data(), got.data(), TT_DSV41_INDEX_DIM);
        }
        const size_t floats = std::min(reference.rings[s].size(), device.rings[s].size());
        dsv41_state_diff(pair, reference.rings[s].data(), device.rings[s].data(), floats);
        dsv41_state_line((l + std::to_string(count) + " entries").c_str(), entries);
        dsv41_state_line((l + "their index keys").c_str(), keys);
        dsv41_state_line((l + "its state ring (the pending pair)").c_str(), pair);
        std::printf("  %s%" PRIu64 " of %zu entry bytes and %" PRIu64 " of %zu key bytes are not the reference's\n",
                    l.c_str(), unlike(reference.entries[s], device.entries[s]), device.entries[s].size(),
                    unlike(reference.keys[s], device.keys[s]), device.keys[s].size());
        std::string by_eighth;
        for (const Dsv41StateDiff &eighth : eighths) {
            char rms[16];
            std::snprintf(rms, sizeof(rms), " %.1f", 100.0 * eighth.error.relative_rms());
            by_eighth += rms;
        }
        std::printf("  %sits entries' rms %% by eighths of its positions, the first on:%s\n", l.c_str(),
                    by_eighth.c_str());
    }
}

// The state's bytes under `directory` against what the reference's decode step held (the sets' cache records, which
// carry the step's own row and entry besides). The device's set packs by the device's rules, so the window rows,
// entries and index keys are its bits: throws if one is not. The window rows also against the rows before any
// format, with R2's beside them.
void dsv41_state_check(const std::string &directory) {
    const Dsv41UserState state = dsv41_read_state(directory);
    const uint32_t positions = uint32_t(state.tokens.size() - 1u), first = positions - (TT_DSV41_WINDOW - 1u);
    const SafetensorsSet set(dsv41_state_decode(directory, dsv41_state_device_set).c_str()),
        r2(dsv41_state_decode(directory, "R2").c_str());
    Dsv41StateDiff window, window_raw, window_r2, r2_raw, entries, keys, entries_raw, keys_raw;
    std::vector<float> device(TT_DSV41_HEAD_DIM);
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        const SafetensorsSet prefill(dsv41_state_prefill(directory, layer).c_str());
        const std::string l = "L" + std::to_string(layer) + ".";
        const std::initializer_list<uint64_t> ring = {TT_DSV41_WINDOW, TT_DSV41_HEAD_DIM};
        const std::vector<float> raw = dsv41_row_bf16(prefill, "raw.window", ring),
                                 want = dsv41_row_bf16(set, l + "attn.window_kv", ring),
                                 held = dsv41_row_bf16(r2, l + "attn.window_kv", ring);
        // The step's own row took the slot of the position a window before it.
        for (uint32_t p = first; p < positions; ++p) {
            const size_t row = size_t(p % TT_DSV41_WINDOW) * TT_DSV41_HEAD_DIM;
            for (uint32_t d = 0; d < TT_DSV41_HEAD_DIM; ++d) {
                device[d] = dsv41_state_window_value(state.windows[layer], p, d);
            }
            dsv41_state_diff(window, &want[row], device.data(), TT_DSV41_HEAD_DIM);
            dsv41_state_diff(window_raw, &raw[row], device.data(), TT_DSV41_HEAD_DIM);
            dsv41_state_diff(window_r2, &held[row], device.data(), TT_DSV41_HEAD_DIM);
            dsv41_state_diff(r2_raw, &raw[row], &held[row], TT_DSV41_HEAD_DIM);
        }
    }
    for (size_t s = 0; s < state.sources.size(); ++s) {
        const std::string l = "L" + std::to_string(state.sources[s]) + ".";
        const uint64_t count = state.entries[s].size() / TT_DSV41_KV_ENTRY_BYTES;
        const SafetensorsTensor *record = set.find(l + "attn.compress_kv");
        if (!record || record->rank != 2 || record->shape[0] < count) {
            throw std::runtime_error("dsv41 state: the device's set has no " + l + "attn.compress_kv of the state's " +
                                     std::to_string(count) + " entries");
        }
        const SafetensorsSet prefill(dsv41_state_prefill(directory, state.sources[s]).c_str());
        const std::vector<float> want =
                                     dsv41_row_bf16(set, l + "attn.compress_kv", {record->shape[0], TT_DSV41_HEAD_DIM}),
                                 want_keys = dsv41_row_bf16(set, l + "index.k", {record->shape[0], TT_DSV41_INDEX_DIM}),
                                 raw = dsv41_row_bf16(prefill, "raw.entries", {count, TT_DSV41_HEAD_DIM}),
                                 raw_keys = dsv41_row_bf16(prefill, "raw.keys", {count, TT_DSV41_INDEX_DIM});
        for (uint64_t e = 0; e < count; ++e) {
            for (uint32_t d = 0; d < TT_DSV41_HEAD_DIM; ++d) {
                device[d] = dsv41_state_bfp4_value(state.entries[s], TT_DSV41_HEAD_DIM, e, d);
            }
            dsv41_state_diff(entries, &want[e * TT_DSV41_HEAD_DIM], device.data(), TT_DSV41_HEAD_DIM);
            dsv41_state_diff(entries_raw, &raw[e * TT_DSV41_HEAD_DIM], device.data(), TT_DSV41_HEAD_DIM);
            for (uint32_t d = 0; d < TT_DSV41_INDEX_DIM; ++d) {
                device[d] = dsv41_state_bfp4_value(state.keys[s], TT_DSV41_INDEX_DIM, e, d);
            }
            dsv41_state_diff(keys, &want_keys[e * TT_DSV41_INDEX_DIM], device.data(), TT_DSV41_INDEX_DIM);
            dsv41_state_diff(keys_raw, &raw_keys[e * TT_DSV41_INDEX_DIM], device.data(), TT_DSV41_INDEX_DIM);
        }
    }
    std::printf("dsv41 state: %u positions, the step's token %u; %zu layers' window rings, %zu sources\n", positions,
                state.tokens.back(), state.windows.size(), state.sources.size());
    std::printf("%-58s %12s %12s %10s %10s %10s\n", "the second against the first", "values", "other bits", "rms %",
                "bias %", "largest");
    dsv41_state_line("window rows: the device's set's, the device's", window);
    dsv41_state_line("entries: the device's set's, the device's", entries);
    dsv41_state_line("index keys: the device's set's, the device's", keys);
    dsv41_state_line("window rows: before a format, the device's", window_raw);
    dsv41_state_line("window rows: before a format, R2's (7 bits, truncated)", r2_raw);
    dsv41_state_line("window rows: R2's, the device's", window_r2);
    dsv41_state_line("entries: before a format, the device's (BFP4)", entries_raw);
    dsv41_state_line("index keys: before a format, the device's (BFP4)", keys_raw);
    if (window.other || entries.other || keys.other) {
        throw std::runtime_error("dsv41 state: " + std::to_string(window.other) + " window values, " +
                                 std::to_string(entries.other) + " entry values and " + std::to_string(keys.other) +
                                 " index key values are not the device's set's (decode-" + dsv41_state_device_set +
                                 "), whose packs are the device's rules");
    }
}

// Random rows through the state's packers, read back where the device holds them: every value within its format's
// step of its source at its own slot, entry or ring slot (a misplaced one is off by order 1), the rest zero.
void dsv41_state_test() {
    constexpr uint32_t positions = 3071, entries = 37;
    std::mt19937 random(1611u);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const auto rows = [&](size_t count) {
        std::vector<float> v(count);
        for (float &x : v) {
            x = bf16_to_fp32(fp32_to_bf16(normal(random)));
        }
        return v;
    };
    // A chunk's largest magnitude over 2^steps bounds its grid's step from above.
    const auto near = [](const char *what, const float *source, float value, uint32_t d, uint32_t steps) {
        float largest = 0.0f;
        for (uint32_t i = d / 16u * 16u; i < d / 16u * 16u + 16u; ++i) {
            largest = std::max(largest, std::fabs(source[i]));
        }
        if (std::fabs(value - source[d]) > std::ldexp(largest, -int(steps))) {
            throw std::runtime_error(std::string("dsv41 state test: ") + what + " value " + std::to_string(d) +
                                     " is not its source's on its grid");
        }
    };
    const std::vector<float> window_rows = rows(size_t(TT_DSV41_WINDOW) * TT_DSV41_HEAD_DIM);
    const std::vector<uint8_t> window = dsv41_state_window(window_rows, positions);
    for (uint32_t p = positions - TT_DSV41_WINDOW; p < positions; ++p) {
        for (uint32_t d = 0; d < TT_DSV41_HEAD_DIM; ++d) {
            near("a window", &window_rows[size_t(p % TT_DSV41_WINDOW) * TT_DSV41_HEAD_DIM],
                 dsv41_state_window_value(window, p, d), d, TT_DSV41_WINDOW_ENTRY_BITS - 1u);
        }
    }
    // The window's pack is the converter's rule for a class one phase reads, every bit: BF16 rows (a datum in 8 a
    // tie) and FP32 rows, their exponents spread past the chunk's grid.
    for (uint32_t chunk = 0; chunk < 65536u; ++chunk) {
        float source[16], y[16];
        for (uint32_t i = 0; i < 16u; ++i) {
            const float v = std::ldexp(normal(random), int(random() % 9u) - 4);
            source[i] = y[i] = chunk % 2u ? v : bf16_to_fp32(fp32_to_bf16(v));
        }
        uint8_t exponent, datums[16], want_exponent, want[16];
        dsv41_window_group(y, &exponent, datums);
        pack_bfp_section_rule(source, 7u, {2u, false, TT_DSV41_WINDOW_ENTRY_BITS}, &want_exponent, want);
        if (exponent != want_exponent || !std::equal(datums, datums + 16u, want)) {
            throw std::runtime_error("dsv41 state test: a window chunk is not the converter's pack at " +
                                     std::to_string(TT_DSV41_WINDOW_ENTRY_BITS) + " significant bits");
        }
    }
    for (uint32_t p = positions; p < positions + TT_DSV41_WINDOW_SLOTS - TT_DSV41_WINDOW; ++p) {
        for (uint32_t d = 0; d < TT_DSV41_HEAD_DIM; ++d) {
            if (dsv41_state_window_value(window, p, d) != 0.0f) {
                throw std::runtime_error("dsv41 state test: a window slot past the user's positions is not empty");
            }
        }
    }
    for (const uint32_t dims : {uint32_t(TT_DSV41_HEAD_DIM), uint32_t(TT_DSV41_INDEX_DIM)}) {
        const std::vector<float> source = rows(size_t(entries) * dims);
        const std::vector<uint8_t> packed = dsv41_state_bfp4(source, dims);
        if (packed.size() != size_t(entries) * dims / 16u * 9u) {
            throw std::runtime_error("dsv41 state test: BFP4 rows of another size");
        }
        for (uint32_t at = 0; at < entries * dims; ++at) {
            near("an entry's", &source[at / dims * dims], dsv41_state_bfp4_value(packed, dims, at / dims, at % dims),
                 at % dims, 2u);
        }
    }
    const std::vector<float> kv = rows(TT_DSV41_HEAD_DIM), gate = rows(TT_DSV41_HEAD_DIM);
    const std::vector<float> ring = dsv41_state_ring(kv.data(), gate.data(), positions);
    const size_t slot = size_t(dsv41_state_slot(positions - 1u)) * 2u * TT_DSV41_HEAD_DIM;
    for (size_t i = 0; i < ring.size(); ++i) {
        const bool held = i >= slot && i < slot + 2u * TT_DSV41_HEAD_DIM;
        if (!held && ring[i] != 0.0f) {
            throw std::runtime_error("dsv41 state test: a ring slot that holds no pending pair is not empty");
        }
        if (held) {
            const uint32_t d = uint32_t(i - slot) % TT_DSV41_HEAD_DIM;
            near("a pending", i - slot < TT_DSV41_HEAD_DIM ? kv.data() : gate.data(), ring[i], d, 6u);
        }
    }
    for (const float v : dsv41_state_ring(kv.data(), gate.data(), positions + 1u)) {
        if (v != 0.0f) {
            throw std::runtime_error("dsv41 state test: a pending pair at an even position");
        }
    }
    std::printf("dsv41 state test: window slots, entries, index keys and the pending pair land where the device holds "
                "them, each on its format's grid\n");
}

// A test's own temporary directory (tt_dsv41_load.cpp).
std::string dsv41_test_directory();

// A state through its own bytes (dsv41_write_state, dsv41_read_packed_state): every part back as written, and a file
// that is cut, that ends in another hash, or whose parts end before their counts say under a hash of its own, each
// refused by name.
void dsv41_packed_state_test() {
    std::mt19937 random(1612u);
    const auto mixed = [&](size_t count) {
        std::vector<uint8_t> bytes(count);
        for (uint8_t &b : bytes) {
            b = uint8_t(random());
        }
        return bytes;
    };
    Dsv41UserState state{{0u, 17u, 4099u, 3u}, {}, {2u, 20u}, {}, {}, {}, {}};
    for (uint32_t layer = 0; layer < 3u; ++layer) {
        state.windows.push_back(mixed(TT_DSV41_WINDOW_BYTES));
    }
    for (const uint32_t entries : {1u, 3u}) {
        state.entries.push_back(mixed(size_t(entries) * TT_DSV41_KV_ENTRY_BYTES));
        state.keys.push_back(mixed(size_t(entries) * dsv41_state_key_bytes));
        std::vector<float> ring(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u);
        for (float &v : ring) {
            v = float(int32_t(random() % 2001u) - 1000) / 64.0f;
        }
        state.rings.push_back(ring);
    }
    const std::string directory = dsv41_test_directory(), path = dsv41_state_packed(directory);
    dsv41_write_state(directory, state);
    const Dsv41UserState back = dsv41_read_state(directory);
    if (back.tokens != state.tokens || back.windows != state.windows || back.sources != state.sources ||
        back.entries != state.entries || back.keys != state.keys || back.rings != state.rings ||
        !back.drafter.empty()) {
        throw std::runtime_error("dsv41 state test: a state read from its own bytes is not the state written");
    }
    // The directory holds no file of the reference's: the tokens alone are its own bytes' too.
    if (dsv41_state_tokens(directory) != state.tokens) {
        throw std::runtime_error("dsv41 state test: a state's own bytes do not give its tokens");
    }
    const std::vector<uint8_t> whole = dsv41_read_file(path, "a state's own bytes");
    const auto refused = [&](const std::string &what, const std::vector<uint8_t> &file, const char *names) {
        dsv41_write_file(path, file, "a state's own bytes");
        std::string said;
        try {
            dsv41_read_packed_state(directory);
        } catch (const std::runtime_error &error) {
            said = error.what();
        }
        if (said.find(names) == std::string::npos) {
            throw std::runtime_error("dsv41 state test: " + what + " is not refused as \"" + names +
                                     "\": " + (said.empty() ? "read as a state" : said));
        }
    };
    constexpr char not_whole[] = "is not a state's own bytes under their hash";
    refused("a cut file", {whole.begin(), whole.end() - 100}, not_whole);
    std::vector<uint8_t> other_hash = whole, half(whole.begin(), whole.begin() + ptrdiff_t(whole.size() / 2u));
    other_hash.back() ^= 1u;
    refused("a file that ends in another hash", other_hash, not_whole);
    dsv41_state_close(half);
    refused("a file whose parts end early under its own hash", half, "ends inside a part");
    // With the drafter's rings: the other form, its rings back as written, and neither form read as the other.
    Dsv41UserState drafted = state;
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        drafted.drafter.push_back(mixed(TT_DSV41_WINDOW_BYTES));
    }
    dsv41_write_state(directory, drafted);
    const std::vector<uint8_t> rings = dsv41_read_file(path, "a state's own bytes");
    const Dsv41UserState drafted_back = dsv41_read_state(directory);
    if (drafted_back.drafter != drafted.drafter || drafted_back.windows != state.windows ||
        drafted_back.rings != state.rings || std::equal(whole.begin(), whole.begin() + 8, rings.begin())) {
        throw std::runtime_error("dsv41 state test: a state with the drafter's rings read from its own bytes does "
                                 "not hold them as written, or its file begins as one without");
    }
    const auto as_form = [](const std::vector<uint8_t> &file, const std::vector<uint8_t> &form, size_t zeros) {
        std::vector<uint8_t> made(file.begin(), file.end() - 32);
        std::copy_n(form.begin(), dsv41_state_magic_bytes, made.begin());
        made.insert(made.end(), zeros, uint8_t(0));
        dsv41_state_close(made);
        return made;
    };
    constexpr char no_ring[] = "no ring where its form says the drafter's";
    refused("a state with the drafter's rings under the form without", as_form(rings, whole, 0u), no_ring);
    refused("a state without the drafter's rings under their form", as_form(whole, rings, 0u), "ends inside a part");
    refused("a state under the drafter's form with a count of no ring", as_form(whole, rings, 4u), no_ring);
    // With tail rows (an image tail's kept state): the third form, with the drafter's rings and without, its rows
    // back as written, its count alone read, and four rows refused by name.
    Dsv41UserState tailed = drafted;
    tailed.tokens.back() = 0x80000003u;
    tailed.tail_rows.resize(2u * TT_DSV41_DIM);
    for (uint16_t &value : tailed.tail_rows) {
        value = uint16_t(random());
    }
    Dsv41UserState tailed_alone = tailed;
    tailed_alone.drafter.clear();
    dsv41_write_state(directory, tailed_alone);
    const Dsv41UserState alone_back = dsv41_read_state(directory);
    const uint32_t alone_rows = dsv41_state_tail_rows(directory);
    dsv41_write_state(directory, tailed);
    const std::vector<uint8_t> tail_file = dsv41_read_file(path, "a state's own bytes");
    const Dsv41UserState tailed_back = dsv41_read_state(directory);
    if (alone_back.tail_rows != tailed.tail_rows || !alone_back.drafter.empty() || alone_rows != 2u ||
        tailed_back.tail_rows != tailed.tail_rows || tailed_back.drafter != tailed.drafter ||
        tailed_back.tokens != tailed.tokens || dsv41_state_tail_rows(directory) != 2u ||
        std::equal(rings.begin(), rings.begin() + 8, tail_file.begin()) || drafted_back.tail_rows.size() != 0u) {
        throw std::runtime_error("dsv41 state test: a state with tail rows read from its own bytes does not hold "
                                 "them as written, with the drafter's rings or without, or its file begins as one "
                                 "without them");
    }
    Dsv41UserState over_tailed = tailed;
    over_tailed.tail_rows.resize(4u * TT_DSV41_DIM);
    dsv41_write_state(directory, over_tailed);
    refused("a state of four tail rows", dsv41_read_file(path, "a state's own bytes"), "tail rows that are not 1 to 3");
    refused("a state with tail rows under the drafter's form", as_form(tail_file, rings, 0u), "bytes past its parts");
    std::filesystem::remove_all(directory);
    std::printf("dsv41 state test: a state's own bytes give the state back, with the drafter's rings and without, "
                "and with tail rows, and a cut file, another hash, parts that end early, four tail rows and a form "
                "that is not the file's are each refused by name\n");
}

// The state through the hand-off (tt_dsv41_handoff.cpp).
void dsv41_handoff_state_test();
// A make's ends (tt_dsv41_prefill_make.cpp).
void dsv41_prefill_make_test();
// A pipeline's stream as a state, from its caches read by entry and from its pages' stripes (tt_npf_real.cpp).
void npf_state_test();
// A lay in place's hold of its kept stores (tt_npf_real.cpp).
void npf_lay_hold_test();
// A request in place's parts as a state and back (tt_npf_inplace_state.cpp).
void npf_inplace_state_test();
// A state with the drafter's rings of its own means (tt_dsv41_draft_load.cpp).
void dsv41_state_drafter(const std::string &directory, const std::string &means, const std::string &shares,
                         const std::string &out);

} // namespace

int dsv41_state_main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[2]) == "--test") {
            dsv41_state_test();
            dsv41_packed_state_test();
            dsv41_handoff_state_test();
            dsv41_prefill_make_test();
            npf_state_test();
            npf_lay_hold_test();
            npf_inplace_state_test();
            return 0;
        }
        if (argc == 5 && std::string(argv[3]) == "--against") {
            dsv41_state_against(dsv41_read_state(argv[2]), dsv41_read_state(argv[4]));
            return 0;
        }
        if (argc == 9 && std::string(argv[3]) == "--drafter" && std::string(argv[5]) == "--shares" &&
            std::string(argv[7]) == "--out") {
            dsv41_state_drafter(argv[2], argv[4], argv[6], argv[8]);
            return 0;
        }
        if (argc != 3) {
            std::fprintf(stderr, "usage: tt-lab dsv41-state --test\n"
                                 "       tt-lab dsv41-state STATE_DIR\n"
                                 "       tt-lab dsv41-state STATE_DIR --against DEVICE_STATE_DIR\n"
                                 "       tt-lab dsv41-state STATE_DIR --drafter MEANS --shares SHARES --out OUT_DIR\n"
                                 "  --against: a device-made state (the loaded pass bench's --state-out) of the same\n"
                                 "  prompt, part by part against the reference's state under STATE_DIR.\n"
                                 "  --drafter: the state with the drafter's rings of its own means (MEANS holds\n"
                                 "  main_hidden of the 128 positions before its step and tokens), in its own bytes\n"
                                 "  under OUT_DIR.\n");
            return 2;
        }
        dsv41_state_check(argv[2]);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

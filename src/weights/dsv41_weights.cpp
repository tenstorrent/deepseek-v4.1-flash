// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "weights/dsv41_weights.h"

#include "decode/dsv41.h"
#include "weights/requant.h"
#include "common/sha256.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string_view>

namespace {

// The release's config.json and layer schedule.
constexpr uint32_t model_layers = 40;
constexpr uint64_t vocab = 129280;
constexpr uint64_t wo_a_inputs = uint64_t(TT_DSV41_GROUP_HEADS) * TT_DSV41_HEAD_DIM;
constexpr uint64_t o_rank = uint64_t(TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS) * TT_DSV41_O_RANK;
constexpr uint64_t mhc_scales = 3;
constexpr uint64_t engram_row_values = 256;
constexpr uint64_t engram_inputs = 24 * engram_row_values;
constexpr uint32_t drafter_blocks = 3;
constexpr uint32_t drafter_experts = 128;
constexpr uint64_t markov_rank = 256;
constexpr uint32_t galaxy_chips = 32;
constexpr uint32_t galaxy_blocks = galaxy_chips / TT_DSV41_BLOCK_CHIPS;
// The layer slots: the backbone's layers, then the drafter's stages (dsv41_block_prefix).
constexpr uint32_t model_slots = model_layers + drafter_blocks;
static_assert(model_layers == TT_DSV41_BACKBONE_LAYERS && model_slots == TT_DSV41_TABLE_LAYERS &&
              drafter_experts == TT_DSV41_DRAFT_EXPERTS);

constexpr bool compress_layer(uint32_t layer) {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20;
}
constexpr bool index_layer(uint32_t layer) {
    return compress_layer(layer) || (layer > 20 && layer % 4 == 0);
}
// A module's table rows: the sum of its 24 buckets' primes.
constexpr uint64_t engram_rows(uint32_t layer) {
    return layer == 1 ? 384006168ull : layer == 14 ? 384016682ull : 0ull;
}

constexpr const char *not_run_prefixes[] = {"vision.", "aligner.", "image_"};
const char *const not_run_group = "not run (vision, bias_vl)";

// A tensor's class: its name after its layer or drafter block.
std::string_view tensor_class(std::string_view name) {
    for (const std::string_view prefix : {"layers.", "mtp."}) {
        if (name.starts_with(prefix)) {
            return name.substr(name.find('.', prefix.size()) + 1);
        }
    }
    return name;
}

// The converter's exponent and tie rule at any width: pack_bfp_section's.
constexpr BfpRule converter_rule = {2, false, 0};

// How a job reads each BFP8 class's datums, which is what the packer rounds them to: one LoFi phase multiplies the
// top lofi_significant_bits of a datum, two phases or a kernel that unpacks the section read all 7. A job that
// changes its phases changes its class's line here (the column and shared jobs run one phase today; the drafter's
// main_proj is not built).
constexpr uint32_t one_phase = lofi_significant_bits;
constexpr uint32_t every_bit = bfp8_magnitude_bits;
struct Bfp8Class {
    std::string_view name;
    uint32_t significant;
};
constexpr Bfp8Class bfp8_classes[] = {
    {"attn.wq_a.weight", one_phase},
    {"attn.wq_b.weight", one_phase},
    {"attn.wkv.weight", one_phase},
    {"attn.wo_a.weight", one_phase},
    {"attn.wo_b.weight", one_phase},
    {"ffn.shared_experts.w1.weight", one_phase},
    {"ffn.shared_experts.w3.weight", one_phase},
    {"ffn.shared_experts.w2.weight", one_phase},
    {"attn.compressor.wkv.weight", one_phase},
    {"attn.compressor.wgate.weight", one_phase},
    {"attn.indexer.wq_b.weight", one_phase},
    {"attn.indexer.weights_proj.weight", one_phase},
    {"engram.wkv.weight", one_phase},
    {"engram.embed.weight", every_bit},
    {"main_proj.weight", one_phase},
};

// The significant bits `name`'s datums are packed to in device format `device`.
uint32_t packed_bits(const std::string &name, uint32_t device) {
    if (device == dsv41_device_bfp4) {
        return bfp4_magnitude_bits;
    }
    if (device != dsv41_device_bfp8) {
        return 0;
    }
    const auto found = std::find_if(std::begin(bfp8_classes), std::end(bfp8_classes),
                                    [&](const Bfp8Class &c) { return c.name == tensor_class(name); });
    if (found == std::end(bfp8_classes)) {
        throw std::runtime_error(name + " is held as BFP8 and has no line in bfp8_classes");
    }
    return found->significant;
}

struct Weights {
    std::vector<Dsv41Weight> list;

    void add(const std::string &name, const char *group, int32_t layer, uint32_t dtype,
             std::initializer_list<uint64_t> shape, uint32_t device, uint32_t copies) {
        Dsv41Weight weight{
            name, group, layer, dtype, uint32_t(shape.size()), {}, device, copies, packed_bits(name, device)};
        std::copy(shape.begin(), shape.end(), weight.shape);
        list.push_back(std::move(weight));
    }

    // `name`.weight [rows][columns] in FP8 with its 32x32 scales, held as BFP8.
    void fp8(const std::string &name, const char *group, int32_t layer, uint64_t rows, uint64_t columns,
             uint32_t copies) {
        add(name + ".weight", group, layer, st_f8_e4m3, {rows, columns}, dsv41_device_bfp8, copies);
        add(name + ".scale", group, layer, st_f8_e8m0, {rows / 32, columns / 32}, dsv41_device_folded, copies);
    }

    // `name`.weight [rows][columns] in FP4 (two values a byte) with its scales a 32 columns, held as BFP4.
    void fp4(const std::string &name, const char *group, int32_t layer, uint64_t rows, uint64_t columns) {
        add(name + ".weight", group, layer, st_i8, {rows, columns / 2}, dsv41_device_bfp4, 1);
        add(name + ".scale", group, layer, st_f8_e8m0, {rows, columns / 32}, dsv41_device_folded, 1);
    }
};

// A block's tensors under `prefix` ("layers.7." or "mtp.1."): the backbone's in their groups, the drafter's all in
// `drafter`. Dense tensors are tensor parallel in a block of chips, a copy a block.
void add_block(Weights &w, const std::string &prefix, int32_t layer, uint32_t experts, const char *drafter) {
    const auto group = [&](const char *backbone) { return drafter ? drafter : backbone; };
    const uint64_t dim = TT_DSV41_DIM;
    const uint64_t inter = TT_DSV41_EXPERT_INTER;
    const uint64_t streams = TT_DSV41_MHC_STREAMS;
    const uint32_t tp = galaxy_blocks;
    const std::string attn = prefix + "attn.";
    const std::string ffn = prefix + "ffn.";

    w.fp8(attn + "wq_a", group("dense attention"), layer, TT_DSV41_Q_LORA, dim, tp);
    w.fp8(attn + "wq_b", group("dense attention"), layer, TT_DSV41_HEADS * TT_DSV41_HEAD_DIM, TT_DSV41_Q_LORA, tp);
    w.fp8(attn + "wkv", group("dense attention"), layer, TT_DSV41_HEAD_DIM, dim, tp);
    w.fp8(attn + "wo_a", group("dense attention"), layer, o_rank, wo_a_inputs, tp);
    w.fp8(attn + "wo_b", group("dense attention"), layer, dim, o_rank, tp);
    // q_norm's weight multiplies q_a's output before its pack, as the release does: wq_b stays as shipped.
    w.add(attn + "q_norm.weight", group("norms and sinks"), layer, st_bf16, {TT_DSV41_Q_LORA}, dsv41_device_f32, tp);
    w.add(attn + "kv_norm.weight", group("norms and sinks"), layer, st_bf16, {TT_DSV41_HEAD_DIM}, dsv41_device_f32, tp);
    w.add(attn + "attn_sink", group("norms and sinks"), layer, st_f32, {TT_DSV41_HEADS}, dsv41_device_f32, tp);
    for (const char *site : {"attn", "ffn"}) {
        const std::string hc = prefix + "hc_" + site;
        w.add(prefix + site + "_norm.weight", group("norms and sinks"), layer, st_bf16, {dim}, dsv41_device_f32, tp);
        w.add(hc + "_fn", group("mHC"), layer, st_f32, {TT_DSV41_MHC_DOTS, streams * dim}, dsv41_device_f32, tp);
        w.add(hc + "_base", group("mHC"), layer, st_f32, {TT_DSV41_MHC_DOTS}, dsv41_device_f32, tp);
        w.add(hc + "_scale", group("mHC"), layer, st_f32, {mhc_scales}, dsv41_device_f32, tp);
    }

    w.add(ffn + "gate.weight", group("router"), layer, st_bf16, {experts, dim}, dsv41_device_bf16, tp);
    w.add(ffn + "gate.bias", group("router"), layer, st_f32, {experts}, dsv41_device_f32, tp);
    w.add(ffn + "gate.bias_vl", not_run_group, layer, st_f32, {experts}, dsv41_device_not_run, 0);
    for (const char *matrix : {"w1", "w3", "w2"}) {
        const bool down = std::string_view(matrix) == "w2";
        const uint64_t rows = down ? dim : inter;
        const uint64_t columns = down ? inter : dim;
        w.fp8(ffn + "shared_experts." + matrix, group("shared expert"), layer, rows, columns, tp);
        for (uint32_t e = 0; e < experts; ++e) {
            w.fp4(ffn + "experts." + std::to_string(e) + "." + matrix, group("routed experts"), layer, rows, columns);
        }
    }
}

// What only some backbone layers have: the compressor, the indexer and Engram.
void add_layer_extras(Weights &w, uint32_t layer) {
    const std::string attn = "layers." + std::to_string(layer) + ".attn.";
    const std::string engram = "layers." + std::to_string(layer) + ".engram.";
    const int32_t l = int32_t(layer);
    const uint64_t dim = TT_DSV41_DIM;
    const uint64_t kv = TT_DSV41_HEAD_DIM;
    const uint64_t engram_keys = TT_DSV41_MHC_STREAMS;
    const uint32_t tp = galaxy_blocks;

    // The compressor's columns run in the q_a/kv jobs, whose weights are BFP8.
    if (compress_layer(layer)) {
        w.add(attn + "compressor.wkv.weight", "compressor", l, st_bf16, {kv, dim}, dsv41_device_bfp8, tp);
        w.add(attn + "compressor.norm.weight", "compressor", l, st_bf16, {kv}, dsv41_device_f32, tp);
        w.add(attn + "indexer.wk.weight", "indexer", l, st_bf16, {TT_DSV41_INDEX_DIM, kv}, dsv41_device_bf16, tp);
        w.add(attn + "indexer.k_norm.weight", "indexer", l, st_bf16, {TT_DSV41_INDEX_DIM}, dsv41_device_f32, tp);
    }
    if (compress_layer(layer) && layer != 20) {
        w.add(attn + "compressor.wgate.weight", "compressor", l, st_bf16, {kv, dim}, dsv41_device_bfp8, tp);
    }
    // weights_proj rides q_a's BFP8 weights (dsv41.h, TT_DSV41_INDEX_W_JOB's TODO).
    if (index_layer(layer)) {
        w.fp8(attn + "indexer.wq_b", "indexer", l, TT_DSV41_INDEX_HEADS * TT_DSV41_INDEX_DIM, TT_DSV41_Q_LORA, tp);
        w.add(attn + "indexer.weights_proj.weight", "indexer", l, st_bf16, {TT_DSV41_INDEX_HEADS, dim},
              dsv41_device_bfp8, tp);
    }
    if (engram_rows(layer)) {
        w.fp8(engram + "wkv", "Engram projection", l, (engram_keys + 1) * dim, engram_inputs, tp);
        w.add(engram + "q_weight", "Engram projection", l, st_bf16, {engram_keys, dim}, dsv41_device_bf16, tp);
        w.add(engram + "k_weight", "Engram projection", l, st_bf16, {engram_keys, dim}, dsv41_device_bf16, tp);
        w.add(engram + "embed.weight", "Engram tables", l, st_f8_e4m3, {engram_rows(layer), engram_row_values},
              dsv41_device_bfp8, 1);
        w.add(engram + "embed.scale", "Engram tables", l, st_f8_e8m0, {engram_rows(layer), engram_row_values / 32},
              dsv41_device_folded, 1);
    }
}

bool not_run(std::string_view name) {
    return std::any_of(std::begin(not_run_prefixes), std::end(not_run_prefixes),
                       [&](const char *prefix) { return name.starts_with(prefix); });
}

double gb(uint64_t bytes) {
    return double(bytes) / 1e9;
}

// Rows [first, first + count) of a checkpoint tensor with their scales, as a ShippedMatrix of `count` rows.
struct ShippedRows {
    std::vector<uint8_t> data;
    std::vector<uint8_t> scale;
    ShippedMatrix matrix;
};

// The values' format of `tensor` ([rows][columns], a vector one row), from its dtype and its scale tensor's shape,
// and its logical columns.
ShippedMatrix shipped_shape(const SafetensorsTensor &tensor, const SafetensorsTensor *scale) {
    if (tensor.rank < 1 || tensor.rank > 2 || !tensor.elements()) {
        throw std::runtime_error("tensor " + tensor.name + " is not a vector or a matrix with values");
    }
    const uint64_t rows = tensor.rank == 2 ? tensor.shape[0] : 1;
    const uint64_t columns = tensor.shape[tensor.rank - 1];
    const auto scales = [&](uint64_t scale_rows, uint64_t scale_columns) {
        return scale && scale->dtype == st_f8_e8m0 && scale->rank == 2 && scale->shape[0] == scale_rows &&
               scale->shape[1] == scale_columns;
    };
    const auto shaped = [&](uint32_t format, uint64_t logical_columns) {
        return ShippedMatrix{format, nullptr, nullptr, rows, logical_columns, tensor.name.c_str(), 0};
    };
    if (tensor.dtype == st_bf16 && !scale) {
        return shaped(shipped_bf16, columns);
    }
    if (tensor.dtype == st_f32 && !scale) {
        return shaped(shipped_f32, columns);
    }
    if (tensor.dtype == st_f8_e4m3 && rows % 32 == 0 && columns % 32 == 0 && scales(rows / 32, columns / 32)) {
        return shaped(shipped_fp8, columns);
    }
    if (tensor.dtype == st_f8_e4m3 && columns % 32 == 0 && scales(rows, columns / 32)) {
        return shaped(shipped_fp8_rows, columns);
    }
    if (tensor.dtype == st_i8 && columns % 16 == 0 && scales(rows, columns / 16)) {
        return shaped(shipped_fp4, columns * 2);
    }
    throw std::runtime_error("tensor " + tensor.name + " (" + safetensors_dtype_name(tensor.dtype) +
                             ") with its scale is not a shipped format this converter reads");
}

ShippedRows read_rows(const SafetensorsSet &checkpoint, const std::string &name, uint64_t first, uint64_t count) {
    const SafetensorsTensor *tensor = checkpoint.find(name);
    if (!tensor) {
        throw std::runtime_error("checkpoint has no tensor " + name);
    }
    const std::string suffix = ".weight";
    const SafetensorsTensor *scale =
        name.ends_with(suffix) ? checkpoint.find(name.substr(0, name.size() - suffix.size()) + ".scale") : nullptr;
    const ShippedMatrix whole = shipped_shape(*tensor, scale);
    const uint64_t scale_stride = whole.format == shipped_fp8 ? 32 : 1;
    const bool in_range = first <= whole.rows && count <= whole.rows - first;
    if (!in_range || first % scale_stride || (count % scale_stride && first + count != whole.rows)) {
        throw std::runtime_error(std::to_string(count) + " rows from row " + std::to_string(first) + " of " + name +
                                 " (" + std::to_string(whole.rows) +
                                 " rows) are out of range or split a 32-row scale block");
    }
    ShippedRows rows;
    const uint64_t row_bytes = tensor->bytes / whole.rows;
    rows.data.resize(count * row_bytes);
    checkpoint.read(*tensor, first * row_bytes, rows.data.size(), rows.data.data());
    if (scale) {
        const uint64_t scale_row_bytes = scale->shape[1];
        const uint64_t scale_rows = (count + scale_stride - 1) / scale_stride;
        rows.scale.resize(scale_rows * scale_row_bytes);
        checkpoint.read(*scale, first / scale_stride * scale_row_bytes, rows.scale.size(), rows.scale.data());
    }
    rows.matrix = {whole.format, rows.data.data(), rows.scale.data(), count, whole.columns, whole.name, first};
    return rows;
}

} // namespace

std::vector<float> dsv41_shipped_rows(const SafetensorsSet &checkpoint, const std::string &name, uint64_t first,
                                      uint64_t count) {
    const ShippedRows rows = read_rows(checkpoint, name, first, count);
    std::vector<float> values(rows.matrix.rows * rows.matrix.columns);
    for (size_t row = 0; row < rows.matrix.rows; ++row) {
        shipped_row_f32(rows.matrix, row, 0, rows.matrix.columns, values.data() + row * rows.matrix.columns);
    }
    return values;
}

namespace {

uint32_t magnitude_bits(const Dsv41Weight &weight) {
    if (weight.device == dsv41_device_bfp4) {
        return bfp4_magnitude_bits;
    }
    if (weight.device == dsv41_device_bfp8) {
        return bfp8_magnitude_bits;
    }
    throw std::runtime_error(weight.name + " is not held in a BFP format");
}

struct PackError {
    QuantError error;
    uint64_t verified = 0; // Sections packed both ways.
};

// Throws unless the section of `row` at column `k0` packs to `data` under `exponent` through F32 too.
void verify_section(const ShippedMatrix &matrix, size_t row, size_t k0, uint32_t bits, uint8_t exponent,
                    const uint8_t *data) {
    uint8_t slow_exponent = 0;
    uint8_t slow[bfp_section];
    pack_shipped_section(matrix, row, k0, bits, true, &slow_exponent, slow);
    if (slow_exponent != exponent || std::memcmp(slow, data, bfp_section_bytes(bits))) {
        throw std::runtime_error(std::string(matrix.name) + ": the integer and F32 packings differ at row " +
                                 std::to_string(matrix.first_row + row) + ", column " + std::to_string(k0));
    }
}

// The error of `weight`'s rows [first, first + count) packed in its device format as shipped.
PackError pack_error(const SafetensorsSet &checkpoint, const Dsv41Weight &weight, uint64_t first, uint64_t count,
                     bool verify) {
    const ShippedRows rows = read_rows(checkpoint, weight.name, first, count);
    const ShippedMatrix &matrix = rows.matrix;
    const uint32_t bits = magnitude_bits(weight);
    std::vector<float> exact(matrix.columns);
    PackError result;
    for (size_t at = 0; at < matrix.rows * matrix.columns; at += bfp_section) {
        const size_t row = at / matrix.columns;
        const size_t k0 = at % matrix.columns;
        if (k0 == 0) {
            shipped_row_f32(matrix, row, 0, matrix.columns, exact.data());
        }
        uint8_t exponent = 0;
        uint8_t data[bfp_section];
        dsv41_pack_section(weight, matrix, row, k0, &exponent, data);
        // Only a datum packed to its format's bits has an integer path to check.
        if (verify && weight.significant == bits) {
            verify_section(matrix, row, k0, bits, exponent, data);
            ++result.verified;
        }
        result.error.add_section(exact.data() + k0, data, exponent, bits);
    }
    return result;
}

// One more line of a class's errors: its sections packed by `rule`, and with `multiplied` measured as one LoFi
// phase multiplies them, not as stored.
struct Lever {
    const char *label;
    BfpRule rule;
    bool multiplied;
};
constexpr Lever bfp4_levers[] = {
    {", largest exponent", {1, false, 0}, false},
    {", ties to even", {2, true, 0}, false},
    {", largest exponent, ties to even", {1, true, 0}, false},
    {", best of 3 exponents", {3, false, 0}, false},
    {", best of 3 exponents, ties to even", {3, true, 0}, false},
};
constexpr Lever one_phase_levers[] = {
    {", all 7 bits", converter_rule, false},
    {", all 7 bits, as multiplied", converter_rule, true},
};

// The levers of a tensor: a BFP4 one's rounding rules, a one-phase BFP8 one's 7-bit packing; none for a BFP8 tensor
// read whole.
std::span<const Lever> weight_levers(const Dsv41Weight &weight) {
    if (weight.device == dsv41_device_bfp4) {
        return bfp4_levers;
    }
    if (weight.significant == one_phase) {
        return one_phase_levers;
    }
    return {};
}

// The error of `weight`'s rows [first, first + count) packed by `lever` through F32.
PackError lever_error(const SafetensorsSet &checkpoint, const Dsv41Weight &weight, uint64_t first, uint64_t count,
                      const Lever &lever) {
    const ShippedRows rows = read_rows(checkpoint, weight.name, first, count);
    const ShippedMatrix &matrix = rows.matrix;
    const uint32_t bits = magnitude_bits(weight);
    std::vector<float> exact(matrix.columns);
    PackError result;
    for (size_t at = 0; at < matrix.rows * matrix.columns; at += bfp_section) {
        const size_t row = at / matrix.columns;
        const size_t k0 = at % matrix.columns;
        if (k0 == 0) {
            shipped_row_f32(matrix, row, 0, matrix.columns, exact.data());
        }
        uint8_t exponent = 0;
        uint8_t data[bfp_section];
        pack_shipped_section_rule(matrix, row, k0, bits, lever.rule, &exponent, data);
        if (lever.multiplied) {
            lofi_truncate_section(data);
        }
        result.error.add_section(exact.data() + k0, data, exponent, bits);
    }
    return result;
}

// How a tensor's datums are held: its format, and the bits they are packed to when fewer than the format's.
std::string held_as(const Dsv41Weight &weight, uint32_t significant) {
    const uint32_t bits = magnitude_bits(weight);
    const std::string format = "BFP" + std::to_string(bits + 1);
    return significant == bits ? format : format + "/" + std::to_string(significant);
}

// A layer tensor's class in the error table: tensor_class with a routed expert's index as "*".
std::string error_class(const Dsv41Weight &weight) {
    std::string name(tensor_class(weight.name));
    const std::string experts = "ffn.experts.";
    if (name.starts_with(experts)) {
        name.replace(experts.size(), name.find('.', experts.size()) - experts.size(), 1, '*');
    }
    return name;
}

// The index after "ffn.experts." of a routed expert's tensor.
bool expert_index(const Dsv41Weight &weight, uint32_t &expert) {
    const std::string marker = ".ffn.experts.";
    const size_t at = weight.name.find(marker);
    if (at == std::string::npos) {
        return false;
    }
    expert = uint32_t(std::stoul(weight.name.substr(at + marker.size())));
    return true;
}

struct ClassError {
    std::string name;
    std::string as; // held_as.
    PackError sum;
    double worst = 0.0; // The largest relative RMS of one tensor of the class.
};

void add_class_error(std::vector<ClassError> &classes, const std::string &name, const std::string &as,
                     const PackError &error) {
    auto found = std::find_if(classes.begin(), classes.end(), [&](const ClassError &c) { return c.name == name; });
    if (found == classes.end()) {
        classes.push_back({name, as, {}, 0.0});
        found = classes.end() - 1;
    }
    found->sum.error.merge(error.error);
    found->sum.verified += error.verified;
    found->worst = std::max(found->worst, error.error.relative_rms());
}

// An Engram table is sampled: `chunks` runs of `chunk_rows` rows spread evenly over it.
constexpr uint64_t engram_sample_chunks = 64;
constexpr uint64_t engram_sample_chunk_rows = 16384;

void usage() {
    std::fprintf(stderr,
                 "usage: tt-lab requant --dsv41 CHECKPOINT --inventory\n"
                 "       tt-lab requant --dsv41 CHECKPOINT --errors --layer L [--experts N] [--verify] [--levers]\n"
                 "       tt-lab requant --dsv41 CHECKPOINT --dump TENSOR FIRST_ROW ROWS OUT.f32\n"
                 "       tt-lab requant --dsv41 CHECKPOINT --shares OUT_DIR LAYER\n"
                 "       tt-lab requant --dsv41 CHECKPOINT --image-bias OUT_DIR LAYER\n"
                 "LAYER 40 to 42 are the drafter's stages, mtp.0 to mtp.2. --image-bias: a backbone layer's router\n"
                 "bias of an image's rows, L<LAYER>/tables/router_bias_vl.f32 alone; one that is there is held to\n"
                 "the checkpoint's values.\n");
}

// --shares: a layer's share files, with what they came to.
void write_shares(const SafetensorsSet &checkpoint, uint32_t layer, const std::string &directory) {
    const auto begin = std::chrono::steady_clock::now();
    uint64_t bytes = 0;
    for (const Dsv41ShareFile &file : dsv41_write_shares(checkpoint, layer, directory)) {
        bytes += file.bytes;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::printf("layer %u: %.2f GB of shares under %s, %.2f GB read, %.1f s\n", layer, gb(bytes), directory.c_str(),
                gb(checkpoint.bytes_read()), seconds);
}

// A decimal number of digits only that fits 64 bits.
bool parse_u64(const char *text, uint64_t &value) {
    if (!*text || std::strspn(text, "0123456789") != std::strlen(text)) {
        return false;
    }
    errno = 0;
    value = std::strtoull(text, nullptr, 10);
    return errno == 0;
}

// `values` as F32 to `path`.
void write_f32(const std::vector<float> &values, const char *path) {
    std::FILE *out = std::fopen(path, "wb");
    if (!out) {
        throw std::runtime_error(std::string("cannot open ") + path);
    }
    const bool written = std::fwrite(values.data(), 4, values.size(), out) == values.size();
    if (std::fclose(out) != 0 || !written) {
        throw std::runtime_error(std::string("cannot write ") + path);
    }
}

// The exact F32 values of `count` rows of `name` from `first`, to `path`.
void dump_rows(const SafetensorsSet &checkpoint, const std::string &name, uint64_t first, uint64_t count,
               const char *path) {
    write_f32(dsv41_shipped_rows(checkpoint, name, first, count), path);
}

} // namespace

std::vector<Dsv41Weight> dsv41_weights() {
    Weights w;
    w.add("embed.weight", "embedding", -1, st_bf16, {vocab, TT_DSV41_DIM}, dsv41_device_bf16, galaxy_chips);
    w.add("head.weight", "head", -1, st_bf16, {vocab, TT_DSV41_DIM}, dsv41_device_bf16, 1);
    w.add("norm.weight", "head", -1, st_bf16, {TT_DSV41_DIM}, dsv41_device_f32, galaxy_blocks);
    for (uint32_t layer = 0; layer < model_layers; ++layer) {
        add_block(w, "layers." + std::to_string(layer) + ".", int32_t(layer), TT_DSV41_EXPERTS, nullptr);
        add_layer_extras(w, layer);
    }
    const char *drafter = "drafter";
    for (uint32_t block = 0; block < drafter_blocks; ++block) {
        add_block(w, "mtp." + std::to_string(block) + ".", int32_t(block), drafter_experts, drafter);
    }
    const uint64_t dim = TT_DSV41_DIM;
    w.fp8("mtp.0.main_proj", drafter, 0, dim, 3 * dim, galaxy_blocks);
    w.add("mtp.0.main_norm.weight", drafter, 0, st_bf16, {dim}, dsv41_device_f32, galaxy_blocks);
    w.add("mtp.2.norm.weight", drafter, 2, st_bf16, {dim}, dsv41_device_f32, galaxy_blocks);
    w.add("mtp.2.markov_head.embed.weight", drafter, 2, st_bf16, {vocab, markov_rank}, dsv41_device_bf16, 1);
    w.add("mtp.2.markov_head.head.weight", drafter, 2, st_bf16, {vocab, markov_rank}, dsv41_device_bf16, 1);
    w.add("mtp.2.confidence_head.proj.weight", drafter, 2, st_bf16, {1, dim + markov_rank}, dsv41_device_bf16, 1);
    return std::move(w.list);
}

// The section of `row`'s 16 values from column `k0` in magnitudes of `bits` bits, rounded to `significant` of them
// by the converter's rule.
static void pack_section(const ShippedMatrix &matrix, size_t row, size_t k0, uint32_t bits, uint32_t significant,
                         uint8_t *exponent, uint8_t *data) {
    if (significant == bits) {
        pack_shipped_section(matrix, row, k0, bits, false, exponent, data);
        return;
    }
    const BfpRule rule = {converter_rule.exponents, converter_rule.ties_even, significant};
    pack_shipped_section_rule(matrix, row, k0, bits, rule, exponent, data);
}

void dsv41_pack_section(const Dsv41Weight &weight, const ShippedMatrix &matrix, size_t row, size_t k0,
                        uint8_t *exponent, uint8_t *data) {
    pack_section(matrix, row, k0, magnitude_bits(weight), weight.significant, exponent, data);
}

// dsv41_pack_rows; each section's error against its shipped values is added to `error` when there is one.
static Dsv41PackedRows pack_rows(const SafetensorsSet &checkpoint, const Dsv41Weight &weight, uint64_t first,
                                 uint64_t count, QuantError *error) {
    // An FP8 matrix is read in its 32-row scale blocks.
    const uint64_t stride = weight.dtype == st_f8_e4m3 && weight.rank == 2 ? 32 : 1;
    const uint64_t begin = first / stride * stride;
    const uint64_t total = weight.rank == 2 ? weight.shape[0] : 1;
    const uint64_t end = std::min((first + count + stride - 1) / stride * stride, total);
    if (first + count > total) {
        throw std::runtime_error(weight.name + " has no rows " + std::to_string(first) + " to " +
                                 std::to_string(first + count));
    }
    const ShippedRows read = read_rows(checkpoint, weight.name, begin, end - begin);
    const ShippedMatrix &matrix = read.matrix;
    const size_t section_bytes = bfp_section_bytes(magnitude_bits(weight));
    const size_t sections = matrix.columns / bfp_section;
    Dsv41PackedRows packed{count, matrix.columns, std::vector<uint8_t>(count * sections),
                           std::vector<uint8_t>(count * sections * section_bytes)};
    std::vector<float> exact(error ? matrix.columns : 0);
    for (size_t at = 0; at < count * sections; ++at) {
        const size_t row = first - begin + at / sections, k0 = at % sections * bfp_section;
        dsv41_pack_section(weight, matrix, row, k0, &packed.exponents[at], &packed.data[at * section_bytes]);
        if (error && k0 == 0) {
            shipped_row_f32(matrix, row, 0, matrix.columns, exact.data());
        }
        if (error) {
            error->add_section(exact.data() + k0, &packed.data[at * section_bytes], packed.exponents[at],
                               magnitude_bits(weight));
        }
    }
    return packed;
}

Dsv41PackedRows dsv41_pack_rows(const SafetensorsSet &checkpoint, const Dsv41Weight &weight, uint64_t first,
                                uint64_t count) {
    return pack_rows(checkpoint, weight, first, count, nullptr);
}

Dsv41PackedRows dsv41_pack_rows(const SafetensorsSet &checkpoint, const Dsv41Weight &weight, uint64_t first,
                                uint64_t count, QuantError &error) {
    return pack_rows(checkpoint, weight, first, count, &error);
}

std::string dsv41_block_prefix(uint32_t layer) {
    if (layer >= model_slots) {
        throw std::runtime_error("the release has no layer or drafter stage at layer slot " + std::to_string(layer));
    }
    return layer < model_layers ? "layers." + std::to_string(layer) + "."
                                : "mtp." + std::to_string(layer - model_layers) + ".";
}

uint32_t dsv41_layer_experts(uint32_t layer) {
    return layer < model_layers ? TT_DSV41_EXPERTS : drafter_experts;
}

uint32_t dsv41_layer_chip_experts(uint32_t layer) {
    return dsv41_layer_experts(layer) / galaxy_chips;
}

bool dsv41_ends_cycle(uint32_t layer) {
    return layer + 1u == model_layers || layer + 1u == model_slots;
}

Dsv41LayerRows dsv41_release_rows(const SafetensorsSet &checkpoint, const std::vector<Dsv41Weight> &weights,
                                  uint32_t layer) {
    const std::string prefix = dsv41_block_prefix(layer);
    std::map<std::string, const Dsv41Weight *, std::less<>> held;
    for (const Dsv41Weight &weight : weights) {
        const bool packed = weight.device == dsv41_device_bfp8 || weight.device == dsv41_device_bfp4;
        if (packed && weight.name.starts_with(prefix)) {
            held.emplace(weight.name.substr(prefix.size()), &weight);
        }
    }
    if (held.empty()) {
        throw std::runtime_error("dsv41_weights names no packed tensor under " + prefix);
    }
    return [&checkpoint, held](const char *tensor, uint64_t first, uint64_t count) {
        const auto found = held.find(std::string_view(tensor));
        return found == held.end() ? Dsv41PackedRows{} : dsv41_pack_rows(checkpoint, *found->second, first, count);
    };
}

namespace {

// A tile of a column job: its 16 output columns' weights, `rows` rows of a tensor from row `first` (the tile's first
// columns; the rest zeros) times 2^shift. No tensor: a tile of zeros.
struct JobTile {
    const char *tensor;
    uint64_t first;
    uint32_t rows;
    int32_t shift;
    bool optional; // Only some layers ship the tensor.
};

constexpr uint32_t tile_rows = TT_MVMUL_TILE_DIM;
constexpr uint32_t job_rows = TT_DSV41_SHARED_TILES * tile_rows;
constexpr JobTile no_tile = {nullptr, 0, 0, 0, false};

constexpr JobTile whole_tile(const char *tensor, uint64_t first, bool optional = false) {
    return {tensor, first, tile_rows, 0, optional};
}

// A q_a/kv job's tile (dsv41.h): place p's q_a columns, the kv's, the compressor's kv and
// gate; the q_a job with a tile to spare makes the place's index heads' weights there with the indexer's 1 / 64
// (128^-0.5 a head's dim, 32^-0.5 its heads) in their exponents.
JobTile qkv_tile(uint32_t place, uint32_t job, uint32_t tile) {
    constexpr int32_t index_scale = -6;
    static_assert(TT_DSV41_INDEX_DIM * TT_DSV41_INDEX_HEADS == 1u << (2 * -index_scale));
    const uint64_t at = uint64_t(job) * job_rows + tile * tile_rows;
    if (job < TT_DSV41_QKV_Q_A_JOBS && tile < dsv41_qkv_chunks(job)) {
        return whole_tile("attn.wq_a.weight", uint64_t(place) * TT_DSV41_Q_A_CHUNKS * tile_rows + at);
    }
    if (job == TT_DSV41_INDEX_W_JOB && tile == TT_DSV41_INDEX_W_TILE) {
        return {"attn.indexer.weights_proj.weight", uint64_t(place) * TT_DSV41_INDEX_CHIP_HEADS,
                TT_DSV41_INDEX_CHIP_HEADS, index_scale, true};
    }
    if (job < TT_DSV41_QKV_Q_A_JOBS) {
        return no_tile;
    }
    const uint64_t kv = uint64_t(place) * TT_DSV41_KV_CHUNKS * tile_rows + tile * tile_rows;
    if (job == TT_DSV41_QKV_Q_A_JOBS) {
        return whole_tile("attn.wkv.weight", kv);
    }
    if (job == dsv41_qkv_compress_job(0)) {
        return whole_tile("attn.compressor.wkv.weight", kv, true);
    }
    if (job == dsv41_qkv_compress_job(1)) {
        return whole_tile("attn.compressor.wgate.weight", kv, true);
    }
    throw std::runtime_error("no q_a/kv job " + std::to_string(job));
}

// Tile `tile` of job `job` of column role `role` at place `place`: the place's slice of the role's output in jobs
// of 64 columns. A q_b job is a head of the place's group's 64 columns, an index q job (past q_b's) a dim chunk of
// the place's index heads, a head a tile; a gate/up job 32 hidden columns' w1 then w3.
JobTile job_tile(uint32_t role, uint32_t place, uint32_t job, uint32_t tile) {
    const uint64_t at = uint64_t(job) * job_rows + tile * tile_rows;
    if (role == TT_DSV41_SHARED_QKV) {
        return qkv_tile(place, job, tile);
    }
    if (role == TT_DSV41_SHARED_Q_B && job < TT_DSV41_Q_B_JOBS) {
        return whole_tile("attn.wq_b.weight", uint64_t(place) * TT_DSV41_GROUP_HEADS * TT_DSV41_HEAD_DIM + at);
    }
    if (role == TT_DSV41_SHARED_Q_B && job < TT_DSV41_Q_B_ROLE_JOBS) {
        const uint64_t head = uint64_t(place) * TT_DSV41_INDEX_CHIP_HEADS + tile;
        return whole_tile("attn.indexer.wq_b.weight", head * TT_DSV41_INDEX_DIM + (job - TT_DSV41_Q_B_JOBS) * tile_rows,
                          true);
    }
    if (role == TT_DSV41_SHARED_WO_A && job < TT_DSV41_WO_A_JOBS) {
        return whole_tile("attn.wo_a.weight", uint64_t(place) * TT_DSV41_O_RANK + at);
    }
    if (role == TT_DSV41_SHARED_WO_B && job < TT_DSV41_WO_B_JOBS) {
        return whole_tile("attn.wo_b.weight", uint64_t(place) * TT_DSV41_SLICE + at);
    }
    if (role == TT_DSV41_SHARED_GATE_UP && job < TT_DSV41_SHARED_GATE_UP_JOBS) {
        const uint64_t hidden = uint64_t(place) * (TT_DSV41_EXPERT_INTER / TT_DSV41_BLOCK_CHIPS) +
                                job * TT_DSV41_SHARED_HIDDEN + tile % TT_DSV41_SHARED_CHUNKS * tile_rows;
        return whole_tile(
            tile < TT_DSV41_SHARED_CHUNKS ? "ffn.shared_experts.w1.weight" : "ffn.shared_experts.w3.weight", hidden);
    }
    if (role == TT_DSV41_SHARED_DOWN && job < TT_DSV41_SHARED_DOWN_JOBS) {
        return whole_tile("ffn.shared_experts.w2.weight", uint64_t(place) * TT_DSV41_SLICE + at);
    }
    if (role == TT_DSV41_SHARED_WKV && job < TT_DSV41_WKV_JOBS) {
        // An output (a stream's key, then the value) is the place's slice in turn: its jobs of 64 columns.
        constexpr uint32_t output_jobs = TT_DSV41_SLICE / job_rows;
        static_assert(TT_DSV41_WKV_JOBS == (TT_DSV41_MHC_STREAMS + 1u) * output_jobs);
        return whole_tile("engram.wkv.weight", uint64_t(job / output_jobs) * TT_DSV41_DIM +
                                                   uint64_t(place) * TT_DSV41_SLICE + job % output_jobs * job_rows +
                                                   tile * tile_rows);
    }
    throw std::runtime_error("no job " + std::to_string(job) + " of column role " + std::to_string(role));
}

uint8_t shifted_exponent(uint8_t exponent, int32_t shift, const uint8_t *datums, const char *tensor) {
    const bool zeros = std::all_of(datums, datums + bfp_section, [](uint8_t d) { return (d & 0x7fu) == 0; });
    if (!shift || zeros) {
        return exponent;
    }
    const int32_t shifted = int32_t(exponent) + shift;
    if (shifted < 1 || shifted > 254) {
        throw std::runtime_error(std::string(tensor) + ": a section's exponent leaves BFP8's range when scaled");
    }
    return uint8_t(shifted);
}

// A column role's K chunks: its layer sections' (dsv41_shared_role_k), or Engram's wkv's, whose sections lie apart
// from the layers' (dsv41_engram_wkv_dram).
constexpr uint32_t job_k_chunks(uint32_t role) {
    return role == TT_DSV41_SHARED_WKV ? TT_DSV41_ENGRAM_K_TILES : dsv41_shared_role_k(role);
}

// A column job's K: its K chunks, a weight section's of them, and the tensor column its K chunk `chunk` starts at.
struct JobK {
    uint32_t chunks;
    uint32_t section;
    std::function<uint64_t(uint32_t chunk)> column;
};

JobK role_k(uint32_t role) {
    const uint32_t k_chunks = job_k_chunks(role);
    return {k_chunks, k_chunks ? dsv41_shared_section_chunks(k_chunks) : 0u,
            [role](uint32_t chunk) { return dsv41_job_column(role, chunk); }};
}

// The sections of a job over `k`, zeros.
std::vector<uint8_t> job_sections(const JobK &k) {
    return std::vector<uint8_t>(size_t(k.chunks / k.section) * dsv41_shared_w_section_bytes(k.section));
}

// `packed` (a tile's rows over the job's K `k`) into tile `t` of every K chunk of the job's sections `w`.
void place_tile(std::vector<uint8_t> &w, const JobK &k, uint32_t t, const JobTile &tile,
                const Dsv41PackedRows &packed) {
    const uint32_t k_chunks = k.chunks;
    const uint32_t section = k.section;
    const uint32_t section_bytes = dsv41_shared_w_section_bytes(section);
    const uint32_t exponents = section * TT_DSV41_SHARED_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES;
    if (packed.rows != tile.rows || packed.columns != uint64_t(k_chunks) * bfp_section ||
        packed.data.size() != packed.rows * packed.columns) {
        throw std::runtime_error(std::string(tile.tensor) + ": its rows are not a BFP8 tile's over the job's K");
    }
    for (uint32_t at = 0; at < k_chunks * tile.rows; ++at) {
        const uint32_t chunk = at / tile.rows;
        const uint32_t row = at % tile.rows;
        const uint64_t from = row * (packed.columns / bfp_section) + k.column(chunk) / bfp_section;
        const uint8_t *datums = &packed.data[from * bfp_section];
        uint8_t *bytes = w.data() + size_t(chunk / section) * section_bytes;
        const uint32_t bank = chunk % section * TT_DSV41_SHARED_TILES + t;
        bytes[bank * TT_MVMUL_BFP8_TILE_EXP_BYTES + row] =
            shifted_exponent(packed.exponents[from], tile.shift, datums, tile.tensor);
        std::memcpy(bytes + exponents + bank * TT_MVMUL_BFP8_TILE_DATUM_BYTES + row * bfp_section, datums, bfp_section);
    }
}

} // namespace

std::vector<uint8_t> dsv41_expert_strip(const Dsv41LayerRows &rows, uint32_t expert, const char *matrix,
                                        uint32_t strip) {
    constexpr uint64_t exponents = TT_MVMUL_BFP4_TILE_EXP_BYTES;
    constexpr uint64_t datums = bfp_section / 2;
    static_assert(exponents == tile_rows && TT_MVMUL_BFP4_TILE_DATUM_BYTES == tile_rows * datums);
    const std::string tensor = "ffn.experts." + std::to_string(expert) + "." + matrix + ".weight";
    const Dsv41PackedRows packed = rows(tensor.c_str(), uint64_t(strip) * tile_rows, tile_rows);
    const uint64_t k_tiles = packed.columns / bfp_section;
    if (packed.rows != tile_rows || !k_tiles || packed.data.size() != packed.rows * k_tiles * datums) {
        throw std::runtime_error(tensor + ": no BFP4 rows of strip " + std::to_string(strip));
    }
    const uint64_t section_tiles = TT_STRIP_SECTION_K_TILES(k_tiles);
    std::vector<uint8_t> out(k_tiles * TT_MVMUL_BFP4_TILE_BYTES);
    for (uint64_t at = 0; at < k_tiles * tile_rows; ++at) {
        const uint64_t k = at / tile_rows;
        const uint64_t row = at % tile_rows;
        const uint64_t from = row * k_tiles + k;
        uint8_t *section = out.data() + k / section_tiles * section_tiles * TT_MVMUL_BFP4_TILE_BYTES;
        const uint64_t tile = k % section_tiles;
        section[tile * exponents + row] = packed.exponents[from];
        std::memcpy(section + section_tiles * exponents + tile * TT_MVMUL_BFP4_TILE_DATUM_BYTES + row * datums,
                    &packed.data[from * datums], datums);
    }
    return out;
}

uint64_t dsv41_job_column(uint32_t role, uint32_t chunk) {
    if (role == TT_DSV41_SHARED_WO_A) {
        return uint64_t(chunk % TT_DSV41_GROUP_HEADS) * TT_DSV41_HEAD_DIM + chunk / TT_DSV41_GROUP_HEADS * bfp_section;
    }
    return uint64_t(chunk) * bfp_section;
}

std::vector<uint8_t> dsv41_job_sections(const Dsv41LayerRows &rows, uint32_t place, uint32_t role, uint32_t job) {
    const JobK k = role_k(role);
    if (!k.chunks || place >= TT_DSV41_BLOCK_CHIPS) {
        throw std::runtime_error("no place " + std::to_string(place) + " of column role " + std::to_string(role));
    }
    std::vector<uint8_t> w = job_sections(k);
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        const JobTile tile = job_tile(role, place, job, t);
        const Dsv41PackedRows packed = tile.tensor ? rows(tile.tensor, tile.first, tile.rows) : Dsv41PackedRows{};
        if (!tile.tensor || (tile.optional && !packed.rows)) {
            continue;
        }
        place_tile(w, k, t, tile, packed);
    }
    return w;
}

namespace {

constexpr uint64_t ring_columns = uint64_t(TT_DSV41_DRAFT_STAGES) * TT_DSV41_DIM;

// The ring matrix's column its K chunk `chunk` starts at: dsv41_means_k's inverse, the K a stage's means after
// another, a part TT_DSV41_MEANS_PART_COLUMNS columns of each place.
constexpr uint64_t ring_column(uint32_t chunk) {
    const uint32_t k = chunk * TT_MVMUL_TILE_DIM;
    const uint32_t part = k % TT_DSV41_DIM / (TT_DSV41_BLOCK_CHIPS * TT_DSV41_MEANS_PART_COLUMNS);
    const uint32_t place = k / TT_DSV41_MEANS_PART_COLUMNS % TT_DSV41_BLOCK_CHIPS;
    return uint64_t(k / TT_DSV41_DIM) * TT_DSV41_DIM + place * TT_DSV41_SLICE + part * TT_DSV41_MEANS_PART_COLUMNS +
           k % TT_DSV41_MEANS_PART_COLUMNS;
}
static_assert(ring_column(dsv41_means_k(1u, 2u, 304u) / TT_MVMUL_TILE_DIM) ==
                  TT_DSV41_DIM + 2u * TT_DSV41_SLICE + 304u &&
              ring_column(dsv41_means_k(2u, 7u, 624u) / TT_MVMUL_TILE_DIM) + TT_MVMUL_TILE_DIM == ring_columns &&
              ring_column(0u) == 0u && TT_DSV41_MEANS_PART_COLUMNS % TT_MVMUL_TILE_DIM == 0u);

} // namespace

std::vector<uint8_t> dsv41_ring_sections(const std::vector<float> &matrix, uint32_t place) {
    if (matrix.size() != TT_DSV41_HEAD_DIM * ring_columns || place >= TT_DSV41_BLOCK_CHIPS) {
        throw std::runtime_error("a ring matrix is " + std::to_string(TT_DSV41_HEAD_DIM) + " rows of " +
                                 std::to_string(ring_columns) + " values and a place is below " +
                                 std::to_string(TT_DSV41_BLOCK_CHIPS));
    }
    constexpr const char *name = "the ring matrix";
    const JobK k{uint32_t(ring_columns / bfp_section), TT_DSV41_ENGRAM_ROW_CHUNKS, ring_column};
    const ShippedMatrix shipped{
        shipped_f32, (const uint8_t *)matrix.data(), nullptr, TT_DSV41_HEAD_DIM, ring_columns, name, 0};
    std::vector<uint8_t> w = job_sections(k);
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        const JobTile tile = whole_tile(name, uint64_t(place) * job_rows + t * tile_rows);
        Dsv41PackedRows packed{tile.rows, ring_columns, std::vector<uint8_t>(size_t(tile.rows) * k.chunks),
                               std::vector<uint8_t>(tile.rows * ring_columns)};
        for (size_t at = 0; at < packed.exponents.size(); ++at) {
            pack_section(shipped, tile.first + at / k.chunks, at % k.chunks * bfp_section, bfp8_magnitude_bits,
                         one_phase, &packed.exponents[at], &packed.data[at * bfp_section]);
        }
        place_tile(w, k, t, tile, packed);
    }
    return w;
}

namespace {

using ShareRecord = Dsv41ShareRecord;

// Whether a share file's bytes go to disk or are only hashed.
enum class ShareTo {
    disk,
    hash
};

// A file's bytes' count and SHA-256, written through a temporary when `to` is the disk.
struct ShareOutput {
    std::filesystem::path path;
    std::FILE *file = nullptr;
    Sha256 sha;
    uint64_t bytes = 0;

    ShareOutput(const std::filesystem::path &at, ShareTo to) : path(at) {
        if (to == ShareTo::hash) {
            return;
        }
        file = std::fopen(temporary().c_str(), "wb");
        if (!file) {
            throw std::runtime_error("cannot write " + temporary().string() + ": " + std::strerror(errno));
        }
    }
    ShareOutput(const ShareOutput &) = delete;
    ShareOutput &operator=(const ShareOutput &) = delete;
    ~ShareOutput() {
        if (file) {
            std::fclose(file);
        }
    }

    std::filesystem::path temporary() const {
        return path.string() + ".tmp";
    }

    void write(const void *data, size_t size) {
        if (file && size && std::fwrite(data, 1, size, file) != size) {
            throw std::runtime_error("cannot write " + temporary().string() + ": " + std::strerror(errno));
        }
        sha.add(data, size);
        bytes += size;
    }

    void pad_to(uint64_t offset) {
        const std::vector<uint8_t> zeros(offset - bytes);
        write(zeros.data(), zeros.size());
    }

    Dsv41ShareFile close() {
        if (!file) {
            return {path.filename().string(), bytes, sha.finish()};
        }
        const int failed = std::fclose(file);
        file = nullptr;
        if (failed) {
            throw std::runtime_error("cannot write " + temporary().string() + ": " + std::strerror(errno));
        }
        std::filesystem::rename(temporary(), path);
        return {path.filename().string(), bytes, sha.finish()};
    }
};

uint64_t ttq_aligned(uint64_t offset) {
    return (offset + ttq_payload_alignment - 1) / ttq_payload_alignment * ttq_payload_alignment;
}

// `records` as a .ttq at `path`, written or only hashed.
Dsv41ShareFile write_share_file(const std::filesystem::path &path, const std::vector<ShareRecord> &records,
                                ShareTo to) {
    TtqHeader header{};
    std::memcpy(header.magic, "TTLBQNT1", sizeof(header.magic));
    header.version = 1;
    header.model = ttq_model_dsv41;
    header.tensor_count = uint32_t(records.size());
    header.directory_offset = sizeof(TtqHeader);
    header.data_offset = ttq_aligned(sizeof(TtqHeader) + records.size() * sizeof(TtqRecord));
    header.layer_count = model_layers;
    header.expert_count = TT_DSV41_EXPERTS;
    header.dim = TT_DSV41_DIM;
    header.vocab = uint32_t(vocab);
    std::vector<TtqRecord> directory(records.size());
    uint64_t offset = header.data_offset;
    for (size_t i = 0; i < records.size(); ++i) {
        if (records[i].name.size() >= ttq_name_bytes) {
            throw std::runtime_error("share record name too long: " + records[i].name);
        }
        std::memcpy(directory[i].name, records[i].name.data(), records[i].name.size());
        directory[i].format = records[i].format;
        directory[i].rank = 2;
        directory[i].shape[0] = records[i].count;
        directory[i].shape[1] = records[i].bytes;
        directory[i].offset = offset;
        directory[i].size = records[i].count * records[i].bytes;
        offset = ttq_aligned(offset + directory[i].size);
    }
    ShareOutput out(path, to);
    out.write(&header, sizeof(header));
    out.write(directory.data(), directory.size() * sizeof(TtqRecord));
    for (size_t at = 0; at < records.size(); ++at) {
        out.pad_to(directory[at].offset);
        for (uint64_t i = 0; i < records[at].count; ++i) {
            const std::vector<uint8_t> part = records[at].part(i);
            if (part.size() != records[at].bytes) {
                throw std::runtime_error(records[at].name + ": a part is not its record's size");
            }
            out.write(part.data(), part.size());
        }
    }
    return out.close();
}

// An expert's matrices in Dsv41ShareStrips' order: gate, up, down.
struct ShareMatrix {
    const char *name;
    uint32_t strips;
    uint32_t bytes;
};
constexpr ShareMatrix share_matrices[] = {
    {"w1", TT_DSV41_HIDDEN_CHUNKS, TT_DSV41_GATE_UP_STRIP_BYTES},
    {"w3", TT_DSV41_HIDDEN_CHUNKS, TT_DSV41_GATE_UP_STRIP_BYTES},
    {"w2", TT_DSV41_DOWN_STRIPS, TT_DSV41_DOWN_STRIP_BYTES},
};

// Chip `chip`'s routed experts' records: each expert's gate, up and down strips.
std::vector<ShareRecord> expert_records(const Dsv41ShareStrips &strips, uint32_t layer, uint32_t chip) {
    const uint32_t chip_experts = dsv41_layer_chip_experts(layer);
    std::vector<ShareRecord> records;
    for (uint32_t at = 0; at < chip_experts * std::size(share_matrices); ++at) {
        const uint32_t expert = chip * chip_experts + at / uint32_t(std::size(share_matrices));
        const uint32_t m = at % uint32_t(std::size(share_matrices));
        records.push_back({dsv41_strips_record(layer, expert, share_matrices[m].name), ttq_format_dsv41_strips,
                           share_matrices[m].strips, share_matrices[m].bytes,
                           [strips, expert, m](uint64_t s) { return strips(expert, m, uint32_t(s)); }});
    }
    return records;
}

// The layer's strips from its rows.
Dsv41ShareStrips release_strips(const Dsv41LayerRows &rows) {
    return [rows](uint32_t expert, uint32_t matrix, uint32_t strip) {
        return dsv41_expert_strip(rows, expert, share_matrices[matrix].name, strip);
    };
}

// The column roles' names in a record and their jobs a place, in their chain's order.
struct ShareRole {
    const char *name;
    uint32_t role;
    uint32_t jobs;
};
constexpr ShareRole share_roles[] = {
    {"qkv", TT_DSV41_SHARED_QKV, TT_DSV41_QKV_JOBS},
    {"q_b", TT_DSV41_SHARED_Q_B, TT_DSV41_Q_B_ROLE_JOBS},
    {"wo_a", TT_DSV41_SHARED_WO_A, TT_DSV41_WO_A_JOBS},
    {"wo_b", TT_DSV41_SHARED_WO_B, TT_DSV41_WO_B_JOBS},
    {"gate_up", TT_DSV41_SHARED_GATE_UP, TT_DSV41_SHARED_GATE_UP_JOBS},
    {"down", TT_DSV41_SHARED_DOWN, TT_DSV41_SHARED_DOWN_JOBS},
};

// Place `place`'s column jobs' records, a role's jobs in turn.
std::vector<ShareRecord> section_records(const Dsv41ShareSections &sections, uint32_t layer, uint32_t place) {
    std::vector<ShareRecord> records;
    for (const ShareRole &r : share_roles) {
        const uint64_t bytes = uint64_t(dsv41_shared_role_sections(r.role)) *
                               dsv41_shared_w_section_bytes(dsv41_shared_section_chunks(dsv41_shared_role_k(r.role)));
        for (uint32_t job = 0; job < r.jobs; ++job) {
            records.push_back({dsv41_sections_record(layer, place, r.role, job), ttq_format_dsv41_sections, 1, bytes,
                               [sections, role = r.role, job](uint64_t) { return sections(role, job); }});
        }
    }
    return records;
}

std::filesystem::path layer_directory(const std::string &directory, uint32_t layer) {
    return std::filesystem::path(directory) / ("L" + std::to_string(layer));
}

} // namespace

bool dsv41_ships_compressor(uint32_t layer) {
    return compress_layer(layer);
}

bool dsv41_ships_indexer(uint32_t layer) {
    return index_layer(layer);
}

std::string dsv41_experts_path(const std::string &directory, uint32_t layer, uint32_t chip) {
    return (layer_directory(directory, layer) / ("chip" + std::to_string(chip) + ".experts.ttq")).string();
}

std::string dsv41_sections_path(const std::string &directory, uint32_t layer, uint32_t place) {
    return (layer_directory(directory, layer) / ("place" + std::to_string(place) + ".sections.ttq")).string();
}

std::string dsv41_strips_record(uint32_t layer, uint32_t expert, const char *matrix) {
    return "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + matrix;
}

std::string dsv41_sections_record(uint32_t layer, uint32_t place, uint32_t role, uint32_t job) {
    const auto found = std::find_if(std::begin(share_roles), std::end(share_roles),
                                    [&](const ShareRole &r) { return r.role == role; });
    if (found == std::end(share_roles) || job >= found->jobs) {
        throw std::runtime_error("no job " + std::to_string(job) + " of column role " + std::to_string(role));
    }
    return "layers." + std::to_string(layer) + ".place." + std::to_string(place) + "." + found->name + "." +
           std::to_string(job);
}

Dsv41ShareFile dsv41_write_experts(const Dsv41LayerRows &rows, const std::string &directory, uint32_t layer,
                                   uint32_t chip) {
    std::filesystem::create_directories(layer_directory(directory, layer));
    return write_share_file(dsv41_experts_path(directory, layer, chip),
                            expert_records(release_strips(rows), layer, chip), ShareTo::disk);
}

Dsv41ShareFile dsv41_write_sections(const Dsv41LayerRows &rows, const std::string &directory, uint32_t layer,
                                    uint32_t place) {
    std::filesystem::create_directories(layer_directory(directory, layer));
    const Dsv41ShareSections sections = [rows, place](uint32_t role, uint32_t job) {
        return dsv41_job_sections(rows, place, role, job);
    };
    return write_share_file(dsv41_sections_path(directory, layer, place), section_records(sections, layer, place),
                            ShareTo::disk);
}

Dsv41ShareFile dsv41_hash_experts(const Dsv41ShareStrips &strips, uint32_t layer, uint32_t chip) {
    return write_share_file(dsv41_experts_path("", layer, chip), expert_records(strips, layer, chip), ShareTo::hash);
}

Dsv41ShareFile dsv41_hash_sections(const Dsv41ShareSections &sections, uint32_t layer, uint32_t place) {
    return write_share_file(dsv41_sections_path("", layer, place), section_records(sections, layer, place),
                            ShareTo::hash);
}

namespace {

// A share file's directory, the stream left after it. A stream that did not open or read says so with the system's
// words, apart from a file whose header is not a share file's.
std::vector<TtqRecord> read_share_directory(std::ifstream &in, const std::string &path) {
    if (!in.is_open()) {
        throw std::runtime_error("cannot open the share file " + path + ": " + std::strerror(errno));
    }
    TtqHeader header{};
    in.read((char *)&header, sizeof(header));
    if (!in) {
        throw std::runtime_error("cannot read the share file " + path + "'s header: " + std::strerror(errno));
    }
    if (std::memcmp(header.magic, "TTLBQNT1", sizeof(header.magic)) || header.model != ttq_model_dsv41 ||
        header.directory_offset != sizeof(TtqHeader)) {
        throw std::runtime_error(path + " is not a share file");
    }
    std::vector<TtqRecord> directory(header.tensor_count);
    in.read((char *)directory.data(), std::streamsize(directory.size() * sizeof(TtqRecord)));
    if (!in) {
        throw std::runtime_error("cannot read the share file " + path + "'s directory: " + std::strerror(errno));
    }
    return directory;
}

} // namespace

std::vector<uint8_t> dsv41_read_parts(const std::string &path, const std::string &record, uint64_t part,
                                      uint64_t parts) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<TtqRecord> directory = read_share_directory(in, path);
    const auto found = std::find_if(directory.begin(), directory.end(), [&](const TtqRecord &r) {
        return record.size() < ttq_name_bytes && std::strncmp(r.name, record.c_str(), ttq_name_bytes) == 0;
    });
    if (found == directory.end() || part + parts > found->shape[0]) {
        throw std::runtime_error(path + " has no part " + std::to_string(part + parts - 1) + " of " + record);
    }
    std::vector<uint8_t> bytes(parts * found->shape[1]);
    in.seekg(std::streamoff(found->offset + part * found->shape[1]));
    in.read((char *)bytes.data(), std::streamsize(bytes.size()));
    if (!in) {
        throw std::runtime_error(path + " ends inside " + record);
    }
    return bytes;
}

std::vector<uint8_t> dsv41_read_share(const std::string &path, const std::string &record, uint64_t part) {
    return dsv41_read_parts(path, record, part, 1);
}

std::vector<Dsv41ShareRecord> dsv41_share_records(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<Dsv41ShareRecord> records;
    for (const TtqRecord &r : read_share_directory(in, path)) {
        const std::string name(r.name, strnlen(r.name, ttq_name_bytes));
        records.push_back({name, r.format, r.shape[0], r.shape[1],
                           [path, name](uint64_t part) { return dsv41_read_share(path, name, part); }});
    }
    return records;
}

std::vector<Dsv41ShareSpan> dsv41_share_spans(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<Dsv41ShareSpan> spans;
    for (const TtqRecord &r : read_share_directory(in, path)) {
        spans.push_back({std::string(r.name, strnlen(r.name, ttq_name_bytes)), r.offset, r.shape[0], r.shape[1]});
    }
    return spans;
}

Dsv41ShareFile dsv41_hash_share(const std::string &name, const std::vector<Dsv41ShareRecord> &records) {
    return write_share_file(name, records, ShareTo::hash);
}

std::vector<Dsv41ShareFile> dsv41_read_manifest(const std::string &directory, uint32_t layer) {
    return dsv41_read_set(layer_directory(directory, layer).string(), galaxy_chips + TT_DSV41_BLOCK_CHIPS);
}

std::vector<Dsv41ShareFile> dsv41_read_set(const std::string &directory, size_t count) {
    const std::filesystem::path path = std::filesystem::path(directory) / "manifest.txt";
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("no manifest " + path.string() + ": its share files are not written");
    }
    std::vector<Dsv41ShareFile> files;
    std::string hex;
    Dsv41ShareFile file;
    while (in >> hex >> file.bytes >> file.name) {
        if (hex.size() != 2 * file.digest.size() || hex.find_first_not_of("0123456789abcdef") != hex.npos) {
            throw std::runtime_error("malformed manifest " + path.string());
        }
        for (size_t i = 0; i < file.digest.size(); ++i) {
            file.digest[i] = uint8_t(std::stoul(hex.substr(2 * i, 2), nullptr, 16));
        }
        files.push_back(file);
    }
    if (!in.eof() || files.size() != count) {
        throw std::runtime_error("malformed manifest " + path.string());
    }
    return files;
}

namespace {

// Writes a set's manifest, the last of its files.
void write_manifest(const std::filesystem::path &directory, const std::vector<Dsv41ShareFile> &files) {
    ShareOutput manifest(directory / "manifest.txt", ShareTo::disk);
    for (const Dsv41ShareFile &file : files) {
        const std::string line = Sha256::hex(file.digest) + " " + std::to_string(file.bytes) + " " + file.name + "\n";
        manifest.write(line.data(), line.size());
    }
    manifest.close();
}

} // namespace

std::vector<Dsv41ShareFile> dsv41_write_set(const std::string &directory, const std::vector<Dsv41SetFile> &files) {
    const std::filesystem::path out(directory);
    if (std::filesystem::exists(out / "manifest.txt")) {
        return dsv41_read_set(directory, files.size());
    }
    std::filesystem::create_directories(out);
    std::vector<Dsv41ShareFile> written;
    for (const Dsv41SetFile &file : files) {
        written.push_back(write_share_file(out / file.name, file.records, ShareTo::disk));
    }
    write_manifest(out, written);
    return written;
}

std::vector<Dsv41ShareFile> dsv41_write_shares(const SafetensorsSet &checkpoint, uint32_t layer,
                                               const std::string &directory) {
    const std::filesystem::path out = layer_directory(directory, layer);
    if (std::filesystem::exists(out / "manifest.txt")) {
        return dsv41_read_manifest(directory, layer);
    }
    const std::vector<Dsv41Weight> weights = dsv41_weights();
    const Dsv41LayerRows rows = dsv41_release_rows(checkpoint, weights, layer);
    std::vector<Dsv41ShareFile> files;
    for (uint32_t chip = 0; chip < galaxy_chips; ++chip) {
        files.push_back(dsv41_write_experts(rows, directory, layer, chip));
    }
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        files.push_back(dsv41_write_sections(rows, directory, layer, place));
    }
    write_manifest(out, files);
    return files;
}

std::string dsv41_image_bias_path(const std::string &directory, uint32_t layer) {
    return (layer_directory(directory, layer) / "tables" / "router_bias_vl.f32").string();
}

bool dsv41_write_image_bias(const SafetensorsSet &checkpoint, uint32_t layer, const std::string &directory) {
    if (layer >= model_layers) {
        throw std::invalid_argument("layer " + std::to_string(layer) + " is none of the backbone's " +
                                    std::to_string(model_layers) + ": no image's row runs a drafter's stage");
    }
    const std::string name = "layers." + std::to_string(layer) + ".ffn.gate.bias_vl";
    const std::vector<float> values = dsv41_shipped_rows(checkpoint, name, 0, 1);
    if (values.size() != TT_DSV41_EXPERTS) {
        throw std::runtime_error(name + " holds " + std::to_string(values.size()) + " values, not the " +
                                 std::to_string(TT_DSV41_EXPERTS) + " experts'");
    }
    const std::string path = dsv41_image_bias_path(directory, layer);
    if (!std::filesystem::exists(path)) {
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        write_f32(values, path.c_str());
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> held((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (held.size() != values.size() * 4u || std::memcmp(held.data(), values.data(), held.size()) != 0) {
        throw std::runtime_error(path + " is there and does not hold the checkpoint's " + name);
    }
    return false;
}

uint64_t dsv41_weight_values(const Dsv41Weight &weight) {
    if (weight.device == dsv41_device_folded || weight.device == dsv41_device_not_run) {
        return 0;
    }
    uint64_t values = weight.dtype == st_i8 ? 2 : 1;
    for (uint32_t i = 0; i < weight.rank; ++i) {
        values *= weight.shape[i];
    }
    return values;
}

uint64_t dsv41_device_bytes(const Dsv41Weight &weight) {
    const uint64_t values = dsv41_weight_values(weight);
    switch (weight.device) {
        case dsv41_device_bfp4:
            return values / bfp_section * (1 + bfp_section_bytes(bfp4_magnitude_bits));
        case dsv41_device_bfp8:
            return values / bfp_section * (1 + bfp_section_bytes(bfp8_magnitude_bits));
        case dsv41_device_bf16:
            return values * 2;
        case dsv41_device_f32:
            return values * 4;
        case dsv41_device_folded:
        case dsv41_device_not_run:
            return 0;
    }
    throw std::runtime_error("unknown device format of " + weight.name);
}

void dsv41_print_inventory(const SafetensorsSet &checkpoint, std::FILE *out) {
    struct Row {
        const char *group;
        uint64_t tensors = 0;
        uint64_t shipped = 0;
        uint64_t device = 0;
        uint64_t placed = 0;
    };
    std::vector<Row> rows;
    const auto row = [&](const char *group) -> Row & {
        const auto found =
            std::find_if(rows.begin(), rows.end(), [&](const Row &r) { return std::string_view(r.group) == group; });
        if (found != rows.end()) {
            return *found;
        }
        rows.push_back({group});
        return rows.back();
    };

    const std::vector<Dsv41Weight> weights = dsv41_weights();
    std::vector<std::string_view> names;
    for (const Dsv41Weight &weight : weights) {
        const SafetensorsTensor &tensor = checkpoint.require(weight.name, weight.dtype, {weight.shape, weight.rank});
        Row &r = row(weight.group);
        ++r.tensors;
        r.shipped += tensor.bytes;
        r.device += dsv41_device_bytes(weight);
        r.placed += dsv41_device_bytes(weight) * weight.copies;
        names.push_back(weight.name);
    }
    std::sort(names.begin(), names.end());
    if (std::adjacent_find(names.begin(), names.end()) != names.end()) {
        throw std::runtime_error("dsv41_weights names a tensor twice");
    }
    for (const SafetensorsTensor &tensor : checkpoint.tensors()) {
        if (std::binary_search(names.begin(), names.end(), std::string_view(tensor.name))) {
            continue;
        }
        if (!not_run(tensor.name)) {
            throw std::runtime_error("checkpoint tensor " + tensor.name + " is not one this loader knows");
        }
        Row &r = row(not_run_group);
        ++r.tensors;
        r.shipped += tensor.bytes;
    }

    Row total{"total"};
    std::fprintf(out, "%-26s %8s %12s %12s %12s\n", "group", "tensors", "shipped GB", "device GB", "placed GB");
    for (const Row &r : rows) {
        std::fprintf(out, "%-26s %8" PRIu64 " %12.3f %12.3f %12.3f\n", r.group, r.tensors, gb(r.shipped), gb(r.device),
                     gb(r.placed));
        total.tensors += r.tensors;
        total.shipped += r.shipped;
        total.device += r.device;
        total.placed += r.placed;
    }
    std::fprintf(out, "%-26s %8" PRIu64 " %12.3f %12.3f %12.3f\n", total.group, total.tensors, gb(total.shipped),
                 gb(total.device), gb(total.placed));
    std::fprintf(out, "every tensor of %zu shards has the expected dtype and shape\n", checkpoint.files().size());
}

void dsv41_print_errors(const SafetensorsSet &checkpoint, uint32_t layer, uint32_t experts, bool verify, bool levers,
                        std::FILE *out) {
    if (layer >= model_slots || experts > TT_DSV41_EXPERTS) {
        throw std::runtime_error("--layer is below 43 (40 to 42 the drafter's stages) and --experts at most 384");
    }
    const std::string prefix = dsv41_block_prefix(layer);
    const auto begin = std::chrono::steady_clock::now();
    std::vector<ClassError> classes;
    for (const Dsv41Weight &weight : dsv41_weights()) {
        const bool lossy = weight.device == dsv41_device_bfp4 || weight.device == dsv41_device_bfp8;
        uint32_t expert = 0;
        if (!weight.name.starts_with(prefix) || !lossy || (expert_index(weight, expert) && expert >= experts)) {
            continue;
        }
        const std::string name = error_class(weight);
        const uint64_t rows = weight.rank == 2 ? weight.shape[0] : 1;
        const bool sampled = name == "engram.embed.weight";
        const uint64_t chunks = sampled ? engram_sample_chunks : 1;
        const uint64_t chunk_rows = sampled ? engram_sample_chunk_rows : rows;
        for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
            const uint64_t first = sampled ? (rows - chunk_rows) / (chunks - 1) * chunk : 0;
            add_class_error(classes, name + (sampled ? " (sampled)" : ""), held_as(weight, weight.significant),
                            pack_error(checkpoint, weight, first, chunk_rows, verify));
        }
        const std::span<const Lever> extra = levers ? weight_levers(weight) : std::span<const Lever>();
        for (const Lever &lever : extra) {
            add_class_error(classes, name + lever.label, held_as(weight, magnitude_bits(weight)),
                            lever_error(checkpoint, weight, 0, rows, lever));
        }
    }
    // bias: the mean signed magnitude error over the mean magnitude; clamped and flushed: values per million.
    std::fprintf(out, "%-62s %-6s %14s %10s %10s %10s %10s %10s %10s %10s %12s\n", "tensor", "as", "values",
                 "rel RMS %", "worst %", "bias %", "inexact %", "clamp ppm", "flush ppm", "max abs", "verified");
    for (const ClassError &c : classes) {
        const QuantError &e = c.sum.error;
        std::fprintf(out, "%-62s %-6s %14" PRIu64 " %10.4f %10.4f %10.4f %10.2f %10.1f %10.1f %10.3g %12" PRIu64 "\n",
                     c.name.c_str(), c.as.c_str(), e.values, 100.0 * e.relative_rms(), 100.0 * c.worst,
                     100.0 * e.relative_bias(), 100.0 * double(e.inexact_sections) / double(e.sections),
                     1e6 * double(e.clamped) / double(e.values), 1e6 * double(e.flushed) / double(e.values), e.max_abs,
                     c.sum.verified);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::fprintf(out, "layer %u, %u routed experts: %.1f s, %.2f GB read\n", layer, experts, seconds,
                 gb(checkpoint.bytes_read()));
}

int dsv41_requant_main(int argc, char **argv) {
    if (argc < 5) {
        usage();
        return 2;
    }
    const std::string mode = argv[4];
    uint64_t layer = 0;
    uint64_t experts = TT_DSV41_EXPERTS;
    uint64_t first = 0;
    uint64_t count = 0;
    bool verify = false;
    bool levers = false;
    bool have_layer = false;
    for (int i = 5; mode == "--errors" && i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--verify" || arg == "--levers") {
            verify = verify || arg == "--verify";
            levers = levers || arg == "--levers";
            continue;
        }
        const bool takes_number = (arg == "--layer" || arg == "--experts") && i + 1 < argc;
        if (!takes_number || !parse_u64(argv[i + 1], arg == "--layer" ? layer : experts)) {
            usage();
            return 2;
        }
        have_layer = have_layer || arg == "--layer";
        ++i;
    }
    const bool inventory = mode == "--inventory" && argc == 5;
    const bool errors = mode == "--errors" && have_layer && layer <= UINT32_MAX && experts <= UINT32_MAX;
    const bool dump = mode == "--dump" && argc == 9 && parse_u64(argv[6], first) && parse_u64(argv[7], count);
    const bool shares = mode == "--shares" && argc == 7 && parse_u64(argv[6], layer) && layer < model_slots;
    const bool image_bias = mode == "--image-bias" && argc == 7 && parse_u64(argv[6], layer) && layer < model_layers;
    if (!inventory && !errors && !dump && !shares && !image_bias) {
        usage();
        return 2;
    }
    try {
        const SafetensorsSet checkpoint(argv[3]);
        if (inventory) {
            dsv41_print_inventory(checkpoint, stdout);
        } else if (shares) {
            write_shares(checkpoint, uint32_t(layer), argv[5]);
        } else if (image_bias) {
            const bool written = dsv41_write_image_bias(checkpoint, uint32_t(layer), argv[5]);
            std::printf("layer %u: %s %s\n", unsigned(layer), dsv41_image_bias_path(argv[5], uint32_t(layer)).c_str(),
                        written ? "written" : "holds the checkpoint's values, left as it is");
        } else if (errors) {
            dsv41_print_errors(checkpoint, uint32_t(layer), uint32_t(experts), verify, levers, stdout);
        } else {
            dump_rows(checkpoint, argv[5], first, count, argv[8]);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's released tensors as this engine takes them: every tensor of the
// checkpoint with the shape the release ships it in and the element format the device holds it in.
#pragma once

#include "weights/requant.h"
#include "common/safetensors.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

enum Dsv41Device : uint32_t {
    dsv41_device_bfp4,
    dsv41_device_bfp8,
    dsv41_device_bf16,
    dsv41_device_f32,
    dsv41_device_folded,  // Carried by another tensor's values: a weight's scales.
    dsv41_device_not_run, // Text-only decode does not read it.
};

struct Dsv41Weight {
    std::string name; // The checkpoint's.
    const char *group;
    int32_t layer; // The backbone layer or the drafter's block; -1 for the model's own.
    uint32_t dtype;
    uint32_t rank;
    uint64_t shape[2];
    uint32_t device;
    uint32_t copies; // On a Galaxy's 32 chips.
    // The significant bits a BFP datum is packed to: its format's 3 or 7, or the 5 one LoFi multiplier phase keeps
    // when that is all its job reads (dsv41_weights.cpp, bfp8_classes). 0 for the other formats.
    uint32_t significant;
};

// Every tensor the release ships but the vision tower's (dsv41_not_run_prefixes), in a fixed order.
std::vector<Dsv41Weight> dsv41_weights();

// The checkpoint's prefix of layer slot `layer`'s tensors: a backbone layer's ("layers.7."), or past the backbone's
// layers a drafter stage's ("mtp.1." for slot 41). Throws past the stages.
std::string dsv41_block_prefix(uint32_t layer);
// The routed experts of layer slot `layer` (a drafter stage has its own, fewer), and a chip's of them.
uint32_t dsv41_layer_experts(uint32_t layer);
uint32_t dsv41_layer_chip_experts(uint32_t layer);
// Whether layer slot `layer` is the last of its cycle (the model's last layer, the drafter's last stage): a step's
// end follows its FFN under a norm of its own (norm.weight, mtp.2.norm.weight).
bool dsv41_ends_cycle(uint32_t layer);

// The exact F32 values (as the release dequantizes them: an FP8's or FP4's under its scales, a BF16's) of rows
// [first, first + count) of the checkpoint's tensor `name`, row-major.
std::vector<float> dsv41_shipped_rows(const SafetensorsSet &checkpoint, const std::string &name, uint64_t first,
                                      uint64_t count);

// Rows of a BFP tensor as the device holds them, row-major: an exponent a 16 columns, then the datums (a byte each
// in BFP8, two a byte in BFP4).
struct Dsv41PackedRows {
    uint64_t rows = 0;
    uint64_t columns = 0;
    std::vector<uint8_t> exponents; // [row][columns / 16]
    std::vector<uint8_t> data;      // [row][columns] in BFP8, [row][columns / 2] in BFP4
};

// `weight`'s rows [first, first + count) of `checkpoint`, each section by dsv41_pack_section.
Dsv41PackedRows dsv41_pack_rows(const SafetensorsSet &checkpoint, const Dsv41Weight &weight, uint64_t first,
                                uint64_t count);
// The same, each section's error against its shipped values added to `error`.
Dsv41PackedRows dsv41_pack_rows(const SafetensorsSet &checkpoint, const Dsv41Weight &weight, uint64_t first,
                                uint64_t count, QuantError &error);

// A layer's BFP tensors by their name under the layer ("attn.wq_a.weight", "ffn.experts.7.w1.weight"): rows [first,
// first + count) as the device packs them, or no rows of a tensor the layer does not ship.
using Dsv41LayerRows = std::function<Dsv41PackedRows(const char *tensor, uint64_t first, uint64_t count)>;

// Layer slot `layer`'s rows of `checkpoint`, which with `weights` (dsv41_weights') must outlive it. Callable
// from several threads at once.
Dsv41LayerRows dsv41_release_rows(const SafetensorsSet &checkpoint, const std::vector<Dsv41Weight> &weights,
                                  uint32_t layer);

// The weight sections of job `job` of a column role (dsv41.h: TT_DSV41_SHARED_QKV, _Q_B, _WO_A, _WO_B, _GATE_UP or
// _DOWN) of place `place` as its member streams them (the role's dsv41_shared_role_sections, each
// dsv41_shared_w_section_bytes), from a layer's `rows`: each tile's 16 output rows of the tensor its job makes, K
// in the job's order. A tile of a tensor the layer does not ship (the compressor's, the indexer's) is zeros.
// TT_DSV41_SHARED_WKV's are Engram's wkv's of a layer with a module, TT_DSV41_ENGRAM_LOOKUPS sections, a lookup's
// row each: job j the place's 64 columns from 64 (j % 10) of output j / 10, a stream's key or the value.
std::vector<uint8_t> dsv41_job_sections(const Dsv41LayerRows &rows, uint32_t place, uint32_t role, uint32_t job);

// The drafter's ring matrix of a stage (`matrix`, [TT_DSV41_HEAD_DIM][TT_DSV41_DRAFT_STAGES
// TT_DSV41_DIM] F32: the stage's wkv times main_norm's weight times main_proj, over the three means in turn) as the
// wkv role streams place `place`'s column job of it: the place's 64 kv columns over the means' K (dsv41_means_k), in
// sections of TT_DSV41_ENGRAM_ROW_CHUNKS K chunks, BFP8 packed to one phase's bits. The job's parts in turn
// (dsv41_rings_w_dram's).
std::vector<uint8_t> dsv41_ring_sections(const std::vector<float> &matrix, uint32_t place);

// Strip `strip` of a routed expert's matrix ("w1" its gate, "w3" its up, "w2" its down) as the expert jobs stream it
// (tt_matvec.cpp, bfp_strip_tile), from a layer's `rows`: 16 rows of the tensor from row 16 `strip`, a tile a K
// chunk of its columns in turn, in the strip's sections of their tiles' exponents, then their datums.
std::vector<uint8_t> dsv41_expert_strip(const Dsv41LayerRows &rows, uint32_t expert, const char *matrix,
                                        uint32_t strip);

// The tensor column K chunk `chunk` of a column role's job starts at: wo_a's K is its group's o as the attention
// leaves it, [a head's chunk][head]; every other K is the tensor's columns in turn.
uint64_t dsv41_job_column(uint32_t role, uint32_t chunk);

// The device's section of `row`'s 16 values from column `k0` of `weight`'s rows `matrix`: its format's, rounded to
// weight.significant bits. Throws on a value that is not finite.
void dsv41_pack_section(const Dsv41Weight &weight, const ShippedMatrix &matrix, size_t row, size_t k0,
                        uint8_t *exponent, uint8_t *data);

// A share file of a layer (dsv41_write_shares): its name in the layer's directory, its bytes and its SHA-256.
struct Dsv41ShareFile {
    std::string name;
    uint64_t bytes;
    std::array<uint8_t, 32> digest;
};

// Whether the release's layer `layer` ships a compressor, and an indexer's q and weights: a job's tile of a tensor
// its layer does not ship is zeros.
bool dsv41_ships_compressor(uint32_t layer);
bool dsv41_ships_indexer(uint32_t layer);

// A layer's share files, .ttq files that depend on no chip's plan, under `directory`/L<layer>/: chip `chip`'s
// routed experts' strips (dsv41_layer_chip_experts of them, a record a matrix, its strips in turn), and place
// `place`'s column jobs' sections (a record a job). A drafter stage's are its layer slot's, its records named by
// the slot ("layers.41." for mtp.1).
std::string dsv41_experts_path(const std::string &directory, uint32_t layer, uint32_t chip);
std::string dsv41_sections_path(const std::string &directory, uint32_t layer, uint32_t place);
std::string dsv41_strips_record(uint32_t layer, uint32_t expert, const char *matrix);
std::string dsv41_sections_record(uint32_t layer, uint32_t place, uint32_t role, uint32_t job);

// What a share file is made of, so the bytes read back from a device hash as the file written: strip `strip` of
// matrix `matrix` (0 w1, 1 w3, 2 w2: gate, up, down) of the model's expert `expert`, and the sections of job `job`
// of column role `role` at the file's place.
using Dsv41ShareStrips = std::function<std::vector<uint8_t>(uint32_t expert, uint32_t matrix, uint32_t strip)>;
using Dsv41ShareSections = std::function<std::vector<uint8_t>(uint32_t role, uint32_t job)>;

// The file chip `chip`'s experts or place `place`'s sections make from a source: hashed, not written.
Dsv41ShareFile dsv41_hash_experts(const Dsv41ShareStrips &strips, uint32_t layer, uint32_t chip);
Dsv41ShareFile dsv41_hash_sections(const Dsv41ShareSections &sections, uint32_t layer, uint32_t place);

// Writes one of them from the layer's `rows`.
Dsv41ShareFile dsv41_write_experts(const Dsv41LayerRows &rows, const std::string &directory, uint32_t layer,
                                   uint32_t chip);
Dsv41ShareFile dsv41_write_sections(const Dsv41LayerRows &rows, const std::string &directory, uint32_t layer,
                                    uint32_t place);

// Part `part` of record `record` of the share file at `path`. Throws when the file is not one, or has no such
// record or part.
std::vector<uint8_t> dsv41_read_share(const std::string &path, const std::string &record, uint64_t part);

// Writes layer `layer`'s share files from `checkpoint`, then manifest.txt beside them (a line a file: SHA-256,
// bytes, name). A layer whose manifest exists is left as it is. Returns the manifest's files.
std::vector<Dsv41ShareFile> dsv41_write_shares(const SafetensorsSet &checkpoint, uint32_t layer,
                                               const std::string &directory);

// The file of backbone layer `layer`'s router bias of an image's rows under the shares `directory`: the release's
// layers.L.ffn.gate.bias_vl, every expert's F32 in order, beside the layer's tables files and in no manifest.
std::string dsv41_image_bias_path(const std::string &directory, uint32_t layer);
// Writes that file from `checkpoint` and nothing else of the shares. One that is there is left as it is where it
// holds the checkpoint's values bit for bit, and throws where it does not. Returns whether it was written.
bool dsv41_write_image_bias(const SafetensorsSet &checkpoint, uint32_t layer, const std::string &directory);

// A layer's manifest under `directory` (dsv41_write_shares'). Throws when it is missing or malformed.
std::vector<Dsv41ShareFile> dsv41_read_manifest(const std::string &directory, uint32_t layer);

// A record of a share file: `count` parts of `bytes` each, part i from `part`.
struct Dsv41ShareRecord {
    std::string name;
    uint32_t format;
    uint64_t count;
    uint64_t bytes;
    std::function<std::vector<uint8_t>(uint64_t)> part;
};

// A share file to make: its name in its set's directory and its records.
struct Dsv41SetFile {
    std::string name;
    std::vector<Dsv41ShareRecord> records;
};

// A set of share files: the .ttq files of `files` under `directory`, then manifest.txt as a layer's. A set whose
// manifest exists is left as it is. Returns the manifest's files.
std::vector<Dsv41ShareFile> dsv41_write_set(const std::string &directory, const std::vector<Dsv41SetFile> &files);

// Parts `part` to `part + parts` of record `record` of the share file at `path`, one after another.
std::vector<uint8_t> dsv41_read_parts(const std::string &path, const std::string &record, uint64_t part,
                                      uint64_t parts);

// The records of the share file at `path` as its directory names them, each part read from the file.
std::vector<Dsv41ShareRecord> dsv41_share_records(const std::string &path);

// Where a record of a share file lies in the file: `count` parts of `bytes` each from `offset`.
struct Dsv41ShareSpan {
    std::string name;
    uint64_t offset;
    uint64_t count;
    uint64_t bytes;
};

// The spans of the share file at `path`, as its directory names them.
std::vector<Dsv41ShareSpan> dsv41_share_spans(const std::string &path);

// The file `records` make under `name`: hashed, not written.
Dsv41ShareFile dsv41_hash_share(const std::string &name, const std::vector<Dsv41ShareRecord> &records);

// The manifest of the set of `files` files under `directory`. Throws when it is missing or malformed.
std::vector<Dsv41ShareFile> dsv41_read_set(const std::string &directory, size_t files);

// The values one copy of `weight` holds on device, and their bytes.
uint64_t dsv41_weight_values(const Dsv41Weight &weight);
uint64_t dsv41_device_bytes(const Dsv41Weight &weight);

// Checks `checkpoint` tensor by tensor against dsv41_weights (throws on a missing, misshapen or unknown tensor) and
// prints the bytes by group: as shipped, one copy in device formats, and placed on 32 chips.
void dsv41_print_inventory(const SafetensorsSet &checkpoint, std::FILE *out);

// Packs `layer`'s lossy tensors (its first `experts` routed experts) as the device holds them and prints each class's
// error against the exact shipped values. With `verify`, every section is also packed through F32 and must give the
// same bytes as the integer path. With `levers`, more lines a class: BFP4 under other rounding rules, a BFP8 class
// packed to 5 bits with all 7 kept, as stored and as its one LoFi phase would multiply that.
void dsv41_print_errors(const SafetensorsSet &checkpoint, uint32_t layer, uint32_t experts, bool verify, bool levers,
                        std::FILE *out);

// tt-lab requant --dsv41 CHECKPOINT (--inventory | --errors --layer L [--experts N] [--verify] [--levers] |
//                                    --dump TENSOR FIRST_ROW ROWS OUT.f32)
int dsv41_requant_main(int argc, char **argv);

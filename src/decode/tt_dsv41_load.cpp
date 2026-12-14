// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host side of DeepSeek V4.1 Flash's weight load: where a chip's
// plan puts each member's layers in the 40-layer DRAM map (dsv41_dram.h), and what each channel then holds. A chip
// whose channel would pass its region's end is refused before anything is written. A layer's share files are placed
// through a Dsv41Dram and read back through the same plan, the bytes read hashed against the files' manifest; only
// dsv41_load_device opens a device, and launches nothing on it.
// Included by tt_backend.cpp after its plans.

#include "decode/dsv41_dram.h"
#include "common/sha256.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace {

static_assert(dsv41_dram_channels == bh_dram_channels);

// A chip with nothing harvested, as chip_workers reads one: what a dry run prices before a device is opened. A
// load prices each chip's own workers.
std::vector<TensixWorker> dsv41_nominal_workers() {
    std::vector<TensixWorker> workers;
    for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
        for (uint32_t y = 2; y < bh_noc_rows; ++y) {
            workers.push_back({x | y << 6, x, y});
        }
    }
    return workers;
}

// The bytes a channel's layer weights leave of its region under `price`.
int64_t dsv41_channel_spare(const Dsv41ChannelPrice &price) {
    return int64_t(dsv41_dram_layer_weights(price.plain_rope).end) - int64_t(price.end);
}

void dsv41_print_prices(const std::array<Dsv41ChannelPrice, dsv41_dram_channels> &prices) {
    constexpr double mb = 1e6;
    std::printf("%-8s %8s %14s %16s %12s %12s %s\n", "channel", "members", "MB a layer", "MB of its slots", "region MB",
                "spare MB", "plain RoPE tile");
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        const Dsv41ChannelPrice &price = prices[channel];
        const Dsv41DramRange region = dsv41_dram_layer_weights(price.plain_rope);
        std::printf("%-8u %8u %14.2f %16.1f %12.1f %12.1f %s\n", channel, price.members, double(price.streamed) / mb,
                    double(price.end - region.addr) / mb, double(region.end - region.addr) / mb,
                    double(dsv41_channel_spare(price)) / mb, price.plain_rope ? "yes" : "");
    }
}

// The load's line of the weights region's least spare channel over `chips`' prices ([chip][channel]): what next takes
// from the region (a slot, a member's larger layer) takes from this.
void dsv41_print_least_spare(const std::vector<std::array<Dsv41ChannelPrice, dsv41_dram_channels>> &chips) {
    const auto price = [&](size_t at) -> const Dsv41ChannelPrice & {
        return chips.at(at / dsv41_dram_channels)[at % dsv41_dram_channels];
    };
    size_t least = 0;
    for (size_t at = 1; at < chips.size() * dsv41_dram_channels; ++at) {
        least = dsv41_channel_spare(price(at)) < dsv41_channel_spare(price(least)) ? at : least;
    }
    const Dsv41DramRange region = dsv41_dram_layer_weights(price(least).plain_rope);
    std::printf("dsv41 load: the weights region's least spare channel of %zu chips' %u layer slots: channel %zu, "
                "%.1f MB spare of its region's %.1f%s\n",
                chips.size(), dsv41_dram_slots, least % dsv41_dram_channels,
                double(dsv41_channel_spare(price(least))) / 1e6, double(region.end - region.addr) / 1e6,
                price(least).plain_rope ? " (under a plain RoPE tile)" : "");
}

// The map's other regions by layer: what each holds of a channel.
void dsv41_print_regions() {
    const std::pair<const char *, Dsv41DramRange> regions[] = {
        {"embedding", dsv41_dram_embedding()},
        {"hc_fn slots", dsv41_dram_hc()},
        {"layer tables", dsv41_dram_layer_tables()},
        {"Engram's gate weights", dsv41_dram_engram_gates()},
        {"final norm's weight", dsv41_dram_final_norm()},
        {"drafter's end's norm's weight", dsv41_dram_draft_final_norm()},
        {"router tiles' weights", dsv41_dram_router()},
        {"plain RoPE (four channels)", dsv41_dram_plain_rope()},
    };
    for (const auto &[name, range] : regions) {
        std::printf("%-28s 0x%09" PRIx64 " to 0x%09" PRIx64 ", %9.2f MB a channel\n", name, range.addr, range.end,
                    double(range.end - range.addr) / 1e6);
    }
}

// The share file at `path` as its layer's manifest `files` has it.
Dsv41ShareFile dsv41_manifest_file(const std::vector<Dsv41ShareFile> &files, const std::string &path) {
    const std::string name = std::filesystem::path(path).filename().string();
    const auto found =
        std::find_if(files.begin(), files.end(), [&](const Dsv41ShareFile &file) { return file.name == name; });
    if (found == files.end()) {
        throw std::runtime_error("dsv41 load: no " + path + " in its layer's manifest");
    }
    return *found;
}

// The digest of the share file at `path` in its layer's manifest `files`.
Sha256::Digest dsv41_manifest_digest(const std::vector<Dsv41ShareFile> &files, const std::string &path) {
    return dsv41_manifest_file(files, path).digest;
}

// The share sets beside a layer's experts and sections, each a directory with its manifest (dsv41_write_set): a
// layer's tables by place, the embedding by channel, the two RoPE tables by tile.
std::string dsv41_tables_directory(const std::string &shares, uint32_t layer) {
    return shares + "/L" + std::to_string(layer) + "/tables";
}

std::string dsv41_embedding_directory(const std::string &shares) {
    return shares + "/embedding";
}

std::string dsv41_rope_directory(const std::string &shares) {
    return shares + "/rope";
}

std::string dsv41_tables_name(uint32_t place) {
    return "place" + std::to_string(place) + ".tables.ttq";
}

std::string dsv41_embedding_name(uint32_t channel) {
    return "channel" + std::to_string(channel) + ".embedding.ttq";
}

std::string dsv41_embedding_record(uint32_t channel) {
    return "embed.weight.channel." + std::to_string(channel);
}

// The layer tables' records, in Dsv41DramTable's order. The sinks' name says their form (dsv41_sink_log2e): a set
// converted before it holds attn_sink as shipped under "sinks".
constexpr const char *dsv41_table_names[dsv41_dram_tables] = {"sinks_log2", "kv_norm",     "site_norms",
                                                              "mix_params", "router_bias", "q_norm"};
static_assert(dsv41_dram_sinks == 0 && dsv41_dram_kv_norm == 1 && dsv41_dram_site_norms == 2 &&
              dsv41_dram_mix_params == 3 && dsv41_dram_router_bias == 4 && dsv41_dram_q_norm == 5);

// A head's sink as the mergers take it (TtDsv41MergeJob): attn_sink times log2(e), one F32 multiply by the
// firmware-wide constant.
constexpr float dsv41_sink_log2e = 1.44269504f;
static_assert(std::bit_cast<uint32_t>(dsv41_sink_log2e) == 0x3FB8AA3Bu);

// The final norm's weight (the release's norm.weight) is a record of the tables files of the model's last layer,
// whose FFN a step's end follows: the place's slice, F32, as dsv41_dram_final_norm holds it.
constexpr uint32_t dsv41_final_norm_layer = dsv41_dram_layers - 1u;
constexpr const char *dsv41_final_norm_record = "final_norm";

// Throws unless layer `layer`'s tables file of `place` under `shares` holds `record`: a set converted before the
// record, which `lacks` describes.
void dsv41_require_table_record(const std::string &shares, uint32_t layer, uint32_t place, const std::string &record,
                                const char *lacks) {
    const std::string path = dsv41_tables_directory(shares, layer) + "/" + dsv41_tables_name(place);
    const std::vector<Dsv41ShareSpan> spans = dsv41_share_spans(path);
    if (std::none_of(spans.begin(), spans.end(), [&](const Dsv41ShareSpan &span) { return span.name == record; })) {
        throw std::runtime_error("dsv41 load: " + path + " has no " + record + ": its set " + lacks +
                                 "; convert the tables set again (dsv41-load --tables)");
    }
}

// Throws unless layer `layer`'s tables file of `place` under `shares` holds the sinks in the mergers' form.
void dsv41_require_sinks_log2(const std::string &shares, uint32_t layer, uint32_t place) {
    dsv41_require_table_record(shares, layer, place,
                               "layers." + std::to_string(layer) + "." + dsv41_table_names[dsv41_dram_sinks],
                               "holds the sinks as shipped, not times log2(e)");
}

// Throws unless the tables file of `place` of `layer`, a cycle's last layer slot, under `shares` holds its end's
// norm's weight.
void dsv41_require_final_norm(const std::string &shares, uint32_t layer, uint32_t place) {
    if (!dsv41_ends_cycle(layer)) {
        throw std::runtime_error("dsv41 load: layer slot " + std::to_string(layer) +
                                 " ends no cycle: no norm follows it");
    }
    dsv41_require_table_record(shares, layer, place, dsv41_final_norm_record,
                               "was converted before the final norm's weight");
}

constexpr const char *dsv41_rope_names[dsv41_rope_kinds] = {"plain", "yarn"};
static_assert(dsv41_rope_plain == 0 && dsv41_rope_yarn == 1);

std::string dsv41_rope_name(uint32_t kind, uint32_t tile) {
    return std::string(dsv41_rope_names[kind]) + ".tile" + std::to_string(tile) + ".rope.ttq";
}

std::string dsv41_rope_record(uint32_t kind, uint32_t tile) {
    return std::string("rope.") + dsv41_rope_names[kind] + ".tile." + std::to_string(tile);
}

template<typename T> std::vector<uint8_t> dsv41_table_bytes(const T *values, size_t count) {
    const uint8_t *bytes = (const uint8_t *)values;
    return std::vector<uint8_t>(bytes, bytes + count * sizeof(T));
}

// The tables a layer's pass reads, from the release: the row function's, the heads' sinks (attn_sink) and q_norm's
// weight; with the last layer's of a cycle (dsv41_ends_cycle), its end's norm's weight: the model's final norm
// (norm.weight), the drafter's last stage's (mtp.2.norm.weight).
struct Dsv41Tables {
    Dsv41RowWeights weights;
    std::vector<float> sinks;      // [TT_DSV41_HEADS]
    std::vector<float> q_norm;     // [TT_DSV41_Q_LORA]
    std::vector<float> final_norm; // [TT_DSV41_DIM] with a cycle's last layer's, none with another's
};

// Layer slot `layer`'s: a backbone layer's, or a drafter stage's (dsv41_block_prefix).
Dsv41Tables dsv41_release_tables(const SafetensorsSet &checkpoint, uint32_t layer) {
    const std::string block = dsv41_block_prefix(layer);
    const std::string end_norm = (layer < dsv41_dram_layers ? "" : block) + "norm.weight";
    return {dsv41_row_weights(dsv41_row_tensors(checkpoint, layer)),
            dsv41_row_f32(checkpoint, block + "attn.attn_sink", {TT_DSV41_HEADS}),
            dsv41_row_bf16(checkpoint, block + "attn.q_norm.weight", {TT_DSV41_Q_LORA}),
            dsv41_ends_cycle(layer) ? dsv41_row_bf16(checkpoint, end_norm, {TT_DSV41_DIM}) : std::vector<float>{}};
}

// Place `place`'s tables of a layer, a record a region of the map (dsv41_dram.h), its bytes as the region holds
// them: the layer tables (a head's sink times log2(e) 16 times, as the bench's dsv41_sinks; the place's slice of the
// two site
// norms; the two sites' mix params; every expert's bias), each site's hc_fn slots (dsv41_hc_slots), and the
// router tiles of a chip at the place (dsv41_router_weights): tile q, for channel q, place q's columns of the
// experts the place scores. The model's last layer's end
// with the place's slice of the final norm's weight (dsv41_final_norm_record). A drafter stage's (a layer slot past
// the backbone's) hold its router laid as the backbone's (dsv41_stage_gate), and the last stage's end with its end's
// norm in the final norm's form, which no load lays yet (dsv41_layer_table_pieces).
std::vector<Dsv41ShareRecord> dsv41_table_records(const Dsv41Tables &t, uint32_t layer, uint32_t place) {
    const bool last = dsv41_ends_cycle(layer);
    if (t.final_norm.size() != (last ? TT_DSV41_DIM : 0u)) {
        throw std::runtime_error("dsv41 load: layer " + std::to_string(layer) + "'s tables come with " +
                                 std::to_string(t.final_norm.size()) + " values of an end's norm's weight: its " +
                                 std::to_string(TT_DSV41_DIM) + " go with a cycle's last layer's alone");
    }
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    std::vector<float> sinks;
    for (const float sink : t.sinks) {
        sinks.insert(sinks.end(), 16u, sink * dsv41_sink_log2e);
    }
    std::vector<float> norms;
    for (const std::vector<float> &norm : t.weights.norm) {
        norms.insert(norms.end(), norm.begin() + place * TT_DSV41_SLICE, norm.begin() + (place + 1u) * TT_DSV41_SLICE);
    }
    const std::vector<uint8_t> tables[dsv41_dram_tables] = {
        dsv41_table_bytes(sinks.data(), sinks.size()),
        dsv41_table_bytes(t.weights.kv_norm.data(), t.weights.kv_norm.size()),
        dsv41_table_bytes(norms.data(), norms.size()),
        dsv41_table_bytes(t.weights.params, row_sites),
        dsv41_table_bytes(t.weights.bias.data(), t.weights.bias.size()),
        dsv41_table_bytes(t.q_norm.data(), t.q_norm.size()),
    };
    std::vector<Dsv41ShareRecord> records;
    for (uint32_t table = 0; table < dsv41_dram_tables; ++table) {
        records.push_back({prefix + dsv41_table_names[table], ttq_format_dsv41_table, 1, dsv41_dram_table_bytes[table],
                           [bytes = tables[table]](uint64_t) { return bytes; }});
    }
    for (uint32_t site = 0; site < row_sites; ++site) {
        records.push_back({prefix + "hc." + std::to_string(site), ttq_format_dsv41_table, TT_DSV41_HC_SLOTS,
                           TT_DSV41_HC_SLOT_BYTES, [slots = t.weights.hc_slots[site][place]](uint64_t slot) {
                               return dsv41_table_bytes(&slots[slot * (TT_DSV41_HC_SLOT_BYTES / 4u)],
                                                        TT_DSV41_HC_SLOT_BYTES / 4u);
                           }});
    }
    for (uint32_t q = 0; q < dsv41_dram_channels; ++q) {
        records.push_back({prefix + "router." + std::to_string(q), ttq_format_dsv41_table, 1,
                           dsv41_dram_router_layer_bytes,
                           [tile = t.weights.router[place * TT_DSV41_BLOCK_CHIPS + q]](uint64_t) {
                               return dsv41_table_bytes(tile.data(), tile.size());
                           }});
    }
    if (last) {
        const auto slice = t.final_norm.begin() + place * TT_DSV41_SLICE;
        records.push_back({dsv41_final_norm_record, ttq_format_dsv41_table, 1, dsv41_dram_final_norm_bytes,
                           [bytes = dsv41_table_bytes(&*slice, TT_DSV41_SLICE)](uint64_t) { return bytes; }});
    }
    return records;
}

std::vector<Dsv41SetFile> dsv41_table_files(const Dsv41Tables &tables, uint32_t layer) {
    std::vector<Dsv41SetFile> files;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        files.push_back({dsv41_tables_name(place), dsv41_table_records(tables, layer, place)});
    }
    return files;
}

// A table by token over the channels (dsv41_dram_embedding_channel): a file a channel (`name`, its record `record`),
// the channel's rows of `table`'s `rows` BF16 rows of `width` values in order, a part a row.
std::vector<Dsv41SetFile> dsv41_token_table_files(const std::shared_ptr<const std::vector<uint16_t>> &table,
                                                  uint32_t rows, uint32_t width, std::string (*name)(uint32_t),
                                                  std::string (*record)(uint32_t)) {
    std::vector<Dsv41SetFile> files;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        const uint32_t count = (rows + dsv41_dram_channels - 1u - channel) / dsv41_dram_channels;
        files.push_back({name(channel),
                         {{record(channel), ttq_format_dsv41_table, count, uint64_t(width) * 2u,
                           [table, channel, width](uint64_t at) {
                               return dsv41_table_bytes(&(*table)[(at * dsv41_dram_channels + channel) * width], width);
                           }}}});
    }
    return files;
}

// The embedding by channel: a part a row of `rows` BF16 rows.
std::vector<Dsv41SetFile> dsv41_embedding_files(const std::shared_ptr<const std::vector<uint16_t>> &embedding,
                                                uint32_t rows) {
    return dsv41_token_table_files(embedding, rows, TT_DSV41_DIM, dsv41_embedding_name, dsv41_embedding_record);
}

// Engram's tables: a bucket (a module's lookup's rows of the module's table) a set of its own, a file a DRAM
// channel, a part a row as the device holds it (dsv41_engram.h); the bucket's row g is part g / channels of channel
// g % channels' file, as dsv41_engram_row_dram lays it.
std::string dsv41_engram_buckets_directory(const std::string &shares) {
    return shares + "/engram";
}

std::string dsv41_engram_bucket_directory(const std::string &shares, uint32_t module, uint32_t lookup) {
    return dsv41_engram_buckets_directory(shares) + "/module" + std::to_string(module) + ".lookup" +
           std::to_string(lookup);
}

// Whether `path` is a file of one of Engram's buckets under `shares`.
bool dsv41_engram_bucket_file(const std::string &shares, const std::string &path) {
    return path.starts_with(dsv41_engram_buckets_directory(shares) + "/");
}

std::string dsv41_engram_bucket_name(uint32_t channel) {
    return "channel" + std::to_string(channel) + ".engram.ttq";
}

std::string dsv41_engram_bucket_record(uint32_t channel) {
    return "engram.embed.weight.channel." + std::to_string(channel);
}

constexpr uint32_t dsv41_engram_module_layers[TT_DSV41_ENGRAM_MODULES] = TT_DSV41_ENGRAM_LAYERS;

struct Dsv41EngramBucketRows {
    std::shared_ptr<const std::vector<uint8_t>> rows; // [row] TT_DSV41_ENGRAM_ROW_BYTES
    QuantError error;                                 // The rows' pack against the release's values.
};

// Bucket (`module`, `lookup`) of the release's tables in device rows, packed over at most `threads` threads.
Dsv41EngramBucketRows dsv41_engram_bucket(const SafetensorsSet &checkpoint, uint32_t module, uint32_t lookup,
                                          uint32_t threads) {
    if (module >= TT_DSV41_ENGRAM_MODULES || lookup >= TT_DSV41_ENGRAM_LOOKUPS || threads == 0u) {
        throw std::runtime_error("dsv41 load: an Engram bucket is a module below 2 and a lookup below 24, on a thread "
                                 "or more");
    }
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    const std::string name = "layers." + std::to_string(dsv41_engram_module_layers[module]) + ".engram.embed.weight";
    const std::vector<Dsv41Weight> weights = dsv41_weights();
    const auto weight =
        std::find_if(weights.begin(), weights.end(), [&](const Dsv41Weight &w) { return w.name == name; });
    if (weight == weights.end() || weight->device != dsv41_device_bfp8 ||
        weight->shape[1] != TT_DSV41_ENGRAM_ROW_VALUES) {
        throw std::runtime_error("dsv41 load: " + name + " is not a BFP8 table of Engram's rows");
    }
    constexpr uint64_t batch = 1u << 16;
    const uint64_t rows = layout.hash[module].prime[lookup], first = layout.offset[module][lookup];
    const auto bytes = std::make_shared<std::vector<uint8_t>>(rows * TT_DSV41_ENGRAM_ROW_BYTES);
    std::vector<QuantError> errors((rows + batch - 1u) / batch);
    host_threads(threads, errors.size(), [&](size_t at) {
        const uint64_t begin = at * batch, count = std::min(batch, rows - begin);
        const Dsv41PackedRows packed = dsv41_pack_rows(checkpoint, *weight, first + begin, count, errors[at]);
        for (uint64_t r = 0; r < count; ++r) {
            uint8_t *row = &(*bytes)[(begin + r) * TT_DSV41_ENGRAM_ROW_BYTES];
            std::memcpy(row + dsv41_engram_row_exponent(0), &packed.exponents[r * TT_DSV41_ENGRAM_ROW_CHUNKS],
                        TT_DSV41_ENGRAM_ROW_CHUNKS);
            std::memcpy(row + dsv41_engram_row_datums(0), &packed.data[r * TT_DSV41_ENGRAM_ROW_VALUES],
                        TT_DSV41_ENGRAM_ROW_VALUES);
        }
    });
    Dsv41EngramBucketRows bucket{bytes, {}};
    for (const QuantError &error : errors) {
        bucket.error.merge(error);
    }
    return bucket;
}

std::vector<Dsv41SetFile> dsv41_engram_bucket_files(const std::shared_ptr<const std::vector<uint8_t>> &rows) {
    const uint64_t count = rows->size() / TT_DSV41_ENGRAM_ROW_BYTES;
    std::vector<Dsv41SetFile> files;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        files.push_back({dsv41_engram_bucket_name(channel),
                         {{dsv41_engram_bucket_record(channel), ttq_format_dsv41_table,
                           (count + dsv41_dram_channels - 1u - channel) / dsv41_dram_channels,
                           TT_DSV41_ENGRAM_ROW_BYTES, [rows, channel](uint64_t at) {
                               const uint8_t *row =
                                   &(*rows)[(at * dsv41_dram_channels + channel) * TT_DSV41_ENGRAM_ROW_BYTES];
                               return std::vector<uint8_t>(row, row + TT_DSV41_ENGRAM_ROW_BYTES);
                           }}}});
    }
    return files;
}

// A RoPE table's tiles as the bench lays one (dsv41_rope_table_row): tile t holds a position's pairs 8 t to 8 t +
// 7, each its cosine then sine, 64 B a position; the rows are the release's (dsv41_rope_row). A part
// dsv41_rope_part_positions positions.
constexpr uint32_t dsv41_rope_part_positions = 64;
static_assert(TT_DSV41_ROPE_POSITIONS % dsv41_rope_part_positions == 0 &&
              TT_DSV41_SHARED_TILES * 16u == 2u * dsv41_rope_pairs);

std::vector<uint8_t> dsv41_rope_part(uint32_t kind, uint32_t tile, uint64_t part) {
    std::vector<float> values;
    for (uint32_t at = 0; at < dsv41_rope_part_positions; ++at) {
        float row[2u * dsv41_rope_pairs];
        ::dsv41_rope_row(kind, uint32_t(part) * dsv41_rope_part_positions + at, row);
        values.insert(values.end(), row + tile * 16u, row + (tile + 1u) * 16u);
    }
    return dsv41_table_bytes(values.data(), values.size());
}

std::vector<Dsv41SetFile> dsv41_rope_files() {
    std::vector<Dsv41SetFile> files;
    for (uint32_t at = 0; at < dsv41_rope_kinds * TT_DSV41_SHARED_TILES; ++at) {
        const uint32_t kind = at / TT_DSV41_SHARED_TILES;
        const uint32_t tile = at % TT_DSV41_SHARED_TILES;
        files.push_back({dsv41_rope_name(kind, tile),
                         {{dsv41_rope_record(kind, tile), ttq_format_dsv41_table,
                           TT_DSV41_ROPE_POSITIONS / dsv41_rope_part_positions, dsv41_rope_part_positions * 64u,
                           [kind, tile](uint64_t part) { return dsv41_rope_part(kind, tile, part); }}}});
    }
    return files;
}

// The release's layers that ship a compressor.
std::vector<uint32_t> dsv41_compress_layers() {
    std::vector<uint32_t> layers;
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        if (dsv41_ships_compressor(layer)) {
            layers.push_back(layer);
        }
    }
    return layers;
}

// Layer `layer`'s file of the compressors' set (dsv41_share_compress reads it) from its wk and norms.
Dsv41SetFile dsv41_compress_file(uint32_t layer, const Dsv41CompressWeights &w) {
    constexpr size_t strip_values = TT_DSV41_COMPRESS_WK_STRIP_BYTES / 2u;
    std::vector<float> norms(w.norm);
    norms.insert(norms.end(), w.knorm.begin(), w.knorm.end());
    if (w.norm.size() != TT_DSV41_HEAD_DIM || norms.size() * 4u != TT_DSV41_COMPRESS_WEIGHTS_BYTES ||
        w.wk.size() != dsv41_compress_wk_parts * strip_values) {
        throw std::runtime_error("dsv41 load: layer " + std::to_string(layer) + " has no compressor's wk and norms");
    }
    return {dsv41_compress_name(layer),
            {{dsv41_compress_record(layer, "wk"), ttq_format_dsv41_table, dsv41_compress_wk_parts,
              TT_DSV41_COMPRESS_WK_STRIP_BYTES,
              [wk = w.wk](uint64_t strip) { return dsv41_table_bytes(&wk[strip * strip_values], strip_values); }},
             {dsv41_compress_record(layer, "norms"), ttq_format_dsv41_table, 1, TT_DSV41_COMPRESS_WEIGHTS_BYTES,
              [norms](uint64_t) { return dsv41_table_bytes(norms.data(), norms.size()); }}}};
}

// The compressors' set from the release: the row function's wk and norms of each layer that ships a compressor.
std::vector<Dsv41SetFile> dsv41_compress_files(const SafetensorsSet &checkpoint) {
    std::vector<Dsv41SetFile> files;
    for (const uint32_t layer : dsv41_compress_layers()) {
        files.push_back(dsv41_compress_file(layer, dsv41_row_weights(dsv41_row_tensors(checkpoint, layer)).compress));
    }
    return files;
}

// Engram's projection, a set under the shares (dsv41-load --engram-wkv): a file a module and block place, its wkv's
// column jobs' sections as dsv41_engram_wkv_dram holds them (a record a job, a part a K part) and its gate weights
// as dsv41_dram_engram_gate_addr does.
std::string dsv41_engram_wkv_directory(const std::string &shares) {
    return shares + "/engram_wkv";
}

std::string dsv41_engram_wkv_name(uint32_t module, uint32_t place) {
    return "module" + std::to_string(module) + ".place" + std::to_string(place) + ".wkv.ttq";
}

std::string dsv41_engram_wkv_record(uint32_t module, uint32_t job) {
    return "engram." + std::to_string(module) + ".wkv.job." + std::to_string(job);
}

std::string dsv41_engram_gate_record(uint32_t module) {
    return "engram." + std::to_string(module) + ".gate";
}
constexpr uint32_t dsv41_engram_wkv_set_files = TT_DSV41_ENGRAM_MODULES * TT_DSV41_BLOCK_CHIPS;

// A module's gate weights on the columns of `place` from its q_weight and k_weight ([stream][TT_DSV41_DIM]): their
// product, as the release takes them (inference/model.py, Engram.forward), [chunk][stream][128].
std::vector<float> dsv41_engram_gate_weights(const std::vector<float> &q, const std::vector<float> &k, uint32_t place) {
    std::vector<float> w(TT_DSV41_HC_K);
    for (uint32_t at = 0; at < TT_DSV41_HC_K; ++at) {
        const uint32_t chunk = at / TT_DSV41_MHC_K, stream = at / TT_DSV41_MHC_COLS % TT_DSV41_MHC_STREAMS;
        const size_t from =
            size_t(stream) * TT_DSV41_DIM + place * TT_DSV41_SLICE + chunk * TT_DSV41_MHC_COLS + at % TT_DSV41_MHC_COLS;
        w[at] = q[from] * k[from];
    }
    return w;
}

// The set's files from the release, which with `weights` (dsv41_weights') must outlive their records.
std::vector<Dsv41SetFile> dsv41_engram_wkv_files(const SafetensorsSet &checkpoint,
                                                 const std::vector<Dsv41Weight> &weights) {
    constexpr uint64_t part_bytes = TT_DSV41_ENGRAM_WKV_PART_BYTES;
    static_assert(TT_DSV41_ENGRAM_LOOKUPS * dsv41_shared_w_section_bytes(TT_DSV41_ENGRAM_ROW_CHUNKS) ==
                      TT_DSV41_WKV_PARTS * part_bytes &&
                  TT_DSV41_WKV_JOBS * TT_DSV41_WKV_PARTS == TT_DSV41_ENGRAM_WKV_PARTS);
    std::vector<Dsv41SetFile> files;
    for (uint32_t at = 0; at < dsv41_engram_wkv_set_files; ++at) {
        const uint32_t module = at / TT_DSV41_BLOCK_CHIPS, place = at % TT_DSV41_BLOCK_CHIPS;
        const uint32_t layer = dsv41_engram_module_layers[module];
        const std::string engram = "layers." + std::to_string(layer) + ".engram.";
        const Dsv41LayerRows rows = dsv41_release_rows(checkpoint, weights, layer);
        std::vector<Dsv41ShareRecord> records;
        for (uint32_t job = 0; job < TT_DSV41_WKV_JOBS; ++job) {
            // A job's sections are made once for its parts in turn and let go with the last.
            const auto sections = std::make_shared<std::vector<uint8_t>>();
            records.push_back({dsv41_engram_wkv_record(module, job), ttq_format_dsv41_table, TT_DSV41_WKV_PARTS,
                               part_bytes, [rows, place, job, sections](uint64_t part) {
                                   if (sections->empty()) {
                                       *sections = dsv41_job_sections(rows, place, TT_DSV41_SHARED_WKV, job);
                                   }
                                   const auto first = sections->begin() + ptrdiff_t(part * part_bytes);
                                   const std::vector<uint8_t> bytes(first, first + ptrdiff_t(part_bytes));
                                   if (part + 1u == TT_DSV41_WKV_PARTS) {
                                       *sections = {};
                                   }
                                   return bytes;
                               }});
        }
        const std::initializer_list<uint64_t> shape = {TT_DSV41_MHC_STREAMS, TT_DSV41_DIM};
        const std::vector<float> gate =
            dsv41_engram_gate_weights(dsv41_row_bf16(checkpoint, engram + "q_weight", shape),
                                      dsv41_row_bf16(checkpoint, engram + "k_weight", shape), place);
        records.push_back({dsv41_engram_gate_record(module), ttq_format_dsv41_table, 1, dsv41_dram_engram_gate_bytes,
                           [gate](uint64_t) { return dsv41_table_bytes(gate.data(), gate.size()); }});
        files.push_back({dsv41_engram_wkv_name(module, place), std::move(records)});
    }
    return files;
}

// Engram's token map, a set under the shares (dsv41-load --engram-map): one file, one record, a part a 64 B line
// of 16 tokens' compressed ids, 32 bits each, as dsv41_engram_map_dram holds them on channel 0.
constexpr uint32_t dsv41_engram_map_line = 16u;
constexpr const char *dsv41_engram_map_name = "token_map.ttq";
constexpr const char *dsv41_engram_map_record = "engram.token_map";
static_assert(TT_DSV41_VOCAB % dsv41_engram_map_line == 0u);

std::string dsv41_engram_map_directory(const std::string &shares) {
    return shares + "/engram_map";
}

// The release's token map from the file at `path` (tools/dsv41_token_map.py's: a little-endian uint32 a token).
std::vector<uint32_t> dsv41_read_token_map(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<uint32_t> map(TT_DSV41_VOCAB);
    in.read((char *)map.data(), std::streamsize(map.size() * 4u));
    const auto compressed = [](uint32_t id) { return id < TT_DSV41_ENGRAM_COMPRESSED_VOCAB; };
    if (!in || in.peek() != std::ifstream::traits_type::eof() || !std::all_of(map.begin(), map.end(), compressed)) {
        throw std::runtime_error("dsv41 load: " + path + " does not hold a compressed id under " +
                                 std::to_string(TT_DSV41_ENGRAM_COMPRESSED_VOCAB) + " for each of the vocabulary's " +
                                 std::to_string(TT_DSV41_VOCAB) + " tokens");
    }
    return map;
}

std::vector<Dsv41SetFile> dsv41_engram_map_files(const std::shared_ptr<const std::vector<uint32_t>> &map) {
    return {{dsv41_engram_map_name,
             {{dsv41_engram_map_record, ttq_format_dsv41_table, map->size() / dsv41_engram_map_line,
               dsv41_engram_map_line * 4u, [map](uint64_t line) {
                   return dsv41_table_bytes(&(*map)[line * dsv41_engram_map_line], dsv41_engram_map_line);
               }}}}};
}

// Row `row` of Engram module `module`'s lookup `lookup`'s bucket from its set under `shares`, as a load lays it
// in its chip's DRAM (dsv41_engram_bucket_pieces).
Dsv41EngramRow dsv41_share_engram_row(const std::string &shares, uint32_t module, uint32_t lookup, uint32_t row) {
    const uint32_t channel = row % dsv41_dram_channels;
    const std::string path =
        dsv41_engram_bucket_directory(shares, module, lookup) + "/" + dsv41_engram_bucket_name(channel);
    const std::vector<uint8_t> held =
        dsv41_read_parts(path, dsv41_engram_bucket_record(channel), row / dsv41_dram_channels, 1);
    Dsv41EngramRow bytes;
    if (held.size() != bytes.size()) {
        throw std::runtime_error("dsv41 step: " + path + " holds no row of " + std::to_string(bytes.size()) + " B");
    }
    std::copy(held.begin(), held.end(), bytes.begin());
    return bytes;
}

// Token `token`'s compressed id from the token map's set under `shares`, as a load lays it (dsv41_engram_map_piece).
uint32_t dsv41_share_engram_map(const std::string &shares, uint32_t token) {
    const std::string path = dsv41_engram_map_directory(shares) + "/" + dsv41_engram_map_name;
    if (token >= TT_DSV41_VOCAB) {
        throw std::runtime_error("dsv41 step: " + path + " holds no id for token " + std::to_string(token));
    }
    const std::vector<uint8_t> line = dsv41_read_parts(path, dsv41_engram_map_record, token / dsv41_engram_map_line, 1);
    uint32_t id;
    std::memcpy(&id, &line.at(token % dsv41_engram_map_line * 4u), sizeof(id));
    return id;
}

// The drafter's ring matrices, a set under the shares (dsv41-load --rings): a file a block place, a record a stage,
// the place's column job's sections of the stage's matrix (dsv41_ring_sections), a part one of dsv41_rings_w_dram's.
std::string dsv41_rings_directory(const std::string &shares) {
    return shares + "/rings";
}

std::string dsv41_rings_name(uint32_t place) {
    return "place" + std::to_string(place) + ".rings.ttq";
}

std::string dsv41_rings_record(uint32_t stage) {
    return "rings.stage." + std::to_string(stage);
}

constexpr size_t dsv41_ring_k = size_t(TT_DSV41_DRAFT_STAGES) * TT_DSV41_DIM;

// Stage `stage`'s ring matrix from the release: its attn.wkv times main_norm's
// weight times main_proj, [TT_DSV41_HEAD_DIM][dsv41_ring_k], so that kv_norm of it on the three means is the ring's
// row: main_norm's row scale cancels under kv_norm. From the exact shipped values (dsv41_shipped_rows, the BF16
// weight), each product and a row's sums in double in the order of main_proj's rows, then to F32.
std::vector<float> dsv41_ring_matrix(const SafetensorsSet &checkpoint, uint32_t stage) {
    if (stage >= TT_DSV41_DRAFT_STAGES) {
        throw std::runtime_error("dsv41 load: the drafter has no stage " + std::to_string(stage));
    }
    constexpr size_t dim = TT_DSV41_DIM, rows = TT_DSV41_HEAD_DIM;
    const std::string first = dsv41_block_prefix(dsv41_dram_layers);
    const std::vector<float> wkv =
        dsv41_shipped_rows(checkpoint, dsv41_block_prefix(dsv41_dram_layers + stage) + "attn.wkv.weight", 0, rows);
    const std::vector<float> norm = dsv41_row_bf16(checkpoint, first + "main_norm.weight", {dim});
    const std::vector<float> proj = dsv41_shipped_rows(checkpoint, first + "main_proj.weight", 0, dim);
    if (wkv.size() != rows * dim || proj.size() != dim * dsv41_ring_k) {
        throw std::runtime_error("dsv41 load: the drafter's wkv or main_proj is not its shape");
    }
    std::vector<float> matrix(rows * dsv41_ring_k);
    host_parallel(rows, [&](size_t row) {
        std::vector<double> sums(dsv41_ring_k);
        for (size_t j = 0; j < dim; ++j) {
            const double scaled = double(wkv[row * dim + j]) * double(norm[j]);
            const float *from = &proj[j * dsv41_ring_k];
            for (size_t k = 0; k < dsv41_ring_k; ++k) {
                sums[k] += scaled * double(from[k]);
            }
        }
        std::transform(sums.begin(), sums.end(), &matrix[row * dsv41_ring_k], [](double v) { return float(v); });
    });
    return matrix;
}

// The set's files from the stages' matrices (`matrices`, [stage], dsv41_ring_matrix).
std::vector<Dsv41SetFile> dsv41_rings_files(const std::shared_ptr<const std::vector<std::vector<float>>> &matrices) {
    constexpr uint64_t part_bytes = TT_DSV41_ENGRAM_WKV_PART_BYTES;
    std::vector<Dsv41SetFile> files;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        std::vector<Dsv41ShareRecord> records;
        for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
            // A job's sections are made once for its parts in turn and let go with the last.
            const auto sections = std::make_shared<std::vector<uint8_t>>();
            records.push_back({dsv41_rings_record(stage), ttq_format_dsv41_sections, TT_DSV41_RINGS_PARTS, part_bytes,
                               [matrices, place, stage, sections](uint64_t part) {
                                   if (sections->empty()) {
                                       *sections = dsv41_ring_sections(matrices->at(stage), place);
                                   }
                                   const auto from = sections->begin() + ptrdiff_t(part * part_bytes);
                                   const std::vector<uint8_t> bytes(from, from + ptrdiff_t(part_bytes));
                                   if (part + 1u == TT_DSV41_RINGS_PARTS) {
                                       *sections = {};
                                   }
                                   return bytes;
                               }});
        }
        files.push_back({dsv41_rings_name(place), std::move(records)});
    }
    return files;
}

// The head's weights, a set under the shares (dsv41-load --head): a file a block place, the vocabulary's tiles of
// the place (dsv41_dram_head_tiles of 16 rows, the block's from tile place * dsv41_dram_head_tiles), a part a tile's
// part of K (TT_DSV41_LOGITS_PARTS a tile, a place's slice of the columns each) as a BF16 weight section holds a tile
// of it: [K chunk][vocabulary row][k].
std::string dsv41_head_directory(const std::string &shares) {
    return shares + "/head";
}

std::string dsv41_head_name(uint32_t place) {
    return "place" + std::to_string(place) + ".head.ttq";
}

std::string dsv41_head_record(uint32_t place) {
    return "head.weight.place." + std::to_string(place);
}

constexpr uint32_t dsv41_head_part_bytes = dsv41_dram_head_unit_bytes(TT_EP32_WEIGHTS_BF16);
static_assert(dsv41_head_part_bytes == TT_DSV41_LOGITS_PART_CHUNKS * 512u &&
              TT_DSV41_LOGITS_PART_CHUNKS * TT_MVMUL_TILE_DIM == TT_DSV41_SLICE);

// `values` BF16 values of a vocabulary matrix's row `row` from its column `column`, to `to`.
using Dsv41VocabularyRows = std::function<void(uint64_t row, uint64_t column, uint64_t values, uint8_t *to)>;

// The rows of the release's BF16 tensor `tensor`, [dsv41_dram_vocab][`k`], in `checkpoint`, which must outlive them.
Dsv41VocabularyRows dsv41_release_vocabulary(const SafetensorsSet &checkpoint, const char *tensor, uint64_t k) {
    const uint64_t shape[] = {dsv41_dram_vocab, k};
    const SafetensorsTensor &matrix = checkpoint.require(tensor, st_bf16, shape);
    return [&checkpoint, &matrix, k](uint64_t row, uint64_t column, uint64_t values, uint8_t *to) {
        checkpoint.read(matrix, (row * k + column) * 2u, values * 2u, to);
    };
}

// A vocabulary matrix by block place from its rows `rows`: a file a place (`name`, its record `record`), the
// vocabulary's tiles of the place, a part a tile's part of K (`parts` a tile, `chunks` K chunks each) as a BF16
// weight section holds a tile of it: [K chunk][vocabulary row][k].
std::vector<Dsv41SetFile> dsv41_vocabulary_files(const Dsv41VocabularyRows &rows, uint32_t parts, uint32_t chunks,
                                                 std::string (*name)(uint32_t), std::string (*record)(uint32_t)) {
    constexpr uint32_t chunk_bytes = dsv41_logits_tile_bytes(TT_EP32_WEIGHTS_BF16);
    const uint64_t part_k = uint64_t(chunks) * TT_MVMUL_TILE_DIM;
    std::vector<Dsv41SetFile> files;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        files.push_back({name(place),
                         {{record(place), ttq_format_dsv41_table, uint64_t(dsv41_dram_head_tiles) * parts,
                           chunks * chunk_bytes, [rows, place, parts, chunks, part_k](uint64_t at) {
                               const uint64_t tile = place * dsv41_dram_head_tiles + at / parts;
                               std::vector<uint8_t> bytes(chunks * chunk_bytes), slice(part_k * 2u);
                               for (uint32_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
                                   rows(tile * TT_MVMUL_TILE_DIM + row, at % parts * part_k, part_k, slice.data());
                                   for (uint32_t c = 0; c < chunks; ++c) {
                                       std::memcpy(&bytes[c * chunk_bytes + row * 32u], &slice[c * 32u], 32u);
                                   }
                               }
                               return bytes;
                           }}}});
    }
    return files;
}

// The set's files from the release's head.weight, which must outlive their records.
std::vector<Dsv41SetFile> dsv41_head_files(const SafetensorsSet &checkpoint) {
    return dsv41_vocabulary_files(dsv41_release_vocabulary(checkpoint, "head.weight", TT_DSV41_DIM),
                                  TT_DSV41_LOGITS_PARTS, TT_DSV41_LOGITS_PART_CHUNKS, dsv41_head_name,
                                  dsv41_head_record);
}

// The drafter's Markov head's two tables (mtp.2.markov_head: a turn's bias is head times embed's row of the token
// before), a set under the shares (dsv41-load --markov), BF16 as the release ships
// them. embed by token over the channels, as the embedding: a file a channel, a part a token's row. head by block
// place, as the head's weights: a file a place, a part a vocabulary tile of the place, its K whole in one part.
constexpr const char *dsv41_markov_embed_tensor = "mtp.2.markov_head.embed.weight";
constexpr const char *dsv41_markov_head_tensor = "mtp.2.markov_head.head.weight";

std::string dsv41_markov_directory(const std::string &shares) {
    return shares + "/markov";
}

std::string dsv41_markov_embed_name(uint32_t channel) {
    return "channel" + std::to_string(channel) + ".markov_embed.ttq";
}

std::string dsv41_markov_embed_record(uint32_t channel) {
    return "markov_head.embed.weight.channel." + std::to_string(channel);
}

std::string dsv41_markov_head_name(uint32_t place) {
    return "place" + std::to_string(place) + ".markov_head.ttq";
}

std::string dsv41_markov_head_record(uint32_t place) {
    return "markov_head.head.weight.place." + std::to_string(place);
}

std::vector<Dsv41SetFile> dsv41_markov_embed_files(const std::shared_ptr<const std::vector<uint16_t>> &embed,
                                                   uint32_t rows) {
    return dsv41_token_table_files(embed, rows, dsv41_dram_markov_rank, dsv41_markov_embed_name,
                                   dsv41_markov_embed_record);
}

std::vector<Dsv41SetFile> dsv41_markov_head_files(const Dsv41VocabularyRows &head) {
    return dsv41_vocabulary_files(head, 1u, dsv41_dram_markov_chunks, dsv41_markov_head_name, dsv41_markov_head_record);
}

// Writes a set and says what it came to.
void dsv41_write_named_set(const char *what, const std::string &directory, const std::vector<Dsv41SetFile> &files) {
    const auto begin = std::chrono::steady_clock::now();
    uint64_t bytes = 0;
    for (const Dsv41ShareFile &file : dsv41_write_set(directory, files)) {
        bytes += file.bytes;
    }
    std::printf("%s: %zu files, %.2f MB under %s, %.1f s\n", what, files.size(), double(bytes) / 1e6, directory.c_str(),
                seconds_since(begin, std::chrono::steady_clock::now()));
}

// --engram-bucket: a bucket's set under `shares`, with the conversion's rate and the pack's error.
void dsv41_write_engram_bucket(const char *checkpoint_path, const std::string &shares, uint32_t module, uint32_t lookup,
                               uint32_t threads) {
    const auto begin = std::chrono::steady_clock::now();
    const SafetensorsSet checkpoint(checkpoint_path);
    const Dsv41EngramBucketRows bucket = dsv41_engram_bucket(checkpoint, module, lookup, threads);
    const double seconds = seconds_since(begin, std::chrono::steady_clock::now());
    const QuantError &e = bucket.error;
    std::printf("Engram module %u lookup %u: %zu rows packed on %u threads in %.1f s (%.2f M rows/s, %.2f GB read)\n",
                module, lookup, bucket.rows->size() / TT_DSV41_ENGRAM_ROW_BYTES, threads, seconds,
                double(bucket.rows->size() / TT_DSV41_ENGRAM_ROW_BYTES) / 1e6 / seconds,
                double(checkpoint.bytes_read()) / 1e9);
    std::printf("BFP8 against the release's values: %" PRIu64 " values, rel RMS %.4f %%, bias %.4f %%, inexact "
                "sections %.2f %%, clamped %.1f ppm, flushed %.1f ppm, max abs %.3g\n",
                e.values, 100.0 * e.relative_rms(), 100.0 * e.relative_bias(),
                100.0 * double(e.inexact_sections) / double(e.sections), 1e6 * double(e.clamped) / double(e.values),
                1e6 * double(e.flushed) / double(e.values), e.max_abs);
    dsv41_write_named_set("the bucket", dsv41_engram_bucket_directory(shares, module, lookup),
                          dsv41_engram_bucket_files(bucket.rows));
}

// --markov: the set under `shares` from the release, embed's channels' files and head's places'.
void dsv41_write_markov(const char *checkpoint_path, const std::string &shares) {
    const SafetensorsSet checkpoint(checkpoint_path);
    const auto embed = std::make_shared<std::vector<uint16_t>>(
        dsv41_row_bf16_bits(checkpoint, dsv41_markov_embed_tensor, {dsv41_dram_vocab, dsv41_dram_markov_rank}));
    std::vector<Dsv41SetFile> files = dsv41_markov_embed_files(embed, dsv41_dram_vocab);
    for (Dsv41SetFile &file : dsv41_markov_head_files(
             dsv41_release_vocabulary(checkpoint, dsv41_markov_head_tensor, dsv41_dram_markov_rank))) {
        files.push_back(std::move(file));
    }
    dsv41_write_named_set("the drafter's Markov tables", dsv41_markov_directory(shares), files);
}

// --rings: the ring matrices' set under `shares` from the release.
void dsv41_write_rings(const char *checkpoint_path, const std::string &shares) {
    const SafetensorsSet checkpoint(checkpoint_path);
    const auto matrices = std::make_shared<std::vector<std::vector<float>>>();
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        matrices->push_back(dsv41_ring_matrix(checkpoint, stage));
    }
    dsv41_write_named_set("the drafter's ring matrices", dsv41_rings_directory(shares), dsv41_rings_files(matrices));
}

// --ring-matrix: stage `stage`'s matrix before its pack, F32 row-major to `path`: what a reference's own product is
// compared with.
void dsv41_dump_ring_matrix(const char *checkpoint_path, uint32_t stage, const char *path) {
    const std::vector<float> matrix = dsv41_ring_matrix(SafetensorsSet(checkpoint_path), stage);
    std::ofstream out(path, std::ios::binary);
    out.write((const char *)matrix.data(), std::streamsize(matrix.size() * 4u));
    out.close();
    if (!out) {
        throw std::runtime_error(std::string("dsv41 load: cannot write ") + path);
    }
}

// --engram-rows: the row of bucket (`module`, `lookup`) that the state's step looked up, read from the bucket's set
// under `shares`, against the reference's record of it (the release's values): it must be their pack bit for bit.
void dsv41_check_engram_row(const std::string &shares, const std::string &state, uint32_t module, uint32_t lookup) {
    if (module >= TT_DSV41_ENGRAM_MODULES || lookup >= TT_DSV41_ENGRAM_LOOKUPS) {
        throw std::runtime_error("dsv41 load: an Engram bucket is a module below 2 and a lookup below 24");
    }
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    const SafetensorsSet decode(dsv41_state_decode(state, dsv41_state_device_set).c_str());
    const std::string l = "L" + std::to_string(dsv41_engram_module_layers[module]) + ".engram.";
    const std::vector<int64_t> ids =
        dsv41_row_as<int64_t>(dsv41_row_read(decode, l + "rows", st_i64, {1, TT_DSV41_ENGRAM_LOOKUPS}));
    const std::vector<float> x =
        dsv41_row_bf16(decode, l + "x", {1, TT_DSV41_ENGRAM_LOOKUPS, TT_DSV41_ENGRAM_ROW_VALUES});
    const uint64_t row = uint64_t(ids[lookup]) - layout.offset[module][lookup];
    if (row >= layout.hash[module].prime[lookup]) {
        throw std::runtime_error("dsv41 load: the reference's row " + std::to_string(ids[lookup]) +
                                 " is not in module " + std::to_string(module) + "'s lookup " + std::to_string(lookup));
    }
    const uint32_t channel = uint32_t(row % dsv41_dram_channels);
    const Dsv41EngramRow held = dsv41_share_engram_row(shares, module, lookup, uint32_t(row));
    const float *want = &x[size_t(lookup) * TT_DSV41_ENGRAM_ROW_VALUES];
    Dsv41StateDiff diff;
    bool packed = true;
    for (uint32_t chunk = 0; chunk < TT_DSV41_ENGRAM_ROW_CHUNKS; ++chunk) {
        uint8_t exponent = 0, datums[16];
        float got[16];
        pack_bfp8_section(want + chunk * 16u, &exponent, datums);
        packed = packed && exponent == held[dsv41_engram_row_exponent(chunk)] &&
                 std::memcmp(datums, &held[dsv41_engram_row_datums(chunk)], 16) == 0;
        for (uint32_t v = 0; v < 16u; ++v) {
            got[v] = bf16_to_fp32(
                dsv41_bfp8_value(held[dsv41_engram_row_exponent(chunk)], held[dsv41_engram_row_datums(chunk) + v]));
        }
        dsv41_state_diff(diff, want + chunk * 16u, got, 16);
    }
    std::printf("module %u lookup %u: the step's row %" PRIu64 " of the bucket (the table's %" PRId64 "), channel %u\n",
                module, lookup, row, ids[lookup], channel);
    std::printf("%-58s %12s %12s %10s %10s %10s\n", "the second against the first", "values", "other bits", "rms %",
                "bias %", "largest");
    dsv41_state_line("the reference's row, the set's row", diff);
    if (!packed) {
        throw std::runtime_error("dsv41 load: the set's row is not the pack of the reference's values");
    }
    std::printf("the set's row is the pack of the reference's values, bit for bit\n");
}

// The digests of a set's files in `names`' order, from its manifest.
std::vector<Sha256::Digest> dsv41_set_digests(const std::string &directory, const std::vector<std::string> &names,
                                              size_t files) {
    const std::vector<Dsv41ShareFile> manifest = dsv41_read_set(directory, files);
    std::vector<Sha256::Digest> digests;
    for (const std::string &name : names) {
        digests.push_back(dsv41_manifest_digest(manifest, name));
    }
    return digests;
}

// What a chip at `place` holds beside its layer weights, by its share files' digests: each layer's tables of the
// place, the embedding's channels, the RoPE tables' tiles, the compressors' layers.
std::vector<Sha256::Digest> dsv41_table_digests(const std::string &shares, uint32_t place) {
    std::vector<Sha256::Digest> digests;
    const auto add = [&](const std::string &directory, const std::vector<std::string> &names, size_t files) {
        const std::vector<Sha256::Digest> more = dsv41_set_digests(directory, names, files);
        digests.insert(digests.end(), more.begin(), more.end());
    };
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        add(dsv41_tables_directory(shares, layer), {dsv41_tables_name(place)}, TT_DSV41_BLOCK_CHIPS);
    }
    std::vector<std::string> embedding;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        embedding.push_back(dsv41_embedding_name(channel));
    }
    add(dsv41_embedding_directory(shares), embedding, embedding.size());
    std::vector<std::string> rope;
    for (uint32_t at = 0; at < dsv41_rope_kinds * TT_DSV41_SHARED_TILES; ++at) {
        rope.push_back(dsv41_rope_name(at / TT_DSV41_SHARED_TILES, at % TT_DSV41_SHARED_TILES));
    }
    add(dsv41_rope_directory(shares), rope, rope.size());
    std::vector<std::string> compress;
    for (const uint32_t layer : dsv41_compress_layers()) {
        compress.push_back(dsv41_compress_name(layer));
    }
    add(dsv41_compress_directory(shares), compress, compress.size());
    return digests;
}

// A chip's share files' digests of `layers` layer slots from `first`, from the manifests under `shares`: a slot's
// layer's experts' file, then its place's sections' of the slot's attention's layer (dsv41_dram_slot_attention).
std::vector<Sha256::Digest> dsv41_chip_digests(const std::string &shares, uint32_t chip, uint32_t place, uint32_t first,
                                               uint32_t layers) {
    std::vector<Sha256::Digest> digests;
    for (uint32_t layer = first; layer < first + layers; ++layer) {
        const uint32_t attention = dsv41_dram_slot_attention(layer);
        digests.push_back(
            dsv41_manifest_digest(dsv41_read_manifest(shares, layer), dsv41_experts_path(shares, layer, chip)));
        digests.push_back(dsv41_manifest_digest(dsv41_read_manifest(shares, attention),
                                                dsv41_sections_path(shares, attention, place)));
    }
    return digests;
}

// Every chip's experts' file's digest of layer `layer`, from its manifest under `shares`.
std::vector<Sha256::Digest> dsv41_experts_digests(const std::string &shares, uint32_t layer) {
    const std::vector<Dsv41ShareFile> manifest = dsv41_read_manifest(shares, layer);
    std::vector<Sha256::Digest> digests;
    for (uint32_t chip = 0; chip < TT_EP32_CHIPS; ++chip) {
        digests.push_back(dsv41_manifest_digest(manifest, dsv41_experts_path(shares, layer, chip)));
    }
    return digests;
}

// What a load laid by a table adds to a chip's digests: the table's id, then every chip's experts' file of every
// layer, since a slot may hold any chip's expert.
std::vector<Sha256::Digest> dsv41_placed_digests(const std::string &shares, const Dsv41Places &places) {
    std::vector<Sha256::Digest> digests = {places.id};
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        const std::vector<Sha256::Digest> experts = dsv41_experts_digests(shares, layer);
        digests.insert(digests.end(), experts.begin(), experts.end());
    }
    return digests;
}

// What a whole load holds of the head (dsv41_head_extents): its place's file of the set, and where the layout by
// `head_table` puts each member's sections, as a digest of the layout's records. A load laid by one table is not
// another's.
std::vector<Sha256::Digest> dsv41_head_digests(const std::string &shares, uint32_t place, const Dsv41MoePlan &plan,
                                               uint32_t head_table) {
    const std::vector<TtDsv41HeadMember> members = dsv41_head_layout(plan, head_table).members;
    const uint64_t words[] = {head_table, dsv41_dram_head(TT_EP32_WEIGHTS_BF16).addr, members.size()};
    Sha256 sha;
    sha.add(words, sizeof(words));
    sha.add(members.data(), members.size() * sizeof(TtDsv41HeadMember));
    return {dsv41_set_digests(dsv41_head_directory(shares), {dsv41_head_name(place)}, TT_DSV41_BLOCK_CHIPS).front(),
            sha.finish()};
}

// What a load's signature word says of its ring matrices or of one of Engram's tables where a bench's says 1
// (dsv41_rings_signature, dsv41_engram_signature): the release's, of the set's files whose digest follows.
constexpr uint32_t dsv41_signature_release = 2u;

// What a load leaves where a bench leaves `synthetic`, its synthetic bytes' signature: the bench's words with the
// release's mark and the digest of the set's files the load laid there.
std::array<uint32_t, 16> dsv41_release_signature(std::array<uint32_t, 16> synthetic, const Sha256::Digest &digest) {
    synthetic[1] = dsv41_signature_release;
    std::memcpy(&synthetic[8], digest.data(), digest.size());
    return synthetic;
}
static_assert(sizeof(Sha256::Digest) == 8u * sizeof(uint32_t));

// What a load leaves after a chip's ring matrices, in the part past the last: the release's signature of the
// place's file of the set.
std::array<uint32_t, 16> dsv41_rings_release_signature(uint32_t place, const Sha256::Digest &digest) {
    return dsv41_release_signature(dsv41_rings_signature(place), digest);
}

// The ring matrices' file of `place` in the set under `shares`, by its manifest.
Sha256::Digest dsv41_rings_digest(const std::string &shares, uint32_t place) {
    return dsv41_set_digests(dsv41_rings_directory(shares), {dsv41_rings_name(place)}, TT_DSV41_BLOCK_CHIPS).front();
}

// The Markov tables' files a chip at `place` holds, in the set's directory: its place's of head, then embed's
// channels'.
std::vector<std::string> dsv41_markov_names(uint32_t place) {
    std::vector<std::string> names = {dsv41_markov_head_name(place)};
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        names.push_back(dsv41_markov_embed_name(channel));
    }
    return names;
}
constexpr uint32_t dsv41_markov_set_files = TT_DSV41_BLOCK_CHIPS + dsv41_dram_channels;

// What a load with the drafter (dsv41-load --drafter) adds to a chip's digests: a tag of how the drafter is laid
// with the addresses it is laid from, each stage's files (its layer slot's experts' of the chip, its place's
// sections' and tables'), then the place's ring matrices' and the Markov tables' (dsv41_markov_names).
std::vector<Sha256::Digest> dsv41_drafter_digests(const std::string &shares, uint32_t chip, uint32_t place) {
    const char tag[] = "dsv41 drafter 3: a stage's own experts in its slot's lanes as a backbone slot's, its sections "
                       "and its tables' rows as a layer's, its router laid as the backbone's, its end's norm after "
                       "the model's final norm; the ring matrices' parts and their signature; the Markov head's "
                       "head as the head's third set through its members' lanes, its embed by token";
    const uint64_t words[] = {dsv41_dram_draft_expert_addr(0, 0),
                              dsv41_dram_draft_expert_stride,
                              dsv41_dram_draft_chip_experts,
                              dsv41_rings_w_dram(0),
                              TT_DSV41_RINGS_W_PARTS,
                              TT_DSV41_ENGRAM_WKV_PART_BYTES,
                              dsv41_dram_draft_final_norm().addr,
                              dsv41_dram_markov_head().addr,
                              dsv41_dram_markov_head_unit_bytes,
                              dsv41_dram_markov_embed().addr,
                              dsv41_dram_markov_embed_row_bytes};
    Sha256 sha;
    sha.add(tag, sizeof(tag));
    sha.add(words, sizeof(words));
    std::vector<Sha256::Digest> digests = {sha.finish()};
    for (uint32_t layer = dsv41_dram_layers; layer < dsv41_dram_slots; ++layer) {
        const std::vector<Dsv41ShareFile> manifest = dsv41_read_manifest(shares, layer);
        digests.push_back(dsv41_manifest_digest(manifest, dsv41_experts_path(shares, layer, chip)));
        digests.push_back(dsv41_manifest_digest(manifest, dsv41_sections_path(shares, layer, place)));
        digests.push_back(
            dsv41_set_digests(dsv41_tables_directory(shares, layer), {dsv41_tables_name(place)}, TT_DSV41_BLOCK_CHIPS)
                .front());
    }
    digests.push_back(dsv41_rings_digest(shares, place));
    const std::vector<Sha256::Digest> markov =
        dsv41_set_digests(dsv41_markov_directory(shares), dsv41_markov_names(place), dsv41_markov_set_files);
    digests.insert(digests.end(), markov.begin(), markov.end());
    return digests;
}

// One of Engram's tables a chip holds: its set, the set's files the chip holds, and where its writer leaves a
// signature after them (a bench's `synthetic` words, a load's dsv41_release_signature of them).
struct Dsv41EngramTable {
    std::string directory;
    uint32_t files;
    std::vector<std::string> names;
    std::array<uint32_t, 16> synthetic;
    uint32_t channel;
    uint64_t addr;
};

// The buckets among Engram's tables of the chip at grid place `place`: a module's lookup's by
// dsv41_engram_place_lookup, a file a channel. A farm chip holds these alone (dsv41_reload_farm_buckets).
std::vector<Dsv41EngramTable> dsv41_engram_bucket_tables(const std::string &shares, uint32_t place) {
    std::vector<std::string> channels;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        channels.push_back(dsv41_engram_bucket_name(channel));
    }
    std::vector<Dsv41EngramTable> tables;
    for (const Dsv41EngramBucket &bucket : dsv41_engram_buckets(dsv41_step_engram_layout(), place)) {
        tables.push_back({dsv41_engram_bucket_directory(shares, bucket.module, bucket.lookup), dsv41_dram_channels,
                          channels, dsv41_engram_signature(bucket), 0u,
                          TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(bucket.module)});
    }
    return tables;
}

// Engram's tables of the chip at grid place `place`: its buckets (a module's lookup's by
// dsv41_engram_place_lookup, a file a channel), the token map, and its block place's wkv sections with the gate
// weights (a file a module).
std::vector<Dsv41EngramTable> dsv41_engram_held(const std::string &shares, uint32_t place) {
    std::vector<std::string> modules;
    const uint32_t block_place = place % TT_DSV41_BLOCK_CHIPS;
    for (uint32_t module = 0; module < TT_DSV41_ENGRAM_MODULES; ++module) {
        modules.push_back(dsv41_engram_wkv_name(module, block_place));
    }
    std::vector<Dsv41EngramTable> tables = dsv41_engram_bucket_tables(shares, place);
    tables.push_back({dsv41_engram_map_directory(shares),
                      1u,
                      {dsv41_engram_map_name},
                      dsv41_token_map_signature,
                      0u,
                      dsv41_engram_map_dram(TT_DSV41_VOCAB)});
    tables.push_back({dsv41_engram_wkv_directory(shares), dsv41_engram_wkv_set_files, modules,
                      dsv41_wkv_signature(block_place), TT_DSV41_ENGRAM_WKV_PARTS % dsv41_dram_channels,
                      dsv41_engram_wkv_dram(TT_DSV41_ENGRAM_MODULES - 1u, TT_DSV41_ENGRAM_WKV_PARTS)});
    return tables;
}

// What a load with Engram (dsv41-load --engram) adds to the digests of the chip at grid place `place`: a tag of how
// Engram is laid with the addresses it is laid from, then each of the chip's tables' files' (dsv41_engram_held).
std::vector<Sha256::Digest> dsv41_engram_digests(const std::string &shares, uint32_t place) {
    const char tag[] = "dsv41 engram 1: a bucket's rows by channel from its module's range's start, the token map on "
                       "channel 0, a module's wkv parts by channel and its gate weights on every channel; after each "
                       "its writer's signature with the release's mark";
    const uint64_t words[] = {TT_DSV41_ENGRAM_TABLE_DRAM_ADDR, TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES,
                              TT_DSV41_ENGRAM_ROW_BYTES,       dsv41_engram_map_dram(0u),
                              dsv41_engram_wkv_dram(0u, 0u),   TT_DSV41_ENGRAM_WKV_PART_BYTES,
                              dsv41_dram_engram_gate_addr(0u), place};
    Sha256 sha;
    sha.add(tag, sizeof(tag));
    sha.add(words, sizeof(words));
    std::vector<Sha256::Digest> digests = {sha.finish()};
    for (const Dsv41EngramTable &table : dsv41_engram_held(shares, place)) {
        const std::vector<Sha256::Digest> files = dsv41_set_digests(table.directory, table.names, table.files);
        digests.insert(digests.end(), files.begin(), files.end());
    }
    return digests;
}

// A signature a load writes: its words at `addr` of `channel`.
struct Dsv41Signature {
    std::array<uint32_t, 16> words;
    uint32_t channel;
    uint64_t addr;

    bool operator==(const Dsv41Signature &) const = default;
};

// What a load leaves after each of `tables`: the release's signature of the table's files, by the digest of their
// digests.
std::vector<Dsv41Signature> dsv41_table_signatures(const std::vector<Dsv41EngramTable> &tables) {
    std::vector<Dsv41Signature> signatures;
    for (const Dsv41EngramTable &table : tables) {
        Sha256 sha;
        for (const Sha256::Digest &digest : dsv41_set_digests(table.directory, table.names, table.files)) {
            sha.add(digest.data(), digest.size());
        }
        signatures.push_back({dsv41_release_signature(table.synthetic, sha.finish()), table.channel, table.addr});
    }
    return signatures;
}

// What a load with Engram leaves after each of the chip's tables (dsv41_engram_held).
std::vector<Dsv41Signature> dsv41_engram_signatures(const std::string &shares, uint32_t place) {
    return dsv41_table_signatures(dsv41_engram_held(shares, place));
}

// A chip's whole load's digests: its 40 layers' files, then its place's tables, the embedding, the RoPE tables and
// the compressors' wk and norms, and its share of the head laid by `head_table`; under a table of the experts'
// places what it adds (dsv41_placed_digests), so a load without one keeps its signature; with `drafter` what the
// drafter adds (dsv41_drafter_digests), and with `engram` (the chip's place on the grid) what Engram does
// (dsv41_engram_digests), so a load without either keeps its signature too.
std::vector<Sha256::Digest> dsv41_whole_digests(const std::string &shares, uint32_t chip, uint32_t place,
                                                const Dsv41MoePlan &plan, uint32_t head_table,
                                                const Dsv41Places &places, bool drafter,
                                                const std::optional<uint32_t> &engram) {
    std::vector<Sha256::Digest> digests = dsv41_chip_digests(shares, chip, place, 0, dsv41_dram_layers);
    const auto append = [&](const std::vector<Sha256::Digest> &more) {
        digests.insert(digests.end(), more.begin(), more.end());
    };
    append(dsv41_table_digests(shares, place));
    append(dsv41_head_digests(shares, place, plan, head_table));
    if (!places.experts.empty()) {
        append(dsv41_placed_digests(shares, places));
    }
    if (drafter) {
        append(dsv41_drafter_digests(shares, chip, place));
    }
    if (engram) {
        append(dsv41_engram_digests(shares, *engram));
    }
    return digests;
}

// The job of its role whose sections a role's member streams, and for a part role which part of the job's
// (dsv41_member_shared).
uint32_t dsv41_role_job(const Dsv41SharedRole &r) {
    return dsv41_parts(r.role)
               ? r.index / dsv41_parts(r.role)
               : r.index %
                     dsv41_shared_role_jobs(r.role, dsv41_shape(TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_BLOCK_CHIPS));
}

uint32_t dsv41_role_part(const Dsv41SharedRole &r) {
    return dsv41_parts(r.role) ? r.index % dsv41_parts(r.role) : 0u;
}

// The resident weights' signature of chip `chip` at place `place`: SHA-256 over what a load writes and where, so
// a chip whose DRAM holds the same signature (dsv41_dram_signature) holds the same bytes. The map's layer count
// and regions' bases; the chip and its place; where the experts' strips lie (their area's stride, each expert's
// lane and every strip's place in a lane) and the final norm's weight; every member's worker, expert, channel,
// address and stride; each of
// its jobs at `users` users a chip that streams weights, by its member, sections and offset in the member's
// layer; the channels with a plain RoPE tile; then what is loaded, by its share files' digests: the layer slots
// from `first` (dsv41_chip_digests; the tag names the slots' pairing, so a load laid before it is not this one),
// and with a whole load the place's tables, the embedding, the RoPE tables and the compressors' wk and norms
// (dsv41_table_digests). The users
// count only through that layout: a load serves every batch size that lays the same bytes at the same places.
Sha256::Digest dsv41_resident_signature(uint32_t chip, uint32_t place, uint32_t users, const Dsv41MoePlan &plan,
                                        uint32_t first, const std::vector<Sha256::Digest> &digests) {
    Sha256 sha;
    const auto add = [&](std::initializer_list<uint64_t> words) { sha.add(words.begin(), words.size() * 8u); };
    const char tag[] = "dsv41 resident weights 8: a slot's sections, its row's sinks, kv_norm and q_norm and its "
                       "compressors' wk and norms its attention's layer's; the experts' strips by rows; the "
                       "drafter's stages' slots after the layers'";
    sha.add(tag, sizeof(tag));
    add({dsv41_dram_layers, dsv41_dram_weights_base, dsv41_dram_stride_unit, dsv41_dram_embedding().addr,
         dsv41_dram_hc_base, dsv41_dram_tables_base, dsv41_dram_router_base, dsv41_dram_compress_base,
         dsv41_dram_plain_rope().addr, chip, place, plan.team, plan.members.size(), first, digests.size()});
    add({dsv41_dram_expert_stride, dsv41_dram_sections_base, TT_DSV41_EXPERT_LANE_BYTES, dsv41_dram_final_norm().addr});
    add({dsv41_dram_slots, dsv41_dram_draft_expert_stride});
    const std::vector<Dsv41Share> shares = dsv41_team_shares(plan.team);
    for (uint32_t e = 0; e < TT_DSV41_CHIP_EXPERTS; ++e) {
        add({dsv41_expert_lane(e)});
    }
    for (const Dsv41Matrix m : {dsv41_gate, dsv41_up, dsv41_down}) {
        for (uint32_t s = 0; s < (m == dsv41_down ? TT_DSV41_DOWN_STRIPS : TT_DSV41_HIDDEN_CHUNKS); ++s) {
            const Dsv41StripPlace strip = dsv41_strip_place(shares, 0, m, s);
            add({strip.channel, strip.offset});
        }
    }
    const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
    const std::vector<Dsv41MemberRange> ranges = dsv41_member_ranges(plan, roles);
    for (size_t i = 0; i < ranges.size(); ++i) {
        const Dsv41Member &m = plan.members[i];
        add({m.coord, m.expert, m.member, ranges[i].channel, ranges[i].addr, ranges[i].stride});
    }
    for (size_t r = 0; r < roles.size(); ++r) {
        if (dsv41_role_job_bytes(roles[r].role) != 0u) {
            add({roles[r].at, roles[r].role, dsv41_role_job(roles[r]), dsv41_role_part(roles[r]),
                 dsv41_role_offset(roles, r)});
        }
    }
    for (const Dsv41ChannelPrice &price : dsv41_price_channels(ranges)) {
        add({price.plain_rope});
    }
    for (const Sha256::Digest &digest : digests) {
        sha.add(digest.data(), digest.size());
    }
    return sha.finish();
}

// A chip's DRAM as a load sees it: a channel's bytes at an address. A device's go through the channel's endpoint
// (dsv41_device_dram), the test's are memory (dsv41_memory_dram).
struct Dsv41Dram {
    std::function<void(uint32_t channel, uint64_t addr, const uint8_t *data, size_t bytes)> write;
    std::function<void(uint32_t channel, uint64_t addr, uint8_t *data, size_t bytes)> read;
};

// What a chip's load places and where: the chip's index in the model (its experts are chip * TT_DSV41_CHIP_EXPERTS
// + e), its place in its block, its plan, its jobs at its users and each member's range.
struct Dsv41Placement {
    uint32_t chip;
    uint32_t place;
    uint32_t users;
    Dsv41MoePlan plan;
    std::vector<Dsv41SharedRole> roles;
    std::vector<Dsv41MemberRange> ranges;
    std::vector<Dsv41Share> shares; // A team's.
};

// Refuses a chip whose channel would pass its region's end.
Dsv41Placement dsv41_placement(uint32_t chip, uint32_t place, uint32_t users, const Dsv41MoePlan &plan) {
    Dsv41Placement p{chip,
                     place,
                     users,
                     plan,
                     dsv41_shared_roles(plan, users),
                     dsv41_member_ranges(plan, dsv41_shared_roles(plan, users)),
                     dsv41_team_shares(plan.team)};
    dsv41_require_channels("chip " + std::to_string(chip), dsv41_price_channels(p.ranges));
    return p;
}

// Where member `at`'s layer slot `slot` starts in its channel.
uint64_t dsv41_slot_addr(const Dsv41Placement &p, size_t at, uint32_t slot) {
    return p.ranges[at].addr + slot * p.ranges[at].stride;
}

// Bytes of a layer slot held in memory at their place in a chip's DRAM.
struct Dsv41SlotPiece {
    uint32_t channel;
    uint64_t addr;
    std::vector<uint8_t> bytes;
};

// Layer slot `slot` as the bench writes it: each of the chip's experts' `strips` as each channel holds them
// (dsv41_expert_lanes), then each member's jobs' `sections` (dsv41_member_shared).
std::vector<Dsv41SlotPiece> dsv41_slot_pieces(const Dsv41Placement &p, uint32_t slot, const Dsv41Strips &strips,
                                              const Dsv41Sections &sections) {
    std::vector<Dsv41SlotPiece> pieces;
    for (uint32_t e = 0; e < TT_DSV41_CHIP_EXPERTS; ++e) {
        uint32_t channel = 0;
        for (std::vector<uint8_t> &lane : dsv41_expert_lanes(p.shares, e, dsv41_chip_expert(strips, e))) {
            pieces.push_back({channel++, dsv41_dram_expert_addr(e, slot), std::move(lane)});
        }
    }
    for (size_t at = 0; at < p.plan.members.size(); ++at) {
        pieces.push_back({p.ranges[at].channel, dsv41_slot_addr(p, at, slot),
                          dsv41_member_shared(sections, p.roles, uint32_t(at), p.place)});
        if (pieces.back().bytes.size() != p.ranges[at].layer_bytes) {
            throw std::runtime_error("dsv41 load: member " + std::to_string(at) + "'s sections are " +
                                     std::to_string(pieces.back().bytes.size()) + " B a layer, its range holds " +
                                     std::to_string(p.ranges[at].layer_bytes));
        }
    }
    return pieces;
}

// Writes a layer slot's `pieces`. Returns their bytes.
uint64_t dsv41_place_layer(const Dsv41Dram &dram, const std::vector<Dsv41SlotPiece> &pieces) {
    uint64_t bytes = 0;
    for (const Dsv41SlotPiece &piece : pieces) {
        dram.write(piece.channel, piece.addr, piece.bytes.data(), piece.bytes.size());
        bytes += piece.bytes.size();
    }
    return bytes;
}

// The chip's strips as its DRAM holds them in layer slot `slot`, each from its place (dsv41_strip_place). The
// read-back's source, beside the release's and the share files'.
Dsv41StripSource dsv41_resident_strips(const Dsv41Dram &dram, const Dsv41Placement &p, uint32_t slot) {
    return [dram, p, slot](uint32_t e, Dsv41Matrix m, uint32_t s) {
        const Dsv41StripPlace place = dsv41_strip_place(p.shares, e, m, s);
        std::vector<uint8_t> strip(dsv41_strip_bytes(m));
        dram.read(place.channel, dsv41_dram_expert_addr(e, slot) + place.offset, strip.data(), strip.size());
        return strip;
    };
}

// Part `part` of job `job` of role `role` as the chip's DRAM holds it in layer slot `slot`: every member's copy read,
// and refused unless they are the same bytes.
std::vector<uint8_t> dsv41_resident_part(const Dsv41Dram &dram, const Dsv41Placement &p, uint32_t slot, uint32_t role,
                                         uint32_t job, uint32_t part) {
    const std::string name = "part " + std::to_string(part) + " of job " + std::to_string(job) + " of role " +
                             std::to_string(role) + " on chip " + std::to_string(p.chip);
    std::vector<uint8_t> first, copy(dsv41_role_job_bytes(role));
    bool found = false;
    for (size_t r = 0; r < p.roles.size(); ++r) {
        const Dsv41SharedRole &held = p.roles[r];
        if (held.role != role || dsv41_role_job(held) != job || dsv41_role_part(held) != part) {
            continue;
        }
        dram.read(p.ranges[held.at].channel, dsv41_slot_addr(p, held.at, slot) + dsv41_role_offset(p.roles, r),
                  copy.data(), copy.size());
        if (!found) {
            first = copy;
            found = true;
        }
        if (copy != first) {
            throw std::runtime_error("dsv41 load: member " + std::to_string(held.at) + "'s copy of " + name +
                                     " is not the first member's");
        }
    }
    if (!found) {
        throw std::runtime_error("dsv41 load: no member streams " + name);
    }
    return first;
}

// The place's job sections as the chip's DRAM holds them in layer slot `slot`: a job's from the members that
// stream it (dsv41_resident_part), a part role's job its parts in turn.
Dsv41Sections dsv41_resident_sections(const Dsv41Dram &dram, const Dsv41Placement &p, uint32_t slot) {
    return [dram, p, slot](uint32_t place, uint32_t role, uint32_t job) {
        if (place != p.place) {
            throw std::runtime_error("dsv41 load: chip " + std::to_string(p.chip) + " holds place " +
                                     std::to_string(p.place) + "'s sections, not place " + std::to_string(place) +
                                     "'s");
        }
        std::vector<uint8_t> sections;
        for (uint32_t part = 0; part < std::max(dsv41_parts(role), 1u); ++part) {
            const std::vector<uint8_t> held = dsv41_resident_part(dram, p, slot, role, job, part);
            sections.insert(sections.end(), held.begin(), held.end());
        }
        return sections;
    };
}

// A chip's share files of a layer, hashed from sources of its strips and sections: its experts' file and its
// place's sections'. dsv41_chip_files: the two a layer slot holds, `sections` its attention's layer's.
Dsv41ShareFile dsv41_chip_experts_file(const Dsv41Placement &p, uint32_t layer, const Dsv41StripSource &strips) {
    return dsv41_hash_experts(
        [&](uint32_t expert, uint32_t matrix, uint32_t strip) {
            return strips(expert % TT_DSV41_CHIP_EXPERTS, Dsv41Matrix(matrix), strip);
        },
        layer, p.chip);
}

Dsv41ShareFile dsv41_chip_sections_file(const Dsv41Placement &p, uint32_t layer, const Dsv41Sections &sections) {
    return dsv41_hash_sections([&](uint32_t role, uint32_t job) { return sections(p.place, role, job); }, layer,
                               p.place);
}

std::array<Dsv41ShareFile, 2> dsv41_chip_files(const Dsv41Placement &p, uint32_t layer, const Dsv41StripSource &strips,
                                               const Dsv41Sections &sections) {
    return {dsv41_chip_experts_file(p, layer, strips),
            dsv41_chip_sections_file(p, dsv41_dram_slot_attention(layer), sections)};
}

// Throws unless the chip's DRAM holds layer slot `layer`'s two share files: the bytes read back from where the
// plan puts each strip and job, hashed as the files, against the manifests' digests under `shares`
// (dsv41_chip_digests). Returns the two digests.
std::vector<Sha256::Digest> dsv41_require_resident(const Dsv41Dram &dram, const Dsv41Placement &p,
                                                   const std::string &shares, uint32_t layer) {
    const std::vector<Sha256::Digest> digests = dsv41_chip_digests(shares, p.chip, p.place, layer, 1);
    const std::array<Dsv41ShareFile, 2> held =
        dsv41_chip_files(p, layer, dsv41_resident_strips(dram, p, layer), dsv41_resident_sections(dram, p, layer));
    for (size_t file = 0; file < held.size(); ++file) {
        if (held[file].digest != digests[file]) {
            throw std::runtime_error("dsv41 load: chip " + std::to_string(p.chip) + "'s DRAM does not hold slot " +
                                     std::to_string(layer) + "'s " + held[file].name + ": it hashes to " +
                                     Sha256::hex(held[file].digest));
        }
    }
    return digests;
}

// What the signature's home holds (dsv41_dram_signature, channel 0): the layers loaded and their signature.
struct Dsv41ResidentMark {
    char tag[16];
    uint32_t first;
    uint32_t layers;
    uint8_t reserved[8];
    Sha256::Digest signature;

    bool operator==(const Dsv41ResidentMark &) const = default;
};
static_assert(sizeof(Dsv41ResidentMark) == dsv41_dram_signature().end - dsv41_dram_signature().addr);
constexpr uint32_t dsv41_signature_channel = 0;

// The mark of `layers` layers from `first` under `signature`.
Dsv41ResidentMark dsv41_mark(uint32_t first, uint32_t layers, const Sha256::Digest &signature) {
    return {"dsv41 resident", first, layers, {}, signature};
}

// Whether `mark` is one a load wrote, whatever it holds.
bool dsv41_is_mark(const Dsv41ResidentMark &mark) {
    return std::memcmp(mark.tag, dsv41_mark(0, 0, {}).tag, sizeof(mark.tag)) == 0;
}

// Whether a chip that holds a load (its mark `mark`) has the release's bytes where a bench leaves `synthetic`, its
// synthetic bytes' signature: `words`, read from there, are a load's (dsv41_release_signature).
bool dsv41_release_held(const Dsv41ResidentMark &mark, const std::array<uint32_t, 16> &words,
                        const std::array<uint32_t, 16> &synthetic) {
    return dsv41_is_mark(mark) && words[0] == synthetic[0] && words[1] == dsv41_signature_release;
}

// Throws when chip `chip` holds a load (its mark `mark`) with the release's ring matrices (`words`, what lies after
// its ring matrices: dsv41_rings_release_signature): `bench`'s synthetic ring matrices and the stages' synthetic
// kv_norm rows would lie over the load's under a mark that still says the release's.
void dsv41_refuse_release_rings(size_t chip, const Dsv41ResidentMark &mark, const std::array<uint32_t, 16> &words,
                                const char *bench) {
    if (!dsv41_release_held(mark, words, dsv41_rings_signature(0u))) {
        return;
    }
    throw std::runtime_error("dsv41: chip " + std::to_string(chip) +
                             "'s DRAM holds a load with the release's ring matrices and " + bench +
                             " would write synthetic ring matrices and kv_norm rows over them: refused, nothing "
                             "written (a draft launch on the load reads the load's; synthetic rings run once the "
                             "load's mark is gone)");
}

// The mark of a chip that holds layer `layer` alone, by the layer's two files' `digests`.
Dsv41ResidentMark dsv41_layer_mark(const Dsv41Placement &p, uint32_t layer,
                                   const std::vector<Sha256::Digest> &digests) {
    return dsv41_mark(layer, 1, dsv41_resident_signature(p.chip, p.place, p.users, p.plan, layer, digests));
}

// The mark of a chip that holds its whole load from the share files under `shares`: its 40 slots, its place's
// tables, the embedding and the RoPE tables, its share of the head laid by `head_table`, its experts' strips laid
// by `places`; with `drafter` the drafter's stages and ring matrices too, with `engram` (the chip's place on the
// grid) Engram's tables.
Dsv41ResidentMark dsv41_whole_mark(const std::string &shares, uint32_t chip, uint32_t place, uint32_t users,
                                   const Dsv41MoePlan &plan, uint32_t head_table, const Dsv41Places &places,
                                   bool drafter, const std::optional<uint32_t> &engram) {
    return dsv41_mark(
        0, dsv41_dram_layers,
        dsv41_resident_signature(chip, place, users, plan, 0,
                                 dsv41_whole_digests(shares, chip, place, plan, head_table, places, drafter, engram)));
}

void dsv41_write_mark(const Dsv41Dram &dram, const Dsv41ResidentMark &mark) {
    dram.write(dsv41_signature_channel, dsv41_dram_signature().addr, (const uint8_t *)&mark, sizeof(mark));
}

Dsv41ResidentMark dsv41_read_mark(const Dsv41Dram &dram) {
    Dsv41ResidentMark mark;
    dram.read(dsv41_signature_channel, dsv41_dram_signature().addr, (uint8_t *)&mark, sizeof(mark));
    return mark;
}

// A run of a share file's record's parts at its place in a chip's DRAM. A region every channel holds is a piece a
// channel, each a copy.
struct Dsv41Piece {
    std::string directory; // The file's set, and the set's files.
    uint32_t files;
    std::string file;
    std::string record;
    uint64_t first;
    uint64_t parts;
    uint32_t channel;
    uint64_t addr;
};

// Where a chip at `place` holds layer `layer`'s tables (dsv41_dram.h): the layer tables on every channel, each in
// its row for the layer (dsv41_dram_table_row), a site's hc_fn slot k on channel k mod TT_DSV41_HC_CHANNELS, router
// tile q on channel q; with the model's last layer's, the final norm's weight on every channel
// (dsv41_dram_final_norm). A drafter stage's (a layer slot past the backbone's) are laid as a layer's, and with its
// last stage's the drafter's end's norm's weight on every channel (dsv41_dram_draft_final_norm).
std::vector<Dsv41Piece> dsv41_layer_table_pieces(const std::string &shares, uint32_t place, uint32_t layer) {
    dsv41_require_sinks_log2(shares, layer, place);
    const std::string directory = dsv41_tables_directory(shares, layer);
    const std::string file = dsv41_tables_name(place);
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    std::vector<Dsv41Piece> pieces;
    for (uint32_t at = 0; at < dsv41_dram_tables * dsv41_dram_channels; ++at) {
        const uint32_t table = at / dsv41_dram_channels;
        pieces.push_back({directory, TT_DSV41_BLOCK_CHIPS, file, prefix + dsv41_table_names[table], 0, 1,
                          at % dsv41_dram_channels, dsv41_dram_table_addr(table, dsv41_dram_table_row(table, layer))});
    }
    for (uint32_t at = 0; at < row_sites * TT_DSV41_HC_SLOTS; ++at) {
        const uint32_t site = at / TT_DSV41_HC_SLOTS;
        const uint32_t slot = at % TT_DSV41_HC_SLOTS;
        pieces.push_back({directory, TT_DSV41_BLOCK_CHIPS, file, prefix + "hc." + std::to_string(site), slot, 1,
                          slot % TT_DSV41_HC_CHANNELS,
                          dsv41_dram_hc_addr(layer, site) + slot / TT_DSV41_HC_CHANNELS * TT_DSV41_HC_SLOT_BYTES});
    }
    for (uint32_t q = 0; q < dsv41_dram_channels; ++q) {
        pieces.push_back({directory, TT_DSV41_BLOCK_CHIPS, file, prefix + "router." + std::to_string(q), 0, 1, q,
                          dsv41_dram_router_addr(layer)});
    }
    if (!dsv41_ends_cycle(layer)) {
        return pieces;
    }
    dsv41_require_final_norm(shares, layer, place);
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        pieces.push_back({directory, TT_DSV41_BLOCK_CHIPS, file, dsv41_final_norm_record, 0, 1, channel,
                          dsv41_dram_end_norm(layer).addr});
    }
    return pieces;
}

// Where a chip holds the model's tables: the embedding's channels from the map's start, the yarn RoPE table's
// tiles on every channel at the bench's address, the plain table's tiles on the plan's plain RoPE channels in
// turn.
std::vector<Dsv41Piece> dsv41_model_table_pieces(const std::string &shares, const Dsv41Placement &p) {
    std::vector<Dsv41Piece> pieces;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        pieces.push_back({dsv41_embedding_directory(shares), dsv41_dram_channels, dsv41_embedding_name(channel),
                          dsv41_embedding_record(channel), 0,
                          (dsv41_dram_vocab + dsv41_dram_channels - 1u - channel) / dsv41_dram_channels, channel,
                          dsv41_dram_embedding().addr});
    }
    const std::array<uint32_t, dsv41_dram_plain_rope_tiles> plain =
        dsv41_plain_rope_channels(dsv41_price_channels(p.ranges));
    constexpr uint64_t parts = TT_DSV41_ROPE_POSITIONS / dsv41_rope_part_positions;
    constexpr uint32_t rope_files = dsv41_rope_kinds * TT_DSV41_SHARED_TILES;
    for (uint32_t tile = 0; tile < TT_DSV41_SHARED_TILES; ++tile) {
        pieces.push_back({dsv41_rope_directory(shares), rope_files, dsv41_rope_name(dsv41_rope_plain, tile),
                          dsv41_rope_record(dsv41_rope_plain, tile), 0, parts, plain[tile],
                          dsv41_dram_plain_rope().addr});
        for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
            pieces.push_back({dsv41_rope_directory(shares), rope_files, dsv41_rope_name(dsv41_rope_yarn, tile),
                              dsv41_rope_record(dsv41_rope_yarn, tile), 0, parts, channel,
                              dsv41_rope_dram_addr + uint64_t(tile) * TT_DSV41_ROPE_TILE_BYTES});
        }
    }
    return pieces;
}

// Where a chip holds the drafter's Markov embed: a channel's rows, its file's, from the row's start
// (dsv41_dram_markov_embed_addr).
std::vector<Dsv41Piece> dsv41_markov_embed_pieces(const std::string &shares) {
    std::vector<Dsv41Piece> pieces;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        pieces.push_back({dsv41_markov_directory(shares), dsv41_markov_set_files, dsv41_markov_embed_name(channel),
                          dsv41_markov_embed_record(channel), 0,
                          (dsv41_dram_vocab + dsv41_dram_channels - 1u - channel) / dsv41_dram_channels, channel,
                          dsv41_dram_markov_embed().addr});
    }
    return pieces;
}

// Where a chip holds the compressors' wk and norms: each layer's that ships a compressor on every channel, in the
// row of its attention's slot (dsv41_dram_compress_wk_addr).
std::vector<Dsv41Piece> dsv41_compress_pieces(const std::string &shares) {
    const std::string directory = dsv41_compress_directory(shares);
    const std::vector<uint32_t> layers = dsv41_compress_layers();
    const uint32_t files = uint32_t(layers.size());
    std::vector<Dsv41Piece> pieces;
    for (size_t at = 0; at < layers.size() * dsv41_dram_channels; ++at) {
        const uint32_t layer = layers[at / dsv41_dram_channels];
        const uint32_t channel = uint32_t(at % dsv41_dram_channels);
        const uint32_t slot = dsv41_dram_attention_slot(layer);
        const std::string file = dsv41_compress_name(layer);
        pieces.push_back({directory, files, file, dsv41_compress_record(layer, "wk"), 0, dsv41_compress_wk_parts,
                          channel, dsv41_dram_compress_wk_addr(slot)});
        pieces.push_back({directory, files, file, dsv41_compress_record(layer, "norms"), 0, 1, channel,
                          dsv41_dram_compress_norms_addr(slot)});
    }
    return pieces;
}

// Every table piece of a chip: the model's, the compressors', then each layer's of its place.
std::vector<Dsv41Piece> dsv41_chip_pieces(const std::string &shares, const Dsv41Placement &p) {
    std::vector<Dsv41Piece> pieces = dsv41_model_table_pieces(shares, p);
    const std::vector<Dsv41Piece> compress = dsv41_compress_pieces(shares);
    pieces.insert(pieces.end(), compress.begin(), compress.end());
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        const std::vector<Dsv41Piece> more = dsv41_layer_table_pieces(shares, p.place, layer);
        pieces.insert(pieces.end(), more.begin(), more.end());
    }
    return pieces;
}

// Where a chip holds a bucket of `rows` rows of Engram module `module` from the set at `directory`: a channel's
// rows, its file's, from the module's range's start (dsv41_engram_row_dram).
std::vector<Dsv41Piece> dsv41_engram_bucket_pieces(const std::string &directory, uint32_t module, uint32_t rows) {
    std::vector<Dsv41Piece> pieces;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        pieces.push_back({directory, dsv41_dram_channels, dsv41_engram_bucket_name(channel),
                          dsv41_engram_bucket_record(channel), 0,
                          (rows + dsv41_dram_channels - 1u - channel) / dsv41_dram_channels, channel,
                          dsv41_engram_row_dram(module, 0u)});
    }
    return pieces;
}

// Where a chip holds the token map: on channel 0, by token (dsv41_engram_map_dram).
Dsv41Piece dsv41_engram_map_piece(const std::string &shares) {
    return {dsv41_engram_map_directory(shares),     1u, dsv41_engram_map_name,    dsv41_engram_map_record, 0,
            TT_DSV41_VOCAB / dsv41_engram_map_line, 0u, dsv41_engram_map_dram(0u)};
}

// Where a chip at block place `place` holds Engram's projection: each module's column jobs' K parts, part job *
// TT_DSV41_WKV_PARTS + q on channel part mod the channels (dsv41_engram_wkv_dram), and its gate weights on every
// channel (dsv41_dram_engram_gate_addr).
std::vector<Dsv41Piece> dsv41_engram_wkv_pieces(const std::string &shares, uint32_t place) {
    const std::string directory = dsv41_engram_wkv_directory(shares);
    std::vector<Dsv41Piece> pieces;
    for (uint32_t at = 0; at < TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_WKV_PARTS; ++at) {
        const uint32_t module = at / TT_DSV41_ENGRAM_WKV_PARTS, part = at % TT_DSV41_ENGRAM_WKV_PARTS;
        pieces.push_back({directory, dsv41_engram_wkv_set_files, dsv41_engram_wkv_name(module, place),
                          dsv41_engram_wkv_record(module, part / TT_DSV41_WKV_PARTS), part % TT_DSV41_WKV_PARTS, 1,
                          part % dsv41_dram_channels, dsv41_engram_wkv_dram(module, part)});
    }
    for (uint32_t at = 0; at < TT_DSV41_ENGRAM_MODULES * dsv41_dram_channels; ++at) {
        const uint32_t module = at / dsv41_dram_channels;
        pieces.push_back({directory, dsv41_engram_wkv_set_files, dsv41_engram_wkv_name(module, place),
                          dsv41_engram_gate_record(module), 0, 1, at % dsv41_dram_channels,
                          dsv41_dram_engram_gate_addr(module)});
    }
    return pieces;
}

// Where the chip at grid place `place` holds its buckets' rows (a module's lookup's by dsv41_engram_place_lookup).
std::vector<Dsv41Piece> dsv41_engram_place_pieces(const std::string &shares, uint32_t place) {
    std::vector<Dsv41Piece> pieces;
    for (const Dsv41EngramBucket &bucket : dsv41_engram_buckets(dsv41_step_engram_layout(), place)) {
        const std::vector<Dsv41Piece> rows = dsv41_engram_bucket_pieces(
            dsv41_engram_bucket_directory(shares, bucket.module, bucket.lookup), bucket.module, bucket.rows);
        pieces.insert(pieces.end(), rows.begin(), rows.end());
    }
    return pieces;
}

// Where the chip at grid place `place` holds Engram (dsv41-load --engram): its buckets' rows, the token map and
// its block place's projection.
std::vector<Dsv41Piece> dsv41_engram_pieces(const std::string &shares, uint32_t place) {
    std::vector<Dsv41Piece> pieces = dsv41_engram_wkv_pieces(shares, place % TT_DSV41_BLOCK_CHIPS);
    pieces.push_back(dsv41_engram_map_piece(shares));
    const std::vector<Dsv41Piece> buckets = dsv41_engram_place_pieces(shares, place);
    pieces.insert(pieces.end(), buckets.begin(), buckets.end());
    return pieces;
}

// Writes each piece from its file. Returns the bytes written.
uint64_t dsv41_place_pieces(const Dsv41Dram &dram, const std::vector<Dsv41Piece> &pieces) {
    uint64_t written = 0;
    for (const Dsv41Piece &piece : pieces) {
        const std::vector<uint8_t> bytes =
            dsv41_read_parts(piece.directory + "/" + piece.file, piece.record, piece.first, piece.parts);
        dram.write(piece.channel, piece.addr, bytes.data(), bytes.size());
        written += bytes.size();
    }
    return written;
}

// A share file as a chip's DRAM holds its copy `copy`: each record's part read from the copy-th piece that has it
// (the last, of a part with fewer copies), hashed as the file. `held` are the file's pieces.
Dsv41ShareFile dsv41_resident_copy(const Dsv41Dram &dram, const std::vector<Dsv41Piece> &held, size_t copy) {
    std::vector<Dsv41ShareRecord> records = dsv41_share_records(held.front().directory + "/" + held.front().file);
    for (Dsv41ShareRecord &record : records) {
        record.part = [&dram, &held, copy, name = record.name, bytes = record.bytes](uint64_t part) {
            std::vector<const Dsv41Piece *> copies;
            for (const Dsv41Piece &piece : held) {
                if (piece.record == name && part >= piece.first && part - piece.first < piece.parts) {
                    copies.push_back(&piece);
                }
            }
            if (copies.empty()) {
                throw std::runtime_error("dsv41 load: no piece holds part " + std::to_string(part) + " of " + name);
            }
            const Dsv41Piece &piece = *copies[std::min(copy, copies.size() - 1u)];
            std::vector<uint8_t> read(bytes);
            dram.read(piece.channel, piece.addr + (part - piece.first) * bytes, read.data(), read.size());
            return read;
        };
    }
    return dsv41_hash_share(held.front().file, records);
}

// Throws unless the chip's DRAM holds every copy of the pieces' files, by their sets' manifests' digests. Returns
// the bytes read.
uint64_t dsv41_require_pieces(const Dsv41Dram &dram, const std::vector<Dsv41Piece> &pieces) {
    std::map<std::pair<std::string, std::string>, std::vector<Dsv41Piece>> by_file;
    for (const Dsv41Piece &piece : pieces) {
        by_file[{piece.directory, piece.file}].push_back(piece);
    }
    uint64_t read = 0;
    for (const auto &[key, held] : by_file) {
        const Sha256::Digest digest = dsv41_manifest_digest(dsv41_read_set(key.first, held.front().files), key.second);
        const size_t copies = size_t(std::count_if(held.begin(), held.end(), [&](const Dsv41Piece &piece) {
            return piece.record == held.front().record && piece.first == held.front().first;
        }));
        for (size_t copy = 0; copy < copies; ++copy) {
            const Dsv41ShareFile file = dsv41_resident_copy(dram, held, copy);
            read += file.bytes;
            if (file.digest != digest) {
                throw std::runtime_error("dsv41 load: the chip's DRAM does not hold copy " + std::to_string(copy) +
                                         " of " + key.first + "/" + key.second);
            }
        }
    }
    return read;
}

// A share file held in memory, and where each record lies in it.
struct Dsv41Held {
    std::string path;
    std::shared_ptr<const uint8_t> data;
    uint64_t bytes;
    std::map<std::string, Dsv41ShareSpan> spans;
    bool passing = false; // Held as Dsv41Hold::passing.
};

// How a share file's mapping reads it. faulted: its pages faulted in at the mapping, one bulk read of what the page
// cache lacks and no copy of what it holds. touched: a page is read when first touched: a load that writes little
// of its files. passing: as touched, and the file's pages leave the page cache behind each extent's write or compare
// (dsv41_let_go), the rest with the mapping: a table a load reads once, too large to keep in memory beside the
// other shares (Engram's buckets, 209 GB).
enum class Dsv41Hold {
    faulted,
    touched,
    passing
};

// How a load holds the share file at `path`: `replaces` when it lays the changed slots' strips alone.
Dsv41Hold dsv41_load_hold(const std::string &shares, const std::string &path, bool replaces) {
    if (dsv41_engram_bucket_file(shares, path)) {
        return Dsv41Hold::passing;
    }
    return replaces ? Dsv41Hold::touched : Dsv41Hold::faulted;
}

// Asks the page cache to let the file at `path`'s pages go. A page another mapping holds stays.
void dsv41_drop_pages(const std::string &path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0 || posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) {
        std::fprintf(stderr, "dsv41 load: %s's pages stay in the page cache\n", path.c_str());
    }
    if (fd >= 0) {
        close(fd);
    }
}

// The share file at `path` mapped whole, its pages read as `how` says.
Dsv41Held dsv41_hold(const std::string &path, Dsv41Hold how) {
    const int fd = open(path.c_str(), O_RDONLY);
    struct stat status{};
    const bool sized = fd >= 0 && fstat(fd, &status) == 0;
    const int populate = how == Dsv41Hold::faulted ? MAP_POPULATE : 0;
    void *map = sized ? mmap(nullptr, size_t(status.st_size), PROT_READ, MAP_SHARED | populate, fd, 0) : MAP_FAILED;
    const int error = errno;
    if (fd >= 0) {
        close(fd);
    }
    if (map == MAP_FAILED) {
        throw std::runtime_error("dsv41 load: cannot map " + path + ": " + std::strerror(error));
    }
    const uint64_t bytes = uint64_t(status.st_size);
    const auto release = [path, bytes, drop = how == Dsv41Hold::passing](const uint8_t *p) {
        munmap((void *)p, bytes);
        if (drop) {
            dsv41_drop_pages(path);
        }
    };
    Dsv41Held held{path, {(const uint8_t *)map, release}, bytes, {}, how == Dsv41Hold::passing};
    for (const Dsv41ShareSpan &span : dsv41_share_spans(path)) {
        if (span.offset > bytes || span.bytes == 0u || span.count > (bytes - span.offset) / span.bytes) {
            throw std::runtime_error("dsv41 load: " + path + " ends inside " + span.name);
        }
        held.spans.emplace(span.name, span);
    }
    return held;
}

// Bytes held in memory at their place in a chip's DRAM.
struct Dsv41Extent {
    const uint8_t *data;
    uint64_t bytes;
    uint32_t channel;
    uint64_t addr;
    bool passing = false; // Of a file held passing: its pages go behind its write or compare (dsv41_let_go).
};

// `parts` parts from part `first` of `held`'s record `record`, at `addr` of `channel`.
Dsv41Extent dsv41_extent(const Dsv41Held &held, const std::string &record, uint64_t first, uint64_t parts,
                         uint32_t channel, uint64_t addr) {
    const auto span = held.spans.find(record);
    if (span == held.spans.end() || first + parts > span->second.count) {
        throw std::runtime_error("dsv41 load: " + held.path + " has no part " + std::to_string(first + parts - 1u) +
                                 " of " + record);
    }
    return {held.data.get() + span->second.offset + first * span->second.bytes, parts * span->second.bytes, channel,
            addr, held.passing};
}

// The pieces as extents of their files, held by path.
std::vector<Dsv41Extent> dsv41_piece_extents(const std::map<std::string, Dsv41Held> &held,
                                             const std::vector<Dsv41Piece> &pieces) {
    std::vector<Dsv41Extent> extents;
    for (const Dsv41Piece &piece : pieces) {
        extents.push_back(dsv41_extent(held.at(piece.directory + "/" + piece.file), piece.record, piece.first,
                                       piece.parts, piece.channel, piece.addr));
    }
    return extents;
}

// Slice `slice` of the `slices` of `bytes` that `record`'s `parts` parts of `held` make, at `addr` of `channel`.
Dsv41Extent dsv41_slice_extent(const Dsv41Held &held, const std::string &record, uint64_t parts, uint64_t slices,
                               uint64_t bytes, uint64_t slice, uint32_t channel, uint64_t addr) {
    const Dsv41Extent whole = dsv41_extent(held, record, 0, parts, channel, addr);
    if (whole.bytes != slices * bytes) {
        throw std::runtime_error("dsv41 load: " + record + " of " + held.path + " holds " +
                                 std::to_string(whole.bytes) + " B, the plan's " + std::to_string(slices * bytes));
    }
    return {whole.data + slice * bytes, bytes, whole.channel, whole.addr};
}

// What a load lays of the experts' strips: each slot's expert by `places`, and with `replaces` (the places the
// chips hold) only the slots whose expert changes: a re-placement.
struct Dsv41Lay {
    const Dsv41Places &places;
    const Dsv41Places *replaces;
};

// The slots of chip `chip` (its teams' experts, 0 to TT_DSV41_CHIP_EXPERTS) a load lays in layer slot `layer`.
std::vector<uint32_t> dsv41_laid_slots(const Dsv41Lay &lay, uint32_t chip, uint32_t layer) {
    std::vector<uint32_t> slots;
    for (uint32_t e = 0; e < TT_DSV41_CHIP_EXPERTS; ++e) {
        const uint32_t slot = chip * TT_DSV41_CHIP_EXPERTS + e;
        if (!lay.replaces ||
            dsv41_slot_expert(lay.places, layer, slot) != dsv41_slot_expert(*lay.replaces, layer, slot)) {
            slots.push_back(e);
        }
    }
    return slots;
}

// Where a chip's plan puts slot `e`'s strips of layer slot `layer` (dsv41_slot_pieces' places, the read-back's:
// dsv41_resident_strips), its lane at `lane` of each channel, from the records of the release's expert `expert` in
// its chip's experts file `file` held in memory, with nothing built between. Nothing here keeps an expert to one
// slot.
std::vector<Dsv41Extent> dsv41_expert_extents(const Dsv41Placement &p, uint32_t layer, uint32_t e, uint64_t lane,
                                              const Dsv41Held &file, uint32_t expert) {
    std::vector<Dsv41Extent> extents;
    for (const Dsv41Matrix m : {dsv41_gate, dsv41_up, dsv41_down}) {
        const uint32_t strips = m == dsv41_down ? TT_DSV41_DOWN_STRIPS : TT_DSV41_HIDDEN_CHUNKS;
        for (uint32_t s = 0; s < strips; ++s) {
            const Dsv41StripPlace place = dsv41_strip_place(p.shares, e, m, s);
            extents.push_back(dsv41_slice_extent(file, dsv41_strips_record(layer, expert, row_matrices[m]), strips,
                                                 strips, dsv41_strip_bytes(m), s, place.channel, lane + place.offset));
        }
    }
    return extents;
}

// The strips a load lays in a chip's layer slot `layer`: each laid slot's expert's (dsv41_slot_expert), from that
// expert's chip's experts file of the layer, `experts` by chip.
std::vector<Dsv41Extent> dsv41_slots_extents(const Dsv41Placement &p, uint32_t layer, const Dsv41Lay &lay,
                                             const std::function<const Dsv41Held &(uint32_t chip)> &experts) {
    std::vector<Dsv41Extent> extents;
    for (const uint32_t e : dsv41_laid_slots(lay, p.chip, layer)) {
        const uint32_t expert = dsv41_slot_expert(lay.places, layer, p.chip * TT_DSV41_CHIP_EXPERTS + e);
        const std::vector<Dsv41Extent> more = dsv41_expert_extents(p, layer, e, dsv41_dram_expert_addr(e, layer),
                                                                   experts(expert / TT_DSV41_CHIP_EXPERTS), expert);
        extents.insert(extents.end(), more.begin(), more.end());
    }
    return extents;
}

// Where a chip's plan puts each member's jobs' sections of layer slot `layer` from its attention's layer's
// sections' file held in memory, at the places the read-back uses (dsv41_resident_sections).
std::vector<Dsv41Extent> dsv41_sections_extents(const Dsv41Placement &p, uint32_t layer, const Dsv41Held &sections) {
    std::vector<Dsv41Extent> extents;
    for (size_t r = 0; r < p.roles.size(); ++r) {
        const Dsv41SharedRole &role = p.roles[r];
        const uint64_t bytes = dsv41_role_job_bytes(role.role);
        if (bytes == 0u) {
            continue;
        }
        // A job's sections are one part of its record; a part role's member streams its part of them.
        extents.push_back(dsv41_slice_extent(
            sections, dsv41_sections_record(dsv41_dram_slot_attention(layer), p.place, role.role, dsv41_role_job(role)),
            1, std::max(dsv41_parts(role.role), 1u), bytes, dsv41_role_part(role), p.ranges[role.at].channel,
            dsv41_slot_addr(p, role.at, layer) + dsv41_role_offset(p.roles, r)));
    }
    return extents;
}

// A chip's share of a vocabulary matrix from its place's file `file` of the set held in memory (its record `record`,
// a tile's `parts` parts of `chunks` K chunks, BF16): each member's weight sections of the layout by `table`, a
// member's section of a part and a bank where `section` puts it. A section lies [K chunk][bank tile] and the set's
// part [K chunk] of one tile, so each chunk of a tile's part is an extent.
using Dsv41VocabularySection =
    std::function<Dsv41DramHeadSection(const TtDsv41HeadMember &m, uint32_t part, uint32_t bank)>;

std::vector<Dsv41Extent> dsv41_vocabulary_extents(const Dsv41Placement &p, uint32_t table, const Dsv41Held &file,
                                                  const std::string &record, uint32_t parts, uint32_t chunks,
                                                  const Dsv41VocabularySection &section) {
    constexpr uint32_t chunk_bytes = dsv41_logits_tile_bytes(TT_EP32_WEIGHTS_BF16);
    std::vector<Dsv41Extent> extents;
    for (const TtDsv41HeadMember &m : dsv41_head_layout(p.plan, table).members) {
        const uint32_t bank_tiles = dsv41_logits_bank_tiles(m.tiles);
        for (uint32_t at = 0; at < parts * m.tiles * chunks; ++at) {
            const uint32_t part = at / (m.tiles * chunks), tile = at / chunks % m.tiles, chunk = at % chunks;
            const Dsv41DramHeadSection lies = section(m, part, tile / bank_tiles);
            const Dsv41Extent whole =
                dsv41_extent(file, record, uint64_t(m.first + tile) * parts + part, 1, lies.channel,
                             lies.addr + (chunk * bank_tiles + tile % bank_tiles) * chunk_bytes);
            if (whole.bytes != chunks * chunk_bytes) {
                throw std::runtime_error("dsv41 load: a part of " + record + " of " + file.path + " holds " +
                                         std::to_string(whole.bytes) + " B, a tile's part is " +
                                         std::to_string(chunks * chunk_bytes));
            }
            extents.push_back({whole.data + chunk * chunk_bytes, chunk_bytes, whole.channel, whole.addr});
        }
    }
    return extents;
}

// A chip's share of the head from its place's file of the set, where the layout by `table` puts its members'
// sections (dsv41_dram_head_section). The synthetic head's signature is cleared with them: a bench's --head on
// synthetic weights then fills its head again.
std::vector<Dsv41Extent> dsv41_head_extents(const Dsv41Placement &p, uint32_t table, const Dsv41Held &head) {
    static const uint8_t no_signature[dsv41_dram_head_signature().end - dsv41_dram_head_signature().addr]{};
    std::vector<Dsv41Extent> extents = dsv41_vocabulary_extents(
        p, table, head, dsv41_head_record(p.place), TT_DSV41_LOGITS_PARTS, TT_DSV41_LOGITS_PART_CHUNKS,
        [](const TtDsv41HeadMember &m, uint32_t part, uint32_t bank) {
            return dsv41_dram_head_section(m, TT_EP32_WEIGHTS_BF16, part * dsv41_logits_banks(m.tiles) + bank);
        });
    extents.insert(extents.begin(),
                   {no_signature, sizeof(no_signature), dsv41_signature_channel, dsv41_dram_head_signature().addr});
    return extents;
}

// A chip's share of the drafter's Markov head from its place's file of the set: a member's section of a bank in
// the head's third set, through the member's lanes (dsv41_dram_markov_head_section).
std::vector<Dsv41Extent> dsv41_markov_head_extents(const Dsv41Placement &p, uint32_t table, const Dsv41Held &head) {
    return dsv41_vocabulary_extents(
        p, table, head, dsv41_markov_head_record(p.place), 1u, dsv41_dram_markov_chunks,
        [](const TtDsv41HeadMember &m, uint32_t, uint32_t bank) { return dsv41_dram_markov_head_section(m, bank); });
}

// The release's layer `layer`'s strips of the model's expert `expert` in its chip's experts file `file`, which
// outlives them.
Dsv41ExpertStrips dsv41_held_expert(const Dsv41Held &file, uint32_t layer, uint32_t expert) {
    std::array<const uint8_t *, 3> matrices;
    for (const Dsv41Matrix m : {dsv41_gate, dsv41_up, dsv41_down}) {
        const uint32_t count = m == dsv41_down ? TT_DSV41_DOWN_STRIPS : TT_DSV41_HIDDEN_CHUNKS;
        const Dsv41Extent whole =
            dsv41_extent(file, dsv41_strips_record(layer, expert, row_matrices[m]), 0, count, 0, 0);
        if (whole.bytes != uint64_t(count) * dsv41_strip_bytes(m)) {
            throw std::runtime_error("dsv41 load: " + file.path + " holds " + std::to_string(whole.bytes) +
                                     " B of expert " + std::to_string(expert) + "'s " + row_matrices[m]);
        }
        matrices[m] = whole.data;
    }
    return [matrices](Dsv41Matrix m, uint32_t s) { return matrices[m] + size_t(s) * dsv41_strip_bytes(m); };
}

// The `count` values the `parts` parts of record `record` of the tables file at `path` hold.
template<typename T>
std::vector<T> dsv41_table_values(const std::string &path, const std::string &record, uint64_t parts, size_t count) {
    const std::vector<uint8_t> bytes = dsv41_read_parts(path, record, 0, parts);
    if (bytes.size() != count * sizeof(T)) {
        throw std::runtime_error("dsv41 load: " + record + " of " + path + " holds " + std::to_string(bytes.size()) +
                                 " B, not " + std::to_string(count * sizeof(T)));
    }
    std::vector<T> values(count);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

// The two sites' norm weights of a pass whose attention is layer `layer`'s, from the eight places' tables files
// under `shares` as a load holds their slices (dsv41_dram_slot_norms_addr): the layer's attn_norm for the FFN site,
// which collapses into that attention, and its ffn_norm for the attention site.
std::array<std::vector<float>, TT_DSV41_SITES> dsv41_share_site_norms(const std::string &shares, uint32_t layer) {
    static_assert(TT_DSV41_SITE_FFN == uint32_t(row_attn) && TT_DSV41_SITE_ATTENTION == uint32_t(row_ffn),
                  "a site's norm is the sublayer's it collapses into, the record's order");
    const std::string record = "layers." + std::to_string(layer) + "." + dsv41_table_names[dsv41_dram_site_norms];
    std::array<std::vector<float>, TT_DSV41_SITES> norms;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        const std::vector<float> slices =
            dsv41_table_values<float>(dsv41_tables_directory(shares, layer) + "/" + dsv41_tables_name(place), record, 1,
                                      TT_DSV41_SITES * TT_DSV41_SLICE);
        for (uint32_t site = 0; site < TT_DSV41_SITES; ++site) {
            norms[site].insert(norms[site].end(), slices.begin() + site * TT_DSV41_SLICE,
                               slices.begin() + (site + 1u) * TT_DSV41_SLICE);
        }
    }
    return norms;
}

// The layer tables' row of a pass whose attention is layer `layer`'s, from the tables files under `shares`: its
// sinks, kv_norm and q_norm (every place's file the same) and its sites' norms (dsv41_share_site_norms).
Dsv41RowTables dsv41_share_layer_tables(const std::string &shares, uint32_t layer) {
    dsv41_require_sinks_log2(shares, layer, 0);
    const std::string path = dsv41_tables_directory(shares, layer) + "/" + dsv41_tables_name(0);
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    const auto table = [&](uint32_t t) { return prefix + dsv41_table_names[t]; };
    return {dsv41_table_values<uint32_t>(path, table(dsv41_dram_sinks), 1, TT_DSV41_SINKS_LAYER_BYTES / 4u),
            dsv41_table_values<float>(path, table(dsv41_dram_kv_norm), 1, TT_DSV41_KV_NORM_LAYER_BYTES / 4u),
            dsv41_table_values<float>(path, table(dsv41_dram_q_norm), 1, TT_DSV41_Q_NORM_LAYER_BYTES / 4u),
            dsv41_share_site_norms(shares, layer)};
}

// The step bench's rows of the layer tables from the tables files under `shares`, as a load holds the rows of its
// passes' layer slots from `first` (dsv41_pass_slot): a row's sinks, kv_norm and q_norm are the next layer's
// (dsv41_dram_table_row), every place's file the same, and its sites' norms that layer's (dsv41_share_site_norms).
std::vector<Dsv41RowTables> dsv41_share_row_tables(const std::string &shares, uint32_t first) {
    std::vector<Dsv41RowTables> tables;
    for (uint32_t pass = 0; pass < dsv41_bench_layers; ++pass) {
        tables.push_back(dsv41_share_layer_tables(shares, dsv41_dram_slot_attention(dsv41_pass_slot(first, pass, 1u))));
    }
    return tables;
}

static_assert(dsv41_dram_site_index(TT_DSV41_SITE_ATTENTION) == uint32_t(row_attn) &&
                  dsv41_dram_site_index(TT_DSV41_SITE_FFN) == uint32_t(row_ffn),
              "a layer's sets in the map as in its tables files, the row function's order");

// Each place's hc_fn slots a pass on layer slot `slot` reads at its site `site`, from the tables files under
// `shares`: the FFN site's are that layer's, the attention site's its attention's layer's, as a load holds them
// where the pass reads (dsv41_dram_slot_hc_addr).
std::vector<std::vector<float>> dsv41_share_hc_slots(const std::string &shares, uint32_t slot, uint32_t site) {
    const uint32_t from = dsv41_dram_site_layer(slot, site);
    const std::string record = "layers." + std::to_string(from) + ".hc." + std::to_string(dsv41_dram_site_index(site));
    std::vector<std::vector<float>> slots;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        slots.push_back(dsv41_table_values<float>(dsv41_tables_directory(shares, from) + "/" + dsv41_tables_name(place),
                                                  record, TT_DSV41_HC_SLOTS,
                                                  size_t(TT_DSV41_HC_SLOTS) * TT_DSV41_HC_SLOT_BYTES / 4u));
    }
    return slots;
}

// The mix params a pass on layer slot `slot` reads at its site `site`, from the tables files under `shares`
// (every place's file the same), of the layer and site its hc_fn slots are (dsv41_share_hc_slots).
TtDsv41MhcParams dsv41_share_site_params(const std::string &shares, uint32_t slot, uint32_t site) {
    const uint32_t from = dsv41_dram_site_layer(slot, site);
    const std::vector<TtDsv41MhcParams> row = dsv41_table_values<TtDsv41MhcParams>(
        dsv41_tables_directory(shares, from) + "/" + dsv41_tables_name(0),
        "layers." + std::to_string(from) + "." + dsv41_table_names[dsv41_dram_mix_params], 1, row_sites);
    return row[dsv41_dram_site_index(site)];
}

// The sites' sets a pass on layer slot `slot` reads.
Dsv41SiteSets dsv41_share_sites(const std::string &shares, uint32_t slot) {
    return {{dsv41_share_hc_slots(shares, slot, TT_DSV41_SITE_FFN),
             dsv41_share_hc_slots(shares, slot, TT_DSV41_SITE_ATTENTION)},
            {dsv41_share_site_params(shares, slot, TT_DSV41_SITE_FFN),
             dsv41_share_site_params(shares, slot, TT_DSV41_SITE_ATTENTION)}};
}

// The step bench's compressors' rows from the set under `shares`: its passes' layer slots' from `first`
// (dsv41_pass_slot), each its attention's layer's, without wk where that layer ships no compressor.
std::vector<Dsv41CompressWeights> dsv41_share_compress_rows(const std::string &shares, uint32_t first) {
    std::vector<Dsv41CompressWeights> weights;
    for (uint32_t pass = 0; pass < dsv41_bench_layers; ++pass) {
        const uint32_t layer = dsv41_dram_slot_attention(dsv41_pass_slot(first, pass, 1u));
        weights.push_back(dsv41_ships_compressor(layer) ? dsv41_share_compress(shares, layer) : Dsv41CompressWeights{});
    }
    return weights;
}

std::vector<std::vector<uint16_t>> dsv41_share_router(const std::string &shares, uint32_t layer);
std::vector<float> dsv41_share_router_bias(const std::string &shares, uint32_t layer);
std::vector<float> dsv41_share_router_bias_vl(const std::string &shares, uint32_t layer);

// The step bench's sources from the share files under `shares`: the bench's layer l's strips are the release's
// layer `first` + l's and its sections the release's layer `sections_first` + l's (the model's pairing when the
// two are the same), every chip's experts files of the bench's layers mapped whole, a layer's router its strips'
// layer's. Its tables' rows and its
// compressors' are the sections' layers' (the map's rows from `sections_first`), its hc_fn slots and mix params the
// sites' of a pass on layer `first`. Under a step's start (--start) the bench's layers are the layer slots its
// passes read (dsv41_pass_slot) from the map's last, which holds layer 0's attention: layer l the release's l - 1,
// the first never streamed. Under the farm the launch's chips are block 0's and hold no expert: no experts file is
// mapped, a pass's experts are the farm's slices (dsv41_share_slot_strips).
Dsv41Sources dsv41_share_sources(const std::string &shares, uint32_t first, uint32_t sections_first, size_t chips) {
    const bool fits = dsv41_first_ffn(dsv41_bench_step_ends)
                          ? first + 1u == dsv41_dram_layers && sections_first == first &&
                                dsv41_bench_layers <= dsv41_dram_layers + (dsv41_bench_end ? 1u : 0u)
                          : first + dsv41_bench_layers <= dsv41_dram_layers &&
                                sections_first + dsv41_bench_layers < dsv41_dram_layers;
    const size_t expert_chips = dsv41_bench_farm() ? 0u : chips;
    if ((!dsv41_bench_farm() && chips * TT_DSV41_CHIP_EXPERTS != TT_DSV41_EXPERTS) || !fits) {
        throw std::runtime_error("dsv41 step: --shares hold the model's " + std::to_string(TT_DSV41_EXPERTS) +
                                 " experts on " + std::to_string(TT_DSV41_EXPERTS / TT_DSV41_CHIP_EXPERTS) +
                                 " chips; the bench's " + std::to_string(dsv41_bench_layers) +
                                 " layers' strips start at a layer up to " +
                                 std::to_string(dsv41_dram_layers - dsv41_bench_layers) +
                                 ", and their sections with the layer after them's at one under " +
                                 std::to_string(dsv41_dram_layers - dsv41_bench_layers) +
                                 "; a start's passes are the model's from its first layer, " +
                                 std::to_string(dsv41_dram_layers) + " at most before a step's end (--end)");
    }
    const auto held = std::make_shared<std::vector<Dsv41Held>>(dsv41_bench_layers * expert_chips);
    host_parallel(held->size(), [&](size_t at) {
        const uint32_t layer = dsv41_pass_slot(first, uint32_t(at / chips), 1u);
        const std::string path = dsv41_experts_path(shares, layer, uint32_t(at % chips));
        held->at(at) = dsv41_hold(path, Dsv41Hold::faulted);
        if (held->at(at).bytes != dsv41_manifest_file(dsv41_read_manifest(shares, layer), path).bytes) {
            throw std::runtime_error("dsv41 step: " + path + " is not its manifest's size");
        }
    });
    // A slot's strips are its expert's under the launch's places, as a load by them lays it.
    const auto strips = [held, first, chips, places = dsv41_places](uint32_t layer, uint32_t slot) {
        if (held->empty()) {
            throw std::runtime_error("dsv41 step: the farm's block holds no expert's strips, and slot " +
                                     std::to_string(slot) + "'s of the bench's layer " + std::to_string(layer) +
                                     " are asked for");
        }
        const uint32_t strips_layer = dsv41_pass_slot(first, layer, 1u);
        const uint32_t expert = dsv41_slot_expert(places, strips_layer, slot);
        return dsv41_held_expert(held->at(layer * chips + expert / TT_DSV41_CHIP_EXPERTS), strips_layer, expert);
    };
    const auto sections_layer = [sections_first](uint32_t layer) {
        if (layer > dsv41_dram_layers) {
            throw std::runtime_error("dsv41 step: the bench's layer " + std::to_string(layer) +
                                     " has no sections: no attention follows the model's last layer's FFN");
        }
        return dsv41_pass_slot(sections_first, layer, 1u);
    };
    return {strips,
            [shares, sections_layer](uint32_t layer) { return dsv41_share_sections(shares, sections_layer(layer)); },
            [sections_layer](uint32_t layer) { return dsv41_ships_indexer(sections_layer(layer)); },
            [sections_layer](uint32_t layer) { return dsv41_ships_compressor(sections_layer(layer)); },
            dsv41_share_row_tables(shares, sections_first),
            {dsv41_share_sites(shares, first)},
            dsv41_share_compress_rows(shares, sections_first),
            [shares, first](uint32_t layer) {
                const uint32_t slot = dsv41_pass_slot(first, layer, 1u);
                return Dsv41RouterSet{dsv41_share_router(shares, slot), dsv41_share_router_bias(shares, slot),
                                      dsv41_share_router_bias_vl(shares, slot)};
            },
            dsv41_synthetic_engram_w};
}

// The release's experts' strips by layer slot from the share files under `shares` (Dsv41SlotStrips), for the
// farm's slices: a slot's expert e's from its chip's experts file of the slot (a backbone slot's chip holds
// TT_DSV41_CHIP_EXPERTS of the model's, a stage's dsv41_dram_draft_chip_experts of its own), mapped when first asked
// for, its pages read as they are touched, and its manifest's size. The strips stand while the source does.
Dsv41SlotStrips dsv41_share_slot_strips(const std::string &shares) {
    struct Files {
        std::mutex mutex;
        std::map<uint32_t, Dsv41Held> held;
    };
    const auto files = std::make_shared<Files>();
    return [files, shares](uint32_t slot, uint32_t e) {
        if (slot >= dsv41_dram_slots || e >= dsv41_slot_experts(slot)) {
            throw std::runtime_error("dsv41 farm: the share files under " + shares + " hold no expert " +
                                     std::to_string(e) + " of layer slot " + std::to_string(slot));
        }
        const uint32_t chip = e / (dsv41_slot_experts(slot) / TT_EP32_CHIPS);
        const std::lock_guard lock(files->mutex);
        auto file = files->held.find(slot * TT_EP32_CHIPS + chip);
        if (file == files->held.end()) {
            const std::string path = dsv41_experts_path(shares, slot, chip);
            Dsv41Held held = dsv41_hold(path, Dsv41Hold::touched);
            if (held.bytes != dsv41_manifest_file(dsv41_read_manifest(shares, slot), path).bytes) {
                throw std::runtime_error("dsv41 farm: " + path + " is not its manifest's size");
            }
            file = files->held.emplace(slot * TT_EP32_CHIPS + chip, std::move(held)).first;
        }
        return dsv41_held_expert(file->second, slot, e);
    };
}

// The mark of farm chip `farm_chip` (a chip's index among the farm's) that holds the layer slots `slots` (a bit a
// slot) of the farm's slices re-cut from the share files under `shares`: on a load's mark's line under the farm's
// tag, so a load's launch refuses the chip and a load or a bench that writes its layers takes the mark. The slots
// are its reserved bytes; its signature is the farm's layout and each held slot's place and experts files'
// digests.
Dsv41ResidentMark dsv41_farm_mark(const std::string &shares, uint32_t farm_chip, uint64_t slots) {
    Sha256 sha;
    const auto add = [&](std::initializer_list<uint64_t> words) { sha.add(words.begin(), words.size() * 8u); };
    const char tag[] = "dsv41 farm slices 1: an expert's slices re-cut from its strips by tile, a chip's one or two "
                       "of an expert in the expert's two slots of a layer slot";
    sha.add(tag, sizeof(tag));
    add({farm_chip, TT_DSV41_FARM_CHIPS, TT_DSV41_XSLICE_HIDDEN, TT_DSV41_XSLICE_BYTES, TT_DSV41_XSLICE_SLOT_BYTES,
         TT_DSV41_FARM_LAYER_BYTES, slots});
    for (uint64_t left = slots; left; left &= left - 1u) {
        const uint32_t slot = uint32_t(std::countr_zero(left));
        add({slot, dsv41_farm_layer_dram(slot), dsv41_slot_experts(slot)});
        for (const Sha256::Digest &digest : dsv41_experts_digests(shares, slot)) {
            sha.add(digest.data(), digest.size());
        }
    }
    Dsv41ResidentMark mark{"dsv41 farm", 0u, uint32_t(std::popcount(slots)), {}, sha.finish()};
    static_assert(sizeof(mark.reserved) == sizeof(slots));
    std::memcpy(mark.reserved, &slots, sizeof(slots));
    return mark;
}

Dsv41Dram dsv41_device_dram(TtSimApi &api, size_t chip);

// The farm's weights from the share files under `shares`: the strips its slices are re-cut from, and a farm
// chip's mark read and written (dsv41_farm_mark). A chip under any other mark, or none, holds no slot.
Dsv41FarmWeights dsv41_share_farm(const std::string &shares) {
    const auto held = [shares](TtSimApi &api, size_t chip) {
        const Dsv41ResidentMark mark = dsv41_read_mark(dsv41_device_dram(api, chip));
        uint64_t slots;
        std::memcpy(&slots, mark.reserved, sizeof(slots));
        const bool farm = slots >> dsv41_dram_slots == 0u &&
                          mark == dsv41_farm_mark(shares, uint32_t(chip) - TT_DSV41_BLOCK_CHIPS, slots);
        return farm ? slots : uint64_t(0);
    };
    const auto mark = [shares](TtSimApi &api, size_t chip, uint64_t slots) {
        dsv41_write_mark(dsv41_device_dram(api, chip),
                         dsv41_farm_mark(shares, uint32_t(chip) - TT_DSV41_BLOCK_CHIPS, slots));
    };
    return {dsv41_share_slot_strips(shares), "the share files under " + shares, held, mark};
}

// Layer `layer`'s router tiles as a load of the tables files under `shares` holds them, [place TT_DSV41_BLOCK_CHIPS +
// q] (Dsv41RowWeights' router): what a chip at block place `place` holds on channel q, where its router tile q
// reads (dsv41_layer_table_pieces).
std::vector<std::vector<uint16_t>> dsv41_share_router(const std::string &shares, uint32_t layer) {
    static_assert(dsv41_dram_channels == TT_DSV41_BLOCK_CHIPS, "a router tile a channel");
    std::vector<std::vector<uint16_t>> tiles(TT_DSV41_BLOCK_CHIPS * TT_DSV41_BLOCK_CHIPS);
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        for (const Dsv41Piece &piece : dsv41_layer_table_pieces(shares, place, layer)) {
            if (piece.addr == dsv41_dram_router_addr(layer)) {
                tiles[place * TT_DSV41_BLOCK_CHIPS + piece.channel] = dsv41_table_values<uint16_t>(
                    piece.directory + "/" + piece.file, piece.record, piece.parts, dsv41_dram_router_layer_bytes / 2u);
            }
        }
    }
    return tiles;
}

// Layer `layer`'s router bias from the tables files under `shares`, every expert's in order (every place's file
// the same).
std::vector<float> dsv41_share_router_bias(const std::string &shares, uint32_t layer) {
    return dsv41_table_values<float>(
        dsv41_tables_directory(shares, layer) + "/" + dsv41_tables_name(0),
        "layers." + std::to_string(layer) + "." + dsv41_table_names[dsv41_dram_router_bias], 1, TT_DSV41_EXPERTS);
}

// Layer `layer`'s router bias of an image's rows (the release's layers.L.ffn.gate.bias_vl), every expert's in order,
// F32: the file beside the layer's tables files (dsv41_image_bias_path; tt-lab requant --dsv41 CHECKPOINT
// --image-bias). None where the shares hold no such file: a launch with an image's row then has no router for it.
std::vector<float> dsv41_share_router_bias_vl(const std::string &shares, uint32_t layer) {
    const std::string path = dsv41_image_bias_path(shares, layer);
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    std::vector<float> bias(TT_DSV41_EXPERTS);
    in.read((char *)bias.data(), std::streamsize(bias.size() * 4u));
    if (in.gcount() != std::streamsize(bias.size() * 4u) || in.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("dsv41 load: " + path + " is not " + std::to_string(TT_DSV41_EXPERTS) +
                                 " experts' F32 bias of an image's rows");
    }
    return bias;
}

// The weight of the norm that ends the cycle of layer slot `layer`, its last (the model's final norm after
// dsv41_final_norm_layer, the drafter's mtp.2.norm after its last stage), from that layer's tables files under
// `shares`, the places' slices in turn, as a load holds the model's (dsv41_dram_final_norm).
std::vector<float> dsv41_share_final_norm(const std::string &shares, uint32_t layer) {
    std::vector<float> norm;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        dsv41_require_final_norm(shares, layer, place);
        const std::vector<float> slice =
            dsv41_table_values<float>(dsv41_tables_directory(shares, layer) + "/" + dsv41_tables_name(place),
                                      dsv41_final_norm_record, 1, TT_DSV41_SLICE);
        norm.insert(norm.end(), slice.begin(), slice.end());
    }
    return norm;
}

// Parts `part` to `part + parts` of record `record` of the share file at `path`, as BF16 values.
std::vector<uint16_t> dsv41_share_bf16(const std::string &path, const std::string &record, uint64_t part,
                                       uint64_t parts) {
    const std::vector<uint8_t> bytes = dsv41_read_parts(path, record, part, parts);
    std::vector<uint16_t> values(bytes.size() / 2u);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

// Token `token`'s row of `width` BF16 values of a table by token over the channels (dsv41_token_table_files), from
// the token's channel's file of the set at `directory`.
std::vector<uint16_t> dsv41_share_token_row(const std::string &directory, std::string (*name)(uint32_t),
                                            std::string (*record)(uint32_t), uint32_t token, uint32_t width) {
    const uint32_t channel = dsv41_dram_embedding_channel(token);
    const std::string path = directory + "/" + name(channel);
    std::vector<uint16_t> row = dsv41_share_bf16(path, record(channel), token / dsv41_dram_channels, 1);
    if (token >= dsv41_dram_vocab || row.size() != width) {
        throw std::runtime_error("dsv41 step: " + path + " holds no row of " + std::to_string(width) +
                                 " BF16 values for token " + std::to_string(token));
    }
    return row;
}

// Token `token`'s embedding row from the share files under `shares`, BF16, as a load holds it
// (dsv41_dram_embedding_addr).
std::vector<uint16_t> dsv41_share_embedding_row(const std::string &shares, uint32_t token) {
    return dsv41_share_token_row(dsv41_embedding_directory(shares), dsv41_embedding_name, dsv41_embedding_record, token,
                                 TT_DSV41_DIM);
}

// Token `token`'s row of the drafter's Markov embed from the set under `shares` (dsv41_markov_embed_files), BF16.
std::vector<uint16_t> dsv41_share_markov_embed_row(const std::string &shares, uint32_t token) {
    return dsv41_share_token_row(dsv41_markov_directory(shares), dsv41_markov_embed_name, dsv41_markov_embed_record,
                                 token, dsv41_dram_markov_rank);
}

// Engram module `module`'s wkv column job `job`'s sections on block place `place` from the set under `shares`
// (dsv41_engram_wkv_files), and the module's gate weights there.
std::vector<uint8_t> dsv41_share_wkv(const std::string &shares, uint32_t module, uint32_t place, uint32_t job) {
    return dsv41_read_parts(dsv41_engram_wkv_directory(shares) + "/" + dsv41_engram_wkv_name(module, place),
                            dsv41_engram_wkv_record(module, job), 0, TT_DSV41_WKV_PARTS);
}

std::vector<float> dsv41_share_engram_gate(const std::string &shares, uint32_t module, uint32_t place) {
    return dsv41_table_values<float>(dsv41_engram_wkv_directory(shares) + "/" + dsv41_engram_wkv_name(module, place),
                                     dsv41_engram_gate_record(module), 1, TT_DSV41_HC_K);
}

// Vocabulary tile `tile`'s head weights from the set under `shares` (dsv41_head_files): BF16, [part][K chunk]
// [vocabulary row][k].
std::vector<uint16_t> dsv41_share_head_tile(const std::string &shares, uint32_t tile) {
    const uint32_t place = tile / dsv41_dram_head_tiles;
    return dsv41_share_bf16(dsv41_head_directory(shares) + "/" + dsv41_head_name(place), dsv41_head_record(place),
                            uint64_t(tile % dsv41_dram_head_tiles) * TT_DSV41_LOGITS_PARTS, TT_DSV41_LOGITS_PARTS);
}

// Vocabulary tile `tile`'s weights of the drafter's Markov head from the set under `shares`
// (dsv41_markov_head_files): BF16, [K chunk][vocabulary row][k].
std::vector<uint16_t> dsv41_share_markov_head_tile(const std::string &shares, uint32_t tile) {
    const uint32_t place = tile / dsv41_dram_head_tiles;
    return dsv41_share_bf16(dsv41_markov_directory(shares) + "/" + dsv41_markov_head_name(place),
                            dsv41_markov_head_record(place), tile % dsv41_dram_head_tiles, 1);
}

// Throws unless a chip's extents lie apart: no byte of its DRAM is written twice.
void dsv41_require_apart(std::vector<Dsv41Extent> extents) {
    std::sort(extents.begin(), extents.end(), [](const Dsv41Extent &a, const Dsv41Extent &b) {
        return std::pair(a.channel, a.addr) < std::pair(b.channel, b.addr);
    });
    for (size_t i = 1; i < extents.size(); ++i) {
        const Dsv41Extent &before = extents[i - 1u];
        if (before.channel == extents[i].channel && before.addr + before.bytes > extents[i].addr) {
            throw std::runtime_error("dsv41 load: two extents of channel " + std::to_string(before.channel) +
                                     " meet at " + std::to_string(extents[i].addr));
        }
    }
}

// Lets go of a passing extent's pages once its bytes are written or compared, so a load holds a run of a bucket in
// memory and not the bucket: MADV_PAGEOUT reclaims a clean file page that this mapping alone maps, out of the page
// cache with its mapping (MADV_DONTNEED would keep it cached; a drop by the file skips a mapped page). The pages the
// extent covers whole: one it shares with a neighbour, which another thread may still read, stays to the release.
void dsv41_let_go(const Dsv41Extent &e) {
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = (uintptr_t(e.data) + page - 1u) / page * page;
    const uintptr_t end = (uintptr_t(e.data) + e.bytes) / page * page;
    if (e.passing && begin < end && madvise((void *)begin, end - begin, MADV_PAGEOUT) != 0) {
        throw std::runtime_error(std::string("dsv41 load: cannot let a passing extent's pages go: ") +
                                 std::strerror(errno));
    }
}

void dsv41_write_extents(const Dsv41Dram &dram, const std::vector<Dsv41Extent> &extents) {
    for (const Dsv41Extent &e : extents) {
        dram.write(e.channel, e.addr, e.data, e.bytes);
        dsv41_let_go(e);
    }
}

// Throws unless the chip's DRAM holds each extent's bytes: read back and compared, with no hash.
void dsv41_require_extents(const Dsv41Dram &dram, const std::vector<Dsv41Extent> &extents) {
    constexpr uint64_t chunk = 1u << 20;
    std::vector<uint8_t> read(chunk);
    for (const Dsv41Extent &e : extents) {
        for (uint64_t done = 0; done < e.bytes; done += chunk) {
            const uint64_t bytes = std::min(chunk, e.bytes - done);
            dram.read(e.channel, e.addr + done, read.data(), bytes);
            if (std::memcmp(read.data(), e.data + done, bytes) != 0) {
                throw std::runtime_error("dsv41 load: channel " + std::to_string(e.channel) + " does not hold " +
                                         std::to_string(bytes) + " B of its files at " + std::to_string(e.addr + done));
            }
        }
        dsv41_let_go(e);
    }
}

// One of a chip's Ethernet links to another chip of the Galaxy: its channel, and the peer's.
struct Dsv41Link {
    uint32_t channel;
    uint32_t peer;
    uint32_t peer_channel;

    bool operator==(const Dsv41Link &) const = default;
};

// A chip's block and place by the Ethernet grid (dsv41_grid_place) and its links as scanned at startup, with the PCI
// address of the device it was scanned on. A reset chip's links cannot be scanned, and its address stays with its
// socket.
struct Dsv41ChipPlace {
    std::string pci;
    uint32_t place;
    std::vector<Dsv41Link> links;

    bool operator==(const Dsv41ChipPlace &) const = default;
};

constexpr const char *dsv41_places_tag = "dsv41 places 2";

// The saved table's text: its tag, then a line a chip in order.
std::string dsv41_places_text(const std::vector<Dsv41ChipPlace> &places) {
    std::string text = std::string(dsv41_places_tag) + "\n";
    for (size_t chip = 0; chip < places.size(); ++chip) {
        text += "chip " + std::to_string(chip) + " pci " + places[chip].pci + " place " +
                std::to_string(places[chip].place) + " links";
        for (const Dsv41Link &link : places[chip].links) {
            text += " " + std::to_string(link.channel) + ":" + std::to_string(link.peer) + "." +
                    std::to_string(link.peer_channel);
        }
        text += "\n";
    }
    return text;
}

// The table `text` holds, refused unless it is one dsv41_places_text wrote: every chip in order, each device once,
// the places each once from 0, every link held by both its ends.
std::vector<Dsv41ChipPlace> dsv41_parse_places(const std::string &text) {
    std::istringstream lines(text);
    std::string line;
    if (!std::getline(lines, line) || line != dsv41_places_tag) {
        throw std::runtime_error(std::string("dsv41 load: a places table starts with \"") + dsv41_places_tag + "\"");
    }
    std::vector<Dsv41ChipPlace> places;
    std::set<std::string> devices;
    std::set<uint32_t> taken;
    while (std::getline(lines, line)) {
        const std::string refusal =
            "dsv41 load: the places table's line for chip " + std::to_string(places.size()) + " reads \"" + line + "\"";
        uint32_t chip = 0;
        uint32_t place = 0;
        char pci[16] = {};
        int end = 0;
        if (std::sscanf(line.c_str(), "chip %u pci %15s place %u links%n", &chip, pci, &place, &end) != 3 || end == 0 ||
            chip != places.size()) {
            throw std::runtime_error(refusal);
        }
        std::vector<Dsv41Link> links;
        for (int more = 0; size_t(end) < line.size(); end += more) {
            Dsv41Link link{};
            more = 0;
            if (std::sscanf(line.c_str() + end, " %u:%u.%u%n", &link.channel, &link.peer, &link.peer_channel, &more) !=
                    3 ||
                more == 0) {
                throw std::runtime_error(refusal);
            }
            links.push_back(link);
        }
        places.push_back({pci, place, links});
        devices.insert(pci);
        taken.insert(place);
    }
    if (places.empty() || devices.size() != places.size() || taken.size() != places.size() ||
        *taken.rbegin() != places.size() - 1u) {
        throw std::runtime_error("dsv41 load: the places table's " + std::to_string(places.size()) +
                                 " chips do not hold each device and each place once");
    }
    for (size_t chip = 0; chip < places.size(); ++chip) {
        for (const Dsv41Link &link : places[chip].links) {
            const Dsv41Link back = {link.peer_channel, uint32_t(chip), link.channel};
            if (link.peer >= places.size() || link.peer == chip ||
                std::count(places[link.peer].links.begin(), places[link.peer].links.end(), back) != 1) {
                throw std::runtime_error("dsv41 load: the places table's link of chip " + std::to_string(chip) +
                                         "'s channel " + std::to_string(link.channel) + " is not its peer's");
            }
        }
    }
    return places;
}

// Both ends of every link of `chip` in the table.
std::vector<EthEnd> dsv41_link_ends(const std::vector<Dsv41ChipPlace> &places, uint32_t chip) {
    std::vector<EthEnd> ends;
    for (const Dsv41Link &link : places[chip].links) {
        ends.push_back({chip, link.channel});
        ends.push_back({link.peer, link.peer_channel});
    }
    return ends;
}

// Throws unless the chips open now, by their PCI addresses in `present`, are the devices `saved` was scanned on, in
// its order.
void dsv41_require_devices(const std::vector<Dsv41ChipPlace> &saved, const std::vector<std::string> &present) {
    if (saved.size() != present.size()) {
        throw std::runtime_error("dsv41 load: the places table holds " + std::to_string(saved.size()) + " chips, " +
                                 std::to_string(present.size()) + " are open");
    }
    for (size_t chip = 0; chip < saved.size(); ++chip) {
        if (saved[chip].pci != present[chip]) {
            throw std::runtime_error("dsv41 load: chip " + std::to_string(chip) + " is the device at " + present[chip] +
                                     ", the places table was saved with it at " + saved[chip].pci);
        }
    }
}

// The dry run on a chip with nothing harvested: every channel's layer weights under the plan of teams of `team`
// at `users` users a chip and, with the share files under `shares`, each chip's resident signature at its
// nominal place, its head laid by the strips' table.
void dsv41_load_dry(uint32_t team, uint32_t users, const char *shares) {
    const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), team);
    const auto prices = dsv41_price_channels(dsv41_member_ranges(plan, dsv41_shared_roles(plan, users)));
    std::printf("a chip with nothing harvested, teams of %u, %u users a chip: %zu members\n", team, users,
                plan.members.size());
    dsv41_print_prices(prices);
    dsv41_print_least_spare({prices});
    dsv41_print_regions();
    dsv41_require_channels("the nominal chip", prices);
    std::printf("dsv41 load: every channel's layers end inside its region\n");
    for (uint32_t chip = 0; shares && chip < TT_EP32_CHIPS; ++chip) {
        const uint32_t place = chip % TT_DSV41_BLOCK_CHIPS;
        const Sha256::Digest signature = dsv41_resident_signature(
            chip, place, users, plan, 0,
            dsv41_whole_digests(shares, chip, place, plan, dsv41_head_table_strips, {}, false, std::nullopt));
        std::printf("chip %2u at place %u: resident signature %s (the head laid by table %u)\n", chip, place,
                    Sha256::hex(signature).c_str(), dsv41_head_table_strips);
    }
}

// Throws unless a channel's members' ranges lie apart in address order, each layer inside its stride (a member
// with no job's is empty, where the next begins).
void dsv41_require_ranges(std::vector<Dsv41MemberRange> ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const Dsv41MemberRange &a, const Dsv41MemberRange &b) {
        return std::tuple(a.channel, a.addr, a.stride) < std::tuple(b.channel, b.addr, b.stride);
    });
    for (size_t i = 0; i < ranges.size(); ++i) {
        const Dsv41MemberRange &r = ranges[i];
        const bool first = i == 0 || ranges[i - 1].channel != r.channel;
        const uint64_t begin =
            first ? dsv41_dram_sections_base : ranges[i - 1].addr + ranges[i - 1].stride * dsv41_dram_slots;
        if (r.addr != begin || r.layer_bytes > r.stride || r.stride % dsv41_dram_stride_unit) {
            throw std::runtime_error("dsv41 load: a member's layers overlap another's or pass their stride");
        }
    }
}

// The strips carry every value to its place: an expert of a chip through the expert jobs' proxy on a random row,
// against the release's formula (Expert.forward, swiglu_limit 10) in double on the row test's layer.
void dsv41_load_test_strips() {
    constexpr uint32_t chip = 3;
    constexpr uint32_t e = 5;
    constexpr double limit = 10.0;
    const Dsv41Strips strips = dsv41_expert_strips(dsv41_release_strips(row_test_rows),
                                                   chip * TT_DSV41_CHIP_EXPERTS + e, TT_DSV41_CHIP_EXPERTS);
    std::mt19937 rng(4102u);
    std::vector<uint16_t> row(TT_DSV41_DIM);
    std::generate(row.begin(), row.end(),
                  [&] { return fp32_to_bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng)); });
    std::vector<uint16_t> hidden(TT_DSV41_EXPERT_INTER);
    std::vector<uint16_t> down(TT_DSV41_DIM);
    dsv41_token_expected(strips, e, row.data(), 1.0f, hidden.data(), down.data());

    const std::string expert = "ffn.experts." + std::to_string(chip * TT_DSV41_CHIP_EXPERTS + e) + ".";
    const std::vector<float> values = dsv41_row_from_bf16(row);
    const std::vector<double> x(values.begin(), values.end());
    const std::vector<double> gate =
        row_test_product((expert + "w1.weight").c_str(), 0, TT_DSV41_EXPERT_INTER, x.data());
    const std::vector<double> up = row_test_product((expert + "w3.weight").c_str(), 0, TT_DSV41_EXPERT_INTER, x.data());
    std::vector<double> want_hidden(TT_DSV41_EXPERT_INTER);
    std::transform(gate.begin(), gate.end(), up.begin(), want_hidden.begin(), [&](double g, double u) {
        const double clamped = std::min(g, limit);
        return clamped / (1.0 + std::exp(-clamped)) * std::clamp(u, -limit, limit);
    });
    std::vector<float> want[2];
    row_append(want[0], want_hidden);
    row_append(want[1], row_test_product((expert + "w2.weight").c_str(), 0, TT_DSV41_DIM, want_hidden.data()));
    QuantError errors[2];
    errors[0].add(want[0].data(), dsv41_row_from_bf16(hidden).data(), hidden.size());
    errors[1].add(want[1].data(), dsv41_row_from_bf16(down).data(), down.size());
    std::printf(
        "dsv41 load: an expert's strips against the release's formula: hidden %.4f%%, down %.4f%% relative RMS\n",
        100.0 * errors[0].relative_rms(), 100.0 * errors[1].relative_rms());
    if (errors[0].relative_rms() > 3e-2 || errors[1].relative_rms() > 3e-2) {
        throw std::runtime_error("dsv41 load: an expert's strips do not carry its tensors' values to their places");
    }
}

// A chip's DRAM in memory: each write kept by its channel and address. A read must lie inside one write, so a
// read of bytes no load placed throws.
using Dsv41Memory = std::array<std::map<uint64_t, std::vector<uint8_t>>, dsv41_dram_channels>;

Dsv41Dram dsv41_memory_dram(Dsv41Memory &memory) {
    const auto write = [&memory](uint32_t channel, uint64_t addr, const uint8_t *data, size_t bytes) {
        memory[channel][addr] = std::vector<uint8_t>(data, data + bytes);
    };
    const auto read = [&memory](uint32_t channel, uint64_t addr, uint8_t *data, size_t bytes) {
        const auto after = memory[channel].upper_bound(addr);
        if (after == memory[channel].begin() ||
            addr + bytes > std::prev(after)->first + std::prev(after)->second.size()) {
            throw std::runtime_error("dsv41 load test: a read of channel " + std::to_string(channel) + " at " +
                                     std::to_string(addr) + " is not inside one write");
        }
        std::memcpy(data, std::prev(after)->second.data() + (addr - std::prev(after)->first), bytes);
    };
    return {write, read};
}

// A share file in memory with no file behind it, as dsv41_hold holds one: each record's parts one after another.
Dsv41Held dsv41_memory_held(const std::map<std::string, std::vector<std::vector<uint8_t>>> &records) {
    const auto bytes = std::make_shared<std::vector<uint8_t>>();
    Dsv41Held held{"a file in memory", {}, 0, {}};
    for (const auto &[name, parts] : records) {
        held.spans[name] = {name, bytes->size(), parts.size(), parts.front().size()};
        for (const std::vector<uint8_t> &part : parts) {
            bytes->insert(bytes->end(), part.begin(), part.end());
        }
    }
    held.data = {bytes, bytes->data()};
    held.bytes = bytes->size();
    return held;
}

// Chip `chip`'s experts' file of a layer in memory, made of `strips`.
Dsv41Held dsv41_memory_experts(uint32_t layer, uint32_t chip, const Dsv41Strips &strips) {
    std::map<std::string, std::vector<std::vector<uint8_t>>> experts;
    for (uint32_t at = 0; at < TT_DSV41_CHIP_EXPERTS * 3u; ++at) {
        experts[dsv41_strips_record(layer, chip * TT_DSV41_CHIP_EXPERTS + at / 3u, row_matrices[at % 3u])] =
            strips[at / 3u][at % 3u];
    }
    return dsv41_memory_held(experts);
}

// A layer's extents from its share files in memory, the files made of `strips` and `sections`, every expert in its
// own slot.
std::vector<Dsv41Extent> dsv41_memory_extents(const Dsv41Placement &p, uint32_t layer, const Dsv41Strips &strips,
                                              const Dsv41Sections &sections, std::vector<Dsv41Held> &files) {
    std::map<std::string, std::vector<std::vector<uint8_t>>> jobs;
    for (const Dsv41SharedRole &r : p.roles) {
        if (dsv41_role_job_bytes(r.role) != 0u) {
            jobs[dsv41_sections_record(dsv41_dram_slot_attention(layer), p.place, r.role, dsv41_role_job(r))] = {
                sections(p.place, r.role, dsv41_role_job(r))};
        }
    }
    files = {dsv41_memory_experts(layer, p.chip, strips), dsv41_memory_held(jobs)};
    const Dsv41Places none;
    std::vector<Dsv41Extent> extents =
        dsv41_slots_extents(p, layer, {none, nullptr}, [&](uint32_t) -> const Dsv41Held & { return files[0]; });
    const std::vector<Dsv41Extent> more = dsv41_sections_extents(p, layer, files[1]);
    extents.insert(extents.end(), more.begin(), more.end());
    return extents;
}

// A layer slot placed by a chip's plan (the layer's strips, the next layer's sections) reads back from where the
// plan put it: the sections hashed as their share file hashes from its source, at one and two halves of block
// rows, and every strip as placed, at one. A changed byte of a channel reads back changed, and the mark reads back
// as written. The slot's extents from its files in memory are the slot's pieces' bytes at their places, every
// byte once.
void dsv41_load_test_place() {
    constexpr uint32_t chip = 3;
    constexpr uint32_t layer = 5;
    constexpr uint32_t half = TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_BLOCK_CHIPS;
    const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), 10);
    const Dsv41Strips strips = dsv41_strips(dsv41_synthetic_strips(layer));
    const uint32_t attention = dsv41_dram_slot_attention(layer);
    const Dsv41Sections sections = dsv41_synthetic_sections(attention);
    for (const uint32_t users : {TT_DSV41_MAX_BLOCK_ROWS / TT_DSV41_BLOCK_CHIPS, half}) {
        const Dsv41Placement p = dsv41_placement(chip, chip % TT_DSV41_BLOCK_CHIPS, users, plan);
        Dsv41Memory memory;
        const Dsv41Dram dram = dsv41_memory_dram(memory);
        const uint64_t placed = dsv41_place_layer(dram, dsv41_slot_pieces(p, layer, strips, sections));
        std::vector<Dsv41Held> files;
        const std::vector<Dsv41Extent> extents = dsv41_memory_extents(p, layer, strips, sections, files);
        dsv41_require_apart(extents);
        dsv41_require_extents(dram, extents);
        const auto sum = [](uint64_t bytes, const auto &part) { return bytes + part.bytes; };
        if (std::accumulate(extents.begin(), extents.end(), uint64_t(0), sum) != placed) {
            throw std::runtime_error("dsv41 load: a layer's extents are not its slot's pieces' bytes at " +
                                     std::to_string(users) + " users a chip");
        }
        const Dsv41StripSource held_strips = dsv41_resident_strips(dram, p, layer);
        const Dsv41Sections held_sections = dsv41_resident_sections(dram, p, layer);
        const Sha256::Digest digest = dsv41_chip_sections_file(p, attention, sections).digest;
        if (dsv41_chip_sections_file(p, attention, held_sections).digest != digest) {
            throw std::runtime_error("dsv41 load: a placed layer's sections do not read back as their share file at " +
                                     std::to_string(users) + " users a chip");
        }
        const Dsv41ResidentMark mark = dsv41_layer_mark(p, layer, {digest, digest});
        dsv41_write_mark(dram, mark);
        if (dsv41_read_mark(dram) != mark || mark == dsv41_layer_mark(p, layer + 1u, {digest, digest})) {
            throw std::runtime_error("dsv41 load: the resident mark does not read back or follow its layer");
        }
        if (users != half) {
            continue;
        }
        // Every strip itself: hashing the experts' file twice would take the test seconds.
        if (dsv41_strips(held_strips) != strips) {
            throw std::runtime_error("dsv41 load: a placed layer's strips do not read back as placed");
        }
        // And each as the step bench takes it from the experts' file.
        for (uint32_t at = 0; at < TT_DSV41_CHIP_EXPERTS * 3u; ++at) {
            const Dsv41Matrix m = Dsv41Matrix(at % 3u);
            const Dsv41ExpertStrips expert = dsv41_held_expert(files[0], layer, chip * TT_DSV41_CHIP_EXPERTS + at / 3u);
            for (uint32_t strip = 0; strip < strips[at / 3u][m].size(); ++strip) {
                if (std::memcmp(expert(m, strip), strips[at / 3u][m][strip].data(), dsv41_strip_bytes(m)) != 0) {
                    throw std::runtime_error("dsv41 load: an experts file's strip is not its expert's");
                }
            }
        }
        // Member 0's first strip and a byte of each member's copy of each job's sections in turn, changed in its
        // channel: the strip reads back changed, the sections changed or refused (a job other members hold too).
        const Dsv41Member &member = p.plan.members[0];
        const Dsv41StripPlace first = dsv41_strip_place(p.shares, member.expert, dsv41_gate, member.share.first_chunk);
        memory[first.channel].at(dsv41_dram_expert_addr(member.expert, layer))[first.offset] ^= 1u;
        if (held_strips(member.expert, dsv41_gate, member.share.first_chunk) ==
            strips[member.expert][dsv41_gate][member.share.first_chunk]) {
            throw std::runtime_error("dsv41 load: a changed strip reads back unchanged");
        }
        const auto unchanged = [&](const Dsv41SharedRole &r) {
            try {
                return held_sections(p.place, r.role, dsv41_role_job(r)) ==
                       sections(p.place, r.role, dsv41_role_job(r));
            } catch (const std::runtime_error &) {
                return false;
            }
        };
        for (size_t r = 0; r < p.roles.size(); ++r) {
            const Dsv41SharedRole &job = p.roles[r];
            if (dsv41_role_job_bytes(job.role) == 0u) {
                continue;
            }
            uint8_t &byte =
                memory[p.ranges[job.at].channel].at(dsv41_slot_addr(p, job.at, layer))[dsv41_role_offset(p.roles, r)];
            byte ^= 1u;
            if (unchanged(job)) {
                throw std::runtime_error("dsv41 load: a changed byte of member " + std::to_string(job.at) +
                                         "'s copy of a job's sections reads back unchanged");
            }
            byte ^= 1u;
        }
    }
    std::printf("dsv41 load: a layer placed by the plan reads back, its sections as their share file\n");
}

// Throws unless `dram` holds the share `m`'s sections `want` of a vocabulary set (dsv41_vocabulary_set_bytes), each
// of `chunks` K chunks, where `lies` puts a section.
template<typename Lies>
void dsv41_require_member_sections(const Dsv41Dram &dram, const TtDsv41HeadMember &m, const std::vector<uint8_t> &want,
                                   uint32_t chunks, const Lies &lies) {
    constexpr uint32_t chunk_bytes = dsv41_logits_tile_bytes(TT_EP32_WEIGHTS_BF16);
    const uint32_t section_bytes = chunks * dsv41_logits_bank_tiles(m.tiles) * chunk_bytes;
    for (size_t at = 0; at < want.size(); at += chunk_bytes) {
        const Dsv41DramHeadSection section = lies(uint32_t(at / section_bytes));
        uint8_t got[chunk_bytes];
        dram.read(section.channel, section.addr + at % section_bytes, got, chunk_bytes);
        if (std::memcmp(got, &want[at], chunk_bytes) != 0) {
            throw std::runtime_error("dsv41 load: a vocabulary set's share from tile " + std::to_string(m.first) +
                                     " does not read back as the step's proxy takes it at byte " + std::to_string(at));
        }
    }
}

// A chip's share of the head laid by each of the layout's tables reads back, member by member, as the step bench's
// proxy takes the members' sections from the set (dsv41_head_set_bytes): every chunk of every tile's part once, and
// the synthetic head's signature cleared.
void dsv41_load_test_head() {
    constexpr uint32_t place = 3, first = place * dsv41_dram_head_tiles;
    const Dsv41Placement p = dsv41_placement(place, place, TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_BLOCK_CHIPS,
                                             plan_dsv41_moe(dsv41_nominal_workers(), 10));
    std::vector<std::vector<uint8_t>> parts(size_t(dsv41_dram_head_tiles) * TT_DSV41_LOGITS_PARTS,
                                            std::vector<uint8_t>(dsv41_head_part_bytes));
    for (size_t at = 0; at < parts.size() * dsv41_head_part_bytes; ++at) {
        parts[at / dsv41_head_part_bytes][at % dsv41_head_part_bytes] = uint8_t(dsv41_head_mix(uint32_t(at), 0u, 3u));
    }
    const Dsv41Held file = dsv41_memory_held({{dsv41_head_record(place), parts}});
    const Dsv41HeadTiles tiles = [&](uint32_t tile) {
        std::vector<uint16_t> w;
        for (size_t part = 0; part < TT_DSV41_LOGITS_PARTS; ++part) {
            const std::vector<uint8_t> &bytes = parts[(tile - first) * TT_DSV41_LOGITS_PARTS + part];
            w.resize(w.size() + bytes.size() / 2u);
            std::memcpy(w.data() + w.size() - bytes.size() / 2u, bytes.data(), bytes.size());
        }
        return w;
    };
    const uint64_t share = uint64_t(parts.size()) * dsv41_head_part_bytes;
    for (const uint32_t table : {dsv41_head_table_strips, dsv41_head_table_even}) {
        Dsv41Memory memory;
        const Dsv41Dram dram = dsv41_memory_dram(memory);
        const std::vector<Dsv41Extent> extents = dsv41_head_extents(p, table, file);
        dsv41_require_apart(extents);
        dsv41_write_extents(dram, extents);
        uint64_t compared = 0;
        for (const TtDsv41HeadMember &m : dsv41_head_layout(p.plan, table).members) {
            const std::vector<uint8_t> want = dsv41_head_set_bytes(m, first, tiles);
            dsv41_require_member_sections(dram, m, want, TT_DSV41_LOGITS_PART_CHUNKS, [&](uint32_t section) {
                return dsv41_dram_head_section(m, TT_EP32_WEIGHTS_BF16, section);
            });
            compared += want.size();
        }
        std::array<uint8_t, 64> signature;
        signature.fill(1u);
        dram.read(dsv41_signature_channel, dsv41_dram_head_signature().addr, signature.data(), signature.size());
        const auto sum = [](uint64_t bytes, const Dsv41Extent &e) { return bytes + e.bytes; };
        if (compared != share || signature != std::array<uint8_t, 64>{} ||
            std::accumulate(extents.begin(), extents.end(), uint64_t(0), sum) != share + signature.size()) {
            throw std::runtime_error("dsv41 load: the head's extents by table " + std::to_string(table) +
                                     " are not the chip's share once and the synthetic head's signature cleared");
        }
    }
    std::printf("dsv41 load: a chip's share of the head (%.1f MB) laid by each of the layout's tables reads back as "
                "the step's proxy takes its members' sections\n",
                double(share) / 1e6);
}

// A new directory of a test's own, which the test removes.
std::string dsv41_test_directory() {
    std::string made = (std::filesystem::temp_directory_path() / "tt-lab-dsv41-load-XXXXXX").string();
    if (!mkdtemp(made.data())) {
        throw std::runtime_error("dsv41 load test: no temporary directory");
    }
    return made;
}

// `parts` parts of `bytes` mixed bytes each, by `salt`: a test's record.
std::vector<std::vector<uint8_t>> dsv41_mixed_parts(size_t parts, size_t bytes, uint32_t salt) {
    std::vector<std::vector<uint8_t>> made(parts, std::vector<uint8_t>(bytes));
    for (size_t at = 0; at < parts * bytes; ++at) {
        made[at / bytes][at % bytes] = uint8_t(dsv41_head_mix(uint32_t(at), 0u, salt));
    }
    return made;
}

// A chip's Markov tables laid beside its head by each of the layout's tables. Its share of head reads back, member
// by member, through the member's lanes as a section a bank of the set's tiles (dsv41_markov_set_bytes): every
// chunk of every tile once, apart from the head's sets and their signature. embed's rows lie by token on their
// channels (dsv41_dram_markov_embed_addr).
void dsv41_load_test_markov() {
    constexpr uint32_t place = 3, first = place * dsv41_dram_head_tiles, unit = dsv41_dram_markov_head_unit_bytes;
    const Dsv41Placement p = dsv41_placement(place, place, TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_BLOCK_CHIPS,
                                             plan_dsv41_moe(dsv41_nominal_workers(), 10));
    const auto mixed = dsv41_mixed_parts;
    const std::vector<std::vector<uint8_t>> markov_parts = mixed(dsv41_dram_head_tiles, unit, 6u);
    const Dsv41Held markov = dsv41_memory_held({{dsv41_markov_head_record(place), markov_parts}});
    const Dsv41Held head =
        dsv41_memory_held({{dsv41_head_record(place),
                            mixed(size_t(dsv41_dram_head_tiles) * TT_DSV41_LOGITS_PARTS, dsv41_head_part_bytes, 3u)}});
    const Dsv41HeadTiles tiles = [&](uint32_t tile) {
        std::vector<uint16_t> w(unit / 2u);
        std::memcpy(w.data(), markov_parts[tile - first].data(), unit);
        return w;
    };
    const uint64_t share = uint64_t(dsv41_dram_head_tiles) * unit;
    for (const uint32_t table : {dsv41_head_table_strips, dsv41_head_table_even}) {
        Dsv41Memory memory;
        const Dsv41Dram dram = dsv41_memory_dram(memory);
        std::vector<Dsv41Extent> extents = dsv41_markov_head_extents(p, table, markov);
        const auto sum = [](uint64_t bytes, const Dsv41Extent &e) { return bytes + e.bytes; };
        const uint64_t laid = std::accumulate(extents.begin(), extents.end(), uint64_t(0), sum);
        const std::vector<Dsv41Extent> beside = dsv41_head_extents(p, table, head);
        extents.insert(extents.end(), beside.begin(), beside.end());
        dsv41_require_apart(extents);
        dsv41_write_extents(dram, extents);
        uint64_t compared = 0;
        for (const TtDsv41HeadMember &m : dsv41_head_layout(p.plan, table).members) {
            const std::vector<uint8_t> want = dsv41_markov_set_bytes(m, first, tiles);
            dsv41_require_member_sections(dram, m, want, dsv41_dram_markov_chunks,
                                          [&](uint32_t bank) { return dsv41_dram_markov_head_section(m, bank); });
            compared += want.size();
        }
        const bool inside = std::all_of(
            extents.begin(), extents.begin() + ptrdiff_t(extents.size() - beside.size()), [](const Dsv41Extent &e) {
                return dsv41_dram_markov_head().addr <= e.addr && e.addr + e.bytes <= dsv41_dram_markov_head().end;
            });
        if (compared != share || laid != share || !inside) {
            throw std::runtime_error("dsv41 load: the Markov head's extents by table " + std::to_string(table) +
                                     " are not the chip's share once in the head's third set");
        }
    }
    // embed, a file a channel in memory: token t's row on channel t mod 8.
    const std::string shares = "memory";
    std::map<std::string, Dsv41Held> files;
    std::vector<std::vector<std::vector<uint8_t>>> rows;
    for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
        rows.push_back(mixed((dsv41_dram_vocab + dsv41_dram_channels - 1u - channel) / dsv41_dram_channels,
                             dsv41_dram_markov_embed_row_bytes, 16u + channel));
        files.emplace(dsv41_markov_directory(shares) + "/" + dsv41_markov_embed_name(channel),
                      dsv41_memory_held({{dsv41_markov_embed_record(channel), rows.back()}}));
    }
    Dsv41Memory memory;
    const Dsv41Dram dram = dsv41_memory_dram(memory);
    const std::vector<Dsv41Extent> extents = dsv41_piece_extents(files, dsv41_markov_embed_pieces(shares));
    dsv41_require_apart(extents);
    dsv41_write_extents(dram, extents);
    for (const uint32_t token : {0u, 7u, 8u, 71003u, dsv41_dram_vocab - 1u}) {
        std::vector<uint8_t> got(dsv41_dram_markov_embed_row_bytes);
        dram.read(dsv41_dram_embedding_channel(token), dsv41_dram_markov_embed_addr(token), got.data(), got.size());
        if (got != rows[token % dsv41_dram_channels][token / dsv41_dram_channels]) {
            throw std::runtime_error("dsv41 load: the Markov embed's row of token " + std::to_string(token) +
                                     " does not lie on its channel at its address");
        }
    }
    std::printf("dsv41 load: a chip's share of the Markov head (%.1f MB) laid by each of the layout's tables reads "
                "back through its members' lanes beside the head's sets; the Markov embed's rows lie by token\n",
                double(share) / 1e6);
}

// The digests and signatures a load takes of Engram on the chip at grid place `place`, from sets written for the
// test: every file a line of its own byte, module 1's bucket's channel 5 file's raised by `changed`.
std::pair<std::vector<Sha256::Digest>, std::vector<Dsv41Signature>> dsv41_test_engram_marks(uint32_t place,
                                                                                            uint8_t changed) {
    const std::string made = dsv41_test_directory();
    const auto file = [](const std::string &name, uint8_t value) {
        return Dsv41SetFile{name, {{name, ttq_format_dsv41_table, 1, 64, [value](uint64_t) {
                                        return std::vector<uint8_t>(64, value);
                                    }}}};
    };
    std::vector<Dsv41SetFile> wkv;
    for (uint32_t at = 0; at < dsv41_engram_wkv_set_files; ++at) {
        wkv.push_back(file(dsv41_engram_wkv_name(at / TT_DSV41_BLOCK_CHIPS, at % TT_DSV41_BLOCK_CHIPS), uint8_t(at)));
    }
    (void)dsv41_write_set(dsv41_engram_wkv_directory(made), wkv);
    (void)dsv41_write_set(dsv41_engram_map_directory(made), {file(dsv41_engram_map_name, 77u)});
    for (const Dsv41EngramBucket &bucket : dsv41_engram_buckets(dsv41_step_engram_layout(), place)) {
        std::vector<Dsv41SetFile> channels;
        for (uint32_t channel = 0; channel < dsv41_dram_channels; ++channel) {
            const bool raised = bucket.module == 1u && channel == 5u;
            channels.push_back(file(dsv41_engram_bucket_name(channel),
                                    uint8_t(100u + bucket.id() + channel + (raised ? changed : 0u))));
        }
        (void)dsv41_write_set(dsv41_engram_bucket_directory(made, bucket.module, bucket.lookup), channels);
    }
    const auto marks = std::pair(dsv41_engram_digests(made, place), dsv41_engram_signatures(made, place));
    std::filesystem::remove_all(made);
    return marks;
}

// Engram on a load, a chip with a bucket of each module. A bucket's pieces put its row g on channel g mod the
// channels at dsv41_engram_row_dram; the token map lies by token on channel 0; the place's projection's parts and
// gate weights lie where its members and summers read them; each byte is laid once, and the load's signatures lie
// clear of it all, say the release's and refuse a bench's writer on a loaded chip alone. Every bucket of the
// release has one chip and fits its module's range under the signature. The digests a load's mark takes of Engram
// and its signatures follow the chip's files.
void dsv41_load_test_engram() {
    constexpr uint32_t place = 10, block_place = place % TT_DSV41_BLOCK_CHIPS, rows = 4099;
    constexpr uint32_t channels = dsv41_dram_channels, map_lines = TT_DSV41_VOCAB / dsv41_engram_map_line;
    const std::string shares = "memory";
    const Dsv41EngramLayout &layout = dsv41_step_engram_layout();
    const std::vector<Dsv41EngramBucket> buckets = dsv41_engram_buckets(layout, place);
    const std::vector<Dsv41EngramTable> held = dsv41_engram_held(shares, place);
    std::map<std::string, Dsv41Held> files;
    std::vector<Dsv41Piece> pieces = dsv41_engram_wkv_pieces(shares, block_place);
    pieces.push_back(dsv41_engram_map_piece(shares));

    // The buckets, a file a channel in memory: row g is part g / channels of channel g mod channels' file.
    std::vector<std::vector<std::vector<uint8_t>>> bucket_rows;
    for (const Dsv41EngramBucket &bucket : buckets) {
        bucket_rows.push_back(dsv41_mixed_parts(rows, TT_DSV41_ENGRAM_ROW_BYTES, 40u + bucket.module));
    }
    for (size_t at = 0; at < buckets.size() * channels; ++at) {
        const Dsv41EngramBucket &bucket = buckets[at / channels];
        const uint32_t channel = uint32_t(at % channels);
        std::vector<std::vector<uint8_t>> on;
        for (uint32_t row = channel; row < rows; row += channels) {
            on.push_back(bucket_rows[at / channels][row]);
        }
        files.emplace(dsv41_engram_bucket_directory(shares, bucket.module, bucket.lookup) + "/" +
                          dsv41_engram_bucket_name(channel),
                      dsv41_memory_held({{dsv41_engram_bucket_record(channel), on}}));
    }
    for (const Dsv41EngramBucket &bucket : buckets) {
        const std::vector<Dsv41Piece> more = dsv41_engram_bucket_pieces(
            dsv41_engram_bucket_directory(shares, bucket.module, bucket.lookup), bucket.module, rows);
        pieces.insert(pieces.end(), more.begin(), more.end());
    }
    const std::vector<std::vector<uint8_t>> map = dsv41_mixed_parts(map_lines, dsv41_engram_map_line * 4u, 50u);
    files.emplace(dsv41_engram_map_directory(shares) + "/" + dsv41_engram_map_name,
                  dsv41_memory_held({{dsv41_engram_map_record, map}}));
    std::vector<std::map<std::string, std::vector<std::vector<uint8_t>>>> wkv(TT_DSV41_ENGRAM_MODULES);
    for (uint32_t at = 0; at < TT_DSV41_ENGRAM_MODULES * TT_DSV41_WKV_JOBS; ++at) {
        const uint32_t module = at / TT_DSV41_WKV_JOBS;
        wkv[module][dsv41_engram_wkv_record(module, at % TT_DSV41_WKV_JOBS)] =
            dsv41_mixed_parts(TT_DSV41_WKV_PARTS, TT_DSV41_ENGRAM_WKV_PART_BYTES, 60u + at);
    }
    for (uint32_t module = 0; module < TT_DSV41_ENGRAM_MODULES; ++module) {
        wkv[module][dsv41_engram_gate_record(module)] =
            dsv41_mixed_parts(1, dsv41_dram_engram_gate_bytes, 90u + module);
        files.emplace(dsv41_engram_wkv_directory(shares) + "/" + dsv41_engram_wkv_name(module, block_place),
                      dsv41_memory_held(wkv[module]));
    }

    std::vector<Dsv41Extent> extents = dsv41_piece_extents(files, pieces);
    const uint64_t laid = std::accumulate(extents.begin(), extents.end(), uint64_t(0),
                                          [](uint64_t bytes, const Dsv41Extent &e) { return bytes + e.bytes; });
    std::vector<Dsv41Signature> signatures;
    for (const Dsv41EngramTable &table : held) {
        signatures.push_back({dsv41_release_signature(table.synthetic, {}), table.channel, table.addr});
    }
    for (const Dsv41Signature &s : signatures) {
        extents.push_back({(const uint8_t *)s.words.data(), sizeof(s.words), s.channel, s.addr});
    }
    dsv41_require_apart(extents);
    Dsv41Memory memory;
    const Dsv41Dram dram = dsv41_memory_dram(memory);
    dsv41_write_extents(dram, extents);
    const auto holds = [&](uint32_t channel, uint64_t addr, const std::vector<uint8_t> &want) {
        std::vector<uint8_t> got(want.size());
        dram.read(channel, addr, got.data(), got.size());
        return got == want;
    };

    bool lies =
        buckets.size() == TT_DSV41_ENGRAM_MODULES && held.size() == buckets.size() + 2u &&
        laid == buckets.size() * rows * TT_DSV41_ENGRAM_ROW_BYTES + uint64_t(TT_DSV41_VOCAB) * 4u +
                    TT_DSV41_ENGRAM_MODULES * (uint64_t(TT_DSV41_ENGRAM_WKV_PARTS) * TT_DSV41_ENGRAM_WKV_PART_BYTES +
                                               channels * dsv41_dram_engram_gate_bytes);
    const uint32_t picked_rows[] = {0u, 1u, 7u, 8u, 2049u, rows - 1u};
    for (size_t at = 0; at < buckets.size() * std::size(picked_rows); ++at) {
        const size_t bucket = at / std::size(picked_rows);
        const uint32_t row = picked_rows[at % std::size(picked_rows)];
        lies =
            lies && holds(row % channels, dsv41_engram_row_dram(buckets[bucket].module, row), bucket_rows[bucket][row]);
    }
    for (const uint32_t token : {0u, 15u, 16u, 71003u, TT_DSV41_VOCAB - 1u}) {
        const auto id = map[token / dsv41_engram_map_line].begin() + token % dsv41_engram_map_line * 4u;
        lies = lies && holds(0u, dsv41_engram_map_dram(token), {id, id + 4});
    }
    const uint32_t picked_parts[] = {0u, 1u, 7u, 8u, TT_DSV41_WKV_PARTS, TT_DSV41_ENGRAM_WKV_PARTS - 1u};
    for (size_t at = 0; at < TT_DSV41_ENGRAM_MODULES * std::size(picked_parts); ++at) {
        const uint32_t module = uint32_t(at / std::size(picked_parts)),
                       part = picked_parts[at % std::size(picked_parts)];
        lies = lies && holds(part % channels, dsv41_engram_wkv_dram(module, part),
                             wkv[module].at(dsv41_engram_wkv_record(
                                 module, part / TT_DSV41_WKV_PARTS))[part % TT_DSV41_WKV_PARTS]);
    }
    for (uint32_t at = 0; at < TT_DSV41_ENGRAM_MODULES * channels; ++at) {
        const uint32_t module = at / channels;
        lies = lies && holds(at % channels, dsv41_dram_engram_gate_addr(module),
                             wkv[module].at(dsv41_engram_gate_record(module)).front());
    }
    if (!lies) {
        throw std::runtime_error("dsv41 load: Engram's pieces do not lay a bucket's rows, the token map or the "
                                 "projection once where their readers read them");
    }

    // A load's signatures: the release's, where a bench's writer on a chip with a load's mark is refused.
    const Dsv41ResidentMark loaded = dsv41_mark(0, dsv41_dram_layers, {});
    for (const Dsv41EngramTable &table : held) {
        std::array<uint32_t, 16> words;
        dram.read(table.channel, table.addr, (uint8_t *)words.data(), sizeof(words));
        if (!dsv41_release_held(loaded, words, table.synthetic) || dsv41_release_held({}, words, table.synthetic) ||
            dsv41_release_held(loaded, table.synthetic, table.synthetic)) {
            throw std::runtime_error("dsv41 load: a synthetic write over a load's Engram table in " + table.directory +
                                     " is not refused on a loaded chip alone");
        }
    }

    // Every bucket of the release on one chip, inside its module's range.
    std::set<uint32_t> homed;
    bool fits = true;
    for (uint32_t at = 0; at < TT_EP32_CHIPS; ++at) {
        for (const Dsv41EngramBucket &bucket : dsv41_engram_buckets(layout, at)) {
            fits = fits && bucket.rows <= TT_DSV41_ENGRAM_BUCKET_MAX_ROWS &&
                   dsv41_engram_bucket_place(bucket.module, bucket.lookup) == at && homed.insert(bucket.id()).second;
        }
    }
    if (!fits || homed.size() != TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS) {
        throw std::runtime_error("dsv41 load: the chips' places do not hold each of Engram's buckets once, inside "
                                 "its range");
    }

    // The mark's digests and the signatures follow the chip's files: the same from the same files, one of each
    // other when one file is.
    const auto first = dsv41_test_engram_marks(place, 0u), again = dsv41_test_engram_marks(place, 0u);
    const auto other = dsv41_test_engram_marks(place, 1u);
    const auto differing = [](const auto &a, const auto &b) {
        return a.size() == b.size()
                   ? size_t(std::inner_product(a.begin(), a.end(), b.begin(), 0, std::plus<>(), std::not_equal_to<>()))
                   : SIZE_MAX;
    };
    const bool placed = std::equal(first.second.begin(), first.second.end(), held.begin(), held.end(),
                                   [](const Dsv41Signature &s, const Dsv41EngramTable &table) {
                                       return s.channel == table.channel && s.addr == table.addr &&
                                              s.words[0] == table.synthetic[0] && s.words[1] == dsv41_signature_release;
                                   });
    if (first.first.size() != 1u + buckets.size() * channels + 1u + TT_DSV41_ENGRAM_MODULES || !placed ||
        differing(first.first, again.first) != 0u || differing(first.second, again.second) != 0u ||
        differing(first.first, other.first) != 1u || differing(first.second, other.second) != 1u) {
        throw std::runtime_error("dsv41 load: Engram's digests or signatures do not follow the chip's files");
    }
    std::printf("dsv41 load: Engram's pieces lay a chip's two buckets' rows by channel, the token map by token and its "
                "place's projection (%.1f MB) once, clear of the release's signatures, which refuse a bench's writer; "
                "%u buckets each on one chip; the mark's digests follow the files\n",
                double(laid) / 1e6, TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS);
}

// The lookups' sources. A bucket's set and the token map's, written as their converters write them, read back by row
// and by token as a load lays them; a bench's sources are the synthetic generators.
void dsv41_load_test_engram_sources() {
    constexpr uint32_t module = 1, lookup = 7, rows = 19;
    std::mt19937 rng(4113u);
    const auto bucket = std::make_shared<std::vector<uint8_t>>(size_t(rows) * TT_DSV41_ENGRAM_ROW_BYTES);
    std::generate(bucket->begin(), bucket->end(), [&] { return uint8_t(rng()); });
    const auto map = std::make_shared<std::vector<uint32_t>>(TT_DSV41_VOCAB);
    std::generate(map->begin(), map->end(), [&] { return uint32_t(rng() % TT_DSV41_ENGRAM_COMPRESSED_VOCAB); });
    const std::string shares = dsv41_test_directory();
    (void)dsv41_write_set(dsv41_engram_bucket_directory(shares, module, lookup), dsv41_engram_bucket_files(bucket));
    (void)dsv41_write_set(dsv41_engram_map_directory(shares), dsv41_engram_map_files(map));
    bool read = true;
    for (const uint32_t row : {0u, 7u, 8u, rows - 1u}) {
        const Dsv41EngramRow got = dsv41_share_engram_row(shares, module, lookup, row);
        read = read && std::equal(got.begin(), got.end(), bucket->begin() + ptrdiff_t(row) * TT_DSV41_ENGRAM_ROW_BYTES);
    }
    for (const uint32_t token : {0u, 15u, 16u, 71003u, TT_DSV41_VOCAB - 1u}) {
        read = read && dsv41_share_engram_map(shares, token) == (*map)[token];
    }
    std::filesystem::remove_all(shares);
    const Dsv41Sources bench{};
    const bool synthetic = bench.engram_row(module, lookup, 5u) ==
                               dsv41_engram_synthetic_row(module * TT_DSV41_ENGRAM_LOOKUPS + lookup, 5u) &&
                           bench.engram_map(71003u) == dsv41_engram_synthetic_map(71003u) &&
                           bench.engram_wkv(module, 3u, 2u) == dsv41_wkv_weights(module, 3u, 2u);
    if (!read || !synthetic) {
        throw std::runtime_error("dsv41 load: the lookups' sources are not a load's sets' rows and ids, or a bench's "
                                 "not its generators'");
    }
    std::printf("dsv41 load: the lookups' sources read a bucket's rows and the token map's ids from their sets as a "
                "load lays them; a bench's are its synthetic generators\n");
}

// The pages of the file at `path` that the page cache holds, by mincore: none is read.
size_t dsv41_cached_pages(const std::string &path) {
    const int fd = open(path.c_str(), O_RDONLY);
    const size_t bytes = fd >= 0 ? size_t(lseek(fd, 0, SEEK_END)) : 0u, page = size_t(sysconf(_SC_PAGESIZE));
    void *map = fd >= 0 ? mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    std::vector<unsigned char> pages((bytes + page - 1u) / page);
    if (fd < 0 || close(fd) != 0 || map == MAP_FAILED || mincore(map, bytes, pages.data()) != 0 ||
        munmap(map, bytes) != 0) {
        throw std::runtime_error("dsv41 load test: cannot count " + path + "'s pages in the page cache");
    }
    return size_t(std::count_if(pages.begin(), pages.end(), [](unsigned char held) { return held & 1u; }));
}

// How a load holds its files. A bucket's files pass through (read when touched, their pages let go behind each
// extent's write and with the mapping) whatever the load; every other share is faulted in, or read when touched
// under --replaces. A passing hold reads the file's bytes and records as a faulted one does. A bucket's file written
// out from a touched hold stays in the page cache behind the write and with the release; from a passing hold it
// leaves behind the write, but the pages its extent does not cover whole and a batch the kernel has not yet put on
// its lists, and those with the release.
void dsv41_load_test_holds() {
    constexpr uint32_t module = 0, lookup = 3, rows = 16411;
    const auto bucket = std::make_shared<std::vector<uint8_t>>(size_t(rows) * TT_DSV41_ENGRAM_ROW_BYTES);
    std::iota(bucket->begin(), bucket->end(), uint8_t(5));
    const auto map = std::make_shared<std::vector<uint32_t>>(TT_DSV41_VOCAB, 7u);
    const std::string shares = dsv41_test_directory();
    (void)dsv41_write_set(dsv41_engram_bucket_directory(shares, module, lookup), dsv41_engram_bucket_files(bucket));
    (void)dsv41_write_set(dsv41_engram_map_directory(shares), dsv41_engram_map_files(map));
    const std::string table = dsv41_engram_bucket_directory(shares, module, lookup) + "/" + dsv41_engram_bucket_name(2);
    const std::string other = dsv41_engram_map_directory(shares) + "/" + dsv41_engram_map_name;
    const bool kinds = dsv41_load_hold(shares, table, false) == Dsv41Hold::passing &&
                       dsv41_load_hold(shares, table, true) == Dsv41Hold::passing &&
                       dsv41_load_hold(shares, other, false) == Dsv41Hold::faulted &&
                       dsv41_load_hold(shares, other, true) == Dsv41Hold::touched;
    bool same = false;
    {
        const Dsv41Held faulted = dsv41_hold(table, Dsv41Hold::faulted);
        const Dsv41Held passing = dsv41_hold(table, Dsv41Hold::passing);
        same = passing.bytes == faulted.bytes && passing.spans.size() == faulted.spans.size() &&
               passing.spans.contains(dsv41_engram_bucket_record(2)) &&
               std::memcmp(passing.data.get(), faulted.data.get(), faulted.bytes) == 0;
    }
    // The file's pages clean and out of the page cache, then its record written out from a hold of each kind: the
    // pages cached behind the write, and with the release.
    const int fd = open(table.c_str(), O_RDONLY);
    const bool clean = fd >= 0 && fsync(fd) == 0 && close(fd) == 0;
    dsv41_drop_pages(table);
    const size_t dropped = dsv41_cached_pages(table);
    const auto counts = [&](Dsv41Hold how) {
        size_t behind = 0;
        {
            const Dsv41Held file = dsv41_hold(table, how);
            const uint64_t parts = file.spans.at(dsv41_engram_bucket_record(2)).count;
            Dsv41Memory memory;
            dsv41_write_extents(dsv41_memory_dram(memory),
                                {dsv41_extent(file, dsv41_engram_bucket_record(2), 0, parts, 2u, 0u)});
            behind = dsv41_cached_pages(table);
        }
        return std::pair(behind, dsv41_cached_pages(table));
    };
    const std::pair<size_t, size_t> touched = counts(Dsv41Hold::touched), passing = counts(Dsv41Hold::passing);
    const size_t page = size_t(sysconf(_SC_PAGESIZE)), pages = (std::filesystem::file_size(table) + page - 1u) / page;
    std::filesystem::remove_all(shares);
    if (!kinds || !same) {
        throw std::runtime_error("dsv41 load: a bucket's file is not held passing and the other shares as before, or "
                                 "a passing hold does not read its file's bytes");
    }
    const auto n = [](size_t count) { return std::to_string(count); };
    const std::string held = "of a bucket's file's " + n(pages) + " pages the page cache holds " + n(dropped) +
                             " dropped, " + n(touched.first) + " behind a touched hold's write and " +
                             n(touched.second) + " with its release, " + n(passing.first) +
                             " behind a passing hold's write and " + n(passing.second) + " with its release";
    if (!clean || dropped != 0u || touched != std::pair(pages, pages) || passing.first > pages / 8u ||
        passing.second != 0u) {
        throw std::runtime_error("dsv41 load: a hold's pages do not stay or go by its kind: " + held);
    }
    std::printf("dsv41 load: a load holds Engram's buckets' files passing (read when touched) and its other shares as "
                "before; a passing hold reads the file's bytes; %s\n",
                held.c_str());
}

// A layer slot laid by a table of the experts' places: a slot holds its table's expert's strips, from that expert's
// chip's file, and a re-placement's extents are the slots' whose expert changes.
void dsv41_load_test_placed() {
    constexpr uint32_t chip = 3, other = 8, layer = 5, e = 0, team = 4;
    constexpr uint32_t slot = chip * TT_DSV41_CHIP_EXPERTS + e, from = other * TT_DSV41_CHIP_EXPERTS + team;
    const Dsv41Placement p =
        dsv41_placement(chip, chip % TT_DSV41_BLOCK_CHIPS, TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_BLOCK_CHIPS,
                        plan_dsv41_moe(dsv41_nominal_workers(), 10));
    const Dsv41Strips own = dsv41_strips(dsv41_synthetic_strips(layer));
    const Dsv41Strips theirs = dsv41_strips(dsv41_synthetic_strips(layer + 1u));
    Dsv41Places places;
    places.experts.resize(size_t(TT_DSV41_OWNER_PLACED_LAYERS) * TT_DSV41_EXPERTS);
    for (size_t i = 0; i < places.experts.size(); ++i) {
        places.experts[i] = uint16_t(i % TT_DSV41_EXPERTS);
    }
    std::swap(places.experts[size_t(layer) * TT_DSV41_EXPERTS + slot],
              places.experts[size_t(layer) * TT_DSV41_EXPERTS + from]);
    const std::map<uint32_t, Dsv41Held> files = {{chip, dsv41_memory_experts(layer, chip, own)},
                                                 {other, dsv41_memory_experts(layer, other, theirs)}};
    const auto file = [&](uint32_t c) -> const Dsv41Held & { return files.at(c); };
    Dsv41Memory memory;
    const Dsv41Dram dram = dsv41_memory_dram(memory);
    const std::vector<Dsv41Extent> laid = dsv41_slots_extents(p, layer, {places, nullptr}, file);
    dsv41_require_apart(laid);
    dsv41_write_extents(dram, laid);
    Dsv41Strips want = own;
    want[e] = theirs[team];
    if (want == own || dsv41_strips(dsv41_resident_strips(dram, p, layer)) != want) {
        throw std::runtime_error("dsv41 load: a slot laid by a table does not hold its expert's strips");
    }
    const Dsv41Places none;
    const std::vector<Dsv41Extent> moved = dsv41_slots_extents(p, layer, {places, &none}, file);
    const auto same = [](const Dsv41Extent &a, const Dsv41Extent &b) {
        return a.data == b.data && a.bytes == b.bytes && a.channel == b.channel && a.addr == b.addr;
    };
    if (moved.size() * TT_DSV41_CHIP_EXPERTS != laid.size() ||
        !std::equal(moved.begin(), moved.end(), laid.begin() + e * moved.size(), same) ||
        !dsv41_slots_extents(p, layer + 1u, {places, &none}, file).empty()) {
        throw std::runtime_error("dsv41 load: a re-placement's extents are not the changed slots' strips");
    }
    std::printf("dsv41 load: a slot laid by a table of the experts' places holds its expert's strips, a re-placement "
                "the changed slots'\n");
}

// The table sets hold each region's bytes: a layer's tables of random tensors written as a set, a table, an hc_fn
// slot and a router tile read back from a place's file as the proxies hold them, each record its region's size;
// an embedding's rows by channel; a RoPE tile's part against the release's row.
void dsv41_load_test_sets() {
    constexpr uint32_t layer = 7;
    constexpr uint32_t place = 3;
    std::mt19937 rng(4111u);
    const auto values = [&](size_t count) {
        std::vector<float> v(count);
        std::generate(v.begin(), v.end(), [&] { return std::normal_distribution<float>(0.0f, 1.0f)(rng); });
        return v;
    };
    Dsv41RowTensors t;
    for (uint32_t site = 0; site < row_sites; ++site) {
        t.hc_fn[site] = values(TT_DSV41_MHC_DOTS * row_stream_values);
        t.hc_base[site] = values(TT_DSV41_MHC_DOTS);
        t.hc_scale[site] = values(3);
        t.norm[site] = values(TT_DSV41_DIM);
    }
    t.kv_norm = values(TT_DSV41_HEAD_DIM);
    t.gate.resize(size_t(TT_DSV41_EXPERTS) * TT_DSV41_DIM);
    std::generate(t.gate.begin(), t.gate.end(), [&] { return uint16_t(rng()); });
    t.bias = values(TT_DSV41_EXPERTS);
    std::vector<float> shipped_sinks = values(TT_DSV41_HEADS);
    shipped_sinks[0] = 1.0f;
    shipped_sinks[1] = -3.3125f;
    const Dsv41Tables tables{dsv41_row_weights(t), shipped_sinks, values(TT_DSV41_Q_LORA), {}};

    const std::string made = dsv41_test_directory();
    const std::string directory = dsv41_tables_directory(made, layer);
    const std::vector<Dsv41ShareFile> written = dsv41_write_set(directory, dsv41_table_files(tables, layer));
    const std::string path = directory + "/" + dsv41_tables_name(place);
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    const std::vector<uint8_t> norms = dsv41_read_share(path, prefix + "site_norms", 0);
    const std::vector<uint8_t> slot = dsv41_read_share(path, prefix + "hc.1", TT_DSV41_HC_SLOTS - 1u);
    // A head's sink times log2(e) in its 16 columns: the F32 products' bits.
    const std::vector<uint32_t> sinks = dsv41_table_values<uint32_t>(path, prefix + dsv41_table_names[dsv41_dram_sinks],
                                                                     1, TT_DSV41_SINKS_LAYER_BYTES / 4u);
    const bool scaled =
        sinks[0] == 0x3FB8AA3Bu && sinks[15] == 0x3FB8AA3Bu && sinks[16] == 0xC098ECF9u && sinks[31] == 0xC098ECF9u;
    // A set converted before the sinks' form, the record under its old name, is refused.
    std::vector<Dsv41SetFile> shipped = dsv41_table_files(tables, layer);
    for (Dsv41SetFile &file : shipped) {
        file.records[dsv41_dram_sinks].name = prefix + "sinks";
    }
    (void)dsv41_write_set(dsv41_tables_directory(made + "/shipped", layer), shipped);
    bool stale = false;
    try {
        (void)dsv41_layer_table_pieces(made + "/shipped", place, layer);
    } catch (const std::runtime_error &) {
        stale = true;
    }
    const std::vector<float> &slots = tables.weights.hc_slots[1][place];
    // A chip's router tile q reads its channel q: place q's columns of the experts the chip's place scores, as the
    // step bench writes a synthetic one there (dsv41_write_step_tables).
    const std::vector<std::vector<uint16_t>> router = dsv41_share_router(made, layer);
    uint32_t tiles = 0;
    for (uint32_t at = 0; at < router.size(); ++at) {
        tiles +=
            router[at] == dsv41_router_weights(t.gate.data(), at / TT_DSV41_BLOCK_CHIPS, at % TT_DSV41_BLOCK_CHIPS);
    }
    const bool held =
        written.size() == TT_DSV41_BLOCK_CHIPS &&
        dsv41_set_digests(directory, {dsv41_tables_name(place)}, TT_DSV41_BLOCK_CHIPS)[0] == written[place].digest &&
        norms.size() == dsv41_dram_table_bytes[dsv41_dram_site_norms] &&
        std::memcmp(norms.data() + TT_DSV41_SLICE * 4u, &t.norm[1][place * TT_DSV41_SLICE], TT_DSV41_SLICE * 4u) == 0 &&
        slot.size() == TT_DSV41_HC_SLOT_BYTES &&
        std::memcmp(slot.data(), &slots[slots.size() - TT_DSV41_HC_SLOT_BYTES / 4u], slot.size()) == 0 &&
        slots.size() == TT_DSV41_HC_SLOTS * (TT_DSV41_HC_SLOT_BYTES / 4u) &&
        dsv41_share_router_bias(made, layer) == t.bias;
    // The layer's tables placed by the map and read back, every channel's copy hashed as the file.
    Dsv41Memory memory;
    const Dsv41Dram dram = dsv41_memory_dram(memory);
    const std::vector<Dsv41Piece> pieces = dsv41_layer_table_pieces(made, place, layer);
    // The attention's tables lie in the row of the slot before the layer's, whose attention the layer's is.
    const bool placed = dsv41_place_pieces(dram, pieces) != 0u &&
                        dsv41_require_pieces(dram, pieces) == dsv41_dram_channels * written[place].bytes &&
                        memory[2].at(dsv41_dram_table_addr(dsv41_dram_q_norm, layer - 1u)) ==
                            dsv41_table_bytes(tables.q_norm.data(), tables.q_norm.size()) &&
                        memory[2].contains(dsv41_dram_table_addr(dsv41_dram_sinks, layer - 1u)) &&
                        memory[2].contains(dsv41_dram_table_addr(dsv41_dram_site_norms, layer));
    // The same pieces as extents of the file held in memory.
    const std::map<std::string, Dsv41Held> files = {{path, dsv41_hold(path, Dsv41Hold::faulted)}};
    const std::vector<Dsv41Extent> extents = dsv41_piece_extents(files, pieces);
    dsv41_require_apart(extents);
    dsv41_require_extents(dram, extents);
    memory[5].at(dsv41_dram_table_addr(dsv41_dram_kv_norm, layer - 1u))[7] ^= 1u;
    bool refused = false;
    try {
        (void)dsv41_require_pieces(dram, pieces);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    // The model's last layer's files end with the place's slice of the final norm's weight, laid on every channel
    // where a step's end reads it; a set converted before that record is refused.
    Dsv41Tables last = tables;
    last.final_norm = values(TT_DSV41_DIM);
    std::vector<Dsv41SetFile> last_files = dsv41_table_files(last, dsv41_final_norm_layer);
    (void)dsv41_write_set(dsv41_tables_directory(made + "/last", dsv41_final_norm_layer), last_files);
    Dsv41Memory last_memory;
    const Dsv41Dram last_dram = dsv41_memory_dram(last_memory);
    const std::vector<Dsv41Piece> last_pieces = dsv41_layer_table_pieces(made + "/last", place, dsv41_final_norm_layer);
    const bool final_held = dsv41_place_pieces(last_dram, last_pieces) != 0u &&
                            dsv41_require_pieces(last_dram, last_pieces) != 0u &&
                            last_memory[6].at(dsv41_dram_final_norm().addr) ==
                                dsv41_table_bytes(&last.final_norm[place * TT_DSV41_SLICE], TT_DSV41_SLICE);
    for (Dsv41SetFile &file : last_files) {
        file.records.pop_back();
    }
    (void)dsv41_write_set(dsv41_tables_directory(made + "/before", dsv41_final_norm_layer), last_files);
    bool before = false;
    try {
        (void)dsv41_layer_table_pieces(made + "/before", place, dsv41_final_norm_layer);
    } catch (const std::runtime_error &) {
        before = true;
    }
    std::filesystem::remove_all(made);
    if (!placed || !refused) {
        throw std::runtime_error("dsv41 load: a layer's tables do not read back from the map as their file");
    }
    if (!final_held || !before) {
        throw std::runtime_error("dsv41 load: the last layer's tables file does not hold the final norm's weight "
                                 "where a step's end reads it, or a set converted before it is not refused");
    }
    if (!held) {
        throw std::runtime_error("dsv41 load: a layer's tables file does not hold its regions' bytes");
    }
    if (tiles != router.size()) {
        throw std::runtime_error("dsv41 load: " + std::to_string(tiles) + " of " + std::to_string(router.size()) +
                                 " router tiles of a layer's tables files are what the step's tiles read on their "
                                 "channels");
    }
    if (!scaled || !stale) {
        throw std::runtime_error("dsv41 load: a layer's tables file does not hold its sinks times log2(e), or a set "
                                 "that holds them as shipped is not refused");
    }

    constexpr uint32_t rows = 19;
    const auto embedding = std::make_shared<std::vector<uint16_t>>(size_t(rows) * TT_DSV41_DIM);
    std::generate(embedding->begin(), embedding->end(), [&] { return uint16_t(rng()); });
    const Dsv41ShareRecord channel = dsv41_embedding_files(embedding, rows)[2].records[0];
    // The row as the step's schedule writes it (tt_dsv41.cpp): a file's tile holds the same bytes.
    float row[2u * dsv41_rope_pairs];
    dsv41_rope_table_row(row, 1u, 0u, dsv41_rope_yarn, 95000u);
    const std::vector<uint8_t> part =
        dsv41_rope_files()[dsv41_rope_yarn * TT_DSV41_SHARED_TILES + 3u].records[0].part(95000u / 64u);
    if (channel.count != 3u || channel.bytes != dsv41_dram_embedding_row_bytes ||
        std::memcmp(channel.part(2).data(), &(*embedding)[(2u * 8u + 2u) * TT_DSV41_DIM], channel.bytes) != 0 ||
        std::memcmp(&part[95000u % 64u * 64u], row + 3u * 16u, 64u) != 0) {
        throw std::runtime_error("dsv41 load: the embedding's or a RoPE table's records do not hold their rows");
    }
    const auto bucket = std::make_shared<std::vector<uint8_t>>(size_t(rows) * TT_DSV41_ENGRAM_ROW_BYTES);
    std::generate(bucket->begin(), bucket->end(), [&] { return uint8_t(rng()); });
    const Dsv41ShareRecord bucket_channel = dsv41_engram_bucket_files(bucket)[2].records[0];
    if (bucket_channel.count != 3u || bucket_channel.bytes != TT_DSV41_ENGRAM_ROW_BYTES ||
        std::memcmp(bucket_channel.part(2).data(), &(*bucket)[(2u * 8u + 2u) * TT_DSV41_ENGRAM_ROW_BYTES],
                    bucket_channel.bytes) != 0) {
        throw std::runtime_error("dsv41 load: an Engram bucket's records do not hold their rows");
    }
    // The compressors' set: a layer's wk and norms read back from its file, and every layer's placed on every
    // channel in the row of its attention's slot.
    const auto bits = [&](size_t count) {
        std::vector<uint16_t> v(count);
        std::generate(v.begin(), v.end(), [&] { return uint16_t(rng()); });
        return v;
    };
    const std::string shares = dsv41_test_directory();
    std::vector<Dsv41SetFile> compress_files;
    std::map<uint32_t, Dsv41CompressWeights> compress;
    for (const uint32_t l : dsv41_compress_layers()) {
        compress[l] = {values(TT_DSV41_HEAD_DIM), values(TT_DSV41_INDEX_DIM), bits(dsv41_dram_compress_wk_bytes / 2u)};
        compress_files.push_back(dsv41_compress_file(l, compress[l]));
    }
    uint64_t compress_bytes = 0;
    for (const Dsv41ShareFile &file : dsv41_write_set(dsv41_compress_directory(shares), compress_files)) {
        compress_bytes += file.bytes;
    }
    const uint32_t compress_layer = dsv41_compress_layers().back();
    const Dsv41CompressWeights &made_compress = compress[compress_layer];
    const Dsv41CompressWeights read_compress = dsv41_share_compress(shares, compress_layer);
    Dsv41Memory compress_memory;
    const Dsv41Dram compress_dram = dsv41_memory_dram(compress_memory);
    const std::vector<Dsv41Piece> compress_pieces = dsv41_compress_pieces(shares);
    const bool compress_held =
        read_compress.norm == made_compress.norm && read_compress.knorm == made_compress.knorm &&
        read_compress.wk == made_compress.wk && dsv41_place_pieces(compress_dram, compress_pieces) != 0u &&
        dsv41_require_pieces(compress_dram, compress_pieces) == dsv41_dram_channels * compress_bytes &&
        compress_memory[6].at(dsv41_dram_compress_wk_addr(compress_layer - 1u)) ==
            dsv41_table_bytes(made_compress.wk.data(), made_compress.wk.size()) &&
        compress_memory[6].contains(dsv41_dram_compress_norms_addr(compress_layer - 1u));
    // A vocabulary matrix by place: a part holds its tile's rows' columns of its part of K, a K chunk after another.
    // The Markov tables' set reads back by token and by tile as the row function takes it.
    const auto weight = [](uint64_t r, uint64_t column) {
        return uint16_t(dsv41_head_mix(uint32_t(r), uint32_t(column), 5u));
    };
    const Dsv41VocabularyRows matrix = [&](uint64_t r, uint64_t column, uint64_t count, uint8_t *to) {
        for (uint64_t i = 0; i < count; ++i) {
            const uint16_t value = weight(r, column + i);
            std::memcpy(to + i * 2u, &value, sizeof(value));
        }
    };
    const auto tile_holds = [&](const std::vector<uint16_t> &tile, uint64_t first_row, uint64_t column) {
        bool holds = tile.size() % 256u == 0u;
        for (size_t i = 0; holds && i < tile.size(); ++i) {
            holds = tile[i] == weight(first_row + i / 16u % 16u, column + i / 256u * 16u + i % 16u);
        }
        return holds;
    };
    constexpr uint32_t head_tile = place * dsv41_dram_head_tiles + 5u,
                       last_tile = (place + 1u) * dsv41_dram_head_tiles - 1u;
    const Dsv41ShareRecord head_place =
        dsv41_vocabulary_files(matrix, TT_DSV41_LOGITS_PARTS, TT_DSV41_LOGITS_PART_CHUNKS, dsv41_head_name,
                               dsv41_head_record)[place]
            .records[0];
    const std::vector<uint8_t> head_part = head_place.part(5u * TT_DSV41_LOGITS_PARTS + 2u);
    std::vector<uint16_t> head_values(head_part.size() / 2u);
    std::memcpy(head_values.data(), head_part.data(), head_part.size());
    const auto markov_embed = std::make_shared<std::vector<uint16_t>>(bits(size_t(rows) * dsv41_dram_markov_rank));
    std::vector<Dsv41SetFile> markov_files = dsv41_markov_embed_files(markov_embed, rows);
    markov_files.push_back(dsv41_markov_head_files(matrix)[place]);
    const Dsv41ShareRecord markov_place = markov_files.back().records[0];
    (void)dsv41_write_set(dsv41_markov_directory(shares), markov_files);
    const std::vector<uint16_t> markov_row = dsv41_share_markov_embed_row(shares, rows - 1u);
    if (head_place.count != uint64_t(dsv41_dram_head_tiles) * TT_DSV41_LOGITS_PARTS ||
        head_place.bytes != dsv41_head_part_bytes ||
        !tile_holds(head_values, uint64_t(head_tile) * TT_MVMUL_TILE_DIM, 2u * TT_DSV41_SLICE) ||
        markov_place.count != dsv41_dram_head_tiles || markov_place.bytes != dsv41_dram_markov_rank * 32u ||
        !tile_holds(dsv41_share_markov_head_tile(shares, last_tile), uint64_t(last_tile) * TT_MVMUL_TILE_DIM, 0u) ||
        !std::equal(markov_row.begin(), markov_row.end(), markov_embed->end() - dsv41_dram_markov_rank,
                    markov_embed->end())) {
        throw std::runtime_error("dsv41 load: a vocabulary matrix's records by place do not hold their tiles' parts "
                                 "of K, or the Markov tables' set does not read back by token and by tile");
    }
    std::filesystem::remove_all(shares);
    if (!compress_held) {
        throw std::runtime_error("dsv41 load: the compressors' wk and norms do not read back from the map as their "
                                 "files");
    }
    std::printf("dsv41 load: a layer's tables, the embedding's channels, a RoPE tile and the compressors' wk and "
                "norms hold their regions' bytes; a vocabulary matrix's parts hold their tiles and the Markov tables' "
                "set reads back by token and by tile\n");
}

// A member finds its strips where the host puts them (dsv41.h, an expert's strips over a chip's DRAM channels): at
// a team of 10 each member walking its strips as its ring does, by the order the host writes it (TtDsv41Order), meets
// dsv41_strip_place's channel and offset on a channel of its run's pair, and the team's strips fill every channel's
// lane once. By rows on the nominal chip (dsv41_member_rows; a response runs along its endpoint's row, then down the
// team's column): four fifths of an expert's bytes reach their member along its own row, the busiest link of a
// team's column carries one and a half members' strips at most, and no endpoint of a channel more than half a
// member's.
void dsv41_load_test_order() {
    constexpr uint32_t team = 10;
    const std::vector<Dsv41Share> shares = dsv41_team_shares(team);
    const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), team);
    std::array<std::vector<uint8_t>, TT_BH_DRAM_CHANNELS> held;
    held.fill(std::vector<uint8_t>(TT_DSV41_EXPERT_LANE_BYTES));
    std::array<uint64_t, bh_noc_rows> link{};
    uint64_t own_row = 0, most = 0;
    for (uint32_t at = 0; at < team * 2u; ++at) {
        const uint32_t member = at / 2u;
        const bool down = at % 2u;
        const Dsv41Share &share = shares[member];
        const TtDsv41Order order = dsv41_member_orders(shares, member)[down];
        const uint32_t count = dsv41_share_strips(share, down), row = plan.members[member].coord >> 6;
        if (!dsv41_order_fits(order, count, down ? TT_DSV41_DOWN_STRIPS : TT_DSV41_GATE_UP_STRIPS)) {
            throw std::runtime_error("dsv41 load: a member's order does not fit its kind's strips");
        }
        most = std::max(most, uint64_t(2u * share.units) * TT_DSV41_GATE_UP_STRIP_BYTES +
                                  uint64_t(share.downs) * TT_DSV41_DOWN_STRIP_BYTES);
        for (uint32_t i = 0; i < count; ++i) {
            const Dsv41Matrix m = down ? dsv41_down : i % 2u ? dsv41_up : dsv41_gate;
            const uint32_t g = dsv41_strip_order(order, count, i), run = dsv41_strip_run(order, count, i);
            const Dsv41StripPlace place =
                dsv41_strip_place(shares, 5u, m, down ? share.first_down + i : share.first_chunk + i / 2u);
            if (place.channel != (g + dsv41_expert_lane(5u)) % TT_BH_DRAM_CHANNELS ||
                place.channel % TT_BH_DRAM_PAIRS != order.run[run].pair || place.offset != dsv41_lane_offset(down, g)) {
                throw std::runtime_error("dsv41 load: a member's strip is not where the host places it");
            }
            for (uint32_t b = 0; b < dsv41_strip_bytes(m); ++b) {
                ++held[place.channel][place.offset + b];
            }
            const uint32_t from = dram_endpoint(place.channel, dsv41_rows_of(team, member).place[run].endpoint).y;
            own_row += from == row ? dsv41_strip_bytes(m) : 0u;
            for (uint32_t y = from; y != row; y = (y + 1u) % bh_noc_rows) {
                link[y] += dsv41_strip_bytes(m);
            }
        }
    }
    for (const std::vector<uint8_t> &lane : held) {
        if (std::count(lane.begin(), lane.end(), uint8_t(1)) != ptrdiff_t(lane.size())) {
            throw std::runtime_error("dsv41 load: a team of " + std::to_string(team) +
                                     " does not fill an expert's lanes once");
        }
    }
    const uint64_t expert = uint64_t(TT_BH_DRAM_CHANNELS) * TT_DSV41_EXPERT_LANE_BYTES;
    if (5u * own_row < 4u * expert || 2u * team * *std::max_element(link.begin(), link.end()) > 3u * expert) {
        throw std::runtime_error("dsv41 load: a team's strips do not reach their members by their rows");
    }
    for (const std::array<uint64_t, TT_BH_DRAM_ENDPOINTS> &pair : dsv41_endpoint_bytes(shares)) {
        if (2u * *std::max_element(pair.begin(), pair.end()) > most) {
            throw std::runtime_error("dsv41 load: an endpoint serves more than half a member's strips of a team");
        }
    }
    std::printf("dsv41 load: a member's strips are where the host places them, an expert's lanes filled once, at a "
                "team of %u by its rows\n",
                team);
}

// The digest of a chip's plan for `users` users a chip as the launch's globals stand: each job's member, slot, role
// and index (dsv41_shared_roles), the summers' rows and coordinates (dsv41_summers) and the block's reducers' members
// and coordinates (dsv41_reducer); then its dot members, which add nothing where it has none.
Sha256::Digest dsv41_plan_digest(const Dsv41MoePlan &plan, uint32_t users) {
    Sha256 sha;
    const auto add = [&](std::initializer_list<uint32_t> words) {
        sha.add(words.begin(), words.size() * sizeof(uint32_t));
    };
    for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
        add({r.at, r.slot, r.role, r.index});
    }
    const Dsv41Summers summers = dsv41_summers(plan, users);
    add({summers.block_rows, summers.count});
    sha.add(summers.coords.data(), summers.count * sizeof(uint16_t));
    for (uint32_t k = 0; k < TT_DSV41_BLOCK_CHIPS; ++k) {
        const Dsv41Member &reducer = dsv41_reducer(plan, k);
        add({uint32_t(&reducer - plan.members.data()), reducer.coord});
    }
    sha.add(plan.dots.data(), plan.dots.size() * sizeof(uint32_t));
    return sha.finish();
}

// Decode's plan of the nominal chip is the recorded one, by digest (dsv41_plan_digest), at its four sizes of a chip's
// users, in a launch without Engram's lookups and in one with them (wkv's runs). The prefill image's plan is laid by
// the same functions: a change for it leaves these digests as they are, and a change that means to move a job of
// decode's records them again.
void dsv41_load_test_decode_plan() {
    struct Recorded {
        uint32_t ends, users;
        const char *digest;
    };
    constexpr uint32_t lookups = TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM;
    constexpr Recorded recorded[] = {
        {0u, 4u, "2b02c60576488c5cc542936cb5024079343da2382b27ffdef0813c45aa882c55"},
        {0u, 8u, "ec6c85a3b0ea22a26ed53c1cc7a7f40c64a02d21ce5c08d3ed7decc9ce526dad"},
        {0u, 16u, "f161b28d8b5c2428ba5f6100eff72ade052af7de2f1496c64cb6a5377c1210ec"},
        {0u, 32u, "7fed0e675418d1435e6595b08c2062d3377e84ebe9bbbae0d49d75af656470fa"},
        {lookups, 4u, "c8cda4a0aaffb8a5b23ca84a111e5bed8fc7d3dd70fcdd488c32936f9ad69c57"},
        {lookups, 8u, "0dbc999595959cd4e8ab4b3082604dea48e22ac3184f4430833f347bc126f158"},
        {lookups, 16u, "d2ad0a351b914c5de905195fcdc35b876fe69207b6ff2444f01205b99b25c01b"},
        {lookups, 32u, "10ab2670233c2f0879d1d2163bcb25499af84e7e09a2c38d67e8a90f113b6284"},
    };
    const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), 10);
    std::string moved;
    for (const Recorded &r : recorded) {
        Dsv41LaunchShape shape = dsv41_launch_shape();
        shape.kind.step_ends = r.ends;
        shape.user_rows = TT_DSV41_STEP_USER_ROWS;
        shape.wave_rows = 0u;
        shape.one_slot = false;
        const Dsv41LaunchScope scope(shape);
        const std::string digest = Sha256::hex(dsv41_plan_digest(plan, r.users));
        if (digest != r.digest) {
            moved += "\n  " + std::to_string(r.users) + " users a chip" + (r.ends ? " with the lookups" : "") + ": " +
                     digest;
        }
    }
    if (!moved.empty()) {
        throw std::runtime_error("dsv41 load: decode's plan of the nominal chip is not the recorded one" + moved);
    }
    std::printf("dsv41 load: decode's plan of the nominal chip (its jobs' members, its summers, its reducers) is the "
                "recorded one at 4, 8, 16 and 32 users a chip, without the lookups and with them\n");
}

// The prefill launch's plan of the nominal chip (a start without the lookups, dsv41_pf_tops_users users a chip) with
// its dot members (dsv41_plan_dots) is the recorded one, by digest: with none decode's of that size, with one the
// plan less member 8 of team 10, the one team given no unit. The jobs its leaving puts on another member are counted
// by role, printed and held to the recorded counts, so a change of the plan that moves more shows. What the plan does
// not lay is refused by name: two and three dot members (a half's q_b jobs past its members), a team whose members
// are all gatherers, lasts, reducers or parts' members, two teams without units, dense teams short of every team,
// four dot members.
void dsv41_load_test_dot_plan() {
    constexpr uint32_t users = dsv41_pf_tops_users, all = dsv41_pf_all_teams, team = 10u, member = 8u,
                       units = all & ~(1u << team);
    constexpr const char *recorded[] = {"7fed0e675418d1435e6595b08c2062d3377e84ebe9bbbae0d49d75af656470fa",
                                        "0de824101df2aa7df9b9c889da28d4d5cd07c74b09c29fdd0a3ad4aa3460dd95"};
    constexpr const char *recorded_moved = "q_b 33, scan 10, unit 28, late unit 28";
    Dsv41LaunchShape shape = dsv41_launch_shape();
    shape.kind.step_ends = TT_DSV41_STEP_START;
    shape.user_rows = TT_DSV41_STEP_USER_ROWS;
    shape.wave_rows = 0u;
    shape.one_slot = false;
    const Dsv41LaunchScope scope(shape);
    const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), 10);
    const Dsv41MoePlan laid[] = {dsv41_plan_dots(plan, users, all, units, 0u),
                                 dsv41_plan_dots(plan, users, all, units, 1u)};
    for (uint32_t k = 0; k < 2u; ++k) {
        const std::string digest = Sha256::hex(dsv41_plan_digest(laid[k], users));
        if (digest != recorded[k]) {
            throw std::runtime_error("dsv41 load: the prefill launch's plan of the nominal chip with " +
                                     std::to_string(k) + " dot members is not the recorded one: " + digest);
        }
    }
    if (laid[1].dots != std::vector<uint32_t>{team * plan.team + member}) {
        throw std::runtime_error("dsv41 load: the plan's one dot member is not team " + std::to_string(team) +
                                 "'s member " + std::to_string(member));
    }
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> before;
    for (const Dsv41SharedRole &r : dsv41_shared_roles(laid[0], users)) {
        before[{r.role, r.index}] = r.at;
    }
    std::array<uint32_t, TT_DSV41_SHARED_ROLES> moved{};
    const std::vector<Dsv41SharedRole> after = dsv41_shared_roles(laid[1], users);
    for (const Dsv41SharedRole &r : after) {
        moved[r.role] += before.at({r.role, r.index}) != r.at;
    }
    std::string by_role;
    for (uint32_t role = 0; role < TT_DSV41_SHARED_ROLES; ++role) {
        if (moved[role]) {
            by_role += std::string(by_role.empty() ? "" : ", ") + dsv41_pf_role_names[role] + " " +
                       std::to_string(moved[role]);
        }
    }
    if (by_role != recorded_moved) {
        throw std::runtime_error("dsv41 load: one dot member moves other members' jobs (" + by_role +
                                 "), not the recorded ones (" + recorded_moved + ")");
    }
    const auto refused = [&](uint32_t dense, uint32_t unit_teams, uint32_t count, const std::string &names) {
        std::string said = "nothing";
        try {
            (void)dsv41_plan_dots(plan, users, dense, unit_teams, count);
        } catch (const std::runtime_error &e) {
            said = e.what();
        }
        if (said.find(names) == std::string::npos) {
            throw std::runtime_error("dsv41 load: a plan of " + std::to_string(count) +
                                     " dot members was not refused with \"" + names + "\", it said: " + said);
        }
    };
    refused(all, units, 2u, "its 33 less 2 dot members leave 31");
    refused(all, units, 3u, "its 33 less 3 dot members leave 30");
    refused(all, dsv41_pf_unit_teams(TT_DSV41_CHIP_EXPERTS - 1u), 1u,
            "team 0 frees 0 members of the 1 asked as dot members: member 9 is its last and reducer 0, member 8 is a "
            "wo_a part's member");
    refused(all, dsv41_pf_unit_teams(TT_DSV41_CHIP_EXPERTS - 2u), 1u, "2 teams without units");
    refused(units, units, 1u, "not 11 dense teams");
    refused(all, units, dsv41_plan_max_dots + 1u, "at most 3");
    const Dsv41Summers summers = dsv41_summers(laid[1], users);
    // The dot member is in no job of the plan's roles, no summer's coordinates and no reducer's place, by the
    // load's own proof on those lists (dsv41_require_dot_members); the proof is live: given the summers of the plan
    // without dot members, where that member sums rows, it refuses by name.
    Dsv41Forward forward;
    forward.users = users;
    forward.summers = summers;
    dsv41_require_dot_members(0u, laid[1], forward, units);
    forward.summers = dsv41_summers(laid[0], users);
    std::string said = "nothing";
    try {
        dsv41_require_dot_members(0u, laid[1], forward, units);
    } catch (const std::runtime_error &e) {
        said = e.what();
    }
    if (said.find("is summer " + std::to_string(member * TT_DSV41_CHIP_EXPERTS + team)) == std::string::npos) {
        throw std::runtime_error("dsv41 load: a dot member that sums rows was not refused by name, the proof said: " +
                                 said);
    }
    // The dot member's one flag a step (dsv41_hc_dot_team_flag) against its teammates' waits, as a member of a team
    // without units takes them (dsv41_moe): a unit a pass, the start's pass one too; a pass's windows-done wait takes
    // the pass's nonce, its unit's token and hidden waits the unit's. The flag is the step's last wait's nonce and
    // before none of them, across a wrap of the nonce's count too.
    for (uint32_t nonce : {5u, TT_NONCE_COUNT_MASK - 3u}) {
        for (uint32_t passes : {1u, 2u, 21u, 40u}) {
            const uint32_t flag = dsv41_hc_dot_team_flag(nonce, passes);
            uint32_t last = nonce;
            for (uint32_t pass = 0, unit = 0; pass < passes; ++pass, ++unit) {
                last = tt_nonce_add(nonce, unit);
                if (tt_nonce_before(flag, tt_nonce_add(nonce, pass)) || tt_nonce_before(flag, last)) {
                    throw std::runtime_error("dsv41 load: a dot member's team flag is before its teammates' wait of "
                                             "pass " +
                                             std::to_string(pass) + " of " + std::to_string(passes));
                }
            }
            if (flag != last) {
                throw std::runtime_error("dsv41 load: a dot member's team flag is not its teammates' last wait's of " +
                                         std::to_string(passes) + " passes");
            }
        }
    }
    // The dot member's frees (hc_dot_free): one a pass, as a member's, whatever the step's ends; each waits for its
    // window, across a wrap of the nonce's count too; and a step whose layers' waves do not fit its nonces, where a
    // window's wave is no nonce of its own, is refused by name.
    for (uint32_t ends : {0u, uint32_t(TT_DSV41_STEP_START), uint32_t(TT_DSV41_STEP_END),
                          uint32_t(TT_DSV41_STEP_START | TT_DSV41_STEP_END)}) {
        for (uint32_t passes = 1; passes <= TT_DSV41_TABLE_LAYERS; ++passes) {
            if (dsv41_hc_dot_frees(passes, ends) != passes) {
                throw std::runtime_error("dsv41 load: a dot member's frees of a step of " + std::to_string(passes) +
                                         " passes are " + std::to_string(dsv41_hc_dot_frees(passes, ends)));
            }
        }
    }
    for (uint32_t nonce : {5u, TT_NONCE_COUNT_MASK - 3u, TT_NONCE_COUNT_MASK - 200u}) {
        for (uint32_t passes : {1u, 2u, 21u, 40u}) {
            dsv41_require_dot_frees(0u, laid[1], users, nonce, passes, TT_DSV41_STEP_START);
        }
    }
    said = "nothing";
    try {
        dsv41_require_dot_frees(0u, laid[1], users, 5u, TT_DSV41_STEP_WAVE_LAYERS, TT_DSV41_STEP_START);
    } catch (const std::runtime_error &e) {
        said = e.what();
    }
    if (said.find("ahead of the window it waits on") == std::string::npos) {
        throw std::runtime_error("dsv41 load: a dot member's frees in a step whose waves do not fit were not refused "
                                 "by name, the proof said: " +
                                 said);
    }
    // The hc_fn form (dsv41_require_hc_form): owner 0 alone launches the broadcaster and only without dot members; a
    // broadcaster with dot members and none without are each refused by name.
    dsv41_require_hc_form(0u, 0u, true, 0u);
    dsv41_require_hc_form(0u, 1u, false, 0u);
    dsv41_require_hc_form(0u, 0u, false, 1u);
    dsv41_require_hc_form(0u, 1u, false, 1u);
    for (const auto &[casts, dots, must] : {std::tuple<bool, size_t, const char *>{true, 1u, "launches"},
                                            std::tuple<bool, size_t, const char *>{false, 0u, "does not launch"}}) {
        said = "nothing";
        try {
            dsv41_require_hc_form(0u, 0u, casts, dots);
        } catch (const std::runtime_error &e) {
            said = e.what();
        }
        if (said.find(must) == std::string::npos) {
            throw std::runtime_error(std::string("dsv41 load: an owner 0 that ") + must + " the hc_fn broadcaster " +
                                     "with " + std::to_string(dots) + " dot members was not refused by name, the " +
                                     "proof said: " + said);
        }
    }
    // The FPU form's planes (TT_DSV41_HC_DOT_PLANES): the model's blocks of a place's slots at that many planes are
    // zero in the planes past them, the model's loop over every plane gives the Dst bits of a loop over the planes a
    // chip holds alone (dsv41_hc_dot_planes: an all-zero plane leaves a Dst value as it is), and blocks of every
    // plane are refused by name.
    std::mt19937 random(6464u);
    Ep32Normal normal(random, 1.0f);
    std::vector<float> slots(TT_DSV41_HC_SLOTS * TT_DSV41_HC_SLOT_BYTES / 4u);
    for (float &w : slots) {
        w = normal() * 0.01f;
    }
    std::vector<uint16_t> h(8u * TT_DSV41_HC_K);
    for (uint16_t &v : h) {
        v = fp32_to_bf16(normal());
    }
    const std::vector<uint16_t> blocks = dsv41_hc_slot_plane_blocks(slots, TT_DSV41_HC_DOT_PLANES);
    if (dsv41_hc_dots_expected(h.data(), blocks, 8u, TT_DSV41_HC_PLANES) !=
        dsv41_hc_dots_expected(h.data(), dsv41_hc_dot_planes(blocks), 8u, TT_DSV41_HC_DOT_PLANES)) {
        throw std::runtime_error("dsv41 load: the FPU dots' model over every plane of blocks of " +
                                 std::to_string(TT_DSV41_HC_DOT_PLANES) +
                                 " planes does not give the Dst bits of a loop over those planes alone");
    }
    said = "nothing";
    try {
        (void)dsv41_hc_dot_planes(dsv41_hc_slot_plane_blocks(slots, TT_DSV41_HC_PLANES));
    } catch (const std::runtime_error &e) {
        said = e.what();
    }
    if (said.find("is not zero") == std::string::npos) {
        throw std::runtime_error("dsv41 load: plane blocks of every plane were not refused by name as a dot member's, "
                                 "the lay said: " +
                                 said);
    }
    // A dot member's sum of squares (dsv41_hc_site_squares_expected) over a place's streams as their record holds
    // them is the site's own: its chunks' hsq (dsv41_mhc_expected) added in chunk order.
    std::vector<uint16_t> record(TT_DSV41_HC_K);
    float site_squares = 0.0f;
    for (uint32_t c = 0; c < TT_DSV41_SITE_CHUNKS; ++c) {
        TtDsv41MhcRow in;
        TtDsv41MhcMix mix;
        std::array<float, TT_DSV41_MHC_COLS> weight;
        const auto bf16 = [&] { return bf16_to_fp32(fp32_to_bf16(normal())); };
        std::generate(&in.h[0][0], &in.h[0][0] + TT_DSV41_MHC_K, bf16);
        std::generate(in.y, in.y + TT_DSV41_MHC_COLS, bf16);
        std::generate(weight.begin(), weight.end(), bf16);
        for (uint32_t k = 0; k < TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_STREAMS; ++k) {
            mix.comb[k / TT_DSV41_MHC_STREAMS][k % TT_DSV41_MHC_STREAMS] = std::bit_cast<uint32_t>(normal() * 0.5f);
            mix.pre[k % TT_DSV41_MHC_STREAMS] = std::bit_cast<uint32_t>(normal() * 0.5f);
            mix.post[k % TT_DSV41_MHC_STREAMS] = std::bit_cast<uint32_t>(normal() * 0.5f);
        }
        const TtDsv41MhcOut out = dsv41_mhc_expected(in, mix, weight.data());
        for (uint32_t v = 0; v < TT_DSV41_MHC_K; ++v) {
            record[c * TT_DSV41_MHC_K + v] = fp32_to_bf16(out.h[v / TT_DSV41_MHC_COLS][v % TT_DSV41_MHC_COLS]);
        }
        site_squares = c ? rv32f_add_value(site_squares, out.hsq[0]) : out.hsq[0];
    }
    if (std::bit_cast<uint32_t>(dsv41_hc_site_squares_expected(record.data())) !=
        std::bit_cast<uint32_t>(site_squares)) {
        throw std::runtime_error("dsv41 load: a row's sum of squares from its record's streams is not its site's "
                                 "chunks' totals added in order");
    }
    std::printf("dsv41 load: the prefill launch's plan of the nominal chip is the recorded one with no dot member "
                "(decode's) and with one, team %u's member %u: %u summers, %u of them a row longer, %zu jobs of %zu, "
                "on another member %s; two and three dot members, a team with no member free, two teams without "
                "units, 11 dense teams, four dot members, a dot member's frees ahead of its window, an hc_fn "
                "broadcaster with dot members and none without are refused by name; the FPU dots' model at %u planes "
                "is its loop over those planes alone, and blocks of every plane are refused as a dot member's; a "
                "row's sum of squares from its record's streams is its site's chunks' totals added in order\n",
                team, member, summers.count, summers.block_rows % summers.count, after.size(), before.size(),
                by_role.c_str(), TT_DSV41_HC_DOT_PLANES);
}

// The prefill launch's plan of the nominal chip under the pipelined front (dsv41_bench_fronts, of a launch of one
// slot; a start without the lookups, dsv41_pf_tops_users users a chip). The bench wave carries both bits; a front
// role's jobs are a launch of every slot's by count and every other role's a launch of one slot's; each q_b job,
// each repacker and each cast lies on a team of its slot's half; a member's front jobs come before its others; the
// windows' walk by round runs each front job once a layer and every other each pair, and ends the repackers'
// windows, theirs alone, with the first round. Refused by name: the plan on decode's image, a launch with an index
// layer among its passes, a plan with a dot member, a lay with a cast ahead of a job its front credit counts
// (dsv41_require_front_credits).
void dsv41_load_test_fronts_plan() {
    constexpr uint32_t users = dsv41_pf_tops_users, all = dsv41_pf_all_teams, passes = 2u;
    Dsv41LaunchShape launch = dsv41_launch_shape();
    launch.kind.step_ends = TT_DSV41_STEP_START;
    launch.kind.index_layers = 0u;
    launch.user_rows = TT_DSV41_STEP_USER_ROWS;
    launch.wave_rows = 0u;
    const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), 10);
    using Counts = std::array<uint32_t, TT_DSV41_SHARED_ROLES>;
    const auto counts = [&](bool one_slot, bool fronts) {
        launch.one_slot = one_slot;
        launch.fronts = fronts;
        const Dsv41LaunchScope scope(launch);
        Counts jobs{};
        for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
            ++jobs[r.role];
        }
        return jobs;
    };
    const Counts every = counts(false, false), one = counts(true, false), fronts = counts(true, true);
    // The scanners go by the members the other jobs leave, not by the shape.
    for (uint32_t role = 1; role < TT_DSV41_SHARED_ROLES; ++role) {
        if (role != TT_DSV41_SHARED_SCAN && fronts[role] != (dsv41_front_role(role) ? every : one)[role]) {
            throw std::runtime_error("dsv41 load: the pipelined front's plan lays " + std::to_string(fronts[role]) +
                                     " jobs of role " + std::to_string(role) + ": a launch of every slot lays " +
                                     std::to_string(every[role]) + " and one of one slot " + std::to_string(one[role]));
        }
    }
    if (every[TT_DSV41_SHARED_Q_B] == one[TT_DSV41_SHARED_Q_B] ||
        every[TT_DSV41_SHARED_DOWN] == one[TT_DSV41_SHARED_DOWN]) {
        throw std::runtime_error("dsv41 load: the pipelined front's plan test tells no front role from a back one");
    }
    launch.one_slot = true;
    launch.fronts = true;
    const Dsv41LaunchScope scope(launch);
    const Dsv41Shape front = dsv41_role_shape(TT_DSV41_SHARED_REPACK, users);
    const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
    if (dsv41_bench_wave() != (TT_DSV41_BENCH_ONE_SLOT | TT_DSV41_BENCH_FRONTS) || front.slots != TT_DSV41_WAVE_SLOTS ||
        dsv41_shape(users).slots != TT_DSV41_PF_WAVE_SLOTS) {
        throw std::runtime_error("dsv41 load: the pipelined front does not lay its two bits and its two shapes");
    }
    for (size_t i = 0; i < roles.size(); ++i) {
        const Dsv41SharedRole &r = roles[i];
        const uint32_t half = dsv41_team_half(r.at / plan.team, front.slots);
        const bool q_b = r.role == TT_DSV41_SHARED_Q_B, repack = r.role == TT_DSV41_SHARED_REPACK,
                   cast = r.role == TT_DSV41_SHARED_CAST;
        const uint32_t slot = q_b    ? r.index / TT_DSV41_Q_B_ROLE_JOBS
                              : cast ? r.index / TT_DSV41_BLOCK_CHIPS
                                     : dsv41_repack_group_slot(front, r.index % front.place_groups);
        if ((q_b || repack || cast) && slot != half) {
            throw std::runtime_error("dsv41 load: the pipelined front's plan lays slot " + std::to_string(slot) +
                                     "'s job of role " + std::to_string(r.role) + " on a team of half " +
                                     std::to_string(half));
        }
        if (i && roles[i - 1u].at == r.at && dsv41_front_role(r.role) && !dsv41_front_role(roles[i - 1u].role)) {
            throw std::runtime_error("dsv41 load: member " + std::to_string(r.at) +
                                     " takes a front job after another under the pipelined front");
        }
    }
    // The window's walk of each member's jobs by round (dsv41_pair_job and dsv41_shared_window in dsv41_fw.cpp, a
    // round a pair): a front role's job but a scanner's in the first round alone, as a layer of a launch of every
    // slot runs it, every other job each round but a wkv run, the last's. A member with no job in a later round ends
    // its window with the first: the repackers, and no other member.
    const uint32_t pairs = dsv41_shape(users).pairs;
    std::vector<std::vector<uint32_t>> jobs(plan.members.size());
    for (const Dsv41SharedRole &r : roles) {
        if (r.slot != jobs[r.at].size()) {
            throw std::runtime_error("dsv41 load: member " + std::to_string(r.at) + "'s jobs are not in their order");
        }
        jobs[r.at].push_back(r.role);
    }
    const auto pair_job = [&](const std::vector<uint32_t> &of, size_t e, uint32_t pair) {
        while (e < of.size() &&
               ((pair + 1u < pairs && of[e] == TT_DSV41_SHARED_WKV) || !dsv41_fronts_pair_role(of[e], pair))) {
            ++e;
        }
        return e;
    };
    Counts runs{};
    uint32_t ended = 0;
    for (size_t at = 0; at < jobs.size(); ++at) {
        const std::vector<uint32_t> &of = jobs[at];
        const bool repacks = std::find(of.begin(), of.end(), TT_DSV41_SHARED_REPACK) != of.end();
        bool later = false;
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            for (size_t e = pair_job(of, 0u, pair); e < of.size(); e = pair_job(of, e + 1u, pair)) {
                ++runs[of[e]];
                later = later || pair != 0u;
            }
        }
        if (!of.empty() && later == repacks) {
            throw std::runtime_error("dsv41 load: member " + std::to_string(at) + " of the pipelined front's plan " +
                                     (repacks ? "repacks and has a job in a later round"
                                              : "does not repack and has no job after its window's first round"));
        }
        ended += !of.empty() && !later;
    }
    for (uint32_t role = 1; role < TT_DSV41_SHARED_ROLES; ++role) {
        const bool once = dsv41_front_role(role) && role != TT_DSV41_SHARED_SCAN;
        const uint32_t a_layer = once ? every[role] : (role == TT_DSV41_SHARED_WKV ? 1u : pairs) * fronts[role];
        if (runs[role] != a_layer) {
            throw std::runtime_error("dsv41 load: the pipelined front's windows run role " + std::to_string(role) +
                                     "'s jobs " + std::to_string(runs[role]) + " times a layer, not " +
                                     std::to_string(a_layer));
        }
    }
    if (pairs != TT_DSV41_WAVE_SLOTS || ended != fronts[TT_DSV41_SHARED_REPACK]) {
        throw std::runtime_error("dsv41 load: the pipelined front's plan ends " + std::to_string(ended) +
                                 " members' windows with the first of " + std::to_string(pairs) + " rounds");
    }
    const auto refused = [&](const char *what, const std::string &named, auto lays) {
        try {
            lays();
        } catch (const std::runtime_error &refusal) {
            if (std::string(refusal.what()).find(named) != std::string::npos) {
                return;
            }
        }
        throw std::runtime_error(std::string("dsv41 load: the pipelined front ") + what + " was not refused by name");
    };
    refused("on decode's image", dsv41_image().elf, [&] { dsv41_require_slots_image(dsv41_image()); });
    refused("with a dot member", "dot member",
            [&] { (void)dsv41_shared_roles(dsv41_plan_dots(plan, users, all, all & ~(1u << 10u), 1u), users); });
    // The lay of a launch of every slot under the bit, each cast on its own slot's and place's attention holder's
    // member: members of half 0's teams then hold a cast of slot 1 ahead of an index q job of slot 0, which that
    // cast's front credit counts.
    std::vector<Dsv41SharedRole> own_casts = roles;
    for (Dsv41SharedRole &r : own_casts) {
        const auto holder = std::find_if(roles.begin(), roles.end(), [&](const Dsv41SharedRole &of) {
            return of.at == r.at && of.role == TT_DSV41_SHARED_ATTN_HOLDER;
        });
        r.index = r.role == TT_DSV41_SHARED_CAST ? holder->index : r.index;
    }
    const auto waits_on_itself = [&](const Dsv41SharedRole &cast) {
        return cast.role == TT_DSV41_SHARED_CAST &&
               std::any_of(own_casts.begin(), own_casts.end(), [&](const Dsv41SharedRole &r) {
                   return r.at == cast.at &&
                          dsv41_front_credit_counts(cast.index / TT_DSV41_BLOCK_CHIPS, r.role, r.index);
               });
    };
    const auto held = std::count_if(own_casts.begin(), own_casts.end(), waits_on_itself);
    refused("with a cast ahead of a job its front credit counts", "behind its cast of slot 1",
            [&] { dsv41_require_front_credits(own_casts, plan.team); });
    dsv41_require_front_credits(roles, plan.team);
    dsv41_require_fronts_layers(passes);
    Dsv41LaunchShape indexed = launch;
    indexed.kind.index_layers = uint64_t(1) << (passes - 1u);
    const Dsv41LaunchScope index_scope(indexed);
    refused("with an index layer", "index layer", [&] { dsv41_require_fronts_layers(passes); });
    std::printf(
        "dsv41 load: the pipelined front's plan of the nominal chip lays its front roles as a launch of every "
        "slot (%u q_b jobs, %u repackers) and the others as one of one slot (%u down jobs), each q_b job, "
        "repacker and cast on its slot's half, a member's fronts first; its windows by round run each front "
        "job once a layer (%u scanners each of %u rounds) and end %u members' windows, the repackers', with "
        "the first; refused by name on decode's image, with a dot member, with an index layer and with a cast "
        "ahead of a job its front credit counts (%u members of the lay with each cast on its own holder's member)\n",
        fronts[TT_DSV41_SHARED_Q_B], fronts[TT_DSV41_SHARED_REPACK], fronts[TT_DSV41_SHARED_DOWN],
        fronts[TT_DSV41_SHARED_SCAN], pairs, ended, uint32_t(held));
}

// The nominal chip's ranges at one and two halves of block rows lie apart inside their regions, and a channel
// past its region's end is refused.
void dsv41_load_test() {
    constexpr uint32_t team = 10; // The plan's team size.
    for (const uint32_t users :
         {TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_BLOCK_CHIPS, TT_DSV41_MAX_BLOCK_ROWS / TT_DSV41_BLOCK_CHIPS}) {
        const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), team);
        const std::vector<Dsv41MemberRange> ranges = dsv41_member_ranges(plan, dsv41_shared_roles(plan, users));
        dsv41_require_ranges(ranges);
        dsv41_require_channels("the nominal chip", dsv41_price_channels(ranges));
    }
    std::array<Dsv41ChannelPrice, dsv41_dram_channels> past{};
    past[2].end = dsv41_dram_layer_weights(false).end + 1u;
    bool refused = false;
    try {
        dsv41_require_channels("a chip", past);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    if (!refused) {
        throw std::runtime_error("dsv41 load: a channel past its region's end was not refused");
    }
    // A signature is its inputs': another chip, block size or file digest gives another. One half of block rows
    // lays the same bytes at the same places at 4, 8 and 16 users a chip, so one load serves the three.
    const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), team);
    std::vector<Sha256::Digest> digests(2u * dsv41_dram_layers);
    const std::vector<Sha256::Digest> zeros(digests.size());
    const Sha256::Digest signature = dsv41_resident_signature(3, 3, 16, plan, 0, digests);
    digests.back()[31] = 1;
    if (signature != dsv41_resident_signature(3, 3, 16, plan, 0, zeros) ||
        signature != dsv41_resident_signature(3, 3, 4, plan, 0, zeros) ||
        signature != dsv41_resident_signature(3, 3, 8, plan, 0, zeros) ||
        signature == dsv41_resident_signature(4, 3, 16, plan, 0, zeros) ||
        signature == dsv41_resident_signature(3, 3, 32, plan, 0, zeros) ||
        signature == dsv41_resident_signature(3, 3, 16, plan, 1, zeros) ||
        signature == dsv41_resident_signature(3, 3, 16, plan, 0, digests)) {
        throw std::runtime_error("dsv41 load: the resident signature does not follow its inputs");
    }
    // A rings bench is refused on a chip that holds a load with the release's ring matrices, and there alone.
    const Dsv41ResidentMark loaded = dsv41_mark(0, dsv41_dram_layers, signature);
    const std::array<uint32_t, 16> release = dsv41_rings_release_signature(3, signature);
    dsv41_refuse_release_rings(3, loaded, dsv41_rings_signature(3), "the test");
    dsv41_refuse_release_rings(3, {}, release, "the test");
    bool rings_refused = false;
    try {
        dsv41_refuse_release_rings(3, loaded, release, "the test");
    } catch (const std::runtime_error &error) {
        rings_refused = std::string(error.what()).find("the release's ring matrices") != std::string::npos;
    }
    if (!rings_refused) {
        throw std::runtime_error("dsv41 load: synthetic rings over a load's release ring matrices were not refused");
    }
    std::printf("dsv41 load: the nominal chip's layers fit at both block sizes, a channel past its end is refused; "
                "synthetic rings are refused on a load that holds the release's ring matrices\n");
}

// A places table reads back as saved; a table cut short, with a place twice, with a link only one end holds or
// saved on another device is refused.
void dsv41_load_test_places() {
    std::vector<Dsv41ChipPlace> places;
    std::vector<std::string> devices;
    for (uint32_t chip = 0; chip < TT_EP32_CHIPS; ++chip) {
        char pci[16];
        std::snprintf(pci, sizeof(pci), "0000:%02x:00.0", chip + 1u);
        places.push_back({pci, (chip * 5u + 3u) % TT_EP32_CHIPS, {}});
        devices.push_back(pci);
    }
    for (uint32_t chip = 0; chip < TT_EP32_CHIPS; ++chip) {
        const uint32_t next = (chip + 1u) % TT_EP32_CHIPS;
        places[chip].links.push_back({4, next, 2});
        places[next].links.push_back({2, chip, 4});
    }
    const std::vector<EthEnd> ends = dsv41_link_ends(places, 5);
    if (ends.size() != 4u || ends[1].chip != 4u || ends[1].channel != 4u || ends[3].chip != 6u ||
        ends[3].channel != 2u) {
        throw std::runtime_error("dsv41 load: a chip's link ends are not its table's");
    }
    const std::string text = dsv41_places_text(places);
    if (dsv41_parse_places(text) != places) {
        throw std::runtime_error("dsv41 load: a places table does not read back as saved");
    }
    dsv41_require_devices(places, devices);
    std::vector<Dsv41ChipPlace> twice = places;
    twice[7].place = twice[8].place;
    std::vector<Dsv41ChipPlace> one_ended = places;
    one_ended[9].links.pop_back();
    std::vector<std::string> moved = devices;
    std::swap(moved[4], moved[5]);
    const std::function<void()> refusals[] = {
        [&] { dsv41_parse_places(text.substr(0, text.size() - 4u)); },
        [&] { dsv41_parse_places(text.substr(0, text.rfind("chip"))); },
        [&] { dsv41_parse_places(text.substr(text.find('\n') + 1u)); },
        [&] { dsv41_parse_places(dsv41_places_text(twice)); },
        [&] { dsv41_parse_places(dsv41_places_text(one_ended)); },
        [&] { dsv41_require_devices(places, moved); },
        [&] { dsv41_require_devices(places, {devices.begin(), devices.end() - 1}); },
    };
    for (const std::function<void()> &refusal : refusals) {
        bool refused = false;
        try {
            refusal();
        } catch (const std::runtime_error &) {
            refused = true;
        }
        if (!refused) {
            throw std::runtime_error("dsv41 load: a places table that is not the open chips' was not refused");
        }
    }
    std::printf("dsv41 load: a places table reads back as saved; one cut short, repeating a place, with a link "
                "one end holds or saved on other devices is refused\n");
}

// A prefill load's copies and its plan (tt_dsv41_prefill_load.cpp).
void dsv41_pf_load_test_copies();
void dsv41_pf_load_test_plan();

// The ring matrices' sections under the wkv role's proxy: a matrix with a one where a column is its row mod the rows,
// on small integers laid in the means' K order, gives every place's job its 64 columns' exact sums.
void dsv41_load_test_rings() {
    constexpr uint32_t rows = TT_DSV41_HEAD_DIM, columns = rows / TT_DSV41_BLOCK_CHIPS;
    std::vector<float> matrix(rows * dsv41_ring_k), want(rows);
    std::vector<uint16_t> x(dsv41_ring_k);
    for (uint32_t c = 0; c < dsv41_ring_k; ++c) {
        const float value = float((7u * c + 3u) % 5u);
        matrix[c % rows * dsv41_ring_k + c] = 1.0f;
        want[c % rows] += value;
        x[dsv41_means_k(c / TT_DSV41_DIM, c % TT_DSV41_DIM / TT_DSV41_SLICE, c % TT_DSV41_SLICE)] = fp32_to_bf16(value);
    }
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        const std::vector<uint8_t> w = dsv41_ring_sections(matrix, place);
        std::array<uint16_t, columns> got{}, sums;
        std::transform(&want[place * columns], &want[place * columns] + columns, sums.begin(), fp32_to_bf16);
        if (w.size() == size_t(TT_DSV41_RINGS_PARTS) * TT_DSV41_ENGRAM_WKV_PART_BYTES) {
            dsv41_wkv_job_expected(dsv41_shared_srca(w.data(), TT_DSV41_MEANS_SECTIONS, TT_DSV41_ENGRAM_ROW_CHUNKS),
                                   uint32_t(dsv41_ring_k / TT_MVMUL_TILE_DIM), x.data(), got.data());
        }
        if (got != sums) {
            throw std::runtime_error("dsv41 load test: place " + std::to_string(place) +
                                     "'s ring sections are not a stage's parts that give its columns' sums");
        }
    }
    std::printf("dsv41 load: the ring matrices' sections give every place's job its 64 columns' sums in the means' K "
                "order under the wkv role's proxy\n");
}

uint32_t dsv41_load_number(const char *text) {
    uint32_t value = 0;
    const char *end = text + std::strlen(text);
    if (end == text || std::from_chars(text, end, value).ptr != end) {
        throw std::runtime_error(std::string("dsv41 load: not a number: ") + text);
    }
    return value;
}

// Whether argv from `first` is exactly `names`' flags in order, each with a value.
bool dsv41_load_flags(int argc, char **argv, int first, const std::vector<const char *> &names) {
    if (argc != first + 2 * int(names.size())) {
        return false;
    }
    bool match = true;
    for (size_t i = 0; i < names.size(); ++i) {
        match = match && std::string(argv[first + 2 * int(i)]) == names[i];
    }
    return match;
}

// A load's last words `--levers N --homes H`: the load is a low-latency launch's (dsv41-step-bench --no-experts
// --levers N --homes H), its chips' places the farm's (dsv41_grid_place) and its members' sections that launch's
// roles'. The pairs' lever lays nothing of its own (a pair's rows lie as two users'). Returns the words before them.
int dsv41_load_shape(int argc, char **argv) {
    if (argc < 7 || std::string(argv[argc - 4]) != "--levers" || std::string(argv[argc - 2]) != "--homes") {
        return argc;
    }
    dsv41_step_bench_homes(dsv41_load_number(argv[argc - 1]), TT_DSV41_BLOCK_CHIPS);
    dsv41_step_unrouted(true, dsv41_load_number(argv[argc - 3]) & ~TT_DSV41_UNROUTED_PAIRS, TT_DSV41_BLOCK_CHIPS);
    if (!dsv41_bench_farm()) {
        throw std::runtime_error("dsv41 load: --levers names a low-latency launch's block under the farm (its lever " +
                                 std::to_string(TT_DSV41_UNROUTED_FARM) + ")");
    }
    return argc - 4;
}

// A chip's DRAM on a device: a channel through its first endpoint.
Dsv41Dram dsv41_device_dram(TtSimApi &api, size_t chip) {
    const auto write = [&api, chip](uint32_t channel, uint64_t addr, const uint8_t *data, size_t bytes) {
        write_tile_bytes(api, chip, dram_endpoint(channel, 0u).coord, addr, data, bytes);
    };
    const auto read = [&api, chip](uint32_t channel, uint64_t addr, uint8_t *data, size_t bytes) {
        read_tile_bytes(api, chip, dram_endpoint(channel, 0u).coord, addr, data, bytes);
    };
    return {write, read};
}

void dsv41_clear_resident(TtSimApi &api, size_t chip) {
    dsv41_write_mark(dsv41_device_dram(api, chip), {});
}

void dsv41_require_unloaded(TtSimApi &api, size_t chip, const char *bench) {
    if (dsv41_is_mark(dsv41_read_mark(dsv41_device_dram(api, chip)))) {
        throw std::runtime_error("dsv41: chip " + std::to_string(chip) + "'s DRAM holds resident weights and " + bench +
                                 "'s scratch would write over them: refused until the chip is reset");
    }
}

void dsv41_require_synthetic_rings(TtSimApi &api, size_t chip, const char *bench) {
    std::array<uint32_t, 16> words;
    read_tile_bytes(api, chip, dram_endpoint(TT_DSV41_RINGS_W_PARTS % bh_dram_channels, 0u).coord,
                    dsv41_rings_w_dram(TT_DSV41_RINGS_W_PARTS), words.data(), sizeof(words));
    dsv41_refuse_release_rings(chip, dsv41_read_mark(dsv41_device_dram(api, chip)), words, bench);
}

// Throws when chip `chip` holds a load with the release's `what` where a bench's writer is about to leave
// `synthetic` (at `addr` of `channel`): its synthetic bytes would lie over the load's under a mark that still says
// the release's.
void dsv41_require_synthetic(TtSimApi &api, size_t chip, uint32_t channel, uint32_t addr,
                             const std::array<uint32_t, 16> &synthetic, const char *what) {
    std::array<uint32_t, 16> words;
    read_tile_bytes(api, chip, dram_endpoint(channel, 0u).coord, addr, words.data(), sizeof(words));
    if (!dsv41_release_held(dsv41_read_mark(dsv41_device_dram(api, chip)), words, synthetic)) {
        return;
    }
    throw std::runtime_error("dsv41: chip " + std::to_string(chip) + "'s DRAM holds a load with the release's " + what +
                             " and a bench would write its synthetic ones over them: refused, nothing "
                             "written (a launch on the load reads the load's)");
}

// `dram` with each access named in the file at `path` before it is made, the line on disk first, so a host that dies
// in an access leaves its place behind. One line a run of accesses to a channel's 64 MB in one direction.
Dsv41Dram dsv41_logged_dram(const Dsv41Dram &dram, const std::string &path) {
    const std::shared_ptr<FILE> file(std::fopen(path.c_str(), "a"), [](FILE *f) {
        if (f != nullptr) {
            std::fclose(f);
        }
    });
    if (!file) {
        throw std::runtime_error("dsv41 load: cannot open the access log " + path);
    }
    const auto last = std::make_shared<uint64_t>(~uint64_t(0));
    const auto note = [file, last, path](bool write, uint32_t channel, uint64_t addr, size_t bytes) {
        const uint64_t run = uint64_t(write) << 63 | uint64_t(channel) << 40 | addr >> 26;
        if (run == *last) {
            return;
        }
        *last = run;
        std::fprintf(file.get(), "%s channel %u 0x%09" PRIx64 " %zu\n", write ? "write" : "read", channel, addr, bytes);
        if (std::fflush(file.get()) != 0 || fsync(fileno(file.get())) != 0) {
            throw std::runtime_error("dsv41 load: cannot write the access log " + path);
        }
    };
    return {[dram, note](uint32_t channel, uint64_t addr, const uint8_t *data, size_t bytes) {
                note(true, channel, addr, bytes);
                dram.write(channel, addr, data, bytes);
            },
            [dram, note](uint32_t channel, uint64_t addr, uint8_t *data, size_t bytes) {
                note(false, channel, addr, bytes);
                dram.read(channel, addr, data, bytes);
            }};
}

// What a device load is asked: layer `layer`'s two share files of the chip under `shares`, or the table sets named
// `set`, placed by the chip's own plan of teams of `team` at `users` users a chip, the chip at its place by its
// index, every access named in `log` first.
struct Dsv41LoadAsk {
    enum Action {
        write,
        verify,
        probe
    } action;
    bool tables; // The table sets, else the layer.
    uint32_t chip;
    uint32_t team;
    uint32_t users;
    std::string shares;
    uint32_t layer;
    std::string set;
    std::string log;
};

double dsv41_load_since(std::chrono::steady_clock::time_point begin) {
    return seconds_since(begin, std::chrono::steady_clock::now());
}

// Places the layer's slot from its two files (the layer's experts', the next layer's sections'), each file's bytes
// first hashed against its manifest, then writes the mark.
void dsv41_load_write(const Dsv41Dram &dram, const Dsv41Placement &p, const Dsv41LoadAsk &ask) {
    const auto begin = std::chrono::steady_clock::now();
    const Dsv41StripSource source = dsv41_share_strips(ask.shares, ask.layer)(p.chip);
    const Dsv41Sections sections = dsv41_share_sections(ask.shares, dsv41_dram_slot_attention(ask.layer));
    const Dsv41Strips strips = dsv41_strips(source);
    const std::vector<Dsv41SlotPiece> pieces = dsv41_slot_pieces(p, ask.layer, strips, sections);
    const double read_s = dsv41_load_since(begin);
    const auto hashing = std::chrono::steady_clock::now();
    const std::vector<Sha256::Digest> listed = dsv41_chip_digests(ask.shares, p.chip, p.place, ask.layer, 1);
    const std::array<Dsv41ShareFile, 2> files = dsv41_chip_files(
        p, ask.layer, [&](uint32_t e, Dsv41Matrix m, uint32_t s) { return strips[e][m][s]; }, sections);
    for (size_t file = 0; file < files.size(); ++file) {
        if (files[file].digest != listed[file]) {
            throw std::runtime_error("dsv41 load: " + files[file].name + " of slot " + std::to_string(ask.layer) +
                                     " is not its manifest's");
        }
    }
    const double hash_s = dsv41_load_since(hashing);
    const auto writing = std::chrono::steady_clock::now();
    const uint64_t bytes = dsv41_place_layer(dram, pieces);
    const double write_s = dsv41_load_since(writing);
    std::printf("layer %u's experts' and layer %u's sections' files read in %.2f s and hashed to the manifests' in "
                "%.2f s; the experts' strips a channel and %zu members' sections, %.1f MB, written in %.3f s, %.2f "
                "GB/s\n",
                ask.layer, dsv41_dram_slot_attention(ask.layer), read_s, hash_s, p.plan.members.size(),
                double(bytes) / 1e6, write_s, double(bytes) / write_s / 1e9);
    const auto reading = std::chrono::steady_clock::now();
    const std::vector<Sha256::Digest> digests = dsv41_require_resident(dram, p, ask.shares, ask.layer);
    std::printf("read back through the plan's addresses and hashed in %.2f s: both files' digests are the "
                "manifest's\n",
                dsv41_load_since(reading));
    const Dsv41ResidentMark mark = dsv41_layer_mark(p, ask.layer, digests);
    dsv41_write_mark(dram, mark);
    std::printf("resident signature %s written\n", Sha256::hex(mark.signature).c_str());
}

// Requires the mark an earlier process wrote for this layer and the layer's bytes again, each reported before
// either is refused.
void dsv41_load_verify(const Dsv41Dram &dram, const Dsv41Placement &p, const Dsv41LoadAsk &ask) {
    const std::vector<Sha256::Digest> digests = dsv41_chip_digests(ask.shares, p.chip, p.place, ask.layer, 1);
    const Dsv41ResidentMark mark = dsv41_read_mark(dram);
    const bool marked = mark == dsv41_layer_mark(p, ask.layer, digests);
    std::printf("resident signature %s read back, %s\n", Sha256::hex(mark.signature).c_str(),
                marked ? "the layer's" : "not the layer's");
    const auto reading = std::chrono::steady_clock::now();
    const std::array<Dsv41ShareFile, 2> held = dsv41_chip_files(p, ask.layer, dsv41_resident_strips(dram, p, ask.layer),
                                                                dsv41_resident_sections(dram, p, ask.layer));
    const bool resident = held[0].digest == digests[0] && held[1].digest == digests[1];
    std::printf("read back through the plan's addresses and hashed in %.2f s: the files' digests are %sthe "
                "manifest's\n",
                dsv41_load_since(reading), resident ? "" : "not ");
    if (!marked || !resident) {
        throw std::runtime_error("dsv41 load: chip " + std::to_string(p.chip) + "'s DRAM does not hold layer " +
                                 std::to_string(ask.layer) + " as an earlier load left it");
    }
}

// The table sets a device load takes one at a time, or `all`.
constexpr const char *dsv41_piece_sets[] = {"embedding", "plain", "yarn", "tables", "compress", "all"};

std::string dsv41_piece_set(const std::string &shares, const Dsv41Piece &piece) {
    if (piece.directory == dsv41_embedding_directory(shares)) {
        return "embedding";
    }
    if (piece.directory == dsv41_compress_directory(shares)) {
        return "compress";
    }
    if (piece.directory != dsv41_rope_directory(shares)) {
        return "tables";
    }
    return piece.file.starts_with(dsv41_rope_names[dsv41_rope_plain]) ? "plain" : "yarn";
}

// A line written at each piece's first and last 64 B and read back: a map's first touch of a device, before any
// bulk. The lines' earlier bytes are lost.
void dsv41_probe_pieces(const Dsv41Dram &dram, const std::vector<Dsv41Piece> &pieces) {
    constexpr uint64_t line = 64;
    for (const Dsv41Piece &piece : pieces) {
        const std::vector<Dsv41ShareRecord> records = dsv41_share_records(piece.directory + "/" + piece.file);
        const auto record = std::find_if(records.begin(), records.end(),
                                         [&](const Dsv41ShareRecord &r) { return r.name == piece.record; });
        if (record == records.end()) {
            throw std::runtime_error("dsv41 load: " + piece.file + " has no record " + piece.record);
        }
        for (const uint64_t addr : {piece.addr, piece.addr + piece.parts * record->bytes - line}) {
            std::array<uint8_t, line> wrote, read{};
            std::iota(wrote.begin(), wrote.end(), uint8_t(addr >> 6));
            dram.write(piece.channel, addr, wrote.data(), line);
            dram.read(piece.channel, addr, read.data(), line);
            if (wrote != read) {
                throw std::runtime_error("dsv41 load: channel " + std::to_string(piece.channel) + " does not hold a " +
                                         "line written at " + std::to_string(addr) + " (" + piece.record + ")");
            }
        }
    }
    std::printf("%zu pieces: a line at each one's first and last 64 B written and read back\n", pieces.size());
}

// Every layer's tables of the chip's place, the embedding, the two RoPE tables and the compressors' wk and norms, or
// the one set asked for: probed,
// or placed from their sets when asked and then every copy read back and hashed against the sets' manifests.
void dsv41_load_tables(const Dsv41Dram &dram, const Dsv41Placement &p, const Dsv41LoadAsk &ask) {
    if (std::find(std::begin(dsv41_piece_sets), std::end(dsv41_piece_sets), ask.set) == std::end(dsv41_piece_sets)) {
        throw std::runtime_error("dsv41 load: --set takes embedding, plain, yarn, tables, compress or all, not " +
                                 ask.set);
    }
    std::vector<Dsv41Piece> pieces = dsv41_chip_pieces(ask.shares, p);
    std::erase_if(pieces, [&](const Dsv41Piece &piece) {
        return ask.set != "all" && dsv41_piece_set(ask.shares, piece) != ask.set;
    });
    if (ask.action == Dsv41LoadAsk::probe) {
        dsv41_probe_pieces(dram, pieces);
        return;
    }
    const auto writing = std::chrono::steady_clock::now();
    const uint64_t written = ask.action == Dsv41LoadAsk::write ? dsv41_place_pieces(dram, pieces) : 0u;
    std::printf("%zu pieces of the tables, the embedding, the RoPE tables and the compressors' set: %.1f MB read from "
                "their files and written in %.2f s\n",
                pieces.size(), double(written) / 1e6, dsv41_load_since(writing));
    const auto reading = std::chrono::steady_clock::now();
    const uint64_t read = dsv41_require_pieces(dram, pieces);
    std::printf("every copy read back and hashed, %.1f MB in %.1f s: the files' digests are the manifests'\n",
                double(read) / 1e6, dsv41_load_since(reading));
}

// `run` on the Galaxy's runtime, nothing launched.
template<typename F> void dsv41_on_galaxy(const F &run) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        run(runtime);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

// Every chip's place in its block as the step has it (dsv41_grid_place), from the Galaxy's Ethernet grid as scanned:
// the whole Galaxy open, its links up.
std::vector<uint32_t> dsv41_chip_places(TtFirmwareRuntime &runtime) {
    const EthGrid grid = label_eth_grid(scan_eth_ports(runtime.api, runtime.chip_count));
    std::vector<uint32_t> places(runtime.chip_count);
    for (size_t chip = 0; chip < places.size(); ++chip) {
        places[chip] = dsv41_grid_place(grid, chip) % TT_DSV41_BLOCK_CHIPS;
    }
    return places;
}

// The PCI address of each open chip's device, as the driver reports it.
std::vector<std::string> dsv41_device_addresses(const TtFirmwareRuntime &runtime) {
    std::vector<std::string> addresses;
    for (size_t chip = 0; chip < runtime.chip_count; ++chip) {
        tenstorrent_get_device_info info{};
        info.in.output_size_bytes = sizeof(info.out);
        if (ioctl(runtime.devices[chip].fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &info) != 0) {
            throw std::runtime_error("dsv41 load: chip " + std::to_string(chip) +
                                     "'s GET_DEVICE_INFO ioctl failed: " + std::strerror(errno));
        }
        char address[16];
        std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x", unsigned(info.out.pci_domain),
                      unsigned(info.out.bus_dev_fn >> 8), unsigned(info.out.bus_dev_fn >> 3 & 31u),
                      unsigned(info.out.bus_dev_fn & 7u));
        addresses.push_back(address);
    }
    return addresses;
}

// The Galaxy's places and links scanned and saved at `path`: at startup, its links up, before any chip is reset.
void dsv41_save_places(TtFirmwareRuntime &runtime, const std::string &path) {
    const std::vector<std::string> addresses = dsv41_device_addresses(runtime);
    const EthPorts ports = scan_eth_ports(runtime.api, runtime.chip_count);
    const EthGrid grid = label_eth_grid(ports);
    std::vector<Dsv41ChipPlace> places;
    for (size_t chip = 0; chip < runtime.chip_count; ++chip) {
        places.push_back({addresses[chip], dsv41_grid_place(grid, chip), {}});
    }
    for (const EthEnd &end : mesh_ends(ports)) {
        const EthPort &port = ports[end.chip][end.channel];
        places[end.chip].links.push_back({end.channel, uint32_t(port.peer), port.remote_channel});
    }
    const std::string text = dsv41_places_text(places);
    dsv41_parse_places(text);
    std::ofstream out(path, std::ios::trunc);
    out << text;
    out.close();
    if (!out) {
        throw std::runtime_error("dsv41 load: cannot write the places table " + path);
    }
    std::printf("%zu chips' places and links by the Ethernet grid saved in %s\n", places.size(), path.c_str());
}

// The table saved at `path`, with no scan: the chips open must be the devices it was saved on.
std::vector<Dsv41ChipPlace> dsv41_saved_places(const TtFirmwareRuntime &runtime, const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("dsv41 load: cannot read the places table " + path);
    }
    const std::vector<Dsv41ChipPlace> saved =
        dsv41_parse_places({std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
    dsv41_require_devices(saved, dsv41_device_addresses(runtime));
    return saved;
}

// Chip `chip`'s links to the Galaxy's other chips retrained from both ends by the table saved at `path` and put
// back in step: after the chip's device was reset alone, which leaves them down, and before anything is launched
// on it (retrain_eth_links, resync_eth_link).
void dsv41_retrain(TtFirmwareRuntime &runtime, const std::string &path, uint32_t chip) {
    const std::vector<Dsv41ChipPlace> saved = dsv41_saved_places(runtime, path);
    if (chip >= saved.size()) {
        throw std::runtime_error("dsv41 load: chip " + std::to_string(chip) + " of " + std::to_string(saved.size()));
    }
    const std::vector<EthEnd> ends = dsv41_link_ends(saved, chip);
    const auto begin = std::chrono::steady_clock::now();
    retrain_eth_links(runtime.api, ends);
    const double retrained = dsv41_load_since(begin);
    for (const Dsv41Link &link : saved[chip].links) {
        resync_eth_link(runtime.api, {chip, link.channel}, {link.peer, link.peer_channel});
    }
    std::printf("chip %u (%s): its %zu links retrained from both ends and up in %.3f s, in step %.3f s later\n", chip,
                saved[chip].pci.c_str(), ends.size() / 2u, retrained, dsv41_load_since(begin) - retrained);
}

// Throws unless every chip of the step holds the whole load of the share files under `shares` at `users` users a
// chip: the open chips the devices of the table saved at `places` (the load's), each at the table's place by the
// grid, its DRAM's mark the load's by the step's plan of it and the launch's places of the experts
// (--expert-places): a load laid by one table is refused under another, or under none. The load may hold the
// drafter too (dsv41-load --drafter) and Engram's tables (--engram), each on every chip or none: the backbone's
// slots and tables are the same bytes. Says which it holds. Returns whether it holds the drafter.
bool dsv41_require_loaded(TtSimApi &api, const Dsv41Step &step, uint32_t users, const std::string &shares,
                          const std::string &places) {
    const std::vector<Dsv41ChipPlace> saved = dsv41_saved_places(*current_runtime, places);
    // A load's kind: bit 0 the drafter, bit 1 Engram, each asked of only where its set lies under the shares.
    constexpr uint32_t drafter = 1u, engram = 2u;
    const uint32_t sets = (std::filesystem::exists(dsv41_rings_directory(shares)) ? drafter : 0u) |
                          (std::filesystem::exists(dsv41_engram_map_directory(shares)) ? engram : 0u);
    std::atomic<size_t> with_drafter = 0, with_engram = 0;
    host_parallel(step.chips.size(), [&](size_t chip) {
        const std::string name = "dsv41 step: chip " + std::to_string(chip);
        if (saved[chip].place != step.places[chip]) {
            throw std::runtime_error(name + " is at place " + std::to_string(step.places[chip]) +
                                     " by the grid, the load's places table has it at " +
                                     std::to_string(saved[chip].place));
        }
        const Dsv41ResidentMark held = dsv41_read_mark(dsv41_device_dram(api, chip));
        const auto holds = [&](uint32_t kind) {
            return (kind & ~sets) == 0u &&
                   held == dsv41_whole_mark(shares, uint32_t(chip), step.places[chip] % TT_DSV41_BLOCK_CHIPS, users,
                                            step.chips[chip].plan, dsv41_bench_head.table, dsv41_places, kind & drafter,
                                            kind & engram ? std::optional(uint32_t(step.places[chip])) : std::nullopt);
        };
        const std::array<uint32_t, 4> kinds = {0u, drafter, engram, drafter | engram};
        const auto kind = std::find_if(kinds.begin(), kinds.end(), holds);
        if (kind == kinds.end()) {
            throw std::runtime_error(
                name + "'s DRAM does not hold the mark of a load of " + shares + " that lays its layers as " +
                std::to_string(users) + " users a chip do, the experts' places " + dsv41_places.name +
                ", the head by table " + std::to_string(dsv41_bench_head.table) + " (dsv41-load --device --reload)");
        }
        with_drafter += *kind & drafter ? 1u : 0u;
        with_engram += *kind & engram ? 1u : 0u;
    });
    for (const auto &[with, what] :
         {std::pair(with_drafter.load(), "the drafter"), std::pair(with_engram.load(), "Engram")}) {
        if (with != 0u && with != step.chips.size()) {
            throw std::runtime_error("dsv41 step: " + std::to_string(with) + " of " +
                                     std::to_string(step.chips.size()) + " chips hold a load with " + what);
        }
    }
    std::printf("dsv41 step: %zu chips hold their load's marks at the saved places%s, %s Engram's tables; no layer "
                "or table is written\n",
                step.chips.size(), with_drafter ? ", the drafter's stages and ring matrices with them" : "",
                with_engram ? "with" : "without");
    return with_drafter != 0u;
}

// Throws, as `who`, unless chip `chip`'s DRAM holds after each of `tables` the release's signature of the table's
// files.
static void dsv41_require_table_signatures(const char *who, const Dsv41Dram &dram, size_t chip,
                                           const std::vector<Dsv41EngramTable> &tables) {
    const std::vector<Dsv41Signature> signatures = dsv41_table_signatures(tables);
    for (size_t at = 0; at < signatures.size(); ++at) {
        Dsv41Signature held = signatures[at];
        dram.read(held.channel, held.addr, (uint8_t *)held.words.data(), sizeof(held.words));
        if (held != signatures[at]) {
            throw std::runtime_error(
                std::string(who) + ": chip " + std::to_string(chip) + "'s DRAM does not hold the load's signature " +
                "after its Engram table of " + tables[at].directory + ": a start's launches on a load's slots run " +
                "the lookups on the tables a load lays (dsv41-load --device --reload with --engram)");
        }
    }
}

// Throws unless every chip of the step holds Engram as a load of the share files under `shares` lays it (dsv41-load
// --engram): after each of the chip's tables the release's signature of the table's files, and after each of a farm
// chip's buckets, which its server answers from. A launch's lookups read the tables, the token map, the projection
// and the gate weights where the load left them; nothing is written.
void dsv41_require_engram_loaded(TtSimApi &api, const Dsv41Step &step, const std::string &shares) {
    if (!std::filesystem::exists(dsv41_engram_map_directory(shares))) {
        throw std::runtime_error(
            "dsv41 step: " + shares + " holds no set of Engram's token map: a start's launches " +
            "on a load's slots run the lookups on the load's tables (dsv41-load --engram-bucket, " +
            "--engram-map and --engram-wkv, then --reload with --engram)");
    }
    host_parallel(dsv41_net_chips(step), [&](size_t chip) {
        const bool farm = chip >= step.chips.size();
        dsv41_require_table_signatures("dsv41 step", dsv41_device_dram(api, chip), chip,
                                       farm ? dsv41_engram_bucket_tables(shares, step.places[chip])
                                            : dsv41_engram_held(shares, step.places[chip]));
    });
    std::printf("dsv41 step: %zu chips hold the load's signatures after Engram's tables, token map and projection, "
                "%zu farm chips after their buckets; none is written\n",
                step.chips.size(), step.farm.size());
}

// The release's Engram in `sources`, from the share files under `shares`: each module's gate weights by place, read
// now, and the lookups' operands.
void dsv41_share_engram_sources(const std::string &shares, Dsv41Sources &sources) {
    const auto gates = std::make_shared<std::vector<std::vector<float>>>();
    for (uint32_t at = 0; at < TT_DSV41_ENGRAM_MODULES * TT_DSV41_BLOCK_CHIPS; ++at) {
        gates->push_back(dsv41_share_engram_gate(shares, at / TT_DSV41_BLOCK_CHIPS, at % TT_DSV41_BLOCK_CHIPS));
    }
    sources.engram_gate = [gates](uint32_t module, uint32_t place) {
        return gates->at(module * TT_DSV41_BLOCK_CHIPS + place);
    };
    // The lookups' operands as a load with Engram holds them (dsv41-load --engram): its sets', read when asked.
    sources.engram_row = [shares](uint32_t module, uint32_t lookup, uint32_t row) {
        return dsv41_share_engram_row(shares, module, lookup, row);
    };
    sources.engram_map = [shares](uint32_t token) { return dsv41_share_engram_map(shares, token); };
    sources.engram_wkv = [shares](uint32_t module, uint32_t place, uint32_t job) {
        return dsv41_share_wkv(shares, module, place, job);
    };
}

// The step bench's sources on a Galaxy that holds the whole load of the share files under `shares`, its places
// saved at `places`: the bench's layers are the load's slots from `first`, read where the load left them, and the
// proxy's the same files' (dsv41_share_sources, the model's pairing). A pass reads the tables' rows, the
// compressors' wk and norms and the sites' hc_fn slots and mix params of its layer slot (dsv41_pass_slot), a set a
// slot of the bench's layers. With `slots`, from the model's first layer with the bench's layers the run's
// (dsv41_step_slots): the timed launch's pass p reads its own slot too (Dsv41Sources' slots). Under a step's start
// (--start) pass 0 is layer `first`'s attention, on the slot that holds it, the map's last for the model's first
// layer, and the rows going in are the load's embedding's; with a step's end (--end) the last pass may be the
// model's last layer's FFN, under the load's final norm.
Dsv41Sources dsv41_loaded_sources(const std::string &shares, uint32_t first, const std::string &places, size_t chips,
                                  bool slots) {
    const uint32_t start = dsv41_first_ffn(dsv41_bench_step_ends), end = dsv41_bench_end ? 1u : 0u;
    if (slots && (first != 0u || dsv41_bench_layers >= dsv41_dram_layers + start + end)) {
        throw std::runtime_error("dsv41 step: the launches on a load's slots start at the model's first layer "
                                 "(--shares-layer 0) and end before its last layer's FFN, or on it as a step's end "
                                 "(--start --end)");
    }
    const uint32_t slot = start ? dsv41_dram_attention_slot(first) : first;
    Dsv41Sources sources = dsv41_share_sources(shares, slot, slot, chips);
    sources.slots = slots;
    for (uint32_t layer = 1; layer < dsv41_bench_layers; ++layer) {
        sources.sites.push_back(dsv41_share_sites(shares, dsv41_pass_slot(slot, layer, 1u)));
    }
    sources.slot = slot;
    // On the load's slots the modules add at the model's layers, under the release's gate weights: a launch
    // without the lookups writes them from the wkv set, one with them reads the load's.
    if (slots) {
        dsv41_share_engram_sources(shares, sources);
        sources.head = [shares](uint32_t tile) { return dsv41_share_head_tile(shares, tile); };
    }
    sources.embedding = [shares](uint32_t token) { return dsv41_share_embedding_row(shares, token); };
    sources.bias_vl = [shares](uint32_t layer) { return dsv41_share_router_bias_vl(shares, layer); };
    if (end) {
        sources.final_norm = dsv41_share_final_norm(shares, dsv41_final_norm_layer);
    }
    sources.resident = [shares, places](TtSimApi &api, const Dsv41Step &step, uint32_t users) {
        (void)dsv41_require_loaded(api, step, users, shares, places);
        if (dsv41_bench_step_ends & TT_DSV41_STEP_ENGRAM) {
            dsv41_require_engram_loaded(api, step, shares);
        }
    };
    return sources;
}

// One chip of the Galaxy, nothing launched: the layer or the tables written or verified in the chip's DRAM.
void dsv41_load_device(const Dsv41LoadAsk &ask) {
    if (ask.layer >= dsv41_dram_layers) {
        throw std::runtime_error("dsv41 load: layer " + std::to_string(ask.layer) + " of " +
                                 std::to_string(dsv41_dram_layers));
    }
    dsv41_on_galaxy([&](TtFirmwareRuntime &runtime) {
        if (ask.chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(ask.chip) + " is not open");
        }
        const Dsv41MoePlan plan = plan_dsv41_moe(chip_workers(runtime.api, ask.chip), ask.team);
        const Dsv41Placement p = dsv41_placement(ask.chip, dsv41_chip_places(runtime)[ask.chip], ask.users, plan);
        std::printf("chip %u of %zu at place %u, %zu members in teams of %u, %u users a chip\n", p.chip,
                    runtime.chip_count, p.place, plan.members.size(), ask.team, ask.users);
        const Dsv41Dram dram = dsv41_logged_dram(dsv41_device_dram(runtime.api, ask.chip), ask.log);
        const auto run = ask.tables                          ? dsv41_load_tables
                         : ask.action == Dsv41LoadAsk::write ? dsv41_load_write
                                                             : dsv41_load_verify;
        run(dram, p, ask);
    });
}

// A chip's DRAM through its channels' own windows in both directions, so threads on different channels may share
// it: a reload's.
Dsv41Dram dsv41_channel_dram(TtSimApi &api, size_t chip) {
    const auto write = [&api, chip](uint32_t channel, uint64_t addr, const uint8_t *data, size_t bytes) {
        write_dram_bytes(api, uint32_t(chip * bh_dram_channels + channel), addr, (const std::byte *)data, bytes);
    };
    const auto read = [&api, chip](uint32_t channel, uint64_t addr, uint8_t *data, size_t bytes) {
        read_dram_bytes(api, uint32_t(chip * bh_dram_channels + channel), addr, (std::byte *)data, bytes);
    };
    return {write, read};
}

// What a reload is asked: chips `first` to `first + chips` of the Galaxy, each at its place by the table saved at
// `places` (dsv41_save_places), loaded whole (its 40 layers, its place's tables, the embedding and the RoPE tables)
// from the share files under `shares` by its own plan of teams of `team` at `users` users a chip; with `write`
// unset nothing is written and the chips are checked. `threads` host threads take a phase's units: files to map and
// hash, then chips or, with `stripes`, that many stripes of each of a chip's channels to write and read back (a chip's
// write path takes about what one thread gives; its reads wait on the device one at a time, so they scale with the
// readers). `hash` checks every file against its manifest first. `verify` is what is read back beside the marks:
// nothing ("mark"), every byte ("full"), or that many runs of 4 KB a chip. The experts' strips are laid by
// `expert_places` (--expert-places; none: every expert in its own slot). With `replaces` the chips must hold the
// load laid by those places, and only the strips of the slots whose expert changes are written, under the new
// places' marks. With `drafter` the load holds the drafter too: its stages in the layer slots past the backbone's
// (their own experts, their sections and tables' rows) and the ring matrices, under a mark of its own. With
// `engram` it holds Engram too: each chip's buckets' rows, the token map and its place's projection, each with the
// release's signature after it, under a mark of its own again.
struct Dsv41ReloadAsk {
    bool write;
    uint32_t first;
    uint32_t chips;
    std::string places;
    uint32_t team;
    uint32_t users;
    std::string shares;
    uint32_t threads;
    uint32_t stripes;
    bool hash;
    std::string verify;
    uint32_t head_table;
    Dsv41Places expert_places;
    std::optional<Dsv41Places> replaces;
    bool drafter;
    bool engram;
};

// A chip's whole load: where its plan puts it, its table pieces, the layout's table its head is laid by
// (Dsv41HeadTable), and the mark of a chip that holds it; with the drafter (its table pieces among `pieces`), what
// the load leaves after the chip's ring matrices (dsv41_rings_release_signature).
// With Engram (its table pieces among `pieces` too), the signatures the load leaves after its tables
// (dsv41_engram_signatures).
struct Dsv41ChipLoad {
    Dsv41Placement p;
    std::vector<Dsv41Piece> pieces;
    uint32_t head_table;
    Dsv41ResidentMark mark;
    std::optional<std::array<uint32_t, 16>> rings;
    std::vector<Dsv41Signature> engram;
};

// Where a chip at `place` holds the drafter's tables: the Markov embed, the ring matrices (stage s's job's part k
// the chip's part s TT_DSV41_RINGS_PARTS + k, dsv41_rings_w_dram, on that part's channel), then each stage's layer
// tables as a layer's, kv_norm's row among them (dsv41_dram_draft_kv_norm_addr).
std::vector<Dsv41Piece> dsv41_drafter_pieces(const std::string &shares, uint32_t place) {
    std::vector<Dsv41Piece> pieces = dsv41_markov_embed_pieces(shares);
    for (uint32_t part = 0; part < TT_DSV41_RINGS_W_PARTS; ++part) {
        pieces.push_back({dsv41_rings_directory(shares), TT_DSV41_BLOCK_CHIPS, dsv41_rings_name(place),
                          dsv41_rings_record(part / TT_DSV41_RINGS_PARTS), part % TT_DSV41_RINGS_PARTS, 1,
                          part % dsv41_dram_channels, dsv41_rings_w_dram(part)});
    }
    for (uint32_t layer = dsv41_dram_layers; layer < dsv41_dram_slots; ++layer) {
        const std::vector<Dsv41Piece> more = dsv41_layer_table_pieces(shares, place, layer);
        pieces.insert(pieces.end(), more.begin(), more.end());
    }
    return pieces;
}

// The strips of stage `stage`'s own experts on a chip: its dsv41_dram_draft_chip_experts experts in turn from its
// experts file of the stage's layer slot `file`, expert e's in its lane (dsv41_dram_draft_expert_addr) as a backbone
// slot e's lie in theirs.
std::vector<Dsv41Extent> dsv41_stage_experts_extents(const Dsv41Placement &p, uint32_t stage, const Dsv41Held &file) {
    std::vector<Dsv41Extent> extents;
    for (uint32_t e = 0; e < dsv41_dram_draft_chip_experts; ++e) {
        const std::vector<Dsv41Extent> more =
            dsv41_expert_extents(p, dsv41_dram_layers + stage, e, dsv41_dram_draft_expert_addr(e, stage), file,
                                 p.chip * dsv41_dram_draft_chip_experts + e);
        extents.insert(extents.end(), more.begin(), more.end());
    }
    return extents;
}

std::string dsv41_head_path(const std::string &shares, uint32_t place) {
    return dsv41_head_directory(shares) + "/" + dsv41_head_name(place);
}

std::string dsv41_markov_head_path(const std::string &shares, uint32_t place) {
    return dsv41_markov_directory(shares) + "/" + dsv41_markov_head_name(place);
}

// The files a chip's laid slots of layer slot `layer` read: their experts' chips' experts' files.
std::set<std::string> dsv41_laid_paths(const std::string &shares, const Dsv41Lay &lay, uint32_t chip, uint32_t layer) {
    std::set<std::string> paths;
    for (const uint32_t e : dsv41_laid_slots(lay, chip, layer)) {
        const uint32_t expert = dsv41_slot_expert(lay.places, layer, chip * TT_DSV41_CHIP_EXPERTS + e);
        paths.insert(dsv41_experts_path(shares, layer, expert / TT_DSV41_CHIP_EXPERTS));
    }
    return paths;
}

// The pieces' share files into `files`, by path, as their sets' manifests have them.
void dsv41_piece_files(const std::vector<Dsv41Piece> &pieces, std::map<std::string, Dsv41ShareFile> &files) {
    for (const Dsv41Piece &piece : pieces) {
        const std::string path = piece.directory + "/" + piece.file;
        if (!files.contains(path)) {
            files[path] = dsv41_manifest_file(dsv41_read_set(piece.directory, piece.files), piece.file);
        }
    }
}

// Every share file the loads read, by path, as its set's manifest has it: a re-placement's are its changed slots'
// experts' files alone.
std::map<std::string, Dsv41ShareFile> dsv41_load_files(const std::string &shares,
                                                       const std::vector<Dsv41ChipLoad> &loads, const Dsv41Lay &lay) {
    std::map<std::string, Dsv41ShareFile> files;
    for (size_t at = 0; at < dsv41_dram_layers * loads.size(); ++at) {
        const uint32_t layer = uint32_t(at / loads.size());
        const Dsv41Placement &p = loads[at % loads.size()].p;
        const std::vector<Dsv41ShareFile> manifest = dsv41_read_manifest(shares, layer);
        std::set<std::string> paths = dsv41_laid_paths(shares, lay, p.chip, layer);
        if (!lay.replaces) {
            paths.insert(dsv41_sections_path(shares, layer, p.place));
        }
        for (const std::string &path : paths) {
            files[path] = dsv41_manifest_file(manifest, path);
        }
    }
    if (lay.replaces) {
        return files;
    }
    // A chip with the drafter reads each stage's layer slot's experts' file of the chip and sections' of its place.
    for (size_t at = 0; at < TT_DSV41_DRAFT_STAGES * loads.size(); ++at) {
        const uint32_t layer = dsv41_dram_layers + uint32_t(at / loads.size());
        const Dsv41ChipLoad &load = loads[at % loads.size()];
        if (!load.rings) {
            continue;
        }
        const std::vector<Dsv41ShareFile> manifest = dsv41_read_manifest(shares, layer);
        for (const std::string &path :
             {dsv41_experts_path(shares, layer, load.p.chip), dsv41_sections_path(shares, layer, load.p.place)}) {
            files[path] = dsv41_manifest_file(manifest, path);
        }
    }
    for (const Dsv41ChipLoad &load : loads) {
        dsv41_piece_files(load.pieces, files);
        files[dsv41_head_path(shares, load.p.place)] = dsv41_manifest_file(
            dsv41_read_set(dsv41_head_directory(shares), TT_DSV41_BLOCK_CHIPS), dsv41_head_name(load.p.place));
        if (load.rings) {
            files[dsv41_markov_head_path(shares, load.p.place)] =
                dsv41_manifest_file(dsv41_read_set(dsv41_markov_directory(shares), dsv41_markov_set_files),
                                    dsv41_markov_head_name(load.p.place));
        }
    }
    return files;
}

// Everything a chip's load writes, from its files held by path: its table pieces and its share of the head, then
// its 40 layers by its plan, a slot's strips its expert's; a re-placement's are its changed slots' strips alone.
std::vector<Dsv41Extent> dsv41_chip_extents(const std::string &shares, const Dsv41ChipLoad &load,
                                            const std::map<std::string, Dsv41Held> &held, const Dsv41Lay &lay) {
    std::vector<Dsv41Extent> extents;
    const auto append = [&](const std::vector<Dsv41Extent> &more) {
        extents.insert(extents.end(), more.begin(), more.end());
    };
    if (!lay.replaces) {
        append(dsv41_piece_extents(held, load.pieces));
        append(dsv41_head_extents(load.p, load.head_table, held.at(dsv41_head_path(shares, load.p.place))));
    }
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        append(dsv41_slots_extents(load.p, layer, lay, [&](uint32_t chip) -> const Dsv41Held & {
            return held.at(dsv41_experts_path(shares, layer, chip));
        }));
        if (!lay.replaces) {
            append(dsv41_sections_extents(
                load.p, layer, held.at(dsv41_sections_path(shares, dsv41_dram_slot_attention(layer), load.p.place))));
        }
    }
    // The drafter: each stage's own experts and its slot's sections (its attention's stage's), its share of the
    // Markov head, then the signature after the ring matrices, whose parts are among the pieces.
    for (uint32_t stage = 0; load.rings && stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        const uint32_t layer = dsv41_dram_layers + stage;
        append(dsv41_stage_experts_extents(load.p, stage, held.at(dsv41_experts_path(shares, layer, load.p.chip))));
        append(dsv41_sections_extents(
            load.p, layer, held.at(dsv41_sections_path(shares, dsv41_dram_slot_attention(layer), load.p.place))));
    }
    if (load.rings) {
        append(
            dsv41_markov_head_extents(load.p, load.head_table, held.at(dsv41_markov_head_path(shares, load.p.place))));
        extents.push_back({(const uint8_t *)load.rings->data(), sizeof(*load.rings),
                           TT_DSV41_RINGS_W_PARTS % dsv41_dram_channels, dsv41_rings_w_dram(TT_DSV41_RINGS_W_PARTS)});
    }
    for (const Dsv41Signature &signature : load.engram) {
        extents.push_back(
            {(const uint8_t *)signature.words.data(), sizeof(signature.words), signature.channel, signature.addr});
    }
    dsv41_require_apart(extents);
    return extents;
}

// `samples` runs of up to 4 KB of a chip's extents, each from a line drawn evenly over the extents' bytes.
std::vector<Dsv41Extent> dsv41_sample_extents(const std::vector<Dsv41Extent> &extents, uint32_t samples,
                                              uint32_t seed) {
    constexpr uint64_t line = 64;
    constexpr uint64_t run = 4096;
    std::vector<uint64_t> ends;
    for (const Dsv41Extent &e : extents) {
        ends.push_back((ends.empty() ? 0u : ends.back()) + e.bytes);
    }
    std::mt19937_64 rng(seed);
    std::vector<Dsv41Extent> picked;
    // A re-placement may change no slot of a chip.
    for (uint32_t i = 0; !extents.empty() && i < samples; ++i) {
        const uint64_t at = rng() % ends.back();
        const size_t k = size_t(std::upper_bound(ends.begin(), ends.end(), at) - ends.begin());
        const Dsv41Extent &e = extents[k];
        const uint64_t offset = (at - (ends[k] - e.bytes)) / line * line;
        picked.push_back({e.data + offset, std::min(run, e.bytes - offset), e.channel, e.addr + offset});
    }
    return picked;
}

// What one thread of a reload's phase takes: a chip's extents, or a stripe of one of its channels'.
struct Dsv41Unit {
    size_t chip;
    std::vector<Dsv41Extent> extents;
};

// A unit a chip, or with `stripes` that many a channel, the channel's extents dealt to them in turn in runs of up
// to 1 MB, so the stripes weigh the same.
std::vector<Dsv41Unit> dsv41_units(const std::vector<std::vector<Dsv41Extent>> &chips, uint32_t stripes) {
    constexpr uint64_t run = 1u << 20;
    const size_t deal = std::max(stripes, 1u);
    std::vector<Dsv41Unit> units;
    for (size_t at = 0; at < chips.size() * dsv41_dram_channels; ++at) {
        const size_t chip = at / dsv41_dram_channels;
        if (stripes != 0u || at % dsv41_dram_channels == 0u) {
            units.resize(units.size() + deal, {chip, {}});
        }
        size_t dealt = 0;
        for (const Dsv41Extent &e : chips[chip]) {
            for (uint64_t done = 0; e.channel == at % dsv41_dram_channels && done < e.bytes; done += run) {
                units[units.size() - deal + dealt++ % deal].extents.push_back(
                    {e.data + done, std::min(run, e.bytes - done), e.channel, e.addr + done, e.passing});
            }
        }
    }
    return units;
}

// A reload's phase, timed: `run` returns its bytes.
template<typename F> void dsv41_phase(const char *what, const F &run) {
    const auto begin = std::chrono::steady_clock::now();
    const uint64_t bytes = run();
    const double seconds = dsv41_load_since(begin);
    std::printf("%s: %.1f MB in %.3f s, %.3f GB/s\n", what, double(bytes) / 1e6, seconds,
                double(bytes) / seconds / 1e9);
}

// How a load's phases run (dsv41_run_load): whether its chips are written, over how many threads and stripes a
// channel, whether its files are hashed, and the read-back asked for (mark, full, or the samples a chip).
struct Dsv41LoadPhases {
    bool write;
    uint32_t threads;
    uint32_t stripes;
    bool hash;
    std::string verify;
};

// A chip of a load as its phases take it: its members' ranges, the mark of a chip that holds the load, its DRAM.
struct Dsv41LoadChip {
    uint32_t chip;
    std::vector<Dsv41MemberRange> ranges;
    Dsv41ResidentMark mark;
    Dsv41Dram dram;
};

// A load as its phases take it: its chips, every share file its extents read, by path, as its set's manifest has it,
// how each is held, and what chip `at` of them writes from the files held by path, each byte once.
struct Dsv41LoadPlan {
    std::vector<Dsv41LoadChip> chips;
    std::function<std::map<std::string, Dsv41ShareFile>()> files;
    std::function<Dsv41Hold(const std::string &path)> how;
    std::function<std::vector<Dsv41Extent>(size_t at, const std::map<std::string, Dsv41Held> &held)> extents;
};

// `fn` on each unit of the chips' extents over the phases' threads. Returns the extents' bytes.
template<typename F>
uint64_t dsv41_over_units(const Dsv41LoadPhases &phases, const std::vector<std::vector<Dsv41Extent>> &chips,
                          const F &fn) {
    const std::vector<Dsv41Unit> units = dsv41_units(chips, phases.stripes);
    host_threads(phases.threads, units.size(), [&](size_t u) { fn(units[u].chip, units[u].extents); });
    uint64_t bytes = 0;
    for (const Dsv41Unit &unit : units) {
        for (const Dsv41Extent &e : unit.extents) {
            bytes += e.bytes;
        }
    }
    return bytes;
}

void dsv41_run_load(const Dsv41LoadPhases &phases, const Dsv41LoadPlan &plan);

// The farm's chips of a low-latency Galaxy laid their Engram buckets or checked (dsv41-load --reload --engram under
// --levers, --chips from the block's on): each chip's buckets' rows by its grid place, as a load with Engram lays a
// block's chip's, the release's signature after each cleared first and written last. The chip's own mark, its
// slices', is cleared and written back around them (dsv41_run_load), so a lay that does not end leaves a chip no
// launch takes.
static void dsv41_reload_farm_buckets(TtFirmwareRuntime &runtime, const Dsv41ReloadAsk &ask) {
    if (!ask.engram || ask.replaces || ask.drafter) {
        throw std::runtime_error("dsv41 load: a low-latency launch's farm chips (--levers, --chips from " +
                                 std::to_string(TT_DSV41_BLOCK_CHIPS) +
                                 " on) are laid their Engram buckets alone: with --engram, without --drafter and "
                                 "--replaces");
    }
    const std::vector<Dsv41ChipPlace> places = dsv41_saved_places(runtime, ask.places);
    std::vector<std::vector<Dsv41Piece>> pieces;
    std::vector<std::vector<Dsv41EngramTable>> tables;
    Dsv41LoadPlan plan;
    for (uint32_t chip = ask.first; chip < ask.first + ask.chips; ++chip) {
        pieces.push_back(dsv41_engram_place_pieces(ask.shares, places[chip].place));
        tables.push_back(dsv41_engram_bucket_tables(ask.shares, places[chip].place));
        const Dsv41Dram dram = dsv41_channel_dram(runtime.api, chip);
        plan.chips.push_back({chip, {}, dsv41_read_mark(dram), dram});
    }
    plan.files = [&] {
        std::map<std::string, Dsv41ShareFile> files;
        for (const std::vector<Dsv41Piece> &chip : pieces) {
            dsv41_piece_files(chip, files);
        }
        return files;
    };
    plan.how = [&](const std::string &path) { return dsv41_load_hold(ask.shares, path, false); };
    plan.extents = [&](size_t at, const std::map<std::string, Dsv41Held> &held) {
        return dsv41_piece_extents(held, pieces[at]);
    };
    const auto sign = [&](bool held) {
        for (size_t at = 0; at < plan.chips.size(); ++at) {
            for (const Dsv41Signature &signature : dsv41_table_signatures(tables[at])) {
                const std::array<uint32_t, 16> words = held ? signature.words : std::array<uint32_t, 16>{};
                plan.chips[at].dram.write(signature.channel, signature.addr, (const uint8_t *)words.data(),
                                          sizeof(words));
            }
        }
    };
    std::printf("the farm's chips %u to %u: each chip's Engram buckets by its place, under the chip's own mark\n",
                ask.first, ask.first + ask.chips - 1u);
    if (ask.write) {
        sign(false);
    }
    dsv41_run_load({ask.write, ask.threads, ask.stripes, ask.hash, ask.verify}, plan);
    if (ask.write) {
        sign(true);
    }
    for (size_t at = 0; at < plan.chips.size(); ++at) {
        dsv41_require_table_signatures("dsv41 load", plan.chips[at].dram, plan.chips[at].chip, tables[at]);
    }
    std::printf("%zu farm chips hold the load's signatures after their buckets\n", plan.chips.size());
}

// Chips of the Galaxy loaded whole or checked (dsv41_run_load): each chip's whole load by its plan, its place the
// saved table's, its strips laid by the ask's places of the experts.
void dsv41_reload(TtFirmwareRuntime &runtime, const Dsv41ReloadAsk &ask) {
    if (ask.chips == 0u || ask.first + ask.chips > runtime.chip_count || ask.threads == 0u) {
        throw std::runtime_error("dsv41 load: " + std::to_string(ask.chips) + " chips from " +
                                 std::to_string(ask.first) + " of " + std::to_string(runtime.chip_count) + " on " +
                                 std::to_string(ask.threads) + " threads");
    }
    // The farm's chips hold slices under their own mark (dsv41_farm_mark); a load lays their Engram buckets alone.
    if (dsv41_bench_farm() && ask.first >= TT_DSV41_BLOCK_CHIPS) {
        dsv41_reload_farm_buckets(runtime, ask);
        return;
    }
    if (dsv41_bench_farm() && ask.first + ask.chips > TT_DSV41_BLOCK_CHIPS) {
        throw std::runtime_error("dsv41 load: a low-latency launch's load (--levers) is block 0's, --chips within 0:" +
                                 std::to_string(TT_DSV41_BLOCK_CHIPS) + "; the farm's chips, --chips from " +
                                 std::to_string(TT_DSV41_BLOCK_CHIPS) +
                                 " on, hold their slices (dsv41-step-bench --farm-lay) and with --engram are laid "
                                 "their buckets");
    }
    std::vector<Dsv41ChipLoad> loads;
    std::vector<Dsv41Dram> drams;
    const std::vector<Dsv41ChipPlace> places = dsv41_saved_places(runtime, ask.places);
    const Dsv41Lay lay{ask.expert_places, ask.replaces ? &*ask.replaces : nullptr};
    if ((ask.drafter || ask.engram) && lay.replaces) {
        throw std::runtime_error("dsv41 load: --replaces lays the backbone's changed slots alone; a load with the "
                                 "drafter or Engram is reloaded whole (--engram, --drafter without --replaces)");
    }
    std::printf("experts' places %s%s%s; the head laid by table %u%s%s\n", ask.expert_places.name.c_str(),
                lay.replaces ? ", the changed slots' strips alone, in place of " : "",
                lay.replaces ? lay.replaces->name.c_str() : "", ask.head_table,
                ask.drafter ? "; with the drafter's stages and ring matrices" : "",
                ask.engram ? "; with Engram's tables, token map and projection" : "");
    for (uint32_t chip = ask.first; chip < ask.first + ask.chips; ++chip) {
        const uint32_t place = places[chip].place % TT_DSV41_BLOCK_CHIPS;
        const Dsv41MoePlan plan = plan_dsv41_moe(chip_workers(runtime.api, chip), ask.team);
        const Dsv41Placement p = dsv41_placement(chip, place, ask.users, plan);
        const std::optional<uint32_t> engram = ask.engram ? std::optional(uint32_t(places[chip].place)) : std::nullopt;
        loads.push_back({p,
                         dsv41_chip_pieces(ask.shares, p),
                         ask.head_table,
                         dsv41_whole_mark(ask.shares, chip, place, ask.users, plan, ask.head_table, ask.expert_places,
                                          ask.drafter, engram),
                         std::nullopt,
                         {}});
        if (ask.drafter) {
            const std::vector<Dsv41Piece> drafter = dsv41_drafter_pieces(ask.shares, place);
            loads.back().pieces.insert(loads.back().pieces.end(), drafter.begin(), drafter.end());
            loads.back().rings = dsv41_rings_release_signature(place, dsv41_rings_digest(ask.shares, place));
        }
        if (engram) {
            const std::vector<Dsv41Piece> tables = dsv41_engram_pieces(ask.shares, *engram);
            loads.back().pieces.insert(loads.back().pieces.end(), tables.begin(), tables.end());
            loads.back().engram = dsv41_engram_signatures(ask.shares, *engram);
        }
        drams.push_back(dsv41_channel_dram(runtime.api, chip));
        if (lay.replaces &&
            dsv41_read_mark(drams.back()) != dsv41_whole_mark(ask.shares, chip, place, ask.users, plan, ask.head_table,
                                                              *lay.replaces, false, std::nullopt)) {
            throw std::runtime_error("dsv41 load: chip " + std::to_string(chip) +
                                     " does not hold the mark of the load laid by the places to replace");
        }
    }
    Dsv41LoadPlan plan;
    for (size_t c = 0; c < loads.size(); ++c) {
        plan.chips.push_back({loads[c].p.chip, loads[c].p.ranges, loads[c].mark, drams[c]});
    }
    plan.files = [&] { return dsv41_load_files(ask.shares, loads, lay); };
    plan.how = [&](const std::string &path) { return dsv41_load_hold(ask.shares, path, lay.replaces); };
    plan.extents = [&](size_t at, const std::map<std::string, Dsv41Held> &held) {
        return dsv41_chip_extents(ask.shares, loads[at], held, lay);
    };
    dsv41_run_load({ask.write, ask.threads, ask.stripes, ask.hash, ask.verify}, plan);
}

// A load's chips loaded whole or checked, nothing launched, each phase timed apart: the files mapped (the bulk
// read), hashed when asked, written, the marks, and the read-back asked for. A chip's DRAM is written straight from
// its files' pages in the plan's order, its mark cleared first and written last. Accesses are not logged: a log line
// synced before each would be the time measured.
void dsv41_run_load(const Dsv41LoadPhases &phases, const Dsv41LoadPlan &plan) {
    const std::vector<Dsv41LoadChip> &chips = plan.chips;
    const bool marks_only = phases.verify == "mark";
    const uint32_t samples = marks_only || phases.verify == "full" ? 0u : dsv41_load_number(phases.verify.c_str());

    // The files are held only when something reads them.
    std::map<std::string, Dsv41Held> held;
    std::vector<std::vector<Dsv41Extent>> extents(chips.size());
    if (phases.write || phases.hash || !marks_only) {
        const std::map<std::string, Dsv41ShareFile> listed = plan.files();
        std::vector<std::string> paths;
        for (const auto &[path, file] : listed) {
            paths.push_back(path);
            held[path] = {};
        }
        // A file of another size than its manifest's is refused without a hash; its bytes are the hash's to check,
        // here when asked or by a pass before.
        const auto hold = [&](size_t i) {
            held.at(paths[i]) = dsv41_hold(paths[i], plan.how(paths[i]));
            if (held.at(paths[i]).bytes != listed.at(paths[i]).bytes) {
                throw std::runtime_error("dsv41 load: " + paths[i] + " is not its manifest's size");
            }
        };
        const auto all = [&] {
            return std::accumulate(held.begin(), held.end(), uint64_t(0),
                                   [](uint64_t bytes, const auto &file) { return bytes + file.second.bytes; });
        };
        const auto passing = [&] {
            return std::accumulate(held.begin(), held.end(), uint64_t(0), [&](uint64_t bytes, const auto &file) {
                return bytes + (plan.how(file.first) == Dsv41Hold::passing ? file.second.bytes : 0u);
            });
        };
        const bool faulted = std::any_of(paths.begin(), paths.end(),
                                         [&](const std::string &path) { return plan.how(path) == Dsv41Hold::faulted; });
        std::printf("%zu chips from %u, %zu files, %u threads\n", chips.size(), chips.front().chip, paths.size(),
                    phases.threads);
        dsv41_phase(faulted ? "files mapped and faulted in" : "files mapped", [&] {
            host_threads(phases.threads, paths.size(), hold);
            return all() - passing();
        });
        if (passing() != 0u) {
            std::printf("Engram's buckets: %.1f MB mapped, read when written or compared, out of the page cache "
                        "behind each run\n",
                        double(passing()) / 1e6);
        }
        const auto hash = [&](size_t i) {
            const Dsv41Held &file = held.at(paths[i]);
            Sha256 sha;
            sha.add(file.data.get(), file.bytes);
            if (sha.finish() != listed.at(paths[i]).digest) {
                throw std::runtime_error("dsv41 load: " + paths[i] + " is not its manifest's");
            }
        };
        if (phases.hash) {
            dsv41_phase("files hashed to their manifests'", [&] {
                host_threads(phases.threads, paths.size(), hash);
                return all();
            });
        }
        const auto laying = std::chrono::steady_clock::now();
        host_threads(phases.threads, chips.size(), [&](size_t c) { extents[c] = plan.extents(c, held); });
        std::printf("%zu extents on the first chip laid out by the chips' plans, each byte once, in %.3f s\n",
                    extents.front().size(), dsv41_load_since(laying));
    }

    if (phases.write) {
        for (const Dsv41LoadChip &chip : chips) {
            dsv41_write_mark(chip.dram, {});
        }
        dsv41_phase("written", [&] {
            return dsv41_over_units(phases, extents, [&](size_t chip, const std::vector<Dsv41Extent> &unit) {
                dsv41_write_extents(chips[chip].dram, unit);
            });
        });
        for (const Dsv41LoadChip &chip : chips) {
            dsv41_write_mark(chip.dram, chip.mark);
        }
    }

    // A farm chip's buckets take nothing of the weights region (dsv41_reload_farm_buckets).
    std::vector<std::array<Dsv41ChannelPrice, dsv41_dram_channels>> prices;
    for (const Dsv41LoadChip &chip : chips) {
        if (!chip.ranges.empty()) {
            prices.push_back(dsv41_price_channels(chip.ranges));
        }
    }
    if (!prices.empty()) {
        dsv41_print_least_spare(prices);
    }
    size_t marked = 0;
    for (const Dsv41LoadChip &chip : chips) {
        const bool holds = dsv41_read_mark(chip.dram) == chip.mark;
        marked += holds ? 1u : 0u;
        std::printf("chip %u: resident signature %s, %s\n", chip.chip, Sha256::hex(chip.mark.signature).c_str(),
                    holds ? "its mark holds" : "not marked");
    }
    if (marked != chips.size()) {
        throw std::runtime_error("dsv41 load: " + std::to_string(chips.size() - marked) + " of " +
                                 std::to_string(chips.size()) + " chips do not hold their load's mark");
    }
    if (marks_only) {
        return;
    }
    std::vector<std::vector<Dsv41Extent>> checks(chips.size());
    for (size_t c = 0; c < chips.size(); ++c) {
        checks[c] = phases.verify == "full" ? extents[c] : dsv41_sample_extents(extents[c], samples, chips[c].chip);
    }
    dsv41_phase("read back and compared with the files", [&] {
        return dsv41_over_units(phases, checks, [&](size_t chip, const std::vector<Dsv41Extent> &unit) {
            try {
                dsv41_require_extents(chips[chip].dram, unit);
            } catch (const std::runtime_error &differs) {
                throw std::runtime_error("chip " + std::to_string(chips[chip].chip) + ": " + differs.what());
            }
        });
    });
}

// --split's stripes a channel: at least one.
uint32_t dsv41_load_stripes(const char *text) {
    const uint32_t stripes = dsv41_load_number(text);
    if (stripes == 0u) {
        throw std::runtime_error("dsv41 load: --split takes chip or a channel's stripes, at least 1");
    }
    return stripes;
}

// Whether `text` is `yes`; throws unless it is `yes` or `no`.
bool dsv41_load_choice(const char *flag, const std::string &text, const char *yes, const char *no) {
    if (text != yes && text != no) {
        throw std::runtime_error(std::string("dsv41 load: ") + flag + " takes " + yes + " or " + no + ", not " + text);
    }
    return text == yes;
}

} // namespace

int dsv41_load_main(int argc, char **argv) {
    try {
        argc = dsv41_load_shape(argc, argv);
        const std::string mode = argc > 2 ? argv[2] : "";
        const std::string action = argc > 3 ? argv[3] : "";
        if (mode == "--test" && argc == 3) {
            dsv41_load_test();
            dsv41_load_test_decode_plan();
            dsv41_load_test_dot_plan();
            dsv41_load_test_fronts_plan();
            dsv41_load_test_order();
            dsv41_load_test_strips();
            dsv41_load_test_place();
            dsv41_load_test_placed();
            dsv41_load_test_head();
            dsv41_load_test_markov();
            dsv41_load_test_engram();
            dsv41_load_test_engram_sources();
            dsv41_load_test_holds();
            dsv41_load_test_sets();
            dsv41_load_test_places();
            dsv41_load_test_rings();
            dsv41_pf_load_test_copies();
            dsv41_pf_load_test_plan();
            dsv41_pf_compare_test();
            dsv41_pf_walk_test();
            dsv41_pf_state_test();
            dsv41_pf_o_hops_test();
            dsv41_image_parts_test();
            ep32_image_stands_test();
            return 0;
        }
        if (mode == "--tables" && argc == 6) {
            const uint32_t layer = dsv41_load_number(argv[5]);
            const std::string what = "layer " + std::to_string(layer) + "'s tables";
            dsv41_write_named_set(what.c_str(), dsv41_tables_directory(argv[4], layer),
                                  dsv41_table_files(dsv41_release_tables(SafetensorsSet(argv[3]), layer), layer));
            return 0;
        }
        if (mode == "--embedding" && argc == 5) {
            const auto embedding = std::make_shared<std::vector<uint16_t>>(
                dsv41_row_bf16_bits(SafetensorsSet(argv[3]), "embed.weight", {dsv41_dram_vocab, TT_DSV41_DIM}));
            dsv41_write_named_set("the embedding", dsv41_embedding_directory(argv[4]),
                                  dsv41_embedding_files(embedding, dsv41_dram_vocab));
            return 0;
        }
        if (mode == "--rope" && argc == 4) {
            dsv41_write_named_set("the RoPE tables", dsv41_rope_directory(argv[3]), dsv41_rope_files());
            return 0;
        }
        if (mode == "--engram-bucket" && argc == 8) {
            dsv41_write_engram_bucket(argv[3], argv[4], dsv41_load_number(argv[5]), dsv41_load_number(argv[6]),
                                      dsv41_load_number(argv[7]));
            return 0;
        }
        if (mode == "--engram-rows" && argc == 7) {
            dsv41_check_engram_row(argv[3], argv[4], dsv41_load_number(argv[5]), dsv41_load_number(argv[6]));
            return 0;
        }
        if (mode == "--compress" && argc == 5) {
            dsv41_write_named_set("the compressors' wk and norms", dsv41_compress_directory(argv[4]),
                                  dsv41_compress_files(SafetensorsSet(argv[3])));
            return 0;
        }
        if (mode == "--engram-wkv" && argc == 5) {
            const SafetensorsSet checkpoint(argv[3]);
            const std::vector<Dsv41Weight> weights = dsv41_weights();
            dsv41_write_named_set("Engram's wkv and gate weights", dsv41_engram_wkv_directory(argv[4]),
                                  dsv41_engram_wkv_files(checkpoint, weights));
            return 0;
        }
        if (mode == "--engram-map" && argc == 5) {
            const auto map = std::make_shared<std::vector<uint32_t>>(dsv41_read_token_map(argv[3]));
            dsv41_write_named_set("Engram's token map", dsv41_engram_map_directory(argv[4]),
                                  dsv41_engram_map_files(map));
            return 0;
        }
        if (mode == "--head" && argc == 5) {
            const SafetensorsSet checkpoint(argv[3]);
            dsv41_write_named_set("the head's weights", dsv41_head_directory(argv[4]), dsv41_head_files(checkpoint));
            return 0;
        }
        if (mode == "--markov" && argc == 5) {
            dsv41_write_markov(argv[3], argv[4]);
            return 0;
        }
        if (mode == "--rings" && argc == 5) {
            dsv41_write_rings(argv[3], argv[4]);
            return 0;
        }
        if (mode == "--ring-matrix" && argc == 6) {
            dsv41_dump_ring_matrix(argv[3], dsv41_load_number(argv[4]), argv[5]);
            return 0;
        }
        const bool shares = dsv41_load_flags(argc, argv, 3, {"--team", "--users", "--shares"});
        if (mode == "--dry" && (shares || dsv41_load_flags(argc, argv, 3, {"--team", "--users"}))) {
            dsv41_load_dry(dsv41_load_number(argv[4]), dsv41_load_number(argv[6]), shares ? argv[8] : nullptr);
            return 0;
        }
        if (mode == "--device" && (action == "--write" || action == "--verify") &&
            dsv41_load_flags(argc, argv, 4, {"--chip", "--team", "--users", "--shares", "--layer", "--log"})) {
            dsv41_load_device({action == "--write" ? Dsv41LoadAsk::write : Dsv41LoadAsk::verify, false,
                               dsv41_load_number(argv[5]), dsv41_load_number(argv[7]), dsv41_load_number(argv[9]),
                               argv[11], dsv41_load_number(argv[13]), "", argv[15]});
            return 0;
        }
        const std::map<std::string, Dsv41LoadAsk::Action> tables = {{"--write-tables", Dsv41LoadAsk::write},
                                                                    {"--verify-tables", Dsv41LoadAsk::verify},
                                                                    {"--probe-tables", Dsv41LoadAsk::probe}};
        if (mode == "--device" && tables.contains(action) &&
            dsv41_load_flags(argc, argv, 4, {"--chip", "--team", "--users", "--shares", "--set", "--log"})) {
            dsv41_load_device({tables.at(action), true, dsv41_load_number(argv[5]), dsv41_load_number(argv[7]),
                               dsv41_load_number(argv[9]), argv[11], 0, argv[13], argv[15]});
            return 0;
        }
        if (mode == "--device" && dsv41_load_flags(argc, argv, 3, {"--save-places"})) {
            dsv41_on_galaxy([&](TtFirmwareRuntime &runtime) { dsv41_save_places(runtime, argv[4]); });
            return 0;
        }
        if (mode == "--device" && dsv41_load_flags(argc, argv, 3, {"--retrain", "--places"})) {
            const uint32_t chip = dsv41_load_number(argv[4]);
            dsv41_on_galaxy([&](TtFirmwareRuntime &runtime) { dsv41_retrain(runtime, argv[6], chip); });
            return 0;
        }
        std::vector<const char *> reload = {"--chips",   "--places", "--team", "--users",  "--shares",
                                            "--threads", "--split",  "--hash", "--verify", "--head-table"};
        // A last --drafter, with any of a reload's forms: the load holds the drafter too. Before it, or last,
        // --engram: the load holds Engram's tables.
        const bool drafter = argc > 4 && std::string(argv[argc - 1]) == "--drafter";
        const int tables_args = argc - (drafter ? 1 : 0);
        const bool engram = tables_args > 4 && std::string(argv[tables_args - 1]) == "--engram";
        const int reload_args = tables_args - (engram ? 1 : 0);
        const bool whole = dsv41_load_flags(reload_args, argv, 4, reload);
        reload.push_back("--expert-places");
        const bool placed = dsv41_load_flags(reload_args, argv, 4, reload);
        reload.push_back("--replaces");
        const bool replaced = action == "--reload" && dsv41_load_flags(reload_args, argv, 4, reload);
        if (mode == "--device" && (action == "--reload" || action == "--resident") && (whole || placed || replaced)) {
            const auto places = [](const std::string &table) {
                return table == "none" ? Dsv41Places{} : dsv41_read_places(table);
            };
            const std::string chips = argv[5];
            const size_t colon = chips.find(':');
            if (colon == std::string::npos) {
                throw std::runtime_error("dsv41 load: --chips takes FIRST:COUNT, not " + chips);
            }
            const Dsv41ReloadAsk ask = {action == "--reload",
                                        dsv41_load_number(chips.substr(0, colon).c_str()),
                                        dsv41_load_number(chips.substr(colon + 1u).c_str()),
                                        argv[7],
                                        dsv41_load_number(argv[9]),
                                        dsv41_load_number(argv[11]),
                                        argv[13],
                                        dsv41_load_number(argv[15]),
                                        std::string(argv[17]) == "chip" ? 0u : dsv41_load_stripes(argv[17]),
                                        dsv41_load_choice("--hash", argv[19], "files", "none"),
                                        argv[21],
                                        dsv41_load_number(argv[23]),
                                        whole ? Dsv41Places{} : places(argv[25]),
                                        replaced ? std::optional(places(argv[27])) : std::nullopt,
                                        drafter,
                                        engram};
            dsv41_on_galaxy([&](TtFirmwareRuntime &runtime) { dsv41_reload(runtime, ask); });
            return 0;
        }
        std::fprintf(stderr, "usage: tt-lab dsv41-load --test\n"
                             "       tt-lab dsv41-load --dry --team MEMBERS --users USERS_A_CHIP [--shares DIR]\n"
                             "       tt-lab dsv41-load --tables CHECKPOINT DIR LAYER | --embedding CHECKPOINT DIR | "
                             "--rope DIR | --compress CHECKPOINT DIR | --engram-wkv CHECKPOINT DIR | "
                             "--engram-map TOKEN_MAP DIR | "
                             "--head CHECKPOINT DIR | --markov CHECKPOINT DIR | --rings CHECKPOINT DIR | "
                             "--ring-matrix CHECKPOINT STAGE OUT.f32\n"
                             "       tt-lab dsv41-load --device (--write | --verify) --chip CHIP --team MEMBERS "
                             "--users USERS_A_CHIP --shares DIR --layer LAYER --log FILE\n"
                             "       tt-lab dsv41-load --device (--write-tables | --verify-tables | --probe-tables) "
                             "--chip CHIP --team MEMBERS --users USERS_A_CHIP --shares DIR "
                             "--set (embedding | plain | yarn | tables | compress | all) --log FILE\n"
                             "       tt-lab dsv41-load --device --save-places FILE\n"
                             "       tt-lab dsv41-load --device --retrain CHIP --places FILE\n"
                             "       tt-lab dsv41-load --device (--reload | --resident) --chips FIRST:COUNT "
                             "--places FILE --team MEMBERS --users USERS_A_CHIP --shares DIR --threads THREADS "
                             "--split (chip | STRIPES_A_CHANNEL) --hash (files | none) "
                             "--verify (mark | full | SAMPLES) --head-table TABLE [--expert-places (none | TABLE) "
                             "[--replaces (none | TABLE)]] [--engram] [--drafter]\n"
                             "--tables' LAYER 40 to 42 are the drafter's stages, mtp.0 to mtp.2.\n"
                             "A last --levers N --homes H after --dry's, --save-places' or a reload's words: the "
                             "load of a low-latency launch's block (dsv41-step-bench --no-experts --levers N --homes "
                             "H), the Galaxy opened in the farm's order.\n");
        return 2;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

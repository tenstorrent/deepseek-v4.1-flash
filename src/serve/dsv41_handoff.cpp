// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_handoff.h"

#include "common/sha256.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <nmmintrin.h>
#define DSV41_CRC32C_TARGET __attribute__((target("sse4.2")))
#elif defined(__aarch64__) && defined(__APPLE__)
#include <arm_acle.h>
#include <sys/sysctl.h>
#ifdef __clang__
#define DSV41_CRC32C_TARGET __attribute__((target("crc")))
#else
#define DSV41_CRC32C_TARGET __attribute__((target("+crc")))
#endif
#endif

// The wire is little-endian, and the ids and the CRC's words are taken from it as they lie.
static_assert(std::endian::native == std::endian::little);

namespace {

using Error = Dsv41HandoffError;
using PartKind = Dsv41HandoffPartKind;

// CRC-32C.

struct CrcTable {
    uint32_t at[8][256];
};

// Slicing by 8: at[k][b] is the CRC of byte b followed by k zero bytes.
constexpr CrcTable make_crc_table() {
    CrcTable table{};
    for (uint32_t byte = 0; byte < 256; ++byte) {
        uint32_t crc = byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1u) != 0 ? (crc >> 1) ^ 0x82f63b78u : crc >> 1;
        }
        table.at[0][byte] = crc;
    }
    for (uint32_t byte = 0; byte < 256; ++byte) {
        for (size_t k = 1; k < 8; ++k) {
            const uint32_t before = table.at[k - 1][byte];
            table.at[k][byte] = (before >> 8) ^ table.at[0][before & 255u];
        }
    }
    return table;
}

constexpr CrcTable crc_table = make_crc_table();

#if defined(__x86_64__)
DSV41_CRC32C_TARGET uint32_t crc_word(uint32_t crc, uint64_t word) {
    return uint32_t(_mm_crc32_u64(crc, word));
}
DSV41_CRC32C_TARGET uint32_t crc_byte(uint32_t crc, unsigned char byte) {
    return _mm_crc32_u8(crc, byte);
}
bool cpu_has_crc() {
    return __builtin_cpu_supports("sse4.2") != 0;
}
#elif defined(__aarch64__) && defined(__APPLE__)
DSV41_CRC32C_TARGET uint32_t crc_word(uint32_t crc, uint64_t word) {
    return __crc32cd(crc, word);
}
DSV41_CRC32C_TARGET uint32_t crc_byte(uint32_t crc, unsigned char byte) {
    return __crc32cb(crc, byte);
}
bool cpu_has_crc() {
    int has = 0;
    size_t size = sizeof(has);
    return sysctlbyname("hw.optional.armv8_crc32", &has, &size, nullptr, 0) == 0 && has != 0;
}
#endif

#ifdef DSV41_CRC32C_TARGET
DSV41_CRC32C_TARGET uint32_t crc_by_instruction(uint32_t crc, const unsigned char *bytes, size_t size) {
    crc = ~crc;
    for (; size >= 8; bytes += 8, size -= 8) {
        uint64_t word;
        std::memcpy(&word, bytes, 8);
        crc = crc_word(crc, word);
    }
    for (; size != 0; ++bytes, --size) {
        crc = crc_byte(crc, *bytes);
    }
    return ~crc;
}
#else
// No instruction path is built for this CPU: the table is the only one.
bool cpu_has_crc() {
    return false;
}
uint32_t crc_by_instruction(uint32_t, const unsigned char *, size_t) {
    throw std::logic_error("dsv41_crc32c_by_instruction: no CRC-32C instruction path for this CPU");
}
#endif

// Little-endian fields.

void put16(unsigned char *at, uint16_t value) {
    at[0] = (unsigned char)value;
    at[1] = (unsigned char)(value >> 8);
}

void put32(unsigned char *at, uint32_t value) {
    put16(at, uint16_t(value));
    put16(at + 2, uint16_t(value >> 16));
}

void put64(unsigned char *at, uint64_t value) {
    put32(at, uint32_t(value));
    put32(at + 4, uint32_t(value >> 32));
}

uint16_t get16(const unsigned char *at) {
    return uint16_t(at[0] | at[1] << 8);
}

uint32_t get32(const unsigned char *at) {
    return uint32_t(get16(at)) | uint32_t(get16(at + 2)) << 16;
}

uint64_t get64(const unsigned char *at) {
    return uint64_t(get32(at)) | uint64_t(get32(at + 4)) << 32;
}

void put_float(unsigned char *at, float value) {
    put32(at, std::bit_cast<uint32_t>(value));
}

float get_float(const unsigned char *at) {
    return std::bit_cast<float>(get32(at));
}

constexpr unsigned char frame_magic[4] = {'D', 'S', '4', '1'};
// The header's bytes its own CRC covers.
constexpr size_t header_checked = 28;

// The record's fields on the wire.
constexpr size_t record_key = 0, record_ids_hash = 32, record_positions = 64, record_cached = 68, record_kv = 72,
                 record_index = 104, record_ring_layers = 360, record_drafter_rings = 364, record_ring_lay = 368,
                 record_parity = 372, record_temperature = 376, record_top_p = 380, record_top_k = 384,
                 record_presence = 388, record_frequency = 392, record_max_tokens = 396, record_seed = 400,
                 record_stops = 408, record_stop_count = 424, record_effort = 428, record_thinking = 432,
                 record_format = 433, record_tool_choice = 434, record_serial = 435, record_views = 436,
                 record_grammar_hash = 448, record_parts = 480, record_bytes = 484, record_base_hash = 492,
                 record_tail_rows = 524;
static_assert(record_bytes + 8 == record_base_hash &&
              record_base_hash + sizeof(Dsv41HandoffRecord::base_hash) == record_tail_rows &&
              record_tail_rows + 4 == dsv41_handoff_record_bytes &&
              record_index + 8 * dsv41_handoff_sources * dsv41_handoff_shards == record_ring_layers &&
              record_stops + 4 * dsv41_stop_tokens == record_stop_count && record_serial + 1 == record_views &&
              record_views + 4 * dsv41_handoff_views == record_grammar_hash &&
              record_grammar_hash + sizeof(Dsv41HandoffRecord::grammar_hash) == record_parts &&
              record_parts + 4 == record_bytes);

// A sampling's views in the order the record counts them.
constexpr std::string_view Dsv41Sampling::*view_fields[] = {&Dsv41Sampling::schema, &Dsv41Sampling::tool,
                                                            &Dsv41Sampling::tools};
static_assert(std::size(view_fields) == dsv41_handoff_views);

bool all_zero(const void *bytes, size_t size) {
    const unsigned char *at = (const unsigned char *)bytes;
    return std::all_of(at, at + size, [](unsigned char byte) { return byte == 0; });
}

// The three views' bytes together.
uint64_t views_bytes(const Dsv41HandoffRecord &record) {
    return std::accumulate(std::begin(record.view_bytes), std::end(record.view_bytes), uint64_t(0));
}

// A state's bytes of one kind, source and shard: `bytes` cut in units of `unit_bytes`, the last one short.
struct List {
    PartKind kind;
    uint8_t source, shard;
    uint64_t bytes, unit_bytes;
};

// The lists that are one a state: the rings, the drafter's, the pairs, the tail rows, the ids.
constexpr uint32_t single_lists = 5;

uint32_t list_count(const Dsv41HandoffShape &shape) {
    return shape.sources * (1 + shape.shards) + single_lists + uint32_t(dsv41_handoff_views);
}

List list_at(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape, uint32_t list) {
    if (list < shape.sources) {
        return {PartKind::main_kv, uint8_t(list), 0, record.kv_bytes[list], shape.page_bytes};
    }
    list -= shape.sources;
    if (list < shape.sources * shape.shards) {
        const uint32_t source = list / shape.shards, shard = list % shape.shards;
        return {PartKind::index_k, uint8_t(source), uint8_t(shard), record.index_bytes[source][shard],
                shape.index_page_bytes};
    }
    list -= shape.sources * shape.shards;
    const uint64_t ids_bytes = uint64_t(record.positions) * sizeof(int32_t);
    const List single[single_lists] = {
        {PartKind::window_ring, 0, 0, uint64_t(record.ring_layers) * shape.ring_bytes, shape.ring_bytes},
        {PartKind::drafter_ring, 0, 0, uint64_t(record.drafter_rings) * shape.ring_bytes, shape.ring_bytes},
        {PartKind::pending_pair, 0, 0, uint64_t(shape.pairs) * shape.pair_bytes, shape.pair_bytes},
        {PartKind::tail_rows, 0, 0, uint64_t(record.tail_rows) * dsv41_handoff_tail_row_bytes,
         dsv41_handoff_tail_row_bytes},
        {PartKind::ids, 0, 0, ids_bytes, ids_bytes},
    };
    if (list < single_lists) {
        return single[list];
    }
    const uint32_t view = list - single_lists;
    return {PartKind::views, uint8_t(view), 0, record.view_bytes[view], record.view_bytes[view]};
}

// Whether a list of the record that the shape has no place for is empty.
bool outside_empty(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape) {
    bool empty = true;
    for (size_t source = 0; source < dsv41_handoff_sources; ++source) {
        empty = empty && (source < shape.sources || record.kv_bytes[source] == 0) &&
                (source < shape.pairs || record.pair_parity[source] == 0);
        for (size_t shard = 0; shard < dsv41_handoff_shards; ++shard) {
            empty =
                empty && ((source < shape.sources && shard < shape.shards) || record.index_bytes[source][shard] == 0);
        }
    }
    return empty;
}

// The sampling a record can carry: every value one of its type's, the tables' hash where every reply has a form, and
// the three views within the limit.
Error check_sampling(const Dsv41HandoffRecord &record, const Dsv41HandoffLimits &limits) {
    const Dsv41Sampling &sampling = record.sampling;
    const bool finite = std::isfinite(sampling.temperature) && std::isfinite(sampling.top_p) &&
                        std::isfinite(sampling.presence_penalty) && std::isfinite(sampling.frequency_penalty);
    if (!finite || sampling.stop_count > dsv41_stop_tokens || sampling.format > Dsv41Format::json_schema ||
        sampling.tool_choice > Dsv41ToolChoice::named) {
        return Error::record;
    }
    if (dsv41_sampling_formed(sampling) && all_zero(record.grammar_hash, sizeof(record.grammar_hash))) {
        return Error::record;
    }
    return views_bytes(record) > limits.views_bytes ? Error::views_bytes : Error::none;
}

} // namespace

uint32_t dsv41_crc32c_by_table(uint32_t crc, const void *bytes, size_t size) {
    const unsigned char *at = (const unsigned char *)bytes;
    crc = ~crc;
    for (; size >= 8; at += 8, size -= 8) {
        uint64_t word;
        std::memcpy(&word, at, 8);
        word ^= crc;
        crc = crc_table.at[7][word & 255u] ^ crc_table.at[6][word >> 8 & 255u] ^ crc_table.at[5][word >> 16 & 255u] ^
              crc_table.at[4][word >> 24 & 255u] ^ crc_table.at[3][word >> 32 & 255u] ^
              crc_table.at[2][word >> 40 & 255u] ^ crc_table.at[1][word >> 48 & 255u] ^ crc_table.at[0][word >> 56];
    }
    for (; size != 0; ++at, --size) {
        crc = (crc >> 8) ^ crc_table.at[0][(crc ^ *at) & 255u];
    }
    return ~crc;
}

bool dsv41_crc32c_has_instruction() {
    static const bool has = cpu_has_crc();
    return has;
}

uint32_t dsv41_crc32c_by_instruction(uint32_t crc, const void *bytes, size_t size) {
    if (!dsv41_crc32c_has_instruction()) {
        throw std::logic_error("dsv41_crc32c_by_instruction: this CPU has no CRC-32C instruction");
    }
    return crc_by_instruction(crc, (const unsigned char *)bytes, size);
}

uint32_t dsv41_crc32c(uint32_t crc, const void *bytes, size_t size) {
    return dsv41_crc32c_has_instruction() ? crc_by_instruction(crc, (const unsigned char *)bytes, size)
                                          : dsv41_crc32c_by_table(crc, bytes, size);
}

const char *dsv41_handoff_error_name(Dsv41HandoffError error) {
    constexpr const char *names[] = {
        "none",
        "magic",
        "header_crc",
        "version",
        "kind",
        "length",
        "payload_crc",
        "nonce",
        "number",
        "part",
        "end",
        "ids_hash",
        "grant",
        "ack",
        "reason",
        "role",
        "signature",
        "shape",
        "frame_bytes",
        "auth",
        "hello_deadline",
        "grant_deadline",
        "frame_deadline",
        "ack_deadline",
        "idle_deadline",
        "peer_closed",
        "closed",
        "zero_nonce",
        "record",
        "views_bytes",
        "units",
        "states",
        "positions",
        "state_bytes",
        "parts",
        "no_credit",
        "nonce_held",
        "no_room",
        "prefix_not_held",
        "grammar_hash",
        "grammar_full",
        "not_attached",
    };
    static_assert(std::size(names) == dsv41_handoff_errors);
    return size_t(error) < dsv41_handoff_errors ? names[size_t(error)] : "unknown";
}

void dsv41_handoff_header_put(const Dsv41HandoffHeader &header, unsigned char wire[dsv41_handoff_header_bytes]) {
    std::memcpy(wire, frame_magic, sizeof(frame_magic));
    put16(wire + 4, header.version);
    put16(wire + 6, uint16_t(header.kind));
    put64(wire + 8, header.nonce);
    put32(wire + 16, header.number);
    put32(wire + 20, header.length);
    put32(wire + 24, header.payload_crc);
    put32(wire + header_checked, dsv41_crc32c(0, wire, header_checked));
}

Dsv41HandoffError dsv41_handoff_header_get(const unsigned char wire[dsv41_handoff_header_bytes],
                                           Dsv41HandoffHeader &header) {
    if (std::memcmp(wire, frame_magic, sizeof(frame_magic)) != 0) {
        return Error::magic;
    }
    if (get32(wire + header_checked) != dsv41_crc32c(0, wire, header_checked)) {
        return Error::header_crc;
    }
    header = {get16(wire + 4), Dsv41HandoffKind(get16(wire + 6)), get64(wire + 8), get32(wire + 16), get32(wire + 20),
              get32(wire + 24)};
    return Error::none;
}

void dsv41_handoff_record_put(const Dsv41HandoffRecord &record, unsigned char wire[dsv41_handoff_record_bytes],
                              uint16_t version) {
    if (version == dsv41_handoff_base_version && record.tail_rows != 0u) {
        throw std::logic_error("dsv41-handoff: a version-3 record has no tail rows");
    }
    std::memcpy(wire + record_key, record.key.bytes, sizeof(record.key.bytes));
    std::memcpy(wire + record_ids_hash, record.ids_hash, sizeof(record.ids_hash));
    put32(wire + record_positions, record.positions);
    put32(wire + record_cached, record.cached);
    for (size_t source = 0; source < dsv41_handoff_sources; ++source) {
        put64(wire + record_kv + 8 * source, record.kv_bytes[source]);
        wire[record_parity + source] = record.pair_parity[source];
        for (size_t shard = 0; shard < dsv41_handoff_shards; ++shard) {
            put64(wire + record_index + 8 * (source * dsv41_handoff_shards + shard), record.index_bytes[source][shard]);
        }
    }
    put32(wire + record_ring_layers, record.ring_layers);
    put32(wire + record_drafter_rings, record.drafter_rings);
    put32(wire + record_ring_lay, uint32_t(record.ring_lay));
    const Dsv41Sampling &sampling = record.sampling;
    put_float(wire + record_temperature, sampling.temperature);
    put_float(wire + record_top_p, sampling.top_p);
    put32(wire + record_top_k, sampling.top_k);
    put_float(wire + record_presence, sampling.presence_penalty);
    put_float(wire + record_frequency, sampling.frequency_penalty);
    put32(wire + record_max_tokens, sampling.max_tokens);
    put64(wire + record_seed, sampling.seed);
    for (size_t stop = 0; stop < dsv41_stop_tokens; ++stop) {
        put32(wire + record_stops + 4 * stop, uint32_t(sampling.stop_tokens[stop]));
    }
    put32(wire + record_stop_count, sampling.stop_count);
    put32(wire + record_effort, uint32_t(sampling.reasoning_effort));
    wire[record_thinking] = sampling.thinking ? 1 : 0;
    wire[record_format] = (unsigned char)sampling.format;
    wire[record_tool_choice] = (unsigned char)sampling.tool_choice;
    wire[record_serial] = sampling.serial_calls ? 1 : 0;
    for (size_t view = 0; view < dsv41_handoff_views; ++view) {
        put32(wire + record_views + 4 * view, record.view_bytes[view]);
    }
    std::memcpy(wire + record_grammar_hash, record.grammar_hash, sizeof(record.grammar_hash));
    put32(wire + record_parts, record.parts);
    put64(wire + record_bytes, record.bytes);
    std::memcpy(wire + record_base_hash, record.base_hash, sizeof(record.base_hash));
    if (version != dsv41_handoff_base_version) {
        put32(wire + record_tail_rows, record.tail_rows);
    }
}

bool dsv41_handoff_record_get(const unsigned char wire[dsv41_handoff_record_bytes], Dsv41HandoffRecord &record,
                              uint16_t version) {
    if (wire[record_thinking] > 1 || wire[record_serial] > 1) {
        return false;
    }
    std::memcpy(record.key.bytes, wire + record_key, sizeof(record.key.bytes));
    std::memcpy(record.ids_hash, wire + record_ids_hash, sizeof(record.ids_hash));
    record.positions = get32(wire + record_positions);
    record.cached = get32(wire + record_cached);
    for (size_t source = 0; source < dsv41_handoff_sources; ++source) {
        record.kv_bytes[source] = get64(wire + record_kv + 8 * source);
        record.pair_parity[source] = wire[record_parity + source];
        for (size_t shard = 0; shard < dsv41_handoff_shards; ++shard) {
            record.index_bytes[source][shard] =
                get64(wire + record_index + 8 * (source * dsv41_handoff_shards + shard));
        }
    }
    record.ring_layers = get32(wire + record_ring_layers);
    record.drafter_rings = get32(wire + record_drafter_rings);
    record.ring_lay = Dsv41HandoffRingLay(get32(wire + record_ring_lay));
    Dsv41Sampling &sampling = record.sampling;
    sampling.temperature = get_float(wire + record_temperature);
    sampling.top_p = get_float(wire + record_top_p);
    sampling.top_k = get32(wire + record_top_k);
    sampling.presence_penalty = get_float(wire + record_presence);
    sampling.frequency_penalty = get_float(wire + record_frequency);
    sampling.max_tokens = get32(wire + record_max_tokens);
    sampling.seed = get64(wire + record_seed);
    for (size_t stop = 0; stop < dsv41_stop_tokens; ++stop) {
        sampling.stop_tokens[stop] = int32_t(get32(wire + record_stops + 4 * stop));
    }
    sampling.stop_count = get32(wire + record_stop_count);
    sampling.reasoning_effort = int32_t(get32(wire + record_effort));
    sampling.thinking = wire[record_thinking] != 0;
    sampling.format = Dsv41Format(wire[record_format]);
    sampling.schema = {};
    sampling.tool_choice = Dsv41ToolChoice(wire[record_tool_choice]);
    sampling.tool = {};
    sampling.serial_calls = wire[record_serial] != 0;
    sampling.tools = {};
    sampling.grammar = nullptr;
    for (size_t view = 0; view < dsv41_handoff_views; ++view) {
        record.view_bytes[view] = get32(wire + record_views + 4 * view);
    }
    std::memcpy(record.grammar_hash, wire + record_grammar_hash, sizeof(record.grammar_hash));
    record.parts = get32(wire + record_parts);
    record.bytes = get64(wire + record_bytes);
    std::memcpy(record.base_hash, wire + record_base_hash, sizeof(record.base_hash));
    record.tail_rows = version != dsv41_handoff_base_version ? get32(wire + record_tail_rows) : 0u;
    return true;
}

Dsv41HandoffSize dsv41_handoff_size(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape,
                                    uint32_t frame_bytes) {
    const auto frames = [&](uint64_t bytes) { return (bytes + frame_bytes - 1) / frame_bytes; };
    Dsv41HandoffSize size{};
    for (uint32_t at = 0; at < list_count(shape); ++at) {
        const List list = list_at(record, shape, at);
        if (list.bytes == 0) {
            continue;
        }
        const uint64_t whole = list.bytes / list.unit_bytes, rest = list.bytes % list.unit_bytes;
        size.parts += whole * frames(list.unit_bytes) + frames(rest);
        size.units += whole + (rest != 0 ? 1 : 0);
        size.bytes += list.bytes;
    }
    return size;
}

bool dsv41_handoff_next(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape, uint32_t frame_bytes,
                        Dsv41HandoffCursor &cursor, Dsv41HandoffPart &part) {
    for (; cursor.list < list_count(shape); ++cursor.list, cursor.done = 0) {
        const List list = list_at(record, shape, cursor.list);
        if (cursor.done == list.bytes) {
            continue;
        }
        const uint64_t offset = cursor.done % list.unit_bytes;
        const uint64_t left = std::min(list.unit_bytes - offset, list.bytes - cursor.done);
        part = {list.kind,        list.source,
                list.shard,       uint32_t(cursor.done / list.unit_bytes),
                uint32_t(offset), uint32_t(std::min<uint64_t>(left, frame_bytes)),
                cursor.unit};
        cursor.done += part.bytes;
        cursor.unit += part.bytes == left ? 1 : 0;
        return true;
    }
    return false;
}

Dsv41HandoffError dsv41_handoff_check(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape,
                                      const Dsv41HandoffLimits &limits, bool sized) {
    if (record.positions == 0 || record.cached > record.positions) {
        return Error::record;
    }
    if (record.positions > limits.positions) {
        return Error::positions;
    }
    const bool rings =
        record.ring_layers <= shape.layers &&
        (record.drafter_rings == 0 || record.drafter_rings == shape.drafter_rings) &&
        (record.ring_lay == Dsv41HandoffRingLay::staging || record.ring_lay == Dsv41HandoffRingLay::decode);
    const bool parity = std::all_of(std::begin(record.pair_parity), std::end(record.pair_parity),
                                    [](uint8_t value) { return value <= 1; });
    if (!rings || !parity || !outside_empty(record, shape) || record.tail_rows > dsv41_handoff_tail_rows) {
        return Error::record;
    }
    if (const Error sampling = check_sampling(record, limits); sampling != Error::none) {
        return sampling;
    }
    // No list is over the limit, so the lists' sum is far from 64 bits.
    for (uint32_t at = 0; at < list_count(shape); ++at) {
        if (list_at(record, shape, at).bytes > limits.state_bytes) {
            return Error::state_bytes;
        }
    }
    const Dsv41HandoffSize size = dsv41_handoff_size(record, shape, uint32_t(limits.frame_bytes));
    if (size.bytes > limits.state_bytes || size.parts > limits.parts) {
        return size.bytes > limits.state_bytes ? Error::state_bytes : Error::parts;
    }
    return sized && (record.parts != size.parts || record.bytes != size.bytes) ? Error::record : Error::none;
}

// The two ends.

namespace {

using Kind = Dsv41HandoffKind;
using Role = Dsv41HandoffRole;

constexpr size_t header_bytes = dsv41_handoff_header_bytes, name_bytes = dsv41_handoff_name_bytes;
// A signature, a challenge, an answer.
constexpr size_t sum_bytes = 32;
// HELLO's fields.
constexpr size_t hello_role = 2, hello_frame_bytes = 4, hello_signature = 8, hello_shape = 40, hello_challenge = 76;
constexpr uint32_t Dsv41HandoffShape::*shape_fields[] = {
    &Dsv41HandoffShape::sources,          &Dsv41HandoffShape::shards,     &Dsv41HandoffShape::layers,
    &Dsv41HandoffShape::drafter_rings,    &Dsv41HandoffShape::pairs,      &Dsv41HandoffShape::page_bytes,
    &Dsv41HandoffShape::index_page_bytes, &Dsv41HandoffShape::ring_bytes, &Dsv41HandoffShape::pair_bytes,
};
static_assert(hello_shape + 4 * std::size(shape_fields) == hello_challenge &&
              hello_challenge + sum_bytes == dsv41_handoff_hello_bytes);
constexpr size_t grant_bytes = 8, end_bytes = 16, code_bytes = 4;
constexpr uint64_t never = UINT64_MAX, ns_per_ms = 1000000;
// How long a receiver's pump waits at most before a room that was not free is asked of its target again.
constexpr uint64_t asked_ns = 5 * ns_per_ms;

// Overwrites a secret's bytes through a volatile pointer, which a compiler may not drop.
void wipe(void *bytes, size_t size) {
    volatile unsigned char *at = (volatile unsigned char *)bytes;
    for (size_t i = 0; i < size; ++i) {
        at[i] = 0;
    }
}

// Whether two answers are equal, in a time that does not tell where they differ.
bool same_sum(const unsigned char *a, const unsigned char *b) {
    unsigned char differs = 0;
    for (size_t i = 0; i < sum_bytes; ++i) {
        differs |= a[i] ^ b[i];
    }
    return differs == 0;
}

void sha256_of(const void *bytes, size_t size, unsigned char sum[sum_bytes]) {
    Sha256 sha;
    sha.add(bytes, size);
    Sha256::Digest digest = sha.finish();
    sha.wipe();
    std::copy(digest.begin(), digest.end(), sum);
    wipe(digest.data(), digest.size());
}

// HMAC's key as a block of the hash: the key, or its SHA-256 when it is longer than a block, then zeros.
struct MacKey {
    unsigned char block[64];
};

void mac_key(const unsigned char *key, size_t bytes, MacKey &made) {
    std::memset(made.block, 0, sizeof(made.block));
    if (bytes > sizeof(made.block)) {
        sha256_of(key, bytes, made.block);
        return;
    }
    std::copy_n(key, bytes, made.block);
}

void mac_of(const MacKey &key, const unsigned char *message, size_t bytes, unsigned char mac[sum_bytes]) {
    unsigned char pad[sizeof(key.block)], inner[sum_bytes];
    std::transform(key.block, key.block + sizeof(pad), pad, [](unsigned char b) { return (unsigned char)(b ^ 0x36); });
    Sha256 first;
    first.add(pad, sizeof(pad));
    first.add(message, bytes);
    Sha256::Digest digest = first.finish();
    first.wipe();
    std::copy(digest.begin(), digest.end(), inner);
    std::transform(key.block, key.block + sizeof(pad), pad, [](unsigned char b) { return (unsigned char)(b ^ 0x5c); });
    Sha256 second;
    second.add(pad, sizeof(pad));
    second.add(inner, sizeof(inner));
    digest = second.finish();
    second.wipe();
    std::copy(digest.begin(), digest.end(), mac);
    wipe(pad, sizeof(pad));
    wipe(inner, sizeof(inner));
    wipe(digest.data(), digest.size());
}

// What an end answers a challenge with: the HMAC of a tag, the challenge, the answerer's role and its signature.
void answer_of(const MacKey &key, const unsigned char *challenge, Role role, const unsigned char *signature,
               unsigned char answer[sum_bytes]) {
    static constexpr char tag[] = "tt-lab dsv41 handoff auth 1";
    unsigned char message[sizeof(tag) + sum_bytes + 2 + sum_bytes];
    std::memcpy(message, tag, sizeof(tag));
    std::memcpy(message + sizeof(tag), challenge, sum_bytes);
    put16(message + sizeof(tag) + sum_bytes, uint16_t(role));
    std::memcpy(message + sizeof(tag) + sum_bytes + 2, signature, sum_bytes);
    mac_of(key, message, sizeof(message), answer);
    wipe(message, sizeof(message));
}

// A part's kind as its version numbers it: version 3 has no tail_rows, so the ids and views are one lower.
unsigned char wire_kind(PartKind kind, uint16_t version) {
    if (version != dsv41_handoff_base_version || kind < PartKind::tail_rows) {
        return (unsigned char)kind;
    }
    if (kind == PartKind::tail_rows) {
        throw std::logic_error("dsv41-handoff: a version-3 state has no tail rows");
    }
    return (unsigned char)((unsigned char)kind - 1u);
}

void put_name(const Dsv41HandoffPart &part, unsigned char name[name_bytes], uint16_t version) {
    name[0] = wire_kind(part.kind, version);
    name[1] = part.source;
    name[2] = part.shard;
    name[3] = 0;
    put32(name + 4, part.index);
    put32(name + 8, part.offset);
    put32(name + 12, 0);
}

// Whether a payload of `length` bytes is its kind's.
bool length_fits(Kind kind, uint32_t length, size_t frame_bytes, uint16_t version) {
    switch (kind) {
        case Kind::hello:
            return length == dsv41_handoff_hello_bytes;
        case Kind::auth:
            return length == sum_bytes;
        case Kind::offer:
            return length == dsv41_handoff_record_bytes_of(version);
        case Kind::grant:
            return length == grant_bytes;
        case Kind::part:
            return length > name_bytes && length - name_bytes <= frame_bytes;
        case Kind::end:
            return length == end_bytes;
        case Kind::ack:
        case Kind::abort:
            return length == code_bytes;
        case Kind::release:
        case Kind::freed:
            return length == 0;
    }
    return false;
}

// The rules an end can be built on, or a refusal that names the first it cannot keep. The frames' cursor and count
// rest on these: a list of 2^40 B at most, no size of the shape 0, the record's sources and shards.
const Dsv41HandoffRules &checked(const Dsv41HandoffRules &rules) {
    const Dsv41HandoffLimits &limits = rules.limits;
    const Dsv41HandoffShape &shape = rules.shape;
    const struct {
        const char *name;
        uint64_t value, least, most;
    } bounds[] = {
        {"the limit states", limits.states, 1, 65536},
        {"the limit positions", limits.positions, 1, 1u << 28},
        {"the limit views_bytes", limits.views_bytes, 1, 1u << 30},
        {"the limit state_bytes", limits.state_bytes, 1, uint64_t(1) << 40},
        {"the limit frame_bytes", limits.frame_bytes, 1, UINT32_MAX - name_bytes},
        {"the limit parts", limits.parts, 1, 1u << 30},
        {"the limit credit_bytes", limits.credit_bytes, limits.state_bytes, uint64_t(1) << 48},
        {"the limit connect_ms", limits.connect_ms, 1, UINT32_MAX},
        {"the limit hello_ms", limits.hello_ms, 1, UINT32_MAX},
        {"the limit grant_ms", limits.grant_ms, 1, UINT32_MAX},
        {"the limit frame_ms", limits.frame_ms, 1, UINT32_MAX},
        {"the limit ack_ms", limits.ack_ms, 1, UINT32_MAX},
        {"the limit idle_ms", limits.idle_ms, 1, UINT32_MAX},
        {"the shape's sources", shape.sources, 1, dsv41_handoff_sources},
        {"the shape's shards", shape.shards, 1, dsv41_handoff_shards},
        {"the shape's pairs", shape.pairs, 0, shape.sources},
        {"the shape's page_bytes", shape.page_bytes, 1, UINT32_MAX},
        {"the shape's index_page_bytes", shape.index_page_bytes, 1, UINT32_MAX},
        {"the shape's ring_bytes", shape.ring_bytes, 1, UINT32_MAX},
        {"the shape's pair_bytes", shape.pair_bytes, 1, UINT32_MAX},
    };
    for (const auto &bound : bounds) {
        if (bound.value < bound.least || bound.value > bound.most) {
            throw std::invalid_argument(std::string("dsv41-handoff: ") + bound.name + " is not " +
                                        std::to_string(bound.least) + " to " + std::to_string(bound.most));
        }
    }
    if (!rules.secret || rules.secret_bytes < sum_bytes) {
        throw std::invalid_argument("dsv41-handoff: the secret is not 32 bytes at least");
    }
    return rules;
}

} // namespace

// A connection's frames in and out, HELLO and its answer, and the deadlines both ends keep.
struct Dsv41HandoffEnd::Core {
    Core(const Dsv41HandoffRules &given, Role role_, size_t in_payload, size_t scratch_payload);
    virtual ~Core();

    // What an end adds.
    virtual bool takes(Kind kind) const = 0;
    // Whether the answer to one more frame has a place to wait.
    virtual bool answers() const = 0;
    // A whole, checked frame after HELLO and its answer. An error closes.
    virtual Error frame(const Dsv41HandoffHeader &header, const unsigned char *payload) = 0;
    // Lays the end's next frame, or false.
    virtual bool next() = 0;
    // The frame next() laid is written.
    virtual void sent() = 0;
    virtual void closing(Error why) = 0;
    // The end's own deadline that has passed at `clock`, and its earliest.
    virtual Error overdue() const = 0;
    virtual uint64_t due_own() const = 0;
    // A tick of an open connection past its deadlines.
    virtual void ticked() = 0;
    virtual bool own_wiped() const = 0;

    void open(uint64_t now, const unsigned char *given);
    void close(Error why);
    void note(Error error);
    Dsv41HandoffRoom room();
    void filled(size_t bytes, uint64_t now);
    int pending(iovec pieces[2]);
    void wrote(size_t bytes, uint64_t now);
    void tick(uint64_t now);
    uint64_t due() const;
    bool wiped() const;

    Error read_head();
    Error whole();
    Error take_hello(const unsigned char *payload);
    Error take_answer(const unsigned char *payload);
    bool lay_next();
    uint32_t lay_frame(Kind kind, uint64_t nonce, uint32_t number, size_t payload, const unsigned char *more,
                       size_t more_size, uint16_t version = dsv41_handoff_base_version);
    unsigned char *out_payload() {
        return scratch.data() + header_bytes;
    }
    Role peer() const {
        return role == Role::sender ? Role::receiver : Role::sender;
    }

    const Dsv41HandoffLimits limits;
    const Dsv41HandoffShape shape;
    const Role role;
    const int log_fd;
    unsigned char signature[sum_bytes];
    MacKey key;
    Dsv41HandoffCounts counts{};

    bool closed = true;
    bool greeted = false; // The peer's HELLO is taken.
    bool ready = false;   // Its answer too.
    bool hello_laid = false, answer_laid = false;
    unsigned char challenge[sum_bytes] = {}; // This end's, until the peer's answer.
    unsigned char answer[sum_bytes] = {};    // To the peer's, until it is laid.
    uint64_t clock = 0, opened = 0;

    // The frame being read: `have` bytes of it. `dirty` bytes of the buffer are not wiped.
    std::vector<unsigned char> in;
    size_t have = 0, dirty = 0;
    Dsv41HandoffHeader header{};
    uint64_t frame_begun = 0;
    uint64_t last_frame = 0; // When the connection's last frame was whole.

    // The frame being written: `out_size` bytes of the scratch and then `span`, `out_done` of them taken.
    std::vector<unsigned char> scratch;
    size_t out_size = 0, out_done = 0, span_size = 0;
    const unsigned char *span = nullptr;
    bool out_own = false;                  // The end's next() laid it.
    uint64_t out_begun = 0, out_since = 0; // When it was laid, and when bytes of it were last taken.
};

using Core = Dsv41HandoffEnd::Core;

Core::Core(const Dsv41HandoffRules &given, Role role_, size_t in_payload, size_t scratch_payload)
    : limits(checked(given).limits), shape(given.shape), role(role_), log_fd(given.log_fd),
      in(header_bytes + in_payload), scratch(header_bytes + scratch_payload) {
    std::memcpy(signature, given.signature, sum_bytes);
    mac_key(given.secret, given.secret_bytes, key);
}

Core::~Core() {
    wipe(&key, sizeof(key));
    wipe(in.data(), in.size());
    wipe(scratch.data(), scratch.size());
    wipe(challenge, sizeof(challenge));
    wipe(answer, sizeof(answer));
}

void Core::open(uint64_t now, const unsigned char *given) {
    if (!closed) {
        throw std::logic_error("dsv41-handoff: open() on a connection that is open");
    }
    closed = greeted = ready = hello_laid = answer_laid = false;
    clock = opened = now;
    std::memcpy(challenge, given, sum_bytes);
    ++counts.opened;
}

void Core::close(Error why) {
    if (closed) {
        return;
    }
    closed = true;
    if (why != Error::none) {
        note(why);
    }
    closing(why);
    wipe(in.data(), dirty);
    wipe(scratch.data(), scratch.size());
    wipe(challenge, sizeof(challenge));
    wipe(answer, sizeof(answer));
    have = dirty = out_size = out_done = span_size = 0;
    span = nullptr;
    out_own = false;
}

void Core::note(Error error) {
    ++counts.events[size_t(error)];
    if (log_fd < 0) {
        return;
    }
    char line[96];
    const int size = std::snprintf(line, sizeof(line), "dsv41-handoff: %s: %s\n",
                                   role == Role::sender ? "sender" : "receiver", dsv41_handoff_error_name(error));
    ssize_t result = 0;
    do {
        result = write(log_fd, line, size_t(size));
    } while (result < 0 && errno == EINTR);
}

Dsv41HandoffRoom Core::room() {
    if (closed || (have == 0 && !answers())) {
        return {nullptr, 0};
    }
    const size_t whole_at = have < header_bytes ? header_bytes : header_bytes + header.length;
    return {in.data() + have, whole_at - have};
}

// A header is trusted only after its magic and CRC, and its length only after its kind's bound.
Error Core::read_head() {
    if (const Error error = dsv41_handoff_header_get(in.data(), header); error != Error::none) {
        return error;
    }
    if (header.version < dsv41_handoff_base_version || header.version > dsv41_handoff_version) {
        return Error::version;
    }
    const bool greeting = header.kind == Kind::hello || header.kind == Kind::auth;
    if (!takes(header.kind) || (ready && greeting) || (!greeted && header.kind != Kind::hello)) {
        return Error::kind;
    }
    if (greeted && !ready && header.kind != Kind::auth) {
        return Error::auth;
    }
    return length_fits(header.kind, header.length, limits.frame_bytes, header.version) ? Error::none : Error::length;
}

Error Core::take_hello(const unsigned char *payload) {
    if (header.nonce != 0 || header.number != 0) {
        return header.nonce != 0 ? Error::nonce : Error::number;
    }
    if (get16(payload) < dsv41_handoff_base_version || get16(payload) > dsv41_handoff_version) {
        return Error::version;
    }
    if (get16(payload + hello_role) != uint16_t(peer())) {
        return Error::role;
    }
    if (std::memcmp(payload + hello_signature, signature, sum_bytes) != 0) {
        return Error::signature;
    }
    for (size_t field = 0; field < std::size(shape_fields); ++field) {
        if (get32(payload + hello_shape + 4 * field) != shape.*shape_fields[field]) {
            return Error::shape;
        }
    }
    if (get32(payload + hello_frame_bytes) != limits.frame_bytes) {
        return Error::frame_bytes;
    }
    answer_of(key, payload + hello_challenge, role, signature, answer);
    greeted = true;
    return Error::none;
}

Error Core::take_answer(const unsigned char *payload) {
    if (header.nonce != 0 || header.number != 1) {
        return header.nonce != 0 ? Error::nonce : Error::number;
    }
    unsigned char expected[sum_bytes];
    answer_of(key, challenge, peer(), signature, expected);
    ready = same_sum(payload, expected);
    wipe(expected, sizeof(expected));
    wipe(challenge, sizeof(challenge));
    return ready ? Error::none : Error::auth;
}

Error Core::whole() {
    const unsigned char *payload = in.data() + header_bytes;
    if (dsv41_crc32c(0, payload, header.length) != header.payload_crc) {
        return Error::payload_crc;
    }
    ++counts.frames_in;
    if (header.kind == Kind::hello) {
        return take_hello(payload);
    }
    return header.kind == Kind::auth ? take_answer(payload) : frame(header, payload);
}

void Core::filled(size_t bytes, uint64_t now) {
    clock = now;
    if (closed || bytes == 0) {
        return;
    }
    if (bytes > room().size) {
        throw std::logic_error("dsv41-handoff: more bytes filled than there was room for");
    }
    frame_begun = have == 0 ? now : frame_begun;
    have += bytes;
    dirty = std::max(dirty, have);
    counts.bytes_in += bytes;
    Error error = have == header_bytes ? read_head() : Error::none;
    if (error == Error::none && (have < header_bytes || have < header_bytes + header.length)) {
        return;
    }
    error = error == Error::none ? whole() : error;
    have = 0;
    last_frame = now;
    if (error != Error::none) {
        close(error);
        return;
    }
    // A part's bytes lie in the buffer until the next frame covers them; any other frame is the last of something.
    if (header.kind != Kind::part) {
        wipe(in.data(), dirty);
        dirty = 0;
    }
}

uint32_t Core::lay_frame(Kind kind, uint64_t nonce, uint32_t number, size_t payload, const unsigned char *more,
                         size_t more_size, uint16_t version) {
    const uint32_t crc = dsv41_crc32c(dsv41_crc32c(0, out_payload(), payload), more, more_size);
    dsv41_handoff_header_put({version, kind, nonce, number, uint32_t(payload + more_size), crc},
                             scratch.data());
    out_size = header_bytes + payload;
    out_done = 0;
    span = more;
    span_size = more_size;
    out_begun = out_since = clock;
    return crc;
}

bool Core::lay_next() {
    if (!hello_laid) {
        unsigned char *payload = out_payload();
        put16(payload, dsv41_handoff_base_version);
        put16(payload + hello_role, uint16_t(role));
        put32(payload + hello_frame_bytes, uint32_t(limits.frame_bytes));
        std::memcpy(payload + hello_signature, signature, sum_bytes);
        for (size_t field = 0; field < std::size(shape_fields); ++field) {
            put32(payload + hello_shape + 4 * field, shape.*shape_fields[field]);
        }
        std::memcpy(payload + hello_challenge, challenge, sum_bytes);
        lay_frame(Kind::hello, 0, 0, dsv41_handoff_hello_bytes, nullptr, 0);
        hello_laid = true;
        return true;
    }
    if (greeted && !answer_laid) {
        std::memcpy(out_payload(), answer, sum_bytes);
        wipe(answer, sizeof(answer));
        lay_frame(Kind::auth, 0, 1, sum_bytes, nullptr, 0);
        answer_laid = true;
        return true;
    }
    out_own = ready && answer_laid && next();
    return out_own;
}

int Core::pending(iovec pieces[2]) {
    if (closed || (out_size == 0 && !lay_next())) {
        return 0;
    }
    int count = 0;
    if (out_done < out_size) {
        pieces[count++] = {scratch.data() + out_done, out_size - out_done};
    }
    const size_t span_done = out_done > out_size ? out_done - out_size : 0;
    if (span_done < span_size) {
        pieces[count++] = {(void *)(span + span_done), span_size - span_done};
    }
    return count;
}

void Core::wrote(size_t bytes, uint64_t now) {
    clock = now;
    if (closed || bytes == 0) {
        return;
    }
    if (bytes > out_size + span_size - out_done) {
        throw std::logic_error("dsv41-handoff: more bytes written than were pending");
    }
    out_done += bytes;
    out_since = now;
    counts.bytes_out += bytes;
    if (out_done < out_size + span_size) {
        return;
    }
    wipe(scratch.data(), out_size);
    out_size = out_done = span_size = 0;
    span = nullptr;
    ++counts.frames_out;
    if (out_own) {
        out_own = false;
        sent();
    }
}

void Core::tick(uint64_t now) {
    clock = now;
    if (closed) {
        return;
    }
    if (!ready && now - opened >= limits.hello_ms * ns_per_ms) {
        close(Error::hello_deadline);
        return;
    }
    if (have != 0 && now - frame_begun >= limits.frame_ms * ns_per_ms) {
        close(Error::frame_deadline);
        return;
    }
    if (const Error error = overdue(); error != Error::none) {
        close(error);
        return;
    }
    ticked();
}

uint64_t Core::due() const {
    if (closed) {
        return never;
    }
    const uint64_t hello = ready ? never : opened + limits.hello_ms * ns_per_ms;
    const uint64_t whole_by = have == 0 ? never : frame_begun + limits.frame_ms * ns_per_ms;
    return std::min({hello, whole_by, due_own()});
}

bool Core::wiped() const {
    return all_zero(in.data(), in.size()) && all_zero(scratch.data(), scratch.size()) &&
           all_zero(challenge, sizeof(challenge)) && all_zero(answer, sizeof(answer)) && own_wiped();
}

namespace {

// A state a sender has in flight, or its outcome until it is taken.
struct Sending {
    enum class Phase : uint8_t {
        free,
        offered,       // OFFER is to write.
        waiting_grant, // OFFER is written.
        granted,       // Its PARTs and END are to write.
        ending,        // END is laid.
        waiting_ack,   // END is written.
        releasing,     // RELEASE is to write.
        waiting_freed, // RELEASE is written: FREED comes when the room is free, by no deadline.
        done,
    };
    Phase phase = Phase::free;
    uint64_t nonce = 0;
    Dsv41HandoffRecord record{};
    const Dsv41HandoffSpan *units = nullptr;
    const int32_t *ids = nullptr;
    Dsv41HandoffCursor cursor;
    uint32_t next = 0, parts = 0, chain = 0; // The next frame's number; PART frames laid and the CRC over theirs.
    uint64_t bytes = 0;
    uint64_t deadline = never; // For GRANT, then for ACK.
    Error error = Error::none;

    bool in_flight() const {
        return phase != Phase::free && phase != Phase::done;
    }
};

// Whether a value read from a peer names a refusal of an offer, and of an attach.
bool refuses_offer(uint32_t code) {
    return code >= uint32_t(Error::record) && code <= uint32_t(Error::prefix_not_held);
}

bool refuses_attach(uint32_t code) {
    return code >= uint32_t(Error::prefix_not_held) && code <= uint32_t(Error::not_attached);
}

uint32_t chained(uint32_t chain, uint32_t payload_crc) {
    unsigned char bytes[4];
    put32(bytes, payload_crc);
    return dsv41_crc32c(chain, bytes, sizeof(bytes));
}

struct SenderCore final : Core {
    explicit SenderCore(const Dsv41HandoffRules &rules)
        : Core(rules, Role::sender, dsv41_handoff_hello_bytes, dsv41_handoff_record_bytes), slots(limits.states) {}

    bool takes(Kind kind) const override {
        return kind == Kind::hello || kind == Kind::auth || kind == Kind::grant || kind == Kind::ack ||
               kind == Kind::abort || kind == Kind::freed;
    }
    bool answers() const override {
        return true;
    }

    Sending *find(uint64_t nonce) {
        const auto found = std::find_if(slots.begin(), slots.end(), [&](const Sending &sending) {
            return sending.phase != Sending::Phase::free && sending.nonce == nonce;
        });
        return found == slots.end() ? nullptr : &*found;
    }

    // Whether the spans are the record's units before the ids, each of its unit's bytes.
    bool units_fit(const Dsv41HandoffRecord &record, const Dsv41HandoffSpan *units, size_t unit_count) const {
        Dsv41HandoffCursor cursor;
        Dsv41HandoffPart unit{};
        bool fit = true;
        // In frames no unit is cut by, a frame is a unit.
        while (fit && dsv41_handoff_next(record, shape, UINT32_MAX, cursor, unit) && unit.kind != PartKind::ids) {
            fit = units != nullptr && unit.unit < unit_count && units[unit.unit].bytes != nullptr &&
                  units[unit.unit].size == unit.bytes;
        }
        return fit && unit.kind == PartKind::ids && unit.unit == unit_count;
    }

    // The caller's record with what offer() lays, in a free slot's `laid`; or the first bound it does not keep,
    // and `laid` zeros as it was.
    Error lay_record(const Dsv41HandoffRecord &record, const Dsv41HandoffSpan *units, size_t unit_count,
                     const int32_t *ids, Dsv41HandoffRecord &laid) const {
        laid = record;
        for (size_t view = 0; view < dsv41_handoff_views; ++view) {
            // A view no u32 counts is over every limit.
            laid.view_bytes[view] = uint32_t(std::min<size_t>((record.sampling.*view_fields[view]).size(), UINT32_MAX));
        }
        Error refusal = dsv41_handoff_check(laid, shape, limits, false);
        if (refusal == Error::none && (ids == nullptr || !units_fit(laid, units, unit_count))) {
            refusal = Error::units;
        }
        if (refusal != Error::none) {
            wipe(&laid, sizeof(laid));
            return refusal;
        }
        const Dsv41HandoffSize size = dsv41_handoff_size(laid, shape, uint32_t(limits.frame_bytes));
        laid.parts = uint32_t(size.parts);
        laid.bytes = size.bytes;
        sha256_of(ids, size_t(laid.positions) * sizeof(int32_t), laid.ids_hash);
        return Error::none;
    }

    // Why `nonce` begins nothing in `slot` as the connection stands, a slot's end where every slot is in use.
    Error unbegun(uint64_t nonce, std::vector<Sending>::iterator slot) {
        return closed                   ? Error::closed
               : nonce == 0             ? Error::zero_nonce
               : find(nonce) != nullptr ? Error::nonce_held
               : slot == slots.end()    ? Error::states
                                        : Error::none;
    }

    Error offer(uint64_t nonce, const Dsv41HandoffRecord &record, const Dsv41HandoffSpan *units, size_t unit_count,
                const int32_t *ids, uint64_t now) {
        clock = now;
        const auto free_one = std::find_if(
            slots.begin(), slots.end(), [](const Sending &sending) { return sending.phase == Sending::Phase::free; });
        Error refusal = unbegun(nonce, free_one);
        if (refusal == Error::none) {
            refusal = lay_record(record, units, unit_count, ids, free_one->record);
        }
        if (refusal != Error::none) {
            note(refusal);
            return refusal;
        }
        Sending &sending = *free_one;
        sending.phase = Sending::Phase::offered;
        sending.nonce = nonce;
        sending.cursor = {};
        sending.next = sending.parts = sending.chain = 0;
        sending.bytes = 0;
        sending.units = units;
        sending.ids = ids;
        ++counts.offered;
        ++counts.in_flight;
        return Error::none;
    }

    Error release(uint64_t nonce, uint64_t now) {
        clock = now;
        const auto free_one = std::find_if(
            slots.begin(), slots.end(), [](const Sending &sending) { return sending.phase == Sending::Phase::free; });
        const Error refusal = unbegun(nonce, free_one);
        if (refusal != Error::none) {
            note(refusal);
            return refusal;
        }
        free_one->phase = Sending::Phase::releasing;
        free_one->nonce = nonce;
        ++counts.in_flight;
        return Error::none;
    }

    bool take(Dsv41HandoffOutcome &outcome) {
        const auto done = std::find_if(slots.begin(), slots.end(),
                                       [](const Sending &sending) { return sending.phase == Sending::Phase::done; });
        if (done == slots.end()) {
            return false;
        }
        outcome = {done->nonce, done->error};
        // The record was wiped with the outcome, and stays zeros: an assignment could lay other bytes between fields.
        done->phase = Sending::Phase::free;
        return true;
    }

    void finish(Sending &sending, Error error) {
        wipe(&sending.record, sizeof(sending.record));
        sending.units = nullptr;
        sending.ids = nullptr;
        sending.phase = Sending::Phase::done;
        sending.deadline = never;
        sending.error = error;
        --counts.in_flight;
    }

    // FREED, or the ABORT of a RELEASE: no room expects the nonce.
    Error released(Sending &sending, const Dsv41HandoffHeader &head, const unsigned char *payload) {
        const bool refused = head.kind == Kind::abort;
        if (!refused && head.kind != Kind::freed) {
            return Error::kind;
        }
        if (refused && get32(payload) != uint32_t(Error::no_room)) {
            return Error::reason;
        }
        if (head.number != 0) {
            return Error::number;
        }
        if (refused) {
            note(Error::no_room);
        }
        finish(sending, refused ? Error::no_room : Error::none);
        return Error::none;
    }

    // GRANT, ACK, FREED or ABORT.
    Error frame(const Dsv41HandoffHeader &head, const unsigned char *payload) override {
        Sending *sending = find(head.nonce);
        const bool in_flight = sending != nullptr && sending->in_flight();
        if (head.kind == Kind::abort && !in_flight) {
            ++counts.aborts_ignored;
            return Error::none;
        }
        if (!in_flight) {
            return Error::nonce;
        }
        const bool releases =
            sending->phase == Sending::Phase::releasing || sending->phase == Sending::Phase::waiting_freed;
        if (releases || head.kind == Kind::freed) {
            return sending->phase == Sending::Phase::waiting_freed ? released(*sending, head, payload) : Error::kind;
        }
        if (head.kind == Kind::grant) {
            if (sending->phase != Sending::Phase::waiting_grant || get64(payload) != sending->record.bytes) {
                return Error::grant;
            }
            if (head.number != 0) {
                return Error::number;
            }
            sending->phase = Sending::Phase::granted;
            sending->deadline = never;
            return Error::none;
        }
        const uint32_t code = get32(payload);
        if (head.kind == Kind::abort) {
            if (sending->phase != Sending::Phase::waiting_grant || !refuses_offer(code)) {
                return Error::reason;
            }
            if (head.number != 0) {
                return Error::number;
            }
            note(Error(code));
            finish(*sending, Error(code));
            return Error::none;
        }
        if (sending->phase != Sending::Phase::waiting_ack) {
            return Error::ack;
        }
        if (head.number != 1 || (code != 0 && !refuses_attach(code))) {
            return head.number != 1 ? Error::number : Error::reason;
        }
        if (code != 0) {
            note(Error(code));
        }
        counts.attached += code == 0 ? 1 : 0;
        finish(*sending, Error(code));
        return Error::none;
    }

    // A PART's bytes where the caller keeps them: the ids, a view of the sampling, or the unit's span.
    static const unsigned char *bytes_of(const Sending &sending, const Dsv41HandoffPart &part) {
        if (part.kind == PartKind::ids) {
            return (const unsigned char *)sending.ids + part.offset;
        }
        if (part.kind == PartKind::views) {
            return (const unsigned char *)(sending.record.sampling.*view_fields[part.source]).data() + part.offset;
        }
        return sending.units[part.unit].bytes + part.offset;
    }

    void lay_part_or_end(Sending &sending) {
        Dsv41HandoffPart part{};
        if (!dsv41_handoff_next(sending.record, shape, uint32_t(limits.frame_bytes), sending.cursor, part)) {
            put32(out_payload(), sending.parts);
            put32(out_payload() + 4, sending.chain);
            put64(out_payload() + 8, sending.bytes);
            lay_frame(Kind::end, sending.nonce, sending.next++, end_bytes, nullptr, 0,
                      dsv41_handoff_version_of(sending.record));
            sending.phase = Sending::Phase::ending;
            return;
        }
        const uint16_t version = dsv41_handoff_version_of(sending.record);
        put_name(part, out_payload(), version);
        const uint32_t crc = lay_frame(Kind::part, sending.nonce, sending.next++, name_bytes, bytes_of(sending, part),
                                       part.bytes, version);
        sending.chain = chained(sending.chain, crc);
        ++sending.parts;
        sending.bytes += part.bytes;
    }

    // A frame of each state in flight in turn.
    bool next() override {
        for (size_t tried = 0; tried < slots.size(); ++tried) {
            const size_t at = (turn + tried) % slots.size();
            Sending &sending = slots[at];
            if (sending.phase != Sending::Phase::offered && sending.phase != Sending::Phase::granted &&
                sending.phase != Sending::Phase::releasing) {
                continue;
            }
            if (sending.phase == Sending::Phase::offered) {
                const uint16_t version = dsv41_handoff_version_of(sending.record);
                dsv41_handoff_record_put(sending.record, out_payload(), version);
                lay_frame(Kind::offer, sending.nonce, sending.next++, dsv41_handoff_record_bytes_of(version), nullptr,
                          0, version);
            } else if (sending.phase == Sending::Phase::releasing) {
                lay_frame(Kind::release, sending.nonce, 0, 0, nullptr, 0);
            } else {
                lay_part_or_end(sending);
            }
            writing = at;
            turn = at + 1;
            return true;
        }
        return false;
    }

    void sent() override {
        Sending &sending = slots[writing];
        if (sending.phase == Sending::Phase::offered) {
            sending.phase = Sending::Phase::waiting_grant;
            sending.deadline = clock + limits.grant_ms * ns_per_ms;
        }
        if (sending.phase == Sending::Phase::ending) {
            sending.phase = Sending::Phase::waiting_ack;
            sending.deadline = clock + limits.ack_ms * ns_per_ms;
        }
        if (sending.phase == Sending::Phase::releasing) {
            sending.phase = Sending::Phase::waiting_freed;
        }
    }

    void ticked() override {}

    void closing(Error why) override {
        for (Sending &sending : slots) {
            if (sending.in_flight()) {
                finish(sending, why);
            }
        }
    }

    uint64_t idle_at() const {
        return out_size == 0 ? never : out_since + limits.idle_ms * ns_per_ms;
    }

    Error overdue() const override {
        for (const Sending &sending : slots) {
            if (sending.in_flight() && clock >= sending.deadline) {
                return sending.phase == Sending::Phase::waiting_grant ? Error::grant_deadline : Error::ack_deadline;
            }
        }
        return clock >= idle_at() ? Error::idle_deadline : Error::none;
    }

    uint64_t due_own() const override {
        uint64_t due = idle_at();
        for (const Sending &sending : slots) {
            due = std::min(due, sending.in_flight() ? sending.deadline : never);
        }
        return due;
    }

    bool own_wiped() const override {
        return std::all_of(slots.begin(), slots.end(), [](const Sending &sending) {
            return sending.in_flight() || all_zero(&sending.record, sizeof(sending.record));
        });
    }

    std::vector<Sending> slots;
    size_t turn = 0, writing = 0;
};

// A state a receiver has in flight: granted, and neither attached nor abandoned.
struct Taking {
    bool used = false;
    uint64_t nonce = 0;
    Dsv41HandoffRecord record{};
    uint32_t handle = 0;
    Dsv41HandoffCursor cursor;
    uint32_t next = 0, parts = 0, chain = 0; // The next frame's number; PART frames taken and the CRC over theirs.
    uint64_t bytes = 0;
    uint16_t version = 0; // Its OFFER's, which its PARTs and END say too.
};

// A frame a receiver has to write.
struct Answer {
    Kind kind;
    uint64_t nonce;
    uint32_t number;
    uint64_t value;
};

struct ReceiverCore final : Core {
    ReceiverCore(const Dsv41HandoffRules &rules, Dsv41HandoffTarget &target_)
        : Core(rules, Role::receiver,
               std::max<size_t>(dsv41_handoff_record_bytes, name_bytes + rules.limits.frame_bytes),
               dsv41_handoff_hello_bytes),
          target(target_), slots(limits.states), ids(limits.states * limits.positions),
          views(limits.states * limits.views_bytes), answers_(limits.states), asked(limits.states) {
        wipe(&offered, sizeof(offered));
    }

    bool takes(Kind kind) const override {
        return kind == Kind::hello || kind == Kind::auth || kind == Kind::offer || kind == Kind::part ||
               kind == Kind::end || kind == Kind::release;
    }
    bool answers() const override {
        return answer_count < answers_.size();
    }

    int32_t *ids_of(const Taking &taking) {
        return ids.data() + size_t(&taking - slots.data()) * limits.positions;
    }

    unsigned char *views_of(const Taking &taking) {
        return views.data() + size_t(&taking - slots.data()) * limits.views_bytes;
    }

    // Where the receiver itself keeps a part's bytes until the attach, a view after the one before; null: the
    // target's to lay.
    unsigned char *own_room(const Taking &taking, const Dsv41HandoffPart &part) {
        if (part.kind == PartKind::ids) {
            return (unsigned char *)ids_of(taking) + part.offset;
        }
        if (part.kind != PartKind::views) {
            return nullptr;
        }
        const uint32_t *sizes = taking.record.view_bytes;
        return views_of(taking) + std::accumulate(sizes, sizes + part.source, size_t(0)) + part.offset;
    }

    // The record's views over the state's room, whole since its last part.
    void lay_views(Taking &taking) {
        const char *room = (const char *)views_of(taking);
        for (size_t view = 0; view < dsv41_handoff_views; ++view) {
            taking.record.sampling.*view_fields[view] = {room, taking.record.view_bytes[view]};
            room += taking.record.view_bytes[view];
        }
    }

    void reply(Kind kind, uint64_t nonce, uint32_t number, uint64_t value) {
        answers_[(answer_first + answer_count++) % answers_.size()] = {kind, nonce, number, value};
    }

    void release(Taking &taking) {
        counts.credit -= taking.record.bytes;
        --counts.in_flight;
        wipe(ids_of(taking), size_t(taking.record.positions) * sizeof(int32_t));
        wipe(views_of(taking), size_t(views_bytes(taking.record)));
        wipe(&taking, sizeof(taking));
    }

    // OFFER: granted with room reserved for every part, or refused by name. Never a line.
    Error take_offer(const Dsv41HandoffHeader &head, const unsigned char *payload) {
        if (head.number != 0) {
            return Error::number;
        }
        ++counts.offered;
        Dsv41HandoffRecord &record = offered;
        Error refusal = dsv41_handoff_record_get(payload, record, head.version)
                            ? dsv41_handoff_check(record, shape, limits, true)
                            : Error::record;
        const auto free_one =
            std::find_if(slots.begin(), slots.end(), [](const Taking &taking) { return !taking.used; });
        if (refusal == Error::none && free_one == slots.end()) {
            refusal = Error::states;
        }
        if (refusal == Error::none && record.bytes > limits.credit_bytes - counts.credit) {
            refusal = Error::no_credit;
        }
        uint32_t handle = 0;
        if (refusal == Error::none) {
            const Error reserved = target.reserve(head.nonce, record, handle);
            const bool told =
                reserved == Error::none || reserved == Error::nonce_held || reserved == Error::prefix_not_held;
            refusal = told ? reserved : Error::no_room;
        }
        if (refusal != Error::none) {
            wipe(&record, sizeof(record));
            note(refusal);
            reply(Kind::abort, head.nonce, 0, uint32_t(refusal));
            return Error::none;
        }
        Taking &taking = *free_one;
        taking.used = true;
        taking.nonce = head.nonce;
        taking.record = record;
        taking.handle = handle;
        taking.next = 1;
        taking.version = head.version;
        counts.credit += record.bytes;
        ++counts.in_flight;
        reply(Kind::grant, head.nonce, 0, record.bytes);
        wipe(&record, sizeof(record));
        return Error::none;
    }

    // PART: the next its record expects, by name and bytes, or the connection closes.
    Error take_part(Taking &taking, const Dsv41HandoffHeader &head, const unsigned char *payload) {
        Dsv41HandoffCursor cursor = taking.cursor;
        Dsv41HandoffPart part{};
        unsigned char name[name_bytes];
        if (!dsv41_handoff_next(taking.record, shape, uint32_t(limits.frame_bytes), cursor, part)) {
            return Error::part;
        }
        put_name(part, name, taking.version);
        if (head.length != name_bytes + part.bytes || std::memcmp(payload, name, name_bytes) != 0) {
            return Error::part;
        }
        if (unsigned char *own = own_room(taking, part)) {
            std::memcpy(own, payload + name_bytes, part.bytes);
        } else {
            target.lay(taking.handle, part, payload + name_bytes);
        }
        taking.cursor = cursor;
        taking.chain = chained(taking.chain, head.payload_crc);
        ++taking.next;
        ++taking.parts;
        taking.bytes += part.bytes;
        return Error::none;
    }

    // END: after the last part, with what arrived and the ids the record names; then the target's word.
    Error take_end(Taking &taking, const unsigned char *payload) {
        Dsv41HandoffCursor cursor = taking.cursor;
        Dsv41HandoffPart more{};
        if (dsv41_handoff_next(taking.record, shape, uint32_t(limits.frame_bytes), cursor, more)) {
            return Error::part;
        }
        if (get32(payload) != taking.parts || get32(payload + 4) != taking.chain ||
            get64(payload + 8) != taking.bytes) {
            return Error::end;
        }
        unsigned char sum[sum_bytes];
        sha256_of(ids_of(taking), size_t(taking.record.positions) * sizeof(int32_t), sum);
        if (std::memcmp(sum, taking.record.ids_hash, sum_bytes) != 0) {
            return Error::ids_hash;
        }
        lay_views(taking);
        Error refusal = target.attach(taking.handle, taking.record, ids_of(taking));
        if (refusal != Error::none) {
            refusal = refuses_attach(uint32_t(refusal)) ? refusal : Error::not_attached;
            target.abandon(taking.handle);
            note(refusal);
        }
        counts.attached += refusal == Error::none ? 1 : 0;
        reply(Kind::ack, taking.nonce, 1, uint32_t(refusal));
        release(taking);
        return Error::none;
    }

    // RELEASE: the nonce waits for the target's word, with the limit's states at most.
    Error take_release(const Dsv41HandoffHeader &head) {
        if (head.number != 0) {
            return Error::number;
        }
        if (std::find(asked.begin(), asked.begin() + ptrdiff_t(asked_count), head.nonce) !=
            asked.begin() + ptrdiff_t(asked_count)) {
            return Error::nonce;
        }
        if (asked_count == asked.size()) {
            return Error::states;
        }
        asked[asked_count++] = head.nonce;
        answer_asked();
        return Error::none;
    }

    // The target's word of each nonce that waits, in their order, while an answer has a place to wait: FREED, or
    // ABORT for one no room expects. A nonce whose room is not free waits on. The connection's quiet counts from an
    // answer as from a frame.
    void answer_asked() {
        size_t waiting = 0;
        for (size_t at = 0; at < asked_count; ++at) {
            const Error word = answers() ? target.release(asked[at]) : Error::nonce_held;
            if (word == Error::nonce_held) {
                asked[waiting++] = asked[at];
                continue;
            }
            reply(word == Error::none ? Kind::freed : Kind::abort, asked[at], 0, uint32_t(Error::no_room));
            last_frame = clock;
        }
        asked_count = waiting;
    }

    Error frame(const Dsv41HandoffHeader &head, const unsigned char *payload) override {
        if (head.nonce == 0) {
            return Error::nonce;
        }
        if (head.kind == Kind::release) {
            return take_release(head);
        }
        const auto found = std::find_if(slots.begin(), slots.end(), [&](const Taking &taking) {
            return taking.used && taking.nonce == head.nonce;
        });
        if (found == slots.end()) {
            return head.kind == Kind::offer ? take_offer(head, payload) : Error::nonce;
        }
        if (head.number != found->next) {
            return Error::number;
        }
        if (head.kind == Kind::offer) {
            return Error::part;
        }
        if (head.version != found->version) {
            return Error::version;
        }
        return head.kind == Kind::part ? take_part(*found, head, payload) : take_end(*found, payload);
    }

    bool next() override {
        if (answer_count == 0) {
            return false;
        }
        const Answer &out = answers_[answer_first];
        const size_t payload = out.kind == Kind::grant ? grant_bytes : out.kind == Kind::freed ? 0 : code_bytes;
        if (out.kind == Kind::grant) {
            put64(out_payload(), out.value);
        } else if (out.kind != Kind::freed) {
            put32(out_payload(), uint32_t(out.value));
        }
        lay_frame(out.kind, out.nonce, out.number, payload, nullptr, 0);
        answer_first = (answer_first + 1) % answers_.size();
        --answer_count;
        return true;
    }

    void sent() override {}

    void ticked() override {
        answer_asked();
    }

    void closing(Error why) override {
        for (Taking &taking : slots) {
            if (taking.used) {
                target.abandon(taking.handle);
                release(taking);
            }
        }
        answer_first = answer_count = asked_count = 0;
    }

    // The peer's answer checked and no frame begun. With states in flight the sender has stalled between two
    // frames. With none it holds a connection it has no state on, and a sender opens one a state: hello_ms behind
    // its last frame, its answer at first. One that waits for a room's word alone waits as long as the room is held.
    uint64_t idle_at() const {
        if (!ready || have != 0 || (counts.in_flight == 0 && asked_count != 0)) {
            return never;
        }
        return last_frame + (counts.in_flight == 0 ? limits.hello_ms : limits.idle_ms) * ns_per_ms;
    }

    // The next tick a nonce that waits is asked of the target again.
    uint64_t asked_at() const {
        return asked_count == 0 ? never : clock + asked_ns;
    }

    // A frame of the receiver's own laid and not written whole: the peer takes no bytes.
    uint64_t stalled_at() const {
        return out_size == 0 ? never : out_begun + limits.frame_ms * ns_per_ms;
    }

    Error overdue() const override {
        if (clock >= stalled_at()) {
            return Error::frame_deadline;
        }
        return clock >= idle_at() ? Error::idle_deadline : Error::none;
    }

    uint64_t due_own() const override {
        return std::min({idle_at(), stalled_at(), asked_at()});
    }

    // A slot with no state in flight holds zeros, and so do its ids and its views.
    bool own_wiped() const override {
        bool zeros = all_zero(&offered, sizeof(offered));
        for (size_t slot = 0; slot < slots.size(); ++slot) {
            zeros = zeros &&
                    (slots[slot].used || (all_zero(&slots[slot], sizeof(Taking)) &&
                                          all_zero(&ids[slot * limits.positions], limits.positions * sizeof(int32_t)) &&
                                          all_zero(views.data() + slot * limits.views_bytes, limits.views_bytes)));
        }
        return zeros;
    }

    Dsv41HandoffTarget &target;
    std::vector<Taking> slots;
    std::vector<int32_t> ids; // limits.positions a slot.
    // limits.views_bytes a slot: a state's three views, client bytes, from their PART frames to its release.
    std::vector<unsigned char> views;
    Dsv41HandoffRecord offered; // The record of the OFFER being read: zeros once it is answered.
    std::vector<Answer> answers_;
    size_t answer_first = 0, answer_count = 0;
    // The nonces whose RELEASE waits for the target's word, in their order.
    std::vector<uint64_t> asked;
    size_t asked_count = 0;
};

} // namespace

void dsv41_hmac_sha256(const unsigned char *key, size_t key_bytes, const unsigned char *message, size_t bytes,
                       unsigned char mac[32]) {
    MacKey block;
    mac_key(key, key_bytes, block);
    mac_of(block, message, bytes, mac);
    wipe(&block, sizeof(block));
}

Dsv41HandoffEnd::Dsv41HandoffEnd(std::unique_ptr<Core> core) : core_(std::move(core)) {}

Dsv41HandoffEnd::~Dsv41HandoffEnd() {
    core_->close(Error::none);
}

void Dsv41HandoffEnd::open(uint64_t now_ns, const unsigned char challenge[32]) {
    core_->open(now_ns, challenge);
}

Dsv41HandoffRoom Dsv41HandoffEnd::room() {
    return core_->room();
}

void Dsv41HandoffEnd::filled(size_t bytes, uint64_t now_ns) {
    core_->filled(bytes, now_ns);
}

int Dsv41HandoffEnd::pending(iovec pieces[2]) {
    return core_->pending(pieces);
}

void Dsv41HandoffEnd::wrote(size_t bytes, uint64_t now_ns) {
    core_->wrote(bytes, now_ns);
}

void Dsv41HandoffEnd::tick(uint64_t now_ns) {
    core_->tick(now_ns);
}

uint64_t Dsv41HandoffEnd::due() const {
    return core_->due();
}

void Dsv41HandoffEnd::close(Dsv41HandoffError why) {
    core_->close(why);
}

bool Dsv41HandoffEnd::closed() const {
    return core_->closed;
}

Dsv41HandoffCounts Dsv41HandoffEnd::counts() const {
    return core_->counts;
}

bool Dsv41HandoffEnd::wiped() const {
    return core_->wiped();
}

Dsv41HandoffSender::Dsv41HandoffSender(const Dsv41HandoffRules &rules)
    : Dsv41HandoffEnd(std::make_unique<SenderCore>(rules)) {}

Dsv41HandoffError Dsv41HandoffSender::offer(uint64_t nonce, const Dsv41HandoffRecord &record,
                                            const Dsv41HandoffSpan *units, size_t unit_count, const int32_t *ids,
                                            uint64_t now_ns) {
    return static_cast<SenderCore &>(*core_).offer(nonce, record, units, unit_count, ids, now_ns);
}

Dsv41HandoffError Dsv41HandoffSender::release(uint64_t nonce, uint64_t now_ns) {
    return static_cast<SenderCore &>(*core_).release(nonce, now_ns);
}

bool Dsv41HandoffSender::take(Dsv41HandoffOutcome &outcome) {
    return static_cast<SenderCore &>(*core_).take(outcome);
}

Dsv41HandoffReceiver::Dsv41HandoffReceiver(const Dsv41HandoffRules &rules, Dsv41HandoffTarget &target)
    : Dsv41HandoffEnd(std::make_unique<ReceiverCore>(rules, target)) {}

// The pump.

namespace {

#ifdef MSG_NOSIGNAL
constexpr int send_flags = MSG_NOSIGNAL;
#else
constexpr int send_flags = 0;
#endif

// The reads and the writes of one turn at most, so that neither waits on the other for long.
constexpr int turn_moves = 64;

uint64_t steady_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

int poll_some(pollfd &waiting, uint64_t wait_ms) {
    int ready = 0;
    do {
        ready = poll(&waiting, 1, int(std::min<uint64_t>(wait_ms, INT32_MAX)));
    } while (ready < 0 && errno == EINTR);
    return ready;
}

bool connected(int fd, const sockaddr_in &to, uint32_t connect_ms) {
    if (connect(fd, (const sockaddr *)&to, sizeof(to)) == 0) {
        return true;
    }
    if (errno != EINPROGRESS && errno != EINTR) {
        return false;
    }
    pollfd waiting = {fd, POLLOUT, 0};
    int failed = 0;
    socklen_t size = sizeof(failed);
    return poll_some(waiting, connect_ms) == 1 && getsockopt(fd, SOL_SOCKET, SO_ERROR, &failed, &size) == 0 &&
           failed == 0;
}

// A read or a write that moved nothing: whether the socket only has none, or takes none, now.
bool only_waits(ssize_t moved) {
    return moved < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
}

void pump_in(Dsv41HandoffEnd &end, int fd) {
    for (int move = 0; move < turn_moves; ++move) {
        const Dsv41HandoffRoom room = end.room();
        if (room.size == 0) {
            return;
        }
        const ssize_t got = recv(fd, room.bytes, room.size, 0);
        if (got <= 0) {
            if (!only_waits(got)) {
                end.close(Error::peer_closed);
            }
            return;
        }
        end.filled(size_t(got), steady_ns());
    }
}

void pump_out(Dsv41HandoffEnd &end, int fd) {
    for (int move = 0; move < turn_moves; ++move) {
        iovec pieces[2];
        msghdr message{};
        message.msg_iov = pieces;
        message.msg_iovlen = decltype(message.msg_iovlen)(end.pending(pieces));
        if (message.msg_iovlen == 0) {
            return;
        }
        const ssize_t taken = sendmsg(fd, &message, send_flags);
        if (taken <= 0) {
            if (!only_waits(taken)) {
                end.close(Error::peer_closed);
            }
            return;
        }
        end.wrote(size_t(taken), steady_ns());
    }
}

} // namespace

bool dsv41_handoff_challenge(unsigned char challenge[32]) {
    return getentropy(challenge, sum_bytes) == 0;
}

bool dsv41_handoff_socket(int fd) {
    const int flags = fcntl(fd, F_GETFL);
    const int on = 1;
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
        return false;
    }
#ifdef SO_NOSIGPIPE
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)) != 0) {
        return false;
    }
#endif
    return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on)) == 0;
}

int dsv41_handoff_connect(const sockaddr_in &to, uint32_t connect_ms) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    if (dsv41_handoff_socket(fd) && connected(fd, to, connect_ms)) {
        return fd;
    }
    close(fd);
    return -1;
}

bool dsv41_handoff_pump(Dsv41HandoffEnd &end, int fd, int wait_ms) {
    const uint64_t now = steady_ns();
    end.tick(now);
    iovec pieces[2];
    const bool writes = end.pending(pieces) != 0, reads = end.room().size != 0;
    if (end.closed()) {
        return false;
    }
    const uint64_t due = end.due();
    const uint64_t until_due = due == never ? never : due <= now ? 0 : (due - now + ns_per_ms - 1) / ns_per_ms;
    pollfd waiting = {fd, short((reads ? POLLIN : 0) | (writes ? POLLOUT : 0)), 0};
    if (poll_some(waiting, std::min<uint64_t>(uint64_t(std::max(wait_ms, 0)), until_due)) < 0) {
        end.close(Error::peer_closed);
        return false;
    }
    pump_in(end, fd);
    pump_out(end, fd);
    return !end.closed();
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The logits file of the device side: a looped launch's rows' logits,
// teacher-forced from a state a user, as the host's proxy chain holds them under each step's bit-for-bit line.
// tools/dsv41_logits_score.py reads and scores it, and its docstring is the form, and this writer is held
// to that tool's byte for byte. Host only. Three calls: dsv41_logits_open, dsv41_logits_append a step,
// dsv41_logits_close. A file whose launch stopped before its close has no steps, rows or digest and is refused as
// truncated.
#pragma once

#include "common/safetensors.h"
#include "common/sha256.h"

#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(std::endian::native == std::endian::little, "the logits file is little endian");

// The header's flags: Engram's adds were on; the rows' tokens are the text's. The other bits are zero.
constexpr uint32_t dsv41_logits_engram = 1u, dsv41_logits_teacher_forced = 2u;
constexpr uint32_t dsv41_logits_version = 1u, dsv41_logits_fp32 = 1u;

struct Dsv41LogitsHeader {
    char magic[8];
    uint32_t version, header_bytes, vocab, users, user_rows;
    uint32_t steps; // Zero until the close.
    uint32_t first, stride, type;
    uint32_t rows; // Zero until the close.
    Sha256::Digest state, binary, load;
    uint32_t flags;
    uint8_t zeros[108];
};
static_assert(sizeof(Dsv41LogitsHeader) == 256u);

struct Dsv41LogitsFileClose {
    void operator()(std::FILE *f) const {
        std::fclose(f);
    }
};

// A user's state as the states' hash takes it: its position, and its decode-R2r.safetensors's `tokens` and `final.x`
// as that file holds them.
struct Dsv41LogitsState {
    uint32_t position;
    std::span<const int32_t> tokens;
    std::span<const uint16_t> x;
};

// The hash of a launch's users' states, user 0 first (tools/dsv41_logits_score.py states_hash).
inline Sha256::Digest dsv41_logits_states_hash(std::span<const Dsv41LogitsState> users) {
    Sha256 sha;
    for (const Dsv41LogitsState &user : users) {
        sha.add(&user.position, sizeof(user.position));
        sha.add(user.tokens.data(), user.tokens.size_bytes());
        sha.add(user.x.data(), user.x.size_bytes());
    }
    return sha.finish();
}

// A tensor of a state's decode-R2r.safetensors, whole.
template<typename T>
std::vector<T> dsv41_logits_state_tensor(const SafetensorsSet &decode, const std::string &path, const char *name,
                                         uint32_t dtype) {
    const SafetensorsTensor *tensor = decode.find(name);
    if (!tensor || tensor->dtype != dtype || tensor->bytes == 0u) {
        throw std::runtime_error("dsv41 logits: " + path + " has no " + safetensors_dtype_name(dtype) + " tensor " +
                                 name);
    }
    std::vector<T> values(tensor->bytes / sizeof(T));
    decode.read(*tensor, 0u, tensor->bytes, values.data());
    return values;
}

// dsv41_logits_states_hash of the state directories of users 0 on (tools/dsv41_state.py's, whole or slimmed), which
// start at first + stride u.
inline Sha256::Digest dsv41_logits_directories_hash(std::span<const std::string> directories, uint32_t first,
                                                    uint32_t stride) {
    std::vector<std::vector<int32_t>> tokens;
    std::vector<std::vector<uint16_t>> x;
    std::vector<Dsv41LogitsState> users;
    for (size_t u = 0; u < directories.size(); ++u) {
        const std::string path = directories[u] + "/decode-R2r.safetensors";
        const SafetensorsSet decode(path.c_str());
        tokens.push_back(dsv41_logits_state_tensor<int32_t>(decode, path, "tokens", st_i32));
        x.push_back(dsv41_logits_state_tensor<uint16_t>(decode, path, "final.x", st_bf16));
        const uint64_t position = tokens.back().size() - 1u, want = first + uint64_t(stride) * u;
        if (position != want) {
            throw std::runtime_error("dsv41 logits: user " + std::to_string(u) + "'s state " + directories[u] +
                                     " is at position " + std::to_string(position) + ", the launch's user " +
                                     std::to_string(u) + " starts at " + std::to_string(want));
        }
        users.push_back({uint32_t(position), {}, {}});
    }
    for (size_t u = 0; u < users.size(); ++u) {
        users[u].tokens = tokens[u];
        users[u].x = x[u];
    }
    return dsv41_logits_states_hash(users);
}

// The SHA-256 of a file's bytes: the writer's executable's (/proc/self/exe) is the header's `binary`.
inline Sha256::Digest dsv41_logits_file_sha256(const std::string &path) {
    const std::unique_ptr<std::FILE, Dsv41LogitsFileClose> file(std::fopen(path.c_str(), "rb"));
    if (!file) {
        throw std::runtime_error("dsv41 logits: " + path + ": " + std::strerror(errno));
    }
    Sha256 sha;
    std::vector<uint8_t> buffer(1u << 16);
    for (size_t got = buffer.size(); got == buffer.size();) {
        got = std::fread(buffer.data(), 1u, buffer.size(), file.get());
        sha.add(buffer.data(), got);
    }
    if (std::ferror(file.get())) {
        throw std::runtime_error("dsv41 logits: " + path + ": a read failed");
    }
    return sha.finish();
}

// What a launch's file is opened from: the vocabulary, its users, their rows, its steps, user 0's first position and
// the users' stride (user u's row j of step t is at first + stride u + user_rows t + j), the flags, and the three
// identities: dsv41_logits_directories_hash of the users' states, the SHA-256 of the executable, chip 0's resident
// signature.
struct Dsv41LogitsOpen {
    uint32_t vocab, users, user_rows, steps, first, stride, flags;
    Sha256::Digest state, binary, load;
};

// A row of a step: the position and the token the chain fed it, and its `vocab` logits.
struct Dsv41LogitsRow {
    uint32_t position, token;
    const float *logits;
};

struct Dsv41LogitsFile {
    std::string path;
    std::unique_ptr<std::FILE, Dsv41LogitsFileClose> file;
    Dsv41LogitsHeader closed;    // The header as the close writes it; the digest begins with it.
    Sha256 sha;                  // Of the closed header and every byte appended.
    uint32_t steps = 0;          // Appended.
    std::vector<uint32_t> table; // A step's rows' (position, token), the append's buffer.
};

inline void dsv41_logits_write(Dsv41LogitsFile &file, const void *data, size_t bytes) {
    if (std::fwrite(data, 1u, bytes, file.file.get()) != bytes) {
        throw std::runtime_error("dsv41 logits: " + file.path + ": a write failed: " + std::strerror(errno));
    }
}

inline void dsv41_logits_put(Dsv41LogitsFile &file, const void *data, size_t bytes) {
    file.sha.add(data, bytes);
    dsv41_logits_write(file, data, bytes);
}

inline Dsv41LogitsFile dsv41_logits_open(const std::string &path, const Dsv41LogitsOpen &from) {
    if (from.flags & ~(dsv41_logits_engram | dsv41_logits_teacher_forced)) {
        throw std::runtime_error("dsv41 logits: flags " + std::to_string(from.flags) + ": bits 2 to 31 are zero");
    }
    const uint64_t rows = uint64_t(from.steps) * from.users * from.user_rows;
    if (!from.vocab || !rows || !from.stride || rows > UINT32_MAX) {
        throw std::runtime_error("dsv41 logits: a file of no vocabulary, users, rows, steps or stride, or of " +
                                 std::to_string(rows) + " rows");
    }
    Dsv41LogitsHeader header{{'D', 'S', 'V', '4', '1', 'L', 'G', 'T'},
                             dsv41_logits_version,
                             sizeof(Dsv41LogitsHeader),
                             from.vocab,
                             from.users,
                             from.user_rows,
                             from.steps,
                             from.first,
                             from.stride,
                             dsv41_logits_fp32,
                             uint32_t(rows),
                             from.state,
                             from.binary,
                             from.load,
                             from.flags,
                             {}};
    Dsv41LogitsFile file{path,   std::unique_ptr<std::FILE, Dsv41LogitsFileClose>(std::fopen(path.c_str(), "wb")),
                         header, {},
                         0u,     std::vector<uint32_t>(size_t(2u) * from.users * from.user_rows)};
    if (!file.file) {
        throw std::runtime_error("dsv41 logits: " + path + ": " + std::strerror(errno));
    }
    file.sha.add(&header, sizeof(header));
    header.steps = 0u;
    header.rows = 0u;
    dsv41_logits_write(file, &header, sizeof(header));
    return file;
}

// The next step's rows, user by user. A row whose position is not the form's is refused.
inline void dsv41_logits_append(Dsv41LogitsFile &file, std::span<const Dsv41LogitsRow> rows) {
    const Dsv41LogitsHeader &h = file.closed;
    if (file.steps == h.steps) {
        throw std::runtime_error("dsv41 logits: " + file.path + ": a step past the file's " + std::to_string(h.steps));
    }
    if (rows.size() != size_t(h.users) * h.user_rows) {
        throw std::runtime_error("dsv41 logits: " + file.path + ": a step of " + std::to_string(rows.size()) +
                                 " rows, the file's users have " + std::to_string(h.users * h.user_rows));
    }
    for (uint32_t i = 0; i < rows.size(); ++i) {
        const uint32_t user = i / h.user_rows, row = i % h.user_rows;
        const uint64_t want = h.first + uint64_t(h.stride) * user + uint64_t(h.user_rows) * file.steps + row;
        if (rows[i].position != want) {
            throw std::runtime_error("dsv41 logits: " + file.path + ": step " + std::to_string(file.steps) + ", user " +
                                     std::to_string(user) + ", row " + std::to_string(row) + " is at position " +
                                     std::to_string(rows[i].position) + ", the file's form puts it at " +
                                     std::to_string(want));
        }
        file.table[2u * i] = rows[i].position;
        file.table[2u * i + 1u] = rows[i].token;
    }
    dsv41_logits_put(file, file.table.data(), file.table.size() * sizeof(uint32_t));
    for (const Dsv41LogitsRow &row : rows) {
        dsv41_logits_put(file, row.logits, size_t(h.vocab) * sizeof(float));
    }
    ++file.steps;
}

// The digest, then the header's steps and rows. A file with a step not appended is refused and stays not closed.
inline void dsv41_logits_close(Dsv41LogitsFile &file) {
    if (file.steps != file.closed.steps) {
        throw std::runtime_error("dsv41 logits: " + file.path + ": " + std::to_string(file.steps) + " steps of " +
                                 std::to_string(file.closed.steps) + " appended: the file stays not closed");
    }
    const Sha256::Digest digest = file.sha.finish();
    dsv41_logits_write(file, digest.data(), digest.size());
    if (std::fseek(file.file.get(), 0, SEEK_SET) != 0) {
        throw std::runtime_error("dsv41 logits: " + file.path + ": " + std::strerror(errno));
    }
    dsv41_logits_write(file, &file.closed, sizeof(file.closed));
    if (std::fclose(file.file.release()) != 0) {
        throw std::runtime_error("dsv41 logits: " + file.path + ": the close failed: " + std::strerror(errno));
    }
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// A minimal reader of a directory of .safetensors shards: the JSON headers are parsed once at open, tensor bytes are
// read with pread into caller buffers. No mapping, no dependencies. A header is rejected when a name or an entry's
// field appears twice, a name holds a NUL, a shape or size overflows, tensors overlap, or the data does not end with
// the file.

enum SafetensorsDtype : uint32_t {
    st_bool = 0,
    st_u8,
    st_i8,
    st_f8_e4m3,
    st_f8_e8m0,
    st_bf16,
    st_f16,
    st_i16,
    st_f32,
    st_i32,
    st_f64,
    st_i64,
    st_u16,
    st_u32,
    st_u64,
    st_dtype_count,
};

// Both throw on a dtype that is not one of the above.
const char *safetensors_dtype_name(uint32_t dtype);
size_t safetensors_dtype_bytes(uint32_t dtype);

struct SafetensorsTensor {
    std::string name;
    uint32_t dtype = 0;
    uint32_t rank = 0;
    uint64_t shape[4] = {};
    uint32_t file = 0;   // index into SafetensorsSet::files
    uint64_t offset = 0; // absolute byte offset in the file
    uint64_t bytes = 0;

    uint64_t elements() const; // throws when the shape's product overflows
};

struct SafetensorsFile {
    std::string path;
    int fd = -1;
    uint64_t size = 0;
};

class SafetensorsSet {
  public:
    // Opens every model*.safetensors in `directory` (or the single file `directory` names). A shard whose size does
    // not match its header (still downloading) is an error, and so is a directory with fewer shards than a
    // "-of-N" name says.
    explicit SafetensorsSet(const char *directory);
    ~SafetensorsSet();
    SafetensorsSet(const SafetensorsSet &) = delete;
    SafetensorsSet &operator=(const SafetensorsSet &) = delete;

    // Null when absent.
    const SafetensorsTensor *find(std::string_view name) const;
    // Throws a clear error when absent or when its dtype or shape differs.
    const SafetensorsTensor &require(std::string_view name, uint32_t dtype, std::span<const uint64_t> shape) const;
    // Reads `bytes` bytes at `offset` within the tensor.
    void read(const SafetensorsTensor &tensor, uint64_t offset, uint64_t bytes, void *destination) const;

    const std::vector<SafetensorsTensor> &tensors() const {
        return tensors_;
    }
    const std::vector<SafetensorsFile> &files() const {
        return files_;
    }
    uint64_t bytes_read() const {
        return bytes_read_.load();
    }

  private:
    void open_all(const char *directory);
    void open_file(const std::string &path);
    void close_files();

    std::vector<SafetensorsFile> files_;
    std::vector<SafetensorsTensor> tensors_;      // sorted by name
    mutable std::atomic<uint64_t> bytes_read_{0}; // read() is called from host_parallel
};

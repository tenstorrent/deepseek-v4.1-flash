// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "common/safetensors.h"

#include "common/json.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace {

struct DtypeInfo {
    const char *name;
    size_t bytes;
};

constexpr DtypeInfo dtype_info[st_dtype_count] = {
    {"BOOL", 1}, {"U8", 1},  {"I8", 1},  {"F8_E4M3", 1}, {"F8_E8M0", 1}, {"BF16", 2}, {"F16", 2}, {"I16", 2},
    {"F32", 4},  {"I32", 4}, {"F64", 8}, {"I64", 8},     {"U16", 2},     {"U32", 4},  {"U64", 8},
};

const DtypeInfo &info(uint32_t dtype) {
    if (dtype >= st_dtype_count) {
        throw std::runtime_error("bad safetensors dtype " + std::to_string(dtype));
    }
    return dtype_info[dtype];
}

uint32_t parse_dtype(const std::string &name) {
    for (uint32_t i = 0; i < st_dtype_count; ++i) {
        if (name == dtype_info[i].name) {
            return i;
        }
    }
    throw std::runtime_error("unsupported dtype " + name);
}

uint64_t checked_product(uint64_t a, uint64_t b, const char *what) {
    uint64_t product = 0;
    if (__builtin_mul_overflow(a, b, &product)) {
        throw std::runtime_error(std::string(what) + " overflows 64 bits");
    }
    return product;
}

void require_unique_fields(const Json &object) {
    std::vector<std::string_view> names;
    for (const auto &field : object.fields) {
        names.push_back(field.first);
    }
    std::sort(names.begin(), names.end());
    const auto twice = std::adjacent_find(names.begin(), names.end());
    if (twice != names.end()) {
        throw std::runtime_error("field " + std::string(*twice) + " appears twice");
    }
}

// The N of a "...-of-N.safetensors" shard's path; 0 for any other name.
size_t shard_total(const std::string &path) {
    const std::string_view suffix = ".safetensors";
    const size_t at = path.rfind("-of-");
    if (at == std::string::npos || !path.ends_with(suffix)) {
        return 0;
    }
    const std::string digits = path.substr(at + 4, path.size() - at - 4 - suffix.size());
    if (digits.empty() || digits.size() > 9 || digits.find_first_not_of("0123456789") != std::string::npos) {
        return 0;
    }
    return std::stoul(digits);
}

// One header entry as a tensor of the file whose data starts at `base`. Accepted on purpose: fields this reader does
// not know, rank 0 (a scalar), and gaps between tensors (overlaps are rejected by the file's check).
SafetensorsTensor parse_tensor(const std::string &name, const Json &entry, uint64_t base, uint32_t file) {
    if (entry.type != Json::Type::object) {
        throw std::runtime_error("not an object");
    }
    require_unique_fields(entry);
    SafetensorsTensor tensor;
    tensor.name = name;
    tensor.file = file;
    tensor.dtype = parse_dtype(json_field(entry, "dtype", Json::Type::string).text);
    const Json &shape = json_field(entry, "shape", Json::Type::array);
    if (shape.items.size() > 4) {
        throw std::runtime_error("rank above 4");
    }
    for (const Json &extent : shape.items) {
        tensor.shape[tensor.rank++] = uint64_t(json_integer(extent, 0, INT64_MAX));
    }
    const Json &offsets = json_field(entry, "data_offsets", Json::Type::array);
    if (offsets.items.size() != 2) {
        throw std::runtime_error("data_offsets is not a pair");
    }
    const uint64_t begin = uint64_t(json_integer(offsets.items[0], 0, INT64_MAX));
    const uint64_t end = uint64_t(json_integer(offsets.items[1], 0, INT64_MAX));
    if (end < begin) {
        throw std::runtime_error("data_offsets end before they begin");
    }
    tensor.offset = base + begin;
    tensor.bytes = end - begin;
    if (tensor.bytes != checked_product(tensor.elements(), info(tensor.dtype).bytes, "its byte size")) {
        throw std::runtime_error("its byte size does not match its shape");
    }
    return tensor;
}

void pread_exact(int fd, void *destination, uint64_t bytes, uint64_t offset, const std::string &path) {
    uint8_t *out = (uint8_t *)destination;
    while (bytes) {
        const size_t want = size_t(std::min<uint64_t>(bytes, 1ull << 30));
        const ssize_t got = pread(fd, out, want, off_t(offset));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("cannot read " + path + ": " + std::strerror(errno));
        }
        if (got == 0) {
            throw std::runtime_error("unexpected end of " + path);
        }
        out += got;
        offset += uint64_t(got);
        bytes -= uint64_t(got);
    }
}

} // namespace

const char *safetensors_dtype_name(uint32_t dtype) {
    return info(dtype).name;
}

size_t safetensors_dtype_bytes(uint32_t dtype) {
    return info(dtype).bytes;
}

uint64_t SafetensorsTensor::elements() const {
    uint64_t n = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        n = checked_product(n, shape[i], "its shape");
    }
    return n;
}

SafetensorsSet::SafetensorsSet(const char *directory) {
    try {
        open_all(directory);
    } catch (...) {
        close_files();
        throw;
    }
}

SafetensorsSet::~SafetensorsSet() {
    close_files();
}

void SafetensorsSet::close_files() {
    for (const SafetensorsFile &file : files_) {
        if (file.fd >= 0) {
            close(file.fd);
        }
    }
    files_.clear();
}

void SafetensorsSet::open_all(const char *directory) {
    struct stat status;
    if (stat(directory, &status) != 0) {
        throw std::runtime_error(std::string("cannot open checkpoint ") + directory + ": " + std::strerror(errno));
    }
    std::vector<std::string> paths;
    if (S_ISDIR(status.st_mode)) {
        DIR *dir = opendir(directory);
        if (!dir) {
            throw std::runtime_error(std::string("cannot list ") + directory + ": " + std::strerror(errno));
        }
        while (const dirent *entry = readdir(dir)) {
            const std::string name = entry->d_name;
            if (name.starts_with("model") && name.ends_with(".safetensors")) {
                paths.push_back(std::string(directory) + "/" + name);
            }
        }
        closedir(dir);
        std::sort(paths.begin(), paths.end());
    } else {
        paths.push_back(directory);
    }
    if (paths.empty()) {
        throw std::runtime_error(std::string("no model*.safetensors in ") + directory);
    }
    for (const std::string &path : paths) {
        const size_t total = shard_total(path);
        if (S_ISDIR(status.st_mode) && total && total != paths.size()) {
            throw std::runtime_error(std::string(directory) + " holds " + std::to_string(paths.size()) +
                                     " shards where " + path + " names " + std::to_string(total));
        }
        open_file(path);
    }
    std::sort(tensors_.begin(), tensors_.end(),
              [](const SafetensorsTensor &a, const SafetensorsTensor &b) { return a.name < b.name; });
    for (size_t i = 1; i < tensors_.size(); ++i) {
        if (tensors_[i].name == tensors_[i - 1].name) {
            throw std::runtime_error("tensor " + tensors_[i].name + " is in both " + files_[tensors_[i - 1].file].path +
                                     " and " + files_[tensors_[i].file].path);
        }
    }
}

void SafetensorsSet::open_file(const std::string &path) {
    SafetensorsFile file;
    file.path = path;
    file.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file.fd < 0) {
        throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    }
    files_.push_back(file);
    SafetensorsFile &f = files_.back();
    struct stat status;
    if (fstat(f.fd, &status) != 0) {
        throw std::runtime_error("cannot stat " + path + ": " + std::strerror(errno));
    }
    f.size = uint64_t(status.st_size);
    uint64_t header_bytes = 0;
    if (f.size < 8) {
        throw std::runtime_error(path + " is too small for a safetensors file");
    }
    pread_exact(f.fd, &header_bytes, 8, 0, path);
    if (header_bytes > 100 * 1024 * 1024 || 8 + header_bytes > f.size) {
        throw std::runtime_error(path + ": bad safetensors header size");
    }
    std::string header(size_t(header_bytes), '\0');
    pread_exact(f.fd, header.data(), header_bytes, 8, path);
    const uint64_t base = 8 + header_bytes;
    const uint32_t index = uint32_t(files_.size() - 1);

    Json json;
    try {
        json = parse_json(header);
        if (json.type != Json::Type::object) {
            throw std::runtime_error("not an object");
        }
        require_unique_fields(json);
    } catch (const std::exception &error) {
        throw std::runtime_error(path + ": bad safetensors header: " + error.what());
    }
    const size_t first = tensors_.size();
    for (const auto &[name, entry] : json.fields) {
        if (name == "__metadata__") {
            continue;
        }
        if (name.find('\0') != std::string::npos) {
            throw std::runtime_error(path + ": a tensor's name holds a NUL");
        }
        try {
            tensors_.push_back(parse_tensor(name, entry, base, index));
        } catch (const std::exception &error) {
            throw std::runtime_error(path + ": bad safetensors entry " + name + ": " + error.what());
        }
    }
    std::sort(tensors_.begin() + ptrdiff_t(first), tensors_.end(),
              [](const SafetensorsTensor &a, const SafetensorsTensor &b) { return a.offset < b.offset; });
    uint64_t data_end = base;
    for (size_t i = first; i < tensors_.size(); ++i) {
        if (tensors_[i].offset < data_end) {
            throw std::runtime_error(path + ": tensor " + tensors_[i].name + " overlaps " + tensors_[i - 1].name);
        }
        data_end = tensors_[i].offset + tensors_[i].bytes;
    }
    if (data_end != f.size) {
        throw std::runtime_error(path + ": file is " + std::to_string(f.size) + " bytes but its header ends at " +
                                 std::to_string(data_end) + " (incomplete download?)");
    }
}

const SafetensorsTensor *SafetensorsSet::find(std::string_view name) const {
    const auto it = std::lower_bound(tensors_.begin(), tensors_.end(), name,
                                     [](const SafetensorsTensor &t, std::string_view n) { return t.name < n; });
    if (it == tensors_.end() || it->name != name) {
        return nullptr;
    }
    return &*it;
}

namespace {

std::string describe(uint32_t dtype, std::span<const uint64_t> shape) {
    std::string text = std::string(safetensors_dtype_name(dtype)) + " [";
    for (size_t i = 0; i < shape.size(); ++i) {
        text += (i ? "," : "") + std::to_string(shape[i]);
    }
    return text + "]";
}

} // namespace

const SafetensorsTensor &SafetensorsSet::require(std::string_view name, uint32_t dtype,
                                                 std::span<const uint64_t> shape) const {
    const SafetensorsTensor *tensor = find(name);
    if (!tensor) {
        throw std::runtime_error("checkpoint has no tensor " + std::string(name) +
                                 " (is every shard fully downloaded?)");
    }
    const std::span<const uint64_t> found(tensor->shape, tensor->rank);
    if (tensor->dtype != dtype || !std::equal(found.begin(), found.end(), shape.begin(), shape.end())) {
        throw std::runtime_error("unsupported tensor " + std::string(name) + ": expected " + describe(dtype, shape) +
                                 ", found " + describe(tensor->dtype, found));
    }
    return *tensor;
}

void SafetensorsSet::read(const SafetensorsTensor &tensor, uint64_t offset, uint64_t bytes, void *destination) const {
    if (offset > tensor.bytes || bytes > tensor.bytes - offset) {
        throw std::runtime_error("read past the end of tensor " + tensor.name);
    }
    const SafetensorsFile &file = files_[tensor.file];
    pread_exact(file.fd, destination, bytes, tensor.offset + offset, file.path);
    bytes_read_ += bytes;
}

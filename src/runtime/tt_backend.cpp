// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "runtime/tt_backend.h"

#include "fw/constants.h"
#include "probes/dram_bench.h"
#include "dsl/abi.h"
#include "dsl/gpt_oss_layer.hpp"
#include "dsl/gpt_oss_logits.hpp"
#include "dsl/gpt_oss_matvec.hpp"
#include "decode/dsv41.h"
#include "decode/dsv41_dram.h"
#include "vision/dsv41_image_wire.h"
#include "runtime/dsv41_images.h"
#include "serve/dsv41_kv_share.h"
#include "prefill/dsv41_prefill_map.h"
#include "decode/dsv41_rope.h"
#include "serve/dsv41_sample.h"
#include "prefill/dsv41_sum_record.h"
#include "runtime/ep32.h"
#include "fw/eth_abi.h"
#include "probes/mcast_stress.h"
#include "gpt_oss/model.h"
#include "npf/npf_engram.h"
#include "npf/npf_live.h"
#include "npf/npf_place.h"
#include "npf/npf_replay.h"
#include "npf/npf_state.h"
#include "weights/requant.h"
#include "gpt_oss/tensor.h"
#include "gpt_oss/tokenizer.h"
#include "runtime/tt_matvec.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#include "common/ioctl.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

// fn(i) for every i below n over at most `limit` host threads; rethrows the first exception once every thread is
// done.
template<typename F> void host_threads(size_t limit, size_t n, const F &fn) {
    std::atomic<size_t> next = 0;
    std::exception_ptr error;
    std::mutex error_lock;
    std::vector<std::thread> threads;
    const size_t count = std::min(n, limit);
    for (size_t t = 0; t < count; ++t) {
        threads.emplace_back([&] {
            for (size_t i = next++; i < n; i = next++) {
                try {
                    fn(i);
                } catch (...) {
                    const std::lock_guard<std::mutex> hold(error_lock);
                    error = error ? error : std::current_exception();
                }
            }
        });
    }
    for (std::thread &thread : threads) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

// fn(i) for every i below n over the host's cores, for the proxies, the benches' data and startup's loads, never a
// launch's path.
template<typename F> void host_parallel(size_t n, const F &fn) {
    host_threads(std::max(1u, std::thread::hardware_concurrency()), n, fn);
}

void close_device_fd(int fd) {
    if (fd >= 0) {
        close(fd);
    }
}

constexpr uint64_t bar0_base = 0x100000000ull;
constexpr uint64_t bar4_base = 0x800000000ull;
constexpr uint32_t bar0_tlb_cfg_base = 0x1FC00000u;
constexpr uint64_t bar0_tlb_window_bytes = 2ull * 1024 * 1024;
constexpr uint64_t peer_bar_bytes = TtMeshConfig::tiles_per_chip * 2 * bar0_tlb_window_bytes;
constexpr uint32_t scratch_window = uint32_t(peer_bar_bytes / bar0_tlb_window_bytes);
constexpr uint32_t bar0_windows = scratch_window + 1;
constexpr uint64_t tile_reg_window_base = 0xFFA00000ull;
constexpr uint32_t bar4_first_tlb = 202, bar0_tlb_cfg_bytes = 12;
// The KMD's TLB register layout (blackhole.c): 202 2 MB and 8 4 GB configs, then a strided word per 2 MB id below 32.
constexpr uint32_t strided_tlbs = 32, strided_cfg_base = bar0_tlb_cfg_base + (bar4_first_tlb + 8) * bar0_tlb_cfg_bytes;
constexpr size_t bh_dram_channels = TT_BH_DRAM_CHANNELS;
// The runtime opens up to a Galaxy's chips; PCIe peer meshes use at most TtMeshConfig::max_chips of them.
constexpr size_t galaxy_chips = 32;
bool profiling_enabled = false;
constexpr uint64_t bh_dram_channel_window_bytes = 4ull * 1024 * 1024 * 1024;
constexpr uint32_t brisc_soft_reset_bit = 0x800;
constexpr uint32_t all_riscv_reset_bits = 0x47800;
constexpr uint32_t soft_reset_addr = 0xFFB121B0u;
constexpr uint32_t pcie_tile_coord = 19u | (24u << 6);
constexpr size_t gpt_oss_query_width = TT_GPT_OSS_QUERY_WIDTH;
constexpr size_t gpt_oss_kv_width = TT_GPT_OSS_KV_WIDTH;
constexpr size_t proxy_b_values_count = gpt_oss_query_width;
constexpr uint8_t brisc_program[] = {
#include "brisc.inc"
};
static_assert(sizeof(brisc_program) < TT_L1_SENTINEL_ADDR, "BRISC firmware overlaps the L1 command/control block");
constexpr uint8_t dsl_program[] = {
#include "dsl.inc"
};
static_assert(sizeof(dsl_program) <= DSL_FW_END, "DSL firmware overlaps its control block");
static_assert(TT_BFP4_STRIP_BYTES == requant_bfp4_strip_bytes,
              "firmware BFP4 strip size must match TTQ requant layout");
static_assert(TT_BFP8_STRIP_BYTES == requant_bfp8_strip_bytes,
              "firmware BFP8 strip size must match TTQ requant layout");

struct TensixShard {
    uint32_t coord = 0;
    uint32_t dram_channel = 0;
    uint32_t dram_coord = 0;
};

/* Translated coordinates. Shard 0 reaches physical DRAM row 1; the other endpoints
   are on their consuming tile's row, keeping bulk responses on separate NoC rows. */
constexpr std::array<TensixShard, TT_MAX_SHARDS> default_tensix_shards = {{
    {1 | (2 << 6), 0, 17 | (13 << 6)},
    {1 | (3 << 6), 1, 17 | (17 << 6)},
    {1 | (4 << 6), 2, 17 | (19 << 6)},
    {1 | (5 << 6), 3, 17 | (21 << 6)},
    {1 | (6 << 6), 7, 18 | (23 << 6)},
    {1 | (8 << 6), 6, 18 | (20 << 6)},
    {1 | (10 << 6), 5, 18 | (16 << 6)},
    {1 | (11 << 6), 4, 18 | (14 << 6)},
}};

static_assert(
    [] {
        constexpr uint32_t dram_rows[] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};
        for (size_t i = 0; i < default_tensix_shards.size(); ++i) {
            const auto &tile = default_tensix_shards[i];
            const uint32_t y = tile.dram_coord >> 6;
            if (y < 12 || y >= 24 || (tile.dram_coord & 63) != 17 + tile.dram_channel / 4 ||
                (y - 12) / 3 != tile.dram_channel % 4 || dram_rows[y - 12] != (i == 0 ? 1 : tile.coord >> 6)) {
                return false;
            }
            for (size_t j = 0; j < i; ++j) {
                if (tile.dram_channel == default_tensix_shards[j].dram_channel ||
                    (tile.coord >> 6) == (default_tensix_shards[j].coord >> 6)) {
                    return false;
                }
            }
        }
        return true;
    }(),
    "shards must own distinct DRAM channels and rows with matching endpoints");

void validate_mesh_config(TtMeshConfig mesh) {
    static_assert(TT_MAX_SHARDS == TtMeshConfig::tiles_per_chip);
    if (!mesh.valid()) {
        throw std::runtime_error("--tiles supports only 1, 8 or 32");
    }
}

constexpr uint64_t bar4_piece_bytes = 32ull << 20;
constexpr size_t bar4_pieces = 1024;

struct SiliconMapping {
    uint32_t id = TENSTORRENT_MAPPING_UNUSED;
    uint64_t base = 0;
    uint64_t size = 0;
    uint8_t *map = nullptr;
};

struct SiliconDevice {
    int fd = -1;
    SiliconMapping resource0_uc;
    // BAR0 again, write-combining: a window's memory at several times the uncached stores' rate
    // (silicon_pci_mem_wr_window).
    SiliconMapping resource0_wc;
    SiliconMapping resource2_wc;
    // The KMD's ids of the windows this process allocated: BAR0 window w is id window_base + w, DRAM channel window c
    // is id bar4_first_tlb + dram_window[c]. Addresses name the windows by w and c (silicon_bar_offset).
    uint32_t window_base = 0;
    std::array<uint32_t, 8> dram_window{};
    // BAR4 in pieces, each mapped on its first access (silicon_bar4_piece): the kernel takes seconds to map or unmap a
    // chip's whole 32 GB in 4 KB pages. A bench touches a few GB a chip, scattered: 32 MB pieces map a third of what
    // 256 MB ones did, and a Galaxy's 32,768 stay under the kernel's 65,530 mappings a process.
    mutable std::array<uint8_t *, bar4_pieces> bar4_piece{};
};

struct TtSimApi {
    void *handle = nullptr;
    void (*init)() = nullptr;
    void (*exit)() = nullptr;
    uint32_t (*pci_config_rd32)(uint32_t bdf, uint32_t offset) = nullptr;
    void (*pci_mem_rd_bytes)(uint64_t paddr, void *dst, uint32_t size) = nullptr;
    void (*pci_mem_wr_bytes)(uint64_t paddr, const void *src, uint32_t size) = nullptr;
    // Bytes into a BAR0 window's memory where the backend has a faster way than pci_mem_wr_bytes for them (none: it
    // has not): a tile's L1, never a register or a TLB config.
    void (*pci_mem_wr_window)(uint64_t paddr, const void *src, uint32_t size) = nullptr;
    void (*set_pci_dma_mem_callbacks)(void (*rd)(uint64_t paddr, void *dst, uint32_t size),
                                      void (*wr)(uint64_t paddr, const void *src, uint32_t size)) = nullptr;
    void (*clock)(uint32_t clocks) = nullptr;
};

struct TtFirmwareRuntime {
    TtFirmwareBackend backend = TtFirmwareBackend::sim;
    TtSimApi api;
    std::array<SiliconDevice, galaxy_chips> devices;
    struct ChipBars {
        uint64_t bar0 = 0;
        uint64_t bar4 = 0;
    };
    std::array<ChipBars, galaxy_chips> bars;
    std::array<uint32_t, galaxy_chips> worker_columns = [] {
        std::array<uint32_t, galaxy_chips> columns;
        columns.fill(1u);
        return columns;
    }();
    std::array<std::array<uint64_t, TtMeshConfig::max_chips>, TtMeshConfig::max_chips> peer_bars{};
    size_t chip_count = 0;
    bool sim_initialized = false;
    const std::byte *sim_embedding = nullptr;
    uint64_t sim_embedding_bytes = 0;
    std::byte *sim_logits = nullptr;
};

TtFirmwareRuntime *current_runtime;

uint32_t worker_coord(size_t chip, size_t local) {
    return (default_tensix_shards[local].coord & ~63u) | current_runtime->worker_columns[chip];
}

SiliconDevice *silicon_device(size_t chip = 0) {
    if (!current_runtime || current_runtime->backend != TtFirmwareBackend::silicon ||
        chip >= current_runtime->chip_count) {
        return nullptr;
    }
    return &current_runtime->devices[chip];
}

const TtFirmwareRuntime::ChipBars &chip_bars(size_t chip) {
    if (!current_runtime || chip >= current_runtime->chip_count) {
        throw std::runtime_error("PCI access to an unopened chip");
    }
    return current_runtime->bars[chip];
}

// Aligned spans in 32-byte loads: an uncached load is a PCIe read round trip whatever its width.
void copy_from_mmio_scalar(void *dst, const volatile uint8_t *src, uint32_t size) {
    if ((((uintptr_t)src | size) & 31u) == 0) {
        auto *d = (__m256i *)dst;
        const volatile auto *s = (const volatile __m256i *)src;
        for (uint32_t i = 0; i < size / 32; ++i) {
            _mm256_storeu_si256(d + i, s[i]);
        }
    } else if ((((uintptr_t)dst | (uintptr_t)src | size) & 3u) == 0) {
        auto *d = (uint32_t *)dst;
        const volatile auto *s = (const volatile uint32_t *)src;
        for (uint32_t i = 0; i < size / 4; ++i) {
            d[i] = s[i];
        }
    } else {
        auto *d = (uint8_t *)dst;
        for (uint32_t i = 0; i < size; ++i) {
            d[i] = src[i];
        }
    }
}

void copy_to_mmio_scalar(volatile uint8_t *dst, const void *src, uint32_t size) {
    if ((((uintptr_t)dst | (uintptr_t)src | size) & 3u) == 0) {
        volatile auto *d = (volatile uint32_t *)dst;
        const auto *s = (const uint32_t *)src;
        for (uint32_t i = 0; i < size / 4; ++i) {
            d[i] = s[i];
        }
    } else {
        const auto *s = (const uint8_t *)src;
        for (uint32_t i = 0; i < size; ++i) {
            dst[i] = s[i];
        }
    }
}

void copy_to_mmio_wc(volatile uint8_t *dst, const void *src, uint32_t size) {
    while (((uintptr_t)dst & 31u) != 0 && size >= 32) {
        if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0) {
            *(volatile uint32_t *)dst = *(const uint32_t *)src;
            dst += 4;
            src = (const uint8_t *)src + 4;
            size -= 4;
        } else {
            *dst++ = *(const uint8_t *)src;
            src = (const uint8_t *)src + 1;
            --size;
        }
    }
    if (((uintptr_t)dst & 31u) == 0 && size >= 32) {
        const uint32_t vectors = size / 32;
        volatile auto *d = (volatile __m256i *)dst;
        const auto *s = (const __m256i *)src;
        for (uint32_t i = 0; i < vectors; ++i) {
            d[i] = _mm256_loadu_si256(s + i);
        }
        const uint32_t bytes = vectors * 32;
        dst += bytes;
        src = (const uint8_t *)src + bytes;
        size -= bytes;
    }
    if (size == 0) {
        return;
    }
    copy_to_mmio_scalar(dst, src, size);
}

struct SiliconAddress {
    volatile uint8_t *ptr;
    bool wc;
};

// Offset `offset` of BAR0 (or with `bar4`, BAR4) as tt-lab's window numbers name it, at the KMD ids `device`
// allocated: its BAR0 windows, their TLB configs and its DRAM channel windows move to those ids. Throws for anything
// else, since the rest of BAR0 belongs to the device's other clients.
uint64_t silicon_bar_offset(const SiliconDevice &device, uint64_t offset, uint32_t size, bool bar4) {
    if (bar4) {
        constexpr uint64_t window = bh_dram_channel_window_bytes;
        if (offset / window >= bh_dram_channels || offset % window + size > window) {
            throw std::runtime_error("silicon BAR4 access outside tt-lab's DRAM channel windows");
        }
        return uint64_t(device.dram_window[offset / window]) * window + offset % window;
    }
    if (offset + size <= bar0_windows * bar0_tlb_window_bytes) {
        return offset + uint64_t(device.window_base) * bar0_tlb_window_bytes;
    }
    const uint64_t cfg_end = bar0_tlb_cfg_base + uint64_t(bar4_first_tlb + bh_dram_channels) * bar0_tlb_cfg_bytes;
    if (offset < bar0_tlb_cfg_base || offset + size > cfg_end) {
        throw std::runtime_error("silicon BAR0 access outside tt-lab's windows and TLB configs");
    }
    const uint64_t tlb = (offset - bar0_tlb_cfg_base) / bar0_tlb_cfg_bytes;
    const uint64_t word = (offset - bar0_tlb_cfg_base) % bar0_tlb_cfg_bytes;
    if (word + size > bar0_tlb_cfg_bytes || (tlb >= bar0_windows && tlb < bar4_first_tlb)) {
        throw std::runtime_error("silicon access to TLB config " + std::to_string(tlb) + ", not tt-lab's");
    }
    const uint64_t id =
        tlb < bar0_windows ? device.window_base + tlb : bar4_first_tlb + device.dram_window[tlb - bar4_first_tlb];
    return bar0_tlb_cfg_base + id * bar0_tlb_cfg_bytes + word;
}

// Piece `piece` of the device's BAR4, mapped on its first access.
uint8_t *silicon_bar4_piece(const SiliconDevice &device, uint64_t piece) {
    std::atomic_ref<uint8_t *> map(device.bar4_piece[piece]);
    if (uint8_t *p = map.load(std::memory_order_acquire)) {
        return p;
    }
    static std::mutex lock;
    const std::lock_guard<std::mutex> hold(lock);
    if (uint8_t *p = map.load(std::memory_order_acquire)) {
        return p;
    }
    void *p = mmap(nullptr, bar4_piece_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, device.fd,
                   off_t(device.resource2_wc.base + piece * bar4_piece_bytes));
    if (p == MAP_FAILED) {
        throw std::runtime_error("cannot mmap BAR4 piece " + std::to_string(piece) + ": " + std::strerror(errno));
    }
    map.store((uint8_t *)p, std::memory_order_release);
    return (uint8_t *)p;
}

SiliconAddress silicon_pci_mem_ptr(uint64_t paddr, uint32_t size) {
    const size_t chip = size_t(paddr >> 36);
    const SiliconDevice *device = silicon_device(chip);
    if (!device) {
        throw std::runtime_error("silicon PCI memory access to an unopened chip");
    }
    const auto &bars = chip_bars(chip);
    const auto in_mapping = [&](const SiliconMapping &mapping, uint64_t base) {
        return paddr >= base && size <= mapping.size && paddr - base <= mapping.size - size;
    };
    if (in_mapping(device->resource0_uc, bars.bar0)) {
        const uint64_t offset = silicon_bar_offset(*device, paddr - bars.bar0, size, false);
        if (offset + size > device->resource0_uc.size) {
            throw std::runtime_error("silicon BAR0 window past its mapping");
        }
        return {device->resource0_uc.map + offset, false};
    }
    if (in_mapping(device->resource2_wc, bars.bar4)) {
        const uint64_t offset = silicon_bar_offset(*device, paddr - bars.bar4, size, true);
        if (offset + size > device->resource2_wc.size || offset % bar4_piece_bytes + size > bar4_piece_bytes) {
            throw std::runtime_error("silicon BAR4 access past its mapping or across one of its 32 MB pieces");
        }
        return {silicon_bar4_piece(*device, offset / bar4_piece_bytes) + offset % bar4_piece_bytes, true};
    }
    throw std::runtime_error("silicon PCI memory address is outside mapped BARs");
}

void silicon_pci_mem_rd_bytes(uint64_t paddr, void *dst, uint32_t size) {
    copy_from_mmio_scalar(dst, silicon_pci_mem_ptr(paddr, size).ptr, size);
}

void silicon_pci_mem_wr_bytes(uint64_t paddr, const void *src, uint32_t size) {
    const SiliconAddress target = silicon_pci_mem_ptr(paddr, size);
    if (target.wc) {
        copy_to_mmio_wc(target.ptr, src, size);
    } else {
        copy_to_mmio_scalar(target.ptr, src, size);
    }
    _mm_sfence();
}

// Bytes into one of tt-lab's BAR0 windows through the BAR's write-combining mapping, flushed before the return: the
// window's memory takes them in no order within the call, and what is written behind the call lands behind them.
void silicon_pci_mem_wr_window(uint64_t paddr, const void *src, uint32_t size) {
    const size_t chip = size_t(paddr >> 36);
    const SiliconDevice *device = silicon_device(chip);
    if (!device) {
        throw std::runtime_error("silicon PCI memory access to an unopened chip");
    }
    const uint64_t bar0 = chip_bars(chip).bar0, windows = bar0_windows * bar0_tlb_window_bytes;
    if (paddr < bar0 || paddr - bar0 >= windows || size > windows - (paddr - bar0)) {
        throw std::runtime_error("silicon write-combining access outside tt-lab's BAR0 windows");
    }
    copy_to_mmio_wc(device->resource0_wc.map + silicon_bar_offset(*device, paddr - bar0, size, false), src, size);
    _mm_sfence();
}

void silicon_clock(uint32_t) {}

struct DramRegion {
    uint32_t channel = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
};

struct TtqTensor {
    std::string name;
    uint32_t format = 0;
    std::vector<uint64_t> shape;
    const std::byte *data = nullptr;
    uint64_t size = 0;
    std::array<uint32_t, TT_MAX_GLOBAL_SHARDS> stripe_channel = {};
    std::array<uint64_t, TT_MAX_GLOBAL_SHARDS> stripe_offset = {};
    std::array<DramRegion, TtMeshConfig::max_chips> chip_regions = {};
    bool dram_striped = false;
    bool dram_loaded = false;
};

struct DramCursor {
    explicit DramCursor(TtMeshConfig mesh) : offset(mesh.chip_count() * bh_dram_channels) {
        validate_mesh_config(mesh);
    }
    std::vector<uint64_t> offset;
};

class TtqFile {
  public:
    explicit TtqFile(const char *path) {
        fd_ = open(path, O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("cannot open TTQ file " + std::string(path) + ": " + std::strerror(errno));
        }

        struct stat status{};
        if (fstat(fd_, &status) != 0) {
            throw std::runtime_error("cannot stat TTQ file " + std::string(path) + ": " + std::strerror(errno));
        }
        if (status.st_size < 0 || uint64_t(status.st_size) > SIZE_MAX) {
            throw std::runtime_error("TTQ file is too large");
        }
        size_ = size_t(status.st_size);
        void *mapping = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapping == MAP_FAILED) {
            throw std::runtime_error("cannot mmap TTQ file " + std::string(path) + ": " + std::strerror(errno));
        }
        bytes_ = (const std::byte *)mapping;
        parse();
    }

    ~TtqFile() {
        if (bytes_) {
            munmap((void *)bytes_, size_);
        }
        if (fd_ >= 0) {
            close(fd_);
        }
    }

    TtqFile(const TtqFile &) = delete;
    TtqFile &operator=(const TtqFile &) = delete;

    const TtqTensor &tensor(std::string_view name) const {
        const auto found = index_.find(std::string(name));
        if (found == index_.end()) {
            throw std::runtime_error("missing TTQ tensor " + std::string(name));
        }
        return tensors_[found->second];
    }

    std::vector<TtqTensor> &tensors() {
        return tensors_;
    }

    size_t layer_count() const {
        return layer_count_;
    }

    size_t expert_count() const {
        return expert_count_;
    }

    void validate_model(const GgufFile &file) const {
        if (file.string("general.architecture") != "gpt-oss" ||
            file.integer("gpt-oss.embedding_length") != TT_GPT_OSS_DIM ||
            file.integer("gpt-oss.block_count") != layer_count_ ||
            file.integer("gpt-oss.expert_count") != expert_count_) {
            throw std::runtime_error("GGUF model shape does not match TTQ");
        }
    }

  private:
    void require_range(uint64_t offset, uint64_t size) const {
        if (offset > size_ || size > size_ - offset) {
            throw std::runtime_error("TTQ record points outside file");
        }
    }

    void parse() {
        require_range(0, sizeof(TtqHeader));
        TtqHeader header;
        std::memcpy(&header, bytes_, sizeof(header));
        const char expected_magic[8] = {'T', 'T', 'L', 'B', 'Q', 'N', 'T', '1'};

        if (std::memcmp(header.magic, expected_magic, sizeof(expected_magic)) != 0) {
            throw std::runtime_error("TTQ file has wrong magic; expected TTLBQNT1");
        }
        const bool model = (header.model == 20 && header.layer_count == TT_GPT_OSS_20B_LAYERS &&
                            header.expert_count == TT_GPT_OSS_20B_EXPERTS) ||
                           (header.model == 120 && header.layer_count == TT_GPT_OSS_120B_LAYERS &&
                            header.expert_count == TT_GPT_OSS_120B_EXPERTS);
        if (header.version != 1 || !model || header.dim != TT_GPT_OSS_DIM || header.vocab != TT_GPT_OSS_VOCAB) {
            throw std::runtime_error("unsupported TTQ file version/model/shape");
        }
        layer_count_ = header.layer_count;
        expert_count_ = header.expert_count;
        require_range(header.directory_offset, uint64_t(header.tensor_count) * sizeof(TtqRecord));
        const std::byte *records = bytes_ + header.directory_offset;
        tensors_.resize(header.tensor_count);
        for (uint32_t i = 0; i < header.tensor_count; ++i) {
            TtqRecord record;
            std::memcpy(&record, records + uint64_t(i) * sizeof(TtqRecord), sizeof(record));
            require_range(record.offset, record.size);
            if (record.format == 4) {
                throw std::runtime_error("obsolete output-axis BFP8 TTQ; requant with the current writer");
            }
            size_t name_size = 0;
            while (name_size < ttq_name_bytes && record.name[name_size]) {
                ++name_size;
            }
            if (name_size == ttq_name_bytes) {
                throw std::runtime_error("unterminated TTQ tensor name");
            }
            if (record.rank > 4) {
                throw std::runtime_error("TTQ tensor rank is too large");
            }
            TtqTensor &tensor = tensors_[i];
            tensor.name.assign(record.name, name_size);
            tensor.format = record.format;
            tensor.shape.resize(record.rank);
            for (uint32_t d = 0; d < record.rank; ++d) {
                tensor.shape[d] = record.shape[d];
            }
            tensor.data = bytes_ + record.offset;
            tensor.size = record.size;
            index_.emplace(tensor.name, i);
        }
    }

    int fd_ = -1;
    size_t size_ = 0;
    size_t layer_count_ = 0;
    size_t expert_count_ = 0;
    const std::byte *bytes_ = nullptr;
    std::vector<TtqTensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
};

template<class T> void load_symbol(TtSimApi &api, T &dst, const char *name) {
    dlerror();
    dst = (T)dlsym(api.handle, name);
    const char *error = dlerror();
    if (error || !dst) {
        throw std::runtime_error("missing libttsim symbol " + std::string(name));
    }
}

bool ttsim_peer_address(uint64_t paddr, uint32_t size) {
    if (!current_runtime) {
        return false;
    }
    // Peer DMA targets the BAR0 L1/register windows, not host pointers.
    for (size_t chip = 0; chip < current_runtime->chip_count; ++chip) {
        const uint64_t base = chip_bars(chip).bar0;
        if (paddr >= base && size <= peer_bar_bytes && paddr - base <= peer_bar_bytes - size) {
            return true;
        }
    }
    return false;
}

constexpr uint64_t sim_embedding_noc_base = 0x800000000000ull;
constexpr uint64_t sim_logits_noc_base = 0x900000000000ull;
constexpr uint64_t dma_logits_bytes = TT_GPT_OSS_VOCAB * sizeof(uint16_t);

void ttsim_dma_rd_bytes(uint64_t paddr, void *dst, uint32_t size) {
    if (ttsim_peer_address(paddr, size)) {
        current_runtime->api.pci_mem_rd_bytes(paddr, dst, size);
        return;
    }
    const uint64_t at = paddr - sim_embedding_noc_base;
    if (!current_runtime || !current_runtime->sim_embedding || paddr < sim_embedding_noc_base ||
        at > current_runtime->sim_embedding_bytes || size > current_runtime->sim_embedding_bytes - at) {
        throw std::runtime_error("device read host memory outside the embedding table");
    }
    std::memcpy(dst, current_runtime->sim_embedding + at, size);
}

void ttsim_dma_wr_bytes(uint64_t paddr, const void *src, uint32_t size) {
    if (ttsim_peer_address(paddr, size)) {
        current_runtime->api.pci_mem_wr_bytes(paddr, src, size);
        return;
    }
    const uint64_t at = paddr - sim_logits_noc_base;
    if (!current_runtime || !current_runtime->sim_logits || paddr < sim_logits_noc_base || at > dma_logits_bytes ||
        size > dma_logits_bytes - at) {
        throw std::runtime_error("device wrote host memory outside the logits buffer");
    }
    std::memcpy(current_runtime->sim_logits + at, src, size);
}

void write_u32(TtSimApi &api, uint64_t addr, uint32_t value) {
    api.pci_mem_wr_bytes(addr, &value, sizeof(value));
}

uint32_t read_u32(TtSimApi &api, uint64_t addr) {
    uint32_t value = 0;
    api.pci_mem_rd_bytes(addr, &value, sizeof(value));
    return value;
}

uint32_t dram_coord(size_t channel) {
    return tt_bh_dram_coord(uint32_t(channel % bh_dram_channels), 0u);
}

// The DRAM channel whose endpoint is at `coord` (x 17 or 18, three endpoint rows per channel from row 12), if any.
std::optional<uint32_t> dram_channel_at(uint32_t coord) {
    const uint32_t x = coord & 63u, y = coord >> 6;
    if ((x != 17u && x != 18u) || y < 12u || y >= 24u) {
        return std::nullopt;
    }
    return (x - 17u) * 4u + (y - 12u) / 3u;
}

uint32_t dram_coord(size_t channel, size_t shard) {
    if (channel / bh_dram_channels != shard / TtMeshConfig::tiles_per_chip) {
        throw std::runtime_error("firmware DRAM reference crosses chips");
    }
    const auto &tile = default_tensix_shards[shard % TtMeshConfig::tiles_per_chip];

    return channel % bh_dram_channels == tile.dram_channel ? tile.dram_coord : dram_coord(channel);
}

void write_tlb_cfg(TtSimApi &api, size_t chip, uint32_t tlb, uint32_t cfg0, uint32_t cfg1, uint32_t cfg2) {
    const uint64_t cfg_addr = chip_bars(chip).bar0 + bar0_tlb_cfg_base + uint64_t(tlb * 3) * 4;
    write_u32(api, cfg_addr + 0, cfg0);
    write_u32(api, cfg_addr + 4, cfg1);
    write_u32(api, cfg_addr + 8, cfg2);
}

// A BAR 0 window onto `coord` over NoC `noc`: noc_sel is TLB bit 67 (PCIExpressTile/HostToDeviceTLBs.md). Translated
// coordinates name the same tile on both NoCs.
void configure_bar0_window_on(TtSimApi &api, size_t chip, uint32_t window, uint32_t coord, uint64_t local_addr,
                              uint32_t noc) {
    const uint64_t addr_bits = local_addr >> 21;
    const uint32_t cfg0 = uint32_t(addr_bits);
    const uint32_t cfg1 = uint32_t(addr_bits >> 32) | (coord << 11);
    write_tlb_cfg(api, chip, window, cfg0, cfg1, noc << 3);
}

void configure_bar0_window(TtSimApi &api, size_t chip, uint32_t window, uint32_t coord, uint64_t local_addr) {
    configure_bar0_window_on(api, chip, window, coord, local_addr, 0u);
}

void configure_bar4_window(TtSimApi &api, size_t chip, uint32_t window, uint32_t coord, uint64_t local_addr) {
    write_tlb_cfg(api, chip, bar4_first_tlb + window, uint32_t(local_addr >> 32), coord, 0);
}

void configure_tile_windows(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const size_t chip = shard / TtMeshConfig::tiles_per_chip;
        const size_t local = shard % TtMeshConfig::tiles_per_chip;
        configure_bar0_window(api, chip, uint32_t(local * 2), worker_coord(chip, local), 0);
        configure_bar0_window(api, chip, uint32_t(local * 2 + 1), worker_coord(chip, local), tile_reg_window_base);
    }
}

void configure_dram_windows(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        for (size_t channel = 0; channel < bh_dram_channels; ++channel) {
            configure_bar4_window(api, chip, uint32_t(channel), dram_coord(channel), 0);
        }
    }
}

uint64_t tile_l1_addr(size_t shard, uint32_t addr) {
    return chip_bars(shard / TtMeshConfig::tiles_per_chip).bar0 +
           uint64_t((shard % TtMeshConfig::tiles_per_chip) * 2) * bar0_tlb_window_bytes + addr;
}

uint64_t tile_reg_addr(size_t shard, uint32_t addr) {
    return chip_bars(shard / TtMeshConfig::tiles_per_chip).bar0 +
           uint64_t((shard % TtMeshConfig::tiles_per_chip) * 2 + 1) * bar0_tlb_window_bytes + uint64_t(addr) -
           tile_reg_window_base;
}

void configure_worker_placement(TtSimApi &api, TtMeshConfig mesh) {
    if (mesh.chip_count() == 1) {
        return;
    }
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        const size_t shard = chip * TtMeshConfig::tiles_per_chip;
        const auto reg = [&](uint32_t offset) { return read_u32(api, tile_reg_addr(shard, 0xFFB20000u + offset)); };
        const auto translated_x = [&](uint32_t x) { return (reg(0x118u + x / 6u * 4u) >> (x % 6u * 5u)) & 31u; };
        if (!(reg(0x100u) & (1u << 14)) || reg(0x150u) != 0 || reg(0x154u) != 3) {
            throw std::runtime_error("unexpected worker coordinate translation configuration");
        }
        const uint32_t pcie_column = translated_x(19u);
        const uint32_t harvested = reg(0x108u);
        uint32_t column = 0;
        uint32_t fallback = 0;
        for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
            const uint32_t physical = translated_x(x);
            if (physical < 1u || physical > 16u || physical == 8u || physical == 9u || (harvested & (1u << physical))) {
                continue;
            }
            if (!fallback) {
                fallback = x;
            }
            if (physical == pcie_column) {
                column = x;
            }
        }
        if (!column) {
            if (!fallback) {
                throw std::runtime_error("no active Tensix column available");
            }
            column = fallback;
            std::fprintf(stderr,
                         "warning: chip %zu PCIe-aligned physical Tensix column %u is unavailable (harvested); "
                         "using logical column %u (physical %u), which may reduce PCIe performance\n",
                         chip, pcie_column, column, translated_x(column));
        }
        const uint32_t physical = translated_x(column);
        current_runtime->worker_columns[chip] = column;
        // Use the bootstrap register window to verify every candidate before starting firmware.
        for (size_t local = 0; local < TtMeshConfig::tiles_per_chip; ++local) {
            const uint32_t coord = worker_coord(chip, local);
            configure_bar0_window(api, chip, 1u, coord, tile_reg_window_base);
            if ((reg(0x44u) & 4095u) != ((coord & ~63u) | physical) || (reg(0x148u) & 4095u) != coord ||
                (reg(0x108u) & (1u << physical)) || (reg(0x110u) & (1u << (coord >> 6)))) {
                throw std::runtime_error("worker placement failed physical/logical/harvesting verification");
            }
        }
    }
    configure_tile_windows(api, mesh);
}

uint64_t dram_addr(size_t channel, uint64_t offset) {
    return chip_bars(channel / bh_dram_channels).bar4 +
           uint64_t(channel % bh_dram_channels) * bh_dram_channel_window_bytes + offset;
}

void write_mesh_config_to_l1(TtSimApi &api, TtMeshConfig mesh) {
    static_assert(TtMeshConfig::max_chips - 1 <= TtMeshConfig::tiles_per_chip);
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_INDEX_ADDR), uint32_t(shard));
        write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_COUNT_ADDR), uint32_t(mesh.shard_count));
        write_u32(api, tile_l1_addr(shard, TT_L1_PEER_INDEX_ADDR), uint32_t(shard % TtMeshConfig::tiles_per_chip));
        write_u32(api, tile_l1_addr(shard, TT_L1_PEER_COUNT_ADDR), uint32_t(mesh.local_shard_count()));
        TtPcieExchange exchange{};
        const size_t chip = shard / TtMeshConfig::tiles_per_chip;
        const size_t courier = shard % TtMeshConfig::tiles_per_chip;
        if (courier + 1 < mesh.chip_count()) {
            const uint64_t offset = courier * 2 * bar0_tlb_window_bytes;
            const uint64_t send = current_runtime->peer_bars[chip][(chip + courier + 1) % mesh.chip_count()] + offset;
            const uint64_t source =
                current_runtime->peer_bars[chip][(chip + mesh.chip_count() - courier - 1) % mesh.chip_count()] + offset;
            exchange.send_lo = uint32_t(send);
            exchange.send_hi = uint32_t(send >> 32);
            exchange.source_lo = uint32_t(source);
            exchange.source_hi = uint32_t(source >> 32);
            exchange.coord = pcie_tile_coord;
        }
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_PCIE_EXCHANGE_ADDR), &exchange, sizeof(exchange));
        for (size_t peer = 0; peer < TT_MAX_SHARDS; ++peer) {
            write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_COORD_ADDR + uint32_t(peer * sizeof(uint32_t))),
                      worker_coord(chip, peer));
        }
    }
}

uint64_t align_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

// fn(done, chunk) over `size` bytes at `offset` of a channel's memory, a chunk at a time.
template<typename F> void dram_chunks(uint32_t channel, uint64_t offset, uint64_t size, const F &fn) {
    constexpr uint64_t chunk_size = bar4_piece_bytes;
    if (offset + size > TT_BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("DRAM access of " + std::to_string(size) + " bytes at " + std::to_string(offset) +
                                 " runs past channel " + std::to_string(channel) + "'s memory");
    }
    uint64_t copied = 0;
    while (copied < size) {
        const uint64_t remaining = size - copied;
        // Chunks end on the boundaries of BAR4's pieces, so none crosses one.
        const uint32_t chunk = uint32_t(std::min(remaining, chunk_size - (offset + copied) % chunk_size));
        fn(copied, chunk);
        copied += chunk;
    }
}

void write_dram_bytes(TtSimApi &api, uint32_t channel, uint64_t offset, const std::byte *data, uint64_t size) {
    dram_chunks(channel, offset, size, [&](uint64_t copied, uint32_t chunk) {
        api.pci_mem_wr_bytes(dram_addr(channel, offset + copied), data + copied, chunk);
    });
}

// A channel's bytes through its own window, as they are written: no window to move, so threads on different channels
// may read at once.
void read_dram_bytes(TtSimApi &api, uint32_t channel, uint64_t offset, std::byte *data, uint64_t size) {
    dram_chunks(channel, offset, size, [&](uint64_t copied, uint32_t chunk) {
        api.pci_mem_rd_bytes(dram_addr(channel, offset + copied), data + copied, chunk);
    });
}

// Maps the BAR4 pieces that `size` bytes at `offset` of a channel's memory lie in, with no access to the device: a
// process's first access to a piece maps it (silicon_bar4_piece), which the first read or write there would wait
// for. The simulator has no pieces.
void map_dram_bytes(TtSimApi &api, uint32_t channel, uint64_t offset, uint64_t size) {
    if (api.pci_mem_rd_bytes != silicon_pci_mem_rd_bytes) {
        return;
    }
    dram_chunks(channel, offset, size, [&](uint64_t copied, uint32_t chunk) {
        (void)silicon_pci_mem_ptr(dram_addr(channel, offset + copied), chunk);
    });
}

void validate_bfp_tensor_strip_geometry(const TtqTensor &tensor) {
    uint64_t strip_bytes = 0;
    constexpr uint64_t strips_per_expert = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM;
    const char *format_name = nullptr;

    if (tensor.format == ttq_format_bfp4_strip) {
        strip_bytes = TT_BFP4_STRIP_BYTES;
        format_name = "BFP4";
    } else if (tensor.format == ttq_format_bfp8_strip) {
        strip_bytes = TT_BFP8_STRIP_BYTES;
        format_name = "BFP8";
    } else {
        return;
    }
    if ((tensor.size % strip_bytes) != 0) {
        throw std::runtime_error(std::string(format_name) +
                                 " tensor is not a whole number of 2880x16 strips: " + tensor.name);
    }
    if (tensor.shape.size() != 3 || tensor.shape[0] != TT_GPT_OSS_DIM || tensor.shape[1] != TT_GPT_OSS_DIM ||
        (tensor.shape[2] != TT_GPT_OSS_20B_EXPERTS && tensor.shape[2] != TT_GPT_OSS_120B_EXPERTS)) {
        throw std::runtime_error(std::string(format_name) + " tensor has unsupported silicon geometry: " + tensor.name);
    }
    if (tensor.size / strip_bytes != strips_per_expert * tensor.shape[2]) {
        throw std::runtime_error(std::string(format_name) +
                                 " tensor has unexpected silicon strip count: " + tensor.name);
    }
}

bool is_fp32_bias(const TtqTensor &tensor) {
    return tensor.name.ends_with("attn_q.bias") || tensor.name.ends_with("attn_k.bias") ||
           tensor.name.ends_with("attn_output.bias") || tensor.name.ends_with("ffn_gate_inp.bias");
}

bool should_preload_ttq_tensor(const TtqTensor &tensor) {
    return tensor.format != ttq_format_bfp4_strip && !is_fp32_bias(tensor);
}

bool should_widen_to_f32(const TtqTensor &tensor) {
    return tensor.format == ttq_format_bf16_linear && tensor.name.ends_with("_norm.weight");
}

bool is_bfp8_expert_weight(const TtqTensor &tensor) {
    if (tensor.format != ttq_format_bfp8_strip) {
        return false;
    }
    return tensor.name.ends_with("ffn_gate_exps.weight.bfp8") || tensor.name.ends_with("ffn_up_exps.weight.bfp8") ||
           tensor.name.ends_with("ffn_down_exps.weight.bfp8");
}

bool is_output_weight(const TtqTensor &tensor) {
    return tensor.name == "output.weight";
}

bool is_attention_output_weight(const TtqTensor &tensor) {
    return tensor.name.ends_with("attn_output.weight");
}

bool is_qkv_projection_weight(const TtqTensor &tensor) {
    return tensor.name.ends_with("attn_q.weight") || tensor.name.ends_with("attn_k.weight") ||
           tensor.name.ends_with("attn_v.weight");
}

bool is_expert_down_weight(const TtqTensor &tensor) {
    return tensor.name.ends_with("ffn_down_exps.weight.bfp8");
}

bool is_router_weight(const TtqTensor &tensor) {
    return tensor.format == ttq_format_bf16_tensix && tensor.name.ends_with("ffn_gate_inp.weight");
}

DramRegion alloc_dram_region_in_channel(DramCursor &cursor, uint32_t channel, uint64_t size, uint64_t alignment) {
    if (channel >= cursor.offset.size()) {
        throw std::runtime_error("DRAM allocation channel is outside the mesh");
    }
    uint64_t offset = align_u64(cursor.offset[channel], alignment);

    if (size > TT_BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("requested simulator DRAM allocation is larger than one channel");
    }
    if (offset > TT_BH_DRAM_CHANNEL_BYTES || size > TT_BH_DRAM_CHANNEL_BYTES - offset) {
        const uint64_t available = offset < TT_BH_DRAM_CHANNEL_BYTES ? TT_BH_DRAM_CHANNEL_BYTES - offset : 0;

        throw std::runtime_error("simulator DRAM allocation of " + std::to_string(size >> 20) +
                                 " MiB does not fit in channel " + std::to_string(channel) + " (" +
                                 std::to_string(available >> 20) + " MiB free)");
    }

    DramRegion region;
    region.channel = channel;
    region.offset = offset;
    region.size = size;
    cursor.offset[channel] = offset + size;
    return region;
}

DramRegion alloc_dram_region(DramCursor &cursor, uint64_t size, uint64_t alignment, size_t chip = 0) {
    if (chip >= cursor.offset.size() / bh_dram_channels) {
        throw std::runtime_error("DRAM allocation chip is outside the mesh");
    }
    const size_t first = chip * bh_dram_channels;
    const size_t end = first + bh_dram_channels;
    size_t chosen = end;

    if (size > TT_BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("requested simulator DRAM allocation is larger than one channel");
    }
    for (size_t channel = first; channel < end; ++channel) {
        const uint64_t offset = align_u64(cursor.offset[channel], alignment);

        if (offset <= TT_BH_DRAM_CHANNEL_BYTES && size <= TT_BH_DRAM_CHANNEL_BYTES - offset) {
            if (chosen == end || offset < align_u64(cursor.offset[chosen], alignment)) {
                chosen = channel;
            }
        }
    }
    if (chosen == end) {
        throw std::runtime_error("DRAM allocations do not fit in chip " + std::to_string(chip));
    }
    return alloc_dram_region_in_channel(cursor, uint32_t(chosen), size, alignment);
}

void report_dram_usage(const DramCursor &cursor) {
    const auto peak = std::max_element(cursor.offset.begin(), cursor.offset.end());

    std::fprintf(stderr, "peak %.1f of %.0f MiB (channel %zu)\n", double(*peak) / (1024.0 * 1024.0),
                 double(TT_BH_DRAM_CHANNEL_BYTES) / (1024.0 * 1024.0), size_t(peak - cursor.offset.begin()));
}

uint32_t shard_dram_channel(size_t shard) {
    return uint32_t(shard / TtMeshConfig::tiles_per_chip * bh_dram_channels) +
           default_tensix_shards[shard % TtMeshConfig::tiles_per_chip].dram_channel;
}

void preload_embedding_stripes(TtSimApi &api, TtqTensor &tensor, DramCursor &cursor, TtMeshConfig mesh) {
    constexpr uint64_t row_bytes = TT_GPT_OSS_DIM * sizeof(uint16_t);
    const uint64_t stripe_bytes = (TT_GPT_OSS_VOCAB / mesh.shard_count) * row_bytes;

    if (tensor.format != ttq_format_bf16_linear || tensor.shape.size() != 2 || tensor.shape[0] != TT_GPT_OSS_DIM ||
        tensor.shape[1] != TT_GPT_OSS_VOCAB || tensor.size != TT_GPT_OSS_VOCAB * row_bytes) {
        throw std::runtime_error("token embedding has unsupported geometry");
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const DramRegion region =
            mesh.shard_count == 1 ? alloc_dram_region(cursor, stripe_bytes, 64)
                                  : alloc_dram_region_in_channel(cursor, shard_dram_channel(shard), stripe_bytes, 64);

        write_dram_bytes(api, region.channel, region.offset, tensor.data + shard * stripe_bytes, stripe_bytes);
        tensor.stripe_channel[shard] = region.channel;
        tensor.stripe_offset[shard] = region.offset;
    }
    tensor.dram_striped = true;
    tensor.dram_loaded = true;
}

void preload_tensor_per_chip(TtSimApi &api, TtqTensor &tensor, DramCursor &cursor, TtMeshConfig mesh,
                             const std::byte *data, uint64_t bytes) {
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        const DramRegion region = alloc_dram_region(cursor, bytes, 64, chip);
        tensor.chip_regions[chip] = region;
        write_dram_bytes(api, region.channel, region.offset, data, bytes);
    }
    tensor.dram_loaded = true;
}

void widen_tensor_to_f32_dram(TtSimApi &api, TtqTensor &tensor, DramCursor &cursor, TtMeshConfig mesh) {
    const size_t count = size_t(tensor.size / sizeof(uint16_t));
    const uint16_t *source = (const uint16_t *)tensor.data;
    std::vector<float> widened(count);

    for (size_t i = 0; i < count; ++i) {
        widened[i] = std::bit_cast<float>(uint32_t(source[i]) << 16);
    }

    preload_tensor_per_chip(api, tensor, cursor, mesh, (const std::byte *)widened.data(),
                            uint64_t(count) * sizeof(float));
}

void preload_router_weight(TtSimApi &api, TtqTensor &tensor, DramCursor &cursor, TtMeshConfig mesh) {
    if (tensor.format != ttq_format_bf16_tensix || tensor.shape.size() != 2 || tensor.shape[0] != TT_GPT_OSS_DIM ||
        (tensor.shape[1] != TT_GPT_OSS_20B_EXPERTS && tensor.shape[1] != TT_GPT_OSS_120B_EXPERTS) ||
        tensor.size != tensor.shape[0] * tensor.shape[1] * sizeof(uint16_t)) {
        throw std::runtime_error("router weight has unsupported geometry: " + tensor.name);
    }
    const size_t parts = tt_router_shards(uint32_t(tensor.shape[1]), uint32_t(mesh.local_shard_count()));
    const uint64_t bytes = tensor.size / parts;
    uint64_t common_offset = 0;

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t channel = shard_dram_channel(shard);
        const uint64_t offset = align_u64(cursor.offset[channel], 64);

        common_offset = std::max(common_offset, offset);
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t channel = shard_dram_channel(shard);

        cursor.offset[channel] = common_offset;
        const DramRegion region = alloc_dram_region_in_channel(cursor, channel, bytes, 64);

        if (region.offset + region.size > uint64_t(UINT32_MAX)) {
            throw std::runtime_error("replicated tensor offset exceeds firmware address range: " + tensor.name);
        }
        tensor.stripe_channel[shard] = region.channel;
        tensor.stripe_offset[shard] = region.offset;
        write_dram_bytes(api, region.channel, region.offset, tensor.data + (shard % parts) * bytes, bytes);
    }
    tensor.dram_striped = true;
    tensor.dram_loaded = true;
}

enum class StripeKind {
    none,
    expert,
    logits,
    attention_output,
    qkv
};

StripeKind stripe_kind(const TtqTensor &tensor) {
    if (is_bfp8_expert_weight(tensor)) {
        return StripeKind::expert;
    }
    if (is_output_weight(tensor)) {
        return StripeKind::logits;
    }
    if (is_attention_output_weight(tensor)) {
        return StripeKind::attention_output;
    }
    if (is_qkv_projection_weight(tensor)) {
        return StripeKind::qkv;
    }
    return StripeKind::none;
}

// Each item is a matrix stored in output-row blocks; expert weights have multiple items.
void stripe_tensor_to_dram(TtSimApi &api, TtqTensor &tensor, DramCursor &cursor, TtMeshConfig mesh,
                           uint64_t block_bytes, uint32_t blocks, uint32_t items, const uint32_t *bounds) {
    if (uint64_t(items) * blocks * block_bytes != tensor.size || bounds[0] != 0 || bounds[mesh.shard_count] != blocks) {
        throw std::runtime_error("striped weight size does not match its block geometry: " + tensor.name);
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        if (bounds[shard + 1] <= bounds[shard] || bounds[shard + 1] > blocks) {
            throw std::runtime_error("striped weight has invalid shard boundaries: " + tensor.name);
        }
        const uint64_t slice_bytes = uint64_t(bounds[shard + 1] - bounds[shard]) * block_bytes;
        const uint32_t channel = shard_dram_channel(shard);
        const DramRegion region = alloc_dram_region_in_channel(cursor, channel, uint64_t(items) * slice_bytes, 64);

        if (region.offset + region.size > uint64_t(UINT32_MAX)) {
            throw std::runtime_error("striped tensor offset exceeds firmware address range: " + tensor.name);
        }
        for (uint32_t item = 0; item < items; ++item) {
            write_dram_bytes(api, region.channel, region.offset + uint64_t(item) * slice_bytes,
                             tensor.data + (uint64_t(item) * blocks + bounds[shard]) * block_bytes, slice_bytes);
        }
        tensor.stripe_channel[shard] = region.channel;
        tensor.stripe_offset[shard] = region.offset;
    }
    tensor.dram_striped = true;
    tensor.dram_loaded = true;
}

void preload_weight_stripes(TtSimApi &api, TtqTensor &tensor, DramCursor &cursor, TtMeshConfig mesh, StripeKind kind) {
    const bool expert = kind == StripeKind::expert;
    const bool residual = kind == StripeKind::attention_output || (expert && is_expert_down_weight(tensor));
    const uint32_t columns = kind == StripeKind::attention_output ? TT_GPT_OSS_QUERY_WIDTH : TT_GPT_OSS_DIM;
    const uint32_t blocks = kind == StripeKind::logits ? TT_LOGITS_ROW_BLOCKS
                            : kind == StripeKind::qkv
                                ? (tensor.name.ends_with("attn_q.weight") ? TT_QUERY_ROW_BLOCKS : TT_KV_ROW_BLOCKS)
                                : TT_DIM_ROW_BLOCKS;
    const uint64_t block_bytes =
        expert ? TT_BFP8_STRIP_BYTES : uint64_t(columns / TT_MVMUL_TILE_DIM) * TT_MVMUL_BF16_A_TILE_BYTES;
    uint32_t items = 1;
    if (expert) {
        validate_bfp_tensor_strip_geometry(tensor);
        items = uint32_t(tensor.shape[2]);
    } else if (tensor.format != ttq_format_bf16_tensix || tensor.shape.size() != 2 || tensor.shape[0] != columns ||
               tensor.shape[1] != uint64_t(blocks) * TT_MVMUL_TILE_DIM) {
        throw std::runtime_error("striped weight has unsupported silicon geometry: " + tensor.name);
    }
    std::array<uint32_t, TT_MAX_GLOBAL_SHARDS + 1> bounds;
    for (uint32_t shard = 0; shard <= mesh.shard_count; ++shard) {
        const uint32_t shards = uint32_t(mesh.shard_count);
        bounds[shard] = residual                     ? tt_residual_block_bound(shard, shards)
                        : expert                     ? tt_hidden_block_bound(shard, shards)
                        : kind == StripeKind::logits ? tt_logits_block_bound(shard, shards)
                                                     : tt_attention_block_bound(blocks, shard, shards);
    }
    stripe_tensor_to_dram(api, tensor, cursor, mesh, block_bytes, blocks, items, bounds.data());
}

double preload_ttq_tensors_to_dram(TtSimApi &api, TtqFile &requant, const GgufFile &file, DramCursor &cursor,
                                   TtMeshConfig mesh) {
    uint64_t total = 0;
    const auto begin = std::chrono::steady_clock::now();

    if (mesh.shard_count > 1) {
        for (TtqTensor &tensor : requant.tensors()) {
            if (!is_router_weight(tensor)) {
                continue;
            }
            preload_router_weight(api, tensor, cursor, mesh);
            total += uint64_t(tensor.size) *
                     (requant.expert_count() == TT_GPT_OSS_120B_EXPERTS ? mesh.chip_count() : mesh.shard_count);
        }
        // Preserve placement order while sharing the stripe loader across tensor classes.
        for (StripeKind kind :
             {StripeKind::expert, StripeKind::logits, StripeKind::attention_output, StripeKind::qkv}) {
            for (TtqTensor &tensor : requant.tensors()) {
                if (stripe_kind(tensor) != kind) {
                    continue;
                }
                preload_weight_stripes(api, tensor, cursor, mesh, kind);
                total += tensor.size;
            }
        }
    }
    for (TtqTensor &tensor : requant.tensors()) {
        if (!should_widen_to_f32(tensor)) {
            continue;
        }
        widen_tensor_to_f32_dram(api, tensor, cursor, mesh);
        total += tensor.size * 2 * mesh.chip_count();
    }
    for (TtqTensor &tensor : requant.tensors()) {
        if (!should_preload_ttq_tensor(tensor)) {
            continue;
        }
        if (tensor.dram_loaded) {
            continue;
        }
        if (tensor.name == "token_embd.weight") {
            if (mesh.chip_count() > 1) {
                continue;
            }
            preload_embedding_stripes(api, tensor, cursor, mesh);
            total += tensor.size;
            continue;
        }
        validate_bfp_tensor_strip_geometry(tensor);
        preload_tensor_per_chip(api, tensor, cursor, mesh, tensor.data, tensor.size);
        total += tensor.size * mesh.chip_count();
    }

    // These TTQ records provide placement metadata only; never load their BF16 payloads.
    for (TtqTensor &tensor : requant.tensors()) {
        if (!is_fp32_bias(tensor)) {
            continue;
        }
        const GgufTensor *source = file.tensor(tensor.name);
        if (tensor.format != ttq_format_bf16_linear || tensor.shape.size() != 1 || !source ||
            source->type != tensor_f32 || source->shape != tensor.shape ||
            tensor.size != tensor.shape[0] * sizeof(uint16_t)) {
            throw std::runtime_error("FP32 bias has unsupported geometry: " + tensor.name);
        }
        const uint64_t bytes = tensor.shape[0] * sizeof(float);
        preload_tensor_per_chip(api, tensor, cursor, mesh, source->data, bytes);
        total += bytes * mesh.chip_count();
    }

    const auto end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end - begin).count();
    size_t used_channels = 0;
    for (uint64_t offset : cursor.offset) {
        if (offset != 0) {
            ++used_channels;
        }
    }
    /* report_dram_usage finishes this line after allocating KV cache and scratch. */
    std::fprintf(stderr, "loaded TTQ tensors into device DRAM: %.3f GiB, %u channels, %.3f s, ",
                 double(total) / (1024.0 * 1024.0 * 1024.0), unsigned(used_channels), seconds);
    return seconds;
}

float bf16_to_fp32(uint16_t value) {
    return std::bit_cast<float>(uint32_t(value) << 16);
}

uint32_t proxy_denormals_as_zeros(uint32_t value) {
    if ((value & 0x7FFFFFFFu) < 0x800000u) {
        value &= 0x80000000u;
    }
    return value;
}

uint32_t sfpu_mul_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) * std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    ret = proxy_denormals_as_zeros(ret);
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    if (!(ret & 0x7FFFFFFFu) && !(a_exp && b_exp && ((a_exp + b_exp) >= 127u))) {
        ret = 0;
    }
    return ret;
}

uint32_t sfpu_add_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    const uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) + std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    return proxy_denormals_as_zeros(ret);
}

uint32_t sfpu_mad_bh(uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    const uint32_t c_exp = (c >> 23) & 255u;
    const uint32_t product_sign = (a ^ b) & 0x80000000u;
    const uint32_t c_sign = c & 0x80000000u;
    const int32_t product_exp = int32_t(a_exp + b_exp) - 127;

    if ((a_exp == 255u) || (b_exp == 255u) || (c_exp == 255u) || (product_exp >= 255)) {
        const bool invalid_product = ((a & 0x7FFFFFFFu) > 0x7F800000u) || ((b & 0x7FFFFFFFu) > 0x7F800000u) ||
                                     ((a_exp == 255u) && !b_exp) || ((b_exp == 255u) && !a_exp);
        const bool product_inf = (a_exp == 255u) || (b_exp == 255u);
        if (invalid_product || ((c & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((c_exp == 255u) && product_inf && (c_sign != product_sign))) {
            return 0x7FC00000u;
        }
        return (c_exp == 255u) ? c : (product_sign | 0x7F800000u);
    }

    uint32_t product_man = 0;
    if (!a_exp || !b_exp || (product_exp < 0)) {
        return c_exp ? c : c_sign & product_sign;
    } else {
        const uint64_t product = uint64_t((a & 0x7FFFFFu) | 0x800000u) * ((b & 0x7FFFFFu) | 0x800000u);
        product_man = uint32_t(product >> 20) | ((product & 0xFFFFFu) != 0);
    }

    uint32_t c_man = c_exp ? ((c & 0x7FFFFFu) | 0x800000u) << 3 : 0;
    int32_t aligned_exp = product_exp;
    if (product_exp < int32_t(c_exp)) {
        const uint32_t shift = c_exp - uint32_t(product_exp);
        const uint32_t original = product_man;
        product_man = (shift < 28u) ? (product_man >> shift) : 0;
        if (product_man) {
            product_man |= ((product_man << shift) != original);
        }
        aligned_exp = int32_t(c_exp);
    } else if (product_exp > int32_t(c_exp)) {
        const uint32_t shift = uint32_t(product_exp) - c_exp;
        const uint32_t original = c_man;
        c_man = (shift < 27u) ? (c_man >> shift) : 0;
        if (c_man) {
            c_man |= ((c_man << shift) != original);
        }
    }

    const int32_t sum =
        (product_sign ? -int32_t(product_man) : int32_t(product_man)) + (c_sign ? -int32_t(c_man) : int32_t(c_man));
    if (sum == 0) {
        return product_sign & c_sign;
    }

    const uint64_t result64 = std::bit_cast<uint64_t>(double(sum)) + ((uint64_t(aligned_exp) - 153u) << 52);
    const uint32_t ret = std::bit_cast<uint32_t>(float(std::bit_cast<double>(result64)));
    return (ret & 0x7F800000u) ? ret : (ret & 0x80000000u);
}

uint32_t sfpu_min_bits(uint32_t a, uint32_t b) {
    const int32_t aa = (a & 0x80000000u) ? int32_t(a ^ 0x7FFFFFFFu) : int32_t(a);
    const int32_t bb = (b & 0x80000000u) ? int32_t(b ^ 0x7FFFFFFFu) : int32_t(b);
    return aa <= bb ? a : b;
}

uint32_t sfpu_max_bits(uint32_t a, uint32_t b) {
    const int32_t aa = (a & 0x80000000u) ? int32_t(a ^ 0x7FFFFFFFu) : int32_t(a);
    const int32_t bb = (b & 0x80000000u) ? int32_t(b ^ 0x7FFFFFFFu) : int32_t(b);
    return aa >= bb ? a : b;
}

uint32_t sfpu_arecip_bits(uint32_t x) {
    static constexpr uint8_t lut[128] = {
        127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99, 97, 96, 94, 93, 91,
        90,  88,  87,  85,  84,  83,  81,  80,  79,  77,  76,  75,  74,  72,  71,  70,  69, 68, 66, 65, 64, 63,
        62,  61,  60,  59,  58,  57,  56,  55,  54,  53,  52,  51,  50,  49,  48,  47,  46, 45, 44, 43, 42, 41,
        40,  40,  39,  38,  37,  36,  35,  35,  34,  33,  32,  31,  31,  30,  29,  28,  28, 27, 26, 25, 25, 24,
        23,  23,  22,  21,  21,  20,  19,  19,  18,  17,  17,  16,  15,  15,  14,  14,  13, 12, 12, 11, 11, 10,
        9,   9,   8,   8,   7,   7,   6,   5,   5,   4,   4,   3,   3,   2,   2,   1,   1,  0,
    };

    const uint32_t sign = x & 0x80000000u;
    x &= 0x7FFFFFFFu;
    if (x < 0x800000u) {
        return sign | 0x7F800000u;
    }
    if (x < 0x7E800000u) {
        return sign | ((253u - (x >> 23)) << 23) | (uint32_t(lut[(x >> 16) & 0x7Fu]) << 16);
    }
    return sign;
}

float attention_exp_sfpu(float score, float maximum);

// The SwiGLU sigmoid of x from e = exp(-|z|): 1 / (1 + e) with one Newton step, times e for negative x.
uint32_t sfpu_swiglu_sigmoid(uint32_t x, uint32_t e) {
    const uint32_t denominator = sfpu_add_bh(0x3F800000u, e);
    uint32_t reciprocal = sfpu_arecip_bits(denominator);
    reciprocal = sfpu_mul_bh(reciprocal, sfpu_mad_bh(denominator ^ 0x80000000u, reciprocal, 0x40000000u));
    return (x & 0x80000000u) ? sfpu_mul_bh(e, reciprocal) : reciprocal;
}

// SFPSTOCHRND's FP32 to BF16, nearest ties away; denormals flush and exceptional values are normalized.
uint16_t sfpu_round_bf16_proxy(uint32_t bits) {
    bits = proxy_denormals_as_zeros(bits);
    const uint32_t exponent = (bits >> 23) & 255u;
    if (!exponent) {
        return 0;
    }
    if (exponent == 255u) {
        return uint16_t((bits >> 16) & 0xFF80u);
    }
    return uint16_t((bits + 0x8000u) >> 16);
}

uint16_t device_swiglu_sfpu_bf16(float gate, float up) {
    uint32_t x = uint32_t(fp32_to_bf16(gate)) << 16;
    uint32_t y = uint32_t(fp32_to_bf16(up)) << 16;

    y = sfpu_min_bits(y, 0x40E00000u);
    y = sfpu_max_bits(y, 0xC0E00000u);
    y = sfpu_add_bh(0x3F800000u, y);

    x = sfpu_min_bits(x, 0x40E00000u);
    const uint32_t z = sfpu_mul_bh(x, 0x3FD9DB23u);
    const uint32_t e = std::bit_cast<uint32_t>(attention_exp_sfpu(std::bit_cast<float>(z | 0x80000000u), 0));
    uint32_t sigmoid = sfpu_mul_bh(x, sfpu_swiglu_sigmoid(x, e));
    sigmoid = sfpu_mul_bh(sigmoid, y);

    return sfpu_round_bf16_proxy(sigmoid);
}

float device_swiglu_sfpu_value(float gate, float up) {
    return bf16_to_fp32(device_swiglu_sfpu_bf16(gate, up));
}

TtSimApi load_ttsim(const char *path) {
    TtSimApi api;
    api.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!api.handle) {
        throw std::runtime_error("cannot dlopen libttsim: " + std::string(dlerror()));
    }
    try {
        load_symbol(api, api.init, "libttsim_init");
        load_symbol(api, api.exit, "libttsim_exit");
        load_symbol(api, api.pci_config_rd32, "libttsim_pci_config_rd32");
        load_symbol(api, api.pci_mem_rd_bytes, "libttsim_pci_mem_rd_bytes");
        load_symbol(api, api.pci_mem_wr_bytes, "libttsim_pci_mem_wr_bytes");
        load_symbol(api, api.set_pci_dma_mem_callbacks, "libttsim_set_pci_dma_mem_callbacks");
        load_symbol(api, api.clock, "libttsim_clock");
        api.set_pci_dma_mem_callbacks(ttsim_dma_rd_bytes, ttsim_dma_wr_bytes);
        return api;
    } catch (...) {
        dlclose(api.handle);
        throw;
    }
}

void cleanup_silicon_device(SiliconDevice &device) {
    for (uint8_t *&piece : device.bar4_piece) {
        if (piece) {
            munmap(piece, bar4_piece_bytes);
            piece = nullptr;
        }
    }
    for (SiliconMapping *mapping : {&device.resource0_uc, &device.resource0_wc}) {
        if (mapping->map) {
            munmap(mapping->map, mapping->size);
            mapping->map = nullptr;
        }
    }
    close_device_fd(device.fd);
    device.fd = -1;
}

void assign_silicon_mapping(SiliconDevice &device, const tenstorrent_mapping &mapping) {
    if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE0_UC) {
        device.resource0_uc.id = mapping.mapping_id;
        device.resource0_uc.base = mapping.mapping_base;
        device.resource0_uc.size = mapping.mapping_size;
    } else if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE0_WC) {
        device.resource0_wc.id = mapping.mapping_id;
        device.resource0_wc.base = mapping.mapping_base;
        device.resource0_wc.size = mapping.mapping_size;
    } else if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE2_WC) {
        device.resource2_wc.id = mapping.mapping_id;
        device.resource2_wc.base = mapping.mapping_base;
        device.resource2_wc.size = mapping.mapping_size;
    }
}

void mmap_silicon_mapping(SiliconDevice &device, SiliconMapping &mapping, const char *name) {
    if (mapping.id == TENSTORRENT_MAPPING_UNUSED) {
        throw std::runtime_error(std::string("missing KMD mapping ") + name);
    }
    void *p = mmap(nullptr, mapping.size, PROT_READ | PROT_WRITE, MAP_SHARED, device.fd, mapping.base);
    if (p == MAP_FAILED) {
        throw std::runtime_error("cannot mmap KMD mapping " + std::string(name) + ": " + std::strerror(errno));
    }
    mapping.map = (uint8_t *)p;
}

// TT_LAB_AI_CLK=idle leaves the chips' AI clock where an idle chip has it (800 MHz) and not at its most: a run's
// supply and timing margin against its clock.
void raise_silicon_power(int fd) {
    tenstorrent_power_state power_state{};
    const char *clock = std::getenv("TT_LAB_AI_CLK");
    if (clock && std::string(clock) != "idle") {
        throw std::runtime_error("TT_LAB_AI_CLK is idle or not set");
    }

    power_state.argsz = sizeof(power_state);
    power_state.validity = TT_POWER_VALIDITY(4, 0);
    power_state.power_flags = (clock ? 0u : TT_POWER_FLAG_MAX_AI_CLK) | TT_POWER_FLAG_MRISC_PHY_WAKEUP |
                              TT_POWER_FLAG_TENSIX_ENABLE | TT_POWER_FLAG_L2CPU_ENABLE;
    if (ioctl(fd, TENSTORRENT_IOCTL_SET_POWER_STATE, &power_state) != 0) {
        throw std::runtime_error("SET_POWER_STATE ioctl failed: " + std::string(std::strerror(errno)));
    }
}

// The pids the KMD lists as holding device `id`, for errors about its other clients.
std::string device_holders(uint32_t id) {
    std::FILE *file = std::fopen(("/proc/driver/tenstorrent/" + std::to_string(id) + "/pids").c_str(), "r");
    if (!file) {
        return "unknown holders";
    }
    std::string pids;
    for (int pid = 0; std::fscanf(file, "%d", &pid) == 1;) {
        if (pid != getpid()) {
            pids += (pids.empty() ? "pid " : ", pid ") + std::to_string(pid);
        }
    }
    std::fclose(file);
    return pids.empty() ? "no other holders" : "held by " + pids;
}

// Whether the KMD is 2.11.0 or newer: its windows and locks (reserve_device). An older one is refused, unless
// TT_LAB_KMD_210=1 asks to take its windows and whichever locks it has (open_silicon_device): returns false then.
bool require_driver_version(int fd, const std::string &device_path) {
    tenstorrent_get_driver_info info{};
    info.in.output_size_bytes = sizeof(info.out);
    if (ioctl(fd, TENSTORRENT_IOCTL_GET_DRIVER_INFO, &info) != 0) {
        throw std::runtime_error("GET_DRIVER_INFO ioctl failed: " + std::string(std::strerror(errno)));
    }
    const auto &out = info.out;
    if (std::make_tuple(out.driver_version_major, out.driver_version_minor, out.driver_version_patch) >=
        std::make_tuple(2, 11, 0)) {
        return true;
    }
    const char *older = std::getenv("TT_LAB_KMD_210");
    if (older && std::string(older) == "1") {
        return false;
    }
    throw std::runtime_error(device_path + ": KMD " + std::to_string(out.driver_version_major) + "." +
                             std::to_string(out.driver_version_minor) + "." + std::to_string(out.driver_version_patch) +
                             " is older than 2.11.0, which tt-lab requires (TT_LAB_KMD_210=1 takes its windows and "
                             "the locks it has: a benchmark host's, not a server's)");
}

// Takes KMD lock `index` without waiting; `what` names the client that holds it otherwise. With `optional` (a KMD
// older than 2.11.0) a KMD that has no LOCK_CTL takes no lock.
void acquire_device_lock(int fd, uint32_t id, uint8_t index, const char *what, bool optional = false) {
    tenstorrent_lock_ctl lock{};
    lock.in.output_size_bytes = sizeof(lock.out);
    lock.in.flags = TENSTORRENT_LOCK_CTL_ACQUIRE;
    lock.in.index = index;
    if (ioctl(fd, TENSTORRENT_IOCTL_LOCK_CTL, &lock) != 0) {
        if (optional && (errno == ENOTTY || errno == EINVAL)) {
            return;
        }
        throw std::runtime_error("LOCK_CTL ioctl failed: " + std::string(std::strerror(errno)));
    }
    if (!lock.out.value) {
        throw std::runtime_error(std::string(what) + " holds device " + std::to_string(id) + " (" + device_holders(id) +
                                 ")");
    }
}

bool allocate_window(int fd, uint64_t bytes, uint32_t &id) {
    tenstorrent_allocate_tlb tlb{};
    tlb.in.size = bytes;
    if (ioctl(fd, TENSTORRENT_IOCTL_ALLOCATE_TLB, &tlb) != 0) {
        if (errno == ENOMEM) {
            return false;
        }
        throw std::runtime_error("ALLOCATE_TLB ioctl failed: " + std::string(std::strerror(errno)));
    }
    id = tlb.out.id;
    return true;
}

void free_window(int fd, uint32_t id) {
    tenstorrent_free_tlb tlb{};
    tlb.in.id = id;
    if (ioctl(fd, TENSTORRENT_IOCTL_FREE_TLB, &tlb) != 0) {
        throw std::runtime_error("FREE_TLB ioctl failed: " + std::string(std::strerror(errno)));
    }
}

// Allocates bar0_windows consecutive 2 MB ids, so that peers reach them through one BAR mapping, and returns the first.
// The KMD hands out the lowest free id, so ids are taken until the held set contains a long enough run; the rest are
// freed. Returns false, holding nothing, when the free ids have no such run.
bool allocate_consecutive_windows(int fd, uint32_t &base) {
    std::vector<uint32_t> held;
    bool found = false;
    for (uint32_t id = 0; !found && allocate_window(fd, bar0_tlb_window_bytes, id);) {
        held.insert(std::upper_bound(held.begin(), held.end(), id), id);
        for (size_t i = 0; !found && i + bar0_windows <= held.size(); ++i) {
            found = held[i + bar0_windows - 1] - held[i] == bar0_windows - 1;
            base = held[i];
        }
    }
    for (const uint32_t id : held) {
        if (!found || id < base || id >= base + bar0_windows) {
            free_window(fd, id);
        }
    }
    return found;
}

// Takes KMD lock 63, which tt-lab processes hold while they use a device, and UMD's CHIP_IN_USE lock 20, which a
// started tt-metal client holds; then allocates the windows tt-lab programs from the KMD. Other clients (telemetry,
// fabric managers) keep theirs; they hold windows for seconds at a time, so a fragmented pool is retried for a while.
// With `older` (a KMD older than 2.11.0, TT_LAB_KMD_210=1) the locks are taken where the KMD has them.
void reserve_device(SiliconDevice &device, uint32_t id, bool older = false) {
    acquire_device_lock(device.fd, id, 63, "another tt-lab process", older);
    acquire_device_lock(device.fd, id, 20, "a started UMD client (tt-metal)", older);
    for (size_t c = 0; c < bh_dram_channels; ++c) {
        uint32_t window = 0;
        if (!allocate_window(device.fd, bh_dram_channel_window_bytes, window)) {
            throw std::runtime_error("device " + std::to_string(id) + " has no free 4 GB window for DRAM channel " +
                                     std::to_string(c) + " (" + device_holders(id) + ")");
        }
        device.dram_window[c] = window - bar4_first_tlb;
    }
    for (uint32_t attempt = 0; !allocate_consecutive_windows(device.fd, device.window_base); ++attempt) {
        if (attempt == 60) {
            throw std::runtime_error("device " + std::to_string(id) + " has no " + std::to_string(bar0_windows) +
                                     " consecutive free 2 MB windows (" + device_holders(id) + ")");
        }
        usleep(500000);
    }
}

SiliconDevice open_silicon_device(uint32_t id) {
    const std::string device_path = "/dev/tenstorrent/" + std::to_string(id);
    SiliconDevice device;
    // Shared, since telemetry and fabric managers hold the device for seconds at a time; KMD locks keep out the
    // clients that would program its cores.
    device.fd = open(device_path.c_str(), O_RDWR | O_CLOEXEC | O_APPEND | O_NONBLOCK);
    if (device.fd < 0) {
        if (errno == EAGAIN || errno == EBUSY) {
            throw std::runtime_error(device_path + " is held exclusively by another process (" + device_holders(id) +
                                     ")");
        }
        throw std::runtime_error("cannot open " + device_path + ": " + std::strerror(errno));
    }
    try {
        // A KMD older than 2.11.0 (TT_LAB_KMD_210=1): its windows as on 2.11, so telemetry's and its other clients'
        // stay theirs, and its locks where it has them.
        reserve_device(device, id, !require_driver_version(device.fd, device_path));
        tenstorrent_get_device_info device_info{};
        device_info.in.output_size_bytes = sizeof(device_info.out);
        if (ioctl(device.fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &device_info) != 0) {
            const int saved_errno = errno;
            throw std::runtime_error("GET_DEVICE_INFO ioctl failed: " + std::string(std::strerror(saved_errno)));
        }
        if (device_info.out.vendor_id != 0x1e52) {
            throw std::runtime_error("unsupported PCI vendor id");
        }
        if (device_info.out.device_id != 0xb140) {
            throw std::runtime_error("unsupported PCI device id; only Blackhole is supported by --device");
        }

        raise_silicon_power(device.fd);

        constexpr uint32_t mapping_count = 8;
        alignas(tenstorrent_mapping) unsigned char
            mapping_storage[sizeof(tenstorrent_query_mappings_in) + mapping_count * sizeof(tenstorrent_mapping)] = {};
        tenstorrent_query_mappings *query = (tenstorrent_query_mappings *)mapping_storage;
        tenstorrent_mapping *mappings =
            (tenstorrent_mapping *)(mapping_storage + sizeof(tenstorrent_query_mappings_in));
        query->in.output_mapping_count = mapping_count;
        if (ioctl(device.fd, TENSTORRENT_IOCTL_QUERY_MAPPINGS, query) != 0) {
            const int saved_errno = errno;
            throw std::runtime_error("QUERY_MAPPINGS ioctl failed: " + std::string(std::strerror(saved_errno)));
        }

        for (uint32_t i = 0; i < mapping_count; ++i) {
            const tenstorrent_mapping &mapping = mappings[i];
            if (mapping.mapping_id == TENSTORRENT_MAPPING_UNUSED) {
                continue;
            }
            assign_silicon_mapping(device, mapping);
        }

        mmap_silicon_mapping(device, device.resource0_uc, "resource0_uc");
        mmap_silicon_mapping(device, device.resource0_wc, "resource0_wc");
        if (device.resource0_wc.size != device.resource0_uc.size) {
            throw std::runtime_error("KMD mapping resource0_wc is not resource0_uc's size");
        }
        if (device.resource2_wc.id == TENSTORRENT_MAPPING_UNUSED ||
            device.resource2_wc.size > bar4_pieces * bar4_piece_bytes) {
            throw std::runtime_error("KMD mapping resource2_wc missing or over " +
                                     std::to_string(bar4_pieces * bar4_piece_bytes) + " bytes");
        }
        // tt-lab writes TLB configs directly, which unlike CONFIGURE_TLB leaves a previous owner's strided multicast
        // pattern in place.
        for (uint32_t w = 0; w < bar0_windows && device.window_base + w < strided_tlbs; ++w) {
            *(volatile uint32_t *)(device.resource0_uc.map + strided_cfg_base + (device.window_base + w) * 4u) = 0;
        }
        return device;
    } catch (const std::exception &e) {
        cleanup_silicon_device(device);
        throw std::runtime_error(device_path + ": " + e.what());
    }
}

void arm_shard0_reset_on_close() {
    tenstorrent_set_noc_cleanup cleanup = {};

    SiliconDevice *device = silicon_device();
    if (!device) {
        return;
    }
    cleanup.argsz = sizeof(cleanup);
    cleanup.enabled = 1;
    cleanup.addr = soft_reset_addr;
    cleanup.data = all_riscv_reset_bits;
    for (size_t chip = 0; chip < current_runtime->chip_count; ++chip) {
        const uint32_t coord = worker_coord(chip, 0);
        cleanup.x = uint8_t(coord & 63u);
        cleanup.y = uint8_t(coord >> 6);
        if (ioctl(current_runtime->devices[chip].fd, TENSTORRENT_IOCTL_SET_NOC_CLEANUP, &cleanup) < 0) {
            std::fprintf(stderr, "warning: could not arm shard 0 reset on close for chip %zu: %s\n", chip,
                         std::strerror(errno));
        }
    }
}

TtSimApi make_silicon_api() {
    TtSimApi api;
    api.pci_mem_rd_bytes = silicon_pci_mem_rd_bytes;
    api.pci_mem_wr_bytes = silicon_pci_mem_wr_bytes;
    api.pci_mem_wr_window = silicon_pci_mem_wr_window;
    api.clock = silicon_clock;
    return api;
}

void stop_brisc_firmware(TtSimApi &api, TtMeshConfig mesh);

void close_tt_firmware_runtime(TtFirmwareRuntime &runtime) {
    if (runtime.backend == TtFirmwareBackend::sim) {
        if (runtime.sim_initialized) {
            runtime.api.exit();
            runtime.sim_initialized = false;
        }
        if (runtime.api.handle) {
            dlclose(runtime.api.handle);
            runtime.api.handle = nullptr;
        }
    } else {
        // A munmap holds the process's mapping lock, so one thread unmaps the chips' BAR4 pieces faster than a thread a
        // chip does (1.1 s against 1.6 s for a step bench's 164 GB).
        for (SiliconDevice &device : runtime.devices) {
            cleanup_silicon_device(device);
        }
    }
    runtime.chip_count = 0;
    runtime.worker_columns.fill(1u);
    runtime.peer_bars = {};
    runtime.sim_embedding = nullptr;
    runtime.sim_embedding_bytes = 0;
    runtime.sim_logits = nullptr;
    if (current_runtime == &runtime) {
        current_runtime = nullptr;
    }
}

std::vector<uint32_t> silicon_device_ids() {
    DIR *directory = opendir("/dev/tenstorrent");
    if (!directory) {
        throw std::runtime_error("cannot enumerate /dev/tenstorrent: " + std::string(std::strerror(errno)));
    }
    std::vector<uint32_t> ids;
    try {
        for (;;) {
            errno = 0;
            const dirent *entry = readdir(directory);
            if (!entry) {
                if (errno) {
                    throw std::runtime_error("cannot read /dev/tenstorrent: " + std::string(std::strerror(errno)));
                }
                break;
            }
            const char *end = entry->d_name + std::strlen(entry->d_name);
            uint32_t id;
            const auto result = std::from_chars(entry->d_name, end, id);
            if (result.ec == std::errc{} && result.ptr == end) {
                ids.push_back(id);
            }
        }
    } catch (...) {
        closedir(directory);
        throw;
    }
    closedir(directory);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// TT_LAB_DEVICES=ID,ID,... opens only those devices, in that order, as chips 0 onward: on a Galaxy, the chips a run
// may use, avoiding dead ones.
std::vector<uint32_t> select_device_ids(const std::vector<uint32_t> &present) {
    const char *list = std::getenv("TT_LAB_DEVICES");
    if (!list) {
        return present;
    }
    std::vector<uint32_t> ids;
    const char *end = list + std::strlen(list);
    for (const char *at = list; at < end;) {
        uint32_t id;
        const auto result = std::from_chars(at, end, id);
        if (result.ec != std::errc{} || (result.ptr != end && *result.ptr != ',')) {
            throw std::runtime_error(std::string("TT_LAB_DEVICES must be device ids separated by commas: ") + list);
        }
        if (std::find(present.begin(), present.end(), id) == present.end() ||
            std::find(ids.begin(), ids.end(), id) != ids.end()) {
            throw std::runtime_error("TT_LAB_DEVICES names a missing or repeated device " + std::to_string(id));
        }
        ids.push_back(id);
        at = result.ptr + 1;
    }
    return ids;
}

void discover_sim_chips(TtFirmwareRuntime &runtime, size_t required) {
    const auto config = runtime.api.pci_config_rd32;
    for (uint32_t bdf = 0; bdf < 0x10000u && runtime.chip_count < required; bdf += 8) {
        if (config(bdf, 0) != 0xb1401e52u) {
            continue;
        }
        const auto bar = [&](uint32_t offset) {
            return (uint64_t(config(bdf, offset + 4)) << 32) | (config(bdf, offset) & ~0xFu);
        };
        runtime.bars[runtime.chip_count++] = {bar(0x10), bar(0x20)};
    }
    if (runtime.chip_count != required) {
        throw std::runtime_error("simulator exposes " + std::to_string(runtime.chip_count) + " Blackhole chips, need " +
                                 std::to_string(required));
    }
}

void require_direct_dma_range(uint64_t address, uint64_t bytes) {
    // BH's low PCIe NoC window passes the DMA address directly to the host IOMMU.
    constexpr uint64_t limit = 1ull << 58;
    if (!bytes || address >= limit || bytes > limit - address) {
        throw std::runtime_error("DMA mapping exceeds the Blackhole direct PCIe window");
    }
}

void map_peer_bars(TtFirmwareRuntime &runtime) {
    for (size_t src = 0; src < runtime.chip_count; ++src) {
        for (size_t dst = 0; dst < runtime.chip_count; ++dst) {
            if (src == dst) {
                continue;
            }
            uint64_t address = runtime.bars[dst].bar0;
            if (runtime.backend == TtFirmwareBackend::silicon) {
                tenstorrent_map_peer_bar peer{};
                peer.in.peer_fd = uint32_t(runtime.devices[dst].fd);
                peer.in.peer_bar_index = 0;
                peer.in.peer_bar_offset = uint32_t(runtime.devices[dst].window_base * bar0_tlb_window_bytes);
                peer.in.peer_bar_length = uint32_t(peer_bar_bytes);
                if (ioctl(runtime.devices[src].fd, TENSTORRENT_IOCTL_MAP_PEER_BAR, &peer) < 0) {
                    throw std::runtime_error("MAP_PEER_BAR " + std::to_string(src) + " -> " + std::to_string(dst) +
                                             " failed: " + std::strerror(errno));
                }
                // KMD owns this mapping until the source device fd is closed.
                address = peer.out.dma_address;
            }
            require_direct_dma_range(address, peer_bar_bytes);
            runtime.peer_bars[src][dst] = address;
        }
    }
}

// Turns AXI subordinate access back on (NIU_CFG_0 bit 15, on after a reset) at every DRAM endpoint's NIU on both NoCs
// where it is off. tt-metal's DRAM core firmware (bundle 19.12.0 and later) switches the NIUs outside its DRAM views to
// stream mode at every boot and leaves them so; tt-lab's NoC DRAM reads and writes then land in DRAM core L1. A reset
// would also reset the chips' other clients. Safe only while no tt-metal client runs on the chip, which lock 20
// ensures.
void enable_dram_endpoints(TtSimApi &api, size_t chips) {
    constexpr uint32_t niu_cfg_0 = 0xFFB20100u, axi_subordinate_enable = 1u << 15;
    uint32_t enabled = 0;
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t c = 0; c < bh_dram_channels; ++c) {
            for (uint32_t endpoint = 0; endpoint < 3u; ++endpoint) {
                const uint32_t coord = (17u + c / 4u) | ((12u + 3u * (c % 4u) + endpoint) << 6);
                configure_bar0_window(api, chip, scratch_window, coord, tile_reg_window_base);
                for (uint32_t noc = 0; noc < 2u; ++noc) {
                    const uint64_t addr = chip_bars(chip).bar0 + scratch_window * bar0_tlb_window_bytes +
                                          (niu_cfg_0 + noc * 0x10000u - tile_reg_window_base);
                    const uint32_t cfg = read_u32(api, addr);
                    if (cfg & axi_subordinate_enable) {
                        continue;
                    }
                    write_u32(api, addr, cfg | axi_subordinate_enable);
                    if (!(read_u32(api, addr) & axi_subordinate_enable)) {
                        throw std::runtime_error("chip " + std::to_string(chip) + " DRAM channel " + std::to_string(c) +
                                                 " endpoint " + std::to_string(endpoint) + " NoC " +
                                                 std::to_string(noc) +
                                                 ": NIU_CFG_0 does not keep AXI subordinate access on");
                    }
                    ++enabled;
                }
            }
        }
    }
    if (enabled) {
        std::fprintf(stderr, "tt-lab: turned AXI subordinate access back on at %u DRAM endpoint NIUs\n", enabled);
    }
}

void open_tt_firmware_runtime(TtFirmwareRuntime &runtime, TtFirmwareBackend backend, const char *sim_path,
                              TtMeshConfig mesh) {
    runtime.backend = backend;
    try {
        if (backend == TtFirmwareBackend::sim) {
            if (!sim_path) {
                throw std::runtime_error("--sim requires a libttsim path");
            }
            runtime.api = load_ttsim(sim_path);
            runtime.api.init();
            runtime.sim_initialized = true;
            discover_sim_chips(runtime, mesh.chip_count());
        } else {
            const auto ids = select_device_ids(silicon_device_ids());
            if (std::getenv("TT_LAB_DEVICES") && ids.size() != mesh.chip_count()) {
                throw std::runtime_error("TT_LAB_DEVICES names " + std::to_string(ids.size()) +
                                         " devices; this mesh has " + std::to_string(mesh.chip_count()) + " chips");
            }
            if (ids.size() < mesh.chip_count()) {
                throw std::runtime_error("found " + std::to_string(ids.size()) + " TT devices, need " +
                                         std::to_string(mesh.chip_count()));
            }
            for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
                runtime.devices[chip] = open_silicon_device(ids[chip]);
                // Synthetic host addresses, matching libttsim's per-device 64-GiB stride.
                const uint64_t base = uint64_t(chip) << 36;
                runtime.bars[chip] = {base + bar0_base, base + bar4_base};
                ++runtime.chip_count;
            }
            runtime.api = make_silicon_api();
        }
        current_runtime = &runtime;
        if (backend == TtFirmwareBackend::silicon) {
            enable_dram_endpoints(runtime.api, mesh.chip_count());
        }
        configure_tile_windows(runtime.api, mesh);
        configure_worker_placement(runtime.api, mesh);
        configure_dram_windows(runtime.api, mesh);
        map_peer_bars(runtime);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
}

void abort_tt_firmware_runtime(TtFirmwareRuntime &runtime, TtMeshConfig mesh) {
    stop_brisc_firmware(runtime.api, mesh);
    close_tt_firmware_runtime(runtime);
}

uint16_t pack_dst_bf16_proxy(uint32_t dst_internal) {
    uint32_t value = dst_decode_fp32_proxy(dst_internal);
    if ((value & 0x7FFFFFFFu) > 0x7F800000u) {
        value = (value & 0x80000000u) | 0x7F800000u;
    }
    value = (value + 0x8000u) >> 16;
    if ((value & 0x7FFFu) < 0x80u) {
        value = 0;
    }
    return uint16_t(value);
}

uint32_t pack_l1_acc_fp32_proxy(uint32_t l1_value, uint32_t packed_value) {
    l1_value = proxy_denormals_as_zeros(l1_value);
    packed_value = proxy_denormals_as_zeros(packed_value);

    uint32_t result = std::bit_cast<uint32_t>(std::bit_cast<float>(l1_value) + std::bit_cast<float>(packed_value));
    if ((result & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    return proxy_denormals_as_zeros(result);
}

uint16_t pack_l1_acc_bf16_proxy(uint16_t l1_value, uint16_t packed_value) {
    if (((l1_value == 0x7F80u) && (packed_value == 0xFF80u)) || ((l1_value == 0xFF80u) && (packed_value == 0x7F80u))) {
        return 0x7FC0u;
    }
    if ((l1_value & 0x7FFFu) < 0x80u) {
        l1_value = uint16_t(l1_value & 0x8000u);
    }
    if ((packed_value & 0x7FFFu) < 0x80u) {
        packed_value = uint16_t(packed_value & 0x8000u);
    }

    double l1_float = double(bf16_to_fp32(l1_value));
    if ((l1_value & 0x7FFFu) > 0x7F80u) {
        l1_float = std::bit_cast<double>((uint64_t(l1_value & 0x8000u) << 48) | ((0x7FFull << 52) - 1));
    }

    double packed_float = double(bf16_to_fp32(packed_value));
    if ((packed_value & 0x7FFFu) > 0x7F80u) {
        packed_float =
            std::bit_cast<double>((uint64_t(packed_value & 0x8000u) << 48) | (uint64_t(255 - 127 + 1023) << 52) |
                                  (uint64_t(packed_value & 0x7Fu) << (52 - 7)));
    }

    const uint64_t result64 = std::bit_cast<uint64_t>(l1_float + packed_float);
    const uint16_t sign = uint16_t(result64 >> 48) & 0x8000u;
    const int32_t exponent = int32_t((result64 >> 52) & 0x7FFu) - 1023 + 127;
    const uint64_t mantissa = result64 & ((1ull << 52) - 1);
    if (exponent <= 0) {
        return sign;
    }
    if (exponent >= 255) {
        return uint16_t(sign | 0x7F80u);
    }
    return uint16_t(sign | uint16_t((uint32_t(exponent) << 7) +
                                    ((mantissa + (1ull << (51 - 7)) - 1 + ((mantissa >> (52 - 7)) & 1)) >> (52 - 7))));
}

uint32_t src_from_bf16_proxy(uint16_t value) {
    return uint32_t(value) << 3;
}

void validate_firmware_model(const GgufFile &file, TtMeshConfig mesh) {
    validate_mesh_config(mesh);
    const uint64_t layers = file.integer("gpt-oss.block_count");
    const uint64_t experts = file.integer("gpt-oss.expert_count");
    const bool small = layers == TT_GPT_OSS_20B_LAYERS && experts == TT_GPT_OSS_20B_EXPERTS;
    const bool large = layers == TT_GPT_OSS_120B_LAYERS && experts == TT_GPT_OSS_120B_EXPERTS;
    if (file.string("general.architecture") != "gpt-oss" ||
        file.integer("gpt-oss.embedding_length") != TT_GPT_OSS_DIM || (!small && !large)) {
        throw std::runtime_error("TT firmware requires gpt-oss-20b or gpt-oss-120b");
    }
    if (large && mesh.chip_count() == 1) {
        throw std::runtime_error("120b requires --tiles 32");
    }
}

double seconds_since(std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

void print_generation_stats(size_t prompt_count, double prefill_seconds, size_t decoded_tokens,
                            size_t decode_evaluations, double decode_seconds) {
    std::fprintf(stderr, "prefill: %zu tokens, %.3f s, %.3f t/s\n", prompt_count, prefill_seconds,
                 double(prompt_count) / prefill_seconds);
    std::fprintf(stderr, "generated: %zu tokens\n", decoded_tokens);
    if (decode_evaluations > 0) {
        std::fprintf(stderr, "decode: %zu evals, %.3f s, %.3f t/s\n", decode_evaluations, decode_seconds,
                     double(decode_evaluations) / decode_seconds);
    } else {
        std::fprintf(stderr, "decode: 0 evals, 0.000 s, n/a t/s\n");
    }
}

const GgufTensor &require_sim_tensor(const GgufFile &file, const char *name, uint32_t type,
                                     std::initializer_list<uint64_t> shape) {
    const GgufTensor *tensor = file.tensor(name);
    if (!tensor) {
        throw std::runtime_error("missing sim tensor " + std::string(name));
    }
    if (tensor->type != type) {
        throw std::runtime_error("wrong sim tensor type " + std::string(name));
    }
    if (tensor->shape.size() != shape.size()) {
        throw std::runtime_error("wrong sim tensor rank " + std::string(name));
    }
    size_t i = 0;
    for (uint64_t expected : shape) {
        if (tensor->shape[i++] != expected) {
            throw std::runtime_error("wrong sim tensor shape " + std::string(name));
        }
    }
    return *tensor;
}

const TtqTensor &require_ttq_tensor(const TtqFile &file, const char *name, uint32_t format,
                                    std::initializer_list<uint64_t> shape) {
    const TtqTensor &tensor = file.tensor(name);
    if (tensor.format != format) {
        throw std::runtime_error("wrong TTQ tensor format " + std::string(name));
    }
    if (tensor.shape.size() != shape.size()) {
        throw std::runtime_error("wrong TTQ tensor rank " + std::string(name));
    }
    size_t i = 0;
    for (uint64_t expected : shape) {
        if (tensor.shape[i++] != expected) {
            throw std::runtime_error("wrong TTQ tensor shape " + std::string(name));
        }
    }
    return tensor;
}

float bf16_linear_value(const TtqTensor &tensor, size_t index) {
    const uint16_t *values = (const uint16_t *)tensor.data;
    return bf16_to_fp32(values[index]);
}

uint16_t bf16_linear_bits(const TtqTensor &tensor, size_t index) {
    const uint16_t *values = (const uint16_t *)tensor.data;
    return values[index];
}

uint32_t rv32f_fma_bits(uint32_t a, uint32_t b, uint32_t c) {
    return sfpu_mad_bh(a, b, c);
}

float rv32f_fma_value(float a, float b, float c) {
    const uint32_t result =
        rv32f_fma_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c));
    return std::bit_cast<float>(result);
}

float sfpu_add_value(float a, float b) {
    return std::bit_cast<float>(sfpu_add_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)));
}

float sfpu_mul_value(float a, float b) {
    return std::bit_cast<float>(sfpu_mul_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)));
}

float sfpu_mad_value(float a, float b, float c) {
    return std::bit_cast<float>(
        sfpu_mad_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c)));
}

float pack_sfpu_bf16_value(float value) {
    return bf16_to_fp32(pack_dst_bf16_proxy(dst_encode_fp32_proxy(std::bit_cast<uint32_t>(value))));
}

float rv32f_add_value(float a, float b) {
    return rv32f_fma_value(a, 1.0f, b);
}

float rv32f_max_value(float a, float b) {
    // Match ttsim's fp32_min_max: one NaN loses, two produce canonical NaN, +0 beats -0.
    const uint32_t ab = std::bit_cast<uint32_t>(a);
    const uint32_t bb = std::bit_cast<uint32_t>(b);
    if ((ab & 0x7fffffffu) > 0x7f800000u) {
        return (bb & 0x7fffffffu) > 0x7f800000u ? std::bit_cast<float>(0x7fc00000u) : b;
    }
    if ((bb & 0x7fffffffu) > 0x7f800000u) {
        return a;
    }
    if (a == b) {
        return std::bit_cast<float>(ab & bb);
    }
    return a > b ? a : b;
}

float rv32f_sub_value(float a, float b) {
    return rv32f_fma_value(a, 1.0f, std::bit_cast<float>(std::bit_cast<uint32_t>(b) ^ 0x80000000u));
}

float rv32f_mul_value(float a, float b) {
    const uint32_t zero = (std::bit_cast<uint32_t>(a) ^ std::bit_cast<uint32_t>(b)) & 0x80000000u;
    const uint32_t result = rv32f_fma_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), zero);
    return std::bit_cast<float>(result);
}

float rv32f_fnmsub_value(float a, float b, float c) {
    const uint32_t neg_a = std::bit_cast<uint32_t>(a) ^ 0x80000000u;
    const uint32_t result = rv32f_fma_bits(neg_a, std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c));
    return std::bit_cast<float>(result);
}

float rv32f_rsqrt_approx_value(float x) {
    float y = std::bit_cast<float>(0x5F3759DFu - (std::bit_cast<uint32_t>(x) >> 1u));

    for (size_t i = 0; i < 3; ++i) {
        const float half_x = rv32f_mul_value(-0.5f, x);
        const float yy = rv32f_mul_value(y, y);
        const float correction = rv32f_fma_value(half_x, yy, 1.5f);

        y = rv32f_mul_value(y, correction);
    }
    return y;
}

float proxy_add_residual_value(float moe_value, float residual_value) {
    return std::bit_cast<float>(
        pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(moe_value), std::bit_cast<uint32_t>(residual_value)));
}

float proxy_make_residual_value(float x, float projected) {
    return std::bit_cast<float>(pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(x), std::bit_cast<uint32_t>(projected)));
}

void load_token_embedding_bf16(const TtqTensor &tensor, size_t row, float *output) {
    const uint16_t *values = (const uint16_t *)tensor.data + row * TT_GPT_OSS_DIM;
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        output[i] = bf16_to_fp32(values[i]);
    }
}

// The SFPU's sum of each eight-lane subvector into its every lane (reduce_subvec_sum in kernels.sfpu): rotations by
// 1, 2 and 4, each added.
void proxy_subvec_sum(std::array<float, 32> &lanes) {
    for (size_t shift : {size_t(1), size_t(2), size_t(4)}) {
        std::array<float, 32> rotated = lanes;

        for (size_t lane = 0; lane < 32; ++lane) {
            const size_t base = lane & ~size_t(7);

            rotated[lane] = lanes[base + ((lane - shift) & 7)];
        }
        for (size_t lane = 0; lane < 32; ++lane) {
            lanes[lane] = sfpu_add_value(rotated[lane], lanes[lane]);
        }
    }
}

// The SFPU's total of two lane accumulators, the even and the odd columns' (squares_total in kernels.sfpu): added lane
// by lane, then each eight-lane column's four rows, then the eight columns by rotations.
float proxy_squares_total(const std::array<float, 32> &first, const std::array<float, 32> &second) {
    std::array<float, 32> lanes = {};
    for (size_t lane = 0; lane < 32; ++lane) {
        lanes[lane] = sfpu_add_value(second[lane], first[lane]);
    }
    for (size_t column = 0; column < 8; ++column) {
        float total = lanes[column];

        for (size_t row = 1; row < 4; ++row) {
            total = sfpu_add_value(lanes[row * 8 + column], total);
        }
        for (size_t row = 0; row < 4; ++row) {
            lanes[row * 8 + column] = total;
        }
    }
    proxy_subvec_sum(lanes);
    return lanes[0];
}

float proxy_rms_partial(const float *input, size_t first_index, size_t count) {
    std::array<float, 32> first = {};
    std::array<float, 32> second = {};

    for (size_t base = first_index; base < first_index + count; base += TT_RMS_PARTIALS) {
        for (size_t row = 0; row < 4; ++row) {
            for (size_t column = 0; column < 8; ++column) {
                const size_t lane = row * 8 + column;
                const size_t i = base + row * 16 + column * 2;
                const float low = i < first_index + count ? input[i] : 0.0f;
                const float high = i + 1 < first_index + count ? input[i + 1] : 0.0f;

                first[lane] = sfpu_mad_value(low, low, first[lane]);
                second[lane] = sfpu_mad_value(high, high, second[lane]);
            }
        }
    }
    return proxy_squares_total(first, second);
}

// `weight(i)` is the norm's weight i.
template<typename Weight>
void proxy_rms_norm_bf16_by(const float *input, const Weight &weight, float *output, size_t shards = 1) {
    float sum = 0.0f;
    for (size_t shard = 0; shard < shards; ++shard) {
        const size_t first = tt_residual_block_bound(uint32_t(shard), uint32_t(shards)) * TT_MVMUL_TILE_DIM;
        const size_t end = tt_residual_block_bound(uint32_t(shard + 1), uint32_t(shards)) * TT_MVMUL_TILE_DIM;
        sum = rv32f_add_value(sum, proxy_rms_partial(input, first, end - first));
    }
    const float variance = rv32f_fma_value(sum, 1.0f / float(TT_GPT_OSS_DIM), 1.0e-5f);
    const float scale = rv32f_rsqrt_approx_value(variance);

    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        const float value = sfpu_mul_value(input[i], scale);
        const float scaled = sfpu_mul_value(value, weight(i));
        const uint32_t encoded = dst_encode_fp32_proxy(std::bit_cast<uint32_t>(scaled));

        output[i] = bf16_to_fp32(pack_dst_bf16_proxy(encoded));
    }
}

void proxy_rms_norm_bf16(const float *input, const TtqTensor &weights, float *output, size_t shards = 1) {
    proxy_rms_norm_bf16_by(input, [&](size_t i) { return bf16_linear_value(weights, i); }, output, shards);
}

void reference_rms_norm_bf16(const float *input, const TtqTensor &weights, float *output) {
    float sum = 0.0f;

    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        sum = std::fma(input[i], input[i], sum);
    }
    const float scale = 1.0f / std::sqrt(sum / float(TT_GPT_OSS_DIM) + 1.0e-5f);
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        output[i] = input[i] * scale * bf16_linear_value(weights, i);
    }
}

// Writes a BRISC image to the L1 at host address `l1` of a tile held in reset, around the ARC firmware's scratch words.
void write_brisc_image(TtSimApi &api, uint64_t l1, const uint8_t *program, size_t size) {
    constexpr uint32_t scratch_end = TT_L1_ARC_FW_SCRATCH_ADDR + TT_L1_ARC_FW_SCRATCH_SIZE;
    api.pci_mem_wr_bytes(l1, program, TT_L1_ARC_FW_SCRATCH_ADDR);
    api.pci_mem_wr_bytes(l1 + scratch_end, program + scratch_end, uint32_t(size - scratch_end));
}

void load_brisc_program(TtSimApi &api, size_t shard, const uint8_t *program, size_t size) {
    write_brisc_image(api, tile_l1_addr(shard, 0), program, size);
}

void release_brisc(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits & ~brisc_soft_reset_bit);
    }
}

void start_brisc_firmware(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_l1_addr(shard, TT_L1_SENTINEL_ADDR), 0);
        write_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR), 0);
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits);
        const uint32_t counters[TT_MAX_SHARDS] = {};
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_L1_ALLGATHER_ARRIVE_ADDR), counters, sizeof(counters));
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_L1_ALLGATHER_TARGET_ADDR), counters, sizeof(counters));
        load_brisc_program(api, shard, brisc_program, sizeof(brisc_program));
    }
    release_brisc(api, mesh);
}

void start_dsl_firmware(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits);
        write_u32(api, tile_l1_addr(shard, DSL_CTRL_ADDR + offsetof(DslCtrl, go)), 0);
        write_u32(api, tile_l1_addr(shard, DSL_CTRL_ADDR + offsetof(DslCtrl, done)), 0);
        load_brisc_program(api, shard, dsl_program, sizeof(dsl_program));
    }
    release_brisc(api, mesh);
}

// One DSL kernel call of a launch: its image's index in the firmware's kernel table and its launch arguments.
struct DslLaunchCall {
    uint32_t kernel;
    std::vector<uint32_t> args;
};

void require_dsl_result(TtSimApi &api, size_t shard) {
    const uint32_t result = read_u32(api, tile_l1_addr(shard, DSL_CTRL_ADDR + offsetof(DslCtrl, result)));
    if (result == 0) {
        return;
    }
    const uint32_t call = read_u32(api, tile_l1_addr(shard, DSL_CTRL_ADDR + offsetof(DslCtrl, failed_call)));
    char text[128];
    std::snprintf(text, sizeof(text), "DSL call %u on shard %zu failed: 0x%08x%s", call, shard, result,
                  (result & 0xFFFF0000u) == DSL_FAIL ? " (check failed at that DSL line)" : "");
    throw std::runtime_error(text);
}

// The control block words of each shard as the host last wrote them (-1: not yet written). A launch writes only the
// words that differ, so the flags kernels raise in their calls' `sync` words stay put: the host wrote those as zeros
// once, and a raised flag holds a GO word that no later launch reuses.
using DslCtrlShadow = std::vector<std::vector<int64_t>>;

// Writes `count` words at byte `offset` of `shard`'s control block, run by run where they differ from `shadow`.
void write_dsl_ctrl(TtSimApi &api, size_t shard, size_t offset, const uint32_t *words, size_t count,
                    std::vector<int64_t> &shadow) {
    const size_t base = offset / sizeof(uint32_t);
    shadow.resize(std::max(shadow.size(), base + count), -1);
    size_t end = 0;
    for (size_t i = 0; i < count; i = end) {
        end = i + 1;
        if (shadow[base + i] == int64_t(words[i])) {
            continue;
        }
        while (end < count && shadow[base + end] != int64_t(words[end])) {
            ++end;
        }
        std::copy(words + i, words + end, shadow.begin() + ptrdiff_t(base + i));
        api.pci_mem_wr_bytes(tile_l1_addr(shard, DSL_CTRL_ADDR + uint32_t((base + i) * sizeof(uint32_t))), words + i,
                             uint32_t((end - i) * sizeof(uint32_t)));
    }
}

// Writes `calls[shard]`'s entries and arguments into the control blocks of shards 0 .. calls.size() - 1, the arguments
// call after call from word 0.
void write_dsl_calls(TtSimApi &api, const std::vector<std::vector<DslLaunchCall>> &calls, DslCtrlShadow &shadow) {
    shadow.resize(std::max(shadow.size(), calls.size()));
    for (size_t shard = 0; shard < calls.size(); ++shard) {
        if (calls[shard].size() > DSL_MAX_CALLS) {
            throw std::runtime_error("DSL launch has more than DSL_MAX_CALLS calls on a shard");
        }
        std::vector<DslCall> table;
        std::vector<uint32_t> args;
        for (const DslLaunchCall &call : calls[shard]) {
            table.push_back({call.kernel, uint32_t(args.size()), uint32_t(call.args.size()), 0});
            args.insert(args.end(), call.args.begin(), call.args.end());
        }
        if (args.size() > sizeof(DslCtrl::args) / sizeof(uint32_t)) {
            throw std::runtime_error("DSL launch arguments do not fit the control block");
        }
        write_dsl_ctrl(api, shard, offsetof(DslCtrl, call), (const uint32_t *)table.data(),
                       table.size() * sizeof(DslCall) / sizeof(uint32_t), shadow[shard]);
        write_dsl_ctrl(api, shard, offsetof(DslCtrl, args), args.data(), args.size(), shadow[shard]);
    }
}

// Runs the first `count` calls `write_dsl_calls` left on shards 0 .. shards - 1 as one launch, `go` a sequence number
// new to every shard; returns each shard's cycles. Every shard's calls and arguments land before any GO word, so a
// kernel may rely on its peers' launch arguments being in place.
std::vector<uint32_t> run_dsl_launch(TtSimApi &api, size_t shards, size_t count, uint32_t go, double max_wall_seconds,
                                     DslCtrlShadow &shadow) {
    if (shadow.size() < shards) {
        throw std::runtime_error("DSL launch before its calls were written");
    }
    for (size_t shard = 0; shard < shards; ++shard) {
        const uint32_t run = uint32_t(count);
        write_dsl_ctrl(api, shard, offsetof(DslCtrl, calls), &run, 1, shadow[shard]);
    }
    for (size_t shard = 0; shard < shards; ++shard) {
        write_u32(api, tile_l1_addr(shard, DSL_CTRL_ADDR + offsetof(DslCtrl, go)), go);
    }
    const auto begin = std::chrono::steady_clock::now();
    std::vector<uint32_t> cycles(shards);
    for (size_t shard = 0; shard < shards; ++shard) {
        while (read_u32(api, tile_l1_addr(shard, DSL_CTRL_ADDR + offsetof(DslCtrl, done))) != go) {
            api.clock(100);
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() > max_wall_seconds) {
                // A failed shard stops raising flags, so its peers time out waiting on it.
                for (size_t other = 0; other < shards; ++other) {
                    if (read_u32(api, tile_l1_addr(other, DSL_CTRL_ADDR + offsetof(DslCtrl, done))) == go) {
                        require_dsl_result(api, other);
                    }
                }
                throw std::runtime_error("DSL launch timed out on shard " + std::to_string(shard));
            }
        }
        require_dsl_result(api, shard);
        cycles[shard] = read_u32(api, tile_l1_addr(shard, DSL_CTRL_ADDR + offsetof(DslCtrl, cycles)));
    }
    return cycles;
}

void stop_brisc_firmware(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits);
    }
}

void issue_brisc_command(TtSimApi &api, TtMeshConfig mesh, size_t max_iterations, double max_wall_seconds = 0.0) {
    const auto begin = std::chrono::steady_clock::now();

    write_u32(api, tile_l1_addr(0, TT_L1_SENTINEL_ADDR), 0);
    for (size_t shard = mesh.shard_count; shard-- > 0;) {
        write_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR), 1);
    }

    for (size_t i = 0; i < max_iterations; ++i) {
        api.clock(100);
        const uint32_t result = read_u32(api, tile_l1_addr(0, TT_L1_SENTINEL_ADDR));
        if (result == TT_SENTINEL_TOKEN) {
            return;
        }
        if ((result & 0xFFF00000u) == 0xBAD00000u) {
            break;
        }
        if (max_wall_seconds > 0.0) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - begin).count();

            if (elapsed > max_wall_seconds) {
                break;
            }
        }
    }

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t result = read_u32(api, tile_l1_addr(shard, TT_L1_SENTINEL_ADDR));
        std::fprintf(stderr, "BRISC shard %zu: sentinel 0x%08x, waypoint 0x%08x, GO %u\n", shard, result,
                     read_u32(api, tile_l1_addr(shard, TT_L1_WAYPOINT_ADDR)),
                     read_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR)));
        for (size_t peer = 0; peer < mesh.local_shard_count(); ++peer) {
            const uint32_t offset = uint32_t(peer * sizeof(uint32_t));

            std::fprintf(stderr, "  sender %zu: arrivals %u, target %u\n", peer,
                         read_u32(api, tile_l1_addr(shard, TT_L1_ALLGATHER_ARRIVE_ADDR + offset)),
                         read_u32(api, tile_l1_addr(shard, TT_L1_ALLGATHER_TARGET_ADDR + offset)));
        }
    }
    throw std::runtime_error("BRISC command did not finish");
}

void make_proxy_b_values(const float *input, size_t k_tiles, uint32_t *b_values) {
    for (size_t k = 0; k < k_tiles; ++k) {
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            b_values[k * TT_MVMUL_TILE_DIM + i] = src_from_bf16_proxy(fp32_to_bf16(input[k * TT_MVMUL_TILE_DIM + i]));
        }
    }
}

// The matvec's two accumulation chains (even and odd K tiles) added on the SFPU, in Dst's internal encoding.
void proxy_fold_chains(const uint32_t (&chains)[2][TT_MVMUL_TILE_DIM], uint32_t *dst_internal) {
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        dst_internal[row] = dst_encode_fp32_proxy(
            sfpu_add_bh(dst_decode_fp32_proxy(chains[0][row]), dst_decode_fp32_proxy(chains[1][row])));
    }
}

void proxy_tensix_matvec_block_bf16_dst(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                        uint32_t *dst_internal) {
    uint32_t chains[2][TT_MVMUL_TILE_DIM] = {};

    if (k_tiles % 4) {
        throw std::runtime_error("incomplete BF16 unpack group");
    }
    tt_matvec_bf16(tiles, b_value_rows, k_tiles, chains, 2, 4);
    proxy_fold_chains(chains, dst_internal);
}

void proxy_tensix_matvec_block_bf16(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                    uint16_t *output) {
    uint32_t dst_internal[TT_MVMUL_TILE_DIM] = {};

    proxy_tensix_matvec_block_bf16_dst(tiles, b_value_rows, k_tiles, dst_internal);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        output[row] = pack_dst_bf16_proxy(dst_internal[row]);
    }
}

void proxy_tensix_matvec_block_bf16_f32(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                        uint32_t *output) {
    uint32_t dst_internal[TT_MVMUL_TILE_DIM] = {};

    proxy_tensix_matvec_block_bf16_dst(tiles, b_value_rows, k_tiles, dst_internal);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        output[row] = dst_decode_fp32_proxy(dst_internal[row]);
    }
}

void proxy_tensix_matvec_block_bfp8_strip(const uint8_t *strip, const uint32_t *b_value_rows, uint16_t *output) {
    uint32_t chains[2][TT_MVMUL_TILE_DIM] = {};
    tt_matvec_bfp8(strip, b_value_rows, TT_MVMUL_K_TILES, chains, 2);
    uint32_t dst_internal[TT_MVMUL_TILE_DIM];
    proxy_fold_chains(chains, dst_internal);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        output[row] = pack_dst_bf16_proxy(dst_internal[row]);
    }
}

void proxy_bf16_matvec_f32(const TtqTensor &weight, const GgufTensor *bias, const float *input, uint32_t *b_values,
                           float *output) {
    const size_t columns = size_t(weight.shape[0]);
    const size_t rows = size_t(weight.shape[1]);
    if (columns > proxy_b_values_count) {
        throw std::runtime_error("device proxy BF16 matvec source width exceeds scratch size");
    }
    const size_t k_tiles = columns / TT_MVMUL_TILE_DIM;
    const size_t block_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES;
    uint32_t block_output[TT_MVMUL_TILE_DIM];
    const float *bias_values = bias ? (const float *)bias->data : nullptr;

    make_proxy_b_values(input, k_tiles, b_values);
    for (size_t row_base = 0; row_base < rows; row_base += TT_MVMUL_TILE_DIM) {
        const uint8_t *block = (const uint8_t *)weight.data + (row_base / TT_MVMUL_TILE_DIM) * block_bytes;

        proxy_tensix_matvec_block_bf16_f32(block, b_values, k_tiles, block_output);
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            uint32_t value = block_output[i];
            if (bias) {
                const uint32_t bias_value = std::bit_cast<uint32_t>(bias_values[row_base + i]);
                value = pack_l1_acc_fp32_proxy(bias_value, value);
            }
            output[row_base + i] = std::bit_cast<float>(value);
        }
    }
}

void proxy_bf16_matvec(const TtqTensor &weight, const TtqTensor *bias, const float *input, uint32_t *b_values,
                       float *output) {
    const size_t columns = size_t(weight.shape[0]);
    const size_t rows = size_t(weight.shape[1]);
    if (columns > proxy_b_values_count) {
        throw std::runtime_error("device proxy BF16 matvec source width exceeds scratch size");
    }
    const size_t k_tiles = columns / TT_MVMUL_TILE_DIM;
    const size_t block_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES;
    uint16_t block_output[TT_MVMUL_TILE_DIM];

    make_proxy_b_values(input, k_tiles, b_values);
    for (size_t row_base = 0; row_base < rows; row_base += TT_MVMUL_TILE_DIM) {
        const uint8_t *block = (const uint8_t *)weight.data + (row_base / TT_MVMUL_TILE_DIM) * block_bytes;

        proxy_tensix_matvec_block_bf16(block, b_values, k_tiles, block_output);
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            uint16_t value = block_output[i];
            if (bias) {
                value = pack_l1_acc_bf16_proxy(bf16_linear_bits(*bias, row_base + i), value);
            }
            output[row_base + i] = bf16_to_fp32(value);
        }
    }
}

void proxy_bfp8_matvec_2880(const TtqTensor &weight, const TtqTensor &bias, const float *input, size_t expert,
                            uint32_t *b_values, float *output) {
    constexpr size_t blocks_per_expert = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM;
    constexpr size_t block_bytes = TT_BFP8_STRIP_BYTES;
    uint16_t block_output[TT_MVMUL_TILE_DIM];

    make_proxy_b_values(input, TT_MVMUL_K_TILES, b_values);
    for (size_t row_base = 0; row_base < TT_GPT_OSS_DIM; row_base += TT_MVMUL_TILE_DIM) {
        const size_t block_index = expert * blocks_per_expert + row_base / TT_MVMUL_TILE_DIM;
        const uint8_t *block = (const uint8_t *)weight.data + block_index * block_bytes;

        proxy_tensix_matvec_block_bfp8_strip(block, b_values, block_output);
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            const uint16_t bias_value = bf16_linear_bits(bias, expert * TT_GPT_OSS_DIM + row_base + i);

            output[row_base + i] = bf16_to_fp32(pack_l1_acc_bf16_proxy(bias_value, block_output[i]));
        }
    }
}

void proxy_bfp8_matvec_bf16_2880(const TtqTensor &weight, const TtqTensor &bias, const float *input, size_t expert,
                                 uint32_t *b_values, uint16_t *output) {
    constexpr size_t blocks_per_expert = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM;
    constexpr size_t block_bytes = TT_BFP8_STRIP_BYTES;
    uint16_t block_output[TT_MVMUL_TILE_DIM];

    make_proxy_b_values(input, TT_MVMUL_K_TILES, b_values);
    for (size_t row_base = 0; row_base < TT_GPT_OSS_DIM; row_base += TT_MVMUL_TILE_DIM) {
        const size_t block_index = expert * blocks_per_expert + row_base / TT_MVMUL_TILE_DIM;
        const uint8_t *block = (const uint8_t *)weight.data + block_index * block_bytes;

        proxy_tensix_matvec_block_bfp8_strip(block, b_values, block_output);
        for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            const uint16_t bias_value = bf16_linear_bits(bias, expert * TT_GPT_OSS_DIM + row_base + i);

            output[row_base + i] = pack_l1_acc_bf16_proxy(bias_value, block_output[i]);
        }
    }
}

void proxy_moe_reduce_down4(const uint16_t *down4, const std::array<float, 4> &scales, float *output) {
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        uint32_t accum = 0;
        for (size_t selected = 0; selected < 4; ++selected) {
            const float value = bf16_to_fp32(down4[selected * TT_GPT_OSS_DIM + i]);
            const uint32_t scale_bits = std::bit_cast<uint32_t>(scales[selected]);
            const uint32_t value_bits = std::bit_cast<uint32_t>(value);
            accum = selected ? sfpu_mad_bh(value_bits, scale_bits, accum) : sfpu_mul_bh(value_bits, scale_bits);
        }
        output[i] = std::bit_cast<float>(accum);
    }
}

void proxy_swiglu(const float *gate, const float *up, float *output) {
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        output[i] = device_swiglu_sfpu_value(gate[i], up[i]);
    }
}

struct DramLocation {
    uint32_t channel = 0;
    uint64_t offset = 0;
};

// Where `shard` reads `tensor`: its stripe, or its chip's copy.
DramLocation tensor_location(const TtqTensor &tensor, size_t shard) {
    if (!tensor.dram_loaded) {
        throw std::runtime_error("TTQ tensor is not loaded in simulator DRAM: " + tensor.name);
    }
    if (tensor.dram_striped) {
        return {tensor.stripe_channel[shard], tensor.stripe_offset[shard]};
    }
    const DramRegion &region = tensor.chip_regions[shard / TtMeshConfig::tiles_per_chip];
    return {region.channel, region.offset};
}

void write_tensor_ref(TtSimApi &api, size_t shard, uint32_t coord_addr, uint32_t src_addr, const TtqTensor &tensor) {
    const DramLocation location = tensor_location(tensor, shard);
    write_u32(api, tile_l1_addr(shard, coord_addr), dram_coord(location.channel, shard));
    write_u32(api, tile_l1_addr(shard, src_addr), uint32_t(location.offset));
}

void write_dram_ref(TtSimApi &api, size_t shard, uint32_t coord_addr, uint32_t src_addr, const DramRegion &region) {
    write_u32(api, tile_l1_addr(shard, coord_addr), dram_coord(region.channel, shard));
    write_u32(api, tile_l1_addr(shard, src_addr), uint32_t(region.offset));
}

void put_dram_ref(uint32_t *desc, size_t ref_index, uint32_t channel, uint64_t offset, size_t shard) {
    if (offset > UINT32_MAX) {
        throw std::runtime_error("simulator DRAM reference offset does not fit in firmware mailbox");
    }
    desc[ref_index * 2] = dram_coord(channel, shard);
    desc[ref_index * 2 + 1] = uint32_t(offset);
}

void put_tensor_ref(uint32_t *desc, size_t ref_index, const TtqTensor &tensor, size_t shard) {
    const DramLocation location = tensor_location(tensor, shard);
    put_dram_ref(desc, ref_index, location.channel, location.offset, shard);
}

void put_region_ref(uint32_t *desc, size_t ref_index, const DramRegion &region, size_t shard) {
    put_dram_ref(desc, ref_index, region.channel, region.offset, shard);
}

struct SimLayer {
    const TtqTensor *attention_norm = nullptr;
    const TtqTensor *post_attention_norm = nullptr;
    const TtqTensor *query_weight = nullptr;
    const TtqTensor *query_bias = nullptr;
    const GgufTensor *query_bias_f32 = nullptr;
    const TtqTensor *key_weight = nullptr;
    const TtqTensor *key_bias = nullptr;
    const GgufTensor *key_bias_f32 = nullptr;
    const TtqTensor *value_weight = nullptr;
    const TtqTensor *value_bias = nullptr;
    const GgufTensor *value_bias_f32 = nullptr;
    const TtqTensor *attention_output_weight = nullptr;
    const TtqTensor *attention_output_bias = nullptr;
    const GgufTensor *attention_output_bias_f32 = nullptr;
    const TtqTensor *attention_sinks = nullptr;
    const TtqTensor *router_weight = nullptr;
    const TtqTensor *router_bias = nullptr;
    const GgufTensor *router_bias_f32 = nullptr;
    const TtqTensor *gate_weight = nullptr;
    const TtqTensor *gate_bias = nullptr;
    const TtqTensor *up_weight = nullptr;
    const TtqTensor *up_bias = nullptr;
    const TtqTensor *down_weight = nullptr;
    const TtqTensor *down_bias = nullptr;
    const GgufTensor *cpu_attention_norm = nullptr;
    const GgufTensor *cpu_post_attention_norm = nullptr;
    const GgufTensor *cpu_query_weight = nullptr;
    const GgufTensor *cpu_query_bias = nullptr;
    const GgufTensor *cpu_key_weight = nullptr;
    const GgufTensor *cpu_key_bias = nullptr;
    const GgufTensor *cpu_value_weight = nullptr;
    const GgufTensor *cpu_value_bias = nullptr;
    const GgufTensor *cpu_attention_output_weight = nullptr;
    const GgufTensor *cpu_attention_output_bias = nullptr;
    const GgufTensor *cpu_attention_sinks = nullptr;
    const GgufTensor *cpu_router_weight = nullptr;
    const GgufTensor *cpu_router_bias = nullptr;
    const GgufTensor *cpu_gate_weight = nullptr;
    const GgufTensor *cpu_gate_bias = nullptr;
    const GgufTensor *cpu_up_weight = nullptr;
    const GgufTensor *cpu_up_bias = nullptr;
    const GgufTensor *cpu_down_weight = nullptr;
    const GgufTensor *cpu_down_bias = nullptr;
    std::array<DramRegion, TT_MAX_GLOBAL_SHARDS> key_cache_dram;
    std::array<DramRegion, TT_MAX_GLOBAL_SHARDS> value_cache_dram;
    std::vector<float> key_cache;
    std::vector<float> value_cache;
};

struct HostProfile {
    std::array<uint64_t, TT_PROFILE_STAGES> device = {};
    double stage = 0;
    double command = 0;
    double convert = 0;
    size_t tokens = 0;
    size_t logits_tokens = 0;
};

struct SimModelState {
    HostProfile profile;
    const TtqTensor *embeddings = nullptr;
    const TtqTensor *output_norm = nullptr;
    const TtqTensor *output = nullptr;
    const GgufTensor *cpu_embeddings = nullptr;
    const GgufTensor *cpu_output_norm = nullptr;
    const GgufTensor *cpu_output = nullptr;
    std::vector<SimLayer> layers;
    std::array<DramRegion, TT_MAX_GLOBAL_SHARDS> attention_scores_dram;
    std::vector<float> rope_cosines;
    std::vector<float> rope_sines;
    std::vector<float> x;
    std::vector<float> normalized;
    std::vector<float> query;
    std::vector<float> key;
    std::vector<float> value;
    std::vector<float> attended;
    std::vector<float> projected;
    std::vector<float> residual;
    std::vector<float> router;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> hidden;
    std::vector<float> down;
    std::vector<uint16_t> down4;
    std::vector<float> moe_output;
    std::vector<float> logits;
    std::vector<uint16_t> logits_storage;
    uint16_t *logits_bf16 = nullptr;
    size_t norm_shards = 1;
    std::array<uint64_t, TtMeshConfig::max_chips> logits_noc_address = {};
    std::array<uint64_t, TtMeshConfig::max_chips> embedding_noc_address = {};
    std::vector<std::byte> embedding_storage;
    std::vector<float> attention_scores;
    std::array<uint32_t, proxy_b_values_count> proxy_b_values = {};
    std::vector<size_t> expert_indices;
    std::array<float, 4> expert_weights = {};
};

void proxy_forward_token(SimModelState &state, int32_t token, size_t position, size_t layer_limit);
double proxy_finish_logits(SimModelState &state);
int32_t sim_argmax(const float *values, size_t count);

uint64_t pin_host_buffer(size_t chip, void *buffer, uint64_t bytes) {
    tenstorrent_pin_pages pin{};
    pin.in.output_size_bytes = sizeof(pin.out);
    pin.in.virtual_address = uint64_t(uintptr_t(buffer));
    pin.in.size = bytes;
    if (ioctl(current_runtime->devices[chip].fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) < 0) {
        throw std::runtime_error("cannot pin host buffer for NOC DMA: " + std::string(std::strerror(errno)));
    }
    require_direct_dma_range(pin.out.physical_address, bytes);
    return pin.out.physical_address;
}

void enable_host_dma(SimModelState &state, TtMeshConfig mesh, bool is_silicon) {
    const uint64_t logits_bytes = align_u64(TT_GPT_OSS_VOCAB * sizeof(uint16_t), 4096);
    std::byte *embedding = nullptr;
    const uint64_t embedding_bytes = align_u64(state.embeddings->size, 4096);
    if (is_silicon) {
        arm_shard0_reset_on_close();
    }
    if (mesh.chip_count() > 1) {
        if (is_silicon) {
            state.embedding_storage.resize(embedding_bytes + 4096);
            embedding = (std::byte *)align_u64(uint64_t(uintptr_t(state.embedding_storage.data())), 4096);
            std::memcpy(embedding, state.embeddings->data, state.embeddings->size);
        } else {
            embedding = (std::byte *)state.embeddings->data;
        }
    }
    if (!is_silicon) {
        current_runtime->sim_embedding = embedding;
        current_runtime->sim_embedding_bytes = embedding ? state.embeddings->size : 0;
        current_runtime->sim_logits = (std::byte *)state.logits_bf16;
    }
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        state.logits_noc_address[chip] =
            is_silicon ? pin_host_buffer(chip, state.logits_bf16, logits_bytes) : sim_logits_noc_base;
        if (embedding) {
            state.embedding_noc_address[chip] =
                is_silicon ? pin_host_buffer(chip, embedding, embedding_bytes) : sim_embedding_noc_base;
        }
    }
}

void write_logits_ref(TtSimApi &api, size_t shard, const SimModelState &state) {
    const uint64_t address = state.logits_noc_address[shard / TtMeshConfig::tiles_per_chip];
    write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_LOGITS_COORD_ADDR), pcie_tile_coord);
    write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_LOGITS_SRC_ADDR), uint32_t(address));
    write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_LOGITS_MID_ADDR), uint32_t(address >> 32));
}

void write_token_config(TtSimApi &api, TtMeshConfig mesh, const SimModelState &state, size_t layer_count) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        for (size_t stripe = 0; mesh.chip_count() == 1 && stripe < mesh.shard_count; ++stripe) {
            const uint32_t addr = TT_L1_EMBEDDING_STRIPE_ADDR + uint32_t(stripe * 8u);

            write_u32(api, tile_l1_addr(shard, addr), dram_coord(state.embeddings->stripe_channel[stripe], shard));
            write_u32(api, tile_l1_addr(shard, addr + 4u), uint32_t(state.embeddings->stripe_offset[stripe]));
        }
        const uint64_t embedding = state.embedding_noc_address[shard / TtMeshConfig::tiles_per_chip];
        write_u32(api, tile_l1_addr(shard, TT_L1_EMBEDDING_DMA_ADDR), uint32_t(embedding));
        write_u32(api, tile_l1_addr(shard, TT_L1_EMBEDDING_DMA_ADDR + 4), uint32_t(embedding >> 32));
        write_tensor_ref(api, shard, TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR, TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR,
                         *state.output_norm);
        write_tensor_ref(api, shard, TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR, TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR,
                         *state.output);
        write_logits_ref(api, shard, state);
        write_dram_ref(api, shard, TT_L1_ATTENTION_SCORE_COORD_ADDR, TT_L1_ATTENTION_SCORE_SRC_ADDR,
                       state.attention_scores_dram[shard]);
        write_u32(api, tile_l1_addr(shard, TT_L1_LAYER_COUNT_ADDR), uint32_t(layer_count));
        write_u32(api, tile_l1_addr(shard, TT_L1_EXPERT_COUNT_ADDR), uint32_t(state.router.size()));
        write_u32(api, tile_l1_addr(shard, TT_L1_COMMAND_ADDR), TT_COMMAND_TOKEN);
    }
}

// The device's RoPE tables for `position`: cosines repeated, sines negated in the first half.
void rope_tables(const SimModelState &state, size_t position, float *cosines, float *sines) {
    const float *position_cosines = state.rope_cosines.data() + position * (TT_GPT_OSS_HEAD_SIZE / 2);
    const float *position_sines = state.rope_sines.data() + position * (TT_GPT_OSS_HEAD_SIZE / 2);
    for (size_t i = 0; i < TT_GPT_OSS_HEAD_SIZE / 2; ++i) {
        cosines[i] = position_cosines[i];
        cosines[i + TT_GPT_OSS_HEAD_SIZE / 2] = position_cosines[i];
        sines[i] = -position_sines[i];
        sines[i + TT_GPT_OSS_HEAD_SIZE / 2] = position_sines[i];
    }
}

void device_token(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, int32_t token, size_t position,
                  size_t layer_count, bool compute_logits, bool is_silicon) {
    const auto profile_time = [] {
        return profiling_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    };
    const auto stage_begin = profile_time();
    std::array<float, TT_ROPE_TABLE_ENTRIES> rope_cos_table = {};
    std::array<float, TT_ROPE_TABLE_ENTRIES> rope_sin_table = {};

    if (layer_count > TT_GPT_OSS_MAX_LAYERS || layer_count > state.layers.size()) {
        throw std::runtime_error("simulator layer count is too large");
    }
    rope_tables(state, position, rope_cos_table.data(), rope_sin_table.data());
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        /* Every shard ropes its own Q and K slice, so all of them need the tables. */
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_ROPE_COS_L1_ADDR), rope_cos_table.data(),
                             TT_ROPE_TABLE_ENTRIES * sizeof(float));
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_ROPE_SIN_L1_ADDR), rope_sin_table.data(),
                             TT_ROPE_TABLE_ENTRIES * sizeof(float));
        write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_INDEX_ADDR), uint32_t(token));
        write_u32(api, tile_l1_addr(shard, TT_L1_LAYER_POSITION_ADDR), uint32_t(position));
        write_u32(api, tile_l1_addr(shard, TT_L1_TOKEN_FLAGS_ADDR),
                  (compute_logits ? TT_TOKEN_FLAG_LOGITS : 0u) | (profiling_enabled ? TT_TOKEN_FLAG_PROFILE : 0u));
    }
    const auto command_begin = profile_time();
    issue_brisc_command(api, mesh, 400000000u * (uint32_t(layer_count) + 1u), is_silicon ? 10.0 : 0.0);
    const auto command_end = profile_time();
    if (compute_logits) {
        for (size_t i = 0; i < TT_GPT_OSS_VOCAB; ++i) {
            state.logits[i] = bf16_to_fp32(state.logits_bf16[i]);
        }
    }
    if (profiling_enabled) {
        HostProfile &profile = state.profile;
        profile.stage += seconds_since(stage_begin, command_begin);
        profile.command += seconds_since(command_begin, command_end);
        ++profile.tokens;
        if (compute_logits) {
            profile.convert += seconds_since(command_end, profile_time());
            ++profile.logits_tokens;
        }
        std::array<uint32_t, TT_PROFILE_STAGES> cycles;
        api.pci_mem_rd_bytes(tile_l1_addr(0, TT_L1_PROFILE_STAGE_ADDR), cycles.data(), sizeof(cycles));
        for (size_t i = 0; i < cycles.size(); ++i) {
            profile.device[i] += cycles[i];
        }
    }
}

// The --profile stages (TT_PROFILE_*), then the DSL kernels' DRAM reads and writes of what tt-lab keeps in L1.
const char *const profile_stage_names[] = {"embedding", "rms norm",  "q/k/v",      "rope",    "kv cache",
                                           "attention", "o project", "router",     "experts", "swiglu",
                                           "residual",  "logits",    "completion", "dram io"};

void print_stage_cycles(const uint64_t *cycles, size_t stages, size_t tokens) {
    uint64_t total = 0;
    for (size_t i = 0; i < stages; ++i) {
        total += cycles[i];
    }
    for (size_t i = 0; i < stages; ++i) {
        std::fprintf(stderr, "  %-10s %12.0f cycles/token  %5.1f%%\n", profile_stage_names[i],
                     double(cycles[i]) / double(tokens), total ? 100.0 * double(cycles[i]) / double(total) : 0.0);
    }
    std::fprintf(stderr, "  total      %12.0f cycles/token\n", double(total) / double(tokens));
}

void report_profile(const HostProfile &profile) {
    if (!profile.tokens) {
        return;
    }
    std::fprintf(stderr, "profile: %zu tokens, shard 0 BRISC timeline (includes waits and overlap)\n", profile.tokens);
    print_stage_cycles(profile.device.data(), profile.device.size(), profile.tokens);
    std::fprintf(stderr, "host: setup %.3f ms/token, command %.3f ms/token",
                 profile.stage * 1000 / double(profile.tokens), profile.command * 1000 / double(profile.tokens));
    if (profile.logits_tokens) {
        std::fprintf(stderr, ", convert %.3f ms/logits token (%zu tokens)",
                     profile.convert * 1000 / double(profile.logits_tokens), profile.logits_tokens);
    }
    std::fputc('\n', stderr);
}

float sim_dot(const float *a, const float *b, size_t count) {
    float result = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

void sim_apply_rope(const float *cosines, const float *sines, float *vector, size_t heads, size_t position) {
    const float *position_cosines = cosines + position * (TT_GPT_OSS_HEAD_SIZE / 2);
    const float *position_sines = sines + position * (TT_GPT_OSS_HEAD_SIZE / 2);

    for (size_t head = 0; head < heads; ++head) {
        float *values = vector + head * TT_GPT_OSS_HEAD_SIZE;
        for (size_t pair = 0; pair < TT_GPT_OSS_HEAD_SIZE / 2; ++pair) {
            const float cosine = position_cosines[pair];
            const float sine = position_sines[pair];
            const float x = values[pair];
            const float y = values[pair + TT_GPT_OSS_HEAD_SIZE / 2];
            values[pair] = x * cosine - y * sine;
            values[pair + TT_GPT_OSS_HEAD_SIZE / 2] = x * sine + y * cosine;
        }
    }
}

void proxy_apply_rope_sfpu(const float *cosines, const float *sines, float *vector, size_t heads, size_t position) {
    const float *position_cosines = cosines + position * (TT_GPT_OSS_HEAD_SIZE / 2);
    const float *position_sines = sines + position * (TT_GPT_OSS_HEAD_SIZE / 2);

    for (size_t head = 0; head < heads; ++head) {
        float *values = vector + head * TT_GPT_OSS_HEAD_SIZE;
        for (size_t pair = 0; pair < TT_GPT_OSS_HEAD_SIZE / 2; ++pair) {
            const float cosine = position_cosines[pair];
            const float sine = position_sines[pair];
            const float x = values[pair];
            const float y = values[pair + TT_GPT_OSS_HEAD_SIZE / 2];
            const float x_cos = sfpu_mul_value(x, cosine);
            const float y_cos = sfpu_mul_value(y, cosine);

            values[pair] = pack_sfpu_bf16_value(sfpu_mad_value(-y, sine, x_cos));
            values[pair + TT_GPT_OSS_HEAD_SIZE / 2] = pack_sfpu_bf16_value(sfpu_mad_value(x, sine, y_cos));
        }
    }
}

void attention_window(size_t layer_index, size_t position, size_t *first, size_t *count) {
    constexpr size_t sliding_window = 128;

    *first = layer_index % 2 == 0 && position + 1 > sliding_window ? position + 1 - sliding_window : 0;
    *count = position + 1 - *first;
}

void sim_attention_from_cache(const SimLayer &layer, size_t layer_index, size_t position, const float *query,
                              float *output, std::vector<float> &scores, bool cpu_sinks) {
    size_t first;
    size_t count;
    const float scale = 1.0f / std::sqrt(float(TT_GPT_OSS_HEAD_SIZE));

    attention_window(layer_index, position, &first, &count);

    for (size_t head = 0; head < TT_GPT_OSS_QUERY_HEADS; ++head) {
        const size_t kv_head = head / (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS);
        const float *q = query + head * TT_GPT_OSS_HEAD_SIZE;
        const float sink = cpu_sinks ? ((const float *)layer.cpu_attention_sinks->data)[head]
                                     : bf16_linear_value(*layer.attention_sinks, head);
        float maximum = sink;
        for (size_t i = 0; i < count; ++i) {
            const float *k =
                layer.key_cache.data() + ((first + i) * TT_GPT_OSS_KV_HEADS + kv_head) * TT_GPT_OSS_HEAD_SIZE;
            scores[i] = sim_dot(q, k, TT_GPT_OSS_HEAD_SIZE) * scale;
            maximum = std::max(maximum, scores[i]);
        }
        float denominator = std::exp(sink - maximum);
        for (size_t i = 0; i < count; ++i) {
            scores[i] = std::exp(scores[i] - maximum);
            denominator += scores[i];
        }
        float *result = output + head * TT_GPT_OSS_HEAD_SIZE;
        std::fill(result, result + TT_GPT_OSS_HEAD_SIZE, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            const float weight = scores[i] / denominator;
            const float *v =
                layer.value_cache.data() + ((first + i) * TT_GPT_OSS_KV_HEADS + kv_head) * TT_GPT_OSS_HEAD_SIZE;
            for (size_t d = 0; d < TT_GPT_OSS_HEAD_SIZE; ++d) {
                result[d] += weight * v[d];
            }
        }
    }
}

float attention_exp_approx(float x) {
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2 = 0.6931471805599453f;

    if (x <= -20.0f) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        x = 0.0f;
    }

    int n = int(std::nearbyint(rv32f_mul_value(x, inv_ln2)));
    const float r = rv32f_sub_value(x, rv32f_mul_value(float(n), ln2));
    const float r2 = rv32f_mul_value(r, r);
    const float poly1 = rv32f_add_value(r, 1.0f);
    const float r3 = rv32f_mul_value(r, r2);
    const float poly2 = rv32f_fma_value(r2, 0.5f, poly1);
    const float r4 = rv32f_mul_value(r2, r2);
    const float poly3 = rv32f_fma_value(r3, 0.1666666716f, poly2);
    const float r5 = rv32f_mul_value(r, r4);
    const float poly4 = rv32f_fma_value(r4, 0.0416666679f, poly3);
    const float poly5 = rv32f_fma_value(r5, 0.0083333338f, poly4);

    if (n < -126) {
        return 0.0f;
    }

    const uint32_t scale_bits = uint32_t(n + 127) << 23;
    const float scale = std::bit_cast<float>(scale_bits);
    return rv32f_mul_value(scale, poly5);
}

// Match sfpu_exp_negative: separate ADD/MUL instructions and fused polynomial terms.
float attention_exp_sfpu(float score, float maximum) {
    constexpr uint32_t one = 0x3F800000u;
    const uint32_t x = sfpu_add_bh(std::bit_cast<uint32_t>(score), std::bit_cast<uint32_t>(maximum) ^ 0x80000000u);
    const uint32_t bound = sfpu_add_bh(0x41A00000u, x);

    if (int32_t(bound - 1u) < 0) {
        return 0.0f;
    }

    const uint32_t t = sfpu_mul_bh(x, 0x3FB8AA3Bu);
    const uint32_t rounded = sfpu_add_bh(t, 0x4B400000u);
    const uint32_t n = sfpu_add_bh(rounded, 0x4B400000u ^ 0x80000000u);
    const uint32_t reduced = sfpu_mul_bh(n, 0x3F317218u);
    const uint32_t r = sfpu_add_bh(x, reduced ^ 0x80000000u);
    const uint32_t r2 = sfpu_mul_bh(r, r);
    uint32_t poly = sfpu_add_bh(r, one);

    poly = sfpu_mad_bh(r2, 0x3F000000u, poly);
    const uint32_t r3 = sfpu_mul_bh(r, r2);
    poly = sfpu_mad_bh(r3, 0x3E2AAAABu, poly);
    const uint32_t r4 = sfpu_mul_bh(r2, r2);
    poly = sfpu_mad_bh(r4, 0x3D2AAAABu, poly);
    const uint32_t r5 = sfpu_mul_bh(r, r4);
    poly = sfpu_mad_bh(r5, 0x3C088889u, poly);

    const uint32_t scale = ((rounded + 127u) & 0xFFu) << 23;
    return std::bit_cast<float>(sfpu_mul_bh(scale, poly));
}

float attention_recip_approx(float x) {
    float y = std::bit_cast<float>(0x7EF311C3u - std::bit_cast<uint32_t>(x));

    y = rv32f_mul_value(y, rv32f_fnmsub_value(x, y, 2.0f));
    y = rv32f_mul_value(y, rv32f_fnmsub_value(x, y, 2.0f));
    y = rv32f_mul_value(y, rv32f_fnmsub_value(x, y, 2.0f));
    return y;
}

float proxy_attention_score_sfpu(const uint16_t *query, const float *key, size_t query_base) {
    float partials[8];

    for (size_t col = 0; col < 8; ++col) {
        float rows[4];
        for (size_t row = 0; row < 4; ++row) {
            const size_t dim = row * 16 + col * 2;
            const float q0 = bf16_to_fp32(query[query_base + dim]);
            const float k0 = bf16_to_fp32(fp32_to_bf16(key[dim]));
            const float q1 = bf16_to_fp32(query[query_base + dim + 1]);
            const float k1 = bf16_to_fp32(fp32_to_bf16(key[dim + 1]));
            const float product = sfpu_mul_value(q0, k0);
            rows[row] = sfpu_mad_value(q1, k1, product);
        }
        partials[col] = sfpu_add_value(sfpu_add_value(rows[3], rows[2]), sfpu_add_value(rows[1], rows[0]));
    }

    for (size_t stage = 1; stage < 8; stage <<= 1) {
        float rotated[8];

        for (size_t i = 0; i < 8; ++i) {
            rotated[i] = partials[(i + 8 - stage) & 7];
        }
        for (size_t i = 0; i < 8; ++i) {
            partials[i] = sfpu_add_value(rotated[i], partials[i]);
        }
    }
    return sfpu_mul_value(0.125f, partials[0]);
}

void proxy_attention_rv32f(const SimLayer &layer, size_t layer_index, size_t position, const float *query,
                           float *scores, float *output) {
    size_t first;
    size_t count;
    uint16_t query_bf16[gpt_oss_query_width];
    float maximum[TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS];
    float denominator[TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS];
    float reciprocal[TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS];
    float head_output[TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS][TT_GPT_OSS_HEAD_SIZE];

    attention_window(layer_index, position, &first, &count);
    for (size_t i = 0; i < gpt_oss_query_width; ++i) {
        query_bf16[i] = fp32_to_bf16(query[i]);
    }

    for (size_t kv_head = 0; kv_head < TT_GPT_OSS_KV_HEADS; ++kv_head) {
        const size_t head_base = kv_head * (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS);
        for (size_t local_head = 0; local_head < TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS; ++local_head) {
            maximum[local_head] = bf16_linear_value(*layer.attention_sinks, head_base + local_head);
        }
        for (size_t token = 0; token < count; ++token) {
            const float *key =
                layer.key_cache.data() + ((first + token) * TT_GPT_OSS_KV_HEADS + kv_head) * TT_GPT_OSS_HEAD_SIZE;
            for (size_t local_head = 0; local_head < TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS; ++local_head) {
                const size_t query_base = (head_base + local_head) * TT_GPT_OSS_HEAD_SIZE;
                const float sum = proxy_attention_score_sfpu(query_bf16, key, query_base);

                scores[token * (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS) + local_head] = sum;
                maximum[local_head] = rv32f_max_value(maximum[local_head], sum);
            }
        }

        for (size_t local_head = 0; local_head < TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS; ++local_head) {
            const float sink = bf16_linear_value(*layer.attention_sinks, head_base + local_head);

            denominator[local_head] = attention_exp_approx(sink - maximum[local_head]);
        }
        for (size_t token = 0; token < count; ++token) {
            for (size_t local_head = 0; local_head < TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS; ++local_head) {
                const size_t score_index = token * (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS) + local_head;

                scores[score_index] = attention_exp_sfpu(scores[score_index], maximum[local_head]);
            }
        }

        for (size_t chunk = 0; chunk < count; chunk += TT_ATTENTION_SCORE_CHUNK_TOKENS) {
            const size_t tokens = std::min(count - chunk, size_t(TT_ATTENTION_SCORE_CHUNK_TOKENS));
            const size_t complete = tokens >= 16 ? tokens / 8 * 8 : 0;
            for (size_t head = 0; head < TT_GPT_OSS_QUERY_GROUP; ++head) {
                if (complete) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        uint32_t sum = std::bit_cast<uint32_t>(scores[(chunk + lane) * TT_GPT_OSS_QUERY_GROUP + head]);
                        for (size_t token = lane + 8; token < complete; token += 8) {
                            sum = pack_l1_acc_fp32_proxy(
                                sum, std::bit_cast<uint32_t>(scores[(chunk + token) * TT_GPT_OSS_QUERY_GROUP + head]));
                        }
                        denominator[head] = rv32f_add_value(denominator[head], std::bit_cast<float>(sum));
                    }
                }
                for (size_t token = complete; token < tokens; ++token) {
                    denominator[head] =
                        rv32f_add_value(denominator[head], scores[(chunk + token) * TT_GPT_OSS_QUERY_GROUP + head]);
                }
            }
        }

        for (size_t local_head = 0; local_head < TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS; ++local_head) {
            reciprocal[local_head] = attention_recip_approx(denominator[local_head]);
            for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                head_output[local_head][dim] = 0.0f;
            }
        }
        for (size_t token = 0; token < count; ++token) {
            const float *value =
                layer.value_cache.data() + ((first + token) * TT_GPT_OSS_KV_HEADS + kv_head) * TT_GPT_OSS_HEAD_SIZE;
            for (size_t local_head = 0; local_head < TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS; ++local_head) {
                const size_t score_index = token * (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS) + local_head;
                const float weight = scores[score_index];

                for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                    head_output[local_head][dim] =
                        sfpu_mad_value(bf16_to_fp32(fp32_to_bf16(value[dim])), weight, head_output[local_head][dim]);
                }
            }
        }
        for (size_t local_head = 0; local_head < TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS; ++local_head) {
            const size_t query_base = (head_base + local_head) * TT_GPT_OSS_HEAD_SIZE;

            for (size_t dim = 0; dim < TT_GPT_OSS_HEAD_SIZE; ++dim) {
                output[query_base + dim] =
                    pack_sfpu_bf16_value(sfpu_mul_value(head_output[local_head][dim], reciprocal[local_head]));
            }
        }
    }
}

void sim_select_top4(const std::vector<float> &router, std::vector<size_t> &indices, std::array<float, 4> &weights) {
    for (size_t i = 0; i < router.size(); ++i) {
        indices[i] = i;
    }
    for (size_t i = 0; i < 4; ++i) {
        size_t best = i;
        for (size_t j = i + 1; j < router.size(); ++j) {
            if (router[indices[j]] > router[indices[best]]) {
                best = j;
            }
        }
        const size_t tmp = indices[i];
        indices[i] = indices[best];
        indices[best] = tmp;
    }

    float maximum = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < 4; ++i) {
        maximum = std::max(maximum, router[indices[i]]);
    }
    float weight_sum = 0.0f;
    for (size_t i = 0; i < 4; ++i) {
        weights[i] = std::exp(router[indices[i]] - maximum);
        weight_sum += weights[i];
    }
    for (size_t i = 0; i < 4; ++i) {
        weights[i] /= weight_sum;
    }
}

void proxy_select_top4(const std::vector<float> &router, std::vector<size_t> &indices, std::array<float, 4> &weights) {
    float exp_weights[4];
    // Mirror the SFPSWAP network, including its sign-dependent handling of equal values.
    // Each entry represents a paired value/index lane; transpose exchanges register/subvector axes.
    struct Entry {
        uint32_t value;
        size_t index;
    };
    Entry reg[4][4][8];
    for (size_t r = 0; r < 4; ++r) {
        for (size_t s = 0; s < 4; ++s) {
            for (size_t c = 0; c < 8; ++c) {
                const size_t i = (r / 2) * 64 + (r & 1) + 16 * s + 2 * c;
                reg[r][s][c] = {i < router.size() ? std::bit_cast<uint32_t>(router[i]) : 0u, i};
            }
        }
    }
    const auto swap = [&](size_t a, size_t b, unsigned mode) {
        for (size_t s = 0; s < 4; ++s) {
            const bool a_max = mode == 1 || (mode == 2 ? s < 2 : (s & 1) == 0);
            for (size_t c = 0; c < 8; ++c) {
                const uint32_t av = reg[a][s][c].value;
                const uint32_t bv = reg[b][s][c].value;
                const int32_t ak = int32_t(av ^ (uint32_t(int32_t(av) >> 30) >> 1));
                const int32_t bk = int32_t(bv ^ (uint32_t(int32_t(bv) >> 30) >> 1));
                const bool smaller = ak < bk || (av == bv && (av >> 31));
                if (smaller == a_max) {
                    std::swap(reg[a][s][c], reg[b][s][c]);
                }
            }
        }
    };
    const auto transpose = [&] {
        for (size_t r = 0; r < 4; ++r) {
            for (size_t s = r + 1; s < 4; ++s) {
                for (size_t c = 0; c < 8; ++c) {
                    std::swap(reg[r][s][c], reg[s][r][c]);
                }
            }
        }
    };
    const auto merge4 = [&](unsigned mode) {
        swap(0, 2, mode);
        swap(1, 3, mode);
        swap(0, 1, mode);
        swap(2, 3, mode);
    };
    if (router.size() == 128) {
        swap(0, 1, 3);
        swap(2, 3, 3);
        swap(0, 2, 3);
        swap(1, 3, 3);
        swap(1, 2, 3);
        transpose();
        swap(0, 1, 1);
        swap(2, 3, 1);
        transpose();
        merge4(2);
        transpose();
        swap(0, 2, 1);
        transpose();
        merge4(1);
    } else {
        swap(0, 1, 3);
        transpose();
        swap(0, 1, 1);
        transpose();
        swap(0, 1, 1);
    }
    const auto candidate = [&](size_t c, size_t rank) {
        return router.size() == 128 ? reg[rank][0][c] : reg[rank & 1][rank / 2][c];
    };
    size_t position[8] = {};
    for (size_t i = 0; i < 4; ++i) {
        size_t best = 0;
        for (size_t c = 1; c < 8; ++c) {
            if (std::bit_cast<float>(candidate(c, position[c]).value) >
                std::bit_cast<float>(candidate(best, position[best]).value)) {
                best = c;
            }
        }
        indices[i] = candidate(best, position[best]++).index;
    }
    const float maximum = router[indices[0]];

    float weight_sum = 0.0f;
    for (size_t i = 0; i < 4; ++i) {
        exp_weights[i] = attention_exp_approx(rv32f_sub_value(router[indices[i]], maximum));
        weight_sum = rv32f_add_value(weight_sum, exp_weights[i]);
    }
    const float reciprocal = attention_recip_approx(weight_sum);
    for (size_t i = 0; i < 4; ++i) {
        weights[i] = rv32f_mul_value(exp_weights[i], reciprocal);
    }
}

// gpt-oss's YaRN RoPE for `positions` positions: each position's cosine and sine of each of a head's 32 pairs, scaled
// by the attention factor, [position][32].
struct RopeTables {
    std::vector<float> cosines, sines;
};

RopeTables gpt_oss_rope_tables(size_t positions) {
    constexpr float rope_base = 150000.0f;
    constexpr float rope_scale = 1.0f / 32.0f;
    constexpr size_t rope_original_context = 4096;
    constexpr float rope_beta_fast = 32.0f;
    constexpr float rope_beta_slow = 1.0f;
    const float corr = float(TT_GPT_OSS_HEAD_SIZE) *
                       std::log(float(rope_original_context) / (rope_beta_fast * 2.0f * std::numbers::pi_v<float>)) /
                       (2.0f * std::log(rope_base));
    const float corr_slow =
        float(TT_GPT_OSS_HEAD_SIZE) *
        std::log(float(rope_original_context) / (rope_beta_slow * 2.0f * std::numbers::pi_v<float>)) /
        (2.0f * std::log(rope_base));
    const float magnitude = 1.0f + 0.1f * std::log(1.0f / rope_scale);
    const float low = std::max(0.0f, std::floor(corr));
    const float high = std::min(float(TT_GPT_OSS_HEAD_SIZE - 1), std::ceil(corr_slow));
    RopeTables rope;
    rope.cosines.resize(positions * (TT_GPT_OSS_HEAD_SIZE / 2));
    rope.sines.resize(positions * (TT_GPT_OSS_HEAD_SIZE / 2));
    for (size_t pair = 0; pair < TT_GPT_OSS_HEAD_SIZE / 2; ++pair) {
        const size_t dimension = pair * 2;
        const float theta_extrap = std::pow(rope_base, -float(dimension) / float(TT_GPT_OSS_HEAD_SIZE));
        const float y = (float(pair) - low) / std::max(0.001f, high - low);
        const float ramp = 1.0f - std::clamp(y, 0.0f, 1.0f);
        const float frequency = rope_scale * theta_extrap * (1.0f - ramp) + theta_extrap * ramp;

        for (size_t position = 0; position < positions; ++position) {
            const float theta = float(position) * frequency;
            rope.cosines[position * (TT_GPT_OSS_HEAD_SIZE / 2) + pair] = std::cos(theta) * magnitude;
            rope.sines[position * (TT_GPT_OSS_HEAD_SIZE / 2) + pair] = std::sin(theta) * magnitude;
        }
    }
    return rope;
}

void init_sim_state(const GgufFile &file, const TtqFile &requant, size_t token_count, SimModelState &state,
                    bool host_kv_cache = true, bool cpu_tensors = false) {
    requant.validate_model(file);
    const size_t experts = requant.expert_count();
    state.layers.resize(requant.layer_count());
    state.expert_indices.resize(experts);

    state.embeddings =
        &require_ttq_tensor(requant, "token_embd.weight", ttq_format_bf16_linear, {TT_GPT_OSS_DIM, 201088});
    state.output_norm = &require_ttq_tensor(requant, "output_norm.weight", ttq_format_bf16_linear, {TT_GPT_OSS_DIM});
    state.output = &require_ttq_tensor(requant, "output.weight", ttq_format_bf16_tensix, {TT_GPT_OSS_DIM, 201088});
    if (cpu_tensors) {
        state.cpu_embeddings = &require_sim_tensor(file, "token_embd.weight", tensor_q8_0, {TT_GPT_OSS_DIM, 201088});
        state.cpu_output_norm = &require_sim_tensor(file, "output_norm.weight", tensor_f32, {TT_GPT_OSS_DIM});
        state.cpu_output = &require_sim_tensor(file, "output.weight", tensor_q8_0, {TT_GPT_OSS_DIM, 201088});
    }

    RopeTables rope = gpt_oss_rope_tables(token_count);
    state.rope_cosines = std::move(rope.cosines);
    state.rope_sines = std::move(rope.sines);

    for (size_t i = 0; i < state.layers.size(); ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".";
        SimLayer &layer = state.layers[i];
        layer.attention_norm = &require_ttq_tensor(requant, (prefix + "attn_norm.weight").c_str(),
                                                   ttq_format_bf16_linear, {TT_GPT_OSS_DIM});
        layer.post_attention_norm = &require_ttq_tensor(requant, (prefix + "post_attention_norm.weight").c_str(),
                                                        ttq_format_bf16_linear, {TT_GPT_OSS_DIM});
        layer.query_weight = &require_ttq_tensor(requant, (prefix + "attn_q.weight").c_str(), ttq_format_bf16_tensix,
                                                 {TT_GPT_OSS_DIM, gpt_oss_query_width});
        layer.query_bias_f32 =
            &require_sim_tensor(file, (prefix + "attn_q.bias").c_str(), tensor_f32, {gpt_oss_query_width});
        layer.query_bias = &require_ttq_tensor(requant, (prefix + "attn_q.bias").c_str(), ttq_format_bf16_linear,
                                               {gpt_oss_query_width});
        layer.key_weight = &require_ttq_tensor(requant, (prefix + "attn_k.weight").c_str(), ttq_format_bf16_tensix,
                                               {TT_GPT_OSS_DIM, gpt_oss_kv_width});
        layer.key_bias_f32 =
            &require_sim_tensor(file, (prefix + "attn_k.bias").c_str(), tensor_f32, {gpt_oss_kv_width});
        layer.key_bias =
            &require_ttq_tensor(requant, (prefix + "attn_k.bias").c_str(), ttq_format_bf16_linear, {gpt_oss_kv_width});
        layer.value_weight = &require_ttq_tensor(requant, (prefix + "attn_v.weight").c_str(), ttq_format_bf16_tensix,
                                                 {TT_GPT_OSS_DIM, gpt_oss_kv_width});
        layer.value_bias =
            &require_ttq_tensor(requant, (prefix + "attn_v.bias").c_str(), ttq_format_bf16_linear, {gpt_oss_kv_width});
        layer.value_bias_f32 =
            &require_sim_tensor(file, (prefix + "attn_v.bias").c_str(), tensor_f32, {gpt_oss_kv_width});
        layer.attention_output_weight =
            &require_ttq_tensor(requant, (prefix + "attn_output.weight").c_str(), ttq_format_bf16_tensix,
                                {gpt_oss_query_width, TT_GPT_OSS_DIM});
        layer.attention_output_bias_f32 =
            &require_sim_tensor(file, (prefix + "attn_output.bias").c_str(), tensor_f32, {TT_GPT_OSS_DIM});
        layer.attention_output_bias = &require_ttq_tensor(requant, (prefix + "attn_output.bias").c_str(),
                                                          ttq_format_bf16_linear, {TT_GPT_OSS_DIM});
        layer.attention_sinks = &require_ttq_tensor(requant, (prefix + "attn_sinks.weight").c_str(),
                                                    ttq_format_bf16_linear, {TT_GPT_OSS_QUERY_HEADS});
        layer.router_weight = &require_ttq_tensor(requant, (prefix + "ffn_gate_inp.weight").c_str(),
                                                  ttq_format_bf16_tensix, {TT_GPT_OSS_DIM, experts});
        layer.router_bias_f32 =
            &require_sim_tensor(file, (prefix + "ffn_gate_inp.bias").c_str(), tensor_f32, {experts});
        layer.router_bias =
            &require_ttq_tensor(requant, (prefix + "ffn_gate_inp.bias").c_str(), ttq_format_bf16_linear, {experts});
        layer.gate_weight = &require_ttq_tensor(requant, (prefix + "ffn_gate_exps.weight.bfp8").c_str(),
                                                ttq_format_bfp8_strip, {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
        layer.gate_bias = &require_ttq_tensor(requant, (prefix + "ffn_gate_exps.bias").c_str(), ttq_format_bf16_linear,
                                              {TT_GPT_OSS_DIM, experts});
        layer.up_weight = &require_ttq_tensor(requant, (prefix + "ffn_up_exps.weight.bfp8").c_str(),
                                              ttq_format_bfp8_strip, {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
        layer.up_bias = &require_ttq_tensor(requant, (prefix + "ffn_up_exps.bias").c_str(), ttq_format_bf16_linear,
                                            {TT_GPT_OSS_DIM, experts});
        layer.down_weight = &require_ttq_tensor(requant, (prefix + "ffn_down_exps.weight.bfp8").c_str(),
                                                ttq_format_bfp8_strip, {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
        layer.down_bias = &require_ttq_tensor(requant, (prefix + "ffn_down_exps.bias").c_str(), ttq_format_bf16_linear,
                                              {TT_GPT_OSS_DIM, experts});
        if (cpu_tensors) {
            layer.cpu_attention_norm =
                &require_sim_tensor(file, (prefix + "attn_norm.weight").c_str(), tensor_f32, {TT_GPT_OSS_DIM});
            layer.cpu_post_attention_norm = &require_sim_tensor(file, (prefix + "post_attention_norm.weight").c_str(),
                                                                tensor_f32, {TT_GPT_OSS_DIM});
            layer.cpu_query_weight = &require_sim_tensor(file, (prefix + "attn_q.weight").c_str(), tensor_q8_0,
                                                         {TT_GPT_OSS_DIM, gpt_oss_query_width});
            layer.cpu_query_bias = layer.query_bias_f32;
            layer.cpu_key_weight = &require_sim_tensor(file, (prefix + "attn_k.weight").c_str(), tensor_q8_0,
                                                       {TT_GPT_OSS_DIM, gpt_oss_kv_width});
            layer.cpu_key_bias = layer.key_bias_f32;
            layer.cpu_value_weight = &require_sim_tensor(file, (prefix + "attn_v.weight").c_str(), tensor_q8_0,
                                                         {TT_GPT_OSS_DIM, gpt_oss_kv_width});
            layer.cpu_value_bias = layer.value_bias_f32;
            layer.cpu_attention_output_weight = &require_sim_tensor(file, (prefix + "attn_output.weight").c_str(),
                                                                    tensor_q8_0, {gpt_oss_query_width, TT_GPT_OSS_DIM});
            layer.cpu_attention_output_bias = layer.attention_output_bias_f32;
            layer.cpu_attention_sinks =
                &require_sim_tensor(file, (prefix + "attn_sinks.weight").c_str(), tensor_f32, {TT_GPT_OSS_QUERY_HEADS});
            layer.cpu_router_weight = &require_sim_tensor(file, (prefix + "ffn_gate_inp.weight").c_str(), tensor_f32,
                                                          {TT_GPT_OSS_DIM, experts});
            layer.cpu_router_bias = layer.router_bias_f32;
            layer.cpu_gate_weight = &require_sim_tensor(file, (prefix + "ffn_gate_exps.weight").c_str(), tensor_mxfp4,
                                                        {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
            layer.cpu_gate_bias = &require_sim_tensor(file, (prefix + "ffn_gate_exps.bias").c_str(), tensor_f32,
                                                      {TT_GPT_OSS_DIM, experts});
            layer.cpu_up_weight = &require_sim_tensor(file, (prefix + "ffn_up_exps.weight").c_str(), tensor_mxfp4,
                                                      {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
            layer.cpu_up_bias =
                &require_sim_tensor(file, (prefix + "ffn_up_exps.bias").c_str(), tensor_f32, {TT_GPT_OSS_DIM, experts});
            layer.cpu_down_weight = &require_sim_tensor(file, (prefix + "ffn_down_exps.weight").c_str(), tensor_mxfp4,
                                                        {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, experts});
            layer.cpu_down_bias = &require_sim_tensor(file, (prefix + "ffn_down_exps.bias").c_str(), tensor_f32,
                                                      {TT_GPT_OSS_DIM, experts});
        }
        if (host_kv_cache) {
            layer.key_cache.resize(token_count * gpt_oss_kv_width);
            layer.value_cache.resize(token_count * gpt_oss_kv_width);
        }
    }

    state.x.resize(TT_GPT_OSS_DIM);
    state.normalized.resize(TT_GPT_OSS_DIM);
    state.query.resize(gpt_oss_query_width);
    state.key.resize(gpt_oss_kv_width);
    state.value.resize(gpt_oss_kv_width);
    state.attended.resize(gpt_oss_query_width);
    state.projected.resize(TT_GPT_OSS_DIM);
    state.residual.resize(TT_GPT_OSS_DIM);
    state.router.resize(experts);
    state.gate.resize(TT_GPT_OSS_DIM);
    state.up.resize(TT_GPT_OSS_DIM);
    state.hidden.resize(TT_GPT_OSS_DIM);
    state.down.resize(TT_GPT_OSS_DIM);
    state.down4.resize(4 * TT_GPT_OSS_DIM);
    state.moe_output.resize(TT_GPT_OSS_DIM);
    state.logits.resize(TT_GPT_OSS_VOCAB);
    /* Cover both the aligned start and the page-rounded pinning range. */
    state.logits_storage.resize((align_u64(TT_GPT_OSS_VOCAB * sizeof(uint16_t), 4096) + 4096) / sizeof(uint16_t));
    state.logits_bf16 = (uint16_t *)align_u64(uint64_t(uintptr_t(state.logits_storage.data())), 4096);
    if (host_kv_cache) {
        state.attention_scores.resize(token_count * (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS));
    }
}

void allocate_sim_kv_cache(DramCursor &cursor, SimModelState &state, size_t token_capacity, size_t layer_limit,
                           TtMeshConfig mesh) {
    static_assert(TT_MAX_GLOBAL_SHARDS % TT_GPT_OSS_KV_HEADS == 0);
    static_assert(TtMeshConfig::tiles_per_chip % (TT_MAX_GLOBAL_SHARDS / TT_GPT_OSS_KV_HEADS) == 0);
    const size_t kv_heads = std::max(size_t(1), TT_GPT_OSS_KV_HEADS / mesh.shard_count);
    const size_t shards_per_head = std::max(size_t(1), mesh.shard_count / TT_GPT_OSS_KV_HEADS);
    const uint64_t cache_bytes = uint64_t(token_capacity) * kv_heads * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);

    for (size_t i = 0; i < layer_limit; ++i) {
        for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
            const size_t owner = shard / shards_per_head * shards_per_head;

            // At 32 shards, four chip-local peers share one complete KV head.
            if (shard != owner) {
                state.layers[i].key_cache_dram[shard] = state.layers[i].key_cache_dram[owner];
                state.layers[i].value_cache_dram[shard] = state.layers[i].value_cache_dram[owner];
            } else if (mesh.shard_count == 1) {
                state.layers[i].key_cache_dram[shard] = alloc_dram_region(cursor, cache_bytes, 64);
                state.layers[i].value_cache_dram[shard] = alloc_dram_region(cursor, cache_bytes, 64);
            } else {
                const uint32_t channel = shard_dram_channel(shard);

                state.layers[i].key_cache_dram[shard] = alloc_dram_region_in_channel(cursor, channel, cache_bytes, 64);
                state.layers[i].value_cache_dram[shard] =
                    alloc_dram_region_in_channel(cursor, channel, cache_bytes, 64);
            }
        }
    }
}

void fill_layer_descriptor(uint32_t *desc, const SimLayer &layer, size_t shard) {
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_NORM, *layer.attention_norm, shard);
    put_tensor_ref(desc, TT_LAYER_REF_POST_ATTENTION_NORM, *layer.post_attention_norm, shard);
    put_tensor_ref(desc, TT_LAYER_REF_QUERY_WEIGHT, *layer.query_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_QUERY_BIAS, *layer.query_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_KEY_WEIGHT, *layer.key_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_KEY_BIAS, *layer.key_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_VALUE_WEIGHT, *layer.value_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_VALUE_BIAS, *layer.value_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_WEIGHT, *layer.attention_output_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_OUTPUT_BIAS, *layer.attention_output_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ATTENTION_SINKS, *layer.attention_sinks, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ROUTER_WEIGHT, *layer.router_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_ROUTER_BIAS, *layer.router_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_GATE_WEIGHT, *layer.gate_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_GATE_BIAS, *layer.gate_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_UP_WEIGHT, *layer.up_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_UP_BIAS, *layer.up_bias, shard);
    put_tensor_ref(desc, TT_LAYER_REF_DOWN_WEIGHT, *layer.down_weight, shard);
    put_tensor_ref(desc, TT_LAYER_REF_DOWN_BIAS, *layer.down_bias, shard);
    put_region_ref(desc, TT_LAYER_REF_ATTENTION_KEY_CACHE, layer.key_cache_dram[shard], shard);
    put_region_ref(desc, TT_LAYER_REF_ATTENTION_VALUE_CACHE, layer.value_cache_dram[shard], shard);
}

void write_layer_descriptors_to_l1(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, size_t layer_limit) {
    if (layer_limit > TT_GPT_OSS_MAX_LAYERS || layer_limit > state.layers.size()) {
        throw std::runtime_error("firmware layer descriptor count is too large");
    }
    std::array<uint32_t, TT_LAYER_DESC_WORDS * TT_GPT_OSS_MAX_LAYERS> descriptors = {};
    const uint32_t descriptor_bytes = uint32_t(layer_limit * TT_LAYER_DESC_BYTES);

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        for (size_t i = 0; i < layer_limit; ++i) {
            fill_layer_descriptor(descriptors.data() + i * TT_LAYER_DESC_WORDS, state.layers[i], shard);
        }
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_LAYER_DESC_L1_ADDR), descriptors.data(), descriptor_bytes);
    }
}

void allocate_sim_attention_scores(DramCursor &cursor, SimModelState &state, size_t token_capacity, TtMeshConfig mesh) {
    const uint64_t score_bytes = uint64_t(token_capacity) * TT_ATTENTION_SCORE_STRIDE_BYTES;

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        if (mesh.shard_count == 1) {
            state.attention_scores_dram[shard] = alloc_dram_region(cursor, score_bytes, 64);
        } else {
            const uint32_t channel = shard_dram_channel(shard);

            state.attention_scores_dram[shard] = alloc_dram_region_in_channel(cursor, channel, score_bytes, 64);
        }
    }
}

void cpu_moe(const SimLayer &layer, SimModelState &state, const float *input, float *output) {
    matvec_add_f32(*layer.cpu_router_weight, *layer.cpu_router_bias, input, state.router.data());
    sim_select_top4(state.router, state.expert_indices, state.expert_weights);

    std::fill(output, output + TT_GPT_OSS_DIM, 0.0f);
    for (size_t selected = 0; selected < 4; ++selected) {
        const size_t expert = state.expert_indices[selected];
        matvec_add_mxfp4_2880(*layer.cpu_gate_weight, *layer.cpu_gate_bias, input, state.gate.data(), expert);
        matvec_add_mxfp4_2880(*layer.cpu_up_weight, *layer.cpu_up_bias, input, state.up.data(), expert);
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            const float x = std::min(state.gate[i], 7.0f);
            const float y = std::clamp(state.up[i], -7.0f, 7.0f);
            state.hidden[i] = (x / (1.0f + std::exp(-1.702f * x))) * (y + 1.0f);
        }
        matvec_add_mxfp4_2880(*layer.cpu_down_weight, *layer.cpu_down_bias, state.hidden.data(), state.down.data(),
                              expert);
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            output[i] += state.expert_weights[selected] * state.down[i];
        }
    }
}

void cpu_attention_layer(SimModelState &state, size_t layer_index, size_t position) {
    SimLayer &layer = state.layers[layer_index];

    rms_norm(state.x.data(), *layer.cpu_attention_norm, 1.0e-5f, state.normalized.data());
    matvec_add_q8_0(*layer.cpu_query_weight, *layer.cpu_query_bias, state.normalized.data(), state.query.data());
    matvec_add_q8_0(*layer.cpu_key_weight, *layer.cpu_key_bias, state.normalized.data(), state.key.data());
    matvec_add_q8_0(*layer.cpu_value_weight, *layer.cpu_value_bias, state.normalized.data(), state.value.data());
    sim_apply_rope(state.rope_cosines.data(), state.rope_sines.data(), state.query.data(), TT_GPT_OSS_QUERY_HEADS,
                   position);
    sim_apply_rope(state.rope_cosines.data(), state.rope_sines.data(), state.key.data(), TT_GPT_OSS_KV_HEADS, position);
    std::memcpy(layer.key_cache.data() + position * gpt_oss_kv_width, state.key.data(),
                gpt_oss_kv_width * sizeof(float));
    std::memcpy(layer.value_cache.data() + position * gpt_oss_kv_width, state.value.data(),
                gpt_oss_kv_width * sizeof(float));
    sim_attention_from_cache(layer, layer_index, position, state.query.data(), state.attended.data(),
                             state.attention_scores, true);
    matvec_add_q8_0(*layer.cpu_attention_output_weight, *layer.cpu_attention_output_bias, state.attended.data(),
                    state.projected.data());
    for (size_t j = 0; j < TT_GPT_OSS_DIM; ++j) {
        state.residual[j] = state.x[j] + state.projected[j];
    }

    rms_norm(state.residual.data(), *layer.cpu_post_attention_norm, 1.0e-5f, state.normalized.data());
}

struct CompareMetrics {
    double rms_a = 0.0;
    double rms_b = 0.0;
    double rms_error = 0.0;
    double relative_rms_error = 0.0;
    double cosine = 0.0;
    float max_abs_error = 0.0f;
    size_t max_index = 0;
};

CompareMetrics compare_vectors(const float *a, const float *b, size_t count) {
    CompareMetrics metrics;
    double sum_a2 = 0.0;
    double sum_b2 = 0.0;
    double sum_error2 = 0.0;
    double dot_ab = 0.0;

    for (size_t i = 0; i < count; ++i) {
        const double av = double(a[i]);
        const double bv = double(b[i]);
        const double error = av - bv;
        const float abs_error = std::fabs(a[i] - b[i]);
        sum_a2 += av * av;
        sum_b2 += bv * bv;
        sum_error2 += error * error;
        dot_ab += av * bv;
        if (abs_error > metrics.max_abs_error) {
            metrics.max_abs_error = abs_error;
            metrics.max_index = i;
        }
    }

    metrics.rms_a = std::sqrt(sum_a2 / double(count));
    metrics.rms_b = std::sqrt(sum_b2 / double(count));
    metrics.rms_error = std::sqrt(sum_error2 / double(count));
    metrics.relative_rms_error = metrics.rms_error / std::max(1.0e-30, metrics.rms_b);
    metrics.cosine = dot_ab / std::sqrt(std::max(1.0e-30, sum_a2 * sum_b2));
    return metrics;
}

struct DeviceProxyCheckStats {
    size_t layers = 0;
    size_t expert_overlap_sum = 0;
    size_t expert_top1_matches = 0;
    double residual_rel_rms_sum = 0.0;
    double residual_cosine_min = 1.0;
    double norm_rel_rms_sum = 0.0;
    double norm_cosine_min = 1.0;
    double rms_approx_rel_rms_sum = 0.0;
    double rms_approx_cosine_min = 1.0;
    double moe_rel_rms_sum = 0.0;
    double moe_cosine_min = 1.0;
};

void proxy_moe(const SimLayer &layer, SimModelState &state, const float *input, float *output);
void proxy_moe_from_residual(const SimLayer &layer, SimModelState &state, const float *residual, float *output);
void proxy_moe_from_attention_output(const SimLayer &layer, SimModelState &state, const float *x,
                                     const float *projected, float *output);

size_t expert_overlap(const std::vector<size_t> &a, const std::vector<size_t> &b) {
    size_t result = 0;
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            if (a[i] == b[j]) {
                ++result;
            }
        }
    }
    return result;
}

void add_check_metrics(const float *proxy, const float *cpu, size_t count, double *rel_rms_sum, double *cosine_min) {
    const CompareMetrics metrics = compare_vectors(proxy, cpu, count);
    *rel_rms_sum += metrics.relative_rms_error;
    *cosine_min = std::min(*cosine_min, metrics.cosine);
}

CompareMetrics proxy_cpu_forward_token_check(SimModelState &proxy_state, SimModelState &cpu_state, int32_t token,
                                             size_t position, size_t layer_limit, DeviceProxyCheckStats &stats) {
    if (token < 0 || size_t(token) >= 201088) {
        throw std::runtime_error("device proxy check token is out of range");
    }
    load_token_embedding_bf16(*proxy_state.embeddings, size_t(token), proxy_state.x.data());
    load_token_embedding_q8_0(*cpu_state.cpu_embeddings, size_t(token), cpu_state.x.data());

    for (size_t i = 0; i < layer_limit; ++i) {
        SimLayer &proxy_layer = proxy_state.layers[i];
        SimLayer &cpu_layer = cpu_state.layers[i];

        proxy_rms_norm_bf16(proxy_state.x.data(), *proxy_layer.attention_norm, proxy_state.normalized.data());
        reference_rms_norm_bf16(proxy_state.x.data(), *proxy_layer.attention_norm, proxy_state.down.data());
        add_check_metrics(proxy_state.normalized.data(), proxy_state.down.data(), TT_GPT_OSS_DIM,
                          &stats.rms_approx_rel_rms_sum, &stats.rms_approx_cosine_min);
        proxy_bf16_matvec_f32(*proxy_layer.query_weight, proxy_layer.query_bias_f32, proxy_state.normalized.data(),
                              proxy_state.proxy_b_values.data(), proxy_state.query.data());
        proxy_bf16_matvec_f32(*proxy_layer.key_weight, proxy_layer.key_bias_f32, proxy_state.normalized.data(),
                              proxy_state.proxy_b_values.data(), proxy_state.key.data());
        proxy_bf16_matvec(*proxy_layer.value_weight, proxy_layer.value_bias, proxy_state.normalized.data(),
                          proxy_state.proxy_b_values.data(), proxy_state.value.data());
        proxy_apply_rope_sfpu(proxy_state.rope_cosines.data(), proxy_state.rope_sines.data(), proxy_state.query.data(),
                              TT_GPT_OSS_QUERY_HEADS, position);
        proxy_apply_rope_sfpu(proxy_state.rope_cosines.data(), proxy_state.rope_sines.data(), proxy_state.key.data(),
                              TT_GPT_OSS_KV_HEADS, position);
        std::memcpy(proxy_layer.key_cache.data() + position * gpt_oss_kv_width, proxy_state.key.data(),
                    gpt_oss_kv_width * sizeof(float));
        std::memcpy(proxy_layer.value_cache.data() + position * gpt_oss_kv_width, proxy_state.value.data(),
                    gpt_oss_kv_width * sizeof(float));
        proxy_attention_rv32f(proxy_layer, i, position, proxy_state.query.data(), proxy_state.attention_scores.data(),
                              proxy_state.attended.data());
        proxy_bf16_matvec_f32(*proxy_layer.attention_output_weight, proxy_layer.attention_output_bias_f32,
                              proxy_state.attended.data(), proxy_state.proxy_b_values.data(),
                              proxy_state.projected.data());
        for (size_t j = 0; j < TT_GPT_OSS_DIM; ++j) {
            proxy_state.residual[j] = proxy_make_residual_value(proxy_state.x[j], proxy_state.projected[j]);
        }

        cpu_attention_layer(cpu_state, i, position);
        add_check_metrics(proxy_state.residual.data(), cpu_state.residual.data(), TT_GPT_OSS_DIM,
                          &stats.residual_rel_rms_sum, &stats.residual_cosine_min);

        proxy_rms_norm_bf16(proxy_state.residual.data(), *proxy_layer.post_attention_norm,
                            proxy_state.normalized.data());
        reference_rms_norm_bf16(proxy_state.residual.data(), *proxy_layer.post_attention_norm, proxy_state.down.data());
        add_check_metrics(proxy_state.normalized.data(), proxy_state.down.data(), TT_GPT_OSS_DIM,
                          &stats.rms_approx_rel_rms_sum, &stats.rms_approx_cosine_min);
        add_check_metrics(proxy_state.normalized.data(), cpu_state.normalized.data(), TT_GPT_OSS_DIM,
                          &stats.norm_rel_rms_sum, &stats.norm_cosine_min);

        proxy_moe(proxy_layer, proxy_state, proxy_state.normalized.data(), proxy_state.moe_output.data());
        cpu_moe(cpu_layer, cpu_state, cpu_state.normalized.data(), cpu_state.moe_output.data());
        stats.expert_overlap_sum += expert_overlap(proxy_state.expert_indices, cpu_state.expert_indices);
        if (proxy_state.expert_indices[0] == cpu_state.expert_indices[0]) {
            ++stats.expert_top1_matches;
        }
        add_check_metrics(proxy_state.moe_output.data(), cpu_state.moe_output.data(), TT_GPT_OSS_DIM,
                          &stats.moe_rel_rms_sum, &stats.moe_cosine_min);

        for (size_t j = 0; j < TT_GPT_OSS_DIM; ++j) {
            proxy_state.x[j] = proxy_add_residual_value(proxy_state.moe_output[j], proxy_state.residual[j]);
            cpu_state.x[j] = cpu_state.residual[j] + cpu_state.moe_output[j];
        }
        ++stats.layers;
    }

    return compare_vectors(proxy_state.x.data(), cpu_state.x.data(), TT_GPT_OSS_DIM);
}

void require_exact_match(const char *label, const float *sim, const float *proxy, size_t count, size_t position,
                         size_t layer_index) {
    for (size_t i = 0; i < count; ++i) {
        if (std::bit_cast<uint32_t>(sim[i]) != std::bit_cast<uint32_t>(proxy[i])) {
            const CompareMetrics metrics = compare_vectors(sim, proxy, count);
            char message[256];

            std::snprintf(message, sizeof(message),
                          "sim/device-proxy mismatch at token %zu layer %zu %s: first %zu sim %.9g proxy %.9g "
                          "rel RMS %.6g max abs %.6g at %zu",
                          position, layer_index, label, i, double(sim[i]), double(proxy[i]), metrics.relative_rms_error,
                          double(metrics.max_abs_error), metrics.max_index);
            throw std::runtime_error(message);
        }
    }
}

// The launch-argument scratch of a DSL call: L1 from `base` (DSL_L1_ALLOC_BASE on).
template<class Args> void place_dsl_scratch(Args &args, uint64_t bytes, uint32_t base = DSL_L1_ALLOC_BASE) {
    if (base < DSL_L1_ALLOC_BASE || base % 64 != 0 || bytes > DSL_L1_END - base) {
        throw std::runtime_error("DSL kernel scratch does not fit L1");
    }
    args.l1 = base;
    args.l1_bytes = uint32_t(bytes);
}

DslBuffer dsl_dram_buffer(DramLocation location, size_t shard) {
    if (location.offset > UINT32_MAX) {
        throw std::runtime_error("DSL buffer offset does not fit a launch argument");
    }
    return {uint32_t(location.offset), 0, {dram_coord(location.channel, shard)}};
}

DslBuffer dsl_dram_buffer(const DramRegion &region, size_t shard) {
    return dsl_dram_buffer(DramLocation{region.channel, region.offset}, shard);
}

DslBuffer dsl_tensor_buffer(const TtqTensor &tensor, size_t shard) {
    return dsl_dram_buffer(tensor_location(tensor, shard), shard);
}

// The DSL launch shape: one core, one chip's cores in a NOC group, or a mesh of chips.
enum class DslShape {
    single,
    grouped,
    mesh
};

// 120b keeps one 16-expert router part per chip-local shard, all at one offset: one page per part.
DslBuffer dsl_router_buffer(const TtqTensor &tensor, TtMeshConfig mesh, size_t shard) {
    const size_t parts = tt_router_shards(uint32_t(tensor.shape[1]), uint32_t(mesh.local_shard_count()));
    if (parts == 1) {
        return dsl_tensor_buffer(tensor, shard);
    }
    const size_t chip_first = shard - shard % parts;
    DslBuffer buffer = dsl_tensor_buffer(tensor, chip_first);
    buffer.banks.clear();
    for (size_t part = 0; part < parts; ++part) {
        const DramLocation location = tensor_location(tensor, chip_first + part);
        if (location.offset != buffer.base) {
            throw std::runtime_error("router parts are not at one offset: " + tensor.name);
        }
        buffer.banks.push_back(dram_coord(location.channel, shard));
    }
    return buffer;
}

DslShape dsl_shape(TtMeshConfig mesh) {
    if (mesh.chip_count() > 1) {
        return DslShape::mesh;
    }
    return mesh.shard_count > 1 ? DslShape::grouped : DslShape::single;
}

// DRAM the DSL kernels pass between launches, one copy per chip: the FP32 residual stream (`x`, layer output and next
// layer input), the residual after attention, this position's RoPE tables, the token's embedding row (staged by the
// host across chips, where tt-lab keeps the embeddings in host memory), the BF16 logits, each shard's largest logit
// and shard 0's profile words.
struct DslChipBuffers {
    DramRegion x;
    DramRegion residual;
    DramRegion rope;
    DramRegion embedding;
    DramRegion logits;
    DramRegion best;
    DramRegion profile;
};

// Each shard has its own K / V cache: across chips the four shards of a KV head keep a copy each. The layer and
// logits launches are built once and patched per token (`layers`, `logits`; their arguments in separate ranges of
// the control block).
struct DslTokenBuffers {
    std::array<DslChipBuffers, TtMeshConfig::max_chips> chips;
    std::vector<std::array<DramRegion, TT_MAX_GLOBAL_SHARDS>> key_cache;
    std::vector<std::array<DramRegion, TT_MAX_GLOBAL_SHARDS>> value_cache;
    std::vector<std::vector<DslLaunchCall>> calls; // per shard: the layers, then the LM head
    DslCtrlShadow shadow;
    uint32_t go = 0;
};

constexpr size_t dsl_best_bytes = 16;
// The RoPE tables of the token's position, then its words (gpt_oss_layer.py TOKEN_*).
constexpr size_t dsl_token_words_bytes = dsl_host::gpt_oss_layer::TOKEN_POSITION + dsl_host::gpt_oss_layer::TOKEN_BYTES;
static_assert(dsl_host::gpt_oss_layer::TOKEN_POSITION == 2 * TT_ROPE_TABLE_ENTRIES * sizeof(float) &&
              dsl_host::gpt_oss_layer::TOKEN_FULL == dsl_host::gpt_oss_layer::TOKEN_SLIDING + 8);
// Shard 0's profile words of one kernel call (gpt_oss_layer.py P_*): one slot per layer, then the LM head's.
constexpr size_t dsl_profile_bytes = 64;
constexpr size_t dsl_profile_stages = 14;
static_assert(std::size(profile_stage_names) == dsl_profile_stages);

uint32_t dsl_kv_heads(TtMeshConfig mesh) {
    return mesh.shard_count == 1 ? TT_GPT_OSS_KV_HEADS : 1u;
}

DramRegion alloc_shard_region(DramCursor &cursor, TtMeshConfig mesh, size_t shard, uint64_t bytes) {
    return mesh.shard_count == 1 ? alloc_dram_region(cursor, bytes, 64)
                                 : alloc_dram_region_in_channel(cursor, shard_dram_channel(shard), bytes, 64);
}

DslTokenBuffers allocate_dsl_token_buffers(DramCursor &cursor, TtMeshConfig mesh, size_t layers, size_t capacity) {
    DslTokenBuffers buffers;
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        DslChipBuffers &c = buffers.chips[chip];
        c.x = alloc_dram_region(cursor, TT_GPT_OSS_DIM * sizeof(float), 64, chip);
        c.residual = alloc_dram_region(cursor, TT_GPT_OSS_DIM * sizeof(float), 64, chip);
        c.rope = alloc_dram_region(cursor, dsl_token_words_bytes, 64, chip);
        c.embedding = alloc_dram_region(cursor, TT_GPT_OSS_DIM * sizeof(uint16_t), 64, chip);
        c.logits = alloc_dram_region(cursor, TT_GPT_OSS_VOCAB * sizeof(uint16_t), 64, chip);
        c.best = alloc_dram_region(cursor, mesh.local_shard_count() * dsl_best_bytes, 64, chip);
        c.profile = alloc_dram_region(cursor, (layers + 1) * dsl_profile_bytes, 64, chip);
    }
    const uint64_t cache_bytes = uint64_t(capacity) * dsl_kv_heads(mesh) * TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t);
    buffers.key_cache.resize(layers);
    buffers.value_cache.resize(layers);
    for (size_t layer = 0; layer < layers; ++layer) {
        for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
            buffers.key_cache[layer][shard] = alloc_shard_region(cursor, mesh, shard, cache_bytes);
            buffers.value_cache[layer][shard] = alloc_shard_region(cursor, mesh, shard, cache_bytes);
        }
    }
    return buffers;
}

DslBuffer dsl_profile_slot(const DslChipBuffers &chip, size_t slot, size_t shard) {
    return dsl_dram_buffer(DramLocation{chip.profile.channel, chip.profile.offset + slot * dsl_profile_bytes}, shard);
}

// Adds the last token's stage cycles of shard 0 (every layer's slot and the LM head's) to `cycles`.
void add_dsl_profile(TtSimApi &api, const DslTokenBuffers &buffers, std::array<uint64_t, dsl_profile_stages> &cycles) {
    const DramRegion &region = buffers.chips[0].profile;
    std::vector<uint32_t> words(region.size / sizeof(uint32_t));
    api.pci_mem_rd_bytes(dram_addr(region.channel, region.offset), words.data(), uint32_t(region.size));
    for (size_t i = 0; i < words.size(); ++i) {
        if (i % (dsl_profile_bytes / sizeof(uint32_t)) < dsl_profile_stages) {
            cycles[i % (dsl_profile_bytes / sizeof(uint32_t))] += words[i];
        }
    }
}

// Group members as `shard` addresses them, (xy, lo, hi) each: a core on this chip is its NOC xy, a core on another
// chip its L1 window (configure_tile_windows) behind the PCIe tile (map_peer_bars).
std::vector<uint32_t> dsl_peers(TtMeshConfig mesh, size_t shard) {
    std::vector<uint32_t> peers;
    const DslShape shape = dsl_shape(mesh);
    const size_t chip = shard / TtMeshConfig::tiles_per_chip;
    for (size_t member = 0; shape != DslShape::single && member < mesh.shard_count; ++member) {
        const size_t peer_chip = member / TtMeshConfig::tiles_per_chip;
        const size_t local = member % TtMeshConfig::tiles_per_chip;
        if (peer_chip == chip) {
            peers.insert(peers.end(), {worker_coord(chip, local), 0, 0});
            continue;
        }
        const uint64_t base = current_runtime->peer_bars[chip][peer_chip] + uint64_t(local * 2) * bar0_tlb_window_bytes;
        peers.insert(peers.end(), {pcie_tile_coord, uint32_t(base), uint32_t(base >> 32)});
    }
    return peers;
}

// One chip keeps the embeddings in DRAM, striped over its shards; across chips the host stages the row.
DslBuffer dsl_embedding_row(const SimModelState &state, const DslTokenBuffers &buffers, TtMeshConfig mesh,
                            int32_t token, size_t shard) {
    if (dsl_shape(mesh) == DslShape::mesh) {
        return dsl_dram_buffer(buffers.chips[shard / TtMeshConfig::tiles_per_chip].embedding, shard);
    }
    const uint32_t rows = TT_GPT_OSS_VOCAB / uint32_t(mesh.shard_count);
    const uint32_t stripe = uint32_t(token) / rows;
    return dsl_dram_buffer(DramLocation{state.embeddings->stripe_channel[stripe],
                                        state.embeddings->stripe_offset[stripe] +
                                            uint64_t(uint32_t(token) % rows) * TT_GPT_OSS_DIM * sizeof(uint16_t)},
                           shard);
}

dsl_host::gpt_oss_layer::GptOssLayerArgs dsl_layer_args(const SimModelState &state, const DslTokenBuffers &buffers,
                                                        TtMeshConfig mesh, size_t layer_index, int32_t token,
                                                        size_t shard) {
    namespace K = dsl_host::gpt_oss_layer;
    const SimLayer &layer = state.layers[layer_index];
    const DslChipBuffers &chip = buffers.chips[shard / TtMeshConfig::tiles_per_chip];
    const uint32_t shards = uint32_t(mesh.shard_count);
    const uint32_t me = uint32_t(shard);
    const uint32_t r_first = tt_residual_block_bound(me, shards) * TT_MVMUL_TILE_DIM;
    const uint32_t q_first = tt_attention_block_bound(TT_QUERY_ROW_BLOCKS, me, shards);

    K::GptOssLayerArgs a;
    a.flags = (layer_index == 0 ? K::FLAGS_EMBED : 0) | (profiling_enabled && shard == 0 ? K::FLAGS_PROFILE : 0);
    a.shards = shards;
    a.window = layer_index % 2 == 0 ? K::TOKEN_SLIDING : K::TOKEN_FULL;
    a.r_first = r_first;
    a.r_count = tt_residual_block_bound(me + 1, shards) * TT_MVMUL_TILE_DIM - r_first;
    a.q_first = q_first * TT_MVMUL_TILE_DIM / TT_GPT_OSS_HEAD_SIZE;
    a.q_heads = (tt_attention_block_bound(TT_QUERY_ROW_BLOCKS, me + 1, shards) - q_first) * TT_MVMUL_TILE_DIM /
                TT_GPT_OSS_HEAD_SIZE;
    a.kv_heads = dsl_kv_heads(mesh);
    a.emb_off = r_first * uint32_t(sizeof(uint16_t));
    a.h_first = tt_hidden_block_bound(me, shards);
    a.h_blocks = tt_hidden_block_bound(me + 1, shards) - a.h_first;
    a.experts = uint32_t(layer.router_weight->shape[1]);
    a.me = me;
    a.peers = dsl_peers(mesh, shard);
    a.emb = dsl_embedding_row(state, buffers, mesh, token, shard);
    a.x = dsl_dram_buffer(chip.x, shard);
    a.norm_w = dsl_tensor_buffer(*layer.attention_norm, shard);
    a.wq = dsl_tensor_buffer(*layer.query_weight, shard);
    a.wk = dsl_tensor_buffer(*layer.key_weight, shard);
    a.wv = dsl_tensor_buffer(*layer.value_weight, shard);
    a.wo = dsl_tensor_buffer(*layer.attention_output_weight, shard);
    a.bq = dsl_tensor_buffer(*layer.query_bias, shard);
    a.bk = dsl_tensor_buffer(*layer.key_bias, shard);
    a.bv = dsl_tensor_buffer(*layer.value_bias, shard);
    a.bo = dsl_tensor_buffer(*layer.attention_output_bias, shard);
    a.cs = dsl_dram_buffer(chip.rope, shard);
    a.sinks = dsl_tensor_buffer(*layer.attention_sinks, shard);
    a.kc = dsl_dram_buffer(buffers.key_cache[layer_index][shard], shard);
    a.vc = dsl_dram_buffer(buffers.value_cache[layer_index][shard], shard);
    a.sc = dsl_dram_buffer(state.attention_scores_dram[shard], shard);
    a.res = dsl_dram_buffer(chip.residual, shard);
    a.moe_norm_w = dsl_tensor_buffer(*layer.post_attention_norm, shard);
    a.wr = dsl_router_buffer(*layer.router_weight, mesh, shard);
    a.br = dsl_tensor_buffer(*layer.router_bias, shard);
    a.wg = dsl_tensor_buffer(*layer.gate_weight, shard);
    a.wu = dsl_tensor_buffer(*layer.up_weight, shard);
    a.wd = dsl_tensor_buffer(*layer.down_weight, shard);
    a.bg = dsl_tensor_buffer(*layer.gate_bias, shard);
    a.bu = dsl_tensor_buffer(*layer.up_bias, shard);
    a.bd = dsl_tensor_buffer(*layer.down_bias, shard);
    a.out = dsl_dram_buffer(chip.x, shard);
    a.prof = dsl_profile_slot(chip, layer_index, shard);
    const DslShape shape = dsl_shape(mesh);
    place_dsl_scratch(a, shape == DslShape::mesh      ? K::scratch_bytes_mesh_layer(a)
                         : shape == DslShape::grouped ? K::scratch_bytes_grouped_layer(a)
                                                      : K::scratch_bytes_single_layer(a));
    return a;
}

// `l1`: where its scratch starts, past the layers' (peers still in the last layer may be using theirs).
dsl_host::gpt_oss_logits::GptOssLogitsArgs dsl_logits_args(const SimModelState &state, const DslTokenBuffers &buffers,
                                                           TtMeshConfig mesh, size_t shard, uint32_t l1) {
    namespace K = dsl_host::gpt_oss_logits;
    const DslChipBuffers &chip = buffers.chips[shard / TtMeshConfig::tiles_per_chip];
    const uint32_t shards = uint32_t(mesh.shard_count);
    const uint32_t me = uint32_t(shard);
    const uint32_t r_first = tt_residual_block_bound(me, shards) * TT_MVMUL_TILE_DIM;

    K::GptOssLogitsArgs a;
    a.flags = profiling_enabled && shard == 0 ? K::FLAGS_PROFILE : 0;
    a.shards = shards;
    a.r_first = r_first;
    a.r_count = tt_residual_block_bound(me + 1, shards) * TT_MVMUL_TILE_DIM - r_first;
    a.l_first = tt_logits_block_bound(me, shards);
    a.l_blocks = tt_logits_block_bound(me + 1, shards) - a.l_first;
    a.me = me;
    a.peers = dsl_peers(mesh, shard);
    a.x = dsl_dram_buffer(chip.x, shard);
    a.norm_w = dsl_tensor_buffer(*state.output_norm, shard);
    a.w = dsl_tensor_buffer(*state.output, shard);
    a.logits = dsl_dram_buffer(chip.logits, shard);
    a.best = dsl_dram_buffer(
        DramLocation{chip.best.channel, chip.best.offset + shard % mesh.local_shard_count() * dsl_best_bytes}, shard);
    a.prof = dsl_profile_slot(chip, buffers.key_cache.size(), shard);
    const DslShape shape = dsl_shape(mesh);
    place_dsl_scratch(a,
                      shape == DslShape::mesh      ? K::scratch_bytes_mesh(a)
                      : shape == DslShape::grouped ? K::scratch_bytes_grouped(a)
                                                   : K::scratch_bytes_single(a),
                      l1);
    return a;
}

uint32_t dsl_layer_kernel(TtMeshConfig mesh) {
    namespace K = dsl_host::gpt_oss_layer;
    const DslShape shape = dsl_shape(mesh);
    return shape == DslShape::mesh ? K::KERNEL_MESH_LAYER
                                   : (shape == DslShape::grouped ? K::KERNEL_GROUPED_LAYER : K::KERNEL_SINGLE_LAYER);
}

uint32_t dsl_logits_kernel(TtMeshConfig mesh) {
    namespace K = dsl_host::gpt_oss_logits;
    const DslShape shape = dsl_shape(mesh);
    return shape == DslShape::mesh ? K::KERNEL_MESH
                                   : (shape == DslShape::grouped ? K::KERNEL_GROUPED : K::KERNEL_SINGLE);
}

// One token as one launch: `layer_count` layers, then with `head` the LM head and its argmax. The position reaches the
// layers with the RoPE tables, and only layer 0 reads the token's embedding row, so only its arguments (the first in
// the control block) are rebuilt per token.
void dsl_token(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, DslTokenBuffers &buffers, int32_t token,
               size_t position, size_t layer_count, bool head, bool is_silicon) {
    namespace L = dsl_host::gpt_oss_layer;
    std::array<float, 2 * TT_ROPE_TABLE_ENTRIES> rope;
    rope_tables(state, position, rope.data(), rope.data() + TT_ROPE_TABLE_ENTRIES);
    std::array<uint32_t, dsl_token_words_bytes / sizeof(uint32_t)> words = {};
    std::memcpy(words.data(), rope.data(), sizeof(rope));
    size_t window[4];
    attention_window(0, position, &window[0], &window[1]);
    attention_window(1, position, &window[2], &window[3]);
    words[L::TOKEN_POSITION / sizeof(uint32_t)] = uint32_t(position);
    for (size_t i = 0; i < 4; ++i) {
        words[L::TOKEN_SLIDING / sizeof(uint32_t) + i] = uint32_t(window[i]);
    }
    const std::byte *row = state.embeddings->data + uint64_t(token) * TT_GPT_OSS_DIM * sizeof(uint16_t);
    for (size_t c = 0; c < mesh.chip_count(); ++c) {
        const DslChipBuffers &chip = buffers.chips[c];
        write_dram_bytes(api, chip.rope.channel, chip.rope.offset, (const std::byte *)words.data(), sizeof(words));
        if (dsl_shape(mesh) == DslShape::mesh) {
            write_dram_bytes(api, chip.embedding.channel, chip.embedding.offset, row,
                             TT_GPT_OSS_DIM * sizeof(uint16_t));
        }
    }

    const bool built = !buffers.calls.empty();
    if (!built) {
        buffers.calls.assign(mesh.shard_count, std::vector<DslLaunchCall>(layer_count, {dsl_layer_kernel(mesh), {}}));
        for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
            std::vector<DslLaunchCall> &calls = buffers.calls[shard];
            uint32_t l1 = DSL_L1_ALLOC_BASE;
            for (size_t layer = 0; layer < layer_count; ++layer) {
                dsl_layer_args(state, buffers, mesh, layer, token, shard).write(calls[layer].args);
                l1 = std::max(l1, calls[layer].args[L::WORD_L1] + calls[layer].args[L::WORD_L1_BYTES]);
            }
            calls.push_back({dsl_logits_kernel(mesh), {}});
            dsl_logits_args(state, buffers, mesh, shard, (l1 + 63) / 64 * 64).write(calls.back().args);
        }
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        std::vector<DslLaunchCall> &calls = buffers.calls[shard];
        calls[0].args.clear();
        dsl_layer_args(state, buffers, mesh, 0, token, shard).write(calls[0].args);
        if (built) {
            write_dsl_ctrl(api, shard, offsetof(DslCtrl, args), calls[0].args.data(), calls[0].args.size(),
                           buffers.shadow[shard]);
        }
    }
    if (!built) {
        write_dsl_calls(api, buffers.calls, buffers.shadow);
    }
    run_dsl_launch(api, mesh.shard_count, layer_count + (head ? 1 : 0), ++buffers.go, is_silicon ? 10.0 : 3600.0,
                   buffers.shadow);
}

// The greedy token after a `dsl_token` with the head: every shard's largest logit, the first shard's on a tie, which
// is the host argmax's first index. `read_logits` also leaves the logits in `state.logits`.
int32_t dsl_greedy(TtSimApi &api, TtMeshConfig mesh, SimModelState &state, DslTokenBuffers &buffers, bool read_logits) {
    uint32_t best_key = 0;
    int32_t best_token = -1;
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const DramRegion &region = buffers.chips[shard / TtMeshConfig::tiles_per_chip].best;
        uint32_t best[2];
        api.pci_mem_rd_bytes(
            dram_addr(region.channel, region.offset + shard % mesh.local_shard_count() * dsl_best_bytes), best,
            sizeof(best));
        if (best_token < 0 || best[0] > best_key) {
            best_key = best[0];
            best_token = int32_t(best[1]);
        }
    }
    if (!read_logits) {
        return best_token;
    }

    // Each chip's logits buffer holds its shards' rows.
    for (size_t c = 0; c < mesh.chip_count(); ++c) {
        const uint32_t first =
            tt_logits_block_bound(uint32_t(c * mesh.local_shard_count()), uint32_t(mesh.shard_count));
        const uint32_t end =
            tt_logits_block_bound(uint32_t((c + 1) * mesh.local_shard_count()), uint32_t(mesh.shard_count));
        const uint64_t offset = uint64_t(first) * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
        api.pci_mem_rd_bytes(dram_addr(buffers.chips[c].logits.channel, buffers.chips[c].logits.offset + offset),
                             state.logits_bf16 + first * TT_MVMUL_TILE_DIM,
                             uint32_t((end - first) * TT_MVMUL_TILE_DIM * sizeof(uint16_t)));
    }
    for (size_t i = 0; i < TT_GPT_OSS_VOCAB; ++i) {
        state.logits[i] = bf16_to_fp32(state.logits_bf16[i]);
    }
    return best_token;
}

void run_firmware_proxy_check(TtFirmwareBackend backend, const char *sim_path, const char *requant_path,
                              const GgufFile &file, int32_t token, size_t generation_limit, size_t layer_limit,
                              TtMeshConfig mesh, bool dsl) {
    if (!requant_path) {
        throw std::runtime_error("TT firmware check requires --ttq");
    }
    if (generation_limit == 0) {
        throw std::runtime_error("TT firmware check needs at least one token command");
    }
    if (layer_limit == 0) {
        layer_limit = size_t(file.integer("gpt-oss.block_count"));
    }
    if (layer_limit > file.integer("gpt-oss.block_count")) {
        throw std::runtime_error("--debug-layers is too large");
    }
    validate_firmware_model(file, mesh);
    validate_mesh_config(mesh);
    TtqFile requant(requant_path);
    requant.validate_model(file);

    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    try {
        write_mesh_config_to_l1(runtime.api, mesh);

        DramCursor dram_cursor(mesh);
        preload_ttq_tensors_to_dram(runtime.api, requant, file, dram_cursor, mesh);

        SimModelState state;
        init_sim_state(file, requant, generation_limit, state, false);
        SimModelState proxy_state;
        init_sim_state(file, requant, generation_limit, proxy_state);
        proxy_state.norm_shards = mesh.chip_count() > 1 ? 1 : mesh.local_shard_count();
        allocate_sim_attention_scores(dram_cursor, state, generation_limit, mesh);
        DslTokenBuffers dsl_buffers;
        if (dsl) {
            dsl_buffers = allocate_dsl_token_buffers(dram_cursor, mesh, layer_limit, generation_limit);
        } else {
            allocate_sim_kv_cache(dram_cursor, state, generation_limit, layer_limit, mesh);
        }
        report_dram_usage(dram_cursor);
        if (!dsl) {
            write_layer_descriptors_to_l1(runtime.api, mesh, state, layer_limit);
            enable_host_dma(state, mesh, backend == TtFirmwareBackend::silicon);
            write_token_config(runtime.api, mesh, state, layer_limit);
        }

        double total_command_seconds = 0.0;
        double total_proxy_logits_seconds = 0.0;
        int32_t current_token = token;
        const bool is_silicon = backend == TtFirmwareBackend::silicon;
        const char *label = dsl ? (is_silicon ? "dsl silicon" : "dsl sim") : (is_silicon ? "silicon" : "sim");

        if (dsl) {
            start_dsl_firmware(runtime.api, mesh);
        } else {
            start_brisc_firmware(runtime.api, mesh);
        }
        for (size_t position = 0; position < generation_limit; ++position) {
            const auto command_begin = std::chrono::steady_clock::now();

            int32_t device_greedy = -1;
            if (dsl) {
                dsl_token(runtime.api, mesh, state, dsl_buffers, current_token, position, layer_limit, true,
                          is_silicon);
                device_greedy = dsl_greedy(runtime.api, mesh, state, dsl_buffers, true);
            } else {
                device_token(runtime.api, mesh, state, current_token, position, layer_limit, true, is_silicon);
            }
            const auto command_end = std::chrono::steady_clock::now();
            const double command_seconds = seconds_since(command_begin, command_end);
            std::cout << label << ' ' << layer_limit << "-layer token " << (position + 1u) << '/' << generation_limit
                      << " command " << command_seconds << " s, next token " << current_token << '\n';

            proxy_forward_token(proxy_state, current_token, position, layer_limit);
            const double proxy_logits_seconds = proxy_finish_logits(proxy_state);

            require_exact_match("logits", state.logits.data(), proxy_state.logits.data(), TT_GPT_OSS_VOCAB, position,
                                layer_limit);
            current_token = sim_argmax(state.logits.data(), state.logits.size());
            if (dsl && device_greedy != current_token) {
                throw std::runtime_error("DSL greedy token " + std::to_string(device_greedy) + " differs from the " +
                                         "logits' argmax " + std::to_string(current_token));
            }
            total_command_seconds += command_seconds;
            total_proxy_logits_seconds += proxy_logits_seconds;
            std::cout << "  logits exact\n";
        }
        stop_brisc_firmware(runtime.api, mesh);
        std::cout << label << " logits exact match: " << generation_limit << " tokens, " << TT_GPT_OSS_VOCAB
                  << " values each\n";
        std::cout << label << " token commands total " << total_command_seconds << " s, avg "
                  << (total_command_seconds / double(generation_limit)) << " s/token\n";
        std::cout << "proxy logits total " << total_proxy_logits_seconds << " s\n";
        report_profile(state.profile);
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
}

void proxy_moe(const SimLayer &layer, SimModelState &state, const float *input, float *output) {
    proxy_bf16_matvec_f32(*layer.router_weight, layer.router_bias_f32, input, state.proxy_b_values.data(),
                          state.router.data());
    proxy_select_top4(state.router, state.expert_indices, state.expert_weights);

    std::fill(output, output + TT_GPT_OSS_DIM, 0.0f);
    for (size_t selected = 0; selected < 4; ++selected) {
        const size_t expert = state.expert_indices[selected];
        proxy_bfp8_matvec_2880(*layer.gate_weight, *layer.gate_bias, input, expert, state.proxy_b_values.data(),
                               state.gate.data());
        proxy_bfp8_matvec_2880(*layer.up_weight, *layer.up_bias, input, expert, state.proxy_b_values.data(),
                               state.up.data());
        proxy_swiglu(state.gate.data(), state.up.data(), state.hidden.data());
        proxy_bfp8_matvec_bf16_2880(*layer.down_weight, *layer.down_bias, state.hidden.data(), expert,
                                    state.proxy_b_values.data(), state.down4.data() + selected * TT_GPT_OSS_DIM);
    }
    proxy_moe_reduce_down4(state.down4.data(), state.expert_weights, output);
}

void proxy_moe_from_residual(const SimLayer &layer, SimModelState &state, const float *residual, float *output) {
    proxy_rms_norm_bf16(residual, *layer.post_attention_norm, state.normalized.data(), state.norm_shards);
    proxy_moe(layer, state, state.normalized.data(), output);
}

void proxy_moe_from_attention_output(const SimLayer &layer, SimModelState &state, const float *x,
                                     const float *projected, float *output) {
    for (size_t j = 0; j < TT_GPT_OSS_DIM; ++j) {
        state.residual[j] = proxy_make_residual_value(x[j], projected[j]);
    }
    proxy_moe_from_residual(layer, state, state.residual.data(), output);
}

void proxy_forward_token(SimModelState &state, int32_t token, size_t position, size_t layer_limit) {
    if (token < 0 || size_t(token) >= 201088) {
        throw std::runtime_error("device proxy token is out of range");
    }
    load_token_embedding_bf16(*state.embeddings, size_t(token), state.x.data());

    for (size_t i = 0; i < layer_limit; ++i) {
        SimLayer &layer = state.layers[i];

        proxy_rms_norm_bf16(state.x.data(), *layer.attention_norm, state.normalized.data(), state.norm_shards);
        proxy_bf16_matvec_f32(*layer.query_weight, layer.query_bias_f32, state.normalized.data(),
                              state.proxy_b_values.data(), state.query.data());
        proxy_bf16_matvec_f32(*layer.key_weight, layer.key_bias_f32, state.normalized.data(),
                              state.proxy_b_values.data(), state.key.data());
        proxy_bf16_matvec(*layer.value_weight, layer.value_bias, state.normalized.data(), state.proxy_b_values.data(),
                          state.value.data());
        proxy_apply_rope_sfpu(state.rope_cosines.data(), state.rope_sines.data(), state.query.data(),
                              TT_GPT_OSS_QUERY_HEADS, position);
        proxy_apply_rope_sfpu(state.rope_cosines.data(), state.rope_sines.data(), state.key.data(), TT_GPT_OSS_KV_HEADS,
                              position);
        std::memcpy(layer.key_cache.data() + position * gpt_oss_kv_width, state.key.data(),
                    gpt_oss_kv_width * sizeof(float));
        std::memcpy(layer.value_cache.data() + position * gpt_oss_kv_width, state.value.data(),
                    gpt_oss_kv_width * sizeof(float));
        proxy_attention_rv32f(layer, i, position, state.query.data(), state.attention_scores.data(),
                              state.attended.data());
        proxy_bf16_matvec_f32(*layer.attention_output_weight, layer.attention_output_bias_f32, state.attended.data(),
                              state.proxy_b_values.data(), state.projected.data());
        proxy_moe_from_attention_output(layer, state, state.x.data(), state.projected.data(), state.moe_output.data());
        for (size_t j = 0; j < TT_GPT_OSS_DIM; ++j) {
            state.x[j] = proxy_add_residual_value(state.moe_output[j], state.residual[j]);
        }
    }
}

int32_t sim_argmax(const float *values, size_t count) {
    size_t best = 0;
    for (size_t i = 1; i < count; ++i) {
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return int32_t(best);
}

std::vector<size_t> top_indices(const float *values, size_t count, size_t top_count) {
    std::vector<size_t> indices(count);
    for (size_t i = 0; i < count; ++i) {
        indices[i] = i;
    }
    std::partial_sort(indices.begin(), indices.begin() + long(top_count), indices.end(),
                      [&](size_t a, size_t b) { return values[a] > values[b]; });
    indices.resize(top_count);
    return indices;
}

size_t rank_of(const float *values, size_t count, size_t token) {
    size_t rank = 1;
    const float target = values[token];
    for (size_t i = 0; i < count; ++i) {
        if (values[i] > target) {
            ++rank;
        }
    }
    return rank;
}

size_t top_overlap(const std::vector<size_t> &a, const std::vector<size_t> &b, size_t count) {
    size_t result = 0;
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < count; ++j) {
            if (a[i] == b[j]) {
                ++result;
            }
        }
    }
    return result;
}

double softmax_kl_on_union(const float *p_logits, const float *q_logits, const std::vector<size_t> &p_top,
                           const std::vector<size_t> &q_top, size_t count) {
    std::vector<size_t> tokens;
    tokens.reserve(count * 2);
    for (size_t i = 0; i < count; ++i) {
        tokens.push_back(p_top[i]);
        bool seen = false;
        for (size_t j = 0; j < tokens.size(); ++j) {
            if (tokens[j] == q_top[i]) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            tokens.push_back(q_top[i]);
        }
    }

    float p_max = -std::numeric_limits<float>::infinity();
    float q_max = -std::numeric_limits<float>::infinity();
    for (size_t token : tokens) {
        p_max = std::max(p_max, p_logits[token]);
        q_max = std::max(q_max, q_logits[token]);
    }
    double p_sum = 0.0;
    double q_sum = 0.0;
    for (size_t token : tokens) {
        p_sum += std::exp(double(p_logits[token] - p_max));
        q_sum += std::exp(double(q_logits[token] - q_max));
    }

    double kl = 0.0;
    for (size_t token : tokens) {
        const double p = std::exp(double(p_logits[token] - p_max)) / p_sum;
        const double q = std::exp(double(q_logits[token] - q_max)) / q_sum;
        kl += p * std::log(p / std::max(q, 1.0e-300));
    }
    return kl;
}

void print_logit_diagnostics(const char *a_label, const float *a_logits, const char *b_label, const float *b_logits,
                             size_t count) {
    constexpr size_t top_count = 20;
    const std::vector<size_t> a_top = top_indices(a_logits, count, top_count);
    const std::vector<size_t> b_top = top_indices(b_logits, count, top_count);
    const size_t a_best = a_top[0];
    const size_t b_best = b_top[0];
    const CompareMetrics metrics = compare_vectors(a_logits, b_logits, count);

    double a_mean = 0.0;
    double b_mean = 0.0;
    for (size_t i = 0; i < count; ++i) {
        a_mean += a_logits[i];
        b_mean += b_logits[i];
    }
    a_mean /= double(count);
    b_mean /= double(count);

    double centered_dot = 0.0;
    double centered_a2 = 0.0;
    double centered_b2 = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double a = double(a_logits[i]) - a_mean;
        const double b = double(b_logits[i]) - b_mean;
        centered_dot += a * b;
        centered_a2 += a * a;
        centered_b2 += b * b;
    }
    const double pearson = centered_dot / std::sqrt(std::max(1.0e-30, centered_a2 * centered_b2));

    std::printf("logit distribution: cosine %.6f, pearson %.6f, rel RMS %.6g, RMS error %.6g, max abs %.6g at %zu\n",
                metrics.cosine, pearson, metrics.relative_rms_error, metrics.rms_error, double(metrics.max_abs_error),
                metrics.max_index);
    std::printf("top overlap: @5 %zu/5, @10 %zu/10, @20 %zu/20\n", top_overlap(a_top, b_top, 5),
                top_overlap(a_top, b_top, 10), top_overlap(a_top, b_top, 20));
    std::printf("reciprocal ranks: %s top token %zu is %s rank %zu; %s top token %zu is %s rank %zu\n", b_label, b_best,
                a_label, rank_of(a_logits, count, b_best), a_label, a_best, b_label, rank_of(b_logits, count, a_best));
    std::printf("KL on top-20 union: %s||%s %.6g, %s||%s %.6g\n", b_label, a_label,
                softmax_kl_on_union(b_logits, a_logits, b_top, a_top, top_count), a_label, b_label,
                softmax_kl_on_union(a_logits, b_logits, a_top, b_top, top_count));
    std::printf("top 10 logits:\n");
    for (size_t i = 0; i < 10; ++i) {
        std::printf("  rank %2zu: %s token %6zu logit %9.5g | %s token %6zu logit %9.5g\n", i, b_label, b_top[i],
                    double(b_logits[b_top[i]]), a_label, a_top[i], double(a_logits[a_top[i]]));
    }
}

double proxy_finish_logits(SimModelState &state) {
    const auto begin = std::chrono::steady_clock::now();
    proxy_rms_norm_bf16(state.x.data(), *state.output_norm, state.normalized.data(), state.norm_shards);
    proxy_bf16_matvec(*state.output, nullptr, state.normalized.data(), state.proxy_b_values.data(),
                      state.logits.data());
    const auto end = std::chrono::steady_clock::now();
    return seconds_since(begin, end);
}

void cpu_finish_logits(SimModelState &state) {
    rms_norm(state.x.data(), *state.cpu_output_norm, 1.0e-5f, state.normalized.data());
    matvec_q8_0(*state.cpu_output, state.normalized.data(), state.logits.data());
}

// Greedy generation: the prompt one token at a time, then up to `generation_limit` tokens or EOS, printed as they
// come. `step(token, position, head)` runs one token on the device and returns the next greedy token when `head`.
template<class Step>
void generate_greedy(const GgufFile &file, const Tokenizer &tokenizer, const std::string &formatted_prompt,
                     const int32_t *prompt_tokens, size_t prompt_count, size_t generation_limit, Step step) {
    const int32_t eos = int32_t(file.integer("tokenizer.ggml.eos_token_id"));
    std::array<char, 8192> decoded;
    size_t decoded_tokens = 0;
    size_t decode_evaluations = 0;
    double decode_seconds = 0.0;

    const auto prefill_begin = std::chrono::steady_clock::now();
    int32_t current_top = -1;
    for (size_t position = 0; position < prompt_count; ++position) {
        current_top = step(prompt_tokens[position], position, position + 1 == prompt_count);
    }
    const auto prefill_end = std::chrono::steady_clock::now();

    std::cout << formatted_prompt << std::flush;
    for (size_t i = 0; i < generation_limit; ++i) {
        const int32_t next = current_top;
        if (next == eos) {
            break;
        }
        ++decoded_tokens;
        const size_t decoded_size = tokenizer.decode_to(next, decoded.data(), decoded.size(), true);
        std::fwrite(decoded.data(), 1, decoded_size, stdout);
        std::fflush(stdout);
        if (i + 1 < generation_limit) {
            const auto decode_begin = std::chrono::steady_clock::now();
            current_top = step(next, prompt_count + i, true);
            const auto decode_end = std::chrono::steady_clock::now();
            decode_seconds += seconds_since(decode_begin, decode_end);
            ++decode_evaluations;
        }
    }
    std::fputc('\n', stdout);

    const double prefill_seconds = seconds_since(prefill_begin, prefill_end);
    print_generation_stats(prompt_count, prefill_seconds, decoded_tokens, decode_evaluations, decode_seconds);
}

void run_firmware_generation(TtSimApi &api, TtqFile &requant, DramCursor &dram_cursor, const GgufFile &file,
                             const Tokenizer &tokenizer, const std::string &formatted_prompt,
                             const int32_t *prompt_tokens, size_t prompt_count, size_t generation_limit,
                             TtMeshConfig mesh, bool is_silicon) {
    const size_t layer_count = requant.layer_count();
    const size_t token_capacity = prompt_count + generation_limit;

    SimModelState state;
    init_sim_state(file, requant, token_capacity, state, false);
    allocate_sim_kv_cache(dram_cursor, state, token_capacity, layer_count, mesh);
    write_layer_descriptors_to_l1(api, mesh, state, layer_count);
    allocate_sim_attention_scores(dram_cursor, state, token_capacity, mesh);
    report_dram_usage(dram_cursor);
    enable_host_dma(state, mesh, is_silicon);
    write_token_config(api, mesh, state, layer_count);

    start_brisc_firmware(api, mesh);
    generate_greedy(file, tokenizer, formatted_prompt, prompt_tokens, prompt_count, generation_limit,
                    [&](int32_t token, size_t position, bool head) {
                        device_token(api, mesh, state, token, position, layer_count, head, is_silicon);
                        return head ? sim_argmax(state.logits.data(), state.logits.size()) : -1;
                    });
    stop_brisc_firmware(api, mesh);
    report_profile(state.profile);
}

// Greedy generation on the DSL firmware: the layers as one launch per token, the LM head and its argmax as a second.
void run_dsl_generation(TtSimApi &api, TtqFile &requant, DramCursor &dram_cursor, const GgufFile &file,
                        const Tokenizer &tokenizer, const std::string &formatted_prompt, const int32_t *prompt_tokens,
                        size_t prompt_count, size_t generation_limit, TtMeshConfig mesh, bool is_silicon) {
    const size_t layer_count = requant.layer_count();
    const size_t token_capacity = prompt_count + generation_limit;

    SimModelState state;
    init_sim_state(file, requant, token_capacity, state, false);
    allocate_sim_attention_scores(dram_cursor, state, token_capacity, mesh);
    DslTokenBuffers buffers = allocate_dsl_token_buffers(dram_cursor, mesh, layer_count, token_capacity);
    report_dram_usage(dram_cursor);

    std::array<uint64_t, dsl_profile_stages> cycles = {};
    size_t profiled = 0;
    start_dsl_firmware(api, mesh);
    generate_greedy(file, tokenizer, formatted_prompt, prompt_tokens, prompt_count, generation_limit,
                    [&](int32_t token, size_t position, bool head) {
                        dsl_token(api, mesh, state, buffers, token, position, layer_count, head, is_silicon);
                        if (!head) {
                            return -1;
                        }
                        const int32_t next = dsl_greedy(api, mesh, state, buffers, false);
                        if (profiling_enabled) {
                            add_dsl_profile(api, buffers, cycles);
                            ++profiled;
                        }
                        return next;
                    });
    stop_brisc_firmware(api, mesh);
    if (profiled) {
        std::fprintf(stderr, "profile: %zu tokens, shard 0 DSL timeline (includes waits and overlap)\n", profiled);
        print_stage_cycles(cycles.data(), cycles.size(), profiled);
    }
}

#include "runtime/tt_eth.cpp"
// The DRAM bench uses tt_eth.cpp's tile windows, and the EP32 benches the DRAM bench's readers.
#include "runtime/tt_dram.cpp"
#include "runtime/tt_ep32.cpp"
#include "gpt_oss/tt_ep32_attn.cpp"
#include "gpt_oss/tt_ep32_head.cpp"
#include "gpt_oss/tt_ep32_moe.cpp"
#include "gpt_oss/tt_ep32_o.cpp"
#include "gpt_oss/tt_ep32_owner.cpp"
#include "gpt_oss/tt_ep32_qkv.cpp"
#include "probes/tt_mcast_stress.cpp"
// The composition, dispatch and combine benches chain the phases above.
#include "gpt_oss/tt_ep32_compose.cpp"
#include "gpt_oss/tt_ep32_dispatch.cpp"
// The combine reuses the dispatch's routing.
#include "gpt_oss/tt_ep32_combine.cpp"
// The layer chains the attention block and the MoE layer.
#include "gpt_oss/tt_ep32_layer.cpp"
// The routed transfer, its bench and the dispatch and combine on it.
#include "gpt_oss/tt_ep32_route.cpp"
#include "runtime/tt_pump.cpp"
// The B ~ 1K layer runs the layer's phases over waves, on the routed transfer.
#include "gpt_oss/tt_ep32_waves.cpp"
// The model's weights in the layer's source.
#include "gpt_oss/tt_ep32_model.cpp"
// The L1 map takes every phase's regions.
#include "gpt_oss/tt_ep32_l1.cpp"
// DeepSeek V4.1 Flash, on the EP32 runtime.
#include "decode/tt_dsv41.cpp"
#include "decode/tt_dsv41_engram.cpp"
// The drafter's ring rows are a module of Engram's wkv role.
#include "decode/tt_dsv41_draft.cpp"
#include "decode/tt_dsv41_head.cpp"
#include "decode/tt_dsv41_sfpu_gap.cpp"
#include "decode/tt_dsv41_tile_test.cpp"
// The chain's summers' rows' records on the prefill image, which the prefill pass bench compares.
#include "prefill/tt_dsv41_sum_record.cpp"
// The prefill image's benches, over decode's proxies.
#include "prefill/tt_dsv41_prefill.cpp"
// The chain's side of the pass bench's launches.
#include "npf/npf_pairs.h"
#include "npf/npf_plan.h"
#include "prefill/tt_dsv41_pf_unit.cpp"
#include "prefill/tt_dsv41_prefill_chain.cpp"
#include "prefill/tt_dsv41_prefill_layer.cpp"
#include "prefill/tt_dsv41_prefill_scan8.cpp"
#include "npf/tt_npf.cpp"
#include "npf/tt_npf_cast.cpp"

} // namespace

// The host row function over the proxies above, with its own entry point (dsv41_row_main).
#include "decode/tt_dsv41_row.cpp"
// A user's state from the reference's prefill in the device's bytes, with its own entry point (dsv41_state_main).
#include "decode/tt_dsv41_state.cpp"
// The weight load's host side over the plans above, with its own entry point (dsv41_load_main).
#include "decode/tt_dsv41_load.cpp"
// A prefill load's copies over the load's extents and writer (the pass bench's lay of them).
#include "prefill/tt_dsv41_prefill_load.cpp"
// The row march over the row function, a state and the share files, with its own entry point (dsv41_march_main).
#include "decode/tt_dsv41_march.cpp"
// The pass bench's proxy's selections over the march's select.
#include "prefill/tt_dsv41_prefill_select.cpp"
// Next prefill on the release's weights, over the share files' readers and the march's weights.
#include "npf/tt_npf_real.cpp"
// The image tower and aligner's proxy and bench over the matrix unit's and the SFPU's proxies.
#include "vision/tt_npf_tower.cpp"
// The drafter's row function over the march's pieces, with its own entry point (dsv41_draft_row_main).
#include "decode/tt_dsv41_draft_row.cpp"
// The draft launch on a load against the drafter's row function (the step bench's --draft-dump).
#include "decode/tt_dsv41_draft_load.cpp"
// A user's state through the hand-off between two hosts, with its own entry point (dsv41_state_send_main).
#include "decode/tt_dsv41_handoff.cpp"
// The in-place prefill's state out of a finished request, over next prefill's readers and the hand-off's image.
#include "npf/tt_npf_inplace_state.cpp"
// The in-place prefill's host chain: a request's state from its ids by the gates' proxies alone.
#include "npf/tt_npf_host_chain.cpp"
// The prefill Galaxy's make command over the pass bench's launch and the hand-off's send, with its own entry point
// (dsv41_prefill_make_main).
#include "prefill/tt_dsv41_prefill_make.cpp"
// The in-place prefill as a maker: the run a prefill server calls on its Galaxy (npf_inplace_serve_run).
#include "npf/tt_npf_inplace_make.cpp"
// The pipeline's server and its client over the live run and the hand-off's send, with their own entry points
// (npf_serve_main, npf_ask_main).
#include "npf/tt_npf_serve.cpp"
// The few-homes prefill's server: dsv41-prefill-make as a process that stays, a
// request npf-serve's (dsv41_prefill_serve_main).
#include "prefill/tt_dsv41_prefill_serve.cpp"
// The Galaxy behind the server's device: the seam's calls on the step bench's lay and launch calls.
#include "decode/tt_dsv41_galaxy.cpp"

void tt_enable_profiling() {
    profiling_enabled = true;
}

void run_tt_firmware_inference(TtFirmwareBackend backend, const char *sim_path, const char *requant_path,
                               const GgufFile &file, const Tokenizer &tokenizer, const std::string &formatted_prompt,
                               const int32_t *prompt_tokens, size_t prompt_count, size_t generation_limit,
                               TtMeshConfig mesh, bool dsl) {
    if (prompt_count == 0) {
        throw std::runtime_error("TT firmware inference needs at least one prompt token");
    }
    if (!requant_path || !prompt_tokens) {
        throw std::runtime_error("TT firmware inference requires prompt tokens and --ttq");
    }
    validate_firmware_model(file, mesh);
    validate_mesh_config(mesh);
    TtqFile requant(requant_path);
    requant.validate_model(file);

    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    try {
        write_mesh_config_to_l1(runtime.api, mesh);
        DramCursor dram_cursor(mesh);
        preload_ttq_tensors_to_dram(runtime.api, requant, file, dram_cursor, mesh);

        const bool is_silicon = backend == TtFirmwareBackend::silicon;
        if (dsl) {
            run_dsl_generation(runtime.api, requant, dram_cursor, file, tokenizer, formatted_prompt, prompt_tokens,
                               prompt_count, generation_limit, mesh, is_silicon);
        } else {
            run_firmware_generation(runtime.api, requant, dram_cursor, file, tokenizer, formatted_prompt, prompt_tokens,
                                    prompt_count, generation_limit, mesh, is_silicon);
        }
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
}

// gpt_oss_matvec on every shard: 45 row blocks of a random BF16 2880-column matrix each, against the proxy's
// Tensix matvec, bit for bit. `fp32_acc`: FP32 outputs accumulated onto a random FP32 bias, else BF16 outputs.
static void check_dsl_matvec(TtSimApi &api, TtMeshConfig mesh, bool fp32_acc, uint32_t go) {
    namespace K = dsl_host::gpt_oss_matvec;
    constexpr uint32_t k = TT_GPT_OSS_DIM;
    constexpr uint32_t k_tiles = k / TT_MVMUL_TILE_DIM;
    constexpr uint32_t blocks = 45;
    constexpr uint32_t rows = blocks * TT_MVMUL_TILE_DIM;
    constexpr uint32_t strip_bytes = k_tiles * TT_MVMUL_BF16_A_TILE_BYTES;
    constexpr uint32_t w_at = 0;
    constexpr uint32_t x_at = 16u << 20;
    constexpr uint32_t bias_at = 17u << 20;
    constexpr uint32_t out_at = 18u << 20;
    static_assert(w_at + blocks * strip_bytes <= x_at);
    const uint32_t out_bytes = fp32_acc ? sizeof(float) : sizeof(uint16_t);

    std::mt19937 rng(2880);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float> x(k);
    std::vector<uint16_t> x_bf16(k);
    for (uint32_t i = 0; i < k; ++i) {
        x_bf16[i] = fp32_to_bf16(value(rng));
        x[i] = bf16_to_fp32(x_bf16[i]);
    }
    std::vector<uint32_t> b_values(k);
    make_proxy_b_values(x.data(), k_tiles, b_values.data());

    std::vector<std::vector<uint16_t>> weights(mesh.shard_count);
    std::vector<std::vector<float>> biases(mesh.shard_count, std::vector<float>(rows));
    std::vector<std::vector<DslLaunchCall>> calls(mesh.shard_count);
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t channel = default_tensix_shards[shard % TtMeshConfig::tiles_per_chip].dram_channel;
        const uint32_t dram = dram_coord(channel, shard);
        weights[shard].resize(blocks * strip_bytes / sizeof(uint16_t));
        for (uint16_t &w : weights[shard]) {
            w = fp32_to_bf16(value(rng));
        }
        for (float &b : biases[shard]) {
            b = value(rng);
        }
        write_dram_bytes(api, channel, w_at, (const std::byte *)weights[shard].data(), blocks * strip_bytes);
        write_dram_bytes(api, channel, x_at, (const std::byte *)x_bf16.data(), k * sizeof(uint16_t));
        write_dram_bytes(api, channel, bias_at, (const std::byte *)biases[shard].data(), rows * sizeof(float));

        K::GptOssMatvecArgs a;
        a.out_mode = fp32_acc ? K::OUT_MODE_FP32_ACC : K::OUT_MODE_BF16;
        a.k = k;
        a.blocks = blocks;
        a.chunk = 16;
        a.w = {w_at, 0, {dram}};
        a.x = {x_at, 0, {dram}};
        a.bias = {bias_at, 0, {dram}};
        a.out = {out_at, 0, {dram}};
        place_dsl_scratch(a, K::scratch_bytes_single(a));
        DslLaunchCall call{K::KERNEL_SINGLE, {}};
        a.write(call.args);
        calls[shard].push_back(std::move(call));
    }

    DslCtrlShadow shadow;
    write_dsl_calls(api, calls, shadow);
    const std::vector<uint32_t> cycles = run_dsl_launch(api, calls.size(), 1, go, 60.0, shadow);
    const char *format = fp32_acc ? "FP32 + bias" : "BF16";
    size_t mismatches = 0;
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t channel = default_tensix_shards[shard % TtMeshConfig::tiles_per_chip].dram_channel;
        std::vector<uint8_t> device(rows * out_bytes);
        api.pci_mem_rd_bytes(dram_addr(channel, out_at), device.data(), uint32_t(device.size()));
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint8_t *tiles = (const uint8_t *)weights[shard].data() + block * strip_bytes;
            uint32_t expected[TT_MVMUL_TILE_DIM];
            if (fp32_acc) {
                proxy_tensix_matvec_block_bf16_f32(tiles, b_values.data(), k_tiles, expected);
            } else {
                uint16_t packed[TT_MVMUL_TILE_DIM];
                proxy_tensix_matvec_block_bf16(tiles, b_values.data(), k_tiles, packed);
                std::copy(packed, packed + TT_MVMUL_TILE_DIM, expected);
            }
            for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                const uint32_t row = block * TT_MVMUL_TILE_DIM + i;
                const uint32_t want =
                    fp32_acc ? pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(biases[shard][row]), expected[i])
                             : expected[i];
                uint32_t got = 0;
                std::memcpy(&got, device.data() + row * out_bytes, out_bytes);
                if (got != want && mismatches++ < 8) {
                    std::fprintf(stderr, "shard %zu row %u: device 0x%08x, proxy 0x%08x\n", shard, row, got, want);
                }
            }
        }
        std::printf("dsl gpt_oss_matvec shard %zu: %u x %u %s, %u cycles\n", shard, rows, k, format, cycles[shard]);
    }
    if (mismatches) {
        throw std::runtime_error("gpt_oss_matvec " + std::string(format) + ": " + std::to_string(mismatches) +
                                 " outputs differ from the proxy");
    }
    std::printf("dsl gpt_oss_matvec %s: bit-exact against the proxy on %zu shard(s)\n", format, mesh.shard_count);
}

void run_eth_scan() {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        const EthPorts ports = scan_eth_ports(runtime.api, runtime.chip_count);
        print_eth_ports(ports);
        print_eth_grid(label_eth_grid(ports));
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_eth_link_bench(const std::vector<uint32_t> &piece_bytes) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    std::vector<EthEnd> ends;
    try {
        ends = mesh_ends(scan_eth_ports(api, runtime.chip_count));
        const double mhz = eth_clock_mhz(api, ends.front());
        std::printf("ETH wall clock %.1f MHz; TX queue 0 max packet %u B\n", mhz,
                    read_u32(api, open_eth_reg(api, ends.front(), eth_txq0_max_packet)));
        for (uint32_t bytes : piece_bytes) {
            if ((bytes && bytes < 32u) || bytes % 16u || bytes > TT_ETH_SLOT_SPAN) {
                throw std::runtime_error("piece size must be 0 (ping) or a multiple of 16 from 32 to " +
                                         std::to_string(TT_ETH_SLOT_SPAN));
            }
            print_link_bench(run_link_bench(api, ends, bytes, bytes ? 64ull << 20 : 100000u, mhz), ends,
                             runtime.chip_count);
        }
    } catch (...) {
        for (const EthEnd &end : ends) {
            hold_erisc1(api, end);
        }
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_eth_a2a_bench(bool block, const std::vector<uint32_t> &message_bytes, uint32_t slot_bytes,
                       uint32_t iterations) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    std::vector<EthEnd> ends;
    try {
        const EthPorts ports = scan_eth_ports(api, runtime.chip_count);
        ends = mesh_ends(ports);
        const EthGrid grid = label_eth_grid(ports);
        const double mhz = eth_clock_mhz(api, ends.front());
        const double peers = block ? 2.0 * EthGrid::ring - 1.0 : double(runtime.chip_count - 1);
        for (uint32_t message : message_bytes) {
            // About 3 GB sent per chip, so the ends' staggered start is noise; under the 3.2 s wall clock wrap.
            const uint32_t count = iterations ? iterations : std::max(1u, uint32_t(3e9 / (double(message) * peers)));
            const A2aRun run = run_a2a(api, ports, grid, message, slot_bytes, count, block, mhz);
            const double per_chip = double(message) * peers * count / run.us / 1e3;
            std::printf("all-to-all%s %7u B per pair x %6u: %8.1f us per iteration, %.2f GB/s sent per chip, %.1f%% "
                        "of the busiest link's floor (%.1f us)\n",
                        block ? " in 4 x 2 blocks" : "", message, count, run.us / count, per_chip,
                        100.0 * run.floor_us / run.us, run.floor_us / count);
            std::fputs(run.profile.c_str(), stdout);
        }
    } catch (...) {
        for (const EthEnd &end : ends) {
            hold_erisc1(api, end);
        }
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_eth_xfer_a2a_bench(bool block, const std::vector<uint32_t> &message_bytes, uint32_t slot_bytes, uint32_t runs,
                            uint32_t waves, uint32_t sets) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    std::vector<EthEnd> ends;
    try {
        const EthPorts ports = scan_eth_ports(api, runtime.chip_count);
        ends = mesh_ends(ports);
        const EthGrid grid = label_eth_grid(ports);
        const double mhz = eth_clock_mhz(api, ends.front());
        for (uint32_t message : message_bytes) {
            std::vector<double> us;
            AgRun run;
            for (uint32_t r = 0; r < runs; ++r) {
                run =
                    run_xfer_a2a(api, ports, grid, block, message, slot_bytes - TT_ETH_TRAILER_BYTES, mhz, waves, sets);
                us.push_back(run.us);
            }
            std::sort(us.begin(), us.end());
            std::printf("all-to-all (transfer engine) %s, %6u B per pair, %u wave(s): min %.2f median %.2f max %.2f "
                        "us over %u runs; floor %.2f us (busiest link's payload), %.1f%% at the median; latest start "
                        "%.2f us; every message checked\n",
                        block ? "in every 4 x 2 block" : "over the grid", message, waves, us.front(), us[us.size() / 2],
                        us.back(), runs, run.floor_us, 100.0 * run.floor_us / us[us.size() / 2], run.late_us);
        }
    } catch (...) {
        for (const EthEnd &end : ends) {
            hold_erisc1(api, end);
        }
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_eth_ag_bench(bool block, bool xfer, const std::vector<uint32_t> &message_bytes, uint32_t slot_bytes,
                      uint32_t runs, uint32_t waves, uint32_t sets) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    std::vector<EthEnd> ends;
    try {
        const EthPorts ports = scan_eth_ports(api, runtime.chip_count);
        ends = mesh_ends(ports);
        const EthGrid grid = label_eth_grid(ports);
        const double mhz = eth_clock_mhz(api, ends.front());
        const AgShape shape = block ? AgShape::block : AgShape::line;
        for (uint32_t message : message_bytes) {
            std::vector<double> us;
            AgRun run;
            for (uint32_t r = 0; r < runs; ++r) {
                run = xfer ? run_xfer_ag(api, ports, grid, block, message, slot_bytes - TT_ETH_TRAILER_BYTES, mhz,
                                         waves, sets)
                           : run_ag(api, ports, grid, shape, message, slot_bytes, mhz);
                us.push_back(run.us);
            }
            std::sort(us.begin(), us.end());
            std::printf("all-gather%s %s, %6u B per chip, %u wave(s): min %.2f median %.2f max %.2f us over %u "
                        "runs; floor %.2f us (busiest link's payload), %.1f%% at the median; latest start %.2f us; "
                        "every message checked\n",
                        xfer ? " (transfer engine)" : "",
                        block  ? "in every 4 x 2 block"
                        : xfer ? "over all 32 chips"
                               : "along every line",
                        message, waves, us.front(), us[us.size() / 2], us.back(), runs, run.floor_us,
                        100.0 * run.floor_us / us[us.size() / 2], run.late_us);
        }
    } catch (...) {
        for (const EthEnd &end : ends) {
            hold_erisc1(api, end);
        }
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_dram_bench(const std::vector<uint32_t> &readers, const std::vector<uint32_t> &pieces, uint32_t depth,
                    bool interleave) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    try {
        std::vector<std::vector<TensixWorker>> workers;
        for (size_t chip = 0; chip < runtime.chip_count; ++chip) {
            workers.push_back(chip_workers(api, chip));
        }
        size_t fewest = SIZE_MAX, most = 0;
        for (const auto &chip : workers) {
            fewest = std::min(fewest, chip.size());
            most = std::max(most, chip.size());
        }
        const double mhz = tile_clock_mhz(api, 0, workers[0].front().coord);
        std::printf("Tensix wall clock %.1f MHz; workers per chip %zu to %zu\n", mhz, fewest, most);
        for (uint32_t per_channel : readers) {
            for (uint32_t piece : pieces) {
                // About 2 GB per chip, a few ms at the line rate, so the 20 ms start lead and the host are noise.
                const uint32_t bytes = (1u << 31) / uint32_t(bh_dram_channels * per_channel) / piece * piece;
                DramRun run = run_dram(api, workers, per_channel, bytes, piece, depth, interleave, mhz);
                std::sort(run.gbps.begin(), run.gbps.end());
                std::printf("%2u readers per channel%s, %5u B pieces, depth %u: per chip min %.1f median %.1f max "
                            "%.1f GB/s (median %.1f%% of %.0f), starts within %.1f us\n",
                            per_channel, interleave ? " interleaved" : "", piece, depth, run.gbps.front(),
                            run.gbps[run.gbps.size() / 2], run.gbps.back(),
                            100.0 * run.gbps[run.gbps.size() / 2] / bh_dram_gbps, bh_dram_gbps, run.start_spread_us);
            }
        }
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

// host-read-bench: on each chip `readers` workers stream a pinned host buffer of its own into their L1 through the
// PCIe tile, `piece` bytes a read and `depth` in flight (dram_bench.cpp with a host page's address): each chip alone,
// then every chip at once. A reader's last piece holds words the host planted there, read back from its ring. The
// rate a chip pulls from the host at, beside the 2.7 GB/s (x1) and 5.2 GB/s (x8) of the host's own.
void run_host_read_bench(uint32_t readers, uint32_t piece, uint32_t depth, uint32_t mb, bool shared) {
    if (piece == 0 || piece % 64u || piece > TT_DRAM_BENCH_MAX_PIECE || depth == 0 ||
        depth > TT_DRAM_BENCH_MAX_DEPTH || depth * piece > TT_DRAM_BENCH_RING_BYTES || readers == 0 || mb == 0) {
        throw std::runtime_error("host-read-bench: pieces of 64 B multiples up to " +
                                 std::to_string(TT_DRAM_BENCH_MAX_PIECE) + ", at most " +
                                 std::to_string(TT_DRAM_BENCH_MAX_DEPTH) + " in flight, a reader and a MB at least");
    }
    const uint64_t each = (uint64_t(mb) << 20) / readers / piece * piece;
    if (each == 0 || each > UINT32_MAX) {
        throw std::runtime_error("host-read-bench: a reader's bytes are none or past 4 GB");
    }
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    try {
        const size_t chips = runtime.chip_count;
        std::vector<std::vector<TensixWorker>> workers;
        std::vector<std::byte *> buffers;
        std::vector<uint64_t> dma, sizes;
        for (size_t chip = 0; chip < chips; ++chip) {
            workers.push_back(chip_workers(api, chip));
            if (workers[chip].size() < readers) {
                throw std::runtime_error("host-read-bench: chip " + std::to_string(chip) + " has " +
                                         std::to_string(workers[chip].size()) + " workers");
            }
            // The KMD's own DMA buffers, physically whole (no IOMMU translation, iommu=pt). Shared: chip 0's alone,
            // which every chip reads at their physical address through its PCIe tile's low window
            // (require_direct_dma_range), where an address passes to the host as it is.
            if (shared && chip != 0u) {
                continue;
            }
            const int fd = current_runtime->devices[chip].fd;
            tenstorrent_get_device_info info{};
            info.in.output_size_bytes = sizeof(info.out);
            if (ioctl(fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &info) != 0) {
                throw std::runtime_error("host-read-bench: GET_DEVICE_INFO: " + std::string(std::strerror(errno)));
            }
            // A buffer a reader, each 4 MB at most (a kernel's contiguous pages) and read whole: the readers' buffers
            // together far past the host's caches, so a read is the host DRAM's.
            const uint64_t most = std::min<uint64_t>(4u << 20, 1ull << std::min<uint32_t>(info.out.max_dma_buf_size_log2, 31u));
            for (uint32_t r = 0; r < readers; ++r) {
                tenstorrent_allocate_dma_buf buf{};
                buf.in.requested_size = uint32_t(std::min<uint64_t>(each, most));
                buf.in.buf_index = uint8_t(128u + r);
                buf.in.flags = TENSTORRENT_ALLOCATE_DMA_BUF_NOC_DMA;
                if (ioctl(fd, TENSTORRENT_IOCTL_ALLOCATE_DMA_BUF, &buf) != 0) {
                    throw std::runtime_error("host-read-bench: ALLOCATE_DMA_BUF of " +
                                             std::to_string(buf.in.requested_size) + " B on chip " +
                                             std::to_string(chip) + ": " + std::strerror(errno));
                }
                void *mapped = mmap(nullptr, buf.out.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                                    off_t(buf.out.mapping_offset));
                if (mapped == MAP_FAILED) {
                    throw std::runtime_error("host-read-bench: cannot map chip " + std::to_string(chip) +
                                             "'s DMA buffer: " + std::strerror(errno));
                }
                std::memset(mapped, 0x5a, buf.out.size);
                buffers.push_back((std::byte *)mapped);
                sizes.push_back(buf.out.size);
                if (shared) {
                    require_direct_dma_range(buf.out.physical_address, buf.out.size);
                }
                dma.push_back(shared ? buf.out.physical_address : buf.out.noc_address);
            }
        }
        const uint64_t read = std::min(each, *std::min_element(sizes.begin(), sizes.end())) / piece * piece;
        std::printf("host-read-bench: %sa DMA buffer of %llu B a reader, %.1f MB of buffers in all\n",
                    shared ? "chip 0's buffers read by every chip at their physical addresses; " : "",
                    (unsigned long long)sizes.front(),
                    double(std::accumulate(sizes.begin(), sizes.end(), uint64_t(0))) / 1e6);
        const double mhz = tile_clock_mhz(api, 0, workers[0].front().coord);
        // The chips' GB/s, each from its readers' first start to their last end, the given chips at once.
        const auto run = [&](const std::vector<size_t> &on) {
            TtDramBenchConfig config{};
            config.nonce = uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u;
            config.coord = pcie_tile_coord;
            config.bytes = uint32_t(read);
            config.piece = piece;
            config.stride = piece;
            config.depth = depth;
            const auto mark = [&](size_t chip, uint32_t r) {
                std::array<uint32_t, 16> words;
                for (uint32_t i = 0; i < words.size(); ++i) {
                    words[i] = config.nonce ^ uint32_t(shared ? 0u : chip) << 24 ^ r << 8 ^ i;
                }
                return words;
            };
            for (const size_t chip : on) {
                for (uint32_t r = 0; r < readers; ++r) {
                    const uint32_t coord = workers[chip][r].coord;
                    const auto words = mark(chip, r);
                    const size_t at = (shared ? 0u : chip) * readers + r;
                    std::memcpy(buffers[at] + read - piece, words.data(), sizeof(words));
                    write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr), all_riscv_reset_bits);
                    write_brisc_image(api, open_tile_l1(api, chip, coord, 0), dram_bench_program,
                                      sizeof(dram_bench_program));
                    const TtDramBenchResult zero{};
                    api.pci_mem_wr_bytes(eth_scratch_addr(chip, TT_DRAM_BENCH_RESULT_ADDR), &zero, sizeof(zero));
                    const uint64_t from = dma[at];
                    config.addr = uint32_t(from);
                    config.addr_mid = uint32_t(from >> 32);
                    api.pci_mem_wr_bytes(eth_scratch_addr(chip, TT_DRAM_BENCH_CONFIG_ADDR), &config, sizeof(config));
                    read_u32(api, eth_scratch_addr(chip, TT_DRAM_BENCH_CONFIG_ADDR));
                    write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr),
                              all_riscv_reset_bits & ~brisc_soft_reset_bit);
                }
            }
            const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
            for (const size_t chip : on) {
                const uint32_t start = wall_clock_at(api, chip, workers[chip][0].coord, mhz, at);
                for (uint32_t r = 0; r < readers; ++r) {
                    write_u32(api,
                              open_tile_l1(api, chip, workers[chip][r].coord,
                                           TT_DRAM_BENCH_CONFIG_ADDR + offsetof(TtDramBenchConfig, start)),
                              start);
                }
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            std::vector<double> gbps;
            for (const size_t chip : on) {
                uint32_t first_start = 0, last_end = 0;
                for (uint32_t r = 0; r < readers; ++r) {
                    const uint32_t coord = workers[chip][r].coord;
                    TtDramBenchResult result{};
                    if (!poll_result(api, chip, coord, TT_DRAM_BENCH_RESULT_ADDR, config.nonce, result, deadline)) {
                        throw std::runtime_error("host-read-bench: " + worker_name(chip, coord) + " did not finish");
                    }
                    write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr), all_riscv_reset_bits);
                    std::array<uint32_t, 16> landed;
                    const uint32_t last_slot = uint32_t((read / piece - 1u) % depth);
                    api.pci_mem_rd_bytes(open_tile_l1(api, chip, coord, TT_DRAM_BENCH_RING_ADDR + last_slot * piece),
                                         landed.data(), uint32_t(sizeof(landed)));
                    if (landed != mark(chip, r)) {
                        throw std::runtime_error("host-read-bench: chip " + std::to_string(chip) + " reader " +
                                                 std::to_string(r) + " did not read its last piece from the host");
                    }
                    first_start = r == 0 || int32_t(result.start - first_start) < 0 ? result.start : first_start;
                    last_end = r == 0 || int32_t(result.end - last_end) > 0 ? result.end : last_end;
                }
                gbps.push_back(double(read) * readers / (double(last_end - first_start) / mhz) / 1e3);
            }
            return gbps;
        };
        std::printf("host-read-bench: %u readers a chip, %u B pieces, depth %u, %.1f MB a chip; Tensix wall clock "
                    "%.1f MHz\n",
                    readers, piece, depth, double(read * readers) / 1e6, mhz);
        for (size_t chip = 0; chip < chips; ++chip) {
            std::printf("chip %2zu alone: %.2f GB/s\n", chip, run({chip}).front());
        }
        std::vector<size_t> all(chips);
        std::iota(all.begin(), all.end(), size_t(0));
        std::vector<double> together = run(all);
        const double sum = std::accumulate(together.begin(), together.end(), 0.0);
        std::string each_chip;
        for (size_t chip = 0; chip < chips; ++chip) {
            char word[32];
            std::snprintf(word, sizeof(word), " %zu:%.2f", chip, together[chip]);
            each_chip += word;
        }
        std::printf("every chip at once: %.1f GB/s summed;%s\n", sum, each_chip.c_str());
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_mcast_stress_bench(const TtMcastStressOptions &o) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    try {
        std::vector<std::vector<TensixWorker>> workers;
        for (size_t chip = 0; chip < runtime.chip_count; ++chip) {
            workers.push_back(chip_workers(api, chip));
        }
        const double mhz = tile_clock_mhz(api, 0, workers[0].front().coord);
        for (uint32_t r = 0; r < o.runs; ++r) {
            std::string report;
            const auto stalls = run_mcast_stress(api, workers, mhz, o, report);
            if (!stalls.empty()) {
                throw std::runtime_error("mcast stress run " + std::to_string(r) + ": " +
                                         std::to_string(stalls.size()) + " worker(s) stalled:" + report);
            }
            std::printf("run %u: %u s, %s\n", r, o.seconds, report.c_str());
        }
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_overlap_bench(uint32_t tokens, uint32_t repeats, uint32_t message, uint32_t slot_bytes,
                            uint32_t iterations) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        run_ep32_overlap(runtime.api, runtime.chip_count, tokens, repeats, message, slot_bytes, iterations);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_attn_bench(const std::vector<uint32_t> &positions, uint32_t users, uint32_t context, bool mixed,
                         bool window) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, 0);
        const double mhz = tile_clock_mhz(runtime.api, 0, workers.front().coord);
        for (uint32_t count : positions) {
            const uint32_t cycles =
                run_ep32_attn_probe(runtime.api, 0, workers.front().coord, count, 2026u + count, mhz);
            std::printf("attention chunk, %u positions: %u cycles, %.1f per position; the partial matches the proxy\n",
                        count, cycles, double(cycles) / count);
        }
        for (uint32_t chunks : {1u, attn_chunks}) {
            const AttnMergeProbe merge = run_ep32_attn_merge_probe(runtime.api, 0, workers, chunks, mhz);
            std::printf("attention merge, sink and %u chunk partials: %u cycles; the output matches the proxy, %.2e "
                        "from exact attention relative to its largest value\n",
                        chunks, merge.cycles, merge.relative_error);
        }
        const std::vector<uint32_t> contexts = attn_bench_contexts(users, context, mixed, window);
        const auto [shortest, longest] = std::minmax_element(contexts.begin(), contexts.end());
        char what[96];
        std::snprintf(what, sizeof(what), "%u users, contexts %u..%u", users, *shortest, *longest);
        const AttnUsers d = attn_users(contexts, {});
        const double floor_us = attn_stream_floor_us(contexts);
        const AttnRun attn =
            run_ep32_attention(runtime.api, {plan_attn_chip(0, workers, contexts, {})}, d, mhz).front();
        std::printf("attention, %s, chip 0: %.1f us, %.1f%% of the DRAM floor (%.1f us); the stream ends at %.1f us; "
                    "%zu partial and output values match the proxy; outputs within %.2e of exact attention relative "
                    "to their largest value\n",
                    what, attn.run.us, 100.0 * floor_us / attn.run.us, floor_us, attn.stream_us, attn.run.checked,
                    d.relative_error);
        std::vector<AttnChip> chips;
        for (size_t chip = 0; chip < runtime.chip_count; ++chip) {
            chips.push_back(plan_attn_chip(chip, chip_workers(runtime.api, chip), contexts, {}));
        }
        const std::vector<AttnRun> runs = run_ep32_attention(runtime.api, chips, d, mhz);
        std::vector<double> us;
        size_t checked = 0;
        for (const AttnRun &run : runs) {
            us.push_back(run.run.us);
            checked += run.run.checked;
        }
        std::sort(us.begin(), us.end());
        std::printf("attention, %s, every chip at once: per chip min %.1f median %.1f max %.1f us, slowest at %.1f%% "
                    "of the DRAM floor; %zu values match the proxy\n",
                    what, us.front(), us[us.size() / 2], us.back(), 100.0 * floor_us / us.back(), checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_owner_bench(size_t chip) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, chip);
        const double mhz = tile_clock_mhz(runtime.api, chip, workers.front().coord);
        const Ep32Run run = run_ep32_owner(runtime.api, chip, workers, mhz);
        std::printf("owner phase, 4 users (%u norm workers, %u routers, top 4): %.2f us; %zu values match the proxy\n",
                    2u * TT_EP32_NORM_SHARDS, TT_EP32_ROUTERS, run.us, run.checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_owner_combine_bench(size_t chip) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, chip);
        const double mhz = tile_clock_mhz(runtime.api, chip, workers.front().coord);
        const Ep32Run run = run_ep32_owner_combine(runtime.api, chip, workers, mhz);
        std::printf("owner combine, 4 users (%u norm workers, 4 expert outputs each onto the residual, then the norm): "
                    "%.2f us; %zu values match the proxy\n",
                    2u * TT_EP32_NORM_SHARDS, run.us, run.checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_qkv_bench(size_t chip) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, chip);
        const double mhz = tile_clock_mhz(runtime.api, chip, workers.front().coord);
        const Ep32Run run = run_ep32_qkv(runtime.api, chip, workers, mhz);
        std::printf("qkv, one KV head for 32 users (a strip and 16 users per worker: 64 q with RoPE and the high/low "
                    "split to a hub per user, 8 K with RoPE and 8 V appended in DRAM), strips in L1: %.2f us; %zu "
                    "values match the proxy\n",
                    run.us, run.checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_head_bench(size_t chip) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, chip);
        const double mhz = tile_clock_mhz(runtime.api, chip, workers.front().coord);
        const Ep32Run run = run_ep32_head(runtime.api, chip, workers, mhz);
        const double floor_us = head_floor_us();
        std::printf(
            "LM head and argmax, one chip's %u vocabulary rows for 32 users (BF16, %u readers): %.1f us, %.1f%% of the "
            "DRAM floor (%.1f us); %zu logits and every user's argmax match the proxy\n",
            head_rows, uint32_t(head_readers_per_channel * bh_dram_channels), run.us, 100.0 * floor_us / run.us,
            floor_us, run.checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_o_bench(size_t chip) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, chip);
        const double mhz = tile_clock_mhz(runtime.api, chip, workers.front().coord);
        const Ep32Run run = run_ep32_o(runtime.api, chip, workers, mhz);
        std::printf(
            "O projection, one chip's 8 heads for 32 users (the hub broadcasts the input in pairs, then %u "
            "workers take %u strips of K 512 from L1 against one block of 16 users): %.2f us; %zu values match the "
            "proxy\n",
            o_workers, TT_EP32_O_STRIPS, run.us, run.checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_token_pack_bench(size_t chip) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, chip);
        const double mhz = tile_clock_mhz(runtime.api, chip, workers.front().coord);
        const Ep32Run run = run_ep32_token_pack(runtime.api, chip, workers, mhz);
        std::printf("single-token pack on an expert's hub, 31 tokens into the halves of 2 blocks of pairs, then their "
                    "broadcast to one worker: %.2f us; %zu values match\n",
                    run.us, run.checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_compose_bench(size_t chip, uint32_t users, uint32_t context) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(runtime.api, chip);
        const double mhz = tile_clock_mhz(runtime.api, chip, workers.front().coord);
        const ComposeRun run = run_ep32_compose(runtime.api, chip, workers, users, context, mhz);
        std::printf("qkv, attention and O in one launch, %u users x %u: %.1f us, %.1f%% of the KV floor (%.1f us; "
                    "the qkv and O weights' %.1f us of DRAM load before the start) (qkv %.2f, gate %.2f, attention "
                    "%.1f, the O hub and O %.2f); %zu values match the proxy, O's of the last wave\n",
                    users, context, run.us, 100.0 * run.floor_us / run.us, run.floor_us, compose_weights_floor_us(),
                    run.qkv_us, run.gate_us, run.attention_us, run.o_us, run.checked);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

// Opens the Galaxy and runs `bench` on its ports, grid and Tensix clock; holds every ETH end if it fails.
template<typename F> void run_galaxy_grid_bench(F bench) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    std::vector<EthEnd> ends;
    try {
        const EthPorts ports = scan_eth_ports(runtime.api, runtime.chip_count);
        ends = mesh_ends(ports);
        const EthGrid grid = label_eth_grid(ports);
        const double mhz = tile_clock_mhz(runtime.api, 0, chip_workers(runtime.api, 0).front().coord);
        bench(runtime.api, ports, grid, mhz);
    } catch (const std::runtime_error &e) {
        // Once a chip reads all ones no device is touched again, the ends left as they are for the reset.
        for (size_t i = 0; !npf_reads_lost(e) && i < ends.size(); ++i) {
            hold_erisc1(runtime.api, ends[i]);
        }
        close_tt_firmware_runtime(runtime);
        throw;
    } catch (...) {
        for (const EthEnd &end : ends) {
            hold_erisc1(runtime.api, end);
        }
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void print_ep32_l1_map(bool waves) {
    print_ep32_l1_map_clashes(waves ? ep32_wave_l1 : ep32_layer_l1);
}

void run_ep32_rs8_bench(uint32_t waves) {
    run_galaxy_grid_bench([waves](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const Rs8Run run = run_ep32_rs8(api, ports, grid, mhz, waves);
        std::printf("O, RS8 and the owner phase in every 4 x 2 block over %u waves, one launch: slowest chip %.2f us "
                    "(O done %.2f, "
                    "pieces in the ETH tiles %.2f, ETH done %.2f, norm done %.2f); %zu values match the proxy\n",
                    waves, run.us, run.o_us, run.gather_us, run.eth_us, run.norm_us, run.checked);
    });
}

void run_ep32_route_bench(uint32_t waves, uint32_t hot) {
    run_galaxy_grid_bench([waves, hot](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const RouteRun run = run_ep32_route(api, ports, grid, mhz, route_gpt_oss, waves, hot);
        std::printf("routed transfer over the grid, %u waves of 4 users a chip, %zu rows of %u B%s: ETH ends done in "
                    "%.2f us, drained %.2f, floor %.2f us (busiest link's bytes); %zu words match\n",
                    waves, run.rows, route_row_bytes,
                    hot == TT_XFER_NONE ? "" : (", every first choice on chip " + std::to_string(hot)).c_str(),
                    run.eth_us, run.drain_us, run.floor_us, run.checked);
    });
}

void run_ep32_block_bench() {
    run_galaxy_grid_bench([](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const Rs8Run run = run_ep32_block(api, ports, grid, mhz);
        std::printf("qkv, attention, O, RS8 and the owner phase in every 4 x 2 block, 32 users x %u, one launch: "
                    "slowest chip %.2f us (qkv done %.2f, attention %.2f, O %.2f, pieces in the ETH tiles %.2f, ETH "
                    "%.2f, norm %.2f); %zu values match the proxy\n",
                    attn_context, run.us, run.qkv_us, run.attention_us, run.o_us, run.gather_us, run.eth_us,
                    run.norm_us, run.checked);
    });
}

void run_ep32_dispatch_bench(const Ep32MoeShape &shape) {
    run_galaxy_grid_bench([shape](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const DispatchRun run = run_ep32_dispatch(api, ports, grid, mhz, shape);
        std::printf("AG32 dispatch, the picks and the MoE on all 32 chips, one launch: slowest chip %.2f us (AG32 done "
                    "%.2f, every pair on its expert's hub %.2f); every block and map checked, the MoE on 2 "
                    "chips; %zu values match\n",
                    run.us, run.ag_us, run.pick_us, run.checked);
    });
}

void print_ep32_size_run(const CombineRun &run, const char *what) {
    std::printf("sized all-to-all over the grid (the %s's transport), %llu rows of %u B from a random top 4: "
                "lists built in %.2f us, then from a common go the slowest chip's ETH ends done in %.2f us (lists "
                "and own pieces written and ends started %.2f), floor %.2f us (busiest link's payload); %zu words "
                "match\n",
                what, (unsigned long long)run.rows, combine_row_bytes, run.build_us, run.us, run.post_us, run.floor_us,
                run.checked);
}

void run_ep32_combine_bench() {
    run_galaxy_grid_bench([](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        print_ep32_size_run(run_ep32_combine(api, ports, grid, mhz, false), "combine");
    });
}

void run_ep32_sized_dispatch_bench() {
    run_galaxy_grid_bench([](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        print_ep32_size_run(run_ep32_combine(api, ports, grid, mhz, true), "dispatch");
    });
}

void run_ep32_sized_dispatch_moe_bench(const Ep32MoeShape &shape, uint32_t hot, uint32_t waves, bool routed) {
    run_galaxy_grid_bench([=](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const DispatchRun run = routed ? run_ep32_routed_dispatch(api, ports, grid, mhz, shape, hot, waves)
                                       : run_ep32_sized_dispatch(api, ports, grid, mhz, shape, hot, waves);
        std::printf("%s dispatch over %u wave(s) and the MoE on all 32 chips, single tokens, one launch: from the "
                    "%s, slowest chip %.2f us (transport %.2f, placed %.2f); %zu values match\n",
                    routed ? "routed" : "sized", waves, routed ? "start (the host producing)" : "go", run.us, run.ag_us,
                    run.pick_us, run.checked);
    });
}

void run_ep32_wave_layer_bench(const Ep32MoeShape &shape, uint32_t waves, bool qkv, uint32_t layers, uint32_t steps,
                               uint32_t timeline) {
    run_galaxy_grid_bench([=](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const WaveRun run = run_ep32_wave_layer(api, ports, grid, mhz, shape, waves, qkv, layers, steps, timeline);
        std::printf(
            "%s over %u waves, %u step(s) of %u layer(s) on all 32 chips, one launch: slowest chip %.2f us (the "
            "last layer's RS8 done %.2f, routed dispatch %.2f, routed combine %.2f, spread %.2f, AG8 %.2f, "
            "head's all-gather %.2f; %u expert rounds past the first, at most %u pairs an expert); %zu values match "
            "the proxy\n",
            qkv ? "The embedding to the head" : "O to AG8", waves, steps, layers, run.us, run.rs8_us, run.dispatch_us,
            run.combine_us, run.spread_us, run.ag8_us, run.head_us, run.spills.rounds, run.spills.most_pairs,
            run.checked);
        if (!run.timeline.empty()) {
            std::printf("%s\n", run.timeline.c_str());
        }
    });
}

void run_ep32_moe_combine_bench(const Ep32MoeShape &shape, bool routed) {
    run_galaxy_grid_bench([shape, routed](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const MoeCombineRun run = routed ? run_ep32_routed_combine(api, ports, grid, mhz, shape)
                                         : run_ep32_moe_combine(api, ports, grid, mhz, shape);
        std::printf(
            "the MoE and the %scombine on all 32 chips, one launch: slowest chip %.2f us (MoE done %.2f, ETH done "
            "%.2f, spread done %.2f); %zu values of %zu owners match the proxy\n",
            routed ? "routed " : "", run.us, run.moe_us, run.eth_us, run.spread_us, run.checked,
            moe_combine_checked_owners);
    });
}

void run_ep32_moe_layer_bench(const Ep32MoeShape &shape, uint32_t trace, uint32_t repeats, bool routed) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const MoeCombineRun run = routed ? run_ep32_routed_layer(api, ports, grid, mhz, shape, repeats)
                                         : run_ep32_layer(api, ports, grid, mhz, shape, trace, repeats);
        const std::string launches =
            repeats == 1u ? "one launch" : std::to_string(repeats) + " launches (one owner checked each), the slowest";
        std::printf(
            "the owner phase, %sdispatch, MoE and combine on all 32 chips, %s: slowest chip %.2f us (dispatch done "
            "%.2f, placed %.2f, MoE %.2f, combine ETH %.2f, spread %.2f); %zu values match the proxy\n",
            routed ? "routed " : "", launches.c_str(), run.us, run.ag_us, run.pick_us, run.moe_us, run.eth_us,
            run.spread_us, run.checked);
    });
}

// A launch's time against its floor and the last layer's phases from the start (LayerRun).
std::string layer_run_text(const LayerRun &run) {
    std::array<char, 1024> text;
    std::snprintf(text.data(), text.size(),
                  "slowest chip %.2f us, %.1f%% of the DRAM floor (%.2f us), %.1f%% with the layers' loads (%.2f us "
                  "more); the last layer's phases from the start (qkv done %.2f, attention %.2f, O %.2f, RS8 ETH %.2f, "
                  "routers %.2f, dispatch go %.2f, AG32 %.2f, picks %.2f, MoE %.2f, combine ETH %.2f, spread %.2f, "
                  "norm %.2f, AG8 go %.2f, AG8 ETH %.2f, next qkv input or head input %.2f, head %.2f, tokens %.2f); "
                  "the device's experts ran %u rounds past their first, at most %u pairs an expert",
                  run.moe.us, 100.0 * run.floor_us / run.moe.us, run.floor_us,
                  100.0 * (run.floor_us + run.loads_us) / run.moe.us, run.loads_us, run.block.qkv_us,
                  run.block.attention_us, run.block.o_us, run.block.eth_us, run.router_us, run.go_us, run.moe.ag_us,
                  run.moe.pick_us, run.moe.moe_us, run.moe.eth_us, run.moe.spread_us, run.norm_us, run.ag8_go_us,
                  run.ag8_us, run.qkv_in_us, run.head_us, run.tokens_us, run.rounds, run.most_pairs);
    return text.data();
}

void run_ep32_layer_bench(const Ep32MoeShape &shape, uint32_t trace, uint32_t layers, bool alternating, bool head,
                          bool embed, uint32_t steps, uint32_t hot) {
    if (hot != TT_EP32_NO_EXPERT && hot >= TT_EP32_EXPERTS) {
        throw std::runtime_error("layer bench: --hot takes an expert below " + std::to_string(TT_EP32_EXPERTS));
    }
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const LayerRun run = run_ep32_decoder_layers(api, ports, grid, mhz, shape, trace, layers, alternating, head,
                                                     embed, steps, steps, bench_source(ports.size(), steps, hot));
        std::printf("%u step(s) of %u decoder layer(s) on all 32 chips, 32 users of up to %u positions per block, one "
                    "launch: %s; %zu values match the proxy, ring 0's routing alone spilling %zu experts\n",
                    steps, layers, attn_context, layer_run_text(run).c_str(), run.checked, run.spills);
    });
}

void run_ep32_generate(const char *requant_path, const GgufFile &file, const Tokenizer &tokenizer,
                       const std::vector<std::vector<int32_t>> &prompts, const Ep32MoeShape &shape, uint32_t layers,
                       uint32_t steps, uint32_t checked, uint32_t cpu_users) {
    // User g of the launch, ring g / 32's user g % 32, takes prompt g % the prompts.
    const auto prompt = [&](uint32_t g) -> const std::vector<int32_t> & { return prompts[g % prompts.size()]; };
    constexpr uint32_t rings = TT_EP32_CHIPS / TT_EP32_TP;
    std::vector<std::vector<uint32_t>> tokens(rings);
    std::vector<std::vector<std::vector<uint32_t>>> forced(
        rings, std::vector(steps, std::vector<uint32_t>(qkv_users, TT_EP32_NO_TOKEN)));
    for (uint32_t g = 0; g < rings * qkv_users; ++g) {
        const uint32_t ring = g / qkv_users, u = g % qkv_users;
        if (prompt(g).empty()) {
            throw std::runtime_error("ep32-generate: prompt " + std::to_string(g % prompts.size()) + " is empty");
        }
        tokens[ring].push_back(uint32_t(prompt(g)[0]));
        for (uint32_t s = 0; s + 1u < prompt(g).size() && s < steps; ++s) {
            forced[ring][s][u] = uint32_t(prompt(g)[s + 1u]);
        }
    }
    const TtqFile ttq(requant_path);
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        std::vector<uint32_t> chip_tp;
        for (size_t chip = 0; chip < ports.size(); ++chip) {
            chip_tp.push_back(rs8_tp_index(grid, chip));
        }
        Ep32Source source = model_source(ttq, layers, chip_tp, tokens, std::vector<uint32_t>(qkv_users, 0u));
        source.forced = forced;
        const LayerRun run = run_ep32_decoder_layers(api, ports, grid, mhz, shape, 0xFFFFFFFFu, layers, true, true,
                                                     true, steps, checked, source);
        std::printf("%u step(s) of gpt-oss-120b's %u layer(s) and head on all 32 chips, one launch: %s; %zu values of "
                    "the first %zu steps match the proxy, ring 0's routing alone spilling %zu experts\n",
                    steps, layers, layer_run_text(run).c_str(), run.checked, run.tokens.size(), run.spills);
        std::array<char, 256> text;
        const auto token_text = [&](uint32_t token) {
            return std::string(text.data(), tokenizer.decode_to(int32_t(token), text.data(), text.size(), true));
        };
        // Each user's prompt as the launch took it, then its generated tokens, the device's.
        for (uint32_t g = 0; g < rings * qkv_users; ++g) {
            const uint32_t ring = g / qkv_users, u = g % qkv_users;
            std::string line = token_text(tokens[ring][u]);
            for (uint32_t s = 0; s < steps; ++s) {
                line += (s + 1u == prompt(g).size() ? "|" : "") + token_text(run.log[ring][s][u]);
            }
            std::printf("user %3u: %s\n", g, line.c_str());
        }
        // The CPU path's greedy tokens after ring 0's users' prompts, which the device's track up to CPU drift.
        for (uint32_t u = 0; u < cpu_users && u < qkv_users && layers == ttq.layer_count(); ++u) {
            GptOssModel model(file, steps + 1u);
            int32_t token = prompt(u)[0];
            uint32_t generated = 0, same = 0;
            std::string line;
            for (uint32_t s = 0; s < steps; ++s) {
                const int32_t next = model.greedy(model.forward(token, s));
                token = s + 1u < prompt(u).size() ? prompt(u)[s + 1u] : next;
                if (s + 1u >= prompt(u).size()) {
                    same += uint32_t(next) == run.log[0][s][u] && same == generated ? 1u : 0u;
                    ++generated;
                    line += token_text(uint32_t(next));
                }
            }
            std::printf("user %2u, CPU path: %s (the device's first %u of %u generated tokens match)\n", u,
                        line.c_str(), same, generated);
        }
    });
}

// `bench` on the Galaxy's chip `chip`.
static void run_galaxy_chip_bench(size_t chip, const std::function<void(TtSimApi &, size_t)> &bench) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        bench(runtime.api, chip);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_dsv41_matmul_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        dsv41_shared_bench(api, c);
        dsv41_spans_bench(api, c);
        dsv41_matmul_bench(api, c);
    });
}

void run_dsv41_xslice_bench(size_t chip) {
    dsv41_launch_lowlat(true);
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        dsv41_xslice_down_bench(api, c);
        dsv41_xslice_bench(api, c);
    });
}

void run_dsv41_xslice_engine_bench(size_t chip, const std::string &shares, uint32_t slot) {
    dsv41_launch_lowlat(true);
    const Dsv41SlotStrips strips =
        shares.empty() ? Dsv41SlotStrips(dsv41_synthetic_slot_strips) : dsv41_share_slot_strips(shares);
    if (!shares.empty()) {
        dsv41_xslice_recut_check(strips, slot);
    }
    run_galaxy_chip_bench(chip, [&](TtSimApi &api, size_t c) {
        dsv41_clear_resident(api, c);
        dsv41_xslice_engine_bench(api, c, strips, slot);
    });
}

void run_dsv41_prefill_unit_bench(size_t chip) {
    run_galaxy_chip_bench(chip, dsv41_pf_unit_leaf_bench);
}

void run_npf_unit_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        npf_unit_bench(api, c);
        npf_chain_bench(api, c);
    });
}

void run_npf_router_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { npf_router_bench(api, c, 256u); });
}

void run_npf_site_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        npf_site_bench(api, c, 64u, false, 64u);
        npf_site_bench(api, c, 64u, true, 64u);
        // A stage in place: a batch's rows over four tiles, then a grain a tile.
        npf_site_bench(api, c, 64u, false, 8u);
        npf_site_bench(api, c, 64u, true, TT_NPF_SITE_GRAIN);
    });
}

// One tile from DRAM, then a chain of three with a unit each.
void run_npf_q_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        npf_q_bench(api, c, 1u, 2u, false);
        npf_q_bench(api, c, 3u, 1u, false);
        npf_q_bench(api, c, 2u, 1u, true);
    });
}

void run_npf_o_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        npf_o_bench(api, c);
        npf_wkv_bench(api, c);
    });
}

void run_npf_hop_bench(size_t chip) {
    run_galaxy_chip_bench(chip, npf_hop_bench);
}

// Module 0's first table chips.
void run_npf_tables_bench(size_t chips) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        npf_tables_bench(api, ports, grid, 0u, uint32_t(chips), 1024u, 4u);
    });
}

void set_npf_streams(uint32_t rows, uint32_t stream_passes, uint32_t behind, uint32_t wkv_lanes) {
    npf_bench_streams(rows, stream_passes, behind, wkv_lanes);
}

void run_npf_pipe_bench(uint32_t layers, bool tail, uint32_t rows, uint32_t passes, const std::string &shares,
                        uint32_t prompts, uint32_t wkv, uint32_t wkv_chain, uint32_t source_core, uint32_t scan,
                        uint32_t scan_chip) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        if (shares.empty()) {
            NpfPipeSplit split;
            split.wkv = wkv;
            split.wkv_chain = wkv_chain;
            split.source_core = source_core;
            split.scan = scan;
            split.scan_chip = scan_chip;
            npf_pipe_bench(api, ports, grid, layers, tail, rows, passes, {}, nullptr, prompts, nullptr, false, split);
            return;
        }
        npf_real_pipe_bench(api, ports, grid, shares, layers, tail, rows, passes);
    });
}

void run_npf_agentx_bench(uint32_t users, uint32_t context, uint32_t tail, uint32_t rows, uint32_t host_lines,
                          uint32_t host_way, uint32_t gap_every, uint32_t gap_ms, const std::string &shares) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        const NpfPostHost host{gap_every, gap_ms, host_lines, host_way};
        if (!shares.empty()) {
            npf_real_agentx_bench(api, ports, grid, shares, users, context, tail, rows, host);
            return;
        }
        npf_agentx_bench(api, ports, grid, users, context, tail, rows, host);
    });
}

void run_npf_compose_bench(size_t layers, size_t repeats, size_t long_passes, size_t gap_ms) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        if (long_passes != 0u) {
            npf_compose_long_bench(api, ports, grid, uint32_t(layers), uint32_t(long_passes), uint32_t(gap_ms));
            return;
        }
        npf_compose_bench(api, ports, grid, uint32_t(layers), uint32_t(repeats));
    });
}

void run_npf_rows_bench(size_t chip) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &, double mhz) {
        npf_rows_bench(api, ports, mhz, chip, 2048u);
    });
}

void run_npf_cast_bench(uint32_t rows, uint32_t senders) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        npf_cast_bench(api, ports, grid, mhz, rows, senders);
    });
}

void run_npf_inplace_bench(const NpfInplaceRun &asked) {
    if (asked.copy_slots > TT_NPF_EXPERT_COPY_SLOTS) {
        throw std::runtime_error("npf in place: --copy-slots " + std::to_string(asked.copy_slots) + " passes the " +
                                 std::to_string(TT_NPF_EXPERT_COPY_SLOTS) +
                                 " a chip's map holds a layer past its own experts");
    }
    // A held state's parts as a turn begun from it finds them laid, held to that before the Galaxy is opened.
    const auto laid_of = [&](const std::string &directory) {
        return npf_inplace_lay_request(asked, npf_inplace_held_read(directory), directory);
    };
    // A turn begun from a held state, or from its kept end at held_end: its ids go on from the state's there and its
    // chunks are from that end's floor.
    const auto begun_of = [&](const std::string &directory) {
        return asked.held_end ? npf_inplace_held_end(directory, asked.held_end) : npf_inplace_held_read(directory);
    };
    const std::optional<NpfInplaceHeld> begun =
        asked.state_held.empty() ? std::nullopt : std::optional(begun_of(asked.state_held));
    const std::optional<NpfInplaceParts> held =
        begun ? std::optional(npf_inplace_lay_request(asked, *begun, asked.state_held)) : std::nullopt;
    if (held && asked.start) {
        throw std::runtime_error("npf in place: a run's start is its held state's (--state-held)");
    }
    NpfInplaceRun run = asked;
    if (held) {
        npf_inplace_held_continued(begun->state, asked.ids);
        run.start = npf_start_floor(held->end);
        run.pull = npf_lay_pull_asked();
    }
    // A run whose state is read out is held to a state's form before the Galaxy is opened; a packed run's are its
    // requests', each read from its own homes after the run (npf_inplace_packed_out).
    const bool packed = !run.pack.empty();
    if (packed &&
        (held || !run.state_lay.empty() || run.ids.empty() || (!run.state_out.empty() && !npf_real_cached(run)))) {
        throw std::runtime_error("npf in place: a packed run is on an ids file's requests, from no held state of the "
                                 "run's own, lays no state after it, and its states are of the encoder's whole from "
                                 "layer 0");
    }
    // A packed run's turns (NpfInplacePack's held): each request's held state read and held to its request's ids
    // before the Galaxy is opened, its chunk from that state's end's floor, the run's lists pulled where asked.
    std::vector<std::optional<NpfInplaceParts>> packed_held(run.pack.size());
    size_t packed_bytes = 0;
    for (size_t n = 0; n < run.pack.size(); ++n) {
        NpfInplacePack &pack = run.pack[n];
        if (pack.held.empty()) {
            continue;
        }
        const NpfInplaceHeld begun_n =
            pack.held_end ? npf_inplace_held_end(pack.held, pack.held_end) : npf_inplace_held_read(pack.held);
        npf_inplace_held_continued(begun_n.state, run.ids, pack.request);
        packed_held[n] = npf_inplace_lay_request(run, begun_n, pack.held);
        pack.start = npf_start_floor(packed_held[n]->end);
        run.pull = npf_lay_pull_asked();
        packed_bytes +=
            npf_pull_stage_bytes(npf_inplace_state_sources({0u}, run.layers, run.rows, 0u), packed_held[n]->end);
    }
    const bool packed_laid = std::ranges::any_of(packed_held, [](const auto &of) { return of.has_value(); });
    const std::optional<NpfInplaceRequest> state =
        run.state_out.empty() || packed ? std::nullopt : std::optional(npf_inplace_state_request(run));
    const std::optional<NpfInplaceParts> lay =
        run.state_lay.empty() ? std::nullopt : std::optional(laid_of(run.state_lay));
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        if (run.shares.empty()) {
            npf_inplace_bench(api, ports, grid, mhz, run);
            return;
        }
        // A turn's lists pulled by its chips are staged in buffers a state's lists fit.
        // A packed run's stage holds its turns' lists together.
        NpfPullStage stage;
        if (run.pull && !packed) {
            const std::vector<uint32_t> home_chips = npf_inplace_home_chips(grid, run.chips, run.homes);
            const std::vector<NpfInplaceSource> sources =
                npf_inplace_state_sources(home_chips, run.layers, run.rows, 0u);
            npf_pull_stage_open(stage, npf_pull_stage_bytes(sources, held->end));
        }
        if (run.pull && packed) {
            npf_pull_stage_open(stage, packed_bytes);
        }
        const std::function<void(uint32_t)> before =
            held          ? std::function<void(uint32_t)>([&](uint32_t) {
                npf_inplace_state_lay(api, grid, run, *held, run.state_held, run.pull ? &stage : nullptr);
            })
            : packed_laid ? std::function<void(uint32_t)>([&](uint32_t) {
                  npf_inplace_packed_lay(api, grid, run, packed_held, run.pull ? &stage : nullptr);
              })
                          : nullptr;
        npf_real_inplace_bench(api, ports, grid, mhz, run, npf_inplace_run_chunks, before);
        if (run.pull && !packed) {
            npf_inplace_pulled_check(api, grid, run, *held);
        }
        if (npf_real_cached(run) && !packed) {
            npf_inplace_cache_cast_check(api, grid, run);
        }
        if (packed) {
            npf_inplace_packed_out(api, grid, run,
                                   run.pull ? packed_held : std::vector<std::optional<NpfInplaceParts>>());
        }
        if (state) {
            npf_inplace_state_out(api, grid, run, *state,
                                  run.posted ? npf_inplace_run_chunks : run.passes / run.layers);
        }
        if (lay) {
            npf_inplace_state_lay(api, grid, run, *lay, run.state_lay);
        }
    });
}

bool run_npf_inplace_state_against(const std::string &reference, const std::string &state) {
    return npf_inplace_state_same(reference, state);
}

void run_npf_inplace_mix_check(const std::string &shares, uint32_t layer) {
    npf_inplace_mix_check(shares, layer);
}

void run_npf_inplace_host_state(const std::string &shares, const std::string &ids, uint32_t end,
                                const std::string &directory, uint32_t layers, bool counted, const std::string &spans) {
    npf_host_state(shares, ids, end, directory, layers, counted, spans);
}

void run_npf_inplace_map(uint32_t layers) {
    npf_inplace_map_print(layers);
}

// A 95K context's entries at ratio 2.
// Module 1's second table chip.
void run_npf_lookup_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { npf_lookup_bench(api, c, 1u, 6u, 100u); });
}

void run_npf_scan_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { npf_scan_bench(api, c, 47500u); });
}

void run_npf_embed_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { npf_embed_bench(api, c, 1024u); });
}

// Ratio 2, the sources', then ratio 1, layer 20's.
void run_npf_compress_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        npf_compress_bench(api, c, 256u, 2u);
        npf_compress_bench(api, c, 256u, 1u);
    });
}

// Two tiles, the second's rows past the window's wrap; then a reuse layer's rows eight a tile, a stage in place.
void run_npf_core_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        npf_core_bench(api, c, 256u, false, 2u * TT_NPF_UNIT_ROWS);
        npf_core_bench(api, c, 256u, true, 2u * TT_NPF_UNIT_ROWS);
        npf_core_bench(api, c, 256u, true, 8u);
    });
}

// More rows than a block of the mix tile's, and not whole chunks of mixes.
void run_npf_mix_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { npf_mix_bench(api, c, 544u); });
}

// `tiles` 0 is the bench's own: one tile, then 12 and 24.
void run_npf_sum_bench(size_t chip, uint32_t tiles, uint32_t rows) {
    run_galaxy_chip_bench(chip, [&](TtSimApi &api, size_t c) {
        for (uint32_t count : tiles ? std::vector<uint32_t>{tiles} : std::vector<uint32_t>{1u, 12u, 24u}) {
            npf_sum_bench(api, c, count, rows);
        }
    });
}

void run_npf_layer_bench(size_t chip, uint32_t rows, uint32_t passes, uint32_t sites, uint32_t mixers,
                         const std::array<uint32_t, 4> &attention, uint32_t chain_tiles, bool selected,
                         uint32_t prompts, bool source, uint32_t scan, bool tokens, uint32_t wkv, bool inplace,
                         uint32_t unit_parts) {
    run_galaxy_chip_bench(chip, [&](TtSimApi &api, size_t c) {
        NpfLayerEnds ends;
        ends.tokens = tokens;
        ends.wkv = wkv;
        ends.inplace = inplace;
        if (inplace) {
            npf_bench_inplace(1u, rows);
        }
        ends.unit_parts = unit_parts;
        npf_layer_bench(api, c, rows, passes, sites, mixers, attention, chain_tiles, selected, prompts, source, scan,
                        ends);
    });
}

void run_npf_tower_bench(const std::string &weights, const std::string &reference) {
    npf_tower_bench(nullptr, 0u, weights, reference, TT_TOWER_BLOCKS);
}

void run_npf_tower_device_bench(size_t chip, const std::string &weights, const std::string &reference,
                                uint32_t blocks) {
    run_galaxy_chip_bench(chip, [&](TtSimApi &api, size_t c) { npf_tower_bench(&api, c, weights, reference, blocks); });
}

void run_npf_real_dump_bench(size_t chip, const std::string &shares, const std::string &dump, uint32_t layer) {
    run_galaxy_chip_bench(chip, [&](TtSimApi &api, size_t c) { npf_real_dump_bench(api, c, shares, dump, layer); });
}

void run_npf_real_prompt_bench(const std::string &shares, const std::string &dump, uint32_t layers) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        npf_real_prompt_bench(api, ports, grid, shares, dump, layers);
    });
}

void run_npf_replay_bench(const std::string &shares, const std::string &ids, uint32_t requests, uint32_t rows,
                          uint32_t margin, bool again, uint32_t scan_chip, uint32_t places, uint32_t checked,
                          uint32_t lag, bool tables_ahead, bool random_layers, uint32_t kept, uint32_t copies,
                          uint64_t host, uint32_t gap, uint64_t pool, uint32_t flight, uint32_t images,
                          const std::string &state_out) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        npf_replay_bench(api, ports, grid, shares, ids, requests, rows, margin, again, scan_chip, places, checked, lag,
                         tables_ahead, random_layers, kept, copies, host, gap, pool, flight, images, state_out);
    });
}

void run_npf_live_bench(const std::string &shares, const std::string &ids, uint32_t requests, uint32_t every_ms,
                        uint32_t passes, uint32_t rows, uint32_t margin, uint32_t scan_chip, uint32_t places,
                        uint32_t kept, uint64_t pool, uint32_t flight, const std::string &state_out) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        npf_live_bench(api, ports, grid, shares, ids, requests, every_ms, passes, rows, margin, scan_chip, places, kept,
                       pool, flight, state_out);
    });
}

static void npf_serve_on_galaxy(const std::function<void(TtSimApi &, const EthPorts &, const EthGrid &)> &run) {
    run_galaxy_grid_bench(
        [&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) { run(api, ports, grid); });
}

void run_npf_trace_bench(const std::string &shares, const std::string &ids, uint32_t request, uint32_t other,
                         uint32_t rows, uint32_t passes, uint32_t scan_chip) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        npf_trace_bench(api, ports, grid, shares, ids, request, other, rows, passes, scan_chip);
    });
}

void run_npf_real_attn_check(const std::string &shares, uint32_t layer) {
    npf_real_attn_check(shares, layer);
}

void run_npf_real_layer_bench(size_t chip, const std::string &shares, uint32_t layer, uint32_t rows, uint32_t passes,
                              bool attends) {
    run_galaxy_chip_bench(
        chip, [&](TtSimApi &api, size_t c) { npf_real_layer_bench(api, c, shares, layer, rows, passes, attends); });
}

void run_npf_stage_bench(size_t chip, uint32_t rows, uint32_t passes, uint32_t chain_units, bool drop, bool planned) {
    run_galaxy_chip_bench(
        chip, [&](TtSimApi &api, size_t c) { npf_stage_bench(api, c, rows, passes, chain_units, drop, planned); });
}

void run_dsv41_attn_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        dsv41_attn_bench(api, c);
        dsv41_merge_bench(api, c);
        dsv41_kv_bench(api, c);
        dsv41_gather_bench(api, c);
        dsv41_q_bench(api, c);
        dsv41_q_repack_bench(api, c);
        dsv41_q_pack_bench(api, c);
        dsv41_o_repack_bench(api, c);
        dsv41_ring_write_bench(api, c);
    });
}

void run_dsv41_kth_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { dsv41_kth_bench(api, c); });
}

void run_dsv41_index_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        dsv41_compress_bench(api, c);
        dsv41_scan_bench(api, c);
    });
}

void run_dsv41_sfpu_gap(size_t chip, const Dsv41SfpuGapSweep &sweep) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        for (uint32_t w = 0; w < sweep.workers; ++w) {
            dsv41_sfpu_gap_sweep(runtime.api, chip, sweep.worker + w, sweep);
        }
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_dsv41_tile_test(Dsv41TileTestCase test_case) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    size_t failed = 0;
    try {
        if (test_case == Dsv41TileTestCase::Float) {
            failed = dsv41_tile_test_float(runtime.api, runtime.chip_count);
        } else if (test_case == Dsv41TileTestCase::Dots) {
            failed = dsv41_tile_test_dots(runtime.api, runtime.chip_count);
        } else {
            failed = dsv41_tile_test(runtime.api, runtime.chip_count);
        }
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
    if (failed) {
        throw std::runtime_error("dsv41 tile test: " + std::to_string(failed) + " worker tiles fail");
    }
}

void run_dsv41_mhc_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) {
        dsv41_mhc_bench(api, c);
        dsv41_mhc_dots_bench(api, c);
        dsv41_mhc_mix_bench(api, c);
        dsv41_hc_dots_bench(api, c);
        dsv41_router_bench(api, c);
        dsv41_router_score_bench(api, c);
        dsv41_router_top6_bench(api, c);
        dsv41_router_reduce_bench(api, c);
        dsv41_hc_row_dots_bench(api, c);
        dsv41_cast_bench(api, c);
        dsv41_engram_hash_bench(api, c);
        dsv41_engram_gate_bench(api, c);
    });
}

void run_dsv41_head_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { dsv41_logits_bench(api, c); });
}

void run_dsv41_sample_bench(size_t chip) {
    run_galaxy_chip_bench(chip, [](TtSimApi &api, size_t c) { dsv41_sample_bench(api, c); });
}

void run_dsv41_head_test() {
    dsv41_head_test();
}

void run_dsv41_engram_bench(bool refill) {
    run_galaxy_grid_bench([=](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        dsv41_engram_bench(api, ports, grid, refill);
    });
}

void run_dsv41_route_bench(uint32_t users, uint32_t waves, uint32_t row_bytes) {
    run_galaxy_grid_bench([=](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        for (const RouteCast cast : {RouteCast::expert, RouteCast::chip, RouteCast::tree}) {
            const RouteShape shape{row_bytes, users, TT_DSV41_TOP_K, TT_DSV41_CHIP_EXPERTS, cast};
            const RouteRun run = run_ep32_route(api, ports, grid, mhz, shape, waves, TT_XFER_NONE);
            std::printf("dsv41 dispatch over the grid, %u waves of %u users a chip, %zu rows of %u B (%s): ETH ends "
                        "done in %.2f us, drained %.2f; floors %.2f us (busiest link) and %.2f us (busiest cut); %zu "
                        "words match\n",
                        waves, users, run.rows, shape.row_bytes,
                        cast == RouteCast::tree   ? "a tree a first hop"
                        : cast == RouteCast::chip ? "a row a chip"
                                                  : "a row an expert",
                        run.eth_us, run.drain_us, run.floor_us, run.cut_us, run.checked);
        }
    });
}

void run_pump_bench(uint32_t rows, uint32_t slots, uint32_t row_bytes, uint32_t line, uint32_t ring, uint32_t users,
                    PumpCast cast, uint32_t ag8, uint32_t group_users, uint32_t gap_ns) {
    run_galaxy_grid_bench([=](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        const PumpShape shape{rows, slots, row_bytes, line, ring, users, cast, ag8, group_users, gap_ns};
        PumpRun run = run_pump(api, ports, grid, mhz, shape);
        std::vector<double> rates;
        for (size_t i = 0; i < run.stream_us.size(); ++i) {
            rates.push_back(double(run.stream_pieces[i]) * (row_bytes + TT_XFER_TAIL_BYTES) / run.stream_us[i] / 1e3);
        }
        std::sort(rates.begin(), rates.end());
        if (rates.empty()) {
            rates.push_back(0.0);
        }
        std::sort(run.first_us.begin(), run.first_us.end());
        if (run.first_us.empty()) {
            run.first_us.push_back(0.0);
        }
        if (cast == PumpCast::combine) {
            std::printf("pump combine: %u users a chip, a BF16 row a (user, expert) as two pieces of %u B, %u slots: "
                        "%zu pieces",
                        users, row_bytes, slots, run.rows);
        } else if (cast == PumpCast::block_a2a || cast == PumpCast::block_grid) {
            std::printf("pump block all-to-all on the %s routes: %u rows of %u B from each chip to each other chip of "
                        "its block, %u slots: %zu rows",
                        cast == PumpCast::block_a2a ? "block's" : "grid's", users, row_bytes, slots, run.rows);
        } else if (cast == PumpCast::none) {
            std::printf(
                "pump AG8: %u rows a chip of %u B to its block's 7 other chips, a row a first hop, branching on "
                "the way, %u slots: %zu rows",
                ag8, row_bytes, slots, run.rows);
        } else if (cast == PumpCast::dispatch) {
            std::printf("pump dispatch: %u users a chip, a row of %u B a (user, first hop), branching on the way, %u "
                        "slots: %zu rows",
                        users, row_bytes, slots, run.rows);
        } else {
            std::printf("pump: rows %u apart on the line and %u around the ring, %u rows a (chip, dest, lane) of %u B, "
                        "%u slots: %zu rows",
                        line, ring, rows, row_bytes, slots, run.rows);
        }
        if (ag8 && cast != PumpCast::none) {
            std::printf(" with an AG8 of %u rows a chip", ag8);
        }
        std::printf("; an end streams in at median %.2f slowest %.2f GB/s (0 for none); first pieces in from %.2f to "
                    "%.2f us; rows all landed by %.2f us; floors %.2f us (busiest link, %.0f%%) "
                    "and %.2f us (busiest cut); the busiest end's %u pieces in from %.2f to %.2f us; %zu words match\n",
                    rates[rates.size() / 2], rates.front(), run.first_us.front(), run.first_us.back(), run.landed_us,
                    run.floor_us, 100.0 * run.floor_us / run.landed_us, run.cut_us, run.busiest_pieces,
                    run.busiest_first_us, run.busiest_last_us, run.checked);
        if (ag8 && cast != PumpCast::none) {
            std::printf("the last rows landed by route set (landing chips' clocks from their starts): the cast's %.2f "
                        "us, the AG8's %.2f us\n",
                        run.set_landed_us[cast == PumpCast::block_a2a ? TT_EP32_PUMP_BLOCK : TT_EP32_PUMP_GRID],
                        run.set_landed_us[TT_EP32_PUMP_AG8]);
        }
        if (group_users) {
            std::vector<double> later(run.group_us.begin() + 1, run.group_us.end());
            std::sort(later.begin(), later.end());
            if (later.empty()) {
                later.push_back(0.0);
            }
            std::printf("groups of %u users released %.2f us apart: from release to the last row landed, group 0 %.2f "
                        "us, the others median %.2f, p90 %.2f, longest %.2f us; landings' median by hops from their "
                        "source (landing chips' clocks from their starts):",
                        group_users, gap_ns / 1e3, run.group_us.front(), later[later.size() / 2],
                        later[later.size() * 9 / 10], later.back());
            for (size_t h = 1; h < run.hop_us.size(); ++h) {
                std::vector<double> &us = run.hop_us[h];
                std::sort(us.begin(), us.end());
                if (!us.empty()) {
                    std::printf(" %zu: %.2f us", h, us[us.size() / 2]);
                }
            }
            std::printf("\n");
        }
    });
}

// The step bench's --draft-dump: draft launches on a load's slots alone, with none of the bench's own launches.
static void run_dsv41_draft_load_bench(const Dsv41StepOptions &o) {
    const bool plain = !(o.start || o.end || o.rings || o.draft || o.routes) && o.picks.empty() && o.state.empty() &&
                       o.states.empty() && !o.expert_places_any_rows && o.hold.empty();
    // Its head is the load's: the release's BF16 set on every member's share, in a launch of one step.
    const bool head = !(o.head.refill || o.head.bfp8 || o.head.alone != UINT32_MAX || o.head.steps);
    if (!o.slots || o.shares.empty() || !plain || !head) {
        throw std::runtime_error("dsv41 step: --draft-dump runs draft launches alone on a load with the drafter "
                                 "(--shares DIR --shares-layer 0 --loaded-slots PLACES), with --chips, --users, "
                                 "--user-rows, --compare-every, --flight, --boost, --pace, --stagger, --expert-places "
                                 "with the table the load was laid by, and --head with the load's --head-table");
    }
    dsv41_require_head_on(o.head);
    dsv41_step_user_rows(o.user_rows);
    dsv41_draft_load_places(o.expert_places);
    const Dsv41DraftLoadAsk ask{o.chips,
                                o.users,
                                o.flight,
                                o.boost,
                                o.pace,
                                o.stagger,
                                o.compare_every,
                                o.shares,
                                o.loaded,
                                o.draft_dump,
                                o.draft_device_dump,
                                o.draft_other_gate,
                                o.head};
    const Dsv41DraftLoadPlan plan = dsv41_draft_load_plan(ask);
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        dsv41_draft_load_bench(api, ports, grid, ask, plan);
    });
}

// What --state-forced N takes of its line, before anything is opened: a looped launch on a state with the text its
// tokens come from, N from 1 to what a launch's ring room lets its user reach (dsv41_forced_most), and no option
// whose launch lays the user again or ends its turn inside them.
static void dsv41_require_state_forced(const Dsv41StepOptions &o) {
    const uint32_t count = *o.head.state_forced, most = dsv41_forced_most(TT_DSV41_STEP_USER_ROWS);
    if ((o.state.empty() && o.states.empty()) || o.head.steps == 0u || o.text.empty()) {
        throw std::runtime_error("dsv41 step: --state-forced forces the next tokens of --text on --state's user in a "
                                 "looped launch: it runs with --state or --states, --steps and --text");
    }
    if (count == 0u) {
        throw std::runtime_error("dsv41 step: --state-forced 0 forces no token: N is 1 or more");
    }
    if (count > most) {
        throw std::runtime_error("dsv41 step: --state-forced " + std::to_string(count) + " is more than a launch "
                                 "forces, " + std::to_string(most) + " tokens: its host reads no ring and lays none "
                                 "again, and a user with a forced token ahead commits with room for 2 steps' rows of " +
                                 std::to_string(TT_DSV41_STEP_USER_ROWS) + " in its ring of " +
                                 std::to_string(TT_DSV41_RING_TOKENS) + " tokens (dsv41_ring_room, dsv41_accept_rows)");
    }
    if (o.head.steps_carry || o.head.latch) {
        throw std::runtime_error("dsv41 step: --state-forced runs without --steps-carry and --latch-limit: a "
                                 "carry-relay's launch and a continuation lay no forced token");
    }
    if (o.head.state_ask && o.head.state_ask->entry == 0u && o.head.state_ask->limit <= count) {
        throw std::runtime_error("dsv41 step: --state-limit " + std::to_string(o.head.state_ask->limit) +
                                 " ends the user's turn inside --state-forced " + std::to_string(count) +
                                 "'s tokens: a request's limit is past its forced tokens");
    }
}

// What --user-forced N takes of its line, before anything is opened: a looped launch with no state, on synthetic
// weights or a load's slots with drawn users.
static void dsv41_require_user_forced(const Dsv41StepOptions &o) {
    if (o.head.steps == 0u || (!o.shares.empty() && !o.slots) || !o.state.empty() || !o.states.empty() ||
        o.head.state_forced) {
        throw std::runtime_error("dsv41 step: --user-forced forces tokens of the bench's draw on chip 0's first user "
                                 "in a looped launch with no state: it runs with --steps, on synthetic weights or a "
                                 "load's slots (--loaded-slots), without --state, --states and --state-forced");
    }
    if (*o.head.user_forced == 0u) {
        throw std::runtime_error("dsv41 step: --user-forced 0 forces no token: N is 1 or more");
    }
    if (o.head.steps_carry || o.head.latch) {
        throw std::runtime_error("dsv41 step: --user-forced runs without --steps-carry and --latch-limit: a "
                                 "carry-relay's launch and a continuation lay no forced token");
    }
}

void run_dsv41_step_bench(const Dsv41StepOptions &o) {
    if (o.head.state_edits && o.head.steps == 0u) {
        throw std::runtime_error("dsv41 step: --state-ban, --state-force and --state-near are a looped launch's "
                                 "(--steps): a launch without a loop lays no sampling mode, so its image takes no "
                                 "row's edits");
    }
    if (o.head.state_forced) {
        dsv41_require_state_forced(o);
    }
    if (o.head.state_poison && (dsv41_step_served || (o.state.empty() && o.states.empty()) || o.head.steps != 0u)) {
        throw std::runtime_error("dsv41 step: --state-poison is the step bench's own line's, with --state or --states "
                                 "and without --steps: the slots a check launch's states' rows fill");
    }
    if (o.head.user_forced) {
        dsv41_require_user_forced(o);
    }
    if (o.head.served_ids && !dsv41_step_served) {
        throw std::runtime_error("dsv41 step: --served-ids is a served launch's alone (dsv41-serve --device): the step "
                                 "bench's own lines always hold their token ids");
    }
    if (o.head.state_stages && (dsv41_step_served || (o.state.empty() && o.states.empty()))) {
        throw std::runtime_error("dsv41 step: --state-stages is the step bench's own line's, with --state or --states: "
                                 "the stages of a state's user's first row in the check launch's chain");
    }
    if (!(o.arrive_listen.empty() && o.arrive_secret.empty() && o.arrive_limits.empty() &&
          o.arrive_waiting.empty()) &&
        !dsv41_step_served) {
        throw std::runtime_error("dsv41 step: --arrive-listen, --arrive-secret, --arrive-limits and --arrive-waiting "
                                 "are a served launch's alone (dsv41-serve --device): a state arrives at a serving "
                                 "process");
    }
    if (!o.arrive_waiting.empty() && o.arrive_listen.empty()) {
        throw std::runtime_error("dsv41 step: --arrive-waiting names rooms of the receiver --arrive-listen makes");
    }
    if (o.arrive_images && o.arrive_listen.empty()) {
        throw std::runtime_error("dsv41 step: --arrive-images is of the receiver --arrive-listen makes: a state with "
                                 "an image's rows arrives over the hand-off");
    }
    dsv41_bench_images = o.arrive_images;
    // With --steps-draft the dump is a looped launch's rings' means on a load (dsv41_step_steps_draft).
    if (!o.draft_dump.empty() && !o.head.steps_draft) {
        run_dsv41_draft_load_bench(o);
        return;
    }
    if (!o.draft_device_dump.empty() || o.draft_other_gate) {
        throw std::runtime_error("dsv41 step: --draft-device-dump and --draft-other-gate run with --draft-dump's "
                                 "draft launches alone, without --steps-draft");
    }
    dsv41_step_stream(o.stream);
    dsv41_step_alike_keys(o.alike_keys);
    dsv41_step_clustered_keys(o.clustered_keys);
    dsv41_step_pool_forced(o.pool_room);
    dsv41_step_region_forced(o.collect_room);
    dsv41_step_tied_keys(o.tied_keys);
    dsv41_step_emit_forced(o.emit_room);
    dsv41_step_engram(o.engram, o.engram2, o.engram_check);
    dsv41_step_user_rows(o.user_rows);
    dsv41_step_bench_wave(o.wave_rows);
    dsv41_step_bench_homes(o.homes, o.chips);
    dsv41_step_run_users(o.run_users, o.run_chips, o.chips, o.users);
    dsv41_step_reach(o.carry_reach, o.carry_context);
    if (o.kept_pages != 0 && o.carry_reach == 0) {
        throw std::runtime_error("dsv41 step: --kept-pages bounds the pages kept of sessions past their seats on a "
                                 "line whose turns are carried: it takes --carry-reach");
    }
    dsv41_step_kept_pages(o.kept_pages);
    dsv41_step_picks(o.picks, o.picks_step, o.picks_slots, o.chips, o.users, o.layers,
                     o.unrouted && (o.levers & TT_DSV41_UNROUTED_FARM));
    dsv41_step_picks_advance(o.picks, o.picks_step, o.picks_advance,
                             o.head.steps_draft ? (o.head.steps + 1u) / 2u : o.head.steps,
                             o.unrouted && (o.levers & TT_DSV41_UNROUTED_FARM), o.farm_guess);
    dsv41_step_stride(o.route_stride, o.chips, o.users);
    dsv41_step_routes(o.routes, o.start, o.chips, o.unrouted && (o.levers & TT_DSV41_UNROUTED_FARM));
    dsv41_step_unrouted(o.unrouted, o.levers, o.chips);
    dsv41_step_pairs(o.pairs, o.chips);
    dsv41_step_idle_chips(o.idle_chips, o.chips, o.head.steps);
    dsv41_step_quiet_pairs(o.quiet_pairs);
    dsv41_step_deal(o.deal_steps);
    dsv41_step_users_context(o.users_context, o.long_user);
    dsv41_step_turn(o.turn, o.turn_blocks, o.turn_ids, o.chips, o.head.steps, o.state + o.states);
    dsv41_step_ids(o.ids, o.chips, o.users, o.state + o.states);
    dsv41_step_state_dump(o.state_dump, o.head.user_forced.has_value(), !o.state.empty());
    dsv41_step_poison(o.poison);
    dsv41_step_farm_guess(o.picks, o.farm_guess, o.farm_guess_kept, o.farm_guess_step, o.farm_ahead_us, o.farm_unit,
                          o.farm_guess_fill, o.chips, o.users);
    dsv41_step_farm(o.farm_shares, o.farm_lay, o.unrouted && (o.levers & TT_DSV41_UNROUTED_FARM), o.shares);
    dsv41_step_hold(o.hold, o.layers);
    dsv41_step_places(o.expert_places, o.expert_places_any_rows, uint32_t(o.chips) * o.users,
                      !o.shares.empty() && o.loaded.empty());
    if (o.start) {
        dsv41_step_start(!o.shares.empty(), o.slots, !o.picks.empty(), !o.no_lookups, o.chips);
    }
    if (o.no_lookups && !o.start) {
        throw std::runtime_error("dsv41 step: --no-lookups names a start's launches: with --start");
    }
    if (o.end) {
        dsv41_step_end();
    }
    if (o.rings) {
        dsv41_step_rings(o.slots, o.head.on && !o.draft, o.shares, o.loaded);
    }
    if (o.draft) {
        dsv41_step_draft(o.head);
    }
    if (o.step_layers) {
        dsv41_step_layers(o.step_layers, o.slots, o.head.on && !o.draft);
    }
    if (o.head.state_sampling && (o.state.empty() || !o.head.on || o.draft)) {
        throw std::runtime_error("dsv41 step: --state-temperature and --state-seed give --state's user its sampling "
                                 "in the head's launches: they run with --state and --head, without --draft");
    }
    const bool tabled = !o.state.empty() || !o.states.empty();
    if (o.head.state_ask && (!tabled || !o.head.steps || o.head.finish_aims || o.head.control ||
                             o.head.state_ask->stop >= TT_DSV41_VOCAB)) {
        throw std::runtime_error("dsv41 step: --state-limit and --state-stop lay the table's first entry's user's "
                                 "request line in a looped launch as a served request's: they run with --state or "
                                 "--states and --steps, without --finish-aims (whose latch's user is a draw aimed at "
                                 "a limit) and without --control, and the stop token is a token of the vocabulary");
    }
    dsv41_step_head(o.draft ? Dsv41HeadOptions{} : o.head, o.slots);
    dsv41_step_steps_draft(o.slots, o.shares, o.loaded, o.draft_dump, o.rings_state, !o.state.empty());
    if (o.slots) {
        dsv41_step_slots(o.layers);
    }
    if (!o.state.empty() || !o.states.empty()) {
        dsv41_step_states(dsv41_state_table(o), o.shares, o.slots, o.run_users, o.long_user, o.users);
    }
    if (!o.text.empty()) {
        dsv41_step_text(o.text);
    }
    if (o.head.state_forced) {
        dsv41_step_forced(*o.head.state_forced);
    }
    const Dsv41Sources weights = o.shares.empty() ? dsv41_synthetic_sources()
                                 : o.loaded.empty()
                                     ? dsv41_share_sources(o.shares, o.shares_layer, o.shares_sections, o.chips)
                                     : dsv41_loaded_sources(o.shares, o.shares_layer, o.loaded, o.chips, o.slots);
    run_galaxy_grid_bench([=](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        dsv41_step_bench(api, ports, grid, o.chips, o.users, o.layers, o.flight, o.boost, o.pace, o.stagger,
                         o.long_user, o.index_every, o.first_index, o.sources, o.compare_every, weights);
    });
}

void run_dsv41_step_test() {
    dsv41_step_test();
    dsv41_galaxy_seam_test();
}

void run_dsv41_prefill_bench(size_t chip, uint32_t rows, uint32_t position, uint32_t teams, uint32_t stream_us,
                             uint32_t leave, uint32_t hold_us, uint32_t fill, uint32_t fill_us, uint32_t datums_noc,
                             uint32_t pulls, uint32_t pieces, uint32_t control, bool cache, uint32_t compress,
                             uint32_t compressors, uint32_t lead_us, uint32_t stall_us,
                             std::optional<uint32_t> noc1_eighths) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        dsv41_prefill_bench(runtime.api, chip,
                            {rows,
                             position,
                             teams,
                             datums_noc,
                             pulls,
                             pieces,
                             control,
                             double(stream_us),
                             leave,
                             double(hold_us),
                             fill,
                             double(fill_us),
                             cache,
                             compress,
                             compressors,
                             double(lead_us),
                             double(stall_us),
                             0u,
                             nullptr,
                             0u,
                             noc1_eighths});
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_dsv41_prefill_scan_bench(size_t chip, uint32_t rows, uint32_t position, uint32_t ratio, uint32_t round_quads,
                                  uint32_t ring, uint32_t select, uint32_t control, uint32_t compressors,
                                  uint32_t stall_us, uint32_t alike, std::optional<uint32_t> top_home) {
    const auto bench = [&](TtSimApi &api, const Dsv41PfTops *tops) {
        dsv41_prefill_scan_bench(api, chip,
                                 {rows, position, ratio, round_quads, ring, select, control, compressors,
                                  double(stall_us), nullptr, alike, tops});
    };
    if (top_home) {
        run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
            const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
            const Dsv41PfTops tops{step, ports, *top_home};
            bench(api, &tops);
        });
        return;
    }
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        bench(runtime.api, nullptr);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_dsv41_prefill_o_bench(size_t home, uint32_t rows, uint32_t position, uint32_t control) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
        dsv41_prefill_o_bench(api, step, ports, {home, rows, position, control});
    });
}

void dsv41_prefill_pass_picks(const std::string &path) {
    dsv41_pf_picks_path = path;
}

void dsv41_prefill_pass_images(const std::string &spans, uint32_t control) {
    if (control > 2u || (control != 0u && spans.empty())) {
        throw std::runtime_error("prefill pass: --image-control is 1 or 2, of a prompt with --image-spans");
    }
    dsv41_pf_image_spans = spans;
    dsv41_pf_image_control = control;
}

void dsv41_prefill_pass_states(const std::string &reference, const std::string &out, const std::string &streams,
                               const std::string &in) {
    dsv41_pf_state_reference = reference;
    dsv41_pf_state_out = out;
    dsv41_pf_streams_out = streams;
    dsv41_pf_state_in = in;
}

void run_dsv41_prefill_pass_bench(const std::vector<size_t> &homes, const std::vector<uint32_t> &positions,
                                  uint32_t control, uint32_t passes, uint32_t hot, std::optional<uint32_t> unit_teams,
                                  std::optional<uint32_t> unit_rows, const std::string &heat, bool engram,
                                  std::optional<uint32_t> slots, uint32_t steps, uint32_t dot_members,
                                  std::optional<uint32_t> fronts, bool model_schedule,
                                  std::optional<uint32_t> last_rows, uint32_t group, std::optional<uint32_t> q_pace_ns,
                                  bool under, bool pairs) {
    dsv41_prefill_pass_slots(slots, fronts, control, steps, dot_members);
    dsv41_pf_require_q_pace(q_pace_ns, false, control);
    // A group's step is its cohorts' passes in turn on the chains: the sources' layers are laid for the step's passes
    // and the schedule by layer (a group that is none is the bench's to refuse).
    const Dsv41Sources sources =
        dsv41_prefill_pass_sources(passes, dsv41_pf_group_ok(group) ? group : 1u, model_schedule);
    dsv41_pf_engram_passes(passes, control, homes.size(), engram, false);
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
        dsv41_prefill_pass_bench(api, step, ports, sources,
                                 {homes, positions, control, passes, hot, unit_teams, unit_rows, heat, std::nullopt,
                                  steps, dot_members, fronts.has_value(), last_rows, group, q_pace_ns, under, pairs});
    });
}

void run_dsv41_prefill_loaded_pass_bench(size_t home, uint32_t position, uint32_t control, uint32_t passes,
                                         const std::string &places, const std::vector<uint32_t> &homes,
                                         const std::string &heat, const std::string &shares, const std::string &tokens,
                                         uint32_t steps, std::optional<uint32_t> q_pace_ns, bool engram,
                                         std::optional<uint32_t> launches, bool stand, bool entries_dram,
                                         bool scan_device) {
    dsv41_pf_require_q_pace(q_pace_ns, true, control);
    const Dsv41PfLaunchAsk ask{places, homes, heat, shares, tokens};
    dsv41_pf_engram_passes(passes, control, 1u, engram, engram);
    const Dsv41Sources sources = dsv41_prefill_loaded_sources(ask, passes, engram);
    // --state-in: the launch begins where the laid state ends.
    const std::optional<Dsv41UserState> state = dsv41_pf_state_laid();
    const uint32_t from = state ? uint32_t(state->tokens.size()) - 1u : position;
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
        if (control == 31u) {
            dsv41_pf_launch_other_heat(api, step, dsv41_pf_tops_users, ask);
            return;
        }
        Dsv41PfPassBench bench{{home},
                               {from},
                               control,
                               passes,
                               0u,
                               std::nullopt,
                               std::nullopt,
                               "",
                               dsv41_pf_launch_load(api, step, dsv41_pf_tops_users, ask),
                               steps,
                               0u,
                               false,
                               std::nullopt,
                               1u,
                               q_pace_ns};
        bench.state = state;
        bench.launches = launches.value_or(bench.launches);
        bench.stand = stand;
        bench.entries_dram = entries_dram;
        bench.scan_device = scan_device;
        dsv41_prefill_pass_bench(api, step, ports, sources, bench);
    });
}

// The steps a maker's launch of `ids` ids takes: its rows are its ids but the last.
static uint32_t dsv41_pf_make_steps(size_t ids) {
    return (uint32_t(ids) - 2u) / uint32_t(dsv41_pf_prompt_tokens()) + 1u;
}

// A maker's launch of the prompt `ids` on an open Galaxy, by the open's `bench`: from the state the bench holds, the
// launch before's (on the chips, nothing laid, behind a launch from a state: Dsv41PfPassBench state_left; read and
// laid behind one from position 0), or from position 0 where it holds none. The bench then holds the state the
// launch left, the host's copy of it, for the next.
static void dsv41_pf_make_turn(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, const Dsv41Sources &sources,
                               Dsv41PfPassBench &bench, const std::vector<uint32_t> &ids, Dsv41PfMake &make) {
    const uint32_t from = bench.state ? uint32_t(bench.state->tokens.size()) - 1u : 0u;
    if (from + 2u > ids.size()) {
        throw std::runtime_error("prefill make: a prompt of " + std::to_string(ids.size()) +
                                 " ids holds no row past its state's " + std::to_string(from) + " positions");
    }
    if (ids.size() > size_t(dsv41_pf_scan_index_positions) + 1u) {
        throw std::runtime_error("prefill make: a prompt of " + std::to_string(ids.size()) +
                                 " ids ends past the model's " + std::to_string(dsv41_pf_scan_index_positions) +
                                 " positions");
    }
    bench.load->tokens = ids;
    bench.positions = {from};
    bench.steps = dsv41_pf_make_steps(ids.size() - from);
    bench.entries_dram = bench.scan_device = bench.state.has_value();
    bench.make = &make;
    bench.image_rows = make.image_rows;
    make.from = bench.state ? &*bench.state : nullptr;
    dsv41_prefill_pass_bench(api, step, ports, sources, bench);
    make.from = nullptr;
    bench.state_left = bench.state.has_value();
    // The state read, whose lists the next turn's read adds to.
    bench.state = std::move(make.state);
    bench.stand = true;
}

// A maker's launch (tt_dsv41_prefill_make.cpp): the model's layers of the prompt `ids` from position 0 on the load's
// first home, the steps its rows take (its ids but the last), with Engram's adds by the launch's own lookups. With
// `state`, a user's state of the prompt's first ids (dsv41_pf_require_state): the rows past it, one step from its
// position, the state host-laid, its entries read from DRAM and every selecting set the launch's own scans' (the
// pass bench's --state-in --entries dram --scan device). `ends`: the launches of one open, each one's prompt the
// first of `ids` to its end, and the state it begins from the one the launch before it left: on the chips, nothing
// laid, behind a launch from a state (Dsv41PfPassBench state_left); read and laid behind one from position 0. With
// `pause_ms`, a launch's walk paused at each step past the first (the pass bench's --pause-ms).
static void dsv41_prefill_make_run(const Dsv41PfLaunchAsk &ask, const std::vector<uint32_t> &ids, uint32_t q_pace_ns,
                                   Dsv41PfMake &make, std::optional<Dsv41UserState> state,
                                   const std::vector<uint32_t> &ends, std::optional<uint32_t> pause_ms) {
    const uint32_t passes = dsv41_dram_layers;
    if (ends.empty() || ends.back() != ids.size()) {
        throw std::runtime_error("prefill make: its launches end at the prompt's " + std::to_string(ids.size()) +
                                 " ids");
    }
    dsv41_pf_require_q_pace(q_pace_ns, true, 0u);
    dsv41_pf_engram_passes(passes, 0u, 1u, true, true);
    const Dsv41Sources sources = dsv41_prefill_make_sources(passes);
    make.at(Dsv41PfMakeStage::sourced);
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        make.at(Dsv41PfMakeStage::device);
        const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
        Dsv41PfPassBench bench{{ask.homes.front()}, {0u}, 0u, passes, 0u, std::nullopt, std::nullopt, ""};
        bench.load = dsv41_pf_launch_load_of(api, step, dsv41_pf_tops_users, ask, {});
        bench.q_pace_ns = q_pace_ns;
        bench.state = std::move(state);
        std::vector<std::vector<TtDsv41HubHomes>> collects;
        bench.collects = &collects;
        bench.pause_ms = pause_ms;
        for (uint32_t end : ends) {
            make.at(Dsv41PfMakeStage::opened);
            dsv41_pf_make_turn(api, step, ports, sources, bench, {ids.begin(), ids.begin() + ptrdiff_t(end)}, make);
        }
        make.state = std::move(*bench.state);
    });
}

// A server's makers' launches (tt_dsv41_prefill_serve.cpp): dsv41_prefill_make_run's with the Galaxy opened and the
// load's marks read once, a prompt a call of the maker `serve` is given. The server holds `sessions` sessions'
// states, the host's copies: a call whose `from` is not 0 continues its session's prompt from that session's state's
// positions, which `from` is (dsv41_pf_make_turn), a call of no id past them but the step's token takes the state
// as it stands, and a call from 0 begins the session again. One session's state
// lies on the chips, the last made's: a turn of another is a launch from its laid state (Dsv41PfSession). A session
// keeps `forks` of its turns' ends, from which the forker begins another session's state (Dsv41PfForker). `serve`
// is given the sessions too: one that no make of its is in gives its state and kept ends up as the server says. With
// `standing_steps` the makes, a turn from a state's too, are those of a launch that stands, that many steps at most
// before the next begins (Dsv41PfStanding); the one that stands when `serve` returns ends there.
static void dsv41_prefill_serve_run(const Dsv41PfLaunchAsk &ask, uint32_t q_pace_ns, uint32_t standing_steps,
                                    uint32_t sessions, uint32_t forks, const Dsv41PfServing &serve) {
    const uint32_t passes = dsv41_dram_layers;
    dsv41_pf_require_q_pace(q_pace_ns, true, 0u);
    dsv41_pf_engram_passes(passes, 0u, 1u, true, true);
    const Dsv41Sources sources = dsv41_prefill_make_sources(passes);
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
        Dsv41PfPassBench bench{{ask.homes.front()}, {0u}, 0u, passes, 0u, std::nullopt, std::nullopt, ""};
        bench.load = dsv41_pf_launch_load_of(api, step, dsv41_pf_tops_users, ask, {});
        bench.q_pace_ns = q_pace_ns;
        std::vector<std::vector<TtDsv41HubHomes>> collects;
        bench.collects = &collects;
        Dsv41PfStanding standing{standing_steps};
        bench.standing = standing_steps ? &standing : nullptr;
        std::vector<Dsv41PfSession> held(sessions);
        serve([&](const std::vector<uint32_t> &ids, uint32_t session, uint32_t from, Dsv41PfMake &make) {
            Dsv41PfSession &of = held.at(session);
            if (from == 0u) {
                of = {};
            }
            if (from != (of.state ? uint32_t(of.state->tokens.size()) - 1u : 0u)) {
                throw std::runtime_error("prefill serve: a turn from " + std::to_string(from) +
                                         " positions is not behind the state the server holds of session " +
                                         std::to_string(session));
            }
            if (of.state) {
                // The session's rows are its positions': the step's token its state names is this turn's.
                of.state->tokens.back() = ids[from];
            }
            if (of.state && ids.size() == size_t(from) + 1u) {
                // No row past the session's state: it is the prompt's as it stands, and nothing is launched.
                using Stage = Dsv41PfMakeStage;
                for (Stage stage : {Stage::laid, Stage::ended, Stage::read}) {
                    make.at(stage);
                }
                make.made = &*of.state;
                return;
            }
            bench.state = std::move(of.state);
            bench.state_left = of.left;
            dsv41_pf_make_turn(api, step, ports, sources, bench, ids, make);
            for (Dsv41PfSession &each : held) {
                each.left = false;
            }
            of.state = std::move(bench.state);
            of.left = bench.state_left;
            dsv41_pf_fork_keep(of, forks);
            make.made = &*of.state;
        }, [&](uint32_t to, uint32_t from, uint32_t most) {
            return dsv41_pf_session_fork(held, to, from, most);
        }, {}, held);
        if (standing.up) {
            dsv41_pf_standing_end(api, step, standing);
        }
    });
}

// The places of the `rings` rings of a state of `end` positions whose last chunk ran in chunk `place` of the
// programs' table of the lay `run`, its chunks on the chips from position `start`: where that chunk's laps left
// them, and for an end fewer rows into a chunk than a turn begun from it reads, where the make before or the host's
// lay left the rows before the chunk's (npf_inplace_ring_places).
static std::vector<NpfInplaceRing> npf_inplace_make_rings(const std::vector<uint32_t> &home_chips,
                                                          const NpfInplaceRun &run, uint32_t rings, uint32_t place,
                                                          uint32_t end, uint32_t start, uint32_t home_rows) {
    return npf_inplace_ring_places(home_chips, home_rows, run.layers, rings, end, place, run.passes / run.layers,
                                   start);
}

// Reserve only the final admitted extent, after the lay and before the
// returned lists are joined. The selected sessions belong to this maker.
// No lengths, shared loans, checkpoint positions or row contents change.
struct NpfAppendRoom {
    struct List {
        std::vector<uint8_t> *data;
        size_t need;
    };
    std::vector<List> growth;
    size_t moved = 0;
    void add(std::vector<uint8_t> &data, size_t need) {
        if (need > data.capacity()) {
            moved += data.size();
            growth.push_back({&data, need});
        }
    }
    void take(Dsv41PfSession &session, size_t end) {
        if (!session.state || end > npf_inplace_make_chunks * npf_inplace_make_most) return;
        auto &state = *session.state;
        for (size_t s = 0; s < state.sources.size(); ++s) {
            const size_t entries = end / npf_inplace_source_ratio(state.sources[s]);
            add(state.entries.at(s), entries * TT_DSV41_KV_ENTRY_BYTES);
            add(state.keys.at(s), entries * npf_state_key_bytes);
        }
    }
    void reserve() const {
        if (growth.empty()) return;
        using Clock = std::chrono::steady_clock;
        const auto before = Clock::now();
        dsv41_pf_parallel(growth.size(), [&](size_t i) {
            growth[i].data->reserve(growth[i].need);
        });
        if (std::getenv("TT_LAB_NPF_OVERLAP_PROFILE")) {
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - before).count();
            std::printf("append_reserve lists=%zu moved=%zu us=%.1f\n", growth.size(), moved, us);
        }
    }
    static bool enabled() {
        const char *s = std::getenv("TT_LAB_NPF_PREPARE_APPEND");
        return s && std::string_view(s) == "1";
    }
};

// The encoder's sources and the cache layer are immutable by lap 34.
// Read the first 34 rings and all four lists while the last six laps run.
// The partial state is private to the make until its final all-chip wait.
struct NpfEarlyRead {
    std::optional<NpfInplaceParts> added;
    std::vector<NpfInplaceRing> tail;

    static uint32_t layers(uint32_t rings) {
        const char *s = std::getenv("TT_LAB_NPF_OVERLAP_READ");
        if (rings != 40u || !s || std::string_view(s) != "1" || npf_read_timed()) return 0u;
        return 34u;
    }

    void read(TtSimApi &api, std::vector<NpfInplaceRing> rings, const std::vector<NpfInplaceSource> &sources,
              uint32_t cut, uint32_t end, uint32_t ready) {
        if (ready >= rings.size() || std::ranges::any_of(sources, [ready](const auto &s) { return s.layer >= ready; })) {
            throw std::runtime_error("npf early read: unexpected layer or source");
        }
        tail.assign(rings.begin() + ready, rings.end());
        rings.resize(ready);
        added = npf_inplace_parts_read(api, rings, sources, cut, end);
    }

    NpfInplaceParts finish(TtSimApi &api) {
        auto last = npf_inplace_parts_read(api, tail, {}, added->from, added->end);
        for (auto &layer : last.carried) added->carried.push_back(std::move(layer));
        return std::move(*added);
    }
};

static void npf_inplace_serve_run(const NpfInplaceAsk &ask, uint32_t sessions, const Dsv41PfServing &serve) {
    using Clock = std::chrono::steady_clock;
    if (ask.shares.empty() || ask.heat.empty() || ask.at_once == 0u || ask.chunk_ms == 0u || sessions == 0u ||
        ask.laid < npf_pipe_max_layers) {
        throw std::runtime_error("npf in place serve: a load is its shares, its heat table, the chains a chip "
                                 "streams at once (--at-once), a chunk's laps' wait (--chunk-ms) and the layers "
                                 "whose weights the chips hold (--laid, the encoder's " +
                                 std::to_string(npf_pipe_max_layers) + " or more), over a session or more");
    }
    if (!npf_inplace_fork_rows_fit(ask.fork_rows)) {
        throw std::runtime_error("npf in place serve: the ends a make's chunk leaves are whole homes' " +
                                 std::to_string(TT_NPF_ENGRAM_HOME_ROWS) + " rows apart, a chunk's " +
                                 std::to_string(npf_inplace_make_most) + " at the most (--fork-rows), not " +
                                 std::to_string(ask.fork_rows));
    }
    // The lay: every chip a home of a chunk's rows, the encoder's layers from layer 0 as themselves, their experts
    // by the heat. Its one run: the makes' chunks as they are posted.
    NpfInplaceRun run;
    run.chips = run.homes = TT_EP32_CHIPS;
    run.rows = npf_short_program() ? 128u : TT_NPF_ENGRAM_HOME_ROWS;
    const uint32_t executed = run.rows * run.homes;
    if (run.rows == 128u) {
        run.mixers = 1u;
        run.pairs_cut = std::min(uint32_t(TT_NPF_PAIRS_MAX), npf_pairs_most(run.rows));
    }
    run.request = true;
    // A chunk of the table holds the upper laps where the chips hold their layers' weights.
    run.upper_laps = npf_inplace_laid_upper(ask.laid);
    const uint32_t floor = npf_inplace_make_floor(run.upper_laps);
    run.layers = npf_pipe_max_layers + run.upper_laps;
    run.laid = ask.laid;
    run.hold_laid = false;
    run.passes = npf_inplace_run_chunks * run.layers;
    run.rounds = npf_inplace_run_rounds;
    run.posted = true;
    run.request_chunks = npf_inplace_make_chunks * npf_inplace_make_most / executed;
    run.chunk_ms = ask.chunk_ms;
    run.post_laps = ask.post_laps;
    run.idle_laps = ask.idle_laps;
    run.image_rows = ask.image_rows;
    run.shares = ask.shares;
    run.heat = ask.heat;
    run.at_once = ask.at_once;
    run.pull = npf_lay_pull_asked();
    const char *early_asked = std::getenv("TT_LAB_PULL_STAGE_EARLY");
    const bool early = run.pull && early_asked != nullptr && std::string_view(early_asked) == "1";
    NpfPullStage early_stage;
    std::vector<Dsv41PfSession> held(sessions);
    // The sessions' kept ends inside their prompts: the rings' place, one pool of `ask.fork_places` ends for all
    // sessions, the room a make's are read into, and each session's list of their positions, all reserved here.
    // An end holds the encoder's rings whatever the chunk's laps: a session begun from one (`forked`, the end's
    // positions until its next make; 0: none) is laid those, and its make's upper laps read the make's own rows
    // (npf_inplace_fork_starts).
    const uint32_t chunk_reads = npf_inplace_chunk_reads(ask.fork_rows);
    NpfInplaceEnds ends = npf_inplace_ends_open(sessions, ask.forks, ask.fork_places, npf_inplace_made_rings);
    NpfInplaceEndsRoom room = npf_inplace_ends_room(ask.forks ? chunk_reads : 0u, npf_inplace_made_rings);
    std::vector<uint32_t> forked(sessions);
    for (Dsv41PfSession &session : held) {
        session.forks.reserve(ask.forks);
    }
    std::printf("npf in place serve: a session keeps %u ends inside its prompts at the most, a make's chunk leaving "
                "one at every whole count of %u positions and at its own end, %u read at the most; %zu B an end, its "
                "%u layers' rings: %zu B reserved for the one pool of %u places the %u sessions' ends lie in "
                "(--fork-bytes), %zu B for the sessions' lists of them, and %zu B for a make's read of its chunk's\n",
                ask.forks, ask.fork_rows, chunk_reads, npf_inplace_end_bytes(ends.layers), ends.layers,
                ends.rings.size(), ask.fork_places, sessions, ends.lists.size() * sizeof(uint32_t),
                room.records.size());
    // An end that finds no place is told once a fill of the pool (npf_inplace_ends_tells).
    const auto unkept = [&](uint32_t session, uint32_t lost) {
        if (npf_inplace_ends_tells(ends, lost)) {
            std::printf("npf in place serve: %u ends of session %u are not kept for want of a place: the pool holds "
                        "%zu ends in its %u places (--fork-bytes), and a session that holds fewer than %zu gives "
                        "none up; said once until the pool has held a spare place again\n",
                        lost, session, npf_inplace_ends_used(ends), ask.fork_places, npf_inplace_forks_thin);
        }
    };
    // The session whose state the chips hold, the last made's, and the position its chunks there are from: 0, or
    // where its turn last began from the host's copy.
    std::optional<uint32_t> on_chips;
    uint32_t anchor = 0;
    const auto serving = [&](TtSimApi &api, const EthGrid &grid, const NpfRealMaker &launch) {
        // Where a state's lists lie, every request's alike: the encoder's sources' on the homes in turn and the
        // cache layer's on every home its own rows', the first home's from the make's anchor. Their pages' windows
        // are mapped here, at the open, so that no make's read waits for one.
        const std::vector<uint32_t> home_chips = npf_inplace_home_chips(grid, run.chips, run.homes);
        std::vector<NpfInplaceSource> sources = npf_inplace_state_sources(home_chips, run.layers, run.rows, 0u);
        npf_inplace_state_map(api, home_chips, sources, npf_inplace_make_chunks * npf_inplace_make_most);
        // With the pull a lay's lists go through a stage of buffers the longest state's lists fit, opened here, or
        // before the load where TT_LAB_PULL_STAGE_EARLY=1 asked for it (a test's: the stage the host's memory gives
        // before the load's reads fill its page cache).
        NpfPullStage &pull = early_stage;
        if (run.pull && !early) {
            npf_pull_stage_open(pull, npf_pull_stage_bytes(sources, npf_inplace_make_chunks * npf_inplace_make_most));
        }
        const char *requested = std::getenv("TT_LAB_RESIDENT_LISTS");
        const bool keep_lists = requested && std::string_view(requested) == "1";
        std::array<uint64_t, TT_EP32_CHIPS> owner{};
        struct PackedCarry {
            uint64_t generation = 0;
            uint32_t next_place = 0;
        };
        std::array<PackedCarry, TT_EP32_CHIPS> carries_on_chip{};
        uint64_t generation = 0;
        const auto has_lists = [&](const Dsv41PfSession &of, const std::vector<uint32_t> &chips) {
            return keep_lists && of.resident_lists && !of.restored &&
                   std::ranges::all_of(chips, [&](uint32_t chip) { return owner.at(chip) == of.resident_lists; });
        };
        const auto publish_lists = [&](Dsv41PfSession &of, const std::vector<uint32_t> &chips) {
            if (!keep_lists) return;
            if (++generation == 0u) throw std::overflow_error("device prefix generation exhausted");
            of.resident_lists = generation;
            for (const uint32_t chip : chips) owner.at(chip) = generation;
        };
        // A page holds the same number of positions across sources. The ordinary map
        // starts at zero. Independent solo allocations start at positive page offsets.
        constexpr uint32_t bank_count = npf_inplace_slot_pages;
        constexpr uint32_t positions_per_page = 2u * TT_DSV41_KV_PAGE_ENTRIES;
        struct Extent {
            uint32_t pages = 0;
            uint64_t generation = 0;
        };
        const char *bank_option = std::getenv("TT_LAB_NPF_RESIDENT_BANKS");
        const bool use_banks = keep_lists && bank_option && std::string_view(bank_option) == "1";
        std::array<Extent, bank_count> extents{};
        uint32_t active_bank = 0u;
        const auto ordinary_sources = sources;
        const char *lane_option = std::getenv("TT_LAB_NPF_LANE_BANKS");
        const bool lane_banks = use_banks && lane_option && std::string_view(lane_option) == "1";
        std::array<uint32_t, TT_EP32_CHIPS> lane_pages{};
        const auto map_source = [](NpfInplaceSource &list, uint32_t bank) {
            auto &cache = list.caches;
            const uint32_t page = bank * 2u / npf_inplace_source_ratio(list.layer);
            std::rotate(cache.kv.begin(), cache.kv.begin() + page, cache.kv.end());
            std::rotate(cache.index.begin(), cache.index.begin() + page * (TT_DSV41_KV_PAGE_ENTRIES / TT_NPF_INDEX_PAGE_KEYS), cache.index.end());
        };
        const auto select_bank = [&](uint32_t bank, uint32_t invalidate = npf_inplace_slot_pages) {
            if (!use_banks) return;
            if (!bank) std::fill_n(extents.begin(), std::min(invalidate, bank_count), Extent{});
            if (active_bank == bank) return;
            const auto began = Clock::now();
            // No posted launch is outstanding here. A worker reads its slot's table anew with its job.
            // Host readback and restore use the very same mapping. Keep all page addresses within
            // their original arenas; the size guard includes a full chunk of device padding.
            // A failed write can leave different chips with different tables. Force the next
            // selection to rewrite every table before the device may run again.
            on_chips.reset();
            active_bank = bank_count;
            owner.fill(0u);
            sources = ordinary_sources;
            for (size_t slot = 0; slot < sources.size(); ++slot) {
                auto &list = sources[slot];
                map_source(list, bank);
                const auto &cache = list.caches;
                for (uint32_t chip : home_chips) {
                    npf_write_tables(api, chip, uint32_t(slot), cache.kv, cache.index);
                }
            }
            active_bank = bank;
            owner.fill(extents[bank].generation);
            std::printf("npf resident bank %u: remapped tables in %.3f ms\n", bank,
                        std::chrono::duration<double, std::milli>(Clock::now() - began).count());
        };
        const auto bank_for = [&](uint64_t tag) -> uint32_t {
            if (tag) {
                for (uint32_t i = 1; i < bank_count; ++i) {
                    if (extents[i].generation == tag) return i;
                }
            }
            return 0u;
        };
        const char *bound_option = std::getenv("TT_LAB_NPF_BOUND_APPEND");
        const bool bound_append = bound_option && std::string_view(bound_option) == "1";
        const auto solo_bank = [&](uint32_t session, const Dsv41PfSession &of, size_t end,
                                   uint32_t from, bool final) -> uint32_t {
            if (!use_banks) return 0u;
            const size_t needed = (end + npf_inplace_make_most + positions_per_page - 1u) / positions_per_page;
            if (needed >= bank_count) return 0u;
            const uint32_t pages = uint32_t(needed);
            const uint32_t current = on_chips == session && !of.restored ? active_bank : 0u;
            const uint32_t preferred = current ? current : bank_for(of.restored ? 0u : of.resident_lists);
            if (preferred && extents[preferred].pages >= pages) return preferred;
            // A final append starts at from or rounds down to npf_start_floor(from).
            // Even the wide program writes at most one full chunk from there.
            // Keep the original extent when it covers all padded writes. Growing
            // it to end + a full chunk would needlessly evict the next owner.
            if (bound_append && preferred && final && from && end > from &&
                end - from <= npf_inplace_make_most &&
                size_t(from) + npf_inplace_make_most <= size_t(extents[preferred].pages) * positions_per_page) {
                std::printf("npf bounded append: bank %u from %u to %zu, kept %u pages instead of %u\n",
                            preferred, from, end, extents[preferred].pages, pages);
                return preferred;
            }

            // Keep a reusable prefix at its physical address if it can grow there.
            // Otherwise take a free interval or evict the least recently used overlapping owners.
            const auto overlaps = [&](uint32_t start, uint32_t i) {
                return extents[i].pages && i < start + pages && start < i + extents[i].pages;
            };
            uint32_t start = preferred;
            if (!start || start + pages > bank_count) {
                start = 0u;
                uint64_t best = UINT64_MAX;
                for (uint32_t at = 1; at + pages <= bank_count; ++at) {
                    uint64_t newest = 0;
                    for (uint32_t i = 1; i < bank_count; ++i) {
                        if (overlaps(at, i)) newest = std::max(newest, extents[i].generation);
                    }
                    if (!start || newest < best) {
                        best = newest;
                        start = at;
                        if (!best) break;
                    }
                }
            }
            const uint64_t kept = start == preferred ? extents[start].generation : 0u;
            for (uint32_t i = 1; i < bank_count; ++i) {
                if (overlaps(start, i)) extents[i] = {};
            }
            extents[start] = {pages, kept};
            return start;
        };
        // Retain at most one 128K conversion per packed lane. A larger
        // state follows the existing path without growing these buffers.
        std::array<NpfPackedLists, npf_pack_most> lane_lists;
        // Solo and packed makes run serially. Reuse the first lane for either.
        const auto use_solo_lists = [] {
            const char *s = std::getenv("TT_LAB_NPF_SOLO_LISTS");
            return s && std::string_view(s) == "1";
        }();
        const auto use_direct_lists = [] {
            const char *s = std::getenv("TT_LAB_NPF_PACK_LISTS");
            return s && std::string_view(s) == "1";
        }();
        const char *prime_lists = std::getenv("TT_LAB_NPF_PRIME_LISTS");
        if ((use_direct_lists || use_solo_lists) && prime_lists && std::string_view(prime_lists) == "1") {
            // Touch the backing pages before accepting requests. Growing a vector
            // after a small edit copies bytes that convert() immediately replaces.
            const auto began = Clock::now();
            const size_t lanes = use_direct_lists ? lane_lists.size() : 1u;
            for (size_t n = 0; n < lanes; ++n) {
                lane_lists[n].parts.entries.resize(sources.size());
                lane_lists[n].parts.chunks.resize(sources.size());
            }
            dsv41_pf_parallel(lanes * sources.size(), [&](size_t i) {
                auto &parts = lane_lists[i / sources.size()].parts;
                const size_t s = i % sources.size();
                const uint32_t last = 131072u / npf_inplace_source_ratio(sources[s].layer);
                parts.entries[s].resize(size_t(last) * TT_DSV41_KV_ENTRY_BYTES);
                parts.chunks[s].resize(npf_inplace_chunks_bytes(last));
            });
            std::printf("npf list buffers lanes=%zu bytes=%zu ms=%.1f\n", lanes,
                        lanes * npf_pull_stage_bytes(sources, 131072u),
                        std::chrono::duration<double, std::milli>(Clock::now() - began).count());
        }
        const Dsv41PfMaker maker = [&](const std::vector<uint32_t> &ids, uint32_t session, uint32_t from,
                                       Dsv41PfMake &make) {
            Dsv41PfSession &of = held.at(session);
            if (from == 0u) {
                dsv41_pf_session_empty(of);
            }
            npf_inplace_ends_settle(ends, held);
            const uint32_t fork = std::exchange(forked.at(session), 0u);
            const uint32_t end = uint32_t(ids.size()) - 1u;
            const uint32_t stands = of.state ? uint32_t(of.state->tokens.size()) - 1u : 0u;
            if (ids.size() < 2u || end % floor || from % floor || from > end || from != stands) {
                throw std::runtime_error("npf in place make: a state of " + std::to_string(end) + " positions from " +
                                         std::to_string(from) + " behind session " + std::to_string(session) + "'s " +
                                         std::to_string(stands) + ": both are whole " + std::to_string(floor) +
                                         "s of positions, the second the session's state's");
            }
            if (make.from != nullptr) {
                throw std::runtime_error("npf in place make: a prompt from position 0 or behind its session's "
                                         "state; a bench's state is not in place");
            }
            if (of.state) {
                // The session's rows are its positions': the step's token its state names is this turn's.
                of.state->tokens.back() = ids[from];
            }
            // The same prompt again, or one unlike it in the step's token alone: its session's state as it stands,
            // nothing made.
            if (from == end) npf_finish_lists(held, session);
            if (dsv41_pf_session_stands(of, ids, from)) {
                for (const Dsv41PfMakeStage stage : {Dsv41PfMakeStage::opened, Dsv41PfMakeStage::laid,
                                                     Dsv41PfMakeStage::ended, Dsv41PfMakeStage::read}) {
                    make.at(stage);
                }
                make.made = &*of.state;
                return;
            }
            // A turn goes on from its session's state where the chips hold it and it ends a chunk there. Any other
            // turn behind a state begins from the host's copy of it, laid, at its end's floor (npf_start_floor).
            select_bank(solo_bank(session, of, std::max<size_t>(end, make.request_positions), from,
                                  !make.more && !make.image_rows && end == make.request_positions));
            // Invalidate the destination before any device writes. Only a successful publish
            // makes the new generation reusable after a different session runs.
            if (active_bank) {
                owner.fill(extents[active_bank].generation);
                extents[active_bank].generation = 0u;
            }
            const bool goes_on =
                from != 0u && on_chips == session && !of.restored && (from - anchor) % executed == 0u;
            const bool lays = from != 0u && !goes_on;
            if (lays && !npf_start_from(from)) {
                throw std::runtime_error("npf in place make: no turn begins behind session " + std::to_string(session) +
                                         "'s state of " + std::to_string(from) + " positions, fewer than " +
                                         std::to_string(npf_start_least) + ": it is made from position 0");
            }
            const uint32_t start = lays ? npf_start_floor(from) : from;
            // Keep the wide shape for continuations, upper-layer dependencies,
            // packed launches and images. A narrow result publishes its lists,
            // but its carry is never a wide successor's implicit starting ring.
            const bool narrow = npf_dual_program() && !make.more && !goes_on && !make.image_rows &&
                                end > start && end - start <= 128u * run.homes &&
                                (!from || of.state->windows.size() == run.layers);
            const uint32_t home_rows = narrow ? 128u : run.rows;
            const uint32_t capacity = home_rows * run.homes;
            sources.back().each = home_rows;
            if (npf_dual_program()) std::printf("npf dispatch %u rows %u from %u\n", home_rows, end - start, start);
            if (end - start > capacity || end > npf_inplace_make_chunks * npf_inplace_make_most) {
                throw std::runtime_error("npf in place make: a state of " + std::to_string(end) +
                                         " positions by a chunk from position " + std::to_string(start) +
                                         ": more than a chunk's " + std::to_string(npf_inplace_make_most) +
                                         " rows from there, or than " + std::to_string(npf_inplace_make_chunks) +
                                         " chunks");
            }
            const int32_t *words = (const int32_t *)ids.data();
            make.at(Dsv41PfMakeStage::opened);
            on_chips = std::nullopt;
            Clock::time_point launched, ended;
            double laid = 0.0;
            NpfInplaceMake posted{false,
                                  [&] {
                                      make.at(Dsv41PfMakeStage::laid);
                                      launched = Clock::now();
                                  },
                                  [&] {
                                      make.at(Dsv41PfMakeStage::ended);
                                      ended = Clock::now();
                                  }};
            posted.source_page = active_bank;
            posted.narrow = narrow;
            if (from && NpfAppendRoom::enabled()) {
                posted.prepare = [&] {
                    NpfAppendRoom room_for_lists;
                    npf_finish_lists(held, session, std::max<size_t>(end, make.request_positions));
                    room_for_lists.take(of, std::max<size_t>(end, make.request_positions));
                    room_for_lists.reserve();
                };
            }
            // A turn's first home takes its carry of each of the make's laps' layers from the held state as laid: a
            // state without the upper layers' rings gives no upper laps, and a make that names none lays the
            // encoder's alone. A kept end's start is the one make with upper laps behind the encoder's rings alone:
            // its upper layers' carries are laid zero, and no row its state takes reads them.
            anchor = goes_on ? anchor : start;
            const bool fork_start = lays && npf_inplace_fork_starts(fork, from, end);
            const bool bare =
                lays && !fork_start && of.state->windows.size() < npf_inplace_made_state_rings(run.upper_laps);
            const uint32_t upper = npf_inplace_make_upper(run.upper_laps, make.more, bare);
            const uint32_t made_rings = npf_inplace_made_state_rings(upper);
            const bool floored = lays && of.state->windows.size() > made_rings;
            // The lay's parts' stamps: its start's parts cut, placed, written to the chips (and their bytes).
            Clock::time_point lay_began, lay_cut, lay_placed, lay_written;
            NpfInplaceLayBytes lay_bytes{0u, 0u};
            // After a short intervening launch only a full intermediate
            // chunk can resume from an encoder-only resident state.
            const bool resume = dsv41_pf_chunk_yield() && active_bank && bare && make.more &&
                                end - from == capacity && from == start;
            const bool resident = lays && !fork && (made_rings == run.layers || resume) &&
                                  of.state->windows.size() == made_rings && has_lists(of, home_chips);
            owner.fill(0);
            if (lays) {
                posted.before = [&](uint32_t place) {
                    const Clock::time_point began = Clock::now();
                    lay_began = began;
                    if (resident) {
                        lay_cut = lay_placed = began;
                        lay_bytes.laid = npf_inplace_lay_windows(api, *of.state, of.engine,
                            npf_inplace_start_places(home_chips, home_rows, run.layers, made_rings, place));
                        lay_written = Clock::now();
                        laid = std::chrono::duration<double>(lay_written - began).count();
                        std::printf("npf resident lists: session %u from %u, 0 list bytes restored, %zu window bytes\n",
                                    session, from, lay_bytes.laid);
                        return;
                    }
                    npf_finish_lists(held, session);
                    if (use_solo_lists && narrow && !fork && made_rings == run.layers &&
                        from >= 16384u && from <= 131072u) {
                        auto &lists = lane_lists.front();
                        lists.convert(*of.state, of.engine);
                        lay_cut = lay_placed = Clock::now();
                        const auto rings = npf_inplace_start_places(home_chips, home_rows, run.layers,
                                                                    made_rings, place);
                        lay_bytes = npf_inplace_parts_lay(api, {{rings, sources, lists.parts, true}},
                                                          run.pull ? &pull : nullptr, place);
                        lay_written = Clock::now();
                        laid = std::chrono::duration<double>(lay_written - began).count();
                        if (std::getenv("TT_LAB_NPF_SCHEDULE_TRACE"))
                            std::printf("npf solo lists session=%u from=%u\n", session, from);
                        return;
                    }
                    NpfInplaceParts cut_parts = npf_inplace_start_parts(*of.state, of.engine);
                    lay_cut = Clock::now();
                    NpfInplaceParts parts = npf_inplace_parts_placed(std::move(cut_parts), run.layers);
                    lay_placed = Clock::now();
                    const size_t ring_bytes = parts.carried.front().size();
                    parts.carried.resize(made_rings, std::vector<uint8_t>(fork_start ? ring_bytes : 0u));
                    lay_bytes = npf_inplace_parts_lay(
                        api, npf_inplace_start_places(home_chips, home_rows, run.layers, made_rings, place), sources,
                        parts, run.pull ? &pull : nullptr, place);
                    lay_written = Clock::now();
                    laid = std::chrono::duration<double>(Clock::now() - began).count();
                };
            }
            const uint32_t in_chunk = (end - anchor) % capacity;
            const bool previous = made_rings == TT_DSV41_BACKBONE_LAYERS && end % npf_start_grain == 0 &&
                                  npf_previous_home(in_chunk, home_rows, capacity);
            const uint32_t cut = from - from % npf_copy_tokens;
            // A contiguous final turn can reach into the previous chunk.
            // A restored fork cannot supply those upper-layer entries.
            const bool short_prior = made_rings == TT_DSV41_BACKBONE_LAYERS && goes_on && from > anchor &&
                                     !fork && npf_short_prior(in_chunk);
            const auto read_rings = [&](uint32_t place) {
                sources.back().first = anchor;
                std::vector<NpfInplaceRing> rings =
                    npf_inplace_make_rings(home_chips, run, made_rings, place, end, anchor, home_rows);
                constexpr uint32_t rewind = TT_DSV41_WINDOW + npf_start_grain;
                if (short_prior && in_chunk < rewind) {
                    // The end cast holds only the new rows. Prepend the
                    // missing 64 or 128 from this slot's incoming carry.
                    for (uint32_t l = 0; l < made_rings; ++l) {
                        const uint32_t lap = place * run.layers + l;
                        const auto before = npf_carry_place(home_chips, home_rows, run.layers, lap, 0u);
                        const auto at = npf_ring_place(home_chips, home_rows, run.layers, lap, in_chunk);
                        rings[l] = npf_inplace_ring_joined(before, rewind - in_chunk, at);
                    }
                }
                if (previous) {
                    for (uint32_t l = 0; l < made_rings; ++l)
                        rings[l] = {npf_carry_place(home_chips, home_rows, run.layers, place * run.layers + l, in_chunk / home_rows)};
                }
                return rings;
            };
            NpfEarlyRead partial;
            posted.early_layers = NpfEarlyRead::layers(made_rings);
            const uint32_t early_state = posted.early_layers;
            static const bool stage_ends = [] {
                const char *s = std::getenv("TT_LAB_NPF_EARLY_ENDS");
                return s && std::string_view(s) == "1";
            }();
            uint32_t staged = 0u;
            std::vector<uint32_t> predicted;
            if (stage_ends && ends.most && !npf_read_timed() &&
                (early_state || made_rings == 20u) && end - start >= home_rows) {
                // Predict only metadata. Leave the real session, pool and opening counts untouched.
                Dsv41PfSession plan;
                plan.forks = of.forks;
                plan.opening = of.opening;
                plan.shared = of.shared;
                npf_inplace_forks_keep(plan, ends.most, start, end, ask.fork_rows, ends.spare.size(), false);
                for (const auto &point : plan.forks) {
                    if (point.positions > start && point.positions < end &&
                        (point.positions - start) % home_rows == 0u &&
                        !npf_inplace_ends_find(ends, session, point.positions)) {
                        predicted.push_back((point.positions - start) / home_rows);
                    }
                }
                if (!predicted.empty() && !early_state) posted.early_layers = 14u;
            }
            if (posted.early_layers) {
                posted.early = [&](uint32_t slot) {
                    if (early_state) partial.read(api, read_rings(slot), sources, cut, end, early_state);
                    if (!predicted.empty()) {
                        // The all-chip barrier covers all earlier carries. Each layer has its own slot.
                        staged = std::min(ends.layers, posted.early_layers);
                        room.homes = predicted;
                        npf_inplace_ends_read(api, home_chips, home_rows, run.layers, ends.layers, slot,
                                             room, 0u, staged);
                    }
                };
            }
            const uint32_t place =
                launch({std::span<const int32_t>(words, ids.size()), start, run.layers,
                        end - start == capacity && !narrow ? 0u : end, posted, upper, make.image_rows});
            npf_finish_lists(held, session); // Split posts have no preparation callback.
            if (lays) {
                const auto ms = [](Clock::time_point since, Clock::time_point until) {
                    return 1e3 * std::chrono::duration<double>(until - since).count();
                };
                const double written = ms(lay_placed, lay_written);
                std::printf("npf in place lay: session %u, a state of %u positions: cut %.1f ms, placed %.1f ms, "
                            "written %zu B in %.1f ms (%.2f GB/s), posted %.1f ms%s\n",
                            session, start, ms(lay_began, lay_cut), ms(lay_cut, lay_placed), lay_bytes.laid, written,
                            written > 0.0 ? double(lay_bytes.laid) / written / 1e6 : 0.0, ms(lay_written, launched),
                            lay_bytes.pulled ? (", " + std::to_string(lay_bytes.pulled) +
                                                " B of it staged for the chips' pullers")
                                                   .c_str()
                                             : "");
            }
            // A make reads what it added: behind a state, joined to it. A read is from a main KV chunk's first
            // entry: behind a state that ends inside one it is from that chunk's first position, rows the turn made
            // again, joined to the state cut there (npf_inplace_state_cut).
            const NpfInplaceParts added =
                partial.added ? partial.finish(api) : npf_inplace_parts_read(api, read_rings(place), sources, cut, end);
            of.state = cut ? npf_inplace_state_joined(npf_inplace_state_cut(std::move(*of.state), cut), added, words)
                           : npf_inplace_state(added, words);
            // A contiguous final chunk runs upper laps over its predecessor's
            // retained encoder rows too. The tail-ring program includes one
            // extra grain in that reach. Never assume this for a restored fork.
            static const bool prior_tail = [] {
                const char *s = std::getenv("TT_LAB_NPF_PRIOR_TAIL");
                return s && std::string_view(s) == "1";
            }();
            const bool prior = prior_tail && goes_on && from > anchor && !fork;
            const bool extended = made_rings == TT_DSV41_BACKBONE_LAYERS && npf_tail_ring(in_chunk) &&
                                  (prior || in_chunk == end || in_chunk >= npf_inplace_fork_reach + npf_start_grain);
            const bool wrapped = made_rings == TT_DSV41_BACKBONE_LAYERS && end - start == capacity &&
                                 npf_previous_wrap(in_chunk, capacity);
            of.engine = npf_inplace_kept(added, previous || extended || wrapped || short_prior);
            // The chunk's ends the session keeps, off the chips where the laps left them.
            const Clock::time_point keeps = Clock::now();
            const uint32_t lost = npf_inplace_session_kept(of, session, start, ask.fork_rows, ends, room);
            const size_t kept = room.kept.size();
            const size_t kept_bytes = npf_inplace_ends_keep(api, home_chips, home_rows, run.layers, place, start,
                                                            *of.state, session, ends, room, staged, predicted);
            if (staged && std::getenv("TT_LAB_NPF_OVERLAP_PROFILE")) {
                std::printf("overlap ends layers=%u homes=%zu match=%u\n", staged, predicted.size(),
                            unsigned(predicted == room.homes));
            }
            const size_t used = npf_inplace_ends_used(ends);
            std::printf("npf in place make: session %u keeps %zu ends of its chunk from position %u, %zu in all: the "
                        "rings of %zu off the chips, %zu B in %.1f ms; the pool holds %zu ends, %zu B, in its %u "
                        "places\n",
                        session, kept, start, of.forks.size(), room.homes.size(), kept_bytes,
                        1e3 * std::chrono::duration<double>(Clock::now() - keeps).count(), used,
                        used * npf_inplace_end_bytes(ends.layers), ask.fork_places);
            unkept(session, lost);
            make.at(Dsv41PfMakeStage::read);
            make.host.seen = std::chrono::duration<double>(ended - launched).count();
            make.host.reads = std::chrono::duration<double>(Clock::now() - ended).count();
            if (lays) {
                make.laps = {{floored      ? "the held state's encoder's rings laid, the make's laps the encoder's"
                              : fork_start ? "a kept end's encoder's rings laid, the make's upper laps on its own rows"
                                           : "the held state laid",
                              laid}};
            }
            if (made_rings == run.layers || (dsv41_pf_chunk_yield() && active_bank && make.more)) {
                publish_lists(of, home_chips);
                if (active_bank) extents[active_bank].generation = of.resident_lists;
            }
            if (narrow) on_chips.reset();
            else on_chips = session;
            of.restored = false;
            make.made = &*of.state;
        };
        // A session begun again from a kept end holds a state the chips do not.
        const Dsv41PfForker forker = [&](uint32_t to, uint32_t of, uint32_t most) {
            const Dsv41PfSession &source = held.at(of);
            if (most && most == npf_inplace_tail_floor(source)) {
                const bool previous = most < npf_start_floor(uint32_t(source.state->tokens.size() - 1u));
                const auto fork_start = std::chrono::steady_clock::now();
                const char *mode = std::getenv("TT_LAB_NPF_DEFER_LISTS");
                const bool later = mode && std::string_view(mode) == "1" && NpfAppendRoom::enabled() &&
                                   most >= 32768u && to != of && !source.restored && bank_for(source.resident_lists);
                Dsv41UserState restored = npf_inplace_checkpoint(*source.state, source.engine, previous, later);
                if (std::getenv("TT_LAB_NPF_OVERLAP_PROFILE")) {
                    const auto took = std::chrono::steady_clock::now() - fork_start;
                    std::printf("npf tail copy: start=%u us=%.1f\n", most, std::chrono::duration<double, std::micro>(took).count());
                }
                // This verified same-tenant checkpoint can take the donor's resident
                // lists. The parent keeps its canonical host state. Only one branch
                // can claim the device pages, including between admission and dispatch.
                const uint64_t donor = source.resident_lists;
                const bool transfer = !source.restored && bank_for(donor) != 0u;
                if (transfer) {
                    held.at(of).resident_lists = 0u;
                    if (on_chips == of) on_chips.reset();
                }
                Dsv41PfSession &target = held.at(to);
                dsv41_pf_session_empty(target);
                target.state = std::move(restored);
                target.shared = most;
                if (later) target.list_parent = of;
                target.restored = !transfer;
                target.resident_lists = transfer ? donor : 0u;
                npf_inplace_ends_settle(ends, held);
                if (on_chips == to) on_chips.reset();
                forked.at(to) = 0u;
                std::printf("npf tail fork: session %u started from all layer windows at %u\n", to, most);
                return most;
            }
            const uint32_t begun = npf_inplace_session_fork(held, ends, to, of, most);
            on_chips = begun != 0u && on_chips == to ? std::nullopt : on_chips;
            forked.at(to) = begun;
            unkept(to, begun != 0u && held.at(to).forks.empty() ? 1u : 0u);
            return begun;
        };
        // A turn's homes in a make of several (Dsv41PfPacker's homes): its chunk's rows from its start, in whole homes,
        // two or more, a chunk's at the most, the ring at its end on a home that holds none of them (npf_part_homes).
        // It is a make from position 0, or a turn behind its session's state that the host lays again with a ring of
        // each of the chunk's layers (npf_inplace_made_state_rings): its rows then read nothing of a chunk before on
        // the chips or of another request's homes (NpfChunkPart). A turn
        // behind an encoder checkpoint must regenerate the full upper
        // history, including the preceding grain retained for tail edits.
        const uint32_t ringed = npf_inplace_made_state_rings(run.upper_laps);
        const auto pack_fork = [&](uint32_t session, uint32_t from, uint32_t end) {
            static const bool enabled = [] {
                const char *s = std::getenv("TT_LAB_NPF_PACK_FORK");
                return s && std::string_view(s) == "1";
            }();
            const auto &of = held.at(session);
            return enabled && ringed == TT_DSV41_BACKBONE_LAYERS && of.state &&
                   of.state->windows.size() == npf_pipe_max_layers && from % npf_start_grain == 0u &&
                   npf_inplace_fork_starts(forked.at(session), from, end) &&
                   end - from >= npf_inplace_fork_reach + npf_start_grain &&
                   npf_inplace_fork_counts_own(from, end);
        };
        const auto pack_homes = [&](uint32_t session, uint32_t from, uint32_t end) {
            const Dsv41PfSession &of = held.at(session);
            const uint32_t stands = of.state ? uint32_t(of.state->tokens.size()) - 1u : 0u;
            const bool laid = from == 0u || (from == stands && npf_start_from(from) &&
                ((forked.at(session) == 0u && of.state->windows.size() == ringed) || pack_fork(session, from, end)));
            const uint32_t start = from == 0u ? 0u : npf_start_floor(from);
            if (end <= from) return 0u;
            uint32_t homes = npf_part_homes(end - start, run.rows, run.homes);
            if (!homes && npf_short_pack()) homes = npf_short_homes(end - start, run.rows, run.homes);
            return laid && end % floor == 0u && from % floor == 0u ? homes : 0u;
        };
        // Requests made in one make (Dsv41PfPacker's make; a list of one is the maker's call), each its prompt's last
        // make over its own homes of the chunk (NpfChunkPart), the last's homes past its end the chunk's padding: from
        // position 0, or a turn from its held state's end's floor (npf_start_floor), the state laid onto its own homes
        // alone (npf_inplace_parts_lay of a lay each, one pull stage for them all, a set its stage does not hold
        // written whole by the host). The chunk's posts name the lay's upper laps, each request's over its own homes.
        // Behind it each request's state is read off its own homes and joined to its session's, and its session keeps
        // the ends its homes hold, as a make of its own does: the state it would have made alone. The chips then hold
        // no session's state as a chunk of its own leaves it, so the next make of any of them lays its state again.
        // Keep scratch across launches. A lane never needs more interior
        // checkpoints than its own home count or the per-chunk upper bound.
        std::vector<NpfInplaceEndsRoom> lane_rooms;
        const auto pack_make = [&](std::vector<Dsv41PfPacked> &packed) {
            if (packed.size() == 1u) {
                maker(*packed[0].ids, packed[0].session, packed[0].from, *packed[0].make);
                return;
            }
            std::vector<NpfChunkPart> parts;
            std::vector<bool> from_fork;
            std::vector<std::span<const int32_t>> prompts;
            for (size_t n = 0; n < packed.size(); ++n) {
                const Dsv41PfPacked &one = packed[n];
                const uint32_t end = uint32_t(one.ids->size()) - 1u, homes = pack_homes(one.session, one.from, end);
                const uint32_t next = parts.empty() ? 0u : parts.back().first_home + parts.back().homes;
                const bool last = n + 1u == packed.size();
                if (homes == 0u || one.first_home != next || one.homes < homes || (!last && one.homes != homes) ||
                    one.make->more || one.make->image_rows || one.make->from != nullptr) {
                    throw std::runtime_error(
                        "npf in place make: a packed request of session " + std::to_string(one.session) +
                        ", a state of " + std::to_string(end) + " positions from " + std::to_string(one.from) +
                        " over " + std::to_string(one.homes) + " homes from home " + std::to_string(one.first_home) +
                        ", is not its prompt's last make of text over the whole homes its rows "
                        "take after the request before's, the last's past them the chunk's");
                }
                from_fork.push_back(pack_fork(one.session, one.from, end));
                const uint32_t start = one.from == 0u ? 0u : npf_start_floor(one.from), rows = end - start;
                parts.push_back(
                    {one.first_home, one.homes, uint32_t(n), start, rows == one.homes * run.rows ? 0u : rows});
                prompts.push_back({(const int32_t *)one.ids->data(), one.ids->size()});
            }
            npf_chunk_parts_hold(parts, run.homes, run.rows);
            // Keep the admitted set and order. Try a second partition into
            // 128-row homes, including the last lane's padding. Publish it
            // atomically only if every ring is clear and no resident donor
            // would need a new full restore.
            const auto partition = [&] {
                if (!npf_dual_program() || std::ranges::find(from_fork, true) != from_fork.end()) return false;
                std::vector<NpfChunkPart> plan = parts;
                uint32_t next = 0;
                for (size_t n = 0; n < plan.size(); ++n) {
                    auto &part = plan[n];
                    const uint32_t rows = npf_chunk_part_end(parts[n], run.rows) - part.position;
                    uint32_t count = npf_part_homes(rows, 128u, run.homes);
                    if (!count && npf_short_pack()) count = npf_short_homes(rows, 128u, run.homes);
                    if (!count || next + count > run.homes) return false;
                    if (n + 1u == plan.size()) count = run.homes - next;
                    if (!npf_part_ring_clear(count, 128u, rows)) return false;
                    part.first_home = next;
                    part.homes = count;
                    part.end_rows = rows == count * 128u ? 0u : rows;
                    next += count;
                    if (!packed[n].from) continue;
                    const auto &of = held.at(packed[n].session);
                    const auto bank = lane_banks ? bank_for(of.resident_lists) : 0u;
                    const uint32_t pages = (part.position + count * 128u + positions_per_page - 1u) / positions_per_page;
                    if (bank && pages <= extents[bank].pages) continue;
                    if ((bank || has_lists(of, npf_inplace_part_chips(home_chips, parts[n]))) &&
                        !has_lists(of, npf_inplace_part_chips(home_chips, part))) return false;
                }
                npf_chunk_parts_hold(plan, run.homes, 128u);
                parts.swap(plan);
                for (size_t n = 0; n < parts.size(); ++n) {
                    packed[n].first_home = parts[n].first_home;
                    packed[n].homes = parts[n].homes;
                }
                return true;
            };
            const bool narrow = partition();
            const uint32_t home_rows = narrow ? 128u : run.rows;
            if (npf_dual_program()) std::printf("npf dispatch %u pack %zu\n", home_rows, packed.size());
            // Packed lanes all use page zero as their origin. Bound writes by the
            // furthest lane start plus a whole padded launch, including the final
            // lane's unused homes. Positive extents starting past it are untouched.
            uint32_t invalidate = bank_count;
            if (std::getenv("TT_LAB_NPF_KEEP_EXTENTS")) {
                uint32_t last = 0;
                for (const auto &part : parts) {
                    last = std::max(last, part.position);
                }
                invalidate = (last + npf_inplace_make_most + positions_per_page - 1u) / positions_per_page;
            }
            if (!lane_banks) select_bank(0u, invalidate);
            for (const Dsv41PfPacked &one : packed) {
                if (one.from == 0u) {
                    dsv41_pf_session_empty(held.at(one.session));
                }
            }
            npf_inplace_ends_settle(ends, held);
            bool lays = false;
            for (const Dsv41PfPacked &one : packed) {
                Dsv41PfSession &of = held.at(one.session);
                forked.at(one.session) = 0u;
                if (one.from != 0u) {
                    // The session's rows are its positions': the step's token its state names is this turn's.
                    of.state->tokens.back() = (*one.ids)[one.from];
                    lays = true;
                }
                one.make->at(Dsv41PfMakeStage::opened);
            }
            on_chips = std::nullopt;
            Clock::time_point launched, ended;
            double laid = 0.0;
            NpfInplaceMake posted{false,
                                  [&] {
                                      for (const Dsv41PfPacked &one : packed) {
                                          one.make->at(Dsv41PfMakeStage::laid);
                                      }
                                      launched = Clock::now();
                                  },
                                  [&] {
                                      for (const Dsv41PfPacked &one : packed) {
                                          one.make->at(Dsv41PfMakeStage::ended);
                                      }
                                      ended = Clock::now();
                                  }};
            posted.narrow = narrow;
            const uint32_t upper = npf_inplace_make_upper(run.upper_laps, false, false);
            const uint32_t made_rings = npf_inplace_made_state_rings(upper);
            // Each request's chips, and a turn's lay: its rings at its first home's carry of the chunk and its sources'
            // lists to its start on each of its homes.
            std::vector<std::vector<uint32_t>> chips(packed.size());
            std::vector<std::vector<NpfInplaceRing>> carries(packed.size());
            std::vector<std::vector<NpfInplaceSource>> laid_sources(packed.size());
            std::vector<NpfInplaceParts> laid_parts(packed.size());
            for (size_t n = 0; n < packed.size(); ++n) {
                chips[n] = npf_inplace_part_chips(home_chips, parts[n]);
            }
            std::vector<bool> resident(packed.size());
            for (size_t n = 0; n < packed.size(); ++n) {
                const auto &of = held.at(packed[n].session);
                const auto &lane = chips[n];
                // An encoder checkpoint needs a fresh lay even if a previous
                // user still owns the lists at these chip addresses.
                if (from_fork[n]) continue;
                resident[n] = packed[n].from && has_lists(of, lane);
                if (!lane_banks || !packed[n].from || of.restored) continue;
                // Only a complete generation can move to arbitrary homes.
                // Reuse a packed generation only on a subset of its own chips.
                const uint32_t bank = bank_for(of.resident_lists);
                const uint32_t pages = (parts[n].position + parts[n].homes * home_rows +
                                        positions_per_page - 1u) / positions_per_page;
                if (bank && pages <= extents[bank].pages) {
                    parts[n].source_page = bank;
                    resident[n] = true;
                } else if (resident[n] && active_bank == bank_count &&
                           lane_pages[lane.front()] + pages <= bank_count) {
                    parts[n].source_page = lane_pages[lane.front()];
                } else {
                    resident[n] = false;
                }
            }
            owner.fill(0);
            if (lane_banks) {
                // Snapshot every donor before invalidation. Writes are confined to
                // disjoint chips but break any overlapping all-chip generation.
                // Mark a mixed map so the next solo launch rewrites all tables.
                active_bank = bank_count;
                for (const auto &part : parts) {
                    const uint32_t begin = part.source_page;
                    const uint32_t limit = begin + (part.position + part.homes * home_rows +
                                                    positions_per_page - 1u) / positions_per_page;
                    if (limit > bank_count) throw std::logic_error("packed lane outside list arena");
                    for (uint32_t b = 1; b < limit; ++b) {
                        if (b + extents[b].pages > begin) extents[b] = {};
                    }
                }
                for (size_t n = 0; n < packed.size(); ++n) {
                    const uint32_t page = parts[n].source_page;
                    for (uint32_t chip : chips[n]) lane_pages.at(chip) = page;
                    auto lists = ordinary_sources;
                    for (size_t slot = 0; slot < lists.size(); ++slot) {
                        map_source(lists[slot], page);
                        const auto &cache = lists[slot].caches;
                        for (uint32_t chip : chips[n])
                            npf_write_tables(api, chip, uint32_t(slot), cache.kv, cache.index);
                    }
                }
            }
            NpfInplaceLayBytes lay_bytes{0u, 0u};
            Clock::time_point lay_written;
            if (lays) {
                posted.before = [&](uint32_t place) {
                    const Clock::time_point began = Clock::now();
                    std::vector<NpfInplaceLay> turns;
                    std::vector<NpfInplaceLaidPiece> windows;
                    const char *joint = std::getenv("TT_LAB_NPF_JOINT_WINDOWS");
                    const bool together = joint && std::string_view(joint) == "1";
                    const char *parallel = std::getenv("TT_LAB_NPF_SHORT_LANES");
                    std::array<bool, npf_pack_most> converted{};
                    if (use_direct_lists && parallel && std::string_view(parallel) == "1") {
                        // Only complete, nonresident short lanes use this pass.
                        // Resolve any borrowed lists before concurrent read-only access.
                        size_t count = 0;
                        for (size_t n = 0; n < packed.size(); ++n) {
                            const auto &one = packed[n];
                            if (!one.from || one.from >= 16384u || resident[n] || from_fork[n]) continue;
                            const auto &of = held.at(one.session);
                            if (of.state->windows.size() != run.layers ||
                                of.state->tokens.size() != size_t(one.from) + 1u) continue;
                            npf_finish_lists(held, one.session);
                            converted.at(n) = true;
                            ++count;
                        }
                        if (count) {
                            dsv41_pf_parallel(packed.size(), [&](size_t n) {
                                if (!converted[n]) return;
                                const auto &of = held.at(packed[n].session);
                                lane_lists.at(n).convert(*of.state, of.engine, true);
                            });
                        }
                    }
                    for (size_t n = 0; n < packed.size(); ++n) {
                        const Dsv41PfSession &of = held.at(packed[n].session);
                        if (packed[n].from == 0u) {
                            continue;
                        }
                        if (!resident[n] && !converted[n]) npf_finish_lists(held, packed[n].session);
                        if (resident[n]) {
                            const auto &carry = carries_on_chip.at(chips[n].front());
                            if (!narrow && carry.generation == of.resident_lists && carry.next_place == place) {
                                std::printf("npf resident lists: session %u from %u, 0 list bytes restored, 0 window bytes\n",
                                            packed[n].session, packed[n].from);
                                continue;
                            }
                            const auto rings = npf_inplace_start_places(chips[n], home_rows, run.layers, made_rings, place);
                            // Disjoint lanes. Keep the backing rows alive through the common write and readback.
                            const size_t bytes = together
                                ? npf_inplace_window_pieces(*of.state, of.engine, rings, laid_parts[n].carried, windows)
                                : npf_inplace_lay_windows(api, *of.state, of.engine, rings);
                            lay_bytes.laid += bytes;
                            std::printf("npf resident lists: session %u from %u, 0 list bytes restored, %zu window bytes\n",
                                        packed[n].session, packed[n].from, bytes);
                            continue;
                        }
                        const bool direct = converted[n] ||
                            (use_direct_lists && packed[n].from >= 16384u && packed[n].from <= 131072u &&
                             !from_fork[n] && of.state->windows.size() == run.layers &&
                             of.state->tokens.size() == size_t(packed[n].from) + 1u);
                        if (direct && !converted[n]) {
                            lane_lists.at(n).convert(*of.state, of.engine);
                        } else if (!direct) {
                            laid_parts[n] =
                                npf_inplace_parts_placed(npf_inplace_start_parts(*of.state, of.engine), run.layers);
                        }
                        if (from_fork[n]) {
                            auto &rings = laid_parts[n].carried;
                            rings.resize(made_rings, std::vector<uint8_t>(rings.at(0).size()));
                            if (std::getenv("TT_LAB_NPF_SCHEDULE_TRACE"))
                                std::printf("npf pack fork lane=%zu from=%u rows=%u\n", n, packed[n].from,
                                            npf_chunk_part_end(parts[n], home_rows) - parts[n].position);
                        }
                        carries[n] = npf_inplace_start_places(chips[n], home_rows, run.layers, made_rings, place);
                        laid_sources[n] = npf_inplace_state_sources(chips[n], run.layers, home_rows, 0u);
                        turns.push_back({carries[n], laid_sources[n],
                                         direct ? lane_lists.at(n).parts : laid_parts[n], direct});
                        if (direct && std::getenv("TT_LAB_NPF_SCHEDULE_TRACE"))
                            std::printf("npf pack lists lane=%zu from=%u\n", n, packed[n].from);
                    }
                    if (!windows.empty()) {
                        npf_inplace_write_pieces(api, npf_inplace_pieces_in_turn(windows));
                    }
                    if (!turns.empty()) {
                        const auto written = npf_inplace_parts_lay(api, turns, run.pull ? &pull : nullptr, place);
                        lay_bytes.laid += written.laid;
                        lay_bytes.pulled = written.pulled;
                    }
                    lay_written = Clock::now();
                    laid = std::chrono::duration<double>(lay_written - began).count();
                };
            }
            if (lays && NpfAppendRoom::enabled()) {
                posted.prepare = [&] {
                    NpfAppendRoom room_for_lists;
                    for (size_t n = 0; n < packed.size(); ++n) {
                        if (!packed[n].from) continue;
                        const auto end = npf_chunk_part_end(parts[n], home_rows);
                        npf_finish_lists(held, packed[n].session, end);
                        room_for_lists.take(held.at(packed[n].session), end);
                    }
                    room_for_lists.reserve();
                };
            }
            static const bool early_pack = [] {
                const char *s = std::getenv("TT_LAB_NPF_PACK_ENDS");
                return s && std::string_view(s) == "1";
            }();
            std::vector<NpfEarlyRead> partial(packed.size());
            const auto read_lane = [&](size_t n, uint32_t place, uint32_t ready) -> NpfInplaceParts {
                const Dsv41PfPacked &one = packed[n];
                const uint32_t start = parts[n].position, end = npf_chunk_part_end(parts[n], home_rows);
                std::vector<NpfInplaceRing> rings =
                    npf_inplace_packed_ring_places(chips[n], home_rows, run.layers, made_rings, end, start, place);
                auto own = npf_inplace_state_sources(chips[n], run.layers, home_rows, start);
                if (parts[n].source_page) {
                    for (auto &list : own) map_source(list, parts[n].source_page);
                }
                const uint32_t cut = one.from - one.from % npf_copy_tokens;
                if (!ready) return npf_inplace_parts_read(api, rings, own, cut, end);
                partial[n].read(api, std::move(rings), own, cut, end, ready);
                return {};
            };
            posted.early_layers = NpfEarlyRead::layers(made_rings);
            std::vector<std::vector<uint32_t>> predicted;
            bool staged = false;
            if (early_pack && ends.most && ends.layers && ends.layers < posted.early_layers) {
                if (lane_rooms.size() < packed.size()) lane_rooms.resize(packed.size());
                predicted.resize(packed.size());
                size_t total = 0;
                for (size_t n = 0; n < packed.size(); ++n) {
                    const uint32_t start = parts[n].position, end = npf_chunk_part_end(parts[n], home_rows);
                    const uint32_t capacity = std::min(chunk_reads, uint32_t(chips[n].size()));
                    if (lane_rooms[n].records.size() < size_t(capacity) * ends.layers * npf_inplace_end_records_bytes)
                        lane_rooms[n] = npf_inplace_ends_room(capacity, ends.layers);
                    const auto &of = held.at(packed[n].session);
                    Dsv41PfSession plan;
                    plan.forks = of.forks;
                    plan.opening = of.opening;
                    plan.shared = of.shared;
                    npf_inplace_forks_keep(plan, ends.most, start, end, ask.fork_rows, ends.spare.size(), false);
                    for (const auto &point : plan.forks) {
                        if (point.positions > start && point.positions < end &&
                            (point.positions - start) % home_rows == 0u &&
                            !npf_inplace_ends_find(ends, packed[n].session, point.positions)) {
                            predicted[n].push_back((point.positions - start) / home_rows);
                        }
                    }
                    total += predicted[n].size();
                }
                if (total) {
                    posted.checkpoint_layers = ends.layers;
                    posted.checkpoints = [&](uint32_t slot) {
                        std::vector<NpfInplacePiece> pieces;
                        for (size_t n = 0; n < packed.size(); ++n) {
                            auto &scratch = lane_rooms[n];
                            scratch.homes = predicted[n];
                            npf_inplace_ends_pieces(chips[n], home_rows, run.layers, ends.layers, slot, scratch);
                            pieces.insert(pieces.end(), scratch.pieces.begin(), scratch.pieces.end());
                        }
                        npf_inplace_read_pieces(api, pieces);
                        staged = true;
                    };
                }
            }
            if (posted.early_layers) {
                posted.early = [&](uint32_t slot) {
                    for (size_t n = 0; n < packed.size(); ++n) read_lane(n, slot, posted.early_layers);
                };
            }
            const uint32_t place =
                launch({std::span<const int32_t>(), 0u, run.layers, 0u, posted, upper, nullptr, prompts, parts});
            for (const auto &one : packed) npf_finish_lists(held, one.session);
            if (lays) {
                std::printf(
                    "npf in place lay: a make of %zu requests, its turns' states laid each onto its own homes: "
                    "%zu B in %.1f ms (%.2f GB/s), posted %.1f ms%s\n",
                    packed.size(), lay_bytes.laid, 1e3 * laid, laid > 0.0 ? double(lay_bytes.laid) / laid / 1e9 : 0.0,
                    1e3 * std::chrono::duration<double>(launched - lay_written).count(),
                    lay_bytes.pulled
                        ? (", " + std::to_string(lay_bytes.pulled) + " B of it staged for the chips' pullers").c_str()
                        : "");
            }
            std::string said;
            for (size_t n = 0; n < packed.size(); ++n) {
                const Dsv41PfPacked &one = packed[n];
                Dsv41PfSession &of = held.at(one.session);
                const uint32_t start = parts[n].position, end = npf_chunk_part_end(parts[n], home_rows);
                const int32_t *words = prompts[n].data();
                // What the request added, off its own homes: behind a state, joined to it from a main KV chunk's first
                // entry, as a make of its own reads it.
                const uint32_t cut = one.from - one.from % npf_copy_tokens;
                const NpfInplaceParts added = partial[n].added ? partial[n].finish(api) : read_lane(n, place, 0u);
                of.state =
                    cut ? npf_inplace_state_joined(npf_inplace_state_cut(std::move(*of.state), cut), added, words)
                        : npf_inplace_state(added, words);
                // Checkpoint lanes also proved the extra grain in pack_fork.
                of.engine = npf_inplace_kept(added, made_rings == TT_DSV41_BACKBONE_LAYERS &&
                                                  npf_tail_ring(end - start));
                of.restored = false;
                publish_lists(of, chips[n]);
                if (keep_lists && home_rows != 128u && !parts[n].end_rows) {
                    carries_on_chip.at(chips[n].front()) = {of.resident_lists, (place + 1u) % npf_inplace_run_chunks};
                }
                // The ends its homes hold that its session keeps, off the chips where the laps left them.
                // Recompute retention in session order after the final barrier.
                // A changed spare count can change which checkpoints survived.
                auto &scratch = staged ? lane_rooms[n] : room;
                const uint32_t lost = npf_inplace_session_kept(of, one.session, start, ask.fork_rows, ends, scratch);
                const size_t kept = scratch.kept.size();
                const std::vector<uint32_t> none;
                const auto &expected = staged ? predicted[n] : none;
                npf_inplace_ends_keep(api, chips[n], home_rows, run.layers, place, start, *of.state, one.session, ends,
                                      scratch, staged ? ends.layers : 0u, expected);
                if (staged && std::getenv("TT_LAB_NPF_OVERLAP_PROFILE"))
                    std::printf("overlap pack lane=%zu homes=%zu match=%u\n", n, expected.size(),
                                unsigned(expected == scratch.homes));
                unkept(one.session, lost);
                said += (n ? "; session " : "session ") + std::to_string(one.session) + " on homes " +
                        std::to_string(parts[n].first_home) + " to " +
                        std::to_string(parts[n].first_home + parts[n].homes - 1u) + " from position " +
                        std::to_string(start) + " to " + std::to_string(end) + ", " + std::to_string(kept) +
                        " ends kept";
            }
            for (const Dsv41PfPacked &one : packed) {
                one.make->at(Dsv41PfMakeStage::read);
                one.make->host.seen = std::chrono::duration<double>(ended - launched).count();
                one.make->host.reads = std::chrono::duration<double>(Clock::now() - ended).count();
                if (one.from != 0u) {
                    one.make->laps = {{"the held states laid, each onto its own homes", laid}};
                }
                one.make->made = &*held.at(one.session).state;
            }
            std::printf("npf in place make: %zu requests in one chunk of the table's chunk %u: %s; the pool holds %zu "
                        "ends\n",
                        packed.size(), place, said.c_str(), npf_inplace_ends_used(ends));
        };
        Dsv41PfPacker packer{pack_homes, pack_make};
        if (keep_lists) {
            packer.resident = [&](uint32_t session, uint32_t first, uint32_t count) {
                const auto &of = held.at(session);
                const auto chips = std::span(home_chips).subspan(first, count);
                return of.resident_lists && !of.restored && std::ranges::all_of(chips, [&](uint32_t chip) {
                    return owner.at(chip) == of.resident_lists;
                });
            };
        }
        const char *balance = std::getenv("TT_LAB_NPF_BALANCE_PACK");
        if (balance && std::string_view(balance) == "1" && npf_dual_program() && keep_lists && lane_banks) {
            packer.movable = [&](uint32_t session, uint32_t from, uint32_t end) -> uint32_t {
                const auto &of = held.at(session);
                const uint32_t bank = bank_for(of.resident_lists);
                if (!from || !bank || of.restored || end <= from) return 0u;
                const uint32_t start = npf_start_floor(from);
                // Allow the largest possible padding in the last lane of either pack.
                if (start + run.homes * 128u > extents[bank].pages * positions_per_page) return 0u;
                uint32_t count = npf_part_homes(end - start, 128u, run.homes);
                if (!count && npf_short_pack()) count = npf_short_homes(end - start, 128u, run.homes);
                return count;
            };
        }
        serve(maker, forker, packer, held);
    };
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
        if (early) {
            const std::vector<uint32_t> home_chips = npf_inplace_home_chips(grid, run.chips, run.homes);
            npf_pull_stage_open(early_stage,
                                npf_pull_stage_bytes(npf_inplace_state_sources(home_chips, run.layers, run.rows, 0u),
                                                     npf_inplace_make_chunks * npf_inplace_make_most));
        }
        npf_real_inplace_open(api, ports, grid, mhz, run,
                              [&](const NpfRealMaker &launch) { serving(api, grid, launch); });
    });
}

void run_dsv41_prefill_scan8_bench(uint32_t rows, uint32_t position, uint32_t ratio, uint32_t home, uint32_t doubled,
                                   uint32_t control) {
    run_galaxy_grid_bench([&](TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double) {
        const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
        dsv41_prefill_scan8_bench(api, step, ports, {rows, position, ratio, home, doubled, control});
    });
}

void run_dsv41_prefill_run_bench(size_t chip, uint32_t rows, uint32_t position, uint32_t ratio, uint32_t round_quads,
                                 uint32_t compressors, uint32_t teams, uint32_t stream_us, uint32_t lead_us,
                                 uint32_t stall_us, uint32_t sorted, uint32_t scan_control, uint32_t control,
                                 uint32_t walk_to, uint32_t lay_tile, std::optional<uint32_t> noc1_eighths) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        dsv41_prefill_run_bench(runtime.api, chip,
                                {rows, position, ratio, round_quads, compressors, teams, double(stream_us),
                                 double(lead_us), double(stall_us), sorted, scan_control, control, walk_to, lay_tile,
                                 noc1_eighths});
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_dsv41_moe_bench(size_t chips, uint32_t team, uint32_t flight, uint32_t passes, uint32_t busy, uint32_t dealt) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    try {
        if (chips == 0 || chips > runtime.chip_count) {
            throw std::runtime_error("dsv41 MoE: 1 to " + std::to_string(runtime.chip_count) + " chips");
        }
        dsv41_moe_bench(runtime.api, chips, team, flight, passes, busy, dealt);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_ep32_expert_bench(const std::vector<uint32_t> &tokens, uint32_t groups, size_t chip, bool profile) {
    TtFirmwareRuntime runtime;
    open_galaxy_runtime(runtime);
    TtSimApi &api = runtime.api;
    try {
        if (chip >= runtime.chip_count) {
            throw std::runtime_error("chip " + std::to_string(chip) + " is not open");
        }
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        const double mhz = tile_clock_mhz(api, chip, workers.front().coord);
        const double floor_us = ep32_floor_us(1);
        // Cycles of DRAM time for a strip of `bytes` when 8 readers take turns along each channel.
        const auto dram_cycles = [&](uint32_t bytes) {
            return double(bytes) * ep32_readers_per_channel * bh_dram_channels / (bh_dram_gbps * 1e3) * mhz;
        };
        const auto probe = [&](const char *what, uint32_t weights, uint32_t k_tiles, uint32_t count,
                               uint32_t layout = TT_EP32_INPUT_BLOCKS, uint32_t output = TT_EP32_OUTPUT_BF16) {
            const MatmulProbe p = matmul_probe_data(weights, k_tiles, count);
            const uint32_t cycles = run_ep32_matmul_probe(api, chip, workers.front().coord, p, layout, output, mhz);
            const double dram = dram_cycles(uint32_t(p.strip.size()));
            std::printf("matmul compute, %s strip (K %u) in L1, %2u tokens: %u cycles, %.0f%% of its DRAM time (%.0f "
                        "cycles); the outputs match the proxy\n",
                        what, k_tiles * TT_MVMUL_TILE_DIM, count, cycles, 100.0 * cycles / dram, dram);
        };
        for (uint32_t count : tokens) {
            probe("expert BFP8", TT_EP32_WEIGHTS_BFP8, TT_MVMUL_K_TILES, count);
        }
        probe("qkv BF16", TT_EP32_WEIGHTS_BF16, TT_MVMUL_K_TILES, 32u);
        probe("qkv BF16, tokens in pairs,", TT_EP32_WEIGHTS_BF16, TT_MVMUL_K_TILES, 32u, TT_EP32_INPUT_PAIRS);
        probe("O BF16", TT_EP32_WEIGHTS_BF16, TT_GPT_OSS_QUERY_WIDTH / TT_MVMUL_TILE_DIM / 8u, 32u);
        probe("router BF16 to FP32, a chip's users in pairs,", TT_EP32_WEIGHTS_BF16, TT_MVMUL_K_TILES, 4u,
              TT_EP32_INPUT_PAIRS, TT_EP32_OUTPUT_FP32);
        for (uint32_t count : tokens) {
            if (count > ep32_expert_max_tokens) {
                continue;
            }
            const Ep32Run run = run_ep32_experts(api, chip, workers, count, mhz);
            std::printf("experts, %2u tokens each: %.1f us, %.1f%% of the DRAM floor (%.1f us); %zu outputs match the "
                        "proxy\n",
                        count, run.us, 100.0 * floor_us / run.us, floor_us, run.checked);
        }
        // A group's experts share its readers' TT_EP32_READER_BLOCKS blocks.
        const uint32_t moe_tokens =
            std::min(TT_EP32_EXPERT_BLOCKS, TT_EP32_READER_BLOCKS * groups / TT_EP32_CHIP_EXPERTS) *
            TT_EP32_TOKEN_BLOCK;
        for (uint32_t count : tokens) {
            if (count > moe_tokens) {
                continue;
            }
            const Ep32Run run = run_ep32_moe(api, chip, workers, count, groups, mhz, profile);
            std::printf(
                "MoE (gate/up, SwiGLU, hidden layer gathered by hubs, down), %u reader groups, %2u tokens each: %.1f "
                "us, %.1f%% of the DRAM floor; %zu values match the proxy\n",
                groups, count, run.us, 100.0 * floor_us / run.us, run.checked);
        }
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
    close_tt_firmware_runtime(runtime);
}

void run_dsl_check(TtFirmwareBackend backend, const char *sim_path, TtMeshConfig mesh) {
    validate_mesh_config(mesh);
    if (mesh.chip_count() != 1) {
        throw std::runtime_error("dsl-check runs on one chip (--tiles 1 or 8)");
    }
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    try {
        start_dsl_firmware(runtime.api, mesh);
        check_dsl_matvec(runtime.api, mesh, false, 1);
        check_dsl_matvec(runtime.api, mesh, true, 2);
        stop_brisc_firmware(runtime.api, mesh);
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
}

void run_tt_firmware_proxy_check(TtFirmwareBackend backend, const char *sim_path, const char *requant_path,
                                 const GgufFile &file, int32_t token, size_t generation_limit, size_t layer_limit,
                                 TtMeshConfig mesh, bool dsl) {
    run_firmware_proxy_check(backend, sim_path, requant_path, file, token, generation_limit, layer_limit, mesh, dsl);
}

void run_device_proxy_check(const char *requant_path, const GgufFile &file, const int32_t *prompt_tokens,
                            size_t prompt_count, size_t layer_limit) {
    if (prompt_count == 0) {
        throw std::runtime_error("device proxy check needs at least one prompt token");
    }
    TtqFile requant(requant_path);
    if (layer_limit == 0 || layer_limit > requant.layer_count()) {
        layer_limit = requant.layer_count();
    }

    SimModelState proxy_state;
    init_sim_state(file, requant, prompt_count, proxy_state);
    SimModelState cpu_state;
    init_sim_state(file, requant, prompt_count, cpu_state, true, true);

    double sum_x_rel_rms = 0.0;
    double max_x_rel_rms = 0.0;
    double min_x_cosine = 1.0;
    size_t worst_x_token = 0;
    DeviceProxyCheckStats stats;

    const auto begin = std::chrono::steady_clock::now();
    for (size_t position = 0; position < prompt_count; ++position) {
        const auto token_begin = std::chrono::steady_clock::now();
        const CompareMetrics metrics = proxy_cpu_forward_token_check(proxy_state, cpu_state, prompt_tokens[position],
                                                                     position, layer_limit, stats);
        const auto token_end = std::chrono::steady_clock::now();
        sum_x_rel_rms += metrics.relative_rms_error;
        if (metrics.relative_rms_error > max_x_rel_rms) {
            max_x_rel_rms = metrics.relative_rms_error;
            worst_x_token = position;
        }
        min_x_cosine = std::min(min_x_cosine, metrics.cosine);
        std::printf("device proxy check token %zu/%zu: %.3f s, x cosine %.6f, rel RMS %.6g, max abs %.6g at %zu\n",
                    position + 1, prompt_count, seconds_since(token_begin, token_end), metrics.cosine,
                    metrics.relative_rms_error, double(metrics.max_abs_error), metrics.max_index);
    }

    proxy_finish_logits(proxy_state);
    cpu_finish_logits(cpu_state);
    const auto end = std::chrono::steady_clock::now();

    const int32_t proxy_top = sim_argmax(proxy_state.logits.data(), proxy_state.logits.size());
    const int32_t cpu_top = sim_argmax(cpu_state.logits.data(), cpu_state.logits.size());
    std::printf("device proxy check complete: %zu tokens, layers %zu/%zu, %.3f s, %.3f s/token\n", prompt_count,
                layer_limit, requant.layer_count(), seconds_since(begin, end),
                seconds_since(begin, end) / double(prompt_count));
    std::printf("x summary: avg rel RMS %.6g, max rel RMS %.6g at token %zu, min cosine %.6f\n",
                sum_x_rel_rms / double(prompt_count), max_x_rel_rms, worst_x_token + 1, min_x_cosine);
    if (stats.layers) {
        std::printf("RMSNorm approximation summary: avg rel RMS %.6g min cosine %.6f vs exact BF16-weight RMSNorm "
                    "on same inputs\n",
                    stats.rms_approx_rel_rms_sum / double(2 * stats.layers), stats.rms_approx_cosine_min);
        std::printf("layer drift summary: residual avg rel RMS %.6g min cosine %.6f; norm avg rel RMS %.6g "
                    "min cosine %.6f; MoE avg rel RMS %.6g min cosine %.6f\n",
                    stats.residual_rel_rms_sum / double(stats.layers), stats.residual_cosine_min,
                    stats.norm_rel_rms_sum / double(stats.layers), stats.norm_cosine_min,
                    stats.moe_rel_rms_sum / double(stats.layers), stats.moe_cosine_min);
        std::printf("expert selection summary: avg top-4 overlap %.3f/4, top-1 match %.3f\n",
                    double(stats.expert_overlap_sum) / double(stats.layers),
                    double(stats.expert_top1_matches) / double(stats.layers));
    }
    std::printf("CPU top token %d logit %.6g; device proxy top token %d logit %.6g%s\n", cpu_top,
                double(cpu_state.logits[size_t(cpu_top)]), proxy_top, double(proxy_state.logits[size_t(proxy_top)]),
                cpu_top == proxy_top ? ", top matches" : ", top differs");
    print_logit_diagnostics("device proxy", proxy_state.logits.data(), "CPU", cpu_state.logits.data(),
                            proxy_state.logits.size());
}

void run_device_proxy_generation(const char *requant_path, const GgufFile &file, const Tokenizer &tokenizer,
                                 const std::string &formatted_prompt, const int32_t *prompt_tokens, size_t prompt_count,
                                 size_t generation_limit) {
    if (prompt_count == 0) {
        throw std::runtime_error("device proxy needs at least one prompt token");
    }
    TtqFile requant(requant_path);
    const size_t layer_count = requant.layer_count();

    const size_t token_capacity = prompt_count + generation_limit;
    SimModelState state;
    init_sim_state(file, requant, token_capacity, state);

    const int32_t eos = int32_t(file.integer("tokenizer.ggml.eos_token_id"));
    std::array<char, 8192> decoded;

    const auto prefill_begin = std::chrono::steady_clock::now();
    for (size_t position = 0; position < prompt_count; ++position) {
        proxy_forward_token(state, prompt_tokens[position], position, layer_count);
    }
    proxy_finish_logits(state);
    const auto prefill_end = std::chrono::steady_clock::now();
    int32_t current_top = sim_argmax(state.logits.data(), state.logits.size());

    size_t decoded_tokens = 0;
    size_t decode_evaluations = 0;
    double decode_seconds = 0.0;
    std::cout << formatted_prompt << std::flush;
    for (size_t i = 0; i < generation_limit; ++i) {
        const int32_t next = current_top;
        if (next == eos) {
            break;
        }
        ++decoded_tokens;
        const size_t decoded_size = tokenizer.decode_to(next, decoded.data(), decoded.size(), true);
        std::fwrite(decoded.data(), 1, decoded_size, stdout);
        std::fflush(stdout);
        if (i + 1 < generation_limit) {
            const auto decode_begin = std::chrono::steady_clock::now();
            proxy_forward_token(state, next, prompt_count + i, layer_count);
            proxy_finish_logits(state);
            current_top = sim_argmax(state.logits.data(), state.logits.size());
            const auto decode_end = std::chrono::steady_clock::now();
            decode_seconds += seconds_since(decode_begin, decode_end);
            ++decode_evaluations;
        }
    }
    std::fputc('\n', stdout);

    const double prefill_seconds = seconds_since(prefill_begin, prefill_end);
    print_generation_stats(prompt_count, prefill_seconds, decoded_tokens, decode_evaluations, decode_seconds);
}

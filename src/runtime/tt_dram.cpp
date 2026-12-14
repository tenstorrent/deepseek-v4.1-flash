// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DRAM bench (dram_bench.h) over a Galaxy's chips: each chip's DRAM channels get the same number of readers, each a
// worker streaming its own range of the channel through the endpoint nearest it. Included by tt_backend.cpp.

constexpr uint8_t dram_bench_program[] = {
#include "dram_bench.inc"
};

constexpr uint32_t noc0_reg_base = 0xFFB20000u;
constexpr double bh_dram_gbps = 512.0;
// BH's NoC grid; a DRAM channel c has three endpoints, at translated x 17 + c / 4 and rows 12 + 3 (c % 4) + e, on
// physical column 0 (channels 0-3) or 9 (4-7) and the physical rows below, by translated row - 12.
constexpr uint32_t bh_noc_columns = 17, bh_noc_rows = 12;
constexpr uint32_t bh_dram_endpoint_rows[] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};

struct TensixWorker {
    uint32_t coord; // Translated.
    uint32_t x, y;  // Physical.
};

struct DramEndpoint {
    uint32_t coord; // Translated.
    uint32_t x, y;  // Physical.
};

struct DramReader {
    size_t worker;
    uint32_t channel;
    uint32_t index; // Among the channel's readers; its range of the channel.
    DramEndpoint endpoint;
};

// The chip's unharvested workers, from the NoC 0 translation tables of a worker every harvesting keeps (as
// configure_worker_placement reads them), each checked against its own NIU.
std::vector<TensixWorker> chip_workers(TtSimApi &api, size_t chip) {
    const uint32_t probe = 1u | 2u << 6;
    const auto reg = [&](uint32_t coord, uint32_t offset) {
        return read_u32(api, open_tile_reg(api, chip, coord, noc0_reg_base + offset));
    };
    if (!(reg(probe, 0x100u) & (1u << 14))) {
        throw std::runtime_error("chip " + std::to_string(chip) + " does not translate worker coordinates");
    }
    const uint32_t harvested_x = reg(probe, 0x108u), harvested_y = reg(probe, 0x110u);
    std::vector<TensixWorker> workers;
    for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
        const uint32_t px = (reg(probe, 0x118u + x / 6u * 4u) >> (x % 6u * 5u)) & 31u;
        if (px < 1u || px > 16u || px == 8u || px == 9u || ((harvested_x >> px) & 1u)) {
            continue;
        }
        for (uint32_t y = 2; y < bh_noc_rows; ++y) {
            const uint32_t coord = x | y << 6;
            if ((harvested_y >> y) & 1u) {
                continue;
            }
            if ((reg(coord, 0x44u) & 4095u) != (px | y << 6) || (reg(coord, 0x148u) & 4095u) != coord) {
                throw std::runtime_error("chip " + std::to_string(chip) + " worker " + std::to_string(x) + "," +
                                         std::to_string(y) + " is not at its translated coordinate");
            }
            workers.push_back({coord, px, y});
        }
    }
    return workers;
}

DramEndpoint dram_endpoint(uint32_t channel, uint32_t endpoint) {
    const uint32_t row = 3u * (channel % 4u) + endpoint;
    return {tt_bh_dram_coord(channel, endpoint), channel < 4u ? 0u : 9u, bh_dram_endpoint_rows[row]};
}

// Hops a NoC 0 read response takes from the endpoint to the worker: east, then south, around the torus.
uint32_t noc0_hops(DramEndpoint from, TensixWorker to) {
    return (to.x + bh_noc_columns - from.x) % bh_noc_columns + (to.y + bh_noc_rows - from.y) % bh_noc_rows;
}

// `per_channel` readers for each channel, the channels taking turns: each takes the free worker its nearest endpoint
// reaches in the fewest hops. With `spread`, a channel's i-th reader instead reads through the channel's endpoint
// i % 3. A channel shares its bandwidth about evenly among its busy endpoints, so the attention stream loses 3% when
// an endpoint holds more of its readers than another (attn-bench); the expert stream is 3% faster on the nearest
// endpoints (expert-bench --tokens 4).
std::vector<DramReader> assign_dram_readers(const std::vector<TensixWorker> &workers, uint32_t per_channel,
                                            bool spread) {
    if (per_channel == 0 || per_channel * bh_dram_channels > workers.size()) {
        throw std::runtime_error("DRAM bench needs 1 to " + std::to_string(workers.size() / bh_dram_channels) +
                                 " readers per channel");
    }
    std::vector<bool> taken(workers.size());
    std::vector<DramReader> readers;
    for (uint32_t index = 0; index < per_channel; ++index) {
        for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
            DramReader best{SIZE_MAX, channel, index, {}};
            uint32_t best_hops = UINT32_MAX;
            for (size_t w = 0; w < workers.size(); ++w) {
                for (uint32_t e = 0; e < 3u && !taken[w]; ++e) {
                    if (spread && e != index % 3u) {
                        continue;
                    }
                    const DramEndpoint endpoint = dram_endpoint(channel, e);
                    if (noc0_hops(endpoint, workers[w]) < best_hops) {
                        best_hops = noc0_hops(endpoint, workers[w]);
                        best.worker = w;
                        best.endpoint = endpoint;
                    }
                }
            }
            taken[best.worker] = true;
            readers.push_back(best);
        }
    }
    return readers;
}

// The words the host plants at the start of a reader's last piece, to find in its ring once it is done.
std::array<uint32_t, 16> dram_mark(uint32_t nonce, size_t chip, const DramReader &reader) {
    std::array<uint32_t, 16> mark;
    for (uint32_t i = 0; i < mark.size(); ++i) {
        mark[i] = nonce ^ uint32_t(chip) << 24 ^ reader.channel << 16 ^ reader.index << 8 ^ i;
    }
    return mark;
}

struct DramRun {
    std::vector<double> gbps;   // Per chip: its readers' bytes from the first start to the last end.
    double start_spread_us = 0; // Largest spread of a chip's readers' starts.
};

// Each reader streams `bytes`: its own range of the channel, or with `interleave` every per_channel-th piece.
DramRun run_dram(TtSimApi &api, const std::vector<std::vector<TensixWorker>> &workers, uint32_t per_channel,
                 uint32_t bytes, uint32_t piece, uint32_t depth, bool interleave, double mhz) {
    if (piece == 0 || piece % 64u || piece > TT_DRAM_BENCH_MAX_PIECE || depth == 0 || depth > TT_DRAM_BENCH_MAX_DEPTH ||
        depth * piece > TT_DRAM_BENCH_RING_BYTES || bytes == 0 || bytes % piece) {
        throw std::runtime_error("DRAM bench pieces must be multiples of 64 bytes up to " +
                                 std::to_string(TT_DRAM_BENCH_MAX_PIECE) + " that divide the bytes, at most " +
                                 std::to_string(TT_DRAM_BENCH_MAX_DEPTH) + " in flight");
    }
    const auto first_piece = [&](const DramReader &reader) {
        return interleave ? reader.index * piece : reader.index * bytes;
    };
    const uint32_t stride = interleave ? per_channel * piece : piece;
    const uint32_t last = (bytes / piece - 1u) * stride;
    const size_t chips = workers.size();
    std::vector<std::vector<DramReader>> readers(chips);
    TtDramBenchConfig config{};
    config.nonce = uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u;
    config.bytes = bytes;
    config.piece = piece;
    config.stride = stride;
    config.depth = depth;
    for (size_t chip = 0; chip < chips; ++chip) {
        readers[chip] = assign_dram_readers(workers[chip], per_channel, false);
        for (const DramReader &reader : readers[chip]) {
            const uint32_t coord = workers[chip][reader.worker].coord;
            const auto mark = dram_mark(config.nonce, chip, reader);
            api.pci_mem_wr_bytes(open_tile_l1(api, chip, reader.endpoint.coord, uint64_t(first_piece(reader)) + last),
                                 mark.data(), uint32_t(sizeof(mark)));
            write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr), all_riscv_reset_bits);
            write_brisc_image(api, open_tile_l1(api, chip, coord, 0), dram_bench_program, sizeof(dram_bench_program));
            const TtDramBenchResult zero{};
            api.pci_mem_wr_bytes(eth_scratch_addr(chip, TT_DRAM_BENCH_RESULT_ADDR), &zero, sizeof(zero));
            config.coord = reader.endpoint.coord;
            config.addr = first_piece(reader);
            api.pci_mem_wr_bytes(eth_scratch_addr(chip, TT_DRAM_BENCH_CONFIG_ADDR), &config, sizeof(config));
            read_u32(api, eth_scratch_addr(chip, TT_DRAM_BENCH_CONFIG_ADDR));
            write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr),
                      all_riscv_reset_bits & ~brisc_soft_reset_bit);
        }
    }
    // Every chip's readers start 20 ms from now, time enough to tell them all.
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    for (size_t chip = 0; chip < chips; ++chip) {
        const uint32_t start = wall_clock_at(api, chip, workers[chip][readers[chip].front().worker].coord, mhz, at);
        for (const DramReader &reader : readers[chip]) {
            write_u32(api,
                      open_tile_l1(api, chip, workers[chip][reader.worker].coord,
                                   TT_DRAM_BENCH_CONFIG_ADDR + offsetof(TtDramBenchConfig, start)),
                      start);
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    DramRun run;
    for (size_t chip = 0; chip < chips; ++chip) {
        uint32_t first_start = 0, last_start = 0, last_end = 0;
        for (size_t i = 0; i < readers[chip].size(); ++i) {
            const uint32_t coord = workers[chip][readers[chip][i].worker].coord;
            TtDramBenchResult result{};
            if (!poll_result(api, chip, coord, TT_DRAM_BENCH_RESULT_ADDR, config.nonce, result, deadline)) {
                throw std::runtime_error("DRAM bench: " + worker_name(chip, coord) + " did not finish");
            }
            write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr), all_riscv_reset_bits);
            std::array<uint32_t, 16> landed;
            const uint32_t last_slot = (bytes / piece - 1u) % depth;
            api.pci_mem_rd_bytes(open_tile_l1(api, chip, coord, TT_DRAM_BENCH_RING_ADDR + last_slot * piece),
                                 landed.data(), uint32_t(sizeof(landed)));
            if (landed != dram_mark(config.nonce, chip, readers[chip][i])) {
                throw std::runtime_error("DRAM bench: chip " + std::to_string(chip) + " channel " +
                                         std::to_string(readers[chip][i].channel) + " reader " +
                                         std::to_string(readers[chip][i].index) + " did not read its last piece");
            }
            first_start = i == 0 || int32_t(result.start - first_start) < 0 ? result.start : first_start;
            last_start = i == 0 || int32_t(result.start - last_start) > 0 ? result.start : last_start;
            last_end = i == 0 || int32_t(result.end - last_end) > 0 ? result.end : last_end;
        }
        const double us = double(last_end - first_start) / mhz;
        run.gbps.push_back(double(bytes) * double(readers[chip].size()) / us / 1e3);
        run.start_spread_us = std::max(run.start_spread_us, double(last_start - first_start) / mhz);
    }
    return run;
}

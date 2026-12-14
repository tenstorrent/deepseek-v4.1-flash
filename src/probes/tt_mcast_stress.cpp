// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// NoC multicast stress (mcast_stress.h) over a Galaxy's chips: on each chip the wave layer's broadcasters at their
// wave-layer tiles (two AG8 hubs to their bands, the O hub to every worker on both NoCs, the attention gate's and the
// wave gate's flags to every worker), DRAM writers and pollers (dsv41's unit copies and summers), the other workers
// streaming DRAM, all until the host stops them or a multicaster, writer or poller stops advancing. Included by
// tt_backend.cpp after tt_ep32.cpp.

constexpr uint8_t mcast_stress_program[] = {
#include "mcast_stress.inc"
};

// A broadcaster of the wave layer: its tile, the rows of the workers it broadcasts to, the NoCs it takes (bit n: NoC
// n of TtMcastStressConfig rect) and its bytes a round on each.
struct McastStressCaster {
    uint32_t coord;
    uint32_t y0, y1;
    uint32_t nocs;
    uint32_t bytes;
};
constexpr McastStressCaster mcast_stress_casters[] = {
    {14u | 6u << 6, 2u, 6u, 3u, 0xB400u},  // AG8 hub 0: half its band's 92 KB qkv input on each NoC.
    {14u | 7u << 6, 7u, 11u, 3u, 0xB400u}, // AG8 hub 1.
    {13u | 6u << 6, 2u, 11u, 3u, 0x8000u}, // The O hub.
    {13u | 7u << 6, 2u, 11u, 1u, 16u},     // The attention gate's flag.
    {14u | 2u << 6, 2u, 11u, 1u, 16u},     // The wave gate's go.
};

// A stalled multicaster's NoC registers (noc.h, NoC/Counters.md): its write command buffer's command, the write
// acknowledgements, and the multicast transaction's (TT_MCAST_STRESS_ID) outstanding and outgoing counts.
constexpr uint32_t mcast_stress_noc_stride = 0x10000u;
constexpr uint32_t mcast_stress_write_ctrl = 0x800u + 0x40u;
constexpr uint32_t mcast_stress_acks = 0x200u + 1u * 4u;
constexpr uint32_t mcast_stress_outstanding = 0x200u + (16u + TT_MCAST_STRESS_ID) * 4u;
constexpr uint32_t mcast_stress_outgoing = 0x200u + (32u + TT_MCAST_STRESS_ID) * 4u;

// The writers' DRAM (TT_MCAST_STRESS_MAX_BYTES a writer of a channel), past the readers' rings.
constexpr uint32_t mcast_stress_write_dram_addr = 0x20000000u;

struct McastStressStall {
    size_t chip;
    uint32_t coord, rounds;
};

// Every chip's workers in their roles (TtMcastStressOptions) for o.seconds; returns the multicasters, writers and
// pollers that stopped advancing for a second, with their NoC state in `report`.
std::vector<McastStressStall> run_mcast_stress(TtSimApi &api, const std::vector<std::vector<TensixWorker>> &workers,
                                               double mhz, const TtMcastStressOptions &o, std::string &report) {
    constexpr uint32_t depth = 8u;
    static_assert(depth <= TT_MCAST_STRESS_MAX_DEPTH);
    if (o.packet == 0 || o.packet > TT_NOC_PACKET_BYTES || o.bytes + sizeof(uint32_t) > TT_MCAST_STRESS_MAX_BYTES ||
        o.piece == 0 || o.piece > TT_NOC_PACKET_BYTES || TT_MCAST_STRESS_RING_BYTES % o.piece || o.reader_noc > 1u ||
        o.write_bytes == 0 || o.write_bytes > TT_MCAST_STRESS_MAX_BYTES || o.write_piece == 0 ||
        o.write_piece > TT_MCAST_STRESS_MAX_BYTES || o.write_noc > 1u || o.poll_noc > 1u || o.acked > 1u) {
        throw std::runtime_error("mcast stress: --packet and --piece take 1.." + std::to_string(TT_NOC_PACKET_BYTES) +
                                 " (the piece dividing the reader's ring), --bytes at most " +
                                 std::to_string(TT_MCAST_STRESS_MAX_BYTES - sizeof(uint32_t)) + ", --write-bytes 1.." +
                                 std::to_string(TT_MCAST_STRESS_MAX_BYTES) + ", --write-piece 1.." +
                                 std::to_string(TT_MCAST_STRESS_MAX_BYTES) +
                                 ", --acked 0 or 1 and --reader-noc, --write-noc and --poll-noc 0 or 1");
    }
    const size_t chips = workers.size();
    TtMcastStressConfig base{};
    base.nonce = uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u;
    base.packet = o.packet;
    base.flags = o.flags;
    std::vector<std::vector<uint32_t>> casters(chips), watched(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        uint32_t reader = 0, writer = 0, poller = 0;
        constexpr uint32_t channels = uint32_t(bh_dram_channels);
        for (const TensixWorker &w : workers[chip]) {
            TtMcastStressConfig c = base;
            const auto caster = std::find_if(std::begin(mcast_stress_casters), std::end(mcast_stress_casters),
                                             [&](const McastStressCaster &m) { return m.coord == w.coord; });
            const bool casts = caster != std::end(mcast_stress_casters) &&
                               (o.casters >> (caster - std::begin(mcast_stress_casters)) & 1u);
            if (casts) {
                std::vector<TensixWorker> band;
                std::copy_if(workers[chip].begin(), workers[chip].end(), std::back_inserter(band),
                             [&](const TensixWorker &t) {
                                 return (t.coord >> 6) >= caster->y0 && (t.coord >> 6) <= caster->y1;
                             });
                const auto [rect, tiles] = ep32_worker_rect(band);
                c.role = TT_MCAST_STRESS_MCAST;
                c.rect[0] = caster->nocs & 1u ? rect : 0u;
                c.rect[1] = caster->nocs & 2u ? tt_noc_rect_swap(rect) : 0u;
                c.tiles[0] = c.tiles[1] = tiles - (o.flags & TT_MCAST_STRESS_LOOPBACK ? 0u : 1u);
                c.bytes = o.bytes ? o.bytes : caster->bytes;
                casters[chip].push_back(w.coord);
                watched[chip].push_back(w.coord);
            } else if (writer < o.writers && caster == std::end(mcast_stress_casters)) {
                c.role = TT_MCAST_STRESS_WRITE;
                c.noc = o.write_noc;
                c.coord = dram_endpoint(writer % channels, writer / channels % 3u).coord;
                c.addr = mcast_stress_write_dram_addr + writer / channels * TT_MCAST_STRESS_MAX_BYTES;
                c.bytes = o.write_bytes;
                c.piece = o.write_piece;
                c.flags = o.acked ? TT_MCAST_STRESS_ACKED : 0u;
                watched[chip].push_back(w.coord);
                ++writer;
            } else if (poller < o.pollers && caster == std::end(mcast_stress_casters)) {
                c.role = TT_MCAST_STRESS_POLL;
                c.noc = o.poll_noc;
                c.coord = workers[chip].front().coord;
                c.addr = TT_MCAST_STRESS_RESULT_ADDR;
                c.bytes = 16u;
                watched[chip].push_back(w.coord);
                ++poller;
            } else if (reader < o.readers && caster == std::end(mcast_stress_casters)) {
                const DramEndpoint endpoint = dram_endpoint(reader % channels, reader / channels % 3u);
                c.role = TT_MCAST_STRESS_READ;
                c.noc = o.reader_noc;
                c.coord = endpoint.coord;
                c.addr = reader / channels * TT_MCAST_STRESS_RING_BYTES;
                c.bytes = TT_MCAST_STRESS_RING_BYTES;
                c.piece = o.piece;
                c.depth = depth;
                ++reader;
            }
            write_u32(api, open_tile_reg(api, chip, w.coord, soft_reset_addr), all_riscv_reset_bits);
            write_brisc_image(api, open_tile_l1(api, chip, w.coord, 0), mcast_stress_program,
                              sizeof(mcast_stress_program));
            const TtMcastStressResult zero{};
            write_tile_bytes(api, chip, w.coord, TT_MCAST_STRESS_RESULT_ADDR, &zero, sizeof(zero));
            write_tile_bytes(api, chip, w.coord, TT_MCAST_STRESS_CONFIG_ADDR, &c, sizeof(c));
            read_u32(api, open_tile_l1(api, chip, w.coord, TT_MCAST_STRESS_CONFIG_ADDR));
            write_u32(api, open_tile_reg(api, chip, w.coord, soft_reset_addr),
                      all_riscv_reset_bits & ~brisc_soft_reset_bit);
        }
        if (casters[chip].size() != size_t(std::popcount(o.casters))) {
            throw std::runtime_error("mcast stress: chip " + std::to_string(chip) + " lacks a broadcaster's tile");
        }
    }
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    for (size_t chip = 0; chip < chips; ++chip) {
        const uint32_t start = wall_clock_at(api, chip, workers[chip].front().coord, mhz, at);
        for (const TensixWorker &w : workers[chip]) {
            write_u32(
                api,
                open_tile_l1(api, chip, w.coord, TT_MCAST_STRESS_CONFIG_ADDR + offsetof(TtMcastStressConfig, start)),
                start);
        }
    }
    const auto rounds_of = [&](size_t chip, uint32_t coord) {
        return read_u32(
            api, open_tile_l1(api, chip, coord, TT_MCAST_STRESS_RESULT_ADDR + offsetof(TtMcastStressResult, rounds)));
    };
    std::vector<std::vector<uint32_t>> last(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        last[chip].assign(watched[chip].size(), 0u);
    }
    std::vector<McastStressStall> stalls;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(o.seconds);
    while (stalls.empty() && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        for (size_t chip = 0; chip < chips; ++chip) {
            for (size_t i = 0; i < watched[chip].size(); ++i) {
                const uint32_t rounds = rounds_of(chip, watched[chip][i]);
                if (rounds == last[chip][i]) {
                    stalls.push_back({chip, watched[chip][i], rounds});
                }
                last[chip][i] = rounds;
            }
        }
    }
    for (const McastStressStall &s : stalls) {
        char line[256];
        std::snprintf(line, sizeof(line), "\n  %s stalled after %u rounds:", worker_name(s.chip, s.coord).c_str(),
                      s.rounds);
        report += line;
        for (uint32_t noc = 0; noc < 2u; ++noc) {
            const uint32_t regs = noc0_reg_base + noc * mcast_stress_noc_stride;
            const auto reg = [&](uint32_t offset) {
                return read_u32(api, open_tile_reg(api, s.chip, s.coord, regs + offset));
            };
            std::snprintf(line, sizeof(line), " | noc%u wrbuf ctrl %x acks %u outstanding %u outgoing %u", noc,
                          reg(mcast_stress_write_ctrl), reg(mcast_stress_acks), reg(mcast_stress_outstanding),
                          reg(mcast_stress_outgoing));
            report += line;
        }
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        for (const TensixWorker &w : workers[chip]) {
            write_u32(
                api,
                open_tile_l1(api, chip, w.coord, TT_MCAST_STRESS_CONFIG_ADDR + offsetof(TtMcastStressConfig, stop)),
                1u);
        }
    }
    if (!stalls.empty()) {
        return stalls;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    uint64_t cast_rounds = 0, read_rounds = 0, watched_rounds = 0;
    for (size_t chip = 0; chip < chips; ++chip) {
        for (const TensixWorker &w : workers[chip]) {
            TtMcastStressResult result{};
            if (!poll_result(api, chip, w.coord, TT_MCAST_STRESS_RESULT_ADDR, base.nonce, result, deadline)) {
                throw std::runtime_error("mcast stress: " + worker_name(chip, w.coord) + " did not stop");
            }
            write_u32(api, open_tile_reg(api, chip, w.coord, soft_reset_addr), all_riscv_reset_bits);
            (ep32_holds(casters[chip], w.coord)   ? cast_rounds
             : ep32_holds(watched[chip], w.coord) ? watched_rounds
                                                  : read_rounds) += result.rounds;
        }
    }
    char line[160];
    std::snprintf(line, sizeof(line), "%llu multicast rounds, %llu writer and poller rounds, %llu DRAM reader rounds",
                  (unsigned long long)cast_rounds, (unsigned long long)watched_rounds, (unsigned long long)read_rounds);
    report += line;
    return stalls;
}

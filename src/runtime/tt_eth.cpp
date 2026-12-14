// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Galaxy Ethernet on the host: opening a Galaxy's chips and discovering their links from the base ETH firmware's boot
// results. Included by tt_backend.cpp. Layout of the boot results and the channel coordinates as measured
// on hardware; the TX and RX queues are in tt-isa-documentation
// BlackholeA0/EthernetTile/EthernetTxRx.md.

// Enabled ETH tiles take translated x 20 onward in channel order (eth_abi.h) and harvested ones come last; a Galaxy
// chip has 12.
constexpr uint32_t eth_channels = 12;
constexpr uint32_t eth_boot_results = 0x7CC00u, eth_heartbeat = 0x7CC70u;
constexpr uint32_t eth_port_up = 1u;

constexpr uint32_t eth_coord(uint32_t channel) {
    return (20u + channel) | TT_ETH_Y << 6;
}

// One channel's boot results and base firmware heartbeat.
struct EthPort {
    uint32_t status = 0;
    uint64_t local = 0;  // This chip's ASIC id as the channel reports it.
    uint64_t remote = 0; // The peer's ASIC id.
    uint32_t remote_channel = 0;
    std::array<uint32_t, 2> beat{}; // Heartbeat, read twice 100 ms apart.
    size_t peer = SIZE_MAX;         // The peer's chip index in this process, if it is one of ours.

    bool up() const {
        return status == eth_port_up && beat[0] != beat[1];
    }
    // tt-metal fabric routers tag the heartbeat 0xDCBA; their tiles are not ours to use.
    bool router() const {
        return beat[1] >> 16 == 0xDCBAu;
    }
};

using EthPorts = std::vector<std::array<EthPort, eth_channels>>;

uint64_t eth_scratch_addr(size_t chip, uint32_t addr) {
    return chip_bars(chip).bar0 + scratch_window * bar0_tlb_window_bytes + addr;
}

// Opens up to a Galaxy's chips for Ethernet work: no PCIe peer mappings, no worker placement.
void open_galaxy_runtime(TtFirmwareRuntime &runtime) {
    runtime.backend = TtFirmwareBackend::silicon;
    try {
        const auto ids = select_device_ids(silicon_device_ids());
        if (ids.size() > galaxy_chips) {
            throw std::runtime_error("found " + std::to_string(ids.size()) + " TT devices, at most " +
                                     std::to_string(galaxy_chips) + " are supported");
        }
        host_parallel(ids.size(), [&](size_t chip) { runtime.devices[chip] = open_silicon_device(ids[chip]); });
        for (size_t chip = 0; chip < ids.size(); ++chip) {
            const uint64_t base = uint64_t(chip) << 36;
            runtime.bars[chip] = {base + bar0_base, base + bar4_base};
            ++runtime.chip_count;
        }
        runtime.api = make_silicon_api();
        current_runtime = &runtime;
        enable_dram_endpoints(runtime.api, runtime.chip_count);
        // Each chip's write-combining BAR4 window per DRAM channel, through which the host's DRAM writes go.
        for (size_t chip = 0; chip < runtime.chip_count; ++chip) {
            for (uint32_t c = 0; c < bh_dram_channels; ++c) {
                configure_bar4_window(runtime.api, chip, c, dram_coord(c), 0);
            }
        }
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
}

// The base firmware's heartbeat is a 16-bit count under a tag, about 7.03 M counts a second, so it wraps every
// 9.32 ms, and a channel whose two reads fall a whole number of wraps apart reads the same while it runs: the reads'
// gap falls by about 12 us a channel through the scan and crosses 11 wraps (102.54 ms) at one chip's channels.
// A heartbeat that read the same under a status of up is read once more, 1 ms on, and named.
static void reread_equal_heartbeats(TtSimApi &api, EthPorts &ports) {
    const auto equal = [](const EthPort &port) { return port.status == eth_port_up && port.beat[0] == port.beat[1]; };
    std::string names;
    for (size_t chip = 0; chip < ports.size(); ++chip) {
        for (uint32_t c = 0; c < eth_channels; ++c) {
            EthPort &port = ports[chip][c];
            if (!equal(port)) {
                continue;
            }
            const timespec pause = {0, 1000000L};
            nanosleep(&pause, nullptr);
            configure_bar0_window(api, chip, scratch_window, eth_coord(c), 0);
            port.beat[1] = read_u32(api, eth_scratch_addr(chip, eth_heartbeat));
            names += " " + std::to_string(chip) + "." + std::to_string(c) + (equal(port) ? " (still)" : " (moving)");
        }
    }
    if (!names.empty()) {
        std::printf("eth: heartbeats that read the same 100 ms apart, read again 1 ms on:%s\n", names.c_str());
    }
}

// Reads every enabled channel of every chip; writes nothing to an ETH tile.
EthPorts scan_eth_ports(TtSimApi &api, size_t chips) {
    EthPorts ports(chips);
    const auto chip_info = [&](size_t chip, uint32_t at) {
        std::array<uint32_t, 7> words;
        api.pci_mem_rd_bytes(eth_scratch_addr(chip, eth_boot_results + at), words.data(), sizeof(words));
        return std::pair{uint64_t(words[5]) << 32 | words[6], words[0] >> 24};
    };
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t c = 0; c < eth_channels; ++c) {
                EthPort &port = ports[chip][c];
                configure_bar0_window(api, chip, scratch_window, eth_coord(c), 0);
                port.beat[pass] = read_u32(api, eth_scratch_addr(chip, eth_heartbeat));
                if (pass == 1) {
                    continue;
                }
                port.status = read_u32(api, eth_scratch_addr(chip, eth_boot_results + 4u));
                port.local = chip_info(chip, 0x3C0u).first;
                std::tie(port.remote, port.remote_channel) = chip_info(chip, 0x3E0u);
            }
        }
        if (pass == 0) {
            const timespec pause = {0, 100000000L};
            nanosleep(&pause, nullptr);
        }
    }
    reread_equal_heartbeats(api, ports);
    std::vector<uint64_t> asics(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        const auto first_up =
            std::find_if(ports[chip].begin(), ports[chip].end(), [](const EthPort &p) { return p.up(); });
        if (first_up == ports[chip].end()) {
            throw std::runtime_error("chip " + std::to_string(chip) + " has no ETH channel up");
        }
        asics[chip] = first_up->local;
    }
    for (auto &chip_ports : ports) {
        for (EthPort &port : chip_ports) {
            const auto found = std::find(asics.begin(), asics.end(), port.remote);
            if (port.up() && found != asics.end()) {
                port.peer = size_t(found - asics.begin());
            }
        }
    }
    return ports;
}

void print_eth_ports(const EthPorts &ports) {
    for (size_t chip = 0; chip < ports.size(); ++chip) {
        std::printf("chip %2zu:", chip);
        for (uint32_t c = 0; c < eth_channels; ++c) {
            const EthPort &port = ports[chip][c];
            if (port.router()) {
                std::printf("  %u:router", c);
            } else if (port.peer != SIZE_MAX) {
                std::printf("  %u:%zu.%u", c, port.peer, port.remote_channel);
            } else if (port.up()) {
                std::printf("  %u:foreign", c);
            } else {
                std::printf("  %u:down(%u)", c, port.status);
            }
        }
        std::printf("\n");
    }
}

// The chips of a Galaxy as rings of 4 (x) stacked along lines of 8 (y). Each neighbour pair has 2 links, its
// lanes: lane 0 is the link on the lower channel of the lower-numbered chip.
struct EthGrid {
    static constexpr uint32_t ring = 4, line = 8, lanes = 2;
    std::vector<std::array<uint32_t, 2>> at;           // Per chip, {x, y}.
    std::array<std::array<size_t, line>, ring> chip{}; // The chip at x, y.
};

// The channels from `chip` to `peer`, in lane order.
std::array<uint32_t, EthGrid::lanes> eth_lane_channels(const EthPorts &ports, size_t chip, size_t peer) {
    std::vector<std::pair<uint32_t, uint32_t>> links; // {lower chip's channel, this chip's channel}
    for (uint32_t c = 0; c < eth_channels; ++c) {
        const EthPort &port = ports[chip][c];
        if (port.peer == peer) {
            links.push_back({chip < peer ? c : port.remote_channel, c});
        }
    }
    if (links.size() != EthGrid::lanes) {
        throw std::runtime_error("chips " + std::to_string(chip) + " and " + std::to_string(peer) + " share " +
                                 std::to_string(links.size()) + " links, expected " + std::to_string(EthGrid::lanes));
    }
    std::sort(links.begin(), links.end());
    return {links[0].second, links[1].second};
}

std::vector<size_t> eth_neighbours(const EthPorts &ports, size_t chip) {
    std::vector<size_t> peers;
    for (const EthPort &port : ports[chip]) {
        if (port.peer != SIZE_MAX && std::find(peers.begin(), peers.end(), port.peer) == peers.end()) {
            peers.push_back(port.peer);
        }
    }
    std::sort(peers.begin(), peers.end());
    return peers;
}

// Labels the grid from the links: the ends of the lines are the chips with 3 neighbours, their rings are the first
// and last y, and each further y is the line neighbours of the one before. Refuses any other graph.
EthGrid label_eth_grid(const EthPorts &ports) {
    const size_t chips = ports.size();
    if (chips != EthGrid::ring * EthGrid::line) {
        throw std::runtime_error("an Ethernet grid needs " + std::to_string(EthGrid::ring * EthGrid::line) +
                                 " chips, opened " + std::to_string(chips));
    }
    std::vector<std::vector<size_t>> peers(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        peers[chip] = eth_neighbours(ports, chip);
        for (size_t peer : peers[chip]) {
            eth_lane_channels(ports, chip, peer);
        }
    }
    const auto adjacent = [&](size_t a, size_t b) {
        return std::find(peers[a].begin(), peers[a].end(), b) != peers[a].end();
    };
    EthGrid grid;
    grid.at.assign(chips, {UINT32_MAX, UINT32_MAX});
    size_t first = SIZE_MAX;
    for (size_t chip = 0; chip < chips && first == SIZE_MAX; ++chip) {
        if (peers[chip].size() == 3) {
            first = chip;
        }
    }
    if (first == SIZE_MAX) {
        throw std::runtime_error("no chip with 3 neighbours: the Ethernet graph is not rings along lines");
    }
    const auto place = [&](size_t chip, uint32_t x, uint32_t y) {
        if (grid.at[chip][0] != UINT32_MAX) {
            throw std::runtime_error("chip " + std::to_string(chip) + " reached twice while labelling the grid");
        }
        grid.at[chip] = {x, y};
        grid.chip[x][y] = chip;
    };
    // y = 0: walk the ring of line ends from the lowest one, toward its lower-numbered ring neighbour.
    place(first, 0, 0);
    for (uint32_t x = 1; x < EthGrid::ring; ++x) {
        const size_t previous = grid.chip[x - 1][0];
        size_t next = SIZE_MAX;
        for (size_t peer : peers[previous]) {
            if (peers[peer].size() == 3 && grid.at[peer][0] == UINT32_MAX) {
                next = peer;
                break;
            }
        }
        if (next == SIZE_MAX) {
            throw std::runtime_error("the line ends around chip " + std::to_string(first) + " do not form a ring of " +
                                     std::to_string(EthGrid::ring));
        }
        place(next, x, 0);
    }
    for (uint32_t y = 1; y < EthGrid::line; ++y) {
        for (uint32_t x = 0; x < EthGrid::ring; ++x) {
            const size_t behind = grid.chip[x][y - 1];
            size_t next = SIZE_MAX;
            for (size_t peer : peers[behind]) {
                if (grid.at[peer][0] == UINT32_MAX && !adjacent(peer, grid.chip[(x + 1) % EthGrid::ring][y - 1])) {
                    next = peer;
                }
            }
            if (next == SIZE_MAX) {
                throw std::runtime_error("chip " + std::to_string(behind) + " has no line neighbour at y " +
                                         std::to_string(y));
            }
            place(next, x, y);
        }
    }
    // Every link must be a ring or a line step.
    for (size_t chip = 0; chip < chips; ++chip) {
        const auto [x, y] = grid.at[chip];
        for (size_t peer : peers[chip]) {
            const auto [px, py] = grid.at[peer];
            const bool ring_step = py == y && ((px + 1) % EthGrid::ring == x || (x + 1) % EthGrid::ring == px);
            const bool line_step = px == x && (py + 1 == y || y + 1 == py);
            if (!ring_step && !line_step) {
                throw std::runtime_error("link between chips " + std::to_string(chip) + " and " + std::to_string(peer) +
                                         " is neither a ring nor a line step");
            }
        }
        const size_t expected = 2 + (y > 0) + (y + 1 < EthGrid::line);
        if (peers[chip].size() != expected) {
            throw std::runtime_error("chip " + std::to_string(chip) + " has " + std::to_string(peers[chip].size()) +
                                     " neighbours, expected " + std::to_string(expected));
        }
    }
    return grid;
}

void print_eth_grid(const EthGrid &grid) {
    std::printf("grid: x around rings of %u, y along lines of %u\n", EthGrid::ring, EthGrid::line);
    for (uint32_t x = 0; x < EthGrid::ring; ++x) {
        std::printf("  x %u:", x);
        for (uint32_t y = 0; y < EthGrid::line; ++y) {
            std::printf(" %2zu", grid.chip[x][y]);
        }
        std::printf("\n");
    }
}

constexpr uint8_t erisc_bench_program[] = {
#include "erisc_bench.inc"
};
static_assert(TT_ETH_FW_ADDR + sizeof(erisc_bench_program) <= TT_ETH_FW_END, "the ERISC image overlaps base firmware");

// ERISC1's soft reset bit and reset PC in the ETH tile's control registers.
constexpr uint32_t erisc1_reset = 1u << 12, erisc1_reset_pc = 0xFFB14008u, tile_wall_clock = 0xFFB121F0u;
constexpr uint32_t eth_txq0_max_packet = 0xFFB9000Cu;

struct EthEnd {
    size_t chip;
    uint32_t channel;
};

std::vector<EthEnd> mesh_ends(const EthPorts &ports) {
    std::vector<EthEnd> ends;
    for (size_t chip = 0; chip < ports.size(); ++chip) {
        for (uint32_t c = 0; c < eth_channels; ++c) {
            if (ports[chip][c].peer != SIZE_MAX) {
                ends.push_back({chip, c});
            }
        }
    }
    return ends;
}

// The NoC the scratch window reaches tiles over: 0, or 1 while a hang report reads around a wedged NoC 0
// (ScratchOnNoc1).
static uint32_t scratch_noc = 0u;

struct ScratchOnNoc1 {
    ScratchOnNoc1() {
        scratch_noc = 1u;
    }
    ~ScratchOnNoc1() {
        scratch_noc = 0u;
    }
};

// Points the scratch window at `addr` (L1, or DRAM on a DRAM tile) or register `addr` of the tile at `coord`, and
// returns its host address; the window covers the rest of `addr`'s aligned 2 MB.
uint64_t open_tile_l1(TtSimApi &api, size_t chip, uint32_t coord, uint64_t addr) {
    configure_bar0_window_on(api, chip, scratch_window, coord, addr & ~(bar0_tlb_window_bytes - 1), scratch_noc);
    return eth_scratch_addr(chip, uint32_t(addr % bar0_tlb_window_bytes));
}

std::string worker_name(size_t chip, uint32_t coord) {
    return "chip " + std::to_string(chip) + " worker " + std::to_string(coord & 63u) + "," + std::to_string(coord >> 6);
}

// A tile's memory is below 4 GB; a span past it is a size gone wrong, which the host must not send through the tile's
// registers. A DRAM endpoint's memory ends at its channel's usable bytes: a span past them would write the endpoint's
// own registers (a table written over its NIUs' took the host down).
void check_tile_span(size_t chip, uint32_t coord, uint64_t addr, size_t bytes) {
    const uint64_t end = dram_channel_at(coord) ? TT_BH_DRAM_CHANNEL_BYTES : uint64_t(1) << 32;
    if (addr + bytes > end) {
        throw std::runtime_error(worker_name(chip, coord) + ": " + std::to_string(bytes) + " bytes at " +
                                 std::to_string(addr) + " run past the tile's memory, " + std::to_string(end >> 20) +
                                 " MiB");
    }
}

// The bytes write_tile_bytes has written, every thread's: what a lay's writes come to.
static std::atomic<uint64_t> tile_bytes_written{0};
// The calling thread's share of them: a chip's thread's bytes by part of its work.
static thread_local uint64_t tile_bytes_thread = 0;

// A tile's L1: its bytes below this take a window's write-combining way where the backend has one
// (TtSimApi pci_mem_wr_window); a register's, past it, are stores one at a time.
constexpr uint64_t tile_l1_end = 0x180000u;

// Writes or reads `bytes` at `addr` of the tile at `coord`, a window at a time.
// A DRAM endpoint's bytes go through its channel's write-combining BAR4 window (open_galaxy_runtime), at several GB/s
// against the BAR0 windows' uncached stores.
void write_tile_bytes(TtSimApi &api, size_t chip, uint32_t coord, uint64_t addr, const void *data, size_t bytes) {
    check_tile_span(chip, coord, addr, bytes);
    tile_bytes_written.fetch_add(bytes, std::memory_order_relaxed);
    tile_bytes_thread += bytes;
    if (const std::optional<uint32_t> channel = dram_channel_at(coord)) {
        write_dram_bytes(api, uint32_t(chip * bh_dram_channels + *channel), addr, (const std::byte *)data, bytes);
        return;
    }
    const auto write =
        api.pci_mem_wr_window != nullptr && addr + bytes <= tile_l1_end ? api.pci_mem_wr_window : api.pci_mem_wr_bytes;
    for (size_t done = 0; done < bytes;) {
        const size_t count =
            std::min(bytes - done, size_t(bar0_tlb_window_bytes - (addr + done) % bar0_tlb_window_bytes));
        write(open_tile_l1(api, chip, coord, addr + done), (const uint8_t *)data + done, uint32_t(count));
        done += count;
    }
}

// Writes to one tile's L1, kept in their order and then written with the tile's window pointed once
// (write_tile_runs): pointing the window costs more than a small write's bytes, and a launch's load of a member is
// some sixty small writes.
struct TileRuns {
    struct Run {
        uint64_t addr;
        size_t at, bytes;
    };
    std::vector<Run> runs;
    std::vector<uint8_t> data;
    void add(uint64_t addr, const void *bytes, size_t count) {
        runs.push_back({addr, data.size(), count});
        data.insert(data.end(), (const uint8_t *)bytes, (const uint8_t *)bytes + count);
    }
};

// Writes `runs` to the worker tile at `coord`, all within the one window of the first, and empties them.
void write_tile_runs(TtSimApi &api, size_t chip, uint32_t coord, TileRuns &runs) {
    if (dram_channel_at(coord) || runs.runs.empty()) {
        throw std::runtime_error(worker_name(chip, coord) + ": a run of writes is one or more to a worker tile's L1");
    }
    const uint64_t base = runs.runs.front().addr & ~uint64_t(bar0_tlb_window_bytes - 1);
    const uint64_t window = open_tile_l1(api, chip, coord, base);
    for (const TileRuns::Run &run : runs.runs) {
        check_tile_span(chip, coord, run.addr, run.bytes);
        if (run.addr < base || run.addr + run.bytes > base + bar0_tlb_window_bytes) {
            throw std::runtime_error(worker_name(chip, coord) + ": a run's write at " + std::to_string(run.addr) +
                                     " lies outside the window of its first");
        }
        const auto write = api.pci_mem_wr_window != nullptr && run.addr + run.bytes <= tile_l1_end
                               ? api.pci_mem_wr_window
                               : api.pci_mem_wr_bytes;
        write(window + (run.addr - base), runs.data.data() + run.at, uint32_t(run.bytes));
        tile_bytes_written.fetch_add(run.bytes, std::memory_order_relaxed);
        tile_bytes_thread += run.bytes;
    }
    runs.runs.clear();
    runs.data.clear();
}

void read_tile_bytes(TtSimApi &api, size_t chip, uint32_t coord, uint64_t addr, void *data, size_t bytes) {
    check_tile_span(chip, coord, addr, bytes);
    for (size_t done = 0; done < bytes;) {
        const size_t count =
            std::min(bytes - done, size_t(bar0_tlb_window_bytes - (addr + done) % bar0_tlb_window_bytes));
        api.pci_mem_rd_bytes(open_tile_l1(api, chip, coord, addr + done), (uint8_t *)data + done, uint32_t(count));
        done += count;
    }
}

// What a host read returns from a tile the host's PCIe no longer reaches (an error completion). Each read past it is
// another PCIe error, and a stream of them ends in a machine check, so readers stop at the first.
constexpr uint32_t pcie_read_failed = 0xFFFFFFFFu;
// The tile's NoC 0 coordinates register (fw.h NOC_ID_LOGICAL), never all ones.
constexpr uint32_t noc0_id_logical = 0xFFB20148u;

uint64_t open_tile_reg(TtSimApi &api, size_t chip, uint32_t coord, uint32_t addr) {
    configure_bar0_window_on(api, chip, scratch_window, coord, tile_reg_window_base, scratch_noc);
    return eth_scratch_addr(chip, uint32_t(addr - tile_reg_window_base));
}

// Whether the tile at `coord` still answers the host's reads.
bool tile_answers(TtSimApi &api, size_t chip, uint32_t coord) {
    return read_u32(api, open_tile_reg(api, chip, coord, noc0_id_logical)) != pcie_read_failed;
}

uint64_t open_eth_l1(TtSimApi &api, EthEnd end, uint32_t addr) {
    return open_tile_l1(api, end.chip, eth_coord(end.channel), addr);
}

uint64_t open_eth_reg(TtSimApi &api, EthEnd end, uint32_t addr) {
    return open_tile_reg(api, end.chip, eth_coord(end.channel), addr);
}

std::string eth_end_name(EthEnd end) {
    return "chip " + std::to_string(end.chip) + " channel " + std::to_string(end.channel);
}

// The base firmware's mailbox in an ETH tile's L1 and the messages that retrain a port, as tt-metal has them
// (eth_fw_api.h; its scaleout tools' reset_links_bh sends this sequence): a call's word over three arguments, the
// word's upper half done or zero once the firmware has served it. Its version word in the boot results must be 1.9.0
// or later (tt-metal's supports_ethernet_link_retraining).
constexpr uint32_t eth_mailbox = 0x7D000u, eth_mailbox_args = 3u;
constexpr uint32_t eth_msg_call = 0xCA110000u, eth_msg_done = 0xD0E50000u, eth_msg_status = 0xFFFF0000u;
constexpr uint32_t eth_msg_port_reinit = 6u, eth_msg_port_action = 9u;
constexpr uint32_t eth_fw_version = eth_boot_results + 239u * 4u, eth_fw_retrains = 0x010900u;

uint32_t read_eth_word(TtSimApi &api, EthEnd end, uint32_t addr) {
    uint32_t word = 0;
    read_tile_bytes(api, end.chip, eth_coord(end.channel), addr, &word, sizeof(word));
    return word;
}

// Waits until every end's `done` holds, a millisecond a poll; throws naming the first that does not within `seconds`.
template<typename F>
void wait_eth_ends(const std::vector<EthEnd> &ends, double seconds, const char *what, const F &done) {
    const auto begin = std::chrono::steady_clock::now();
    for (const EthEnd &end : ends) {
        while (!done(end)) {
            if (seconds_since(begin, std::chrono::steady_clock::now()) > seconds) {
                throw std::runtime_error("eth: " + eth_end_name(end) + " " + what + " after " +
                                         std::to_string(seconds) + " s");
            }
            usleep(1000);
        }
    }
}

// Sends every end the base firmware's message `type` with `args`, then waits for each to have served it.
void send_eth_message(TtSimApi &api, const std::vector<EthEnd> &ends, uint32_t type,
                      std::array<uint32_t, eth_mailbox_args> args, double seconds) {
    const auto served = [&](const EthEnd &end) {
        const uint32_t status = read_eth_word(api, end, eth_mailbox) & eth_msg_status;
        return status == 0u || status == eth_msg_done;
    };
    wait_eth_ends(ends, seconds, "has a message of its base firmware's pending", served);
    const uint32_t call = eth_msg_call | type;
    for (const EthEnd &end : ends) {
        write_tile_bytes(api, end.chip, eth_coord(end.channel), eth_mailbox + 4u, args.data(), sizeof(args));
        write_tile_bytes(api, end.chip, eth_coord(end.channel), eth_mailbox, &call, sizeof(call));
    }
    wait_eth_ends(ends, seconds, "has not served its base firmware's message", served);
}

// Retrains the links `ends` are the two ends of, with no reset: every port down, then every port's MAC and PCS
// started again, and each end's status up. A link whose peer was reset alone stays down until both ends are taken
// through this.
void retrain_eth_links(TtSimApi &api, const std::vector<EthEnd> &ends) {
    constexpr double seconds = 60.0;
    for (const EthEnd &end : ends) {
        const uint32_t version = read_eth_word(api, end, eth_fw_version) & 0xFFFFFFu;
        if (version < eth_fw_retrains) {
            throw std::runtime_error("eth: " + eth_end_name(end) + "'s base firmware is " +
                                     std::to_string(version >> 16) + "." + std::to_string(version >> 8 & 255u) + "." +
                                     std::to_string(version & 255u) + ", a retrain needs 1.9.0");
        }
    }
    send_eth_message(api, ends, eth_msg_port_action, {2u, 0u, 0u}, seconds);
    send_eth_message(api, ends, eth_msg_port_reinit, {1u, 2u, 0u}, seconds);
    wait_eth_ends(ends, seconds, "is not up",
                  [&](const EthEnd &end) { return read_eth_word(api, end, eth_boot_results + 4u) == eth_port_up; });
}

// TT-link's queue 1, the one the pumps' 16-byte lines go on (tt-isa-documentation BlackholeA0/EthernetTile/
// EthernetTxRx.md): the TX queue's count of transfers, and the RX queue's next expected sequence number and the
// peer's as the last packet received acknowledged it.
constexpr uint32_t eth_txq1_transfers = 0xFFB91030u, eth_rxq1_expects = 0xFFB95040u, eth_rxq1_acked = 0xFFB95044u;

// Tells `to`'s RX queue 1 to expect the sequence number `from`'s TX queue 1 sends next: its count of transfers, each
// a line and so one packet, with none in flight. Waits for `from` to hear it acknowledged.
void expect_eth_lines(TtSimApi &api, EthEnd from, EthEnd to) {
    const uint32_t next = read_u32(api, open_eth_reg(api, from, eth_txq1_transfers)) & 255u;
    write_u32(api, open_eth_reg(api, to, eth_rxq1_expects), next);
    wait_eth_ends({from}, 2.0, "is not told what its peer now expects",
                  [&](const EthEnd &) { return read_u32(api, open_eth_reg(api, from, eth_rxq1_acked)) == next; });
}

// Puts queue 1 of the link between `fresh`, whose chip was reset alone, and `peer`, which was not, back in step
// once retrained and with nothing launched. A reset chip's queues number their packets from 0 again while the
// peer's keep theirs, and an RX queue drops a packet whose 8-bit number is not the one it expects or under 128
// past it, the TX resending without end (observed: the peer's RX held its number after every one-device reset, the
// reset chip's RX stayed at 0 whenever the peer's TX had passed 128). Queue 0, which carries the base firmware's
// own exchange at link-up, came back in step with the retrain every time.
void resync_eth_link(TtSimApi &api, EthEnd fresh, EthEnd peer) {
    expect_eth_lines(api, fresh, peer);
    expect_eth_lines(api, peer, fresh);
}

void hold_erisc1(TtSimApi &api, EthEnd end) {
    const uint64_t reset = open_eth_reg(api, end, soft_reset_addr);
    write_u32(api, reset, read_u32(api, reset) | erisc1_reset);
    read_u32(api, reset);
}

// Loads `program` and its config into a held ERISC1. Refuses an ERISC1 that is running: it is another client's.
void load_erisc1(TtSimApi &api, EthEnd end, const uint8_t *program, uint32_t program_bytes, const void *config,
                 uint32_t config_bytes) {
    const uint64_t reset = open_eth_reg(api, end, soft_reset_addr);
    if (!(read_u32(api, reset) & erisc1_reset)) {
        throw std::runtime_error(eth_end_name(end) + ": ERISC1 is running");
    }
    api.pci_mem_wr_bytes(open_eth_l1(api, end, TT_ETH_FW_ADDR), program, program_bytes);
    const std::array<uint8_t, TT_ETH_LINES_BYTES> zeros{};
    api.pci_mem_wr_bytes(eth_scratch_addr(end.chip, TT_ETH_LINES_ADDR), zeros.data(), uint32_t(zeros.size()));
    api.pci_mem_wr_bytes(eth_scratch_addr(end.chip, TT_ETH_CONFIG_ADDR), config, config_bytes);
    read_u32(api, eth_scratch_addr(end.chip, TT_ETH_CONFIG_ADDR));
    write_u32(api, open_eth_reg(api, end, erisc1_reset_pc), TT_ETH_FW_ADDR);
    read_u32(api, eth_scratch_addr(end.chip, uint32_t(erisc1_reset_pc - tile_reg_window_base)));
}

void release_erisc1(TtSimApi &api, EthEnd end) {
    const uint64_t reset = open_eth_reg(api, end, soft_reset_addr);
    write_u32(api, reset, read_u32(api, reset) & ~erisc1_reset);
}

void release_eth_ends(TtSimApi &api, const std::vector<EthEnd> &ends) {
    for (const EthEnd &end : ends) {
        release_erisc1(api, end);
    }
}

void hold_eth_ends(TtSimApi &api, const std::vector<EthEnd> &ends) {
    for (const EthEnd &end : ends) {
        hold_erisc1(api, end);
    }
}

// The wall clock's rate on the tile at `coord`, against the host's clock over 100 ms.
double tile_clock_mhz(TtSimApi &api, size_t chip, uint32_t coord) {
    const uint64_t clock = open_tile_reg(api, chip, coord, tile_wall_clock);
    const auto host_begin = std::chrono::steady_clock::now();
    const uint32_t begin = read_u32(api, clock);
    const timespec pause = {0, 100000000L};
    nanosleep(&pause, nullptr);
    const uint32_t end_ticks = read_u32(api, clock);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - host_begin).count();
    return double(end_ticks - begin) / us;
}

double eth_clock_mhz(TtSimApi &api, EthEnd end) {
    return tile_clock_mhz(api, end.chip, eth_coord(end.channel));
}

// What the wall clock of the tile at `coord` will read when the host's clock reads `at`. Wall clocks are not aligned
// across chips, nor between a chip's ETH and Tensix tiles, so cores start together at their own clock's time for one
// host time. A read's round trip differs by chip by up to microseconds, so the clock is taken as read at the middle of
// the fastest of several reads.
uint32_t wall_clock_at(TtSimApi &api, size_t chip, uint32_t coord, double mhz,
                       std::chrono::steady_clock::time_point at) {
    const uint64_t reg = open_tile_reg(api, chip, coord, tile_wall_clock);
    double best_us = 0;
    uint32_t clock = 0;
    std::chrono::steady_clock::time_point read_at;
    for (int i = 0; i < 8; ++i) {
        const auto before = std::chrono::steady_clock::now();
        const uint32_t value = read_u32(api, reg);
        const auto after = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(after - before).count();
        if (i == 0 || us < best_us) {
            best_us = us;
            clock = value;
            read_at = before + (after - before) / 2;
        }
    }
    return clock + uint32_t(mhz * std::chrono::duration<double, std::micro>(at - read_at).count());
}

// How far the wall clock of the tile at `to` runs ahead of the one at `from` on chip `chip`, read between two of
// `from`'s reads and taken against the later one: at most the true offset, so a start posted with it never waits.
uint32_t wall_clock_offset(TtSimApi &api, size_t chip, uint32_t from, uint32_t to) {
    (void)read_u32(api, open_tile_reg(api, chip, from, tile_wall_clock));
    const uint32_t clock = read_u32(api, open_tile_reg(api, chip, to, tile_wall_clock));
    return clock - read_u32(api, open_tile_reg(api, chip, from, tile_wall_clock));
}

// An end's place in the per-end clocks of `chips` chips (eth_end_clocks).
size_t eth_end_index(EthEnd end) {
    return end.chip * eth_channels + end.channel;
}

// Each of `ends`' wall clocks at host time `at` (wall_clock_at), by eth_end_index: ETH starts are posted and their
// times read on each end's own clock.
std::vector<uint32_t> eth_end_clocks(TtSimApi &api, const std::vector<EthEnd> &ends, size_t chips, double mhz,
                                     std::chrono::steady_clock::time_point at) {
    std::vector<uint32_t> clocks(chips * eth_channels);
    for (const EthEnd &end : ends) {
        clocks[eth_end_index(end)] = wall_clock_at(api, end.chip, eth_coord(end.channel), mhz, at);
    }
    return clocks;
}

// Reads the result at `addr` of the tile at `coord` until its nonce is `nonce`; false if `deadline` passes first.
template<typename Result>
bool poll_result(TtSimApi &api, size_t chip, uint32_t coord, uint32_t addr, uint32_t nonce, Result &result,
                 std::chrono::steady_clock::time_point deadline) {
    for (;;) {
        read_tile_bytes(api, chip, coord, addr, &result, sizeof(result));
        if (result.nonce == nonce) {
            return true;
        }
        if (result.nonce == pcie_read_failed) {
            throw std::runtime_error(worker_name(chip, coord) + " no longer answers the host's reads");
        }
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
    }
}

struct EthBenchRun {
    uint32_t bytes = 0;
    std::vector<double> gbs; // Per end, payload sent each way.
};

// With `bytes` 0 the ends ping `total` rounds, and the run holds each end's microseconds per round.
EthBenchRun run_link_bench(TtSimApi &api, const std::vector<EthEnd> &ends, uint32_t bytes, uint64_t total, double mhz) {
    const uint32_t slots = bytes ? std::min(16u, TT_ETH_SLOT_SPAN / bytes) : 0u;
    const uint32_t pieces = uint32_t(bytes ? total / bytes : total);
    const TtEthBenchConfig config{uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u, slots,
                                  bytes, pieces};
    for (const EthEnd &end : ends) {
        load_erisc1(api, end, erisc_bench_program, uint32_t(sizeof(erisc_bench_program)), &config, sizeof(config));
    }
    for (const EthEnd &end : ends) {
        release_erisc1(api, end);
    }
    EthBenchRun run{bytes, std::vector<double>(ends.size())};
    std::vector<TtEthBenchResult> results(ends.size());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::string stuck;
    for (size_t i = 0; i < ends.size(); ++i) {
        const TtEthBenchResult &result = results[i];
        if (!poll_result(api, ends[i].chip, eth_coord(ends[i].channel), TT_ETH_RESULT_ADDR, config.nonce, results[i],
                         deadline)) {
            stuck += "\n  " + eth_end_name(ends[i]) + ": sent " + std::to_string(result.sent) + ", credit " +
                     std::to_string(result.credit) + ", received " + std::to_string(result.received) + ", credited " +
                     std::to_string(result.credited);
            continue;
        }
        const double seconds = double(result.end - result.start) / (mhz * 1e6);
        run.gbs[i] = bytes ? double(pieces) * double(bytes - TT_ETH_TRAILER_BYTES) / seconds / 1e9
                           : seconds * 1e6 / double(pieces);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("link bench of " + std::to_string(pieces) + " pieces did not finish:" + stuck);
    }
    for (const EthEnd &end : ends) {
        hold_erisc1(api, end);
    }
    return run;
}

void print_link_bench(const EthBenchRun &run, const std::vector<EthEnd> &ends, size_t chips) {
    std::vector<double> sorted = run.gbs;
    std::sort(sorted.begin(), sorted.end());
    if (!run.bytes) {
        std::printf("ping: a 16-byte line one way, min %.3f median %.3f max %.3f us (%zu ends)\n", sorted.front(),
                    sorted[sorted.size() / 2], sorted.back(), sorted.size());
        return;
    }
    std::vector<double> per_chip(chips);
    for (size_t i = 0; i < ends.size(); ++i) {
        per_chip[ends[i].chip] += run.gbs[i];
    }
    std::printf("piece %6u B: per link each way min %.2f median %.2f max %.2f GB/s (%zu ends); per chip sent min %.1f "
                "max %.1f GB/s\n",
                run.bytes, sorted.front(), sorted[sorted.size() / 2], sorted.back(), sorted.size(),
                *std::min_element(per_chip.begin(), per_chip.end()),
                *std::max_element(per_chip.begin(), per_chip.end()));
}

constexpr uint8_t erisc_a2a_program[] = {
#include "erisc_a2a.inc"
};
static_assert(TT_ETH_FW_ADDR + sizeof(erisc_a2a_program) <= TT_ETH_FW_END, "the ERISC image overlaps base firmware");
static_assert(TT_A2A_END_ADDR <= TT_ETH_LINES_ADDR, "the all-to-all's queues overlap the lines");
static_assert(TT_ETH_CONFIG_ADDR + sizeof(TtA2aConfig) <= TT_A2A_PROFILE_ADDR,
              "the all-to-all profile overlaps its config");

constexpr uint32_t eth_link_bytes_per_us = 25000; // 200G: 25 GB/s each way per link.
// TX slots cover the link's latency: a piece's trip to the peer and its landed count's trip back.
constexpr uint32_t a2a_tx_window = 0x20000u;
constexpr uint32_t a2a_src_addr = 0x100000u, a2a_dst_addr = 0x140000u, a2a_region_bytes = 0x40000u;

// The chip's 8 workers, in translated coordinates every harvesting keeps.
constexpr std::array<uint16_t, TT_A2A_WORKERS> a2a_workers = {1u | 2u << 6, 2u | 2u << 6, 3u | 2u << 6, 4u | 2u << 6,
                                                              1u | 3u << 6, 2u | 3u << 6, 3u | 3u << 6, 4u | 3u << 6};

struct A2aRoutes {
    std::vector<std::array<std::array<uint8_t, 2>, TT_A2A_MAX_CHIPS>> route; // Per chip, per destination and lane.
    std::vector<uint32_t> ring_channels; // Per chip, the mask of channels whose links are ring steps.
};

// Line first, then around the ring; a ring distance of 2 goes up from even x and down from odd x. With `block`, only
// within each 4 x 2 block of two adjacent line positions (y / 2), whose routes stay inside it.
A2aRoutes a2a_routes(const EthPorts &ports, const EthGrid &grid, bool block) {
    const size_t chips = ports.size();
    A2aRoutes routes;
    routes.route.resize(chips);
    routes.ring_channels.assign(chips, 0);
    for (size_t chip = 0; chip < chips; ++chip) {
        const auto [x, y] = grid.at[chip];
        const auto channels_to = [&](uint32_t px, uint32_t py) {
            return eth_lane_channels(ports, chip, grid.chip[px][py]);
        };
        for (uint32_t c = 0; c < eth_channels; ++c) {
            if (ports[chip][c].peer != SIZE_MAX) {
                routes.ring_channels[chip] |= uint32_t(grid.at[ports[chip][c].peer][1] == y) << c;
            }
        }
        for (size_t dest = 0; dest < chips; ++dest) {
            const auto [dx, dy] = grid.at[dest];
            std::array<uint32_t, 2> lanes{TT_A2A_LOCAL, TT_A2A_LOCAL};
            const bool reached = !block || dy / 2u == y / 2u;
            if (reached && dy != y) {
                lanes = channels_to(x, dy > y ? y + 1 : y - 1);
            } else if (reached && dx != x) {
                const uint32_t up = (dx + EthGrid::ring - x) % EthGrid::ring;
                const bool forward = up == 1 || (up == 2 && x % 2 == 0);
                lanes = channels_to(forward ? (x + 1) % EthGrid::ring : (x + EthGrid::ring - 1) % EthGrid::ring, y);
            }
            routes.route[chip][dest] = {uint8_t(lanes[0]), uint8_t(lanes[1])};
        }
    }
    return routes;
}

// The firmware's out_channel (erisc_a2a.cpp).
uint32_t a2a_out_channel(const A2aRoutes &routes, size_t chip, size_t dest, uint32_t lane, uint32_t arrived) {
    const uint32_t first = routes.route[chip][dest][0];
    if (first == TT_A2A_LOCAL) {
        return TT_A2A_LOCAL;
    }
    const auto ring = [&](uint32_t c) { return (routes.ring_channels[chip] >> c) & 1u; };
    if (ring(first)) {
        lane = arrived != TT_A2A_LOCAL && ring(arrived) ? 1u : 0u;
    }
    return routes.route[chip][dest][lane];
}

struct A2aLoad {
    std::vector<std::array<uint32_t, eth_channels>> tx, rx; // Pieces per end over the run.
    std::vector<std::array<uint32_t, eth_channels>> relay;  // Per end, the mask of channels it forwards from.
    std::vector<std::array<uint64_t, eth_channels>> bytes;  // Payload bytes sent per end over the run.
};

// Walks every piece of one iteration along its route; the counts scale with the iterations.
A2aLoad a2a_load(const EthPorts &ports, const A2aRoutes &routes, uint32_t message, uint32_t payload,
                 uint32_t iterations) {
    const size_t chips = ports.size();
    A2aLoad load{
        std::vector<std::array<uint32_t, eth_channels>>(chips), std::vector<std::array<uint32_t, eth_channels>>(chips),
        std::vector<std::array<uint32_t, eth_channels>>(chips), std::vector<std::array<uint64_t, eth_channels>>(chips)};
    const uint32_t pieces = (message + payload - 1) / payload;
    for (size_t source = 0; source < chips; ++source) {
        for (size_t dest = 0; dest < chips; ++dest) {
            for (uint32_t piece = 0; piece < pieces && dest != source; ++piece) {
                const uint32_t bytes = std::min(payload, message - piece * payload);
                size_t chip = source;
                uint32_t arrived = TT_A2A_LOCAL;
                for (uint32_t hops = 0;; ++hops) {
                    const uint32_t out = a2a_out_channel(routes, chip, dest, piece & 1u, arrived);
                    if (out == TT_A2A_LOCAL) {
                        break;
                    }
                    if (hops > EthGrid::ring + EthGrid::line) {
                        throw std::runtime_error("all-to-all route from chip " + std::to_string(source) + " to " +
                                                 std::to_string(dest) + " does not end");
                    }
                    const EthPort &port = ports[chip][out];
                    load.tx[chip][out] += iterations;
                    load.relay[chip][out] |= arrived == TT_A2A_LOCAL ? 0u : 1u << arrived;
                    load.bytes[chip][out] += uint64_t(bytes) * iterations;
                    chip = port.peer;
                    arrived = port.remote_channel;
                    load.rx[chip][arrived] += iterations;
                }
            }
        }
    }
    return load;
}

uint32_t a2a_word(size_t source, size_t dest, uint32_t offset) {
    return uint32_t(source) << 24 ^ uint32_t(dest) << 16 ^ (offset / 4u) * 2654435761u;
}

uint64_t a2a_worker_addr(TtSimApi &api, size_t chip, size_t peer, uint32_t base, uint32_t message) {
    configure_bar0_window(api, chip, scratch_window, a2a_workers[peer % TT_A2A_WORKERS], 0);
    return eth_scratch_addr(chip, base + uint32_t(peer / TT_A2A_WORKERS) * message);
}

void a2a_write_messages(TtSimApi &api, size_t chips, uint32_t message) {
    std::vector<uint32_t> words(message / 4);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (size_t peer = 0; peer < chips; ++peer) {
            for (uint32_t w = 0; w < words.size(); ++w) {
                words[w] = a2a_word(chip, peer, w * 4u);
            }
            api.pci_mem_wr_bytes(a2a_worker_addr(api, chip, peer, a2a_src_addr, message), words.data(), message);
            std::fill(words.begin(), words.end(), 0xDEADBEEFu);
            api.pci_mem_wr_bytes(a2a_worker_addr(api, chip, peer, a2a_dst_addr, message), words.data(), message);
        }
    }
}

// Every chip's message from every chip that routes to it, as the source wrote it.
void a2a_check_messages(TtSimApi &api, const A2aRoutes &routes, uint32_t message) {
    const size_t chips = routes.route.size();
    std::vector<uint32_t> words(message / 4);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (size_t source = 0; source < chips; ++source) {
            if (routes.route[source][chip][0] == TT_A2A_LOCAL) {
                continue;
            }
            api.pci_mem_rd_bytes(a2a_worker_addr(api, chip, source, a2a_dst_addr, message), words.data(), message);
            for (uint32_t w = 0; w < words.size(); ++w) {
                if (words[w] != a2a_word(source, chip, w * 4u)) {
                    throw std::runtime_error("all-to-all: chip " + std::to_string(chip) + " has word " +
                                             std::to_string(w) + " from chip " + std::to_string(source) + " as " +
                                             std::to_string(words[w]) + ", expected " +
                                             std::to_string(a2a_word(source, chip, w * 4u)));
                }
            }
        }
    }
}

// The share of loop passes in which each step of an end waited.
std::string a2a_profile_line(const std::string &what, EthEnd end, const TtEthBenchResult &result,
                             const TtA2aProfile &profile, double mhz) {
    const uint32_t cycles = result.end - result.start;
    const auto per_piece = [&](uint32_t spent, uint32_t pieces) {
        return std::to_string(spent / std::max(1u, pieces));
    };
    const auto per_pass = [&](uint32_t spent) { return std::to_string(spent / std::max(1u, profile.passes)); };
    const auto share = [&](uint32_t passes) {
        return std::to_string(int(100.0 * passes / std::max(1u, profile.passes) + 0.5)) + "%";
    };
    return "  " + what + " " + eth_end_name(end) + ": " + std::to_string(int(cycles / mhz)) + " us, " +
           std::to_string(profile.passes) + " passes of " + std::to_string(cycles / std::max(1u, profile.passes)) +
           " cycles; waits: send credit " + share(profile.send_credit) + ", send fill " + share(profile.send_fill) +
           ", send txq " + share(profile.send_txq) + ", fill landed " + share(profile.fill_landed) + ", fill ids " +
           share(profile.fill_ids) + ", fill empty " + share(profile.fill_empty) + ", receive empty " +
           share(profile.receive_empty) + ", rx done " + share(profile.done_wait) + "; cycles per pass: send " +
           per_pass(profile.send_cycles) + ", fill " + per_pass(profile.fill_cycles) + ", receive " +
           per_pass(profile.receive_cycles) + ", done " + per_pass(profile.done_cycles) + ", credit " +
           per_pass(profile.credit_cycles) + "; cycles per piece: fill " +
           per_piece(profile.fill_latency, result.sent) + " (forwarded " +
           per_piece(profile.relay_fill_latency, profile.relay_fills) + " over " + std::to_string(profile.relay_fills) +
           ", own " + per_piece(profile.fill_latency - profile.relay_fill_latency, result.sent - profile.relay_fills) +
           "), copy " + per_piece(profile.copy_latency, result.sent) + " (forwarded " +
           per_piece(profile.relay_copy_latency, profile.relay_fills) + ", own " +
           per_piece(profile.copy_latency - profile.relay_copy_latency, result.sent - profile.relay_fills) +
           "), landed " + per_piece(profile.landed_latency, result.sent) + ", rx done " +
           per_piece(profile.done_latency, result.received) + "\n";
}

// An all-to-all loaded on every end and released; each end waits for its start.
struct A2aLaunch {
    std::vector<EthEnd> ends;
    A2aRoutes routes;
    A2aLoad load;
    uint32_t nonce = 0, message = 0;
    uint64_t busiest = 0;        // Payload bytes of the busiest end.
    std::vector<uint32_t> start; // Per end, the start posted to it, on its wall clock.
};

A2aLaunch launch_a2a(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t message, uint32_t slot_bytes,
                     uint32_t iterations, bool block) {
    const size_t chips = ports.size();
    if (message == 0 || message % 16u || (chips + TT_A2A_WORKERS - 1) / TT_A2A_WORKERS * message > a2a_region_bytes) {
        throw std::runtime_error("all-to-all message must be a nonzero multiple of 16 bytes that fits a worker region");
    }
    const uint32_t tx_slots = std::min(TT_A2A_MAX_SLOTS, std::max(4u, a2a_tx_window / slot_bytes));
    const uint32_t rx_addr = TT_ETH_TX_ADDR + tx_slots * slot_bytes;
    const uint32_t rx_slots =
        rx_addr < TT_A2A_QUEUE_ADDR ? std::min(TT_A2A_MAX_SLOTS, (TT_A2A_QUEUE_ADDR - rx_addr) / slot_bytes) : 0;
    if (slot_bytes % 16u || slot_bytes <= TT_ETH_TRAILER_BYTES || rx_slots < 2 * TT_A2A_CREDIT_BATCH) {
        throw std::runtime_error("all-to-all slots must be multiples of 16 bytes, with room for " +
                                 std::to_string(2 * TT_A2A_CREDIT_BATCH) + " RX slots after " +
                                 std::to_string(tx_slots) + " TX slots");
    }
    A2aLaunch launch;
    launch.routes = a2a_routes(ports, grid, block);
    const A2aRoutes &routes = launch.routes;
    launch.ends = mesh_ends(ports);
    launch.load = a2a_load(ports, routes, message, slot_bytes - TT_ETH_TRAILER_BYTES, iterations);
    a2a_write_messages(api, chips, message);
    TtA2aConfig config{};
    config.nonce = uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u;
    config.tx_slots = tx_slots;
    config.rx_slots = rx_slots;
    config.rx_addr = rx_addr;
    config.slot_bytes = slot_bytes;
    config.message = message;
    config.iterations = iterations;
    config.src_addr = a2a_src_addr;
    config.dst_addr = a2a_dst_addr;
    config.chips = uint32_t(chips);
    std::copy(a2a_workers.begin(), a2a_workers.end(), config.workers);
    for (const EthEnd &end : launch.ends) {
        config.chip = uint32_t(end.chip);
        config.channel = end.channel;
        config.ring_channels = routes.ring_channels[end.chip];
        config.rx_pieces = launch.load.rx[end.chip][end.channel];
        config.tx_pieces = launch.load.tx[end.chip][end.channel];
        config.relay_channels = launch.load.relay[end.chip][end.channel];
        for (size_t dest = 0; dest < chips; ++dest) {
            config.route[dest][0] = routes.route[end.chip][dest][0];
            config.route[dest][1] = routes.route[end.chip][dest][1];
        }
        launch.busiest = std::max(launch.busiest, launch.load.bytes[end.chip][end.channel]);
        load_erisc1(api, end, erisc_a2a_program, uint32_t(sizeof(erisc_a2a_program)), &config, sizeof(config));
    }
    for (const EthEnd &end : launch.ends) {
        release_erisc1(api, end);
    }
    launch.nonce = config.nonce;
    launch.message = message;
    launch.start.assign(launch.ends.size(), 0);
    return launch;
}

// Tells every end of `chip` to start when the host's clock reads `at`.
void start_a2a(TtSimApi &api, A2aLaunch &launch, size_t chip, std::chrono::steady_clock::time_point at, double mhz) {
    for (size_t i = 0; i < launch.ends.size(); ++i) {
        const EthEnd end = launch.ends[i];
        if (end.chip == chip) {
            launch.start[i] = wall_clock_at(api, chip, eth_coord(end.channel), mhz, at);
            write_u32(api, open_eth_l1(api, end, TT_ETH_CONFIG_ADDR + offsetof(TtA2aConfig, start)), launch.start[i]);
        }
    }
}

struct A2aRun {
    double us = 0;              // From the start to the last end's last credit.
    double floor_us = 0;        // Busiest link's payload at the line rate.
    double late_us = 0;         // The latest end's begin after its start.
    std::vector<double> end_us; // Per chip, its last end's finish after the start.
    std::string profile;        // The slowest end's and the busiest end's waits.
};

// Waits for every end, holds them, and checks every message.
A2aRun finish_a2a(TtSimApi &api, const A2aLaunch &launch, size_t chips, double mhz) {
    const std::vector<EthEnd> &ends = launch.ends;
    std::vector<TtEthBenchResult> results(ends.size());
    std::vector<TtA2aProfile> profiles(ends.size());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    std::string stuck;
    A2aRun run;
    run.end_us.assign(chips, 0);
    for (size_t i = 0; i < ends.size(); ++i) {
        const TtEthBenchResult &result = results[i];
        const size_t chip = ends[i].chip;
        if (!poll_result(api, chip, eth_coord(ends[i].channel), TT_ETH_RESULT_ADDR, launch.nonce, results[i],
                         deadline)) {
            stuck += "\n  " + eth_end_name(ends[i]) + ": sent " + std::to_string(result.sent) + " of " +
                     std::to_string(launch.load.tx[chip][ends[i].channel]) + ", credit " +
                     std::to_string(result.credit) + ", received " + std::to_string(result.received) + " of " +
                     std::to_string(launch.load.rx[chip][ends[i].channel]) + ", credited " +
                     std::to_string(result.credited);
            continue;
        }
        api.pci_mem_rd_bytes(open_eth_l1(api, ends[i], TT_A2A_PROFILE_ADDR), &profiles[i], sizeof(profiles[i]));
        const double end_us = double(int32_t(result.end - launch.start[i])) / mhz;
        run.us = std::max(run.us, end_us);
        run.late_us = std::max(run.late_us, double(int32_t(result.start - launch.start[i])) / mhz);
        run.end_us[chip] = std::max(run.end_us[chip], end_us);
    }
    for (const EthEnd &end : ends) {
        hold_erisc1(api, end);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("all-to-all did not finish:" + stuck);
    }
    a2a_check_messages(api, launch.routes, launch.message);
    run.floor_us = double(launch.busiest) / eth_link_bytes_per_us;
    size_t slowest = 0, loaded = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        if (results[i].end - results[i].start > results[slowest].end - results[slowest].start) {
            slowest = i;
        }
        if (launch.load.bytes[ends[i].chip][ends[i].channel] >
            launch.load.bytes[ends[loaded].chip][ends[loaded].channel]) {
            loaded = i;
        }
    }
    run.profile = a2a_profile_line("slowest", ends[slowest], results[slowest], profiles[slowest], mhz) +
                  a2a_profile_line("busiest", ends[loaded], results[loaded], profiles[loaded], mhz);
    return run;
}

A2aRun run_a2a(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t message, uint32_t slot_bytes,
               uint32_t iterations, bool block, double mhz) {
    A2aLaunch launch = launch_a2a(api, ports, grid, message, slot_bytes, iterations, block);
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    for (size_t chip = 0; chip < ports.size(); ++chip) {
        start_a2a(api, launch, chip, at, mhz);
    }
    return finish_a2a(api, launch, ports.size(), mhz);
}

constexpr uint8_t erisc_ag_program[] = {
#include "erisc_ag.inc"
};
static_assert(TT_ETH_FW_ADDR + sizeof(erisc_ag_program) <= TT_ETH_FW_END, "the ERISC image overlaps base firmware");
static_assert(TT_AG_END_ADDR <= TT_ETH_LINES_ADDR, "the all-gather's lines overlap the ETH lines");

// Each chip's message and the line's gathered messages, on one worker per chip.
constexpr uint32_t ag_worker = a2a_workers[0];
constexpr uint32_t ag_src_addr = 0x100000u, ag_dst_addr = 0x110000u, ag_dst_bytes = 0x70000u;

uint32_t ag_word(size_t source, uint32_t offset) {
    return uint32_t(source) << 24 ^ (offset / 4u) * 2654435761u;
}

// Gather groups of 8 chips: a line, or a 4 x 2 block of two adjacent line positions on every ring step.
enum class AgShape {
    line,
    block
};
static_assert(2 * EthGrid::ring == EthGrid::line, "a block is a ring by 2 line positions");

uint32_t ag_position(const EthGrid &grid, AgShape shape, size_t chip) {
    const auto [x, y] = grid.at[chip];
    return shape == AgShape::line ? y : 2u * x + y % 2u;
}

// The chip at `position` in `chip`'s group.
size_t ag_member(const EthGrid &grid, AgShape shape, size_t chip, uint32_t position) {
    const auto [x, y] = grid.at[chip];
    return shape == AgShape::line ? grid.chip[x][position] : grid.chip[position / 2u][y - y % 2u + position % 2u];
}

// Every end's config in the groups of `grid`, all but the nonce and start, and the payload the busiest end receives.
struct AgPlan {
    std::vector<std::pair<EthEnd, TtAgConfig>> ends;
    uint64_t busiest = 0;
};

// A lane's pieces of a message, and those crossing a block ring's far side in each direction.
struct AgLane {
    uint32_t pieces = 0;
    uint64_t bytes = 0;
    std::array<uint32_t, 2> far_pieces{};
    std::array<uint64_t, 2> far_bytes{};
};

// Along a line, an end facing up sends the messages of this chip and the ones below and receives those above; it
// pushes what has further to go to the end facing down, its opposite.
void plan_ag_line(AgPlan &plan, const EthPorts &ports, const EthGrid &grid, size_t chip, const TtAgConfig &base,
                  const std::array<AgLane, EthGrid::lanes> &lanes) {
    const auto [x, y] = grid.at[chip];
    const auto lanes_to = [&](uint32_t py) {
        std::array<uint32_t, EthGrid::lanes> channels{TT_AG_NONE, TT_AG_NONE};
        return py < EthGrid::line ? eth_lane_channels(ports, chip, grid.chip[x][py]) : channels;
    };
    for (const bool up : {false, true}) {
        const uint32_t peer = up ? y + 1u : y - 1u, behind = up ? y - 1u : y + 1u;
        if (peer >= EthGrid::line) {
            continue;
        }
        const std::array<uint32_t, EthGrid::lanes> channels = lanes_to(peer), opposite = lanes_to(behind);
        const uint32_t senders = up ? y + 1u : EthGrid::line - y, ahead = EthGrid::line - senders;
        for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
            TtAgConfig config = base;
            config.channel = channels[lane];
            config.lane = lane;
            config.own_hops = ahead - 1u;
            config.push[0] = opposite[lane];
            config.relays = opposite[lane] == TT_AG_NONE ? 0u : 1u;
            config.producer[0] = opposite[lane];
            config.tx_pieces = senders * lanes[lane].pieces;
            config.rx_pieces = ahead * lanes[lane].pieces;
            plan.ends.push_back({EthEnd{chip, channels[lane]}, config});
            plan.busiest = std::max(plan.busiest, ahead * lanes[lane].bytes);
        }
    }
}

// In a block, the line end sends this chip's message to its partner and fans the partner's out to both ring ends.
// The ring end facing direction d sends this chip's and the partner's messages to its neighbour, and on to the far
// side those far_mask sends that way, forwarded from the opposite ring end: relay ring 0 is the opposite end's, 1 the
// line end's.
void plan_ag_block(AgPlan &plan, const EthPorts &ports, const EthGrid &grid, size_t chip, const TtAgConfig &base,
                   const std::array<AgLane, EthGrid::lanes> &lanes) {
    static_assert(EthGrid::ring == 4, "a block's ring reaches its far side in two hops");
    const auto [x, y] = grid.at[chip];
    const std::array<uint32_t, EthGrid::lanes> line = eth_lane_channels(ports, chip, grid.chip[x][y ^ 1u]);
    const std::array<std::array<uint32_t, EthGrid::lanes>, 2> ring = {
        eth_lane_channels(ports, chip, grid.chip[(x + 1u) % EthGrid::ring][y]),
        eth_lane_channels(ports, chip, grid.chip[(x + EthGrid::ring - 1u) % EthGrid::ring][y])};
    for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
        const AgLane &l = lanes[lane];
        TtAgConfig config = base;
        config.channel = line[lane];
        config.lane = lane;
        config.fan = 1u;
        config.push[0] = ring[0][lane];
        config.push[1] = ring[1][lane];
        config.push_ring[0] = 1u;
        config.push_ring[1] = 1u;
        config.tx_pieces = l.pieces;
        config.rx_pieces = l.pieces;
        plan.ends.push_back({EthEnd{chip, line[lane]}, config});
        plan.busiest = std::max(plan.busiest, l.bytes);
        for (uint32_t d = 0; d < 2; ++d) {
            config = base;
            config.channel = ring[d][lane];
            config.lane = lane;
            config.direction = d;
            config.own_hops = TT_AG_FAR;
            config.push[0] = ring[1u - d][lane];
            config.relays = 2u;
            config.producer[0] = ring[1u - d][lane];
            config.producer[1] = line[lane];
            config.producer_line[1] = d;
            config.tx_pieces = 2u * l.pieces + 2u * l.far_pieces[d];
            config.rx_pieces = 2u * l.pieces + 2u * l.far_pieces[1u - d];
            plan.ends.push_back({EthEnd{chip, ring[d][lane]}, config});
            plan.busiest = std::max(plan.busiest, 2u * l.bytes + 2u * l.far_bytes[1u - d]);
        }
    }
}

AgPlan plan_ag(const EthPorts &ports, const EthGrid &grid, AgShape shape, uint32_t message, uint32_t slot_bytes) {
    if (message == 0 || message % 16u || EthGrid::line * message > ag_dst_bytes) {
        throw std::runtime_error("all-gather message must be a nonzero multiple of 16 bytes, at most " +
                                 std::to_string(ag_dst_bytes / EthGrid::line));
    }
    // Every slot is wide (eth_abi.h); TX slots only hold this chip's pieces, and RX slots and the relay rings share
    // the rest.
    const uint32_t wide = slot_bytes - TT_ETH_TRAILER_BYTES + TT_AG_PUSH_BYTES;
    const uint32_t wide_slots = (TT_AG_FREED_ADDR - TT_ETH_TX_ADDR) / wide;
    const uint32_t tx_slots = std::min(8u, wide_slots / 4u);
    const uint32_t rx_slots = std::min(TT_AG_MAX_SLOTS, (wide_slots - tx_slots) / (1u + TT_AG_RELAY_RINGS));
    // A push is one NoC write, so its trailer marks the whole piece landed (eth_abi.h, TT_AG_PUSH_BYTES).
    if ((slot_bytes - TT_ETH_TRAILER_BYTES) % 32u || slot_bytes <= TT_ETH_TRAILER_BYTES ||
        wide > TT_NOC_MAX_BULK_BYTES || rx_slots < 2 * TT_AG_CREDIT_BATCH) {
        throw std::runtime_error("all-gather slots must be 16 bytes past a multiple of 32, at most " +
                                 std::to_string(TT_NOC_MAX_BULK_BYTES - TT_AG_PUSH_BYTES + TT_ETH_TRAILER_BYTES) +
                                 ", with room for " + std::to_string(2 * TT_AG_CREDIT_BATCH) +
                                 " RX and relay slots each");
    }
    const uint32_t payload = slot_bytes - TT_ETH_TRAILER_BYTES, pieces = (message + payload - 1u) / payload;
    if (pieces > 32u) {
        throw std::runtime_error("an all-gather message is at most 32 pieces (far_mask), " + std::to_string(message) +
                                 " bytes takes " + std::to_string(pieces));
    }
    TtAgConfig base{};
    base.slot_bytes = slot_bytes;
    base.tx_slots = tx_slots;
    base.rx_slots = rx_slots;
    base.rx_addr = TT_ETH_TX_ADDR + tx_slots * wide;
    base.relay_slots = rx_slots;
    base.relay_addr = base.rx_addr + rx_slots * wide;
    base.message = message;
    base.src_worker = ag_worker;
    base.src_addr = ag_src_addr;
    base.dst_worker = ag_worker;
    base.dst_addr = ag_dst_addr;
    base.direction = TT_AG_NONE;
    base.push[0] = TT_AG_NONE;
    base.push[1] = TT_AG_NONE;
    // Each lane's pieces cross a block ring's far side in the direction with fewer bytes so far.
    std::array<AgLane, EthGrid::lanes> lanes{};
    for (uint32_t p = 0; p < pieces; ++p) {
        AgLane &lane = lanes[p % EthGrid::lanes];
        const uint32_t bytes = std::min(payload, message - p * payload);
        const uint32_t d = lane.far_bytes[1] < lane.far_bytes[0] ? 1u : 0u;
        base.far_mask |= shape == AgShape::block ? d << p : 0u;
        ++lane.pieces;
        lane.bytes += bytes;
        ++lane.far_pieces[d];
        lane.far_bytes[d] += bytes;
    }
    AgPlan plan;
    for (size_t chip = 0; chip < ports.size(); ++chip) {
        base.position = ag_position(grid, shape, chip);
        if (shape == AgShape::line) {
            plan_ag_line(plan, ports, grid, chip, base, lanes);
        } else {
            plan_ag_block(plan, ports, grid, chip, base, lanes);
        }
    }
    return plan;
}

void ag_write_messages(TtSimApi &api, size_t chips, uint32_t message) {
    std::vector<uint32_t> words(message / 4u);
    const std::vector<uint32_t> poison(EthGrid::line * message / 4u, 0xDEADBEEFu);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t w = 0; w < words.size(); ++w) {
            words[w] = ag_word(chip, w * 4u);
        }
        write_tile_bytes(api, chip, ag_worker, ag_src_addr, words.data(), message);
        write_tile_bytes(api, chip, ag_worker, ag_dst_addr, poison.data(), poison.size() * 4u);
    }
}

// Every chip holds every other message of its group, at its source's position.
void ag_check_messages(TtSimApi &api, const EthGrid &grid, AgShape shape, uint32_t message) {
    std::vector<uint32_t> words(message / 4u);
    for (size_t chip = 0; chip < grid.at.size(); ++chip) {
        for (uint32_t position = 0; position < EthGrid::line; ++position) {
            if (position == ag_position(grid, shape, chip)) {
                continue;
            }
            const size_t source = ag_member(grid, shape, chip, position);
            read_tile_bytes(api, chip, ag_worker, ag_dst_addr + position * message, words.data(), message);
            for (uint32_t w = 0; w < words.size(); ++w) {
                if (words[w] != ag_word(source, w * 4u)) {
                    throw std::runtime_error("all-gather: chip " + std::to_string(chip) + " has word " +
                                             std::to_string(w) + " from chip " + std::to_string(source) + " as " +
                                             std::to_string(words[w]) + ", expected " +
                                             std::to_string(ag_word(source, w * 4u)));
                }
            }
        }
    }
}

struct AgRun {
    double us = 0;       // From the start to the last piece landing.
    double floor_us = 0; // The busiest end's received payload at the link rate.
    double late_us = 0;  // The latest end's begin after its start.
};

// One all-gather in every group at once, every end starting at the same host time; checks every message.
AgRun run_ag(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, AgShape shape, uint32_t message,
             uint32_t slot_bytes, double mhz) {
    AgPlan plan = plan_ag(ports, grid, shape, message, slot_bytes);
    std::vector<std::pair<EthEnd, TtAgConfig>> &ends = plan.ends;
    ag_write_messages(api, ports.size(), message);
    const uint32_t nonce = uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u;
    AgRun run;
    for (auto &[end, config] : ends) {
        config.nonce = nonce;
        load_erisc1(api, end, erisc_ag_program, uint32_t(sizeof(erisc_ag_program)), &config, sizeof(config));
    }
    for (const auto &[end, config] : ends) {
        release_erisc1(api, end);
    }
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    std::vector<uint32_t> start;
    for (const auto &[end, config] : ends) {
        start.push_back(wall_clock_at(api, end.chip, eth_coord(end.channel), mhz, at));
        write_u32(api, open_eth_l1(api, end, TT_ETH_CONFIG_ADDR + offsetof(TtAgConfig, start)), start.back());
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::string stuck;
    for (size_t i = 0; i < ends.size(); ++i) {
        const auto &[end, config] = ends[i];
        TtEthBenchResult result{};
        if (!poll_result(api, end.chip, eth_coord(end.channel), TT_ETH_RESULT_ADDR, nonce, result, deadline)) {
            stuck += "\n  " + eth_end_name(end) + ": sent " + std::to_string(result.sent) + " of " +
                     std::to_string(config.tx_pieces) + ", credit " + std::to_string(result.credit) + ", received " +
                     std::to_string(result.received) + " of " + std::to_string(config.rx_pieces) + ", credited " +
                     std::to_string(result.credited);
            continue;
        }
        run.us = std::max(run.us, double(int32_t(result.end - start[i])) / mhz);
        run.late_us = std::max(run.late_us, double(int32_t(result.start - start[i])) / mhz);
    }
    for (const auto &[end, config] : ends) {
        hold_erisc1(api, end);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("all-gather did not finish:" + stuck);
    }
    ag_check_messages(api, grid, shape, message);
    run.floor_us = double(plan.busiest) / eth_link_bytes_per_us;
    return run;
}

constexpr uint8_t erisc_xfer_program[] = {
#include "erisc_xfer.inc"
};
static_assert(TT_ETH_FW_ADDR + sizeof(erisc_xfer_program) <= TT_ETH_FW_END, "the ERISC image overlaps base firmware");

// A collective on the static-schedule engine (eth_abi.h, TtXferConfig): its pieces, and the streams each end sends.
// A stream holds the sender's own pieces, or those one other end of the chip, its feeder, pushes into it. The firmware
// takes each stream in order, so the planner orders it by an estimate of when each piece can go (xfer_finish).
struct XferPiece {
    size_t source, dest;    // dest is SIZE_MAX for a gather.
    uint32_t offset, bytes; // In the source's message.
    uint32_t producers = 0; // Producers counting in at the first tail line (eth_abi.h), or 0 for one writing the tag.
};

// A piece's place in a stream.
struct XferHop {
    uint32_t stream, entry;
};

struct XferEntry {
    uint32_t piece;
    uint32_t src;                             // The slot at the sender.
    TtXferRx rx;                              // The slot at the receiver, its landing and pushes; tags are set per run.
    std::array<XferHop, TT_XFER_PUSHES> next; // The pushes' hops, as rx.push_coord.
    double send_us = 0;                       // Estimated.
};

struct XferStream {
    uint32_t sender; // End index.
    uint32_t feeder; // End index, or TT_XFER_NONE for the sender's own pieces.
    std::vector<XferEntry> entries;
};

struct XferEndPlan {
    EthEnd end;
    uint32_t peer = TT_XFER_NONE;
    uint32_t next_slot = TT_ETH_TX_ADDR;
    uint64_t received = 0;        // Payload bytes.
    std::vector<uint32_t> tx, rx; // Stream indices.
};

struct XferPlan {
    std::vector<XferEndPlan> ends;
    std::vector<uint32_t> end_at; // Per chip and channel, the end index or TT_XFER_NONE.
    std::vector<XferStream> streams;
    std::vector<XferPiece> pieces;
};

uint32_t xfer_end(XferPlan &plan, const EthPorts &ports, size_t chip, uint32_t channel) {
    uint32_t &at = plan.end_at[chip * eth_channels + channel];
    if (at == TT_XFER_NONE) {
        at = uint32_t(plan.ends.size());
        plan.ends.emplace_back();
        plan.ends.back().end = EthEnd{chip, channel};
    }
    return at;
}

uint32_t xfer_slot(XferEndPlan &end, uint32_t bytes) {
    const uint32_t slot = end.next_slot;
    end.next_slot += bytes + TT_XFER_TAIL_BYTES;
    if (end.next_slot > TT_XFER_SLOTS_END) {
        throw std::runtime_error(eth_end_name(end.end) + ": the transfer's slots pass " +
                                 std::to_string(TT_XFER_SLOTS_END));
    }
    return slot;
}

// Sends `piece` from `chip` on `channel`, in the stream `feeder` pushes into, or the own stream.
XferHop xfer_send(XferPlan &plan, const EthPorts &ports, uint32_t piece, size_t chip, uint32_t channel,
                  uint32_t feeder) {
    const EthPort &port = ports[chip][channel];
    const uint32_t sender = xfer_end(plan, ports, chip, channel);
    const uint32_t receiver = xfer_end(plan, ports, port.peer, port.remote_channel);
    plan.ends[sender].peer = receiver;
    const std::vector<uint32_t> &tx = plan.ends[sender].tx;
    auto it = std::find_if(tx.begin(), tx.end(), [&](uint32_t s) { return plan.streams[s].feeder == feeder; });
    uint32_t stream = it == tx.end() ? uint32_t(plan.streams.size()) : *it;
    if (it == tx.end()) {
        plan.streams.push_back({sender, feeder, {}});
        plan.ends[sender].tx.push_back(stream);
        plan.ends[receiver].rx.push_back(stream);
    }
    const uint32_t bytes = plan.pieces[piece].bytes;
    XferEntry entry{piece, xfer_slot(plan.ends[sender], bytes), {}, {}};
    entry.rx.slot = xfer_slot(plan.ends[receiver], bytes);
    entry.rx.bytes = bytes;
    entry.rx.land_coord = TT_XFER_NONE;
    std::fill(std::begin(entry.rx.push_coord), std::end(entry.rx.push_coord), TT_XFER_NONE);
    plan.ends[receiver].received += bytes;
    plan.streams[stream].entries.push_back(entry);
    return {stream, uint32_t(plan.streams[stream].entries.size() - 1u)};
}

size_t xfer_receiver_chip(const XferPlan &plan, XferHop hop) {
    return plan.ends[plan.ends[plan.streams[hop.stream].sender].peer].end.chip;
}

// Lands the piece of `hop` at `addr` on the worker at `coord`, with its tail when the worker watches it land.
void xfer_land(XferPlan &plan, XferHop hop, uint32_t coord, uint32_t addr, bool tail) {
    TtXferRx &rx = plan.streams[hop.stream].entries[hop.entry].rx;
    rx.land_coord = coord;
    rx.land_addr = addr;
    rx.land_bytes = rx.bytes + (tail ? TT_XFER_TAIL_BYTES : 0u);
}

// The receiver of `hop` pushes the piece into the end on `channel` of its chip, which sends it on.
XferHop xfer_push(XferPlan &plan, const EthPorts &ports, XferHop hop, uint32_t channel) {
    const XferHop next =
        xfer_send(plan, ports, plan.streams[hop.stream].entries[hop.entry].piece, xfer_receiver_chip(plan, hop),
                  channel, plan.ends[plan.streams[hop.stream].sender].peer);
    XferEntry &entry = plan.streams[hop.stream].entries[hop.entry];
    uint32_t *free = std::find(std::begin(entry.rx.push_coord), std::end(entry.rx.push_coord), TT_XFER_NONE);
    if (free == std::end(entry.rx.push_coord)) {
        throw std::runtime_error("a transfer piece pushes to more than " + std::to_string(TT_XFER_PUSHES) + " ends");
    }
    const size_t p = size_t(free - std::begin(entry.rx.push_coord));
    *free = eth_coord(channel);
    entry.rx.push_addr[p] = plan.streams[next.stream].entries[next.entry].src;
    entry.next[p] = next;
    return next;
}

// Link latency and a relay's hand-off (seen, pushed, seen), as measured on the AG8 block.
constexpr double xfer_hop_us = 0.35, xfer_relay_us = 0.25;

// Orders every stream by when its pieces can go, as each end would send them first come, first served: own pieces
// are ready at the start, a pushed piece a relay after it lands. Refuses an end with more streams than the firmware
// takes; own streams go last, so an end sends a piece with hops behind it first.
void xfer_finish(XferPlan &plan) {
    using Ready = std::tuple<double, uint64_t, uint32_t, uint32_t>; // Time, order, stream, entry.
    std::priority_queue<Ready, std::vector<Ready>, std::greater<Ready>> ready;
    uint64_t order = 0;
    for (uint32_t s = 0; s < plan.streams.size(); ++s) {
        for (uint32_t e = 0; e < plan.streams[s].entries.size() && plan.streams[s].feeder == TT_XFER_NONE; ++e) {
            ready.push({0.0, order++, s, e});
        }
    }
    std::vector<double> busy(plan.ends.size());
    while (!ready.empty()) {
        const auto [at, unused, s, e] = ready.top();
        ready.pop();
        XferEntry &entry = plan.streams[s].entries[e];
        double &free = busy[plan.streams[s].sender];
        entry.send_us = std::max(at, free);
        free = entry.send_us + double(entry.rx.bytes + TT_XFER_TAIL_BYTES) / eth_link_bytes_per_us;
        for (uint32_t p = 0; p < TT_XFER_PUSHES && entry.rx.push_coord[p] != TT_XFER_NONE; ++p) {
            ready.push({free + xfer_hop_us + xfer_relay_us, order++, entry.next[p].stream, entry.next[p].entry});
        }
    }
    // Each entry's new place in its stream, so the hops follow the sort.
    std::vector<std::vector<uint32_t>> moved(plan.streams.size());
    for (uint32_t s = 0; s < plan.streams.size(); ++s) {
        std::vector<XferEntry> &entries = plan.streams[s].entries;
        std::vector<uint32_t> by_time(entries.size());
        std::iota(by_time.begin(), by_time.end(), 0u);
        std::stable_sort(by_time.begin(), by_time.end(),
                         [&](uint32_t a, uint32_t b) { return entries[a].send_us < entries[b].send_us; });
        std::vector<XferEntry> sorted;
        moved[s].resize(entries.size());
        for (uint32_t e : by_time) {
            moved[s][e] = uint32_t(sorted.size());
            sorted.push_back(entries[e]);
        }
        entries = std::move(sorted);
    }
    for (XferStream &stream : plan.streams) {
        for (XferEntry &entry : stream.entries) {
            for (uint32_t p = 0; p < TT_XFER_PUSHES && entry.rx.push_coord[p] != TT_XFER_NONE; ++p) {
                entry.next[p].entry = moved[entry.next[p].stream][entry.next[p].entry];
            }
        }
    }
    for (XferEndPlan &end : plan.ends) {
        if (end.tx.size() > TT_XFER_STREAMS || end.rx.size() > TT_XFER_STREAMS) {
            throw std::runtime_error(eth_end_name(end.end) + ": more than " + std::to_string(TT_XFER_STREAMS) +
                                     " transfer streams");
        }
        std::stable_partition(end.tx.begin(), end.tx.end(),
                              [&](uint32_t s) { return plan.streams[s].feeder != TT_XFER_NONE; });
    }
    // The peer takes the streams in this order, so a sized transfer's RX slots follow its TX slots.
    for (const XferEndPlan &end : plan.ends) {
        if (!end.tx.empty()) {
            plan.ends[end.peer].rx = end.tx;
        }
    }
    for (XferStream &stream : plan.streams) {
        for (XferEntry &entry : stream.entries) {
            for (uint32_t p = 0; p < TT_XFER_PUSHES && entry.rx.push_coord[p] != TT_XFER_NONE; ++p) {
                const std::vector<uint32_t> &tx = plan.ends[plan.streams[entry.next[p].stream].sender].tx;
                const auto at = std::find(tx.begin(), tx.end(), entry.next[p].stream);
                entry.rx.push_coord[p] = tt_xfer_push(entry.rx.push_coord[p], uint32_t(at - tx.begin()));
            }
        }
    }
}

// The worker and address on `chip` where `source`'s message lands.
using AgLanding = std::function<std::pair<uint32_t, uint32_t>(size_t chip, size_t source)>;

// AG8 in every 4 x 2 block, routed as plan_ag_block: a piece crosses the line pair, goes both ways around the ring
// from its source and its partner, and on to the far side in the direction its lane has sent fewer bytes so far.
XferPlan plan_xfer_ag_block(const EthPorts &ports, const EthGrid &grid, uint32_t message, uint32_t payload,
                            const AgLanding &landing) {
    static_assert(EthGrid::ring == 4, "a block's ring reaches its far side in two hops");
    if (message == 0 || message % 32u || payload == 0 || payload % 32u ||
        payload + TT_XFER_TAIL_BYTES > TT_NOC_MAX_BULK_BYTES) {
        throw std::runtime_error("transfer all-gather: message and pieces must be nonzero multiples of 32 bytes, "
                                 "pieces at most " +
                                 std::to_string(TT_NOC_MAX_BULK_BYTES - TT_XFER_TAIL_BYTES));
    }
    XferPlan plan;
    plan.end_at.assign(ports.size() * eth_channels, TT_XFER_NONE);
    const uint32_t count = (message + payload - 1u) / payload;
    std::array<std::array<uint64_t, 2>, EthGrid::lanes> far_bytes{};
    for (uint32_t p = 0; p < count; ++p) {
        const uint32_t lane = p % EthGrid::lanes, bytes = std::min(payload, message - p * payload);
        const uint32_t far = far_bytes[lane][1] < far_bytes[lane][0] ? 1u : 0u;
        far_bytes[lane][far] += bytes;
        const auto ring_channel = [&](size_t chip, uint32_t d) {
            const auto [x, y] = grid.at[chip];
            return eth_lane_channels(ports, chip,
                                     grid.chip[(x + (d ? EthGrid::ring - 1u : 1u)) % EthGrid::ring][y])[lane];
        };
        for (size_t source = 0; source < ports.size(); ++source) {
            const uint32_t piece = uint32_t(plan.pieces.size());
            plan.pieces.push_back({source, SIZE_MAX, p * payload, bytes});
            const auto land = [&](XferHop hop) {
                const auto [coord, addr] = landing(xfer_receiver_chip(plan, hop), source);
                xfer_land(plan, hop, coord, addr + p * payload, false);
            };
            const auto [x, y] = grid.at[source];
            const size_t partner = grid.chip[x][y ^ 1u];
            // Around the ring from `chip`: its own piece, or the one `line` delivered.
            const auto spread = [&](size_t chip, const XferHop *line) {
                for (uint32_t d = 0; d < 2; ++d) {
                    const XferHop hop = line ? xfer_push(plan, ports, *line, ring_channel(chip, d))
                                             : xfer_send(plan, ports, piece, chip, ring_channel(chip, d), TT_XFER_NONE);
                    land(hop);
                    if (d == far) {
                        land(xfer_push(plan, ports, hop, ring_channel(xfer_receiver_chip(plan, hop), d)));
                    }
                }
            };
            const XferHop line =
                xfer_send(plan, ports, piece, source, eth_lane_channels(ports, source, partner)[lane], TT_XFER_NONE);
            land(line);
            spread(source, nullptr);
            spread(partner, &line);
        }
    }
    xfer_finish(plan);
    return plan;
}

// Where chip `source`'s message lands in an all-gather over the grid: on a2a worker source % TT_A2A_WORKERS, after the
// messages of the lower sources there.
std::pair<uint32_t, uint32_t> ag_grid_landing(size_t source, uint32_t message) {
    return {a2a_workers[source % TT_A2A_WORKERS], ag_dst_addr + uint32_t(source / TT_A2A_WORKERS) * message};
}

// The all-gather over the grid (AG32): a piece goes both ways along its source's line, and each chip of that line,
// the source too, sends it both ways around its ring and on to the far side in the direction its lane has sent fewer
// bytes so far. A line relay lands it and pushes it on along the line and both ways around the ring.
XferPlan plan_xfer_ag_grid(const EthPorts &ports, const EthGrid &grid, uint32_t message, uint32_t payload,
                           const AgLanding &landing) {
    static_assert(EthGrid::ring == 4, "a ring reaches its far side in two hops");
    const size_t chips = ports.size();
    if (message == 0 || message % 32u || payload == 0 || payload % 32u ||
        payload + TT_XFER_TAIL_BYTES > TT_NOC_MAX_BULK_BYTES) {
        throw std::runtime_error("transfer all-gather over the grid: message and pieces must be nonzero multiples of "
                                 "32 bytes, pieces at most " +
                                 std::to_string(TT_NOC_MAX_BULK_BYTES - TT_XFER_TAIL_BYTES));
    }
    XferPlan plan;
    plan.end_at.assign(chips * eth_channels, TT_XFER_NONE);
    const uint32_t count = (message + payload - 1u) / payload;
    std::array<std::array<uint64_t, 2>, EthGrid::lanes> far_bytes{};
    for (uint32_t p = 0; p < count; ++p) {
        const uint32_t lane = p % EthGrid::lanes, bytes = std::min(payload, message - p * payload);
        const uint32_t far = far_bytes[lane][1] < far_bytes[lane][0] ? 1u : 0u;
        far_bytes[lane][far] += bytes;
        const auto toward = [&](size_t chip, uint32_t px, uint32_t py) {
            return eth_lane_channels(ports, chip, grid.chip[px][py])[lane];
        };
        for (size_t source = 0; source < chips; ++source) {
            const uint32_t piece = uint32_t(plan.pieces.size());
            plan.pieces.push_back({source, SIZE_MAX, p * payload, bytes});
            const auto land = [&](const XferHop &hop) {
                const auto [worker, addr] = landing(xfer_receiver_chip(plan, hop), source);
                xfer_land(plan, hop, worker, addr + p * payload, false);
            };
            // Around the ring from `chip`: the source's own piece, or the one `line` delivered.
            const auto spread = [&](size_t chip, const XferHop *line) {
                const auto [x, y] = grid.at[chip];
                for (uint32_t d = 0; d < 2; ++d) {
                    const uint32_t step = d ? EthGrid::ring - 1u : 1u;
                    const uint32_t channel = toward(chip, (x + step) % EthGrid::ring, y);
                    const XferHop hop = line ? xfer_push(plan, ports, *line, channel)
                                             : xfer_send(plan, ports, piece, chip, channel, TT_XFER_NONE);
                    land(hop);
                    if (d == far) {
                        const size_t next = xfer_receiver_chip(plan, hop);
                        const XferHop on =
                            xfer_push(plan, ports, hop, toward(next, (x + 2u * step) % EthGrid::ring, y));
                        land(on);
                    }
                }
            };
            // Each line chain first, so that a relay's first push goes on along the line.
            const auto [x, y] = grid.at[source];
            std::vector<XferHop> line;
            for (int d = -1; d <= 1; d += 2) {
                for (int py = int(y) + d; py >= 0 && py < int(EthGrid::line); py += d) {
                    const uint32_t channel = toward(grid.chip[x][uint32_t(py - d)], x, uint32_t(py));
                    line.push_back(py == int(y) + d ? xfer_send(plan, ports, piece, source, channel, TT_XFER_NONE)
                                                    : xfer_push(plan, ports, line.back(), channel));
                    land(line.back());
                }
            }
            spread(source, nullptr);
            for (const XferHop &hop : line) {
                spread(xfer_receiver_chip(plan, hop), &hop);
            }
        }
    }
    xfer_finish(plan);
    return plan;
}

// The chips from `source` to `dest`: along the line, then around the ring. A ring distance of 2 goes up from even x and
// down from odd x across the grid, as a2a_routes does; within a 4 x 2 block it goes up in the source's row and down in
// the other, so that every link of the block carries 4 messages of each lane.
std::vector<size_t> xfer_a2a_path(const EthGrid &grid, bool block, size_t source, size_t dest) {
    static_assert(EthGrid::ring == 4, "a ring reaches its far side in two hops");
    const auto [x, y] = grid.at[source];
    const auto [dx, dy] = grid.at[dest];
    std::vector<size_t> path{source};
    for (uint32_t cy = y; cy != dy;) {
        cy = dy > cy ? cy + 1u : cy - 1u;
        path.push_back(grid.chip[x][cy]);
    }
    const uint32_t up = (dx + EthGrid::ring - x) % EthGrid::ring;
    const bool forward = up == 1u || (up == 2u && (block ? dy == y : x % 2u == 0));
    for (uint32_t cx = x; cx != dx;) {
        cx = (cx + (forward ? 1u : EthGrid::ring - 1u)) % EthGrid::ring;
        path.push_back(grid.chip[cx][dy]);
    }
    return path;
}

// The all-to-all over the grid, or within every 4 x 2 block, along xfer_a2a_path. A piece's lane alternates with its
// index, source and destination, so single-piece messages use both lanes; each source's messages to its farthest chips
// go first.
XferPlan plan_xfer_a2a(const EthPorts &ports, const EthGrid &grid, bool block, uint32_t message, uint32_t payload) {
    const size_t chips = ports.size();
    if (message == 0 || message % 32u || (chips + TT_A2A_WORKERS - 1u) / TT_A2A_WORKERS * message > a2a_region_bytes ||
        payload == 0 || payload % 32u || payload + TT_XFER_TAIL_BYTES > TT_NOC_MAX_BULK_BYTES) {
        throw std::runtime_error("transfer all-to-all: message and pieces must be nonzero multiples of 32 bytes, "
                                 "messages at most " +
                                 std::to_string(a2a_region_bytes / ((chips + TT_A2A_WORKERS - 1u) / TT_A2A_WORKERS)) +
                                 ", pieces at most " + std::to_string(TT_NOC_MAX_BULK_BYTES - TT_XFER_TAIL_BYTES));
    }
    XferPlan plan;
    plan.end_at.assign(chips * eth_channels, TT_XFER_NONE);
    const uint32_t count = (message + payload - 1u) / payload;
    for (uint32_t p = 0; p < count; ++p) {
        const uint32_t bytes = std::min(payload, message - p * payload);
        for (size_t source = 0; source < chips; ++source) {
            std::vector<std::vector<size_t>> paths;
            for (size_t dest = 0; dest < chips; ++dest) {
                if (dest != source && (!block || grid.at[dest][1] / 2u == grid.at[source][1] / 2u)) {
                    paths.push_back(xfer_a2a_path(grid, block, source, dest));
                }
            }
            std::stable_sort(paths.begin(), paths.end(),
                             [](const auto &a, const auto &b) { return a.size() > b.size(); });
            for (const std::vector<size_t> &path : paths) {
                const uint32_t piece = uint32_t(plan.pieces.size());
                const uint32_t lane = uint32_t(p + source + path.back()) % EthGrid::lanes;
                plan.pieces.push_back({source, path.back(), p * payload, bytes});
                XferHop hop = xfer_send(plan, ports, piece, source, eth_lane_channels(ports, path[0], path[1])[lane],
                                        TT_XFER_NONE);
                for (size_t i = 1; i + 1 < path.size(); ++i) {
                    hop = xfer_push(plan, ports, hop, eth_lane_channels(ports, path[i], path[i + 1])[lane]);
                }
                xfer_land(plan, hop, a2a_workers[source % TT_A2A_WORKERS],
                          a2a_dst_addr + uint32_t(source / TT_A2A_WORKERS) * message + p * payload, false);
            }
        }
    }
    xfer_finish(plan);
    return plan;
}

uint32_t xfer_tag(uint32_t nonce, uint32_t piece) {
    return tt_nonce_add(nonce, piece + 1u);
}

// What a piece's first tail line holds once it is ready (eth_abi.h).
uint32_t xfer_ready(const XferPiece &piece, uint32_t nonce, uint32_t index) {
    return piece.producers ? piece.producers : xfer_tag(nonce, index);
}

// The word at `offset` of a piece of the collective's messages.
using XferWord = std::function<uint32_t(const XferPiece &piece, uint32_t offset)>;

// One transfer of a launch: its plan, the words of its own pieces, and its nonce. Without `word` the transfer is
// sized: a TtEp32SizeJob writes its lists and posts its start, and its producers write the own pieces.
// A run's waves (eth_abi.h, TtXferConfig waves).
struct XferWaves {
    uint32_t count, tag_step, slot_sets, slot_stride, land_parity;
    bool refeed;
};
constexpr XferWaves xfer_one_wave{1u, 0u, 1u, 0u, 0u, false};

struct XferRun {
    const XferPlan *plan;
    XferWord word;
    uint32_t nonce;
    bool trace = false; // Leaves a TtXferTrace on every end; one run of a launch at most.
    bool gated = false; // Its starts posted by gate jobs (TtEp32GateJob).
    XferWaves waves = xfer_one_wave;
    uint32_t rounds = 1, round_step = 0; // TtXferConfig rounds and round_step, each round posted by a gate job.
    // A routed transfer (TtXferConfig routed): each end's TtRouteConfig by its index in `plan`, which holds its ends,
    // on routed track `track` (eth_abi.h); 0 for a static transfer.
    const std::vector<TtRouteConfig> *routed = nullptr;
    uint32_t track = 0;
};

// Transfer `run`'s config of `end` and the writes that load it: its lists, and its own pieces with their tails into
// their slots, as their producer would; a counted piece's producers are elsewhere and overwrite their parts, so its
// first tail line is zero.
TtXferConfig xfer_end_config(const XferRun &x, const XferEndPlan &end, uint32_t run,
                             std::vector<std::pair<uint32_t, std::vector<uint32_t>>> &writes) {
    const XferPlan &plan = *x.plan;
    const uint32_t nonce = x.nonce;
    TtXferConfig config{};
    config.nonce = nonce;
    if (x.waves.count == 0 || x.waves.count > TT_XFER_WAVES_MAX || x.waves.slot_sets == 0) {
        throw std::runtime_error("a transfer runs 1 to " + std::to_string(TT_XFER_WAVES_MAX) +
                                 " waves in at least one set of slots");
    }
    if (end.peer != TT_XFER_NONE && plan.ends[end.peer].tx != end.rx) {
        throw std::runtime_error("an end's RX streams are its peer's TX streams in order, for the per-stream credit");
    }
    config.waves = x.waves.count;
    config.wave_step = x.waves.tag_step;
    config.slot_sets = x.waves.slot_sets;
    config.slot_stride = x.waves.slot_stride;
    config.land_parity = x.waves.land_parity;
    config.refeed = x.waves.refeed;
    config.rounds = x.rounds;
    config.round_step = x.round_step;
    uint32_t at = TT_XFER_LIST_ADDR(run);
    const auto add_list = [&](const auto &entries, uint32_t &list, uint32_t &count) {
        const uint32_t bytes = uint32_t(entries.size() * sizeof(entries[0]));
        if (at + bytes > TT_XFER_LIST_ADDR(run) + TT_XFER_LIST_BYTES) {
            throw std::runtime_error(eth_end_name(end.end) + ": the transfer's lists take more than " +
                                     std::to_string(TT_XFER_LIST_BYTES) + " bytes");
        }
        const uint32_t *words = (const uint32_t *)entries.data();
        writes.push_back({at, std::vector<uint32_t>(words, words + bytes / 4u)});
        list = at;
        count = uint32_t(entries.size());
        at += bytes;
    };
    for (uint32_t s : end.tx) {
        const XferStream &stream = plan.streams[s];
        std::vector<TtXferTx> list;
        for (const XferEntry &e : stream.entries) {
            list.push_back({e.src, e.rx.slot, e.rx.bytes + TT_XFER_TAIL_BYTES,
                            xfer_ready(plan.pieces[e.piece], nonce, e.piece), xfer_tag(nonce, e.piece)});
        }
        add_list(list, config.tx_list[config.tx_streams], config.tx_count[config.tx_streams]);
        // The end that pushes this stream's pieces waits for this end to send a wave before pushing the next but one.
        config.sent_notify |= stream.feeder == TT_XFER_NONE ? 0u : 1u << plan.ends[stream.feeder].end.channel;
        config.own_streams |= stream.feeder == TT_XFER_NONE ? 1u << config.tx_streams : 0u;
        ++config.tx_streams;
        if (stream.feeder != TT_XFER_NONE || !x.word) {
            continue;
        }
        // The first wave's, and with refeed those of the waves in the other slot sets.
        for (uint32_t wave = 0; wave < (x.waves.refeed ? std::min(x.waves.slot_sets, x.waves.count) : 1u); ++wave) {
            const uint32_t wave_nonce = tt_nonce_add(nonce, wave * x.waves.tag_step);
            for (const XferEntry &e : stream.entries) {
                const XferPiece &piece = plan.pieces[e.piece];
                std::vector<uint32_t> words((piece.bytes + TT_XFER_TAIL_BYTES) / 4u);
                for (uint32_t w = 0; w < piece.bytes / 4u; ++w) {
                    words[w] = x.word(piece, piece.offset + w * 4u);
                }
                words[piece.bytes / 4u] = piece.producers ? 0u : xfer_tag(wave_nonce, e.piece);
                words[piece.bytes / 4u + 4u] = xfer_tag(wave_nonce, e.piece);
                writes.push_back({e.src + wave * x.waves.slot_stride, std::move(words)});
            }
        }
    }
    for (uint32_t s : end.rx) {
        std::vector<TtXferRx> list;
        for (const XferEntry &e : plan.streams[s].entries) {
            list.push_back(e.rx);
            list.back().tag = xfer_tag(nonce, e.piece);
        }
        add_list(list, config.rx_list[config.rx_streams], config.rx_count[config.rx_streams]);
        ++config.rx_streams;
    }
    return config;
}

// Every end any run uses, by (chip, channel), in a fixed order.
std::vector<EthEnd> xfer_launch_ends(const std::vector<XferRun> &runs) {
    std::set<std::pair<size_t, uint32_t>> ends;
    for (const XferRun &x : runs) {
        for (const XferEndPlan &end : x.plan->ends) {
            ends.insert({end.end.chip, end.end.channel});
        }
    }
    std::vector<EthEnd> list;
    for (const auto &[chip, channel] : ends) {
        list.push_back(EthEnd{chip, channel});
    }
    return list;
}

// The end's index in the run's plan, or TT_XFER_NONE.
uint32_t xfer_run_end(const XferRun &x, EthEnd end) {
    return x.plan->end_at[end.chip * eth_channels + end.channel];
}

// Loads every end of the launch with each run's config, lists and own pieces, the first loop.looped runs repeated
// `loop.layers` times, the last loop.lead of those once before, and the rest once after, all of it loop.steps times; a
// run that leaves an end out is idle there.
// The end of the slots the plan's ends take.
uint32_t xfer_plan_top(const XferPlan &plan) {
    uint32_t top = TT_ETH_TX_ADDR;
    for (const XferEndPlan &end : plan.ends) {
        top = std::max(top, end.next_slot);
    }
    return top;
}

// The end of the slots the plan takes on `end`, TT_ETH_TX_ADDR for an end it leaves out.
uint32_t xfer_end_top(const XferPlan &plan, const EthEnd &end) {
    const uint32_t at = plan.end_at.at(end.chip * eth_channels + end.channel);
    return at == TT_XFER_NONE ? TT_ETH_TX_ADDR : plan.ends[at].next_slot;
}

constexpr uint32_t xfer_align(uint32_t addr) {
    return (addr + 63u) & ~63u;
}

// A plan's slot bytes on an end: its TX slots (its own pieces' and those pushed into it) and its RX slots.
struct XferSlotBytes {
    uint32_t tx = 0, rx = 0;
};

XferSlotBytes xfer_end_slots(const XferPlan &plan, const EthEnd &end) {
    XferSlotBytes bytes;
    const uint32_t at = plan.end_at.at(end.chip * eth_channels + end.channel);
    for (const XferStream &stream : plan.streams) {
        for (const XferEntry &entry : stream.entries) {
            bytes.tx += stream.sender == at ? entry.rx.bytes + TT_XFER_TAIL_BYTES : 0u;
            bytes.rx += plan.ends[stream.sender].peer == at ? entry.rx.bytes + TT_XFER_TAIL_BYTES : 0u;
        }
    }
    return bytes;
}

// The plan's slots packed anew on each end, its TX slots from tx_base(end) and its RX slots from rx_base(end), each
// in stream order.
void xfer_pack_slots(XferPlan &plan, const std::function<uint32_t(const EthEnd &)> &tx_base,
                     const std::function<uint32_t(const EthEnd &)> &rx_base) {
    std::vector<uint32_t> tx, rx;
    for (const XferEndPlan &end : plan.ends) {
        tx.push_back(tx_base(end.end));
        rx.push_back(rx_base(end.end));
        if (tx.back() < TT_ETH_TX_ADDR || rx.back() < TT_ETH_TX_ADDR || (tx.back() | rx.back()) % 64u) {
            throw std::runtime_error(eth_end_name(end.end) + ": slots packed from " + std::to_string(tx.back()) +
                                     " and " + std::to_string(rx.back()));
        }
    }
    for (XferStream &stream : plan.streams) {
        const uint32_t receiver = plan.ends[stream.sender].peer;
        for (XferEntry &entry : stream.entries) {
            entry.src = tx[stream.sender];
            entry.rx.slot = rx[receiver];
            tx[stream.sender] += entry.rx.bytes + TT_XFER_TAIL_BYTES;
            rx[receiver] += entry.rx.bytes + TT_XFER_TAIL_BYTES;
        }
    }
    for (XferStream &stream : plan.streams) {
        for (XferEntry &entry : stream.entries) {
            for (uint32_t p = 0; p < TT_XFER_PUSHES && entry.rx.push_coord[p] != TT_XFER_NONE; ++p) {
                entry.rx.push_addr[p] = plan.streams[entry.next[p].stream].entries[entry.next[p].entry].src;
            }
        }
    }
    for (size_t e = 0; e < plan.ends.size(); ++e) {
        plan.ends[e].next_slot = std::max(tx[e], rx[e]);
        if (plan.ends[e].next_slot > TT_XFER_SLOTS_END) {
            throw std::runtime_error(eth_end_name(plan.ends[e].end) + ": the transfer's slots pass " +
                                     std::to_string(TT_XFER_SLOTS_END));
        }
    }
}

// How far before a run's nonce load_xfers presets its result: past every layer and round a launch runs.
constexpr uint32_t xfer_result_margin = (TT_NONCE_COUNT_MASK + 1u) / 4u;

// The tracks run at once, so on `end` each routed track's rings and stage lie past every static transfer's slots and
// apart from every other track's, all of them below the launch's lists.
void check_xfer_tracks(const std::vector<XferRun> &runs, const EthEnd &end) {
    std::array<std::pair<uint32_t, uint32_t>, TT_XFER_TRACKS> spans;
    spans.fill({TT_XFER_NONE, 0u});
    for (const XferRun &run : runs) {
        const uint32_t at = xfer_run_end(run, end);
        if (at == TT_XFER_NONE) {
            continue;
        }
        auto &[low, high] = spans[run.track];
        if (!run.routed) {
            low = TT_ETH_TX_ADDR;
            high = std::max(high, run.plan->ends[at].next_slot + (run.waves.slot_sets - 1u) * run.waves.slot_stride);
            continue;
        }
        const TtRouteConfig &c = run.routed->at(at);
        if (c.tx_streams + c.rx_streams) {
            low = std::min(low, c.tx_streams ? c.tx[0].ring : c.rx_ring[0]);
            high = std::max(high, c.stage + TT_ROUTE_STAGE_BYTES);
        }
    }
    for (uint32_t a = 0; a < TT_XFER_TRACKS; ++a) {
        for (uint32_t b = a + 1u; b < TT_XFER_TRACKS; ++b) {
            if (spans[a].first < spans[b].second && spans[b].first < spans[a].second) {
                throw std::runtime_error(
                    eth_end_name(end) + ": tracks " + std::to_string(a) + " and " + std::to_string(b) +
                    " share slots (" + std::to_string(spans[a].first) + " to " + std::to_string(spans[a].second) +
                    " and " + std::to_string(spans[b].first) + " to " + std::to_string(spans[b].second) + ")");
            }
        }
    }
    for (uint32_t t = 0; t < TT_XFER_TRACKS; ++t) {
        if (spans[t].second > TT_XFER_SLOTS_END_OF(runs.size())) {
            throw std::runtime_error(eth_end_name(end) + ": track " + std::to_string(t) + "'s slots reach " +
                                     std::to_string(spans[t].second) + ", past the lists of the launch's " +
                                     std::to_string(runs.size()) + " transfers");
        }
    }
}

void load_xfers(TtSimApi &api, const std::vector<XferRun> &runs, const TtXferLoop &loop) {
    if (runs.empty() || runs.size() > TT_XFER_RUNS) {
        throw std::runtime_error("a launch holds 1 to " + std::to_string(TT_XFER_RUNS) + " transfers");
    }
    uint32_t traced = TT_XFER_NONE;
    for (uint32_t r = 0; r < runs.size(); ++r) {
        if (runs[r].trace && traced != TT_XFER_NONE) {
            throw std::runtime_error("a launch traces one transfer at most");
        }
        traced = runs[r].trace ? r : traced;
    }
    if (loop.steps == 0 || loop.layers == 0 || loop.looped == 0 || loop.looped > runs.size()) {
        throw std::runtime_error("a launch runs 1 to " + std::to_string(runs.size()) +
                                 " of its transfers for at least one layer and step");
    }
    if (loop.lead > loop.looped) {
        throw std::runtime_error("a launch leads with at most its " + std::to_string(loop.looped) +
                                 " looped transfers");
    }
    const uint32_t group_starts = 1u | 1u << (loop.looped - loop.lead) | 1u << loop.looped;
    if (loop.joined >> runs.size() || loop.joined & group_starts) {
        throw std::runtime_error("a launch joins transfers within its lead, its looped ones or the rest, not to the "
                                 "first of each");
    }
    if (loop.lags & ((1u << TT_XFER_LAG_BITS) - 1u) || uint64_t(loop.lags) >> (runs.size() * TT_XFER_LAG_BITS)) {
        throw std::runtime_error("a launch lags only joined transfers of its " + std::to_string(runs.size()));
    }
    for (uint32_t r = 1; r < runs.size(); ++r) {
        if (loop.joined >> r & 1u && runs[r].rounds != runs[r - 1u].rounds) {
            throw std::runtime_error("joined transfers " + std::to_string(r - 1u) + " and " + std::to_string(r) +
                                     " run " + std::to_string(runs[r - 1u].rounds) + " and " +
                                     std::to_string(runs[r].rounds) + " rounds, not the same");
        }
        const uint32_t lag = loop.lags >> (r * TT_XFER_LAG_BITS) & ((1u << TT_XFER_LAG_BITS) - 1u);
        if (lag && !(loop.joined >> r & 1u)) {
            throw std::runtime_error("transfer " + std::to_string(r) + " lags " + std::to_string(lag) +
                                     " rounds, joined to none");
        }
        if (loop.joined >> r & 1u && runs[r].track != runs[r - 1u].track) {
            throw std::runtime_error("joined transfers " + std::to_string(r - 1u) + " and " + std::to_string(r) +
                                     " run on different tracks");
        }
    }
    for (const XferRun &run : runs) {
        if (!run.routed != !run.track || run.track >= TT_XFER_TRACKS) {
            throw std::runtime_error("a routed transfer runs on track 1 to " + std::to_string(TT_XFER_TRACKS - 1u) +
                                     ", a static one on track 0, not " + std::to_string(run.track));
        }
    }
    for (const EthEnd &end : xfer_launch_ends(runs)) {
        check_xfer_tracks(runs, end);
        struct {
            std::array<TtXferConfig, TT_XFER_RUNS> runs;
            TtXferLoop loop;
        } configs{};
        static_assert(sizeof(configs) == TT_XFER_LOOP_ADDR + sizeof(TtXferLoop) - TT_ETH_CONFIG_ADDR);
        configs.loop = loop;
        std::vector<std::pair<uint32_t, std::vector<uint32_t>>> writes{{TT_XFER_TRACE_ADDR, {traced, 0u, 0u, 0u}}};
        for (uint32_t r = 0; r < runs.size(); ++r) {
            // A gate waiting on a result must not pass on a launch before's.
            std::vector<uint32_t> result(sizeof(TtEthBenchResult) / 4u, 0u);
            result[0] = tt_nonce_add(runs[r].nonce, 0u - xfer_result_margin);
            writes.push_back({TT_XFER_RESULT_ADDR(r), std::move(result)});
            const uint32_t at = xfer_run_end(runs[r], end);
            if (at == TT_XFER_NONE) {
                configs.runs[r].nonce = runs[r].nonce;
                configs.runs[r].idle = 1u;
                configs.runs[r].routed = runs[r].track;
                continue;
            }
            if (runs[r].routed) {
                configs.runs[r].nonce = runs[r].nonce;
                configs.runs[r].routed = runs[r].track;
                const TtRouteConfig &c = runs[r].routed->at(at);
                const uint32_t *words = (const uint32_t *)&c;
                writes.push_back({TT_XFER_LIST_ADDR(r), std::vector<uint32_t>(words, words + sizeof(c) / 4u)});
                continue;
            }
            configs.runs[r] = xfer_end_config(runs[r], runs[r].plan->ends[at], r, writes);
        }
        load_erisc1(api, end, erisc_xfer_program, uint32_t(sizeof(erisc_xfer_program)), &configs,
                    uint32_t(sizeof(configs)));
        for (const auto &[addr, words] : writes) {
            write_tile_bytes(api, end.chip, eth_coord(end.channel), addr, words.data(), words.size() * 4u);
        }
    }
}

void load_xfer(TtSimApi &api, const XferPlan &plan, XferWord word, uint32_t nonce, const XferWaves &waves) {
    load_xfers(api, {XferRun{&plan, std::move(word), nonce, false, false, waves}},
               TtXferLoop{1u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u});
}

void load_xfer(TtSimApi &api, const XferPlan &plan, XferWord word, uint32_t nonce) {
    load_xfer(api, plan, std::move(word), nonce, xfer_one_wave);
}

// `count` waves of `plan` for a bench in `sets` sets of slots, one past another: the own pieces refed (TtXferConfig
// refeed), every wave's landings in the same place.
XferWaves xfer_bench_waves(const XferPlan &plan, uint32_t count, uint32_t sets) {
    const uint32_t top = xfer_plan_top(plan);
    const uint32_t stride = (top - TT_ETH_TX_ADDR + 63u) & ~63u;
    if (TT_ETH_TX_ADDR + sets * stride > TT_XFER_SLOTS_END) {
        throw std::runtime_error("the transfer's slots take " + std::to_string(stride) + " bytes an end, past " +
                                 std::to_string(sets) + " sets in an end's");
    }
    return {count, uint32_t(plan.pieces.size()) + 1u, sets, stride, 0u, count > 1u};
}

// The plan's ends.
std::vector<EthEnd> xfer_plan_ends(const XferPlan &plan) {
    std::vector<EthEnd> ends;
    for (const XferEndPlan &end : plan.ends) {
        ends.push_back(end.end);
    }
    return ends;
}

// Posts each run's start at host time `at` on the ends of the launch of `chips` chips it uses, but a sized or gated
// run's, which its jobs post; returns the ends' clocks at `at` (eth_end_clocks).
std::vector<uint32_t> post_xfer_starts(TtSimApi &api, const std::vector<XferRun> &runs, size_t chips, double mhz,
                                       std::chrono::steady_clock::time_point at) {
    const std::vector<EthEnd> ends = xfer_launch_ends(runs);
    const std::vector<uint32_t> start = eth_end_clocks(api, ends, chips, mhz, at);
    for (const EthEnd &end : ends) {
        for (uint32_t r = 0; r < runs.size(); ++r) {
            if (!runs[r].word || runs[r].gated || xfer_run_end(runs[r], end) == TT_XFER_NONE) {
                continue;
            }
            write_u32(api, open_eth_l1(api, end, TT_XFER_CONFIG_ADDR(r) + offsetof(TtXferConfig, start)),
                      start[eth_end_index(end)]);
        }
    }
    return start;
}

// Posts transfer `run`'s start at host time `at` on each of the plan's ends; returns their clocks at `at`.
std::vector<uint32_t> post_xfer_start(TtSimApi &api, const XferPlan &plan, uint32_t run, size_t chips, double mhz,
                                      std::chrono::steady_clock::time_point at) {
    const std::vector<uint32_t> start = eth_end_clocks(api, xfer_plan_ends(plan), chips, mhz, at);
    for (const XferEndPlan &end : plan.ends) {
        write_u32(api, open_eth_l1(api, end.end, TT_XFER_CONFIG_ADDR(run) + offsetof(TtXferConfig, start)),
                  start[eth_end_index(end.end)]);
    }
    return start;
}

// Transfer `run`'s slowest end, from each end's `from` (eth_end_clocks); the ends that never finished go to `stuck`.
double xfer_run_us(TtSimApi &api, const XferPlan &plan, uint32_t run, uint32_t nonce, const std::vector<uint32_t> &from,
                   double mhz, std::chrono::steady_clock::time_point deadline, std::string &stuck) {
    double us = 0;
    for (const XferEndPlan &end : plan.ends) {
        TtEthBenchResult result{};
        if (!poll_result(api, end.end.chip, eth_coord(end.end.channel), TT_XFER_RESULT_ADDR(run), nonce, result,
                         deadline)) {
            char progress[96];
            std::snprintf(progress, sizeof(progress), " at nonce %08x of %08x, sent %08x, received %08x", result.nonce,
                          nonce, result.sent, result.received);
            stuck += "\n  " + eth_end_name(end.end) + " transfer " + std::to_string(run) + progress;
            continue;
        }
        if (result.error) {
            stuck += "\n  " + eth_end_name(end.end) + " transfer " + std::to_string(run) + ": error " +
                     std::to_string(result.error);
        }
        us = std::max(us, double(int32_t(result.end - from[eth_end_index(end.end)])) / mhz);
    }
    return us;
}

// A traced transfer's times (TtXferTrace), in us from each end's `from` and then on chip 0's clock: when each entry
// of each stream was sent and seen landed, -1 if not traced.
struct XferProfile {
    std::vector<std::vector<double>> sent, landed;
    std::vector<double> offset; // Per chip, subtracted to put its times on chip 0's clock.
    std::vector<double> link_us;
};

// Reads every end's events of transfer `run`; `kept` says which pieces the run carried (a sized run leaves out the
// empty ones, as TtEp32SizeJob does).
XferProfile read_xfer_profile(TtSimApi &api, const XferPlan &plan, const std::vector<uint32_t> &from, double mhz,
                              const std::function<bool(const XferPiece &)> &kept) {
    XferProfile p;
    std::vector<std::vector<uint32_t>> entries(plan.streams.size());
    for (size_t g = 0; g < plan.streams.size(); ++g) {
        p.sent.emplace_back(plan.streams[g].entries.size(), -1.0);
        p.landed.emplace_back(plan.streams[g].entries.size(), -1.0);
        for (uint32_t i = 0; i < plan.streams[g].entries.size(); ++i) {
            if (kept(plan.pieces[plan.streams[g].entries[i].piece])) {
                entries[g].push_back(i);
            }
        }
    }
    std::vector<size_t> receiver(plan.streams.size());
    for (size_t e = 0; e < plan.ends.size(); ++e) {
        const XferEndPlan &end = plan.ends[e];
        for (uint32_t g : end.rx) {
            receiver[g] = e;
        }
        const uint32_t coord = eth_coord(end.end.channel);
        TtXferTrace header{};
        read_tile_bytes(api, end.end.chip, coord, TT_XFER_TRACE_ADDR, &header, sizeof(header));
        std::vector<TtXferEvent> events(header.count);
        read_tile_bytes(api, end.end.chip, coord, TT_XFER_TRACE_ADDR + sizeof(header), events.data(),
                        events.size() * sizeof(TtXferEvent));
        for (const TtXferEvent &ev : events) {
            const uint32_t kind = ev.what >> 24, s = ev.what >> 16 & 0xFFu, left = ev.what & 0xFFFFu;
            const uint32_t g = kind == TT_XFER_EVENT_SEND ? end.tx.at(s) : end.rx.at(s);
            const uint32_t i = entries[g].at(entries[g].size() - left - 1u);
            const double us = double(int32_t(ev.time - from[eth_end_index(end.end)])) / mhz;
            (kind == TT_XFER_EVENT_SEND ? p.sent : p.landed)[g][i] = us;
        }
    }
    // Each direction's least delay over a link is its latency plus the chips' clock difference.
    std::map<std::pair<size_t, size_t>, double> least;
    for (size_t g = 0; g < plan.streams.size(); ++g) {
        const size_t a = plan.ends[plan.streams[g].sender].end.chip, b = plan.ends[receiver[g]].end.chip;
        for (uint32_t i : entries[g]) {
            if (p.sent[g][i] < 0 || p.landed[g][i] < 0) {
                continue;
            }
            const double d = p.landed[g][i] - p.sent[g][i];
            const auto [at, fresh] = least.insert({{a, b}, d});
            at->second = fresh ? d : std::min(at->second, d);
        }
    }
    const size_t chips = from.size() / eth_channels;
    p.offset.assign(chips, 0.0);
    std::vector<bool> placed(chips, false);
    placed[0] = true;
    for (bool grew = true; grew;) {
        grew = false;
        for (const auto &[link, ab] : least) {
            const auto back = least.find({link.second, link.first});
            if (back == least.end() || !placed[link.first] || placed[link.second]) {
                continue;
            }
            p.offset[link.second] = p.offset[link.first] + (ab - back->second) / 2.0;
            placed[link.second] = true;
            grew = true;
        }
    }
    for (const auto &[link, ab] : least) {
        const auto back = least.find({link.second, link.first});
        if (link.first < link.second && back != least.end()) {
            p.link_us.push_back((ab + back->second) / 2.0);
        }
    }
    for (size_t g = 0; g < plan.streams.size(); ++g) {
        const double send_offset = p.offset[plan.ends[plan.streams[g].sender].end.chip];
        const double land_offset = p.offset[plan.ends[receiver[g]].end.chip];
        for (uint32_t i : entries[g]) {
            p.sent[g][i] -= p.sent[g][i] < 0 ? 0.0 : send_offset;
            p.landed[g][i] -= p.landed[g][i] < 0 ? 0.0 : land_offset;
        }
    }
    return p;
}

// Median, 90th percentile and maximum, in us.
std::string xfer_spread(std::vector<double> v) {
    if (v.empty()) {
        return "none";
    }
    std::sort(v.begin(), v.end());
    char text[96];
    std::snprintf(text, sizeof(text), "median %.2f, p90 %.2f, max %.2f (%zu)", v[v.size() / 2], v[v.size() * 9 / 10],
                  v.back(), v.size());
    return text;
}

// Where a traced transfer's time goes: link latency, each hop from send to seen landed, each relay from landing to
// the pushed piece's send, the sources' own sends, and the hops of the piece that landed last.
void print_xfer_profile(const XferPlan &plan, const XferProfile &p) {
    std::vector<double> hops, relays, own_first, own_last;
    std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, uint32_t>> previous;
    std::pair<uint32_t, uint32_t> last{0u, 0u};
    for (uint32_t g = 0; g < plan.streams.size(); ++g) {
        const XferStream &stream = plan.streams[g];
        double first = -1, final_send = -1;
        for (uint32_t i = 0; i < stream.entries.size(); ++i) {
            if (p.sent[g][i] < 0 || p.landed[g][i] < 0) {
                continue;
            }
            hops.push_back(p.landed[g][i] - p.sent[g][i]);
            first = first < 0 ? p.sent[g][i] : first;
            final_send = p.sent[g][i];
            if (p.landed[g][i] > p.landed[last.first][last.second]) {
                last = {g, i};
            }
            for (uint32_t k = 0; k < TT_XFER_PUSHES && stream.entries[i].rx.push_coord[k] != TT_XFER_NONE; ++k) {
                const XferHop next = stream.entries[i].next[k];
                if (p.sent[next.stream][next.entry] < 0) {
                    continue;
                }
                relays.push_back(p.sent[next.stream][next.entry] - p.landed[g][i]);
                previous[{next.stream, next.entry}] = {g, i};
            }
        }
        if (stream.feeder == TT_XFER_NONE && first >= 0) {
            own_first.push_back(first);
            own_last.push_back(final_send);
        }
    }
    std::printf("  link latency (least delay each way): %s\n", xfer_spread(p.link_us).c_str());
    std::printf("  hop, sent to seen landed: %s\n", xfer_spread(hops).c_str());
    std::printf("  relay, seen landed to the pushed piece sent: %s\n", xfer_spread(relays).c_str());
    std::printf("  own streams' first send: %s; last send: %s\n", xfer_spread(own_first).c_str(),
                xfer_spread(own_last).c_str());
    std::vector<std::pair<uint32_t, uint32_t>> path{last};
    for (auto at = previous.find(last); at != previous.end(); at = previous.find(at->second)) {
        path.push_back(at->second);
    }
    std::printf("  last landing, piece %u, %zu hops:\n", plan.streams[last.first].entries[last.second].piece,
                path.size());
    for (auto hop = path.rbegin(); hop != path.rend(); ++hop) {
        const auto [g, i] = *hop;
        std::printf("    %s sent %.2f, landed %.2f\n", eth_end_name(plan.ends[plan.streams[g].sender].end).c_str(),
                    p.sent[g][i], p.landed[g][i]);
    }
}

// Chip `chip`'s part of a planned all-to-all, and every link's pairs, as a TtEp32SizeJob shape (ep32.h), in words,
// each end's clock offset by channel.
std::vector<uint32_t> xfer_size_shape(const XferPlan &plan, size_t chip, size_t chips,
                                      const std::array<uint32_t, eth_channels> &clock_offset) {
    std::vector<TtEp32SizeEnd> ends;
    std::vector<TtEp32SizeTx> tx;
    std::vector<TtEp32SizeRx> rx;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> tx_index; // By (stream, entry).
    const auto pair = [&](uint32_t piece) {
        return uint32_t(plan.pieces[piece].source * chips + plan.pieces[piece].dest);
    };
    for (const XferEndPlan &end : plan.ends) {
        if (end.end.chip != chip) {
            continue;
        }
        TtEp32SizeEnd &record = ends.emplace_back();
        record.coord = eth_coord(end.end.channel);
        record.clock_offset = clock_offset[end.end.channel];
        record.tx_streams = uint32_t(end.tx.size());
        record.rx_streams = uint32_t(end.rx.size());
        for (size_t s = 0; s < end.tx.size(); ++s) {
            const std::vector<XferEntry> &entries = plan.streams[end.tx[s]].entries;
            record.tx_count[s] = uint32_t(entries.size());
            for (size_t i = 0; i < entries.size(); ++i) {
                tx_index[{end.tx[s], uint32_t(i)}] = uint32_t(tx.size());
                tx.push_back({pair(entries[i].piece), entries[i].piece});
            }
        }
        for (size_t s = 0; s < end.rx.size(); ++s) {
            record.rx_count[s] = uint32_t(plan.streams[end.rx[s]].entries.size());
        }
    }
    for (const XferEndPlan &end : plan.ends) {
        if (end.end.chip != chip) {
            continue;
        }
        for (uint32_t s : end.rx) {
            for (const XferEntry &e : plan.streams[s].entries) {
                TtEp32SizeRx &x = rx.emplace_back();
                x.pair = pair(e.piece);
                x.piece = e.piece;
                x.land = e.rx.land_coord != TT_XFER_NONE ? 1u : 0u;
                for (uint32_t p = 0; p < TT_XFER_PUSHES; ++p) {
                    x.push[p] = e.rx.push_coord[p] == TT_XFER_NONE ? TT_XFER_NONE
                                                                   : tx_index.at({e.next[p].stream, e.next[p].entry});
                }
            }
        }
    }
    std::vector<uint32_t> shape{uint32_t(ends.size())};
    const auto append = [&](const auto &v) {
        const size_t at = shape.size(), words = v.size() * sizeof(v[0]) / 4u;
        shape.resize(at + words);
        std::memcpy(shape.data() + at, v.data(), words * 4u);
    };
    append(ends);
    append(tx);
    append(rx);
    // Every link of the plan, once: the pairs its two ends send.
    std::vector<uint32_t> links{0u};
    for (size_t a = 0; a < plan.ends.size(); ++a) {
        const uint32_t b = plan.ends[a].peer;
        if (b == TT_XFER_NONE || b < a) {
            continue;
        }
        std::vector<uint16_t> pairs;
        for (const uint32_t end : {uint32_t(a), b}) {
            for (uint32_t s : plan.ends[end].tx) {
                for (const XferEntry &e : plan.streams[s].entries) {
                    pairs.push_back(uint16_t(pair(e.piece)));
                }
            }
        }
        links.push_back(uint32_t(pairs.size()));
        ++links[0];
        pairs.resize((pairs.size() + 1u) / 2u * 2u);
        const size_t at = links.size();
        links.resize(at + pairs.size() / 2u);
        std::memcpy(links.data() + at, pairs.data(), pairs.size() * sizeof(uint16_t));
    }
    append(links);
    return shape;
}

// One planned transfer on every end at once, every end starting at the same host time; the caller writes and checks
// the messages.
AgRun run_xfer(TtSimApi &api, const XferPlan &plan, XferWord word, double mhz, uint32_t waves, uint32_t sets) {
    const uint32_t nonce = uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u;
    load_xfer(api, plan, word, nonce, xfer_bench_waves(plan, waves, sets));
    for (const XferEndPlan &end : plan.ends) {
        release_erisc1(api, end.end);
    }
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    std::vector<uint32_t> start;
    for (const XferEndPlan &end : plan.ends) {
        start.push_back(wall_clock_at(api, end.end.chip, eth_coord(end.end.channel), mhz, at));
        write_u32(api, open_eth_l1(api, end.end, TT_ETH_CONFIG_ADDR + offsetof(TtXferConfig, start)), start.back());
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    AgRun run;
    std::string stuck;
    uint64_t busiest = 0;
    for (size_t i = 0; i < plan.ends.size(); ++i) {
        const XferEndPlan &end = plan.ends[i];
        busiest = std::max(busiest, end.received);
        TtEthBenchResult result{};
        if (!poll_result(api, end.end.chip, eth_coord(end.end.channel), TT_ETH_RESULT_ADDR, nonce, result, deadline)) {
            // The engine's progress: each stream's waves, a byte each.
            const auto waves_of = [](uint32_t packed) {
                char text[24];
                std::snprintf(text, sizeof(text), "%u %u %u %u", packed & 0xFFu, packed >> 8 & 0xFFu,
                              packed >> 16 & 0xFFu, packed >> 24);
                return std::string(text);
            };
            stuck += "\n  " + eth_end_name(end.end) + ", " + std::to_string(end.tx.size()) + " TX and " +
                     std::to_string(end.rx.size()) + " RX streams: sent " + waves_of(result.sent) + ", freed " +
                     waves_of(result.credit) + ", landed " + waves_of(result.received) + ", credited " +
                     waves_of(result.credited);
            continue;
        }
        run.us = std::max(run.us, double(int32_t(result.end - start[i])) / mhz);
        run.late_us = std::max(run.late_us, double(int32_t(result.start - start[i])) / mhz);
    }
    for (const XferEndPlan &end : plan.ends) {
        hold_erisc1(api, end.end);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("transfer did not finish:" + stuck);
    }
    run.floor_us = double(busiest) * waves / eth_link_bytes_per_us;
    return run;
}

// Every chip's landing region of the all-gather over the grid, poisoned, and then every other chip's message in it.
void ag_grid_poison(TtSimApi &api, size_t chips, uint32_t message) {
    const std::vector<uint32_t> poison((chips + TT_A2A_WORKERS - 1u) / TT_A2A_WORKERS * message / 4u, 0xDEADBEEFu);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint16_t worker : a2a_workers) {
            write_tile_bytes(api, chip, worker, ag_dst_addr, poison.data(), poison.size() * 4u);
        }
    }
}

void ag_grid_check_messages(TtSimApi &api, size_t chips, uint32_t message) {
    std::vector<uint32_t> words(message / 4u);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (size_t source = 0; source < chips; ++source) {
            if (source == chip) {
                continue;
            }
            const auto [worker, addr] = ag_grid_landing(source, message);
            read_tile_bytes(api, chip, worker, addr, words.data(), message);
            for (uint32_t w = 0; w < words.size(); ++w) {
                if (words[w] != ag_word(source, w * 4u)) {
                    throw std::runtime_error("all-gather over the grid: chip " + std::to_string(chip) + " has word " +
                                             std::to_string(w) + " from chip " + std::to_string(source) + " as " +
                                             std::to_string(words[w]) + ", expected " +
                                             std::to_string(ag_word(source, w * 4u)));
                }
            }
        }
    }
}

// AG8 in every block, or AG32 over the grid, at once on the transfer engine; checks every message.
AgRun run_xfer_ag(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, bool block, uint32_t message,
                  uint32_t payload, double mhz, uint32_t waves, uint32_t sets) {
    if (!block && (ports.size() + TT_A2A_WORKERS - 1u) / TT_A2A_WORKERS * message > ag_dst_bytes) {
        throw std::runtime_error(
            "all-gather over the grid: messages at most " +
            std::to_string(ag_dst_bytes / ((ports.size() + TT_A2A_WORKERS - 1u) / TT_A2A_WORKERS)) + " bytes");
    }
    if (block && EthGrid::line * message > ag_dst_bytes) {
        throw std::runtime_error("all-gather in a block: messages at most " +
                                 std::to_string(ag_dst_bytes / EthGrid::line) + " bytes");
    }
    const XferPlan plan =
        block ? plan_xfer_ag_block(
                    ports, grid, message, payload,
                    [&](size_t, size_t source) {
                        return std::pair{ag_worker, ag_dst_addr + ag_position(grid, AgShape::block, source) * message};
                    })
              : plan_xfer_ag_grid(ports, grid, message, payload,
                                  [&](size_t, size_t source) { return ag_grid_landing(source, message); });
    if (block) {
        ag_write_messages(api, ports.size(), message);
    } else {
        ag_grid_poison(api, ports.size(), message);
    }
    const AgRun run = run_xfer(
        api, plan, [](const XferPiece &piece, uint32_t offset) { return ag_word(piece.source, offset); }, mhz, waves,
        sets);
    if (block) {
        ag_check_messages(api, grid, AgShape::block, message);
    } else {
        ag_grid_check_messages(api, ports.size(), message);
    }
    return run;
}

// The all-to-all over the grid, or in every block at once, on the transfer engine; checks every message.
AgRun run_xfer_a2a(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, bool block, uint32_t message,
                   uint32_t payload, double mhz, uint32_t waves, uint32_t sets) {
    const XferPlan plan = plan_xfer_a2a(ports, grid, block, message, payload);
    a2a_write_messages(api, ports.size(), message);
    const AgRun run = run_xfer(
        api, plan, [](const XferPiece &piece, uint32_t offset) { return a2a_word(piece.source, piece.dest, offset); },
        mhz, waves, sets);
    a2a_check_messages(api, a2a_routes(ports, grid, block), message);
    return run;
}

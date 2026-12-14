// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The in-place lay's pull (npf.h, TtNpfPullJob): a tile that streams its list's runs of host memory through the
// PCIe tile into DRAM. Included by npf_fw.cpp.

// A ring half's reads (two), its writes (two), and the list's reads.
constexpr uint32_t npf_pull_list_id = 7u;

// `bytes` of the host's address hi:lo through the PCIe tile `coord` into L1 at `dst`, under NoC 0's `id`: the
// address's upper word in NOC_TARG_ADDR_MID (dram_bench.cpp's reads).
static void npf_pull_read(uint32_t local, uint32_t coord, uint32_t lo, uint32_t hi, uint32_t dst, uint32_t bytes,
                          uint32_t id) {
    noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_CTRL, NOC_CMD_RD);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_TARG_ADDR_LO, lo);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_TARG_ADDR_MID, hi);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_TARG_ADDR_HI, coord);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_RET_ADDR_LO, dst);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_RET_ADDR_MID, 0u);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_RET_ADDR_HI, local);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_PACKET_TAG, id << 10);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_AT_LEN_BE, bytes);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_CMD_CTRL, 1u);
}

static bool npf_pull_entry_runs(const volatile TtNpfPullEntry &e) {
    return e.channel < TT_BH_DRAM_CHANNELS && e.bytes != 0u && (e.host_lo | e.dram_addr | e.bytes) % 64u == 0u &&
           e.host_lo + e.bytes - 1u >= e.host_lo;
}

// A piece read into a ring slot, to go to DRAM: the channel's endpoint, the address there, the slot and its bytes.
struct NpfPullPiece {
    uint32_t coord, addr, from, bytes;
};

static void npf_pull(const volatile TtNpfPullJob &job) {
    constexpr uint32_t window = TT_NPF_PULL_WINDOW, entry_bytes = uint32_t(sizeof(TtNpfPullEntry));
    constexpr uint32_t slots = TT_NPF_PULL_SLOTS, piece_bytes = TT_NOC_MAX_BULK_BYTES;
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    if ((job.work_addr | job.cycles_addr | job.list_addr) % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE), head = job.work_addr, ring = npf_pull_ring_at(job.work_addr);
    for (uint32_t id = npf_read_id; id <= npf_pull_list_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
        noc_clear_outstanding(NOC1_BASE, id);
    }
    const uint32_t begin = wall_clock();
    noc_read(NOC0_BASE, local, job.list_coord, job.list_addr, head, 64u, npf_pull_list_id);
    npf_wait_reads(npf_pull_list_id);
    FENCE(); // The line landed behind the data cache.
    const uint32_t count = *(const volatile uint32_t *)head;
    if (count > TT_NPF_PULL_LIST_ENTRIES) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfPullEntry *entry = (const volatile TtNpfPullEntry *)npf_pull_entries_at(job.work_addr);
    // The list's entries from `first` on, a window of them, in the place of the window before.
    const auto read_window = [&](uint32_t first) {
        const uint32_t left = count - first, held = left < window ? left : window;
        const uint32_t from = job.list_addr + 64u + first * entry_bytes, bytes = (held * entry_bytes + 63u) & ~63u;
        NpfRun run{0u, bytes};
        while (run.pending()) {
            const uint32_t done = run.done;
            noc_read(NOC0_BASE, local, job.list_coord, from + done, npf_pull_entries_at(job.work_addr) + done,
                     run.next(), npf_pull_list_id);
        }
        npf_wait_reads(npf_pull_list_id);
        FENCE();
    };
    // A batch's pieces a half of the ring, read while the batch before's are written from the other half.
    NpfPullPiece pieces[2][slots];
    uint32_t held[2] = {0u, 0u};
    uint32_t at = 0, sent = 0, held_from = count, waited_reads = 0, waited_writes = 0, all = 0;
    for (uint32_t batch = 0; at < count || held[0] != 0u || held[1] != 0u; ++batch) {
        const uint32_t half = batch % 2u, other = half ^ 1u;
        // The batch two before has left this half.
        uint32_t lap = wall_clock();
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        while (!noc_writes_sent(NOC0_BASE, npf_write_id + half)) {
        }
        waited_writes += wall_clock() - lap;
        uint32_t n = 0;
        for (; n < slots && at < count; ++n) {
            if (held_from != at - at % window) {
                held_from = at - at % window;
                read_window(held_from);
            }
            const volatile TtNpfPullEntry &e = entry[at % window];
            if (!npf_pull_entry_runs(e)) {
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            const uint32_t left = e.bytes - sent, bytes = left < piece_bytes ? left : piece_bytes;
            const uint32_t slot = ring + (half * slots + n) * piece_bytes;
            npf_pull_read(local, job.host_coord, e.host_lo + sent, e.host_hi, slot, bytes, npf_read_id + half);
            pieces[half][n] = {job.write[e.channel], e.dram_addr + sent, slot, bytes};
            sent = sent + bytes == e.bytes ? 0u : sent + bytes;
            at += sent == 0u;
        }
        held[half] = n;
        all += n;
        if (held[other] == 0u) {
            continue;
        }
        lap = wall_clock();
        npf_wait_reads(npf_read_id + other);
        waited_reads += wall_clock() - lap;
        for (uint32_t i = 0; i < held[other]; ++i) {
            const NpfPullPiece &p = pieces[other][i];
            npf_dram_write(local, p.coord, p.addr, p.from, p.bytes, npf_write_id + other);
        }
        held[other] = 0u;
    }
    // Every piece acknowledged, then the count back to 0; the read buffer's upper word as other jobs take it.
    uint32_t lap = wall_clock();
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_write_id);
    (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
    waited_writes += wall_clock() - lap;
    if (count != 0u) {
        store_settled(head, 0u);
        npf_plan_store(local, job.list_write_coord, job.list_addr, head, 64u);
    }
    noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_TARG_ADDR_MID, 0u);
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_reads;
    cycles[2] = waited_writes;
    cycles[3] = count;
    cycles[4] = all;
}

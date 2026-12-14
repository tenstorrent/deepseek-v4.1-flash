// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The runtime DSL kernels lower to (ttpy.dsl's C backend): NOC 0 transfers by transaction id, L1 slots,
// launch arguments and buffer descriptors, raw Tensix access for DSL library code, BRISC float helpers and
// core-group mailboxes. Ordering is the compiler's: nothing here waits unless asked.
#pragma once

#include "fw/ckernel_ops.h"
#include "dsl/abi.h"

#include <stdint.h>

#define DSL_CHECK(cond)                                                                                                \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            dsl::fail(__LINE__);                                                                                       \
        }                                                                                                              \
    } while (0)

namespace dsl {

[[noreturn]] void fail(uint32_t line);

// The GO word of the running launch (dsl/abi.h): new on every launch, never 0.
inline uint32_t launch_go = 0;

inline uint32_t rd32(uint32_t addr) {
    return *(volatile uint32_t *)addr;
}

inline void wr32(uint32_t addr, uint32_t value) {
    *(volatile uint32_t *)addr = value;
}

inline void fence() {
    __asm__ volatile("fence rw, rw" ::: "memory");
}

constexpr uint32_t NOC0_BASE = 0xFFB20000u;
constexpr uint32_t TENSIX_REGFILE_BASE = 0xFFE00000u;
constexpr uint32_t TENSIX_INST_BASE = 0xFFE40000u;
constexpr uint32_t TENSIX_CFG_BASE = 0xFFEF0000u;
constexpr uint32_t STALL_THCON_UNIT = 1u << 5;

inline void pause() {
    __asm__ volatile(".word 0x0100000F" ::: "memory");
}

constexpr uint32_t WALL_CLOCK_LO = 0xFFB121F0u;
constexpr uint32_t WALL_CLOCK_HI = 0xFFB121F4u;

inline uint64_t wall_clock() {
    uint32_t hi;
    uint32_t lo;
    do {
        hi = rd32(WALL_CLOCK_HI);
        lo = rd32(WALL_CLOCK_LO);
    } while (hi != rd32(WALL_CLOCK_HI));
    return (uint64_t(hi) << 32) | lo;
}

// ---- scalars ----
constexpr float from_bits(uint32_t v) {
    return __builtin_bit_cast(float, v);
}

constexpr uint32_t bits(float v) {
    return __builtin_bit_cast(uint32_t, v);
}

template<class A, class B> inline auto min(A a, B b) {
    if constexpr (__is_same(A, float)) {
        return __builtin_fminf(a, b);
    } else {
        return uint32_t(a < b ? a : b);
    }
}

template<class A, class B> inline auto max(A a, B b) {
    if constexpr (__is_same(A, float)) {
        return __builtin_fmaxf(a, b);
    } else {
        return uint32_t(a > b ? a : b);
    }
}

inline uint32_t cdiv(uint32_t a, uint32_t b) {
    return a / b + (a % b != 0);
}

inline uint32_t clip(uint32_t total, uint32_t start, uint32_t want) {
    return start >= total ? 0 : min(total - start, want);
}

inline uint32_t mulhi(uint32_t a, uint32_t b) {
    return uint32_t((uint64_t(a) * uint64_t(b)) >> 32);
}

inline uint32_t clz(uint32_t x) {
    return x ? uint32_t(__builtin_clz(x)) : 32u;
}

inline float fma(float a, float b, float c) {
    float r;
    __asm__("fmadd.s %0, %1, %2, %3" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

inline float fnmsub(float a, float b, float c) {
    float r;
    __asm__("fnmsub.s %0, %1, %2, %3" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

inline int32_t round_i32(float a) {
    int32_t r;
    __asm__("fcvt.w.s %0, %1, dyn" : "=r"(r) : "f"(a));
    return r;
}

// Exact IEEE division in software (BRISC's FPU has no divider).
extern "C" float __divsf3(float a, float b);

inline float div_ieee(float a, float b) {
    return __divsf3(a, b);
}

// FP32 to BF16, round to nearest even; a NaN stays a NaN.
inline uint32_t bf16_bits(float x) {
    const uint32_t b = bits(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        return ((b >> 16) | 0x40u) & 0xFFFFu;
    }
    return ((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16) & 0xFFFFu;
}

// tt-lab's approximations (brisc.cpp rv32f_*), bit for bit.
inline float rsqrt_approx(float x) {
    float y = from_bits(0x5F3759DFu - (bits(x) >> 1));
    for (uint32_t i = 0; i < 3; ++i) {
        const float half_x = -0.5f * x;
        const float yy = y * y;
        y *= fma(half_x, yy, 1.5f);
    }
    return y;
}

inline float recip_approx(float x) {
    float y = from_bits(0x7EF311C3u - bits(x));
    for (uint32_t i = 0; i < 3; ++i) {
        y *= fnmsub(x, y, 2.0f);
    }
    return y;
}

inline float exp_approx(float x) {
    const uint32_t b = bits(x);
    const bool neg = (b >> 31) != 0;
    if (neg && (b & 0x7FFFFFFFu) >= 0x41A00000u) {
        return 0.0f;
    }
    x = (!neg || b == 0x80000000u) ? 0.0f : x;
    const int32_t n = round_i32(x * from_bits(0x3FB8AA3Bu));
    const float nf = float(n);
    const float r = x - nf * from_bits(0x3F317218u);
    const float r2 = r * r;
    const float poly1 = r + 1.0f;
    const float r3 = r * r2;
    const float poly2 = fma(r2, 0.5f, poly1);
    const float r4 = r2 * r2;
    const float poly3 = fma(r3, from_bits(0x3E2AAAABu), poly2);
    const float r5 = r * r4;
    const float poly4 = fma(r4, from_bits(0x3D2AAAABu), poly3);
    const float poly5 = fma(r5, from_bits(0x3C088889u), poly4);
    if (n < -126) {
        return 0.0f;
    }
    return from_bits(uint32_t(n + 127) << 23) * poly5;
}

// ---- values the generated code builds ----
template<class T, uint32_t N> struct Array {
    T v[N];

    T &at(uint32_t i, uint32_t line) {
        if (i >= N) {
            fail(line);
        }
        return v[i];
    }
};

template<class T, uint32_t N> Array<T, N> array_rep(T x) {
    Array<T, N> a;
    for (uint32_t i = 0; i < N; ++i) {
        a.v[i] = x;
    }
    return a;
}

template<class T, class... R> Array<T, 1 + sizeof...(R)> array_of(T x, R... rest) {
    return {{x, T(rest)...}};
}

template<class A, class B> struct Tup2 {
    A a;
    B b;
};

template<class A, class B, class C> struct Tup3 {
    A a;
    B b;
    C c;
};

template<class A, class B, class C, class D> struct Tup4 {
    A a;
    B b;
    C c;
    D d;
};

template<class A, class B> Tup2<A, B> tup(A a, B b) {
    return {a, b};
}

template<class A, class B, class C> Tup3<A, B, C> tup(A a, B b, C c) {
    return {a, b, c};
}

template<class A, class B, class C, class D> Tup4<A, B, C, D> tup(A a, B b, C c, D d) {
    return {a, b, c, d};
}

template<class T> struct Opt {
    T value;
    bool has = false;

    bool is_none() const {
        return !has;
    }

    T &get() {
        DSL_CHECK(has);
        return value;
    }
};

// An @outline helper's call: a function of its own.
template<class F> [[gnu::noinline]] void outline(F f) {
    f();
}

// ---- L1 ----
struct L1Slot {
    uint32_t a = 0;
    uint32_t n = 0;

    uint32_t addr() const {
        return a;
    }
    uint32_t len() const {
        return n;
    }
};

struct L1Region {
    uint32_t a;
    uint32_t n;

    L1Region align(uint32_t align) const {
        const uint32_t to = (a + align - 1) & ~(align - 1);
        DSL_CHECK(to - a <= n);
        return {to, n - (to - a)};
    }
    uint32_t len() const {
        return n;
    }
    L1Slot take(uint32_t size) {
        DSL_CHECK(size <= n);
        const L1Slot s{a, size};
        a += size;
        n -= size;
        return s;
    }
    template<uint32_t N> Array<L1Slot, N> slots(uint32_t size) {
        DSL_CHECK(uint64_t(size) * N <= n);
        Array<L1Slot, N> out;
        for (uint32_t i = 0; i < N; ++i) {
            out.v[i] = {a + i * size, size};
        }
        a += size * N;
        n -= size * N;
        return out;
    }
};

struct L1Claim {
    L1Region scratch(uint32_t addr, uint32_t len) const {
        DSL_CHECK(addr >= DSL_L1_ALLOC_BASE && addr <= DSL_L1_END && len <= DSL_L1_END - addr);
        return {addr, len};
    }
};

// A typed RISC view of L1: an address and a length in bytes.
struct View {
    uint32_t addr;
    uint32_t len;
};

// ---- NOC 0 ----
constexpr uint32_t NOC_TARG_ADDR_LO = 0x000u;
constexpr uint32_t NOC_TARG_ADDR_MID = 0x004u;
constexpr uint32_t NOC_TARG_ADDR_HI = 0x008u;
constexpr uint32_t NOC_RET_ADDR_LO = 0x00Cu;
constexpr uint32_t NOC_RET_ADDR_MID = 0x010u;
constexpr uint32_t NOC_RET_ADDR_HI = 0x014u;
constexpr uint32_t NOC_PACKET_TAG = 0x018u;
constexpr uint32_t NOC_CTRL = 0x01Cu;
constexpr uint32_t NOC_AT_LEN_BE = 0x020u;
constexpr uint32_t NOC_CMD_CTRL = 0x040u;
constexpr uint32_t NOC_COUNTER_CLEAR = 0x060u;
constexpr uint32_t NOC_CMD_BUF_AVAIL = 0x064u;
constexpr uint32_t NOC_NIU_CFG_0 = 0x100u;
constexpr uint32_t NOC_ID_LOGICAL = 0x148u;
constexpr uint32_t NOC_CMD_BUF_OFFSET = 0x800u;
constexpr uint32_t NOC_COUNTER_BASE = 0x200u;
constexpr uint32_t NOC_MST_REQS_OUTSTANDING_ID0 = 16u;
constexpr uint32_t NOC_CTRL_RD_NONPOSTED = 0x10u;
constexpr uint32_t NOC_CTRL_WR_NONPOSTED = 0x12u;
constexpr uint32_t NOC_CTRL_WR_POSTED = 0x02u;
constexpr uint32_t NOC_READ_CMD_BUF = 0u;
constexpr uint32_t NOC_WRITE_CMD_BUF = 1u;
constexpr uint32_t NOC_POST_CMD_BUF = 2u;
constexpr uint32_t NOC_MAX_BULK = 16384u;

inline void cmd_wr(uint32_t cmd_buf, uint32_t reg, uint32_t value) {
    wr32(NOC0_BASE + cmd_buf * NOC_CMD_BUF_OFFSET + reg, value);
}

inline uint32_t cmd_rd(uint32_t cmd_buf, uint32_t reg) {
    return rd32(NOC0_BASE + cmd_buf * NOC_CMD_BUF_OFFSET + reg);
}

inline uint32_t fifo_room(uint32_t cmd_buf) {
    return (rd32(NOC0_BASE + NOC_CMD_BUF_AVAIL) >> (8 * cmd_buf)) & 0xFFu;
}

inline uint32_t outstanding(uint32_t id) {
    return rd32(NOC0_BASE + NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + id) * 4) & 0xFFu;
}

inline void barrier(uint32_t id) {
    while (outstanding(id) != 0) {
    }
    __asm__ volatile("" ::: "memory");
}

inline uint32_t my_xy() {
    return rd32(NOC0_BASE + NOC_ID_LOGICAL) & 0xFFFu;
}

// The firmware's NOC state at kernel entry: read and write command buffers non-posted, tags 0; the post command buffer
// writes 4 bytes of this core's L1, posted.
inline void noc_init() {
    const uint32_t me = my_xy();
    wr32(NOC0_BASE + NOC_NIU_CFG_0, rd32(NOC0_BASE + NOC_NIU_CFG_0) | (1u << 16));
    cmd_wr(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID, 0);
    cmd_wr(NOC_READ_CMD_BUF, NOC_RET_ADDR_MID, 0);
    cmd_wr(NOC_READ_CMD_BUF, NOC_RET_ADDR_HI, me);
    cmd_wr(NOC_READ_CMD_BUF, NOC_PACKET_TAG, 0);
    cmd_wr(NOC_READ_CMD_BUF, NOC_CTRL, NOC_CTRL_RD_NONPOSTED);
    cmd_wr(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_MID, 0);
    cmd_wr(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_HI, me);
    cmd_wr(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID, 0);
    cmd_wr(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG, 0);
    cmd_wr(NOC_WRITE_CMD_BUF, NOC_CTRL, NOC_CTRL_WR_NONPOSTED);
    cmd_wr(NOC_POST_CMD_BUF, NOC_TARG_ADDR_MID, 0);
    cmd_wr(NOC_POST_CMD_BUF, NOC_TARG_ADDR_HI, me);
    cmd_wr(NOC_POST_CMD_BUF, NOC_PACKET_TAG, 0);
    cmd_wr(NOC_POST_CMD_BUF, NOC_CTRL, NOC_CTRL_WR_POSTED);
    cmd_wr(NOC_POST_CMD_BUF, NOC_AT_LEN_BE, 4);
    wr32(NOC0_BASE + NOC_COUNTER_CLEAR, 0xFFFFu);
}

// Wait for every transfer of every transaction id.
inline void noc_drain() {
    uint32_t any;
    do {
        any = 0;
        for (uint32_t id = 0; id < 16; ++id) {
            any |= outstanding(id);
        }
    } while (any);
}

// `hi`: bits 32..63 of the target, nonzero only past the PCIe tile (host memory, another chip's L1 window).
struct NocAddr {
    uint32_t xy;
    uint32_t addr;
    uint32_t hi = 0;

    NocAddr offset(uint32_t bytes) const {
        const uint32_t lo = addr + bytes;
        return {xy, lo, hi + (lo < addr ? 1u : 0u)};
    }
};

// A posted write of the word at `src` (this core's L1): nothing to wait for, and no transaction counts it.
inline void post_word(uint32_t src, NocAddr dst) {
    while (cmd_rd(NOC_POST_CMD_BUF, NOC_CMD_CTRL) != 0) {
    }
    cmd_wr(NOC_POST_CMD_BUF, NOC_TARG_ADDR_LO, src);
    cmd_wr(NOC_POST_CMD_BUF, NOC_RET_ADDR_LO, dst.addr);
    cmd_wr(NOC_POST_CMD_BUF, NOC_RET_ADDR_MID, dst.hi);
    cmd_wr(NOC_POST_CMD_BUF, NOC_RET_ADDR_HI, dst.xy);
    cmd_wr(NOC_POST_CMD_BUF, NOC_CMD_CTRL, 1);
}

struct Txn {
    uint32_t id;
};

struct Txns {
    Txn t0{0};
    Txn t1{1};
    Txn t2{2};
    Txn t3{3};

    Array<Txn, 4> into_array() const {
        return {{t0, t1, t2, t3}};
    }
};

struct Pending;

struct Noc {
    uint32_t read_tag = 0;
    uint32_t write_tag = 0;
    uint32_t read_room = 0;
    uint32_t write_room = 0;
    uint32_t read_mid = 0;
    uint32_t write_mid = 0;

    ~Noc() {
        if (read_tag != 0) {
            cmd_wr(NOC_READ_CMD_BUF, NOC_PACKET_TAG, 0);
        }
        if (write_tag != 0) {
            cmd_wr(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG, 0);
        }
        if (read_mid != 0) {
            cmd_wr(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID, 0);
        }
        if (write_mid != 0) {
            cmd_wr(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID, 0);
        }
    }

    void issue_read(uint32_t id, NocAddr src, uint32_t dst, uint32_t len) {
        if (read_tag != id) {
            cmd_wr(NOC_READ_CMD_BUF, NOC_PACKET_TAG, id << 10);
            read_tag = id;
        }
        if (read_mid != src.hi) {
            cmd_wr(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID, src.hi);
            read_mid = src.hi;
        }
        while (read_room == 0) {
            read_room = fifo_room(NOC_READ_CMD_BUF);
        }
        read_room -= 1;
        cmd_wr(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO, src.addr);
        cmd_wr(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI, src.xy);
        cmd_wr(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO, dst);
        cmd_wr(NOC_READ_CMD_BUF, NOC_AT_LEN_BE, len);
        cmd_wr(NOC_READ_CMD_BUF, NOC_CMD_CTRL, 1);
        while (cmd_rd(NOC_READ_CMD_BUF, NOC_CMD_CTRL) != 0) {
        }
    }

    void issue_write_lean(uint32_t id, uint32_t src, NocAddr dst, uint32_t len) {
        if (write_tag != id) {
            cmd_wr(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG, id << 10);
            write_tag = id;
        }
        if (write_mid != dst.hi) {
            cmd_wr(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID, dst.hi);
            write_mid = dst.hi;
        }
        while (write_room == 0) {
            write_room = fifo_room(NOC_WRITE_CMD_BUF);
        }
        write_room -= 1;
        cmd_wr(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO, src);
        cmd_wr(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO, dst.addr);
        cmd_wr(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI, dst.xy);
        cmd_wr(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE, len);
        cmd_wr(NOC_WRITE_CMD_BUF, NOC_CMD_CTRL, 1);
    }

    void issue_write(uint32_t id, uint32_t src, NocAddr dst, uint32_t len) {
        issue_write_lean(id, src, dst, len);
        while (cmd_rd(NOC_WRITE_CMD_BUF, NOC_CMD_CTRL) != 0) {
        }
    }

    void barrier_raw(Txn t) const {
        barrier(t.id);
    }

    bool idle_raw(Txn t) const {
        return outstanding(t.id) == 0;
    }

    Pending batch(Txn t);
};

// Transfers under one transaction id, in flight until wait().
struct Pending {
    Txn txn;

    Pending read(Noc &noc, NocAddr src, const L1Slot &dst, uint32_t len) {
        DSL_CHECK(len <= dst.len());
        noc.issue_read(txn.id, src, dst.addr(), len);
        return *this;
    }
    Pending write(Noc &noc, const L1Slot &src, NocAddr dst, uint32_t len) {
        DSL_CHECK(len <= src.len());
        noc.issue_write(txn.id, src.addr(), dst, len);
        return *this;
    }
    Pending read_range(Noc &noc, const L1Slot &dst, uint32_t offset, NocAddr src, uint32_t len) {
        DSL_CHECK(offset <= dst.len() && len <= dst.len() - offset);
        noc.issue_read(txn.id, src, dst.addr() + offset, len);
        return *this;
    }
    Pending write_at(Noc &noc, const L1Slot &src, uint32_t offset, NocAddr dst, uint32_t len) {
        DSL_CHECK(offset <= src.len() && len <= src.len() - offset);
        noc.issue_write(txn.id, src.addr() + offset, dst, len);
        return *this;
    }
    template<class F> Pending read_pieces(Noc &noc, const L1Slot &dst, uint32_t n, F f) {
        for (uint32_t i = 0; i < n; ++i) {
            const auto p = f(i);
            DSL_CHECK(p.b <= dst.len() && p.c <= dst.len() - p.b);
            noc.issue_read(txn.id, p.a, dst.addr() + p.b, p.c);
        }
        return *this;
    }
    template<class F> Pending write_pieces(Noc &noc, const L1Slot &src, uint32_t n, F f) {
        for (uint32_t i = 0; i < n; ++i) {
            const auto p = f(i);
            DSL_CHECK(p.b <= src.len() && p.c <= src.len() - p.b);
            noc.issue_write(txn.id, src.addr() + p.b, p.a, p.c);
        }
        return *this;
    }
    Txn wait(const Noc &) const {
        barrier(txn.id);
        return txn;
    }
};

inline Pending Noc::batch(Txn t) {
    return {t};
}

// ---- launch arguments ----
struct Words {
    const uint32_t *p;
    uint32_t n;

    uint32_t len() const {
        return n;
    }
    uint32_t operator[](uint32_t i) const {
        DSL_CHECK(i < n);
        return p[i];
    }
};

constexpr uint32_t BANKS_SHARED = 1u << 30;

// A buffer: pages interleaved over banks (rank 0) or sharded (rank > 0).
struct BufferArg {
    uint32_t base;
    uint32_t page_stride;
    uint32_t num_banks;
    uint32_t bank_shift;
    uint32_t rank;
    uint32_t shard_pages;
    const uint32_t *bank_xy;
    const uint32_t *dims;

    NocAddr locate(uint32_t page) const {
        if (rank != 0) {
            return locate_sharded(page);
        }
        if (bank_shift < 32) {
            return {bank_xy[page & (num_banks - 1)], base + (page >> bank_shift) * page_stride};
        }
        DSL_CHECK(num_banks != 0);
        return {bank_xy[page % num_banks], base + page / num_banks * page_stride};
    }

    [[gnu::noinline]] NocAddr locate_sharded(uint32_t page) const {
        uint32_t rem = page;
        uint32_t shard = 0;
        uint32_t offset = 0;
        uint32_t shard_mul = 1;
        uint32_t offset_mul = 1;
        for (uint32_t d = 0; d < rank; ++d) {
            const uint32_t pages = dims[3 * d];
            const uint32_t shard_ext = dims[3 * d + 1];
            const uint32_t shards = dims[3 * d + 2];
            DSL_CHECK(pages != 0 && shard_ext != 0);
            const uint32_t q = rem / pages;
            const uint32_t idx = rem - q * pages;
            rem = q;
            const uint32_t sq = idx / shard_ext;
            shard += sq * shard_mul;
            offset += (idx - sq * shard_ext) * offset_mul;
            shard_mul *= shards;
            offset_mul *= shard_ext;
        }
        DSL_CHECK(num_banks != 0);
        const uint32_t slot = shard / num_banks;
        return {bank_xy[shard - slot * num_banks], base + (slot * shard_pages + offset) * page_stride};
    }
};

struct Args {
    const uint32_t *w;
    uint32_t n;
    uint32_t pos = 0;
    const uint32_t *last_banks = nullptr;
    uint32_t last_count = 0;

    uint32_t next() {
        DSL_CHECK(pos < n);
        return w[pos++];
    }
    const uint32_t *take(uint32_t count) {
        DSL_CHECK(count <= n - pos);
        const uint32_t *p = w + pos;
        pos += count;
        return p;
    }
    Words words() {
        const uint32_t count = next();
        return {take(count), count};
    }
    BufferArg buffer() {
        BufferArg b;
        b.base = next();
        b.page_stride = next();
        const uint32_t desc = next();
        b.num_banks = desc & 0xFFFFFFu;
        b.bank_shift = (b.num_banks != 0 && (b.num_banks & (b.num_banks - 1)) == 0) ? __builtin_ctz(b.num_banks) : 32u;
        b.rank = (desc >> 31) ? (desc >> 24) & 0x3Fu : 0u;
        b.shard_pages = 0;
        b.dims = nullptr;
        if (b.rank != 0) {
            b.shard_pages = next();
            b.dims = take(3 * b.rank);
        }
        if (desc & BANKS_SHARED) {
            DSL_CHECK(last_count == b.num_banks);
            b.bank_xy = last_banks;
        } else {
            b.bank_xy = take(b.num_banks);
        }
        last_banks = b.bank_xy;
        last_count = b.num_banks;
        return b;
    }
};

// ---- the Tensix, raw (DSL library code) ----
struct Tensix {};

inline void push(uint32_t insn) {
    wr32(TENSIX_INST_BASE, insn);
}

inline void cfg(uint32_t reg, uint32_t value) {
    wr32(TENSIX_CFG_BASE + reg * 4, value);
}

inline void set_base(uint32_t reg, const L1Slot &slot, uint32_t off) {
    DSL_CHECK(off < slot.len());
    cfg(reg, (slot.addr() + off) / 16 - 1);
}

inline void set_base_pipelined(uint32_t reg, const L1Slot &slot, uint32_t off) {
    DSL_CHECK(off < slot.len());
    const uint32_t value = (slot.addr() + off) / 16 - 1;
    const uint32_t lo = value & 0xFFFFu;
    const uint32_t hi = value >> 16;
    push(TT_OP_SETDMAREG(lo >> 14, lo & 0x3FFFu, 0, 0));
    push(TT_OP_SETDMAREG(hi >> 14, hi & 0x3FFFu, 0, 1));
    push(TT_OP_WRCFG(0, 0, reg));
}

// BRISC waits until the Tensix units in `mask` are idle (through GPR 63).
inline void wait(uint32_t mask) {
    volatile uint32_t *gpr63 = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63 * 4);
    *gpr63 = 0;
    while (*gpr63 != 0) {
    }
    push(TT_OP_STALLWAIT(STALL_THCON_UNIT, mask));
    TTI_SETDMAREG(0, 1, 0, 126);
    while (*gpr63 == 0) {
    }
}

inline uint32_t word(const L1Slot &slot, uint32_t off) {
    DSL_CHECK(off % 4 == 0 && off + 4 <= slot.len());
    return rd32(slot.addr() + off);
}

inline uint32_t half(const L1Slot &slot, uint32_t off) {
    DSL_CHECK(off % 2 == 0 && off + 2 <= slot.len());
    const uint32_t w = rd32(slot.addr() + (off & ~3u));
    return (off & 2) ? w >> 16 : w & 0xFFFFu;
}

inline void set_word(const L1Slot &slot, uint32_t off, uint32_t v) {
    DSL_CHECK(off % 4 == 0 && off + 4 <= slot.len());
    wr32(slot.addr() + off, v);
}

// The library's transaction ids (kernels' inferred ordering uses 0..3).
inline Txn txn(uint32_t id) {
    DSL_CHECK(id >= 4 && id < 16);
    return {id};
}

inline void read(Noc &noc, Txn t, NocAddr src, const L1Slot &slot, uint32_t off, uint32_t n) {
    DSL_CHECK(off + n <= slot.len());
    const uint32_t dst = slot.addr() + off;
    for (uint32_t done = 0; done < n;) {
        const uint32_t k = min(n - done, NOC_MAX_BULK);
        noc.issue_read(t.id, src.offset(done), dst + done, k);
        done += k;
    }
}

inline void write(Noc &noc, Txn t, const L1Slot &slot, uint32_t off, NocAddr dst, uint32_t n) {
    DSL_CHECK(off + n <= slot.len());
    const uint32_t src = slot.addr() + off;
    for (uint32_t done = 0; done < n;) {
        const uint32_t k = min(n - done, NOC_MAX_BULK);
        noc.issue_write(t.id, src + done, dst.offset(done), k);
        done += k;
    }
}

inline void write_burst(Noc &noc, Txn t, const L1Slot &slot, uint32_t off, NocAddr dst, uint32_t n) {
    DSL_CHECK(off + n <= slot.len() && n <= NOC_MAX_BULK);
    noc.issue_write_lean(t.id, slot.addr() + off, dst, n);
}

inline NocAddr local(const L1Slot &slot, uint32_t off) {
    return {my_xy(), slot.addr() + off};
}

// n items of `bytes` in one slot, each under its own transaction id first + i.
struct ReadRing {
    uint32_t first;
    uint32_t n;
    uint32_t bytes;
    uint32_t fetched = 0;
    uint32_t taken = 0;
    uint32_t released = 0;

    ReadRing(uint32_t first_, uint32_t n_, uint32_t bytes_) : first(first_), n(n_), bytes(bytes_) {}

    void fetch(Noc &noc, NocAddr src, const L1Slot &slot) {
        DSL_CHECK(fetched - released < n);
        const uint32_t i = fetched % n;
        read(noc, txn(first + i), src, slot, i * bytes, bytes);
        ++fetched;
    }
    uint32_t take(Noc &noc) {
        DSL_CHECK(taken < fetched);
        const uint32_t i = taken % n;
        noc.barrier_raw(txn(first + i));
        ++taken;
        return i * bytes;
    }
    void release() {
        DSL_CHECK(released < taken);
        ++released;
    }
    void finish() const {
        DSL_CHECK(released == fetched);
    }
};

// Typed view elements: checked against the view's length, or unchecked (bound proven before the loop).
inline uint32_t ld32(View v, uint32_t i) {
    DSL_CHECK(i < v.len / 4);
    return ((const volatile uint32_t *)v.addr)[i];
}

inline uint32_t ld16(View v, uint32_t i) {
    DSL_CHECK(i < v.len / 2);
    return ((const volatile uint16_t *)v.addr)[i];
}

inline uint32_t ld8(View v, uint32_t i) {
    DSL_CHECK(i < v.len);
    return ((const volatile uint8_t *)v.addr)[i];
}

inline void st32(View v, uint32_t i, uint32_t x) {
    DSL_CHECK(i < v.len / 4);
    ((volatile uint32_t *)v.addr)[i] = x;
}

inline void st16(View v, uint32_t i, uint32_t x) {
    DSL_CHECK(i < v.len / 2);
    ((volatile uint16_t *)v.addr)[i] = uint16_t(x);
}

inline void st8(View v, uint32_t i, uint32_t x) {
    DSL_CHECK(i < v.len);
    ((volatile uint8_t *)v.addr)[i] = uint8_t(x);
}

inline uint32_t ld32u(View v, uint32_t i) {
    return ((const uint32_t *)v.addr)[i];
}

inline uint32_t ld16u(View v, uint32_t i) {
    return ((const uint16_t *)v.addr)[i];
}

inline uint32_t ld8u(View v, uint32_t i) {
    return ((const uint8_t *)v.addr)[i];
}

inline void st32u(View v, uint32_t i, uint32_t x) {
    ((uint32_t *)v.addr)[i] = x;
}

inline void st16u(View v, uint32_t i, uint32_t x) {
    ((uint16_t *)v.addr)[i] = uint16_t(x);
}

inline void st8u(View v, uint32_t i, uint32_t x) {
    ((uint8_t *)v.addr)[i] = uint8_t(x);
}

// ---- core groups: cores of one launch exchanging records through mailboxes ----
constexpr uint32_t PCIE_XY = 19u | (24u << 6);

// The members of a group: (xy, lo, hi) each, its L1 at NOC address (lo, hi) + addr from xy. A member on this chip
// has its tile xy and base 0; a member on another chip is that chip's window for its tile, behind the PCIe tile.
// Each sender raises its own flag per round (rounds x members words in the launch arguments), after a read back from
// each remote member: the read follows the round's posted writes on the same path, so they have landed when it
// returns. A raised flag holds the launch's GO word, so flags left by earlier launches never pass a wait and the
// host never clears them. `ret`: a 16-byte line of flag values (a NOC write keeps its byte lane within 16 bytes),
// then the read-back landing. Members come chip by chip, `chip_members` to a chip (the members on this one).
struct Group {
    Words peers{nullptr, 0};
    uint32_t flags = 0;
    uint32_t rounds = 0;
    uint32_t count = 0;
    uint32_t chip_members = 0;
    L1Slot ret;

    Group() = default;
    Group(Words peers_, uint32_t flags_, uint32_t rounds_, const L1Slot &ret_)
        : peers(peers_), flags(flags_), rounds(rounds_), count(peers_.len() / 3), ret(ret_) {
        DSL_CHECK(peers.len() % 3 == 0 && members() <= 32 && flags % 4 == 0 && ret.len() >= 32 && ret.addr() % 16 == 0);
        for (uint32_t m = 0; m < members(); ++m) {
            chip_members += remote(m) ? 0 : 1;
        }
        DSL_CHECK(chip_members != 0 && members() % chip_members == 0);
        for (uint32_t m = 0; m < members(); ++m) {
            DSL_CHECK(remote(m) == remote(m / chip_members * chip_members));
        }
        for (uint32_t i = 0; i < 16; i += 4) {
            wr32(ret.addr() + i, launch_go);
        }
    }
    uint32_t members() const {
        return count;
    }
    NocAddr at(uint32_t m, uint32_t addr) const {
        return NocAddr{peers[3 * m], peers[3 * m + 1], peers[3 * m + 2]}.offset(addr);
    }
    bool remote(uint32_t m) const {
        return peers[3 * m] == PCIE_XY;
    }
    uint32_t flag(uint32_t round, uint32_t sender) const {
        return flags + 4 * (round * members() + sender);
    }
    // Raises `sender`'s flag of `round` at the members of mask `to` (bit m: member m).
    __attribute__((noinline)) void arrive_at(Noc &noc, Txn t, uint32_t round, uint32_t sender, uint32_t to) const {
        Pending p = noc.batch(t);
        for (uint32_t r = to; r != 0; r &= r - 1) {
            const uint32_t m = __builtin_ctz(r);
            if (remote(m)) {
                p = p.read_range(noc, ret, 16, at(m, ret.addr()), 4);
            }
        }
        p.wait(noc);
        const uint32_t f = flag(round, sender);
        for (uint32_t r = to; r != 0; r &= r - 1) {
            post_word(ret.addr() + f % 16, at(__builtin_ctz(r), f));
        }
    }
    void arrive(Noc &noc, Txn t, uint32_t round, uint32_t me, uint32_t to) const {
        arrive_at(noc, t, round, me, to == ALL ? all() : 1u << to);
    }
    uint32_t all() const {
        return members() == 32 ? ~0u : (1u << members()) - 1;
    }
    void wait_for(uint32_t round, uint32_t sender) const {
        while (rd32(flag(round, sender)) != launch_go) {
            pause();
        }
    }
    void wait(uint32_t round, uint32_t expected) const {
        for (uint32_t m = 0; m < expected; ++m) {
            wait_for(round, m);
        }
    }
    static constexpr uint32_t ALL = ~0u;
};

// A core group's mailbox: `rounds` areas of `round_bytes` in `recv`, the same address on every member.
template<class G> struct GroupMailbox {
    L1Slot recv;
    G group;
    uint32_t me = 0;
    uint32_t rounds = 0;
    uint32_t round_bytes = 0;

    GroupMailbox() = default;
    GroupMailbox(L1Slot recv_, L1Slot ret, Words peers, uint32_t me_, uint32_t counters, uint32_t rounds_,
                 uint32_t round_bytes_)
        : recv(recv_), group(peers, counters, rounds_, ret), me(me_), rounds(rounds_), round_bytes(round_bytes_) {
        DSL_CHECK(me < group.members() && round_bytes % 16 == 0 && ret.len() >= 16 && ret.addr() % 16 == 0);
        DSL_CHECK(uint64_t(rounds) * round_bytes <= recv.len());
    }

    uint32_t members() const {
        return group.members();
    }
    uint32_t offset(uint32_t round) const {
        return round * round_bytes;
    }

    // pieces: (source offset, mailbox offset, bytes). Every member's record lands before any member hears about it.
    template<class P, uint32_t N> Txn publish(Noc &noc, Txn t, const L1Slot &src, uint32_t round, Array<P, N> pieces) {
        DSL_CHECK(round < rounds);
        const uint32_t base = recv.addr() + offset(round);
        Pending p = noc.batch(t);
        for (uint32_t m = 0; m < members(); ++m) {
            for (uint32_t i = 0; i < N; ++i) {
                const P &c = pieces.v[i];
                DSL_CHECK(c.b + c.c <= round_bytes);
                p = p.write_at(noc, src, c.a, group.at(m, base + c.b), c.c);
            }
        }
        t = p.wait(noc);
        group.arrive(noc, t, round, me, G::ALL);
        return t;
    }
    template<class P, uint32_t N>
    Txn publish_to(Noc &noc, Txn t, const L1Slot &src, uint32_t round, Array<P, N> pieces, uint32_t to) {
        DSL_CHECK(round < rounds && to < members());
        const uint32_t base = recv.addr() + offset(round);
        Pending p = noc.batch(t);
        for (uint32_t i = 0; i < N; ++i) {
            const P &c = pieces.v[i];
            DSL_CHECK(c.b + c.c <= round_bytes);
            p = p.write_at(noc, src, c.a, group.at(to, base + c.b), c.c);
        }
        t = p.wait(noc);
        group.arrive(noc, t, round, me, to);
        return t;
    }
    // pieces: (member, source offset, mailbox offset, bytes)
    template<class P>
    Txn publish_scatter(Noc &noc, Txn t, const L1Slot &src, uint32_t round, const P *pieces, uint32_t count) {
        DSL_CHECK(round < rounds);
        const uint32_t base = recv.addr() + offset(round);
        Pending p = noc.batch(t);
        for (uint32_t i = 0; i < count; ++i) {
            const P &c = pieces[i];
            DSL_CHECK(c.a < members() && c.c + c.d <= round_bytes);
            p = p.write_at(noc, src, c.b, group.at(c.a, base + c.c), c.d);
        }
        t = p.wait(noc);
        group.arrive(noc, t, round, me, G::ALL);
        return t;
    }
    // Member m's slice [part(m), part(m + 1)) of `copies` rows `stride` apart, into every member's dst at the same
    // place; returns once every slice is in this member's dst. The members of a chip gather their slices over the
    // NOC; then member l of each chip sends the chip's block across PCIe once, to member l of the chip l + 1 after
    // it, which forwards the block to the rest of its chip. At a member, flag(round, s) of a member s on another
    // chip c says: c's block has arrived from its sender (s = c's member 1), or from this chip's relay (s = c's
    // member 0). With `count` < members(), only members first .. first + count, all on this member's chip, gather.
    template<class F>
    Txn gather(Noc &noc, Txn t, const L1Slot &src, const L1Slot &dst, uint32_t round, uint32_t copies, uint32_t stride,
               F part, uint32_t first, uint32_t count) {
        DSL_CHECK(count >= 1 && first + count <= members() && me - first < count);
        uint32_t parts[33];
        for (uint32_t m = first; m <= first + count; ++m) {
            parts[m] = part(m);
        }
        return gather_parts(noc, t, src, dst, round, copies, stride, parts, first, count);
    }
    __attribute__((noinline)) Txn gather_parts(Noc &noc, Txn t, const L1Slot &src, const L1Slot &dst, uint32_t round,
                                               uint32_t copies, uint32_t stride, const uint32_t *parts, uint32_t first,
                                               uint32_t count) {
        DSL_CHECK(round < rounds && copies >= 1);
        const uint32_t end = first + count;
        for (uint32_t m = first; m < end; ++m) {
            DSL_CHECK(parts[m] <= parts[m + 1]);
        }
        DSL_CHECK(copies == 1 || parts[end] <= stride);
        DSL_CHECK((copies - 1) * stride + parts[end] <= dst.len());
        const uint32_t per_chip = group.chip_members;
        const uint32_t chips = members() / per_chip;
        const uint32_t chip = me / per_chip;
        const uint32_t local = me % per_chip;
        const uint32_t base = chip * per_chip;
        const bool across = count == members() && chips > 1;
        DSL_CHECK(!group.remote(base) && (!across || (per_chip >= 2 && chips <= per_chip + 1)));
        DSL_CHECK(count == members() || (first / per_chip == chip && (end - 1) / per_chip == chip));
        const uint32_t mine = across ? span(base, per_chip) : span(first, count);
        const uint32_t len = parts[me + 1] - parts[me];
        DSL_CHECK(copies * len <= src.len());
        t = gather_send(noc, t, src, 0, len, dst, copies, stride, parts[me], len, mine);
        group.arrive_at(noc, t, round, me, mine);
        for (uint32_t r = mine; r != 0; r &= r - 1) {
            group.wait_for(round, __builtin_ctz(r));
        }
        fence();
        if (!across) {
            return t;
        }
        if (local + 1 < chips) {
            const uint32_t to = (chip + 1 + local) % chips * per_chip + local;
            t = gather_send(noc, t, dst, parts[base], stride, dst, copies, stride, parts[base],
                            parts[base + per_chip] - parts[base], 1u << to);
            group.arrive_at(noc, t, round, base + 1, 1u << to);

            const uint32_t from = (chip + chips - 1 - local) % chips * per_chip;
            group.wait_for(round, from + 1);
            fence();
            t = gather_send(noc, t, dst, parts[from], stride, dst, copies, stride, parts[from],
                            parts[from + per_chip] - parts[from], mine & ~(1u << me));
            group.arrive_at(noc, t, round, from, mine);
        }
        for (uint32_t c = 0; c < chips; ++c) {
            if (c != chip) {
                group.wait_for(round, c * per_chip);
            }
        }
        fence();
        return t;
    }
    static uint32_t span(uint32_t first, uint32_t count) {
        return (count == 32 ? ~0u : (1u << count) - 1) << first;
    }
    // `copies` slices of `len` bytes from `from` (at `from_off`, `step` apart) into dst at `lo` + i * stride of the
    // members of mask `to`.
    Txn gather_send(Noc &noc, Txn t, const L1Slot &from, uint32_t from_off, uint32_t step, const L1Slot &dst,
                    uint32_t copies, uint32_t stride, uint32_t lo, uint32_t len, uint32_t to) {
        DSL_CHECK(len <= NOC_MAX_BULK && (len == 0 || from_off + (copies - 1) * step + len <= from.len()));
        for (uint32_t r = len != 0 ? to : 0; r != 0; r &= r - 1) {
            const NocAddr at = group.at(__builtin_ctz(r), dst.addr() + lo);
            for (uint32_t i = 0; i < copies; ++i) {
                noc.issue_write_lean(t.id, from.addr() + from_off + i * step, at.offset(i * stride), len);
            }
        }
        noc.barrier_raw(t);
        return t;
    }
    L1Slot area() const {
        return recv;
    }
    L1Slot wait(uint32_t round) const {
        DSL_CHECK(round < rounds);
        group.wait(round, members());
        fence();
        return recv;
    }
};

using Mailbox = GroupMailbox<Group>;

// ---- profiling ----
constexpr uint32_t STAMP_ADDR = 0x17F000u;

inline void stamp(uint32_t i) {
#ifdef DSL_STAMPS
    wr32(STAMP_ADDR + 4 * (i & 31), rd32(WALL_CLOCK_LO));
#else
    (void)i;
#endif
}

} // namespace dsl

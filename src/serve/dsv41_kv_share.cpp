// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_kv_share.h"

#include "serve/dsv41_handoff.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/random.h>
#endif

namespace {

constexpr size_t kv_nonce_bytes = 32;
constexpr size_t kv_mac_bytes = 32;
constexpr size_t kv_header_bytes = 16;
constexpr size_t kv_format_bytes = 24;
constexpr size_t kv_meta_wire_bytes = 8u * 6u + 4u + kv_format_bytes; // 76 bytes
constexpr size_t kv_max_control_bytes = 4u << 20;                      // 4 MiB cap on FIND/control frames
constexpr size_t kv_io_chunk_bytes = 1u << 20;                         // 1 MiB streaming chunks
constexpr size_t kv_pool_max_per_peer = 4u;                            // max idle keep-alive sockets per peer
constexpr uint32_t kv_server_idle_ms = 60000u;                         // close idle server keep-alive after 60 s

uint64_t peer_pool_key(const sockaddr_in &peer) {
    return (uint64_t(peer.sin_addr.s_addr) << 16u) | uint64_t(ntohs(peer.sin_port));
}

enum KvMsgKind : uint16_t {
    kv_find_req = 1,
    kv_find_rsp = 2,
    kv_get_req = 3,
    kv_get_rsp = 4,
    kv_put_req = 5,
    kv_put_rsp = 6,
    kv_ping_req = 7,
    kv_ping_rsp = 8,
};

enum KvGetStatus : uint32_t {
    kv_get_ok = 0,
    kv_get_not_found = 1,
    kv_get_format_mismatch = 2,
};

enum KvPutStatus : uint32_t {
    kv_put_stored = 0,
    kv_put_rejected_size = 1,
    kv_put_bad_crc = 2,
};

void put_u16(uint8_t *dst, uint16_t v) {
    dst[0] = uint8_t(v & 0xffu);
    dst[1] = uint8_t((v >> 8u) & 0xffu);
}

void put_u32(uint8_t *dst, uint32_t v) {
    for (size_t i = 0; i < 4u; ++i) {
        dst[i] = uint8_t((v >> (i * 8u)) & 0xffu);
    }
}

void put_u64(uint8_t *dst, uint64_t v) {
    for (size_t i = 0; i < 8u; ++i) {
        dst[i] = uint8_t((v >> (i * 8u)) & 0xffu);
    }
}

uint16_t get_u16(const uint8_t *src) {
    return uint16_t(uint16_t(src[0]) | (uint16_t(src[1]) << 8u));
}

uint32_t get_u32(const uint8_t *src) {
    uint32_t v = 0;
    for (size_t i = 0; i < 4u; ++i) {
        v |= uint32_t(src[i]) << (i * 8u);
    }
    return v;
}

uint64_t get_u64(const uint8_t *src) {
    uint64_t v = 0;
    for (size_t i = 0; i < 8u; ++i) {
        v |= uint64_t(src[i]) << (i * 8u);
    }
    return v;
}

void encode_format(uint8_t *dst, const Dsv41KvFormatSig &f) {
    put_u32(dst + 0, f.floor);
    put_u32(dst + 4, f.grain);
    put_u32(dst + 8, f.least);
    put_u32(dst + 12, f.handoff_version);
    put_u32(dst + 16, f.engine_version);
    put_u32(dst + 20, f.reserved);
}

Dsv41KvFormatSig decode_format(const uint8_t *src) {
    Dsv41KvFormatSig f;
    f.floor = get_u32(src + 0);
    f.grain = get_u32(src + 4);
    f.least = get_u32(src + 8);
    f.handoff_version = get_u32(src + 12);
    f.engine_version = get_u32(src + 16);
    f.reserved = get_u32(src + 20);
    return f;
}

void encode_meta(uint8_t *dst, const Dsv41KvRecordMeta &m) {
    put_u64(dst + 0, m.id);
    put_u64(dst + 8, m.tenant_key);
    put_u64(dst + 16, m.ids_hash);
    put_u64(dst + 24, m.last_block);
    put_u64(dst + 32, m.positions);
    put_u64(dst + 40, m.payload_bytes);
    put_u32(dst + 48, m.payload_crc32c);
    encode_format(dst + 52, m.format);
}

Dsv41KvRecordMeta decode_meta(const uint8_t *src) {
    Dsv41KvRecordMeta m;
    m.id = get_u64(src + 0);
    m.tenant_key = get_u64(src + 8);
    m.ids_hash = get_u64(src + 16);
    m.last_block = get_u64(src + 24);
    m.positions = get_u64(src + 32);
    m.payload_bytes = get_u64(src + 40);
    m.payload_crc32c = get_u32(src + 48);
    m.format = decode_format(src + 52);
    return m;
}

bool fill_random(uint8_t *dst, size_t n) {
#ifdef __linux__
    {
        size_t got = 0;
        while (got < n) {
            const ssize_t r = getrandom(dst + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            got += size_t(r);
        }
        if (got == n) {
            return true;
        }
    }
#endif
    const int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) {
        return false;
    }
    size_t got = 0;
    while (got < n) {
        const ssize_t r = read(fd, dst + got, n - got);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            close(fd);
            return false;
        }
        got += size_t(r);
    }
    close(fd);
    return true;
}

bool ct_equal(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t diff = 0;
    for (size_t i = 0; i < n; ++i) {
        diff |= uint8_t(a[i] ^ b[i]);
    }
    return diff == 0;
}

void compute_auth_mac(const std::vector<unsigned char> &secret, const char *tag6, const uint8_t nonce[kv_nonce_bytes],
                      uint8_t out[kv_mac_bytes]) {
    uint8_t msg[6 + kv_nonce_bytes];
    std::memcpy(msg, tag6, 6);
    std::memcpy(msg + 6, nonce, kv_nonce_bytes);
    dsv41_hmac_sha256(secret.data(), secret.size(), msg, sizeof(msg), out);
}

void set_socket_timeouts(int fd, uint32_t rcv_ms, uint32_t snd_ms) {
    const int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    timeval rtv{};
    rtv.tv_sec = rcv_ms / 1000u;
    rtv.tv_usec = (rcv_ms % 1000u) * 1000u;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    timeval stv{};
    stv.tv_sec = snd_ms / 1000u;
    stv.tv_usec = (snd_ms % 1000u) * 1000u;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
}

bool send_all(int fd, const void *buf, size_t n) {
    const auto *p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
#ifdef MSG_NOSIGNAL
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    while (sent < n) {
        const size_t piece = std::min(n - sent, kv_io_chunk_bytes);
        const ssize_t w = send(fd, p + sent, piece, flags);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        sent += size_t(w);
    }
    return true;
}

bool recv_all(int fd, void *buf, size_t n) {
    auto *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < n) {
        const size_t piece = std::min(n - got, kv_io_chunk_bytes);
        const ssize_t r = recv(fd, p + got, piece, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        got += size_t(r);
    }
    return true;
}

bool send_frame(int fd, uint16_t kind, const void *body, size_t len) {
    if (len > UINT32_MAX) {
        return false;
    }
    uint8_t hdr[kv_header_bytes];
    put_u32(hdr + 0, dsv41_kv_share_magic);
    put_u16(hdr + 4, kind);
    put_u16(hdr + 6, 0u);
    put_u32(hdr + 8, uint32_t(len));
    const uint32_t crc = len != 0u ? dsv41_crc32c(0u, body, len) : 0u;
    put_u32(hdr + 12, crc);
    if (!send_all(fd, hdr, sizeof(hdr))) {
        return false;
    }
    return len == 0u || send_all(fd, body, len);
}

bool recv_frame(int fd, uint16_t &kind, std::vector<uint8_t> &body, size_t max_len) {
    uint8_t hdr[kv_header_bytes];
    if (!recv_all(fd, hdr, sizeof(hdr))) {
        return false;
    }
    if (get_u32(hdr + 0) != dsv41_kv_share_magic) {
        return false;
    }
    kind = get_u16(hdr + 4);
    const uint32_t len = get_u32(hdr + 8);
    const uint32_t want_crc = get_u32(hdr + 12);
    if (len > max_len) {
        return false;
    }
    body.resize(len);
    if (len != 0u && !recv_all(fd, body.data(), len)) {
        return false;
    }
    const uint32_t got_crc = len != 0u ? dsv41_crc32c(0u, body.data(), len) : 0u;
    return got_crc == want_crc;
}

bool server_handshake(int fd, const std::vector<unsigned char> &secret) {
    uint8_t srv_hello[8 + kv_nonce_bytes];
    put_u32(srv_hello + 0, dsv41_kv_share_magic);
    put_u16(srv_hello + 4, dsv41_kv_share_version);
    put_u16(srv_hello + 6, 0u);
    uint8_t *srv_nonce = srv_hello + 8;
    if (!fill_random(srv_nonce, kv_nonce_bytes) || !send_all(fd, srv_hello, sizeof(srv_hello))) {
        return false;
    }
    uint8_t cli_auth[kv_mac_bytes + kv_nonce_bytes];
    if (!recv_all(fd, cli_auth, sizeof(cli_auth))) {
        return false;
    }
    uint8_t want_cli_mac[kv_mac_bytes];
    compute_auth_mac(secret, "kvsh-c", srv_nonce, want_cli_mac);
    if (!ct_equal(cli_auth, want_cli_mac, kv_mac_bytes)) {
        return false;
    }
    uint8_t srv_mac[kv_mac_bytes];
    compute_auth_mac(secret, "kvsh-s", cli_auth + kv_mac_bytes, srv_mac);
    return send_all(fd, srv_mac, sizeof(srv_mac));
}

bool client_handshake(int fd, const std::vector<unsigned char> &secret) {
    uint8_t srv_hello[8 + kv_nonce_bytes];
    if (!recv_all(fd, srv_hello, sizeof(srv_hello))) {
        return false;
    }
    if (get_u32(srv_hello + 0) != dsv41_kv_share_magic || get_u16(srv_hello + 4) != dsv41_kv_share_version) {
        return false;
    }
    uint8_t cli_auth[kv_mac_bytes + kv_nonce_bytes];
    compute_auth_mac(secret, "kvsh-c", srv_hello + 8, cli_auth);
    uint8_t *cli_nonce = cli_auth + kv_mac_bytes;
    if (!fill_random(cli_nonce, kv_nonce_bytes) || !send_all(fd, cli_auth, sizeof(cli_auth))) {
        return false;
    }
    uint8_t srv_mac[kv_mac_bytes];
    if (!recv_all(fd, srv_mac, sizeof(srv_mac))) {
        return false;
    }
    uint8_t want_srv_mac[kv_mac_bytes];
    compute_auth_mac(secret, "kvsh-s", cli_nonce, want_srv_mac);
    return ct_equal(srv_mac, want_srv_mac, kv_mac_bytes);
}

int connect_authed(const sockaddr_in &peer, const std::vector<unsigned char> &secret, uint32_t connect_ms,
                   uint32_t io_ms) {
    const int fd = dsv41_handoff_connect(peer, connect_ms);
    if (fd < 0) {
        return -1;
    }
    // dsv41_handoff_connect returns a non-blocking socket; switch to blocking with timeouts for framed I/O.
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
    }
    const int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    set_socket_timeouts(fd, io_ms, io_ms);
    if (!client_handshake(fd, secret)) {
        close(fd);
        return -1;
    }
    return fd;
}

volatile std::sig_atomic_t kv_serve_stop = 0;
void kv_serve_signal(int) {
    kv_serve_stop = 1;
}

bool parse_u64(const std::string &text, uint64_t &out) {
    if (text.empty()) {
        return false;
    }
    uint64_t v = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        const uint64_t d = uint64_t(c - '0');
        if (v > (UINT64_MAX - d) / 10u) {
            return false;
        }
        v = v * 10u + d;
    }
    out = v;
    return true;
}

} // namespace

sockaddr_in dsv41_kv_parse_addr(const std::string &text) {
    const size_t colon = text.rfind(':');
    if (colon == std::string::npos || colon == 0u || colon + 1u == text.size()) {
        throw std::invalid_argument("dsv41 kv share: expected HOST:PORT, not `" + text + "`");
    }
    const std::string host = text.substr(0, colon);
    uint64_t port = 0;
    if (!parse_u64(text.substr(colon + 1u), port) || port > 65535u) {
        throw std::invalid_argument("dsv41 kv share: invalid port in `" + text + "`");
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        throw std::invalid_argument("dsv41 kv share: expected IPv4 address in `" + text + "`");
    }
    return addr;
}

std::vector<sockaddr_in> dsv41_kv_parse_addrs(const std::string &csv) {
    std::vector<sockaddr_in> out;
    if (csv.empty()) {
        return out;
    }
    size_t start = 0;
    while (start <= csv.size()) {
        const size_t comma = csv.find(',', start);
        const std::string item = comma == std::string::npos ? csv.substr(start) : csv.substr(start, comma - start);
        if (item.empty()) {
            throw std::invalid_argument("dsv41 kv share: empty peer address in `" + csv + "`");
        }
        out.push_back(dsv41_kv_parse_addr(item));
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1u;
    }
    return out;
}

std::string dsv41_kv_format_addr(const sockaddr_in &addr) {
    char ip[INET_ADDRSTRLEN] = {};
    inet_ntop(AF_INET, &addr.sin_addr, ip, sizeof(ip));
    return std::string(ip) + ":" + std::to_string(ntohs(addr.sin_port));
}

std::vector<unsigned char> dsv41_kv_read_secret(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::invalid_argument("dsv41 kv share: cannot open secret file `" + path + "`");
    }
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    while (!bytes.empty() && (bytes.back() == '\n' || bytes.back() == '\r')) {
        bytes.pop_back();
    }
    if (bytes.size() < 32u) {
        throw std::invalid_argument("dsv41 kv share: secret file `" + path + "` must be at least 32 bytes");
    }
    return bytes;
}

std::vector<sockaddr_in> dsv41_kv_parse_peers(const std::string &csv) {
    std::vector<sockaddr_in> out;
    size_t pos = 0;
    while (pos < csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string item = comma == std::string::npos ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!item.empty()) {
            out.push_back(dsv41_kv_parse_addr(item));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1u;
    }
    return out;
}

Dsv41KvShareStore::Dsv41KvShareStore(uint64_t max_bytes, uint64_t max_record_bytes)
    : max_bytes_(max_bytes), max_record_bytes_(max_record_bytes) {}

void Dsv41KvShareStore::erase_locked(uint64_t id) {
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        return;
    }
    const uint64_t blk = it->second.blob->meta.last_block;
    const uint64_t sz = it->second.blob->bytes.size();
    lru_.erase(it->second.lru_it);
    entries_.erase(it);
    held_bytes_ = held_bytes_ >= sz ? held_bytes_ - sz : 0u;
    const auto bit = by_block_.find(blk);
    if (bit != by_block_.end()) {
        auto &vec = bit->second;
        vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
        if (vec.empty()) {
            by_block_.erase(bit);
        }
    }
}

uint64_t Dsv41KvShareStore::put(Dsv41KvRecordMeta meta, std::vector<uint8_t> bytes) {
    auto blob = std::make_shared<Dsv41KvBlob>();
    meta.payload_bytes = bytes.size();
    meta.payload_crc32c = bytes.empty() ? 0u : dsv41_crc32c(0u, bytes.data(), bytes.size());
    blob->meta = meta;
    blob->bytes = std::move(bytes);
    return put(std::move(blob));
}

uint64_t Dsv41KvShareStore::put(std::shared_ptr<const Dsv41KvBlob> blob) {
    if (!blob || blob->bytes.empty() || blob->meta.positions == 0u) {
        return 0u;
    }
    const uint64_t sz = blob->bytes.size();
    if (sz > max_record_bytes_ || sz > max_bytes_ || blob->meta.payload_bytes != sz) {
        const std::lock_guard lock(mutex_);
        counts_.rejected_size += 1u;
        return 0u;
    }
    const uint32_t got_crc = dsv41_crc32c(0u, blob->bytes.data(), blob->bytes.size());
    if (blob->meta.payload_crc32c != 0u && blob->meta.payload_crc32c != got_crc) {
        const std::lock_guard lock(mutex_);
        counts_.bad_crc += 1u;
        return 0u;
    }
    const std::lock_guard lock(mutex_);
    // Deduplicate identical (tenant, format, positions, ids_hash, last_block) records by refreshing LRU.
    const auto bit = by_block_.find(blob->meta.last_block);
    if (bit != by_block_.end()) {
        for (const uint64_t existing_id : bit->second) {
            const auto eit = entries_.find(existing_id);
            if (eit == entries_.end()) {
                continue;
            }
            const Dsv41KvRecordMeta &em = eit->second.blob->meta;
            if (em.tenant_key == blob->meta.tenant_key && em.ids_hash == blob->meta.ids_hash &&
                em.positions == blob->meta.positions && em.format == blob->meta.format) {
                lru_.splice(lru_.begin(), lru_, eit->second.lru_it);
                counts_.deduplicated += 1u;
                return existing_id;
            }
        }
    }
    while (held_bytes_ + sz > max_bytes_ && !lru_.empty()) {
        const uint64_t victim = lru_.back();
        erase_locked(victim);
        counts_.evicted += 1u;
    }
    if (held_bytes_ + sz > max_bytes_) {
        counts_.rejected_size += 1u;
        return 0u;
    }
    auto stored = std::make_shared<Dsv41KvBlob>();
    stored->meta = blob->meta;
    stored->meta.id = next_id_++;
    stored->meta.payload_crc32c = got_crc;
    // If the caller already holds a unique copy via put(meta, bytes), or a shared copy, keep immutable bytes.
    // To avoid an extra copy when caller passes an already-immutable blob, store a lightweight wrapper referencing it
    // only when id/crc already match; otherwise stamp id in a fresh shared_ptr sharing the exact byte contents.
    std::shared_ptr<const Dsv41KvBlob> final_blob;
    if (blob->meta.id == stored->meta.id && blob->meta.payload_crc32c == got_crc) {
        final_blob = std::move(blob);
    } else {
        stored->bytes = blob->bytes;
        final_blob = std::move(stored);
    }
    const uint64_t assigned = final_blob->meta.id;
    lru_.push_front(assigned);
    entries_.emplace(assigned, Entry{final_blob, lru_.begin()});
    by_block_[final_blob->meta.last_block].push_back(assigned);
    held_bytes_ += sz;
    counts_.published += 1u;
    return assigned;
}

std::vector<Dsv41KvFindHit> Dsv41KvShareStore::find(uint64_t tenant_key, const Dsv41KvFormatSig &format,
                                                    const std::vector<uint64_t> &blocks, uint64_t max_positions) {
    const std::lock_guard lock(mutex_);
    counts_.find_reqs += 1u;
    std::vector<Dsv41KvFindHit> hits;
    if (by_block_.empty() || blocks.empty()) {
        return hits;
    }
    for (size_t k = blocks.size(); k != 0u && hits.size() < dsv41_kv_share_max_hits; --k) {
        const auto bit = by_block_.find(blocks[k - 1u]);
        if (bit == by_block_.end()) {
            continue;
        }
        for (const uint64_t id : bit->second) {
            const auto eit = entries_.find(id);
            if (eit == entries_.end()) {
                continue;
            }
            const Dsv41KvRecordMeta &m = eit->second.blob->meta;
            if (m.tenant_key != tenant_key || m.positions > max_positions) {
                continue;
            }
            if (!(m.format == format)) {
                counts_.format_mismatch += 1u;
                continue;
            }
            hits.push_back({m.id, m.positions, m.ids_hash, m.payload_bytes});
            if (hits.size() >= dsv41_kv_share_max_hits) {
                break;
            }
        }
    }
    std::sort(hits.begin(), hits.end(),
              [](const Dsv41KvFindHit &a, const Dsv41KvFindHit &b) { return a.positions > b.positions; });
    if (!hits.empty()) {
        counts_.find_hits += 1u;
    }
    return hits;
}

std::shared_ptr<const Dsv41KvBlob> Dsv41KvShareStore::get(uint64_t id, uint64_t tenant_key,
                                                          const Dsv41KvFormatSig &format, bool *format_mismatch) {
    if (format_mismatch != nullptr) {
        *format_mismatch = false;
    }
    const std::lock_guard lock(mutex_);
    counts_.get_reqs += 1u;
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        return nullptr;
    }
    const Dsv41KvRecordMeta &m = it->second.blob->meta;
    if (m.tenant_key != tenant_key) {
        return nullptr;
    }
    if (!(m.format == format)) {
        counts_.format_mismatch += 1u;
        if (format_mismatch != nullptr) {
            *format_mismatch = true;
        }
        return nullptr;
    }
    lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    counts_.get_hits += 1u;
    counts_.get_bytes += it->second.blob->bytes.size();
    return it->second.blob;
}

Dsv41KvPingInfo Dsv41KvShareStore::info() const {
    const std::lock_guard lock(mutex_);
    return {entries_.size(), held_bytes_, max_bytes_};
}

Dsv41KvShareCounts Dsv41KvShareStore::snapshot_counts(bool reset) {
    const std::lock_guard lock(mutex_);
    Dsv41KvShareCounts out = counts_;
    if (reset) {
        counts_ = {};
    }
    return out;
}

Dsv41KvShareServer::Dsv41KvShareServer(const sockaddr_in &bind_addr, std::vector<unsigned char> secret,
                                       std::shared_ptr<Dsv41KvShareStore> store, uint32_t max_connections,
                                       Dsv41KvTimeouts timeouts)
    : secret_(std::move(secret)), store_(std::move(store)), max_connections_(std::max(1u, max_connections)),
      timeouts_(timeouts) {
    if (secret_.size() < 32u) {
        throw std::invalid_argument("dsv41 kv share: secret must be at least 32 bytes");
    }
    if (!store_) {
        throw std::invalid_argument("dsv41 kv share: store must not be null");
    }
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        throw std::runtime_error("dsv41 kv share: socket() failed");
    }
    const int one = 1;
    (void)setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr = bind_addr;
    if (bind(listen_fd_, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0) {
        const int err = errno;
        close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("dsv41 kv share: bind(" + dsv41_kv_format_addr(bind_addr) +
                                 ") failed: " + std::strerror(err));
    }
    socklen_t len = sizeof(bound_addr_);
    if (getsockname(listen_fd_, reinterpret_cast<sockaddr *>(&bound_addr_), &len) != 0) {
        close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("dsv41 kv share: getsockname() failed");
    }
    bound_port_ = ntohs(bound_addr_.sin_port);
    if (listen(listen_fd_, int(std::min<uint32_t>(max_connections_, 128u))) != 0) {
        close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("dsv41 kv share: listen() failed");
    }
    accept_thread_ = std::thread(&Dsv41KvShareServer::accept_loop, this);
}

Dsv41KvShareServer::~Dsv41KvShareServer() {
    stop();
}

void Dsv41KvShareServer::stop() {
    if (stop_.exchange(true)) {
        return;
    }
    if (listen_fd_ >= 0) {
        shutdown(listen_fd_, SHUT_RDWR);
        close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    std::unique_lock lock(conn_mutex_);
    conn_cv_.wait(lock, [&] { return active_conns_ == 0u; });
}

Dsv41KvShareCounts Dsv41KvShareServer::server_counts(bool reset) {
    Dsv41KvShareCounts out = store_->snapshot_counts(reset);
    const std::lock_guard lock(count_mutex_);
    out.handshakes += counts_.handshakes;
    out.auth_failed += counts_.auth_failed;
    out.put_reqs += counts_.put_reqs;
    out.put_stored += counts_.put_stored;
    if (reset) {
        counts_ = {};
    }
    return out;
}

void Dsv41KvShareServer::accept_loop() {
    while (!stop_.load()) {
        pollfd pfd{listen_fd_, POLLIN, 0};
        const int ready = poll(&pfd, 1, 50);
        if (ready <= 0) {
            continue;
        }
        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        const int fd = accept(listen_fd_, reinterpret_cast<sockaddr *>(&peer), &plen);
        if (fd < 0) {
            continue;
        }
        {
            const std::lock_guard lock(conn_mutex_);
            if (active_conns_ >= max_connections_) {
                close(fd);
                continue;
            }
            active_conns_ += 1u;
        }
        std::thread([this, fd] {
            handle_client(fd);
            close(fd);
            const std::lock_guard lock(conn_mutex_);
            active_conns_ -= 1u;
            if (active_conns_ == 0u) {
                conn_cv_.notify_all();
            }
        }).detach();
    }
}

void Dsv41KvShareServer::handle_client(int fd) {
    const int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    const uint32_t io_ms = std::max({timeouts_.find_ms, timeouts_.get_ms, timeouts_.put_ms, 500u});
    set_socket_timeouts(fd, io_ms, io_ms);
    if (!server_handshake(fd, secret_)) {
        const std::lock_guard lock(count_mutex_);
        counts_.auth_failed += 1u;
        return;
    }
    {
        const std::lock_guard lock(count_mutex_);
        counts_.handshakes += 1u;
    }
    uint16_t kind = 0;
    std::vector<uint8_t> body;
    while (!stop_.load()) {
        // Wait for the next keep-alive request with short poll intervals so stop() exits promptly.
        uint32_t waited_ms = 0;
        bool ready = false;
        while (!stop_.load() && waited_ms < kv_server_idle_ms) {
            pollfd pfd{fd, POLLIN, 0};
            const int pr = poll(&pfd, 1, 100);
            if (pr > 0) {
                if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0) {
                    return;
                }
                ready = true;
                break;
            }
            if (pr < 0 && errno != EINTR) {
                return;
            }
            waited_ms += 100u;
        }
        if (!ready || stop_.load()) {
            return;
        }
        // Control header is always framed; for PUT_REQ we read the metadata frame and then stream the raw payload.
        if (!recv_frame(fd, kind, body, kv_max_control_bytes)) {
            return;
        }
        if (kind == kv_ping_req) {
            const Dsv41KvPingInfo inf = store_->info();
            uint8_t rsp[24];
            put_u64(rsp + 0, inf.records);
            put_u64(rsp + 8, inf.held_bytes);
            put_u64(rsp + 16, inf.max_bytes);
            if (!send_frame(fd, kv_ping_rsp, rsp, sizeof(rsp))) {
                return;
            }
        } else if (kind == kv_find_req) {
            if (body.size() < 16u + kv_format_bytes + 4u) {
                return;
            }
            const uint64_t tenant_key = get_u64(body.data() + 0);
            const uint64_t max_pos = get_u64(body.data() + 8);
            const Dsv41KvFormatSig fmt = decode_format(body.data() + 16);
            const uint32_t n_blocks = get_u32(body.data() + 16 + kv_format_bytes);
            if (n_blocks > dsv41_kv_share_max_blocks ||
                body.size() != 16u + kv_format_bytes + 4u + size_t(n_blocks) * 8u) {
                return;
            }
            std::vector<uint64_t> blocks(n_blocks);
            for (uint32_t i = 0; i < n_blocks; ++i) {
                blocks[i] = get_u64(body.data() + 16u + kv_format_bytes + 4u + size_t(i) * 8u);
            }
            const std::vector<Dsv41KvFindHit> hits = store_->find(tenant_key, fmt, blocks, max_pos);
            std::vector<uint8_t> rsp(4u + hits.size() * 32u);
            put_u32(rsp.data(), uint32_t(hits.size()));
            for (size_t i = 0; i < hits.size(); ++i) {
                uint8_t *at = rsp.data() + 4u + i * 32u;
                put_u64(at + 0, hits[i].id);
                put_u64(at + 8, hits[i].positions);
                put_u64(at + 16, hits[i].ids_hash);
                put_u64(at + 24, hits[i].payload_bytes);
            }
            if (!send_frame(fd, kv_find_rsp, rsp.data(), rsp.size())) {
                return;
            }
        } else if (kind == kv_get_req) {
            if (body.size() != 16u + kv_format_bytes) {
                return;
            }
            const uint64_t id = get_u64(body.data() + 0);
            const uint64_t tenant_key = get_u64(body.data() + 8);
            const Dsv41KvFormatSig fmt = decode_format(body.data() + 16);
            bool mismatch = false;
            // Holds an immutable shared_ptr for the entire duration of the send: immune to concurrent eviction.
            const std::shared_ptr<const Dsv41KvBlob> blob = store_->get(id, tenant_key, fmt, &mismatch);
            uint8_t rsp[4u + kv_meta_wire_bytes] = {};
            if (!blob) {
                put_u32(rsp, mismatch ? kv_get_format_mismatch : kv_get_not_found);
                if (!send_frame(fd, kv_get_rsp, rsp, sizeof(rsp))) {
                    return;
                }
            } else {
                put_u32(rsp, kv_get_ok);
                encode_meta(rsp + 4u, blob->meta);
                if (!send_frame(fd, kv_get_rsp, rsp, sizeof(rsp))) {
                    return;
                }
                if (!send_all(fd, blob->bytes.data(), blob->bytes.size())) {
                    return;
                }
            }
        } else if (kind == kv_put_req) {
            if (body.size() != kv_meta_wire_bytes) {
                return;
            }
            {
                const std::lock_guard lock(count_mutex_);
                counts_.put_reqs += 1u;
            }
            const Dsv41KvRecordMeta meta = decode_meta(body.data());
            uint8_t rsp[12] = {};
            if (meta.payload_bytes == 0u || meta.payload_bytes > store_->max_record_bytes()) {
                put_u32(rsp + 0, kv_put_rejected_size);
                put_u64(rsp + 4, 0u);
                (void)send_frame(fd, kv_put_rsp, rsp, sizeof(rsp));
                return;
            }
            std::vector<uint8_t> payload(meta.payload_bytes);
            if (!recv_all(fd, payload.data(), payload.size())) {
                return;
            }
            const uint32_t got_crc = dsv41_crc32c(0u, payload.data(), payload.size());
            if (got_crc != meta.payload_crc32c) {
                put_u32(rsp + 0, kv_put_bad_crc);
                put_u64(rsp + 4, 0u);
                (void)send_frame(fd, kv_put_rsp, rsp, sizeof(rsp));
                return;
            }
            auto blob = std::make_shared<Dsv41KvBlob>();
            blob->meta = meta;
            blob->bytes = std::move(payload);
            const uint64_t assigned = store_->put(std::move(blob));
            if (assigned == 0u) {
                put_u32(rsp + 0, kv_put_rejected_size);
                put_u64(rsp + 4, 0u);
            } else {
                const std::lock_guard lock(count_mutex_);
                counts_.put_stored += 1u;
                put_u32(rsp + 0, kv_put_stored);
                put_u64(rsp + 4, assigned);
            }
            if (!send_frame(fd, kv_put_rsp, rsp, sizeof(rsp))) {
                return;
            }
        } else {
            return;
        }
    }
}

Dsv41KvShareClient::Dsv41KvShareClient(std::vector<sockaddr_in> read_peers, std::vector<sockaddr_in> put_peers,
                                       std::vector<unsigned char> secret, Dsv41KvTimeouts timeouts,
                                       uint64_t put_queue_bytes)
    : read_peers_(std::move(read_peers)), put_peers_(std::move(put_peers)), secret_(std::move(secret)),
      timeouts_(timeouts), put_queue_cap_(put_queue_bytes) {
    if (secret_.size() < 32u) {
        throw std::invalid_argument("dsv41 kv share: secret must be at least 32 bytes");
    }
    if (!put_peers_.empty()) {
        put_thread_ = std::thread(&Dsv41KvShareClient::put_loop, this);
    }
}

Dsv41KvShareClient::~Dsv41KvShareClient() {
    stop();
}

void Dsv41KvShareClient::stop() {
    {
        const std::lock_guard lock(put_mutex_);
        if (!stop_put_) {
            stop_put_ = true;
        }
    }
    put_cv_.notify_all();
    if (put_thread_.joinable()) {
        put_thread_.join();
    }
    close_pool();
}

int Dsv41KvShareClient::borrow_conn(const sockaddr_in &peer, uint32_t io_ms, bool &from_pool) const {
    const uint64_t key = peer_pool_key(peer);
    {
        const std::lock_guard lock(pool_mutex_);
        const auto it = conn_pool_.find(key);
        if (it != conn_pool_.end() && !it->second.empty()) {
            const int fd = it->second.back();
            it->second.pop_back();
            set_socket_timeouts(fd, io_ms, io_ms);
            from_pool = true;
            return fd;
        }
    }
    from_pool = false;
    return connect_authed(peer, secret_, timeouts_.connect_ms, io_ms);
}

void Dsv41KvShareClient::return_conn(const sockaddr_in &peer, int fd) const {
    if (fd < 0) {
        return;
    }
    const uint64_t key = peer_pool_key(peer);
    const std::lock_guard lock(pool_mutex_);
    if (pool_closed_) {
        close(fd);
        return;
    }
    std::vector<int> &fds = conn_pool_[key];
    if (fds.size() >= kv_pool_max_per_peer) {
        close(fd);
        return;
    }
    fds.push_back(fd);
}

void Dsv41KvShareClient::close_pool() {
    const std::lock_guard lock(pool_mutex_);
    pool_closed_ = true;
    for (auto &[key, fds] : conn_pool_) {
        for (const int fd : fds) {
            close(fd);
        }
    }
    conn_pool_.clear();
}

std::optional<Dsv41KvPingInfo> Dsv41KvShareClient::ping(const sockaddr_in &peer) const {
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool from_pool = false;
        const int fd = borrow_conn(peer, timeouts_.find_ms, from_pool);
        if (fd < 0) {
            return std::nullopt;
        }
        uint16_t kind = 0;
        std::vector<uint8_t> body;
        const bool ok = send_frame(fd, kv_ping_req, nullptr, 0u) && recv_frame(fd, kind, body, 64u) &&
                        kind == kv_ping_rsp && body.size() == 24u;
        if (ok) {
            return_conn(peer, fd);
            return Dsv41KvPingInfo{get_u64(body.data() + 0), get_u64(body.data() + 8), get_u64(body.data() + 16)};
        }
        close(fd);
        if (!from_pool) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

std::vector<Dsv41KvFindHit> Dsv41KvShareClient::find_one(const sockaddr_in &peer, uint64_t tenant_key,
                                                         const Dsv41KvFormatSig &format,
                                                         const std::vector<uint64_t> &blocks,
                                                         uint64_t max_positions) const {
    if (blocks.empty() || blocks.size() > dsv41_kv_share_max_blocks) {
        return {};
    }
    std::vector<uint8_t> req(16u + kv_format_bytes + 4u + blocks.size() * 8u);
    put_u64(req.data() + 0, tenant_key);
    put_u64(req.data() + 8, max_positions);
    encode_format(req.data() + 16, format);
    put_u32(req.data() + 16u + kv_format_bytes, uint32_t(blocks.size()));
    for (size_t i = 0; i < blocks.size(); ++i) {
        put_u64(req.data() + 16u + kv_format_bytes + 4u + i * 8u, blocks[i]);
    }
    uint16_t kind = 0;
    std::vector<uint8_t> rsp;
    bool ok = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool from_pool = false;
        const int fd = borrow_conn(peer, timeouts_.find_ms, from_pool);
        if (fd < 0) {
            break;
        }
        ok = send_frame(fd, kv_find_req, req.data(), req.size()) &&
             recv_frame(fd, kind, rsp, kv_max_control_bytes) && kind == kv_find_rsp && rsp.size() >= 4u;
        if (ok) {
            return_conn(peer, fd);
            break;
        }
        close(fd);
        if (!from_pool) {
            break;
        }
    }
    if (!ok) {
        const std::lock_guard lock(count_mutex_);
        counts_.client_errors += 1u;
        return {};
    }
    const uint32_t n = get_u32(rsp.data());
    if (n > dsv41_kv_share_max_hits || rsp.size() != 4u + size_t(n) * 32u) {
        const std::lock_guard lock(count_mutex_);
        counts_.client_errors += 1u;
        return {};
    }
    std::vector<Dsv41KvFindHit> hits;
    hits.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t *at = rsp.data() + 4u + size_t(i) * 32u;
        hits.push_back({get_u64(at + 0), get_u64(at + 8), get_u64(at + 16), get_u64(at + 24)});
    }
    return hits;
}

std::optional<Dsv41KvBlob> Dsv41KvShareClient::get_one(const sockaddr_in &peer, uint64_t id, uint64_t tenant_key,
                                                       const Dsv41KvFormatSig &format) const {
    uint8_t req[16u + kv_format_bytes];
    put_u64(req + 0, id);
    put_u64(req + 8, tenant_key);
    encode_format(req + 16, format);
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool from_pool = false;
        const int fd = borrow_conn(peer, timeouts_.get_ms, from_pool);
        if (fd < 0) {
            const std::lock_guard lock(count_mutex_);
            counts_.client_errors += 1u;
            return std::nullopt;
        }
        uint16_t kind = 0;
        std::vector<uint8_t> rsp;
        if (!send_frame(fd, kv_get_req, req, sizeof(req)) || !recv_frame(fd, kind, rsp, 256u) || kind != kv_get_rsp ||
            rsp.size() != 4u + kv_meta_wire_bytes) {
            close(fd);
            if (from_pool) {
                continue;
            }
            const std::lock_guard lock(count_mutex_);
            counts_.client_errors += 1u;
            return std::nullopt;
        }
        const uint32_t status = get_u32(rsp.data());
        if (status != kv_get_ok) {
            return_conn(peer, fd);
            if (status == kv_get_format_mismatch) {
                const std::lock_guard lock(count_mutex_);
                counts_.format_mismatch += 1u;
            }
            return std::nullopt;
        }
        const Dsv41KvRecordMeta meta = decode_meta(rsp.data() + 4u);
        if (meta.tenant_key != tenant_key || !(meta.format == format) || meta.payload_bytes == 0u ||
            meta.payload_bytes > dsv41_kv_share_default_max_record) {
            close(fd);
            const std::lock_guard lock(count_mutex_);
            counts_.client_errors += 1u;
            return std::nullopt;
        }
        std::vector<uint8_t> bytes(meta.payload_bytes);
        const bool read_ok = recv_all(fd, bytes.data(), bytes.size());
        if (!read_ok) {
            close(fd);
            const std::lock_guard lock(count_mutex_);
            counts_.client_errors += 1u;
            return std::nullopt;
        }
        return_conn(peer, fd);
        const uint32_t got_crc = dsv41_crc32c(0u, bytes.data(), bytes.size());
        if (got_crc != meta.payload_crc32c) {
            const std::lock_guard lock(count_mutex_);
            counts_.bad_crc += 1u;
            return std::nullopt;
        }
        return Dsv41KvBlob{meta, std::move(bytes)};
    }
    return std::nullopt;
}

uint64_t Dsv41KvShareClient::put_one(const sockaddr_in &peer, const Dsv41KvBlob &blob) const {
    if (blob.bytes.empty() || blob.meta.payload_bytes != blob.bytes.size()) {
        return 0u;
    }
    Dsv41KvRecordMeta meta = blob.meta;
    if (meta.payload_crc32c == 0u) {
        meta.payload_crc32c = dsv41_crc32c(0u, blob.bytes.data(), blob.bytes.size());
    }
    uint8_t req[kv_meta_wire_bytes];
    encode_meta(req, meta);
    uint16_t kind = 0;
    std::vector<uint8_t> rsp;
    bool ok = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool from_pool = false;
        const int fd = borrow_conn(peer, timeouts_.put_ms, from_pool);
        if (fd < 0) {
            break;
        }
        ok = send_frame(fd, kv_put_req, req, sizeof(req)) &&
             send_all(fd, blob.bytes.data(), blob.bytes.size()) &&
             recv_frame(fd, kind, rsp, 64u) && kind == kv_put_rsp && rsp.size() == 12u;
        if (ok) {
            return_conn(peer, fd);
            break;
        }
        close(fd);
        if (!from_pool) {
            break;
        }
    }
    if (!ok || get_u32(rsp.data()) != kv_put_stored) {
        const std::lock_guard lock(count_mutex_);
        counts_.put_failed += 1u;
        return 0u;
    }
    const std::lock_guard lock(count_mutex_);
    counts_.put_sent += 1u;
    return get_u64(rsp.data() + 4u);
}

std::vector<Dsv41KvPeerCandidate> Dsv41KvShareClient::find_candidates(
    uint64_t tenant_key, const Dsv41KvFormatSig &format, const std::vector<uint64_t> &blocks,
    const std::function<uint64_t(uint64_t)> &ids_hash_of, uint64_t min_positions, uint64_t max_positions) {
    std::vector<Dsv41KvPeerCandidate> candidates;
    if (read_peers_.empty() || blocks.empty()) {
        return candidates;
    }
    {
        const std::lock_guard lock(count_mutex_);
        counts_.client_queries += 1u;
    }
    if (read_peers_.size() == 1u) {
        for (const Dsv41KvFindHit &h : find_one(read_peers_[0], tenant_key, format, blocks, max_positions)) {
            if (h.positions > min_positions && h.positions <= max_positions && ids_hash_of(h.positions) == h.ids_hash) {
                candidates.push_back({0u, h});
            }
        }
    } else {
        std::vector<std::future<std::vector<Dsv41KvFindHit>>> futs;
        futs.reserve(read_peers_.size());
        for (size_t i = 0; i < read_peers_.size(); ++i) {
            futs.push_back(std::async(std::launch::async, [&, i] {
                return find_one(read_peers_[i], tenant_key, format, blocks, max_positions);
            }));
        }
        for (size_t i = 0; i < futs.size(); ++i) {
            for (const Dsv41KvFindHit &h : futs[i].get()) {
                if (h.positions > min_positions && h.positions <= max_positions &&
                    ids_hash_of(h.positions) == h.ids_hash) {
                    candidates.push_back({i, h});
                }
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Dsv41KvPeerCandidate &a, const Dsv41KvPeerCandidate &b) {
                  return a.hit.positions > b.hit.positions;
              });
    return candidates;
}

std::optional<Dsv41KvBlob> Dsv41KvShareClient::get_candidates(const std::vector<Dsv41KvPeerCandidate> &candidates,
                                                              uint64_t tenant_key, const Dsv41KvFormatSig &format) {
    const auto t0 = std::chrono::steady_clock::now();
    for (const Dsv41KvPeerCandidate &c : candidates) {
        if (c.peer_idx >= read_peers_.size()) {
            continue;
        }
        std::optional<Dsv41KvBlob> got = get_one(read_peers_[c.peer_idx], c.hit.id, tenant_key, format);
        if (got && got->meta.positions == c.hit.positions && got->meta.ids_hash == c.hit.ids_hash) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const std::lock_guard lock(count_mutex_);
            counts_.client_hits += 1u;
            counts_.client_fetched_bytes += got->bytes.size();
            counts_.fetch_ms.push_back(ms);
            return got;
        }
    }
    return std::nullopt;
}

std::optional<Dsv41KvBlob> Dsv41KvShareClient::find_and_get(uint64_t tenant_key, const Dsv41KvFormatSig &format,
                                                            const std::vector<uint64_t> &blocks,
                                                            const std::function<uint64_t(uint64_t)> &ids_hash_of,
                                                            uint64_t min_positions, uint64_t max_positions) {
    const std::vector<Dsv41KvPeerCandidate> candidates =
        find_candidates(tenant_key, format, blocks, ids_hash_of, min_positions, max_positions);
    return get_candidates(candidates, tenant_key, format);
}

void Dsv41KvShareClient::enqueue_put(std::shared_ptr<const Dsv41KvBlob> blob) {
    if (put_peers_.empty() || !blob || blob->bytes.empty()) {
        return;
    }
    const uint64_t sz = blob->bytes.size();
    const std::lock_guard lock(put_mutex_);
    if (stop_put_ || put_queued_bytes_ + sz > put_queue_cap_) {
        const std::lock_guard clock(count_mutex_);
        counts_.put_dropped += 1u;
        return;
    }
    put_queued_bytes_ += sz;
    put_queue_.push_back(std::move(blob));
    put_cv_.notify_one();
}

bool Dsv41KvShareClient::wait_put_idle(uint32_t wait_ms) {
    std::unique_lock lock(put_mutex_);
    return put_idle_cv_.wait_for(lock, std::chrono::milliseconds(wait_ms),
                                 [&] { return put_queue_.empty() && !put_busy_; });
}

void Dsv41KvShareClient::put_loop() {
    while (true) {
        std::shared_ptr<const Dsv41KvBlob> blob;
        {
            std::unique_lock lock(put_mutex_);
            put_cv_.wait(lock, [&] { return stop_put_ || !put_queue_.empty(); });
            if (stop_put_ && put_queue_.empty()) {
                return;
            }
            blob = std::move(put_queue_.front());
            put_queue_.pop_front();
            put_queued_bytes_ = put_queued_bytes_ >= blob->bytes.size() ? put_queued_bytes_ - blob->bytes.size() : 0u;
            put_busy_ = true;
        }
        for (const sockaddr_in &peer : put_peers_) {
            (void)put_one(peer, *blob);
        }
        {
            const std::lock_guard lock(put_mutex_);
            put_busy_ = false;
            if (put_queue_.empty()) {
                put_idle_cv_.notify_all();
            }
        }
    }
}

Dsv41KvShareCounts Dsv41KvShareClient::client_counts(bool reset) {
    const std::lock_guard lock(count_mutex_);
    Dsv41KvShareCounts out = counts_;
    if (reset) {
        counts_ = {};
    }
    return out;
}

int dsv41_kv_serve_main(int argc, char **argv) {
    std::string listen_str, secret_path, bytes_str, max_rec_str;
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) {
            listen_str.clear();
            break;
        }
        const std::string key = argv[i];
        const std::string val = argv[i + 1];
        if (key == "--listen") {
            listen_str = val;
        } else if (key == "--secret") {
            secret_path = val;
        } else if (key == "--bytes") {
            bytes_str = val;
        } else if (key == "--max-record-bytes") {
            max_rec_str = val;
        } else {
            listen_str.clear();
            break;
        }
    }
    uint64_t cap_bytes = 0, max_rec_bytes = dsv41_kv_share_default_max_record;
    if (listen_str.empty() || secret_path.empty() || !parse_u64(bytes_str, cap_bytes) || cap_bytes == 0u ||
        (!max_rec_str.empty() && (!parse_u64(max_rec_str, max_rec_bytes) || max_rec_bytes == 0u))) {
        std::fprintf(stderr,
                     "usage: tt-lab dsv41-kv-serve --listen HOST:PORT --secret FILE --bytes N [--max-record-bytes N]\n"
                     "  Standalone host-RAM KV snapshot cache server. Stores opaque immutable KV blobs keyed by\n"
                     "  tenant, block hash, ids hash, and format signature; authenticates peers with HMAC-SHA-256.\n");
        return 2;
    }
    try {
        const sockaddr_in addr = dsv41_kv_parse_addr(listen_str);
        const std::vector<unsigned char> secret = dsv41_kv_read_secret(secret_path);
        auto store = std::make_shared<Dsv41KvShareStore>(cap_bytes, max_rec_bytes);
        Dsv41KvShareServer server(addr, secret, store);
        kv_serve_stop = 0;
        std::signal(SIGINT, kv_serve_signal);
        std::signal(SIGTERM, kv_serve_signal);
        std::printf("dsv41-kv-serve: listening on %s, cap %llu B, max_record %llu B\n",
                    dsv41_kv_format_addr(server.bound_addr()).c_str(), (unsigned long long)cap_bytes,
                    (unsigned long long)max_rec_bytes);
        std::fflush(stdout);
        auto last_report = std::chrono::steady_clock::now();
        while (kv_serve_stop == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - last_report).count() >= 60.0) {
                const Dsv41KvPingInfo inf = store->info();
                const Dsv41KvShareCounts c = server.server_counts(true);
                std::printf("dsv41-kv-serve: %llu records, %llu / %llu B; find %llu (%llu hits), get %llu (%llu hits, "
                            "%llu B), put %llu (%llu stored), evicted %llu, auth_failed %llu, format_mismatch %llu, "
                            "bad_crc %llu\n",
                            (unsigned long long)inf.records, (unsigned long long)inf.held_bytes,
                            (unsigned long long)inf.max_bytes, (unsigned long long)c.find_reqs,
                            (unsigned long long)c.find_hits, (unsigned long long)c.get_reqs,
                            (unsigned long long)c.get_hits, (unsigned long long)c.get_bytes,
                            (unsigned long long)c.put_reqs, (unsigned long long)c.put_stored,
                            (unsigned long long)c.evicted, (unsigned long long)c.auth_failed,
                            (unsigned long long)c.format_mismatch, (unsigned long long)c.bad_crc);
                std::fflush(stdout);
                last_report = now;
            }
        }
        server.stop();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

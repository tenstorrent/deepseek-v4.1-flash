// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Model-agnostic host-RAM KV snapshot sharing across prefill servers (and an optional standalone CPU KV server).
//
// Each published session state is stored as an immutable ref-counted byte blob (std::shared_ptr<const Dsv41KvBlob>)
// containing an opaque serialized payload (e.g., Dsv41PfSsdPayload: Dsv41UserState + engine sidecar bytes) stamped with:
//   - tenant_key (64-bit tenant isolation key; cross-tenant lookups never match),
//   - last_block (64-bit chained block hash of the final whole token block) and positions,
//   - ids_hash (64-bit hash of the exact token IDs[0..positions]),
//   - format (Dsv41KvFormatSig: floor, grain, least, handoff_version, engine_version; mismatches are clean misses),
//   - payload_crc32c (CRC-32C over the opaque payload bytes, verified on PUT and GET).
//
// Because every stored blob is immutable once published, network sender threads never race with the prefill main
// thread updating or evicting local sessions. Connections use plain TCP with mutual HMAC-SHA-256 challenge/response
// authentication under a shared secret (32+ bytes), identical to dsv41_handoff.h.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <netinet/in.h>

inline constexpr uint32_t dsv41_kv_share_magic = 0x4853564bu; // "KVSH" little-endian
inline constexpr uint16_t dsv41_kv_share_version = 1u;
inline constexpr size_t dsv41_kv_share_max_blocks = 32768u;
inline constexpr size_t dsv41_kv_share_max_hits = 16u;
inline constexpr uint64_t dsv41_kv_share_default_max_record = 2ull << 30; // 2 GiB
inline constexpr uint64_t dsv41_kv_share_default_put_queue = 4ull << 30;  // 4 GiB

// Compatibility signature stamped on every shared KV blob. Peers only match records with an identical signature,
// ensuring changes to prefill alignment, hand-off version, or engine sidecar format degrade cleanly to cache misses.
struct Dsv41KvFormatSig {
    uint32_t floor = 0;
    uint32_t grain = 0;
    uint32_t least = 0;
    uint32_t handoff_version = 0;
    uint32_t engine_version = 1;
    uint32_t reserved = 0;

    bool operator==(const Dsv41KvFormatSig &other) const = default;
};

struct Dsv41KvRecordMeta {
    uint64_t id = 0;
    uint64_t tenant_key = 0;
    uint64_t ids_hash = 0;
    uint64_t last_block = 0;
    uint64_t positions = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc32c = 0;
    Dsv41KvFormatSig format = {};
};

struct Dsv41KvBlob {
    Dsv41KvRecordMeta meta = {};
    std::vector<uint8_t> bytes = {};
};

struct Dsv41KvFindHit {
    uint64_t id = 0;
    uint64_t positions = 0;
    uint64_t ids_hash = 0;
    uint64_t payload_bytes = 0;
};

struct Dsv41KvPingInfo {
    uint64_t records = 0;
    uint64_t held_bytes = 0;
    uint64_t max_bytes = 0;
};

struct Dsv41KvShareCounts {
    uint64_t published = 0;
    uint64_t deduplicated = 0;
    uint64_t evicted = 0;
    uint64_t rejected_size = 0;
    uint64_t find_reqs = 0;
    uint64_t find_hits = 0;
    uint64_t get_reqs = 0;
    uint64_t get_hits = 0;
    uint64_t get_bytes = 0;
    uint64_t put_reqs = 0;
    uint64_t put_stored = 0;
    uint64_t handshakes = 0;
    uint64_t auth_failed = 0;
    uint64_t format_mismatch = 0;
    uint64_t bad_crc = 0;
    uint64_t client_queries = 0;
    uint64_t client_hits = 0;
    uint64_t client_fetched_bytes = 0;
    uint64_t client_errors = 0;
    uint64_t put_sent = 0;
    uint64_t put_dropped = 0;
    uint64_t put_failed = 0;
    std::vector<double> fetch_ms = {};
};

struct Dsv41KvTimeouts {
    uint32_t connect_ms = 200;
    uint32_t find_ms = 100;
    uint32_t get_ms = 5000;
    uint32_t put_ms = 5000;
};

// Thread-safe LRU byte-capped store of immutable KV blobs.
class Dsv41KvShareStore {
  public:
    explicit Dsv41KvShareStore(uint64_t max_bytes, uint64_t max_record_bytes = dsv41_kv_share_default_max_record);

    // Stores an immutable blob (computes CRC-32C if meta.payload_crc32c == 0, else verifies it).
    // Returns assigned record id (non-zero), or 0 if rejected (empty, oversized, or bad CRC).
    uint64_t put(std::shared_ptr<const Dsv41KvBlob> blob);

    // Convenience overload: stamps payload_bytes and payload_crc32c on a moved byte vector.
    uint64_t put(Dsv41KvRecordMeta meta, std::vector<uint8_t> bytes);

    // Looks up candidate records matching tenant_key, format, and any hash in blocks (longest block first),
    // with positions <= max_positions. Returns up to dsv41_kv_share_max_hits sorted descending by positions.
    std::vector<Dsv41KvFindHit> find(uint64_t tenant_key, const Dsv41KvFormatSig &format,
                                     const std::vector<uint64_t> &blocks, uint64_t max_positions);

    // Returns the immutable blob for `id` if present and matching tenant_key and format, refreshing LRU.
    std::shared_ptr<const Dsv41KvBlob> get(uint64_t id, uint64_t tenant_key, const Dsv41KvFormatSig &format,
                                           bool *format_mismatch = nullptr);

    Dsv41KvPingInfo info() const;
    Dsv41KvShareCounts snapshot_counts(bool reset = false);
    uint64_t max_record_bytes() const {
        return max_record_bytes_;
    }

  private:
    struct Entry {
        std::shared_ptr<const Dsv41KvBlob> blob;
        std::list<uint64_t>::iterator lru_it;
    };

    void erase_locked(uint64_t id);

    mutable std::mutex mutex_;
    uint64_t max_bytes_ = 0;
    uint64_t max_record_bytes_ = 0;
    uint64_t held_bytes_ = 0;
    uint64_t next_id_ = 1;
    std::list<uint64_t> lru_; // front = most recently used, back = least recently used
    std::unordered_map<uint64_t, Entry> entries_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> by_block_;
    Dsv41KvShareCounts counts_ = {};
};

// Parses a "HOST:PORT" IPv4 endpoint (e.g. "127.0.0.1:18990" or "0.0.0.0:0"). Throws std::invalid_argument on error.
sockaddr_in dsv41_kv_parse_addr(const std::string &text);
std::vector<sockaddr_in> dsv41_kv_parse_addrs(const std::string &csv);

// Formats a sockaddr_in as "A.B.C.D:PORT".
std::string dsv41_kv_format_addr(const sockaddr_in &addr);

// Reads a shared secret file (at least 32 bytes). Throws std::invalid_argument on error.
std::vector<unsigned char> dsv41_kv_read_secret(const std::string &path);

// Splits a comma-separated list of "HOST:PORT" endpoints.
std::vector<sockaddr_in> dsv41_kv_parse_peers(const std::string &csv);

// Multi-threaded framed-TCP server exposing a Dsv41KvShareStore.
class Dsv41KvShareServer {
  public:
    Dsv41KvShareServer(const sockaddr_in &bind_addr, std::vector<unsigned char> secret,
                       std::shared_ptr<Dsv41KvShareStore> store, uint32_t max_connections = 64,
                       Dsv41KvTimeouts timeouts = {});
    ~Dsv41KvShareServer();

    Dsv41KvShareServer(const Dsv41KvShareServer &) = delete;
    Dsv41KvShareServer &operator=(const Dsv41KvShareServer &) = delete;

    // Actual bound port (useful when binding port 0 in tests).
    uint16_t port() const {
        return bound_port_;
    }
    sockaddr_in bound_addr() const {
        return bound_addr_;
    }
    void stop();
    Dsv41KvShareCounts server_counts(bool reset = false);

  private:
    void accept_loop();
    void handle_client(int fd);

    std::vector<unsigned char> secret_;
    std::shared_ptr<Dsv41KvShareStore> store_;
    uint32_t max_connections_ = 64;
    Dsv41KvTimeouts timeouts_ = {};
    int listen_fd_ = -1;
    sockaddr_in bound_addr_ = {};
    uint16_t bound_port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread accept_thread_;

    std::mutex conn_mutex_;
    std::condition_variable conn_cv_;
    uint32_t active_conns_ = 0;

    std::mutex count_mutex_;
    Dsv41KvShareCounts counts_ = {};
};

// A candidate match on a specific read peer, returned by find_candidates().
struct Dsv41KvPeerCandidate {
    size_t peer_idx = 0;
    Dsv41KvFindHit hit = {};
};

// Client for querying peer Dsv41KvShareServer instances and optionally async-PUTting snapshots to remote CPU stores.
class Dsv41KvShareClient {
  public:
    Dsv41KvShareClient(std::vector<sockaddr_in> read_peers, std::vector<sockaddr_in> put_peers,
                       std::vector<unsigned char> secret, Dsv41KvTimeouts timeouts = {},
                       uint64_t put_queue_bytes = dsv41_kv_share_default_put_queue);
    ~Dsv41KvShareClient();

    Dsv41KvShareClient(const Dsv41KvShareClient &) = delete;
    Dsv41KvShareClient &operator=(const Dsv41KvShareClient &) = delete;

    bool has_read_peers() const {
        return !read_peers_.empty();
    }
    bool has_put_peers() const {
        return !put_peers_.empty();
    }

    // Phase 1: queries all read_peers in parallel for matches > min_positions and <= max_positions whose ids_hash
    // equals ids_hash_of(positions), returned sorted by descending positions.
    std::vector<Dsv41KvPeerCandidate> find_candidates(uint64_t tenant_key, const Dsv41KvFormatSig &format,
                                                      const std::vector<uint64_t> &blocks,
                                                      const std::function<uint64_t(uint64_t)> &ids_hash_of,
                                                      uint64_t min_positions, uint64_t max_positions);

    // Phase 2: fetches the first still-live candidate in order (falling back to next best if evicted).
    std::optional<Dsv41KvBlob> get_candidates(const std::vector<Dsv41KvPeerCandidate> &candidates, uint64_t tenant_key,
                                              const Dsv41KvFormatSig &format);

    // Convenience: find_candidates followed by get_candidates.
    std::optional<Dsv41KvBlob> find_and_get(uint64_t tenant_key, const Dsv41KvFormatSig &format,
                                            const std::vector<uint64_t> &blocks,
                                            const std::function<uint64_t(uint64_t)> &ids_hash_of,
                                            uint64_t min_positions, uint64_t max_positions);

    // Direct single-peer operations (used by tests and standalone tooling).
    std::optional<Dsv41KvPingInfo> ping(const sockaddr_in &peer) const;
    std::vector<Dsv41KvFindHit> find_one(const sockaddr_in &peer, uint64_t tenant_key, const Dsv41KvFormatSig &format,
                                         const std::vector<uint64_t> &blocks, uint64_t max_positions) const;
    std::optional<Dsv41KvBlob> get_one(const sockaddr_in &peer, uint64_t id, uint64_t tenant_key,
                                       const Dsv41KvFormatSig &format) const;
    uint64_t put_one(const sockaddr_in &peer, const Dsv41KvBlob &blob) const;

    // Enqueues an immutable blob for asynchronous PUT to all configured put_peers (non-blocking; drops if queue full).
    void enqueue_put(std::shared_ptr<const Dsv41KvBlob> blob);

    // Waits until the async PUT queue has drained (used by tests).
    bool wait_put_idle(uint32_t wait_ms);

    void stop();
    Dsv41KvShareCounts client_counts(bool reset = false);

  private:
    int borrow_conn(const sockaddr_in &peer, uint32_t io_ms, bool &from_pool) const;
    void return_conn(const sockaddr_in &peer, int fd) const;
    void close_pool();
    void put_loop();

    std::vector<sockaddr_in> read_peers_;
    std::vector<sockaddr_in> put_peers_;
    std::vector<unsigned char> secret_;
    Dsv41KvTimeouts timeouts_ = {};
    uint64_t put_queue_cap_ = 0;

    std::mutex put_mutex_;
    std::condition_variable put_cv_;
    std::condition_variable put_idle_cv_;
    std::deque<std::shared_ptr<const Dsv41KvBlob>> put_queue_;
    uint64_t put_queued_bytes_ = 0;
    bool put_busy_ = false;
    bool stop_put_ = false;
    std::thread put_thread_;

    mutable std::mutex pool_mutex_;
    mutable std::unordered_map<uint64_t, std::vector<int>> conn_pool_;
    bool pool_closed_ = false;

    mutable std::mutex count_mutex_;
    mutable Dsv41KvShareCounts counts_ = {};
};

// Standalone CPU KV cache server entry point:
//   tt-lab dsv41-kv-serve --listen HOST:PORT --secret FILE --bytes N [--max-record-bytes N]
int dsv41_kv_serve_main(int argc, char **argv);

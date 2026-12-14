// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The hand-off of a user's state between two Galaxy hosts: a record that says what
// a state is, frames that carry it over a TCP connection, and the two ends as cores on buffers with a pump apart. A
// sender opens a connection a state, though the frames take several states a connection; a receiver closes a
// connection that holds no state hello_ms behind its last frame. A state is taken whole or not at all: the receiver
// reserves room for every part before a byte of it, lays each checked frame, and attaches only after the last. The
// receiver trusts nothing in a frame.
// A reply's form crosses as the three views it was compiled from and the SHA-256 of the sender's tables, never as
// tables: the receiving host compiles the views or finds the form in its own cache, and holds its tables to the hash.
//
// Plain TCP. HELLO's challenge and its HMAC-SHA-256 answer under a secret both ends were given say, at connect and
// at no time after it, that the peer holds the secret. Nothing here encrypts a byte or authenticates a frame after
// the answer: TLS or the network's isolation protects the stream, which carries tenants' keys and prompts. An answer
// binds neither both challenges nor an endpoint, so a process between two ends could relay their handshake: until
// cross-Galaxy transport is built, loopback and the ssh forward are the boundary.

#pragma once

#include "serve/dsv41_device.h"
#include "serve/dsv41_prefix.h"

#include <cstddef>
#include <cstdint>
#include <memory>

#include <netinet/in.h>
#include <sys/uio.h>

// CRC-32C (Castagnoli, reflected, as iSCSI's) of `size` bytes after the CRC `crc` of what precedes them; 0 first.
// By the CPU's instruction where it has one (SSE4.2; ARMv8's CRC on macOS), asked of the CPU at run time, else by a
// table. A test runs both paths against each other and against published values.
uint32_t dsv41_crc32c(uint32_t crc, const void *bytes, size_t size);
uint32_t dsv41_crc32c_by_table(uint32_t crc, const void *bytes, size_t size);
bool dsv41_crc32c_has_instruction();
// Only where dsv41_crc32c_has_instruction().
uint32_t dsv41_crc32c_by_instruction(uint32_t crc, const void *bytes, size_t size);

// HMAC-SHA-256 (RFC 2104) of a message under a key of any length.
void dsv41_hmac_sha256(const unsigned char *key, size_t key_bytes, const unsigned char *message, size_t bytes,
                       unsigned char mac[32]);

// The newest version a frame says. Version 3 is every frame's but a state with tail rows: HELLO, AUTH, the receiver's
// answers, RELEASE, and the OFFER, PARTs and END of a state with none, which a version-3 peer (no tail rows) takes as
// its own. A state with tail rows goes as version 4, its record with tail_rows and its lists with theirs; a
// version-3 receiver refuses its first frame by its version and closes. Both versions are taken from any peer.
inline constexpr uint16_t dsv41_handoff_version = 4;
inline constexpr uint16_t dsv41_handoff_base_version = 3;
inline constexpr size_t dsv41_handoff_header_bytes = 32;
inline constexpr size_t dsv41_handoff_record_bytes = 528;
// A version-3 record: the version-4 one without its last field, tail_rows.
inline constexpr size_t dsv41_handoff_record_v3_bytes = 524;
inline constexpr size_t dsv41_handoff_name_bytes = 16;
inline constexpr size_t dsv41_handoff_hello_bytes = 108;
// What the record's one layout holds. A device's own counts are its shape's.
inline constexpr size_t dsv41_handoff_sources = 4;
inline constexpr size_t dsv41_handoff_shards = 8;
// A sampling's views, in the order a record and a PART's name count them: the schema, the named tool, the tools.
inline constexpr size_t dsv41_handoff_views = 3;
// A state's tail rows (Dsv41HandoffRecord tail_rows): this many at most, each a row of the model's width in BF16.
inline constexpr size_t dsv41_handoff_tail_rows = 3;
inline constexpr size_t dsv41_handoff_tail_row_bytes = 10240;

// A frame: a header of 32 B, little-endian (magic "DS41", version u16, kind u16, the hand-off's nonce u64, the
// frame's number in its hand-off and direction u32, the payload's bytes u32, the payload's CRC-32C, the CRC-32C of
// the 28 B before it), then the payload. HELLO and AUTH carry nonce 0 and numbers 0 and 1; a sender's OFFER is its
// hand-off's frame 0, its PARTs follow and END is last; a receiver's GRANT or ABORT is frame 0 and its ACK frame 1.
// A sender's RELEASE is frame 0 of the nonce it asks of, and so is the receiver's FREED or ABORT of it.
enum class Dsv41HandoffKind : uint16_t {
    hello = 1, // Both: version u16, role u16, frame_bytes u32, the load's signature, the shape, a challenge.
    auth,      // Both: the HMAC of the peer's challenge, the answerer's role and its signature.
    offer,     // Sender: the record.
    grant,     // Receiver: the state's bytes as credit, u64. Room is reserved.
    part,      // Sender: a name of 16 B, then at most frame_bytes of the part.
    end,       // Sender: PART frames u32, the CRC-32C over their payload CRCs in order u32, their bytes u64.
    ack,       // Receiver: a Dsv41HandoffError u32. none: attached.
    abort,     // Receiver alone: a Dsv41HandoffError u32, the offer refused. Read once a nonce.
    release,   // Sender: nothing. Its use of the nonce's room has ended: the receiver says when the room is free.
    freed,     // Receiver: nothing. The nonce's room holds no state: the next offered under it is taken.
};

enum class Dsv41HandoffRole : uint16_t {
    sender = 1,
    receiver = 2,
};

// What a PART carries. A list of a kind is cut in units (a page, a ring, a pair; the ids are one), a unit in frames.
enum class Dsv41HandoffPartKind : uint8_t {
    main_kv = 1,  // A source's pages.
    index_k,      // A (source, shard)'s pages.
    window_ring,  // A layer's ring.
    drafter_ring, // One of the drafter's rings.
    pending_pair, // A source's pending pair.
    tail_rows,    // The state's tail rows (Dsv41HandoffRecord tail_rows), one list whatever their count.
    ids,          // The prompt's ids, 4 B each.
    views,        // One of the sampling's views, the name's `source` saying which: the request's bytes as written.
};

// What a device's state is made of, the device's word like Dsv41DeviceShape. Both ends' are equal or HELLO refuses.
struct Dsv41HandoffShape {
    uint32_t sources;          // Main KV sources, dsv41_handoff_sources at most.
    uint32_t shards;           // Index K shards a source, dsv41_handoff_shards at most.
    uint32_t layers;           // Window rings.
    uint32_t drafter_rings;    // The drafter's rings when a state brings them.
    uint32_t pairs;            // Sources with a pending pair, the first `pairs` of them.
    uint32_t page_bytes;       // A main KV page.
    uint32_t index_page_bytes; // An index K page.
    uint32_t ring_bytes;
    uint32_t pair_bytes;

    bool operator==(const Dsv41HandoffShape &) const = default;
};

enum class Dsv41HandoffRingLay : uint32_t {
    staging = 1, // As a prefill device's home chip holds them.
    decode,      // As a decode device's owner chip does.
};

// A delta's cached positions (Dsv41HandoffRecord cached) are whole dsv41_handoff_kept_align.
inline constexpr uint32_t dsv41_handoff_kept_align = 64;

// A state, as OFFER says it: one fixed layout of dsv41_handoff_record_bytes, no list whose length a peer gives.
struct Dsv41HandoffRecord {
    Dsv41PrefixKey key;                       // The tenant's.
    unsigned char ids_hash[32];               // SHA-256 of the prompt's ids as sent. offer() lays it.
    uint32_t positions;                       // The prompt's ids.
    uint32_t cached;                          // The leading positions the receiver holds already under `key`: not sent.
    uint64_t kv_bytes[dsv41_handoff_sources]; // A source's main KV bytes sent: its page list's filled count.
    uint64_t index_bytes[dsv41_handoff_sources][dsv41_handoff_shards]; // A (source, shard)'s index K bytes sent.
    uint32_t ring_layers;                                              // Of the first layers: the shape's at most.
    uint32_t drafter_rings;                                            // 0 or the shape's.
    Dsv41HandoffRingLay ring_lay;
    uint8_t pair_parity[dsv41_handoff_sources]; // 0 or 1, a source with a pending pair.
    // The grammar is not read: tables never cross. A sender's views are its caller's bytes. A receiver's are empty
    // until the attach, where they lie in the receiver's own room for that call alone.
    Dsv41Sampling sampling;
    uint32_t view_bytes[dsv41_handoff_views]; // A view's bytes sent. offer() lays them from the sampling's views.
    // SHA-256 of the tables the sender's reply is held to (Dsv41GrammarCache::Entry::tables_hash); zeros: to nothing.
    // A sampling that asks a form of every reply brings one.
    unsigned char grammar_hash[32];
    uint32_t parts; // PART frames. offer() lays it, and `bytes`.
    uint64_t bytes; // The parts' bytes, names apart: what GRANT gives as credit.
    // With `cached` over 0 the state is a delta: its lists hold what lies past the cached positions, and this is
    // what the receiver said of the state it goes onto when it attached that one. With `cached` 0 nothing reads it.
    unsigned char base_hash[32];
    // The rows of the image words of the prompt from the state's step's token on, in their order, that decode's
    // forced tail runs on (an image's row is no lookup): dsv41_handoff_tail_rows at most, dsv41_handoff_tail_row_bytes
    // each. A delta sends them whole, as it does the rings.
    uint32_t tail_rows;
};

// A PART frame: its 16 B name (kind, source, shard, 0; index u32; offset u32; 0 u32) and its bytes.
struct Dsv41HandoffPart {
    Dsv41HandoffPartKind kind;
    uint8_t source, shard;
    uint32_t index;  // The unit in its list: a page, a layer, a ring, a pair.
    uint32_t offset; // Of the frame's bytes in the unit.
    uint32_t bytes;
    uint32_t unit; // The unit in the state, 0 first. Not in the name.
};

// Where a state's frames stand. A state's PART frames are a function of its record, the shape and frame_bytes that
// both ends run: lists in the order of Dsv41HandoffPartKind, sources then shards, a unit after the other.
struct Dsv41HandoffCursor {
    uint32_t list = 0;
    uint32_t unit = 0;
    uint64_t done = 0; // Bytes of the list.
};

// The next PART frame of a state, or false after its last. The record passed dsv41_handoff_check, and none of the
// shape's four sizes is 0.
bool dsv41_handoff_next(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape, uint32_t frame_bytes,
                        Dsv41HandoffCursor &cursor, Dsv41HandoffPart &part);

struct Dsv41HandoffSize {
    uint64_t parts, units, bytes;
};
// A state's PART frames, units and bytes, without a walk. No list of the record is over 2^40 B, and none of the
// shape's four sizes is 0.
Dsv41HandoffSize dsv41_handoff_size(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape,
                                    uint32_t frame_bytes);

// Every bound, none with a default; a constructor refuses one it cannot keep by its name.
struct Dsv41HandoffLimits {
    size_t states;         // Hand-offs in flight a connection; on a sender, with the outcomes not yet taken.
    size_t positions;      // A prompt's ids.
    size_t views_bytes;    // A sampling's three views together.
    uint64_t state_bytes;  // A state's parts.
    size_t frame_bytes;    // A PART's bytes after its name. Both ends' are equal or HELLO refuses.
    size_t parts;          // A state's PART frames.
    uint64_t credit_bytes; // A receiver's: granted and neither attached nor abandoned. An offer past it: no_credit.
    uint32_t connect_ms;   // The pump's: a connect.
    // From a connection's start to the peer's answer checked. A receiver's too: from its last frame, the answer at
    // first, with no state in flight and no frame begun (idle_deadline).
    uint32_t hello_ms;
    uint32_t grant_ms; // A sender's: from OFFER written to GRANT or ABORT.
    // A frame begun and not whole. A receiver's too: a frame of its own laid and not written whole.
    uint32_t frame_ms;
    uint32_t ack_ms;  // A sender's: from END written to ACK.
    uint32_t idle_ms; // A receiver's: states in flight and no frame. A sender's: bytes to write and none taken.
};

// Every way a connection closes, an offer is refused and a state fails, by name. The value goes in ABORT and ACK.
enum class Dsv41HandoffError : uint32_t {
    none,
    // A frame that fails closes its connection: every state in flight on it fails by the same name.
    magic,
    header_crc,
    version,
    kind,   // A kind the end does not take, or does not take now.
    length, // A payload's bytes are not its kind's, or a PART's are over frame_bytes.
    payload_crc,
    nonce,  // A frame of a hand-off that is not in flight, or a HELLO's or an AUTH's nonce.
    number, // Not the hand-off's next frame.
    part,   // A PART that is not the next its record expects, by name or bytes, or an END before the last.
    end,    // END's count, bytes or CRC is not what arrived.
    ids_hash,
    grant,  // A GRANT for a state that waits for none, or of another credit.
    ack,    // An ACK for a state whose END is not written.
    reason, // An ABORT or an ACK with a value that names nothing, or an ABORT for a state past its grant.
    // HELLO.
    role,
    signature,
    shape,
    frame_bytes,
    auth, // The answer is wrong, or another frame came in its place.
    hello_deadline,
    grant_deadline,
    frame_deadline,
    ack_deadline,
    idle_deadline,
    peer_closed, // The socket ended or failed: the pump's word.
    // An offer refused. The connection stays.
    closed,      // offer() on a connection that is not open.
    zero_nonce,  // A nonce of 0.
    record,      // A field is out of its bounds or does not agree with the shape, or a form has no tables' hash.
    views_bytes, // The sampling's three views together are over the limit.
    units,       // offer()'s spans are not the record's units.
    states,      // As many hand-offs in flight as the limit.
    positions,   // Over the limit.
    state_bytes, // Over the limit.
    parts,       // Over the limit.
    no_credit,   // The receiver's credit is granted: offer again later.
    nonce_held,  // The nonce is in flight or attached: a state is never laid twice.
    no_room,     // The target has no room for the state.
    // A state refused at its attach.
    prefix_not_held, // The target does not hold the first `cached` ids under the key.
    grammar_hash,    // The target's tables for the views are not the sender's: its vocabulary, depths or compiler.
    grammar_full,    // The target's forms' cache has no entry or no room for the form: offer again later.
    not_attached,    // The target refused for a reason of its own.
};
inline constexpr size_t dsv41_handoff_errors = 42;
const char *dsv41_handoff_error_name(Dsv41HandoffError error);

struct Dsv41HandoffHeader {
    uint16_t version;
    Dsv41HandoffKind kind;
    uint64_t nonce;
    uint32_t number, length, payload_crc;
};
// Lays the 32 B, with the magic and the header's own CRC.
void dsv41_handoff_header_put(const Dsv41HandoffHeader &header, unsigned char wire[dsv41_handoff_header_bytes]);
// The header as written, or the first of magic and header_crc that fails: no other field is checked here.
[[nodiscard]] Dsv41HandoffError dsv41_handoff_header_get(const unsigned char wire[dsv41_handoff_header_bytes],
                                                         Dsv41HandoffHeader &header);

// The first bound `record` does not keep, or none: every field against the shape and the limits, parts and bytes
// against dsv41_handoff_size unless `sized` is false (a sender's record before offer() lays them). The views'
// bytes are read from view_bytes.
Dsv41HandoffError dsv41_handoff_check(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape,
                                      const Dsv41HandoffLimits &limits, bool sized);

// The record's wire form, little-endian. `get` is false on a flag's byte that is neither 0 nor 1, and leaves the
// sampling's views empty and its grammar null: the views' bytes come in PART frames.
// `version` 3: dsv41_handoff_record_v3_bytes, no tail_rows (put throws on a record with some; get says 0).
void dsv41_handoff_record_put(const Dsv41HandoffRecord &record, unsigned char wire[dsv41_handoff_record_bytes],
                              uint16_t version = dsv41_handoff_version);
[[nodiscard]] bool dsv41_handoff_record_get(const unsigned char wire[dsv41_handoff_record_bytes],
                                            Dsv41HandoffRecord &record, uint16_t version = dsv41_handoff_version);
// The version a state's OFFER, PARTs and END go as: 4 with tail rows, else 3; and its record's bytes.
constexpr uint16_t dsv41_handoff_version_of(const Dsv41HandoffRecord &record) {
    return record.tail_rows != 0u ? dsv41_handoff_version : dsv41_handoff_base_version;
}
constexpr size_t dsv41_handoff_record_bytes_of(uint16_t version) {
    return version == dsv41_handoff_base_version ? dsv41_handoff_record_v3_bytes : dsv41_handoff_record_bytes;
}

// Where a receiver puts a state: a device, or a test's fake. Its calls come from the thread that turns the receiver.
class Dsv41HandoffTarget {
  public:
    virtual ~Dsv41HandoffTarget() = default;
    // Room for every part of the record's state before a byte of it, as `handle`; or no_room; or nonce_held for a
    // nonce it holds reserved or attached; or prefix_not_held for a record with `cached` over 0 whose base it does
    // not hold. Any other refusal is told as no_room.
    [[nodiscard]] virtual Dsv41HandoffError reserve(uint64_t nonce, const Dsv41HandoffRecord &record,
                                                    uint32_t &handle) = 0;
    // A checked frame's bytes into their reserved place. Never the ids: attach brings them whole.
    virtual void lay(uint32_t handle, const Dsv41HandoffPart &part, const unsigned char *bytes) = 0;
    // Every part is laid and checked, and `ids` are the record's `positions` ids: the state is the target's, to
    // give a slot or to expire. A state with `cached` over 0 is refused prefix_not_held unless the target holds
    // ids[0..cached) under the record's key. The record's sampling holds its three views, in the receiver's room
    // until this call returns and wiped after it: the target keeps what it compiled from them, a place or a hash,
    // never a view. A record whose grammar_hash is not zeros is refused grammar_hash unless the tables the target
    // holds or compiles for the views have that SHA-256, and grammar_full where its forms' cache has no place for
    // them; with zeros the reply is held to nothing and nothing is compiled. Any other refusal is told as
    // not_attached, and after a refusal the receiver abandons the handle.
    [[nodiscard]] virtual Dsv41HandoffError attach(uint32_t handle, const Dsv41HandoffRecord &record,
                                                   const int32_t *ids) = 0;
    // The handle's room, wiped and given back.
    virtual void abandon(uint32_t handle) = 0;
    // Whether the room that expects `nonce` is free for the next state offered under it, asked for the sender
    // whose use of the room has ended: none, a state that nothing serves or reads given back for the asking;
    // nonce_held while one under the nonce is in flight, served or read, and the receiver asks again; no_room for
    // a nonce no room expects.
    [[nodiscard]] virtual Dsv41HandoffError release(uint64_t nonce) = 0;
};

struct Dsv41HandoffRules {
    Dsv41HandoffLimits limits;
    Dsv41HandoffShape shape;
    unsigned char signature[32]; // The load's: what the device was loaded with. Equal on both ends or refused.
    // The shared secret, 32 bytes at least and with no default: the constructor keeps its HMAC key and not the
    // pointer. Where a host gets it is for the code that puts a real device behind this.
    const unsigned char *secret;
    size_t secret_bytes;
    int log_fd; // Lines "dsv41-handoff: sender: NAME" or "... receiver: NAME"; -1: nowhere. No key, id or state byte.
};

struct Dsv41HandoffCounts {
    size_t events[dsv41_handoff_errors]; // By Dsv41HandoffError: a close, an offer refused, a state not attached.
    size_t opened;                       // Connections.
    size_t offered, attached;            // States: offers taken by offer() or read from a peer; attached, or acked so.
    size_t aborts_ignored;               // A sender's: an ABORT for a nonce not in flight.
    size_t frames_in, frames_out;        // Whole.
    uint64_t bytes_in, bytes_out;
    size_t in_flight;
    uint64_t credit; // A receiver's: bytes granted and neither attached nor abandoned.
};

struct Dsv41HandoffRoom {
    unsigned char *bytes;
    size_t size;
};

// One end of a connection, on buffers: what a pump turns. One thread calls it at a time, and every call that can
// pass a deadline is told the time, a steady clock's nanoseconds. Nothing allocates after an end's constructor.
class Dsv41HandoffEnd {
  public:
    ~Dsv41HandoffEnd();
    Dsv41HandoffEnd(const Dsv41HandoffEnd &) = delete;
    Dsv41HandoffEnd &operator=(const Dsv41HandoffEnd &) = delete;

    // A connection begins, on an end that is closed: `challenge` is 32 bytes of the system's random source.
    void open(uint64_t now_ns, const unsigned char challenge[32]);
    // Where the connection's next bytes go and how many at most: 0 while closed, or while a frame's answer has no
    // place to wait. Then how many arrived.
    Dsv41HandoffRoom room();
    void filled(size_t bytes, uint64_t now_ns);
    // The bytes to write next, in one or two pieces, and their count; 0: nothing. Then how many the socket took.
    int pending(iovec pieces[2]);
    void wrote(size_t bytes, uint64_t now_ns);
    // Closes on a deadline that has passed. `due` is the earliest one, UINT64_MAX with none.
    void tick(uint64_t now_ns);
    uint64_t due() const;
    // The pump's, with peer_closed. Every state in flight fails (a sender's) or is abandoned (a receiver's), and the
    // frame buffer and the scratch are wiped.
    void close(Dsv41HandoffError why);
    bool closed() const;
    Dsv41HandoffCounts counts() const;
    // Whether the frame buffer and the scratch hold zeros alone, for a test.
    bool wiped() const;

    struct Core;

  protected:
    explicit Dsv41HandoffEnd(std::unique_ptr<Core> core);
    std::unique_ptr<Core> core_;
};

struct Dsv41HandoffSpan {
    const unsigned char *bytes;
    size_t size;
};

struct Dsv41HandoffOutcome {
    uint64_t nonce;
    Dsv41HandoffError error; // none: the receiver attached the state.
};

// Sends states from buffers the caller keeps. States in flight share the connection, a frame each in turn.
class Dsv41HandoffSender final : public Dsv41HandoffEnd {
  public:
    // Throws std::invalid_argument, naming it, on a limit or a rule it cannot keep.
    explicit Dsv41HandoffSender(const Dsv41HandoffRules &rules);

    // Offers a state under a nonce of the caller's, not 0 and not one in flight: the record (its view_bytes,
    // ids_hash, parts and bytes are laid here), a span a unit but the ids and the views in the order of the frames,
    // and the ids. The spans, their bytes, the ids and what the sampling's views show are the caller's to keep until
    // the nonce's outcome. A refusal leaves nothing in flight.
    [[nodiscard]] Dsv41HandoffError offer(uint64_t nonce, const Dsv41HandoffRecord &record,
                                          const Dsv41HandoffSpan *units, size_t unit_count, const int32_t *ids,
                                          uint64_t now_ns);
    // Asks the receiver when the room that expects `nonce` is free, for a caller whose use of that room has ended:
    // a nonce not 0 and not in flight, of the limit's states in flight at most. Its outcome is none once the
    // receiver says the room is free, however long that is, no_room for a nonce no room expects, or the name the
    // connection closed by.
    [[nodiscard]] Dsv41HandoffError release(uint64_t nonce, uint64_t now_ns);
    // An outcome not yet taken, or false: attached, refused by the receiver's name, or failed by the name the
    // connection closed by. The sender's copy is the caller's still: neither end sends again.
    bool take(Dsv41HandoffOutcome &outcome);
};

// Takes states into a target. OFFER is answered at once, GRANT or ABORT, never a line; a frame that fails closes the
// connection, counts its name and abandons every state the connection had in flight. RELEASE is answered once the
// target says its room is free: the target is asked at the frame and again at every tick, and a connection with
// such a nonce waiting and no state in flight has no idle deadline.
class Dsv41HandoffReceiver final : public Dsv41HandoffEnd {
  public:
    // Throws as the sender's. The target outlives the receiver.
    Dsv41HandoffReceiver(const Dsv41HandoffRules &rules, Dsv41HandoffTarget &target);
};

// The pump: an end over a connected stream socket.

// 32 bytes of the system's random source for open(). False: none.
[[nodiscard]] bool dsv41_handoff_challenge(unsigned char challenge[32]);
// A socket as the pump holds it: no call waits, a write to a peer that left raises no signal, and a small frame
// goes out as it is written. False: the socket refuses.
[[nodiscard]] bool dsv41_handoff_socket(int fd);
// A socket connected to `to` within `connect_ms`, as dsv41_handoff_socket leaves one; or -1.
int dsv41_handoff_connect(const sockaddr_in &to, uint32_t connect_ms);
// One turn: tells the end the time, which closes it on a deadline that has passed; waits `wait_ms` at most for the
// socket or the end's next deadline; reads into its room and writes what it has pending. False once the end is
// closed: the caller closes the socket.
bool dsv41_handoff_pump(Dsv41HandoffEnd &end, int fd, int wait_ms);

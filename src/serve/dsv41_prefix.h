// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The prefix index: which leading tokens of a request's prompt a tenant has
// sent before. It fixes the request's cached-token count once, at admission, by comparing token ids.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

inline constexpr size_t dsv41_prefix_block_tokens = 64;
// The children of one block compared id by id where the walk by hash ends.
inline constexpr size_t dsv41_prefix_scan = 64;
// No block.
inline constexpr uint32_t dsv41_prefix_none = UINT32_MAX;
// A block of the pool and its two slots of the table.
inline constexpr size_t dsv41_prefix_block_bytes = 312;

// A tenant's key: two requests may share a prefix exactly when all 32 bytes are equal. The index compares them in
// full, keeps one copy a live scope, and never orders, parses or prints them.
struct Dsv41PrefixKey {
    unsigned char bytes[32];
};

// The hash's key. A server draws it at startup from the system's random source and tells nobody: it is a constant
// only in a test.
struct Dsv41PrefixSecret {
    uint64_t words[2];
};

// The hash of `count` bytes after the hash `before` of what precedes them.
using Dsv41PrefixHash = uint64_t (*)(const Dsv41PrefixSecret &secret, uint64_t before, const unsigned char *bytes,
                                     size_t count);

// SipHash-2-4 (Aumasson and Bernstein) under `secret` of the 8 bytes of `before`, least first, and then `bytes`. A
// probe of the index's table runs to the next empty slot, so its hash must be one that a client who does not know
// the secret cannot aim at one slot; a hit is still decided by the compare of the ids, never by the hash.
uint64_t dsv41_prefix_hash(const Dsv41PrefixSecret &secret, uint64_t before, const unsigned char *bytes, size_t count);

// The index's bounds, laid at startup.
struct Dsv41PrefixLimits {
    size_t blocks; // The pool: a block a 64 tokens kept and one a live scope.
    size_t holds;  // Admits neither dropped nor, once laid, released: a server's requests in flight.
    size_t tokens; // A prompt's ids.
};

// Why an admit or a release is refused: a server answers with the name.
enum class Dsv41PrefixError {
    none,
    empty,       // No ids.
    too_long,    // More ids than the limit.
    holds_full,  // As many admits not yet released as the limit: retryable.
    blocks_full, // The pool cannot hold the prompt beside what is pinned: retryable.
    not_held,    // A lay or a drop of what is no admit waiting to be laid, or a release of a block none holds.
};
inline constexpr size_t dsv41_prefix_errors = 6;
const char *dsv41_prefix_error_name(Dsv41PrefixError error);

// A request's token counts. admit sets prompt and cached and nothing changes them after; the server adds the
// reply's two.
struct Dsv41Usage {
    uint32_t prompt, cached, completion, reasoning;
};

// An admit: what it found, and what it holds of the index until it is dropped or, once laid, released.
struct Dsv41Admitted {
    Dsv41PrefixError error;
    Dsv41Usage usage;
    // The deepest block of 64 tokens the prompt shares with what was there, or its scope's root; none while the
    // scope has no block.
    uint32_t cut;
    // The block of the prompt's last token: none until the prompt is laid, unless the index held all of it.
    uint32_t end;
    bool at_end;       // The cached count is the whole length of an earlier prompt: the request goes on from its end.
    bool laid;         // The prompt is in the index, and `end` is pinned until released.
    uint32_t reserved; // The blocks set aside for the rest of the prompt until it is laid or dropped.
    uint32_t lays;     // What lays() told of its key at the admit: while it tells the same, the count stands.
};

// What a caller may read of a block: never its ids.
struct Dsv41PrefixNode {
    bool used, root, ended; // ended: a prompt's last token is this block's last.
    uint32_t parent;        // dsv41_prefix_none at a root.
    uint32_t child;         // The newest child.
    uint32_t older;         // The sibling laid before this block.
    uint32_t tokens;        // Of the prompt through this block.
    uint32_t pins;          // Admits that hold this block: laid ones that end here, others that matched to here.
    uint32_t under;         // Pins here and on every block under this one.
    uint64_t hash;          // Of the scope and the prompt through this block, when it holds 64 tokens.
};

// Aggregates only.
struct Dsv41PrefixCounts {
    size_t admitted, prompt_tokens, cached_tokens; // Of the prompts laid: an admit that is dropped counts in none.
    size_t dropped;                                // Admits dropped.
    size_t laid, evicted;                          // Blocks.
    size_t hash_refused;                           // Table entries of the hash looked for that the compare refused.
    size_t refused[dsv41_prefix_errors];           // By Dsv41PrefixError.
    size_t used, held;                             // Blocks in use, and those of them with a pin on or under them.
    size_t reserved;                               // Blocks set aside for admits not yet laid.
    size_t holds;                                  // Admits neither dropped nor released.
};

// One thread calls an index at a time; a lock around it is the caller's. Nothing allocates after the constructor.
class Dsv41PrefixIndex {
  public:
    // Throws std::invalid_argument on a limit of 0 or one past what a block's 32-bit counts hold, and on no hash.
    Dsv41PrefixIndex(const Dsv41PrefixLimits &limits, const Dsv41PrefixSecret &secret, Dsv41PrefixHash hash);

    // Finds the longest prefix of `ids` that the scope of `key` holds, to the token, pins what it matched and sets
    // aside the blocks the rest needs. It lays nothing: the index holds a prompt only once lay() puts it there, for
    // a server whose device holds it, so an admit that is dropped leaves no block and no later count grows from it.
    // The count may be short of the longest by under 64 tokens where a block has more than dsv41_prefix_scan
    // children, and is never over. A refused admit leaves the index as it found it.
    [[nodiscard]] Dsv41Admitted admit(const Dsv41PrefixKey &key, const int32_t *ids, size_t count);

    // Lays an admitted prompt, under the key and the ids of its admit: new blocks past what the index holds of it by
    // now, the last marked as a prompt's end and pinned in place of what the admit pinned. The cached count stays
    // the admit's. A pool short of blocks gives up the prompts not pinned, the one released longest ago first and
    // each from its tail; the admit set the blocks aside, so a lay is not refused for room.
    [[nodiscard]] Dsv41PrefixError lay(Dsv41Admitted &admitted, const Dsv41PrefixKey &key, const int32_t *ids,
                                       size_t count);

    // Gives up an admit that was never laid: its pin and the blocks set aside for it. What it matched counts as used
    // then, as at a release. `admitted` holds nothing after it.
    [[nodiscard]] Dsv41PrefixError drop(Dsv41Admitted &admitted);

    // Unpins the end of a laid prompt. The prompt stays until the pool needs its blocks.
    [[nodiscard]] Dsv41PrefixError release(uint32_t end);

    // The prompts laid under the scope of `key` since it last had no block, 0 while it has none: a count the scope's
    // root keeps, which an admit pins. No lay under another key moves it, so an admit of `key` taken again while it
    // is the admit's `lays` finds what the admit found. A hash of the key and a probe: no walk of a prompt.
    uint32_t lays(const Dsv41PrefixKey &key);

    // Leaves the index as its constructor did, for a server whose device has lost every prefix: every block freed
    // and cleared, the table empty, every hold dropped, so an admit taken before it must not be laid, dropped or
    // released after it. Of the counts, used, held, reserved and holds are 0 again; the counts of events stay, each
    // block that was in use counted as evicted. Allocates nothing.
    void clear();

    Dsv41PrefixNode node(uint32_t block) const;
    Dsv41PrefixCounts counts() const;

    // Every block, table slot and list of the two indexes is equal; the counts of events are not compared.
    bool same(const Dsv41PrefixIndex &other) const;

    // The first of the index's invariants that does not hold, or null: a walk of the whole pool, for a test.
    const char *check() const;

  private:
    enum class Kind : uint8_t {
        free,
        root,
        block,
    };

    // The ids are users' prompts and a root's are its tenant's key. They live in this pool and nowhere else: no
    // accessor returns or prints one, no error text holds one, nothing of the index goes to a file, and a block is
    // cleared when it is freed. 304 B: ids 256, hash 8, six links 24, three counts 12, four bytes.
    struct Block {
        int32_t ids[dsv41_prefix_block_tokens] = {}; // A root: the key's 32 bytes, its scope's lays, then zeros.
        uint64_t hash = 0;                           // A root's, or a block's of 64 tokens; else 0.
        uint32_t parent = dsv41_prefix_none;
        uint32_t child = dsv41_prefix_none; // The newest.
        uint32_t newer = dsv41_prefix_none; // Siblings.
        uint32_t older = dsv41_prefix_none;
        uint32_t colder = dsv41_prefix_none; // The blocks with no child and no pin, by release.
        uint32_t hotter = dsv41_prefix_none; // A free block: the next free one.
        uint32_t pins = 0;
        uint32_t under = 0;
        uint32_t tokens = 0;
        uint8_t count = 0; // Ids held: 0 at a root, under 64 only at a prompt's end, which never gets a child.
        Kind kind = Kind::free;
        uint8_t ended = 0;
        uint8_t zero = 0;

        bool operator==(const Block &) const = default;
    };

    struct Walked {
        uint32_t parent = dsv41_prefix_none; // The deepest block of 64 tokens matched, or the block walked from.
        uint32_t end = dsv41_prefix_none;    // The block that is the prompt's end already.
        size_t done = 0;                     // Tokens through `parent`: new blocks go under it from there.
        size_t cached = 0;
        bool at_end = false;
    };

    size_t home(uint64_t hash) const;
    size_t slot_of(uint32_t block) const;
    uint32_t find(uint64_t hash, uint32_t parent, const void *bytes, size_t size);
    void insert(uint32_t block);
    void erase(uint32_t block);

    bool cold(uint32_t block) const;
    void unlink(uint32_t block);
    void push_hottest(uint32_t block);
    void push_coldest(uint32_t block);

    void raise(uint32_t block, uint32_t stop);
    void lower(uint32_t block, uint32_t stop);

    Walked walk(uint32_t from, const int32_t *ids, size_t count);
    size_t rest(uint32_t from, const Walked &walked, size_t count) const;
    bool unlaid(const Dsv41Admitted &admitted) const;
    void unpin(uint32_t block);
    void chain_free();
    uint32_t take();
    uint32_t give_back(uint32_t block);
    void evict(size_t need);
    uint32_t root_of(const Dsv41PrefixKey &key);
    uint32_t plant(const Dsv41PrefixKey &key);
    uint32_t lay_under(uint32_t parent, const int32_t *ids, size_t count);
    Dsv41Admitted refuse(Dsv41PrefixError error);

    const char *check_block(uint32_t block) const;
    const char *check_lists(size_t cold_blocks) const;

    Dsv41PrefixLimits limits_;
    Dsv41PrefixSecret secret_;
    Dsv41PrefixHash hash_;
    std::vector<Block> blocks_;
    std::vector<uint32_t> slots_; // Open addressing, two slots a block: a root or a block of 64 tokens, or none.
    uint32_t free_ = dsv41_prefix_none;
    uint32_t coldest_ = dsv41_prefix_none;
    uint32_t hottest_ = dsv41_prefix_none;
    size_t free_count_ = 0;
    size_t held_ = 0;
    size_t holds_ = 0;
    size_t reserved_ = 0; // Blocks set aside by admits not yet laid: at most the blocks with no pin on or under them.
    size_t loose_ = 0;    // Admits not yet laid that pin no block: their scopes had none.
    Dsv41PrefixCounts counts_{};
};

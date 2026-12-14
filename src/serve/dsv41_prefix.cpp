// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "serve/dsv41_prefix.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

static_assert(std::endian::native == std::endian::little, "the prefix index's hash reads words least byte first");

namespace {

constexpr uint32_t none = dsv41_prefix_none;
constexpr size_t block_tokens = dsv41_prefix_block_tokens;
constexpr size_t block_id_bytes = block_tokens * sizeof(int32_t);
// A root's ids are its key's, and the next is the lays under it.
constexpr size_t key_ids = sizeof(Dsv41PrefixKey) / sizeof(int32_t);

struct Sip {
    uint64_t v0, v1, v2, v3;

    void round() {
        v0 += v1;
        v1 = std::rotl(v1, 13) ^ v0;
        v0 = std::rotl(v0, 32);
        v2 += v3;
        v3 = std::rotl(v3, 16) ^ v2;
        v0 += v3;
        v3 = std::rotl(v3, 21) ^ v0;
        v2 += v1;
        v1 = std::rotl(v1, 17) ^ v2;
        v2 = std::rotl(v2, 32);
    }
    void word(uint64_t m) {
        v3 ^= m;
        round();
        round();
        v0 ^= m;
    }
};

} // namespace

uint64_t dsv41_prefix_hash(const Dsv41PrefixSecret &secret, uint64_t before, const unsigned char *bytes, size_t count) {
    Sip sip{secret.words[0] ^ 0x736f6d6570736575ull, secret.words[1] ^ 0x646f72616e646f6dull,
            secret.words[0] ^ 0x6c7967656e657261ull, secret.words[1] ^ 0x7465646279746573ull};
    sip.word(before);
    const size_t whole = count / 8 * 8;
    for (size_t i = 0; i < whole; i += 8) {
        uint64_t m;
        std::memcpy(&m, bytes + i, 8);
        sip.word(m);
    }
    // The message's last bytes under its length's low byte.
    uint64_t last = uint64_t(count + 8) << 56;
    std::memcpy(&last, bytes + whole, count - whole);
    sip.word(last);
    sip.v2 ^= 0xff;
    for (int i = 0; i < 4; ++i) {
        sip.round();
    }
    return sip.v0 ^ sip.v1 ^ sip.v2 ^ sip.v3;
}

const char *dsv41_prefix_error_name(Dsv41PrefixError error) {
    constexpr const char *names[dsv41_prefix_errors] = {
        "none",
        "a prompt of no tokens",
        "a prompt of more tokens than the server takes",
        "as many requests in flight as the prefix index holds",
        "the prefix index has no room for the prompt beside the requests in flight",
        "a lay, a drop or a release of what no request holds",
    };
    return names[size_t(error)];
}

Dsv41PrefixIndex::Dsv41PrefixIndex(const Dsv41PrefixLimits &limits, const Dsv41PrefixSecret &secret,
                                   Dsv41PrefixHash hash)
    : limits_(limits), secret_(secret), hash_(hash) {
    static_assert(sizeof(Block) + 2 * sizeof(uint32_t) == dsv41_prefix_block_bytes);
    static_assert(sizeof(Dsv41PrefixKey) <= block_id_bytes);
    if (limits.blocks == 0 || limits.blocks >= none) {
        throw std::invalid_argument("the prefix index's blocks are 0 or past a 32-bit handle");
    }
    if (limits.holds == 0 || limits.holds > UINT32_MAX) {
        throw std::invalid_argument("the prefix index's holds are 0 or past a block's 32-bit count of pins");
    }
    if (limits.tokens == 0 || limits.tokens > UINT32_MAX) {
        throw std::invalid_argument("the prefix index's tokens a prompt are 0 or past a block's 32-bit count");
    }
    if (!hash) {
        throw std::invalid_argument("the prefix index has no hash");
    }
    blocks_.resize(limits.blocks);
    slots_.assign(2 * limits.blocks, none);
    chain_free();
}

// Every block, each clear, on the free list in order.
void Dsv41PrefixIndex::chain_free() {
    free_ = none;
    for (size_t block = blocks_.size(); block-- > 0;) {
        blocks_[block].hotter = free_;
        free_ = uint32_t(block);
    }
    free_count_ = blocks_.size();
}

void Dsv41PrefixIndex::clear() {
    counts_.evicted += blocks_.size() - free_count_;
    std::fill(blocks_.begin(), blocks_.end(), Block{});
    std::fill(slots_.begin(), slots_.end(), none);
    coldest_ = none;
    hottest_ = none;
    held_ = 0;
    holds_ = 0;
    reserved_ = 0;
    loose_ = 0;
    chain_free();
}

size_t Dsv41PrefixIndex::home(uint64_t hash) const {
    return size_t(hash % slots_.size());
}

// The slot that holds `block`, or the table's size. A run ends at an empty slot, and the table has one: it holds at
// most a block a two slots.
size_t Dsv41PrefixIndex::slot_of(uint32_t block) const {
    size_t slot = home(blocks_[block].hash);
    while (slots_[slot] != none && slots_[slot] != block) {
        slot = slot + 1 == slots_.size() ? 0 : slot + 1;
    }
    return slots_[slot] == block ? slot : slots_.size();
}

// The block of `hash` under `parent` whose first `size` bytes of ids are `bytes`: equal hashes lie in one run and
// the compare picks.
uint32_t Dsv41PrefixIndex::find(uint64_t hash, uint32_t parent, const void *bytes, size_t size) {
    for (size_t slot = home(hash); slots_[slot] != none; slot = slot + 1 == slots_.size() ? 0 : slot + 1) {
        const Block &block = blocks_[slots_[slot]];
        if (block.hash != hash) {
            continue;
        }
        if (block.parent == parent && std::memcmp(block.ids, bytes, size) == 0) {
            return slots_[slot];
        }
        ++counts_.hash_refused;
    }
    return none;
}

void Dsv41PrefixIndex::insert(uint32_t block) {
    size_t slot = home(blocks_[block].hash);
    while (slots_[slot] != none) {
        slot = slot + 1 == slots_.size() ? 0 : slot + 1;
    }
    slots_[slot] = block;
}

// Empties the slot of `block` and moves back each later entry of its run that the hole would cut off from its home.
void Dsv41PrefixIndex::erase(uint32_t block) {
    size_t hole = slot_of(block);
    for (size_t slot = hole + 1 == slots_.size() ? 0 : hole + 1; slots_[slot] != none;
         slot = slot + 1 == slots_.size() ? 0 : slot + 1) {
        const size_t want = home(blocks_[slots_[slot]].hash);
        const bool after_hole = hole <= slot ? hole < want && want <= slot : hole < want || want <= slot;
        if (!after_hole) {
            slots_[hole] = slots_[slot];
            hole = slot;
        }
    }
    slots_[hole] = none;
}

// No child and no pin: the pool may take the block.
bool Dsv41PrefixIndex::cold(uint32_t block) const {
    return blocks_[block].child == none && blocks_[block].under == 0;
}

void Dsv41PrefixIndex::unlink(uint32_t block) {
    Block &b = blocks_[block];
    (b.colder == none ? coldest_ : blocks_[b.colder].hotter) = b.hotter;
    (b.hotter == none ? hottest_ : blocks_[b.hotter].colder) = b.colder;
    b.colder = none;
    b.hotter = none;
}

// A block just released: the last the pool takes.
void Dsv41PrefixIndex::push_hottest(uint32_t block) {
    blocks_[block].colder = hottest_;
    (hottest_ == none ? coldest_ : blocks_[hottest_].hotter) = block;
    hottest_ = block;
}

// The parent of a block just taken: the next the pool takes, so a prompt goes from its tail up.
void Dsv41PrefixIndex::push_coldest(uint32_t block) {
    blocks_[block].hotter = coldest_;
    (coldest_ == none ? hottest_ : blocks_[coldest_].colder) = block;
    coldest_ = block;
}

// One pin more on or under each block from `block` up to `stop`, which is not counted: at most a prompt's blocks
// and its root.
void Dsv41PrefixIndex::raise(uint32_t block, uint32_t stop) {
    for (; block != stop; block = blocks_[block].parent) {
        held_ += blocks_[block].under++ == 0;
    }
}

void Dsv41PrefixIndex::lower(uint32_t block, uint32_t stop) {
    for (; block != stop; block = blocks_[block].parent) {
        held_ -= --blocks_[block].under == 0;
    }
}

// The prompt's blocks of 64 tokens by the table, a probe each (at most count / 64), from `from` on: its scope's
// root, or a block of 64 tokens that the prompt runs through. Where that ends, the newest dsv41_prefix_scan children
// are compared id by id for the longest match: the cut falls at any token.
Dsv41PrefixIndex::Walked Dsv41PrefixIndex::walk(uint32_t from, const int32_t *ids, size_t count) {
    Walked walked;
    walked.parent = from;
    walked.done = blocks_[from].tokens;
    while (count - walked.done >= block_tokens) {
        const int32_t *next = ids + walked.done;
        const uint64_t hash = hash_(secret_, blocks_[walked.parent].hash, (const unsigned char *)next, block_id_bytes);
        const uint32_t block = find(hash, walked.parent, next, block_id_bytes);
        if (block == none) {
            break;
        }
        walked.parent = block;
        walked.done += block_tokens;
    }
    walked.cached = walked.done;
    walked.at_end = walked.done > 0 && blocks_[walked.parent].ended;
    if (walked.done == count) {
        walked.end = walked.parent;
        return walked;
    }
    const int32_t *rest = ids + walked.done;
    const size_t left = std::min(block_tokens, count - walked.done);
    size_t best = 0;
    size_t scanned = 0;
    for (uint32_t child = blocks_[walked.parent].child; child != none && scanned < dsv41_prefix_scan;
         child = blocks_[child].older, ++scanned) {
        const Block &block = blocks_[child];
        const size_t compared = std::min(left, size_t(block.count));
        const size_t same = size_t(std::mismatch(rest, rest + compared, block.ids).first - rest);
        // An earlier prompt's last block, matched whole: a block of under 64 tokens is always one.
        const bool whole = same == block.count && same > 0;
        if (same > best || (same == best && whole && !walked.at_end)) {
            best = same;
            walked.at_end = whole;
            walked.end = whole && walked.done + same == count ? child : none;
        }
    }
    walked.cached = walked.done + best;
    return walked;
}

// The blocks a prompt needs past what a walk from `from` matched: a root where its scope has none, and a block a
// 64 tokens.
size_t Dsv41PrefixIndex::rest(uint32_t from, const Walked &walked, size_t count) const {
    return walked.end != none ? 0 : (from == none) + (count - walked.done + block_tokens - 1) / block_tokens;
}

namespace {

// The block an admit not yet laid pins: the deepest it matched, or none where its scope had no block.
uint32_t pinned(const Dsv41Admitted &admitted) {
    return admitted.end != none ? admitted.end : admitted.cut;
}

} // namespace

// Whether `admitted` is an admit not yet laid or dropped, as far as the index can tell.
bool Dsv41PrefixIndex::unlaid(const Dsv41Admitted &admitted) const {
    const uint32_t held = pinned(admitted);
    return admitted.error == Dsv41PrefixError::none && !admitted.laid && admitted.reserved <= reserved_ &&
           (held == none ? loose_ != 0 : held < blocks_.size() && blocks_[held].pins != 0);
}

// One pin less on `block`, which the pool may take once it has no child and no pin on or under it.
void Dsv41PrefixIndex::unpin(uint32_t block) {
    --blocks_[block].pins;
    lower(block, none);
    if (cold(block)) {
        push_hottest(block);
    }
}

uint32_t Dsv41PrefixIndex::take() {
    const uint32_t block = free_;
    free_ = blocks_[block].hotter;
    blocks_[block].hotter = none;
    --free_count_;
    return block;
}

// Frees a block with no child: out of the table and its parent's children, cleared. Returns its parent.
uint32_t Dsv41PrefixIndex::give_back(uint32_t block) {
    Block &b = blocks_[block];
    const uint32_t parent = b.parent;
    if (b.kind == Kind::root || b.count == block_tokens) {
        erase(block);
    }
    if (b.newer != none) {
        blocks_[b.newer].older = b.older;
    } else if (parent != none) {
        blocks_[parent].child = b.older;
    }
    if (b.older != none) {
        blocks_[b.older].newer = b.newer;
    }
    b = Block{};
    b.hotter = free_;
    free_ = block;
    ++free_count_;
    ++counts_.evicted;
    return parent;
}

// Frees cold blocks, the one released longest ago first and then up its tail, until `need` are free. The caller has
// counted that the cold blocks and what lies over them suffice.
void Dsv41PrefixIndex::evict(size_t need) {
    while (free_count_ < need) {
        const uint32_t block = coldest_;
        unlink(block);
        const uint32_t parent = give_back(block);
        if (parent != none && cold(parent)) {
            push_coldest(parent);
        }
    }
}

// The root of the scope of `key`, or none while the scope has no block.
uint32_t Dsv41PrefixIndex::root_of(const Dsv41PrefixKey &key) {
    return find(hash_(secret_, 0, key.bytes, sizeof(key.bytes)), none, key.bytes, sizeof(key.bytes));
}

// A new scope's root, held as a walk holds the path it matched.
uint32_t Dsv41PrefixIndex::plant(const Dsv41PrefixKey &key) {
    const uint32_t root = take();
    Block &b = blocks_[root];
    std::memcpy(b.ids, key.bytes, sizeof(key.bytes));
    b.hash = hash_(secret_, 0, key.bytes, sizeof(key.bytes));
    b.kind = Kind::root;
    insert(root);
    raise(root, none);
    return root;
}

// Lays `count` ids as new blocks under `parent`, a root or a block of 64 tokens, each the newest child of the one
// before, and returns the last. The caller has made the blocks free.
uint32_t Dsv41PrefixIndex::lay_under(uint32_t parent, const int32_t *ids, size_t count) {
    for (size_t done = 0; done < count; done += block_tokens) {
        const size_t held = std::min(block_tokens, count - done);
        const uint32_t block = take();
        Block &b = blocks_[block];
        Block &above = blocks_[parent];
        std::memcpy(b.ids, ids + done, held * sizeof(int32_t));
        b.kind = Kind::block;
        b.count = uint8_t(held);
        b.tokens = above.tokens + uint32_t(held);
        b.parent = parent;
        b.older = above.child;
        if (above.child != none) {
            blocks_[above.child].newer = block;
        }
        above.child = block;
        if (held == block_tokens) {
            b.hash = hash_(secret_, above.hash, (const unsigned char *)b.ids, block_id_bytes);
            insert(block);
        }
        ++counts_.laid;
        parent = block;
    }
    return parent;
}

Dsv41Admitted Dsv41PrefixIndex::refuse(Dsv41PrefixError error) {
    ++counts_.refused[size_t(error)];
    return {error, {}, none, none, false, false, 0, 0};
}

uint32_t Dsv41PrefixIndex::lays(const Dsv41PrefixKey &key) {
    const uint32_t root = root_of(key);
    return root == none ? 0 : uint32_t(blocks_[root].ids[key_ids]);
}

Dsv41Admitted Dsv41PrefixIndex::admit(const Dsv41PrefixKey &key, const int32_t *ids, size_t count) {
    if (count == 0) {
        return refuse(Dsv41PrefixError::empty);
    }
    if (count > limits_.tokens) {
        return refuse(Dsv41PrefixError::too_long);
    }
    if (holds_ == limits_.holds) {
        return refuse(Dsv41PrefixError::holds_full);
    }
    const uint32_t root = root_of(key);
    const Walked walked = root == none ? Walked{} : walk(root, ids, count);
    const size_t need = rest(root, walked, count);
    const uint32_t held = walked.end != none ? walked.end : walked.parent;

    // The matched path is held before the room is read, so the blocks counted as takeable are none of its own. The
    // list of cold blocks is not touched until the admit can no longer be refused.
    const bool held_cold = held != none && cold(held);
    raise(held, none);
    if (need + reserved_ > blocks_.size() - held_) {
        lower(held, none);
        return refuse(Dsv41PrefixError::blocks_full);
    }
    if (held_cold) {
        unlink(held);
    }
    if (held != none) {
        ++blocks_[held].pins;
    }
    loose_ += held == none;
    reserved_ += need;
    ++holds_;
    const Dsv41Usage usage{uint32_t(count), uint32_t(walked.cached), 0, 0};
    const uint32_t lays = root == none ? 0 : uint32_t(blocks_[root].ids[key_ids]);
    return {Dsv41PrefixError::none, usage, walked.parent, walked.end, walked.at_end, false, uint32_t(need), lays};
}

Dsv41PrefixError Dsv41PrefixIndex::lay(Dsv41Admitted &admitted, const Dsv41PrefixKey &key, const int32_t *ids,
                                       size_t count) {
    if (!unlaid(admitted) || count != admitted.usage.prompt) {
        return refuse(Dsv41PrefixError::not_held).error;
    }
    const uint32_t held = pinned(admitted);
    uint32_t root = root_of(key);
    // What an admit pins lies under its scope's root: a key with no root is not the admit's.
    if (held != none && root == none) {
        return refuse(Dsv41PrefixError::not_held).error;
    }
    if (admitted.end == none) {
        // The walk goes on from what the admit pinned: what other prompts laid under it since is shared, not laid
        // again, so the rest needs at most the blocks the admit set aside.
        const uint32_t from = held == none ? root : held;
        const Walked walked = from == none ? Walked{} : walk(from, ids, count);
        const size_t need = rest(from, walked, count);
        if (need > admitted.reserved) {
            return refuse(Dsv41PrefixError::not_held).error;
        }
        const uint32_t found = walked.end != none ? walked.end : walked.parent;
        const bool found_cold = found != none && cold(found);
        raise(found, none);
        if (found_cold) {
            unlink(found);
        }
        evict(need);
        root = root == none ? plant(key) : root;
        const uint32_t parent = from == none ? root : walked.parent;
        uint32_t end = walked.end;
        if (end == none) {
            end = lay_under(parent, ids + walked.done, count - walked.done);
            raise(end, parent);
        }
        ++blocks_[end].pins;
        if (held != none) {
            --blocks_[held].pins;
            lower(held, none);
        }
        loose_ -= held == none;
        admitted.end = end;
        admitted.cut = admitted.cut != none ? admitted.cut : from != none ? from : parent;
    }
    blocks_[admitted.end].ended = 1;
    int32_t &lays = blocks_[root].ids[key_ids];
    lays = int32_t(uint32_t(lays) + 1);
    reserved_ -= admitted.reserved;
    admitted.reserved = 0;
    admitted.laid = true;
    ++counts_.admitted;
    counts_.prompt_tokens += count;
    counts_.cached_tokens += admitted.usage.cached;
    return Dsv41PrefixError::none;
}

Dsv41PrefixError Dsv41PrefixIndex::drop(Dsv41Admitted &admitted) {
    if (!unlaid(admitted)) {
        return refuse(Dsv41PrefixError::not_held).error;
    }
    const uint32_t held = pinned(admitted);
    if (held != none) {
        unpin(held);
    }
    loose_ -= held == none;
    reserved_ -= admitted.reserved;
    --holds_;
    ++counts_.dropped;
    admitted = {Dsv41PrefixError::not_held, {}, none, none, false, false, 0, 0};
    return Dsv41PrefixError::none;
}

Dsv41PrefixError Dsv41PrefixIndex::release(uint32_t end) {
    if (end >= blocks_.size() || blocks_[end].pins == 0) {
        return refuse(Dsv41PrefixError::not_held).error;
    }
    unpin(end);
    --holds_;
    return Dsv41PrefixError::none;
}

Dsv41PrefixNode Dsv41PrefixIndex::node(uint32_t block) const {
    if (block >= blocks_.size() || blocks_[block].kind == Kind::free) {
        return {false, false, false, none, none, none, 0, 0, 0, 0};
    }
    const Block &b = blocks_[block];
    return {true, b.kind == Kind::root, b.ended != 0, b.parent, b.child, b.older, b.tokens, b.pins, b.under, b.hash};
}

Dsv41PrefixCounts Dsv41PrefixIndex::counts() const {
    Dsv41PrefixCounts counts = counts_;
    counts.used = blocks_.size() - free_count_;
    counts.held = held_;
    counts.reserved = reserved_;
    counts.holds = holds_;
    return counts;
}

bool Dsv41PrefixIndex::same(const Dsv41PrefixIndex &other) const {
    return blocks_ == other.blocks_ && slots_ == other.slots_ && free_ == other.free_ && coldest_ == other.coldest_ &&
           hottest_ == other.hottest_ && free_count_ == other.free_count_ && held_ == other.held_ &&
           holds_ == other.holds_ && reserved_ == other.reserved_ && loose_ == other.loose_;
}

const char *Dsv41PrefixIndex::check_block(uint32_t block) const {
    const Block &b = blocks_[block];
    const bool root = b.kind == Kind::root;
    const bool whole = b.count == block_tokens;
    if (root != (b.parent == none)) {
        return "a root has a parent, or a block has none";
    }
    if (root && (b.count != 0 || b.tokens != 0 || b.newer != none || b.older != none)) {
        return "a root holds tokens or has a sibling";
    }
    uint64_t before = 0;
    if (!root) {
        if (b.parent >= blocks_.size() || blocks_[b.parent].kind == Kind::free) {
            return "a block's parent is no block in use";
        }
        const Block &above = blocks_[b.parent];
        if (above.kind != Kind::root && above.count != block_tokens) {
            return "a block lies under a block of under 64 tokens";
        }
        if (b.count == 0 || b.count > block_tokens || b.tokens != above.tokens + b.count) {
            return "a block's tokens are not its parent's and its own";
        }
        before = above.hash;
    }
    if (!root && !whole && (b.child != none || !b.ended || b.hash != 0)) {
        return "a block of under 64 tokens has a child or a hash, or is no prompt's end";
    }
    const size_t hashed = root ? sizeof(Dsv41PrefixKey) : block_id_bytes;
    const size_t ids = root ? key_ids + 1 : b.count;
    if (std::any_of(b.ids + ids, b.ids + block_tokens, [](int32_t id) { return id != 0; })) {
        return "a block holds ids past its own: those of a block freed before it";
    }
    if ((root || whole) && b.hash != hash_(secret_, before, (const unsigned char *)b.ids, hashed)) {
        return "a block's hash is not that of its ids";
    }
    if ((root || whole) && slot_of(block) == slots_.size()) {
        return "a root or a block of 64 tokens is not in the table";
    }
    size_t under = b.pins;
    size_t children = 0;
    uint32_t newer = none;
    for (uint32_t child = b.child; child != none; newer = child, child = blocks_[child].older) {
        if (child >= blocks_.size() || ++children > blocks_.size() || blocks_[child].kind == Kind::free ||
            blocks_[child].parent != block || blocks_[child].newer != newer) {
            return "a block's children are not a list of its own";
        }
        under += blocks_[child].under;
    }
    if (under != b.under) {
        return "a block's count of pins on or under it is not its pins and its children's counts";
    }
    return nullptr;
}

const char *Dsv41PrefixIndex::check_lists(size_t cold_blocks) const {
    size_t free_blocks = 0;
    for (uint32_t block = free_; block != none; block = blocks_[block].hotter) {
        if (block >= blocks_.size() || ++free_blocks > blocks_.size() || blocks_[block].kind != Kind::free) {
            return "the free list holds a block in use";
        }
    }
    if (free_blocks != free_count_) {
        return "the free list is not the free blocks";
    }
    size_t listed = 0;
    uint32_t colder = none;
    for (uint32_t block = coldest_; block != none; colder = block, block = blocks_[block].hotter) {
        if (block >= blocks_.size() || ++listed > blocks_.size() || blocks_[block].kind == Kind::free || !cold(block) ||
            blocks_[block].colder != colder) {
            return "the cold list holds a block that is free, pinned or has a child";
        }
    }
    if (listed != cold_blocks || colder != hottest_) {
        return "the cold list is not the blocks with no child and no pin";
    }
    return nullptr;
}

const char *Dsv41PrefixIndex::check() const {
    size_t free_blocks = 0;
    size_t cold_blocks = 0;
    size_t held = 0;
    size_t holds = 0;
    size_t tabled = 0;
    for (uint32_t block = 0; block < blocks_.size(); ++block) {
        const Block &b = blocks_[block];
        Block clear;
        clear.hotter = b.hotter;
        if (b.kind == Kind::free && !(b == clear)) {
            return "a free block is not clear";
        }
        if (b.kind == Kind::free) {
            ++free_blocks;
            continue;
        }
        if (const char *broken = check_block(block)) {
            return broken;
        }
        cold_blocks += cold(block);
        held += b.under != 0;
        holds += b.pins;
        tabled += b.kind == Kind::root || b.count == block_tokens;
    }
    if (free_blocks != free_count_ || held != held_ || holds + loose_ != holds_) {
        return "a count of free blocks, of held blocks or of holds is off";
    }
    if (reserved_ > blocks_.size() - held_) {
        return "more blocks are set aside than the pool can give";
    }
    if (size_t(std::count_if(slots_.begin(), slots_.end(), [](uint32_t slot) { return slot != none; })) != tabled) {
        return "the table holds a block twice or one that is gone";
    }
    return check_lists(cold_blocks);
}

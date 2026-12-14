// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ETH L1 map and host interface of the ERISC1 firmware, shared by the host and the firmware. The base ETH firmware
// owns L1 from 0x70000; ERISC1's stack lives in its local data RAM (tt-isa-documentation BlackholeA0/EthernetTile/
// BabyRISCV/README.md).
#pragma once

#include <stdint.h>

// Enabled ETH tiles sit at translated x 20 + channel, y TT_ETH_Y.
#define TT_ETH_Y 25u
#define TT_ETH_FW_ADDR 0x6C000u
#define TT_ETH_FW_END 0x70000u
#define TT_ETH_CONFIG_ADDR 0x6B000u
#define TT_ETH_LINES_ADDR 0x6A000u
// Lines the peer writes over the link: its hello and its credit, 16 bytes each.
#define TT_ETH_HELLO_ADDR (TT_ETH_LINES_ADDR + 0x00u)
#define TT_ETH_CREDIT_ADDR (TT_ETH_LINES_ADDR + 0x10u)
// Local staging for what this ERISC sends to the peer's lines, and its result for the host.
#define TT_ETH_STAGE_ADDR (TT_ETH_LINES_ADDR + 0x40u)
#define TT_ETH_RESULT_ADDR (TT_ETH_LINES_ADDR + 0x80u)
#define TT_ETH_LINES_BYTES 0x140u
#define TT_ETH_TX_ADDR 0x4000u
#define TT_ETH_RX_ADDR 0x30000u
#define TT_ETH_SLOT_SPAN (TT_ETH_RX_ADDR - TT_ETH_TX_ADDR)
// A piece ends in a 16-byte trailer whose first word is its tag; it is sent with the piece, so it lands last.
#define TT_ETH_TRAILER_BYTES 16u

// Link bench: each ERISC streams `pieces` pieces of `bytes` (trailer included) into the peer's RX slots, at most
// `slots` ahead of the peer's credit, and counts the peer's pieces as their tags land.
struct TtEthBenchConfig {
    uint32_t nonce;
    uint32_t slots;
    uint32_t bytes;
    uint32_t pieces;
};

struct TtEthBenchResult {
    uint32_t nonce;
    uint32_t start; // Wall clock, low word, after the peer's hello.
    uint32_t end;   // Wall clock when every piece is credited and every peer piece has landed.
    uint32_t received;
    uint32_t sent;     // Progress, updated as it moves, for a host that finds the bench stuck.
    uint32_t credit;   // The peer's credit, as last read.
    uint32_t credited; // The credit this ERISC has sent the peer.
    uint32_t error;    // TT_ROUTE_ERROR_*, for a routed transfer that stopped.
};

// All-to-all over the Galaxy grid (erisc_a2a.cpp). Each chip sends `message` bytes to every other chip, `iterations`
// times. Messages live in the L1 of the chip's TT_A2A_WORKERS workers: the one to chip d at
// src_addr + d / TT_A2A_WORKERS * message on worker d % TT_A2A_WORKERS, the one from chip s at the same place under
// dst_addr. Pieces of up to slot_bytes - TT_ETH_TRAILER_BYTES travel line first, then around the ring; a piece that
// continues is copied from the inbound end's RX slot to the outbound end's TX slot over NoC 1. TX slots start at
// TT_ETH_TX_ADDR and RX slots at rx_addr, below TT_A2A_QUEUE_ADDR.
#define TT_A2A_MAX_CHIPS 32u
#define TT_A2A_WORKERS 8u
#define TT_A2A_CHANNELS 12u
#define TT_A2A_MAX_SLOTS 32u
#define TT_A2A_LOCAL 0xFFu
// An end sends its credit line once this many RX slots are done or this many pieces have landed.
#define TT_A2A_CREDIT_BATCH 4u
#define TT_A2A_LANDED_BATCH 1u
// Per inbound channel, the descriptors of pieces it hands this end to forward.
#define TT_A2A_QUEUE_ADDR 0x68000u
#define TT_A2A_QUEUE_BYTES (TT_A2A_CHANNELS * TT_A2A_MAX_SLOTS * 16u)
// Per RX slot, the tag of the piece an outbound end has copied out of it.
#define TT_A2A_FREED_ADDR (TT_A2A_QUEUE_ADDR + TT_A2A_QUEUE_BYTES)
// Staging for the descriptors this end posts (per RX slot) and the freed lines it posts (per TX slot).
#define TT_A2A_DESC_STAGE_ADDR (TT_A2A_FREED_ADDR + TT_A2A_MAX_SLOTS * 16u)
#define TT_A2A_FREED_STAGE_ADDR (TT_A2A_DESC_STAGE_ADDR + TT_A2A_MAX_SLOTS * 16u)
#define TT_A2A_END_ADDR (TT_A2A_FREED_STAGE_ADDR + TT_A2A_MAX_SLOTS * 16u)

// A piece's trailer: its tag, then where it goes.
struct TtA2aTrailer {
    uint32_t tag;
    uint32_t route; // Destination chip, source chip << 8, lane << 16.
    uint32_t offset;
    uint32_t bytes;
};

// Per end: loop passes, and the passes in which each step waited, for the host to profile the run.
#define TT_A2A_PROFILE_ADDR (TT_ETH_CONFIG_ADDR + 0x800u)
struct TtA2aProfile {
    uint32_t passes;
    uint32_t send_credit; // The peer had no free RX slot.
    uint32_t send_fill;   // The next TX slot's fill had not landed.
    uint32_t send_txq;    // The TX queue was busy.
    uint32_t fill_landed; // Every TX slot's piece was still on its way to the peer.
    uint32_t fill_ids;    // Every fill transaction id was in flight.
    uint32_t fill_empty;  // No forwarded or own piece was ready.
    uint32_t receive_empty;
    uint32_t done_wait; // The oldest RX slot was still landing or being forwarded.
    // RISCV cycles spent in each step over the run.
    uint32_t send_cycles, fill_cycles, receive_cycles, done_cycles, credit_cycles;
    // Summed over the pieces: a TX slot's fill to its send, its send to its landed count arriving, and an RX slot's
    // piece landing to the slot being done.
    uint32_t fill_latency, landed_latency, done_latency;
    uint32_t relay_fill_latency, relay_fills;  // The fills of forwarded pieces among them.
    uint32_t copy_latency, relay_copy_latency; // A fill's issue to its NoC read completing.
};

// The ends begin once every link's hello is through, `start` is posted, and the chip's wall clock has reached it.
struct TtA2aConfig {
    uint32_t nonce;
    uint32_t start;
    uint32_t chip;
    uint32_t channel; // This end's channel.
    uint32_t tx_slots;
    uint32_t rx_slots;
    uint32_t rx_addr;
    uint32_t slot_bytes;
    uint32_t message;
    uint32_t iterations;
    uint32_t src_addr;
    uint32_t dst_addr;
    uint32_t chips;
    uint32_t ring_channels;  // Mask of this chip's channels whose links are ring steps.
    uint32_t rx_pieces;      // Pieces that arrive on this end over the whole run.
    uint32_t tx_pieces;      // Pieces this end sends over the whole run, its own and forwarded.
    uint32_t relay_channels; // Mask of the channels whose pieces this end forwards.
    uint16_t workers[TT_A2A_WORKERS];
    uint8_t route[TT_A2A_MAX_CHIPS][2]; // Outbound channel per destination and lane, or TT_A2A_LOCAL.
};

// All-gather within groups of 8 chips (erisc_ag.cpp): a line, or a 4 x 2 block of two adjacent line positions on
// every ring step. Every chip's `message` bytes, at src_addr on src_worker, reach every other chip of its group, at
// dst_addr + position * message on dst_worker, `position` being the source's place in the group. A message's pieces of
// up to slot_bytes - TT_ETH_TRAILER_BYTES alternate between the two lanes of each neighbour pair. Each end sends one
// way on one lane: this chip's pieces of its lane, filled into its TX slots from TT_ETH_TX_ADDR, and the pieces other
// ends of the chip received and pushed into this end's relay rings at relay_addr. A piece's trailer carries the hops it
// takes after the peer: the receiving end pushes it on with one fewer, or, at a fan end, pushes every piece to both
// targets with TT_AG_FAR, which the target resolves by far_mask and its ring direction. Along a line a piece hops on to
// the line's end; in a block it crosses the line pair once, the ring to its neighbours, and the ring's far side in one
// direction. RX slots start at rx_addr and hold TT_AG_PUSH_BYTES more than a TX slot, for the push trailer. Result
// `end`: when every piece this end receives has landed and been pushed on.
#define TT_AG_MAX_SLOTS 32u
#define TT_AG_NONE 0xFFu
#define TT_AG_PUSH_TARGETS 2u
#define TT_AG_RELAY_RINGS 2u
// The hops of a piece that crosses the ring's far side in far_mask's direction and stops at its neighbour in the other.
#define TT_AG_FAR 0xFFu
// An end sends its credit line once this many RX slots are done or pieces have landed, or when no more have arrived.
#define TT_AG_CREDIT_BATCH 4u
// A pushed piece ends in 32 bytes, each half holding the push trailer, so both 16-byte write streams of the NoC write
// end with it (tt-isa-documentation WormholeB0/NoC/Ordering.md): once both halves read the tag, the piece has landed.
#define TT_AG_PUSH_BYTES 32u
#define TT_AG_PUSH_TAG 0x80000000u
// The lines each push target posts its count of relay slots freed to, and this end's stages for posting its own.
#define TT_AG_FREED_ADDR 0x68000u
#define TT_AG_FREED_STAGE_ADDR (TT_AG_FREED_ADDR + TT_AG_PUSH_TARGETS * 16u)
#define TT_AG_END_ADDR (TT_AG_FREED_STAGE_ADDR + TT_AG_RELAY_RINGS * 16u)

// A piece's trailer: its tag, its route, and where it lands in the source's message.
struct TtAgTrailer {
    uint32_t tag;
    uint32_t route;
    uint32_t offset;
    uint32_t bytes;
};

// A route holds the source's position, the hops after the peer, and the piece's index in its message.
static inline uint32_t ag_route(uint32_t position, uint32_t hops, uint32_t piece) {
    return position | hops << 8 | piece << 16;
}

static inline uint32_t ag_route_position(uint32_t route) {
    return route & 0xFFu;
}

static inline uint32_t ag_route_hops(uint32_t route) {
    return route >> 8 & 0xFFu;
}

static inline uint32_t ag_route_piece(uint32_t route) {
    return route >> 16;
}

// The ends begin once every link's hello is through, `start` is posted, and the chip's wall clock has reached it.
struct TtAgConfig {
    uint32_t nonce;
    uint32_t start;
    uint32_t channel; // This end's channel.
    uint32_t lane;
    uint32_t position; // This chip's place in its group.
    uint32_t slot_bytes;
    uint32_t tx_slots;
    uint32_t rx_slots;
    uint32_t rx_addr;
    uint32_t relay_slots; // Per relay ring, every end's, from relay_addr, each slot_bytes + TT_AG_PUSH_BYTES.
    uint32_t relay_addr;
    uint32_t message;
    uint32_t tx_pieces; // This chip's pieces of the lane and those it carries on.
    uint32_t rx_pieces;
    uint32_t src_worker;
    uint32_t src_addr;
    uint32_t dst_worker;
    uint32_t dst_addr;
    uint32_t direction; // Around the ring, 0 or 1, or TT_AG_NONE for an end off the ring.
    uint32_t own_hops;  // The hops this chip's pieces take after the peer, or TT_AG_FAR.
    uint32_t far_mask;  // Bit p set: piece p crosses the ring's far side in direction 1, else in direction 0.
    uint32_t fan;
    uint32_t push[TT_AG_PUSH_TARGETS];      // The target ends' channels, or TT_AG_NONE.
    uint32_t push_ring[TT_AG_PUSH_TARGETS]; // The relay ring this end fills at each target.
    uint32_t relays;                        // Relay rings here, each sent before the next and before own pieces.
    uint32_t producer[TT_AG_RELAY_RINGS];   // The end filling each relay ring, and its freed line for this end.
    uint32_t producer_line[TT_AG_RELAY_RINGS];
};

// Static-schedule transfer (erisc_xfer.cpp): every piece of a collective has its own slots for the run, so an end needs
// no credit, and the host lists each end's work in order. A piece is its payload, a multiple of 32 bytes, then a
// 32-byte tail of two 16-byte lines: the first starts with the piece's `ready` word, the second with its tag, unique
// within the run; relays forward the slot as it is, tail included, and a piece longer than a NoC packet goes, pushed or
// landed with its tail, as its payload, then its tail once the payload is acknowledged (the packets of one write land
// in any order, NoC/Ordering.md). An end sends up to TT_XFER_STREAMS streams to its peer, each a list of TtXferTx in
// order: its own pieces, which their producers write into the end's L1, and the pieces each other end of the chip
// pushes into it. A piece is ready to send once its tail lines hold `ready` and the tag. A single producer writes the
// tag as both (a NoC write streams each 16-byte half of every 32 bytes in order, tt-isa-documentation
// WormholeB0/NoC/Ordering.md); several write their parts, then each adds one to the first line with a NoC atomic once
// its writes have landed, `ready` being their count, with the tag preset. The peer takes each stream in order into its
// RX slots, listed as TtXferRx: a piece has landed once its last tail line holds the tag (transfers on one TX queue
// land in order, erisc.h), and is then written to its landing worker, if any (land_bytes: its payload, or with its tail
// for a worker that watches it land), and pushed whole to up to three other ends of the chip. Result `end`: when every
// landing this end made has been acknowledged.
#define TT_XFER_TRACKS 3u
#define TT_XFER_STREAMS 4u
#define TT_XFER_TAIL_BYTES 32u
#define TT_XFER_PUSHES 3u
#define TT_XFER_NONE 0xFFFFFFFFu
// An end runs up to TT_XFER_RUNS transfers, those whose config holds a nonce, on TT_XFER_TRACKS tracks at once: the
// static transfers in order on track 0 and the routed ones (TtXferConfig routed, idle ones too) in order on the track
// their config names, each yielding to the others wherever it waits. Transfer r's config is at TT_XFER_CONFIG_ADDR(r),
// its TX and RX lists in the TT_XFER_LIST_BYTES from TT_XFER_LIST_ADDR(r), and its result at TT_XFER_RESULT_ADDR(r).
// The end copies a transfer's config and lists into its local data RAM once its start is posted, so they can be written
// while it runs the ones before, and sends its pieces once the peer is done with the track's one before (a line per
// transfer at TT_ETH_HELLO_ADDR, a routed track's at its TT_ROUTE_HELLO_ADDR). Slots from TT_ETH_TX_ADDR to
// TT_XFER_SLOTS_END, or for a launch of `runs` transfers to TT_XFER_SLOTS_END_OF(runs), past its lists; the tracks'
// are disjoint, and a transfer's may overlap the track's one before's when, on each chip, its starts are posted and
// its producers write only after every end has left that one's result. Its RX slots alone may overlap the one before's
// regardless: the peer's hello orders them. A launch runs
// its first `looped` transfers once per layer (TtXferLoop, after the configs): layer l's tags, single producers'
// `ready` words and result nonces are the lists' and configs' plus l * step, its lines count on from the layer
// before's, and an end clears a transfer's posted start once it has taken it, so that each layer's is posted afresh.
// The last `lead` of them also run once before the first layer, as layer -1 (tags and nonces less one step). A looped
// transfer may skip the first or the last layer (skip_first, skip_last), as when a layer's transfers carry the layer
// before's last ones. The rest run once after the last layer, with its tags and nonces. All of it repeats `steps`
// times, step s's tags and nonces s * (layers + 1) * step past the first's. A transfer that leaves the end out
// (`idle`) takes no start: only its result and line. Tags and nonces keep a phase in bits 26 to 31 and count in the 26
// bits below, which wrap (tt_nonce_add), so that a launch runs as many steps as it likes. A transfer of `rounds` rounds
// (TtEp32SizeJob) runs that many times in turn, a line and a posted start each, with the lists and config posted
// afresh; round r leaves its result with the transfer's nonce less rounds - 1 - r, so only the last leaves the nonce,
// and takes its lists' tags r * round_step on, so that a slot's tag from the round before never passes for its own.
// Transfers joined to the one before (TtXferLoop joined) run as a group, round by round: the group's round r runs round
// r - lag of each in turn (TtXferLoop lags), those in its rounds, so that a wave's transfers each run before the next
// wave's, a lagged one's that many waves later.
// A transfer of `waves` waves runs its lists that many times in one run, pipelined: wave w's tags are the lists' plus
// w * wave_step, its TX and RX slots and pushes lie (w % slot_sets) * slot_stride on, and an odd wave's landings
// land_parity on. Each stream runs through the waves on its own. An end sends stream s's wave w (w >= slot_sets) once
// the peer's credit line (TT_ETH_CREDIT_ADDR, {waves received, nonce}, byte s: stream s's) shows the stream's wave
// w - slot_sets landed and pushed on, so a transfer runs at most TT_XFER_WAVES_MAX waves, and lands and pushes wave w
// once its pushes' target streams have sent wave w - slot_sets (their ends' sent lines). Once the peer's credit shows a
// stream's wave landed (the TX queue reads a piece after its command is done), an end writes {waves sent, nonce}, byte
// s: stream s's, to its own sent line and to that of each end of the chip in sent_notify (bit c: channel c), at
// TT_XFER_SENT_ADDR(its channel): wave w's producers write once it shows wave w - slot_sets sent. With `refeed`
// (benches), an end re-presents
// its own streams' pieces (own_streams, bit s: stream s) for wave w + slot_sets once the stream's wave w is sent so,
// payload unchanged.
#define TT_XFER_RUNS 6u
#define TT_XFER_WAVES_MAX 255u
#define TT_NONCE_COUNT_MASK 0x03FFFFFFu
constexpr uint32_t tt_nonce_add(uint32_t nonce, uint32_t offset) {
    return (nonce & ~TT_NONCE_COUNT_MASK) | ((nonce + offset) & TT_NONCE_COUNT_MASK);
}
// The first piece tag of link direction `direction` (an index of the sending ends) under `nonce`: each direction has
// TT_PUMP_TAG_PIECES tags of its own.
#define TT_PUMP_TAG_PIECES (1u << 17)
constexpr uint32_t tt_pump_tag(uint32_t nonce, uint32_t direction) {
    return tt_nonce_add(nonce, (direction + 1u) * TT_PUMP_TAG_PIECES);
}
// The tag of a direction's piece `count` from the direction's first tag `first` (tt_pump_tag): the count wraps inside
// the direction's own tags, so a launch runs on past TT_PUMP_TAG_PIECES pieces a direction. A ring's slot holds a
// tail of one of its direction's last pieces, as many as the ring has slots, and a tag comes again
// TT_PUMP_TAG_PIECES pieces on: a ring of fewer slots than that (tt_pump_ring_wraps) holds no tail a wrap old.
constexpr uint32_t tt_pump_piece_tag(uint32_t first, uint32_t count) {
    return tt_nonce_add(first, count & (TT_PUMP_TAG_PIECES - 1u));
}
constexpr bool tt_pump_ring_wraps(uint32_t slots) {
    return slots != 0u && slots < TT_PUMP_TAG_PIECES;
}
static_assert((TT_PUMP_TAG_PIECES & (TT_PUMP_TAG_PIECES - 1u)) == 0u &&
              tt_pump_piece_tag(tt_pump_tag(0u, 0u), TT_PUMP_TAG_PIECES + 5u) == tt_pump_tag(0u, 0u) + 5u &&
              tt_pump_piece_tag(tt_pump_tag(0u, 0u), TT_PUMP_TAG_PIECES - 1u) + 1u == tt_pump_tag(0u, 1u));
// Whether nonce `a`'s count is before `b`'s, within half the count's range.
constexpr bool tt_nonce_before(uint32_t a, uint32_t b) {
    return int32_t((a - b) << 6) < 0;
}
#define TT_XFER_LIST_BYTES 0x1000u
#define TT_XFER_CONFIG_ADDR(run) (TT_ETH_CONFIG_ADDR + (run) * uint32_t(sizeof(TtXferConfig)))
#define TT_XFER_LIST_ADDR(run) (TT_ETH_LINES_ADDR - ((run) + 1u) * TT_XFER_LIST_BYTES)
#define TT_XFER_RESULT_ADDR(run) (TT_ETH_RESULT_ADDR + (run) * 32u)
#define TT_XFER_SLOTS_END_OF(runs) TT_XFER_LIST_ADDR((runs) - 1u)
#define TT_XFER_SLOTS_END TT_XFER_SLOTS_END_OF(TT_XFER_RUNS)

// A profile of transfer `run` (TtXferTrace), when the host asks for one: each end leaves a TtXferEvent per piece it
// sends and per piece it sees land, up to the region's end, and then their count. Run TT_XFER_NONE traces nothing.
#define TT_XFER_SENT_ADDR(channel) (TT_ETH_LINES_ADDR + TT_ETH_LINES_BYTES + (channel) * 16u)
// Routed track t's lines (1 <= t < TT_XFER_TRACKS): the peer's hello, the peer's credit, the landing consumer's credit,
// the stage this end's hello goes out from, then the freed line of each channel's end pushing into this one.
#define TT_ROUTE_LINES_BYTES ((4u + TT_A2A_CHANNELS) * 16u)
#define TT_ROUTE_LINES_ADDR(t) (TT_XFER_SENT_ADDR(TT_A2A_CHANNELS) + ((t) - 1u) * TT_ROUTE_LINES_BYTES)
#define TT_ROUTE_HELLO_ADDR(t) TT_ROUTE_LINES_ADDR(t)
#define TT_ROUTE_CREDIT_ADDR(t) (TT_ROUTE_LINES_ADDR(t) + 16u)
#define TT_ROUTE_LAND_CREDIT_ADDR(t) (TT_ROUTE_LINES_ADDR(t) + 32u)
#define TT_ROUTE_HELLO_STAGE(t) (TT_ROUTE_LINES_ADDR(t) + 48u)
#define TT_ROUTE_FREED_ADDR(t, channel) (TT_ROUTE_LINES_ADDR(t) + 64u + (channel) * 16u)
#define TT_XFER_TRACE_ADDR TT_ROUTE_LINES_ADDR(TT_XFER_TRACKS)
#define TT_XFER_TRACE_END TT_ETH_CONFIG_ADDR
#define TT_XFER_EVENT_SEND 1u
#define TT_XFER_EVENT_LAND 2u
struct TtXferTrace {
    uint32_t run;
    uint32_t count;
    uint32_t pad[2];
};
struct TtXferEvent {
    uint32_t time; // Wall clock, low word.
    uint32_t what; // kind << 24 | stream << 16 | the stream's entries left after this one.
};

struct TtXferTx {
    uint32_t src;   // The slot in this end's L1.
    uint32_t dst;   // The peer's RX slot.
    uint32_t bytes; // Payload and tail.
    uint32_t ready;
    uint32_t tag;
};

struct TtXferRx {
    uint32_t slot;
    uint32_t bytes; // Payload.
    uint32_t tag;
    uint32_t land_coord; // NoC 1, or TT_XFER_NONE.
    uint32_t land_addr;
    uint32_t land_bytes;
    uint32_t push_coord[TT_XFER_PUSHES]; // tt_xfer_push, or TT_XFER_NONE.
    uint32_t push_addr[TT_XFER_PUSHES];
};
static_assert(sizeof(TtXferRx) == 48u);

// A push's ETH tile and the stream of that end it feeds, whose sent waves free the push's slots.
constexpr uint32_t tt_xfer_push(uint32_t coord, uint32_t stream) {
    return coord | stream << 16;
}
constexpr uint32_t tt_xfer_push_tile(uint32_t push) {
    return push & 0xFFFFu;
}
constexpr uint32_t tt_xfer_push_stream(uint32_t push) {
    return push >> 16;
}

struct TtXferConfig {
    uint32_t nonce;
    uint32_t start;
    uint32_t tx_streams;
    uint32_t tx_list[TT_XFER_STREAMS];
    uint32_t tx_count[TT_XFER_STREAMS];
    uint32_t rx_streams;
    uint32_t rx_list[TT_XFER_STREAMS];
    uint32_t rx_count[TT_XFER_STREAMS];
    uint32_t idle;
    uint32_t rounds; // 0 for one.
    uint32_t waves;
    uint32_t wave_step;
    uint32_t slot_sets;
    uint32_t slot_stride;
    uint32_t land_parity;
    uint32_t sent_notify;
    uint32_t refeed;
    uint32_t own_streams;
    uint32_t round_step;
    uint32_t
        routed; // A routed transfer's track (TtRouteConfig), with no streams, waves or rounds of its own; 0 static.
};
static_assert(sizeof(TtXferConfig) % 16u == 0);

#define TT_XFER_LOOP_ADDR TT_XFER_CONFIG_ADDR(TT_XFER_RUNS)
struct TtXferLoop {
    uint32_t layers;
    uint32_t step;
    uint32_t looped;
    uint32_t lead;
    uint32_t steps;
    uint32_t joined;                // Bit r: transfer r runs its rounds in turn with the one before's, round by round.
    uint32_t skip_first, skip_last; // Bit r: looped transfer r skips the first layer, or the last.
    uint32_t lags; // Bits 4r to 4r + 3: joined transfer r's lag, running its round i in its group's round i + lag.
};
#define TT_XFER_LAG_BITS 4u
static_assert(TT_XFER_RUNS * TT_XFER_LAG_BITS <= 32u);
static_assert(sizeof(TtEthBenchResult) <= 32u &&
              TT_XFER_RESULT_ADDR(TT_XFER_RUNS) <= TT_ETH_LINES_ADDR + TT_ETH_LINES_BYTES &&
              TT_XFER_LOOP_ADDR + sizeof(TtXferLoop) <= TT_ETH_FW_ADDR);
static_assert(TT_XFER_TRACE_ADDR + sizeof(TtXferTrace) < TT_XFER_TRACE_END);

// Routed transfer (erisc_xfer.cpp, TtXferConfig routed): rows of row_bytes whose 32-byte tail (TtRouteTail) carries
// their destination, so that an end needs no lists. Its config is a TtRouteConfig at the transfer's
// TT_XFER_LIST_ADDR. Each TX stream of an end has one feeder, the chip's producers or one other end of the chip that
// pushes into it, and a ring of `slots` slots (its link's, both ways) of slot_bytes here, each a row and its tail
// (row_bytes + TT_XFER_TAIL_BYTES) padded to a 64-byte multiple, as DRAM takes NoC writes; a stream's piece p (rows
// and markers, counted over the run) takes slot p % slots here and in the peer's RX ring for the stream, its tag the
// transfer's nonce plus p in both tail lines. The end sends it once the peer's credit line (its track's
// TT_ROUTE_CREDIT_ADDR, each RX stream's pieces taken, 16 bits each: {s0 | s1 << 16, nonce, s2 | s3 << 16}) shows the
// peer's slot free, and writes {freed, nonce} to the stream's feeder at freed_addr on freed_coord as the peer takes
// them: the feeder writes piece p once freed passes p - slots. The peer takes a piece once its landing or push has read
// it out. An end takes each RX stream's pieces in order: a row whose dest is this chip lands, any other goes to the TX
// stream of route[dest][lane] (a push) once that stream's freed line here shows its slot free, its tail's tag
// renumbered for that stream. A row's kind holds its wave. Markers close a wave: a feeder writes one after its wave's
// last row, and once every RX stream has given wave w's, the end writes one into each push's stream and lands one if it
// has a land ring. An end takes no RX stream's piece past its marker w until every RX stream has given it, so every
// stream carries its rows in wave order, each wave closed by its marker. The run ends once every RX stream has given
// its last wave's marker, every TX stream has sent its own and every landing and push is acknowledged. Landing: with
// land_slots, the rows and markers this end lands take a ring of its own on land_coord, landed piece k at land_addr +
// (k % land_slots)
// * slot_bytes, its tail's tags renumbered nonce + k, once the consumer's {taken, nonce} at the track's
// TT_ROUTE_LAND_CREDIT_ADDR shows the slot free. Without, a row lands at land_addr + its `place`, its tags renumbered
// nonce + its wave, and markers do not land: the places hold land_sets waves, so a row of wave v lands once the
// consumer's {freed, nonce} there shows more than v - land_sets waves freed. Wave order keeps that free of deadlock: a
// held row waits only on earlier waves, none of which is behind it. A tree row (route TT_ROUTE_TREE | lane << 8)
// goes to every chip of its tail's `dests` mask: an end sends it on to each push whose subtree (the dests route takes
// through it on the row's lane) holds some of them, and lands it if it holds this chip, each copy's dests cut to that
// branch's. Tree rows land only in a land ring.
#define TT_ROUTE_STREAMS TT_XFER_STREAMS
#define TT_ROUTE_PUSHES TT_XFER_PUSHES
#define TT_ROUTE_LAND 0xFFu
#define TT_ROUTE_NONE 0xFEu // A dest and lane no row takes from this end.
#define TT_ROUTE_TREE 0x10000u
#define TT_ROUTE_KIND_ROW 1u  // | wave << 8.
#define TT_ROUTE_KIND_MARK 2u // | wave << 8.
#define TT_ROUTE_ERROR_NONE 0u
#define TT_ROUTE_ERROR_ROUTE 1u // A row whose route this end has no push for.
// Stages: the peer's credit, each TX stream's freed line, and a marker's tail for each push and the landing.
#define TT_ROUTE_STAGE_BYTES (16u + TT_ROUTE_STREAMS * 16u + (TT_ROUTE_PUSHES + 1u) * TT_XFER_TAIL_BYTES)

// Pump (erisc_pump.cpp): ERISC1 moves whole pieces of piece_bytes over
// its link and nothing else. TX: a producer claims pieces k to k + n - 1 by adding n to the word at TT_PUMP_CLAIM_ADDR
// with a NoC atomic (its old value is k), then writes piece k into slot k % tx_slots of the ring at tx_ring (slots
// slot_bytes apart), tagged tt_pump_piece_tag(tx_tag, k) in both lines of the piece's last TT_XFER_TAIL_BYTES, the tail
// landing last (one NoC write, or the payload and then the tail on one static virtual channel). The pump sends it on TX
// queue 0 into slot k % rx_slots of the peer's RX ring at peer_rx_ring once the peer's credit leaves room, and writes
// {credit, nonce} to each producer's producer_addr on producer_coord as the credit comes (staged at
// TT_PUMP_STAGE_ADDR(p)), the producers reusing slots the credit has passed. RX: the peer's pieces land in order in the
// rx_slots slots at rx_ring, each counted once its tail is tagged (RX queue 0's byte count runs ahead of what is in
// L1) by its tag from rx_tag on, and {landed, nonce} goes to hub_addr on hub_coord as the count grows; the hub's
// {taken, nonce} at TT_PUMP_TAKEN_ADDR goes on to the peer's TT_ETH_CREDIT_ADDR on TX queue 1. The pump runs without
// counts: once the run's nonce shows at TT_PUMP_STOP_ADDR (posted when no producer claims any more), it ends as soon as
// every piece claimed is sent and credited, every producer has its last credit and every arrived piece is taken, its
// TtPumpResult at TT_ETH_RESULT_ADDR. It starts once the
// peer's hello has come and the wall clock has reached `start`, which the host posts after the release. Each link
// direction tags its pieces in a range of its own (tt_pump_tag), so that a piece retagged for one pump never shows
// another's tag.
#define TT_PUMP_TAKEN_ADDR (TT_ETH_LINES_ADDR + 0x20u)
#define TT_PUMP_CLAIM_ADDR (TT_ETH_LINES_ADDR + 0x30u)
#define TT_PUMP_STOP_ADDR (TT_ETH_LINES_ADDR + 0xC0u)
#define TT_PUMP_PRODUCERS 8u
#define TT_PUMP_STAGE_ADDR(p) (TT_ETH_LINES_ADDR + TT_ETH_LINES_BYTES + (p) * 16u)
struct TtPumpConfig {
    uint32_t nonce;
    uint32_t start;
    uint32_t tx_tag;
    uint32_t rx_tag;
    uint32_t tx_ring;
    uint32_t tx_slots;
    uint32_t peer_rx_ring;
    uint32_t rx_ring;
    uint32_t rx_slots;
    uint32_t slot_bytes;
    uint32_t piece_bytes;
    uint32_t producers;
    uint32_t producer_coord[TT_PUMP_PRODUCERS];
    uint32_t producer_addr[TT_PUMP_PRODUCERS];
    uint32_t hub_coord;
    uint32_t hub_addr;
    // Where every count starts (sent, credit, landed and the rest; the claim word is the host's to set alike): 0 in
    // service, 2^32 - n under TT_LAB_FABRIC_COUNT_START (tt_npf_cast.cpp), so that a test reaches the counts' wrap
    // in seconds.
    uint32_t count_base;
};

// Times are wall clock low words; the counts are progress, for a host that finds the pump stuck.
struct TtPumpResult {
    uint32_t nonce;
    uint32_t start;
    uint32_t end;         // Every piece sent and credited, and every peer piece taken.
    uint32_t first, last; // The first and the last of the peer's pieces in.
    uint32_t sent, credit, landed, credited;
};

struct TtRouteTail {
    uint32_t tag;   // As `ready`, the first line's first word.
    uint32_t route; // dest | lane << 8 (a pump hub's own row: its tree class).
    uint32_t meta;  // The consumer's, carried as it is.
    uint32_t place; // Where a row lands without a land ring.
    uint32_t tag2;  // The tag again.
    uint32_t kind;
    uint32_t dests; // A tree row's chips.
    uint32_t time;  // A pump hub's own row: its release, wall clock ticks from the job's start; landed: the landing's.
};
static_assert(sizeof(TtRouteTail) == TT_XFER_TAIL_BYTES);

struct TtRouteTx {
    uint32_t ring;      // Its slots here.
    uint32_t peer_ring; // The peer's RX ring for it.
    uint32_t freed_coord;
    uint32_t freed_addr;
};

struct TtRoutePush {
    uint32_t coord;      // The ETH tile of the end whose TX stream this end feeds.
    uint32_t ring;       // That stream's ring there.
    uint32_t freed_line; // Where that end writes the stream's {freed, nonce} here.
    uint32_t slots;      // That ring's.
};

struct TtRouteConfig {
    uint32_t chip;
    uint32_t waves;
    uint32_t slots;
    uint32_t row_bytes;
    uint32_t tx_streams;
    uint32_t rx_streams;
    uint32_t pushes;
    uint32_t stage;
    uint32_t land_coord;
    uint32_t land_addr;
    uint32_t land_slots;
    uint32_t land_sets;
    uint32_t slot_bytes;
    uint32_t rx_ring[TT_ROUTE_STREAMS];
    TtRouteTx tx[TT_ROUTE_STREAMS];
    TtRoutePush push[TT_ROUTE_PUSHES];
    uint8_t route[TT_A2A_MAX_CHIPS][2];   // Per dest and lane: TT_ROUTE_LAND, TT_ROUTE_NONE or a push.
    uint32_t subtree[TT_ROUTE_PUSHES][2]; // Per push and lane, the dests route takes through it.
};
static_assert(sizeof(TtRouteConfig) <= TT_XFER_LIST_BYTES);

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A pipeline's passes laid while it runs: a live loop's part that is no device's.
// Host only, and no call after the constructor allocates.
//
// A run is `passes` passes, the count its chips' jobs take. Requests arrive among them, each with ids its caller
// keeps until it is admitted. A request is admitted once no earlier one waits for its reader on the stream it would
// end on (one unread request a stream, below), while the
// passes before the run's tail hold its rows with those that wait (holds); its stream's kept position at its end is
// then held (NpfReplayStore::hold) until its
// state is read, so the place, its pages and its window there stay that stream's whatever other requests take. A pass
// is laid when a stream waits. With nothing waiting none is: with streams a layer's plan starts an expert stream's
// sums once its units tiles have answered (npf_fw.cpp), so a request's last pass leaves the chips with no pass behind
// it. A request's state is its reader's once the last pass with rows of its stream has left the chips. The run's last
// `tail` passes are the filler's alone from position 0, whatever waits, so what the chips' benches check of the last
// pass is known before the run. The passes before them that no request took are the filler's too, laid once the
// feeder is closing and every request is read.
//
// A run told to stop (stop) lays no filler: the requests it holds are laid and read, and it is finished short of its
// passes (early) once every pass laid has left the chips. Its chips' jobs still wait for the rest of the count they
// took, so they are their host's to end, and its last pass is not the one the chips' benches check.
//
// One unread request a stream. By NpfReplayStore::admit a request does one of three things to the streams of its
// key: it goes on in a stream from the stream's last end (`whole`), which then has a kept position more and rows
// laid in its place; it ends at a kept position of a stream, lays nothing and has that stream's place read; or it
// starts a stream in a place of its own, from nothing or from a copy of another stream's kept position, and adds no
// kept position to any other. A reader's hold keeps its kept position from being dropped (npf_replay_keep), and a
// stream of the limits' `kept` positions has rings for three more (npf_replay_rings: npf_replay_free_ring throws
// past them) and room for npf_replay_kept_most + 1: a session's turns admitted as they came would each hold one
// more of its stream's while unread. So a request of the first two kinds waits while an earlier request admitted
// to that stream is not read (NpfReplayStore::ends_on, `busy`), and of those that wait for one stream the earliest
// to arrive is admitted first. Then a stream has one reader's hold at the most; the end a request goes on from is
// not held, and is dropped for the new one where the stream keeps too many; a stream keeps `kept` positions at the
// most after every admit, as with no reader; and no rows are laid in a place between a request's last pass and
// its read. A request of the third kind is admitted as it arrives, whatever of its key is unread: its copy pins
// its source's kept position until it is made (NpfReplayEnd's pins) and adds none, and may be made of a stream
// whose request is being read. A held stream is not idle (NpfReplayStore::idle): no request takes its place, so
// the place stands for the stream while it is busy. Keys are the store's: a request shares rows with streams of
// its key alone.

#pragma once

#include "npf/npf_replay.h"

enum class NpfLiveStage : uint32_t {
    arrived, // Not admitted: an earlier request waits for its reader on the stream it would end on.
    waiting, // Admitted, with rows to lay.
    laid,    // Its rows are in passes, the last of them `last`.
    read,    // Its state is read.
    not_run, // The store runs nothing for it: `did` says why.
    late,    // It came once the passes before the run's tail no longer held its rows.
};
struct NpfLiveRequest {
    NpfReplayRequest request;
    NpfLiveStage stage;
    NpfReplayAdmitted did;
    // The first pass with rows of it, and the last with rows of its stream to its end; none: it had none to lay.
    uint32_t first, last;
    // On its caller's clock: when it arrived, was admitted and was read.
    double arrived, admitted, read;
    // Its caller's word for it.
    uint32_t ticket;
};

struct NpfLive {
    static constexpr uint32_t none = NpfReplayStore::none;
    NpfReplayStore store;
    const uint32_t passes, tail;
    // In the order they arrived. Those before `settled` are read or not run.
    std::vector<NpfLiveRequest> requests;
    size_t settled = 0;
    // By place: whether a request admitted to its stream is not read.
    std::vector<uint8_t> busy;
    // The passes that have left the chips.
    uint32_t left = 0;
    // Told to stop: no filler is laid from here.
    bool stopped = false;

    NpfLive(const NpfReplayLimits &limits, const NpfReplayRequest &filler, uint32_t passes_in, uint32_t tail_in,
            size_t most_requests)
        : store(limits, filler), passes(passes_in), tail(tail_in), busy(store.streams.size()) {
        if (tail == 0u || passes <= tail || uint64_t(tail) * limits.pass_rows > store.filler_room ||
            limits.host != 0u || limits.gap != 0u) {
            throw std::invalid_argument(
                "npf live: a run of " + std::to_string(passes) + " passes with a tail of " + std::to_string(tail) +
                ": more passes than a tail of one or more, the tail's "
                "rows within the filler's " +
                std::to_string(store.filler_room) + " tokens, and a store with no room off the chips and no gap");
        }
        requests.reserve(most_requests);
    }
    // The passes before the tail.
    uint32_t body() const {
        return passes - tail;
    }
    static bool settles(NpfLiveStage stage) {
        return stage == NpfLiveStage::read || stage == NpfLiveStage::not_run || stage == NpfLiveStage::late;
    }
    void settle() {
        while (settled < requests.size() && settles(requests[settled].stage)) {
            ++settled;
        }
    }
    // Whether every request that arrived is read or not run.
    bool quiet() const {
        return settled == requests.size();
    }
    // Forgets the settled requests: a server's run takes more of them than it holds at once.
    void forget() {
        std::erase_if(requests, [](const NpfLiveRequest &r) { return settles(r.stage); });
        settled = 0;
    }
    // Whether the passes before the tail hold a request's rows with those that wait: its rows are its end's at the
    // most, and none where the store runs nothing of it. A pass lays a pass's rows of the waiting streams, or else
    // a segment of each, which ends at one of its kept positions.
    bool holds(const NpfReplayRequest &r) const {
        uint64_t rows = npf_replay_request_end(r.count, store.limits.margin, store.chunk);
        if (rows == 0u || rows > store.limits.most_tokens) {
            return true;
        }
        for (uint32_t place : store.waiting) {
            rows += npf_replay_end(store.streams[place]) - store.streams[place].next;
        }
        const uint32_t rows_a_pass = store.limits.pass_rows;
        const uint64_t most =
            (rows + rows_a_pass - 1u) / rows_a_pass + uint64_t(store.waiting.size() + 1u) * (store.limits.kept + 1u);
        return store.pass.number + most <= body();
    }
    // A request, at `now`, with its caller's word for it.
    void arrive(const NpfReplayRequest &r, double now, uint32_t ticket) {
        if (requests.size() == requests.capacity()) {
            throw std::invalid_argument("npf live: a request of key " + std::to_string(r.key) + " after " +
                                        std::to_string(requests.size()) + ", past the run's " +
                                        std::to_string(requests.capacity()) + " requests");
        }
        requests.push_back({r, NpfLiveStage::arrived, {}, none, none, now, 0.0, 0.0, ticket});
    }
    // A waiting request whose stream's rows are laid to its end: the last pass with rows of the place, or a copy of
    // them, is the one to leave the chips before its reader.
    void lay(NpfLiveRequest &r) {
        if (store.streams[r.did.place].next < r.did.end) {
            return;
        }
        r.stage = NpfLiveStage::laid;
        r.last = store.used[r.did.place];
    }
    // Whether a request waits for the read of an earlier one: of the stream it would end on as the streams are now.
    bool waits(const NpfReplayRequest &r) {
        const uint32_t on = store.ends_on(r);
        return on != none && busy[on];
    }
    // Admits the requests that may be, in the order they arrived.
    void admit(double now) {
        for (size_t at = settled; at < requests.size(); ++at) {
            NpfLiveRequest &r = requests[at];
            if (r.stage != NpfLiveStage::arrived || waits(r.request)) {
                continue;
            }
            if (!holds(r.request)) {
                r.stage = NpfLiveStage::late;
                continue;
            }
            r.did = store.admit(r.request);
            r.admitted = now;
            if (r.did.place == none) {
                r.stage = NpfLiveStage::not_run;
                continue;
            }
            store.hold(r.did.place, r.did.end);
            busy[r.did.place] = 1u;
            r.stage = NpfLiveStage::waiting;
            lay(r);
        }
        settle();
    }
    // The next pass to post, or null when none is due. With `closing` no more requests come.
    const NpfReplayLaid *next_pass(bool closing) {
        const uint32_t number = store.pass.number;
        if (number == passes) {
            return nullptr;
        }
        const bool lays = number < body() && store.waits();
        const bool fills = !stopped && (number >= body() || (closing && quiet()));
        if (!lays && !fills) {
            return nullptr;
        }
        if (number == body()) {
            store.filler_over();
        }
        const NpfReplayLaid &laid = lays ? *store.next_pass() : store.close();
        for (size_t at = settled; at < requests.size(); ++at) {
            NpfLiveRequest &r = requests[at];
            if (r.stage != NpfLiveStage::waiting) {
                continue;
            }
            const bool rows =
                std::ranges::any_of(laid.segments, [&](const NpfReplaySegment &g) { return g.place == r.did.place; });
            r.first = rows && r.first == none ? laid.number : r.first;
            lay(r);
        }
        return &laid;
    }
    // Every pass before pass `count` has left the chips.
    void leave(uint32_t count) {
        store.leave(count);
        left = count;
    }
    // A request whose state may be read off the chips, or null.
    NpfLiveRequest *readable() {
        for (size_t at = settled; at < requests.size(); ++at) {
            NpfLiveRequest &r = requests[at];
            if (r.stage == NpfLiveStage::laid && (r.last == none || r.last < left)) {
                return &r;
            }
        }
        return nullptr;
    }
    // The ring of a readable request's place that holds its window at its end.
    uint32_t ring(const NpfLiveRequest &r) {
        return store.kept_at(r.did.place, r.did.end).ring;
    }
    // A readable request's state is read, at `now`: its stream is the store's to give up again.
    void read(NpfLiveRequest &r, double now) {
        store.release(r.did.place, r.did.end);
        busy[r.did.place] = 0u;
        r.stage = NpfLiveStage::read;
        r.read = now;
        settle();
    }
    // The run is told to stop.
    void stop() {
        stopped = true;
    }
    // Whether every pass of the run is laid, or with a stop every request's, and has left the chips, and no request
    // waits for its reader.
    bool finished() {
        const bool laid = stopped ? quiet() : store.pass.number == passes;
        return laid && left == store.pass.number && readable() == nullptr;
    }
    // Whether the run ends short of its passes.
    bool early() const {
        return store.pass.number != passes;
    }
};

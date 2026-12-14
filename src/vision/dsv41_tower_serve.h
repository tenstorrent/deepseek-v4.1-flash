// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The image tower as a server of its own: the serving front asks it the spans of
// a request's images on a loopback port and relays them to the request's maker, so the front holds no image, no
// row and no thread of the tower's, and a text request meets nothing of an image's work. On another host than the
// front's it is reached through a forwarded loopback port, as a decode server is.
//
// An ask and its answer are dsv41_image_wire.h's. The spans wait in the connection for as long as the asker leaves
// them there: the front takes them when its request's maker runs.
//
// Images go through the tower one at a time in the asks' order, on the tower's threads; an image's span is kept by
// its ask's tenant and the SHA-256 of its bytes, so a session's later turns and a prompt sent again cost the
// image's read and no tower, and no answer's time tells a tenant what another sent.
// An image's bytes are parsed here and nowhere else on the host (dsv41_image.h).
//
// Two threads beside the tower's own: the caller of run(), which owns the connections, and one that computes.
// Nothing allocates after the constructor.

#pragma once

#include "vision/dsv41_image.h"
#include "vision/dsv41_image_wire.h"
#include "vision/dsv41_tower.h"

#include <cstddef>
#include <cstdint>
#include <memory>

struct Dsv41TowerServeRules {
    const Dsv41TowerTensors *tensors; // Read by the constructor alone.
    Dsv41TowerOptions tower;
    size_t connections;  // Asks at once, waiting, computed or with spans not taken: one more is closed as it is taken.
    size_t images;       // An ask's images.
    size_t source_bytes; // An ask's sources' texts in all.
    size_t pixels;       // An image's pixels (Dsv41ImageWork).
    size_t spans;        // Spans kept, 10.5 MB each at most: connections * images at least.
    uint32_t idle_ms;    // An ask that brings no byte it owes, or an answer the asker takes no byte of.
    int log_fd;          // Where the log's lines go, numbers and names alone; -1: nowhere.
};

struct Dsv41TowerServeCounts {
    size_t asks;                                    // Whole asks taken.
    size_t images;                                  // Images told with no error.
    size_t kept;                                    // Of them, those whose span the tenant had kept: no tower ran.
    size_t refused[size_t(Dsv41ImageError::count)]; // Images refused, by their error.
    size_t answered;                                // Asks whose answer the asker took to its last byte.
    size_t gone;                                    // Connections the asker closed before that.
    size_t malformed;                               // Connections closed for bytes that are no ask, or past one.
    size_t idle;                                    // Connections closed at idle_ms.
    size_t full;                                    // Connections closed as taken, with `connections` open.
};

class Dsv41TowerServer {
  public:
    // Packs the tower and takes every buffer. Throws std::invalid_argument, naming it, on a rule it cannot keep.
    explicit Dsv41TowerServer(const Dsv41TowerServeRules &rules);
    ~Dsv41TowerServer();
    Dsv41TowerServer(const Dsv41TowerServer &) = delete;
    Dsv41TowerServer &operator=(const Dsv41TowerServer &) = delete;

    // Accepts from a listening socket, which the caller bound and closes after the server is gone.
    void listen_on(int fd);
    // Serves until stop(), then closes every connection; an image in the tower is waited out.
    void run();
    // From any thread or a signal handler.
    void stop();

    Dsv41TowerServeCounts counts() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

// tt-lab dsv41-tower-serve: the server on a loopback port until SIGINT or SIGTERM.
int dsv41_tower_serve_main(int argc, char **argv);

// tt-lab dsv41-tower-ask: image files asked of a running server as the front asks them, with the times.
int dsv41_tower_ask_main(int argc, char **argv);

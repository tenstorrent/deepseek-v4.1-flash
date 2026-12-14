// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "vision/dsv41_tower_serve.h"

#include "common/sha256.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

constexpr uint64_t ms_ns = 1000000ull;
constexpr size_t span_values_most = size_t(TT_TOWER_MAX_TOKENS) * TT_TOWER_ROW;

uint64_t now_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

double seconds(uint64_t from, uint64_t to) {
    return double(to - from) * 1e-9;
}

// A descriptor as the loop holds it: no call waits.
bool held(int fd) {
    const int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0;
}

struct Moved {
    size_t bytes;
    bool ended; // The peer closed, or the descriptor failed.
};

Moved moved(ssize_t result, bool end_at_zero) {
    if (result > 0) {
        return {size_t(result), false};
    }
    const bool waits = result < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
    return {0, !waits && (result < 0 || end_at_zero)};
}

Moved send_some(int fd, const void *from, size_t size) {
#ifdef MSG_NOSIGNAL
    return moved(send(fd, from, size, MSG_NOSIGNAL), false);
#else
    return moved(send(fd, from, size, 0), false);
#endif
}

// A kept span: an image's rows by its ask's tenant and its bytes' hash. `pins` is the answers that hold it and the
// computing of it.
struct Kept {
    std::unique_ptr<uint16_t[]> rows;
    Dsv41ImageSpan span{};
    uint64_t tenant = 0;
    bool whole = false;
    uint32_t pins = 0;
    uint64_t used = 0;
};

struct Image {
    Dsv41TowerSourceKind kind;
    size_t at, bytes; // Its text in the ask.
    int32_t kept;     // Its span once told with no error; -1 before.
};

// An ask and its answer. The loop's thread owns it, but for what the comments say is shared.
struct Asker {
    enum class State : uint8_t {
        free,
        asking,  // Its ask's bytes are read.
        waiting, // In the line or in the tower: tolds go out as they are done.
        spans,   // Every image is told: its spans go out.
        leaving, // Closed while the computing thread had it: free once that thread has given it back.
    };
    State state = State::free;
    int fd = -1;
    uint64_t serial = 0, deadline = 0, began_ns = 0, tenant = 0;
    std::unique_ptr<char[]> ask;
    size_t got = 0, next = 0, text = 0; // Bytes read; where the next header begins; the sources' texts so far.
    uint32_t images = 0, parsed = 0;
    // An image's `kept` and its told are the computing thread's until `done` counts it.
    std::vector<Image> image;
    std::vector<Dsv41TowerTold> told;
    size_t told_sent = 0;           // Bytes.
    size_t span = 0, span_sent = 0; // The span going out, and its bytes gone.
    // Under the mutex: the tolds that are done, whether the computing thread has the ask, and whether the loop
    // closed it meanwhile.
    uint32_t done = 0;
    bool computing = false, closed = false;
};

std::vector<int> cpu_list(const std::string &text) {
    std::vector<int> cpus;
    for (size_t at = 0; at <= text.size();) {
        const size_t end = std::min(text.find(',', at), text.size());
        int cpu = -1;
        const auto parsed = std::from_chars(text.data() + at, text.data() + end, cpu);
        if (parsed.ec != std::errc() || parsed.ptr != text.data() + end || cpu < 0) {
            throw std::invalid_argument("dsv41 tower: --cpus is cpu numbers with commas between: " + text);
        }
        cpus.push_back(cpu);
        at = end + 1;
    }
    return cpus;
}

} // namespace

struct Dsv41TowerServer::State {
    explicit State(const Dsv41TowerServeRules &given);
    ~State();

    void say(const char *format, ...) const __attribute__((format(printf, 2, 3)));
    void wake_loop() const;
    void accept_all(uint64_t now);
    void end(Asker &asker, size_t Dsv41TowerServeCounts::*counted);
    void give_back(Asker &asker);
    void read_ask(Asker &asker, uint64_t now);
    bool parse(Asker &asker);
    void send(Asker &asker, uint64_t now);
    bool send_piece(Asker &asker, const void *bytes, size_t size, size_t &sent, uint64_t now);
    void turn();
    void compute();
    Dsv41TowerTold image_told(const Asker &asker, Image &image);
    int32_t kept_of(uint64_t tenant, const Dsv41ImageSpan &span);
    int32_t oldest_free();

    const Dsv41TowerServeRules rules;
    const size_t ask_room;
    Dsv41Tower tower;
    Dsv41ImageWork work;
    std::vector<uint8_t> bytes;
    std::vector<uint16_t> patches, rows;
    std::vector<Asker> askers;
    std::vector<Kept> kept;
    // The asks that wait for the tower, in their order: askers' indices, `connections` at most.
    std::vector<int32_t> line;
    size_t line_first = 0, line_count = 0;
    std::vector<pollfd> polled;
    int listener = -1, wake[2] = {-1, -1};
    uint64_t serial = 0, tick = 0;
    Dsv41TowerServeCounts counts{};
    // Guards the line, an asker's `done` and `computing`, the kept spans' pins and the counts.
    mutable std::mutex mutex;
    std::condition_variable asked;
    std::atomic<bool> stopping{false};
    std::thread computer;
};

namespace {

const Dsv41TowerServeRules &checked(const Dsv41TowerServeRules &rules) {
    if (rules.connections == 0 || rules.images == 0 || rules.source_bytes == 0 || rules.idle_ms == 0 ||
        rules.source_bytes > UINT32_MAX || rules.spans < rules.connections * rules.images) {
        throw std::invalid_argument("dsv41 tower: the connections, an ask's images, its source bytes and the idle "
                                    "time are not 0, and the spans kept are connections * images at least");
    }
    return rules;
}

} // namespace

Dsv41TowerServer::State::State(const Dsv41TowerServeRules &given)
    : rules(checked(given)),
      ask_room(sizeof(Dsv41TowerAsk) + given.images * sizeof(Dsv41TowerSource) + given.source_bytes),
      tower(*given.tensors, given.tower), work(given.pixels), bytes(dsv41_image_bytes_room(given.source_bytes)),
      patches(size_t(TT_TOWER_MAX_PATCHES) * TT_TOWER_PATCH_VALUES), rows(span_values_most), askers(given.connections),
      kept(given.spans), line(given.connections) {
    // An ask's bytes and a span's rows are not cleared: a page is touched when an ask or a span first reaches it.
    for (Asker &asker : askers) {
        asker.ask.reset(new char[ask_room]);
        asker.image.resize(rules.images);
        asker.told.resize(rules.images);
    }
    for (Kept &each : kept) {
        each.rows.reset(new uint16_t[span_values_most]);
    }
    polled.reserve(rules.connections + 2);
    if (pipe(wake) != 0 || !held(wake[0]) || !held(wake[1])) {
        throw std::invalid_argument("dsv41 tower: no pipe for the loop's wake");
    }
    computer = std::thread([this] { compute(); });
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int cpu : rules.tower.cpus) {
        CPU_SET(cpu, &set);
    }
    if (!rules.tower.cpus.empty() && pthread_setaffinity_np(computer.native_handle(), sizeof(set), &set) != 0) {
        stopping = true;
        asked.notify_all();
        computer.join();
        throw std::invalid_argument("dsv41 tower: the computing thread is not held to the tower's cpus");
    }
}

Dsv41TowerServer::State::~State() {
    {
        const std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
    }
    asked.notify_all();
    computer.join();
    for (const Asker &asker : askers) {
        if (asker.fd >= 0) {
            close(asker.fd);
        }
    }
    close(wake[0]);
    close(wake[1]);
}

void Dsv41TowerServer::State::say(const char *format, ...) const {
    if (rules.log_fd < 0) {
        return;
    }
    char text[512];
    va_list args;
    va_start(args, format);
    const int size = std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    const size_t count = std::min(size_t(std::max(size, 0)), sizeof(text));
    if (write(rules.log_fd, text, count) < 0) {
        return;
    }
}

void Dsv41TowerServer::State::wake_loop() const {
    const char byte = 0;
    if (write(wake[1], &byte, 1) < 0) {
        return;
    }
}

void Dsv41TowerServer::State::accept_all(uint64_t now) {
    for (;;) {
        const int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) {
            return;
        }
        const auto free_one = std::find_if(askers.begin(), askers.end(),
                                           [](const Asker &each) { return each.state == Asker::State::free; });
        const int on = 1;
        if (free_one == askers.end() || !held(fd) || setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on)) != 0) {
            const std::lock_guard<std::mutex> lock(mutex);
            ++counts.full;
            close(fd);
            continue;
        }
        Asker &asker = *free_one;
        asker.state = Asker::State::asking;
        asker.fd = fd;
        asker.serial = ++serial;
        asker.began_ns = now;
        asker.deadline = now + rules.idle_ms * ms_ns;
        asker.got = asker.next = asker.text = asker.told_sent = asker.span = asker.span_sent = 0;
        asker.images = asker.parsed = 0;
        const std::lock_guard<std::mutex> lock(mutex);
        asker.done = 0;
        asker.closed = false;
    }
}

// Closes an asker's connection. Its record is free, and its spans given back, once the computing thread has none
// of it.
void Dsv41TowerServer::State::end(Asker &asker, size_t Dsv41TowerServeCounts::*counted) {
    asker.state = Asker::State::leaving;
    std::unique_lock<std::mutex> lock(mutex);
    ++(counts.*counted);
    asker.closed = true;
    std::replace(line.begin(), line.end(), int32_t(&asker - askers.data()), int32_t(-1));
    const bool computing = asker.computing;
    lock.unlock();
    close(asker.fd);
    asker.fd = -1;
    if (!computing) {
        give_back(asker);
    }
}

// A closed asker's spans go back to the kept ones, and its record is free.
void Dsv41TowerServer::State::give_back(Asker &asker) {
    const std::lock_guard<std::mutex> lock(mutex);
    for (uint32_t i = 0; i < asker.done; ++i) {
        if (asker.image[i].kept >= 0) {
            --kept[size_t(asker.image[i].kept)].pins;
        }
    }
    asker.done = 0;
    asker.state = Asker::State::free;
}

// The ask's headers that are whole. False: the bytes are no ask.
bool Dsv41TowerServer::State::parse(Asker &asker) {
    if (asker.images == 0 && asker.got >= sizeof(Dsv41TowerAsk)) {
        Dsv41TowerAsk ask;
        std::memcpy(&ask, asker.ask.get(), sizeof(ask));
        if (ask.magic != dsv41_tower_ask_magic || ask.images == 0 || ask.images > rules.images) {
            return false;
        }
        asker.images = ask.images;
        asker.tenant = ask.tenant;
        asker.next = sizeof(ask);
    }
    while (asker.parsed < asker.images && asker.got >= asker.next + sizeof(Dsv41TowerSource)) {
        Dsv41TowerSource source;
        std::memcpy(&source, asker.ask.get() + asker.next, sizeof(source));
        const size_t at = asker.next + sizeof(source);
        if (source.kind >= uint32_t(Dsv41TowerSourceKind::count) || source.bytes > rules.source_bytes - asker.text) {
            return false;
        }
        asker.text += source.bytes;
        asker.image[asker.parsed++] = {Dsv41TowerSourceKind(source.kind), at, source.bytes, -1};
        asker.next = at + source.bytes;
    }
    return true;
}

void Dsv41TowerServer::State::read_ask(Asker &asker, uint64_t now) {
    for (;;) {
        // To the next header's end, or with every header in to the ask's.
        const bool headers = asker.images == 0 || asker.parsed < asker.images;
        const size_t limit =
            asker.images == 0 ? sizeof(Dsv41TowerAsk) : asker.next + (headers ? sizeof(Dsv41TowerSource) : 0u);
        if (asker.got == limit && !headers) {
            break;
        }
        const Moved read = moved(::read(asker.fd, asker.ask.get() + asker.got, limit - asker.got), true);
        if (read.ended) {
            end(asker, &Dsv41TowerServeCounts::gone);
            return;
        }
        if (read.bytes == 0) {
            return;
        }
        asker.got += read.bytes;
        asker.deadline = now + rules.idle_ms * ms_ns;
        if (!parse(asker)) {
            end(asker, &Dsv41TowerServeCounts::malformed);
            return;
        }
    }
    asker.state = Asker::State::waiting;
    // No deadline runs while the tower owes a told.
    asker.deadline = UINT64_MAX;
    const std::lock_guard<std::mutex> lock(mutex);
    ++counts.asks;
    line[(line_first + line_count++) % line.size()] = int32_t(&asker - askers.data());
    asked.notify_one();
}

// Sends what is left of a piece. False: the socket takes no more now, or the asker ended (its fd is gone). The
// deadline runs from the last byte taken, or from now where none was owed before.
bool Dsv41TowerServer::State::send_piece(Asker &asker, const void *piece, size_t size, size_t &sent, uint64_t now) {
    while (sent < size) {
        const Moved gone = send_some(asker.fd, (const char *)piece + sent, size - sent);
        if (gone.ended) {
            end(asker, &Dsv41TowerServeCounts::gone);
            return false;
        }
        if (gone.bytes == 0) {
            asker.deadline = std::min(asker.deadline, now + rules.idle_ms * ms_ns);
            return false;
        }
        sent += gone.bytes;
        asker.deadline = now + rules.idle_ms * ms_ns;
    }
    return true;
}

// An answer's bytes that are ready: the tolds done, and behind the last of them the spans.
void Dsv41TowerServer::State::send(Asker &asker, uint64_t now) {
    uint32_t done;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        done = asker.done;
    }
    if (done == 0 || !send_piece(asker, asker.told.data(), done * sizeof(Dsv41TowerTold), asker.told_sent, now)) {
        return;
    }
    if (asker.told[done - 1u].error != uint32_t(Dsv41ImageError::none)) {
        end(asker, &Dsv41TowerServeCounts::answered);
        return;
    }
    if (done < asker.images) {
        asker.deadline = UINT64_MAX;
        return;
    }
    asker.state = Asker::State::spans;
    for (; asker.span < asker.images; ++asker.span, asker.span_sent = 0) {
        const Kept &span = kept[size_t(asker.image[asker.span].kept)];
        const size_t head = sizeof(Dsv41ImageSpan);
        size_t head_sent = std::min(asker.span_sent, head), rows_sent = std::max(asker.span_sent, head) - head;
        const bool whole = send_piece(asker, &span.span, head, head_sent, now) &&
                           send_piece(asker, span.rows.get(), span.span.rows * dsv41_image_row_bytes, rows_sent, now);
        asker.span_sent = head_sent + rows_sent;
        if (!whole) {
            return;
        }
    }
    say("dsv41-tower: ask %llu: answered, %u images, %.3f s\n", (unsigned long long)asker.serial, asker.images,
        seconds(asker.began_ns, now));
    end(asker, &Dsv41TowerServeCounts::answered);
}

void Dsv41TowerServer::State::turn() {
    polled.clear();
    polled.push_back({wake[0], POLLIN, 0});
    polled.push_back({listener, POLLIN, 0});
    uint64_t now = now_ns(), soonest = UINT64_MAX;
    {
        // An asker is polled for its close, and to take bytes when some are ready for it.
        const std::lock_guard<std::mutex> lock(mutex);
        for (const Asker &asker : askers) {
            if (asker.fd < 0) {
                continue;
            }
            const bool ready =
                asker.state == Asker::State::spans ||
                (asker.state == Asker::State::waiting && asker.told_sent < asker.done * sizeof(Dsv41TowerTold));
            polled.push_back({asker.fd, short(POLLIN | (ready ? POLLOUT : 0)), 0});
            soonest = std::min(soonest, asker.deadline);
        }
    }
    const uint64_t wait_ns = soonest == UINT64_MAX ? 1000u * ms_ns : soonest - std::min(soonest, now);
    if (poll(polled.data(), nfds_t(polled.size()), int(std::min<uint64_t>(wait_ns / ms_ns + 1u, 1000u))) < 0 &&
        errno != EINTR) {
        throw std::runtime_error(std::string("dsv41 tower: poll: ") + std::strerror(errno));
    }
    now = now_ns();
    char woken[64];
    while (read(wake[0], woken, sizeof(woken)) > 0) {
    }
    size_t at = 2;
    for (Asker &asker : askers) {
        if (asker.fd < 0) {
            continue;
        }
        const short events = polled[at++].revents;
        if (asker.state == Asker::State::asking) {
            if (events != 0) {
                read_ask(asker, now);
            }
            continue;
        }
        // The asker's close ends it, and a byte behind an ask is none of it.
        char past;
        const ssize_t more = (events & (POLLIN | POLLHUP | POLLERR)) != 0 ? recv(asker.fd, &past, 1, 0) : -1;
        if (more >= 0) {
            end(asker, more == 0 ? &Dsv41TowerServeCounts::gone : &Dsv41TowerServeCounts::malformed);
            continue;
        }
        send(asker, now);
    }
    for (Asker &asker : askers) {
        if (asker.fd >= 0 && now >= asker.deadline) {
            say("dsv41-tower: ask %llu: idle\n", (unsigned long long)asker.serial);
            end(asker, &Dsv41TowerServeCounts::idle);
        }
        bool returned;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            returned = asker.state == Asker::State::leaving && !asker.computing;
        }
        if (returned) {
            give_back(asker);
        }
    }
    accept_all(now);
}

// A tenant's kept span of an image's hash, pinned; -1: none. Under the mutex.
int32_t Dsv41TowerServer::State::kept_of(uint64_t tenant, const Dsv41ImageSpan &span) {
    const auto found = std::find_if(kept.begin(), kept.end(), [&](const Kept &each) {
        return each.whole && each.tenant == tenant && std::memcmp(each.span.hash, span.hash, sizeof(span.hash)) == 0;
    });
    if (found == kept.end()) {
        return -1;
    }
    ++found->pins;
    found->used = ++tick;
    return int32_t(found - kept.begin());
}

// The span no answer holds that was used longest ago, pinned for its computing. Under the mutex. There is one:
// the answers hold connections * images - 1 at most.
int32_t Dsv41TowerServer::State::oldest_free() {
    const auto free_one = std::min_element(kept.begin(), kept.end(), [](const Kept &a, const Kept &b) {
        return (a.pins == 0) != (b.pins == 0) ? a.pins == 0 : a.used < b.used;
    });
    free_one->whole = false;
    free_one->pins = 1;
    free_one->used = ++tick;
    return int32_t(free_one - kept.begin());
}

// One image of an ask: its bytes, its kept span or its patches through the tower.
Dsv41TowerTold Dsv41TowerServer::State::image_told(const Asker &asker, Image &image) {
    Dsv41TowerTold told{dsv41_tower_told_magic, uint32_t(Dsv41ImageError::none), {}, {}};
    const auto refused = [&](Dsv41ImageError error, const char *what) {
        told.error = uint32_t(error);
        std::snprintf(told.what, sizeof(told.what), "%s", what);
        say("dsv41-tower: ask %llu: an image refused: %s\n", (unsigned long long)asker.serial,
            dsv41_image_error_name(error));
        const std::lock_guard<std::mutex> lock(mutex);
        ++counts.refused[size_t(error)];
        return told;
    };
    const std::string_view text(asker.ask.get() + image.at, image.bytes);
    const bool data = image.kind == Dsv41TowerSourceKind::data;
    const uint64_t began = now_ns();
    const Dsv41ImageBytes read =
        dsv41_image_bytes(data ? text : std::string_view(), data ? std::string_view() : text, bytes);
    if (read.error != Dsv41ImageError::none) {
        return refused(read.error, read.what);
    }
    Sha256 sha;
    sha.add(bytes.data(), read.count);
    const Sha256::Digest digest = sha.finish();
    std::copy(digest.begin(), digest.end(), told.span.hash);
    {
        const std::lock_guard<std::mutex> lock(mutex);
        image.kept = kept_of(asker.tenant, told.span);
        if (image.kept >= 0) {
            told.span = kept[size_t(image.kept)].span;
            ++counts.images;
            ++counts.kept;
            return told;
        }
    }
    const Dsv41ImagePatches laid = work.patches({bytes.data(), read.count}, patches.data());
    if (laid.error != Dsv41ImageError::none) {
        return refused(laid.error, laid.what);
    }
    const Dsv41ImagePlan &plan = laid.plan;
    told.span.magic = dsv41_image_span_magic;
    told.span.t_h = plan.t_h;
    told.span.t_w = plan.t_w;
    told.span.rows = dsv41_image_span_rows(plan.t_h, plan.t_w);
    int32_t slot;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        slot = oldest_free();
    }
    Kept &span = kept[size_t(slot)];
    const uint64_t read_ns = now_ns();
    Dsv41TowerTimes times;
    tower.run(patches.data(), plan.n_h, plan.n_w, rows.data(), times, nullptr);
    tower.span(rows.data(), plan.t_h, plan.t_w, span.rows.get());
    const uint64_t ended = now_ns();
    say("dsv41-tower: ask %llu: an image of %u by %u, %u by %u patches, %u span tokens: read %.3f s, tower %.3f s\n",
        (unsigned long long)asker.serial, laid.width, laid.height, plan.n_h, plan.n_w, told.span.rows,
        seconds(began, read_ns), seconds(read_ns, ended));
    const std::lock_guard<std::mutex> lock(mutex);
    span.span = told.span;
    span.tenant = asker.tenant;
    span.whole = true;
    image.kept = slot;
    ++counts.images;
    return told;
}

// The computing thread: the line's asks in their order, an image at a time.
void Dsv41TowerServer::State::compute() {
    for (;;) {
        int32_t index = -1;
        {
            std::unique_lock<std::mutex> lock(mutex);
            asked.wait(lock, [&] { return stopping.load() || line_count != 0; });
            if (stopping) {
                return;
            }
            index = line[line_first];
            line_first = (line_first + 1) % line.size();
            --line_count;
            if (index < 0) {
                continue;
            }
            askers[size_t(index)].computing = true;
        }
        Asker &asker = askers[size_t(index)];
        // The ask is given back with its last told, so an answer that is whole is no longer the tower's.
        bool goes_on = true;
        for (uint32_t i = 0; goes_on; ++i) {
            const Dsv41TowerTold told = image_told(asker, asker.image[i]);
            const std::lock_guard<std::mutex> lock(mutex);
            asker.told[i] = told;
            asker.done = i + 1u;
            goes_on = told.error == uint32_t(Dsv41ImageError::none) && !asker.closed && asker.done < asker.images;
            asker.computing = goes_on;
            wake_loop();
        }
    }
}

Dsv41TowerServer::Dsv41TowerServer(const Dsv41TowerServeRules &rules) : state_(std::make_unique<State>(rules)) {}

Dsv41TowerServer::~Dsv41TowerServer() = default;

void Dsv41TowerServer::listen_on(int fd) {
    if (!held(fd)) {
        throw std::invalid_argument("dsv41 tower: the listener is not a descriptor the loop can hold");
    }
    state_->listener = fd;
}

void Dsv41TowerServer::run() {
    while (!state_->stopping) {
        state_->turn();
    }
}

void Dsv41TowerServer::stop() {
    state_->stopping = true;
    state_->wake_loop();
}

Dsv41TowerServeCounts Dsv41TowerServer::counts() const {
    const std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->counts;
}

// tt-lab dsv41-tower-serve.

namespace {

std::atomic<Dsv41TowerServer *> running{nullptr};

void on_signal(int) {
    if (Dsv41TowerServer *const server = running.load()) {
        server->stop();
    }
}

// 127.0.0.1:PORT as a socket's address, and no other host.
sockaddr_in loopback(const std::string &address) {
    constexpr std::string_view host = "127.0.0.1:";
    const std::string_view port = std::string_view(address).substr(std::min(host.size(), address.size()));
    unsigned number = 0;
    const auto parsed = std::from_chars(port.data(), port.data() + port.size(), number);
    if (address.rfind(host, 0) != 0 || port.empty() || parsed.ec != std::errc() ||
        parsed.ptr != port.data() + port.size() || number > 65535) {
        throw std::invalid_argument("dsv41 tower: --listen is 127.0.0.1:PORT: " + address);
    }
    sockaddr_in at{};
    at.sin_family = AF_INET;
    at.sin_port = htons(uint16_t(number));
    at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return at;
}

uint64_t number(const std::string &name, const std::string &text, uint64_t least, uint64_t most) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() || value < least || value > most) {
        throw std::invalid_argument("dsv41 tower: " + name + " is a number of " + std::to_string(least) + " to " +
                                    std::to_string(most) + ": " + text);
    }
    return value;
}

} // namespace

int dsv41_tower_serve_main(int argc, char **argv) {
    constexpr const char *names[] = {"--listen", "--weights",      "--threads", "--cpus",  "--connections",
                                     "--images", "--source-bytes", "--pixels",  "--spans", "--idle-ms"};
    constexpr size_t fields = std::size(names);
    std::string given[fields];
    bool usage = argc != int(2 + 2 * fields);
    for (size_t i = 0; !usage && i < fields; ++i) {
        usage = std::string_view(argv[2 + 2 * i]) != names[i];
        given[i] = argv[3 + 2 * i];
    }
    if (usage) {
        std::fprintf(stderr,
                     "usage: %s dsv41-tower-serve --listen 127.0.0.1:PORT --weights PATH --threads N --cpus LIST\n"
                     "           --connections N --images N --source-bytes N --pixels N --spans N --idle-ms N\n"
                     "The image tower for the serving front (its table's tower row): a request's images' spans on a\n"
                     "loopback port, computed one image at a time on N threads, thread t on the t-th cpu of LIST\n"
                     "(numbers with commas between), and kept by its tenant and its bytes' hash, --spans, 10.5 MB\n"
                     "each at most. PATH is the release's checkpoint directory or a file of the tower's tensors.\n"
                     "--connections: asks at once, an ask a request with images that waits, is computed or whose\n"
                     "maker has not taken its spans; --images and --source-bytes: an ask's images and their\n"
                     "base64 in all; --pixels: an image's pixels, 24 bytes each of memory; --idle-ms: an ask\n"
                     "that brings no byte it owes, or an answer whose asker takes none, this long is closed: longer\n"
                     "than the front leaves a request in its line. Every field in this order; none has a default.\n",
                     argv[0]);
        return 2;
    }
    try {
        Dsv41TowerServeRules rules{};
        const Dsv41TowerTensors tensors = dsv41_tower_tensors(given[1].c_str());
        rules.tensors = &tensors;
        rules.tower.threads = uint32_t(number(names[2], given[2], 1, 1024));
        rules.tower.cpus = cpu_list(given[3]);
        rules.tower.model = false;
        rules.connections = number(names[4], given[4], 1, 4096);
        rules.images = number(names[5], given[5], 1, 256);
        rules.source_bytes = number(names[6], given[6], 1, UINT32_MAX);
        rules.pixels = number(names[7], given[7], 1, uint64_t(1) << 32);
        rules.spans = number(names[8], given[8], 1, 1 << 20);
        rules.idle_ms = uint32_t(number(names[9], given[9], 1, UINT32_MAX));
        rules.log_fd = STDERR_FILENO;
        if (rules.tower.cpus.size() != rules.tower.threads) {
            throw std::invalid_argument("dsv41 tower: --cpus names a cpu a thread");
        }
        std::signal(SIGPIPE, SIG_IGN);
        Dsv41TowerServer server(rules);
        const sockaddr_in at = loopback(given[0]);
        const int listener = socket(AF_INET, SOCK_STREAM, 0), on = 1;
        if (listener < 0 || setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on)) != 0 ||
            bind(listener, (const sockaddr *)&at, sizeof(at)) != 0 || listen(listener, 1024) != 0) {
            throw std::invalid_argument("dsv41 tower: no socket listens on " + given[0] + ": " + std::strerror(errno));
        }
        server.listen_on(listener);
        running = &server;
        struct sigaction action{};
        action.sa_handler = on_signal;
        sigaction(SIGINT, &action, nullptr);
        sigaction(SIGTERM, &action, nullptr);
        std::printf("dsv41-tower: listening on %s, %u threads, %zu connections, %zu spans kept\n", given[0].c_str(),
                    rules.tower.threads, rules.connections, rules.spans);
        std::fflush(stdout);
        server.run();
        running = nullptr;
        close(listener);
        const Dsv41TowerServeCounts counts = server.counts();
        std::printf("dsv41-tower: %zu asks, %zu images, %zu of them kept, %zu answers taken\n", counts.asks,
                    counts.images, counts.kept, counts.answered);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

// tt-lab dsv41-tower-ask.

namespace {

std::string base64_of(const std::string &bytes) {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string text;
    for (size_t at = 0; at < bytes.size(); at += 3) {
        const size_t left = std::min<size_t>(bytes.size() - at, 3);
        uint32_t group = 0;
        for (size_t i = 0; i < 3; ++i) {
            group = group << 8 | (i < left ? uint8_t(bytes[at + i]) : 0u);
        }
        for (size_t i = 0; i < 4; ++i) {
            text += i <= left ? alphabet[group >> (18 - 6 * i) & 63u] : '=';
        }
    }
    return text;
}

// `size` bytes of a blocking socket, or fewer at its end.
size_t read_all(int fd, char *to, size_t size) {
    size_t got = 0;
    for (ssize_t more = 0; got < size && (more = ::read(fd, to + got, size - got)) > 0;) {
        got += size_t(more);
    }
    return got;
}

} // namespace

int dsv41_tower_ask_main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "usage: %s dsv41-tower-ask 127.0.0.1:PORT TENANT TIMES FILE...\n"
                     "One ask of the image files, as the serving front asks a request's images of the tower's\n"
                     "server (tt-lab dsv41-tower-serve) for the tenant of the word TENANT (a number), TIMES times\n"
                     "one after another: a line an ask with each image's token grid, or its refusal's name, the\n"
                     "seconds to the last told and to the last span's byte, and the SHA-256 of the spans' bytes.\n",
                     argv[0]);
        return 2;
    }
    try {
        const sockaddr_in at = loopback(argv[2]);
        const uint64_t tenant = number("TENANT", argv[3], 0, UINT64_MAX);
        const uint64_t times = number("TIMES", argv[4], 1, 1 << 20);
        constexpr size_t first = 5;
        const size_t images = size_t(argc) - first;
        const Dsv41TowerAsk head{dsv41_tower_ask_magic, uint32_t(images), tenant};
        std::string ask((const char *)&head, sizeof(head));
        for (size_t i = 0; i < images; ++i) {
            std::ifstream file(argv[first + i], std::ios::binary);
            const std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            if (!file || bytes.empty()) {
                throw std::invalid_argument(std::string("dsv41 tower: no bytes of ") + argv[first + i]);
            }
            const std::string text = base64_of(bytes);
            const Dsv41TowerSource source{uint32_t(Dsv41TowerSourceKind::data), uint32_t(text.size())};
            ask.append((const char *)&source, sizeof(source));
            ask += text;
        }
        std::vector<char> span_bytes(sizeof(Dsv41ImageSpan) + size_t(TT_TOWER_MAX_TOKENS) * dsv41_image_row_bytes);
        for (uint64_t time = 0; time < times; ++time) {
            const int fd = socket(AF_INET, SOCK_STREAM, 0), on = 1;
            const uint64_t began = now_ns();
            // As the front's socket: an ask's last bytes do not wait on the server's acknowledgement.
            if (fd < 0 || setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on)) != 0 ||
                connect(fd, (const sockaddr *)&at, sizeof(at)) != 0 ||
                send(fd, ask.data(), ask.size(), 0) != ssize_t(ask.size())) {
                throw std::invalid_argument(std::string("dsv41 tower: no ask goes to ") + argv[2]);
            }
            std::vector<Dsv41TowerTold> told(images);
            bool whole = true;
            std::printf("ask %llu:", (unsigned long long)time);
            for (size_t i = 0; whole && i < images; ++i) {
                whole = read_all(fd, (char *)&told[i], sizeof(told[i])) == sizeof(told[i]) &&
                        told[i].magic == dsv41_tower_told_magic && told[i].error < uint32_t(Dsv41ImageError::count);
                if (!whole) {
                    throw std::runtime_error("dsv41 tower: the server closed before a told");
                }
                whole = told[i].error == uint32_t(Dsv41ImageError::none);
                if (whole && !dsv41_image_span_held(told[i].span)) {
                    throw std::runtime_error("dsv41 tower: a told's span is none a tower lays");
                }
                if (whole) {
                    std::printf(" %u by %u tokens,", told[i].span.t_h, told[i].span.t_w);
                } else {
                    std::printf(" %s,", dsv41_image_error_name(Dsv41ImageError(told[i].error)));
                }
            }
            const uint64_t told_ns = now_ns();
            Sha256 sha;
            size_t bytes = 0;
            for (size_t i = 0; whole && i < images; ++i) {
                const size_t span = sizeof(Dsv41ImageSpan) + told[i].span.rows * dsv41_image_row_bytes;
                if (read_all(fd, span_bytes.data(), span) != span) {
                    throw std::runtime_error("dsv41 tower: the server closed before a span's end");
                }
                sha.add(span_bytes.data(), span);
                bytes += span;
            }
            close(fd);
            std::printf(" told in %.3f s, %zu bytes of spans in %.3f s, sha256 %s\n", seconds(began, told_ns), bytes,
                        seconds(began, now_ns()), Sha256::hex(sha.finish()).c_str());
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

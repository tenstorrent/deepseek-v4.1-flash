// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-lab npf-ids TOKENIZER MODEL END_TOKEN BODIES OUT: recorded chat requests as the prompt ids a server of this
// tree hands to prefill. BODIES holds a session a file, NNNN.jsonl, a request body a line.
// A body is read, laid, rendered and encoded by the calls the server's and the front's admit make
// (dsv41_chat_fields, dsv41_chat_load, dsv41_chat_render, Dsv41Tokenizer::encode), with the model's name added as
// the replay harness adds it. OUT is the ids file a prefix replay reads (ids_magic): a
// record a request in the sessions' order, its key the session's number. Host only. Only counts are printed.

#include "npf/npf_ids.h"

#include "serve/dsv41_chat.h"
#include "serve/dsv41_device.h"
#include "serve/dsv41_serve.h"
#include "serve/dsv41_tokenizer.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::string_view ids_magic = "DSV41IDS";
constexpr uint32_t ids_version = 1u;
// A request's bounds here: a body past one is refused by the bound's error, with its session and line.
constexpr size_t most_messages = 4096u, most_tools = 256u, most_calls = 4096u, stop_bytes = 64u;
constexpr int json_depth = 64;
constexpr size_t threads_most = 16u;

struct Session {
    uint32_t number;
    std::string path;
    std::vector<uint32_t> counts;
    std::vector<int32_t> ids;
    std::string error;
};

std::vector<Session> sessions_of(const std::string &directory) {
    std::vector<Session> sessions;
    for (const std::filesystem::directory_entry &entry : std::filesystem::directory_iterator(directory)) {
        const std::string stem = entry.path().stem().string();
        uint32_t number = 0;
        const auto parsed = std::from_chars(stem.data(), stem.data() + stem.size(), number);
        if (entry.path().extension() != ".jsonl") {
            continue;
        }
        if (parsed.ec != std::errc() || parsed.ptr != stem.data() + stem.size()) {
            throw std::runtime_error("npf ids: " + entry.path().string() + " is not a session's number");
        }
        sessions.push_back({number, entry.path().string(), {}, {}, {}});
    }
    std::ranges::sort(sessions, {}, &Session::number);
    if (sessions.empty()) {
        throw std::runtime_error("npf ids: no NNNN.jsonl under " + directory);
    }
    return sessions;
}

size_t longest_line(const std::vector<Session> &sessions) {
    size_t longest = 0;
    for (const Session &session : sessions) {
        std::ifstream file(session.path);
        for (std::string line; std::getline(file, line);) {
            longest = std::max(longest, line.size());
        }
    }
    return longest;
}

// One thread's working memory, for bodies of `longest` bytes.
struct Room {
    explicit Room(size_t longest)
        : prompt(4u * longest + (1u << 20)), stops(dsv41_request_stops * stop_bytes), ids(prompt.size()),
          arena(prompt.size()), scratch(prompt.size()) {
        body.reserve(longest + 128u);
    }

    std::string body;
    std::vector<char> prompt, stops;
    std::vector<int32_t> ids;
    Dsv41Arena arena;
    Dsv41TokenizerScratch scratch;
};

// The error of a session's line, by name; empty: its ids were added.
std::string take_line(const Dsv41Tokenizer &tokenizer, const Dsv41FieldRules &rules, std::string_view line, Room &room,
                      Session &session) {
    const Dsv41ChatLimits limits{room.prompt.size(), most_messages, most_tools, most_calls, json_depth, 0};
    if (line.empty() || line.front() != '{') {
        return "not an object";
    }
    room.body.assign("{\"model\": \"").append(rules.model).append("\", ").append(line.substr(1));
    Dsv41ChatFields fields{};
    const Dsv41Mapped mapped = dsv41_chat_fields(room.body, rules, room.stops.data(), fields);
    if (mapped.error != Dsv41FieldError::none) {
        return std::string("field ") + dsv41_field_error_name(mapped.error);
    }
    room.arena.reset();
    Dsv41Request request{};
    const Dsv41Loaded loaded = dsv41_chat_load(fields.messages, fields.tools, {}, limits, room.arena, request);
    if (loaded.error != Dsv41ChatError::none) {
        return std::string("load ") + dsv41_chat_error_name(loaded.error);
    }
    const Dsv41Rendered rendered =
        dsv41_chat_render(request, fields.variables, limits, room.arena, room.prompt.data(), room.prompt.size());
    if (rendered.error != Dsv41ChatError::none) {
        return std::string("render ") + dsv41_chat_error_name(rendered.error);
    }
    const Dsv41Encoded encoded =
        tokenizer.encode({room.prompt.data(), rendered.size}, room.ids.data(), room.ids.size(), room.scratch);
    if (encoded.error != Dsv41EncodeError::none) {
        return std::string("encode ") + dsv41_encode_error_name(encoded.error);
    }
    session.counts.push_back(uint32_t(encoded.count));
    session.ids.insert(session.ids.end(), room.ids.begin(), room.ids.begin() + ptrdiff_t(encoded.count));
    return {};
}

void take_session(const Dsv41Tokenizer &tokenizer, const Dsv41FieldRules &rules, Room &room, Session &session) {
    std::ifstream file(session.path);
    uint32_t at = 0;
    for (std::string line; session.error.empty() && std::getline(file, line); ++at) {
        const std::string error = take_line(tokenizer, rules, line, room, session);
        session.error = error.empty() ? "" : "line " + std::to_string(at) + ": " + error;
    }
    if (session.error.empty() && session.counts.empty()) {
        session.error = "no request";
    }
}

void write_words(std::FILE *file, const void *words, size_t count) {
    if (std::fwrite(words, 4u, count, file) != count) {
        throw std::runtime_error("npf ids: the ids file's write failed");
    }
}

void write_ids(const std::string &path, const std::vector<Session> &sessions) {
    uint32_t records = 0;
    for (const Session &session : sessions) {
        records += uint32_t(session.counts.size());
    }
    std::FILE *file = std::fopen(path.c_str(), "wb");
    if (file == nullptr || std::fwrite(ids_magic.data(), 1u, ids_magic.size(), file) != ids_magic.size()) {
        throw std::runtime_error("npf ids: " + path + " is not written");
    }
    const uint32_t head[2] = {ids_version, records};
    write_words(file, head, 2u);
    for (const Session &session : sessions) {
        size_t first = 0;
        for (uint32_t count : session.counts) {
            const uint32_t record[2] = {session.number, count};
            write_words(file, record, 2u);
            write_words(file, session.ids.data() + first, count);
            first += count;
        }
    }
    if (std::fclose(file) != 0) {
        throw std::runtime_error("npf ids: " + path + " is not closed");
    }
}

} // namespace

int npf_ids_main(int argc, char **argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: %s npf-ids TOKENIZER MODEL END_TOKEN BODIES OUT\n", argv[0]);
        return 2;
    }
    const Dsv41Tokenizer tokenizer{std::string(argv[2])};
    const std::string model = argv[3], number = argv[4];
    int32_t end_token = 0;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), end_token);
    char end_text[64];
    const Dsv41Decoded end = parsed.ec == std::errc() && parsed.ptr == number.data() + number.size()
                                 ? tokenizer.decode_to(end_token, end_text, sizeof(end_text))
                                 : Dsv41Decoded{Dsv41DecodeError::unknown_token, 0};
    if (end.error != Dsv41DecodeError::none || end.size == 0) {
        throw std::runtime_error("npf ids: END_TOKEN is no token of the tokenizer's of 1 to 64 bytes");
    }
    const Dsv41FieldRules rules{model,
                                {end_text, end.size},
                                uint32_t(dsv41_can_seed) | uint32_t(dsv41_can_max_tokens),
                                json_depth + 1,
                                stop_bytes};
    std::vector<Session> sessions = sessions_of(argv[5]);
    const size_t longest = longest_line(sessions), workers = std::min(sessions.size(), threads_most);
    std::vector<std::thread> threads;
    for (size_t worker = 0; worker < workers; ++worker) {
        threads.emplace_back([&, worker] {
            Room room(longest);
            for (size_t at = worker; at < sessions.size(); at += workers) {
                take_session(tokenizer, rules, room, sessions[at]);
            }
        });
    }
    for (std::thread &thread : threads) {
        thread.join();
    }
    size_t requests = 0, tokens = 0, most = 0;
    for (const Session &session : sessions) {
        if (!session.error.empty()) {
            throw std::runtime_error("npf ids: session " + std::to_string(session.number) + ", " + session.error);
        }
        requests += session.counts.size();
        tokens += session.ids.size();
        most = std::max<size_t>(most, *std::ranges::max_element(session.counts));
    }
    write_ids(argv[6], sessions);
    std::printf("npf ids: %zu sessions, %zu requests, %zu ids, the longest prompt %zu, the longest body %zu B\n",
                sessions.size(), requests, tokens, most, longest);
    return 0;
}

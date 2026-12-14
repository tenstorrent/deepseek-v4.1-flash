// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The device as the DeepSeek V4.1 server sees it. What a device can do is the
// device's to say: a request's fields are laid in one sampling struct, a field off its identity value needs a
// capability, and the server refuses by the field's name what the device's word does not cover. When a device
// covers more, its word changes and no request code does.

#pragma once

#include "serve/dsv41_grammar.h"
#include "serve/dsv41_sample.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

// The tokens that end a reply beside the end token, a user. They are the server's own: a client's stop strings are
// matched on the reply's text, since a string can lie inside other tokens and a device's stop also ends a reply
// inside its reasoning.
inline constexpr size_t dsv41_stop_tokens = 4;

// What a field off its identity value needs of the device.
enum Dsv41Can : uint32_t {
    dsv41_can_temperature = 1u << 0,       // A temperature other than 1.
    dsv41_can_seed = 1u << 1,              // A seed of the request's own.
    dsv41_can_max_tokens = 1u << 2,        // A reply's limit of the request's own.
    dsv41_can_stop_tokens = 1u << 3,       // Stop tokens.
    dsv41_can_top_p = 1u << 4,             // A top_p other than 1.
    dsv41_can_top_k = 1u << 5,             // A top_k other than 0.
    dsv41_can_presence_penalty = 1u << 6,  // Other than 0.
    dsv41_can_frequency_penalty = 1u << 7, // Other than 0.
    dsv41_can_json_object = 1u << 8,       // A reply that is a JSON object.
    dsv41_can_json_schema = 1u << 9,       // A reply held to a JSON schema.
    dsv41_can_tool_choice = 1u << 10,      // A tool choice other than auto: none, required, or one function.
    dsv41_can_serial_calls = 1u << 11,     // At most one tool call a reply.
    dsv41_can_call_form = 1u << 12,        // Under auto: a call block the model opens is held to the tools' schemas.
    // A prompt with images: image words among the ids its front made (dsv41_image_wire.h), its state made with
    // their rows.
    dsv41_can_images = 1u << 13,
};

// The room a request names: the hand-off's nonce its prompt's state arrived under, as the front that had the state
// made says it. Not named: the request is seated by its prompt alone. `turn`, of a named room: no state arrives
// for the request, and a device that serves turns makes the room's state from the prompt alone, its ids a launch's
// forced rows from position 0 (Dsv41DeviceError::turn_unseated where it does not).
struct Dsv41Room {
    bool named;
    uint64_t nonce;
    bool turn;
};

// What a request asks of the device for its reply. The views are of the request's body, JSON as written.
struct Dsv41Sampling {
    float temperature;                      // 1: the model's distribution. 0: its most likely token.
    float top_p;                            // 1: every token.
    uint32_t top_k;                         // 0: every token.
    float presence_penalty;                 // 0: none.
    float frequency_penalty;                // 0: none.
    uint64_t seed;                          // The request's, or one the server draws.
    uint32_t max_tokens;                    // The reply's tokens at most: the request's, or what the context leaves.
    int32_t stop_tokens[dsv41_stop_tokens]; // The first stop_count of them.
    uint32_t stop_count;
    bool thinking;            // As the prompt was rendered.
    int32_t reasoning_effort; // As the prompt was rendered, 1 to 100.
    Dsv41Format format;
    std::string_view schema; // With json_schema: the schema object.
    Dsv41ToolChoice tool_choice;
    std::string_view tool; // With named: the function's name, a string with its quotes.
    bool serial_calls;
    std::string_view tools; // The request's tools array; none: empty.
    // The reply's form, compiled from the fields above before the place (dsv41_grammar_compile); null: the reply is
    // held to nothing. The device walks and masks by it as dsv41_grammar_next and dsv41_grammar_allows do, or samples
    // free and holds each committed token to it by the same two (dsv41_grammar_take), the first token out of it
    // ending the reply (Dsv41Finish::form, or Dsv41Finish::whole where the form holds no more than the reply's end).
    // Its tables outlive the user's stay in its slot.
    const Dsv41Grammar *grammar;
    // The reply may call no tool: a chat request that declares none, or chooses none. A device that can bars the
    // call block's opening token from the reply; the server passes a block that comes all the same as content.
    bool no_calls;
    // Named: a device that serves the states it was laid seats and places the request on its room's state alone, so
    // two requests of one prompt are each served from the state made for it.
    Dsv41Room room;
    // When true, the model's end-of-sequence token does not stop generation (vLLM / AgentX ignore_eos).
    bool ignore_eos = false;
};

// Whether the fields ask a tool call of every reply: a required tool, or a named one.
constexpr bool dsv41_sampling_must_call(const Dsv41Sampling &sampling) {
    return sampling.tool_choice == Dsv41ToolChoice::required || sampling.tool_choice == Dsv41ToolChoice::named;
}

// Whether the fields ask a form of every reply: such a sampling without a grammar is refused.
constexpr bool dsv41_sampling_formed(const Dsv41Sampling &sampling) {
    return sampling.format != Dsv41Format::text || dsv41_sampling_must_call(sampling);
}

// The request's field that asks a form of every reply, as a refusal names it; empty where none does.
constexpr std::string_view dsv41_sampling_form_field(const Dsv41Sampling &sampling) {
    if (!dsv41_sampling_formed(sampling)) {
        return {};
    }
    return sampling.format != Dsv41Format::text ? "response_format" : "tool_choice";
}

// The response schema the fields give, empty with none.
constexpr std::string_view dsv41_sampling_schema(const Dsv41Sampling &sampling) {
    return sampling.format == Dsv41Format::json_schema ? sampling.schema : std::string_view();
}

// The capabilities a sampling struct needs beside a seed and a limit, which every one holds.
constexpr uint32_t dsv41_sampling_needs(const Dsv41Sampling &sampling) {
    const bool call_form =
        sampling.grammar && sampling.format == Dsv41Format::text && sampling.tool_choice == Dsv41ToolChoice::automatic;
    return (sampling.temperature != 1.0f ? dsv41_can_temperature : 0u) |
           (sampling.top_p != 1.0f ? dsv41_can_top_p : 0u) | (sampling.top_k != 0 ? dsv41_can_top_k : 0u) |
           (sampling.presence_penalty != 0.0f ? dsv41_can_presence_penalty : 0u) |
           (sampling.frequency_penalty != 0.0f ? dsv41_can_frequency_penalty : 0u) |
           (sampling.stop_count != 0 ? dsv41_can_stop_tokens : 0u) |
           (sampling.format == Dsv41Format::json_object ? dsv41_can_json_object : 0u) |
           (sampling.format == Dsv41Format::json_schema ? dsv41_can_json_schema : 0u) |
           (sampling.tool_choice != Dsv41ToolChoice::automatic ? dsv41_can_tool_choice : 0u) |
           (sampling.serial_calls ? dsv41_can_serial_calls : 0u) | (call_form ? dsv41_can_call_form : 0u);
}

// What a device is, laid at its start.
struct Dsv41DeviceShape {
    uint32_t capability;     // Of Dsv41Can.
    uint32_t slots;          // Users at once.
    uint32_t context_tokens; // A user's prompt and reply at most.
    uint32_t ring_tokens;    // The committed tokens a user holds unread: with as many it stalls and loses none.
    uint32_t step_tokens;    // The tokens a user commits a step at most.
    int32_t end_token;       // Committed last by a reply that ends of itself.
    // A reply's tokens at most, the device's own bound: a device with none holds its context here. The server lowers
    // to it a request's limit that is over it, and what the context leaves a request that brings none, before a place.
    uint32_t reply_tokens;
};
static_assert(sizeof(Dsv41DeviceShape) == 28);

// Why a device refuses a call. None of these is a client's fault: the server checks first and must not reach one.
enum class Dsv41DeviceError {
    none,
    bad_slot,    // No such slot.
    slot_taken,  // A place into a slot that holds a user.
    slot_free,   // A read or a free of a slot that holds none.
    no_prompt,   // No ids, or more cached ids than ids.
    context,     // The prompt and the reply's limit are over the context, or the limit is 0.
    stop_tokens, // More stop tokens than a user's slots.
    not_covered, // The sampling needs a capability the device's word has not.
    in_step,     // A place, a free or a begin while a step runs.
    script,      // A scripted reply or a fault for a slot that holds a user, or a reply longer than the fake holds.
    grammar,     // The sampling asks a form of every reply and brings no grammar.
    no_state,    // The device holds no state of the prompt: a device that prefills none serves the prompts it was laid.
    reply_limit, // The reply's limit is over the device's bound (Dsv41DeviceShape's reply_tokens).
    failed,      // The device failed and waits for its reset: every call is refused from then on.
    // The device holds the prompt's state and its launch does not take that state's user: the prompt's alone.
    state_refused,
    room_state, // The room the request names holds no state of its prompt.
    // The request asks a turn (Dsv41Room::turn) and the device makes no state of its prompt in its room now: it
    // serves no turn, the prompt is over a turn's rows, or the room's block is not idle. Nothing was made.
    turn_unseated,
};
inline constexpr size_t dsv41_device_errors = 17;

inline const char *dsv41_device_error_name(Dsv41DeviceError error) {
    constexpr const char *names[dsv41_device_errors] = {
        "none",
        "no such slot",
        "the slot holds a user",
        "the slot holds no user",
        "no prompt ids, or more cached ids than ids",
        "the prompt and the reply's limit do not fit the context",
        "more stop tokens than a user's slots",
        "the sampling needs a capability the device has not",
        "a step is running",
        "a scripted reply or a fault the fake cannot take",
        "the sampling asks a form of the reply and brings no grammar",
        "the device holds no state of the prompt",
        "the reply's limit is over what the device commits for one reply",
        "the device failed and is being reset",
        "the device's launch does not take the prompt's state",
        "the room the request names holds no state of the prompt",
        "the device seats no turn of the prompt in the room the request names",
    };
    return size_t(error) < dsv41_device_errors ? names[size_t(error)] : names[0];
}

// How a reply ended.
enum class Dsv41Finish : uint8_t {
    none,
    stop,  // The end token or a stop token was committed.
    limit, // The last token the limit allows was committed.
    fault, // The device failed the user mid-reply: what was committed stands and the request may be sent again.
    // A device that validates met the first token out of the reply's form: the tokens told before it are in the
    // form, it is not among them, and the request may be sent again.
    form,
    // A device that validates met that token where the form holds no more than the reply's end
    // (dsv41_grammar_whole): the tokens told are the reply whole, as of one that stopped. The user did not end
    // there: it committed the token and may commit more, none of them the reply's.
    whole,
};

// Whether a reply ended as its model's own: at its end token or a stop token, or whole where it left its form.
constexpr bool dsv41_finish_stopped(Dsv41Finish finish) {
    return finish == Dsv41Finish::stop || finish == Dsv41Finish::whole;
}

struct Dsv41Read {
    Dsv41DeviceError error;
    size_t count;       // The tokens written.
    Dsv41Finish finish; // Told with the reply's last token, and at every read after it.
};

// Where a prompt's user is laid.
struct Dsv41Seat {
    Dsv41DeviceError error; // none, or why the device takes no user of the prompt.
    bool any;               // Any free slot takes it.
    uint32_t slot;          // Not any: the one slot that takes it.
    bool later;             // Not now: no slot takes it at this edge and one may at a later one. No slot is told.
    uint32_t most = 0;      // reply_limit: the most max_tokens the prompt is taken with, where the device tells one.
};

enum class Dsv41Stepped : uint8_t {
    idle,    // No step was begun, or the last one's end was told.
    running, // The step has not ended: ask again in `due_ns`.
    ended,   // The step ended and its tokens are committed. Told once.
    // The step has not ended and the device still takes users into it: a place in a slot that holds no user is
    // answered as between steps, and its user commits in this step where the device can still lay it. Ask again
    // in `due_ns`.
    taking,
};

// A device that holds users in slots and commits their replies' tokens in steps. The server lays a user between
// steps, begins a step, asks whether it has ended without waiting on it, and reads each user's ring. A step that
// never ends is a wedge, which the server's own deadline sees. A step is the device's to size: a Galaxy served by
// launch (dsv41_galaxy.h) ends one at a served user's turn's end, at the commits of a user placed to stream and at
// its launch's end, so a place takes effect at its next begin: a lay, or inside a running launch the continuation of
// a slot's user whose turn has ended. A device may take users into a step in flight for a while (stepped() says
// `taking`: a Galaxy's lay until its launch's asks are taken), and the server then offers the requests that wait.
// The taking may end between the server's ask and its place: that place is answered in_step and its request waits
// for the step's edge. A free and a begin inside a step are in_step throughout.
class Dsv41ServeDevice {
  public:
    virtual ~Dsv41ServeDevice() = default;

    virtual const Dsv41DeviceShape &shape() const = 0;
    // Whether the device serves.
    virtual bool ready() const = 0;

    // Where a user of this prompt, asked a reply under `sampling`, is laid: any free slot on a device that prefills,
    // and on one that serves the states it was laid the slot that holds the prompt's state, or no_state; not now
    // where the device can take it only at a later edge. A device may seat a prompt later by what its sampling asks.
    // Reads the device's own memory; never waits.
    [[nodiscard]] virtual Dsv41Seat seat(const int32_t *ids, size_t count, const Dsv41Sampling &sampling) = 0;
    // Lays a user in a free slot its prompt is seated in, between steps or while stepped() says `taking`: its
    // prompt's ids, the first `cached` of them held by the device already, and what its reply is asked. The ids are
    // not kept past the call. `stream`: its client reads the reply as it is committed, so a device that sizes its
    // steps by its users' turns ends one at each of this user's commits; without it such a device may hold the
    // reply's tokens to its turn's end.
    [[nodiscard]] virtual Dsv41DeviceError place(uint32_t slot, const int32_t *ids, size_t count, size_t cached,
                                                 const Dsv41Sampling &sampling, bool stream) = 0;
    // Takes a user out of its slot between steps, finished or not.
    [[nodiscard]] virtual Dsv41DeviceError free(uint32_t slot) = 0;
    // The tokens a user committed since its last read, at most `room` of them, in order.
    [[nodiscard]] virtual Dsv41Read read(uint32_t slot, int32_t *tokens, size_t room) = 0;

    // Begins a step: every user that has not finished and has room in its ring commits up to shape().step_tokens.
    [[nodiscard]] virtual Dsv41DeviceError begin_step() = 0;
    // Whether the step begun has ended. Never waits.
    virtual Dsv41Stepped stepped(uint64_t &due_ns) = 0;
    // What a device with a thread of its own calls there once a step's end is the server's to ask for, in the
    // place of the server's asking again in stepped()'s time: it must not wait and must not call the device. Empty:
    // nothing, and before the caller's end. A device with no such thread takes no note of it.
    virtual void on_step_end(std::function<void()> ended) {
        (void)ended;
    }

    // The server's way out of a wedge: drops every user, ends the step that runs, and with them every prefix the
    // device held. The device is not ready until it serves again. Never waits.
    virtual void reset() = 0;
};

// A fault of the fake, for the replay harness's control: a check must fail on it.
enum class Dsv41FakeFault : uint8_t {
    none,
    leak,  // A reply's echo is of the prompt placed before its own: another user's.
    drift, // A reply's tokens depend on how many users were placed before it.
    form,  // A user's grammar is not honoured: its reply is the one made without it.
};

// The fake's rules, laid at startup.
struct Dsv41FakeRules {
    Dsv41DeviceShape shape;
    std::vector<int32_t> words;         // The tokens a made reply draws from, none of them the two below.
    int32_t think_end;                  // The token that ends a reply's reasoning.
    uint32_t reasoning_tokens;          // A made reply's tokens before think_end, in thinking mode.
    uint32_t content_low, content_high; // A made reply's tokens after it, by the prompt and the seed.
    uint32_t script_tokens;             // A scripted reply's tokens at most.
    uint64_t step_ns;                   // A step's time.
    uint64_t reset_ns;                  // A reset's time: the fake is not ready until it has passed.
    // A made reply's content opens with its prompt's ids from echo_offset on, echo_count of them or as many as the
    // prompt has; a count of 0: none.
    uint32_t echo_offset, echo_count;
    uint32_t tail_every;       // A made reply whose state is 0 mod tail_every ends its content with `tail`; 0: none.
    std::vector<int32_t> tail; // With tail_every: one token or more.
    // Every fault_every-th user placed fails where it would commit its token fault_index, 0 its first; 0: none.
    uint32_t fault_every, fault_index;
    Dsv41FakeFault fault;
    const Dsv41GrammarVocab *vocab; // What a user's grammar is walked by; null: no user brings one.
    // A user's grammar masks nothing: its reply is the one made without it, held token by token to the grammar, and
    // the first token out of it ends the reply as Dsv41Finish::form, or as Dsv41Finish::whole where the reply is
    // whole, as a device that validates on its host does.
    bool validates;
    // The most ids of a prompt the fake makes a turn of (Dsv41Room::turn): a longer one is turn_unseated. 0: none.
    uint32_t turn_tokens;
};

// What the fake counts of its users under a grammar: neither is expected, and a run that meets one says so.
struct Dsv41FakeFormCounts {
    size_t far_unknown; // Picks toward the end from a state whose distance the sweeps left unknown.
    size_t not_nearer;  // Picks toward the end that no allowed token brought nearer.
};

// The only device yet: no model, no chip. A user's reply is made from its prompt's ids and its seed (at
// temperature 0 from the prompt alone), so the same request gives the same tokens in any slot: in thinking mode
// reasoning_tokens words and think_end, then content_low to content_high words, then the end token. It honours the
// limit and the stop tokens, stalls a user whose ring is full, and takes a step's time and a reset's. For a test
// and the replay harness it replies with a script, fails a user at a set token and wedges at a set step; by its
// rules a made reply's content opens with an echo of its prompt and ends with a set tail, and users fail at a set
// pace. A user's grammar is honoured as a device's sampling would: the reply made without it is the model's wish,
// taken token by token where the user's state allows the token; where it does not, the allowed token a hash of the
// user and the position likes most is taken, and once the made reply is over the allowed token that leaves the
// fewest symbols to the grammar's end. A state's symbol on its shortest way is taken by a token of that one symbol
// where the vocabulary has one, so such a pick is nearer by one symbol at least and the reply ends; the grammar
// test holds every state of its grammars to that, and a pick that is not nearer is counted. By the rules' validates
// a grammar masks nothing instead: the made reply ends at its first token out of it (Dsv41Finish::form). A user whose
// top_p, top_k or penalties are off their identity has each word of its content picked by the sampling filters'
// reference (dsv41_filter_pick) on a row of the rules' words: the made word is the row's top, the others' logits and
// the noise are hashes of the place, the counts are the reply's own and a grammar's mask is the row's. Every other
// token of its reply, and every reply without such a field, is made as before. Nothing allocates after the
// constructor.
class Dsv41FakeDevice final : public Dsv41ServeDevice {
  public:
    // Throws std::invalid_argument on rules it cannot keep.
    explicit Dsv41FakeDevice(const Dsv41FakeRules &rules)
        : rules_(rules), slots_(rules.shape.slots), rings_(size_t(rules.shape.slots) * rules.shape.ring_tokens),
          scripts_(size_t(rules.shape.slots) * rules.script_tokens),
          echoes_(size_t(rules.shape.slots) * rules.echo_count), before_(rules.echo_count),
          fars_(rules.vocab ? size_t(rules.shape.slots) * far_states : 0),
          counts_(size_t(rules.shape.slots) * rules.words.size()), logits_(rules.words.size()) {
        const Dsv41DeviceShape &shape = rules.shape;
        const bool word_clash = std::any_of(rules.words.begin(), rules.words.end(), [&](int32_t word) {
            return word == shape.end_token || word == rules.think_end;
        });
        if (shape.slots == 0 || shape.context_tokens < 2 || shape.step_tokens == 0 ||
            shape.ring_tokens < shape.step_tokens || shape.reply_tokens == 0 ||
            shape.reply_tokens > shape.context_tokens || rules.words.empty() || word_clash ||
            rules.words.size() > dsv41_filter_tokens_most || rules.think_end == shape.end_token ||
            rules.content_low > rules.content_high) {
            throw std::invalid_argument("the fake device's rules: a slot, a context of 2 tokens, a step of 1, a ring "
                                        "of a step's tokens, a reply's bound of 1 token to its context, words that "
                                        "are not its two marks and are a filtered row's tokens at most, a content "
                                        "range");
        }
        if ((rules.tail_every == 0) != rules.tail.empty() ||
            (rules.fault == Dsv41FakeFault::leak && rules.echo_count == 0) || (rules.validates && !rules.vocab)) {
            throw std::invalid_argument("the fake device's rules: a tail with its pace and no pace without one, "
                                        "no leak without an echo, and no validation without a vocabulary");
        }
    }

    const Dsv41DeviceShape &shape() const override {
        return rules_.shape;
    }
    bool ready() const override {
        return ready_ && (!was_reset_ || since(reset_) >= rules_.reset_ns);
    }

    // It prefills: a prompt goes in any free slot.
    Dsv41Seat seat(const int32_t *, size_t count, const Dsv41Sampling &sampling) override {
        const bool unseated = sampling.room.turn && count > rules_.turn_tokens;
        return {unseated ? Dsv41DeviceError::turn_unseated : Dsv41DeviceError::none, !unseated, 0, false};
    }
    // Every step of it ends by its time, whoever reads: `stream` changes nothing here.
    Dsv41DeviceError place(uint32_t slot, const int32_t *ids, size_t count, size_t cached,
                           const Dsv41Sampling &sampling, bool) override {
        const Dsv41DeviceShape &shape = rules_.shape;
        if (running_ || slot >= shape.slots) {
            return running_ ? Dsv41DeviceError::in_step : Dsv41DeviceError::bad_slot;
        }
        User &user = slots_[slot];
        if (user.placed || count == 0 || cached > count) {
            return user.placed ? Dsv41DeviceError::slot_taken : Dsv41DeviceError::no_prompt;
        }
        if (sampling.max_tokens == 0 || count > shape.context_tokens ||
            sampling.max_tokens > shape.context_tokens - count) {
            return Dsv41DeviceError::context;
        }
        if (sampling.stop_count > dsv41_stop_tokens) {
            return Dsv41DeviceError::stop_tokens;
        }
        if (sampling.max_tokens > shape.reply_tokens) {
            return Dsv41DeviceError::reply_limit;
        }
        // A grammar is walked by the vocabulary it was compiled for: the fake's, by its count of tokens.
        const bool walked = !sampling.grammar || (rules_.vocab && sampling.grammar->tokens == rules_.vocab->size());
        if ((dsv41_sampling_needs(sampling) & ~shape.capability) != 0 || !walked) {
            return Dsv41DeviceError::not_covered;
        }
        if (dsv41_sampling_formed(sampling) && !sampling.grammar) {
            return Dsv41DeviceError::grammar;
        }
        const uint64_t placed_before = placed_++;
        user.placed = true;
        user.state = reply_state(ids, count, sampling);
        if (rules_.fault == Dsv41FakeFault::drift) {
            user.state = mix(user.state ^ placed_before);
        }
        user.reasoning = sampling.thinking ? rules_.reasoning_tokens + 1 : 0;
        user.echo = echo(slot, ids, count);
        user.content =
            rules_.content_low + uint32_t(user.state % (uint64_t(rules_.content_high) - rules_.content_low + 1));
        user.tail = rules_.tail_every != 0 && user.state % rules_.tail_every == 0 ? uint32_t(rules_.tail.size()) : 0;
        if (rules_.fault_every != 0 && placed_ % rules_.fault_every == 0) {
            user.faulty = true;
            user.fault = rules_.fault_index;
        }
        const bool held = sampling.grammar && rules_.fault != Dsv41FakeFault::form;
        user.formed = held && !rules_.validates;
        user.validated = held && rules_.validates;
        if (held) {
            user.grammar = *sampling.grammar;
            user.automaton = user.grammar.start;
        }
        user.filtered = (dsv41_sampling_needs(sampling) & filter_can) != 0;
        if (user.filtered) {
            user.words =
                dsv41_filter_words(sampling.temperature, sampling.presence_penalty, sampling.frequency_penalty);
            user.top_k = sampling.top_k;
            user.top_p = std::bit_cast<uint32_t>(sampling.top_p);
            std::fill_n(counts(slot), rules_.words.size(), uint16_t(0));
        }
        user.max_tokens = sampling.max_tokens;
        user.stop_count = sampling.stop_count;
        std::copy_n(sampling.stop_tokens, sampling.stop_count, user.stop_tokens);
        user.ignore_eos = sampling.ignore_eos;
        return Dsv41DeviceError::none;
    }

    Dsv41DeviceError free(uint32_t slot) override {
        if (running_ || slot >= rules_.shape.slots) {
            return running_ ? Dsv41DeviceError::in_step : Dsv41DeviceError::bad_slot;
        }
        if (!slots_[slot].placed) {
            return Dsv41DeviceError::slot_free;
        }
        slots_[slot] = {};
        return Dsv41DeviceError::none;
    }

    Dsv41Read read(uint32_t slot, int32_t *tokens, size_t room) override {
        if (slot >= rules_.shape.slots || !slots_[slot].placed) {
            return {slot >= rules_.shape.slots ? Dsv41DeviceError::bad_slot : Dsv41DeviceError::slot_free, 0,
                    Dsv41Finish::none};
        }
        User &user = slots_[slot];
        const size_t count = std::min<size_t>(room, user.committed - user.read);
        for (size_t i = 0; i < count; ++i) {
            tokens[i] = ring(slot, user.read++);
        }
        return {Dsv41DeviceError::none, count, user.read == user.committed ? user.finish : Dsv41Finish::none};
    }

    Dsv41DeviceError begin_step() override {
        if (running_) {
            return Dsv41DeviceError::in_step;
        }
        running_ = true;
        wedged_ = steps_++ == wedge_step_;
        begun_ = std::chrono::steady_clock::now();
        return Dsv41DeviceError::none;
    }

    Dsv41Stepped stepped(uint64_t &due_ns) override {
        due_ns = 0;
        if (!running_) {
            return Dsv41Stepped::idle;
        }
        const uint64_t elapsed = since(begun_);
        if (wedged_ || elapsed < rules_.step_ns) {
            due_ns = wedged_ ? std::max<uint64_t>(rules_.step_ns, 1000000) : rules_.step_ns - elapsed;
            return Dsv41Stepped::running;
        }
        for (uint32_t slot = 0; slot < rules_.shape.slots; ++slot) {
            commit(slot);
        }
        running_ = false;
        return Dsv41Stepped::ended;
    }

    // Every slot is as at the start: its user, and a script or a fault set for its next one, are gone.
    void reset() override {
        std::fill(slots_.begin(), slots_.end(), User{});
        running_ = false;
        wedged_ = false;
        was_reset_ = true;
        reset_ = std::chrono::steady_clock::now();
    }

    // The next user laid in `slot` replies with these tokens, and then with the end token unless its last is it.
    [[nodiscard]] Dsv41DeviceError script(uint32_t slot, const int32_t *tokens, size_t count) {
        if (slot >= rules_.shape.slots) {
            return Dsv41DeviceError::bad_slot;
        }
        if (slots_[slot].placed || count == 0 || count > rules_.script_tokens) {
            return Dsv41DeviceError::script;
        }
        std::copy_n(tokens, count, scripts_.begin() + ptrdiff_t(size_t(slot) * rules_.script_tokens));
        slots_[slot].script = uint32_t(count);
        return Dsv41DeviceError::none;
    }

    // The next user laid in `slot` fails where it would commit its token `index`, 0 its first.
    [[nodiscard]] Dsv41DeviceError fault_at(uint32_t slot, uint32_t index) {
        if (slot >= rules_.shape.slots) {
            return Dsv41DeviceError::bad_slot;
        }
        if (slots_[slot].placed) {
            return Dsv41DeviceError::script;
        }
        slots_[slot].fault = index;
        slots_[slot].faulty = true;
        return Dsv41DeviceError::none;
    }

    // The step that is begun as number `step`, 0 the first, never ends.
    void wedge_at(uint64_t step) {
        wedge_step_ = step;
    }
    void set_ready(bool ready) {
        ready_ = ready;
    }
    // The steps begun.
    uint64_t steps() const {
        return steps_;
    }
    const Dsv41FakeFormCounts &form_counts() const {
        return form_counts_;
    }

    // A state's symbols to the grammar's end are a line of 16 bits a state, the most states a grammar has.
    static constexpr size_t far_states = 65536;
    static constexpr uint16_t far_unknown = UINT16_MAX;
    // The sweeps that make a line. A state they leave unknown is taken as the farthest.
    static constexpr size_t far_sweeps = 64;

    // Lays the symbols from each state of a grammar to its end, the least, in `far`, a line of far_states: sweeps
    // from the last state down, each state one more than the nearest of its row's, until a sweep moves none. The
    // dead state, which no sweep visits, and a state that does not reach the end stay unknown. Returns the sweeps.
    // The sweep's count down ends at the dead state, 0, from a last state above it: dsv41_grammar_open takes no
    // tables of fewer than two states.
    static_assert(dsv41_state_dead == 0);
    static size_t make_far(const Dsv41Grammar &grammar, uint16_t *far) {
        for (uint32_t state = 0; state < grammar.states; ++state) {
            far[state] = (dsv41_grammar_flags(grammar, state) & dsv41_state_ended) != 0 ? uint16_t(0) : far_unknown;
        }
        size_t sweeps = 0;
        for (bool moved = true; moved && sweeps < far_sweeps; ++sweeps) {
            moved = false;
            for (uint32_t state = grammar.states - 1; state != dsv41_state_dead; --state) {
                const uint8_t *row = grammar.tables + grammar.rows_at + size_t(state) * dsv41_row_bytes;
                uint16_t least = far[state];
                for (size_t symbol = 0; symbol < 256 && least != 0; ++symbol) {
                    const uint16_t next = far[dsv41_grammar_word(row + symbol * 2)];
                    least = next < least - 1 ? uint16_t(next + 1) : least;
                }
                moved = moved || least != far[state];
                far[state] = least;
            }
        }
        return sweeps;
    }

    // Whether a token holds JSON's white space. A form takes any run of it between a JSON value's tokens, so most of
    // the tokens such a state allows hold some: picks by the hash alone would fill a reply with it.
    static bool spaced(const Dsv41GrammarVocab &vocab, size_t token) {
        const uint8_t *symbols = vocab.symbols(token);
        return std::any_of(symbols, symbols + vocab.count(token), [](uint8_t symbol) {
            return std::string_view(" \t\n\r").find(char(symbol)) != std::string_view::npos;
        });
    }

    // The allowed token of `state` that a hash of `place` and the token likes most, one that holds white space only
    // where no other is allowed; with `far`, a line make_far laid, the one whose walk leaves the fewest symbols to
    // the end, the hash between equals. -1: none is allowed.
    static int32_t pick(const Dsv41Grammar &grammar, const Dsv41GrammarVocab &vocab, uint32_t state,
                        const uint16_t *far, uint64_t place) {
        int32_t best = -1;
        uint16_t best_far = far_unknown;
        uint64_t best_liked = 0;
        for (size_t token = 0; token < vocab.size(); ++token) {
            if (!dsv41_grammar_allows(grammar, vocab, state, token)) {
                continue;
            }
            const uint16_t left =
                far ? far[dsv41_grammar_next(grammar, vocab, state, token)] : uint16_t(spaced(vocab, token));
            const uint64_t liked = mix(place ^ token);
            if (best < 0 || left < best_far || (left == best_far && liked > best_liked)) {
                best = int32_t(token);
                best_far = left;
                best_liked = liked;
            }
        }
        return best;
    }

    // The fields whose user's content words the filters pick.
    static constexpr uint32_t filter_can =
        dsv41_can_top_p | dsv41_can_top_k | dsv41_can_presence_penalty | dsv41_can_frequency_penalty;

    // What a made reply is drawn from: its prompt's ids and its seed, at temperature 0 the prompt alone.
    static uint64_t reply_state(const int32_t *ids, size_t count, const Dsv41Sampling &sampling) {
        uint64_t prompt = 0;
        for (size_t i = 0; i < count; ++i) {
            prompt = mix(prompt ^ uint32_t(ids[i]));
        }
        return mix(prompt ^ (sampling.temperature == 0.0f ? 0u : mix(sampling.seed ^ 0x5eedu)));
    }

    // A filtered row's logit of word `word` of `words`, FP32 bits, where a reply of `state` has its token `index`:
    // 8 for the word the reply makes there, the model's wish, and under 8 by a hash for every other.
    static uint32_t word_logit(uint64_t state, uint32_t index, size_t word, size_t words) {
        const uint64_t place = mix(state + index);
        const float logit = word == place % words ? 8.0f : float(mix(place ^ word) >> 40) * 0x1p-21f;
        return std::bit_cast<uint32_t>(logit);
    }

    // Round 1's value of that word: its penalised logit and tau times a noise near Gumbel's shape, -log2(-log2 u)
    // of a uniform u by a hash of the place and the word. The two logarithms are log2_q16's, so the noise is the
    // same bits on every host, and the product and the sum are the reference's own. It is the fake's own noise and
    // not the head's: a device's draws have another shape.
    static uint32_t word_noised(uint64_t state, uint32_t index, size_t word, uint32_t logit, uint32_t tau) {
        const uint64_t uniform = (mix(mix(state + index) ^ ~uint64_t(word)) >> 32) + 1;
        const uint32_t halvings = std::max<uint32_t>((32u << 16) - log2_q16(uniform), 1);
        const float noise = float(int32_t(16u << 16) - int32_t(log2_q16(halvings))) * 0x1p-16f;
        return dsv41_filter_add(logit, dsv41_filter_mul(tau, std::bit_cast<uint32_t>(noise)));
    }

  private:
    struct User {
        bool placed = false, faulty = false;
        Dsv41Finish finish = Dsv41Finish::none;
        uint64_t state = 0;
        // A made reply's tokens through think_end, then its echo's, its words' and its tail's.
        uint32_t reasoning = 0, echo = 0, content = 0, tail = 0;
        uint32_t script = 0; // A scripted reply's tokens; 0: the reply is made.
        uint32_t fault = 0;
        uint32_t max_tokens = 0, committed = 0, read = 0;
        uint32_t stop_count = 0;
        int32_t stop_tokens[dsv41_stop_tokens] = {};
        bool ignore_eos = false;
        bool formed = false, far_made = false; // Under a grammar; its states' distances are made.
        bool validated = false;                // Held to a grammar that masks nothing (the rules' validates).
        Dsv41Grammar grammar{};
        uint32_t automaton = 0; // The grammar's state after the tokens committed.
        bool filtered = false;  // A top_p, a top_k or a penalty off its identity: the filters pick its content words.
        Dsv41FilterWords words{};
        // As the filters' row takes them. A request that names neither holds a top_k of 0 and a top_p of 1, which
        // run no test: a user placed for its penalties alone takes round 1's candidate.
        uint32_t top_k = 0, top_p = 0;
    };

    // What a filtered row's two functions are told.
    struct WordRow {
        const Dsv41FakeDevice *device;
        const User *user;
    };

    static uint64_t since(std::chrono::steady_clock::time_point then) {
        return uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - then).count());
    }

    static constexpr uint64_t mix(uint64_t x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ x >> 27) * 0x94d049bb133111ebull;
        return x ^ x >> 31;
    }

    // log2 of x, 1 or more, with 16 bits of fraction, linear between two powers of two: integers alone.
    static constexpr uint32_t log2_q16(uint64_t x) {
        const uint32_t exponent = 63u - uint32_t(std::countl_zero(x));
        return exponent << 16 | uint32_t((x << (63u - exponent) << 1) >> 48);
    }

    int32_t &ring(uint32_t slot, uint32_t index) {
        return rings_[size_t(slot) * rules_.shape.ring_tokens + index % rules_.shape.ring_tokens];
    }

    // How often the reply of the user in `slot` has committed each word of the rules.
    uint16_t *counts(uint32_t slot) {
        return counts_.data() + size_t(slot) * rules_.words.size();
    }

    // Lays the echo of the user placed in `slot`, its prompt's window, and gives its count. With the leak the window
    // laid is the one of the prompt placed before, and this prompt's is kept for the next user.
    uint32_t echo(uint32_t slot, const int32_t *ids, size_t count) {
        const size_t offset = std::min<size_t>(rules_.echo_offset, count);
        const uint32_t own = uint32_t(std::min<size_t>(rules_.echo_count, count - offset));
        const auto kept = echoes_.begin() + ptrdiff_t(size_t(slot) * rules_.echo_count);
        if (rules_.fault != Dsv41FakeFault::leak) {
            std::copy_n(ids + offset, own, kept);
            return own;
        }
        const uint32_t laid = before_count_;
        std::copy_n(before_.begin(), laid, kept);
        std::copy_n(ids + offset, own, before_.begin());
        before_count_ = own;
        return laid;
    }

    // The reply's token `index` of the user in `slot`.
    int32_t token(uint32_t slot, uint32_t index) const {
        const User &user = slots_[slot];
        if (user.script != 0) {
            return index < user.script ? scripts_[size_t(slot) * rules_.script_tokens + index] : rules_.shape.end_token;
        }
        if (index + 1 == user.reasoning) {
            return rules_.think_end;
        }
        const uint32_t echo_end = user.reasoning + user.echo, words_end = echo_end + user.content;
        if (index >= user.reasoning && index < echo_end) {
            return echoes_[size_t(slot) * rules_.echo_count + index - user.reasoning];
        }
        if (index >= words_end) {
            return index - words_end < user.tail ? rules_.tail[index - words_end] : rules_.shape.end_token;
        }
        return rules_.words[size_t(mix(user.state + index) % rules_.words.size())];
    }

    // The tokens of the reply a user makes without its grammar, before a tail and the end token.
    static uint32_t made_tokens(const User &user) {
        return user.script != 0 ? user.script : user.reasoning + user.echo + user.content;
    }

    // The allowed token of a user under a grammar where its made token is not: while the made reply lasts by the
    // hash alone, after it toward the end, on the distances of the user's grammar, made at its first such pick.
    int32_t picked(uint32_t slot) {
        User &user = slots_[slot];
        const uint64_t place = mix(user.state + user.committed);
        if (user.committed < made_tokens(user)) {
            return pick(user.grammar, *rules_.vocab, user.automaton, nullptr, place);
        }
        uint16_t *far = &fars_[size_t(slot) * far_states];
        if (!user.far_made) {
            make_far(user.grammar, far);
            user.far_made = true;
        }
        const int32_t token = pick(user.grammar, *rules_.vocab, user.automaton, far, place);
        const uint16_t here = far[user.automaton];
        form_counts_.far_unknown += here == far_unknown;
        form_counts_.not_nearer +=
            token >= 0 && far[dsv41_grammar_next(user.grammar, *rules_.vocab, user.automaton, size_t(token))] >= here;
        return token;
    }

    // Whether a user's reply has at `index` a word its filters pick: a word of its content.
    static bool filters_at(const User &user, uint32_t index) {
        const uint32_t words_at = user.reasoning + user.echo;
        return user.filtered && user.script == 0 && index >= words_at && index < words_at + user.content;
    }

    static bool word_allowed(const void *context, uint32_t word) {
        const WordRow &row = *(const WordRow *)context;
        const Dsv41GrammarVocab &vocab = *row.device->rules_.vocab;
        const int32_t token = row.device->rules_.words[word];
        return token >= 0 && size_t(token) < vocab.size() &&
               dsv41_grammar_allows(row.user->grammar, vocab, row.user->automaton, size_t(token));
    }

    static uint32_t word_value(const void *context, uint32_t word, uint32_t logit) {
        const User &user = *((const WordRow *)context)->user;
        return word_noised(user.state, user.committed, word, logit, user.words.tau);
    }

    // The word the filters pick where a filtered user's reply makes `made`: the reference's token on the row of the
    // rules' words, of which a user under a grammar has those its state allows. `made` where it allows none.
    int32_t filtered(uint32_t slot, int32_t made) {
        const User &user = slots_[slot];
        const size_t words = rules_.words.size();
        for (size_t word = 0; word < words; ++word) {
            logits_[word] = word_logit(user.state, user.committed, word, words);
        }
        const WordRow context{this, &user};
        const Dsv41Filtered picked =
            dsv41_filter_pick({logits_.data(), words, counts(slot), user.words, user.top_k, user.top_p,
                               user.formed ? word_allowed : nullptr, word_value, &context});
        return picked.error == Dsv41FilterError::none ? rules_.words[picked.token] : made;
    }

    // A filtered user's counts after it commits `token`; a count stays at the filters' most.
    void count(uint32_t slot, int32_t token) {
        if (!slots_[slot].filtered) {
            return;
        }
        uint16_t *held = counts(slot);
        for (size_t word = 0; word < rules_.words.size(); ++word) {
            const bool counted = rules_.words[word] == token && held[word] < dsv41_filter_count_most;
            held[word] = uint16_t(held[word] + counted);
        }
    }

    // The token a user under a grammar commits where its made reply has `made`, and the grammar's state after it.
    int32_t formed(uint32_t slot, int32_t made) {
        User &user = slots_[slot];
        const Dsv41GrammarVocab &vocab = *rules_.vocab;
        const bool forced = (dsv41_grammar_flags(user.grammar, user.automaton) & dsv41_state_forced) != 0;
        const bool allowed = !forced && made >= 0 && size_t(made) < vocab.size() &&
                             dsv41_grammar_allows(user.grammar, vocab, user.automaton, size_t(made));
        const int32_t next = forced    ? int32_t(dsv41_grammar_forced(user.grammar, user.automaton))
                             : allowed ? made
                                       : picked(slot);
        if (next >= 0) {
            user.automaton = dsv41_grammar_next(user.grammar, vocab, user.automaton, size_t(next));
        }
        return next;
    }

    // One step of a user: tokens into its ring until it finishes, the ring is full or the step's count is done.
    void commit(uint32_t slot) {
        User &user = slots_[slot];
        const Dsv41DeviceShape &shape = rules_.shape;
        for (uint32_t i = 0; user.placed && i < shape.step_tokens; ++i) {
            if (user.finish != Dsv41Finish::none || user.committed - user.read == shape.ring_tokens) {
                return;
            }
            if (user.faulty && user.committed == user.fault) {
                user.finish = Dsv41Finish::fault;
                return;
            }
            const int32_t made = token(slot, user.committed);
            const int32_t wished = filters_at(user, user.committed) ? filtered(slot, made) : made;
            if (user.validated && !dsv41_grammar_take(user.grammar, *rules_.vocab, user.automaton, wished)) {
                user.finish =
                    dsv41_grammar_whole(user.grammar, user.automaton) ? Dsv41Finish::whole : Dsv41Finish::form;
                return;
            }
            const int32_t next = user.formed ? formed(slot, wished) : wished;
            if (user.formed && next < 0) {
                user.finish = Dsv41Finish::fault;
                return;
            }
            ring(slot, user.committed++) = next;
            count(slot, next);
            const bool stops =
                (!user.ignore_eos && next == shape.end_token) ||
                std::find(user.stop_tokens, user.stop_tokens + user.stop_count, next) !=
                    user.stop_tokens + user.stop_count;
            user.finish = stops                               ? Dsv41Finish::stop
                          : user.committed == user.max_tokens ? Dsv41Finish::limit
                                                              : Dsv41Finish::none;
        }
    }

    Dsv41FakeRules rules_;
    std::vector<User> slots_;
    std::vector<int32_t> rings_;   // A slot's ring_tokens.
    std::vector<int32_t> scripts_; // A slot's script_tokens.
    std::vector<int32_t> echoes_;  // A slot's echo_count.
    std::vector<int32_t> before_;  // With the leak: the window of the prompt placed last, before_count_ ids of it.
    std::vector<uint16_t> fars_;   // A slot's far_states.
    std::vector<uint16_t> counts_; // A slot's count a word of the rules.
    // A filtered row's logit a word of the rules: one row for every slot. stepped() commits the slots in turn on
    // the thread that calls the device, which is the server loop's alone, so no two picks are made at once.
    std::vector<uint32_t> logits_;
    uint32_t before_count_ = 0;
    Dsv41FakeFormCounts form_counts_{};
    bool ready_ = true, running_ = false, wedged_ = false, was_reset_ = false;
    uint64_t steps_ = 0, wedge_step_ = UINT64_MAX, placed_ = 0;
    std::chrono::steady_clock::time_point begun_{}, reset_{};
};

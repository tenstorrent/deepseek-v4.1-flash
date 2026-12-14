// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The first real device behind the DeepSeek V4.1 server: a Blackhole Galaxy that holds the placed load, served by
// launch. A launch's users laid from a state are the device's slots, a
// slot a state of the seam's, in its order: the users whose states the bench's line lays. A state is a premade one,
// so a prompt is served only when its ids are a state's the device was given, in that state's slot, or go on from
// them (a continuation, a prompt's tail: below). A reply's limit
// is the rules' (reply_tokens) and may pass a launch's verifies: its turn is then carried. The places of one begin
// share its launch: the
// lay of every state, then one free launch of the device's own steps in which a slot nobody placed commits nothing.
// The Galaxy stays open from the first launch to the device's end: the first lay is the seam's lay(), with the
// bench's check launch and compare, once; each later launch's lay is a relay (Dsv41GalaxyLaunches::relay) behind
// the launch before it, on the open Galaxy with no reload and no check launch between. Between two launches the
// launch thread waits inside lay() for the next begun step: a launch's time (launch_ns) runs from its own begin and
// not across the wait, and a failure inside the wait fails the device as any. The end's file a seam writes when
// lay() returns holds the last launch's end.
// A served user's committed tokens are read from its ring at its turn's end, beside the launch, or at the launch's
// end on the quiet Galaxy, and a step of the device ends at either: the launch runs on behind a reply. Each of these
// is a host stand-in.
//
// A reply told as the device commits: a user placed to stream is also taken while its turn runs, once a verify of
// the launch, and a step of the device ends at each such take that read a token. Every take beside a launch is one
// bracketed read (Dsv41GalaxyLaunches::take), and one whose bracket does not stand tells nothing and is made again
// at the next poll. The take at a turn's end stays the reply: the ids a stream was told must begin it, and a reply
// that does not begin with them means a read beside the launch was not sound, which is every user's: the device
// fails by that name.
//
// A reply's form is held by validation: the launch samples every user free, and the host walks the ids each take
// reads of a user placed with a grammar through it (dsv41_grammar_take) before they are told. Such a user is taken
// once a verify, stream or not. Its first token out of the form ends its reply there, by that name
// (Dsv41Finish::form) and with the tokens before it told; its user runs on in the launch, read by nobody, and no
// other user is touched. Where the form holds no more than the reply's end there (dsv41_grammar_whole) the reply
// is whole (Dsv41Finish::whole), as of one that stopped, the token and what the user commits behind it no part of
// it.
//
// A continuation: while its launch runs a slot keeps the ids its user committed since the lay, and a prompt that is
// its state's ids and those, placed once that user's turn has ended, is armed by the step-edge latch in the running
// launch with no lay. A slot is taken before it is armed, so its arm counts from
// the position its reply ended at. Its limit is at most the verifies left behind the arm (arm_room). After its
// launch's end such a prompt has no state on a launch with no reach; under one its user stands and the next begin
// asks it (below). An arm answered unserved or running, one not taken in its wait, and with no reach a
// continuation its launch ended before are the slot's fault alone. An arm that was not taken stays armed on the
// owners, where an edge behind the wait could still apply it: no arm follows it in its launch, the tokens its user
// would commit are read by nobody, and the next lay lays the user anew.
//
// A state that arrives: a slot may hold no state at the open and be given one later (the hand-off's receiver, on a
// thread of the seam's). Until then the slot seats no prompt. A lay lays the states that had arrived when it
// began and says which (Dsv41GalaxyLaunches::laid): a slot it did not lay is none of its launch's users, so a
// prompt of a state that arrived behind the lay waits for the next and is never armed in the running launch.
//
// A state given back: a slot that is freed gives its state back to the seam (Dsv41GalaxySeam::give_back) where
// nothing reads it. With no lay in flight that is at the free (a lay is in flight from a begun step the launch
// thread took to its launch's end). A lay reads the states from its begun step to its launch's begin: what is freed
// there goes back at the begin. Beside the running launch, which reads no state, a slot's goes back at the free: a
// seat is free when its reply ends, at its user's own end or at the server's (a stop string, a token that ends a
// reply by its id, a form left, a client gone). One freed inside its turn leaves the launch its user, which commits
// on to the lay's end read by nobody: where its state leaves, no seat inside that launch is tried for the slot's next
// state, which is the next lay's and is owed the lay's cut as a state whose seat did not stand. A slot placed again
// by then keeps its state. The call is the device's, under its lock: a slot's ids, once it has them, change there and
// nowhere else, never beside a lay that reads them. A premade state stays its slot's. One that arrived leaves it:
// the slot has no ids and seats no prompt, a continuation of the reply it just told among them, until another state
// arrives, which the next lay lays; the user it leaves in a running launch stays ended there, read by nobody.
//
// A state offered again: a state that arrived and whose prompt was never placed (its request refused before a seat,
// its client gone) is freed by no slot. An offer under the nonce of a state its slot still holds asks the device
// (Dsv41GalaxySeam::on_offer), which gives that state back by the rule above, as a freed slot's: where the slot holds
// no user and nothing reads the state, and the offered state takes its room. Where the slot holds a user, its user's
// turn runs or a lay reads the states, the state stays and the offer is refused as held.
//
// A lay takes users while it is in flight: from its begun step to its launch's asks, which are taken behind the lay
// (take_asks), stepped() says `taking` and a place in a slot that holds no user is taken as between launches. The
// launch asks the users placed by then whose state the lay laid; one whose state arrived behind the lay's read
// stays placed for the next lay, counted in the launch's line of its asks. Before the lay the launch thread holds
// the rules' gather: gather_ns past the earliest placement that waits on a launch, and no longer once every slot
// holds a user. A user that waited through a launch is past its gather by then, and a continuation, armed in its
// running launch, begins no lay: neither holds one. A free inside a step is in_step as ever, so no state is given
// back inside the hold or the lay; a slot freed at the edge before them and placed again inside them keeps its
// state, as one placed again at an edge does. A failure or the device's end inside the hold ends it.
//
// A state the launch does not take: a slot's state may be one no lay lays, by a rule of the launch that the seam
// names (Dsv41GalaxySeam::refusal). Its own prompt is refused at the seat by that name
// (Dsv41DeviceError::state_refused) and placed nowhere, so no step is begun for it; the state is given back as a
// freed slot's is, and the launch's other users are served as if it had not arrived.
//
// A state's room: a state a lay lays may take fewer tokens than a launch's verifies, by the same rule
// (Dsv41GalaxySeam::room: a short prompt's user stays within the entries its launch holds for it). A request that
// would move its user past it since the lay is the request's to lower (Dsv41DeviceError::reply_limit, the seat's
// `most` what the prompt takes), at its seat and its place, a continuation's too.
//
// One prompt's state in two slots (twins: two requests of one prompt, a state made for each): a prompt is seated in
// the first slot that takes it and holds no user, so each twin is served at once, in either slot, and none waits
// behind the other's reply; where every slot that takes it holds a user it waits for the first of them.
//
// A request that names its room (Dsv41Sampling's room, a front's word): the one slot whose state arrived under the
// room's nonce takes its prompt, at its seat and at its place, so each twin is served from the state made for it and
// a room's offer or release never takes the state another request is seated on. A room that holds no state of the
// prompt, a premade state's slot among them, refuses it by that name (Dsv41DeviceError::room_state); a state that
// waits at the seam under the nonce has it wait.
//
// A device that is ready can serve (the rules' warm): behind the open the launch thread waits for its server's word
// that it listens (begin), then calls the seam's lay, with no step begun, and runs one launch that asks no slot; the
// device is ready, and seats a prompt, only behind that launch's end. So a server's first request is a relay's
// launch, a lay or a first launch that fails is a device that was never ready, and a state that arrives meanwhile is
// the next relay's. The lay waits for the server because its host work holds the process's memory map for tens of
// seconds: a server built beside it does not listen, and has no stop of its own, until that work ends. Without the
// rule the device is ready behind its open and the lay waits for the first begun step, whose users its first launch
// asks.
//
// The Galaxy is reached through a seam (Dsv41GalaxySeam), which a host test makes: the class holds no backend type.
// Threads: the server's loop thread calls the device, and no call of it touches the Galaxy or waits; one launch
// thread owns every call of the seam that reaches the Galaxy (open, lay and its launches); one timer thread
// touches neither and ends the process. Six calls of the seam are made off the launch thread, and none of them
// touches the Galaxy: bounds() by the constructor, and states(), state_ids(), refusal() and room() by a seat or a
// place on
// the loop's thread, which read host memory laid at open and are called only once it has returned, and give_back()
// by a free or a refused seat there. A
// failure is a reset,
// and the first reset is the process's exit by name for a supervisor to restart: a launch that does not end in
// launch_ns, a seam's call that throws and the server's reset() each fail the device, which then refuses every call
// (Dsv41DeviceError::failed), reads the seam's report where the launch thread still answers, and leaves stop_ns
// after the failure whatever the seam's reads do.
//
// A user that stands, on a launch whose lay allots a reach (Dsv41GalaxyBounds::reach, which a reply over a launch's
// verifies is held to): behind a launch's end every user stays where the launch left it, on the Galaxy's own caches,
// and the next lay is a relay of the slots to lay fresh (Dsv41GalaxyLaunches::relay). A slot keeps the ids its user
// committed since it was laid from its state, across launches, the reach's at most. A served user whose turn runs
// on at its launch's end with tokens committed in it is carried: its slot stays placed, its reply's ids so far stay
// told, and the next launch asks it the tokens its request has left. A continuation (its state's ids and those
// committed since, its user's turn ended) placed between launches is asked at the next begin from where its user
// stands. A state's own prompt on a user that has moved is rolled back: its slot is named fresh at the next relay;
// one placed while that relay lays waits for the relay after it, as a state that arrived behind the relay's read
// does. A user placed while another's turn is carried is asked beside it at the next begin, and a freed slot's
// state is given back beside a carried turn's launches as beside any. A carried turn whose slot is freed between its
// launches ends where its user stands. A user nobody reads on (its slot freed inside its turn, or an arm of it not
// taken in its wait) has strayed: its slot is named fresh at the next relay and has no continuation until then. A
// served user that commits nothing in a launch it does not finish is its slot's alone: its reply ends as a fault
// (Dsv41Finish::fault) and the device serves on. With no reach nothing stands: every relay lays every slot's user at
// its state again, and a continuation has no state behind its launch's end.
//
// A prompt's tail: a prompt that is a slot's user's ids so far (its state's and those its user committed since) and
// more is that user's too, the ids past them its tail, the rules' tail_tokens at most: a state's own prompt with a
// tail where its user is at its state, as a prefill that hands a prompt off short of its end leaves it, and under a
// reach a continuation with one. It is seated as a state's own prompt is: in its slot between launches, and not now
// while a launch runs, for the next begin (the latch stages no forced token, so no arm takes a tail and none is
// placed inside a running launch). Its place lays the tail behind the slot's ids since its state, and the begin's
// ask has the launch force it (Dsv41GalaxyAsk's forced): its user commits those tokens as given before it samples,
// the launch's bound of them a launch at most (Dsv41GalaxyBounds::forced_tokens), and a longer tail's turn is carried
// as any, each next ask forcing the rest from where its user stands. A take reads the forced tokens as it reads any,
// and they must be the tail's: a launch that committed another, or ended a turn inside its tail, did not force what it
// was given, which is every user's: the device fails by that name. They are their user's ids since its state and no
// reply's: a read tells the tokens past the tail alone, and the request's limit counts those. Where several free slots
// take a prompt, the one whose launch forces the fewest is its seat. A tail over the rules' bound has no state
// (no_state), in a line with its counts; a user that has strayed, and a user that has moved where the prompt does not
// hold its ids, takes none. With no reach a tail and its reply are one launch's: the rules' two bounds are held to
// that. A turn's line: its tail's tokens, the launches that forced them and the time from its place to its first reply
// token.
//
// A lay cut short, under the rules' cut_steps, on a launch with a reach whose seam cuts (Dsv41GalaxyBounds::cuts): a
// prompt that waits for the next begin while a lay runs does not wait the lay out. A prompt waits on a slot where a
// seat answered it not now with the slot's user unlaid or at rest, where a place answered it in_step behind the lay's
// asks and ahead of its begin, and where it was placed into the lay and its launch
// neither asks it nor owes it an arm. The next begin serves it where the slot's user is laid and at rest, and where
// the slot's state is the next relay's to lay with no staging of it beside the launch still to come (its seat inside
// the launch did not stand). The launch thread then cuts the lay (Dsv41GalaxyLaunches::cut) at the verify's edge a
// whole verify ahead of the steps done, once a lay, at a step of the rules' cut_steps at least that leaves a verify
// of the lay behind it, and behind no arm or seat an edge did not take. A cut that stands is the lay's end: a turn
// that runs is carried as at any lay's end, the next relay lays the state, and the next begin asks the prompt, its
// tail forced. TT_LAB_CUT_RETRY allows one fallback four steps later after a refusal, with the same minimum
// saving. If neither stands the lay runs out. The final attempt's line gives the
// slot, the step, the steps done and the seam's time; the lay's line says the step it was cut at. Under the rules'
// cut_arrivals a state the launch staged is owed the cut with no prompt behind it yet: the lay is cut as the staging
// ends, the relay lays the state, and its prompt is seated in the next lay where it would have waited this one out.
// A state that returned onto what the Galaxy keeps of its session (the seam's returns) is the relay's alone: no seat
// inside the launch is tried for it, and it is owed its cut from the launch's first poll behind its arrival.
// Under the rules' cut_stops a turn its launch stopped short of its ask's limit (Dsv41GalaxyLaunches::stopped) is owed
// the cut too, from the sweep that read it stopped: its user commits no token more in the lay, and the next begin
// carries the turn on where it would have stood the lay out.
//
// The sampling filters: a launch runs the head's test rounds (its mode) when one of its begin's asks asks a top_k or
// a top_p (dsv41_galaxy_filtered), and serves a request line's two cut words then alone; every other launch is the
// plain one, at its time. A request at temperature 0 asks none: its row takes its top, which every kept set holds.
// A prompt that asks a filter while a launch runs without the rounds is seated later (a seat takes the request's
// sampling): no edge arms it there, and the next begin asks it under the mode, a state's own prompt behind the next
// relay and, under a reach, a continuation from where its user stands. With no reach a continuation has no later
// lay and is refused not_covered.
//
// A reply's form on the Galaxy: a reply that may call no tool (Dsv41Sampling's no_calls: a chat request that
// declares none, or chooses none) has the call block's tag barred from its first token on, an edit of its user's rows
// (Dsv41GalaxyEdit, a ban of the vocabulary's tag token), so that form is enforced where every other is checked and
// the reply goes on as content. A device with no vocabulary knows no tag and bars none. Every launch's rows take
// their edits, with the test rounds or
// without (the bit with no user's edit costs a step nothing measured), so a prompt that lays one is seated as a
// plain one is, inside a running launch too, and never waits for a begin.

#pragma once

#include "serve/dsv41_device.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// What a launch is on the Galaxy the seam reaches, from the device's constants and the bench's line.
struct Dsv41GalaxyBounds {
    uint32_t users;          // The launch's users.
    uint32_t slots;          // Those of them laid from a state, a slot each: 1 to users.
    uint32_t steps;          // A launch's steps, a verify and a draft step in turn.
    uint32_t user_rows;      // A user's rows: the tokens it commits a verify at most.
    uint32_t ring_tokens;    // A user's ring of committed tokens, which nobody reads inside a free launch.
    uint32_t group_entries;  // The entries the lay's deal holds ahead of a user's position.
    uint32_t stop_tokens;    // A request line's stop tokens, the end token among them.
    uint32_t context_tokens; // The context no turn passes: the line's --carry-context, the model's with no reach.
    // The positions past its state a lay allots a user's pages for (the line's --carry-reach): what a turn is carried
    // within. 0: no turn is carried.
    uint32_t reach;
    // The most tokens of a prompt's tail a launch forces on a user, its verifies of its rows at most; 0: it forces
    // none. A user asked them all commits them and no token behind them in that launch: its turn runs on.
    uint32_t forced_tokens;
    // Whether the seam cuts a running lay short (Dsv41GalaxyLaunches::cut).
    bool cuts;
    // Whether a state the seam seats may hold an image's rows (image words among its ids, dsv41_image_wire.h): the
    // device then takes a prompt with images (dsv41_can_images).
    bool images;
    // The most ids of a prompt the seam makes a turn's state of (Dsv41GalaxySeam::turn): a state of the prompt's
    // first ids whose other ids the launch forces as its tail. 0: the seam makes none.
    uint32_t turn_tokens;
};

// Why a launch of `bounds` is not one this device serves, by the bound's name and its numbers; empty when it is.
std::string dsv41_galaxy_refusal(const Dsv41GalaxyBounds &bounds);

// Whether a slot's user forces the last `tail` of a prompt's `count` ids `ids`, of which the first `held` are its
// state's (its step's token their last) and the next `since` its user committed since: a tail of tokens; or, its
// user at its state, one whose image words, its first ids, with its step's token's are the `rows` image words its
// state brings rows of (Dsv41GalaxySeam::tail_rows), its prompt's last id a token: an image's words lie together, so
// those past the state's step's token are the tail's first. An image's row is a state's: a launch forces tokens and
// stages a user's tail rows for the begin that lays the user at its state alone.
bool dsv41_galaxy_tail_held(const int32_t *ids, size_t count, size_t held, size_t since, size_t tail, uint32_t rows);

// A token an ask bars from its user's reply, or the one token it holds the reply to (`forced`): an edit of each of
// the user's rows at every verify its request line stands (a request line's edits).
struct Dsv41GalaxyEdit {
    int32_t token;
    bool forced;
};
inline constexpr size_t dsv41_galaxy_edits = 2;

// What a launch is asked for a slot's user.
struct Dsv41GalaxyAsk {
    bool served;          // Whether it is asked a reply: a user that is not is laid ended and commits nothing.
    uint32_t temperature; // FP32 bits, as a user's line holds it.
    uint64_t seed;
    uint32_t max_tokens;                  // The tokens its user commits from the launch's begin at most.
    int32_t stops[dsv41_stop_tokens + 1]; // The first stop_count of them, the end token first.
    uint32_t stop_count;
    uint32_t top_k;                            // Of a served ask, the request's: 0 for no count test.
    float top_p;                               // Of a served ask, the request's, over 0 to 1: 1 for no mass test.
    Dsv41GalaxyEdit edits[dsv41_galaxy_edits]; // Of a served ask, the first edit_count of them, two tokens.
    uint32_t edit_count;
    // Of a served ask at a begin, a prompt's tail: the first `forced` tokens its user commits from the launch's begin
    // are the `forced` at `tail`, in order, whatever its rows hold best; none of them ends its turn, a stop token
    // or not, and max_tokens counts them and is past them. The launch's bound of them at most
    // (Dsv41GalaxyBounds::forced_tokens). The device's memory, which stands until the begin returns. 0 and null: the
    // user samples from its first.
    uint32_t forced;
    const int32_t *tail;
    // Of a served ask, its near ties (Dsv41GalaxyRules::near_gap): the gap, FP32 bits, and the count of its prompt's
    // ids, which its request line's entry stands a drafter's window past. 0: its rows take their best alone.
    uint32_t near;
    uint32_t near_prompt;
    // Synthetic mean acceptance length in thousandths of tokens per verify cycle (1000..accept_rows*1000); 0: off.
    uint32_t accept_milli;
};

// Whether an ask asks a filter: its launch runs the test rounds.
constexpr bool dsv41_galaxy_filtered(const Dsv41GalaxyAsk &ask) {
    return ask.served && (ask.top_k != 0 || ask.top_p != 1.0f);
}

// What a take read of a served user.
struct Dsv41GalaxyTook {
    size_t count;       // The tokens written, from the first.
    Dsv41Finish finish; // Its request line's state as finished() last showed it: none when it runs on.
    bool stood;         // Whether the take's bracket stood; one that did not counts no token.
};

// What a slot's block's owners did with a continuation armed beside a launch (the step-edge latch's answers).
enum class Dsv41GalaxyArmed : uint8_t {
    applied,  // Taken at a step edge: the user runs on by the ask from the step told.
    unserved, // Refused at an edge: the ask's limit is not past the user's position.
    running,  // Refused at an edge: the user's turn has not ended.
    untaken,  // No edge took it within the wait: none followed the arm.
};
struct Dsv41GalaxyArm {
    Dsv41GalaxyArmed status;
    uint32_t step; // The launch's step the edge that answered released; with untaken, 0.
};

// The launches of one lay: the trunk's launch calls as a free launch uses them (dsv41_launch_begin, a read of the
// loop lines in dsv41_launch_stepped's place, dsv41_launch_end; a free launch has no release). Any call may throw.
class Dsv41GalaxyLaunches {
  public:
    virtual ~Dsv41GalaxyLaunches() = default;
    // Whether the lay laid `slot`'s state for its user: not where the state had not arrived when the lay began. A
    // slot it did not lay is asked nothing by begin and is read by no take, arm or end. No Galaxy.
    virtual bool laid(size_t slot) const = 0;
    // Lays for the next launch, behind a launch's end and before the next begin, the Galaxy open, with no reload and
    // no check launch. `fresh`, a slot each, names the users laid at their states again. A slot whose state arrived
    // or left since the lay before is laid from what it holds now whatever is named, and laid() answers for the
    // relay from here. Under a reach (Dsv41GalaxyBounds::reach) every other user stands where its launch left it,
    // on the Galaxy's own caches; with none every user is laid again, and `fresh` names every slot.
    virtual void relay(const uint8_t *fresh) = 0;
    // Lays each slot's user's line and request line, `asks` a slot each, and begins a launch. Returns the time its
    // chips' start was posted for, std::chrono::steady_clock's ns since its epoch: no step of it begins before, and
    // the time may lie ahead of the return. A user whose ask forces tokens commits them a user's rows a verify, the
    // last of them in a verify of fewer. It commits no token behind them in the launch where its ask forces the
    // bound's whole (Dsv41GalaxyBounds::forced_tokens), and where the launch ends its user's commits short of the
    // ask's limit (a user laid unscanned, at its group's edge) it forces the ask's tokens that far and no token
    // behind them: either way the user's turn runs on, the tokens it committed the tail's own.
    virtual uint64_t begin(const Dsv41GalaxyAsk *asks) = 0;
    // Whether the launch begun runs the test rounds, one of its begin's asks having asked a filter
    // (dsv41_galaxy_filtered): an arm that asks one is applied in such a launch alone. No Galaxy.
    virtual bool filters() const = 0;
    // The steps every chip of the launch shows done. A read of the Galaxy beside the running launch.
    virtual uint32_t stepped() = 0;
    // Each slot's user's request line's state into `finishes`, a slot each: none while it runs; a slot asked nothing
    // is laid ended at its limit. A read of the Galaxy beside the running launch, for the users last shown running.
    virtual void finished(Dsv41Finish *finishes) = 0;
    // Whether the launch has stopped `slot`'s user short of its ask's limit, as finished() last read it (a user laid
    // unscanned, at its group's edge, and one that has committed the bound's whole of forced tokens): it commits no
    // token more in the launch, and its turn runs on behind the next begin. No Galaxy.
    virtual bool stopped(size_t slot) const = 0;
    // One slot's user into `tokens`, at most `room` of them: of a user finished() last showed running, the tokens it
    // committed since its last take that stood; of one it showed ended, its reply whole, from the position its
    // turn began at (the begin's, or its last applied arm's). The tokens its ask forced are among them, as it
    // committed them. Reads of the Galaxy beside the running launch,
    // bracketed by two reads of the steps its owner's tile has done: the take stands when both are the same count
    // and that count is odd, a draft step, in which no user commits, or the launch's steps, behind which nothing
    // moves. A take that does not stand counts no token, whatever it wrote, and moves nothing of the seam's: nothing
    // is concluded from its words, not a fault either.
    virtual Dsv41GalaxyTook take(size_t slot, int32_t *tokens, size_t room) = 0;
    // A continuation of `slot`'s user by the step-edge latch, beside the running launch: `ask`, which forces no
    // token, from the position its last take read, staged on its block's owners and read back, armed, and what the
    // owners did with it at the edge that took it, waited for `wait_ns` from the call at most. Applied, the user runs
    // on and finished() shows it running again; any other answer moved nothing of the user. One arm at a time, and none
    // behind an untaken one in its launch.
    virtual Dsv41GalaxyArm arm(size_t slot, const Dsv41GalaxyAsk &ask, uint64_t wait_ns) = 0;
    // Seats, inside the running launch, the states that arrived behind the lay for the `count` slots `slots`, whose
    // users the launch holds ended: each state's line taken by its user at a step edge and its caches written beside
    // the launch, waited for `wait_ns` from the call at most. `seated`, a slot of `slots` each: whether its user
    // stands on its state, its turn ended; laid() then answers for it and an arm continues it at its state's
    // position. A slot not seated is the next lay's, as before the call: the launch laid its user for less than the
    // state takes, or ended first. Returns whether an edge took every seat's record: where none followed, the launch
    // takes no arm from here. Without `latch` the launch has too few steps left for a seat: no state is seated, and
    // what the seam does for the next lay beside the launch (a state's caches staged) is all the call does.
    virtual bool seat(const uint32_t *slots, size_t count, bool latch, uint64_t wait_ns, uint8_t *seated) = 0;
    // Cuts the lay that runs at its step `at`, beside the running launch, on a launch whose bounds say it cuts
    // (Dsv41GalaxyBounds::cuts): an even step past 0 and short of the lay's steps, at most one successful cut per
    // lay. A refusal must restore the original end before a possible later attempt. No arm and no seat
    // of the launch in flight. Returns whether the cut stands: no tile of the launch had come to the step, so none
    // runs it and the lay ends there as at its steps, every user where a lay's end leaves it. stepped() then comes to
    // `at` and no further, a take stands on that count, and end() takes the lay's end there. Where it does not stand
    // a tile had come to the step: the lay is as it was before the call and runs its steps out.
    virtual bool cut(uint32_t at) = 0;
    // Takes the launch's end once every chip shows its steps, and reads each served slot's user whose turn's end no
    // take has read, as a take does and its state first, into its `room` of `tokens` (slot s's from s * room) and
    // into `took`, a slot each. Another slot's need not be written. Throws where a take does not stand on the quiet
    // Galaxy.
    virtual void end(Dsv41GalaxyTook *took, int32_t *tokens, size_t room) = 0;
    // A failed launch's tiles by their first error's clock, each of the first with its own failure in words (a
    // select's room and what it needed), then its step edges: what a reset is told with. It reads no more than
    // those and holds no byte of a user.
    virtual std::string report() = 0;
};

class Dsv41GalaxySeam {
  public:
    virtual ~Dsv41GalaxySeam() = default;
    // From the device's constants and the launch's line: no Galaxy. On the constructor's thread.
    virtual Dsv41GalaxyBounds bounds() const = 0;
    // Reads the premade states' ids. Before any other call but bounds(), on the launch thread.
    virtual void open() = 0;
    // The states open() read, as it left them in host memory, bounds().slots of them: no Galaxy. On any thread once
    // open() has returned. A state that has not arrived yet has no ids; once it has them they do not change before
    // give_back().
    virtual size_t states() const = 0;
    virtual const std::vector<int32_t> &state_ids(size_t state) const = 0;
    // Why no lay takes `state`'s state as it is held for its slot's user, by the launch's rule it does not keep and
    // with counts alone; empty where a lay lays it, and of a state that has not arrived. A lay lays no state this
    // names. No Galaxy; on any thread once open() has returned, and the same answer while the slot holds the state.
    virtual std::string refusal(size_t state) const = 0;
    // The most tokens `state`'s user commits in a launch from its state on, by the same rule: a token at least
    // where refusal() names nothing, a launch's verifies at most. Of a state that has arrived alone. No Galaxy; on
    // any thread once open() has returned, and the same answer while the slot holds the state. The tokens a launch
    // forces of a prompt's tail count as any: a tail and its reply's limit are held to the room together.
    virtual uint32_t room(size_t state) const = 0;
    // The tail rows `state`'s state brings (Dsv41HandoffRecord tail_rows): the rows of the image words of its prompt
    // from its step's token on, which its user's lay stages at the user's staged ids (dsv41_dram_tail_id) for the
    // begin that forces its tail. 0: the seam stages none, or none of a tail its launches would stop inside of its
    // image words, and a tail with an image's word seats nowhere. Of a state that has arrived alone; no Galaxy, on
    // any thread once open() has returned, the same while the slot holds it.
    virtual uint32_t tail_rows(size_t state) const {
        (void)state;
        return 0;
    }
    // `state`'s slot was freed: a premade state stays, and one that arrived leaves its slot, which has no ids from
    // here until another arrives. Returns whether the state left. The device's call alone, with its lock held and
    // no lay reading the states (from a lay's or a relay's call to its launch's begin's return), on the thread that
    // freed the slot or on the launch thread behind a launch's begin or end: no Galaxy and no wait.
    virtual bool give_back(size_t state) = 0;
    // Whether `state`'s slot holds a state that arrived under the hand-off's nonce `nonce`: no premade state did. No
    // Galaxy; on any thread once open() has returned, and the same answer while the slot holds the state.
    virtual bool arrived_under(size_t state, uint64_t nonce) const = 0;
    // Whether `state`'s slot holds a state that returned onto what the Galaxy keeps of its session there, by deltas
    // alone: the relay's alone to lay, into its user's pages, which are the running launch's. No seat inside a
    // launch takes it. No Galaxy; on any thread once open() has returned.
    virtual bool returns(size_t state) const = 0;
    // Whether a state waits for a slot with these ids except up to max_tail final tokens, under the named nonce
    // where the seam takes states ahead of a free one: a slot that is given back may hold it when give_back()
    // returns. No Galaxy; on any thread once open() has returned.
    virtual bool waits(const int32_t *ids, size_t count, const Dsv41Room &room, size_t max_tail) const = 0;
    // Makes a turn's state in the slot of the room `nonce` names: the state a maker gives these ids, their first
    // to where that state ends, that no byte arrives for, attached under the nonce as an arrival is. The launches'
    // next relay makes it on the chips of the room's block and seats the slot's user on it, a state's user like any
    // other: the prompt's other ids are its tail. Returns why not, with
    // counts alone, and then nothing was made: no room of the nonce, a room that holds a state (none is asked to
    // leave: the device's lock is held), a count over bounds().turn_tokens, a prompt a maker makes no state of, a
    // room that is not the turn's home's, a chip the turn's rows would run on
    // whose room holds a state. A session a room of the block keeps past its seat is laid whole at its next
    // request. Empty: state_ids() of the slot are the state's ids from here and arrived_under()
    // answers for the nonce. The device's call alone, with its lock held: no Galaxy and no wait.
    virtual std::string turn(uint64_t nonce, const int32_t *ids, size_t count) = 0;
    // What an offer of a state for `state`'s slot asks while the slot still holds one: `vacate`, the device's, which
    // gives the held state back (give_back, inside the call) or answers false where it stays. Set by the device's
    // constructor and emptied by its destructor, which returns once no call of it is in flight; the seam calls it on
    // the thread that takes its offers, with no lock of its own that a give_back takes.
    virtual void on_offer(std::function<bool(size_t state)> vacate) = 0;
    // Whether the table's first entry's state, which a lay's checks read, has yet to arrive: lay() is called once it
    // has. Never of a premade state. No Galaxy; on any thread once open() has returned, with no lock of the device's
    // held.
    virtual bool first_awaited() const = 0;
    // Opens the Galaxy, lays every state that has arrived for its slot's user and calls `serve` with the launches;
    // closes the Galaxy and returns when it does. Once a device: `serve` returns at the device's end. On the launch
    // thread, as every call of the launches is.
    virtual void lay(const std::function<void(Dsv41GalaxyLaunches &)> &serve) = 0;
};

// The status the process leaves with after a device failure: a supervisor restarts it (sysexits' EX_TEMPFAIL).
inline constexpr int dsv41_galaxy_exit_status = 75;

// A gather's hold at most, a day: its end is a time of the host's clock, past a placement's.
inline constexpr uint64_t dsv41_galaxy_gather_most_ns = 86400ull * 1000000000ull;

struct Dsv41GalaxyRules {
    uint64_t launch_ns; // A launch from its begin to its end at most: past it the device has failed.
    uint64_t stop_ns;   // From a failure to the process's exit.
    // How long a lay is held past the earliest placement that waits on its launch, for more users to be placed into
    // it; no longer once every slot holds a user. 0: no hold.
    uint64_t gather_ns;
    // Whether the lay and one launch that asks nobody run once the server listens (begin), the device ready behind
    // them: a server's. Without it the lay waits for the first begun step.
    bool warm;
    // The most tokens a reply holds, the request's limit's bound: over a launch's verifies a turn is carried across
    // launches. The device's memory of replies is its slots times this.
    uint32_t reply_tokens;
    // The most tokens of a prompt its launches force, its tail: the ids it holds past its slot's user's. 0: the
    // device serves no tail. A turn moves its user its tail's and its reply's tokens: where the two bounds pass one
    // launch (a verify forces a user's rows of tokens and commits a reply's token at least), or the tail's reaches
    // what a launch forces (Dsv41GalaxyBounds::forced_tokens), the turn is carried, and the launch's reach is their
    // sum.
    uint32_t tail_tokens;
    // The fewest steps a lay is cut at for a prompt that waits on the next begin (Dsv41GalaxyLaunches::cut): an even
    // count, with a verify of the launch's steps left behind it. On a launch with a reach whose seam cuts. 0: no lay
    // is cut, and such a prompt waits for its lay's end.
    uint32_t cut_steps;
    // Whether a lay is cut too for a state that arrived behind it and the launch staged, ahead of its prompt: the
    // next begin lays the state, and its prompt finds the user laid. Under cut_steps alone.
    bool cut_arrivals;
    // Whether a lay is cut too for a turn its launch stopped short of its ask's limit
    // (Dsv41GalaxyLaunches::stopped): the next begin carries it on. Under cut_steps alone.
    bool cut_stops;
    // Whether a lay's line is followed by its time by part (parts_line): a diagnostic's line, a lay each.
    bool lay_parts;
    int32_t end_token;
    // What a user's form is walked by, which outlives the device; null: the device's word covers no form.
    const Dsv41GrammarVocab *vocab;
    int log_fd; // Where the device's lines go: counts, times and a failure's report, no byte of a user; -1: nowhere.
    // How the process leaves, with dsv41_galaxy_exit_status: _exit in the server, a test's own in a test.
    void (*leave)(int status);
    // A near tie's gap, FP32 bits of the model's logits: a reply's row takes the token its stream drafted for it where
    // that token's logit is within the gap of the row's best, of a request that asks no filter and no form. 0: none,
    // a row's token is its best alone.
    uint32_t near_gap;
    // The most ids of a prompt the device makes a turn of (Dsv41Room::turn), within what its launch runs as one
    // (Dsv41GalaxyBounds::turn_tokens). 0: it serves no turn.
    uint32_t turn_tokens;
    // Forced speculative-decoding mean acceptance length in thousandths of tokens per verify cycle
    // (1000..bounds.user_rows*1000); 0: off, normal verifier acceptance. Cannot be combined with near_gap.
    uint32_t accept_milli = 0;
};

// What the device counts, for its lines and a test.
struct Dsv41GalaxyCounts {
    uint64_t lays, launches;
    uint64_t carries;           // The lays of them that carried a turn.
    uint64_t lay_ns, launch_ns; // The last lay whole, its launch within it: the host's clock.
    // When that lay and its launch began, on the host's steady clock: two launches' times apart are their gap.
    uint64_t lay_at_ns, launch_at_ns;
    // The takes beside the launches: those that told a token or a turn's end, those whose bracket did not stand
    // and those that found nothing new.
    uint64_t told, unbracketed, unmoved;
    // The replies that ended at their first token out of their form: broken, and whole where the form held no
    // more than the reply's end.
    uint64_t broken, whole;
    // The lays cut short, and the cuts the seam refused.
    uint64_t cuts, uncut;
};

class Dsv41GalaxyDevice final : public Dsv41ServeDevice {
  public:
    // Throws std::invalid_argument on rules or a launch it cannot keep, by name. Starts its two threads.
    Dsv41GalaxyDevice(const Dsv41GalaxyRules &rules, Dsv41GalaxySeam &seam);
    // Waits for a launch in flight to end and the seam's lay to return: the Galaxy is left as a launch's end leaves
    // it.
    ~Dsv41GalaxyDevice() override;
    Dsv41GalaxyDevice(const Dsv41GalaxyDevice &) = delete;
    Dsv41GalaxyDevice &operator=(const Dsv41GalaxyDevice &) = delete;

    const Dsv41DeviceShape &shape() const override {
        return shape_;
    }
    bool ready() const override {
        return ready_.load();
    }
    Dsv41Seat seat(const int32_t *ids, size_t count, const Dsv41Sampling &sampling) override;
    Dsv41DeviceError place(uint32_t slot, const int32_t *ids, size_t count, size_t cached,
                           const Dsv41Sampling &sampling, bool stream) override;
    Dsv41DeviceError free(uint32_t slot) override;
    Dsv41Read read(uint32_t slot, int32_t *tokens, size_t room) override;
    Dsv41DeviceError begin_step() override;
    Dsv41Stepped stepped(uint64_t &due_ns) override;
    void on_step_end(std::function<void()> ended) override;
    void reset() override;

    // The server listens: a warm device lays from here. Any other device takes no note of it.
    void begin();
    Dsv41GalaxyCounts counts() const;
    // Whether the process was told to leave (a test's leave returns).
    bool left() const {
        return left_.load();
    }

  private:
    enum class Phase : uint8_t {
        idle,
        posted,    // A begin waits for the launch thread to lay.
        launching, // A step runs: in the lay, or beside its launch.
        took,      // The step's end is not told yet.
    };

    // A slot's user: `asked` once a launch holds its ask, at its begin or by an applied arm, and `launched` once
    // its reply has ended; `stream` as it was placed. `formed`: placed with a grammar, whose state after the tokens
    // told of its reply is `automaton`. `placed_ns`: when it was placed, which a lay's gather counts from. `carried`:
    // its turn ran on at a launch's end, and the next launch asks it on. `continues`: its prompt is its state's ids
    // and those its user committed since, with a tail or without, so it is asked from where that user stands. `tail`:
    // the ids its prompt holds past its user's at its place, which its launches force; `forced`: those of them its
    // user has committed, in `forcings` launches so far.
    // A reply's takes by the tokens they told it: of 1 to take_bins - 1, the last bin's of more; and by their place
    // among its takes that told a token: those to each of take_band_ends, and the rest.
    static constexpr size_t take_bins = 8;
    static constexpr uint32_t take_band_ends[] = {20, 60, 150};
    static constexpr size_t take_bands = std::size(take_band_ends) + 1;
    struct Slot {
        bool placed, asked, launched, stream, formed, carried, continues;
        uint64_t placed_ns;
        Dsv41GalaxyAsk ask;
        size_t committed, read;
        size_t tail, forced;
        uint32_t forcings;
        Dsv41Finish finish;
        Dsv41Grammar grammar;
        uint32_t automaton;
        uint32_t taken;
        uint32_t takes[take_bands][take_bins];
    };

    // A slot's state's user as it stands on the Galaxy: the ids it committed since it was laid from its state (under
    // a reach across launches, until it is laid fresh), those of them before the turn it is on, whether that turn
    // has ended, when a continuation may be placed, and whether a lay laid it. `strayed`, under a reach: it may have
    // moved with nobody to read it, so the next relay lays it fresh and it has no continuation until then.
    struct Laid {
        size_t since, before;
        bool ended, held, strayed;
    };

    void run();
    void watch();
    bool vacate(uint32_t slot);
    void lay_begun();
    bool first_held();
    bool posted();
    void take_asks(const Dsv41GalaxyLaunches &launches);
    bool carries() const;
    bool rolls(uint32_t slot) const;
    void strays(uint32_t slot);
    bool seated(uint32_t slot) const;
    void launch_on(Dsv41GalaxyLaunches &launches, uint64_t laid_ns);
    void serve(Dsv41GalaxyLaunches &launches);
    bool sweep(Dsv41GalaxyLaunches &launches, uint32_t done);
    void arm(Dsv41GalaxyLaunches &launches, uint32_t slot, uint32_t done, uint64_t started_ns);
    void seat(Dsv41GalaxyLaunches &launches, uint32_t done, uint64_t started_ns);
    int32_t cut_waits(uint32_t done) const;
    void cut(Dsv41GalaxyLaunches &launches, uint32_t slot, uint32_t done);
    // With the lock held.
    void fail(const char *why);
    bool unread(uint32_t slot) const;
    bool turning(uint32_t slot) const;
    void give_back();
    void refused(uint32_t slot);
    uint64_t gather_due() const;
    bool holds(uint32_t slot, const int32_t *ids, size_t count, size_t since) const;
    bool in_room(uint32_t slot, const Dsv41Room &room) const;
    bool made(const int32_t *ids, size_t count, const Dsv41Room &room) const;
    std::string turn_refusal(const int32_t *ids, size_t count, const Dsv41Room &room);
    uint32_t arm_room(uint32_t done) const;
    Dsv41Seat seat_in(uint32_t slot, const int32_t *ids, size_t count, const Dsv41Sampling &sampling,
                      size_t &tail) const;
    void tail_refused(size_t tail) const;
    size_t forced_in(uint32_t slot, const int32_t *ids, size_t count, bool whole);
    void forced_line(uint32_t slot) const;
    void takes_line(uint32_t slot) const;
    bool arm_owed(uint32_t slot) const;
    int32_t arm_waits() const;
    void seats_wait(uint32_t done);
    bool prompt_waits(uint32_t slot) const;
    bool relays(uint32_t slot) const;
    bool cut_owed(uint32_t slot) const;
    void took_ids(uint32_t slot, const Dsv41GalaxyTook &took, bool last);
    void step_ended();
    void fault(Slot &user);
    void form_left(uint32_t slot);
    void lay_ended(uint64_t laid_ns);
    uint32_t polled(Dsv41GalaxyLaunches &launches);
    void end_told();
    void parts_line() const;
    void line(const char *text) const;

    const Dsv41GalaxyRules rules_;
    Dsv41GalaxySeam &seam_;
    const Dsv41GalaxyBounds bounds_;
    Dsv41DeviceShape shape_{};

    mutable std::mutex mutex_;
    std::condition_variable launch_wake_, watch_wake_;
    Phase phase_ = Phase::idle;
    bool quit_ = false, failed_ = false, opened_ = false;
    bool begun_ = false;       // The server said it listens (begin): a warm device's lay waits for it.
    bool owed_ = false;        // Tokens were told with no step begun: the next step begun ends at once for them.
    uint64_t deadline_ns_ = 0; // What the timer thread waits for: a launch's end, then the exit; 0: nothing.
    // What is called where a step's end is the server's to ask for (on_step_end), with the lock held.
    std::function<void()> ended_;
    std::vector<Slot> slots_;
    std::vector<int32_t> tokens_; // A slot's reply's committed tokens, the rules' reply_tokens at most each.
    // The launch that runs, from its begin to its end taken: the steps it last showed done and whether an arm of it
    // was not taken. Each slot's user as it stands and the ids it committed since it was laid from its state,
    // since_room_ each: a launch's tokens, and under a reach the reach's. Behind them, the tail of the prompt placed
    // in the slot that its user has yet to commit.
    bool running_ = false, untaken_ = false;
    uint32_t done_ = 0;
    // The step the running lay ends at: the launch's steps, or the step a cut of it that stands gave. Whether the lay
    // was asked its cut, which stood or was refused, and when.
    uint32_t lay_ends_ = 0;
    bool cut_ = false;
    uint64_t cut_ns_ = 0;
    // Whether the launch that runs runs the test rounds (Dsv41GalaxyLaunches::filters).
    bool filters_ = false;
    // Whether a lay is in flight, from a begun step taken by the launch thread to its launch's end, and the slots
    // freed whose states are not given back yet.
    bool laying_ = false;
    // Whether the lay in flight carries a turn: a relay behind a launch whose end left a user's turn running.
    bool carrying_ = false;
    std::vector<uint8_t> freed_;
    // A slot each: whether a seat inside the running launch reads its state now, whether one of this launch did
    // not stand, so that its state is the next lay's, and whether an arm of this launch was applied for its user.
    std::vector<uint8_t> seating_, unseated_, armed_;
    // A slot each: whether a seat answered a prompt not now while the launch ran, the slot's user unlaid or at rest,
    // or a place answered it in_step behind the lay's asks and ahead of its begin: the prompt waits on the slot for
    // the next begin.
    std::vector<uint8_t> cuts_;
    // A slot each, under the rules' cut_stops: whether the last sweep read its awaited user stopped by its launch
    // short of its ask's limit (Dsv41GalaxyLaunches::stopped).
    std::vector<uint8_t> stopped_;
    // The steps of the running launch done before which it begins no seat: the server places the prompts that
    // waited on the last seats' states first.
    uint32_t seat_rest_ = 0;
    // Whether the step in flight takes users: from a begun step that waits on a lay to its launch's asks.
    bool taking_ = false;
    std::vector<Laid> laid_;
    std::vector<int32_t> since_;
    size_t since_room_ = 0;
    // The tokens a user commits in a launch at most: a take's room.
    size_t take_room_ = 0;
    // The lay in flight's line: the replies its launch ended, their tokens, the users that did not finish, the
    // fewest and the most steps done at which a turn's end of its launch was taken (a continuation's as any, the
    // launch's own end its steps) and, as the counts name them, its takes beside the launch.
    size_t served_ = 0, served_tokens_ = 0, unfinished_ = 0, carried_ = 0;
    uint32_t ends_least_ = UINT32_MAX, ends_most_ = 0;
    uint64_t told_ = 0, unbracketed_ = 0, unmoved_ = 0;
    Dsv41GalaxyCounts counts_{};
    // The server's turns of the lay in flight, on the host's clock: when the step's end that waits was set and when
    // the server was last told one; its steps' ends told, how long behind their setting in all and at most, and from
    // each one's telling to the next step's begin in all.
    uint64_t ended_at_ns_ = 0, told_at_ns_ = 0;
    uint64_t turns_ = 0, turns_told_ns_ = 0, turn_told_most_ns_ = 0, turns_begun_ns_ = 0;

    // The launch thread's alone, a slot each: what a launch is asked, whether its user's turn is awaited and whether
    // it is taken while it runs, its request line's state as last read and what a take or the launch's end left.
    // And of the lay in flight: the slots whose users waited at its gather's end, which it must lay, those its
    // relay lays fresh, and how long that gather held it.
    std::vector<Dsv41GalaxyAsk> asks_;
    std::vector<uint8_t> awaited_, streams_, gathered_, fresh_;
    // The slots a seat inside the running launch is in flight for, and what its seats came to, one of them each.
    std::vector<uint32_t> seat_slots_;
    std::vector<uint8_t> seat_stands_;
    uint64_t gather_held_ns_ = 0;
    // The lay in flight's time by part (parts_line), on the host's clock: from the lay before's end to its begun
    // step taken, its relay, its asks and its begin's call; when its steps began, the later of the begin's return
    // and the start it posted, and how far behind the return; the polls of its steps done and their reads, the
    // steps they have shown, its sweeps in all and at most, and its end's take. shown_ns_: when a poll first showed
    // each count of its steps done.
    struct Parts {
        uint64_t awaited_ns, relay_ns, asks_ns, begin_ns, go_ns, lead_ns;
        uint64_t polls, polls_ns, sweeps_ns, sweep_most_ns, end_ns;
        uint32_t shown;
    };
    Parts parts_{};
    std::vector<uint64_t> shown_ns_;
    std::vector<Dsv41Finish> finishes_;
    std::vector<Dsv41GalaxyTook> took_;
    std::vector<int32_t> took_tokens_;
    std::atomic<bool> ready_{false}, left_{false};
    std::thread launcher_, watcher_;
};

// Replies with no server and no client (tt-lab dsv41-serve --device --once), on the caller's thread in the loop's
// place: each of the seam's states placed in its slot as its own prompt under `sampling`, each place saying
// `stream`, and the device stepped through one lay and its launch: with `stream` a reply is read at every step's end
// and its reads joined, without it each reply is read whole at its turn's end; then its slot is freed. With `then`,
// each slot's reply is followed in the same launch by its continuation under `then`: its prompt the state's ids and the
// reply's, placed as the reply is read. The replies are a slot each, and with `then` the continuations a slot each
// behind them. Returns once the lay has. The device is asked every `every_ns` while the Galaxy opens and while a step
// runs. Throws std::invalid_argument where the device refuses a reply, by the refusal's name. A device that fails ends
// the wait when it has told the process to leave: with the server's leave that is the process's exit, with a
// test's a std::runtime_error.
struct Dsv41GalaxyReply {
    std::vector<int32_t> tokens;
    Dsv41Finish finish; // stop or limit.
};
std::vector<Dsv41GalaxyReply> dsv41_galaxy_once(Dsv41GalaxyDevice &device, const Dsv41GalaxySeam &seam,
                                                const Dsv41Sampling &sampling, const Dsv41Sampling *then, bool stream,
                                                uint64_t every_ns);
// What --once leaves of a reply. Its file: the ids in decimal, an id a line. Its line's part: the count, the finish
// and the SHA-256 of the ids as 32-bit little-endian words, which is that of the ring's bytes they were read from.
std::string dsv41_galaxy_reply_ids(const Dsv41GalaxyReply &reply);
std::string dsv41_galaxy_reply_told(const Dsv41GalaxyReply &reply);

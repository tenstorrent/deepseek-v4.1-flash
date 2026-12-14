// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "probes/mcast_stress.h"

#include "gpt_oss/gguf.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class Tokenizer;

enum class TtFirmwareBackend {
    sim,
    silicon,
};

struct TtMeshConfig {
    static constexpr size_t max_chips = 4;
    static constexpr size_t tiles_per_chip = 8;
    size_t shard_count = 1;

    constexpr bool valid() const {
        return shard_count == 1 || shard_count == tiles_per_chip || shard_count == max_chips * tiles_per_chip;
    }
    constexpr size_t chip_count() const {
        return shard_count == max_chips * tiles_per_chip ? max_chips : 1;
    }
    constexpr size_t local_shard_count() const {
        return shard_count / chip_count();
    }
};

// Report device stage cycles and host phase timings at the end of a run.
void tt_enable_profiling();

// `dsl`: the DSL firmware's launches instead of the BRISC firmware's token command.
void run_tt_firmware_inference(TtFirmwareBackend backend, const char *sim_path, const char *requant_path,
                               const GgufFile &file, const Tokenizer &tokenizer, const std::string &formatted_prompt,
                               const int32_t *prompt_tokens, size_t prompt_count, size_t generation_limit,
                               TtMeshConfig mesh, bool dsl);
// Opens every chip (or TT_LAB_DEVICES) and prints each ETH channel's link from the base firmware's boot results.
void run_eth_scan();
// Streams pieces both ways over every link between the opened chips at once and prints the rates.
void run_eth_link_bench(const std::vector<uint32_t> &piece_bytes);
// All-to-all over every Galaxy chip: each message size, pieces of up to slot_bytes less the trailer, checked.
// `iterations` 0 sends about 3 GB per chip.
// `block`: within each 4 x 2 block of the mesh (two adjacent line positions on every ring step), as RS8 runs.
void run_eth_a2a_bench(bool block, const std::vector<uint32_t> &message_bytes, uint32_t slot_bytes,
                       uint32_t iterations);
// All-gather along every line of 8 Galaxy chips at once, `runs` times per message size, each message checked.
void run_eth_xfer_a2a_bench(bool block, const std::vector<uint32_t> &message_bytes, uint32_t slot_bytes, uint32_t runs,
                            uint32_t waves, uint32_t sets);
void run_eth_ag_bench(bool block, bool xfer, const std::vector<uint32_t> &message_bytes, uint32_t slot_bytes,
                      uint32_t runs, uint32_t waves, uint32_t sets);
// Streams DRAM on every Galaxy chip with each count of readers per channel and each piece size.
// With `interleave` a channel's readers take turns along it, piece by piece, instead of each streaming its own range.
void run_dram_bench(const std::vector<uint32_t> &readers, const std::vector<uint32_t> &pieces, uint32_t depth,
                    bool interleave);
void run_host_read_bench(uint32_t readers, uint32_t piece, uint32_t depth, uint32_t mb, bool shared);
// The wave layer's broadcasters on every Galaxy chip beside DRAM readers (mcast_stress.h, TtMcastStressOptions);
// throws once a multicaster stops advancing.
void run_mcast_stress_bench(const TtMcastStressOptions &o);
// One chip's 4 EP32 experts on the EP32 image, with each count of tokens per expert, checked against the proxy.
void run_ep32_expert_bench(const std::vector<uint32_t> &tokens, uint32_t groups, size_t chip, bool profile);
void run_ep32_owner_bench(size_t chip);
void run_dsv41_prefill_scan_bench(size_t chip, uint32_t rows, uint32_t position, uint32_t ratio, uint32_t round_quads,
                                  uint32_t ring, uint32_t select, uint32_t control, uint32_t compressors,
                                  uint32_t stall_us, uint32_t alike, std::optional<uint32_t> top_home);
void run_dsv41_prefill_o_bench(size_t home, uint32_t rows, uint32_t position, uint32_t control);
// The pass bench's --picks: a picks file whose step 0 routes the launch's FFN layers on the synthetic weights, held
// copies folded onto teams (dsv41_pf_file_picks); set before the bench runs.
void dsv41_prefill_pass_picks(const std::string &path);
// The loaded pass bench's --state-ref and --state-out (empty for none): the reference tool's state directory the
// state a launch of the model's layers leaves is held to, and the directory that state is written to in its own
// bytes; --state-in (`in`): the directory of the state the launch begins from; set before the bench runs.
void dsv41_prefill_pass_states(const std::string &reference, const std::string &out, const std::string &streams,
                               const std::string &in);
// --image-spans: the file of a loaded pass bench's prompt's images' spans (the bytes behind a prompt's ids on its
// wire), whose words the --tokens file holds; empty, a prompt of text. --image-control (`control`; 0, none): the
// proxy made wrong on purpose for an image's rows, 1 its router's bias and 2 its Engram gates, which the launch
// must not match. Set before the bench runs.
void dsv41_prefill_pass_images(const std::string &spans, uint32_t control);
void run_dsv41_prefill_pass_bench(const std::vector<size_t> &homes, const std::vector<uint32_t> &positions,
                                  uint32_t control, uint32_t passes, uint32_t hot, std::optional<uint32_t> unit_teams,
                                  std::optional<uint32_t> unit_rows, const std::string &heat, bool engram,
                                  std::optional<uint32_t> slots, uint32_t steps, uint32_t dot_members,
                                  std::optional<uint32_t> fronts, bool model_schedule,
                                  std::optional<uint32_t> last_rows, uint32_t group, std::optional<uint32_t> q_pace_ns,
                                  bool under, bool pairs);
// The pass bench on the prefill load a Galaxy holds: the load's words (its saved places, homes, heat's table or
// empty for none, share files), the prompt's token ids' file and the position of the run's first row in it.
// `engram`: with Engram's adds, from the park the launch makes by its own lookups and wkv. `launches`: the line's
// launches (Dsv41PfPassBench launches), the bench's own count where none is given. `stand`: a launch behind the
// line's first takes its tiles to hold their images (Dsv41PfPassBench stand). `entries_dram`: the members read their
// selections' entries from DRAM (Dsv41PfPassBench entries_dram). `scan_device`: a launch from a laid state selects
// by its own scan (Dsv41PfPassBench scan_device).
void run_dsv41_prefill_loaded_pass_bench(size_t home, uint32_t position, uint32_t control, uint32_t passes,
                                         const std::string &places, const std::vector<uint32_t> &homes,
                                         const std::string &heat, const std::string &shares, const std::string &tokens,
                                         uint32_t steps, std::optional<uint32_t> q_pace_ns, bool engram,
                                         std::optional<uint32_t> launches, bool stand, bool entries_dram,
                                         bool scan_device);
void run_dsv41_prefill_scan8_bench(uint32_t rows, uint32_t position, uint32_t ratio, uint32_t home, uint32_t doubled,
                                   uint32_t control);
void run_dsv41_prefill_run_bench(size_t chip, uint32_t rows, uint32_t position, uint32_t ratio, uint32_t round_quads,
                                 uint32_t compressors, uint32_t teams, uint32_t stream_us, uint32_t lead_us,
                                 uint32_t stall_us, uint32_t sorted, uint32_t scan_control, uint32_t control,
                                 uint32_t walk_to, uint32_t lay_tile, std::optional<uint32_t> noc1_eighths);
void run_dsv41_matmul_bench(size_t chip);
void run_dsv41_xslice_bench(size_t chip);
void run_dsv41_xslice_engine_bench(size_t chip, const std::string &shares, uint32_t slot);
void run_dsv41_prefill_unit_bench(size_t chip);
void run_npf_unit_bench(size_t chip);
void run_npf_router_bench(size_t chip);
void run_npf_site_bench(size_t chip);
void run_npf_mix_bench(size_t chip);
void run_npf_q_bench(size_t chip);
void run_npf_core_bench(size_t chip);
void run_npf_compress_bench(size_t chip);
void run_npf_embed_bench(size_t chip);
void run_npf_scan_bench(size_t chip);
void run_npf_lookup_bench(size_t chip);
void run_npf_real_attn_check(const std::string &shares, uint32_t layer);
void run_npf_real_prompt_bench(const std::string &shares, const std::string &dump, uint32_t layers);
// The first `requests` recorded requests of the ids file `ids` (tt-lab npf-ids) through the pipeline on the
// release's weights, each from where its stream stopped, against the same prompts prefilled from nothing, or with
// `again` against the same passes run again. `scan_chip`: a scan chip's tiles a source, 0 for none. With
// `tables_ahead` every table the passes bring is on the chips before they start, and with `random_layers` the
// layers' weights are the benches' draws (with `checked` 0: two runs' caches then differ). With `kept` over 1 a
// request that leaves a stream at one of that many kept positions starts from a copy of its rows. With `state_out`
// the first checked stream is written under it as a decode user's state. The ids file's sessions are asked
// `copies` times over. With `host` tokens of room the host keeps the streams the chips give up and writes them
// back; with a `gap` a session's next request comes that many passes after its last one's rows; `pool` is the
// tokens of the store's pages, or 0 for all the chips hold; `flight` the posted passes yet to leave the pipeline
// at most, or 0 for no cap; `images` the file's sessions that carry image input's stand-in.
void run_npf_replay_bench(const std::string &shares, const std::string &ids, uint32_t requests, uint32_t rows,
                          uint32_t margin, bool again, uint32_t scan_chip, uint32_t places, uint32_t checked,
                          uint32_t lag, bool tables_ahead, bool random_layers, uint32_t kept, uint32_t copies,
                          uint64_t host, uint32_t gap, uint64_t pool, uint32_t flight, uint32_t images,
                          const std::string &state_out);
// The pipeline run live: the ids file's first `requests` arrive one every `every_ms` among `passes` passes of
// `rows` rows that the host lays as they wait, each one's state read off the chips once its last rows have left the
// cache layer; with `state_out` the first one's is written under it. `places`, `kept`, `pool` and `flight` as
// run_npf_replay_bench's. Streams are set before it (set_npf_streams).
void run_npf_live_bench(const std::string &shares, const std::string &ids, uint32_t requests, uint32_t every_ms,
                        uint32_t passes, uint32_t rows, uint32_t margin, uint32_t scan_chip, uint32_t places,
                        uint32_t kept, uint64_t pool, uint32_t flight, const std::string &state_out);
// Recorded request `request`'s prompt alone in `passes` passes and in halves of them with request `other`'s: where
// its rows' records first differ, by layer and stage.
void run_npf_trace_bench(const std::string &shares, const std::string &ids, uint32_t request, uint32_t other,
                         uint32_t rows, uint32_t passes, uint32_t scan_chip);
void run_npf_real_dump_bench(size_t chip, const std::string &shares, const std::string &dump, uint32_t layer);
// The image tower and aligner (npf_tower.h): the host proxy over a reference image's patches
// (tools/dsv41_tower_ref.py's file) with the release's tensors at `weights`, its rows' distance to the release's.
void run_npf_tower_bench(const std::string &weights, const std::string &reference);
// The proxy of the tower's first `blocks` blocks, and then those blocks, the final norm and the aligner on the
// Galaxy's chip `chip`, every stage's rows against the proxy's.
void run_npf_tower_device_bench(size_t chip, const std::string &weights, const std::string &reference, uint32_t blocks);
// An image's whole span's rows in order, BF16 [n_h (n_w + 1) + 2][5120], from the aligner's rows of its token grid
// of n_h by n_w (row-major) and the three learned rows: the start's, each grid row's with the newline's after it,
// the end's.
std::vector<uint16_t> npf_tower_span(const uint16_t *rows, uint32_t n_h, uint32_t n_w, const uint16_t *start,
                                     const uint16_t *newline, const uint16_t *end);
void run_npf_real_layer_bench(size_t chip, const std::string &shares, uint32_t layer, uint32_t rows, uint32_t passes,
                              bool attends);
void run_npf_tables_bench(size_t chips);
void run_npf_rows_bench(size_t chip);
void run_npf_cast_bench(uint32_t rows, uint32_t senders);
// npf-inplace-bench's run: a layer in place on the grid's first `chips` chips at once, `homes` of them homes of
// `rows` rows (0: all of them), `passes` laps; a stage's tiles a chip, the cast tiles a chip, and the up parts of a
// unit on a home and on a chip without rows (0: whole units). With `request` the homes' rows are one request's;
// with `layers` a chunk of it is that many laps, its layers in turn. With `shares` the chunk's layers are the
// model's from `first` on, on the release's weights from the share files there; with `as_reuse` each runs as a
// reuse layer whatever its kind, and with `heat` (an aggregate table) each
// layer's routed experts lie over the chips by its heat, the hottest on several; in the release's order without.
// The run goes round its passes `rounds` times, an even count of chunks. With `at_once` a chip streams that many
// chains' banks at once at the most in its expert stage, the shared expert's among them (0: not held). By heat
// a chip holds `copy_slots` copies past its own experts.
// A request of a packed run's chunk (NpfInplaceRun's pack): `homes` homes in turn after the request before's, the
// ids file's request `request`, to its end at `end` positions, inside its last home or at its end. From position 0,
// or with `held` (a --state-out's directory) a turn begun from that held state, or from its kept end at `held_end`
// (0: the state's own end), laid onto its own homes alone: its chunk from `start`, that end's last multiple of 64
// positions, which the bench sets once it has read the state.
struct NpfInplacePack {
    uint32_t homes, request, end;
    std::string held = {};
    uint32_t held_end = 0, start = 0;
};
struct NpfInplaceRun {
    uint32_t chips = 2, homes = 0, rows = 256, passes = 4;
    uint32_t sites = 64, mixers = 2, q = 16, core = 64, casts = 4, unit_parts = 2, expert_parts = 2;
    bool request = false;
    uint32_t layers = 0;
    // The layers whose weights the chips hold, the model's from `first` on: a run of a chunk's layers names it,
    // `layers` or more. Those past the chunk's are laid and read back, and no lap runs them.
    uint32_t laid = 0;
    // The lay takes the tokens' table and Engram's halves as held from a run before where a chip's samples of them
    // read back, and writes neither there: a bench's. A server's lay does not hold: samples do not see what a build
    // on another map or another engine's load wrote between them, so it writes both whole.
    bool hold_laid = false;
    std::string shares;
    uint32_t first = 0;
    bool as_reuse = false;
    uint32_t rounds = 1;
    std::string heat;
    // The request's token ids for a run from layer 0: an ids file's first request (tt-lab npf-ids), or with none a
    // draw over the vocabulary by position.
    std::string ids;
    // The file of the request's images' spans (the bytes behind a prompt's ids on its wire, dsv41_image_wire.h):
    // the ids file's request then holds their image words. Empty: a request of text.
    std::string image_spans;
    // The image rows a request of the lay holds below its end at the most, their layer 0 inputs' room taken at the
    // lay's open (0: requests of text alone).
    uint32_t image_rows = 0;
    // The request's end inside the run's last chunk, a multiple of 4 positions (0: the chunk's end): the chunk
    // runs whole, its positions from the end on take the request's ids from its first again, and each layer's ring
    // of the rows before the end lands on the home after the end's.
    uint32_t end = 0;
    // The position of the request's first chunk's first row: 0, or the start of a turn begun from a held state
    // (the bench's --state-held: that state's end's last multiple of 64), which the host lays before the run's start.
    uint32_t start = 0;
    // A test's, of a run not posted: the rows of the run's last chunk before this one do not count in its laps'
    // expert stages, as its rows from the end on do not (0: every row before the end counts). The run's state is
    // then no request's.
    uint32_t count_from = 0;
    // The host posts the run's chunks one at a time, each a request's chunk as it comes, into the chunks of the
    // programs' table in turn (a server's run); a chunk's laps are waited for `chunk_ms` at the most.
    bool posted = false;
    uint32_t chunk_ms = 0;
    // A test's: the laps of a post. A posted run's chunk goes as posts of so many of its laps, each waited for
    // (0: its layers' in one); a run that is not posted has its pacers wait all the same, and the bench posts
    // every chunk of the run so, each post waited for `chunk_ms` (0: no post, the pacers run the laps through).
    uint32_t post_laps = 0;
    // A test's, of a posted run: a chunk of the programs' table holds this many idle laps after its layers', whole
    // 8s, which no post names.
    uint32_t idle_laps = 0;
    // The last laps of a chunk's `layers` that are the upper layers', the model's from 20 on: a run with them is
    // one whose posts name their laps (`chunk_ms`), only a request's last chunk's name them, and the bench's
    // request's last chunk's name `upper_run` of them, the last of which is the lap its checks hold.
    uint32_t upper_laps = 0, upper_run = 0;
    // A posted run's requests are this many chunks at the most: every home's RoPE tables are laid for their
    // positions at the run's load.
    uint32_t request_chunks = 0;
    // A posted run's last chunk held to the proxies as a run's last lap is (the bench's --posted): the run's request
    // is `request_chunks` chunks with the end `end`, and its last chunk is the last posted, to the table's last chunk.
    bool check_posted = false;
    uint32_t at_once = 0, copy_slots = 1;
    // By heat with no copies of its own, the copies of this file in the chips' `copy_slots` slots, each with its
    // share of its expert's rows: a line a copy, the layer, the chip, the expert, the share.
    std::string copies;
    // With cast_copies the file's copies are not laid by the host and are in no table: the device casts each from
    // the chip that holds its expert under the laps, a copy tile that many pieces a lap at the most (TtNpfCastJob's
    // budget), and the run ends with every copy checked in its slot.
    uint32_t cast_copies = 0;
    // The spread, by heat with no copies of its own: the host posts the chunks one at a time, plans a layer's
    // copies from its lap's census, has the device cast them under the laps (a copy tile `spread` pieces a lap at
    // the most, `spread_copies` new copies a layer at the most) into the chips' `copy_slots` slots, and turns the
    // layer's table set to the copies that have landed.
    uint32_t spread = 0, spread_copies = 0;
    // The copy tiles' budget in the chunks after the first, whose level laps have less room than the first's.
    uint32_t spread_later = 0;
    // The copies a layer has in all over the request at the most: past them a plan names none and only lays the
    // shares again.
    uint32_t spread_in_all = 0;
    // A request's chunks: the run's chunks are requests of so many one after another, each from tables that name
    // no copy, with every copy slot free to be named again.
    uint32_t spread_request = 0;
    // The spread's test of its turns: a seed from which the host draws laps at which it turns a layer between its
    // table of the landed copies and one that names none, after a drawn wait (0: none).
    uint32_t spread_adverse = 0;
    // After a run that casts copies, every expert slot of every chip read back against what it should hold, of
    // the layers that had casts: a gate's check, its read a good part of the run's time. After a run of a copies'
    // file with no cast, every layer's slots as the host laid them.
    bool check_slots = false;
    // The reproducer of a chip's stop: a striped expert's odd banks over NoC 1 (TtNpfLayout's odd_banks_noc1).
    bool odd_noc1 = false;
    // After the run, every chip's stores that the host laid once and the laps only read, back against what was
    // laid: the layers' planes and dense banks, Engram's wkv banks, the RoPE tables, wk's strips and the tokens'
    // table. A byte unlike fails the run.
    bool check_laid = false;
    // With check_laid, every expert's slot of every laid layer too, each chip's against its experts' images.
    bool check_experts = false;
    // The pairs of the first part of a home's list of pairs for a chip (TtNpfStores' pairs_cut), 0 for a piece's:
    // a test's, which cuts the lists a lap would leave whole.
    uint32_t pairs_cut = 0;
    // After the run, the directory its request's state is written under as the chips hold it (a state's own
    // bytes): the run is then one request from position 0 on its ids through the encoder's layers. Empty: none.
    std::string state_out;
    // With state_out, a position the state is then read again as two ranges cut at, as a server reads what a make
    // added: the lists before it and those from it on with the rings, joined, are held to the one read's state. 0:
    // no second read.
    uint32_t state_from = 0;
    // After the run and its state_out, the directory of a held state that is laid onto the chips as a turn begun
    // from it finds it (the four sources' lists on every home, each layer's rows before the turn's start at the
    // first home's carry of the table's chunk 0) and read back. No run starts from it. Empty: none.
    std::string state_lay;
    // The directory of a held state the run is a turn begun from (a state_out's, with the rows kept beside it): the
    // run's ids go on from the state's, its chunks are from `start`, and the state is laid so, and read back, once
    // the chips are loaded and before the run's start. Empty: a run from position 0.
    std::string state_held;
    // A lay's lists of a held state are pulled by the chips from host memory in the place of the host's writes
    // (TT_LAB_LAY_PULL=1, read at the open): a chunk's lap 0 has pullers in its embed turn (TtNpfPullJob).
    bool pull = false;
    // With state_held, the positions of the held state's kept end the turn begins from, one of those a state_out
    // leaves beside the state. 0: the turn begins from the state's own end.
    uint32_t held_end = 0;
    // Turn packing's test: the run's one chunk is these requests' (NpfChunkPart), each over its own homes in turn on
    // its ids, from position 0 or a turn's start, through the encoder's laps and the upper laps the run names; not
    // checked, the proxies holding one request over the homes, and each request's state_out under its own directory
    // beside the others' (npf_inplace_packed_out). Empty: the chunk is one request's.
    std::vector<NpfInplacePack> pack;
};
void run_npf_inplace_bench(const NpfInplaceRun &run);
// A run's --state-out under `state` against the reference's state under `reference`, part by part, printed.
// Whether no compared part differs.
bool run_npf_inplace_state_against(const std::string &reference, const std::string &state);
// Host only: a layer's FFN site's sums and mix by the in-place engine's proxy against the row function's forms, on
// the share files under `shares`; the rows unlike are printed.
void run_npf_inplace_mix_check(const std::string &shares, uint32_t layer);
// Host only: the state of the first `end` positions of the ids file `ids`' first request as the in-place engine's
// proxies make it from the ids alone on the share files under `shares`, written under `directory`: the encoder's
// 20 layers' or the model's 40 (`layers`), the decoder's layers over every row or with `counted` over the rows that
// count toward the state alone. With `spans` the request's image words take their rows from that file of its
// images' spans.
void run_npf_inplace_host_state(const std::string &shares, const std::string &ids, uint32_t end,
                                const std::string &directory, uint32_t layers, bool counted, const std::string &spans);
void run_npf_inplace_map(uint32_t layers);
// With `shares` the layers run on the release's weights from the share files there.
// Next prefill's passes of `rows` rows with a layer's expert stage reading the experts once for up to
// `stream_passes` of them, a stream waiting for the passes behind the attention's stage `behind`, and Engram's
// wkv stage `wkv_lanes` lanes of tiles, a pass a lane side by side (npf_bench_streams): set before a pipeline's
// bench.
void set_npf_streams(uint32_t rows, uint32_t stream_passes, uint32_t behind, uint32_t wkv_lanes);
void run_npf_pipe_bench(uint32_t layers, bool tail, uint32_t rows, uint32_t passes, const std::string &shares,
                        uint32_t prompts, uint32_t wkv, uint32_t wkv_chain, uint32_t source_core, uint32_t scan,
                        uint32_t scan_chip);
void run_npf_compose_bench(size_t layers, size_t repeats, size_t long_passes, size_t gap_ms);
void run_npf_agentx_bench(uint32_t users, uint32_t context, uint32_t tail, uint32_t rows, uint32_t host_lines,
                          uint32_t host_way, uint32_t gap_every, uint32_t gap_ms, const std::string &shares);
void run_npf_o_bench(size_t chip);
void run_npf_hop_bench(size_t chip);
void run_npf_sum_bench(size_t chip, uint32_t tiles, uint32_t rows);
void run_npf_stage_bench(size_t chip, uint32_t rows, uint32_t passes, uint32_t chain_units, bool drop, bool planned);
void run_npf_layer_bench(size_t chip, uint32_t rows, uint32_t passes, uint32_t sites, uint32_t mixers,
                         const std::array<uint32_t, 4> &attention, uint32_t chain_tiles, bool selected,
                         uint32_t prompts, bool source, uint32_t scan, bool tokens, uint32_t wkv, bool inplace,
                         uint32_t unit_parts);
void run_dsv41_attn_bench(size_t chip);
void run_dsv41_prefill_bench(size_t chip, uint32_t rows, uint32_t position, uint32_t teams, uint32_t stream_us,
                             uint32_t leave, uint32_t hold_us, uint32_t fill, uint32_t fill_us, uint32_t datums_noc,
                             uint32_t pulls, uint32_t pieces, uint32_t control, bool cache, uint32_t compress,
                             uint32_t compressors, uint32_t lead_us, uint32_t stall_us,
                             std::optional<uint32_t> noc1_eighths);
void run_dsv41_index_bench(size_t chip);
void run_dsv41_kth_bench(size_t chip);
void run_dsv41_mhc_bench(size_t chip);
// The head's leaves on one core: its matmul.
void run_dsv41_head_bench(size_t chip);
// tt-lab dsv41-sample-bench --device [--chip N]: the head's sampling epilogue on one core.
void run_dsv41_sample_bench(size_t chip);
// tt-lab dsv41-head-bench --test: the head's proxies on the host (host only).
void run_dsv41_head_test();
void run_dsv41_moe_bench(size_t chips, uint32_t team, uint32_t flight, uint32_t passes, uint32_t busy, uint32_t dealt);
// The step bench's --head: the end's launch goes on to the head, the synthetic head in every chip's DRAM laid by
// --head-table (0 unless given: the strips' places by rows; 1: an eighth of a member's sections a channel) and
// filled on device where it is not there, or everywhere with --head-refill. Its
// weights are the BF16 set, or with --head-bfp8 the BFP8 one. With --head-alone M only member M of each chip has a
// share (a member's stream with no other on its chip). With --steps S the compared launch is a looped one of S steps
// (TT_DSV41_STEP_LOOP; 0, not given: no loop). On a load's slots the head is the load's, the release's BF16 set laid
// by --head-table at the reload, and only that option and --steps go with --head. With --finish-aims the bench aims
// its users' turns' ends in the compared launch (a stop token or a limit at a row of a run), after one more launch
// on the drafted lines, uncompared, whose rows' tokens and runs the aims go by; on a load's slots, where the check
// launch is that launch, it goes with --steps and aims two users. Without it every user's request line has no stop
// token and the launch's bound as its limit.
// --state's user's sampling as a line gives it (--state-temperature T --state-seed N, both or neither): a request's
// temperature, 0 to 2, and its seed.
struct Dsv41StateSampling {
    float temperature;
    uint64_t seed;
};
// The step bench's continuation by the step-edge latch (dsv41.h; --latch-limit K --latch-temperature T --latch-seed S,
// the three together, on a looped launch with --steps-draft and --steps-end): the latch's user gets a running request
// whose limit is K tokens past its line's position, and its line T and S. Under --finish-aims the user is the first
// aimed at a limit alone and the request follows its turn's end; without it the first of block 0 with room in its
// ring, which runs on. A free line's host stages the records and arms them beside the running launch and prints what
// the user's 8 owners did with them, by name, and the step; a paused line names that step (--latch-step N, `step`)
// and its host lays the request and the sampling at step N's pause, as an applied record leaves them.
struct Dsv41LatchOptions {
    uint32_t limit;
    float temperature;
    uint64_t seed;
    std::optional<uint32_t> step;
    // --latch-seat, a free line's: the latch's user, its turn ended, is first seated again inside the running launch
    // at the position and from the state its lay laid (the latch's seat, the host's writes of its caches beside the
    // launch), and its continuation commits the tokens its first turn did.
    bool seat;
};
// The table's first entry's user's ask in a looped launch, as the serving seam lays a served request
// (--state-limit K --state-stop TOKEN, both or neither): its request line's limit is K tokens past its line's
// position and TOKEN its one stop token, a served request's end token. The check launch keeps the bench's own
// request. With --latch-limit that user is the latch's and its continuation's request line holds the same stop.
// `entry`: the table's entry asked in the first's place (--state-entry N).
struct Dsv41StateAsk {
    uint32_t limit, stop, entry;
};
// The edits of the rows of the table's first entry's user in a verify's head (--state-ban TOKEN, --state-force
// TOKEN, either or both, two tokens): the row's sampling reads a banned token's
// logit as a value below every logit and a forced token's as one above every value it makes. A looped launch's
// (--steps): its verifies' rows take them from the user's request line. On a line with no table the user is block
// 0's first, and under --head-filters block 0's first tested user, whose rows' test rounds then read the edits.
// --state-near GAP lays every user's request line a near tie's entry that stands from 0 to 2 positions past its
// line's as the launch begins, by the user (dsv41.h, TT_DSV41_EDIT_NEAR; `near` the gap's FP32 bits): each verify
// row's sampling reads the logit of the token its stream drafted for its position raised by the gap. Without
// --head-filters, and with one of the two others at most.
struct Dsv41StateEdits {
    std::optional<uint32_t> ban, force, near;
};
// The sampling filters of the bench's tested users in a looped launch (--head-filters K,P[,T]): every fourth user
// from user 1 of a block takes the request's top_k K (0: none) and top_p P, and with T that temperature in place of
// the bench's draw. Their verify rows run the head's test rounds (dsv41.h, TT_DSV41_FILTER_ROUNDS) and are held to
// the reference (dsv41_filter_pick) at every step.
struct Dsv41HeadFilters {
    uint32_t top_k;
    float top_p;
    std::optional<float> temperature;
};
// --carry-fresh CHIP,USER,CONTEXT (with --steps-carry, the step bench's alone): at the carry-relay chip CHIP's user
// USER, a drawn user, is laid fresh from its draw at CONTEXT while every other user is carried. A CONTEXT other than
// its lay's is an arrival: its pages go back to the line's books and are drawn again, and its main KV is written
// whole. Its lay's own is a roll-back in place: no page moves and no main KV entry is written.
struct Dsv41CarryFresh {
    uint32_t chip, user, context;
};
// --steps-delta DIR,KEPT,ENTRIES,KEYS (the step bench's own line, with --state and --steps-free): behind the free
// launch the state's user returns at DIR's state, a later cut of its session, onto what the Galaxy keeps of it, and
// the launch runs again from a relay that lays every user at its state or draw. The user's pages stand where its lay
// allotted them (--carry-reach covers the later cut). KEPT positions of the lay are the later cut's byte for byte in
// their main KV entries and index keys, whole 64s; the relay writes the user's main KV entries from position ENTRIES
// and its index chunks from position KEYS, whole 64s too. With both at KEPT or before it the line's end is the
// second launch's of the later cut laid whole. One past KEPT is a control's: the entries or keys of the positions
// between are skipped, and the end is another.
struct Dsv41StepsDelta {
    std::string directory;
    uint32_t kept, entries, keys;
};
struct Dsv41HeadOptions {
    bool on = false, refill = false, bfp8 = false, finish_aims = false;
    uint32_t table = 0, alone = UINT32_MAX, steps = 0;
    // --steps-odd-plain: a looped launch's odd steps are of a second kind, the step without Engram's lookups and adds.
    bool odd_plain = false;
    // --steps-draft: a looped launch's odd steps are draft steps (TT_DSV41_STEP_DRAFT), each on the lines the verify
    // before it left, and the verify after it accepts its drafts.
    bool steps_draft = false;
    // --steps-end FILE: the looped launch's end goes to FILE as bytes (its owners' users' lines, request lines and
    // rings), and its host reads on for no user between two steps, as none can in a free launch. --steps-free (with
    // it): the launch's go is its steps from the load, no host between two of them and no step compared: its FILE
    // against that of the paused launch of the same line is its compare.
    std::string steps_end;
    bool steps_free = false;
    // --steps-hold N (with --steps-free): the free launch waits at every N-th step until the host, which finds every
    // worker at that step, writes its go to the next (dsv41.h, dsv41_loop_free_to). Its end is the unheld launch's.
    uint32_t steps_hold = 0;
    // --steps-end-held N (with --steps-end FILE): FILE holds the launch as it stands at step N, short of its steps. A
    // free launch (--steps-free) is held there from its load and ended at the hold (dsv41_launch_end_held), as a
    // served launch a cut leaves less than a lay is; its paused twin writes FILE at step N's pause and runs on.
    uint32_t steps_end_held = 0;
    // --steps-cut N[,N...] (with --steps-free, the step bench's own line): beside the free launch the host lowers its
    // go to each step N in turn while it runs, a verify and a step ahead of the steps its owners show at most, as a
    // served lay is cut (dsv41_launch_cut): where no worker had come to the step the launch stands held there, every
    // worker's count at it, and is freed to its end; where one had, the go is written back. Its end is the uncut
    // launch's.
    std::vector<uint32_t> steps_cut;
    // --launch-lays N (a served line): a device launch runs N lays' steps (N times --steps), held at the step each
    // lay ends at while the relay lays the next, whose begin writes the users' lines alone and the go. A lay whose
    // sampling mode is another than the launch's ends the launch there. 1, not given: a launch a lay.
    uint32_t launch_lays = 1;
    // --route-counts LAYS (a --routes line, off the farm): the rows every chip's dealer dealt its experts in each
    // pass of a verify (TtDsv41DealRows) summed over a window of LAYS verifies and written a line a pass
    // (dsv41_route_counts.h) when the window is whole: a served line's at each lay's end, of the lay's last verify,
    // the step bench's own line's of its check launch. Counts of every seat's rows together, nothing by request,
    // user, seat, position or token. 0, not given: none are read.
    uint32_t route_counts = 0;
    // --steps-carry (a paused looped launch, on synthetic weights or a load's slots; with --steps-draft an even
    // --steps): the launch runs twice, the second begun on the device's own caches and drafter's rings behind a
    // carry-relay (the turn carried across a relay): the host lays what a position
    // decides and writes no cache, and the proxy's chain goes on through both launches' steps. The line ends at its
    // chain: no timed launch.
    bool steps_carry = false;
    // --served-ids (a served launch's line alone, dsv41-serve --device): the state's report on standard output keeps
    // its token ids (the state's last token, each reference set's top token, the check launch's commit). A served
    // lay without it prints that report with no id; the step bench alone always prints them.
    bool served_ids = false;
    // --state-stages (the step bench's own lines, with --state or --states): the check launch's proxy's chain prints,
    // for each entry's user's first row, a hash of each stage's values at each layer. Two tables' lines of one state
    // differ first at the stage that takes another user's bytes.
    bool state_stages = false;
    // --steps-rows FILE, with --steps-end on synthetic weights: a paused launch writes its chain's embedding rows by
    // token to FILE, what its host wrote at its pauses; a free launch lays FILE's rows before its begin, its twin's.
    std::string steps_rows;
    // --control N: the looped launch runs on the control image (dsv41_ctl) under control N of the step edge
    // (dsv41_step_controls; 0: the image unforced), and its verdict is printed, "as it must" or an error.
    std::optional<uint32_t> control;
    // --state-temperature T --state-seed N (with --state under --head): --state's user samples at T under seed N in
    // place of the bench's greedy rule for it, in its line and in the compared row table alike (dsv41_head_user).
    std::optional<Dsv41StateSampling> state_sampling;
    std::optional<Dsv41StateAsk> state_ask;
    std::optional<Dsv41StateEdits> state_edits;
    // --state-forced N (a looped launch with --state and --text, the step bench's alone): the launch forces the
    // text's next N tokens on the state's user (dsv41.h, the accept's forced rows): its request line's `forced` its
    // line's position + N, its ring on its block's 8 chips laid with those tokens at their positions and its line's
    // tokens past its anchor with the first of them. N is 1 to dsv41_forced_most's count: the launch's host reads no
    // ring and lays none again. At the launch's end the user's position, the forced tokens its rows consumed and its
    // tokens past them are printed. Under --states every entry laid from the first entry's tokens is forced alike:
    // the same rows at other seats.
    std::optional<uint32_t> state_forced;
    // --state-poison MASK (a check launch with --state or --states on a shape by heads, the step bench's alone): the
    // slots of the main KV entries the launch's rows make are laid first with their streams' entry 0, in the copies
    // on their blocks' places in MASK. A unit that reads a new entry before its write then differs from the proxy,
    // where a launch run again on a cache it wrote itself reads the same bytes either way.
    std::optional<uint32_t> state_poison;
    // --user-forced N (a looped launch on synthetic weights, the step bench's alone): the launch forces N tokens of
    // the bench's draw on chip 0's first user, under the pairs on its first pair (the request line and the ring are
    // the pair's first user's). At the launch's end the forced tokens its rows consumed and its tokens past them are
    // printed.
    std::optional<uint32_t> user_forced;
    // --head-edits (a looped launch): its verifies' rows take their edits, the sampling mode's bit, whether or not a
    // user lays one: with no --state-ban and no --state-force, what the bit alone costs a step.
    bool edits = false;
    std::optional<Dsv41LatchOptions> latch;
    std::optional<Dsv41HeadFilters> filters;
    std::optional<Dsv41CarryFresh> carry_fresh;
    std::optional<Dsv41StepsDelta> steps_delta;
};
// The step bench's --step-layers (`step_layers`; 0, not given: 2, or --rings' own): the passes of the bench's step on
// synthetic weights, its check launch's and its end's launch's, the last the step's end. --deal-steps (`deal_steps`;
// 0, not given: a looped launch's steps, else 1): the steps the launches' index deal holds, each scanned user's
// groups as its rows can reach in that many, masked until then. --carry-reach (`carry_reach`; 0, not given: none):
// the positions past its lay a user's turn may be carried to, which every user's main KV and index pages are allotted
// for at the lay, so a carry-relay within them moves no page. On a served launch's line it is the server's
// --reply-most, the same number: a reply's turn is carried within it. --carry-context (`carry_context`; given with
// --carry-reach and only with it): the context no turn is carried past, the model's at most: no user's pages are
// allotted past it, and on a served launch's line it is the context a request's prompt and reply are held to.
// --kept-pages (`kept_pages`; 0, not given: what a chip's pool has free): on a served launch's line under
// --carry-reach, the most main KV pages a chip keeps of sessions whose states left its seat (Dsv41Parked).
// --long-user not given: chip 0's first user's context is AgentX's draw, as every other user's (0 is a context).
constexpr uint32_t dsv41_no_long_user = UINT32_MAX;
// tt-lab dsv41-step-bench's options as dsv41_step_main resolves them: `stagger` in 256ths, `shares_sections` and
// `engram_check` with their values when not given. `users_context` (--users-context): every user's context before
// the launch's rows, 0 (not given) for AgentX's draw.
struct Dsv41StepOptions {
    size_t chips;
    uint32_t users, layers, flight, boost, pace, stagger, long_user, users_context, index_every, first_index, sources,
        compare_every, run_users, run_chips;
    std::string picks;
    uint32_t picks_step, picks_advance, picks_slots, route_stride;
    std::string shares;
    uint32_t shares_layer, shares_sections;
    std::string loaded;
    bool slots;
    uint32_t engram, engram2, engram_check, user_rows, wave_rows, homes, stream;
    bool start, end, rings, draft;
    uint32_t step_layers;
    uint32_t deal_steps;
    uint32_t carry_reach;
    uint32_t carry_context;
    uint32_t kept_pages;
    Dsv41HeadOptions head;
    bool routes;
    std::string expert_places;
    bool expert_places_any_rows;
    std::string state;
    // --text: a later cut of --state's session, whose tokens past the state's a looped launch's commits are
    // printed beside, and the first of which --state-forced forces.
    std::string text;
    bool alike_keys;
    bool clustered_keys;
    uint32_t pool_room;
    uint32_t collect_room;
    uint32_t tied_keys;
    uint32_t emit_room;
    std::string hold;
    // --draft-dump: draft launches on a load with the drafter in place of the bench's launches, their users from
    // this reference dump; the same passes' dump in the device's formats; the negative control.
    std::string draft_dump, draft_device_dump;
    bool draft_other_gate;
    // --rings-state: with --rings, --steps-draft and --state on a load, the state's user's own means of the
    // positions before its state's, for its first rings.
    std::string rings_state;
    // --poison [zero:][farm:]PART[,[farm:]PART...]: a diagnostic. The named parts of every chip (a DRAM region of
    // dsv41_dram.h on every channel, `state` for the regions that hold users' state, `dram` for every region, `l1`
    // for every worker tile's L1, `tensix[=MASK]` for every worker tile's Tensix soft resets pulsed; the farm's
    // chips' with `farm:`) are filled with 0xff, or with zeros, before the bench lays anything: what a launch reads
    // there and neither its lay nor the launch wrote is then the same on any device. `made-home` and `made-away` fill
    // after the lay instead: the slots of the main KV entries the launches will make, in each stream's home chip's
    // copy or in its block's other chips', so that a row that reads one before it is written shows.
    std::string poison;
    // --states: the table of the launch's users laid from a state, a line each `CHIP USER DIRECTORY`, in --state's
    // place (which is its one entry, chip 0's first user's).
    std::string states;
    // --arrive-listen 127.0.0.1:PORT --arrive-secret FILE --arrive-limits FILE (a served launch's line alone, all
    // three with a table that holds `@handoff:NONCE` entries): where the hand-off's receiver listens for those
    // entries' states, its shared secret and its 13 limits (tt_dsv41_handoff.cpp).
    std::string arrive_listen, arrive_secret, arrive_limits;
    // --arrive-waiting NONCE[,NONCE...] (with those three): the nonces of the receiver's rooms past the entries'
    // own. A room is a session's: a state offered under any room's nonce is read at a free entry that takes it (the
    // one its room's kept state stands at, else its own, else the one left longest ago), and with none waits in its
    // room for one. As many sessions' states are kept as there are rooms.
    std::string arrive_waiting;
    // --arrive-images (with those three): the receiver's rooms take a state whose ids hold an image's word at a
    // position it holds (Dsv41StateRooms), and the launch's device says it takes a prompt with images.
    bool arrive_images;
    // --no-experts: the fast track's unrouted launch, no row to an expert; with it `chips` may be block 0's alone.
    bool unrouted;
    // --pairs: a routed launch whose users are pairs (TT_DSV41_PAIR_ROWS rows a user), a chip's run of two users.
    bool pairs;
    // --turn: with --pairs and --users-context, a block's chips' runs one stream's rows (dsv41_step_turn).
    bool turn;
    // --turn-blocks: with --turn, the launch's first blocks whose chips are turns; 0: every block.
    uint32_t turn_blocks;
    // --turn-ids: with --turn and --steps, the ids of a turn block's stream that are its prompt's (dsv41_step_turn).
    uint32_t turn_ids;
    // --ids FILE: with --pairs, the blocks' streams' token ids (u32), a row's token and history (dsv41_step_ids).
    std::string ids;
    // --state-dump FILE: with --ids, and --turn or --user-forced, what block 0's stream left on the device, or with
    // --state what its user's did (dsv41_step_state_dump).
    std::string state_dump;
    // --idle-chips: with --pairs, the launch's last chips whose rows take no expert in its steps; 0: none.
    uint32_t idle_chips;
    // --quiet-pairs: with --pairs, the most running pairs of a lay that lays its tiles' quiet word; 0: no lay does.
    uint32_t quiet_pairs;
    // --no-lookups: a start's launches run no Engram lookups, and no module adds in any.
    bool no_lookups;
    // --levers: with --no-experts, the fast track's levers (TT_DSV41_UNROUTED_*).
    uint32_t levers;
    // --farm-guess N --farm-ahead-wait US --farm-unit T: the farm's tiles read ahead by the --picks file's step N, a
    // layer's units US us after the layer before's rows at the earliest, and deal units of T of an expert's rows (0:
    // TT_DSV41_XSLICE_TOKENS). --farm-guess-fill F: the guess filled to F units a farm chip from the verifies before
    // step N's (0: step N's alone). --farm-guess-kept: the tiles' own guess, a pass's units of the step before of
    // its kind, in place of a table.
    bool farm_guess, farm_guess_kept;
    uint32_t farm_guess_step, farm_ahead_us, farm_unit, farm_guess_fill;
    // --farm-shares DIR [--farm-lay]: the farm's slices re-cut from the share files under DIR, held under each farm
    // chip's mark, and laid first where a chip lacks them.
    std::string farm_shares;
    bool farm_lay;
};
// An entry of that table: a home chip's user and its state's directory, or `@handoff:NONCE` in its place: the state
// arrives at a serving process over the hand-off under that nonce, which names it (decimal, not 0, no two entries'
// the same), and until it has the user is the bench's draw.
struct Dsv41StateEntry {
    uint32_t chip, user;
    std::string directory;
};
inline constexpr const char *dsv41_state_arriving = "@handoff:";
inline bool dsv41_state_arrives(const Dsv41StateEntry &entry) {
    return entry.directory.rfind("@handoff", 0) == 0;
}
void run_dsv41_step_bench(const Dsv41StepOptions &o);
// The Galaxy behind tt-lab dsv41-serve --device (dsv41_galaxy.h): the seam whose lay is the step bench's line `line`,
// the free looped launch of a load's slots with --state's user the served one (tt_dsv41_galaxy.cpp). Throws
// std::invalid_argument on a line that is not one.
class Dsv41GalaxySeam;
std::unique_ptr<Dsv41GalaxySeam> dsv41_galaxy_bench_seam(const Dsv41StepOptions &line);
// tt-lab dsv41-step-bench --test: a stream's run in the step's host model against the rule from positions (host
// only).
void run_dsv41_step_test();
void run_dsv41_engram_bench(bool refill);
// tt-lab dsv41-sfpu-gap: the SFPU gap bench's sweep on each of `workers`
// of the chip's worker tiles from `worker`, one at a time. Masks by index over the bench's producers, readers, gaps (0
// to 3), fillers and issue modes (TT_DSV41_SFPU_GAP_STORES on), the load's ingredients (TT_DSV41_SFPU_GAP_LOAD_SFPU
// on), and each line's launches of `passes` passes.
struct Dsv41SfpuGapSweep {
    uint32_t producers, readers, gaps, fillers, issues, load, launches, passes, worker, workers;
};
void run_dsv41_sfpu_gap(size_t chip, const Dsv41SfpuGapSweep &sweep);
// tt-lab dsv41-tile-test --device: every worker tile of the Galaxy on a known-answer SFPU body against the host's
// values and on Dst as the SFPU loads it; an error if any tile fails. With
// --float or --dots the prefill image's case of that name alone.
enum class Dsv41TileTestCase {
    Cores,
    Float,
    Dots
};
void run_dsv41_tile_test(Dsv41TileTestCase test_case);
void run_dsv41_route_bench(uint32_t users, uint32_t waves, uint32_t row_bytes);
// tt-lab dsv41-row --test | CHECKPOINT DUMP.safetensors LAYER [SHARES_DIR]: a row through a layer's host proxies,
// against the release's formulas on random data or against the reference's dump on the release's weights, packed
// from the checkpoint or read from its share files (host only). --hc-dots CHECKPOINT DUMP.safetensors LAYER: the
// dump's rows to their route under each form of the hc_fn dots, the summers' SFPU's and the FPU's by planes.
int dsv41_row_main(int argc, char **argv);
// tt-lab dsv41-state --test | STATE_DIR: a user's state from the reference's prefill (tools/dsv41_state.py) in the
// device's bytes, its packers on random rows or the state's bytes against the reference's decode step's caches (host
// only).
int dsv41_state_main(int argc, char **argv);
// tt-lab dsv41-state-send STATE_DIR --to 127.0.0.1:PORT --nonce N --secret FILE --limits FILE: that state sent through
// the hand-off (dsv41_handoff.h) to the receiver that listens there (tt_dsv41_handoff.cpp; host only, no device).
int dsv41_state_send_main(int argc, char **argv);
// tt-lab dsv41-state-arrive --listen 127.0.0.1:PORT --secret FILE --limits FILE --nonces N[,N...]: the far end of
// that hand-off with no device behind it, rooms of host memory (tt_dsv41_handoff.cpp; host only).
int dsv41_state_arrive_main(int argc, char **argv);
// The hand-off's rules of either end for states of this device under a limits' file and a secret's file, as a
// serving front asks a decode server's receiver for its rooms (Dsv41FrontHandoff, dsv41_front.h). `secret` takes
// the secret's bytes, which the rules point at (tt_dsv41_handoff.cpp).
struct Dsv41HandoffRules;
Dsv41HandoffRules dsv41_handoff_file_rules(const std::string &limits_file, const std::string &secret_file,
                                           std::vector<unsigned char> &secret);
// tt-lab dsv41-prefill-make --device ... NONCE ARRIVE SECRET_FILE LIMITS_FILE COUNT: the prefill Galaxy's make command,
// a prompt's ids on standard input (with --state a turn's, past a state's) made a state on the load the Galaxy holds
// and sent as dsv41-state-send sends one (tt_dsv41_prefill_make.cpp).
int dsv41_prefill_make_main(int argc, char **argv);
// tt-lab dsv41-prefill-serve --device ...: the few-homes prefill's server, the make command as a process that stays
// on an open Galaxy and takes npf-serve's requests (tt_dsv41_prefill_serve.cpp).
int dsv41_prefill_serve_main(int argc, char **argv);
// tt-lab npf-inplace-serve --device ...: the in-place prefill's server, dsv41-prefill-serve's loop and requests over
// the in-place makes (tt_dsv41_prefill_serve.cpp).
int npf_inplace_serve_main(int argc, char **argv);
// tt-lab npf-serve --device|--fake|--test ...: the pipeline's server, the live run behind a socket on loopback, each
// request's state at h sent to one decode receiver by the hand-off; and tt-lab npf-ask ...: its client, a serving
// front's maker as it stands (tt_npf_serve.cpp).
int npf_serve_main(int argc, char **argv);
int npf_ask_main(int argc, char **argv);
// tt-lab dsv41-march --test | STATE_DIR SHARES_DIR (--alone | --chain): a dumped state's decode step's row through
// the 40 layers, the final norm and the head on the host proxies and the share files, against the reference's dump
// under the device's cache formats: each layer alone from the dump's inputs, naming the first boundary over its
// limit, or chained from the token's embedding row, with the proxy's token and the logits' KL against each
// reference set (host only).
int dsv41_march_main(int argc, char **argv);
// tt-lab dsv41-draft-row --test | SHARES_DIR DUMP.safetensors STEP (--alone | --chain) [--other-gate]: a draft
// step's block through the drafter's stages and its end on the host proxies and the share files, the device proxy
// of a real-weight draft launch, against step STEP of the reference's draft dump (tools/dsv41_draft.py dump): each
// stage alone from the dump's inputs over the reference's rings, naming the first boundary over its limit (with
// --other-gate each stage's gate is the next stage's, the negative control), or chained from the embedding's rows
// over the device's own rings. SHARES_DIR --stream STREAM.safetensors ROWS OUT.f32: a draft pass of ROWS rows at
// every position of a stream of the backbone's means, its rows' logits to OUT.f32 (host only).
int dsv41_draft_row_main(int argc, char **argv);
// tt-lab dsv41-load --test | --dry --team MEMBERS --users USERS_A_CHIP [--shares DIR]: what each DRAM channel of a
// chip holds under the 40-layer map, refused where a channel's layers would pass its region's end, and with the
// share files each chip's resident signature (host only). --device (--write | --verify) --chip CHIP --team MEMBERS
// --users USERS_A_CHIP --shares DIR --layer LAYER: one layer slot's share files (the layer's experts', the next
// layer's sections') placed in a chip's DRAM by its plan,
// read back and hashed against the manifest, with the resident mark; --device (--write-tables | --verify-tables)
// the same for the place's tables of every layer, the embedding and the RoPE tables; nothing is launched. --tables
// CHECKPOINT DIR
// LAYER | --embedding CHECKPOINT DIR | --rope DIR: a layer's tables by place, the embedding by channel and the two
// RoPE tables by tile as share sets under DIR (host only). --engram-bucket CHECKPOINT DIR MODULE LOOKUP THREADS: one
// bucket of Engram's tables as a set by channel, with the conversion's rate and the pack's error; --engram-rows DIR
// STATE_DIR MODULE LOOKUP: that bucket's row of a dumped state's step (tt-lab dsv41-state) against the reference's.
// --engram-wkv CHECKPOINT DIR | --head CHECKPOINT DIR: Engram's wkv's column jobs with its gate weights, and the
// head's vocabulary tiles, by place as share sets under DIR (host only).
int dsv41_load_main(int argc, char **argv);
// tt-lab dsv41-prefill-load --device (--reload | --resident) --places FILE --homes CHIP,... --heat (none | TABLE)
// --team MEMBERS --users USERS_A_CHIP --shares DIR --threads THREADS --split (chip | STRIPES_A_CHANNEL)
// --hash (files | none) --verify (mark | full | SAMPLES): a prefill Galaxy's real-weight load of the share files,
// its homes the chips that hold no expert, written or checked by its marks; nothing is launched.
int dsv41_prefill_load_main(int argc, char **argv);
// Which rows the pump bench sends besides an AG8's: none, rows `line` and `ring` apart, or each chip's `users` rows as
// the dispatch's or the combine's, or `users` rows to each other chip of its block (on the block's all-to-all routes,
// as the step's q and o pieces go, or on the grid's).
enum class PumpCast {
    none,
    line,
    dispatch,
    combine,
    block_a2a,
    block_grid
};
// With `ag8` rows a chip to the other chips of its block alongside the cast's, those released in groups of group_users
// rows gap_ns apart.
void run_pump_bench(uint32_t rows, uint32_t slots, uint32_t row_bytes, uint32_t line, uint32_t ring, uint32_t users,
                    PumpCast cast, uint32_t ag8, uint32_t group_users, uint32_t gap_ns);
// The combine's last part on chip `chip`'s norm workers: each of 4 users' 4 expert outputs, weighted in rank order,
// onto its residual, then the norm, against the proxy.
void run_ep32_owner_combine_bench(size_t chip);
void run_ep32_qkv_bench(size_t chip);
void run_ep32_o_bench(size_t chip);
void run_ep32_head_bench(size_t chip);
// One chip's qkv, attention and O projection in one launch, each worker running its roles as one program.
void run_ep32_compose_bench(size_t chip, uint32_t users, uint32_t context);
// Every chip's O projection, RS8 over the transfer engine and owner phase in every 4 x 2 block, in one launch.
void run_ep32_rs8_bench(uint32_t waves);
// The routed transfer over the grid: every chip's users' rows a wave to their top 4 experts' chips, checked.
void run_ep32_route_bench(uint32_t waves, uint32_t hot);
// Every chip's qkv, attention, O, RS8 and owner phase in every 4 x 2 block, in one launch.
void run_ep32_block_bench();
// The MoE grid benches' shape: the readers in `groups` groups, each a band of rows streaming its share of a chip's
// experts and holding only theirs, each expert taking up to `blocks` blocks of 16 tokens.
struct Ep32MoeShape {
    uint32_t groups = 0, blocks = 0;
};
void run_ep32_dispatch_bench(const Ep32MoeShape &shape);
void run_ep32_combine_bench();
void run_ep32_sized_dispatch_bench();
void run_ep32_sized_dispatch_moe_bench(const Ep32MoeShape &shape, uint32_t hot, uint32_t waves, bool routed);
// With a timeline chip, that chip's job timeline after the run (ep32_timeline); UINT32_MAX for none.
void run_ep32_wave_layer_bench(const Ep32MoeShape &shape, uint32_t waves, bool qkv, uint32_t layers, uint32_t steps,
                               uint32_t timeline);
void run_ep32_token_pack_bench(size_t chip);
void run_ep32_moe_combine_bench(const Ep32MoeShape &shape, bool routed);
// The owner phase, the dispatch, the MoE and the combine on every chip in one launch, the owners producing the
// dispatch; `trace` profiles the dispatch's transfer (0), the combine's (1), the MoE readers (2) or none (0xFFFFFFFF).
void run_ep32_moe_layer_bench(const Ep32MoeShape &shape, uint32_t trace, uint32_t repeats, bool routed);
// `layers` decoder layers on every chip in one launch, each the attention block, then the dispatch, MoE and combine;
// `trace` as for the MoE layer bench.
// With `hot` not TT_EP32_NO_EXPERT, every user's first choice in every layer is expert `hot`.
constexpr uint32_t TT_EP32_NO_EXPERT = 0xFFFFFFFFu;
void run_ep32_layer_bench(const Ep32MoeShape &shape, uint32_t trace, uint32_t layers, bool alternating, bool head,
                          bool embed, uint32_t steps, uint32_t hot);
// `steps` steps of gpt-oss-120b's first `layers` layers and head on every chip in one launch from its .ttq weights: a
// ring's 32 users, user u taking prompt u % prompts from position 0, its prompt's tokens forced and then greedy, the
// first `checked` steps checked against the proxy. Prints each user's text and, with all layers, compares the first
// `cpu_users` users' generated tokens with the CPU path's.
void run_ep32_generate(const char *requant_path, const GgufFile &file, const Tokenizer &tokenizer,
                       const std::vector<std::vector<int32_t>> &prompts, const Ep32MoeShape &shape, uint32_t layers,
                       uint32_t steps, uint32_t checked, uint32_t cpu_users);
// The layer's L1 map (tt_ep32_l1.cpp) and the regions that clash.
void print_ep32_l1_map(bool waves);
// One user's attention over one chunk of each number of 16-position blocks on chip 0's first worker, then `users`
// users' 4K-position attention streamed from chip 0's DRAM by 64 readers, every partial checked against the proxy.
// `context` positions per user, or with `mixed` each user's drawn from 1..context; `window` keeps at most 128, as
// the sliding-window layers do.
void run_ep32_attn_bench(const std::vector<uint32_t> &positions, uint32_t users, uint32_t context, bool mixed,
                         bool window);
// The EP32 experts on every Galaxy chip and the all-to-all, alone and then together, each chip starting both at once.
void run_ep32_overlap_bench(uint32_t tokens, uint32_t repeats, uint32_t message, uint32_t slot_bytes,
                            uint32_t iterations);
// Runs the DSL firmware's kernels on random data against the device proxy, bit for bit.
void run_dsl_check(TtFirmwareBackend backend, const char *sim_path, TtMeshConfig mesh);
// `dsl`: the DSL firmware's gpt_oss_layer / gpt_oss_logits launches instead of the BRISC firmware's token command.
void run_tt_firmware_proxy_check(TtFirmwareBackend backend, const char *sim_path, const char *requant_path,
                                 const GgufFile &file, int32_t token, size_t generation_limit, size_t layer_limit,
                                 TtMeshConfig mesh, bool dsl);
void run_device_proxy_generation(const char *requant_path, const GgufFile &file, const Tokenizer &tokenizer,
                                 const std::string &formatted_prompt, const int32_t *prompt_tokens, size_t prompt_count,
                                 size_t generation_limit);
void run_device_proxy_check(const char *requant_path, const GgufFile &file, const int32_t *prompt_tokens,
                            size_t prompt_count, size_t layer_limit);

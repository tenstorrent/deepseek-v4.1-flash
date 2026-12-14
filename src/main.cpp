// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "decode/dsv41.h"
#include "serve/dsv41_front.h"
#include "vision/dsv41_image.h"
#include "serve/dsv41_kv_share.h"
#include "serve/dsv41_serve.h"
#include "vision/dsv41_tower.h"
#include "vision/dsv41_tower_serve.h"
#include "weights/dsv41_weights.h"
#include "gpt_oss/gguf.h"
#include "probes/mcast_stress.h"
#include "gpt_oss/model.h"
#include "npf/npf_ids.h"
#include "npf/npf_replay.h"
#include "weights/requant.h"
#include "gpt_oss/tokenizer.h"
#include "runtime/tt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage(const char *program) {
    std::cerr
        << "usage: " << program << " run -m MODEL -p PROMPT [-n N|--n-predict N] [--dump-tensors DIR]\n"
        << "       " << program << " run -m MODEL --sim LIBTTSIM --ttq MODEL.ttq "
        << "-p PROMPT [-n OUTPUT_TOKENS] [--profile]\n"
        << "       " << program << " run -m MODEL --sim LIBTTSIM --check --ttq MODEL.ttq "
        << "-p PROMPT [-n OUTPUT_TOKENS] [--debug-layers N] [--profile]\n"
        << "       " << program << " run -m MODEL -p PROMPT --device-proxy --ttq MODEL.ttq [-n N]\n"
        << "       " << program << " run -m MODEL -p PROMPT --device-proxy --check --ttq MODEL.ttq "
        << "[--debug-layers N]\n"
        << "       " << program << " run -m MODEL -p PROMPT --device --ttq MODEL.ttq "
        << "[-n OUTPUT_TOKENS] [--profile] [--dsl]\n"
        << "       " << program << " run -m MODEL -p PROMPT --device --check --ttq MODEL.ttq "
        << "[-n OUTPUT_TOKENS] [--debug-layers N] [--tiles N] [--profile] [--dsl]\n"
        << "       " << program << " inspect -m MODEL\n"
        << "       " << program << " requant -m MODEL -o MODEL.ttq\n"
        << "       " << program << " requant --dsv41 CHECKPOINT (--inventory | --errors --layer L "
        << "[--experts N] [--verify] | --dump TENSOR FIRST_ROW ROWS OUT.f32)\n"
        << "       " << program << " tokenize -m MODEL -p PROMPT\n"
        << "       " << program << " dsl-check (--sim LIBTTSIM | --device) [--tiles 1|8]\n"
        << "       " << program << " eth-scan --device\n"
        << "       " << program << " eth-bench --device [--bytes N]...\n"
        << "       " << program << " eth-a2a --device [--block] [--bytes N]... [--slot N] [--iterations N]\n"
        << "       " << program
        << " eth-a2a --device [--block] --xfer [--bytes N]... [--slot N] [--runs N] [--waves N] [--sets N]\n"
        << "       " << program
        << " eth-ag --device [--block] [--xfer] [--bytes N]... [--slot N] [--runs N] [--waves N] [--sets N]\n"
        << "       " << program << " dram-bench --device [--readers N]... [--piece N]... [--depth N] [--interleave]\n"
        << "       " << program << " host-read-bench --device [--readers N] [--piece N] [--depth N] [--mb N] [--shared]\n"
        << "       " << program
        << " mcast-stress --device [--seconds N] [--runs N] [--casters MASK] [--bytes N] [--packet N] "
           "[--readers N] [--reader-noc N] [--piece N] [--writers N] [--write-bytes N] [--write-piece N] "
           "[--write-noc N] [--acked 0|1] [--pollers N] [--poll-noc N] [--no-reserve] [--no-loopback] "
           "[--no-flag] [--no-link]\n"
        << "       " << program << " expert-bench --device [--tokens N]... [--groups N] [--chip N] [--profile]\n"
        << "       " << program << " dsv41-matmul-bench --device [--chip N]\n"
        << "       " << program << " dsv41-xslice-bench --device [--chip N]\n"
        << "       " << program << " dsv41-xslice-engine-bench --device [--chip N] [--shares DIR --slot S]\n"
        << "       " << program << " dsv41-prefill-unit-bench --device [--chip N]\n"
        << "       " << program << " npf-unit-bench --device [--chip N]\n"
        << "       " << program << " npf-router-bench --device [--chip N]\n"
        << "       " << program << " npf-site-bench --device [--chip N]\n"
        << "       " << program << " npf-tower-bench TOWER_WEIGHTS REFERENCE\n"
        << "       " << program << " npf-tower-bench --device CHIP TOWER_WEIGHTS REFERENCE BLOCKS\n"
        << "       " << program << " npf-mix-bench --device [--chip N]\n"
        << "       " << program << " npf-q-bench --device [--chip N]\n"
        << "       " << program << " npf-core-bench --device [--chip N]\n"
        << "       " << program << " npf-compress-bench --device [--chip N]\n"
        << "       " << program << " npf-embed-bench --device [--chip N]\n"
        << "       " << program << " npf-scan-bench --device [--chip N]\n"
        << "       " << program << " npf-lookup-bench --device [--chip N]\n"
        << "       " << program << " npf-real-ffn-bench --device --shares DIR [--layer N] [--chip N] [--rows N]\n"
        << "       " << program << " npf-real-layer-bench --device --shares DIR [--layer N] [--chip N] [--rows N]\n"
        << "       " << program << " npf-real-attn-check SHARES_DIR LAYER\n"
        << "       " << program << " npf-real-dump-bench --device SHARES_DIR DUMP LAYER\n"
        << "       " << program << " npf-real-prompt-bench --device SHARES_DIR DUMP LAYERS\n"
        << "       " << program
        << " npf-replay-bench --device SHARES_DIR IDS REQUESTS ROWS MARGIN cold|again SCAN_CHIP_TILES PLACES CHECKED "
           "LAG posted|ahead real|random KEPT COPIES HOST GAP POOL FLIGHT IMAGES STREAM BEHIND WKV_LANES "
           "[STATE_OUT_DIR]\n"
        << "       " << program
        << " npf-live-bench --device SHARES_DIR IDS REQUESTS EVERY_MS PASSES ROWS MARGIN SCAN_CHIP_TILES PLACES KEPT "
           "POOL FLIGHT STREAM BEHIND WKV_LANES [STATE_OUT_DIR]\n"
        << "       " << program
        << " npf-trace-bench --device SHARES_DIR IDS REQUEST OTHER ROWS PASSES SCAN_CHIP_TILES\n"
        << "       " << program << " npf-tables-bench --device [--chips N]\n"
        << "       " << program << " npf-rows-bench --device [--chip N]\n"
        << "       " << program << " npf-cast-bench --device [--rows N] [--senders N]\n"
        << "       " << program
        << " npf-inplace-bench --device [--chips N] [--homes N] [--rows N] [--passes N] [--sites N] [--mixes N] [--q "
           "N] [--core N]"
           " [--casts N] [--parts N] [--expert-parts N] [--request 0|1] [--layers N --laid M] [--shares DIR --first N "
           "[--as-reuse 1] [--ids FILE [--image-spans SPANS]] [--heat TABLE --at-once N [--copy-slots N] [--copies "
           "FILE [--cast-copies "
           "PIECES]] [--spread PIECES --spread-later PIECES --spread-copies N --spread-in-all N --spread-request "
           "CHUNKS [--spread-adverse SEED]] [--check-slots 1]]] [--rounds N] "
           "[--at-once N] "
           "[--odd-noc1 1] [--check-laid 1|2] [--pairs-cut N] [--end POSITIONS] [--count-from ROW] [--posted MS] "
           "[--state-out DIR "
           "[--state-from POSITION]] [--state-lay STATE_DIR] [--state-held STATE_DIR [--held-end POSITION]] "
           "[--post-laps N --chunk-ms "
           "MS] [--upper-laps L --upper-run N --chunk-ms MS] [--pack HOMES:REQUEST:END[:HELD_DIR[:HELD_END]],...]\n"
        << "       " << program << " npf-inplace-bench --map LAYERS (host: a chip's map in place, by owner)\n"
        << "       " << program
        << " npf-inplace-bench --state-against REFERENCE DIR (host: a run's --state-out against a kept state)\n"
        << "       " << program
        << " npf-inplace-bench --mix-check SHARES LAYER (host: a site's sums in place against the row function's)\n"
        << "       " << program
        << " npf-inplace-bench --host-state SHARES IDS END DIR --layers 20|40 --rows every|counted [--image-spans "
           "SPANS] (host: a request's state by the proxies from its ids, and its images' spans)\n"
        << "       " << program
        << " npf-pipe-bench --device [--layers N] [--tail 0|1] [--rows N] [--passes N] [--shares DIR] [--prompts "
           "N] [--wkv N] "
           "[--wkv-chain N] [--source-core N] [--scan N] [--scan-chip N]\n"
        << "       " << program << " npf-compose-bench --device [--layers N] [--repeat N] [--long N] [--gap MS]\n"
        << "       " << program
        << " npf-agentx-bench --device [--users N] [--context N] [--tail N] [--rows N] [--host-lines N] "
           "[--host-way W] [--gap-every N] [--gap-ms MS] [--shares DIR]\n"
        << "       " << program << " npf-ids TOKENIZER MODEL END_TOKEN BODIES OUT (host: recorded requests' ids)\n"
        << "       " << program
        << " npf-replay IDS COPIES session|one PLACES KEPT FORKS POOL ROWS MARGIN MOST LAG PAGE (host: requests as "
           "passes)\n"
        << "       " << program << " npf-o-bench --device [--chip N]\n"
        << "       " << program << " npf-hop-bench --device [--chip N]\n"
        << "       " << program << " npf-sum-bench --device [--chip N] [--tiles N] [--rows N]\n"
        << "       " << program
        << " npf-stage-bench --device [--chip N] [--rows N] [--passes N] [--chain N] [--drop] [--planned]\n"
        << "       " << program
        << " npf-ffn-bench --device [--chip N] [--rows N] [--passes N] [--sites N] [--mixes N]\n"
        << "       " << program
        << " npf-layer-bench --device [--chip N] [--rows N] [--passes N] [--sites N] [--mixes N] [--q N] "
           "[--core N] [--oa N] [--ob N] [--chain N] [--selected 0|1] [--prompts N] [--source 0|1] [--scan N] "
           "[--tokens 0|1] [--wkv N] [--inplace 0|1] [--parts N]\n"
        << "       " << program << " dsv41-attn-bench --device [--chip N]\n"
        << "       " << program
        << " dsv41-prefill-bench --device [--chip N] --rows N --position N --stream TEAMS [--stream-us US] "
           "--leave TEAMS "
           "[--hold-us US] --fill ENTRIES [--fill-us US] --datums-noc N --pulls N --pieces N --entries dram|l1c "
           "--compress RATIO [--compressors N] [--lead-us US] [--stall-us US] [--control K] "
           "[--noc1-eighths N]\n"
        << "       " << program
        << " dsv41-prefill-scan-bench --device [--chip N] --rows N --position N --ratio R --round-quads N "
           "--ring 0|1 --select 0|1 [--compressors N] [--stall-us US] [--control K] [--alike-keys 0|1] "
           "[--top-home PLACE]\n"
        << "       " << program
        << " dsv41-prefill-scan8-bench --device --rows N --position N --ratio R --home PLACE --doubled PLACE "
           "[--control K]\n"
        << "       " << program
        << " dsv41-prefill-run-bench --device [--chip N] --rows N --position N --ratio R --round-quads N "
           "--compressors N --stream TEAMS [--stream-us US] --lead-us US [--stall-us US] --sorted 0|1 "
           "[--scan-control K] [--control K] [--walk-to POSITION] [--lay-tile N] [--noc1-eighths N]\n"
        << "       " << program << " dsv41-prefill-o-bench --device [--chip N] --rows N --position N [--control K]\n"
        << " dsv41-prefill-pass-bench --device [--chip N,...] --position N,... --passes P [--control K] "
           "[--hot ROWS] [--unit-teams N] [--unit-rows (32 | 64)] [--heat TABLE] [--engram 1] [--slots 1] "
           "[--steps N] [--dot-members K] [--fronts 2] [--model-schedule 1] [--last-rows N] [--group G] "
           "[--under 1] [--pairs 1] [--q-pace NS] [--picks PICKS]\n"
        << "       " << program
        << " dsv41-prefill-pass-bench --device --loaded PLACES --shares DIR --homes CHIP,... "
           "--heat (none | TABLE) --tokens IDS --q-pace NS [--chip H] [--position P | --state-in STATE_DIR] "
           "--passes (1 | 2 | 3) [--control K] [--steps N] [--engram 1] [--state-ref STATE_DIR] "
           "[--state-out STATE_DIR] [--streams-out FILE] [--launches N] [--stand 1] [--entries dram|l1] "
           "[--scan host|device] [--image-spans SPANS [--image-control 1|2]]\n"
        << "       " << program
        << " dsv41-prefill-load --device (--reload | --resident) --places FILE --homes CHIP,... "
           "--heat (none | TABLE) --team MEMBERS --users USERS_A_CHIP --shares DIR --threads THREADS "
           "--split (chip | STRIPES_A_CHANNEL) --hash (files | none) --verify (mark | full | SAMPLES)\n"
        << "       " << program
        << " dsv41-prefill-make --device --loaded PLACES --shares DIR --homes CHIP,... --heat (none | TABLE) "
           "--q-pace NS --lock FILE [--state STATE_DIR] NONCE ARRIVE SECRET_FILE LIMITS_FILE COUNT (a prompt's ids "
           "on standard input, a turn's past the state's with --state; alone, its own usage)\n"
        << "       " << program << " dsv41-index-bench --device [--chip N]\n"
        << "       " << program << " dsv41-kth-bench --device [--chip N]\n"
        << "       " << program << " dsv41-mhc-bench --device [--chip N]\n"
        << "       " << program << " dsv41-tile-test --device [--float | --dots]\n"
        << "       " << program
        << " dsv41-sfpu-gap --device [--chip N] --producers MASK --readers MASK --gaps MASK --fillers MASK "
           "--issues MASK --load MASK --launches N --passes N --worker N --workers N\n"
        << "       " << program << " dsv41-head-bench --device [--chip N] | --test\n"
        << "       " << program << " dsv41-sample-bench --device [--chip N]\n"
        << "       " << program << " dsv41-moe-bench --device [--chips N] [--team N] [--flight N] [--passes N] "
        << "[--busy N] [--dealt K]\n"
        << "       " << program << " dsv41-step-bench --device [--chips N] [--users N] [--layers N] [--flight N] "
        << "[--boost N] [--pace PERCENT] [--stagger PERCENT] [--long-user CONTEXT] [--users-context CONTEXT] "
        << "[--index-every N] "
        << "[--first-index L] [--sources S] [--compare-every N] [--run-users N] [--run-chips N] [--stream BITS] "
        << "[--wave-rows ROWS] [--homes N] [--picks FILE "
        << "--picks-slots S [--picks-step N] [--picks-advance N]] [--hold-row PASS:MS] [--route-stride S] "
        << "[--shares DIR --shares-layer L "
        << "[--shares-sections S | --loaded PLACES | --loaded-slots PLACES]] "
        << "[--engram PASS] [--engram2 PASS] [--engram-check MODULE] [--user-rows R] [--deal-steps D] [--idle-chips N] "
           "[--turn-blocks N] [--turn-ids N] "
           "[--quiet-pairs K] "
           "[--carry-reach P --carry-context C [--kept-pages P]] "
        << "[--start [--end [--rings [--draft]] [--step-layers N] [--head [--head-table T] [--head-refill] "
           "[--head-bfp8] "
        << "[--head-alone M] [--steps S [--steps-odd-plain | --steps-draft [--draft-dump DUMP "
           "[--rings-state FILE]]] [--steps-end FILE [--steps-rows FILE] [--steps-end-held N] [--steps-free "
           "[--steps-hold N | --steps-cut N[,N...]]]] "
           "[--launch-lays N] [--route-counts LAYS] [--poison [zero:][farm:]PART[,[farm:]PART...]] "
           "[--steps-carry "
           "[--carry-fresh CHIP,USER,CONTEXT]] "
           "[--steps-delta DIR,KEPT,ENTRIES,KEYS] "
           "[--control N]] "
           "[--state-stages] "
           "[--finish-aims] [--head-filters K,P[,T]]]] "
        << "[--routes [--expert-places TABLE [--expert-places-any-rows]]] [--state STATE_DIR "
        << "[--state-temperature T --state-seed N] [--text STATE_DIR] | --states FILE [--text STATE_DIR]]] "
        << "[--arrive-listen 127.0.0.1:PORT --arrive-secret FILE --arrive-limits FILE "
        << "[--arrive-waiting NONCE[,NONCE...]] [--arrive-images]] "
        << "[--state-limit K --state-stop TOKEN [--state-entry N]] "
        << "[--state-ban TOKEN] [--state-force TOKEN] [--state-near GAP] [--head-edits] [--state-forced N] "
        << "[--state-poison MASK] "
        << "[--user-forced N] "
        << "[--latch-limit K --latch-temperature T --latch-seed S [--latch-step N | --latch-seat]] "
        << "[--draft-dump DUMP [--draft-device-dump DUMP] [--draft-other-gate] [--expert-places TABLE]] "
        << "[--alike-keys] [--clustered-keys] [--tied-keys N] [--pool-room N] [--collect-room N] "
        << "[--emit-room N]\n"
        << "       " << program << " dsv41-step-bench --test\n"
        << "       " << program << " dsv41-engram-bench --device [--refill]\n"
        << "       " << program << " dsv41-route-bench --device --users N [--waves N] [--row-bytes N]\n"
        << "       " << program
        << " dsv41-serve --fake --listen ADDR:PORT ... (plain HTTP: a terminator stands in front of it for "
           "anything but loopback; alone, its own usage)\n"
        << "       " << program
        << " dsv41-front --table FILE (the serving front before decode servers; alone, its own usage)\n"
        << "       " << program
        << " dsv41-kv-serve --listen HOST:PORT --secret FILE --bytes N (standalone CPU KV cache server; alone, its "
           "own usage)\n"
        << "       " << program << " dsv41-image-check DIR (host: images against the release's; alone, its own usage)\n"
        << "       " << program
        << " dsv41-tower-bench WEIGHTS THREADS CPUS KERNELS RUNS REFERENCE... (host: the image tower; alone, its "
           "own usage)\n"
        << "       " << program
        << " dsv41-tower-serve --listen 127.0.0.1:PORT ... (host: the image tower for the front; alone, its own "
           "usage)\n"
        << "       " << program
        << " dsv41-tower-ask 127.0.0.1:PORT TIMES FILE... (host: image files asked of that server; alone, its own "
           "usage)\n"
        << "       " << program << " dsv41-row (--test | CHECKPOINT DUMP.safetensors LAYER [SHARES_DIR])\n"
        << "       " << program << " dsv41-row --hc-dots CHECKPOINT DUMP.safetensors LAYER\n"
        << "       " << program << " dsv41-state (--test | STATE_DIR)\n"
        << "       " << program
        << " dsv41-state-send STATE_DIR --to 127.0.0.1:PORT --nonce N --secret FILE --limits FILE\n"
        << "       " << program
        << " dsv41-state-arrive --listen 127.0.0.1:PORT --secret FILE --limits FILE --nonces N[,N...]\n"
        << "       " << program << " npf-serve --device|--fake|--test ... (the pipeline's server; its own usage)\n"
        << "       " << program << " npf-ask --to 127.0.0.1:PORT ... (its client and a front's maker; its own usage)\n"
        << "                    [--keep DIR]\n"
        << "       " << program
        << " dsv41-march (--test | STATE_DIR SHARES_DIR (--alone | --chain) [--hc-dots-fpu PLANES "
        << "[--site-squares]])\n"
        << "       " << program
        << " dsv41-draft-row (--test | SHARES_DIR DUMP.safetensors STEP (--alone | --chain) [--other-gate] |\n"
        << "                 SHARES_DIR --stream STREAM.safetensors ROWS OUT.f32)\n"
        << "       " << program << " dsv41-load (--test | --dry --team MEMBERS --users USERS_A_CHIP [--shares DIR])\n"
        << "       " << program << " dsv41-load --device (--write | --verify) --chip CHIP --team MEMBERS\n"
        << "                 --users USERS_A_CHIP --shares DIR --layer LAYER\n"
        << "       " << program << " dsv41-load --device (--write-tables | --verify-tables) --chip CHIP\n"
        << "                 --team MEMBERS --users USERS_A_CHIP --shares DIR\n"
        << "       " << program << " dsv41-load (--tables CHECKPOINT DIR LAYER | --embedding CHECKPOINT DIR |\n"
        << "                 --rope DIR | --engram-bucket CHECKPOINT DIR MODULE LOOKUP THREADS |\n"
        << "                 --engram-rows DIR STATE_DIR MODULE LOOKUP | --engram-map TOKEN_MAP DIR)\n"
        << "       " << program
        << " pump-bench --device [--rows N] [--slots N] [--row-bytes N] [--line N] [--ring N] [--users N | "
           "--combine N | --block-a2a N | --block-grid N] [--ag8 N [--group ROWS --gap NS]]\n"
        << "       " << program << " owner-bench --device [--chip N]\n"
        << "       " << program << " owner-combine-bench --device [--chip N]\n"
        << "       " << program << " qkv-bench --device [--chip N]\n"
        << "       " << program << " o-bench --device [--chip N]\n"
        << "       " << program << " head-bench --device [--chip N]\n"
        << "       " << program << " compose-bench --device [--chip N] [--users N] [--context N]\n"
        << "       " << program << " rs8-bench --device [--waves N]\n"
        << "       " << program << " route-bench --device [--waves N] [--hot CHIP]\n"
        << "       " << program << " block-bench --device\n"
        << "       " << program
        << " layer-bench --device [--groups N] [--blocks N] [--trace dispatch|combine|moe] [--layers N] "
           "[--attention full|alternating] [--head [--embed [--steps N]]] [--hot E]\n"
        << "       " << program
        << " ep32-generate --device -m MODEL --ttq MODEL.ttq -p PROMPT... [--groups N] [--blocks N] "
           "[--layers N] [--steps N] [--check-steps N] [--cpu-users N]\n"
        << "       " << program << " ep32-l1-map [--waves]\n"
        << "       " << program << " dispatch-bench --device [--groups N] [--blocks N]\n"
        << "       " << program << " combine-bench --device\n"
        << "       " << program << " sized-dispatch-bench --device\n"
        << "       " << program
        << " sized-dispatch-moe-bench --device [--groups N] [--blocks N] [--hot E] [--waves N]\n"
        << " routed-dispatch-moe-bench --device [--groups N] [--blocks N] [--hot E] [--waves N]\n"
        << "       " << program
        << " wave-layer-bench --device --waves N [--groups N] [--blocks N] [--qkv [--layers N] [--steps N]] "
           "[--timeline CHIP]\n"
        << "       " << program << " token-pack-bench --device [--chip N]\n"
        << "       " << program << " moe-combine-bench --device [--groups N] [--blocks N]\n"
        << "       " << program << " routed-moe-combine-bench --device [--groups N] [--blocks N]\n"
        << "       " << program
        << " moe-layer-bench --device [--groups N] [--blocks N] [--trace dispatch|combine|moe] [--repeats N]\n"
        << "       " << program << " routed-moe-layer-bench --device [--groups N] [--blocks N] [--repeats N]\n"
        << "       " << program
        << " attn-bench --device [--positions N]... [--users N] [--context N] [--mixed] [--window]\n"
        << "       " << program
        << " overlap-bench --device [--tokens N] [--repeats N] [--bytes N] [--iterations N] [--slot N]\n"
        << "--tiles 1|8|32: 32 selects four chips; required for 120b, optional for 20b.\n"
        << "--profile: report device stage cycles and host timings with --sim or --device.\n"
        << "--dsl: run (or check) the DSL firmware's kernels instead of the BRISC firmware.\n";
}

void print_value(const GgufFile &file, std::string_view key, const GgufValue &value) {
    if (value.type == GgufType::string) {
        constexpr size_t limit = 100;
        std::cout << std::quoted(std::string(value.text.substr(0, limit)));
        if (value.text.size() > limit) {
            std::cout << "...";
        }
    } else if (value.type == GgufType::array) {
        std::cout << gguf_type_name(value.element_type) << '[' << value.count << ']';
    } else if (value.type == GgufType::boolean) {
        std::cout << (file.boolean(key) ? "true" : "false");
    } else if (value.type == GgufType::f32 || value.type == GgufType::f64) {
        std::cout << file.number(key);
    } else {
        std::cout << file.integer(key);
    }
}

void print_info(const GgufFile &file) {
    std::cout << "GGUF version " << file.version() << ", " << file.keys().size() << " metadata keys, "
              << file.tensors().size() << " tensors\n";
    for (const std::string_view key : file.keys()) {
        std::cout << "  " << key << " = ";
        print_value(file, key, *file.find(key));
        std::cout << '\n';
    }
    std::cout << "tensor data offset: " << file.data_offset() << "\n";
    for (const GgufTensor &tensor : file.tensors()) {
        std::cout << "  " << tensor.name << " [";
        for (size_t d = 0; d < tensor.shape.size(); ++d) {
            if (d) {
                std::cout << " x ";
            }
            std::cout << tensor.shape[d];
        }
        std::cout << "] " << tensor_type_name(tensor.type) << " offset " << tensor.offset << '\n';
    }
}

double elapsed_seconds(std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

bool parse_size(const std::string &text, size_t *output) {
    try {
        size_t used = 0;
        const unsigned long long parsed = std::stoull(text, &used);
        if (used != text.size() || parsed > std::numeric_limits<size_t>::max()) {
            return false;
        }
        *output = size_t(parsed);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

// A real number written whole in `text`.
static bool parse_real(const std::string &text, double *output) {
    try {
        size_t used = 0;
        const double parsed = std::stod(text, &used);
        if (used != text.size()) {
            return false;
        }
        *output = parsed;
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

// A comma list of one or more sizes.
bool parse_sizes(const std::string &text, std::vector<size_t> *output) {
    std::stringstream list(text);
    for (std::string item; std::getline(list, item, ',');) {
        size_t value = 0;
        if (!parse_size(item, &value)) {
            return false;
        }
        output->push_back(value);
    }
    return !output->empty() && text.back() != ',';
}

// tt-lab dsl-check (--sim LIBTTSIM | --device) [--tiles 1|8]
int dsl_check_main(int argc, char **argv) {
    std::optional<TtFirmwareBackend> backend;
    const char *sim_path = nullptr;
    size_t shard_count = 1;
    for (int i = 2; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--sim" && i + 1 < argc && !backend) {
            backend = TtFirmwareBackend::sim;
            sim_path = argv[++i];
        } else if (argument == "--device" && !backend) {
            backend = TtFirmwareBackend::silicon;
        } else if (argument == "--tiles" && i + 1 < argc && parse_size(argv[i + 1], &shard_count)) {
            ++i;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!backend) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsl_check(*backend, sim_path, TtMeshConfig{shard_count});
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab eth-scan --device, eth-bench --device [--bytes N]...,
// eth-a2a --device [--block] [--bytes N]... [--slot N] [--iterations N], eth-a2a --device [--block] --xfer [--bytes
// N]...
// [--slot N] [--runs N], eth-ag --device [--block] [--xfer] [--bytes N]... [--slot N] [--runs N] [--waves N]
int eth_main(int argc, char **argv) {
    const bool bench = std::string(argv[1]) == "eth-bench";
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    const bool a2a = std::string(argv[1]) == "eth-a2a", ag = std::string(argv[1]) == "eth-ag";
    std::vector<uint32_t> sizes;
    size_t slot = 0, iterations = 0, runs = 0, waves = 1, sets = 1;
    bool block = false, xfer = false;
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        size_t value = 0;
        if (argument == "--block" && (ag || a2a)) {
            block = true;
            continue;
        }
        if (argument == "--xfer" && (ag || a2a)) {
            xfer = true;
            continue;
        }
        if ((!bench && !a2a && !ag) || i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (argument == "--bytes") {
            sizes.push_back(uint32_t(value));
        } else if (argument == "--slot" && (a2a || ag)) {
            slot = value;
        } else if (argument == "--iterations" && a2a) {
            iterations = value;
        } else if (argument == "--runs" && (ag || a2a) && value > 0) {
            runs = value;
        } else if (argument == "--waves" && (ag || a2a) && value > 0) {
            waves = value;
        } else if (argument == "--sets" && (ag || a2a) && value > 0) {
            sets = value;
        } else {
            usage(argv[0]);
            return 2;
        }
        ++i;
    }
    // The transfer engine runs one shot per run; the all-to-all firmware streams iterations.
    if ((a2a && xfer && iterations) || (a2a && !xfer && runs) || ((waves > 1 || sets > 1) && !xfer)) {
        usage(argv[0]);
        return 2;
    }
    slot = slot ? slot : ag || xfer ? 4112 : 32784;
    runs = runs ? runs : 10;
    if (sizes.empty()) {
        sizes = a2a  ? std::vector<uint32_t>{4096, 16384, 65536}
                : ag ? std::vector<uint32_t>{23040, 32768}
                     : std::vector<uint32_t>{1024, 4096, 8192, 16384};
    }
    try {
        if (ag) {
            run_eth_ag_bench(block, xfer, sizes, uint32_t(slot), uint32_t(runs), uint32_t(waves), uint32_t(sets));
        } else if (a2a && xfer) {
            run_eth_xfer_a2a_bench(block, sizes, uint32_t(slot), uint32_t(runs), uint32_t(waves), uint32_t(sets));
        } else if (a2a) {
            run_eth_a2a_bench(block, sizes, uint32_t(slot), uint32_t(iterations));
        } else if (bench) {
            run_eth_link_bench(sizes);
        } else {
            run_eth_scan();
        }
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab mcast-stress --device [--seconds N] [--runs N] [--casters MASK] [--bytes N] [--packet N] [--readers N]
//                     [--reader-noc N] [--piece N] [--writers N] [--write-bytes N] [--write-piece N] [--write-noc N]
//                     [--acked 0|1] [--pollers N] [--poll-noc N] [--no-reserve] [--no-loopback] [--no-flag] [--no-link]
int mcast_stress_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    TtMcastStressOptions o;
    const std::map<std::string, uint32_t TtMcastStressOptions::*> values = {
        {"--seconds", &TtMcastStressOptions::seconds},
        {"--runs", &TtMcastStressOptions::runs},
        {"--casters", &TtMcastStressOptions::casters},
        {"--bytes", &TtMcastStressOptions::bytes},
        {"--packet", &TtMcastStressOptions::packet},
        {"--readers", &TtMcastStressOptions::readers},
        {"--reader-noc", &TtMcastStressOptions::reader_noc},
        {"--piece", &TtMcastStressOptions::piece},
        {"--writers", &TtMcastStressOptions::writers},
        {"--write-bytes", &TtMcastStressOptions::write_bytes},
        {"--write-piece", &TtMcastStressOptions::write_piece},
        {"--write-noc", &TtMcastStressOptions::write_noc},
        {"--acked", &TtMcastStressOptions::acked},
        {"--pollers", &TtMcastStressOptions::pollers},
        {"--poll-noc", &TtMcastStressOptions::poll_noc}};
    const std::map<std::string, uint32_t> clears = {{"--no-reserve", TT_MCAST_STRESS_RESERVE},
                                                    {"--no-loopback", TT_MCAST_STRESS_LOOPBACK},
                                                    {"--no-flag", TT_MCAST_STRESS_FLAG},
                                                    {"--no-link", TT_MCAST_STRESS_LINKED}};
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        size_t value = 0;
        if (clears.count(argument)) {
            o.flags &= ~clears.at(argument);
        } else if (values.count(argument) && i + 1 < argc && parse_size(argv[i + 1], &value) && value <= UINT32_MAX) {
            o.*values.at(argument) = uint32_t(value);
            ++i;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_mcast_stress_bench(o);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dram-bench --device [--readers N]... [--piece N]... [--depth N] [--interleave]
int dram_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::vector<uint32_t> readers, pieces;
    size_t depth = 4;
    bool interleave = false;
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--interleave") {
            interleave = true;
            continue;
        }
        size_t value = 0;
        if (i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (argument == "--readers") {
            readers.push_back(uint32_t(value));
        } else if (argument == "--piece") {
            pieces.push_back(uint32_t(value));
        } else if (argument == "--depth") {
            depth = value;
        } else {
            usage(argv[0]);
            return 2;
        }
        ++i;
    }
    if (readers.empty()) {
        readers = {2, 4, 8, 15};
    }
    if (pieces.empty()) {
        pieces = {16384};
    }
    try {
        run_dram_bench(readers, pieces, uint32_t(depth), interleave);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab host-read-bench --device [--readers N] [--piece N] [--depth N] [--mb N] [--shared]
int host_read_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t readers = 8, piece = 16384, depth = 4, mb = 256;
    bool shared = false;
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--shared") {
            shared = true;
            continue;
        }
        size_t value = 0;
        if (i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (argument == "--readers") {
            readers = value;
        } else if (argument == "--piece") {
            piece = value;
        } else if (argument == "--depth") {
            depth = value;
        } else if (argument == "--mb") {
            mb = value;
        } else {
            usage(argv[0]);
            return 2;
        }
        ++i;
    }
    try {
        run_host_read_bench(uint32_t(readers), uint32_t(piece), uint32_t(depth), uint32_t(mb), shared);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-sum-bench --device [--chip N] [--tiles N] [--rows N]
int npf_sum_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chip = 0, tiles = 0, rows = 256;
    for (int i = 3; i < argc; i += 2) {
        const std::string argument = argv[i];
        size_t *value = argument == "--chip"    ? &chip
                        : argument == "--tiles" ? &tiles
                        : argument == "--rows"  ? &rows
                                                : nullptr;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_npf_sum_bench(chip, uint32_t(tiles), uint32_t(rows));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-real-ffn-bench --device --shares DIR [--layer N] [--chip N] [--rows N]
// tt-lab npf-real-layer-bench --device --shares DIR [--layer N] [--chip N] [--rows N]
// The second with the layer's attention (`attends`).
int npf_real_main(int argc, char **argv, bool attends) {
    if (argc < 5 || std::string(argv[2]) != "--device" || std::string(argv[3]) != "--shares") {
        usage(argv[0]);
        return 2;
    }
    size_t layer = 0, chip = 0, rows = 4096;
    for (int i = 5; i < argc; i += 2) {
        const std::string argument = argv[i];
        size_t *value = argument == "--layer"  ? &layer
                        : argument == "--chip" ? &chip
                        : argument == "--rows" ? &rows
                                               : nullptr;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_npf_real_layer_bench(chip, argv[4], uint32_t(layer), uint32_t(rows), 3u, attends);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-tables-bench --device [--chips N]
int npf_tables_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chips = 2;
    for (int i = 3; i < argc; i += 2) {
        if (std::string(argv[i]) != "--chips" || i + 1 >= argc || !parse_size(argv[i + 1], &chips)) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_npf_tables_bench(chips);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-compose-bench --device [--layers N] [--repeat N] [--long N] [--gap MS]
// The first --layers layers and the cache layer: the prompts' caches under several compositions of the passes, or
// with --repeat under the first of them that many times again, or with --long under two compositions of that many
// posted passes, more than the chips hold between them, with --gap the second's four at a time with that many
// milliseconds between.
int npf_compose_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t layers = 5, repeats = 0, long_passes = 0, gap_ms = 0;
    for (int i = 3; i < argc; i += 2) {
        const std::string argument = argv[i];
        size_t *value = argument == "--layers"   ? &layers
                        : argument == "--repeat" ? &repeats
                        : argument == "--long"   ? &long_passes
                        : argument == "--gap"    ? &gap_ms
                                                 : nullptr;
        if (value == nullptr || i + 1 >= argc || !parse_size(argv[i + 1], value)) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_npf_compose_bench(layers, repeats, long_passes, gap_ms);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-agentx-bench --device [--users N] [--context N] [--tail N] [--rows N] [--host-lines N] [--host-way W]
// [--gap-every N] [--gap-ms MS] [--shares DIR]
// The whole pipeline at AgentX's shape: --users prompts together to --context tokens and --tail more, in passes
// of --rows rows. With --host-lines the host also reaches every layer chip's DRAM that many times a pass, as a
// session store's tables do: by --host-way 0 a line's write, 1 the endpoint's ask alone, 2 a line's read alone.
// With --gap-every the host posts nothing for --gap-ms after every that many passes: the chips run out of passes
// and take them up again. With --shares the layers' weights are the release's.
int npf_agentx_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t users = 64, context = 95104, tail = 1536, rows = 8192, host_lines = 0, host_way = 0, gap_every = 0;
    size_t gap_ms = 0;
    std::string shares;
    for (int i = 3; i < argc; i += 2) {
        const std::string argument = argv[i];
        if (argument == "--shares" && i + 1 < argc) {
            shares = argv[i + 1];
            continue;
        }
        size_t *value = argument == "--users"        ? &users
                        : argument == "--context"    ? &context
                        : argument == "--tail"       ? &tail
                        : argument == "--rows"       ? &rows
                        : argument == "--host-lines" ? &host_lines
                        : argument == "--host-way"   ? &host_way
                        : argument == "--gap-every"  ? &gap_every
                        : argument == "--gap-ms"     ? &gap_ms
                                                     : nullptr;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_npf_agentx_bench(uint32_t(users), uint32_t(context), uint32_t(tail), uint32_t(rows), uint32_t(host_lines),
                             uint32_t(host_way), uint32_t(gap_every), uint32_t(gap_ms), shares);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-pipe-bench --device [--layers N] [--tail 0|1] [--rows N] [--passes N] [--shares DIR] [--prompts N]
// [--wkv N] [--wkv-chain N] [--source-core N] [--scan N] [--scan-chip N] [--stream N] [--behind 0..4]
// [--wkv-lanes N]
// The model's first --layers layers a chip each and, with --tail 1, layer 20's kind on the chip after them; a pass
// is --prompts prompts' equal shares, and the next four are the tiles of Engram's wkv stage and of one of its
// chains, and of a source's core and scan; with --scan-chip N the sources scan on chips off the path, up to N scan
// tiles a source, and with 0 on their own chips (these six the bench's weights only).
int npf_pipe_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t layers = 4, rows = 4096, passes = 4, tail = 0, prompts = 2, wkv = 16, wkv_chain = 8, source_core = 16,
           scan = 16, scan_chip = 128, stream = 0, behind = 0, wkv_lanes = 1;
    std::string shares;
    for (int i = 3; i < argc; i += 2) {
        const std::string argument = argv[i];
        if (argument == "--shares" && i + 1 < argc) {
            shares = argv[i + 1];
            continue;
        }
        size_t *value = argument == "--layers"        ? &layers
                        : argument == "--tail"        ? &tail
                        : argument == "--rows"        ? &rows
                        : argument == "--passes"      ? &passes
                        : argument == "--prompts"     ? &prompts
                        : argument == "--wkv"         ? &wkv
                        : argument == "--wkv-chain"   ? &wkv_chain
                        : argument == "--source-core" ? &source_core
                        : argument == "--scan"        ? &scan
                        : argument == "--scan-chip"   ? &scan_chip
                        : argument == "--stream"      ? &stream
                        : argument == "--behind"      ? &behind
                        : argument == "--wkv-lanes"   ? &wkv_lanes
                                                      : nullptr;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        if (!stream && wkv_lanes != 1u) {
            throw std::runtime_error("npf-pipe-bench: --wkv-lanes goes with --stream");
        }
        if (stream) {
            set_npf_streams(uint32_t(rows), uint32_t(stream), uint32_t(behind), uint32_t(wkv_lanes));
        }
        run_npf_pipe_bench(uint32_t(layers), tail != 0u, uint32_t(rows), uint32_t(passes), shares, uint32_t(prompts),
                           uint32_t(wkv), uint32_t(wkv_chain), uint32_t(source_core), uint32_t(scan),
                           uint32_t(scan_chip));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-ffn-bench --device [--chip N] [--rows N] [--passes N] [--sites N] [--mixes N]
// tt-lab npf-layer-bench --device [--chip N] [--rows N] [--passes N] [--sites N] [--mixes N] [--q N] [--core N]
//     [--oa N] [--ob N] [--chain N] [--selected 0|1] [--prompts N] [--source 0|1] [--scan N] [--tokens 0|1] [--wkv N]
//     [--inplace 0|1] [--parts N]
// The second with the attention's tiles (`attends`), a stage of them in chains of --chain, a reuse layer's with
// --selected 1, a pass --prompts prompts' rows, and with --source 1 the reuse layer one that compresses its own
// entries, and with --tokens 1 the window layer layer 0, its rows in by token id. With --wkv N the chip also runs
// Engram's add for the layer after it, N wkv tiles and a site's tiles again. With --inplace 1 a reuse layer's tiles
// are all program tiles under a pacer tile, a pass a lap: --q, --core, --sites and --mixes are then those stages'
// tiles of them, and wo_a and wo_b are in parts; with --parts N so are the units, N up parts a unit.
int npf_layer_main(int argc, char **argv, bool attends) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chip = 0, rows = 4096, passes = 4, sites = 10, mixes = 2, chain = 2, selected = 0, prompts = 2, source = 0;
    size_t tokens = 0, scan = 0, wkv = 0, inplace = 0, parts = 0;
    size_t attention[4] = {attends ? 4u : 0u, attends ? 2u : 0u, attends ? 2u : 0u, attends ? 2u : 0u};
    const char *const stages[4] = {"--q", "--core", "--oa", "--ob"};
    for (int i = 3; i < argc; i += 2) {
        const std::string argument = argv[i];
        size_t *value = argument == "--chip"     ? &chip
                        : argument == "--rows"   ? &rows
                        : argument == "--passes" ? &passes
                        : argument == "--sites"  ? &sites
                        : argument == "--mixes"  ? &mixes
                                                 : nullptr;
        for (size_t stage = 0; attends && stage < 4u; ++stage) {
            value = argument == stages[stage] ? &attention[stage] : value;
        }
        value = attends && argument == "--chain" ? &chain : value;
        value = attends && argument == "--selected" ? &selected : value;
        value = attends && argument == "--prompts" ? &prompts : value;
        value = attends && argument == "--source" ? &source : value;
        value = attends && argument == "--tokens" ? &tokens : value;
        value = attends && argument == "--scan" ? &scan : value;
        value = attends && argument == "--wkv" ? &wkv : value;
        value = attends && argument == "--inplace" ? &inplace : value;
        value = attends && argument == "--parts" ? &parts : value;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_npf_layer_bench(
            chip, uint32_t(rows), uint32_t(passes), uint32_t(sites), uint32_t(mixes),
            {uint32_t(attention[0]), uint32_t(attention[1]), uint32_t(attention[2]), uint32_t(attention[3])},
            uint32_t(chain), selected != 0, uint32_t(prompts), source != 0, uint32_t(scan), tokens != 0, uint32_t(wkv),
            inplace != 0, uint32_t(parts));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-stage-bench --device [--chip N] [--rows N] [--passes N] [--chain N] [--drop] [--planned]
int npf_stage_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chip = 0, rows = 8192, passes = 8, chain = 8;
    bool drop = false, planned = false;
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--drop" || argument == "--planned") {
            (argument == "--drop" ? drop : planned) = true;
            continue;
        }
        size_t *value = argument == "--chip"     ? &chip
                        : argument == "--rows"   ? &rows
                        : argument == "--passes" ? &passes
                        : argument == "--chain"  ? &chain
                                                 : nullptr;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        ++i;
    }
    try {
        run_npf_stage_bench(chip, uint32_t(rows), uint32_t(passes), uint32_t(chain), drop, planned);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-cast-bench --device [--rows N] [--senders N]
int npf_cast_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t rows = 256, senders = 4;
    for (int i = 3; i < argc; i += 2) {
        const std::string argument = argv[i];
        size_t *value = argument == "--rows" ? &rows : argument == "--senders" ? &senders : nullptr;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_npf_cast_bench(uint32_t(rows), uint32_t(senders));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab npf-inplace-bench --device [--chips N] [--homes N] [--rows N] [--passes N] [--sites N] [--mixes N] [--q N]
// [--core N] [--casts N] [--parts N] [--expert-parts N] [--request 0|1] [--layers N --laid M] [--shares DIR --first N
// [--as-reuse 1] [--ids FILE] [--heat TABLE --at-once N [--copy-slots N]]] [--rounds N] [--at-once N] [--odd-noc1 1]
// [--check-laid 1|2] [--pairs-cut N] [--end POSITIONS] [--pack HOMES:REQUEST:END[:HELD_DIR[:HELD_END]],...]
// --homes of the chips have rows (all of them with 0), the others run only units. With --parts N the units are in
// parts, N up parts a unit, and whole with 0; --expert-parts is the chips' without rows. With --request 1 the
// homes' rows are one request's, a lap a chunk of it; with 0 each home's are prompts of its own. With --layers N a
// chunk of the request is N laps, its layers in turn, and --passes whole chunks; --laid M, which --layers takes,
// is the layers whose weights the chips hold, N or more: on --shares those past the chunk's are the model's next,
// laid by the heat with no copy slot and run by no lap. With --shares the chunk's layers
// are the model's from --first on, on the release's weights from the share files in DIR, reuse layers or with
// --as-reuse 1 any of the encoder's run as reuse layers; a run from layer 0 takes its rows by token id, the
// request's ids the first request's of the ids file FILE (tt-lab npf-ids), or with none a draw; with --image-spans
// SPANS that request's image words take their rows of the file of its images' spans (the bytes behind a prompt's
// ids on its wire), each a host row of its chunk; with --heat TABLE a
// layer's experts lie over the chips by its heat, the hottest on several chips. With --rounds N the run goes round its
// passes N times. With --at-once N a chip streams N chains' banks at once at the most in its expert stage, the shared
// expert's among them; 0 holds none, and --heat asks for one or the other by name. --copy-slots N (1 without it and
// at the most) is the copies a chip holds by heat past its 12 experts; with --copies FILE those slots hold the file's
// copies instead, a line a copy (layer, chip, expert, share of the expert's rows), a plan from a request's counts.
// With --cast-copies PIECES the host lays none of the file's copies and no table has them: the device casts each
// from its expert's chip under the laps, a copy tile PIECES pieces a lap at the most, and the run checks them.
// With --spread PIECES --spread-later PIECES --spread-copies N --spread-in-all N (by heat, no copies' file) the
// host posts the chunks one at a time, plans each layer's copies from its lap's census, N new ones a layer at the
// most and the second N a layer over the request, the device casts
// them at the first budget in the request's first chunk and the second after it, and a layer's table set turns to
// the copies that have landed. --spread-request CHUNKS: the run's chunks are requests of CHUNKS one after another,
// each from tables that name no copy and with every copy slot free. --spread-adverse SEED also turns layers at laps
// and after waits drawn from SEED, between their tables of the landed copies and tables that name none.
// --check-slots 1 reads back every expert slot of every chip after a run that cast copies, base and copy slots,
// and after a run with a copies' file and no cast the slots the host laid, the file's copies among them.
// --odd-noc1 1 is the reproducer of a chip's stop (a striped expert's odd banks over NoC 1: 5 runs of 6 lost a chip); a
// run with it may end in a reset.
// --check-laid 1 reads every chip's laid stores back after the run against what was laid (NpfInplaceRun's
// check_laid) and fails the run on a byte unlike; 2 reads every expert's slot of every laid layer back too.
// --pairs-cut N cuts a home's list of pairs for a chip every N pairs, where a lap cuts it every piece's 453: a
// test of the lists in parts on laps that would leave them whole.
// --end POSITIONS ends the request inside the run's last chunk, at a multiple of 4 (NpfInplaceRun's end): the
// chunk runs whole on the request's ids again past the end, and each layer's ring at the end is kept.
// --count-from ROW is a test of the rows that count (NpfInplaceRun's count_from): the last chunk's rows before ROW
// ask no expert, as its rows from the end on do not, and the run's checks hold them to a sum of zeros; not with
// --state-out or --posted.
// --posted MS (with --shares) makes the request as a server does: --passes are the request's laps, more chunks than
// the server's programs' table holds, each posted in turn to a run that goes round that table and waited for MS
// milliseconds at the most, and the last chunk is the one held to the proxies (npf_real_inplace_bench). A chunk's
// laps go in one post: not with --post-laps.
// --pack HOMES:REQUEST:END[:HELD_DIR[:HELD_END]],... (turn packing's test, with --shares --ids --request 1 and
// --passes the --layers') makes the run's one chunk the requests of the ids file named in turn, each over HOMES homes
// after the request before's, the file's request REQUEST to its end at END positions, inside its last home; two
// homes or more each, four requests at the most, every home one's. A request is from position 0, or with HELD_DIR a
// turn begun from the held state there (a --state-out's), or from its kept end at HELD_END, as --state-held and
// --held-end make one: its ids go on from the state's, its chunk is from that end's last multiple of 64 positions,
// and the state is laid onto its own homes alone before the run's start, by the host or with TT_LAB_LAY_PULL=1 by
// the chips' pullers from one stage that holds every turn's lists. Rows of two requests never share a home and a
// home holds its own request's lists alone: a cast to a home of another request is its marks alone, and a request's
// last home casts no entries. The run is not held to the proxies, which hold one request over the homes: each
// request's cache layer's lists (and a pulled turn's lists) are checked on its own homes, and with --state-out its
// state is written under DIR/pN (N its place in --pack) from its own homes, to hold with --state-against to the same
// request or turn run alone. With --upper-laps L --upper-run N --chunk-ms MS (--layers 40 --passes 40 --laid 40)
// each request's upper laps run over its own homes, the chunk being every request's last, and its state holds a ring
// of every layer they name: a turn's held state is then one of those rings too, a kept end's (HELD_END) refused as
// alone. No --end, --posted, --check-laid, --state-held, --state-lay, --image-spans, --post-laps or --count-from.
// --state-out DIR writes the request's state under DIR after the run as the chips hold it, a state's own bytes: the
// run is then one request from position 0 on its ids through the encoder's 20 layers, and the ids file holds the
// step's token past its positions. --state-from POSITION then reads the state again as a server does, the lists
// before POSITION and those from it on with the rings, and holds the two joined to the one read's state. Beside the
// state it writes the ends kept inside the request's last chunk: each layer's ring at every home's first position
// past the chunk's first, at or before the end, as the chips hold them.
// --state-lay STATE_DIR lays the held state under STATE_DIR (a --state-out's, with the rows kept beside it) onto the
// chips after the run as a turn begun from it finds it (the four sources' lists on every home, each layer's rows
// before the turn's start at the first home's carry of the table's chunk 0) and reads it back; no run starts from it.
// --state-held STATE_DIR makes the run a turn begun from the held state under STATE_DIR: the ids go on from the
// state's, the state is laid so once the chips are loaded, the run's chunks are from the state's end's last multiple
// of 64 positions (--passes are theirs, --end the new end), and the checks and --state-out are at those positions.
// With --held-end POSITION the turn begins from the state's kept end at POSITION, one of those written beside it:
// the ids go on from the state's first POSITION ids, and the state as it stood there is what is laid.
// --post-laps N --chunk-ms MS has the pacers wait for the host's posts as a server's do, and the bench posts every
// chunk of the run N of its laps at a time, each post waited for MS milliseconds at the most (NpfInplaceRun's
// post_laps): a test of posts that name their laps, the run's checks as without it.
// --upper-laps L --upper-run N --chunk-ms MS: the last L of a chunk's --layers are the upper layers' laps (the
// model's from 20 on), which only the request's last chunk's posts name, N of them (NpfInplaceRun's upper_laps); the
// run's checks hold the last lap named. With --posted the wait is its MS, with no --chunk-ms, and the request is
// the programs' table's chunks or fewer.
// tt-lab npf-inplace-bench --map LAYERS (host): a chip's map of a run in place with LAYERS layers' weights, by owner.
// tt-lab npf-inplace-bench --state-against REFERENCE DIR (host): a run's --state-out under DIR against the state
// under REFERENCE (a kept state of the same prompt), part by part; status 1 where a compared part differs.
// tt-lab npf-inplace-bench --mix-check SHARES LAYER (host): LAYER's FFN site's sums and mix by the in-place proxy
// against the row function's three forms of them on the share files under SHARES, the rows unlike counted.
// tt-lab npf-inplace-bench --host-state SHARES IDS END DIR --layers 20|40 --rows every|counted [--image-spans SPANS]
// (host): the state of
// the first END positions of the ids file IDS' first request as the in-place engine's proxies make it from the ids
// alone on the share files under SHARES, written under DIR: what a run's --state-out is held to with
// --state-against. 20 layers: the encoder's rings and the sources' lists; 40: every layer's ring. --rows counted
// runs the decoder's layers over the rows that count toward the state alone, every over the whole request. With
// --image-spans SPANS the request's image words take their rows of that file of its images' spans.
int npf_inplace_main(int argc, char **argv) {
    if (argc == 5 && std::string(argv[2]) == "--state-against") {
        try {
            return run_npf_inplace_state_against(argv[3], argv[4]) ? 0 : 1;
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
    }
    size_t mix_layer = 0;
    if (argc == 5 && std::string(argv[2]) == "--mix-check" && parse_size(argv[4], &mix_layer) && mix_layer < 64u) {
        try {
            run_npf_inplace_mix_check(argv[3], uint32_t(mix_layer));
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--host-state") {
        size_t host_end = 0, host_layers = 0;
        const bool pictured = argc == 13 && std::string(argv[11]) == "--image-spans";
        const std::string host_rows = argc == 11 || pictured ? argv[10] : "";
        if ((argc != 11 && !pictured) || !parse_size(argv[5], &host_end) || host_end > UINT32_MAX ||
            std::string(argv[7]) != "--layers" || !parse_size(argv[8], &host_layers) || host_layers > UINT32_MAX ||
            std::string(argv[9]) != "--rows" || (host_rows != "every" && host_rows != "counted")) {
            std::cerr << "error: npf-inplace-bench --host-state SHARES IDS END DIR --layers 20|40 --rows "
                         "every|counted [--image-spans SPANS]: every value but the spans' is required\n";
            return 2;
        }
        try {
            run_npf_inplace_host_state(argv[3], argv[4], uint32_t(host_end), argv[6], uint32_t(host_layers),
                                       host_rows == "counted", pictured ? argv[12] : "");
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    size_t map_layers = 0;
    if (argc == 4 && std::string(argv[2]) == "--map" && parse_size(argv[3], &map_layers) && map_layers <= 64u) {
        try {
            run_npf_inplace_map(uint32_t(map_layers));
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chips = 2, homes = 0, rows = 256, passes = 4, sites = 64, mixes = 2, q = 16, core = 64, casts = 4, parts = 2;
    size_t expert_parts = 2, request = 0, layers = 0, first = 0, as_reuse = 0, rounds = 1, at_once = SIZE_MAX,
           copy_slots = 1, odd_noc1 = 0, cast_copies = 0, spread = 0, spread_copies = 0, spread_adverse = 0,
           spread_later = 0, spread_in_all = 0, spread_request = 0, check_slots = 0, check_laid = 0, pairs_cut = 0,
           end = 0, state_from = 0, laid = 0, post_laps = 0, chunk_ms = 0, posted = 0, upper_laps = 0,
           upper_run = SIZE_MAX, count_from = 0, held_end = 0;
    std::string shares, heat, ids, copies, state_out, state_lay, state_held, image_spans, pack;
    for (int i = 3; i < argc; i += 2) {
        const std::string argument = argv[i];
        std::string *text = argument == "--shares"        ? &shares
                            : argument == "--pack"        ? &pack
                            : argument == "--heat"        ? &heat
                            : argument == "--ids"         ? &ids
                            : argument == "--copies"      ? &copies
                            : argument == "--state-out"   ? &state_out
                            : argument == "--state-lay"   ? &state_lay
                            : argument == "--state-held"  ? &state_held
                            : argument == "--image-spans" ? &image_spans
                                                          : nullptr;
        if (text && i + 1 < argc) {
            *text = argv[i + 1];
            continue;
        }
        size_t *value = argument == "--chips"    ? &chips
                        : argument == "--homes"  ? &homes
                        : argument == "--rows"   ? &rows
                        : argument == "--passes" ? &passes
                        : argument == "--sites"  ? &sites
                        : argument == "--mixes"  ? &mixes
                        : argument == "--q"      ? &q
                        : argument == "--core"   ? &core
                        : argument == "--casts"  ? &casts
                        : argument == "--parts"  ? &parts
                                                 : nullptr;
        value = argument == "--expert-parts" ? &expert_parts : value;
        value = argument == "--request" ? &request : value;
        value = argument == "--layers" ? &layers : value;
        value = argument == "--laid" ? &laid : value;
        value = argument == "--first" ? &first : value;
        value = argument == "--as-reuse" ? &as_reuse : value;
        value = argument == "--rounds" ? &rounds : value;
        value = argument == "--at-once" ? &at_once : value;
        value = argument == "--copy-slots" ? &copy_slots : value;
        value = argument == "--cast-copies" ? &cast_copies : value;
        value = argument == "--spread" ? &spread : value;
        value = argument == "--spread-copies" ? &spread_copies : value;
        value = argument == "--spread-later" ? &spread_later : value;
        value = argument == "--spread-in-all" ? &spread_in_all : value;
        value = argument == "--spread-request" ? &spread_request : value;
        value = argument == "--spread-adverse" ? &spread_adverse : value;
        value = argument == "--check-slots" ? &check_slots : value;
        value = argument == "--odd-noc1" ? &odd_noc1 : value;
        value = argument == "--check-laid" ? &check_laid : value;
        value = argument == "--pairs-cut" ? &pairs_cut : value;
        value = argument == "--end" ? &end : value;
        value = argument == "--count-from" ? &count_from : value;
        value = argument == "--state-from" ? &state_from : value;
        value = argument == "--post-laps" ? &post_laps : value;
        value = argument == "--upper-laps" ? &upper_laps : value;
        value = argument == "--upper-run" ? &upper_run : value;
        value = argument == "--chunk-ms" ? &chunk_ms : value;
        value = argument == "--posted" ? &posted : value;
        value = argument == "--held-end" ? &held_end : value;
        if (!value || i + 1 >= argc || !parse_size(argv[i + 1], value) || *value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    // --pack HOMES:REQUEST:END[:HELD_DIR[:HELD_END]],...: a packed chunk's requests in turn (NpfInplacePack).
    std::vector<NpfInplacePack> packs;
    for (size_t at = 0; !pack.empty() && at <= pack.size();) {
        const size_t comma = std::min(pack.find(',', at), pack.size());
        std::vector<std::string> fields;
        for (size_t from = at; from <= comma;) {
            const size_t colon = std::min(pack.find(':', from), comma);
            fields.push_back(pack.substr(from, colon - from));
            from = colon + 1u;
        }
        size_t homes_of = 0, request_of = 0, end_of = 0, held_end_of = 0;
        if (fields.size() < 3u || fields.size() > 5u || !parse_size(fields[0].c_str(), &homes_of) ||
            !parse_size(fields[1].c_str(), &request_of) || !parse_size(fields[2].c_str(), &end_of) ||
            (fields.size() > 3u && fields[3].empty()) ||
            (fields.size() == 5u && !parse_size(fields[4].c_str(), &held_end_of)) || homes_of > UINT32_MAX ||
            request_of > UINT32_MAX || end_of > UINT32_MAX || held_end_of > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        packs.push_back({uint32_t(homes_of), uint32_t(request_of), uint32_t(end_of),
                         fields.size() > 3u ? fields[3] : std::string(), uint32_t(held_end_of)});
        at = comma + 1u;
    }
    if (!packs.empty() && (request != 1u || shares.empty() || ids.empty() || end != 0u || posted != 0u ||
                           check_laid != 0u || !state_held.empty() || !state_lay.empty() || !image_spans.empty() ||
                           post_laps != 0u || count_from != 0u)) {
        usage(argv[0]);
        return 2;
    }
    if (request > 1u || (!heat.empty() && (shares.empty() || at_once == SIZE_MAX)) ||
        (count_from != 0u && (!state_out.empty() || posted != 0u)) || (state_from != 0u && state_out.empty()) ||
        check_laid > 2u || (post_laps != 0u || (upper_laps != 0u && posted == 0u)) != (chunk_ms != 0u) ||
        (upper_laps != 0u) != (upper_run != SIZE_MAX) || (posted != 0u && (shares.empty() || post_laps != 0u)) ||
        (!state_held.empty() && (shares.empty() || ids.empty() || posted != 0u)) ||
        (held_end != 0u && state_held.empty()) || (!image_spans.empty() && (shares.empty() || ids.empty()))) {
        usage(argv[0]);
        return 2;
    }
    try {
        NpfInplaceRun run;
        run.chips = uint32_t(chips);
        run.homes = uint32_t(homes ? homes : chips);
        run.rows = uint32_t(rows);
        run.passes = uint32_t(passes);
        run.sites = uint32_t(sites);
        run.mixers = uint32_t(mixes);
        run.q = uint32_t(q);
        run.core = uint32_t(core);
        run.casts = uint32_t(casts);
        run.unit_parts = uint32_t(parts);
        run.expert_parts = uint32_t(expert_parts);
        run.request = request == 1u;
        run.layers = uint32_t(layers);
        run.laid = uint32_t(laid);
        run.hold_laid = true;
        run.shares = shares;
        run.first = uint32_t(first);
        run.as_reuse = as_reuse != 0u;
        run.rounds = uint32_t(rounds);
        run.heat = heat;
        run.ids = ids;
        run.image_spans = image_spans;
        run.copies = copies;
        run.at_once = at_once == SIZE_MAX ? 0u : uint32_t(at_once);
        run.copy_slots = uint32_t(copy_slots);
        run.cast_copies = uint32_t(cast_copies);
        run.spread = uint32_t(spread);
        run.spread_copies = uint32_t(spread_copies);
        run.spread_later = uint32_t(spread_later);
        run.spread_in_all = uint32_t(spread_in_all);
        run.spread_request = uint32_t(spread_request);
        run.spread_adverse = uint32_t(spread_adverse);
        run.check_slots = check_slots != 0u;
        run.odd_noc1 = odd_noc1 != 0u;
        run.check_laid = check_laid != 0u;
        run.check_experts = check_laid == 2u;
        run.pairs_cut = uint32_t(pairs_cut);
        run.end = uint32_t(end);
        run.count_from = uint32_t(count_from);
        run.posted = posted != 0u;
        run.state_out = state_out;
        run.state_from = uint32_t(state_from);
        run.state_lay = state_lay;
        run.state_held = state_held;
        run.held_end = uint32_t(held_end);
        run.post_laps = uint32_t(post_laps);
        run.upper_laps = uint32_t(upper_laps);
        run.upper_run = upper_laps ? uint32_t(upper_run) : 0u;
        run.chunk_ms = uint32_t(posted ? posted : chunk_ms);
        run.pack = packs;
        run_npf_inplace_bench(run);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab expert-bench --device [--tokens N]... [--groups N] [--chip N] [--profile]
int expert_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::vector<uint32_t> tokens;
    uint32_t groups = 1;
    size_t chip = 0;
    bool profile = false;
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--profile") {
            profile = true;
            continue;
        }
        size_t value = 0;
        if (i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (argument == "--tokens") {
            tokens.push_back(uint32_t(value));
        } else if (argument == "--groups") {
            groups = uint32_t(value);
        } else if (argument == "--chip") {
            chip = value;
        } else {
            usage(argv[0]);
            return 2;
        }
        ++i;
    }
    if (tokens.empty()) {
        tokens = {1, 4, 8, 16};
    }
    try {
        run_ep32_expert_bench(tokens, groups, chip, profile);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab rs8-bench --device [--waves N]
int rs8_main(int argc, char **argv) {
    size_t waves = 1;
    const bool waves_given = argc == 5 && std::string(argv[3]) == "--waves" && parse_size(argv[4], &waves);
    if ((argc != 3 && !waves_given) || std::string(argv[2]) != "--device" || waves > UINT32_MAX) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_ep32_rs8_bench(uint32_t(waves));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab route-bench --device [--waves N] [--hot CHIP]
int route_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t waves = 1, hot = UINT32_MAX;
    for (int i = 3; i < argc; i += 2) {
        const std::string option = argv[i];
        const bool given = i + 1 < argc && (option == "--waves" ? parse_size(argv[i + 1], &waves)
                                            : option == "--hot" ? parse_size(argv[i + 1], &hot)
                                                                : false);
        if (!given || waves > UINT32_MAX || hot > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    try {
        run_ep32_route_bench(uint32_t(waves), uint32_t(hot));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab block-bench | combine-bench | sized-dispatch-bench --device
int grid_bench_main(int argc, char **argv, void (*run)()) {
    if (argc != 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    try {
        run();
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// The MoE grid benches' options from argv[3]: --groups N and --blocks N (1 unless given) and, with `trace`, --trace
// PHASE; with `alternating`, --attention full|alternating (sliding-window attention on even layers, as gpt-oss); with
// `head`, --head and --embed; with `steps`, --steps N; with `hot`, --hot E (every user's first choice expert E); with
// `timeline`, --timeline CHIP.
bool parse_moe_options(int argc, char **argv, Ep32MoeShape *shape, uint32_t *trace, uint32_t *repeats, uint32_t *layers,
                       uint32_t *steps, bool *alternating, bool *head, bool *embed, uint32_t *hot = nullptr,
                       uint32_t *waves = nullptr, bool *qkv = nullptr, uint32_t *timeline = nullptr) {
    *shape = {1u, 1u};
    for (int i = 3; i < argc; i += 2) {
        const std::string option = argv[i];
        if ((option == "--head" || option == "--embed") && head) {
            *(option == "--head" ? head : embed) = true;
            --i;
            continue;
        }
        if (option == "--qkv" && qkv) {
            *qkv = true;
            --i;
            continue;
        }
        size_t value = 0;
        if (i + 1 >= argc) {
            return false;
        }
        const std::string what = argv[i + 1];
        const bool number = parse_size(what, &value) && value <= UINT32_MAX;
        if (option == "--groups" && number) {
            shape->groups = uint32_t(value);
        } else if (option == "--blocks" && number) {
            shape->blocks = uint32_t(value);
        } else if (option == "--repeats" && repeats && number) {
            *repeats = uint32_t(value);
        } else if (option == "--layers" && layers && number) {
            *layers = uint32_t(value);
        } else if (option == "--steps" && steps && number) {
            *steps = uint32_t(value);
        } else if (option == "--hot" && hot && number) {
            *hot = uint32_t(value);
        } else if (option == "--waves" && waves && number) {
            *waves = uint32_t(value);
        } else if (option == "--timeline" && timeline && number) {
            *timeline = uint32_t(value);
        } else if (option == "--trace" && trace && (what == "dispatch" || what == "combine" || what == "moe")) {
            *trace = what == "dispatch" ? 0u : what == "combine" ? 1u : 2u;
        } else if (option == "--attention" && alternating && (what == "full" || what == "alternating")) {
            *alternating = what == "alternating";
        } else {
            return false;
        }
    }
    return true;
}

// tt-lab dispatch-bench | moe-combine-bench | routed-moe-combine-bench --device [--groups N] [--blocks N]
int moe_grid_bench_main(int argc, char **argv, void (*run)(const Ep32MoeShape &)) {
    Ep32MoeShape shape;
    if (argc < 3 || std::string(argv[2]) != "--device" ||
        !parse_moe_options(argc, argv, &shape, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run(shape);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab sized-dispatch-moe-bench | routed-dispatch-moe-bench --device [--groups N] [--blocks N] [--hot E] [--waves N]
int sized_dispatch_moe_main(int argc, char **argv, bool routed) {
    Ep32MoeShape shape;
    uint32_t hot = TT_EP32_NO_EXPERT, waves = 1u;
    if (argc < 3 || std::string(argv[2]) != "--device" ||
        !parse_moe_options(argc, argv, &shape, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &hot,
                           &waves)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_ep32_sized_dispatch_moe_bench(shape, hot, waves, routed);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab wave-layer-bench --device --waves N [--groups N] [--blocks N] [--qkv [--layers N] [--steps N]]
//                         [--timeline CHIP]
int wave_layer_main(int argc, char **argv) {
    Ep32MoeShape shape;
    uint32_t waves = 0u, layers = 1u, steps = 1u, timeline = UINT32_MAX;
    bool qkv = false;
    if (argc < 3 || std::string(argv[2]) != "--device" ||
        !parse_moe_options(argc, argv, &shape, nullptr, nullptr, &layers, &steps, nullptr, nullptr, nullptr, nullptr,
                           &waves, &qkv, &timeline)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_ep32_wave_layer_bench(shape, waves, qkv, layers, steps, timeline);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab moe-layer-bench --device [--groups N] [--blocks N] [--trace dispatch|combine|moe] [--repeats N]
// tt-lab routed-moe-layer-bench --device [--groups N] [--blocks N] [--repeats N]
int moe_layer_main(int argc, char **argv, bool routed) {
    Ep32MoeShape shape;
    uint32_t trace = 0xFFFFFFFFu, repeats = 1u;
    if (argc < 3 || std::string(argv[2]) != "--device" ||
        !parse_moe_options(argc, argv, &shape, routed ? nullptr : &trace, &repeats, nullptr, nullptr, nullptr, nullptr,
                           nullptr)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_ep32_moe_layer_bench(shape, trace, repeats, routed);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab layer-bench --device [--groups N] [--blocks N] [--trace dispatch|combine|moe] [--layers N]
//                    [--attention full|alternating] [--head [--embed [--steps N]]] [--hot E]
int layer_main(int argc, char **argv) {
    Ep32MoeShape shape;
    uint32_t trace = 0xFFFFFFFFu, layers = 1u, steps = 1u, hot = TT_EP32_NO_EXPERT;
    bool alternating = false, head = false, embed = false;
    if (argc < 3 || std::string(argv[2]) != "--device" ||
        !parse_moe_options(argc, argv, &shape, &trace, nullptr, &layers, &steps, &alternating, &head, &embed, &hot) ||
        (embed && !head) || steps == 0 || (steps > 1u && !embed)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_ep32_layer_bench(shape, trace, layers, alternating, head, embed, steps, hot);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab ep32-generate --device -m MODEL --ttq MODEL.ttq -p PROMPT... [--groups N] [--blocks N] [--layers N]
//                      [--steps N] [--check-steps N] [--cpu-users N]
// Each -p adds a prompt; every step is checked unless --check-steps says fewer.
int ep32_generate_main(int argc, char **argv) {
    const char *model_path = nullptr, *ttq_path = nullptr;
    std::vector<const char *> prompts;
    Ep32MoeShape shape{2u, 2u};
    uint32_t layers = 36u, steps = 1u, checked = UINT32_MAX, cpu_users = 0u;
    bool parsed = argc >= 3 && std::string(argv[2]) == "--device" && argc % 2 == 1;
    for (int i = 3; parsed && i + 1 < argc; i += 2) {
        const std::string option = argv[i];
        size_t value = 0;
        const bool number = parse_size(argv[i + 1], &value) && value <= UINT32_MAX;
        if (option == "-m") {
            model_path = argv[i + 1];
        } else if (option == "--ttq") {
            ttq_path = argv[i + 1];
        } else if (option == "-p") {
            prompts.push_back(argv[i + 1]);
        } else if (option == "--groups" && number) {
            shape.groups = uint32_t(value);
        } else if (option == "--blocks" && number) {
            shape.blocks = uint32_t(value);
        } else if (option == "--layers" && number) {
            layers = uint32_t(value);
        } else if (option == "--steps" && number) {
            steps = uint32_t(value);
        } else if (option == "--check-steps" && number) {
            checked = uint32_t(value);
        } else if (option == "--cpu-users" && number) {
            cpu_users = uint32_t(value);
        } else {
            parsed = false;
        }
    }
    if (!parsed || !model_path || !ttq_path || prompts.empty() || layers == 0 || steps == 0 || checked == 0) {
        usage(argv[0]);
        return 2;
    }
    try {
        GgufFile file(model_path);
        Tokenizer tokenizer(file);
        std::vector<std::vector<int32_t>> tokens;
        for (const char *prompt : prompts) {
            tokens.push_back(tokenizer.encode(prompt));
        }
        run_ep32_generate(ttq_path, file, tokenizer, tokens, shape, layers, steps, checked, cpu_users);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab owner-bench | owner-combine-bench | qkv-bench | o-bench | head-bench | token-pack-bench --device [--chip N]
int chip_bench_main(int argc, char **argv, void (*run)(size_t)) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chip = 0;
    for (int i = 3; i < argc; i += 2) {
        size_t value = 0;
        if (std::string(argv[i]) != "--chip" || i + 1 >= argc || !parse_size(argv[i + 1], &value)) {
            usage(argv[0]);
            return 2;
        }
        chip = value;
    }
    try {
        run(chip);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-xslice-engine-bench --device [--chip N] [--shares DIR --slot S]: the slice engine on one chip, its
// slices the synthetic strips', or layer slot S's of the share files under DIR, the slot's whole set held to its
// strips' tiles on the host first.
int dsv41_xslice_engine_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chip = 0, slot = 0;
    std::string shares;
    bool slotted = false;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        if (arg == "--shares" && i + 1 < argc) {
            shares = argv[i + 1];
            continue;
        }
        slotted = slotted || arg == "--slot";
        if ((arg != "--chip" && arg != "--slot") || i + 1 >= argc ||
            !parse_size(argv[i + 1], arg == "--chip" ? &chip : &slot)) {
            usage(argv[0]);
            return 2;
        }
    }
    if (shares.empty() == slotted) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_xslice_engine_bench(chip, shares, uint32_t(slot));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-head-bench --device [--chip N] | --test: the head's leaves on one core, or their proxies on the
// host.
int dsv41_head_main(int argc, char **argv) {
    if (argc != 3 || std::string(argv[2]) != "--test") {
        return chip_bench_main(argc, argv, run_dsv41_head_bench);
    }
    try {
        run_dsv41_head_test();
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-prefill-scan-bench --device [--chip N] --rows N --position N --ratio R --round-quads N --ring 0|1
// --select 0|1 [--compressors N] [--stall-us US] [--control K] [--alike-keys 0|1]: the prefill image's chunk scan leaf:
// a run's N rows from position N against their stream's index K at a
// layer of ratio R on chip N's members, N quads of 4 rows a round, the keys resident in the scanners' L1 (0) or read
// by decode's ring a quad (1), each round ending in decode's select with the rows' selections written to their tasks
// (1: the run's own keys made on N compressor tiles and scanned with the stream's last partial group, the run's last
// compress job waiting US microseconds with a stall) or not (0); a control (1 to 6) must fail the compare, 7 every
// scanner's job at a round and 8 a select's room by name. With --alike-keys 1 the stream's keys are alike within a
// chunk, as a real context's are. With --top-home PLACE the rows' tasks are those of the chip at that place of the
// scanners' block, sent as top pieces through the step's pumps and hubs and written by its landers (one compressor,
// beside the hubs); controls 9 and 10 are theirs: two rows' tops swapped, and a piece unsent.
int dsv41_prefill_scan_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::map<std::string, size_t> args;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if ((arg != "--chip" && arg != "--rows" && arg != "--position" && arg != "--ratio" && arg != "--round-quads" &&
             arg != "--ring" && arg != "--select" && arg != "--control" && arg != "--compressors" &&
             arg != "--stall-us" && arg != "--alike-keys" && arg != "--top-home") ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX ||
            !args.emplace(arg, value).second) {
            usage(argv[0]);
            return 2;
        }
    }
    if (!args.count("--rows") || !args.count("--position") || !args.count("--ratio") || !args.count("--round-quads") ||
        !args.count("--ring") || !args.count("--select") ||
        (args["--select"] != 0u) != (args.count("--compressors") != 0u)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_prefill_scan_bench(
            args["--chip"], uint32_t(args["--rows"]), uint32_t(args["--position"]), uint32_t(args["--ratio"]),
            uint32_t(args["--round-quads"]), uint32_t(args["--ring"]), uint32_t(args["--select"]),
            uint32_t(args["--control"]), uint32_t(args["--compressors"]), uint32_t(args["--stall-us"]),
            uint32_t(args["--alike-keys"]),
            args.count("--top-home") ? std::optional<uint32_t>(uint32_t(args["--top-home"])) : std::nullopt);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// A prefill bench's --noc1-eighths, where it is given.
static std::optional<uint32_t> noc1_eighths(const std::map<std::string, size_t> &args) {
    const auto given = args.find("--noc1-eighths");
    return given == args.end() ? std::nullopt : std::optional<uint32_t>(uint32_t(given->second));
}

// tt-lab dsv41-prefill-scan8-bench --device --rows N --position N --ratio R --home PLACE --doubled PLACE
// [--control K]: the first launch of an index layer's scan and select on a block's chips:
// a run's N rows from position N at a layer of ratio R on the first block's 7 scanning chips, in
// rounds of 48 quads by decode's step-mode select, the chip at --doubled two shards, the rows' tops landed in the
// tasks of the chip at --home and compared with the proxy's. Control 1 swaps two rows' tops and must fail the compare
// by those rows; control 2 leaves a tau line unsent and must stop the launch by its sender's name.
int dsv41_prefill_scan8_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::map<std::string, size_t> args;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if ((arg != "--rows" && arg != "--position" && arg != "--ratio" && arg != "--home" && arg != "--doubled" &&
             arg != "--control") ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX ||
            !args.emplace(arg, value).second) {
            usage(argv[0]);
            return 2;
        }
    }
    if (!args.count("--rows") || !args.count("--position") || !args.count("--ratio") || !args.count("--home") ||
        !args.count("--doubled")) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_prefill_scan8_bench(uint32_t(args["--rows"]), uint32_t(args["--position"]), uint32_t(args["--ratio"]),
                                      uint32_t(args["--home"]), uint32_t(args["--doubled"]),
                                      uint32_t(args["--control"]));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-prefill-run-bench --device [--chip N] --rows N --position N --ratio R --round-quads N --compressors N
// --stream TEAMS [--stream-us US] --lead-us US [--stall-us US] --sorted 0|1 [--scan-control K] [--control K]
// [--walk-to POSITION] [--lay-tile N] [--noc1-eighths N]: the run from its scan:
// the scan leaf's launches over the run's N rows from position N at ratio R (N quads a round, its keys made on N
// compressor tiles; none where every row selects all it sees), then the rows' leaf's over the selections the scan left
// in the rows' tasks, as they landed (0) or sorted by the host (1), TEAMS teams streaming beside the rows at a unit
// every US microseconds, the rows US microseconds after their compressors; a scan's control (1 to 6) or a rows' (1, 4
// to 8) must fail its compare. With --walk-to POSITION one stream is walked from position 0 in consecutive runs of N
// rows to POSITION, each run on the stream as the runs before left it, a round at most N quads: a line a run, an error
// at the first that is not exact. The rows' cache is laid from cache tile N on (0); with --noc1-eighths a member's
// gathers go on NoC 1 for N eighths of the cache tiles and on NoC 0 for the rest (0 to 8), not for the leaf's six or
// seven.
int dsv41_prefill_run_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::map<std::string, size_t> args;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if ((arg != "--chip" && arg != "--rows" && arg != "--position" && arg != "--ratio" && arg != "--round-quads" &&
             arg != "--compressors" && arg != "--stream" && arg != "--stream-us" && arg != "--lead-us" &&
             arg != "--stall-us" && arg != "--sorted" && arg != "--scan-control" && arg != "--control" &&
             arg != "--walk-to" && arg != "--lay-tile" && arg != "--noc1-eighths") ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX ||
            !args.emplace(arg, value).second) {
            usage(argv[0]);
            return 2;
        }
    }
    if (!args.count("--rows") || !args.count("--position") || !args.count("--ratio") || !args.count("--round-quads") ||
        !args.count("--compressors") || !args.count("--stream") || !args.count("--lead-us") ||
        !args.count("--sorted") || (args["--stream"] != 0u) != (args.count("--stream-us") != 0u) ||
        (args.count("--walk-to") && args["--walk-to"] == 0u)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_prefill_run_bench(
            args["--chip"], uint32_t(args["--rows"]), uint32_t(args["--position"]), uint32_t(args["--ratio"]),
            uint32_t(args["--round-quads"]), uint32_t(args["--compressors"]), uint32_t(args["--stream"]),
            uint32_t(args["--stream-us"]), uint32_t(args["--lead-us"]), uint32_t(args["--stall-us"]),
            uint32_t(args["--sorted"]), uint32_t(args["--scan-control"]), uint32_t(args["--control"]),
            uint32_t(args["--walk-to"]), uint32_t(args["--lay-tile"]), noc1_eighths(args));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-prefill-o-bench --device [--chip N] --rows N --position N [--control K]: a window layer's run of N
// rows of one stream from position N on chip N's members, each row's o sent as decode's o pieces to the repackers of
// its chain in the three other blocks, through the step's pumps and hubs, and
// compared where it lands; control 1 leaves a member's pieces of one row unsent (the launch must stop on them by name),
// control 2 swaps two rows' homes (the compare must name them alone).
int dsv41_prefill_o_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::map<std::string, size_t> args;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if ((arg != "--chip" && arg != "--rows" && arg != "--position" && arg != "--control") || i + 1 >= argc ||
            !parse_size(argv[i + 1], &value) || value > UINT32_MAX || !args.emplace(arg, value).second) {
            usage(argv[0]);
            return 2;
        }
    }
    if (!args.count("--rows") || !args.count("--position")) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_prefill_o_bench(args["--chip"], uint32_t(args["--rows"]), uint32_t(args["--position"]),
                                  uint32_t(args["--control"]));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-prefill-pass-bench --device [--chip N,...] --position N,... --passes P [--control K] [--hot ROWS]
// [--unit-teams N] [--unit-rows (32 | 64)] [--heat TABLE] [--engram 1] [--dot-members K]: a start and P passes of
// one stream's 768 rows from position N in one launch: the rows' x,
// q_a/kv and q_b on the chains of the three blocks that are not chip N's, their q and kv sent to chip N, whose members
// run the rows and send each row's o back to its chain's repackers; with two passes layer 1's FFN half on the chains
// and layer 2's attention the same way after it; every stage compared with the proxies where the launch leaves it.
// Of one pass: control 1 withholds one repacker's group of q pieces (the launch must stop on the dealer's name for
// the row and place lacking), control 2 swaps two groups' run rows (the compare must name those rows), control 3 lays
// a wo_a member's sections as another place's (the compare must name wo_a and what follows it for its chain's rows),
// control 4 flags the pieces ahead of their writes. Of two: control 5 shifts one row's pick on one owner, control 6
// gives the dealer a wrong layer for the second run, control 7 deals the second run by the first's flags (the
// launch must stop on the first chain's repackers, whose early o flags their teams' passes wrote over); controls 8 to
// 10 are of the placement's tables (an expert placed on the home chip's block, an owner named that runs no job, an
// owner with rows left out), controls 11 to 16 of the expert stage by expert on one chain chip (a request withheld,
// a done line withheld, a marker a row over, rows past the park, a request of no deal, a caster left out of the
// dealer's table) and 21 to 24 of its units as they fill (a unit a row over its park, a team's last line never cast,
// a team given no unit, a line of a team's record written over once the launch has matched). Of four, where the home
// chip's run slots and an expert stage's set are taken again: control 17 has a lander ask for its set's next deal, 18
// lays run 2's layer in a flag line of run 0, 19 has a dealer wait for a place no team shows, 20 flags the made entries
// under the launch's nonce. --hot ROWS (two passes or more, no control): the FFN half's picks by the step bench's hot
// rule, one expert at ROWS rows. --unit-teams N (no control): a chain chip's last N teams run its units, the others
// take a layer's END line alone. --slots 1 (no control): a chain takes its block rows as waves in time through one
// slot of its dense jobs, flags and areas (TT_DSV41_BENCH_ONE_SLOT), two without it. --unit-rows 64 (no control): the
// expert stage's units are of 64 rows, on the
// prefill image built for them (32, the other image's, without it). --heat TABLE: every chain chip is laid as one that
// holds no Engram bucket, its copies past the home block's the static table's, fitted layer by layer from the rows by
// layer and expert of the aggregate table TABLE (up to 22 held experts a chip;
// without it 16, a chip laid as one that holds a bucket). Controls 25 to 28, two passes each with --heat, are of those
// copies: 25 and 26 lay one's base in the held bases' tables as another's (its unit a team's first line, or planned by
// a NEXT), 27 lays one's strips from the layer before, 28 gives a chip that holds a bucket the copies of one with none
// (the lay must be refused).
// --model-schedule 1: the launch runs under the model's schedule (index layers
// 2, 8, 14 and 20 its sources) in place of one whose first index layer is past the launch, so a launch of 3 passes
// ends with a source layer and one of 4 to 8 goes on through the layers that reuse its entries: one home's steps
// from position 0 (--steps, --last-rows; 1,024 rows at most, the select-all rule: a row's members select every entry
// its position sees), with no other option. Its controls, of the launch of 3 passes and one step: 61 lays one
// compressor scanner's
// descriptor with no job (the launch must stop at the home chip's dealer's
// gate, its report naming the job lacking), 63 bends one entry's RoPE row in its job's block (the compare must name
// that entry, its job's keys and, from its o on, every row that selects it).
// --dot-members K (0 or 1): each chain chip holds K members out of its plan
// as dot members, which make the sites' hc_fn dots in the summers' place, and no slot is broadcast: on the FPU, on
// hc_fn's two leading planes (TT_DSV41_HC_DOT_PLANES), which the proxies
// then model and
// the chains' chips hold in their F32 slots' place, each row's sum of squares its summer's site's totals, sent with
// the row's flag. They are of team
// 10, which then runs no unit: the launch is the dot job's proof, and its times are of 11 unit teams. --unit-teams N
// cannot name that team (it gives up a chip's first 12 - N teams, and a dot member is of a team whose members hold
// no part of wo_a, wo_b or wkv: teams 8 to 11), so the option lays the teams itself and is not given with it. Its
// controls, two passes each with --dot-members 1, on one chain chip: 50 a summer flags one row under the nonce of
// the site two on (the dot member must stop on that row by name, error 30), 51 the dot member reads its first
// piece's rows before their flags (the compare must name rows of that piece and none their windows do not hold), 52
// it flags that piece's partials for the exchange two on (the launch must stop, the owner holding those flags), 53
// it sends that piece's partials to the owner's other buffer (the compare, as 51), 54 the host models the sites' dots
// on a summer's arithmetic, which no dot member runs (the compare must name rows), 55 the load's proof is given a
// dot member that sums rows and one whose team runs units (both refused by name before anything is written), 56 the
// dot member casts no flag to its team (the launch must stop, its teammates waiting for its flag at layer 1's first
// unit), 57 the dot member never counts itself free (the launch must stop, the chip's owners and its router tile 0
// each one short of a pass's count of free tiles), 60 the host models each row's sum of squares, which a dot member
// takes from its summer's site's totals, with one lane of the row's first chunk bent (the compare must name rows, as
// 54).
// --fronts 2, with --slots 1: the pipelined front. A chain's front roles (x_attn's
// holders to the q pieces out, the repackers) keep every slot, a pair's front in its wave's slot, and only what
// follows a pair's o takes the pairs in turn. Of one step, with no dot member. Its control, a credit's word laid ahead
// before the go: 45 every chain chip's count of slot 0's q_b jobs done (the front credit).
// --chip with two or three chips of one block: as many home chips side by side, a stream each, the launch's chain i
// to home i mod the homes, a home's stream from its position of --position (one for every home, or one a home). Their
// controls, a pass each: 34 has one chain's line name the other home (that home's landers must refuse its pieces and
// the launch stop on the first home's dealer), 35 exchanges two rows' tasks' places across two homes (the compare
// must name those rows' o and what follows it), 36 lays two chains of one home at one first row (the lines must be
// refused).
// --engram 1 (one home, no control): Engram's modules add into the chains' rows' streams after the passes of their
// layers that the launch reaches, their keys and values host-laid.
// --steps N (no control, --hot, --slots or --engram): the launch walks N steps of its rows from its position, a start
// and P passes each, with no host between two steps (a looped launch): every
// step's tokens in the chains' chips' token tables and, on synthetic weights, every step's rows' embedding rows laid
// before the begin; the last step is the one compared. 1 without it: the launch of one step and no loop.
// --group G (one home, one step, window layers, no control or other option): the launch's step takes G steps of a
// walk's rows layer by layer, cohort c the walk's step c (its pass p layer p / G of cohort p % G), compared against
// that walk's last step. G is 1, 2 or 4 (4 with --pairs 1: a group of four is dealt by pair); 1 without it. A group
// of 2 is named and checked on the host and no prefill image runs one yet: the launch is refused by name.
// --last-rows N (one home, no control or other option but --steps and
// --model-schedule): a part step. The launch's last step holds N of its rows, 1 to a step's: a run row of that step
// from N on is no row, which keeps its token and its place in its chain's stages, takes no rank and no o, and of
// which the home chip makes nothing: at a source layer its job sends no entries piece, and the job the prompt ends
// in the entries of its rows that are rows. A step's rows without it. Its controls, of one step of window layers: 64
// lays one chain chip's number a
// row short, 65 the home chip's a row long (each launch must stop at the home chip's dealer's gate, its report
// naming the row it lacks). Control 40 with it (4 passes): the held quad comes back runs later, its members' places
// step over the runs it took no row of, and the held launch must match; control 66 is that hold with the held
// quad's run jobs laid a whole step (its four members' TRISC0 must stop on one row two runs on).
// Control 68 (any passes, on a load too): one chain chip's one caster's first cast request of a launch is
// withheld by a host-laid word, its half's go's packet in the line's first launch and a strip's read in its second;
// the caster's wait runs out, the request goes as a resend, and each launch must match with that one resend counted.
// --q-pace NS (no control but 68): the q sends' hold. A chain's repack group holds its q pieces until its
// tile's stamp of the layer plus its first row's place in the layer's deal order times NS ns, so the home chip's
// landers take a run's pieces in the order its dealer deals them; at most TT_DSV41_PF_Q_PACE_MAX_NS (a pace slower
// than the dealer leaves it short of rows). No hold without it, or at 0.
//
// tt-lab dsv41-prefill-pass-bench --device --loaded PLACES --shares DIR --homes CHIP,... --heat (none | TABLE)
// --tokens IDS --q-pace NS [--chip H] [--position P] --passes (1 | 2 | 3) [--control K]: the launch on the prefill load
// the Galaxy holds (dsv41-prefill-load with the same PLACES, DIR, homes and heat; its q sends' pace named on every
// line, 0 for no hold), the model's layers from its first on a step
// of the prompt whose token ids the file IDS holds (u32 little-endian): the run's 768 rows from position P, 0
// without it, or a multiple of them whose rows are all the prompt's, each layer's ring below the run then laid from
// the proxy's walk of the steps before (a bench input); H a home of the load (its first without --chip); no weight
// is written. Control 29 (one pass) puts another id in one row's user's
// line, 30 (two) lays a lane's base as another's, 31 asks under --heat none (the launch must be refused by the load's
// mark), 32 and 33 (one pass) name another layer's row in the home chip's word of the sinks or of kv_norm. --steps N
// (no control): N steps of the prompt from position P in one launch, every one before the last whole in the prompt.
// Where the prompt ends inside the launch's last step that step is a part step (--last-rows above: its rows the
// prompt's ids from the step's first position on but its last, which the state the launch leaves holds as its
// step's token). A launch that reaches the model's last source (pass 20, at ratio 1) runs 512 rows at most, a
// prompt of 513 ids. Three passes end
// with the model's first source layer: from position 0, no control, the
// prompt's first 1,024 ids at most. --engram 1 (two passes or more, no control): Engram's modules add into the
// chains' rows' streams after the passes of their layers, under the load's gate weights and from the park the
// launch makes itself, by the lookups and wkv on the tables, token map and projection the load holds
// (the host's park of the prompt's ids is the proxy's alone); any other value
// is refused by name. --state-ref STATE_DIR and --state-out STATE_DIR
// (a launch of the model's 40 layers from position 0, one step, no control): the state the launch leaves on
// its home chip, read out as a user's state, is held to the reference tool's state of the same prompt under the first
// directory, part by part (a difference there is drift between two arithmetics, apart from the device against its
// proxy), and written in its own bytes under the second (state.bin, which dsv41-state-send takes). --streams-out FILE
// (the same launch): the proxy's last pass's streams after the attention site and its pre mix, the rows that are rows,
// every step's of a walk in order, for the reference's last FFN half, norm and head. --state-in STATE_DIR (40 passes,
// one step, no control, in place of --position): the launch begins where the state under STATE_DIR ends, an even
// position, its ids the first of IDS: the state's rings, its sources' entries and the rows' selections past the
// select-all rule are host-laid (bench inputs), and --state-out writes the state the launch leaves at its last row.
// --launches N (no control): the line's launches, 3 without it, each one compared: a line of many is a soak of the
// launch, and the one that stops ends the line with its stop report. --stand 1 (with --launches): a launch behind
// the line's first loads no tile's image again, what a standing engine's relaunch does.
static int dsv41_prefill_loaded_pass_main(int argc, char **argv) {
    std::map<std::string, std::string> args;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        const bool known = arg == "--loaded" || arg == "--shares" || arg == "--homes" || arg == "--heat" ||
                           arg == "--tokens" || arg == "--chip" || arg == "--position" || arg == "--passes" ||
                           arg == "--control" || arg == "--steps" || arg == "--q-pace" || arg == "--engram" ||
                           arg == "--state-ref" || arg == "--state-out" || arg == "--streams-out" ||
                           arg == "--state-in" || arg == "--launches" || arg == "--stand" || arg == "--entries" ||
                           arg == "--scan" || arg == "--image-spans" || arg == "--image-control";
        if (!known || i + 1 >= argc || !args.emplace(arg, argv[i + 1]).second) {
            usage(argv[0]);
            return 2;
        }
    }
    std::vector<uint32_t> homes;
    std::stringstream list(args["--homes"]);
    bool parsed = true;
    for (std::string chip; std::getline(list, chip, ',');) {
        size_t home = 0;
        parsed = parsed && parse_size(chip.c_str(), &home) && home <= UINT32_MAX;
        homes.push_back(uint32_t(home));
    }
    size_t chip = homes.empty() ? 0u : homes[0], passes = 0, control = 0, position = 0, steps = 1, q_pace = 0,
           engram = 0, launches = 0, image_control = 0;
    parsed = parsed && (!args.count("--chip") || parse_size(args["--chip"].c_str(), &chip)) &&
             (!args.count("--image-control") || parse_size(args["--image-control"].c_str(), &image_control)) &&
             (!args.count("--position") || parse_size(args["--position"].c_str(), &position)) &&
             parse_size(args["--passes"].c_str(), &passes) &&
             (!args.count("--control") || parse_size(args["--control"].c_str(), &control)) &&
             (!args.count("--steps") || parse_size(args["--steps"].c_str(), &steps)) &&
             (!args.count("--q-pace") || parse_size(args["--q-pace"].c_str(), &q_pace)) &&
             (!args.count("--engram") || parse_size(args["--engram"].c_str(), &engram)) &&
             (!args.count("--launches") || parse_size(args["--launches"].c_str(), &launches));
    if (!parsed || homes.empty() || args["--shares"].empty() || args["--heat"].empty() || args["--tokens"].empty() ||
        passes > UINT32_MAX || control > UINT32_MAX || position > UINT32_MAX || steps > UINT32_MAX ||
        q_pace > UINT32_MAX || launches > UINT32_MAX || (args.count("--position") && args.count("--state-in"))) {
        usage(argv[0]);
        return 2;
    }
    try {
        if (args.count("--engram") && engram != 1u) {
            throw std::runtime_error("prefill pass: --engram on a load takes 1 (Engram's adds from the park the "
                                     "launch makes by its own lookups and wkv), not " +
                                     args["--engram"]);
        }
        if (args.count("--stand") && (args["--stand"] != "1" || !args.count("--launches"))) {
            throw std::runtime_error("prefill pass: --stand takes 1 and a line of --launches, not " + args["--stand"]);
        }
        if (args.count("--entries") && args["--entries"] != "dram" && args["--entries"] != "l1") {
            throw std::runtime_error("prefill pass: --entries takes dram or l1, not " + args["--entries"]);
        }
        if (args.count("--scan") && args["--scan"] != "host" && args["--scan"] != "device") {
            throw std::runtime_error("prefill pass: --scan takes host or device, not " + args["--scan"]);
        }
        if (args.count("--launches") && control != 0u) {
            throw std::runtime_error("prefill pass: --launches is given with no control: control " + args["--control"] +
                                     "'s launches are its own");
        }
        dsv41_prefill_pass_states(args["--state-ref"], args["--state-out"], args["--streams-out"], args["--state-in"]);
        dsv41_prefill_pass_images(args["--image-spans"], uint32_t(image_control));
        run_dsv41_prefill_loaded_pass_bench(
            chip, uint32_t(position), uint32_t(control), uint32_t(passes), args["--loaded"], homes,
            args["--heat"] == "none" ? "" : args["--heat"], args["--shares"], args["--tokens"], uint32_t(steps),
            args.count("--q-pace") ? std::optional<uint32_t>(uint32_t(q_pace)) : std::nullopt, engram == 1u,
            args.count("--launches") ? std::optional<uint32_t>(uint32_t(launches)) : std::nullopt,
            args.count("--stand") != 0u, args["--entries"] == "dram", args["--scan"] == "device");
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

int dsv41_prefill_pass_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    if (argc > 3 && std::string(argv[3]) == "--loaded") {
        return dsv41_prefill_loaded_pass_main(argc, argv);
    }
    std::map<std::string, size_t> args;
    std::map<std::string, std::vector<size_t>> lists;
    std::string heat, picks;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if (arg == "--heat" && i + 1 < argc && heat.empty()) {
            heat = argv[i + 1];
            continue;
        }
        if (arg == "--picks" && i + 1 < argc && picks.empty()) {
            picks = argv[i + 1];
            continue;
        }
        if ((arg == "--chip" || arg == "--position") && i + 1 < argc && !lists.count(arg) &&
            parse_sizes(argv[i + 1], &lists[arg])) {
            continue;
        }
        if ((arg != "--control" && arg != "--passes" && arg != "--hot" && arg != "--unit-teams" &&
             arg != "--unit-rows" && arg != "--engram" && arg != "--slots" && arg != "--steps" &&
             arg != "--dot-members" && arg != "--fronts" && arg != "--model-schedule" && arg != "--last-rows" &&
             arg != "--group" && arg != "--under" && arg != "--pairs" && arg != "--q-pace") ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX ||
            !args.emplace(arg, value).second) {
            usage(argv[0]);
            return 2;
        }
    }
    const std::vector<size_t> &given = lists["--position"];
    if (given.empty() || !args.count("--passes") || args["--engram"] > 1u || args["--model-schedule"] > 1u ||
        args["--under"] > 1u || args["--pairs"] > 1u ||
        std::any_of(given.begin(), given.end(), [](size_t position) { return position > UINT32_MAX; })) {
        usage(argv[0]);
        return 2;
    }
    const std::vector<uint32_t> positions(given.begin(), given.end());
    try {
        const auto given_u32 = [&](const char *name) {
            const auto at = args.find(name);
            return at == args.end() ? std::nullopt : std::optional<uint32_t>(uint32_t(at->second));
        };
        dsv41_prefill_pass_picks(picks);
        run_dsv41_prefill_pass_bench(
            lists.count("--chip") ? lists["--chip"] : std::vector<size_t>{0u}, positions, uint32_t(args["--control"]),
            uint32_t(args["--passes"]), uint32_t(args["--hot"]), given_u32("--unit-teams"), given_u32("--unit-rows"),
            heat, args["--engram"] == 1u, given_u32("--slots"), given_u32("--steps").value_or(1u),
            uint32_t(args["--dot-members"]), given_u32("--fronts"), args["--model-schedule"] == 1u,
            given_u32("--last-rows"), given_u32("--group").value_or(1u), given_u32("--q-pace"), args["--under"] == 1u,
            args["--pairs"] == 1u);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-prefill-bench --device [--chip N] --rows N --position N --stream TEAMS [--stream-us US] --leave TEAMS
// [--hold-us US] --fill ENTRIES [--fill-us US] --datums-noc N --pulls N --pieces N --entries dram|l1c
// --compress RATIO [--compressors N] [--lead-us US] [--stall-us US] [--control K] [--noc1-eighths N]:
// the prefill image's home-chip leaf: a run's N rows from position N of
// their stream on chip N's members, dealt by a queue, TEAMS of its teams keeping a stream's DRAM side going at a unit
// every US microseconds, TEAMS of them leaving the rows once for US microseconds (a unit's hold), a second cache of
// ENTRIES entries filled from DRAM beside the rows from US microseconds after their start (0 entries: none), the
// gathers' datums on NoC N, a row's partials pulled on NoC 0 (0), NoC 1 (1), its members in turn (2) or each on the
// shorter way back (3), its 512 selections in N runs of consecutive entries, the stream's entries read from DRAM or
// from the members' L1 on NoC 1 (l1c: laid in DRAM's chunks, two reads a run); at RATIO 2 or 1 (0: none) the run
// makes its layer's cache entries on N compressor tiles (4 or 8), the rows starting US microseconds after them and,
// with a stall, its middle compress job waiting US microseconds; a control (1 or 3 to 8) must fail the compare; with
// --noc1-eighths a member's gathers from L1 go on NoC 1 for N eighths of the cache tiles (0 to 8), not for six or
// seven.
int dsv41_prefill_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::map<std::string, size_t> args;
    std::string entries;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if (arg == "--entries" && i + 1 < argc && entries.empty()) {
            entries = argv[i + 1];
            continue;
        }
        if ((arg != "--chip" && arg != "--rows" && arg != "--position" && arg != "--stream" && arg != "--stream-us" &&
             arg != "--leave" && arg != "--hold-us" && arg != "--fill" && arg != "--fill-us" && arg != "--datums-noc" &&
             arg != "--pulls" && arg != "--pieces" && arg != "--control" && arg != "--compress" &&
             arg != "--compressors" && arg != "--lead-us" && arg != "--stall-us" && arg != "--noc1-eighths") ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX ||
            !args.emplace(arg, value).second) {
            usage(argv[0]);
            return 2;
        }
    }
    if ((entries != "dram" && entries != "l1c") || !args.count("--rows") || !args.count("--position") ||
        !args.count("--stream") || !args.count("--datums-noc") || !args.count("--pulls") || !args.count("--pieces") ||
        (args["--stream"] != 0u) != (args.count("--stream-us") != 0u) || !args.count("--leave") ||
        (args["--leave"] != 0u) != (args.count("--hold-us") != 0u) || !args.count("--fill") ||
        (args["--fill"] != 0u) != (args.count("--fill-us") != 0u) || !args.count("--compress") ||
        (args["--compress"] != 0u) != (args.count("--compressors") != 0u)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_prefill_bench(args["--chip"], uint32_t(args["--rows"]), uint32_t(args["--position"]),
                                uint32_t(args["--stream"]), uint32_t(args["--stream-us"]), uint32_t(args["--leave"]),
                                uint32_t(args["--hold-us"]), uint32_t(args["--fill"]), uint32_t(args["--fill-us"]),
                                uint32_t(args["--datums-noc"]), uint32_t(args["--pulls"]), uint32_t(args["--pieces"]),
                                uint32_t(args["--control"]), entries == "l1c", uint32_t(args["--compress"]),
                                uint32_t(args["--compressors"]), uint32_t(args["--lead-us"]),
                                uint32_t(args["--stall-us"]), noc1_eighths(args));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-moe-bench --device [--chips N] [--team N] [--flight N] [--passes N] [--busy N] [--dealt K]: N of a
// chip's 12 teams stream every timed pass (12), the others its first only; teams 1 to K of them (0) stream expert 0's
// strips, as dealt teams that read ahead from its base.
int dsv41_moe_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chips = 1;
    uint32_t team = 10, flight = 1, passes = 320, busy = TT_DSV41_CHIP_EXPERTS, dealt = 0;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if ((arg != "--chips" && arg != "--team" && arg != "--flight" && arg != "--passes" && arg != "--busy" &&
             arg != "--dealt") ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (arg == "--chips") {
            chips = value;
        } else if (arg == "--team") {
            team = uint32_t(value);
        } else if (arg == "--flight") {
            flight = uint32_t(value);
        } else if (arg == "--busy") {
            busy = uint32_t(value);
        } else if (arg == "--dealt") {
            dealt = uint32_t(value);
        } else {
            passes = uint32_t(value);
        }
    }
    try {
        run_dsv41_moe_bench(chips, team, flight, passes, busy, dealt);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// The step bench's --state-temperature T and --state-seed N as written: both or neither, T a request's temperature (0
// to 2, taken as the server takes one: a double's nearest float), N a seed's 64 bits. Neither has a default.
static std::optional<Dsv41StateSampling> dsv41_state_sampling(const std::optional<std::string> &temperature,
                                                              const std::optional<std::string> &seed) {
    if (!temperature && !seed) {
        return std::nullopt;
    }
    double t = 0.0;
    size_t n = 0;
    if (!temperature || !seed || !parse_real(*temperature, &t) || !(t >= 0.0 && t <= 2.0) || !parse_size(*seed, &n)) {
        throw std::runtime_error("dsv41 step: --state-temperature T and --state-seed N give --state's user its "
                                 "sampling together: T a temperature of 0 to 2 and N a seed, neither with a default");
    }
    return Dsv41StateSampling{float(t), uint64_t(n)};
}

// The step bench's --head-filters K,P[,T] as written: K a request's top_k (0: none; 1 is laid greedy by the field
// map, no filter), P its top_p (above 0, to 1), T a temperature above 0 to 2. No part has a default.
static std::optional<Dsv41HeadFilters> dsv41_head_filters(const std::optional<std::string> &text) {
    if (!text) {
        return std::nullopt;
    }
    const size_t first = text->find(','), second = first == std::string::npos ? first : text->find(',', first + 1u);
    const bool tempered = second != std::string::npos;
    size_t k = 0;
    double p = 0.0, t = 0.0;
    if (first == std::string::npos || !parse_size(text->substr(0, first), &k) || k == 1u || k > UINT32_MAX ||
        !parse_real(text->substr(first + 1u, tempered ? second - first - 1u : std::string::npos), &p) ||
        !(p > 0.0 && p <= 1.0) ||
        (tempered && (!parse_real(text->substr(second + 1u), &t) || !(t > 0.0 && t <= 2.0)))) {
        throw std::runtime_error("dsv41 step: --head-filters K,P[,T] gives the bench's tested users a top_k K (0 for "
                                 "none, not 1), a top_p P above 0 to 1 and, given, a temperature T above 0 to 2");
    }
    return Dsv41HeadFilters{uint32_t(k), float(p), tempered ? std::optional<float>(float(t)) : std::nullopt};
}

// The step bench's --carry-fresh CHIP,USER,CONTEXT as written: a chip, its user and a context, three counts. No part
// has a default.
static std::optional<Dsv41CarryFresh> dsv41_carry_fresh(const std::optional<std::string> &text) {
    if (!text) {
        return std::nullopt;
    }
    const size_t first = text->find(','), second = first == std::string::npos ? first : text->find(',', first + 1u);
    size_t chip = 0, user = 0, context = 0;
    if (second == std::string::npos || !parse_size(text->substr(0, first), &chip) ||
        !parse_size(text->substr(first + 1u, second - first - 1u), &user) ||
        !parse_size(text->substr(second + 1u), &context) || chip > UINT32_MAX || user > UINT32_MAX ||
        context > UINT32_MAX) {
        throw std::runtime_error("dsv41 step: --carry-fresh CHIP,USER,CONTEXT names a chip, its user and the context "
                                 "that user is laid fresh at behind the carry-relay: three counts");
    }
    return Dsv41CarryFresh{uint32_t(chip), uint32_t(user), uint32_t(context)};
}

// The step bench's --steps-delta DIR,KEPT,ENTRIES,KEYS as written: a later cut's directory, then three counts of
// positions from the text's end. None has a default.
static std::optional<Dsv41StepsDelta> dsv41_steps_delta(const std::optional<std::string> &text) {
    if (!text) {
        return std::nullopt;
    }
    std::string directory = *text;
    size_t counts[3] = {};
    bool whole = true;
    for (size_t at = std::size(counts); at-- > 0u;) {
        const size_t comma = directory.rfind(',');
        whole = whole && comma != std::string::npos && parse_size(directory.substr(comma + 1u), &counts[at]) &&
                counts[at] <= UINT32_MAX;
        directory.resize(comma == std::string::npos ? 0u : comma);
    }
    if (!whole || directory.empty()) {
        throw std::runtime_error("dsv41 step: --steps-delta DIR,KEPT,ENTRIES,KEYS names a later cut's state, the "
                                 "positions the Galaxy keeps of the state's user and the positions its main KV "
                                 "entries and its index chunks are written from: a directory and three counts");
    }
    return Dsv41StepsDelta{directory, uint32_t(counts[0]), uint32_t(counts[1]), uint32_t(counts[2])};
}

// The step bench's --steps-cut N[,N...] as written: a step each, counts. None has a default.
static std::vector<uint32_t> dsv41_steps_cut(const std::optional<std::string> &text) {
    std::vector<uint32_t> cuts;
    for (size_t at = 0; text && at <= text->size();) {
        const size_t end = std::min(text->find(',', at), text->size());
        size_t step = 0;
        if (!parse_size(text->substr(at, end - at), &step) || step > UINT32_MAX) {
            throw std::runtime_error("dsv41 step: --steps-cut N[,N...] names the steps a free launch is cut at: "
                                     "counts, a comma between two");
        }
        cuts.push_back(uint32_t(step));
        at = end + 1u;
    }
    return cuts;
}

// The step bench's --state-limit K and --state-stop TOKEN as written: both or neither, K a count of tokens of 1 or
// more and TOKEN a token's id. Neither has a default. --state-entry N with them: the table's entry asked.
static std::optional<Dsv41StateAsk> dsv41_state_ask(const std::optional<std::string> &limit,
                                                    const std::optional<std::string> &stop,
                                                    const std::optional<std::string> &entry) {
    if (!limit && !stop && !entry) {
        return std::nullopt;
    }
    size_t k = 0, token = 0, at = 0;
    if (!limit || !stop || !parse_size(*limit, &k) || k == 0 || k > UINT32_MAX || !parse_size(*stop, &token) ||
        token > UINT32_MAX || (entry && (!parse_size(*entry, &at) || at > UINT32_MAX))) {
        throw std::runtime_error("dsv41 step: --state-limit K and --state-stop TOKEN give the table's first entry's "
                                 "user a served request's line together: K tokens, 1 or more, and TOKEN its one stop "
                                 "token's id, neither with a default; --state-entry N with them asks the table's "
                                 "entry N in the first's place");
    }
    return Dsv41StateAsk{uint32_t(k), uint32_t(token), uint32_t(at)};
}

// The step bench's --state-near GAP as written: a near tie's gap of logits (dsv41_near_gap), its FP32 bits. It has
// no default.
static std::optional<uint32_t> dsv41_state_near(const std::optional<std::string> &near) {
    if (!near) {
        return std::nullopt;
    }
    double gap = 0;
    const bool parsed = parse_real(*near, &gap);
    const uint32_t bits = std::bit_cast<uint32_t>(float(gap));
    if (!parsed || !dsv41_near_gap(bits)) {
        throw std::runtime_error("dsv41 step: --state-near GAP takes a gap of logits over 0 to 8");
    }
    return bits;
}

// The step bench's --state-ban TOKEN, --state-force TOKEN and --state-near GAP as written: any of them, the first
// two each a token's id and two tokens where both are given. None has a default.
static std::optional<Dsv41StateEdits> dsv41_state_edits(const std::optional<std::string> &ban,
                                                        const std::optional<std::string> &force,
                                                        const std::optional<std::string> &near) {
    if (!ban && !force && !near) {
        return std::nullopt;
    }
    const auto token_of = [](const std::optional<std::string> &text) -> std::optional<uint32_t> {
        size_t token = 0;
        if (!text) {
            return std::nullopt;
        }
        if (!parse_size(*text, &token) || token > UINT32_MAX) {
            throw std::runtime_error("dsv41 step: --state-ban TOKEN and --state-force TOKEN take a token's id");
        }
        return uint32_t(token);
    };
    const Dsv41StateEdits edits{token_of(ban), token_of(force), dsv41_state_near(near)};
    if (edits.ban && edits.ban == edits.force) {
        throw std::runtime_error("dsv41 step: --state-ban and --state-force name one token: a row bans one token "
                                 "and forces another");
    }
    return edits;
}

// The step bench's --state-forced N or --user-forced N (`option`) as written: a count of tokens. It has no default.
static std::optional<uint32_t> dsv41_forced_count(const char *option, const std::optional<std::string> &count) {
    size_t n = 0;
    if (!count) {
        return std::nullopt;
    }
    if (!parse_size(*count, &n) || n > UINT32_MAX) {
        throw std::runtime_error(std::string("dsv41 step: ") + option + " N takes a count of tokens");
    }
    return uint32_t(n);
}

// The step bench's --state-poison MASK as written: the block's places whose copies are laid. It has no default.
static std::optional<uint32_t> dsv41_state_poison(const std::optional<std::string> &mask) {
    size_t places = 0;
    if (!mask) {
        return std::nullopt;
    }
    if (!parse_size(*mask, &places) || places == 0u || places >> TT_DSV41_BLOCK_CHIPS) {
        throw std::runtime_error("dsv41 step: --state-poison MASK takes the block's places to lay, bits 0 to " +
                                 std::to_string(TT_DSV41_BLOCK_CHIPS - 1u) + ", one at least");
    }
    return uint32_t(places);
}

// The step bench's --latch-limit K, --latch-temperature T and --latch-seed S as written, with --latch-step N where
// given: the three together or none, K a count of tokens, T a request's temperature (0 to 2), S a seed's 64 bits, N a
// step. None has a default. `seat`, --latch-seat: with the three on a line with no --latch-step.
static std::optional<Dsv41LatchOptions> dsv41_latch_options(const std::array<std::optional<std::string>, 4> &given,
                                                            bool seat) {
    const bool none = std::none_of(given.begin(), given.end(), [](const auto &text) { return text.has_value(); });
    if (seat && (none || given[3])) {
        throw std::runtime_error("dsv41 step: --latch-seat seats the latch's user again beside a free launch: with "
                                 "--latch-limit K, --latch-temperature T and --latch-seed S, and no --latch-step");
    }
    if (none) {
        return std::nullopt;
    }
    double t = 0.0;
    size_t k = 0, s = 0, n = 0;
    if (!given[0] || !given[1] || !given[2] || !parse_size(*given[0], &k) || k > UINT32_MAX ||
        !parse_real(*given[1], &t) || !(t >= 0.0 && t <= 2.0) || !parse_size(*given[2], &s) ||
        (given[3] && (!parse_size(*given[3], &n) || n > UINT32_MAX))) {
        throw std::runtime_error("dsv41 step: --latch-limit K, --latch-temperature T and --latch-seed S ask one "
                                 "continuation by the step-edge latch together: K tokens, T a temperature of 0 to 2 "
                                 "and S a seed, with --latch-step N a step on a paused line; none has a default");
    }
    return Dsv41LatchOptions{uint32_t(k), float(t), uint64_t(s),
                             given[3] ? std::optional<uint32_t>(uint32_t(n)) : std::nullopt, seat};
}

// tt-lab dsv41-step-bench --device [--chips N] [--users N] [--layers N] [--flight N] [--boost N] [--pace PERCENT]
// [--stagger PERCENT] [--long-user CONTEXT] [--users-context CONTEXT] [--index-every N] [--first-index L] [--sources S]
// [--compare-every N]
// [--run-users N] [--picks FILE --picks-slots S [--picks-step N] [--picks-advance N]] [--route-stride S]
// [--shares DIR --shares-layer L [--shares-sections S | --loaded PLACES | --loaded-slots PLACES]] [--engram PASS]
// [--engram2 PASS]
// [--engram-check MODULE] [--user-rows R] [--wave-rows ROWS] [--stream BITS] [--deal-steps D]
// [--carry-reach P --carry-context C [--kept-pages P]]
// [--start [--end [--rings] [--step-layers N] [--head [--head-table T] [--head-refill] [--head-bfp8] [--head-alone M]
// [--steps S [--steps-odd-plain | --steps-draft [--draft-dump DUMP [--rings-state FILE]]] [--steps-end FILE
// [--steps-rows FILE] [--steps-free]] [--steps-carry [--carry-fresh CHIP,USER,CONTEXT]] [--control N]]
// [--finish-aims]]]
// [--routes
// [--expert-places TABLE [--expert-places-any-rows]]] [--state STATE_DIR [--state-temperature T --state-seed N] |
// --states FILE]]
// [--state-limit K --state-stop TOKEN]
// [--state-ban TOKEN] [--state-force TOKEN] [--state-near GAP] [--head-edits]
// [--latch-limit K --latch-temperature T --latch-seed S [--latch-step N | --latch-seat]]
// [--alike-keys]:
// half
// the experts done at that percent of the layer's fair time; chip 0's first user at that context (0, a stream's first
// position, to the model's 1,048,576); every N-th layer from layer L an index layer (1 from 0: every layer), the layers
// before L window only, the rest reusing the last index layer's selections; the first S index layers sources (1), each
// with its own row entries and descriptors On 1 chip or every chip, users a chip. A member reads `boost` strips at once
// while its layer's strips land behind PERCENT of the floor's pace. The rows of every N-th chip are compared with the
// proxy (without it, of the chips that hold about 128 users). Chip 0's first --run-users users are one stream at
// consecutive positions (a run; 1: every user its own), and those of the
// first --run-chips chips (1). The rows' experts are
// step N's (0) of the picks file (hot:R in its place: one expert at R rows a layer, its chip
// moving by the layer; lone: row 0 alone on six teams a layer, for --hold-row PASS:MS: chip 0's first user's rows of
// pass PASS held back MS ms, so that the pass after's rows claim on teams still waiting for one, which the run then
// requires), dealt to teams in units of S rows by the host as the chips'
// dealers deal them, as many units as a chip's rows take; without one,
// the synthetic balanced routes, with --route-stride S over every S-th team only (S times the rows on each: two token
// blocks from 17 rows; the routed teams move on by one a layer). The experts' strips and the job sections are the
// release's from the share files under DIR (tt-lab requant --dsv41 CHECKPOINT --shares DIR LAYER), the bench's first
// layer the release's layer L; with --shares-sections S the sections are the release's from layer S on, so any
// layer's experts run beside an index layer's sections (not the model's pairing); without --shares, synthetic. The
// tables' rows the step reads (sinks, kv_norm, q_norm, a site's hc_fn slots) are the sections' layers' from DIR's
// table sets (tt-lab dsv41-load --tables).
// With --loaded PLACES the Galaxy holds the whole load of DIR (dsv41-load --device --reload --places PLACES, at a
// users a chip that lays the layers as this run's does: 4, 8 and 16 are one load): the bench's layers are the
// load's slots L and L + 1 with their rows of the tables, read where the load left them, every chip's mark
// and place required first, no layer or table written and the marks left standing. With --loaded-slots PLACES, the
// same from slot 0 (--shares-layer 0) with both launches' pass p on slot p: the model's first --layers layers (up to
// 39) under their own kinds, checked at the last, the schedule the model's from what each layer ships (no
// --index-every, --first-index, --sources or --engram-check). With --start too, pass 0 is the step's start on the
// map's last slot, which holds layer 0's attention, the rows going in the load's embedding rows of the bench's
// tokens, and pass f reads slot f - 1: the start and the model's first --layers - 1 layers (up to 40 passes); its
// launches run Engram's lookups on the tables, token map and projection the load holds (dsv41-load --engram; a load
// without them is refused), nothing of them written.
// Engram's modules add after the FFN expand of passes --engram
// and --engram2 (0 and 13, the passes before the release's layers 1 and 14; a pass the run does not have: no add), and
// the check launch runs module --engram-check (0) after its first pass. A user is --user-rows of a chip's rows (4, the
// anchor and 3 drafts; 6, the anchor and the release's 5 drafts, is refused until the step's layouts take it).
// --wave-rows ROWS runs the dense chain in waves of ROWS of a chip's rows in place of the step's own (pairs in time,
// C256 as 2 waves at 4, C1024 as 4 at 8), every pass a window layer, with no --first-index, --index-every,
// --sources, start or end; the step's own wave at a config does not change. --homes 4 (the fast track's dense chain
// without the dead half) puts the block's rows on its first 4 places' chips, --users each: the
// other 4 chips hold their columns of those rows and no user; on block 0 alone. --stream
// BITS sets what a pass's deal line changes in a member's stream (63, every switch; TT_DSV41_STREAM_*):
// 1, a team with no row of a pass drops it; 2, a dealt team's pass is paced from its line; 4,
// and read at boost until its ring is full; 8, a pass's pace by the chip's teams with rows; 16, no layer read ahead
// in a quiet lay (--quiet-pairs); 32, a strip read ahead goes a read at a time.
// With --start each
// launch's pass 0 is the step's start: the rows are the embedding's of the bench's tokens, gathered on the
// device, and pass f is the release's layer f's attention and layer f - 1's FFN, so --first-index is 1 or later,
// --engram and --engram2 are the modules' layers (1 and 14) and the check launch runs no module; on synthetic
// weights or a load's slots, synthetic routes, or with --routes each row's own: its owner dispatches it to its
// route's experts, the device's from its router (the weights stay the bench's by rank), and the proxy's chain makes
// each pass's routes from its rows; with --expert-places a release expert's strips lie in the slot the table
// (fitted on passes of the launch's rows unless --expert-places-any-rows) names for the
// pass's layer slot, the router and the routes' experts staying the release's (on a load, the table the load was laid
// by: dsv41-load --reload --expert-places). With --end too, on synthetic weights a
// third launch after the check's runs the start and then the step's end: the last FFN's collapse under the final
// norm's weight out to the router tiles' attention sections and no attention after, checked there. With --rings too
// that launch makes the drafter's rings (the summers' means so far), checked in the owners'
// L1: both launches are then 6 passes, the stages' three before the end, under --first-index 5. With --draft after
// --rings, draft launches follow on the rings that launch left: a start, a pass a stage
// and an end on the stages' slots, to each stage's end in turn, their rows' streams against the proxy's, the rings
// read back unchanged, and the whole draft launch's time; --head and its format options are then the draft launches':
// each whole one goes on to the head, to each row's token at its column owners, and the launches before run
// none. With --draft-dump DUMP in place of every launch above,
// on a load with the drafter (--shares, --loaded-slots): draft launches on the release's weights, their users from
// the reference's draft dump, each against the drafter's row function;
// --draft-device-dump adds the logits line against that dump's passes in the device's formats, --draft-other-gate
// is the negative control (the row function on each stage's gate of the next stage), --expert-places TABLE the
// table a placed load was laid by (the stages' experts are in their own slots under any). With --step-layers N
// the check launch and that launch are N passes under the run's schedule, the last the step's end, so the step has
// index layers; its compare is then on the selections its own units took. With --deal-steps D every launch's index
// deal holds D steps: each scanned user's groups as its rows can reach in D steps, masked
// until then, as a looped launch of D steps is dealt. With --steps-carry a paused looped launch (synthetic weights or
// a load's slots) runs twice, the second begun on the device's own caches behind a carry-relay: the host lays again
// what a position decides (the schedule, the rows' entries, the deal's descriptors and masks, the compress jobs, the
// users' lines) and writes no cache, and the proxy's chain is compared through both launches' steps; the line ends
// there, with no timed launch (it would run from the lay's positions against what the carry-relay laid). With
// --steps-draft and --rings there (an even S) the drafter's rings are the device's own across the carry too. With
// --carry-fresh CHIP,USER,CONTEXT there (a step with index layers) that one drawn user is laid fresh from its draw at
// CONTEXT behind the carry-relay, on pages of the line's books, while every other user is carried. With
// --head too that
// launch goes on to the head: the end's rows' sums of squares at the router tiles and its x relayed out
// as their spans, then that x a part at a time and the rows' table at every member, checked at both, and every member's
// logits of the block's rows from its share of the head's weights (BFP8 with --head-bfp8; only member M of each chip
// with --head-alone M), checked against the proxy at a sample, and its sampling window's best of each row, checked at
// every member; the synthetic head's weights are in every chip's DRAM first, laid by --head-table and filled on device
// where they are not there (everywhere with
// --head-refill). With --steps S the head's compared launch is a looped one of S steps
// (TT_DSV41_STEP_LOOP): each step under its own nonces and released by the host once the one before is done on every
// tile, compared, and its users' lines put back but for their step words, which the accept wrote. With
// --steps-odd-plain the launch's steps are of two kinds in turn (dsv41.h, TtDsv41KindStore): the odd ones run without
// Engram's lookups and adds, on the device and in the proxy's chain. With --steps-draft (under --routes) the odd
// ones are draft steps on the users' rings, host-laid at the launch, and each verify past the first accepts the
// drafts the step before it left in its users' lines. With --rings beside
// --head the head's launch makes the rings under the bench's own schedule (--step-layers 6 or more), a
// looped launch's every verify does, each one's writers' windows compared, and a draft step attends the rings as the
// verify before it left them. With --finish-aims
// the drafted lines' launch runs once more before the compared one and the bench aims users' turns' ends by the
// tokens and runs it showed (a stop token or a limit, tt_backend.h's Dsv41HeadOptions). On a load's slots
// --end makes the check launch's last pass the end under the load's final norm,
// checked the same way with no launch timed after:
// --layers 41 is the model's step from the embedding's rows to the final x, fewer the end after an earlier layer's
// FFN (not a pass that is an index layer). With --head there the check launch goes on to the head, the load's: the
// release's BF16 set, which the load must have been laid with by the same --head-table (dsv41-load --reload
// --head-table: the load's mark holds it, so a line without --head runs on a load laid by table 0), and no
// --head-refill, --head-bfp8 or --head-alone; one launch is compared, with no draft aimed at. With --state STATE_DIR
// (on a load's slots under --start)
// chip 0's first user is the state's (tt-lab dsv41-state, the reference's prefill in the device's bytes): its window
// rings, main KV, index K and pending pairs at its position, its rows holding its step's token, its line's history
// the tokens before it, whose bucket rows of Engram's tables must be the reference's; after the check launch's
// compare that row's streams are marched by layer
// against the reference's dump of the step (tt-lab dsv41-march's layer function), and with --end and --head that
// row's logits and its user's commit are read back: the step's token on the device, its KL against the reference's
// sets. A directory that holds a state's own bytes alone (state.bin, no reference step) skips the bucket rows' check
// and the march, a line each saying so. A state of the 20 rings before the last source's layer (a prefill
// pipeline's) is laid at a position that is a multiple of 16: its windows from layer 20 on are empty and its rows
// there attend no window slot of a position before its own, the floor in its last source's rows' entries.
// With --steps S there (--layers 41, the whole step) a looped launch of S steps follows the check launch, each
// step compared with the proxy's chain over the load's sources, no embedding or RoPE row written by the host; with
// --steps-draft --draft-dump DUMP there (a load with the drafter) the odd steps are draft steps on the load's stages,
// each against the drafter's row function, the users' rings laid once from the dump's means at each user's own
// position; with --rings there the check launch and every verify write their
// rows' entries into those rings from the load's ring matrices, and --rings-state FILE lays the state's user's first
// rings from its own means (`main_hidden` and `tokens` of the 128 positions before its state's) in place of the
// dump's;
// --state-temperature T --state-seed N (both or neither, under --head) give the state's user a request's temperature,
// 0 to 2, and seed in place of the bench's greedy rule for it, in its line and in the compared row table alike: the
// proxy holds its sampled tokens at every compared step.
// --states FILE in --state's place is the table of the launch's users laid from a state, a line an entry `CHIP USER
// DIRECTORY` (a home chip, its user, a state's directory), the first chip 0's user 0, which the checks around a launch
// read; every entry's user is laid as --state's one is and every other user is the bench's draw. An entry `CHIP USER
// @handoff:NONCE`, never the first, is a served launch's line's alone (dsv41-serve --device): its state arrives over
// the hand-off at --arrive-listen 127.0.0.1:PORT under --arrive-secret FILE and --arrive-limits FILE (all three),
// offered under that nonce (dsv41-state-send --nonce), and until it has its user is the bench's draw.
// --state-limit K --state-stop TOKEN (both or neither, a looped launch on a table, without --finish-aims or
// --control) lay the table's first entry's user's request line in the looped launch as the serving seam lays a served
// request: its limit K tokens past its line's position and TOKEN its one stop token; the check launch keeps the
// bench's own request. With --latch-limit that user is the latch's and its continuation's line holds the same stop.
// --state-entry N with them asks the table's entry N in the first's place.
// --state-ban TOKEN and --state-force TOKEN (either or both, two tokens) are that user's rows' edits in a verify's
// head (Dsv41StateEdits): its sampling reads the banned token's logit as a value below every logit and the
// forced token's as one above every value. A looped launch's (--steps); on a line with no table the user is block
// 0's first, and under --head-filters block 0's first tested user, whose rows' test rounds read the edits.
// --state-near GAP (a looped launch, without --head-filters, with one of the two at most) lays every user's request
// line a near tie's entry of GAP logits, over 0 to 8, from 0 to 2 positions past its line's by the user: each verify
// row's sampling reads the logit of the token its stream drafted for its position raised by GAP, and the proxy's
// rows the same.
// --head-edits (a looped launch) has the verifies' rows take their edits whether or not a user lays one.
// --state-forced N (a looped launch with --state and --text, without --steps-carry or --latch-limit) forces the
// text's next N tokens on the state's user, a prompt's tail through decode's step (dsv41.h, the accept's forced
// rows): its rows run on them, nothing is sampled for their positions, and its first sampled token is the one after
// them. N is 1 to 249 at 4 rows a user (dsv41_forced_most). The launch's end prints the user's position, the forced
// tokens its rows consumed and its tokens past them.
// --state-poison MASK (a check launch with --state or --states by heads, without --steps) lays the slots of the main
// KV entries the launch's rows make with their streams' entry 0 first, in the copies on the block's places in MASK
// (decimal, bit q place q): a unit that reads a new entry before its write then differs from the proxy.
// --user-forced N (a looped launch with no state) forces N tokens of the bench's draw on chip 0's first user the same
// way, under the pairs (--levers 32) on its first pair: the forced rows on a line with no state's text.
// --latch-limit K --latch-temperature T --latch-seed S (the three together, a looped launch with --steps-draft and
// --steps-end) ask one continuation by the step-edge latch (Dsv41LatchOptions): a free line's host stages and arms it
// beside the running launch and prints the step its owners took it at; a paused line lays it at --latch-step N.
// --latch-seat (a free line whose latch's user's turn ends, at the first turn's temperature and seed): that user is
// first seated again inside the running launch from the state its lay laid (the latch's seat form, its caches written
// beside the launch), and the line fails unless its continuation commits its first turn's tokens again.
// --text STATE_DIR, a later cut of --state's session, prints
// the text's next tokens beside the state's user's commits. With --alike-keys every drawn user's index keys are alike
// within a chunk of 32, as a real context's are: the select's stand-in for real keys. With --clustered-keys every drawn
// user's best entries lie in 16 consecutive groups of a shard, as a real context's survivors lie together by position.
// With --tied-keys N the index chunks of each block's first drawn user repeat every N chunks, the same on each place
// of its block, as a real context repeats content verbatim: a key scores exactly alike at many positions.
// --pool-room N is a control: every scanner's filter pool taken as N entries (a smaller one whole), so that its parts
// find the room passed, or turn their ends where it holds two parts' rooms.
// --collect-room N is another: a collect of entries keeps N of a row's shard, so that a collect whose sources staged
// more cuts them to their best.
// --emit-room N is a third: a scanner stages N bytes of its emit runs at a time, so that a scanner whose runs pass
// them hands them over in turns.
// --no-experts is the fast track's unrouted launch: no row goes to an expert, a row's
// FFN is the shared expert alone, on the device and in the proxy; with it --chips 8 launches block 0 alone, its chips
// numbered by their places. --levers N, with it, is the fast track's levers (TT_DSV41_UNROUTED_*), each a bit of N.
// --pairs is a routed launch whose users are pairs: 8 rows a user as a chip's run of
// two users, with --run-users 2 --run-chips CHIPS, on the pairs image. --idle-chips N, with it and --steps: the
// launch's last N chips are idle in its steps, as a served line's seats with no state are: their rows take no expert,
// on the device and in the proxy. --quiet-pairs K, with --pairs: a lay that runs K
// pairs or fewer lays its tiles' quiet word (TtDsv41KindStore); without it no lay is quiet.
// --users-context N lays every user at a context of N tokens before its rows, where each is AgentX's draw without it
// (and chip 0's first --long-user's): a line measured at one context. Not with --long-user.
// --no-lookups, with --start on synthetic weights: no launch runs Engram's lookups and no module adds.
// --farm-shares DIR, with the farm (--levers' 16): the farm's slices are the release's, re-cut from the share files
// under DIR by tile, in place of the bench's synthetic set; every farm chip must hold them under its mark, and
// --farm-lay lays the layer slots a chip lacks first (a layer slot a launch reads once, then the mark stands).
// --farm-guess-kept, with the farm: its tiles read ahead by their own count of the step before of the pass's kind.
// --picks-advance N, with the farm's --picks FILE and --steps: a looped launch's verifies replay the file's steps N
// apart from --picks-step, the host laying the next one's picks at the owners between two steps.
// --test checks a run in the host's model, without a device. `run` is handed the line's options: the bench
// (run_dsv41_step_bench), or the server's taking of its launch's line (dsv41_serve_device_main).
int dsv41_step_main(int argc, char **argv, const std::function<void(const Dsv41StepOptions &)> &run) {
    if (argc == 3 && std::string(argv[2]) == "--test") {
        try {
            run_dsv41_step_test();
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    // --states FILE: the table of the launch's users laid from a state, a line each `CHIP USER DIRECTORY`.
    std::string states;
    // --arrive-listen 127.0.0.1:PORT --arrive-secret FILE --arrive-limits FILE: a served launch's line's, the
    // hand-off's receiver for the table's `@handoff:NONCE` entries.
    std::string arrive_listen, arrive_secret, arrive_limits;
    // --arrive-waiting NONCE[,NONCE...]: with them, the nonces of the receiver's rooms past the table's entries'
    // own, a state each ahead of a free entry (the decode host's backlog). --arrive-images: with them, the rooms
    // take a state that holds an image's rows, and the device a prompt with images.
    std::string arrive_waiting;
    uint32_t chips = 1, users = 32, layers = 48, flight = 1, boost = 3, pace = 95, stagger = 100,
             long_user = dsv41_no_long_user, users_context = 0;
    uint32_t index_every = 1, first_index = 0, sources = 1, compare_every = 0, run_users = 1, run_chips = 1,
             picks_step = 0, picks_slots = 0, route_stride = 0, shares_layer = UINT32_MAX, shares_sections = UINT32_MAX,
             engram = UINT32_MAX, engram2 = UINT32_MAX, engram_check = UINT32_MAX, user_rows = 4, wave_rows = 0,
             homes = TT_DSV41_BLOCK_CHIPS, stream = TT_DSV41_STREAM_ALL, step_layers = 0, pool_room = 0,
             collect_room = 0, tied_keys = 0, emit_room = 0, deal_steps = 0, idle_chips = 0, turn_blocks = 0,
             turn_ids = 0, quiet_pairs = 0, carry_reach = 0, carry_context = 0, kept_pages = 0, levers = 0,
             farm_guess_step = 0, farm_ahead_us = 0, farm_unit = 0, farm_guess_fill = 0, picks_advance = 0;
    bool farm_guess = false;
    std::string picks, shares, loaded, expert_places, state, text, hold, draft_dump, draft_device_dump, rings_state,
        poison, ids, state_dump;
    std::optional<std::string> state_temperature, state_seed, state_limit, state_stop, state_entry, state_ban,
        state_force, state_near, state_forced, state_poison, user_forced;
    std::optional<std::string> head_filters, carry_fresh, steps_cut, steps_delta;
    std::array<std::optional<std::string>, 4> latch;
    bool latch_seat = false;
    bool slots = false, start = false, end = false, rings = false, draft = false, routes = false, scheduled = false,
         expert_places_any_rows = false, alike_keys = false, clustered_keys = false, draft_other_gate = false,
         unrouted = false, no_lookups = false, farm_lay = false, farm_guess_kept = false, arrive_images = false,
         pairs = false, turn = false;
    std::string farm_shares;
    Dsv41HeadOptions head;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        scheduled = scheduled || arg == "--index-every" || arg == "--first-index" || arg == "--sources";
        if (arg == "--start" || arg == "--end" || arg == "--rings" || arg == "--draft" || arg == "--head" ||
            arg == "--head-refill" || arg == "--head-bfp8" || arg == "--finish-aims" || arg == "--routes" ||
            arg == "--expert-places-any-rows" || arg == "--steps-odd-plain" || arg == "--steps-draft" ||
            arg == "--steps-free" || arg == "--steps-carry" || arg == "--served-ids" || arg == "--alike-keys" ||
            arg == "--clustered-keys" || arg == "--draft-other-gate" || arg == "--state-stages" ||
            arg == "--head-edits" || arg == "--latch-seat" || arg == "--no-experts" || arg == "--no-lookups" ||
            arg == "--farm-lay" || arg == "--farm-guess-kept" || arg == "--arrive-images" || arg == "--pairs" ||
            arg == "--turn") {
            (arg == "--start"                    ? start
             : arg == "--end"                    ? end
             : arg == "--rings"                  ? rings
             : arg == "--draft"                  ? draft
             : arg == "--head"                   ? head.on
             : arg == "--head-refill"            ? head.refill
             : arg == "--head-bfp8"              ? head.bfp8
             : arg == "--finish-aims"            ? head.finish_aims
             : arg == "--steps-odd-plain"        ? head.odd_plain
             : arg == "--steps-draft"            ? head.steps_draft
             : arg == "--steps-free"             ? head.steps_free
             : arg == "--steps-carry"            ? head.steps_carry
             : arg == "--served-ids"             ? head.served_ids
             : arg == "--state-stages"           ? head.state_stages
             : arg == "--head-edits"             ? head.edits
             : arg == "--latch-seat"             ? latch_seat
             : arg == "--expert-places-any-rows" ? expert_places_any_rows
             : arg == "--alike-keys"             ? alike_keys
             : arg == "--clustered-keys"         ? clustered_keys
             : arg == "--draft-other-gate"       ? draft_other_gate
             : arg == "--no-experts"             ? unrouted
             : arg == "--pairs"                  ? pairs
             : arg == "--turn"                   ? turn
             : arg == "--farm-lay"               ? farm_lay
             : arg == "--farm-guess-kept"        ? farm_guess_kept
             : arg == "--arrive-images"          ? arrive_images
             : arg == "--no-lookups"             ? no_lookups
                                                 : routes) = true;
            --i;
            continue;
        }
        if (arg == "--picks" && i + 1 < argc) {
            picks = argv[i + 1];
            continue;
        }
        if (arg == "--farm-shares" && i + 1 < argc) {
            farm_shares = argv[i + 1];
            continue;
        }
        if (arg == "--hold-row" && i + 1 < argc) {
            hold = argv[i + 1];
            continue;
        }
        if (arg == "--expert-places" && i + 1 < argc) {
            expert_places = argv[i + 1];
            continue;
        }
        if ((arg == "--loaded" || arg == "--loaded-slots") && i + 1 < argc && loaded.empty()) {
            loaded = argv[i + 1];
            slots = arg == "--loaded-slots";
            continue;
        }
        if (arg == "--shares" && i + 1 < argc) {
            shares = argv[i + 1];
            continue;
        }
        if (arg == "--state" && i + 1 < argc) {
            state = argv[i + 1];
            continue;
        }
        if ((arg == "--state-temperature" || arg == "--state-seed") && i + 1 < argc) {
            (arg == "--state-temperature" ? state_temperature : state_seed) = argv[i + 1];
            continue;
        }
        if (arg == "--steps-delta" && i + 1 < argc) {
            steps_delta = argv[i + 1];
            continue;
        }
        if ((arg == "--head-filters" || arg == "--carry-fresh" || arg == "--steps-cut") && i + 1 < argc) {
            (arg == "--head-filters" ? head_filters : arg == "--carry-fresh" ? carry_fresh : steps_cut) = argv[i + 1];
            continue;
        }
        if ((arg == "--state-limit" || arg == "--state-stop" || arg == "--state-entry") && i + 1 < argc) {
            (arg == "--state-limit" ? state_limit : arg == "--state-stop" ? state_stop : state_entry) = argv[i + 1];
            continue;
        }
        if ((arg == "--state-ban" || arg == "--state-force") && i + 1 < argc) {
            (arg == "--state-ban" ? state_ban : state_force) = argv[i + 1];
            continue;
        }
        if (arg == "--state-near" && i + 1 < argc) {
            state_near = argv[i + 1];
            continue;
        }
        if (arg == "--state-forced" && i + 1 < argc) {
            state_forced = argv[i + 1];
            continue;
        }
        if (arg == "--state-poison" && i + 1 < argc) {
            state_poison = argv[i + 1];
            continue;
        }
        if (arg == "--user-forced" && i + 1 < argc) {
            user_forced = argv[i + 1];
            continue;
        }
        if (arg.rfind("--latch-", 0) == 0 && i + 1 < argc) {
            const std::array<std::string, 4> names{"--latch-limit", "--latch-temperature", "--latch-seed",
                                                   "--latch-step"};
            const auto name = std::find(names.begin(), names.end(), arg);
            if (name == names.end()) {
                usage(argv[0]);
                return 2;
            }
            latch[size_t(name - names.begin())] = argv[i + 1];
            continue;
        }
        if (arg == "--text" && i + 1 < argc) {
            text = argv[i + 1];
            continue;
        }
        if ((arg == "--ids" || arg == "--state-dump") && i + 1 < argc) {
            (arg == "--ids" ? ids : state_dump) = argv[i + 1];
            continue;
        }
        if ((arg == "--draft-dump" || arg == "--draft-device-dump") && i + 1 < argc) {
            (arg == "--draft-dump" ? draft_dump : draft_device_dump) = argv[i + 1];
            continue;
        }
        if (arg == "--rings-state" && i + 1 < argc) {
            rings_state = argv[i + 1];
            continue;
        }
        if (arg == "--poison" && i + 1 < argc) {
            poison = argv[i + 1];
            continue;
        }
        if (arg == "--states" && i + 1 < argc) {
            states = argv[i + 1];
            continue;
        }
        if ((arg == "--arrive-listen" || arg == "--arrive-secret" || arg == "--arrive-limits" ||
             arg == "--arrive-waiting") &&
            i + 1 < argc) {
            (arg == "--arrive-listen"    ? arrive_listen
             : arg == "--arrive-secret"  ? arrive_secret
             : arg == "--arrive-waiting" ? arrive_waiting
                                         : arrive_limits) = argv[i + 1];
            continue;
        }
        if ((arg == "--steps-end" || arg == "--steps-rows") && i + 1 < argc) {
            (arg == "--steps-end" ? head.steps_end : head.steps_rows) = argv[i + 1];
            continue;
        }
        if ((arg != "--chips" && arg != "--users" && arg != "--layers" && arg != "--flight" && arg != "--boost" &&
             arg != "--pace" && arg != "--stagger" && arg != "--long-user" && arg != "--users-context" &&
             arg != "--index-every" && arg != "--first-index" && arg != "--sources" && arg != "--compare-every" &&
             arg != "--run-users" && arg != "--run-chips" && arg != "--picks-step" && arg != "--picks-slots" &&
             arg != "--route-stride" && arg != "--shares-layer" && arg != "--shares-sections" && arg != "--engram" &&
             arg != "--engram2" && arg != "--engram-check" && arg != "--user-rows" && arg != "--wave-rows" &&
             arg != "--homes" && arg != "--stream" && arg != "--head-table" && arg != "--head-alone" &&
             arg != "--steps" && arg != "--step-layers" && arg != "--pool-room" && arg != "--collect-room" &&
             arg != "--tied-keys" && arg != "--emit-room" && arg != "--deal-steps" && arg != "--idle-chips" &&
             arg != "--turn-blocks" && arg != "--turn-ids" && arg != "--quiet-pairs" && arg != "--carry-reach" &&
             arg != "--carry-context" && arg != "--kept-pages" && arg != "--control" && arg != "--steps-hold" &&
             arg != "--launch-lays" && arg != "--route-counts" && arg != "--steps-end-held" && arg != "--levers" &&
             arg != "--farm-guess" && arg != "--farm-ahead-wait" && arg != "--farm-unit" &&
             arg != "--farm-guess-fill" && arg != "--picks-advance") ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (arg == "--chips") {
            chips = uint32_t(value);
        } else if (arg == "--users") {
            users = uint32_t(value);
        } else if (arg == "--layers") {
            layers = uint32_t(value);
        } else if (arg == "--flight") {
            flight = uint32_t(value);
        } else if (arg == "--boost") {
            boost = uint32_t(value);
        } else if (arg == "--pace") {
            pace = uint32_t(value);
        } else if (arg == "--long-user") {
            long_user = uint32_t(value);
        } else if (arg == "--users-context") {
            users_context = uint32_t(value);
        } else if (arg == "--index-every") {
            index_every = uint32_t(value);
        } else if (arg == "--first-index") {
            first_index = uint32_t(value);
        } else if (arg == "--sources") {
            sources = uint32_t(value);
        } else if (arg == "--run-users") {
            run_users = uint32_t(value);
        } else if (arg == "--run-chips") {
            run_chips = uint32_t(value);
        } else if (arg == "--picks-step") {
            picks_step = uint32_t(value);
        } else if (arg == "--picks-advance") {
            picks_advance = uint32_t(value);
        } else if (arg == "--picks-slots") {
            picks_slots = uint32_t(value);
        } else if (arg == "--route-stride") {
            route_stride = uint32_t(value);
        } else if (arg == "--shares-layer") {
            shares_layer = uint32_t(value);
        } else if (arg == "--shares-sections") {
            shares_sections = uint32_t(value);
        } else if (arg == "--engram") {
            engram = uint32_t(value);
        } else if (arg == "--engram2") {
            engram2 = uint32_t(value);
        } else if (arg == "--engram-check") {
            engram_check = uint32_t(value);
        } else if (arg == "--user-rows") {
            user_rows = uint32_t(value);
        } else if (arg == "--wave-rows") {
            wave_rows = uint32_t(value);
            if (wave_rows == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--homes") {
            homes = uint32_t(value);
        } else if (arg == "--stream") {
            stream = uint32_t(value);
        } else if (arg == "--head-table") {
            head.table = uint32_t(value);
        } else if (arg == "--head-alone") {
            head.alone = uint32_t(value);
        } else if (arg == "--steps") {
            head.steps = uint32_t(value);
            if (head.steps == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--step-layers") {
            step_layers = uint32_t(value);
            if (step_layers == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--control") {
            head.control = uint32_t(value);
        } else if (arg == "--launch-lays") {
            head.launch_lays = uint32_t(value);
            if (head.launch_lays == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--route-counts") {
            head.route_counts = uint32_t(value);
            if (head.route_counts == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--steps-hold") {
            head.steps_hold = uint32_t(value);
            if (head.steps_hold == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--steps-end-held") {
            head.steps_end_held = uint32_t(value);
            if (head.steps_end_held == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--deal-steps") {
            deal_steps = uint32_t(value);
            if (deal_steps == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--idle-chips") {
            idle_chips = uint32_t(value);
            if (idle_chips == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--turn-blocks") {
            turn_blocks = uint32_t(value);
            if (turn_blocks == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--turn-ids") {
            turn_ids = uint32_t(value);
            if (turn_ids == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--quiet-pairs") {
            quiet_pairs = uint32_t(value);
            if (quiet_pairs == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--carry-reach") {
            carry_reach = uint32_t(value);
            if (carry_reach == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--carry-context") {
            carry_context = uint32_t(value);
            if (carry_context == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--kept-pages") {
            kept_pages = uint32_t(value);
            if (kept_pages == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--compare-every") {
            compare_every = uint32_t(value);
            if (compare_every == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--stagger") {
            stagger = uint32_t(value);
        } else if (arg == "--levers") {
            levers = uint32_t(value);
        } else if (arg == "--farm-guess") {
            farm_guess = true;
            farm_guess_step = uint32_t(value);
        } else if (arg == "--farm-ahead-wait") {
            farm_ahead_us = uint32_t(value);
        } else if (arg == "--farm-unit") {
            farm_unit = uint32_t(value);
        } else if (arg == "--farm-guess-fill") {
            farm_guess_fill = uint32_t(value);
        } else if (arg == "--pool-room") {
            pool_room = uint32_t(value);
            if (pool_room == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--collect-room") {
            collect_room = uint32_t(value);
            if (collect_room == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--emit-room") {
            emit_room = uint32_t(value);
            if (emit_room == 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (arg == "--tied-keys") {
            tied_keys = uint32_t(value);
            if (tied_keys == 0) {
                usage(argv[0]);
                return 2;
            }
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (pace == 0 || stagger <= 50u || stagger > 100u || index_every == 0 || sources == 0 ||
        shares.empty() != (shares_layer == UINT32_MAX) || (shares.empty() && shares_sections != UINT32_MAX) ||
        (!loaded.empty() && (shares.empty() || shares_sections != UINT32_MAX))) {
        usage(argv[0]);
        return 2;
    }
    // The passes before the release's layers 1 and 14: with a start a pass has its attention's layer's number.
    if (engram == UINT32_MAX) {
        engram = start ? 1u : 0u;
    }
    if (engram2 == UINT32_MAX) {
        engram2 = start ? 14u : 13u;
    }
    try {
        if (slots && (scheduled || engram_check != UINT32_MAX)) {
            throw std::runtime_error("dsv41 step: --loaded-slots takes no --index-every, --first-index, --sources or "
                                     "--engram-check: its schedule is the model's, from what each layer ships, and "
                                     "its check launch the run's passes with --engram's and --engram2's adds");
        }
        head.state_sampling = dsv41_state_sampling(state_temperature, state_seed);
        head.filters = dsv41_head_filters(head_filters);
        head.carry_fresh = dsv41_carry_fresh(carry_fresh);
        head.steps_cut = dsv41_steps_cut(steps_cut);
        head.steps_delta = dsv41_steps_delta(steps_delta);
        head.state_ask = dsv41_state_ask(state_limit, state_stop, state_entry);
        head.state_edits = dsv41_state_edits(state_ban, state_force, state_near);
        head.state_forced = dsv41_forced_count("--state-forced", state_forced);
        head.state_poison = dsv41_state_poison(state_poison);
        head.user_forced = dsv41_forced_count("--user-forced", user_forced);
        head.latch = dsv41_latch_options(latch, latch_seat);
        run({
            .chips = chips,
            .users = users,
            .layers = layers,
            .flight = flight,
            .boost = boost,
            .pace = pace,
            .stagger = stagger * 256u / 100u,
            .long_user = long_user,
            .users_context = users_context,
            .index_every = index_every,
            .first_index = first_index,
            .sources = sources,
            .compare_every = compare_every,
            .run_users = run_users,
            .run_chips = run_chips,
            .picks = picks,
            .picks_step = picks_step,
            .picks_advance = picks_advance,
            .picks_slots = picks_slots,
            .route_stride = route_stride,
            .shares = shares,
            .shares_layer = shares_layer,
            .shares_sections = shares_sections == UINT32_MAX ? shares_layer : shares_sections,
            .loaded = loaded,
            .slots = slots,
            .engram = engram,
            .engram2 = engram2,
            .engram_check = engram_check == UINT32_MAX ? 0u : engram_check,
            .user_rows = user_rows,
            .wave_rows = wave_rows,
            .homes = homes,
            .stream = stream,
            .start = start,
            .end = end,
            .rings = rings,
            .draft = draft,
            .step_layers = step_layers,
            .deal_steps = deal_steps,
            .carry_reach = carry_reach,
            .carry_context = carry_context,
            .kept_pages = kept_pages,
            .head = head,
            .routes = routes,
            .expert_places = expert_places,
            .expert_places_any_rows = expert_places_any_rows,
            .state = state,
            .text = text,
            .alike_keys = alike_keys,
            .clustered_keys = clustered_keys,
            .pool_room = pool_room,
            .collect_room = collect_room,
            .tied_keys = tied_keys,
            .emit_room = emit_room,
            .hold = hold,
            .draft_dump = draft_dump,
            .draft_device_dump = draft_device_dump,
            .draft_other_gate = draft_other_gate,
            .rings_state = rings_state,
            .poison = poison,
            .states = states,
            .arrive_listen = arrive_listen,
            .arrive_secret = arrive_secret,
            .arrive_limits = arrive_limits,
            .arrive_waiting = arrive_waiting,
            .arrive_images = arrive_images,
            .unrouted = unrouted,
            .pairs = pairs,
            .turn = turn,
            .turn_blocks = turn_blocks,
            .turn_ids = turn_ids,
            .ids = ids,
            .state_dump = state_dump,
            .idle_chips = idle_chips,
            .quiet_pairs = quiet_pairs,
            .no_lookups = no_lookups,
            .levers = levers,
            .farm_guess = farm_guess,
            .farm_guess_kept = farm_guess_kept,
            .farm_guess_step = farm_guess_step,
            .farm_ahead_us = farm_ahead_us,
            .farm_unit = farm_unit,
            .farm_guess_fill = farm_guess_fill,
            .farm_shares = farm_shares,
            .farm_lay = farm_lay,
        });
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-serve ... --device --launch-ms MS --stop-ms MS ... -- STEP_BENCH_FLAGS: the server on a Galaxy
// (dsv41_galaxy.h). The words after `--` are the line of the launch it serves, dsv41-step-bench --device's own flags
// as that command reads them: the twin's line of a free looped launch on a load's slots, whose --state names the one
// user served and whose --steps is a served launch's steps. Without --device the fake's server. With
// --once before the `--` no server: that device's one lay and one launch of a request its flags write.
int dsv41_serve_device_main(int argc, char **argv) {
    char **const end = argv + argc;
    char **const split = std::find_if(argv, end, [](const char *word) { return std::string_view(word) == "--"; });
    char command[] = "dsv41-step-bench", device[] = "--device";
    std::vector<char *> line{argv[0], command, device};
    line.insert(line.end(), split == end ? end : split + 1, end);
    const Dsv41GalaxyMaker galaxy = [&]() -> std::unique_ptr<Dsv41GalaxySeam> {
        if (split == end) {
            throw std::invalid_argument("--device takes the step bench's line of its launch after `--`");
        }
        std::optional<Dsv41StepOptions> options;
        const int parsed =
            dsv41_step_main(int(line.size()), line.data(), [&](const Dsv41StepOptions &o) { options = o; });
        if (parsed != 0 || !options) {
            throw std::invalid_argument("--device: the step bench's line after `--` is refused");
        }
        return dsv41_galaxy_bench_seam(*options);
    };
    return dsv41_serve_main(int(split - argv), argv, galaxy);
}

// tt-lab dsv41-sfpu-gap --device [--chip N] --producers MASK --readers MASK --gaps MASK --fillers MASK --issues MASK
// --load MASK --launches N --passes N --worker N --workers N: the SFPU gap bench's sweep (Dsv41SfpuGapSweep), a line
// a variant.
int dsv41_sfpu_gap_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    static const char *const names[] = {"--producers", "--readers",  "--gaps",   "--fillers", "--issues",
                                        "--load",      "--launches", "--passes", "--worker",  "--workers"};
    std::map<std::string, size_t> args;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if ((arg != "--chip" && std::find(std::begin(names), std::end(names), arg) == std::end(names)) ||
            i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX ||
            !args.emplace(arg, value).second) {
            usage(argv[0]);
            return 2;
        }
    }
    uint32_t values[std::size(names)];
    for (size_t i = 0; i < std::size(names); ++i) {
        if (!args.count(names[i])) {
            usage(argv[0]);
            return 2;
        }
        values[i] = uint32_t(args[names[i]]);
    }
    try {
        run_dsv41_sfpu_gap(args["--chip"], {values[0], values[1], values[2], values[3], values[4], values[5], values[6],
                                            values[7], values[8], values[9]});
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-tile-test --device [--float | --dots]: the Galaxy's worker tiles' self-test, a line a failing tile;
// with --float its float case alone, with --dots its dots case alone.
int dsv41_tile_test_main(int argc, char **argv) {
    const std::string option = argc == 4 ? argv[3] : "";
    if (argc < 3 || argc > 4 || std::string(argv[2]) != "--device" ||
        (argc == 4 && option != "--float" && option != "--dots")) {
        usage(argv[0]);
        return 2;
    }
    Dsv41TileTestCase test_case = Dsv41TileTestCase::Cores;
    if (option == "--float") {
        test_case = Dsv41TileTestCase::Float;
    } else if (option == "--dots") {
        test_case = Dsv41TileTestCase::Dots;
    }
    try {
        run_dsv41_tile_test(test_case);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-engram-bench --device [--refill]
int dsv41_engram_main(int argc, char **argv) {
    const bool refill = argc == 4 && std::string(argv[3]) == "--refill";
    if (argc < 3 || argc > 4 || std::string(argv[2]) != "--device" || (argc == 4 && !refill)) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_engram_bench(refill);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab dsv41-route-bench --device --users N [--waves N] [--row-bytes N]
int dsv41_route_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t users = 0, waves = 1, row_bytes = TT_DSV41_ROW_BYTES;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        const bool given = i + 1 < argc && (arg == "--users"       ? parse_size(argv[i + 1], &users)
                                            : arg == "--waves"     ? parse_size(argv[i + 1], &waves)
                                            : arg == "--row-bytes" ? parse_size(argv[i + 1], &row_bytes)
                                                                   : false);
        if (!given || users > UINT32_MAX || waves > UINT32_MAX || row_bytes > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    if (users == 0) {
        usage(argv[0]);
        return 2;
    }
    try {
        run_dsv41_route_bench(uint32_t(users), uint32_t(waves), uint32_t(row_bytes));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab pump-bench --device [--rows N] [--slots N] [--row-bytes N] [--line N] [--ring N] [--users N | --combine N |
// --block-a2a N | --block-grid N] [--ag8 N [--group ROWS --gap NS]]
int pump_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t rows = 32, slots = 32, row_bytes = TT_DSV41_ROW_BYTES, line = 1, ring = 1, users = 0, ag8 = 0, group = 0,
           gap = 0;
    PumpCast cast = PumpCast::line;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        const PumpCast as = arg == "--users"        ? PumpCast::dispatch
                            : arg == "--combine"    ? PumpCast::combine
                            : arg == "--block-a2a"  ? PumpCast::block_a2a
                            : arg == "--block-grid" ? PumpCast::block_grid
                                                    : PumpCast::line;
        if (as != PumpCast::line && cast != PumpCast::line) {
            usage(argv[0]);
            return 2;
        }
        if (as != PumpCast::line) {
            cast = as;
        }
        const bool given = i + 1 < argc && (arg == "--rows"        ? parse_size(argv[i + 1], &rows)
                                            : arg == "--slots"     ? parse_size(argv[i + 1], &slots)
                                            : arg == "--row-bytes" ? parse_size(argv[i + 1], &row_bytes)
                                            : arg == "--line"      ? parse_size(argv[i + 1], &line)
                                            : arg == "--ring"      ? parse_size(argv[i + 1], &ring)
                                            : arg == "--ag8"       ? parse_size(argv[i + 1], &ag8)
                                            : arg == "--group"     ? parse_size(argv[i + 1], &group)
                                            : arg == "--gap"       ? parse_size(argv[i + 1], &gap)
                                            : as != PumpCast::line ? parse_size(argv[i + 1], &users)
                                                                   : false);
        if (!given || rows > UINT32_MAX || slots > UINT32_MAX || row_bytes > UINT32_MAX || line > UINT32_MAX ||
            ring > UINT32_MAX || users > UINT32_MAX || ag8 > UINT32_MAX || group > UINT32_MAX || gap > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
    }
    if (ag8 && cast == PumpCast::line) {
        cast = PumpCast::none;
    }
    try {
        // The combine's pieces are halves of a BF16 row.
        run_pump_bench(uint32_t(rows), uint32_t(slots),
                       cast == PumpCast::combine ? uint32_t(TT_DSV41_DIM * sizeof(uint16_t) / 2u) : uint32_t(row_bytes),
                       uint32_t(line), uint32_t(ring), uint32_t(users), cast, uint32_t(ag8), uint32_t(group),
                       uint32_t(gap));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab compose-bench --device [--chip N] [--users N] [--context N]
int compose_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t chip = 0;
    uint32_t users = 32, context = 4096;
    for (int i = 3; i < argc; i += 2) {
        const std::string arg = argv[i];
        size_t value = 0;
        if ((arg != "--chip" && arg != "--users" && arg != "--context") || i + 1 >= argc ||
            !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (arg == "--chip") {
            chip = value;
        } else {
            (arg == "--users" ? users : context) = uint32_t(value);
        }
    }
    try {
        run_ep32_compose_bench(chip, users, context);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab attn-bench --device [--positions N]... [--users N] [--context N] [--mixed] [--window]
int attn_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    std::vector<uint32_t> positions;
    uint32_t users = 32, context = 4096;
    bool mixed = false, window = false;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mixed" || arg == "--window") {
            (arg == "--mixed" ? mixed : window) = true;
            continue;
        }
        size_t value = 0;
        if ((arg != "--positions" && arg != "--users" && arg != "--context") || i + 1 >= argc ||
            !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (arg == "--positions") {
            positions.push_back(uint32_t(value));
        } else {
            (arg == "--users" ? users : context) = uint32_t(value);
        }
        ++i;
    }
    if (positions.empty()) {
        positions = {16, 77, 128};
    }
    try {
        run_ep32_attn_bench(positions, users, context, mixed, window);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

// tt-lab overlap-bench --device [--tokens N] [--repeats N] [--bytes N] [--iterations N] [--slot N]
int overlap_main(int argc, char **argv) {
    if (argc < 3 || std::string(argv[2]) != "--device") {
        usage(argv[0]);
        return 2;
    }
    size_t tokens = 4, repeats = 1, bytes = 3072, iterations = 2, slot = 32784;
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        size_t value = 0;
        if (i + 1 >= argc || !parse_size(argv[i + 1], &value) || value > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        if (argument == "--tokens") {
            tokens = value;
        } else if (argument == "--repeats") {
            repeats = value;
        } else if (argument == "--bytes") {
            bytes = value;
        } else if (argument == "--iterations") {
            iterations = value;
        } else if (argument == "--slot") {
            slot = value;
        } else {
            usage(argv[0]);
            return 2;
        }
        ++i;
    }
    try {
        run_ep32_overlap_bench(uint32_t(tokens), uint32_t(repeats), uint32_t(bytes), uint32_t(slot),
                               uint32_t(iterations));
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

void print_tokens(const std::string &prompt, const std::vector<int32_t> &tokens) {
    std::cout << "prompt: " << prompt << "\ntokens (" << tokens.size() << "): [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) {
            std::cout << ", ";
        }
        std::cout << tokens[i];
    }
    std::cout << "]\n";
}

} // namespace

int main(int argc, char **argv) {
    const char *model_path = nullptr;
    const char *output_path = nullptr;
    const char *prompt = nullptr;
    bool predict_set = false;
    size_t predict = 0;
    const char *sim_path = nullptr;
    bool device_proxy = false;
    bool check = false;
    bool dsl = false;
    bool profile = false;
    const char *ttq_path = nullptr;
    size_t debug_layers = 0;
    size_t shard_count = 1;
    std::string dump_directory;
    bool device = false;

    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        usage(argv[0]);
        return 0;
    }
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    const std::string command = argv[1];
    if (command == "dsl-check") {
        return dsl_check_main(argc, argv);
    }
    if (command == "expert-bench") {
        return expert_main(argc, argv);
    }
    if (command == "requant" && argc >= 3 && std::string(argv[2]) == "--dsv41") {
        return dsv41_requant_main(argc, argv);
    }
    if (command == "dsv41-row") {
        return dsv41_row_main(argc, argv);
    }
    if (command == "dsv41-state") {
        return dsv41_state_main(argc, argv);
    }
    if (command == "dsv41-state-send") {
        return dsv41_state_send_main(argc, argv);
    }
    if (command == "dsv41-state-arrive") {
        return dsv41_state_arrive_main(argc, argv);
    }
    if (command == "npf-serve") {
        return npf_serve_main(argc, argv);
    }
    if (command == "npf-ask") {
        return npf_ask_main(argc, argv);
    }
    if (command == "dsv41-march") {
        return dsv41_march_main(argc, argv);
    }
    if (command == "dsv41-draft-row") {
        return dsv41_draft_row_main(argc, argv);
    }
    if (command == "dsv41-load") {
        return dsv41_load_main(argc, argv);
    }
    if (command == "dsv41-matmul-bench") {
        return chip_bench_main(argc, argv, run_dsv41_matmul_bench);
    }
    if (command == "dsv41-xslice-bench") {
        return chip_bench_main(argc, argv, run_dsv41_xslice_bench);
    }
    if (command == "dsv41-xslice-engine-bench") {
        return dsv41_xslice_engine_main(argc, argv);
    }
    if (command == "dsv41-prefill-unit-bench") {
        return chip_bench_main(argc, argv, run_dsv41_prefill_unit_bench);
    }
    if (command == "npf-unit-bench") {
        return chip_bench_main(argc, argv, run_npf_unit_bench);
    }
    if (command == "npf-router-bench") {
        return chip_bench_main(argc, argv, run_npf_router_bench);
    }
    if (command == "npf-site-bench") {
        return chip_bench_main(argc, argv, run_npf_site_bench);
    }
    if (command == "npf-mix-bench") {
        return chip_bench_main(argc, argv, run_npf_mix_bench);
    }
    if (command == "npf-q-bench") {
        return chip_bench_main(argc, argv, run_npf_q_bench);
    }
    if (command == "npf-core-bench") {
        return chip_bench_main(argc, argv, run_npf_core_bench);
    }
    if (command == "npf-compress-bench") {
        return chip_bench_main(argc, argv, run_npf_compress_bench);
    }
    if (command == "npf-embed-bench") {
        return chip_bench_main(argc, argv, run_npf_embed_bench);
    }
    if (command == "npf-replay-bench" && (argc == 25 || argc == 26) && std::string(argv[2]) == "--device") {
        size_t requests = 0, rows = 0, margin = 0, scan_chip = 0, places = 0, checked = 0, lag = 0, kept = 0,
               copies = 0, host = 0, gap = 0, pool = 0, flight = 0, images = 0, stream = 0, behind = 0, wkv_lanes = 0;
        const std::string second = argv[8], tables = argv[13], layers = argv[14];
        if (!parse_size(argv[5], &requests) || !parse_size(argv[6], &rows) || !parse_size(argv[7], &margin) ||
            !parse_size(argv[9], &scan_chip) || !parse_size(argv[10], &places) || !parse_size(argv[11], &checked) ||
            !parse_size(argv[12], &lag) || !parse_size(argv[15], &kept) || kept > UINT32_MAX ||
            !parse_size(argv[16], &copies) || copies == 0 || copies > UINT32_MAX || lag > UINT32_MAX ||
            !parse_size(argv[17], &host) || !parse_size(argv[18], &gap) || gap > UINT32_MAX ||
            !parse_size(argv[19], &pool) || !parse_size(argv[20], &flight) || flight > UINT32_MAX ||
            !parse_size(argv[21], &images) || images > UINT32_MAX || !parse_size(argv[22], &stream) ||
            stream > UINT32_MAX || !parse_size(argv[23], &behind) || behind > UINT32_MAX ||
            !parse_size(argv[24], &wkv_lanes) || wkv_lanes > UINT32_MAX || (!stream && wkv_lanes != 1u) ||
            requests > UINT32_MAX || rows > UINT32_MAX || margin > UINT32_MAX || scan_chip > UINT32_MAX ||
            places > UINT32_MAX || checked > UINT32_MAX || (second != "cold" && second != "again") ||
            (tables != "posted" && tables != "ahead") || (layers != "real" && layers != "random") ||
            (layers == "random" && checked != 0)) {
            usage(argv[0]);
            return 2;
        }
        try {
            if (stream) {
                set_npf_streams(uint32_t(rows), uint32_t(stream), uint32_t(behind), uint32_t(wkv_lanes));
            }
            run_npf_replay_bench(argv[3], argv[4], uint32_t(requests), uint32_t(rows), uint32_t(margin),
                                 second == "again", uint32_t(scan_chip), uint32_t(places), uint32_t(checked),
                                 uint32_t(lag), tables == "ahead", layers == "random", uint32_t(kept), uint32_t(copies),
                                 host, uint32_t(gap), pool, uint32_t(flight), uint32_t(images),
                                 argc == 26 ? argv[25] : "");
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (command == "npf-live-bench" && (argc == 18 || argc == 19) && std::string(argv[2]) == "--device") {
        // REQUESTS EVERY_MS PASSES ROWS MARGIN SCAN_CHIP_TILES PLACES KEPT POOL FLIGHT STREAM BEHIND WKV_LANES.
        size_t numbers[13] = {};
        bool ok = true;
        for (size_t i = 0; i < std::size(numbers); ++i) {
            ok = ok && parse_size(argv[5 + i], &numbers[i]) && (i == 8u || numbers[i] <= UINT32_MAX);
        }
        if (!ok) {
            usage(argv[0]);
            return 2;
        }
        try {
            set_npf_streams(uint32_t(numbers[3]), uint32_t(numbers[10]), uint32_t(numbers[11]), uint32_t(numbers[12]));
            run_npf_live_bench(argv[3], argv[4], uint32_t(numbers[0]), uint32_t(numbers[1]), uint32_t(numbers[2]),
                               uint32_t(numbers[3]), uint32_t(numbers[4]), uint32_t(numbers[5]), uint32_t(numbers[6]),
                               uint32_t(numbers[7]), numbers[8], uint32_t(numbers[9]), argc == 19 ? argv[18] : "");
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (command == "npf-trace-bench" && argc == 10 && std::string(argv[2]) == "--device") {
        size_t numbers[5] = {};
        bool ok = true;
        for (size_t i = 0; i < std::size(numbers); ++i) {
            ok = ok && parse_size(argv[5 + i], &numbers[i]) && numbers[i] <= UINT32_MAX;
        }
        if (!ok) {
            usage(argv[0]);
            return 2;
        }
        try {
            run_npf_trace_bench(argv[3], argv[4], uint32_t(numbers[0]), uint32_t(numbers[1]), uint32_t(numbers[2]),
                                uint32_t(numbers[3]), uint32_t(numbers[4]));
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    const bool tower_device = argc == 7 && std::string(argv[2]) == "--device";
    if (command == "npf-tower-bench" && (argc == 4 || tower_device)) {
        size_t chip = 0, blocks = 0;
        if (tower_device && (!parse_size(argv[3], &chip) || !parse_size(argv[6], &blocks) || blocks > UINT32_MAX)) {
            usage(argv[0]);
            return 2;
        }
        try {
            if (tower_device) {
                run_npf_tower_device_bench(chip, argv[4], argv[5], uint32_t(blocks));
                return 0;
            }
            run_npf_tower_bench(argv[2], argv[3]);
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    const bool prompt_bench = command == "npf-real-prompt-bench";
    if ((command == "npf-real-dump-bench" || prompt_bench) && argc == 6 && std::string(argv[2]) == "--device") {
        size_t layer = 0;
        if (!parse_size(argv[5], &layer) || layer > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        try {
            if (prompt_bench) {
                run_npf_real_prompt_bench(argv[3], argv[4], uint32_t(layer));
                return 0;
            }
            run_npf_real_dump_bench(0u, argv[3], argv[4], uint32_t(layer));
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (command == "npf-real-attn-check" && argc == 4) {
        size_t layer = 0;
        if (!parse_size(argv[3], &layer) || layer > UINT32_MAX) {
            usage(argv[0]);
            return 2;
        }
        try {
            run_npf_real_attn_check(argv[2], uint32_t(layer));
        } catch (const std::exception &e) {
            std::cerr << "error: " << e.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (command == "npf-real-ffn-bench" || command == "npf-real-layer-bench") {
        return npf_real_main(argc, argv, command == "npf-real-layer-bench");
    }
    if (command == "npf-tables-bench") {
        return npf_tables_main(argc, argv);
    }
    if (command == "npf-lookup-bench") {
        return chip_bench_main(argc, argv, run_npf_lookup_bench);
    }
    if (command == "npf-scan-bench") {
        return chip_bench_main(argc, argv, run_npf_scan_bench);
    }
    if (command == "npf-rows-bench") {
        return chip_bench_main(argc, argv, run_npf_rows_bench);
    }
    if (command == "npf-agentx-bench") {
        return npf_agentx_main(argc, argv);
    }
    if (command == "npf-pipe-bench") {
        return npf_pipe_main(argc, argv);
    }
    if (command == "npf-compose-bench") {
        return npf_compose_main(argc, argv);
    }
    if (command == "npf-o-bench") {
        return chip_bench_main(argc, argv, run_npf_o_bench);
    }
    if (command == "npf-hop-bench") {
        return chip_bench_main(argc, argv, run_npf_hop_bench);
    }
    if (command == "npf-sum-bench") {
        return npf_sum_main(argc, argv);
    }
    if (command == "npf-stage-bench") {
        return npf_stage_main(argc, argv);
    }
    if (command == "npf-cast-bench") {
        return npf_cast_main(argc, argv);
    }
    if (command == "npf-inplace-bench") {
        return npf_inplace_main(argc, argv);
    }
    if (command == "npf-ffn-bench") {
        return npf_layer_main(argc, argv, false);
    }
    if (command == "npf-layer-bench") {
        return npf_layer_main(argc, argv, true);
    }
    if (command == "dsv41-attn-bench") {
        return chip_bench_main(argc, argv, run_dsv41_attn_bench);
    }
    if (command == "dsv41-kth-bench") {
        return chip_bench_main(argc, argv, run_dsv41_kth_bench);
    }
    if (command == "dsv41-index-bench") {
        return chip_bench_main(argc, argv, run_dsv41_index_bench);
    }
    if (command == "dsv41-mhc-bench") {
        return chip_bench_main(argc, argv, run_dsv41_mhc_bench);
    }
    if (command == "dsv41-sfpu-gap") {
        return dsv41_sfpu_gap_main(argc, argv);
    }
    if (command == "dsv41-tile-test") {
        return dsv41_tile_test_main(argc, argv);
    }
    if (command == "dsv41-head-bench") {
        return dsv41_head_main(argc, argv);
    }
    if (command == "dsv41-sample-bench") {
        return chip_bench_main(argc, argv, run_dsv41_sample_bench);
    }
    if (command == "dsv41-prefill-bench") {
        return dsv41_prefill_main(argc, argv);
    }
    if (command == "dsv41-prefill-run-bench") {
        return dsv41_prefill_run_main(argc, argv);
    }
    if (command == "dsv41-prefill-pass-bench") {
        return dsv41_prefill_pass_main(argc, argv);
    }
    if (command == "dsv41-prefill-make") {
        return dsv41_prefill_make_main(argc, argv);
    }
    if (command == "dsv41-prefill-serve") {
        return dsv41_prefill_serve_main(argc, argv);
    }
    if (command == "npf-inplace-serve") {
        return npf_inplace_serve_main(argc, argv);
    }
    if (command == "dsv41-prefill-load") {
        return dsv41_prefill_load_main(argc, argv);
    }
    if (command == "dsv41-prefill-o-bench") {
        return dsv41_prefill_o_main(argc, argv);
    }
    if (command == "dsv41-prefill-scan-bench") {
        return dsv41_prefill_scan_main(argc, argv);
    }
    if (command == "dsv41-prefill-scan8-bench") {
        return dsv41_prefill_scan8_main(argc, argv);
    }
    if (command == "dsv41-moe-bench") {
        return dsv41_moe_main(argc, argv);
    }
    if (command == "dsv41-step-bench") {
        return dsv41_step_main(argc, argv, run_dsv41_step_bench);
    }
    if (command == "dsv41-engram-bench") {
        return dsv41_engram_main(argc, argv);
    }
    if (command == "dsv41-route-bench") {
        return dsv41_route_main(argc, argv);
    }
    if (command == "dsv41-serve") {
        return dsv41_serve_device_main(argc, argv);
    }
    if (command == "dsv41-front") {
        return dsv41_front_main(argc, argv, dsv41_handoff_file_rules);
    }
    if (command == "dsv41-kv-serve") {
        return dsv41_kv_serve_main(argc, argv);
    }
    if (command == "dsv41-image-check") {
        return dsv41_image_check_main(argc, argv);
    }
    if (command == "dsv41-tower-bench") {
        return dsv41_tower_bench_main(argc, argv);
    }
    if (command == "dsv41-tower-serve") {
        return dsv41_tower_serve_main(argc, argv);
    }
    if (command == "dsv41-tower-ask") {
        return dsv41_tower_ask_main(argc, argv);
    }
    if (command == "npf-ids") {
        return npf_ids_main(argc, argv);
    }
    if (command == "npf-replay") {
        return npf_replay_main(argc, argv);
    }
    if (command == "pump-bench") {
        return pump_main(argc, argv);
    }
    if (command == "owner-bench") {
        return chip_bench_main(argc, argv, run_ep32_owner_bench);
    }
    if (command == "owner-combine-bench") {
        return chip_bench_main(argc, argv, run_ep32_owner_combine_bench);
    }
    if (command == "qkv-bench") {
        return chip_bench_main(argc, argv, run_ep32_qkv_bench);
    }
    if (command == "o-bench") {
        return chip_bench_main(argc, argv, run_ep32_o_bench);
    }
    if (command == "head-bench") {
        return chip_bench_main(argc, argv, run_ep32_head_bench);
    }
    if (command == "compose-bench") {
        return compose_main(argc, argv);
    }
    if (command == "rs8-bench") {
        return rs8_main(argc, argv);
    }
    if (command == "route-bench") {
        return route_main(argc, argv);
    }
    if (command == "block-bench") {
        return grid_bench_main(argc, argv, run_ep32_block_bench);
    }
    if (command == "ep32-l1-map") {
        const bool waves = argc == 3 && std::string(argv[2]) == "--waves";
        if (argc > 3 || (argc == 3 && !waves)) {
            usage(argv[0]);
        }
        print_ep32_l1_map(waves);
        return 0;
    }
    if (command == "dispatch-bench") {
        return moe_grid_bench_main(argc, argv, run_ep32_dispatch_bench);
    }
    if (command == "combine-bench") {
        return grid_bench_main(argc, argv, run_ep32_combine_bench);
    }
    if (command == "token-pack-bench") {
        return chip_bench_main(argc, argv, run_ep32_token_pack_bench);
    }
    if (command == "wave-layer-bench") {
        return wave_layer_main(argc, argv);
    }
    if (command == "sized-dispatch-moe-bench") {
        return sized_dispatch_moe_main(argc, argv, false);
    }
    if (command == "routed-dispatch-moe-bench") {
        return sized_dispatch_moe_main(argc, argv, true);
    }
    if (command == "sized-dispatch-bench") {
        return grid_bench_main(argc, argv, run_ep32_sized_dispatch_bench);
    }
    if (command == "moe-combine-bench") {
        return moe_grid_bench_main(argc, argv, [](const Ep32MoeShape &s) { run_ep32_moe_combine_bench(s, false); });
    }
    if (command == "routed-moe-combine-bench") {
        return moe_grid_bench_main(argc, argv, [](const Ep32MoeShape &s) { run_ep32_moe_combine_bench(s, true); });
    }
    if (command == "moe-layer-bench") {
        return moe_layer_main(argc, argv, false);
    }
    if (command == "routed-moe-layer-bench") {
        return moe_layer_main(argc, argv, true);
    }
    if (command == "layer-bench") {
        return layer_main(argc, argv);
    }
    if (command == "ep32-generate") {
        return ep32_generate_main(argc, argv);
    }
    if (command == "attn-bench") {
        return attn_main(argc, argv);
    }
    if (command == "overlap-bench") {
        return overlap_main(argc, argv);
    }
    if (command == "dram-bench") {
        return dram_main(argc, argv);
    }
    if (command == "host-read-bench") {
        return host_read_main(argc, argv);
    }
    if (command == "mcast-stress") {
        return mcast_stress_main(argc, argv);
    }
    if (command == "eth-scan" || command == "eth-bench" || command == "eth-a2a" || command == "eth-ag") {
        return eth_main(argc, argv);
    }
    if (command != "run" && command != "inspect" && command != "requant" && command != "tokenize") {
        std::cerr << "unknown command: " << command << '\n';
        usage(argv[0]);
        return 2;
    }

    for (int i = 2; i < argc; ++i) {
        const std::string argument = argv[i];
        if ((argument == "-m" || argument == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((argument == "-o" || argument == "--output") && i + 1 < argc) {
            if (command != "requant") {
                std::cerr << argument << " is only valid for 'requant'\n";
                usage(argv[0]);
                return 2;
            }
            output_path = argv[++i];
        } else if ((argument == "-p" || argument == "--prompt") && i + 1 < argc) {
            prompt = argv[++i];
        } else if ((argument == "-n" || argument == "--predict" || argument == "--n-predict") && i + 1 < argc) {
            if (command != "run") {
                std::cerr << argument << " is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            const std::string value = argv[++i];
            if (!parse_size(value, &predict)) {
                std::cerr << "invalid token count: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
            predict_set = true;
        } else if (argument == "--dump-tensors" && i + 1 < argc) {
            if (command != "run") {
                std::cerr << "--dump-tensors is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            dump_directory = argv[++i];
        } else if (argument == "--sim" && i + 1 < argc) {
            if (command != "run") {
                std::cerr << "--sim is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            sim_path = argv[++i];
        } else if (argument == "--device-proxy") {
            if (command != "run") {
                std::cerr << "--device-proxy is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            device_proxy = true;
        } else if (argument == "--check") {
            if (command != "run") {
                std::cerr << "--check is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            check = true;
        } else if (argument == "--dsl") {
            if (command != "run") {
                std::cerr << "--dsl is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            dsl = true;
        } else if (argument == "--device") {
            if (command != "run") {
                std::cerr << "--device is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            device = true;
        } else if (argument == "--ttq" && i + 1 < argc) {
            if (command != "run") {
                std::cerr << "--ttq is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            ttq_path = argv[++i];
        } else if (argument == "--debug-layers" && i + 1 < argc) {
            if (command != "run") {
                std::cerr << "--debug-layers is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            const std::string value = argv[++i];
            if (!parse_size(value, &debug_layers)) {
                std::cerr << "invalid debug layer count: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
        } else if (argument == "--profile") {
            if (command != "run") {
                std::cerr << "--profile is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            profile = true;
        } else if (argument == "--tiles" && i + 1 < argc) {
            if (command != "run") {
                std::cerr << "--tiles is only valid for 'run'\n";
                usage(argv[0]);
                return 2;
            }
            const std::string value = argv[++i];
            if (!parse_size(value, &shard_count)) {
                std::cerr << "invalid tile count: " << value << '\n';
                usage(argv[0]);
                return 2;
            }
        } else if (argument == "-h" || argument == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::cerr << "unknown or incomplete option: " << argument << '\n';
            usage(argv[0]);
            return 2;
        }
    }
    if (!model_path) {
        usage(argv[0]);
        return 2;
    }
    if (command != "inspect" && command != "requant" && !prompt) {
        usage(argv[0]);
        return 2;
    }
    if ((command == "inspect" || command == "requant") && prompt) {
        std::cerr << "-p/--prompt is not valid for '" << command << "'\n";
        usage(argv[0]);
        return 2;
    }
    if (command != "requant" && output_path) {
        std::cerr << "-o/--output is only valid for 'requant'\n";
        usage(argv[0]);
        return 2;
    }
    if (command == "requant" && !output_path) {
        usage(argv[0]);
        return 2;
    }

    try {
        GgufFile file(model_path);
        if (command == "inspect") {
            GptOssModel validated_model(file);
            (void)validated_model;
            print_info(file);
            return 0;
        }
        if (command == "requant") {
            write_requant(output_path, file);
            return 0;
        }
        if (command == "tokenize") {
            Tokenizer tokenizer(file);
            print_tokens(prompt, tokenizer.encode(prompt));
            return 0;
        }
        if (command == "run") {
            Tokenizer tokenizer(file);
            const std::string formatted_prompt = harmony_prompt(prompt);
            const std::vector<int32_t> prompt_tokens = tokenizer.encode(formatted_prompt);
            if (prompt_tokens.size() > GptOssModel::context_length) {
                throw std::runtime_error("prompt exceeds the model context");
            }
            const size_t generation_limit = predict_set ? predict : GptOssModel::context_length - prompt_tokens.size();
            if (generation_limit > GptOssModel::context_length - prompt_tokens.size()) {
                throw std::runtime_error("prompt and generation exceed the model context");
            }
            if (debug_layers && !check) {
                throw std::runtime_error("--debug-layers is only valid with --check");
            }
            if (sim_path && device) {
                throw std::runtime_error("--sim and --device are mutually exclusive");
            }
            if (dsl && !(sim_path || device)) {
                throw std::runtime_error("--dsl requires --sim or --device");
            }
            if (dsl && profile && check) {
                throw std::runtime_error("--dsl --check does not support --profile");
            }
            if (check && !dump_directory.empty()) {
                throw std::runtime_error("--check cannot be combined with tensor dumps");
            }

            std::optional<TtFirmwareBackend> firmware_backend;
            if (sim_path) {
                firmware_backend = TtFirmwareBackend::sim;
            } else if (device) {
                firmware_backend = TtFirmwareBackend::silicon;
            }
            if (device_proxy && firmware_backend) {
                throw std::runtime_error("--device-proxy cannot be combined with --sim or --device");
            }
            if (shard_count != 1 && !firmware_backend) {
                throw std::runtime_error("--tiles is only valid with --sim or --device");
            }
            const TtMeshConfig mesh = {.shard_count = shard_count};
            if (profile) {
                if (!firmware_backend) {
                    throw std::runtime_error("--profile requires --sim or --device");
                }
                tt_enable_profiling();
            }
            if (check) {
                if (!device_proxy && !firmware_backend) {
                    throw std::runtime_error("--check requires --device-proxy, --sim, or --device");
                }
                if (!ttq_path) {
                    throw std::runtime_error("--check requires --ttq");
                }
                if (firmware_backend) {
                    if (prompt_tokens.empty()) {
                        throw std::runtime_error("TT firmware check needs at least one prompt token");
                    }
                    run_tt_firmware_proxy_check(*firmware_backend, sim_path, ttq_path, file, prompt_tokens[0],
                                                generation_limit, debug_layers, mesh, dsl);
                    return 0;
                }
                if (device_proxy) {
                    run_device_proxy_check(ttq_path, file, prompt_tokens.data(), prompt_tokens.size(), debug_layers);
                    return 0;
                }
            }
            if (firmware_backend) {
                if (!dump_directory.empty()) {
                    throw std::runtime_error("TT firmware inference cannot be combined with tensor dumps");
                }
                if (!ttq_path) {
                    throw std::runtime_error("TT firmware inference requires --ttq");
                }
                if (prompt_tokens.empty()) {
                    throw std::runtime_error("TT firmware inference needs at least one prompt token");
                }
                run_tt_firmware_inference(*firmware_backend, sim_path, ttq_path, file, tokenizer, formatted_prompt,
                                          prompt_tokens.data(), prompt_tokens.size(), generation_limit, mesh, dsl);
                return 0;
            }
            if (device_proxy) {
                if (!ttq_path) {
                    throw std::runtime_error("--device-proxy requires --ttq");
                }
                run_device_proxy_generation(ttq_path, file, tokenizer, formatted_prompt, prompt_tokens.data(),
                                            prompt_tokens.size(), generation_limit);
                return 0;
            }
            const size_t token_capacity = prompt_tokens.size() + generation_limit;
            GptOssModel model(file, token_capacity, dump_directory, prompt_tokens.size());
            const std::chrono::steady_clock::time_point prefill_begin = std::chrono::steady_clock::now();
            const float *logits = model.prefill(prompt_tokens.data(), prompt_tokens.size());
            const std::chrono::steady_clock::time_point prefill_end = std::chrono::steady_clock::now();
            std::cout << formatted_prompt << std::flush;
            const int32_t eos = int32_t(file.integer("tokenizer.ggml.eos_token_id"));
            std::array<char, 8192> decoded;
            size_t decoded_tokens = 0;
            size_t decode_evaluations = 0;
            double decode_seconds = 0.0;
            for (size_t i = 0; i < generation_limit; ++i) {
                const int32_t next = model.greedy(logits);
                if (next == eos) {
                    break;
                }
                ++decoded_tokens;
                const size_t decoded_size = tokenizer.decode_to(next, decoded.data(), decoded.size(), true);
                std::cout.write(decoded.data(), std::streamsize(decoded_size));
                std::cout << std::flush;
                if (i + 1 < generation_limit) {
                    const std::chrono::steady_clock::time_point decode_begin = std::chrono::steady_clock::now();
                    logits = model.forward(next, prompt_tokens.size() + i);
                    const std::chrono::steady_clock::time_point decode_end = std::chrono::steady_clock::now();
                    decode_seconds += elapsed_seconds(decode_begin, decode_end);
                    ++decode_evaluations;
                }
            }
            std::cout << '\n' << std::flush;
            const double prefill_seconds = elapsed_seconds(prefill_begin, prefill_end);
            std::fprintf(stderr, "prefill: %zu tokens, %.3f s, %.3f t/s\n", prompt_tokens.size(), prefill_seconds,
                         double(prompt_tokens.size()) / prefill_seconds);
            std::fprintf(stderr, "generated: %zu tokens\n", decoded_tokens);
            if (decode_evaluations > 0) {
                std::fprintf(stderr, "decode: %zu evals, %.3f s, %.3f t/s\n", decode_evaluations, decode_seconds,
                             double(decode_evaluations) / decode_seconds);
            } else {
                std::fprintf(stderr, "decode: 0 evals, 0.000 s, n/a t/s\n");
            }
            return 0;
        }
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

# deepseek-v4.1-flash

An inference engine for [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on
Tenstorrent Blackhole Galaxy servers: device firmware, host engine, prefill, decode and the serving stack around
them.

## Overview

This repository is one *world* in the sense of [the post it accompanies](https://tenstorrent.com/developers/blog/intercepting-future-more-intelligent-models):
everything that runs at inference time for one model on one machine, from the firmware on every core to the HTTP
endpoint, with no framework or shared runtime underneath. The post explains why we build this way: agents get the
full expressivity of the hardware, the whole stack is regenerated for each target from a spec, and benchmarks and
evals take the place of line-by-line review. The source is published as it serves and is not developed in this
repository.

It is derived from [tt-lab](https://github.com/tenstorrent/tt-lab), chosen as the starting point because it exposes
the whole machine: every core's firmware, the placement of weights in DRAM and the Ethernet cores are programmed
directly, with nothing in between.

A deployment is one to three pairs of 32-chip Galaxies. In a pair, one Galaxy (the maker) runs prefill and the other
(the decoder) generates tokens:

- The **router** takes OpenAI chat completions requests and picks a front by session.
- A **front** queues a request, has a maker produce the prompt's state, books a room on the decoder for it and
  relays the reply.
- The **maker** runs the prompt through the model's layers on its Galaxy and sends the resulting state to the
  decoder over the hand-off.
- The **decoder** lays the state on its chips and generates, with the checkpoint's drafter proposing tokens that the
  main model verifies.
- The **image tower** turns a request's images into rows of the prompt. It runs on the maker host's CPUs.

The model's weights are not in this repository. `tools/prepare_weights.sh` converts the public checkpoint.

## Getting Started

[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) has the requirements, the build, weight preparation, how to start
a pair, the checks, and supervision. In short:

1. A pair needs two idle Blackhole Galaxies with [tt-kmd](https://github.com/tenstorrent/tt-kmd), and a host
   toolchain of GCC 12, [SFPI](https://github.com/tenstorrent/sfpi) and Rust.
2. `./build.sh` builds the engine, `_out/tt-lab`, with its firmware embedded, and the router.
3. `tools/prepare_weights.sh` converts the public checkpoint into a bundle of about 535 GB.
4. `tools/serve.py` starts each role of a pair. The router then serves OpenAI chat completions at
   `http://127.0.0.1:28955/v1`.

## Performance

### Decode at a fixed acceptance

Decode speed depends on how many drafted tokens a verify accepts, which depends on the text. To take the text out of
the measurement, the curve below fixes it at 3.25 tokens a verify, which is three drafts a verify at 75% acceptance
each (1 + 3 x 0.75), at a context of 131,072 tokens, on one decode Galaxy with the 1214 checkpoint.

![Decode throughput against per-user speed](docs/decode_curve.svg)

- The curve is device time from `tt-lab dsv41-step-bench`: the served decode launch with no server, prefill or
  client in it, so a client of a served pair sees less. The AgentX numbers below are end to end.
- Blue is 4 verify rows a user on all 32 chips. The served decoder runs its 64-user point.
- Orange is 8 verify rows a user, one user a chip, the bench's shape below 32 users. Holding it to 3.25 undersells
  it: 8 verify rows can commit up to 8 tokens a verify, and should accept well above 3.25, especially on code.
- The commands and the measured points are in
  [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md#reproduce-the-decode-curve).

### AgentX

[AgentX](https://github.com/SemiAnalysisAI/InferenceX) is a public benchmark that replays multi-turn coding-agent
sessions with contexts up to about 256K tokens. This engine's release candidate ran it for one hour on one pair (a
prefill Galaxy and a decode Galaxy) with 64 lanes. The run used the earlier 1017 checkpoint, and the benchmark
client ran on the ingress host. The drafter's acceptance was the text's own under strict verification, not the
fixed acceptance length AgentX prescribes for a model.

| Metric | One pair, 64 lanes, one hour |
| --- | ---: |
| Output tokens/s | 1,638 |
| Output tokens/s a Galaxy, counting the prefill Galaxy | 819 |
| Completed requests/s | 1.95 |
| Mean active streams | 23.6 |
| Time to first token, p50 / p99 | 0.58 s / 3.94 s |
| Decode speed while streaming, p50 | 64.8 tokens/s a user |
| End-to-end speed, p50 | 57.4 tokens/s a user |
| Cached share of input tokens | 94.1% |

The workload kept 23.6 of the 64 lanes active on average, **so it did not saturate the pair**, and a larger workload
should deliver more. As a measured bound from a different workload: a synthetic backlog that kept the lanes full
delivered 2,955 to 2,970 output tokens/s a pair, with a median time to first token of 0.38 s.

## Supervision and recovery

`tools/front_guard.py` bounds a front's restarts, and `tools/pair_guard.py` coordinates one pair's workers and
front. Resetting a device is left to a site's hooks: nothing in this repository resets one on its own. See
[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md#supervision-and-recovery).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/main.cpp` | The `tt-lab` command table |
| `src/fw/` | Firmware core every Tensix image is built from, the SFPU kernels, and the Ethernet cores' images |
| `src/runtime/` | Host access to the chips, Ethernet and DRAM, the 32-chip job runtime (`ep32`), embedded images |
| `src/decode/` | Decode: the shared layout header `dsv41.h`, the firmware, and the host side |
| `src/prefill/` | The prefill image and the few-homes prefill; `tt_dsv41_prefill_serve.cpp` holds the served maker |
| `src/npf/` | The in-place prefill engine the maker serves with, and its layer-pipeline form |
| `src/vision/` | The image tower, its server, and image decoding |
| `src/serve/` | The front, the decode server, the hand-off, sessions, grammar, sampling and the tokenizer |
| `src/weights/` | Checkpoint conversion and the weight file formats |
| `src/probes/` | Device benches for DRAM and NoC multicast |
| `src/gpt_oss/`, `src/dsl/`, `ttpy/` | The gpt-oss engine this code grew from, which the binary still links |
| `router/` | The vLLM Router with the changes this deployment uses (see `NOTICE`) |
| `docs/` | The getting started guide and the figure this file shows |
| `tools/` | Build helpers, weight preparation, the launcher, supervision, and client-side checks |
| `config/`, `tables/` | Feature switches, limits and placement tables read by `tools/serve.py` |

The host engine is one large translation unit: `src/runtime/tt_backend.cpp` includes the device-side host files in
order. Each firmware image is likewise one unit rooted at `src/fw/brisc.cpp`. The directories group files for
reading; they are not separate libraries. `rules.py` is the build description for `make.py`.

## Vocabulary

The comments use a small set of words consistently:

- **launch**: one device program run on all 32 chips, for decode a lay of users followed by a number of steps.
- **lay**: writing users' states onto the chips before a launch.
- **pass**: one trip of a set of rows through one layer. A decode step is 41 passes and the head.
- **room**: a decoder's receiving slot for one session's state. The front books one for each request.
- **hand-off**: the protocol that carries a user's state from a maker to a decoder.
- **home**: in prefill, a chip that holds rows of a request's chunk.
- **owner**: a core on each chip that owns a set of users' rows: it routes them to experts and gathers the results.
- **team**: a chip's group of worker cores that streams one expert's weights.
- **shares**: the converted weights, a directory of files a layer.
- **bundle**: the prepared directory of shares, tokenizer, image tower weights and drafter dump.
- **npf**: the prefix of the in-place prefill engine's files, commands and switches.
- **ep32**: the job runtime over 32 chips that the DeepSeek firmware is built on.

## Trademarks

DeepSeek, SemiAnalysis, InferenceX, AgentX, OpenAI and vLLM are trademarks of their respective owners. This repository
uses them only to identify the model the engine runs, the benchmark it reports results on, the API its router is
compatible with, and the router it vendors. No affiliation with, sponsorship by or endorsement from their owners is
implied. All other trademarks are the property of their respective owners.

## Contributing

This repository is published as a reference. Issues are welcome; pull requests are not accepted. See
[CONTRIBUTING.md](CONTRIBUTING.md), the [Code of Conduct](CODE_OF_CONDUCT.md) and the
[Security Policy](SECURITY.md).

## License

- [LICENSE](LICENSE): Overall license for this project, except where specified (Apache 2.0).
- [LICENSE_understanding.txt](LICENSE_understanding.txt): how the license applies to this repository.
- [NOTICE](NOTICE): third-party components and their notices.

`router/` is a modified copy of [vLLM Router](https://github.com/vllm-project/router) 0.1.17, under its own Apache 2.0
license in `router/LICENSE`; each changed file says so in its first line. `make.py` is under the MIT License, as its
header and [NOTICE](NOTICE) state. `src/serve/dsv41_chat.cpp` and `tools/dsv41_ref.py` hold portions that follow the
DeepSeek-V4.1-Flash checkpoint's files, which are under the MIT License; [NOTICE](NOTICE) carries its copyright and
text.

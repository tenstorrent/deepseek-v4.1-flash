# Getting started

How to build the engine, prepare the weights, start a pair, check it, and reproduce the decode curve in the
[README](../README.md). Commands run from the checkout root unless they say otherwise.

## Requirements

- One idle Blackhole Galaxy (32 chips) per role, so two per pair, each with
  [tt-kmd](https://github.com/tenstorrent/tt-kmd). A serving process takes its whole Galaxy, and loading weights
  replaces what the chips' DRAM holds.
- Linux x86-64 (the host code is built for x86-64-v3, and the image tower's fast path uses AVX-512 BF16), Python
  3.10 or newer, GCC 12, binutils and the [SFPI](https://github.com/tenstorrent/sfpi) RISC-V toolchain for the
  firmware.
- A current stable Rust and Cargo (the router's lockfile is version 4; built here with 1.100), pkg-config, protoc
  and OpenSSL headers for the router. Cargo resolves the router's dependencies from its lockfile.
- Disk for the checkpoint's 48 shards and about 535 GB of converted files.
- Host memory on a maker for its session pool (128 GiB on the host that also runs the fronts, 160 GiB elsewhere), a
  32 GiB fork pool, and a 32 GiB peer pool when there is more than one pair.

Verified with g++ 12, SFPI 7.43.0, Rust 1.100 and tt-kmd 2.11.0.

## Build

```bash
export SFPI_PATH=/opt/tenstorrent/sfpi CXX=g++-12 JOBS=8
./build.sh             # engine with its embedded firmware, and the router
```

`./build.sh host` and `./build.sh router` build one of the two. The results are `_out/tt-lab` and
`router/target/release/vllm-router`. The engine binary embeds every firmware image. Use a fresh `_out` after
changing compilers.

## Prepare the weights

Do this once, in a staging directory outside the checkout. Stage the
[checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
at the pinned revision there: its README, tokenizer and config files, the safetensors index, and its `encoding` and
`inference` directories. The preparation tools import the checkpoint's reference code, so use a copy you trust.

```bash
root=$PWD
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r tools/dsv41_requirements.txt
cd "$STAGE"
rev=8108c1f477ea07125394e8be834696f6f9b13cfe
curl -fLsS "https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/revision/$rev?blobs=true" \
    -o public.json
"$root/tools/prepare_weights.sh"
```

The script fetches the shards and checks their hashes, checks the Engram token map against
`tables/dsv41_token_map.u32`, converts the weights, and writes the tokenizer, the image tower's weights and the
drafter's dump. The result is `bundle/`. Use the same bundle for every role.

## Start a pair

Run each long-lived command under its own service manager. All listeners are on loopback; nothing here opens a port
to another machine.

On every host, set `BUNDLE` to the prepared bundle and `PRIVATE` to a fresh directory of mode 0700 outside the
checkout, both absolute and without spaces or commas. Set `N` to the number of pairs (1, 2 or 3) and `I` to this
host's pair index from zero. The fronts and the router run on pair 0's maker host, called the ingress below.

Put these files in `PRIVATE`, mode 0600:

- `hashes` on the ingress and on each decoder: one lowercase SHA-256 hex digest a line, each the hash of an accepted
  bearer token without a newline.
- `client` on the ingress: one accepted bearer token, for the front's own check request.
- `arrive0` to `arrive<N-1>` on every maker, and `arrive<I>` on decoder `I`: independent random secrets of at least
  32 bytes for the hand-off.
- `kv` on every maker when `N` is 2 or 3: one more shared secret, for the makers' replica service.

Connect the hosts with an authenticated, encrypted transport of your choice that provides these loopback mappings,
for every pair index `j`:

| On | Local port | Reaches |
| --- | --- | --- |
| Ingress | 28659 + 10j | Decoder j, HTTP 28619 |
| Ingress | 28618 + 10j | Maker j, 28618 |
| Ingress | 28650 + j | Maker j, image tower 28650 |
| Every maker | 28622 + 10j | Decoder j, hand-off 28620 |
| Every maker except j | 28780 + j | Maker j, replica service 28779 |

Then, from the checkout root on each host:

```bash
umask 077
ulimit -c 0
ulimit -s 65536
ulimit -n 4096
role() {
    local -a flags=()
    case "$1" in
        maker|decode) flags=(--worker-log) ;;
    esac
    python3 -B tools/serve.py "$1" --bundle "$BUNDLE" --private "$PRIVATE" --pairs "$N" --index "${2:-$I}" \
        "${flags[@]}"
}
```

1. On each maker, run `role tower` and `role maker`.
2. On each decoder, and only when it is idle, run `role load`. This replaces the contents of the chips' DRAM and
   verifies them. Then run `role decode`.
3. On the ingress, for each pair `j`: run `role check "$j"` to validate the front's table, then `role prime "$j"`,
   then `role front "$j"`. A maker listens a few minutes before it serves: until then `role prime` ends with
   `npf_ask no_hello`, and is run again. Wait for 200 from `/health` on port 28609 + j.
   Initialization takes several minutes.
4. On the ingress, run `role router`. The endpoint is `http://127.0.0.1:28955/v1`, the model name is
   `deepseek-v4.1-flash`, and metrics are on port 28956.

```bash
curl http://127.0.0.1:28955/v1/chat/completions -H "Authorization: Bearer $TOKEN" \
    -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Why is the sky blue?"}],
  "stream": true
}'
```

`tools/serve.py` holds every launch setting; `config/` holds the feature switches and limits it reads, and
`tables/` the placement tables.

## Checks

- `tools/decode_smoke.py` runs the served decode launch on an idle, freshly loaded decoder, with no server.
- `tools/dsv41_endpoint_check.py` checks a served endpoint from the client's side: authentication, chat, reasoning,
  tools, response formats, images and streaming.
- `tools/dsv41_exact_check.py` checks that a prompt gets the same reply alone and beside other requests.
- `tools/dsv41_ttft_probe.py` measures the time to the first streamed content.
- `tools/dsv41_serve_client.py` exercises `tt-lab dsv41-serve --fake`, which needs no hardware.

## Reproduce the decode curve

The curve is the decoder's device time. `tt-lab dsv41-step-bench` runs the served decode launch of 62 steps with
every user at the context given and prints the mean time a step. A cycle is a verify step and a draft step, and the
curve takes 3.25 tokens a cycle.

On an idle decoder whose weights are loaded (`role load`):

```bash
ulimit -s 65536
bench() {
    _out/tt-lab dsv41-step-bench --device --chips 32 --shares "$BUNDLE/shares" --shares-layer 0 \
        --loaded-slots tables/galaxy_places.txt --routes --expert-places tables/expert_places.bin \
        --layers 41 --start --end --head --rings --steps 62 --steps-draft \
        --draft-dump "$BUNDLE/draft.safetensors" --users-context 131072 --steps-free --steps-end /dev/null "$@"
}
bench --users 8                                        # 64 users; 4 and 16 take --expert-places-any-rows
bench --users 8 --pairs --run-users 2 --run-chips 32 --idle-chips 28   # 4 users; 24, 16 or no idle chips for more
```

Each run prints `the free looped launch's 62 steps at 8 rows a chip` with its time a step.

The measured points, at a context of 131,072 tokens on the 1214 checkpoint:

| Users | Verify rows a user | Busy chips | Device step | Tokens/s a user | Tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 4 | 14.61 ms | 111.3 | 445 |
| 8 | 8 | 8 | 15.72 ms | 103.4 | 827 |
| 16 | 8 | 16 | 16.77 ms | 96.9 | 1,551 |
| 32 | 8 | 32 | 17.81 ms | 91.2 | 2,919 |
| 32 | 4 | 32 | 15.09 ms | 107.7 | 3,445 |
| 64 | 4 | 32 | 17.52 ms | 92.7 | 5,936 |
| 128 | 4 | 32 | 25.52 ms | 63.7 | 8,150 |

- A user with 4 verify rows runs at 4, 8 or 16 rows a chip on all 32 chips, which is 32, 64 or 128 users. The served
  decoder runs 8 rows a chip. The run at 128 users takes the expert placement table fitted for 64.
- Below 32 users the bench has one shape: a user with 8 verify rows, one user a chip, the other chips idle.
- 256 users needs a load laid for 32 rows a chip and was not measured.

## Supervision and recovery

Creating `hold<j>` in the ingress's `PRIVATE` withdraws front `j`; removing it lets the front run a new check
request and return. `tools/front_guard.py`, which `role front` starts, bounds the front's restarts. With more than
one pair, a maker looks in its own replica store before its peers' and sends one copy of a prefix to the next maker,
so only replicated prefixes survive a lost maker. A partly delivered stream is never replayed.

Recovering a device is site specific and is left to hooks. `tools/pair_guard.py` coordinates one pair: it reads
`tools/worker_watch.py` on each worker, asks `tools/front_gate.py` on the ingress to withdraw the front, and calls a
site's reload hooks. `tools/worker_replace.py` is a reload hook's building block for a dedicated Galaxy: it checks
the worker's identity, stops it, and runs the site's `ROLE-reset` and `ROLE-start` executables from the worker's
private directory. Each tool's `--help` gives its contract. Nothing in this repository resets a device on its own.

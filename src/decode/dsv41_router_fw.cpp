// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's router on TRISC2: its partial logits, the router bench and a spare's router tile.
// Included by dsv41_fw.cpp.

// Unpacker 0 takes a K chunk's faces an UNPACR (its Z dimension, W the chunk); unpacker 1 the chunk's rows of the
// batch's x (TT_DSV41_ROUTER_X_BYTES) a row an UNPACR: input Z the row and Y the chunk, output Y the SrcB row (16
// BFP8 datums a step).
static void router_setup(uint32_t weights_addr, uint32_t x_addr) {
    math_pack_config(DataFormat::BF16, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
    unpack0_config(DataFormat::BF16, 16u, 16u, TT_DSV41_ROUTER_FACES, false, false);
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BFP8, 16u);
    cfg(113u, TT_DSV41_ROUTER_ROWS << 16 | TT_DSV41_ROUTER_CHUNKS); // unpack1: Z and Y dimensions
    cfg(58u, 16u << 16);                                            // unpack1: destination Y stride, a SrcB row
    cfg(120u, uint32_t(DataFormat::BFP8));                          // unpack1: out format
    set_base_cfg(L1Base::Unpack0, weights_addr);
    set_base_cfg(L1Base::Unpack1, x_addr);
    TTI_SETADCXX(1u, TT_DSV41_ROUTER_FACES * 256u - 1u, 0u);
    TTI_SETADCXX(2u, 15u, 0u);
    mvmul_reset_state();
}

// The router's UNPACRs take TRISC2's ADCs (ContextADC), which its SETADCs set.
constexpr uint32_t router_adc = 2u;

// A K chunk's faces into the next SrcA bank (matmul_unpack_a's, on router_adc).
[[gnu::always_inline]] static inline void router_unpack_a() {
    TTI_UNPACR(0u, 0u, 0u, 0u, router_adc, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 1u, 0u);
}

// `rows` rows of a K chunk of the batch's x into SrcB, each on to the next row.
template<uint32_t rows> [[gnu::always_inline]] static inline void router_unpack_rows() {
#pragma GCC unroll 32
    for (uint32_t r = 0; r < rows; ++r) {
        TTI_UNPACR(1u, 0x41u, 0u, 0u, router_adc, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

// A K chunk's last row of x, handing the bank over; then the input Z and output Y back to row 0 and the input Y on to
// the next chunk.
[[gnu::always_inline]] static inline void router_unpack_x_end() {
    TTI_UNPACR(1u, 0x00u, 0u, 0u, router_adc, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 8u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
}

// The router's partial logits (TtDsv41RouterJob): each K chunk's faces against its pieces, stepped as the hc dots'
// (hc_dots_addrmods). MVMUL m of a K chunk's two phases: MVMUL i of a phase is face i / pieces against piece
// i % pieces, at Dst row 8 (TT_DSV41_ROUTER_FACES (i % pieces) + i / pieces), so that a piece's partials are
// contiguous (TT_DSV41_ROUTER_PIECE_VALUES, [face][row][16]); each phase's last rewinding.
template<uint32_t pieces, uint32_t m = 0u> [[gnu::always_inline]] static inline void router_mvmuls() {
    constexpr uint32_t faces = TT_DSV41_ROUTER_FACES * pieces, i = m % faces, last = 8u * (faces - 1u);
    constexpr uint32_t dst = 8u * (TT_DSV41_ROUTER_FACES * (i % pieces) + i / pieces);
    if constexpr (i + 1u < faces) {
        TTI_MVMUL(0u, 0u, i % pieces + 1u < pieces ? 6u : 5u, dst);
    } else if constexpr (m < faces) {
        TTI_MVMUL(0u, 0u, 4u, last);
    } else {
        TTI_MVMUL(3u, 0u, 7u, last);
    }
    if constexpr (m + 1u < 2u * faces) {
        router_mvmuls<pieces, m + 1u>();
    }
}

// The partial logits of the batch's first `pieces` pieces into Dst from row 0, every instruction from one thread: on a
// hub only TRISC2 is free (BRISC, TRISC0 and TRISC1 run the pump). A thread waits out each UNPACR, so its unpacks and
// MVMULs do not overlap, however ordered.
template<uint32_t pieces> static void router_logits() {
    matmul_unpack_rewind();
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    for (uint32_t c = 0; c < TT_DSV41_ROUTER_CHUNKS; ++c) {
        router_unpack_a();
        router_unpack_rows<8u * pieces - 1u>();
        router_unpack_x_end();
        router_mvmuls<pieces>();
    }
}

// The first `pieces` pieces' partial logits of the batch at the unpacker's base to `output` (TRISC2).
template<uint32_t pieces> static void router_pass(uint32_t output) {
    router_logits<pieces>();
    pack_dst_rows(0u, 8u * TT_DSV41_ROUTER_FACES * pieces, output, 64u);
}

static void router_pieces(uint32_t pieces, uint32_t output) {
    static_assert(TT_DSV41_ROUTER_MAX_PIECES == 4u);
    if (pieces == 1u) {
        router_pass<1u>(output);
    } else if (pieces == 2u) {
        router_pass<2u>(output);
    } else if (pieces == 3u) {
        router_pass<3u>(output);
    } else {
        router_pass<4u>(output);
    }
}

// TRISC2's state for the router's passes, against the weights at `weights` and the batch at `x`.
static void router_thread_setup(uint32_t weights, uint32_t x) {
    trisc_thread_init();
    router_setup(weights, x);
    math_thread_init();
    hc_dots_addrmods();
}

// BRISC's end of TRISC2's router: the unpackers' configuration back as the other kernels take it.
static void router_end() {
    trisc_halt(2u);
    cfg(58u, 0u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// TRISC2's router bench (TtDsv41RouterJob from BRISC's mailbox); its nonce back once the last pack is out.
extern "C" void dsv41_router_main() {
    const volatile TtDsv41RouterJob &job = *(const volatile TtDsv41RouterJob *)mailbox_pop(MAILBOX_BRISC);
    router_thread_setup(job.weights_addr, job.x_addr);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        router_pieces(job.pieces, job.output_addr);
    }
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_router_start, dsv41_router_main);

static void dsv41_router_bench(const volatile TtDsv41RouterJob &job) {
    if (job.pieces == 0u || job.pieces > TT_DSV41_ROUTER_MAX_PIECES || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    trisc_launch(2u, dsv41_router_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    const uint32_t cycles = wall_clock() - begin;
    router_end();
    *(volatile uint32_t *)job.cycles_addr = cycles;
}

static void spans_setup();
template<uint32_t adc> static void dsv41_spans(uint32_t input, uint32_t output, uint32_t rows);

// `count` runs of `rows` block rows from row `first` of the layer's x in the sections from `sections`
// (dsv41_router_section's layout: x_ffn's, or x_attn's) out as the column jobs' spans, run i's at span i's
// (TT_DSV41_ROUTER_SPANS_ADDR), then the router set up again.
static void router_spans_of(uint32_t sections, uint32_t first, uint32_t rows, uint32_t count) {
    spans_setup();
    for (uint32_t i = 0; i < count; ++i) {
        dsv41_spans<router_adc>(sections + (first + i * rows) / TT_DSV41_ROUTER_ROWS * TT_DSV41_ROUTER_X_BYTES,
                                TT_DSV41_ROUTER_SPANS_ADDR + i * 2u * TT_DSV41_ROUTER_SPANS_BYTES, rows);
    }
    pack_source_y_stride(0u);
    router_thread_setup(TT_DSV41_ROUTER_WEIGHTS_ADDR, dsv41_router_section(0u));
}

// The layer's x, `rows` rows in the sections from `sections`, out as spans a half of the block's rows at a time: the
// shared expert's, and the head's.
static void router_spans(uint32_t rows, uint32_t sections) {
    router_spans_of(sections, 0u, dsv41_shared_half_rows(rows), dsv41_shared_halves(rows));
}

// Waits for x_attn pieces: the tile's first `pieces` slots' flags each equal to `nonce`, what the pieces'
// flags hold (dsv41_attn_flag_nonce: a layer's, or in a layer of more pairs than one its pair's, which no other
// pair's or layer's piece leaves in a slot).
static void router_attn_in(uint32_t pieces, uint32_t nonce) {
    for (uint32_t i = 0; i < pieces; ++i) {
        while (poll_word(dsv41_router_attn_flag(i)) != nonce) {
        }
    }
}

// The head's x_attn of `layer` relayed out as spans by half once its `pieces` pieces are in, then the layer at
// TT_DSV41_ROUTER_ATTN_DONE_ADDR; its two wall clocks to `stamps`.
static void router_attn_relay(uint32_t pieces, uint32_t layer, volatile uint32_t *stamps) {
    router_attn_in(pieces, layer);
    stamps[0] = wall_clock();
    router_spans(pieces * TT_DSV41_AG8_ROWS, TT_DSV41_ROUTER_ATTN_SECTIONS_ADDR);
    FENCE();
    *(volatile uint32_t *)TT_DSV41_ROUTER_ATTN_DONE_ADDR = layer;
    stamps[1] = wall_clock();
}

// A router tile's launch (TtDsv41RouterTile): its shape (the same at any rows a user), its nonce, and whether the tile
// is its chip's tile 0, which holds a pair's relay for the summers (TT_DSV41_ROUTER_PULLS_ADDR).
struct RouterLaunch {
    Dsv41Shape shape;
    uint32_t nonce;
    bool tile0;
#if defined(TT_FW_PREFILL)
    // The shape the launch's front roles go by (dsv41_fronts_shape).
    Dsv41Shape fronts;
#endif
};

// The shape x_attn's half of a launch goes by (its pieces in, its relay, its holders' words): the launch's own, but
// under the prefill image its front roles', where with the pipelined front (dsv41.h, TT_DSV41_BENCH_FRONTS) a layer's
// x_attn is one pair's of every slot while x_ffn's half takes the launch's pairs in turn.
static const Dsv41Shape &router_attn_shape(const RouterLaunch &c) {
#if defined(TT_FW_PREFILL)
    return c.fronts;
#else
    return c.shape;
#endif
}

// Waits until pair `pair` of launch window `window` (from 1) of `layer` is through the chain here: each of its waves'
// attention holders has x_attn's spans (its nonce at its slot's TT_DSV41_ROUTER_ATTN_PULLED_ADDR) and the chip's wo_b
// chains have read the wo_a outputs laid over them (TT_DSV41_ROUTER_WO_B_DONE_ADDR). Then x_ffn's spans of the pair
// may go out over them.
static void router_pair_read(const RouterLaunch &c, uint32_t layer, uint32_t window, uint32_t pair) {
    for (uint32_t s = 0; s < c.shape.slots; ++s) {
        const uint32_t w = dsv41_pair_wave(c.shape, pair, s),
                       through = dsv41_slot_waves(c.shape, c.shape.waves, window, w);
#if defined(TT_FW_PREFILL)
        // The wave's holders' word is its slot's by x_attn's shape: under the pipelined front its own in every pair.
        const uint32_t held = dsv41_wave_slot(c.fronts, w);
#else
        const uint32_t held = s;
#endif
        while (poll_word(TT_DSV41_ROUTER_ATTN_PULLED_ADDR + held * 16u) != dsv41_wave_nonce(c.nonce, layer, w)) {
        }
        while (poll_word(TT_DSV41_ROUTER_WO_B_DONE_ADDR + s * 16u) <
               TT_DSV41_WO_B_CHAINS * TT_DSV41_WO_B_JOBS * through) {
        }
    }
}

// Waits until pair `pair` (router_pair_read's, before the layer's last) has left the tile's spans: each of its spans'
// FFN holders has x_ffn's (its first wave's nonce at TT_DSV41_ROUTER_FFN_PULLED_ADDR) and, on tile 0, the chip's
// summers are done with its wo_b words and its shared expert's y (TT_DSV41_ROUTER_PULLS_ADDR). Holding tile 0's relay
// for the summers holds the block's: a chip's q_a/kv jobs wait for every holder, tile 0's among them, and every
// chip's q_b jobs for every place's q_a, so no wo_b part, gate/up job or down job of the block runs the next pair
// before every chip's tile 0 has relayed it.
static void router_pair_left(const RouterLaunch &c, uint32_t layer, uint32_t window, uint32_t pair) {
    for (uint32_t span = 0; span < c.shape.spans; ++span) {
        const uint32_t wave = dsv41_wave_nonce(c.nonce, layer, dsv41_span_wave(c.shape, pair, span));
        while (poll_word(TT_DSV41_ROUTER_FFN_PULLED_ADDR + span * 16u) != wave) {
        }
    }
    for (uint32_t s = 0; c.tile0 && s < c.shape.slots; ++s) {
        const uint32_t through = dsv41_slot_waves(c.shape, c.shape.waves, window, dsv41_pair_wave(c.shape, pair, s));
        while (poll_word(TT_DSV41_ROUTER_PULLS_ADDR + s * 16u) < dsv41_wave_block_rows(c.shape) * through) {
        }
    }
}

// Pair `pair`'s x_attn of `layer`, its pieces in the tile's slots (dsv41_attn_slot), relayed out as spans (pairs in
// time), wave w's at its slot's spans, then the nonce of its last wave at TT_DSV41_ROUTER_ATTN_WAVE_ADDR, which
// the pair's attention holders wait for; after the layer's last pair's the layer at TT_DSV41_ROUTER_ATTN_DONE_ADDR. A
// pair's follow only once the pair before has left the spans (router_pair_left): its spans and wo_a outputs lie where
// that pair's did, and x_ffn's spans between. The pairs are x_attn's shape's (router_attn_shape).
static void router_attn_pair(const RouterLaunch &c, uint32_t layer, uint32_t pair) {
    const Dsv41Shape &attn = router_attn_shape(c);
    const uint32_t rows = dsv41_wave_block_rows(attn), slots = attn.slots;
    router_spans_of(TT_DSV41_ROUTER_ATTN_SECTIONS_ADDR, 0u, rows, slots);
    FENCE();
    *(volatile uint32_t *)TT_DSV41_ROUTER_ATTN_WAVE_ADDR =
        dsv41_wave_nonce(c.nonce, layer, dsv41_pair_wave(attn, pair, slots - 1u));
    if (pair + 1u == attn.pairs) {
        FENCE();
        *(volatile uint32_t *)TT_DSV41_ROUTER_ATTN_DONE_ADDR = layer;
    }
}

#if defined(TT_FW_PREFILL)
// x_attn's half of pair `pair` of `layer`, the launch's window `window` (from 1): its pieces in (router_attn_in), a
// pair after the first once the pair before has left the spans (router_pair_left), then relayed out
// (router_attn_pair); the wall clock at the first pair's pieces in and after the last's relay to `stamps`. The pairs
// are x_attn's shape's (router_attn_shape): under the pipelined front the layer's one, relayed with the launch's
// first pair, so no relay waits here for a pair before it (that wait is the pair's wo_a caster's, pf_back_credited).
static void router_attn_half(const RouterLaunch &c, uint32_t layer, uint32_t window, uint32_t pair,
                             volatile uint32_t *stamps) {
    const Dsv41Shape &attn = router_attn_shape(c);
    if (pair >= attn.pairs) {
        return;
    }
    const uint32_t pieces = dsv41_pair_pieces(attn);
    if (pair) {
        router_pair_left(c, layer, window, pair - 1u);
    }
    router_attn_in(pieces, dsv41_attn_flag_nonce(attn, c.nonce, layer, pair * pieces));
    if (pair == 0u) {
        stamps[0] = wall_clock();
    }
    router_attn_pair(c, layer, pair);
    if (pair + 1u == attn.pairs) {
        stamps[1] = wall_clock();
    }
}
#endif

// The tile's weights of layer slot `slot` from its DRAM channel `channel` (dsv41_dram_router_addr) into
// TT_DSV41_ROUTER_WEIGHTS_ADDR, asked for a packet a read: while the NIU splits a longer one no other initiator of the
// tile takes a request, and a hub's are its pump's and its lander's. router_gate_wait: all of them in.
static void router_gate_read(uint32_t channel, uint32_t slot) {
    static_assert(TT_DSV41_ROUTER_WEIGHTS_BYTES == dsv41_dram_router_layer_bytes &&
                  dsv41_dram_router().end <= 0xFF000000u);
    const uint32_t local = noc_local_coord(NOC0_BASE), coord = tt_bh_dram_coord(channel, 0u),
                   src = uint32_t(dsv41_dram_router_addr(slot));
    for (uint32_t done = 0; done < TT_DSV41_ROUTER_WEIGHTS_BYTES; done += NOC_PACKET_BYTES) {
        const uint32_t left = TT_DSV41_ROUTER_WEIGHTS_BYTES - done;
        noc_read_on(NOC0_BASE, DSV41_ROUTER_GATE_BUF, local, coord, src + done, TT_DSV41_ROUTER_WEIGHTS_ADDR + done,
                    left < NOC_PACKET_BYTES ? left : NOC_PACKET_BYTES, DSV41_ROUTER_GATE_ID);
    }
}

static void router_gate_wait() {
    noc_wait_accepted(NOC0_BASE, DSV41_ROUTER_GATE_BUF);
    while (!noc_idle(NOC0_BASE, DSV41_ROUTER_GATE_ID)) {
    }
}

#if defined(TT_FW_PREFILL)
// dsv41_router_slot in a prefill launch: the layer slot of the layer of the pass router layer `layer` routes
// (dsv41_fed_pass, dsv41_pass_layer).
static uint32_t pf_router_slot(uint32_t source, uint32_t layer) {
    return dsv41_pass_slot(source & ~TT_DSV41_ROUTER_SOURCE_STRIDE, dsv41_pass_layer(dsv41_fed_pass(layer)),
                           source & TT_DSV41_ROUTER_SOURCE_STRIDE);
}
#endif

// TRISC2's router tile (TtDsv41RouterTile): each layer a pair of waves at a time (pairs in time): the pair's
// x_attn, in once its pieces' flags show it (dsv41_attn_flag_nonce), relayed out as spans
// (router_attn_half, by x_attn's own shape's pairs), its x_ffn sections in turn once their pieces' flags show the
// layer, and its x_ffn's spans, a span of the shared expert each, once the pair's attention holders have x_attn's
// and the chip's wo_b jobs have read the wo_a outputs over them, with the nonce of the pair's last wave
// at TT_DSV41_ROUTER_SPANS_DONE_ADDR. Then, for the head (TT_DSV41_STEP_HEAD), the step's end's x_attn relayed out by
// half, after the layer's last pair. A layer's weights are read once the layer before's partials are packed
// (router_gate_read) and are in before its first section's.
extern "C" void dsv41_router_tile_main() {
    volatile TtDsv41RouterTile &t = *(volatile TtDsv41RouterTile *)TT_DSV41_ROUTER_TILE_ADDR;
    const uint32_t nonce = t.nonce, pieces = t.pieces,
                   channel = *(const volatile uint32_t *)TT_DSV41_ROUTER_CHANNEL_ADDR;
    const TtDsv41RouterKind kinds[TT_DSV41_STEP_KINDS] = {dsv41_router_kind(t, 0u), dsv41_router_kind(t, 1u)};
#if defined(TT_FW_PREFILL)
    if (!pf_group_take(poll_word(TT_DSV41_ROUTER_GROUP_ADDR))) {
        for (;;) {
        }
    }
    const RouterLaunch chain{dsv41_router_tile_shape(t), nonce, channel == 0u, pf_router_tile_fronts(t)};
#else
    const RouterLaunch chain{dsv41_router_tile_shape(t), nonce, channel == 0u};
#endif
    const Dsv41Shape &shape = chain.shape;
    const uint32_t pair_pieces = dsv41_pair_pieces(shape);
    volatile uint32_t *stamps = (volatile uint32_t *)TT_DSV41_ROUTER_STAMPS_ADDR,
                      *attn_stamps = (volatile uint32_t *)TT_DSV41_ROUTER_ATTN_STAMPS_ADDR;
    router_thread_setup(TT_DSV41_ROUTER_WEIGHTS_ADDR, dsv41_router_section(0u));
    noc_clear_outstanding(NOC0_BASE, DSV41_ROUTER_GATE_ID);
#if defined(TT_FW_PREFILL)
    router_gate_read(channel, pf_router_slot(kinds[0].source, 0u));
#else
    router_gate_read(channel, dsv41_router_slot(kinds[0].source, 0u));
#endif
    // A looped launch's steps in turn (TtDsv41Loop), the wo_b counts the launch's: step s runs its kind's layers from
    // its kind's source, the launch's layer l its layer `at`.
    const uint32_t steps =
        t.step_ends & TT_DSV41_STEP_LOOP ? poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, steps)) : 1u;
    for (uint32_t l = 0, s = 0; s < steps; ++l) {
        const TtDsv41RouterKind &kind = kinds[dsv41_kind_of_step(s)];
        const uint32_t layers = kind.layers, at = l - dsv41_kinds_before(s, kinds[0].layers, kinds[1].layers);
        const uint32_t step = tt_nonce_add(nonce, s * TT_DSV41_STEP_NONCES);
        // The step's last layer: the weights read under it are the next step's first layer's, its kind's.
        const bool ends = at + 1u == layers;
        const TtDsv41RouterKind &next = ends ? kinds[dsv41_kind_of_step(s + 1u)] : kind;
        const uint32_t parity = at % 2u, layer = tt_nonce_add(step, at + 1u), p = at % TT_DSV41_MOE_PROFILE_PASSES;
#if defined(TT_FW_PREFILL)
        // The layer's x_ffn pieces' flags and its sections' done words hold the nonce of the pass they feed.
        const uint32_t fed = tt_nonce_add(step, dsv41_fed_pass(at));
#else
        const uint32_t fed = layer;
#endif
        for (uint32_t pair = 0; pair < shape.pairs; ++pair) {
            const bool last = pair + 1u == shape.pairs;
#if defined(TT_FW_PREFILL)
            router_attn_half(chain, layer, l + 1u, pair, attn_stamps + 2u * p);
#else
            // router_attn_half's at a launch of one shape, in line: decode's images keep their bytes.
            if (pair) {
                router_pair_left(chain, layer, l + 1u, pair - 1u);
            }
            router_attn_in(pair_pieces, dsv41_attn_flag_nonce(shape, nonce, layer, pair * pair_pieces));
            if (pair == 0u) {
                attn_stamps[2u * p] = wall_clock();
            }
            router_attn_pair(chain, layer, pair);
            if (last) {
                attn_stamps[2u * p + 1u] = wall_clock();
            }
#endif
            for (uint32_t first = pair * pair_pieces; first < (pair + 1u) * pair_pieces;
                 first += TT_DSV41_ROUTER_MAX_PIECES) {
                const uint32_t n =
                    pieces - first < TT_DSV41_ROUTER_MAX_PIECES ? pieces - first : TT_DSV41_ROUTER_MAX_PIECES;
                for (uint32_t i = first; i < first + n; ++i) {
                    while (poll_word(dsv41_router_flag(parity, i)) != fed) {
                    }
                }
                router_gate_wait();
                const uint32_t section = first / TT_DSV41_ROUTER_MAX_PIECES;
                stamps[2u * p] = wall_clock();
                set_base_cfg(L1Base::Unpack1, dsv41_router_section(section));
                router_pieces(n, dsv41_router_partials(first));
                FENCE();
                *(volatile uint32_t *)dsv41_router_done(section) = fed;
            }
            if (last) {
                stamps[2u * p + 1u] = wall_clock();
            }
            if (last && !(ends && s + 1u == steps)) {
#if defined(TT_FW_PREFILL)
                router_gate_read(channel, pf_router_slot(next.source, ends ? 0u : at + 1u));
#else
                router_gate_read(channel, dsv41_router_slot(next.source, ends ? 0u : at + 1u));
#endif
            }
            router_pair_read(chain, layer, l + 1u, pair);
            router_spans_of(dsv41_router_section(0u), dsv41_span_first(shape, pair, 0u), shape.span_rows, shape.spans);
            FENCE();
            *(volatile uint32_t *)TT_DSV41_ROUTER_SPANS_DONE_ADDR =
                dsv41_wave_nonce(nonce, layer, dsv41_pair_wave(shape, pair, shape.slots - 1u));
        }
        if (ends && (t.step_ends & TT_DSV41_STEP_HEAD)) {
            router_attn_relay(pieces, tt_nonce_add(step, layers + 1u),
                              (volatile uint32_t *)TT_DSV41_ROUTER_HEAD_STAMPS_ADDR);
        }
        s += ends ? 1u : 0u;
    }
    FENCE();
    t.done = nonce;
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_router_tile_start, dsv41_router_tile_main);

// BRISC's wait for its router tile's TRISC2 (started by dsv41_router_tile_launch) to finish launch `nonce`.
static void router_tile_wait(uint32_t nonce) {
    while (poll_word(TT_DSV41_ROUTER_TILE_ADDR + offsetof(TtDsv41RouterTile, done)) != nonce) {
    }
    router_end();
}

// A spare's router tile (TT_EP32_KIND_DSV41_ROUTER_TILE).
static void dsv41_router_tile(const volatile TtDsv41RouterTileJob &job) {
    if (!dsv41_router_tile_launch(true)) {
        return;
    }
    router_tile_wait(job.nonce);
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash EP32 firmware (dsv41.h): its jobs on ep32_fw.cpp's primitives. Included by ep32_fw.cpp before
// its job dispatch, in the dsv41 image (TT_FW_DSV41) only.

// The image's rows a user (rules.py builds the image once for each): the scan slot's kept rows its code is instantiated
// for, a scan job of other kept rows failing (dsv41_scan_job_ok). Named before the layouts and job structs, which no
// image's rows reach.
constexpr uint32_t dsv41_image_rows = TT_FW_USER_ROWS;
#undef TT_FW_USER_ROWS

#include "decode/dsv41.h"
#include "decode/dsv41_dram.h"
#if defined(TT_FW_PREFILL)
#include "prefill/dsv41_prefill_map.h"
#endif

static_assert(dsv41_image_rows == TT_DSV41_MIN_USER_ROWS || dsv41_image_rows == TT_DSV41_MAX_USER_ROWS,
              "rules.py builds a dsv41 image for 4 and for 6 rows a user");

// The norm's scale of `values` values from their sum of squares: rsqrt(mean square + eps).
static inline float dsv41_inverse_rms(float sum, uint32_t values) {
    return rv32f_rsqrt_approx(__builtin_fmaf(sum, 1.0f / float(values), TT_DSV41_NORM_EPS));
}

// A row's norm scale from its x's sums of squares a place, place q's the F32 at `squares` + q * `stride`: added in
// place order by every maker of a row's scale, so that each has the same bits.
static inline float dsv41_places_scale(uint32_t squares, uint32_t stride) {
    float sum = *(const volatile float *)squares;
    for (uint32_t q = 1; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        sum += *(const volatile float *)(squares + q * stride);
    }
    return dsv41_inverse_rms(sum, TT_DSV41_DIM);
}

// One block of 16 tokens: DeepSeek's SwiGLU (sfpu_dsv41_swiglu_body) of the gate and up outputs, tiles `gate_z` and
// `up_z` from `base`, each token's times its scale (`scales`, TtDsv41SlotTail's as bits), packed to `output`.
static void dsv41_swiglu(uint32_t base, uint32_t gate_z, uint32_t up_z, const uint32_t *scales, uint32_t output) {
    attn_constants(TT_DSV41_SWIGLU_LIMIT_BITS, TT_DSV41_SWIGLU_LIMIT_BITS | 0x80000000u, 0x3F317218u);
    swiglu_unpack(base, gate_z, up_z);
    sfpu_dsv41_row_scales(scales[0], scales[1], scales[2], scales[3]);
    sfpu_dsv41_swiglu_body<0u>();
    sfpu_dsv41_swiglu_body<2u>();
    sfpu_dsv41_row_scales(scales[4], scales[5], scales[6], scales[7]);
    sfpu_dsv41_swiglu_body<4u>();
    sfpu_dsv41_swiglu_body<6u>();
    sfpu_dsv41_row_scales(scales[8], scales[9], scales[10], scales[11]);
    sfpu_dsv41_swiglu_body<8u>();
    sfpu_dsv41_swiglu_body<10u>();
    sfpu_dsv41_row_scales(scales[12], scales[13], scales[14], scales[15]);
    sfpu_dsv41_swiglu_body<12u>();
    sfpu_dsv41_swiglu_body<14u>();
    attn_constants_restore();
    swiglu_pack(output);
}

// The layer of a launch's pass, which its weights and tables go by: the pass itself, but in a prefill launch's group
// (dsv41_prefill_map.h, dsv41_pf_group_layer). The prefill image's roles take the group at their job's start
// (pf_group_take: a member, an owner and a hub with the tile check's line, a router tile from its own word) as the
// shift of a pass to its layer, 0 in a launch of one cohort.
// The pass an attention site's hand-off feeds (dsv41_fed_pass): what the site after pass `pass` hands on (its rows,
// their x_ffn and their route) is named for the pass whose FFN takes it, the next, but in a group the cohort's next
// layer's, a group on. What a pass's own attention takes (x_attn, the window, the spans) is named in time, one on.
// The order rule of a group, whose passes run in turn: who waits on which word, by kind of tile.
// - An owner hands a layer's rows and x_ffn on as they come, so the routes, the dispatch, the parks and the deal of
//   pass p + 1 are made while pass p runs. Its TRISC0 stores its parked word (TT_DSV41_PF_PARKED_ADDR) once the
//   layer's rows are parked or out and its x_ffn pieces out (pf_parked).
// - A summer's phase B of pass p waits, before it writes its rows' columns and its users' rows at the chip's owners,
//   for each owner's parked word of pass p + G - 1, whose dispatch read what lies there (pf_parked_wait).
// - A member takes its first line of pass p once the chip's summers have counted the block's rows through the
//   attention of pass p - 1 (TT_DSV41_OWNER_ATTN_CREDIT_ADDR, pf_lines_credited), running the pass before's work
//   until then: its turn of pass p begins where a one-cohort launch's does, its window jobs' words taken before its
//   relayout lies over them. The dealer deals a pass's lines as they fill and goes on to the next deal: one that
//   held them left the next deal's rows ungranted at its chip's landers, the pass before's wo_a pieces behind them.
// - A summer's own phase B of pass p - 1 is whole before its units of pass p (dsv41_moe), but for its take of the
//   window's shared expert's y, which goes under them and is whole before its sum of pass p.
// In a launch of one cohort each follows from the pass's own rows and none is waited for.
// The units under W + N (TT_DSV41_PF_GROUP_UNDER, pf_under), a setting of the same rule: a member takes its first
// line of pass p once its chip's q_b jobs of pass p - 1 are done, so its units of pass p run while the home chip
// holds pass p - 1's rows. Its window is then free of the casts and its back jobs have read no weights (pf_back_held);
// after its units come the window's back jobs of pass p - 1, its phase B and reductions of that pass, the shared
// expert's jobs, and then its sum of pass p. The dealer, the owners, the router tiles and the home chip as above.
#if defined(TT_FW_PREFILL)
static uint32_t pf_group_shift;
// A deal's passes as a shift (TT_DSV41_PF_GROUP_PAIRS): 1 where a deal takes a pair, else 0.
static uint32_t pf_deal_shift;
// Whether a parked row whose tail holds the nonce `tail` is of the pass after the one of nonce `nonce`, a pair's
// second in a unit of its first, and whether it is a row of that unit at all: by equality.
static bool pf_unit_later(uint32_t tail, uint32_t nonce) {
    return pf_deal_shift != 0u && tail == tt_nonce_add(nonce, 1u);
}
static bool pf_unit_row(uint32_t tail, uint32_t nonce) {
    return tail == nonce || pf_unit_later(tail, nonce);
}
// The units under W + N are built into the 32-row image alone (TT_FW_PF_UNDER): the 64-row image's member end does
// not hold them, and a launch that asks them of it fails TT_EP32_ERROR_JOB (pf_group_take).
#if !defined(TT_FW_UNIT_ROWS)
#define TT_FW_PF_UNDER
#endif
// A chain's index pieces for the launch's scan (pf_layer_scanned, pf_index_out) are built into the 32-row image alone
// too (TT_FW_PF_INDEX): on the 64-row image no chain makes them, and the host refuses a launch with a scan of it.
#if !defined(TT_FW_UNIT_ROWS)
#define TT_FW_PF_INDEX
#endif
// The park is built into the 32-row image alone too (TT_FW_PF_PARK): a launch that
// stays up, its tiles held at a step's top until the host has laid the step's job. A looping tile takes decode's
// holds (dsv41_loop_holds), an owner lays its users' lines at its step's top, behind the go (dsv41_step_top), and a
// step the host posts no start for begins by the owner's own clock (owner_step_start).
#if !defined(TT_FW_UNIT_ROWS)
#define TT_FW_PF_PARK
#endif
// pf_back_held: whether the member's units of the pass in hand are still ahead of its window's back jobs.
#if defined(TT_FW_PF_UNDER)
constexpr bool pf_under_built = true;
static bool pf_under, pf_back_held;
static void pf_under_take(bool under) {
    pf_under = under;
}
static void pf_back_hold(bool held) {
    pf_back_held = held;
}
#else
constexpr bool pf_under_built = false, pf_under = false, pf_back_held = false;
static void pf_under_take(bool) {}
static void pf_back_hold(bool) {}
#endif
static uint32_t dsv41_pass_layer(uint32_t pass) {
    return pass >> pf_group_shift;
}
static uint32_t dsv41_fed_pass(uint32_t pass) {
    return pass + (1u << pf_group_shift);
}
// A launch's first pass with units (dsv41_first_ffn): each cohort of a group has a start, a pass each. The hc_fn
// sites keep their sequence: a start past the first takes its FFN site's exchange and leaves its mix (dsv41_moe).
static uint32_t dsv41_first_units(uint32_t step_ends) {
    return dsv41_first_ffn(step_ends) << pf_group_shift;
}
// The cohort of a group's pass, 0 in a launch of one.
static uint32_t pf_pass_cohort(uint32_t pass) {
    return pass & ((1u << pf_group_shift) - 1u);
}
#else
constexpr uint32_t dsv41_pass_layer(uint32_t pass) {
    return pass;
}
constexpr uint32_t dsv41_fed_pass(uint32_t pass) {
    return pass + 1u;
}
constexpr uint32_t dsv41_first_units(uint32_t step_ends) {
    return dsv41_first_ffn(step_ends);
}
#endif

// A member's strips through its ring of L1 (TtDsv41MoeJob): `per_pass` a unit, the first `gate_up` of them gate/up
// strips, each placed whole after the one before or, past a run's end, at the next run's start, once the strips it
// would overwrite are consumed. Strip k reads as transaction k % TT_DSV41_MOE_FLIGHT, as many at once as
// byte_ring_flight allows. A unit is the team's stream of one expert's strips for a layer: the units count from the
// launch, a layer's first whether or not it has rows, then its later ones of the layer. Unit u's strips are k /
// per_pass == u, from unit[u % 2]'s base at its layer's slot: the ring holds less than a unit's strips, so its
// strips are of the unit being consumed and the one after (byte_ring_plan). A layer's first unit is read ahead from
// the base `ahead`; if its line names another it starts over from that one (byte_ring_rebase, `dealt_unit`). Each
// strip goes by the member's order of its kind (TtDsv41Bases). The units' strips end at `count`, dsv41_ring_open
// until the launch's last unit is known. coord, addr and
// pass_stride are the member's own range (TtDsv41MoeJob), its jobs' sections'. After the passes' strips come the
// member's weight sections of the head (TT_DSV41_STEP_HEAD), `head_sections` strips of `head_bytes` each, none
// without a head, and after them a draft step's head's Markov sections (dsv41.h, dsv41_markov_flag), `markov_sections`
// strips of `markov_bytes` each.
constexpr uint32_t dsv41_ring_slots = 64u;
constexpr uint32_t dsv41_no_pass = 0xFFFFFFFFu;
constexpr uint32_t dsv41_ring_open = 1u << 30;
struct RingUnit {
    uint32_t pass;
    TtDsv41Base base;
};
struct ByteRing {
    uint32_t coord, addr, pass_stride, slot;
    TtDsv41Base ahead;
    RingUnit unit[2];
    uint32_t dealt_unit;
    TtDsv41Order order[2];
    uint32_t base[2], end[2];
    uint32_t per_pass, gate_up, count, flight, boost;
    uint32_t issued, landed, consumed; // Strips.
    uint32_t head;                     // Where the next strip goes, once it fits.
    uint32_t at[dsv41_ring_slots];     // Strip k's L1, at k % dsv41_ring_slots.
    // The pace (TtDsv41MoeJob): a pass's bytes in pass_cycles, staggered, from the bytes landed when the current pass's
    // rows had landed, then. Bytes landed so far; the current pass's strips end at pass_end; a late member's knee.
    uint32_t pass_bytes, pass_cycles, stagger, late;
    uint32_t landed_bytes, pass_first_byte, pass_start, pass_end;
    uint64_t knee, fair_end;
    // TtDsv41MoeJob's stream and pass_cycles (a pass's own under TT_DSV41_STREAM_BUSY_PACE).
    uint32_t stream, job_cycles;
    // The member's share of the head and its weights' format (dsv41_head_ring).
    uint32_t head_sections, head_bytes, head_format;
    uint32_t markov_sections, markov_bytes;
    TtDsv41HeadMember share;
#if defined(TT_FW_PREFILL)
    // The prefill image's counts of a turn's waits, cycles (TtDsv41PfUnitStamp): for a strip that had not landed, a
    // gate/up strip's then a down strip's, and for flags, the team's then the unit before's sent word.
    uint32_t strip_wait[2] = {}, flag_wait[2] = {};
#else
    // Whether the lay is quiet, and whether the strips past the pass in hand stay unread (TT_DSV41_STREAM_HOLD,
    // dsv41_plan_next).
    bool quiet, held;
    // The bytes of strip `issued` whose reads have gone, a strip read ahead going a read at a time
    // (TT_DSV41_STREAM_PIECES).
    uint32_t piece;
#endif
};
static_assert(TT_DSV41_MOE_FLIGHT <= broadcast_id);

static uint32_t byte_ring_bytes(const ByteRing &r, uint32_t k) {
    if (k >= r.count) {
        return k - r.count < r.head_sections ? r.head_bytes : r.markov_bytes;
    }
    return k % r.per_pass < r.gate_up ? TT_DSV41_GATE_UP_STRIP_BYTES : TT_DSV41_DOWN_STRIP_BYTES;
}

// The head's section `section` of the member's share: its DRAM endpoint and address by the member's record
// (TtDsv41HeadMember), the head's own rule and no layer slot's. The sections past the head's are the Markov head's, a
// bank's each.
static DramRef byte_ring_head_source(const ByteRing &r, uint32_t section) {
    const Dsv41DramHeadSection at = section < r.head_sections
                                        ? dsv41_dram_head_section(r.share, r.head_format, section)
                                        : dsv41_dram_markov_head_section(r.share, section - r.head_sections);
    return {tt_bh_dram_coord(at.channel, at.endpoint), at.addr};
}

// Strip k's DRAM endpoint and address: where its pass's base puts the member's strip of its kind (dsv41.h, an
// expert's strips over a chip's DRAM channels).
static DramRef byte_ring_source(const ByteRing &r, uint32_t k) {
    if (k >= r.count) {
        return byte_ring_head_source(r, k - r.count);
    }
    const uint32_t j = k % r.per_pass;
    const RingUnit &unit = r.unit[k / r.per_pass % 2u];
    const TtDsv41Base &base = unit.base;
    const bool down = j >= r.gate_up;
    const uint32_t count = down ? r.per_pass - r.gate_up : r.gate_up, i = down ? j - r.gate_up : j;
    const uint32_t g = dsv41_strip_order(r.order[down], count, i);
    return {tt_bh_dram_coord((g + base.lane) % TT_BH_DRAM_CHANNELS,
                             base.endpoint[dsv41_strip_run(r.order[down], count, i)]),
            base.addr + dsv41_pass_slot(r.slot, dsv41_pass_layer(unit.pass), base.stride) * base.stride +
                dsv41_lane_offset(down, g)};
}

// The ring as one span of offsets: run 0's bytes, then run 1's.
static uint32_t byte_ring_offset(const ByteRing &r, uint32_t at) {
    return at >= r.base[1] ? at - r.base[1] + (r.end[0] - r.base[0]) : at - r.base[0];
}

static uint32_t byte_ring_at(const ByteRing &r, uint32_t offset) {
    const uint32_t run0 = r.end[0] - r.base[0];
    return offset < run0 ? r.base[0] + offset : r.base[1] + (offset - run0);
}

// The first offset from `offset` where a strip of `bytes` lies in one run (past the span when none does).
static uint32_t byte_ring_fit(const ByteRing &r, uint32_t offset, uint32_t bytes) {
    const uint32_t run0 = r.end[0] - r.base[0];
    return offset < run0 && offset + bytes > run0 ? run0 : offset;
}

// Where the next strip of `bytes` fits, or 0: the live strips are [tail, head), or [tail, span) and [0, head) once
// they wrap, in offsets.
static uint32_t byte_ring_place(const ByteRing &r, uint32_t bytes) {
    if (r.issued == r.consumed) {
        return r.base[0];
    }
    if (r.issued - r.consumed == dsv41_ring_slots) {
        return 0u;
    }
    const uint32_t span = byte_ring_offset(r, r.end[1]),
                   tail = byte_ring_offset(r, r.at[r.consumed % dsv41_ring_slots]);
    const uint32_t head = byte_ring_offset(r, r.head), at = byte_ring_fit(r, head, bytes);
    if (head > tail) {
        if (at + bytes <= span) {
            return byte_ring_at(r, at);
        }
        const uint32_t first = byte_ring_fit(r, 0u, bytes);
        return first + bytes <= tail ? byte_ring_at(r, first) : 0u;
    }
    return at + bytes <= tail ? byte_ring_at(r, at) : 0u;
}

// A member's pace from its pass's rows, in bytes times stagger * pass_cycles (s = stagger / 256): an early member
// lands the pass's bytes left at 1 / s of the fair rate (a pass's bytes in pass_cycles), so it is done at s of their
// fair time (its knee), and then holds; a late one at 2 - 1 / s of it until the knee and at twice it after, so the two
// halves of the teams keep the channels as busy as the fair rate would. From the fair time on, both read ahead at the
// fair rate.
static uint64_t byte_ring_paced(const ByteRing &r) {
    const uint64_t at = uint64_t(wall_clock() - r.pass_start) * r.pass_bytes;
    if (at >= r.fair_end) {
        return at * r.stagger;
    }
    if (!r.late) {
        return (at <= r.knee ? at : r.knee) * 256u;
    }
    const uint32_t slow = 2u * r.stagger - 256u;
    return at <= r.knee ? at * slow : r.knee * slow + (at - r.knee) * 2u * r.stagger;
}

// The reads a member keeps in flight against its pace: `boost` while it reads the pass's strips behind it, `flight` on
// it, none past it by more than a gate/up strip. A layer ends at a barrier, and a member ahead takes bandwidth from one
// behind. Strips of later passes, read while it waits, never boost, and a held ring reads none of them.
static uint32_t byte_ring_flight(const ByteRing &r) {
#if !defined(TT_FW_PREFILL)
    if (r.held && r.issued >= r.pass_end) {
        return 0u;
    }
#endif
    const uint64_t scale = uint64_t(r.stagger) * r.pass_cycles, paced = byte_ring_paced(r),
                   landed = uint64_t(r.landed_bytes - r.pass_first_byte) * scale;
    if (landed > paced + uint64_t(TT_DSV41_GATE_UP_STRIP_BYTES) * scale) {
        return 0u;
    }
    return landed < paced && r.issued < r.pass_end ? r.boost : r.flight;
}

#if !defined(TT_FW_PREFILL)
// The next read of strip `issued`, `bytes` from `source` to `at`, once the one before has landed; whether it was the
// strip's last. A strip read ahead goes so (TT_DSV41_STREAM_PIECES): a member then has one small read at a DRAM
// endpoint where a strip at once has three of 16 KB, and the units that still stream and the chain's jobs take the
// larger share of the chip's DRAM.
static bool byte_ring_piece(ByteRing &r, const DramRef &source, uint32_t bytes, uint32_t at) {
    const uint32_t id = r.issued % TT_DSV41_MOE_FLIGHT, left = bytes - r.piece;
    if (!noc_done_id(id)) {
        return false;
    }
    const uint32_t count = left < TT_DSV41_AHEAD_READ_BYTES ? left : TT_DSV41_AHEAD_READ_BYTES;
    noc_read_to_l1_async_id(id, source.coord, source.addr + r.piece, at + r.piece, count);
    r.piece += count;
    return r.piece == bytes;
}
#endif

// Counts the strips landed and reads more while they fit: called whenever the member would otherwise wait.
static void byte_ring_pump(ByteRing &r) {
    const uint32_t was = r.landed;
    count_landed(r.landed, r.issued, TT_DSV41_MOE_FLIGHT);
    for (uint32_t k = was; k < r.landed; ++k) {
        r.landed_bytes += byte_ring_bytes(r, k);
    }
    const uint32_t flight = byte_ring_flight(r);
    while (r.issued < r.count + r.head_sections + r.markov_sections && r.issued - r.landed < flight) {
#if !defined(TT_FW_PREFILL)
        const uint32_t bytes = byte_ring_bytes(r, r.issued),
                       at = r.piece ? r.at[r.issued % dsv41_ring_slots] : byte_ring_place(r, bytes);
#else
        const uint32_t bytes = byte_ring_bytes(r, r.issued), at = byte_ring_place(r, bytes);
#endif
        if (!at) {
            return;
        }
        const DramRef source = byte_ring_source(r, r.issued);
        r.at[r.issued % dsv41_ring_slots] = at;
#if !defined(TT_FW_PREFILL)
        const bool ahead = (r.stream & TT_DSV41_STREAM_PIECES) && r.issued >= r.pass_end && r.issued < r.count;
        if (ahead && !byte_ring_piece(r, source, bytes, at)) {
            return;
        }
        if (!ahead) {
            mvmul_read_strip(source, r.piece, bytes - r.piece, at + r.piece, r.issued % TT_DSV41_MOE_FLIGHT);
        }
        r.piece = 0;
#else
        mvmul_read_strip(source, 0u, bytes, at, r.issued % TT_DSV41_MOE_FLIGHT);
#endif
        r.head = at + bytes;
        ++r.issued;
    }
}

// Unit `pass`'s pace from now: its bytes not yet landed at the fair rate, the member taken to be `lead` cycles into
// them already.
static void byte_ring_pace(ByteRing &r, uint32_t pass, uint32_t lead) {
    r.pass_first_byte = r.landed_bytes;
    r.pass_start = wall_clock() - lead;
    r.pass_end = (pass + 1u) * r.per_pass;
    // Where the fair line (a pass's bytes in pass_cycles) reaches the pass's bytes left, and s of them, in its
    // units.
    r.fair_end = uint64_t((pass + 1u) * r.pass_bytes - r.landed_bytes) * r.pass_cycles;
    r.knee = r.fair_end * r.stagger >> 8;
}

// No pace from now, for the head's sections: none is a pass's strip, so `flight` of them in flight until the last is
// issued (at `boost` a chip's members' sections land slower). The pace's
// terms are set so that it never binds.
static void byte_ring_unpaced(ByteRing &r) {
    r.pass_first_byte = r.landed_bytes;
    r.pass_start = wall_clock();
    r.pass_end = r.count;
    r.pass_cycles = 1u;
    r.fair_end = 0;
}

// Empties the ring, its next strip unit `pass`'s first: the reads in flight land first (the next strips take their
// transactions), then the ring's strips, none of them consumed in part, are dropped.
static void byte_ring_restart(ByteRing &r, uint32_t pass) {
    while (r.landed < r.issued) {
        count_landed(r.landed, r.issued, TT_DSV41_MOE_FLIGHT);
    }
#if !defined(TT_FW_PREFILL)
    while (r.piece && !noc_done_id(r.issued % TT_DSV41_MOE_FLIGHT)) {
    }
    r.piece = 0;
#endif
    r.issued = pass * r.per_pass;
    r.landed = r.issued;
    r.consumed = r.issued;
    r.landed_bytes = pass * r.pass_bytes;
    r.head = r.base[0];
}

// Unit `unit`'s strips from `base`, before any of them is consumed. A unit read ahead from elsewhere starts over, the
// ring's strips, all the unit's since a ring holds less than a unit, dropped. With TT_DSV41_STREAM_LINE_PACE it is
// paced from here, and with TT_DSV41_STREAM_LINE_LEAD as a member that held its ring, so it reads at `boost` until it
// is where one that read ahead would be. A base that differs from the one read ahead by its endpoints alone names
// the same strips, and the unit keeps the ones it holds.
static void byte_ring_rebase(ByteRing &r, uint32_t unit, const TtDsv41Base &base) {
    TtDsv41Base &planned = r.unit[unit % 2u].base;
    if (base.lane == planned.lane && base.addr == planned.addr && base.stride == planned.stride) {
        return;
    }
    planned = base;
    r.dealt_unit = unit;
    byte_ring_restart(r, unit);
    if (r.stream & TT_DSV41_STREAM_LINE_PACE) {
        const uint32_t ring_kb = (r.end[0] - r.base[0] + r.end[1] - r.base[1]) >> 10;
        byte_ring_pace(r, unit,
                       r.stream & TT_DSV41_STREAM_LINE_LEAD ? ring_kb * r.pass_cycles / (r.pass_bytes >> 10) : 0u);
    }
    byte_ring_pump(r);
}

// Unit `unit`'s strips are layer `pass`'s from `base`: set before any of them is read, which is while the unit
// before has no strip consumed.
static void byte_ring_plan(ByteRing &r, uint32_t unit, uint32_t pass, const TtDsv41Base &base) {
    r.unit[unit % 2u] = {pass, base};
}

// The fair rate of a unit of a layer that takes `busy` units on the chip, `units` of them the team's
// (TT_DSV41_STREAM_BUSY_PACE): the chip streams a unit a twelfth of a pass, so the layer's units take busy / 12 of
// the launch's pass and each of the team's its share of that. A team with no unit reads ahead at one unit's rate.
static void byte_ring_busy(ByteRing &r, uint32_t busy, uint32_t units) {
    if ((r.stream & TT_DSV41_STREAM_BUSY_PACE) && busy) {
        r.pass_cycles = r.job_cycles * busy / (TT_DSV41_CHIP_EXPERTS * (units ? units : 1u));
    }
}

// Waits until the flags at `addr`, `count` of them TT_EP32_FLAG_STRIDE apart, reach `nonce`, reading strips and
// running `idle` meanwhile.
template<typename Idle>
static void byte_ring_wait_flags_idle(ByteRing &r, uint32_t addr, uint32_t count, uint32_t nonce, Idle idle) {
#if defined(TT_FW_PREFILL)
    const uint32_t from = wall_clock();
#endif
    for (uint32_t i = 0; i < count;) {
        FENCE();
        while (i < count && !tt_nonce_before(*(const volatile uint32_t *)(addr + i * TT_EP32_FLAG_STRIDE), nonce)) {
            ++i;
        }
        byte_ring_pump(r);
        idle();
    }
#if defined(TT_FW_PREFILL)
    r.flag_wait[addr == TT_DSV41_MOE_UNIT_SENT_ADDR ? 1u : 0u] += wall_clock() - from;
#endif
}

static void byte_ring_wait_flags(ByteRing &r, uint32_t addr, uint32_t count, uint32_t nonce) {
    byte_ring_wait_flags_idle(r, addr, count, nonce, [] {});
}

// The bytes of the ring's strips landed and not yet consumed.
static uint32_t byte_ring_ahead(const ByteRing &r) {
    uint32_t bytes = 0;
    for (uint32_t k = r.consumed; k < r.landed; ++k) {
        bytes += byte_ring_bytes(r, k);
    }
    return bytes;
}

// Strip k's L1 once it has landed.
static uint32_t byte_ring_strip(ByteRing &r, uint32_t k) {
#if defined(TT_FW_PREFILL)
    const bool late = r.landed <= k;
    const uint32_t from = late ? wall_clock() : 0u;
#endif
    while (r.landed <= k) {
        byte_ring_pump(r);
    }
#if defined(TT_FW_PREFILL)
    if (late) {
        r.strip_wait[k % r.per_pass < r.gate_up ? 0u : 1u] += wall_clock() - from;
    }
#endif
    return r.at[k % dsv41_ring_slots];
}

// The MoE job's fields that its strips use, out of the job's volatile L1.
struct Dsv41Moe {
    uint32_t units, first_chunk, downs, tokens, gate, hidden, down, flags, member, members, rect, tiles;
    uint32_t rows, share_first, share_chunks, token_flags;
};

// A tile's broadcasts to the members, path reserved, on NoC `noc` from command buffer `buf` under transaction `id`. A
// broadcast is one request, unlinked: a linked request takes the NIU's next request, another core's too, into its
// transaction (tt-isa-documentation NoC/MemoryMap.md, NOC_CMD_VC_LINKED), which on a hub lost its BRISC's claims
// and hung the lander, and on a member would take its NCRISC's gather and claims. Each
// is acknowledged by every tile before the next goes: a reserved broadcaster's requests in flight together wedge the
// NoC beside other traffic into their rectangles.
struct Dsv41Caster {
    uint32_t noc, buf, id, local;
};

// The low n bits set, n from 0 to 32 (a shift by 32 is a shift by 0 on RISC-V, so none is its own case: an owner
// with no user).
static uint32_t low_bits(uint32_t n) {
#if TT_DSV41_LOWLAT
    return n ? ~0u >> (32u - n) : 0u;
#else
    return ~0u >> (32u - n);
#endif
}

// Whether a piece's or slot tail's owner, user, rank and half, off the NoC, name a row of the step; one that does not
// fails TT_EP32_ERROR_PIECE before any request is built from it.
static bool dsv41_row_named(uint32_t owner, uint32_t user, uint32_t rank, uint32_t half) {
    if (owner < TT_DSV41_MOE_MAX_OWNERS && user < TT_DSV41_OWNER_USERS && rank < TT_DSV41_TOP_K && half < 2u) {
        return true;
    }
    ep32_fail(TT_EP32_ERROR_PIECE);
    return false;
}
static_assert(TT_DSV41_MOE_MAX_OWNERS <= 1u << 16 && TT_DSV41_OWNER_USERS <= 1u << 8 && TT_DSV41_TOP_K <= 1u << 8,
              "a named row's owner, user and rank in a slot tail's fields (TtDsv41SlotTail)");

static void dsv41_cast(const Dsv41Caster &c, uint32_t rect, uint32_t tiles, uint32_t dst, uint32_t src,
                       uint32_t bytes) {
    const uint32_t before = noc_outstanding(c.noc, c.id);
    noc_multicast_on(c.noc, c.buf, c.local, rect, dst, src, bytes, c.id, true, false);
    noc_wait_broadcast(c.noc, c.buf, c.id, before, 1u, tiles);
}

// The member's flag at `flags` + member * TT_EP32_FLAG_STRIDE (a word of its line), the nonce, then the line to its
// team.
static void dsv41_send_flag(const Dsv41Moe &m, uint32_t flags, uint32_t nonce) {
    const Dsv41Caster c{NOC1_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC1_BASE)};
    const uint32_t flag = flags + m.member * TT_EP32_FLAG_STRIDE, line = flag & ~(TT_EP32_FLAG_STRIDE - 1u);
    store_settled(flag, nonce);
    dsv41_cast(c, m.rect, m.tiles, line, line, TT_EP32_FLAG_STRIDE);
}

// The member's share of each block, `bytes` from `first` in blocks `block_bytes` apart from `base`, to its team, then
// its flag at `flags`.
static void dsv41_send_share(const Dsv41Moe &m, uint32_t base, uint32_t block_bytes, uint32_t first, uint32_t bytes,
                             uint32_t blocks, uint32_t flags, uint32_t nonce) {
    const Dsv41Caster c{NOC1_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC1_BASE)};
    for (uint32_t block = 0; bytes && block < blocks; ++block) {
        const uint32_t at = base + block * block_bytes + first;
        for (uint32_t done = 0; done < bytes; done += NOC_PACKET_BYTES) {
            const uint32_t n = bytes - done < NOC_PACKET_BYTES ? bytes - done : NOC_PACKET_BYTES;
            dsv41_cast(c, m.rect, m.tiles, at + done, at + done, n);
        }
    }
    dsv41_send_flag(m, flags, nonce);
}

// Bytes of a token block's first `chunks` K chunks, whole sections (TT_EP32_INPUT_BLOCKS_BFP8).
constexpr uint32_t dsv41_token_section(uint32_t chunks) {
    return chunks / TT_EP32_BFP8_SECTION_CHUNKS * TT_EP32_BFP8_SECTION_BYTES;
}

// The member's share of K chunks of the landed rows re-laid into the token blocks (TtDsv41MoeJob): a row's share
// through SrcA 16 chunks an unpack, a MOVA2D a chunk to Dst row chunk * 16 + token, then a block's share packed to BFP8
// sections in one run, exactly: each Dst row is a row's 16 values under one exponent. Strips read on between rows.
static void dsv41_relayout(const Dsv41Moe &m, ByteRing &r, uint32_t blocks) {
    unpack0_config(DataFormat::BFP8, 16u, 16u, TT_DSV41_MOE_SLOT_K_TILES, false, false);
    unpack0_destination(16u);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_bfp8_config(TT_EP32_BFP8_SECTION_CHUNKS * TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    for (uint32_t b = 0; m.share_chunks && b < blocks; ++b) {
        for (uint32_t t = 0; t < TT_EP32_TOKEN_BLOCK; ++t) {
            set_base_cfg(L1Base::Unpack0,
                         m.rows + (b * TT_EP32_TOKEN_BLOCK + t) * TT_DSV41_MOE_SLOT_BYTES + TT_DSV41_MOE_SLOT_ROW);
            for (uint32_t c = 0; c < m.share_chunks; c += 16u) {
                unpack_bf16_to_srca_block(dsv41_slot_k_tile(m.share_first, c));
                for (uint32_t i = 0; i < 16u; ++i) {
                    tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 0u, (c + i) * TT_EP32_TOKEN_BLOCK + t));
                }
                TTI_CLEARDVALID(1u, 0u);
            }
            byte_ring_pump(r);
        }
        pack_dst_rows(0u, m.share_chunks * TT_EP32_TOKEN_BLOCK,
                      m.tokens + b * TT_DSV41_TOKEN_BLOCK_BYTES + dsv41_token_section(m.share_first),
                      matmul_row_bytes(DataFormat::BF16));
    }
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
}

// A shared expert member's weight sections of a layer: read from `src` (after the layer's strips in its DRAM)
// into its job's buffers (Dsv41SharedReads), two in flight, each on its own transaction, a buffer free once its
// section is consumed.
#define DSV41_SHARED_READ_ID 5u
// The x reads (a job's sections, a holder's spans, a summer's shared y), the polled words (the router tiles' spans
// and hidden flags, the holders' ready and the down members' done words; a hidden piece's claims and credit reads)
// and the hidden's writes, its pieces' on initiator DSV41_HIDDEN_BUF of NoC 0 (the members' NCRISC gathers on NoC 1's).
#define DSV41_SHARED_X_ID 7u
#define DSV41_SHARED_POLL_ID 4u
#define DSV41_SHARED_WRITE_ID 9u
#define DSV41_HIDDEN_BUF 3u
static_assert(DSV41_SHARED_READ_ID >= TT_DSV41_MOE_FLIGHT && DSV41_SHARED_READ_ID + 2u <= DSV41_SHARED_X_ID &&
              DSV41_SHARED_X_ID < broadcast_id && DSV41_SHARED_POLL_ID >= TT_DSV41_MOE_FLIGHT &&
              DSV41_SHARED_POLL_ID < DSV41_SHARED_READ_ID && DSV41_SHARED_WRITE_ID != broadcast_id &&
              DSV41_SHARED_WRITE_ID < TT_EP32_LOAD_ID);
// A scanner role's steps once its scan and select are done: its compress job, then its key
// writes.
#define DSV41_SCAN_COMPRESS_STEP 0xFFFFu
#define DSV41_SCAN_KEYS_STEP 0xFFFEu
#if TT_DSV41_LOWLAT
// A repacker's steps (Dsv41SharedWindow::step): its kv in (and by heads its kv piece out), its q, its o.
#define DSV41_REPACK_KV_STEP 0u
#define DSV41_REPACK_Q_STEP 1u
#define DSV41_REPACK_O_STEP 2u
#endif
// A role's weight sections a layer: read from src on DRAM coord into `slots` buffers from addr, at most `ahead` past
// those consumed and two at a time.
struct Dsv41SharedReads {
    uint32_t coord, src, bytes, sections, addr, slots, ahead, issued, landed, consumed;
};

// A job's `chunks` packed chunks `src` (each its `rows` exponents then its datums) as chunks `first` on of a section of
// `section` K chunks of `rows` rows at `base` (a half's hidden or q_a), through write(dst, src, bytes).
template<typename Write>
static void dsv41_write_chunks(Write write, uint32_t base, uint32_t section, uint32_t first, uint32_t chunks,
                               uint32_t rows, uint32_t src) {
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t at = src + c * rows * (TT_MVMUL_TILE_DIM + 1u);
        write(base + dsv41_section_exps_at(first + c, rows), at, rows);
        write(base + dsv41_section_datums_at(section, first + c, rows), at + rows, rows * TT_MVMUL_TILE_DIM);
    }
}

// Counts the sections landed and reads more into the buffers free.
static void dsv41_shared_reads(Dsv41SharedReads &s) {
    while (s.landed < s.issued && noc_done_id(DSV41_SHARED_READ_ID + s.landed % 2u)) {
        ++s.landed;
    }
    while (s.issued < s.sections && s.issued - s.consumed < s.ahead && s.issued - s.landed < 2u) {
        mvmul_read_strip(DramRef{s.coord, 0u}, s.src + s.issued * s.bytes, s.bytes,
                         s.addr + s.issued % s.slots * s.bytes, DSV41_SHARED_READ_ID + s.issued % 2u);
        ++s.issued;
    }
}

// Whether the `words` words (16 B apart) at `addr` on tiles coord(0) to coord(count - 1) are each ok(word), polled
// into `stage` under transaction `id`, a read of each tile's in flight at a time. Two polls on one transaction must not
// alternate: each would see the other's read in flight and never its own done.
template<typename Coord, typename Ok>
static bool dsv41_words_poll(uint32_t count, uint32_t words, Coord coord, uint32_t addr, uint32_t stage, uint32_t id,
                             bool &polling, Ok ok) {
    if (polling && !noc_done_id(id)) {
        return false;
    }
    if (polling) {
        polling = false;
        bool all = true;
        for (uint32_t i = 0; i < count * words; ++i) {
            all &= ok(poll_word(stage + 16u * i));
        }
        if (all) {
            return true;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        mvmul_read_strip(DramRef{coord(i), 0u}, addr, 16u * words, stage + 16u * words * i, id);
    }
    polling = true;
    return false;
}

// dsv41_words_poll's for words that show `layer` or a layer after it.
template<typename Coord>
static bool dsv41_words_ready(uint32_t count, uint32_t words, Coord coord, uint32_t addr, uint32_t stage, uint32_t id,
                              uint32_t layer, bool &polling) {
    return dsv41_words_poll(count, words, coord, addr, stage, id, polling,
                            [&](uint32_t word) { return !tt_nonce_before(word, layer); });
}

// The member job's shape, set before anything of the job runs (dsv41_moe).
static Dsv41Shape dsv41_job_shape;
// Whether the member's job is a draft step's (TT_DSV41_STEP_DRAFT), set with the shape.
static bool dsv41_job_draft;
#if TT_DSV41_LOWLAT
// Whether the member's launch's users are pairs (TT_DSV41_UNROUTED_PAIRS), set with the shape; every launch's of the
// pairs image.
#if defined(TT_FW_PAIRS)
constexpr bool dsv41_job_pairs = true;
#else
static bool dsv41_job_pairs;
#endif
// Whether the member's job attends by heads (dsv41_by_heads of its shape), and a row's members and its chip's rows'
// unit rounds then (dsv41_row_members, dsv41_shape_unit_rounds). No launch of the prefill image attends by heads.
static bool dsv41_job_heads() {
#if defined(TT_FW_PREFILL) || defined(TT_FW_PAIRS)
    return false;
#else
    return dsv41_by_heads(dsv41_job_shape);
#endif
}
static uint32_t dsv41_job_row_members() {
    return dsv41_job_heads() ? 1u + TT_DSV41_HEADS_UNITS : TT_DSV41_ROW_UNITS;
}
static uint32_t dsv41_job_unit_rounds() {
    return dsv41_job_heads() ? 1u : dsv41_unit_rounds(dsv41_job_shape.attend_rows);
}
// The member's units' areas (Dsv41UnitLay) by its job's shape, and where they hold the keys' address `addr` of the
// window's lay: the merges' areas.
static const Dsv41UnitLay &dsv41_ul() {
    return dsv41_job_heads() ? dsv41_unit_lay_heads : dsv41_unit_lay_window;
}
static uint32_t dsv41_unit_at(uint32_t addr) {
    return dsv41_ul().keys + addr - TT_DSV41_UNIT_KEYS_ADDR;
}
#if defined(TT_FW_PREFILL)
// The pipelined front (dsv41.h, TT_DSV41_BENCH_FRONTS), set with the shape: whether the member's launch lays it, the
// shape its front roles go by (dsv41_fronts_shape: the job's own in a launch without it) and the job's own beside it.
static bool pf_job_fronts;
static Dsv41Shape pf_job_front, pf_job_back;
#endif
#else
#if defined(TT_FW_PREFILL)
// The pipelined front (dsv41.h, TT_DSV41_BENCH_FRONTS), set with the shape: whether the member's launch lays it, the
// shape its front roles go by (dsv41_fronts_shape: the job's own in a launch without it) and the job's own beside it.
static bool pf_job_fronts;
static Dsv41Shape pf_job_front, pf_job_back;
#endif
#endif

#if TT_DSV41_LOWLAT
// The rows the member's chip attends (dsv41_attends of its place). On a chip that attends none a row's roles (its
// attention member's and its units') have no row.
static uint32_t dsv41_job_attends(const volatile TtDsv41MoeJob &job) {
    return dsv41_attends(dsv41_job_shape, job.places[job.chip] % TT_DSV41_BLOCK_CHIPS);
}

#endif
// The shape the chain's front places are laid by: the q_b rectangles, the q_a ring and a wave's repackers. The
// member's job's, but under the prefill image its front roles' (pf_job_front).
static const Dsv41Shape &dsv41_front_shape() {
#if defined(TT_FW_PREFILL)
    return pf_job_front;
#else
    return dsv41_job_shape;
#endif
}

// The nonce of wave `wave` of the layer of nonce `layer` in the member's step (dsv41_wave_nonce): what a dense flag of
// that wave holds.
[[gnu::noinline]] static uint32_t dsv41_job_wave(const volatile TtDsv41MoeJob &job, uint32_t layer, uint32_t wave) {
    return dsv41_wave_nonce(job.nonce, layer, wave);
}

// The pair of the layer the member's window is on (dsv41_shared_window): its chain jobs take their slots' waves of it.
static uint32_t dsv41_window_pair;

#if defined(TT_FW_PREFILL)
// While one stands with `front` under the pipelined front, the member's job goes by its front roles' shape with its
// window on that shape's one pair: a front role's job then takes its slot's wave as in a launch of every slot,
// whichever pair the member's other jobs are on. The job's own shape and the window's pair again at its end; none
// stands inside another. The member's other cores read only what the two shapes share.
[[gnu::noinline]] static void pf_job_goes_by(const Dsv41Shape &shape, uint32_t pair) {
    copy_words(&dsv41_job_shape, &shape, sizeof(Dsv41Shape));
    dsv41_window_pair = pair;
}
struct PfFront {
    const uint32_t pair;
    const bool on;
    explicit PfFront(bool front) : pair(dsv41_window_pair), on(front && pf_job_fronts) {
        if (on) {
            pf_job_goes_by(pf_job_front, 0u);
        }
    }
    ~PfFront() {
        if (on) {
            pf_job_goes_by(pf_job_back, pair);
        }
    }
};
#endif

// The wave of slot `slot` in the pair the member's window is on.
static uint32_t dsv41_slot_wave(uint32_t slot) {
    return dsv41_pair_wave(dsv41_job_shape, dsv41_window_pair, slot);
}

// The slot of the member's team: its q_b rectangle's (dsv41_team_half).
static uint32_t dsv41_team_slot(const volatile TtDsv41MoeJob &job) {
    return dsv41_team_half(job.team, dsv41_front_shape().slots);
}

// The wave whose q_b x casts take the member's window: its team's slot's of the pair its window is on.
static uint32_t dsv41_team_wave(const volatile TtDsv41MoeJob &job) {
    return dsv41_slot_wave(dsv41_team_slot(job));
}

// The wave whose nonce the flags of the shared expert's span `span` hold in the pair the member's window is on
// (dsv41_span_wave).
static uint32_t dsv41_window_span_wave(uint32_t span) {
    return dsv41_span_wave(dsv41_job_shape, dsv41_window_pair, span);
}

// Whether the pair the member's window is on is before the layer's last: its shared expert runs whole in the window,
// its down jobs too, where the last pair's down jobs run in the pass.
static bool dsv41_window_early() {
    return dsv41_window_pair + 1u < dsv41_job_shape.pairs;
}

// The steps the tile's job has run in a looped launch (TtDsv41Loop); none without a loop.
static uint32_t dsv41_steps_done(uint32_t step_ends) {
    return step_ends & TT_DSV41_STEP_LOOP ? poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, done)) : 0u;
}

// Kind `kind`'s job of a looped launch's tile as its store holds it (TtDsv41KindStore).
template<typename Job> static const volatile Job &dsv41_kind_job(uint32_t kind) {
    return *(const volatile Job *)dsv41_kind_store(kind);
}

// The step bench's control on this tile (TtDsv41StepControl): on the control image its word of a looped launch's
// kind 0 store, read by the tile's loop line, which every launch lays; on a served image none, a constant, so no
// forced fault is in its code.
#if defined(TT_FW_STEP_CONTROL)
static uint32_t dsv41_step_control() {
    if (poll_word(TT_DSV41_LOOP_ADDR + uint32_t(__builtin_offsetof(TtDsv41Loop, steps))) == 0u) {
        return TT_DSV41_CONTROL_NONE;
    }
    return PHYS_RD32(dsv41_kind_store(0u) + uint32_t(__builtin_offsetof(TtDsv41KindStore, control)));
}
#else
constexpr uint32_t dsv41_step_control() {
    return TT_DSV41_CONTROL_NONE;
}
#endif

#if defined(TT_FW_PAIRS)
// Whether the tile's chip is idle in a looped launch's lay (TtDsv41KindStore's idle; a launch that is not looped
// lays no store): its home rows take no expert.
static bool dsv41_idle(uint32_t step_ends) {
    return (step_ends & TT_DSV41_STEP_LOOP) &&
           PHYS_RD32(dsv41_kind_store(0u) + uint32_t(__builtin_offsetof(TtDsv41KindStore, idle))) != 0u;
}
#endif

#if !defined(TT_FW_PREFILL)
// Whether the lay runs so few pairs that no ring is read ahead (TtDsv41KindStore's quiet; a launch that is not looped
// lays no store).
static bool dsv41_quiet(uint32_t step_ends) {
    return (step_ends & TT_DSV41_STEP_LOOP) &&
           PHYS_RD32(dsv41_kind_store(0u) + uint32_t(__builtin_offsetof(TtDsv41KindStore, quiet))) != 0u;
}
#endif

// A control's idle of `cycles` wall clock cycles: reached on the control image alone (on a served image every call
// is behind dsv41_step_control's constant).
static void dsv41_control_idle(uint32_t cycles) {
    const uint32_t begin = wall_clock();
    while (wall_clock() - begin < cycles) {
    }
}

// What a count that runs on over a looped launch's steps held before the step the tile runs, a step of kind k adding
// `count`(k), a function of that kind's stored job (dsv41_kinds_before); none without a loop, whose tiles have no
// store.
template<typename Count> static uint32_t dsv41_before(uint32_t step_ends, Count count) {
    const uint32_t done = dsv41_steps_done(step_ends);
    return done ? dsv41_kinds_before(done, count(0u), count(1u)) : 0u;
}

// The windows and the passes of a member's steps of the launch before the one it runs: the launch's counts run on over
// its steps, so a step's thresholds of them are past these.
[[gnu::noinline]] static uint32_t dsv41_windows_before(const volatile TtDsv41MoeJob &job) {
    return dsv41_before(job.step_ends, [](uint32_t kind) {
        const volatile TtDsv41MoeJob &of = dsv41_kind_job<TtDsv41MoeJob>(kind);
        return dsv41_windows(of.passes, of.step_ends);
    });
}
// What a count of K a wave of slot `slot` has reached, in K, once the wave of the pair the member's window (the
// launch step's `ordinal`-th) is on is in (dsv41_slot_waves).
static uint32_t dsv41_window_slot_waves(const volatile TtDsv41MoeJob &job, uint32_t ordinal, uint32_t slot) {
    return dsv41_slot_waves(dsv41_job_shape, dsv41_job_shape.waves, dsv41_windows_before(job) + ordinal,
                            dsv41_slot_wave(slot));
}
[[gnu::noinline]] static uint32_t dsv41_passes_before(const volatile TtDsv41MoeJob &job) {
    return dsv41_before(job.step_ends,
                        [](uint32_t kind) -> uint32_t { return dsv41_kind_job<TtDsv41MoeJob>(kind).passes; });
}

// A holder job's pull of role `role` and index `index`: its span's (index / places: the shared expert's
// span, or the chain's slot) two span sections of `rows` rows from its place's router tile, then `nonce` in its role's
// word and, at `pulled` if any, in the router tile's word of its span, acknowledged (an attention holder's;
// an FFN holder's of a pair before the layer's last, whose spans the next pair's x_attn takes): its wave's in a
// window, the relay's layer's in the head.
static void dsv41_hold(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t index, uint32_t rows, uint32_t nonce,
                       uint32_t pulled) {
    const uint32_t h = index / TT_DSV41_BLOCK_CHIPS, q = index % TT_DSV41_BLOCK_CHIPS;
    const uint32_t blocks = rows / TT_MVMUL_TILE_DIM;
    mvmul_read_strip(DramRef{job.router_coord[q], 0u},
                     TT_DSV41_ROUTER_SPANS_ADDR + 2u * h * TT_DSV41_ROUTER_SPANS_BYTES,
                     2u * dsv41_shared_x_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS, blocks),
                     TT_DSV41_MOE_HOLDER_SPANS_ADDR, DSV41_SHARED_X_ID);
    while (!noc_done_id(DSV41_SHARED_X_ID)) {
    }
    store_settled(dsv41_shared_word(role), nonce);
    if (pulled) {
        noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[q], pulled + h * 16u,
                          dsv41_shared_word(role), 16u, DSV41_SHARED_WRITE_ID);
        noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    }
}

// dsv41_hold's of a half of the block's rows by an attention holder: the head's.
static void dsv41_shared_hold(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t index, uint32_t nonce) {
    dsv41_hold(job, role, index, dsv41_job_shape.half_rows, nonce, TT_DSV41_ROUTER_ATTN_PULLED_ADDR);
}

static void dsv41_shared_gate_up(const volatile TtDsv41MoeJob &job, uint32_t index, Dsv41SharedReads &w,
                                 uint32_t layer);
static void dsv41_shared_send(const volatile TtDsv41MoeJob &job, uint32_t layer);
static void dsv41_shared_qkv(const volatile TtDsv41MoeJob &job, uint32_t index, Dsv41SharedReads &w, uint32_t layer,
                             uint32_t l, bool indexed);
static void dsv41_shared_q_b(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t slot, Dsv41SharedReads &w,
                             uint32_t layer);
static void dsv41_shared_part(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t index, uint32_t wave,
                              uint32_t waves, Dsv41SharedReads &w, uint32_t layer);
struct Dsv41SharedWindow;
static bool dsv41_wkv_run(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, uint32_t index);
static void dsv41_send_chunks(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t nonce, uint32_t kind,
                              uint32_t piece, uint32_t src, uint32_t bytes, uint32_t n, uint32_t group);
static void dsv41_q_repack(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer);
#if TT_DSV41_LOWLAT
static void dsv41_kv_out(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer);
static void dsv41_tops_out(const volatile TtDsv41MoeJob &job, const volatile TtDsv41ScanJob &s, uint32_t index,
                           uint32_t layer);
#endif
#if defined(TT_FW_PREFILL)
// The prefill image's ranks go to their rows' records in DRAM (dsv41_sum_record_fw.cpp): a gatherer's own-chip
// slices from its NCRISC through NoC 0's initiator of its BRISC's repack, each in its turn.
static void sum_record_repack_turn(const volatile TtDsv41MoeJob &job);
static void sum_record_push_begin();
static void sum_record_forward(const volatile TtDsv41MoeJob &job, uint32_t nonce, bool later, uint32_t row,
                               uint32_t rank, uint32_t summer, uint32_t flag, uint32_t slice, uint32_t tail);
static void sum_record_forwarded();
// Whether a line the host laid once a launch, under `launch`, is of the launch whose step a job of ends `step_ends`
// runs under `step` (dsv41_prefill_fw.cpp).
static bool pf_launch_runs(uint32_t launch, uint32_t step, uint32_t step_ends);
// A chain's scanner's compress job's makings to its run's home chip, where decode sends a job's KEYS pieces
// (dsv41_prefill_fw.cpp).
static void pf_entries_out(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c, uint32_t user,
                           uint32_t keys, uint32_t layer);
#if defined(TT_FW_PF_INDEX)
// A chain's index piece to the launch's scanning chip, where decode sends it down its block (dsv41_prefill_fw.cpp).
static void pf_index_out(const volatile TtDsv41MoeJob &job, uint32_t kind, uint32_t piece, uint32_t out, uint32_t bytes,
                         uint32_t layer);
#endif
// A part step's rows that are none (dsv41_pf_row_none), as a chain's tiles take them by their chain line
// (dsv41_prefill_fw.cpp): of a run of block rows, those that are rows; an owner's users that are none, and such a
// user's route; a repacker's group's rows that are rows, and the zero o of the others.
static uint32_t pf_chain_rows(uint32_t step, uint32_t step_ends, uint32_t first, uint32_t count);
static uint32_t pf_users_none(const volatile TtDsv41OwnerJob &job);
static void pf_route_none(uint32_t u, uint32_t nonce);
static uint32_t pf_repack_rows(const volatile TtDsv41MoeJob &job, uint32_t index);
// Whether a repacker's group's q pieces of a layer are held yet by the launch's pace (dsv41_prefill_fw.cpp).
static bool pf_q_held(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer);
static void pf_o_none(const volatile TtDsv41MoeJob &job, uint32_t index);
// A member's ring's reads in flight under the prefill image (dsv41_prefill_fw.cpp).
static bool pf_ring_flight(const volatile TtDsv41MoeJob &job, ByteRing &r);
#endif
static void dsv41_o_repack(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t wave);
static void dsv41_merges_out(const volatile TtDsv41MoeJob &job, uint32_t row, uint32_t unit, uint32_t layer);
static void dsv41_q_reorder(uint32_t pieces, uint32_t q);
#if TT_DSV41_LOWLAT
static void dsv41_unit(bool window, uint32_t selected, uint32_t q, uint32_t masks, uint32_t scale_bits, uint32_t heads);
#else
static void dsv41_unit(bool window, uint32_t selected, uint32_t q, uint32_t masks, uint32_t scale_bits);
#endif
static void dsv41_kv_entry(uint32_t out);
static void dsv41_append_tile(uint32_t earlier, uint32_t rows);
static void dsv41_unit_selected(uint32_t positions, uint32_t count, uint32_t tiles, uint32_t keys);
#if TT_DSV41_LOWLAT
static void dsv41_unit_merges(uint32_t partials, uint32_t merges, uint32_t scale_bits);
#else
static void dsv41_unit_merges(uint32_t partials, uint32_t scale_bits);
#endif
static bool dsv41_q_b_x_in(uint32_t wave);
static void dsv41_q_b_rope_ahead(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t l);
static void dsv41_index_w_out(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t h, uint32_t rows,
                              uint32_t layer);
static bool dsv41_step_scan(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t index, uint32_t layer,
                            uint32_t pass, uint16_t &step, bool &polling, volatile uint32_t &begin);
static void dsv41_scan_debug(uint32_t coord);
static bool dsv41_scan_compress(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t layer, uint32_t pass);
static void dsv41_scan_new(const volatile TtDsv41MoeJob &job, const volatile TtDsv41ScanJob &scan, uint32_t coord,
                           uint32_t layer, uint32_t pass);
static bool dsv41_scan_keys(uint32_t layer);
static bool dsv41_layer_window(const volatile TtDsv41MoeJob &job, uint32_t l);
static uint32_t dsv41_job_source(const volatile TtDsv41MoeJob &job, uint32_t l);
static uint32_t dsv41_job_ratio(const volatile TtDsv41MoeJob &job, uint32_t pass);
// A scanner's layer's TtDsv41CompressStep (its descriptor's).
static TtDsv41CompressStep dsv41_compress_step;
// A looped launch's compressor's scanner's layer: the positions of the 8 places' users of its
// chip user's number as its chip's DRAM holds them, and the layer's ratio; ratio 0 where it derives nothing. For its
// line (TT_DSV41_KEYS_DERIVED_ADDR), the steps its tile had run and its own place.
static uint32_t dsv41_loop_positions[TT_DSV41_BLOCK_CHIPS];
static uint32_t dsv41_loop_ratio;
static uint32_t dsv41_loop_steps, dsv41_loop_own;
static void dsv41_q_b_count(const volatile TtDsv41MoeJob &job, uint32_t h);
static bool dsv41_head_ring(const volatile TtDsv41MoeJob &job, ByteRing &r);
static void dsv41_head(const volatile TtDsv41MoeJob &job, ByteRing &r);
static void dsv41_owner_head(const volatile TtDsv41OwnerJob &job);
// The step edge's two hooks (dsv41.h, the step edge), a body an image. A member's own state for the step of nonce
// `next` at its end of the one of nonce `step`, in its own L1 alone: called on its BRISC once its job has returned for
// `step` (every other core of the tile halted, the job's nonce still the step's), before its mark goes to owner 0; not
// after the launch's last step nor once the job has failed. An owner's users' lines' step words, `next`, their only
// writer: called on its BRISC once every flag of the launch's mask holds `next` (the launch's nonce `launch`), when no
// step word of `next` exists anywhere; false fails the job and stores none.
static void dsv41_member_end(const volatile TtDsv41MoeJob &job, uint32_t step, uint32_t next);
static bool dsv41_owner_lines_next(const volatile TtDsv41OwnerJob &job, uint32_t launch, uint32_t next);
#if !defined(TT_FW_PREFILL)
// The step-edge latch on a column owner (dsv41.h), decode's: called where the hook is, before it, with the epoch the
// launch's first chip's flag holds.
static void dsv41_owner_latch(const volatile TtDsv41OwnerJob &job, uint32_t next, uint32_t armed);
#endif
static uint32_t dsv41_keys_written[2];

// The chip's attention members' coordinates from router tile 0's lander job to
// TT_DSV41_REPACK_ATTENDS_ADDR.
static void dsv41_attends_in(const volatile TtDsv41MoeJob &job) {
    noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[0],
             TT_DSV41_HUB_COORDS_ADDR + uint32_t(__builtin_offsetof(TtDsv41HubCoords, attend)),
             TT_DSV41_REPACK_ATTENDS_ADDR, TT_DSV41_MAX_ATTENDS * 2u, DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
}

#if TT_DSV41_LOWLAT
// The attention member of row `row` of the chip's attention rows, from the table dsv41_attends_in read.
static uint32_t dsv41_attend_coord(uint32_t row) {
    return ((const volatile uint16_t *)TT_DSV41_REPACK_ATTENDS_ADDR)[row / TT_DSV41_ATTEND_ROWS];
}

#endif
// The users' position words a 64 B line of DRAM.
constexpr uint32_t dsv41_users_line = 16u;

// `users` block users' positions from block user `first` (past rope_addr's table) on DRAM channel `coord`
// to `stage`, congruent with them mod 64 (as DRAM reads land).
static void dsv41_users_in(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t first, uint32_t users,
                           uint32_t stage) {
    mvmul_read_strip(DramRef{coord, 0u}, job.rope_addr + TT_DSV41_ROPE_USERS_AT + first * 4u, users * 4u, stage,
                     DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
}

#if defined(TT_FW_PREFILL)
// A group's pass's `users` users' positions at `stage` (dsv41_users_in's): the schedule's words are the launch's
// first cohort's, a later cohort's a step's rows of the home's stream on each (TtDsv41PfChainLine), as a walk's next
// step's are (dsv41_owner_lines_next).
static void pf_cohort_positions(uint32_t pass, uint32_t stage, uint32_t users) {
    const uint32_t on = pf_pass_cohort(pass) * ((const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR)->step_rows;
    if (on == 0u) {
        return;
    }
    volatile uint32_t *words = (volatile uint32_t *)stage;
    for (uint32_t u = 0; u < users; ++u) {
        words[u] = words[u] + on;
    }
    settle(stage + (users - 1u) * 4u);
}
// The pass whose table dsv41_q_b_rope_in reads (dsv41_q_b_rope_ahead's), for its users' positions' cohort.
static uint32_t pf_rope_pass;
#endif

// The schedule's plain RoPE tiles' line (TtDsv41RopeTiles, past the users' positions) from DRAM channel `coord` to
// `stage`, issued on the users' transaction: dsv41_users_in's wait covers it.
static void dsv41_plain_rope_read(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t stage) {
    mvmul_read_strip(DramRef{coord, 0u}, job.rope_addr + TT_DSV41_ROPE_PLAIN_AT, sizeof(TtDsv41RopeTiles), stage,
                     DSV41_SHARED_POLL_ID);
}

// A pass's RoPE table's tiles: rope_addr's on DRAM channel `coord`, or a window pass's (the plain table's) from the
// schedule's line `plain` (dsv41_plain_rope_read's, once in). False for a line no host wrote. Out of line: the row
// entries and the q_b jobs both ask.
[[gnu::noinline]] static bool dsv41_rope_tiles(const volatile TtDsv41MoeJob &job, uint32_t coord,
                                               const volatile TtDsv41RopeTiles *plain, TtDsv41RopeTiles &tiles) {
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        tiles.coord[t] = plain ? plain->coord[t] : coord;
        tiles.addr[t] = plain ? plain->addr[t] : job.rope_addr + t * TT_DSV41_ROPE_TILE_BYTES;
        if (tiles.addr[t] == 0u || tiles.addr[t] % 64u != 0u) {
            return false;
        }
    }
    return true;
}

#if TT_DSV41_LOWLAT
#if defined(TT_FW_PREFILL)
// The step's shape of `chip_rows` rows a chip, user_rows a user (dsv41_shape), out of line: each job takes its own
// once.
[[gnu::noinline]] static Dsv41Shape dsv41_step_shape(uint32_t chip_rows, uint32_t user_rows) {
    return dsv41_shape(chip_rows, user_rows);
}
#endif
#else
// The step's shape of `chip_rows` rows a chip, user_rows a user (dsv41_shape), out of line: each job takes its own
// once.
[[gnu::noinline]] static Dsv41Shape dsv41_step_shape(uint32_t chip_rows, uint32_t user_rows) {
    return dsv41_shape(chip_rows, user_rows);
}
#endif

#if TT_DSV41_LOWLAT
// A member's levers (TT_DSV41_UNROUTED_*). The low-latency image runs unrouted launches alone (dsv41_moe_runs refuses
// a routed launch's job) and says so here, where the compiler drops a routed launch's code from the member's part:
// it has no room for that beside the track's.
#if defined(TT_FW_PAIRS)
// But the pairs image (rules.py, TT_FW_PAIRS) runs routed launches alone, their users pairs (dsv41_moe_runs refuses
// an unrouted launch's job): there the compiler drops an unrouted launch's code.
static uint32_t dsv41_levers(const volatile TtDsv41MoeJob &) {
    return 0u;
}
#else
static uint32_t dsv41_levers(const volatile TtDsv41MoeJob &job) {
    return job.unrouted | TT_DSV41_UNROUTED;
}
#endif
// Whether a member's launch's users are pairs: its levers' bit (TT_DSV41_UNROUTED_PAIRS), or the pairs image.
static bool dsv41_moe_pairs(const volatile TtDsv41MoeJob &job) {
#if defined(TT_FW_PAIRS)
    return true;
#else
    return dsv41_levers(job) & TT_DSV41_UNROUTED_PAIRS;
#endif
}

// The block's rows of a job's launch and an owner's column rows of them: its homes' (dsv41_homes_of its bench wave)
// chips' rows, a member's, a lander's or Engram's owner's `users` and an owner's chip_users.
static uint32_t dsv41_job_block_rows(const volatile TtDsv41MoeJob &job) {
    return dsv41_homes_of(job.bench_wave_rows) * job.users;
}
static uint32_t dsv41_job_block_rows(const volatile TtDsv41LanderJob &job) {
    return dsv41_homes_of(job.bench_wave_rows) * job.users;
}
static uint32_t dsv41_job_block_rows(const volatile TtDsv41EngramOwnerJob &job) {
    return dsv41_homes_of(job.bench_wave_rows) * job.users;
}
static uint32_t dsv41_job_block_rows(const volatile TtDsv41OwnerJob &job) {
    return dsv41_homes_of(job.bench_wave_rows) * job.chip_users;
}
template<typename Job> static uint32_t dsv41_job_column_rows(const Job &job) {
    return dsv41_job_block_rows(job) / TT_DSV41_CHIP_OWNERS;
}
// A layer's AG8 pieces of a member's launch, a reducer's count of them.
static uint32_t dsv41_job_pieces(const volatile TtDsv41MoeJob &job) {
    return dsv41_job_block_rows(job) / TT_DSV41_AG8_ROWS;
}

#endif
// A job's bench wave as this image reads it: the prefill image takes the one-slot bit (TT_DSV41_BENCH_ONE_SLOT) out
// of it; decode's images, whose launches never lay the bit, read the value as a wave past its homes bit
// (TT_DSV41_BENCH_HALF_HOMES).
constexpr uint32_t dsv41_image_bench_wave(uint32_t bench_wave_rows) {
#if defined(TT_FW_PREFILL)
    return dsv41_bench_wave_of(bench_wave_rows);
#else
#if TT_DSV41_LOWLAT
    return bench_wave_rows & ~TT_DSV41_BENCH_HALF_HOMES;
#else
    return bench_wave_rows;
#endif
#endif
}

// A launch's shape with its jobs' bench wave (dsv41_launch_shape), out of line likewise. A wave no shape runs fails
// where the job checks its shape (dsv41_shape_runs). Under the prefill image the chain's slots are at most the cap the
// bench wave states (dsv41_capped_shape).
[[gnu::noinline]] static Dsv41Shape dsv41_bench_shape(uint32_t chip_rows, uint32_t user_rows,
                                                      uint32_t bench_wave_rows) {
#if defined(TT_FW_PREFILL)
    return dsv41_capped_shape(dsv41_launch_shape(chip_rows, user_rows, dsv41_bench_wave_of(bench_wave_rows)),
                              dsv41_slots_cap(bench_wave_rows));
#else
    return dsv41_launch_shape(chip_rows, user_rows, bench_wave_rows);
#endif
}

#if defined(TT_FW_PREFILL)
// The shape a launch's front roles go by with its jobs' bench wave (dsv41_fronts_shape), out of line likewise.
[[gnu::noinline]] static Dsv41Shape pf_fronts_shape(uint32_t chip_rows, uint32_t user_rows, uint32_t bench_wave_rows) {
    return dsv41_fronts_shape(dsv41_launch_shape(chip_rows, user_rows, dsv41_bench_wave_of(bench_wave_rows)),
                              bench_wave_rows);
}

// The 16 B at `addr` on the tile at `coord` read into `line`, under the member's poll transaction, which no core of
// a tile has out at its job's start.
static void pf_line_in(uint32_t coord, uint32_t addr, uint32_t line) {
    noc_clear_outstanding(NOC0_BASE, DSV41_SHARED_POLL_ID);
    noc_read_to_l1_async_id(DSV41_SHARED_POLL_ID, coord, addr, line, 16u);
    noc_wait_outstanding_id(DSV41_SHARED_POLL_ID);
}

// The launch's group `word` (TT_DSV41_ROUTER_GROUP_ADDR) taken as the tile's shift of a pass to its layer, and
// whether its units run under W + N (TT_DSV41_PF_GROUP_UNDER, of a group of more than one cohort); a word that is
// neither, or a group past two without its deal a pair (dsv41_pf_group_pairs), fails TT_EP32_ERROR_JOB. A word of no
// group is a launch of one cohort.
static bool pf_group_take(uint32_t word) {
    const uint32_t group = word & ~(TT_DSV41_PF_GROUP_UNDER | TT_DSV41_PF_GROUP_PAIRS);
    const bool under = word & TT_DSV41_PF_GROUP_UNDER, pairs = word & TT_DSV41_PF_GROUP_PAIRS;
    // A deal a pair under W + N at a group of two would deal a cohort's rows before its routes.
    if ((group != 0u && !dsv41_pf_group_ok(group)) || (under && (group < 2u || !pf_under_built)) ||
        (pairs && (group < 2u || (under && group == 2u))) || (!pairs && dsv41_pf_group_pairs(group))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    pf_group_shift = group ? dsv41_pf_group_shift(group) : 0u;
    pf_deal_shift = pairs ? 1u : 0u;
    pf_under_take(under);
    return true;
}

// The tile check (TtDsv41PfWaveSeen): whether the router tile at `coord` holds the bench wave `own` that its reader,
// of launch `nonce`, was laid. The tile's line is read into `line`, which then holds what the reader saw, with the
// wall clock cycles since `begin`; a word that differs fails TT_EP32_ERROR_JOB.
static bool pf_wave_agrees(uint32_t nonce, uint32_t coord, uint32_t own, uint32_t line, uint32_t begin) {
    pf_line_in(coord, TT_DSV41_ROUTER_SPANS_DONE_ADDR, line);
    const uint32_t seen = poll_word(line + 8u);
    if (!pf_group_take(poll_word(line + 12u))) {
        return false;
    }
    const TtDsv41PfWaveSeen record{nonce, coord, uint16_t(own), uint16_t(seen), wall_clock() - begin};
    copy_words((void *)line, &record, sizeof(record));
    settle(line + sizeof(record) - 4u);
    if (seen != own) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    return seen == own;
}

// A hub's tile check: each of its chip's router tiles (the lander's router_coord) that the launch laid (its
// TtDsv41RouterTile's nonce the hub's: the home's block and a bench without the chain lay none) against the lander's
// bench wave, the first that differs the record.
static bool pf_hub_waves_agree(uint32_t nonce) {
    const volatile TtDsv41LanderJob &lander = *(const volatile TtDsv41LanderJob *)TT_DSV41_HUB_LANDER_ADDR;
    const uint32_t begin = wall_clock();
    // A hub whose chip's router tiles the launch lays none of takes no group.
    pf_group_shift = 0u;
    pf_deal_shift = 0u;
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        pf_line_in(lander.router_coord[q], TT_DSV41_ROUTER_TILE_ADDR, TT_DSV41_HUB_STAGE_ADDR + 16u);
        if (poll_word(TT_DSV41_HUB_STAGE_ADDR + 16u) == nonce &&
            !pf_wave_agrees(nonce, lander.router_coord[q], lander.bench_wave_rows, TT_DSV41_HUB_STAGE_ADDR, begin)) {
            return false;
        }
    }
    return true;
}
#endif

// The rows of the row's run before its user's own (its run's earlier users'; none for a user alone).
static uint32_t dsv41_earlier_rows(const volatile TtDsv41RowEntry &e) {
    return e.run_row / dsv41_job_shape.user_rows * dsv41_job_shape.user_rows;
}

// Window tile t's masked run for the entry's row of a step whose run's first user's word is `start`: its window holds
// the positions before `start` from its entry's floor on (dsv41_window_run_from). A prefill launch's entries hold
// no floor.
static Dsv41Run dsv41_row_window_run(const volatile TtDsv41RowEntry &e, uint32_t start, uint32_t t) {
#if defined(TT_FW_PREFILL)
    return dsv41_window_run(e.position, start, t);
#else
    return dsv41_window_run_from(e.position, start, e.floor, t);
#endif
}

#if TT_DSV41_LOWLAT
// The home of row `row` of the member's chip's attention rows (dsv41_attend_home).
static Dsv41RowHome dsv41_job_attend_home(const volatile TtDsv41MoeJob &job, uint32_t row) {
    return dsv41_attend_home(dsv41_job_shape, job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, row);
}

#endif
#if TT_DSV41_LOWLAT
// A turn's word (TtDsv41RowEntry's, TtDsv41CompressStep's) as this step takes it: TT_DSV41_TURN_ROW and its halves
// in the looped launch's step it names (dsv41_turn_step) and in a launch with no loop, 0 in any other step.
static uint32_t dsv41_turn_now(const volatile TtDsv41MoeJob &job, uint32_t word) {
    const volatile TtDsv41Loop &loop = *(const volatile TtDsv41Loop *)TT_DSV41_LOOP_ADDR;
    const bool over = (job.step_ends & TT_DSV41_STEP_LOOP) && loop.done != dsv41_turn_step(word);
    return over ? 0u : word & (TT_DSV41_TURN_ROW | ((1u << TT_DSV41_TURN_STEP_SHIFT) - 1u));
}
#endif
// Row `row`'s entry from the member's DRAM channel `coord` into the unit's areas, then its schedule:
// its position (its run's first user's, staged in its RoPE rows, plus its row in the run; a user alone is a
// run), its window tiles' masks and its RoPE rows (each chunk's 4 copies of its row of rope_addr's table). False for
// an entry past the step's shapes, a run the step does not run (dsv41_run_fits) or whose own user's position word is
// not its row's in the run, a window tile masking more than one run, or an unscanned row whose position completes
// more entries than a row selects. Pass l's: its source's, a window
// layer's with no selections and the plain table's RoPE rows. A draft step's (TT_DSV41_STEP_DRAFT): a user
// alone, its window tiles' masks its stage's ring's for every row (dsv41_draft_window_run) and its append tile's
// showing every row of its user. `row` is the chip's attention row, its entries a source's attend_rows in that order.
static bool dsv41_row_in(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t row, uint32_t l) {
    constexpr uint32_t quad = 4u, line = dsv41_users_line;
    const bool window = dsv41_layer_window(job, l);
#if TT_DSV41_LOWLAT
    const Dsv41Shape &shape = dsv41_job_shape;
#endif
    mvmul_read_strip(DramRef{coord, 0u},
#if TT_DSV41_LOWLAT
                     TT_DSV41_ROWS_DRAM_ADDR +
                         (dsv41_job_source(job, l) * shape.attend_rows + row) * TT_DSV41_ROW_ENTRY_BYTES,
                     TT_DSV41_ROW_ENTRY_BYTES, dsv41_ul().row, DSV41_SHARED_POLL_ID);
#else
                     TT_DSV41_ROWS_DRAM_ADDR + (dsv41_job_source(job, l) * job.users + row) * TT_DSV41_ROW_ENTRY_BYTES,
                     TT_DSV41_ROW_ENTRY_BYTES, TT_DSV41_UNIT_ROW_ADDR, DSV41_SHARED_POLL_ID);
#endif
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
#if TT_DSV41_LOWLAT
    volatile TtDsv41RowEntry &e = *(volatile TtDsv41RowEntry *)dsv41_ul().row;
    const Dsv41RowHome home = dsv41_job_attend_home(job, row);
    e.turn = dsv41_turn_now(job, e.turn);
    // A draft step's run is a pair alone: its block is slot A's rows and slot B's first.
    if (e.run_row >= e.run_rows || e.run_row > home.chip_row ||
        !dsv41_run_fits(shape, home.chip_row - e.run_row, e.run_rows) ||
#else
    volatile TtDsv41RowEntry &e = *(volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
    const Dsv41Shape &shape = dsv41_job_shape;
    if (e.run_row >= e.run_rows || e.run_row > row || !dsv41_run_fits(shape, row - e.run_row, e.run_rows) ||
#endif
        e.selected > TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM || e.layers == 0u ||
#if TT_DSV41_LOWLAT
        (dsv41_job_draft && e.run_rows != (dsv41_job_pairs ? 2u : 1u) * shape.user_rows)) {
#else
        (dsv41_job_draft && e.run_rows != shape.user_rows)) {
#endif
        return false;
    }
    if (window) {
        e.selected = 0u;
        e.scanned = 0u;
    }
    // The run's first user's word and the row's own user's, which q_b's RoPE takes: consecutive rows' positions.
#if TT_DSV41_LOWLAT
    const uint32_t first = home.chip_row - e.run_row, earlier = dsv41_earlier_rows(e);
    const uint32_t user = dsv41_chip_block_row(shape, home.place, first) / shape.user_rows,
                   own = dsv41_chip_block_row(shape, home.place, first + earlier) / shape.user_rows;
#else
    const uint32_t place = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, earlier = dsv41_earlier_rows(e);
    const uint32_t user = dsv41_chip_block_row(shape, place, row - e.run_row) / shape.user_rows,
                   own = dsv41_chip_block_row(shape, place, row - e.run_row + earlier) / shape.user_rows;
#endif
    static_assert(TT_DSV41_UNIT_ROW_ADDR % 64u == 0u && __builtin_offsetof(TtDsv41RowEntry, rope) == 0u);
    if (own < user || own / line - user / line > 1u) {
        return false;
    }
    // A window pass's plain tiles' line comes with the users' words, past their two lines.
    const volatile TtDsv41RopeTiles *plain = window ? (const volatile TtDsv41RopeTiles *)&e.rope[2u * line] : nullptr;
    if (plain) {
        dsv41_plain_rope_read(job, coord, (uint32_t)plain);
    }
    dsv41_users_in(job, coord, user / line * line, (own / line - user / line + 1u) * line, (uint32_t)&e.rope[0]);
#if defined(TT_FW_PREFILL)
    pf_cohort_positions(l, (uint32_t)&e.rope[0], (own / line - user / line + 1u) * line);
#endif
    const volatile uint32_t *words = (const volatile uint32_t *)&e.rope[0];
    const uint32_t start = words[user % line];
    TtDsv41RopeTiles tiles;
    if (words[own - user / line * line] != start + earlier || !dsv41_rope_tiles(job, coord, plain, tiles)) {
        return false;
    }
    e.position = start + e.run_row;
#if !defined(TT_FW_PREFILL)
    // An unscanned row's selections are a range from its entry's first (dsv41_unscanned_held), counted here at
    // the row's position: a looped launch's steps move it. Past a group's entries the row is held at them and the
    // job runs on: the host lets no such row commit.
    if (!window && !e.scanned) {
        const uint32_t selected = dsv41_unscanned_held(e.position, dsv41_job_ratio(job, l));
        e.selected = selected;
        for (uint32_t t = 0; t < TT_DSV41_SELECTED_TILES; ++t) {
            const Dsv41Run run = dsv41_selected_run(selected, t);
            const TtDsv41AttnMask mask = dsv41_attn_mask(run.lo, run.hi);
            copy_words((void *)&e.masks[TT_DSV41_WINDOW_TILES + TT_DSV41_APPEND_TILES + t], &mask, sizeof(mask));
        }
    }
#endif
    for (uint32_t t = 0; t < TT_DSV41_WINDOW_TILES; ++t) {
        const Dsv41Run run = dsv41_job_draft ? dsv41_draft_window_run(start, t) : dsv41_row_window_run(e, start, t);
        if (run.lo > run.hi) {
            return false;
        }
        const TtDsv41AttnMask mask = dsv41_attn_mask(run.lo, run.hi);
        copy_words((void *)&e.masks[t], &mask, sizeof(mask));
    }
    if (dsv41_job_draft) {
#if TT_DSV41_LOWLAT
        const TtDsv41AttnMask rows =
            dsv41_attn_mask(dsv41_draft_block_rows(dsv41_job_pairs, shape.user_rows), TT_MVMUL_TILE_DIM);
#else
        const TtDsv41AttnMask rows = dsv41_attn_mask(shape.user_rows, TT_MVMUL_TILE_DIM);
#endif
        copy_words((void *)&e.masks[TT_DSV41_WINDOW_TILES], &rows, sizeof(rows));
    }
    for (uint32_t c = 0; c < TT_DSV41_MERGE_ROPE_CHUNKS; ++c) {
        for (uint32_t r = 0; r < quad; ++r) {
            mvmul_read_strip(DramRef{tiles.coord[c], 0u}, tiles.addr[c] + e.position * 64u, 64u,
                             (uint32_t)&e.rope[(c * quad + r) * TT_MVMUL_TILE_DIM], DSV41_SHARED_POLL_ID);
        }
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    return true;
}

// The row of pass `pass`'s layer slot (dsv41_pass_slot) in the tables every channel holds a row a slot of. The
// launch's stride is the base's the member reads ahead from: its own range has none where it holds no sections.
static uint32_t dsv41_table_row(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    const volatile TtDsv41Bases &bases = *(const volatile TtDsv41Bases *)TT_DSV41_MOE_BASES_ADDR;
    return dsv41_pass_slot(job.slot, dsv41_pass_layer(pass), bases.base[bases.ahead].stride);
}

// Where the row's user's window of pass `l` lies on its channel, from its entry (dsv41_row_in): the pass's layer's,
// or in a draft step its stage's ring.
static uint32_t dsv41_window_dram(const volatile TtDsv41MoeJob &job, uint32_t l) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    return dsv41_job_draft ? dsv41_ring_window(e.window_addr, e.layers, dsv41_draft_stage(dsv41_table_row(job, l)))
                           : e.window_addr + l % e.layers * TT_DSV41_WINDOW_BYTES;
}

// The row's user's window of pass `l` (dsv41_window_dram) into the unit's keys.
static void dsv41_window_in(const volatile TtDsv41MoeJob &job, uint32_t l) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    mvmul_read_strip(DramRef{e.window_coord, 0u}, dsv41_window_dram(job, l), TT_DSV41_WINDOW_BYTES, dsv41_ul().keys,
                     DSV41_SHARED_POLL_ID);
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
    mvmul_read_strip(DramRef{e.window_coord, 0u}, dsv41_window_dram(job, l), TT_DSV41_WINDOW_BYTES,
                     TT_DSV41_UNIT_KEYS_ADDR, DSV41_SHARED_POLL_ID);
#endif
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
}

// The window's kv_norm weights of pass `l` (from the row's entry, on the member's DRAM channel `coord`), the
// chip's attention members' coordinates (from router tile 0's lander job, as a repacker reads them) and the row's
// RoPE chunks' rows (each chunk's first) at TT_DSV41_KV_ROPE_ADDR.
static void dsv41_append_reads(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t l) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    for (uint32_t c = 0; c < TT_DSV41_MERGE_ROPE_CHUNKS; ++c) {
        copy_words((void *)(TT_DSV41_KV_ROPE_ADDR + c * TT_MVMUL_TILE_DIM * 4u), &e.rope[c * 4u * TT_MVMUL_TILE_DIM],
                   TT_MVMUL_TILE_DIM * 4u);
    }
    mvmul_read_strip(DramRef{coord, 0u}, e.kv_norm_addr + dsv41_table_row(job, l) * TT_DSV41_KV_NORM_LAYER_BYTES,
                     TT_DSV41_KV_NORM_LAYER_BYTES, TT_DSV41_KV_NORM_ADDR, DSV41_SHARED_POLL_ID);
    dsv41_attends_in(job);
}

// Whether chunk c of a BFP8 block of TT_DSV41_ATTN_CHUNKS chunks at `block` is FP32 normals: its exponent 7 or more,
// or its datums' magnitudes zero.
static bool dsv41_bfp8_normal(const volatile uint8_t *block, uint32_t c) {
    if (block[c] >= 7u) {
        return true;
    }
    uint32_t m = 0;
    for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
        m |= block[TT_DSV41_ATTN_CHUNKS + c * TT_MVMUL_TILE_DIM + i] & 0x7Fu;
    }
    return m == 0u;
}

// The row's kv (its 8 pieces' chunks, dsv41_attend_kv(0, p)) as one BFP8 block at TT_DSV41_KV_BLOCK_ADDR.
// False for a nonzero datum under an exponent below 7 (past FP32's normals).
static bool dsv41_kv_block() {
    constexpr uint32_t chunks = TT_DSV41_KV_CHUNKS, words = chunks * TT_MVMUL_TILE_DIM / 4u;
    static_assert(chunks == 4u, "a piece's exponents a word");
    FENCE();
    volatile uint32_t *block = (volatile uint32_t *)TT_DSV41_KV_BLOCK_ADDR;
    for (uint32_t p = 0; p < TT_DSV41_ATTN_CHUNKS / chunks; ++p) {
        const volatile uint32_t *kv = (const volatile uint32_t *)dsv41_attend_kv(0u, p);
        block[p] = kv[0];
        for (uint32_t w = 0; w < words; ++w) {
            block[TT_DSV41_ATTN_CHUNKS / 4u + p * words + w] = kv[1u + w];
        }
    }
    settle((uint32_t)&block[TT_DSV41_ATTN_CHUNKS / 4u + TT_DSV41_ATTN_CHUNKS / chunks * words - 1u]);
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        if (!dsv41_bfp8_normal((const volatile uint8_t *)TT_DSV41_KV_BLOCK_ADDR, c)) {
            return false;
        }
    }
    return true;
}

// Row `index`'s window entry to its user's slot of it (dsv41_user_entry(i), i its row in its user) and to
// each later row of its user's attention member, its flag (the layer) after it on one virtual channel, acknowledged.
// In a draft step to every other row's of its user: a block's rows all see each other.
static bool dsv41_append_out(uint32_t index, uint32_t layer) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    const uint32_t i = e.run_row - dsv41_earlier_rows(e), entry = dsv41_user_entry(i), flag = dsv41_user_entry_flag(i);
    if (!dsv41_kv_block()) {
        return false;
    }
    dsv41_kv_entry(entry);
    store_settled(flag, layer);
#if TT_DSV41_LOWLAT
    const uint32_t rows = dsv41_job_shape.user_rows, local = noc_local_coord(NOC0_BASE);
    for (uint32_t j = dsv41_job_draft ? 0u : i + 1u; j < rows; ++j) {
#else
    const volatile uint16_t *attends = (const volatile uint16_t *)TT_DSV41_REPACK_ATTENDS_ADDR;
    for (uint32_t j = dsv41_job_draft ? 0u : i + 1u; j < dsv41_job_shape.user_rows; ++j) {
#endif
        if (j == i) {
            continue;
        }
#if TT_DSV41_LOWLAT
        const uint32_t coord = dsv41_attend_coord(index - i + j);
        noc_write_ordered(NOC0_BASE, local, coord, entry, entry, TT_DSV41_WINDOW_ENTRY_BYTES, DSV41_SHARED_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, coord, flag, flag, 16u, DSV41_SHARED_WRITE_ID);
    }
    // A pair's draft block: slot B's rows' entries of it to slot A's rows too, the slots past their own user's.
    const bool shared = dsv41_job_draft && dsv41_job_pairs && e.run_row >= rows &&
                        e.run_row < dsv41_draft_block_rows(dsv41_job_pairs, rows);
    for (uint32_t j = 0; shared && j < rows; ++j) {
        const uint32_t coord = dsv41_attend_coord(index - e.run_row + j);
        noc_write_ordered(NOC0_BASE, local, coord, dsv41_block_entry(e.run_row), entry, TT_DSV41_WINDOW_ENTRY_BYTES,
#else
        const uint32_t coord = attends[(index - i + j) / TT_DSV41_ATTEND_ROWS];
        noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), coord, entry, entry, TT_DSV41_WINDOW_ENTRY_BYTES,
#endif
                          DSV41_SHARED_WRITE_ID);
#if TT_DSV41_LOWLAT
        noc_write_ordered(NOC0_BASE, local, coord, dsv41_user_entry_flag(e.run_row), flag, 16u, DSV41_SHARED_WRITE_ID);
#else
        noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), coord, flag, flag, 16u, DSV41_SHARED_WRITE_ID);
#endif
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    return true;
}

// Whether this tile's job has failed. ep32_fail only records: a wait that ends on a failure says so, and its caller
// leaves before any DRAM or peer write.
static bool dsv41_job_failed() {
    return ((const volatile TtEp32Result *)TT_EP32_RESULT_ADDR)->error != TT_EP32_ERROR_NONE;
}

// A run's pull: its row's earlier users whose entries are in, and the wall clock at its last poll. A
// poll reads one source, DSV41_RUN_POLL_CYCLES after the one before (a source may hold its entries back a whole scan
// job on an index layer, and every later row of its run polls it).
#define DSV41_RUN_POLL_CYCLES 4096u
static uint32_t dsv41_run_pulled, dsv41_run_polled;
static void dsv41_run_pull_begin() {
    dsv41_run_pulled = 0u;
    dsv41_run_polled = wall_clock() - DSV41_RUN_POLL_CYCLES;
}

// The attention member that holds the entries of user v of row `index`'s run: that user's last row's.
static uint32_t dsv41_run_source(uint32_t index, uint32_t v) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    return dsv41_attend_coord(index - e.run_row + (v + 1u) * dsv41_job_shape.user_rows - 1u);
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
    const volatile uint16_t *attends = (const volatile uint16_t *)TT_DSV41_REPACK_ATTENDS_ADDR;
    return attends[(index - e.run_row + (v + 1u) * dsv41_job_shape.user_rows - 1u) / TT_DSV41_ATTEND_ROWS];
#endif
}

// Whether row `index`'s run's earlier users' entries are in, pulled to dsv41_run_entries, the users in
// turn: a poll reads the next user's source's result and flags, and once every flag shows the layer its entries (a
// flag is read before its entry, as it was written after it). A source whose job has failed fails this one
// (TT_EP32_ERROR_PEER), and a failed job's entries are never in: its append tile is not built from a partly pulled
// area and nothing of its run is written back.
static bool dsv41_run_entries_in(uint32_t index, uint32_t layer) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    const uint32_t rows = dsv41_job_shape.user_rows, users = dsv41_earlier_rows(e) / rows,
                   flags = rows * TT_DSV41_WINDOW_ENTRY_BYTES;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    if (dsv41_job_failed()) {
        return false;
    }
    while (dsv41_run_pulled < users) {
        if (wall_clock() - dsv41_run_polled < DSV41_RUN_POLL_CYCLES) {
            return false;
        }
        const uint32_t at = dsv41_run_entries(rows, dsv41_run_pulled),
                       coord = dsv41_run_source(index, dsv41_run_pulled);
        noc_read(NOC0_BASE, local, coord, TT_EP32_RESULT_ADDR, at, 16u, DSV41_SHARED_POLL_ID);
        noc_read(NOC0_BASE, local, coord, dsv41_user_entry_flag(0u), at + flags, rows * 16u, DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE();
        dsv41_run_polled = wall_clock();
        if (((const volatile TtEp32Result *)at)->error != TT_EP32_ERROR_NONE) {
            ep32_fail(TT_EP32_ERROR_PEER);
            return false;
        }
        for (uint32_t j = 0; j < rows; ++j) {
            if (PHYS_RD32(at + flags + j * 16u) != layer) {
                return false;
            }
        }
        noc_read(NOC0_BASE, local, coord, dsv41_user_entry(0u), at, rows * TT_DSV41_WINDOW_ENTRY_BYTES,
                 DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE();
        ++dsv41_run_pulled;
        dsv41_run_polled = wall_clock() - DSV41_RUN_POLL_CYCLES;
    }
    return true;
}

// A stage for what a member reads of its chip's compress jobs, from `base` (64 B aligned): the scanners'
// coordinates, a job's line and its scanner's result, each landing congruent with its source `src` mod 64 in its own
// 64 B or more from `at`. A compress job's scratch has a flag's stage and an earlier user's keys after them.
constexpr uint32_t DSV41_RUN_COORDS_AT = 0u, DSV41_RUN_LINE_AT = 128u, DSV41_RUN_RESULT_AT = 192u,
                   DSV41_RUN_FLAG_AT = 256u, DSV41_RUN_KEYS_AT = 320u;
static_assert(TT_DSV41_MAX_CHIP_USERS * 2u <= 64u);
static uint32_t dsv41_run_stage(uint32_t base, uint32_t at, uint32_t src) {
    return base + at + src % 64u;
}

// The chip's users' compressor scanners' coordinates (its hub's, by chip user, from router tile 0's lander job) into
// the stage at `base`.
static const volatile uint16_t *dsv41_compressors_in(const volatile TtDsv41MoeJob &job, uint32_t base) {
    constexpr uint32_t src = TT_DSV41_HUB_COORDS_ADDR + uint32_t(__builtin_offsetof(TtDsv41HubCoords, compress));
    const uint32_t at = dsv41_run_stage(base, DSV41_RUN_COORDS_AT, src);
    noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[0], src, at, TT_DSV41_MAX_CHIP_USERS * 2u,
             DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    return (const volatile uint16_t *)at;
}

// One poll of the compress job on the scanner at `coord`, through the stage at `base`: its line
// (TT_DSV41_COMPRESS_RAN_ADDR, at dsv41_compress_line) and its scanner's result. False for a failed scanner
// (TT_EP32_ERROR_PEER): it ends a wait.
static uint32_t dsv41_compress_line(uint32_t base) {
    return dsv41_run_stage(base, DSV41_RUN_LINE_AT, TT_DSV41_COMPRESS_RAN_ADDR);
}
static bool dsv41_compress_poll(uint32_t coord, uint32_t base) {
    const uint32_t local = noc_local_coord(NOC0_BASE),
                   result = dsv41_run_stage(base, DSV41_RUN_RESULT_AT, TT_EP32_RESULT_ADDR);
    noc_read(NOC0_BASE, local, coord, TT_EP32_RESULT_ADDR, result, 16u, DSV41_SHARED_POLL_ID);
    noc_read(NOC0_BASE, local, coord, TT_DSV41_COMPRESS_RAN_ADDR, dsv41_compress_line(base), 16u, DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    if (((const volatile TtEp32Result *)result)->error != TT_EP32_ERROR_NONE) {
        ep32_fail(TT_EP32_ERROR_PEER);
        return false;
    }
    return true;
}

// Waits until the line of the compress job on the scanner at `coord` shows `layer` at byte `at`, a poll
// DSV41_RUN_POLL_CYCLES after the one before. False for a failed scanner.
static bool dsv41_compress_wait(uint32_t coord, uint32_t base, uint32_t at, uint32_t layer) {
    uint32_t polled = wall_clock() - DSV41_RUN_POLL_CYCLES;
    do {
        while (wall_clock() - polled < DSV41_RUN_POLL_CYCLES) {
        }
        const bool alive = dsv41_compress_poll(coord, base);
        polled = wall_clock();
        if (!alive) {
            return false;
        }
    } while (PHYS_RD32(dsv41_compress_line(base) + at) != layer);
    return true;
}

// An unscanned row's gather in a layer whose compressors run: its selections
// are its stream's entries that its position completes, the layer's new ones among them, so the compress jobs of its
// run's users through its own must have run (their main KV writes are acknowledged by then). Whether they have, a
// user at a time, a poll DSV41_RUN_POLL_CYCLES after the one before; never for a failed job (a failed scanner
// fails this one, TT_EP32_ERROR_PEER), whose gather then does not start.
alignas(64) static uint8_t dsv41_made_stage[DSV41_RUN_FLAG_AT];
static uint32_t dsv41_made_users, dsv41_made_polled;
// The scanners' coordinates in the stage, read at a wait's first poll.
static const volatile uint16_t *dsv41_made_coords;
static void dsv41_made_begin() {
    dsv41_made_users = 0u;
    dsv41_made_polled = wall_clock() - DSV41_RUN_POLL_CYCLES;
    dsv41_made_coords = nullptr;
}
static bool dsv41_made_in(const volatile TtDsv41MoeJob &job, uint32_t row, uint32_t layer) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    const uint32_t rows = dsv41_job_shape.user_rows, users = dsv41_earlier_rows(e) / rows + 1u;
    const uint32_t base = (uint32_t)dsv41_made_stage;
    if (dsv41_job_failed()) {
        return false;
    }
    while (dsv41_made_users < users) {
        if (wall_clock() - dsv41_made_polled < DSV41_RUN_POLL_CYCLES) {
            return false;
        }
        const uint32_t user = row / rows + 1u - users + dsv41_made_users;
        if (dsv41_made_coords == nullptr) {
            dsv41_made_coords = dsv41_compressors_in(job, base);
        }
        const bool alive = dsv41_compress_poll(dsv41_made_coords[user], base);
        dsv41_made_polled = wall_clock();
        if (!alive) {
            return false;
        }
        if (PHYS_RD32(dsv41_compress_line(base)) != layer) {
            return false;
        }
        ++dsv41_made_users;
        dsv41_made_polled = wall_clock() - DSV41_RUN_POLL_CYCLES;
    }
    return true;
}
#if TT_DSV41_LOWLAT
// Whether a turn's row's chip holds layer `layer`'s new main KV entries of its block's earlier places' runs, its own
// run's compress jobs' lines in (dsv41_made_in): the made flags at its chip's first user's scanner
// (dsv41_turn_made_flags, lander_turn_made's), a poll DSV41_RUN_POLL_CYCLES after the one before. True for a row of
// no turn and for a turn's first place's.
static bool dsv41_turn_made_in(uint32_t layer) {
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    const uint32_t words = dsv41_turn_made_word((e.turn & ~TT_DSV41_TURN_ROW) / TT_DSV41_TURN_HALVES, 0u) / 4u;
    const uint32_t stage = (uint32_t)dsv41_made_stage + 64u;
    static_assert(64u + TT_DSV41_TURN_MADE_BYTES <= DSV41_RUN_LINE_AT, "the made flags past the scanners' coordinates");
    if (words == 0u) {
        return true;
    }
    if (wall_clock() - dsv41_made_polled < DSV41_RUN_POLL_CYCLES) {
        return false;
    }
    noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), dsv41_made_coords[0],
             dsv41_turn_made_flags(dsv41_job_shape.user_rows), stage, TT_DSV41_TURN_MADE_BYTES, DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    dsv41_made_polled = wall_clock();
    for (uint32_t w = 0; w < words; ++w) {
        if (PHYS_RD32(stage + w * 4u) != layer) {
            return false;
        }
    }
    return true;
}
#endif

// An attention member's row's step once its append tile is built: a turn's row's wait for its window (dsv41_turn_in).
#define DSV41_TURN_STEP 4u
// Whether row `index`'s user's earlier rows' entries are in, and its run's earlier users';
// once they are, they and its own into the unit's append tile. In a draft step its user's other rows', every one,
// and all of them into the tile.
static bool dsv41_append_keys(uint32_t index, uint32_t layer) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    const uint32_t earlier = dsv41_earlier_rows(e),
                   rows = dsv41_job_draft ? dsv41_draft_block_rows(dsv41_job_pairs, dsv41_job_shape.user_rows)
                                          : e.run_row + 1u;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
    const uint32_t earlier = dsv41_earlier_rows(e), rows = dsv41_job_draft ? e.run_rows : e.run_row + 1u;
#endif
    for (uint32_t j = 0; j + earlier < rows; ++j) {
        if (poll_word(dsv41_user_entry_flag(j)) != layer) {
            return false;
        }
    }
    if (earlier != 0u && !dsv41_run_entries_in(index, layer)) {
        return false;
    }
    dsv41_append_tile(earlier, rows);
    return true;
}

#if TT_DSV41_LOWLAT
static bool dsv41_append_lines(const volatile TtDsv41MoeJob &job, uint32_t l);
// A turn's row (TtDsv41RowEntry's turn), its append tile built: its run's last row sends the run's entries, the
// tile's halves, to its block's other chips (TT_DSV41_PIECE_ENTRIES) under pass `l`'s layer.
static void dsv41_turn_out(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t l, uint32_t layer) {
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    if (e.turn == 0u || e.run_row + 1u != e.run_rows) {
        return;
    }
    dsv41_send_chunks(job, index, layer, TT_DSV41_PIECE_ENTRIES,
                      dsv41_turn_piece(l % e.layers, (e.position - e.run_row) % TT_DSV41_WINDOW_SLOTS),
                      dsv41_ul().append, TT_DSV41_TURN_HALF_BYTES, TT_DSV41_TURN_HALVES, 0u);
}

// Whether a turn's row's window holds its turn's rows before its run: every half its entry waits for has landed in
// the chip's ring (dsv41_turn_flag shows the layer), and then its window and its write-back's lines read again.
// False too for a write-back the step does not run.
static bool dsv41_turn_in(const volatile TtDsv41MoeJob &job, uint32_t l, uint32_t layer) {
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    const uint32_t halves = e.turn & ~TT_DSV41_TURN_ROW;
    for (uint32_t f = 0; f < halves; ++f) {
        if (poll_word(dsv41_turn_flag(f / TT_DSV41_TURN_HALVES, f % TT_DSV41_TURN_HALVES)) != layer) {
            return false;
        }
    }
    if (halves == 0u) {
        return true;
    }
    dsv41_window_in(job, l);
    if (!dsv41_append_lines(job, l)) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    return true;
}
#endif

// The write-back's runs of the row's run's rows (a user's, or a run's users' in turn): f(r, j, s, n) for
// run r, from row j at slot s, n rows of one window tile (dsv41_write_run_rows).
template<typename F> static void dsv41_user_runs(const volatile TtDsv41RowEntry &e, F f) {
    for (uint32_t j = 0, r = 0; j < e.run_rows; ++r) {
        const uint32_t n = dsv41_write_run_rows(e.position - e.run_row, e.run_rows, j);
        f(r, j, dsv41_user_slot(e.position, e.run_row, j), n);
        j += n;
    }
}

// Chunk c's exponent line of a write-back's run r.
constexpr uint32_t dsv41_kv_line(uint32_t r, uint32_t c) {
    return TT_DSV41_KV_LINES_ADDR + (r * TT_DSV41_ATTN_CHUNKS + c) * 16u;
}

// The row's write-back staged (TtDsv41WriteBack), its window of pass `l` in: for its run's last row, the
// exponent lines that its run's rows' slots touch (each write-back run's, a line a chunk) to TT_DSV41_KV_LINES_ADDR.
// False past TT_DSV41_KV_LINE_RUNS runs. A draft step's row has none: a block's rows are written to no ring.
static bool dsv41_append_lines(const volatile TtDsv41MoeJob &job, uint32_t l) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    volatile TtDsv41WriteBack &w = *(volatile TtDsv41WriteBack *)TT_DSV41_KV_WRITE_BACK_ADDR;
    w.runs = 0u;
    if (dsv41_job_draft || e.run_row + 1u != e.run_rows) {
        return true;
    }
    FENCE();
    w.coord = e.window_coord;
    w.dram = dsv41_window_dram(job, l);
    bool fits = true;
    dsv41_user_runs(e, [&](uint32_t r, uint32_t j, uint32_t s, uint32_t n) {
        if (r >= TT_DSV41_KV_LINE_RUNS) {
            fits = false;
            return;
        }
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            copy_words((void *)dsv41_kv_line(r, c),
#if TT_DSV41_LOWLAT
                       (const volatile void *)(dsv41_ul().keys + (dsv41_window_exp_at(c, s) & ~15u)), 16u);
#else
                       (const volatile void *)(TT_DSV41_UNIT_KEYS_ADDR + (dsv41_window_exp_at(c, s) & ~15u)), 16u);
#endif
        }
        w.first[r] = j;
        w.slot[r] = s;
        w.rows[r] = n;
        w.runs = r + 1u;
    });
    w.earlier = dsv41_earlier_rows(e);
    return fits;
}

// The rows of a write-back's run of `n` rows from row `j` that are its run's earlier users'.
static uint32_t dsv41_earlier_of(const volatile TtDsv41WriteBack &w, uint32_t j, uint32_t n) {
    const uint32_t before = w.earlier > j ? w.earlier - j : 0u;
    return before < n ? before : n;
}

// Rows [a, b) of a write-back's run r: each chunk's exponents (a row's byte at exp(c, row)) into its staged line, and
// its datums (a row's 16 B at datums(c, row), `span` rows a write) to the window in DRAM.
template<typename E, typename D>
static void dsv41_write_back_rows(uint32_t r, uint32_t a, uint32_t b, uint32_t span, E exp, D datums) {
    const volatile TtDsv41WriteBack &w = *(const volatile TtDsv41WriteBack *)TT_DSV41_KV_WRITE_BACK_ADDR;
    const uint32_t local = noc_local_coord(NOC0_BASE), j = w.first[r], s = w.slot[r];
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        for (uint32_t k = a; k < b; ++k) {
            *(volatile uint8_t *)(dsv41_kv_line(r, c) + (s + k) % 16u) = *(const volatile uint8_t *)exp(c, j + k);
        }
        for (uint32_t k = a; k < b; k += span) {
            noc_write_ordered(NOC0_BASE, local, w.coord, w.dram + dsv41_window_datums_at(c, s + k), datums(c, j + k),
                              span * 16u, DSV41_SHARED_WRITE_ID);
        }
    }
}

// A run's last row, its unit done: its run's earlier users' rows from its append tile (their entries'
// bytes in a tile's layout, which the wo_a casts take once its merges are counted done) to the window in DRAM, a
// write-back run's datums a write a chunk, and their exponents into the staged lines, acknowledged. The row's wait
// for its other units is timed from its end.
static void dsv41_append_earlier() {
    const volatile TtDsv41WriteBack &w = *(const volatile TtDsv41WriteBack *)TT_DSV41_KV_WRITE_BACK_ADDR;
#if TT_DSV41_LOWLAT
    constexpr uint32_t tiles = TT_DSV41_APPEND_TILES;
    const uint32_t tile = dsv41_ul().append;
#else
    constexpr uint32_t tile = TT_DSV41_UNIT_APPEND_ADDR, tiles = TT_DSV41_APPEND_TILES;
#endif
    if (w.runs == 0u || w.earlier == 0u) {
        return;
    }
    FENCE();
    for (uint32_t r = 0; r < w.runs; ++r) {
        const uint32_t n = dsv41_earlier_of(w, w.first[r], w.rows[r]);
        dsv41_write_back_rows(
#if TT_DSV41_LOWLAT
            r, 0u, n, n, [=](uint32_t c, uint32_t row) { return tile + dsv41_keys_exp_at(tiles, c, row); },
            [=](uint32_t c, uint32_t row) { return tile + dsv41_keys_datums_at(tiles, c, row); });
#else
            r, 0u, n, n, [](uint32_t c, uint32_t row) { return tile + dsv41_keys_exp_at(tiles, c, row); },
            [](uint32_t c, uint32_t row) { return tile + dsv41_keys_datums_at(tiles, c, row); });
#endif
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
#if TT_DSV41_LOWLAT
    *(volatile uint32_t *)dsv41_unit_at(TT_DSV41_UNIT_WAIT_CYCLES_ADDR) = wall_clock();
#else
    *(volatile uint32_t *)TT_DSV41_UNIT_WAIT_CYCLES_ADDR = wall_clock();
#endif
}

// A run's last row (a user's last row alone), after its merges (the wo_a casts take its keys and entry
// then): its own user's rows' exponents into the staged lines (dsv41_append_lines) and their datums, from their
// entries, to the window in DRAM, then the lines, which hold its run's earlier users' rows' exponents too
// (dsv41_append_earlier), acknowledged.
static void dsv41_append_window() {
    const volatile TtDsv41WriteBack &w = *(const volatile TtDsv41WriteBack *)TT_DSV41_KV_WRITE_BACK_ADDR;
    const uint32_t local = noc_local_coord(NOC0_BASE), earlier = w.earlier;
    for (uint32_t r = 0; r < w.runs; ++r) {
        const uint32_t s = w.slot[r], n = w.rows[r];
        dsv41_write_back_rows(
            r, dsv41_earlier_of(w, w.first[r], n), n, 1u,
            [=](uint32_t c, uint32_t row) { return dsv41_user_entry(row - earlier) + c; },
            [=](uint32_t c, uint32_t row) { return dsv41_user_entry(row - earlier) + TT_DSV41_ATTN_CHUNKS + c * 16u; });
        settle(dsv41_kv_line(r, TT_DSV41_ATTN_CHUNKS - 1u) + ((s + n - 1u) % 16u & ~3u));
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            noc_write_ordered(NOC0_BASE, local, w.coord, w.dram + (dsv41_window_exp_at(c, s) & ~15u),
                              dsv41_kv_line(r, c), 16u, DSV41_SHARED_WRITE_ID);
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// Check launches: `bytes` of the unit's areas from `addr` to unit `unit` of row `row`'s debug slot on DRAM
// channel `coord`, acknowledged before the unit goes on (left in flight, a later NoC 0 read of the member's was never
// accepted).
static void dsv41_unit_debug_at(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t row, uint32_t unit,
                                uint32_t offset, uint32_t addr, uint32_t bytes) {
    if (job.unit_debug_page == 0u) {
        return;
    }
    noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), coord,
                      (uint32_t(job.unit_debug_page) << 16) +
                          (row * TT_DSV41_ROW_UNITS + unit) * TT_DSV41_UNIT_DEBUG_BYTES + offset,
                      addr, bytes, DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}
// By heads a check launch keeps a unit's positions alone: a debug slot holds the window's lay.
static void dsv41_unit_debug(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t row, uint32_t unit,
                             uint32_t addr, uint32_t bytes) {
#if TT_DSV41_LOWLAT
    if (dsv41_job_heads()) {
        return;
    }
    dsv41_unit_debug_at(job, coord, row, unit, addr - dsv41_ul().keys, addr, bytes);
#else
    dsv41_unit_debug_at(job, coord, row, unit, addr - TT_DSV41_UNIT_KEYS_ADDR, addr, bytes);
#endif
}

#if TT_DSV41_LOWLAT
// Whether row `row` of the chip's attention rows is a round-1 row.
static bool dsv41_late_row(uint32_t row) {
    return row >= dsv41_job_shape.attend_rows / dsv41_job_unit_rounds();
#else
// Whether row `row` is a round-1 row.
static bool dsv41_late_row(const volatile TtDsv41MoeJob &job, uint32_t row) {
    const uint32_t block_rows = dsv41_block_rows(job.users);
    return row >= block_rows / TT_DSV41_BLOCK_CHIPS / dsv41_unit_rounds(block_rows);
#endif
}

// A row's q flag by its round.
static uint32_t dsv41_row_flag(bool late) {
    return late ? TT_DSV41_LATE_Q_FLAG_ADDR : TT_DSV41_UNIT_Q_FLAG_ADDR;
}

// The row's units' score scale (TtDsv41AttnJob's scale_bits): the model's k times q_norm's scale of the
// row's q_a, from its places' sums of squares (each q piece's, past its kv, place order).
static uint32_t dsv41_row_scale_bits() {
    float sum = 0.0f;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        sum += *(const volatile float *)(dsv41_attend_kv(0u, p) + TT_DSV41_KV_ROW_BYTES);
    }
    return std::bit_cast<uint32_t>(std::bit_cast<float>(TT_DSV41_ATTN_SCALE_BITS) *
                                   dsv41_inverse_rms(sum, TT_DSV41_Q_LORA));
}

#if TT_DSV41_LOWLAT
// The heads a row's unit attends on the member's chip: by heads the chip's own group's, its q a q piece and its
// partial a merger's input as they lie.
static_assert(dsv41_attn_o_bytes(TT_DSV41_GROUP_HEADS) == TT_DSV41_MERGE_O_BYTES &&
              dsv41_attn_head_rows_bytes(TT_DSV41_GROUP_HEADS) == TT_DSV41_MERGE_STATS_BYTES &&
              TT_DSV41_ATTN_CHUNKS * TT_DSV41_GROUP_HEADS * (TT_MVMUL_TILE_DIM + 1u) == TT_DSV41_Q_PIECE_BYTES);
static uint32_t dsv41_unit_heads() {
    return dsv41_job_heads() ? TT_DSV41_GROUP_HEADS : TT_DSV41_HEADS;
}

// An attention member's row's q as its units take it, and its bytes: by heads its chip's piece as it landed
// (dsv41_land_group_q), else the reorder of its pieces.
static uint32_t dsv41_member_q() {
    return dsv41_job_heads() ? dsv41_attend_q(0u) : TT_DSV41_UNIT_Q_ADDR;
}
static uint32_t dsv41_unit_q_bytes() {
    return dsv41_job_heads() ? TT_DSV41_Q_PIECE_BYTES : TT_DSV41_ATTN_Q_BYTES;
}

// By heads a row's attention member merges alone, and only a unit with keys answers it. At the member, unit m's done
// count as the member sent it the layer's flag: the unit is done once its count has moved. At a round-0 unit's
// member, its pulled count as it made the layer's partial, pending until the row's member has pulled it.
static uint32_t dsv41_unit_done_base[TT_DSV41_ROW_UNITS], dsv41_unit_pulled_base;
static bool dsv41_has_partial(const volatile TtDsv41RowEntry &e, uint32_t m);
static uint32_t dsv41_round_count(uint32_t i, bool late);

// By heads, on an index layer, a scanned row's units on a chip that is not its home take their slices of its top from
// its attention member `row`, as its home's collect hands its own chip's (dsv41_select_home_units): once the top is in
// (TT_DSV41_PIECE_TOP, its line's first word the layer), each unit's positions and then its line {the layer, its keys}.
// Once a layer (dsv41_top_handed). In a layer whose compressors run (`made`) the top may hold the layer's new entries,
// so its run's users' through its own are in the chip's copy first (dsv41_made_landed). An unscanned row's units
// count their own selections (dsv41_row_in), the layer's new entries among them: in such a layer each with keys takes
// its line alone, once those entries are in the chip's copy (dsv41_row_made_in).
static uint32_t dsv41_top_handed;
static bool dsv41_made_landed(const volatile TtDsv41RowEntry &e, uint32_t chip_row, uint32_t layer) {
    const uint32_t rows = dsv41_job_shape.user_rows, user = chip_row / rows;
    for (uint32_t v = user - dsv41_earlier_rows(e) / rows; v <= user; ++v) {
        if (poll_word(dsv41_attend_made(v)) != layer) {
            return false;
        }
    }
    return true;
}
static void dsv41_top_units(const volatile TtDsv41MoeJob &job, uint32_t row, uint32_t layer, bool late, bool made) {
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, local = noc_local_coord(NOC0_BASE);
    const Dsv41RowHome home = dsv41_job_attend_home(job, row);
    const bool scanned = e.scanned != 0u;
    if (dsv41_top_handed == layer || home.place == own || (!scanned && !made) ||
        (scanned && poll_word(dsv41_attend_top + 4u * TT_DSV41_SELECT_TOP) != layer) ||
        (made && !dsv41_made_landed(e, home.chip_row, layer))) {
        return;
    }
    for (uint32_t m = 1; m < dsv41_job_row_members(); ++m) {
        const uint32_t keys = dsv41_unit_keys(scanned ? TT_DSV41_SELECT_TOP : e.selected, m, true),
                       coord = job.attend_units[m - 1u];
        const uint32_t line = dsv41_attend_top + TT_DSV41_TOP_PIECE_BYTES + 16u * m;
        if (!scanned && !keys) {
            continue;
        }
        PHYS_WR32(line + 4u, keys);
        PHYS_WR32(line + 8u, 0u);
        PHYS_WR32(line + 12u, 0u);
        store_settled(line, layer);
        if (scanned) {
            noc_write_ordered(NOC0_BASE, local, coord, dsv41_positions(late),
                              dsv41_attend_top + 4u * dsv41_unit_first(m, true), 4u * keys, DSV41_SHARED_WRITE_ID);
        }
        noc_write_ordered(NOC0_BASE, local, coord, dsv41_positions_flag_of(true, late), line, 16u,
                          DSV41_SHARED_WRITE_ID);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    dsv41_top_handed = layer;
}

#endif
// An attention member's unit q to its row's other units, each then its flag (the layer, staged at the
// member's own flag address) on one virtual channel; dsv41_unit_done waits for the writes to land. A round-1 row's
// units take the round-1 flag instead, the layer and this member's coordinates, and pull the q. The flag's
// middle 8 B hold the row's members' coordinates (dsv41_row_member), its last word the row's score scale (
// dsv41_row_scale_bits). By heads a unit with no keys gets neither.
static void dsv41_unit_q_out(const volatile TtDsv41MoeJob &job, uint32_t row, uint32_t layer) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
#if TT_DSV41_LOWLAT
    const bool late = dsv41_late_row(row), heads = dsv41_job_heads();
#else
    const bool late = dsv41_late_row(job, row);
#endif
    const uint32_t flag = dsv41_row_flag(late);
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#endif
    static_assert(TT_DSV41_ROW_UNITS == 4u);
    PHYS_WR32(flag + 4u, local | uint32_t(job.attend_units[0]) << 16);
    PHYS_WR32(flag + 8u, uint32_t(job.attend_units[1]) | uint32_t(job.attend_units[2]) << 16);
    PHYS_WR32(flag + 12u, dsv41_row_scale_bits());
    store_settled(flag, layer);
    for (uint32_t k = 0; k + 1u < TT_DSV41_ROW_UNITS; ++k) {
#if TT_DSV41_LOWLAT
        if (heads && !dsv41_has_partial(e, k + 1u)) {
            continue;
        }
        dsv41_unit_done_base[k + 1u] = dsv41_round_count(2u + k + 1u, late);
#endif
        if (!late) {
#if TT_DSV41_LOWLAT
            noc_write_ordered(NOC0_BASE, local, job.attend_units[k], TT_DSV41_UNIT_Q_ADDR, dsv41_member_q(),
                              dsv41_unit_q_bytes(), DSV41_SHARED_WRITE_ID);
#else
            noc_write_ordered(NOC0_BASE, local, job.attend_units[k], TT_DSV41_UNIT_Q_ADDR, TT_DSV41_UNIT_Q_ADDR,
                              TT_DSV41_ATTN_Q_BYTES, DSV41_SHARED_WRITE_ID);
#endif
        }
        noc_write_ordered(NOC0_BASE, local, job.attend_units[k], flag, flag, 16u, DSV41_SHARED_WRITE_ID);
    }
}

// The NoC coordinates of member m of the row whose q flag (staged or taken) is at `flag`: its attention
// member for m = 0, else its unit m.
static uint32_t dsv41_row_member(uint32_t flag, uint32_t m) {
    return ((const volatile uint16_t *)(flag + 4u))[m];
}

// The score scale of the row whose q flag is at `flag`.
static uint32_t dsv41_row_scale(uint32_t flag) {
    return *(const volatile uint32_t *)(flag + 12u);
}

// A unit's q in: a round-0 unit's once its flag shows the layer; a round-1 unit's pulled to its
// pieces' area from its attention member once its flag does.
static bool dsv41_unit_q_in(bool late, uint32_t layer) {
    if (poll_word(late ? TT_DSV41_LATE_Q_FLAG_ADDR : TT_DSV41_UNIT_Q_FLAG_ADDR) != layer) {
        return false;
    }
    if (late) {
#if TT_DSV41_LOWLAT
        mvmul_read_strip(DramRef{dsv41_row_member(TT_DSV41_LATE_Q_FLAG_ADDR, 0u), 0u}, dsv41_member_q(),
                         dsv41_unit_q_bytes(), dsv41_attend_q(0u), DSV41_SHARED_POLL_ID);
#else
        mvmul_read_strip(DramRef{dsv41_row_member(TT_DSV41_LATE_Q_FLAG_ADDR, 0u), 0u}, TT_DSV41_UNIT_Q_ADDR,
                         TT_DSV41_ATTN_Q_BYTES, dsv41_attend_q(0u), DSV41_SHARED_POLL_ID);
#endif
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    }
    return true;
}

// Count `i`'s half (TT_DSV41_MOE_COUNTS) of a round-`late` row.
static uint32_t dsv41_round_count(uint32_t i, bool late) {
    return poll_word(dsv41_count(i)) >> (16u * late) & 0xFFFFu;
}

// Count `i` up by one, in a round-`late` row's half, at member m of the row at `flag`.
static void dsv41_member_count(uint32_t flag, uint32_t m, uint32_t i, bool late) {
    noc_atomic_add(NOC0_BASE, noc_local_coord(NOC0_BASE), dsv41_row_member(flag, m), dsv41_count(i),
                   TT_DSV41_MOE_READY_RESULT_ADDR, late ? 0x10000u : 1u, DSV41_SHARED_WRITE_ID);
}

// Unit `unit` of the row at `flag` done: its count at the row's other members, its wall clock kept for
// the wait's cycles, none of the row's partials pulled yet.
static void dsv41_unit_done(uint32_t flag, uint32_t unit, bool late) {
#if TT_DSV41_LOWLAT
    // By heads the count goes to the row's one merger, its attention member.
    const uint32_t mergers = dsv41_job_heads() ? 1u : TT_DSV41_ROW_UNITS;
    for (uint32_t m = 0; m < mergers; ++m) {
#else
    for (uint32_t m = 0; m < TT_DSV41_ROW_UNITS; ++m) {
#endif
        if (m != unit) {
            dsv41_member_count(flag, m, 2u + unit, late);
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
#if TT_DSV41_LOWLAT
    *(volatile uint32_t *)dsv41_unit_at(TT_DSV41_UNIT_WAIT_CYCLES_ADDR) = wall_clock();
    *(volatile uint32_t *)dsv41_unit_at(TT_DSV41_UNIT_PULLED_ADDR) = 0u;
#else
    *(volatile uint32_t *)TT_DSV41_UNIT_WAIT_CYCLES_ADDR = wall_clock();
    *(volatile uint32_t *)TT_DSV41_UNIT_PULLED_ADDR = 0u;
#endif
}

// Whether the member holds a round-0 row's partial that a round-1 row's areas take once it is pulled.
static bool dsv41_early_partial(const volatile TtDsv41MoeJob &job) {
    for (uint32_t i = 0; i < TT_DSV41_MEMBER_JOBS; ++i) {
        const uint32_t role = job.shared_roles[i];
        if (role == TT_DSV41_SHARED_UNIT ||
#if TT_DSV41_LOWLAT
            (role == TT_DSV41_SHARED_ATTEND && !dsv41_late_row(job.shared_indices[i]))) {
#else
            (role == TT_DSV41_SHARED_ATTEND && !dsv41_late_row(job, job.shared_indices[i]))) {
#endif
            return true;
        }
    }
    return false;
}

// Whether a row's step 0 may take the units' areas: the member's q_b x casts in, and for a round-1
// row its round-0 partial pulled by the round-0 row's mergers.
static bool dsv41_row_free(const volatile TtDsv41MoeJob &job, bool late, uint32_t layer, uint32_t ordinal) {
    return dsv41_q_b_x_in(dsv41_job_wave(job, layer, dsv41_team_wave(job))) &&
           (!late || !dsv41_early_partial(job) ||
            dsv41_round_count(TT_DSV41_MOE_COUNT_PULLED, false) >=
                (TT_DSV41_ROW_UNITS - 1u) * (dsv41_windows_before(job) + ordinal));
}

// Whether unit m of the row whose entry is `e` has a partial: the attention member's always, a unit's with
// keys.
static bool dsv41_has_partial(const volatile TtDsv41RowEntry &e, uint32_t m) {
#if TT_DSV41_LOWLAT
    return m == 0u || dsv41_unit_keys(e.selected, m, dsv41_job_heads());
#else
    return m == 0u || dsv41_unit_keys(e.selected, m);
#endif
}

#if TT_DSV41_LOWLAT
// The head groups unit `unit` of a row merges on the member's chip: `count` from `first`. By heads the row's one
// unit merges the chip's own group.
struct Dsv41UnitGroups {
    uint32_t first, count;
};
static Dsv41UnitGroups dsv41_unit_groups(const volatile TtDsv41MoeJob &job, uint32_t unit) {
    if (dsv41_job_heads()) {
        return {job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, 1u};
    }
    return {TT_DSV41_UNIT_MERGES * unit, TT_DSV41_UNIT_MERGES};
}

#endif
// Unit `unit`'s pulls (each unit's as it is done) of the row whose entry is in (its q flag at `flag`):
// a unit's head groups' O and stats into the member's keys at its place among the row's partials, then the pull
// counted there (a unit with no partial waited for too: a round-1 row's units pull their q from its attention member's
// areas, which its next job takes); the groups' sinks of window `ordinal` from the member's DRAM channel `coord` with
// the first. True once they are all in, the wait for the last unit and the pull after it timed.
static bool dsv41_row_pulls(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t unit, uint32_t flag, bool late,
                            uint32_t ordinal) {
#if TT_DSV41_LOWLAT
    constexpr uint32_t pieces = TT_DSV41_ATTN_CHUNKS / TT_DSV41_ATTN_PV_CHUNKS, piece = TT_DSV41_MERGE_O_BYTES / pieces,
                       stats = TT_DSV41_MERGE_STATS_BYTES;
    constexpr uint32_t all = (1u << TT_DSV41_ROW_UNITS) - 1u;
    const uint32_t heads = dsv41_unit_heads(), groups = heads / TT_DSV41_GROUP_HEADS;
    const bool alone = dsv41_job_heads();
    const Dsv41UnitGroups merged = dsv41_unit_groups(job, unit);
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
    volatile uint32_t *pulled = (volatile uint32_t *)dsv41_unit_at(TT_DSV41_UNIT_PULLED_ADDR);
    volatile uint32_t *wait = (volatile uint32_t *)dsv41_unit_at(TT_DSV41_UNIT_WAIT_CYCLES_ADDR);
#else
    constexpr uint32_t groups = TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS,
                       pieces = TT_DSV41_ATTN_CHUNKS / TT_DSV41_ATTN_PV_CHUNKS, piece = TT_DSV41_MERGE_O_BYTES / pieces,
                       stats = TT_DSV41_MERGE_STATS_BYTES, all = (1u << TT_DSV41_ROW_UNITS) - 1u;
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
    volatile uint32_t *pulled = (volatile uint32_t *)TT_DSV41_UNIT_PULLED_ADDR;
    volatile uint32_t *wait = (volatile uint32_t *)TT_DSV41_UNIT_WAIT_CYCLES_ADDR;
#endif
    if (*pulled == 0u) {
        mvmul_read_strip(DramRef{coord, 0u},
                         e.sinks_addr + dsv41_table_row(job, ordinal - 1u) * TT_DSV41_SINKS_LAYER_BYTES +
#if TT_DSV41_LOWLAT
                             merged.first * stats,
                         merged.count * stats, dsv41_unit_at(TT_DSV41_UNIT_MERGE_SINKS_ADDR), DSV41_SHARED_POLL_ID);
#else
                             TT_DSV41_UNIT_MERGES * unit * stats,
                         TT_DSV41_UNIT_MERGES * stats, TT_DSV41_UNIT_MERGE_SINKS_ADDR, DSV41_SHARED_POLL_ID);
#endif
    }
    uint32_t partials = 0;
    for (uint32_t m = 0; m < TT_DSV41_ROW_UNITS; ++m) {
#if TT_DSV41_LOWLAT
        // By heads a unit with keys alone counts, once a layer it has them (dsv41_unit_done_base).
        const bool has = dsv41_has_partial(e, m);
        const uint32_t done = dsv41_round_count(2u + m, late);
        const bool ready = m == unit || (alone ? !has || done != dsv41_unit_done_base[m]
                                               : done >= dsv41_windows_before(job) + ordinal);
#else
        const bool has = dsv41_has_partial(e, m),
                   ready = m == unit || dsv41_round_count(2u + m, late) >= dsv41_windows_before(job) + ordinal;
#endif
        if (*pulled >> m & 1u || !ready) {
            partials += has;
            continue;
        }
        if ((*pulled | 1u << m) == all) {
            const uint32_t now = wall_clock();
            *wait = now - *wait;
#if TT_DSV41_LOWLAT
            *(volatile uint32_t *)dsv41_unit_at(TT_DSV41_UNIT_PULL_CYCLES_ADDR) = now;
#else
            *(volatile uint32_t *)TT_DSV41_UNIT_PULL_CYCLES_ADDR = now;
#endif
        }
        if (has) {
            const DramRef src{dsv41_row_member(flag, m), 0u};
#if TT_DSV41_LOWLAT
            for (uint32_t j = 0; j < merged.count; ++j) {
                // The group's place among a partial's heads.
                const uint32_t g = (merged.first + j) % groups, in = dsv41_unit_at(dsv41_unit_merge_in(j, partials));
#else
            for (uint32_t j = 0; j < TT_DSV41_UNIT_MERGES; ++j) {
                const uint32_t g = TT_DSV41_UNIT_MERGES * unit + j, in = dsv41_unit_merge_in(j, partials);
#endif
                for (uint32_t p = 0; p < pieces; ++p) {
#if TT_DSV41_LOWLAT
                    mvmul_read_strip(src, dsv41_ul().out + (p * groups + g) * piece, piece, in + p * piece,
#else
                    mvmul_read_strip(src, TT_DSV41_UNIT_OUT_ADDR + (p * groups + g) * piece, piece, in + p * piece,
#endif
                                     DSV41_SHARED_POLL_ID);
                }
                for (uint32_t k = 0; k < 2u; ++k) {
                    mvmul_read_strip(src,
#if TT_DSV41_LOWLAT
                                     dsv41_ul().out + dsv41_attn_o_bytes(heads) +
                                         k * dsv41_attn_head_rows_bytes(heads) + g * stats,
#else
                                     TT_DSV41_UNIT_OUT_ADDR + TT_DSV41_ATTN_O_BYTES +
                                         k * TT_DSV41_ATTN_HEAD_ROWS_BYTES + g * stats,
#endif
                                     stats, in + TT_DSV41_MERGE_O_BYTES + k * stats, DSV41_SHARED_POLL_ID);
                }
            }
            noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
            FENCE();
            ++partials;
        }
#if TT_DSV41_LOWLAT
        if (m != unit && (has || !alone)) {
#else
        if (m != unit) {
#endif
            dsv41_member_count(flag, m, TT_DSV41_MOE_COUNT_PULLED, late);
            noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
        }
        *pulled = *pulled | 1u << m;
    }
    if (*pulled != all) {
        return false;
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
#if TT_DSV41_LOWLAT
    volatile uint32_t *pull = (volatile uint32_t *)dsv41_unit_at(TT_DSV41_UNIT_PULL_CYCLES_ADDR);
#else
    volatile uint32_t *pull = (volatile uint32_t *)TT_DSV41_UNIT_PULL_CYCLES_ADDR;
#endif
    *pull = wall_clock() - *pull;
    return true;
}

// Unit `unit`'s merges of the row whose entry is in (its q flag at `flag`), every partial and its sinks
// pulled: each group's merge, checked from its debug copies.
static void dsv41_row_merges(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t row, uint32_t unit,
                             uint32_t flag) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    uint32_t partials = 0;
    for (uint32_t m = 0; m < TT_DSV41_ROW_UNITS; ++m) {
        partials += dsv41_has_partial(e, m);
    }
#if TT_DSV41_LOWLAT
    dsv41_unit_merges(partials, dsv41_unit_groups(job, unit).count, dsv41_row_scale(flag));
    dsv41_unit_debug_at(job, coord, row, unit, TT_DSV41_UNIT_MERGE_DEBUG, dsv41_unit_at(TT_DSV41_UNIT_MERGE_OUT_ADDR),
                        dsv41_unit_at(TT_DSV41_UNIT_PULL_CYCLES_ADDR) + 16u -
                            dsv41_unit_at(TT_DSV41_UNIT_MERGE_OUT_ADDR));
#else
    dsv41_unit_merges(partials, dsv41_row_scale(flag));
    dsv41_unit_debug_at(job, coord, row, unit, TT_DSV41_UNIT_MERGE_DEBUG, TT_DSV41_UNIT_MERGE_OUT_ADDR,
                        TT_DSV41_UNIT_PULL_CYCLES_ADDR + 16u - TT_DSV41_UNIT_MERGE_OUT_ADDR);
#endif
}

// A merger done with its keys, or a scanner with its area: its count at router tile 0
// (TT_DSV41_ROUTER_MERGES_ADDR).
static void dsv41_merges_done(const volatile TtDsv41MoeJob &job) {
    noc_atomic_increment(NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[0], TT_DSV41_ROUTER_MERGES_ADDR,
                         TT_DSV41_MOE_READY_RESULT_ADDR, DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// Unit `unit`'s selections of the row whose entry is in.
static uint32_t dsv41_row_unit_keys(uint32_t unit) {
#if TT_DSV41_LOWLAT
    return dsv41_unit_keys(((const volatile TtDsv41RowEntry *)dsv41_ul().row)->selected, unit, dsv41_job_heads());
#else
    return dsv41_unit_keys(((const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR)->selected, unit);
#endif
}

// Unit `unit`'s selections (their positions at `positions`) gathered and converted, past the window for
// unit 0. Ahead of q: the unit's areas take the q_b x casts (dsv41_q_b_x_in) first.
static void dsv41_row_unit_in(uint32_t unit, uint32_t positions) {
    const uint32_t keys = dsv41_row_unit_keys(unit);
    if (keys) {
        dsv41_unit_selected(positions, keys, (keys + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM,
#if TT_DSV41_LOWLAT
                            dsv41_ul().keys + (unit ? 0u : TT_DSV41_WINDOW_BYTES));
#else
                            TT_DSV41_UNIT_KEYS_ADDR + (unit ? 0u : TT_DSV41_WINDOW_BYTES));
#endif
    }
}

// The positions of unit `unit`'s selections in its row's entry.
static uint32_t dsv41_entry_positions(uint32_t unit) {
#if TT_DSV41_LOWLAT
    return dsv41_ul().row + uint32_t(__builtin_offsetof(TtDsv41RowEntry, positions)) +
           4u * dsv41_unit_first(unit, dsv41_job_heads());
#else
    return TT_DSV41_UNIT_ROW_ADDR + uint32_t(__builtin_offsetof(TtDsv41RowEntry, positions)) +
           4u * dsv41_unit_first(unit);
#endif
}

#if TT_DSV41_LOWLAT
// Whether the layer's new entries that unit `unit` of the member's attention row `row`, unscanned, selects are in: at
// its home the compress jobs' own (dsv41_made_in); by heads on another chip of the block once its attention member
// here has sent the unit its line {the layer, its keys}, the entries in the chip's copy (dsv41_top_units).
static bool dsv41_row_made_in(const volatile TtDsv41MoeJob &job, uint32_t row, uint32_t unit, uint32_t layer) {
    const Dsv41RowHome home = dsv41_job_attend_home(job, row);
    const uint32_t flag = dsv41_positions_flag_of(true, false);
    if (home.place == job.places[job.chip] % TT_DSV41_BLOCK_CHIPS) {
        return dsv41_made_in(job, home.chip_row, layer) && dsv41_turn_made_in(layer);
    }
    if (poll_word(flag) != layer) {
        return false;
    }
    if (PHYS_RD32(flag + 4u) != dsv41_row_unit_keys(unit)) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    return true;
}

#endif
// Whether unit `unit`'s selections of its round-`late` row are in, gathered: a scanned row's once its
// positions mailbox's flag shows the layer (its count the unit's keys), copied to its debug slot at pass `ordinal` -
// 1; another row's from its entry, at once but in a layer whose compressors run (dsv41_made_in). Off an index layer
// (`indexed`) a scanned row's are the mailbox's as the last index layer left them.
static bool dsv41_row_selections_in(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t row, uint32_t unit,
                                    bool late, uint32_t layer, uint32_t ordinal, bool indexed) {
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    if (!e.scanned) {
        const bool made = dsv41_row_unit_keys(unit) != 0u &&
                          dsv41_layer_compresses(job.index_layers[0], job.index_layers[1], job.candidate_layer,
                                                 dsv41_pass_layer(ordinal - 1u));
#if TT_DSV41_LOWLAT
        if (made && !dsv41_row_made_in(job, row, unit, layer)) {
#else
        if (made && !dsv41_made_in(job, row, layer)) {
#endif
            return false;
        }
        dsv41_row_unit_in(unit, dsv41_entry_positions(unit));
        return true;
    }
#if TT_DSV41_LOWLAT
    const bool heads = dsv41_job_heads();
    const uint32_t flag = dsv41_positions_flag_of(heads, late), keys = dsv41_row_unit_keys(unit);
#else
    const uint32_t flag = dsv41_positions_flag(late), keys = dsv41_row_unit_keys(unit);
#endif
    if (indexed && poll_word(flag) != layer) {
        return false;
    }
    if (PHYS_RD32(flag + 4u) != keys) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return true;
    }
    // A check launch's copy goes to the pass's index layer's slot (dsv41_moe_runs bounds them).
    const uint32_t slot =
        job.unit_debug_page
            ? dsv41_index_layers_to(job.index_layers[0], job.index_layers[1], dsv41_pass_layer(ordinal - 1u)) - 1u
            : 0u;
#if TT_DSV41_LOWLAT
    dsv41_unit_debug_at(job, coord, row, unit,
                        TT_DSV41_UNIT_POSITIONS_DEBUG + slot * dsv41_positions_debug_bytes(heads),
#else
    dsv41_unit_debug_at(job, coord, row, unit, TT_DSV41_UNIT_POSITIONS_DEBUG + slot * TT_DSV41_POSITIONS_BYTES,
#endif
                        dsv41_positions(late), 4u * keys);
    dsv41_row_unit_in(unit, dsv41_positions(late));
    return true;
}

// Unit `unit` of row `row` (its keys in: dsv41_row_unit_in), the unit over its selections (and the window
// first for unit 0) with q at `q` and its q flag at `flag`, checked from its debug copies.
static void dsv41_row_unit(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t row, uint32_t unit, uint32_t q,
                           uint32_t flag) {
    const uint32_t keys = dsv41_row_unit_keys(unit);
    const uint32_t tiles = (keys + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM;
    if (unit && !keys) {
        return;
    }
#if TT_DSV41_LOWLAT
    dsv41_unit_debug(job, coord, row, unit, dsv41_ul().keys,
                     dsv41_ul().row + TT_DSV41_ROW_ENTRY_BYTES - dsv41_ul().keys);
    const uint32_t first = dsv41_unit_first(unit, dsv41_job_heads());
    const uint32_t mask = unit ? TT_DSV41_WINDOW_TILES + TT_DSV41_APPEND_TILES + first / TT_MVMUL_TILE_DIM : 0u;
#else
    dsv41_unit_debug(job, coord, row, unit, TT_DSV41_UNIT_KEYS_ADDR,
                     TT_DSV41_UNIT_ROW_ADDR + TT_DSV41_ROW_ENTRY_BYTES - TT_DSV41_UNIT_KEYS_ADDR);
    const uint32_t mask =
        unit ? TT_DSV41_WINDOW_TILES + TT_DSV41_APPEND_TILES + dsv41_unit_first(unit) / TT_MVMUL_TILE_DIM : 0u;
#endif
    dsv41_unit(!unit, tiles, q,
#if TT_DSV41_LOWLAT
               dsv41_ul().row + uint32_t(__builtin_offsetof(TtDsv41RowEntry, masks)) +
#else
               TT_DSV41_UNIT_ROW_ADDR + uint32_t(__builtin_offsetof(TtDsv41RowEntry, masks)) +
#endif
                   mask * uint32_t(sizeof(TtDsv41AttnMask)),
#if TT_DSV41_LOWLAT
               dsv41_row_scale(flag), dsv41_unit_heads());
    dsv41_unit_debug(job, coord, row, unit, dsv41_ul().p,
                     dsv41_ul().cycles + 16u * (1u + TT_DSV41_ATTN_PHASES) - dsv41_ul().p);
#else
               dsv41_row_scale(flag));
    dsv41_unit_debug(job, coord, row, unit, TT_DSV41_UNIT_P_ADDR,
                     TT_DSV41_UNIT_CYCLES_ADDR + 16u * (1u + TT_DSV41_ATTN_PHASES) - TT_DSV41_UNIT_P_ADDR);
#endif
}
static void dsv41_read_bulk(uint32_t noc, uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes,
                            uint32_t id);
static bool dsv41_shared_down_ready(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer, bool &polling);
static void dsv41_shared_down(const volatile TtDsv41MoeJob &job, uint32_t index, Dsv41SharedReads &w, ByteRing &r,
                              uint32_t layer);

// The place in the member's jobs of its job of role `role`, TT_DSV41_MEMBER_JOBS for none.
static uint32_t dsv41_job_of(const volatile TtDsv41MoeJob &job, uint32_t role) {
    uint32_t e = 0;
    while (e < TT_DSV41_MEMBER_JOBS && job.shared_roles[e] != role) {
        ++e;
    }
    return e;
}

// The half's holders of role `role`'s x (TT_DSV41_MOE_SHARED_HOLDERS_ADDR): the attention's for a q_a/kv job, the
// FFN's for a gate/up job.
static const volatile uint16_t *dsv41_holders(uint32_t role, uint32_t h) {
    const uint32_t kind = role == TT_DSV41_SHARED_QKV ? 0u : 1u;
    return (const volatile uint16_t *)TT_DSV41_MOE_SHARED_HOLDERS_ADDR + (kind * 2u + h) * TT_DSV41_BLOCK_CHIPS;
}

// Job `index` of role `role`'s weight sections a layer from src on DRAM coord. A q_a job's run ahead in a ring of
// dsv41_q_a_slots from the window area's start, TT_DSV41_Q_A_SLOTS of them ahead until every member counts
// its downs done, two at a time as a ring's: all at once they slowed the
// members on its channel still in their pass, and once its x is in they share the channel with the rings' refill. A kv
// job's stay in two buffers: nothing after it waits for it, so its window may meet a teammate's next tokens. So do a
// compressor job's: the casts wait for q_a's rings only. q_b's
// read as the windows open (11 MB a chip at C1024) slowed the combine and the sums from 90 to 170 us, as
// the members on their channels were still in their pass. So the member's `q_bs` q_b jobs read theirs as one stream
// in a ring of TT_DSV41_Q_B_SLOTS, none ahead until the go flag shows every member past its downs. A wo_a or
// wo_b part reads its sections whole into the window once its x's makers are done with it.
static Dsv41SharedReads dsv41_shared_reads_of(uint32_t role, uint32_t index, uint32_t coord, uint32_t src,
                                              uint32_t q_bs, uint32_t slots, bool casts) {
    const uint32_t k = dsv41_shared_role_k(role);
    const bool ring = role == TT_DSV41_SHARED_QKV && index % TT_DSV41_QKV_JOBS < TT_DSV41_QKV_Q_A_JOBS;
    const bool q_b = role == TT_DSV41_SHARED_Q_B, part = dsv41_parts(role) != 0u;
    return {coord,
            src,
            k ? dsv41_shared_w_section_bytes(dsv41_shared_section_chunks(k)) : 0u,
            dsv41_shared_job_sections(role) * (q_b ? q_bs : 1u),
            ring           ? TT_DSV41_MOE_WINDOW_ADDR
            : part         ? TT_DSV41_MOE_PART_W_ADDR
            : q_b && casts ? TT_DSV41_CASTER_Q_B_ADDR
                           : TT_DSV41_MOE_SHARED_ADDR,
            ring           ? dsv41_q_a_slots(slots)
            : q_b && casts ? TT_DSV41_CASTER_Q_B_SLOTS
            : q_b          ? TT_DSV41_Q_B_SLOTS
            : part         ? TT_DSV41_PART_SECTIONS
                           : 2u,
            ring          ? TT_DSV41_Q_A_SLOTS
            : q_b || part ? 0u
                          : 2u,
            0u,
            0u,
            0u};
}
// The member's jobs of role `role`.
static uint32_t dsv41_jobs_of(const volatile TtDsv41MoeJob &job, uint32_t role) {
    uint32_t n = 0;
    for (uint32_t e = 0; e < TT_DSV41_MEMBER_JOBS; ++e) {
        n += job.shared_roles[e] == role;
    }
    return n;
}

// Whether pass l is an index layer of the step's schedule. The schedule's words go by layer: a pass's
// own is dsv41_pass_layer, the pass itself but in a prefill launch's group, here and in the five readers below.
static bool dsv41_layer_indexed(const volatile TtDsv41MoeJob &job, uint32_t l) {
    return dsv41_index_layer(job.index_layers[0], job.index_layers[1], dsv41_pass_layer(l));
}
// Whether a scanning chip of the launch takes pass l's index q and weights from the member's chain (TtDsv41PfChainLine
// scan): an index layer of a source whose stream a chip scans, whose rows read a
// selecting set.
#if defined(TT_FW_PF_INDEX)
static bool pf_layer_scanned(const volatile TtDsv41MoeJob &job, uint32_t l) {
    const uint32_t source =
        dsv41_layer_source(job.index_layers[0], job.index_layers[1], job.candidate_layer, dsv41_pass_layer(l));
    return dsv41_pf_line_scan(((const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR)->scan, source) <
               TT_EP32_CHIPS &&
           dsv41_layer_indexed(job, l);
}
#elif defined(TT_FW_PREFILL)
constexpr bool pf_layer_scanned(const volatile TtDsv41MoeJob &, uint32_t) {
    return false;
}
#endif

// Whether pass l is before the schedule's first index layer: its rows attend their windows only.
static bool dsv41_layer_window(const volatile TtDsv41MoeJob &job, uint32_t l) {
    return dsv41_window_layer(job.index_layers[0], job.index_layers[1], dsv41_pass_layer(l));
}

// Pass l's source: whose row entries it reads.
static uint32_t dsv41_job_source(const volatile TtDsv41MoeJob &job, uint32_t l) {
    return dsv41_layer_source(job.index_layers[0], job.index_layers[1], job.candidate_layer, dsv41_pass_layer(l));
}

// Pass l's scan set: whose scan descriptors and home tables an index layer takes.
static uint32_t dsv41_job_set(const volatile TtDsv41MoeJob &job, uint32_t l) {
    return dsv41_layer_set(job.index_layers[0], job.index_layers[1], job.candidate_layer, dsv41_pass_layer(l));
}

// Whether pass l's compressors run.
static bool dsv41_job_compresses(const volatile TtDsv41MoeJob &job, uint32_t l) {
    return dsv41_layer_compresses(job.index_layers[0], job.index_layers[1], job.candidate_layer, dsv41_pass_layer(l));
}

// The Engram module whose add follows pass l's FFN expand, TT_DSV41_ENGRAM_MODULES for none.
static uint32_t dsv41_engram_module(const volatile TtDsv41MoeJob &job, uint32_t l) {
    uint32_t m = 0;
    while (m < TT_DSV41_ENGRAM_MODULES && (l == TT_DSV41_ENGRAM_NO_PASS || job.engram_pass[m] != l)) {
        ++m;
    }
    return m;
}

static bool dsv41_wkv_x_landed(const volatile TtDsv41MoeJob &job, uint32_t module, uint32_t q, uint32_t group,
                               bool &polling);
static bool dsv41_rings_x_landed(const volatile TtDsv41MoeJob &job, uint32_t module, uint32_t q, uint32_t group,
                                 bool &polling);

// What the wkv role does by its window's module: an Engram module's or the drafter's rings'.
struct Dsv41WkvRules {
    // A side's runs r < `members` take jobs; a chain has `parts` K parts.
    uint32_t members;
    uint32_t parts;
    // The pass in whose window the module runs in the job's launch, TT_DSV41_ENGRAM_NO_PASS for none.
    uint32_t (*window)(const volatile TtDsv41MoeJob &job, uint32_t module);
    // A team's rounds of casts in the window, and the K part of its part q in a round.
    uint32_t (*rounds)(uint32_t team);
    uint32_t (*part)(uint32_t team, uint32_t q, uint32_t round);
    // A run's column jobs a cast, and its i-th.
    uint32_t (*jobs)(uint32_t run);
    uint32_t (*column)(uint32_t run, uint32_t i);
    // In the chip's DRAM: the weights' part `part` (column job * `parts` + K part) and a lookup's x section, which
    // `landed` says are in (false while it polls).
    uint32_t (*weights)(uint32_t module, uint32_t part);
    uint32_t (*x)(uint32_t module, uint32_t group, uint32_t lookup);
    bool (*landed)(const volatile TtDsv41MoeJob &job, uint32_t module, uint32_t q, uint32_t group, bool &polling);
    // A column job's park slot (its channel slot % TT_BH_DRAM_CHANNELS), the slot's place in the chip's DRAM, and
    // the count at the landed flags' owner of a group's jobs parked.
    uint32_t (*park_slot)(uint32_t column);
    uint32_t (*park)(uint32_t module, uint32_t group, uint32_t slot);
    uint32_t (*parked)(uint32_t module, uint32_t group);
};
static constexpr Dsv41WkvRules dsv41_wkv_engram_rules = {
    .members = TT_DSV41_PART_TEAM,
    .parts = TT_DSV41_WKV_PARTS,
    .window = [](const volatile TtDsv41MoeJob &job, uint32_t module) -> uint32_t {
        return dsv41_wkv_pass(job.engram_pass, module, job.step_ends);
    },
    .rounds = [](uint32_t) -> uint32_t { return 1u; },
    .part = [](uint32_t, uint32_t q, uint32_t) -> uint32_t { return q; },
    .jobs = [](uint32_t run) -> uint32_t { return dsv41_wkv_run_jobs(run); },
    .column = [](uint32_t run, uint32_t i) -> uint32_t { return dsv41_wkv_run_first(run) + i; },
    .weights = [](uint32_t module, uint32_t part) -> uint32_t { return dsv41_engram_wkv_dram(module, part); },
    .x = [](uint32_t module, uint32_t group, uint32_t lookup) -> uint32_t {
        return dsv41_engram_x_dram(module, group, lookup);
    },
    .landed = dsv41_wkv_x_landed,
    .park_slot = [](uint32_t column) -> uint32_t {
        return dsv41_engram_park_slot(column / (TT_DSV41_SLICE / 64u), column % (TT_DSV41_SLICE / 64u));
    },
    .park = [](uint32_t module, uint32_t group, uint32_t slot) -> uint32_t {
        return dsv41_engram_park(module, group, slot);
    },
    .parked = [](uint32_t module, uint32_t group) -> uint32_t { return dsv41_engram_park_done(module, group); },
};
// The rings': a side's first TT_DSV41_DRAFT_STAGES runs take a stage's job each, the stage its column job and its
// park slot, through the team's ring parts a round each (dsv41_rings_part).
static constexpr Dsv41WkvRules dsv41_wkv_rings_rules = {
    .members = TT_DSV41_DRAFT_STAGES,
    .parts = TT_DSV41_RINGS_PARTS,
    .window = [](const volatile TtDsv41MoeJob &job, uint32_t) -> uint32_t {
        return (job.step_ends & TT_DSV41_STEP_RINGS) ? dsv41_rings_pass(job.passes) : TT_DSV41_ENGRAM_NO_PASS;
    },
    .rounds = [](uint32_t team) -> uint32_t { return dsv41_rings_rounds(team); },
    .part = [](uint32_t team, uint32_t, uint32_t round) -> uint32_t { return dsv41_rings_part(team, round); },
    .jobs = [](uint32_t) -> uint32_t { return 1u; },
    .column = [](uint32_t run, uint32_t) -> uint32_t { return run % TT_DSV41_PART_TEAM; },
    .weights = [](uint32_t, uint32_t part) -> uint32_t { return dsv41_rings_w_dram(part); },
    .x = [](uint32_t, uint32_t group, uint32_t lookup) -> uint32_t { return dsv41_means_x_dram(group, lookup); },
    .landed = dsv41_rings_x_landed,
    .park_slot = [](uint32_t column) -> uint32_t { return column; },
    .park = [](uint32_t, uint32_t group, uint32_t) -> uint32_t { return dsv41_rings_park(group); },
    .parked = [](uint32_t, uint32_t group) -> uint32_t { return dsv41_owner_rings_parked(group); },
};
static_assert(dsv41_wkv_last(dsv41_wkv_engram_rules.parts - 1u) && TT_DSV41_MEANS_MODULE + 1u == TT_DSV41_WKV_MODULES);
// The rules of wkv module `module` (below TT_DSV41_WKV_MODULES).
static const Dsv41WkvRules &dsv41_wkv_rules(uint32_t module) {
    return module == TT_DSV41_MEANS_MODULE ? dsv41_wkv_rings_rules : dsv41_wkv_engram_rules;
}

// The module whose wkv runs in the window of pass `pass`: an Engram module (dsv41_wkv_pass) or the drafter's
// rings (TT_DSV41_MEANS_MODULE in dsv41_rings_pass's), TT_DSV41_WKV_MODULES for none.
static uint32_t dsv41_wkv_module(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    uint32_t m = 0;
    while (m < TT_DSV41_WKV_MODULES && (pass == TT_DSV41_ENGRAM_NO_PASS || dsv41_wkv_rules(m).window(job, m) != pass)) {
        ++m;
    }
    return m;
}

// The rounds of the team's wkv casts in the windows through pass `pass`'s of a step of the job `of`: each module's with
// a window there (its passes: the whole step's).
static uint32_t dsv41_wkv_rounds(const volatile TtDsv41MoeJob &of, uint32_t pass) {
    uint32_t rounds = 0;
    for (uint32_t m = 0; m < TT_DSV41_WKV_MODULES; ++m) {
        const uint32_t window = dsv41_wkv_rules(m).window(of, m);
        rounds += window != TT_DSV41_ENGRAM_NO_PASS && window <= pass ? dsv41_wkv_rules(m).rounds(of.team) : 0u;
    }
    return rounds;
}

// What a team's caster's count of its casts used (TtDsv41WkvLine's `used`) gains in the windows before pass `pass`'s
// of a step of the job `of` (its passes: the whole step's): a window's members with a job, the caster apart, count
// each of its casts but the last.
static uint32_t dsv41_wkv_used(const volatile TtDsv41MoeJob &of, uint32_t pass) {
    const uint32_t groups = dsv41_engram_groups(dsv41_job_shape);
    uint32_t used = 0;
    for (uint32_t m = 0; m < TT_DSV41_WKV_MODULES; ++m) {
        const Dsv41WkvRules &rules = dsv41_wkv_rules(m);
        const uint32_t window = rules.window(of, m);
        used += window != TT_DSV41_ENGRAM_NO_PASS && window < pass
                    ? (rules.members - 1u) * (rules.rounds(of.team) * groups - 1u)
                    : 0u;
    }
    return used;
}

// The member's team's wkv casts of the launch through pass `pass`'s window of the job's step. A looped launch's casts
// run on over its steps: a step's are past every window's of the steps before.
static uint32_t dsv41_wkv_casts_through(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    const uint32_t before = dsv41_before(job.step_ends, [](uint32_t kind) {
        const volatile TtDsv41MoeJob &of = dsv41_kind_job<TtDsv41MoeJob>(kind);
        return dsv41_wkv_rounds(of, of.passes);
    });
    return (before + dsv41_wkv_rounds(job, pass)) * dsv41_engram_groups(dsv41_job_shape);
}

// Waits, pumping the ring, for the member's team's wkv casts through pass `pass`'s window: a caster multicasts
// a group's x into every member's window area, which the pass's rows then take. A module without a window counts at
// no pass: the MoE bench's launches run past pass TT_DSV41_ENGRAM_NO_PASS. The rings' window has a group's cast
// for each of the team's rounds.
static void dsv41_wkv_casts_in(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass) {
    if (dsv41_wkv_rounds(job, pass) == 0u) {
        return;
    }
    const uint32_t casts = dsv41_wkv_casts_through(job, pass);
    volatile uint32_t &at = ((volatile TtDsv41WkvLine *)TT_DSV41_MOE_WKV_LINE_ADDR)->at;
    const uint32_t stood = at;
    at = TT_DSV41_WKV_AT_CASTS | (casts & ~TT_DSV41_WKV_AT_KIND);
    while (poll_word(TT_DSV41_MOE_WKV_LINE_ADDR) != casts) {
        byte_ring_pump(r);
    }
    at = stood;
}

// The summers' exchange of the dots of site sequence q in the job's launch (dsv41_hc_exchange_of).
[[gnu::noinline]] static uint32_t dsv41_hc_exchange(const volatile TtDsv41MoeJob &job, uint32_t q) {
    return dsv41_hc_exchange_of(job.engram_pass, q, job.step_ends);
}

// Whether the member's job e does nothing in pass l: an index q job off an index layer, or a compressor's
// column job off a layer whose compressors run.
static bool dsv41_job_skipped(const volatile TtDsv41MoeJob &job, uint32_t e, uint32_t l) {
    const uint32_t role = job.shared_roles[e], index = job.shared_indices[e];
    const bool index_q = role == TT_DSV41_SHARED_Q_B && index % TT_DSV41_Q_B_ROLE_JOBS >= TT_DSV41_Q_B_JOBS;
    const bool columns = role == TT_DSV41_SHARED_QKV && index % TT_DSV41_QKV_JOBS > TT_DSV41_QKV_Q_A_JOBS;
#if defined(TT_FW_PREFILL)
    // Under the prefill image no chain scans (a row's selections are made for its run's home chip): an index q job
    // runs only where the launch's scanning chip takes its pieces (pf_layer_scanned).
    return (index_q && !pf_layer_scanned(job, l)) || (columns && !dsv41_job_compresses(job, l));
#else
    return (index_q && !dsv41_layer_indexed(job, l)) || (columns && !dsv41_job_compresses(job, l));
#endif
}

// Job e's reads of pass l's weight sections from src on DRAM coord: none for a job the pass skips.
static Dsv41SharedReads dsv41_job_reads(const volatile TtDsv41MoeJob &job, uint32_t e, uint32_t l, uint32_t coord,
                                        uint32_t src) {
    Dsv41SharedReads w = dsv41_shared_reads_of(job.shared_roles[e], job.shared_indices[e], coord, src,
                                               dsv41_jobs_of(job, TT_DSV41_SHARED_Q_B), dsv41_front_shape().slots,
                                               dsv41_jobs_of(job, TT_DSV41_SHARED_CAST) != 0u);
#if TT_DSV41_LOWLAT
    // An unrouted launch reads no strip (dsv41_moe), so a job of two buffers in the scratch takes the ring's run 0
    // for as many of its sections as fit, all read ahead of its inputs (TT_DSV41_UNROUTED_FFN_AHEAD).
    // A part's sections go there too, ahead of its x's makers: only its x lies in the window (dsv41_part_run).
    const uint32_t role = job.shared_roles[e];
    const bool part = dsv41_parts(role) != 0u, ffn = role == TT_DSV41_SHARED_GATE_UP || role == TT_DSV41_SHARED_DOWN;
    const uint32_t lever = part ? TT_DSV41_UNROUTED_PARTS_AHEAD : TT_DSV41_UNROUTED_FFN_AHEAD;
    if ((dsv41_levers(job) & lever) && (part || ffn)) {
        const uint32_t base = (job.ring_addr[0] + 63u) & ~63u,
                       fit = (job.ring_addr[0] + job.ring_bytes[0] - base) / w.bytes;
        w.addr = base;
        w.slots = fit < w.sections ? fit : w.sections;
        w.ahead = w.slots;
    }
#endif
    if (dsv41_job_skipped(job, e, l)) {
        w.issued = w.landed = w.consumed = w.sections;
    }
    return w;
}

// A member's window before a pass: its jobs of the router tiles' `layer` in turn, each's weights
// read (after the jobs' before it in its DRAM) and its work run once its inputs of `layer` are out: a holder's pull, a
// gate/up or q_a/kv job's matmul over its holders' spans, a q_a caster's go flag, pull and cast,
// a down job's first two sections only (its job runs in the pass, so it is the last). A member's q_b
// jobs share one stream of reads. With `wait`, until done.
struct Dsv41SharedWindow {
    Dsv41SharedReads w;
    uint32_t layer, at, ordinal; // at: the job in shared_roles; ordinal: the windows of the launch through this one.
    uint16_t step;               // A part's next: 2 h its half h's x, 2 h + 1 its matmul; a caster's, 1.
#if TT_DSV41_LOWLAT
    bool polling;
    bool freed : 1, done : 1;  // freed: a caster has seen its half's members past their downs, or half 0's x used.
    bool all_o : 1;            // A wo_a caster has seen the last half's o sections in.
    bool merged : 1;           // A part caster has seen the chip's mergers and scanners done.
    bool made : 1;             // A part has seen its x's makers done with the window (dsv41_part_run).
    uint8_t wo_a_waves;        // A wo_b part has seen the chip's wo_a output of this many of the pair's waves in.
                               // A wo_a caster's, under the prefill image: its back credit (pf_back_credited).
    volatile uint32_t *stamps; // TT_DSV41_MOE_SHARED_STAMPS_ADDR's of the pass that made the layer.
#else
    bool polling, freed, done; // freed: a caster has seen its half's members past their downs, or half 0's x used.
    bool all_o;                // A wo_a caster has seen the last half's o sections in.
    bool merged;               // A part caster has seen the chip's mergers and scanners done.
    uint8_t wo_a_waves;        // A wo_b part has seen the chip's wo_a output of this many of the pair's waves in.
                               // A wo_a caster's, under the prefill image: its back credit (pf_back_credited).
    volatile uint32_t *stamps; // TT_DSV41_MOE_SHARED_STAMPS_ADDR's of the pass that made the layer.
#endif
};
// Larger, its zeroing calls memset.
static_assert(sizeof(Dsv41SharedWindow) <= 64u);

#if defined(TT_FW_PREFILL)
// A cast's waits under the prefill image. Its strip's read and each of its
// broadcast packets wait on responses its NoC 0 NIU counts, and one that never comes held its half's wave for good.
// A wait is given up after PF_CAST_WAIT_CYCLES, its transaction's count cleared and its request sent again, which
// lands the same bytes in the same place; a request's PF_CAST_RESENDS-th resend waits without end, as every wait
// did. The cycles are 3.1 ms at 1,350 MHz, 84 times the longest cast stage measured (37 us): a resend follows
// a loss and not a slow response. The member's BRISC issues nothing while it waits, so a clear takes only responses
// that late; one that still came after its clear would end a later wait under its transaction early.
#define PF_CAST_WAIT_CYCLES (1u << 22)
#define PF_CAST_RESENDS 3u
// The bench's control (TtDsv41PfCastWaits withhold): the member's next cast request is not sent.
static bool pf_cast_withheld;

// A job's start for its casts, before any request of the job is out: the strip read's transaction's count cleared on
// both NoCs (a count stays set across launches and images, and no member cleared this one), and the bench's word
// taken.
static void pf_cast_begin(uint32_t nonce) {
    noc_clear_outstanding(NOC0_BASE, DSV41_SHARED_X_ID);
    noc_clear_outstanding(NOC1_BASE, DSV41_SHARED_X_ID);
    FENCE();
    const uint32_t withhold = ((const volatile TtDsv41PfCastWaits *)TT_DSV41_PF_CAST_WAITS_ADDR)->withhold;
    pf_cast_withheld = withhold != 0u && withhold == nonce;
}

// Whether a cast's request goes out: all but the one the bench withholds.
static bool pf_cast_sends() {
    const bool sends = !pf_cast_withheld;
    pf_cast_withheld = false;
    return sends;
}

// Waits for a cast request's responses (`done`), its send `sends` (from 0) if `sent`: whether they came, which a
// send before the last resend gives up after PF_CAST_WAIT_CYCLES.
template<typename Done> static bool pf_cast_waited(uint32_t sends, bool sent, Done done) {
    const uint32_t begin = wall_clock();
    while (!sent || !done()) {
        if (sends < PF_CAST_RESENDS && wall_clock() - begin > PF_CAST_WAIT_CYCLES) {
            return false;
        }
    }
    return true;
}

// A cast request's wait given up: transaction `id`'s count on NoC 0 cleared and the resend counted for the host, a
// strip's read or a packet.
static void pf_cast_resend(uint32_t id) {
    volatile TtDsv41PfCastWaits &waits = *(volatile TtDsv41PfCastWaits *)TT_DSV41_PF_CAST_WAITS_ADDR;
    volatile uint32_t &count = id == DSV41_SHARED_X_ID ? waits.reads : waits.packets;
    noc_clear_outstanding(NOC0_BASE, id);
    FENCE();
    count = count + 1u;
    settle((uint32_t)&count);
}

// dsv41_cast under the cast's wait.
static void pf_cast_packet(const Dsv41Caster &c, uint32_t rect, uint32_t tiles, uint32_t dst, uint32_t src,
                           uint32_t bytes) {
    for (uint32_t sends = 0;; ++sends) {
        const uint32_t before = noc_outstanding(c.noc, c.id);
        const bool sent = pf_cast_sends();
        if (sent) {
            noc_multicast_on(c.noc, c.buf, c.local, rect, dst, src, bytes, c.id, true, false);
        }
        noc_wait_accepted(c.noc, c.buf);
        if (pf_cast_waited(sends, sent,
                           [&] { return ((before + 1u - noc_outstanding(c.noc, c.id)) & 0xFFu) >= tiles; })) {
            return;
        }
        pf_cast_resend(c.id);
    }
}

// A caster's strip, `bytes` at `src` of the router tile at `coord`, read to TT_DSV41_MOE_CAST_X_ADDR under the
// cast's wait.
static void pf_cast_read(uint32_t coord, uint32_t src, uint32_t bytes) {
    for (uint32_t sends = 0;; ++sends) {
        const bool sent = pf_cast_sends();
        if (sent) {
            mvmul_read_strip(DramRef{coord, 0u}, src, bytes, TT_DSV41_MOE_CAST_X_ADDR, DSV41_SHARED_X_ID);
        }
        if (pf_cast_waited(sends, sent, [] { return noc_done_id(DSV41_SHARED_X_ID); })) {
            return;
        }
        pf_cast_resend(DSV41_SHARED_X_ID);
    }
}
#endif

// `bytes` from src multicast on NoC 0 to half h's rectangle (TT_DSV41_MOE_Q_B_RECTS_ADDR) at dst, each
// packet acknowledged before the next.
static void dsv41_half_cast(uint32_t h, uint32_t dst, uint32_t src, uint32_t bytes) {
    const volatile uint32_t *rect = (const volatile uint32_t *)TT_DSV41_MOE_Q_B_RECTS_ADDR + 2u * h;
    const uint32_t r = tt_noc_rect_swap(rect[0]), tiles = rect[1];
    const Dsv41Caster c{NOC0_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC0_BASE)};
    for (uint32_t done = 0; done < bytes; done += NOC_PACKET_BYTES) {
        const uint32_t n = bytes - done < NOC_PACKET_BYTES ? bytes - done : NOC_PACKET_BYTES;
#if defined(TT_FW_PREFILL)
        pf_cast_packet(c, r, tiles, dst + done, src + done, n);
#else
        dsv41_cast(c, r, tiles, dst + done, src + done, n);
#endif
    }
}

// `bytes` from src to half h's rectangle at dst (dsv41_half_cast), then the half's wave's nonce `wave` (from the caster
// role's word) to `flag` there.
static void dsv41_shared_cast(uint32_t h, uint32_t dst, uint32_t src, uint32_t bytes, uint32_t flag, uint32_t wave) {
    dsv41_half_cast(h, dst, src, bytes);
    store_settled(dsv41_shared_word(TT_DSV41_SHARED_CAST), wave);
    dsv41_half_cast(h, flag, dsv41_shared_word(TT_DSV41_SHARED_CAST), 16u);
    noc_clear_outstanding(NOC0_BASE, broadcast_id);
}
#if defined(TT_FW_PREFILL)
// A half's casts go out one at a time, in their places' order. Its eight casters' broadcasts, each path reserved and
// acknowledged before its member's next, were in flight together into the half's rectangle beside its members' reads
// from DRAM on the same NoC, and now and then none of a chip's ended: their write buffers' commands stood untaken and
// the chain waited for good. Cast q of a wave goes out once router tile 0's
// line of its half holds the wave and q (dsv41_pf_cast_turn_word), which cast q - 1's member writes behind its
// flag's last acknowledgement; the wave's first waits for none. A caster whose strip is in is at its turn
// (s.step) and polls nothing else: two polls on one transaction must not alternate. Whether the cast is out, its
// job's done stamp then `done`.
#define PF_CAST_TURN 2u
static bool pf_cast_turn(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, uint32_t h, uint32_t q, uint32_t wave,
                         uint32_t bytes, volatile uint32_t &done) {
    if (q != 0u && !dsv41_words_poll(
                       1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[0]); }, dsv41_pf_cast_turn(h),
                       TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID, s.polling,
                       [&](uint32_t word) { return word == dsv41_pf_cast_turn_word(wave, q); })) {
        return false;
    }
    dsv41_shared_cast(h, dsv41_q_b_x(q), TT_DSV41_MOE_CAST_X_ADDR, bytes, TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + q * 16u,
                      wave);
    // The next cast's turn, staged where the window's polls land (none of this job's is out) until it is acknowledged.
    store_settled(TT_DSV41_MOE_SHARED_STAGE_ADDR, dsv41_pf_cast_turn_word(wave, q + 1u));
    noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[0], dsv41_pf_cast_turn(h),
                      TT_DSV41_MOE_SHARED_STAGE_ADDR, 16u, DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    done = wall_clock();
    return true;
}
#endif
// A count at `addr` on each of the chip's owners up by one.
static void dsv41_count_at_owners(const volatile TtDsv41MoeJob &job, uint32_t addr) {
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        noc_atomic_increment(NOC0_BASE, noc_local_coord(NOC0_BASE), job.owner_coord[o], addr,
                             TT_DSV41_MOE_READY_RESULT_ADDR, DSV41_SHARED_WRITE_ID);
    }
}

// A forwarding member's window area free for the casts of its team's half once its pass `nonce`'s downs are
// done: its window's flags reset (to the pass's layer's first wave, before every wave of the window's layer), then its
// count at router tile 0 and at the chip's owners (TT_DSV41_OWNER_FREED_ADDR).
static void dsv41_shared_free(const volatile TtDsv41MoeJob &job, uint32_t nonce) {
    const uint32_t before = dsv41_job_wave(job, nonce, 0u);
    for (uint32_t q = 0; q < TT_DSV41_MOE_WINDOW_FLAGS; ++q) {
        store_settled(TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + q * 16u, before);
    }
    noc_atomic_increment(NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[0],
                         TT_DSV41_ROUTER_READY_ADDR + dsv41_team_slot(job) * 16u, TT_DSV41_MOE_READY_RESULT_ADDR,
                         DSV41_SHARED_WRITE_ID);
    dsv41_count_at_owners(job, TT_DSV41_OWNER_FREED_ADDR);
}
// Whether the member has every q_b x cast of its team's wave, of nonce `wave`: every member lies in its
// half's rectangle.
static bool dsv41_q_b_x_in(uint32_t wave) {
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        if (tt_nonce_before(poll_word(TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + q * 16u), wave)) {
            return false;
        }
    }
    return true;
}
// Whether every slot's q_b jobs of the chip are done with the window's pair's waves (a pair's two waves'
// counts reach one threshold), polled into the parts' stage: then so are the chip's q_a jobs, which may read the
// member's spans, and the casts into its window area. Under the pipelined front every front slot's of the layer,
// whichever pair the window is on: every front is through its q_b jobs before any pair's wo_a part reads its weights.
static bool dsv41_q_b_done(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s) {
#if defined(TT_FW_PREFILL)
    const PfFront front(true);
#endif
    const uint32_t p = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, slots = dsv41_job_shape.slots;
    return dsv41_words_ready(
        1u, slots, [&](uint32_t) { return uint32_t(job.router_coord[p]); }, TT_DSV41_ROUTER_Q_B_DONE_ADDR,
        TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID,
        TT_DSV41_Q_B_ROLE_JOBS * dsv41_window_slot_waves(job, s.ordinal, slots - 1u), s.polling);
}

// Whether the chip's wo_a output of every wave of the window's pair is in at router tile p (its pieces'
// flags), polled into the parts' stage a wave at a time (the stage holds one wave's): then every wo_a part of the
// chip is done with its window.
static bool dsv41_wo_a_done(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s) {
    const uint32_t p = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    for (; s.wo_a_waves < dsv41_job_shape.slots; ++s.wo_a_waves) {
        if (!dsv41_words_ready(
                1u, TT_DSV41_WO_A_PIECES, [&](uint32_t) { return uint32_t(job.router_coord[p]); },
                TT_DSV41_ROUTER_WO_A_FLAGS_ADDR + s.wo_a_waves * TT_DSV41_WO_A_PIECES * 16u,
                TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID,
                dsv41_job_wave(job, s.layer, dsv41_slot_wave(s.wo_a_waves)), s.polling)) {
            return false;
        }
    }
    return true;
}

// The count at router tile 0 (TT_DSV41_ROUTER_MERGES_ADDR) once the chip's mergers and scanners are done with the pair
// the member's window (the launch step's `ordinal`-th) is on: a pair's rows' units and the chip's scanners count once
// a pair. A chip that attends no row has its scanners alone.
static uint32_t dsv41_pair_merges(const volatile TtDsv41MoeJob &job, uint32_t ordinal) {
#if TT_DSV41_LOWLAT
    const uint32_t pairs = dsv41_job_shape.pairs, rows = dsv41_job_attends(job);
    return (rows / pairs * dsv41_job_row_members() + job.scanners) *
#else
    const uint32_t pairs = dsv41_job_shape.pairs;
    return (job.users / pairs * TT_DSV41_ROW_UNITS + job.scanners) *
#endif
           ((dsv41_windows_before(job) + ordinal - 1u) * pairs + dsv41_window_pair + 1u);
}

// Whether every repacker of wave w has its o sections of the window's layer in, polled into the parts'
// stage.
static bool dsv41_o_sections_in(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, uint32_t w) {
    static_assert(TT_DSV41_MAX_REPACKS <= TT_DSV41_WO_A_PIECES, "the parts' stage holds a wave's groups' flags");
    const volatile uint16_t *repackers = (const volatile uint16_t *)TT_DSV41_MOE_REPACKERS_ADDR;
    const uint32_t wave = dsv41_job_wave(job, s.layer, w);
    return dsv41_words_poll(
        dsv41_wave_o_groups(dsv41_front_shape()), 1u,
        [&](uint32_t i) { return uint32_t(repackers[dsv41_wave_o_group(dsv41_front_shape(), w, i).at]); },
        TT_DSV41_REPACK_SECTIONS_FLAG_ADDR, TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID, s.polling,
        [&](uint32_t word) { return word == wave; });
}

#if defined(TT_FW_PREFILL)
// A wo_a part's reads of a repack group's o section (`src` on tile `coord`) under the prefill image, on NoC 1 from
// `local`: each span's exponents straight into their place in the x section at `dst` of `rows` rows, then its datums.
// Decode stages a group's exponents in one read and copies them into place a word at a time, since its groups are
// whole words of rows; here that copy was 19.9 us a wave on a caster against 11.0 of issuing its reads (3
// launches of 8 passes). A read from a tile's L1 lands 16 B at a 16 B offset: a group that is not whole 16 rows at a
// 16-row offset fails TT_EP32_ERROR_JOB.
static void pf_part_o_read(uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, const Dsv41CellsGroup &g,
                           uint32_t rows) {
    constexpr uint32_t spans = TT_DSV41_O_SECTION_SPANS;
    if (g.rows % 16u || g.first % 16u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t span = g.rows * TT_MVMUL_TILE_DIM;
    for (uint32_t c = 0; c < spans; ++c) {
        noc_read(NOC1_BASE, local, coord, src + c * g.rows, dst + dsv41_section_exps_at(c, rows) + g.first, g.rows,
                 DSV41_SHARED_X_ID);
        noc_read(NOC1_BASE, local, coord, src + spans * g.rows + c * span,
                 dst + dsv41_section_datums_at(spans, c, rows) + g.first * TT_MVMUL_TILE_DIM, span, DSV41_SHARED_X_ID);
    }
}
#else
// A wo_a part x section's exponents from dsv41_part_o_exps(section % 2) into place, a word at a time.
static void dsv41_part_o_exps_place(const volatile TtDsv41MoeJob &job, uint32_t w, uint32_t rows, uint32_t section) {
    const uint32_t from = dsv41_part_o_exps(section % 2u), to = dsv41_part_x(section);
    uint32_t last = to;
    for (uint32_t i = 0, groups = dsv41_wave_groups(dsv41_front_shape()); i < groups; ++i) {
        const Dsv41CellsGroup g = dsv41_wave_group(dsv41_front_shape(), w, i);
        for (uint32_t c = 0; c < TT_DSV41_O_SECTION_SPANS; ++c) {
            for (uint32_t r = 0; r < g.rows; r += 4u) {
                last = to + dsv41_section_exps_at(c, rows) + g.first + r;
                PHYS_WR32(last, PHYS_RD32(from + TT_DSV41_O_SECTION_SPANS * g.first + c * g.rows + r));
            }
        }
    }
    settle(last);
}
#endif

#if defined(TT_FW_PREFILL)
// The NoC a part's x is read on under the prefill image: a wo_a part's NoC 1, decode's; a wo_b part's NoC 0. A chip's
// eight wo_b casters read their router tiles' outputs at once. NoC 1 goes up a router tile's column, then along the
// casters' row, so the eight reads shared that row's links: a caster waited 2 us for its sections of router tile 0
// and 22 of router tile 5 or 6 (3 launches of 8 passes). NoC 0 goes along the router tile's row, then down
// the caster's own column.
static uint32_t pf_part_x_noc(uint32_t role) {
    return role == TT_DSV41_SHARED_WO_B ? NOC0_BASE : NOC1_BASE;
}
#endif

#if !defined(TT_FW_PREFILL)
// A wo_a part's reads of section `at` of a wave's repackers' o sections laid by block (dsv41_o_by_block) into the x
// section at `dst` on NoC 1: group i's exponents and its datums, a run each, are block i's tiles.
static void dsv41_part_o_read_blocks(uint32_t local, uint32_t w, uint32_t at, uint32_t dst) {
    constexpr uint32_t exps = TT_DSV41_O_SECTION_SPANS * TT_DSV41_Q_GROUP_ROWS, datums = exps * TT_MVMUL_TILE_DIM;
    static_assert(exps + datums == TT_DSV41_O_SECTION_BYTES && datums <= TT_NOC_MAX_BULK_BYTES);
    const volatile uint16_t *repackers = (const volatile uint16_t *)TT_DSV41_MOE_REPACKERS_ADDR;
    const uint32_t groups = dsv41_wave_o_groups(dsv41_front_shape());
    const uint32_t src = TT_DSV41_REPACK_STAGING_ADDR + at * TT_DSV41_O_SECTION_BYTES;
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t coord = repackers[dsv41_wave_o_group(dsv41_front_shape(), w, i).at];
        noc_read(NOC1_BASE, local, coord, src, dst + i * exps, exps, DSV41_SHARED_X_ID);
        noc_read(NOC1_BASE, local, coord, src + exps, dst + groups * exps + i * datums, datums, DSV41_SHARED_X_ID);
    }
}
#endif

// Part k's section `section` of wave w's x of `rows` rows read into dsv41_part_x(section) on NoC 1: a wo_a
// part's from the wave's repackers' o sections (section 4 k + `section` of each: its exponents a read, to
// dsv41_part_o_exps, and each span's datums; under the prefill image pf_part_o_read's), a wo_b part's from router
// tile k's wo_a output (dsv41_router_wo_a, its exponents and datums a read each; under the prefill image on
// pf_part_x_noc).
static void dsv41_part_read(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t k, uint32_t w, uint32_t rows,
                            uint32_t section) {
    constexpr uint32_t chunks = TT_DSV41_WO_B_SECTION_CHUNKS, place_chunks = TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM;
    static_assert(chunks == TT_DSV41_O_SECTION_SPANS);
    const uint32_t local = noc_local_coord(NOC1_BASE), dst = dsv41_part_x(section);
    if (role == TT_DSV41_SHARED_WO_A) {
        const volatile uint16_t *repackers = (const volatile uint16_t *)TT_DSV41_MOE_REPACKERS_ADDR;
#if defined(TT_FW_PREFILL)
        for (uint32_t i = 0, groups = dsv41_wave_groups(dsv41_front_shape()); i < groups; ++i) {
            const Dsv41CellsGroup g = dsv41_wave_group(dsv41_front_shape(), w, i);
            pf_part_o_read(local, repackers[g.at],
                           TT_DSV41_REPACK_STAGING_ADDR +
                               (k * TT_DSV41_PART_SECTIONS + section) * dsv41_o_section_bytes(g.rows),
                           dst, g, rows);
        }
#else
        if (dsv41_o_by_block(dsv41_front_shape())) {
            dsv41_part_o_read_blocks(local, w, k * TT_DSV41_PART_SECTIONS + section, dst);
            noc_wait_accepted(NOC1_BASE, NOC_READ_BUF);
            return;
        }
        const uint32_t exps = dsv41_part_o_exps(section % 2u);
        for (uint32_t i = 0, groups = dsv41_wave_groups(dsv41_front_shape()); i < groups; ++i) {
            const Dsv41CellsGroup g = dsv41_wave_group(dsv41_front_shape(), w, i);
            const uint32_t coord = repackers[g.at], span = g.rows * TT_MVMUL_TILE_DIM;
            const uint32_t src =
                TT_DSV41_REPACK_STAGING_ADDR + (k * TT_DSV41_PART_SECTIONS + section) * dsv41_o_section_bytes(g.rows);
            noc_read(NOC1_BASE, local, coord, src, exps + chunks * g.first, chunks * g.rows, DSV41_SHARED_X_ID);
            for (uint32_t c = 0; c < chunks; ++c) {
                noc_read(NOC1_BASE, local, coord, src + chunks * g.rows + c * span,
                         dst + dsv41_section_datums_at(chunks, c, rows) + g.first * TT_MVMUL_TILE_DIM, span,
                         DSV41_SHARED_X_ID);
            }
        }
#endif
    } else {
        const uint32_t router = job.router_coord[k], base = dsv41_router_wo_a(dsv41_wave_slot(dsv41_job_shape, w)),
                       first = section * chunks;
#if defined(TT_FW_PREFILL)
        const uint32_t noc = pf_part_x_noc(role), here = noc_local_coord(noc);
        dsv41_read_bulk(noc, here, router, base + dsv41_section_exps_at(first, rows), dst, chunks * rows,
                        DSV41_SHARED_X_ID);
        dsv41_read_bulk(noc, here, router, base + dsv41_section_datums_at(place_chunks, first, rows),
                        dst + dsv41_section_datums_at(chunks, 0u, rows), chunks * TT_MVMUL_TILE_DIM * rows,
                        DSV41_SHARED_X_ID);
        noc_wait_accepted(noc, NOC_READ_BUF);
        return;
#else
        dsv41_read_bulk(NOC1_BASE, local, router, base + dsv41_section_exps_at(first, rows), dst, chunks * rows,
                        DSV41_SHARED_X_ID);
        dsv41_read_bulk(NOC1_BASE, local, router, base + dsv41_section_datums_at(place_chunks, first, rows),
                        dst + dsv41_section_datums_at(chunks, 0u, rows), chunks * TT_MVMUL_TILE_DIM * rows,
                        DSV41_SHARED_X_ID);
#endif
    }
    noc_wait_accepted(NOC1_BASE, NOC_READ_BUF);
}

#if defined(TT_FW_PREFILL)
// Whether a wo_a part may read its weights: the chip's q_b jobs are done with the window (dsv41_q_b_done). Under W + N
// a member past its units of the pass after the window saw that before its first line of it (pf_lines_credited), and a
// team's caster waits here instead for every member of the chip past its downs of that pass: the halves' counts at
// router tile 0 (TT_DSV41_ROUTER_READY_ADDR, as a q_b x cast waits for the pass before's), polled into the parts'
// stage. A part's x is multicast over its team's windows or written into a fed part's, a part's words into the next
// part's, and each follows a caster's wo_a part: none lands under a member's units.
static bool pf_wo_a_free(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s) {
    if (!pf_under || s.ordinal < dsv41_first_units(job.step_ends) || s.ordinal == job.passes) {
        return dsv41_q_b_done(job, s);
    }
    if (job.member != TT_DSV41_PART_CASTER) {
        return true;
    }
    const volatile uint32_t *rects = (const volatile uint32_t *)TT_DSV41_MOE_Q_B_RECTS_ADDR;
    const uint32_t passes = dsv41_passes_before(job) + s.ordinal + 1u;
    uint32_t h = 0;
    return dsv41_words_poll(
        1u, dsv41_front_shape().slots, [&](uint32_t) { return uint32_t(job.router_coord[0]); },
        TT_DSV41_ROUTER_READY_ADDR, TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID, s.polling,
        [&](uint32_t count) { return !tt_nonce_before(count, rects[2u * h++ + 1u] * passes); });
}

// The two wall clocks of the window's job for the pair the window is on (TT_DSV41_PF_PAIR_STAMP_ROWS): the layer's
// last pair's in its pass's row, as a launch without pairs in time; a pair's before it half the ring on, where the
// last pair's run does not write over them. With `credit`, a quarter on from those: a wo_a caster's back credit's
// (pf_back_credited). The head's rows past an end's pass (TT_DSV41_HEAD_STAMP_*) are decode's: no launch of the
// prefill image runs a head.
static volatile uint32_t *pf_pair_stamps(const Dsv41SharedWindow &s, bool credit) {
    const uint32_t row = dsv41_pf_pair_stamp_row(s.ordinal - 1u, dsv41_window_early(), credit);
    return (volatile uint32_t *)TT_DSV41_MOE_SHARED_STAMPS_ADDR + 2u * (TT_DSV41_MEMBER_JOBS * row + s.at);
}

// The back credit of the pipelined front: whether a wo_a caster may cast its x of a pair after the layer's first,
// which is the pair before through its shared expert. What the pairs' relay waits for without the pipelined front
// (router_pair_left), here at the head of the pair's back, its x_attn long relayed: the chip's summers' count of the
// rows through the pair before at router tile 0 (TT_DSV41_ROUTER_PULLS_ADDR: they have its wo_b words and its shared
// expert's y), then at its place's router tile the FFN holders' words of the pair before
// (TT_DSV41_ROUTER_FFN_PULLED_ADDR, one a span), whose x_ffn spans this pair's wo_a output lands over.
// The count is read to imply the words on every chip of the block: a summer counts once its rows' down jobs show the
// pair's wave (dsv41_sum_shared_early), a down job waits for every router tile's hidden of every gate/up job of its
// span's wave (dsv41_shared_down_ready), a gate/up job for its chip's 8 FFN holders' words, and a holder stores its
// word after its read (dsv41_hold). Not read: the lander's hidden arm, that place q's hidden at a chip's tile q is
// chip q's gate/up jobs' alone. So the words stay polled, at the one tile of this output the caster's chip holds.
// What it has seen is in the window's count of wo_a waves, a wo_b part's and free in a wo_a job: 1 with the summers'
// count, then one more a span's word. Its two clocks (pf_pair_stamps): when the caster first asked, the one call that
// finds no poll of its own out, and when the last span's word was in.
static bool pf_back_credited(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s) {
    if (!pf_job_fronts || dsv41_window_pair == 0u) {
        return true;
    }
    const Dsv41Shape &shape = dsv41_job_shape;
    const uint32_t before = dsv41_window_pair - 1u, place = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    uint8_t &credit = s.wo_a_waves;
    if (credit == 0u && !s.polling) {
        pf_pair_stamps(s, true)[0] = wall_clock();
    }
    if (credit == 0u) {
        const uint32_t through = dsv41_slot_waves(shape, shape.waves, dsv41_windows_before(job) + s.ordinal,
                                                  dsv41_pair_wave(shape, before, 0u));
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[0]); }, TT_DSV41_ROUTER_PULLS_ADDR,
                TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID, dsv41_wave_block_rows(shape) * through,
                s.polling)) {
            return false;
        }
        credit = 1u;
    }
    for (; credit <= shape.spans; ++credit) {
        const uint32_t span = credit - 1u;
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[place]); },
                TT_DSV41_ROUTER_FFN_PULLED_ADDR + span * 16u, TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID,
                dsv41_job_wave(job, s.layer, dsv41_span_wave(shape, before, span)), s.polling)) {
            return false;
        }
        if (credit == shape.spans) {
            pf_pair_stamps(s, true)[1] = wall_clock();
        }
    }
    return true;
}
#endif

// A part's x of wave w, dsv41_part_read's sections, the next one's read while a section goes on. Its team's
// caster multicasts each to the team on NoC 0 (a wo_b caster also writes each to its place's fed parts on NoC 1)
// and then the wave's nonce to their x flag of its slot (a later wave's of the layer once its readers,
// dsv41_part_readers, have counted the wave before's used at its router tile), and the other parts wait for it. A wo_b
// part's waits for router tile k's wo_a pieces of the wave (TT_DSV41_PIECE_WO_A). False while its inputs are out.
#if TT_DSV41_LOWLAT
// Under TT_DSV41_UNROUTED_X_CASTERS a cast team's x goes by section: the caster and the part members after it each
// read and cast one (a wo_b's each feeds its place's fed parts too), under its own flag (dsv41_part_section_flag).
static bool dsv41_part_x_split(const volatile TtDsv41MoeJob &job) {
    return dsv41_levers(job) & TT_DSV41_UNROUTED_X_CASTERS;
}

// Whether a part's x of wave slot `slot` is cast, under the wave's nonce `wave`.
static bool dsv41_part_x_cast(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t slot, uint32_t wave) {
    if (!dsv41_part_x_split(job)) {
        return !tt_nonce_before(poll_word(dsv41_part_flag(role, false, slot)), wave);
    }
    for (uint32_t section = 0; section < TT_DSV41_PART_SECTIONS; ++section) {
        if (tt_nonce_before(poll_word(dsv41_part_section_flag(role, slot, section)), wave)) {
            return false;
        }
    }
    return true;
}

#endif
static bool dsv41_part_x_in(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, uint32_t role, uint32_t index,
                            uint32_t w) {
    const uint32_t k = index % dsv41_parts(role);
#if TT_DSV41_LOWLAT
    const bool split = dsv41_part_x_split(job);
    const uint32_t casters = split ? TT_DSV41_PART_SECTIONS : 1u;
    if (job.team >= TT_DSV41_BLOCK_CHIPS || job.member < TT_DSV41_PART_CASTER ||
        job.member >= TT_DSV41_PART_CASTER + casters) {
#else
    if (job.team >= TT_DSV41_BLOCK_CHIPS || job.member != TT_DSV41_PART_CASTER) {
#endif
        return true;
    }
#if TT_DSV41_LOWLAT
    // The casters are the team's part members in a row: none is its gatherer (dsv41_part_team).
    if (TT_DSV41_PART_CASTER + casters > job.members / 2u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return true;
    }
    const uint32_t first_section = split ? job.member - TT_DSV41_PART_CASTER : 0u,
                   end_section = split ? first_section + 1u : TT_DSV41_PART_SECTIONS;
#endif
#if defined(TT_FW_PREFILL)
    if (role == TT_DSV41_SHARED_WO_A && !pf_back_credited(job, s)) {
        return false;
    }
#endif
    const bool fed = role == TT_DSV41_SHARED_WO_B;
    const uint32_t last = dsv41_job_shape.waves - 1u, rows = dsv41_wave_block_rows(dsv41_job_shape);
    const uint32_t pair_last = dsv41_slot_wave(dsv41_job_shape.slots - 1u);
    if (w && !s.freed) {
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[job.team]); }, dsv41_router_parts_free(role),
                TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID,
                dsv41_part_readers(role) * (last * (dsv41_windows_before(job) + s.ordinal - 1u) + w), s.polling)) {
            return false;
        }
        s.freed = true;
    }
    // The units' areas take the part x: a wave's x before its pair's last's is cast only once every wave of
    // the pair has its o in and every merger of the chip is done with its keys of the pair's rows and every
    // scanner with its area (a wo_b caster's too, since its x comes from other places' wo_a). A later pair's
    // rows take their areas after this pair's casts (dsv41_row_free).
#if defined(TT_FW_PREFILL)
    // Under the prefill image no unit of a chain runs a row (dsv41_shared_run): a wave's x waits for its own o alone.
    s.all_o = true;
#endif
    if (role == TT_DSV41_SHARED_WO_A && w != pair_last && !s.all_o) {
        if (!dsv41_o_sections_in(job, s, pair_last)) {
            return false;
        }
        s.all_o = true;
    }
    if (!s.merged) {
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[0]); }, TT_DSV41_ROUTER_MERGES_ADDR,
                TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID, dsv41_pair_merges(job, s.ordinal), s.polling)) {
            return false;
        }
        s.merged = true;
    }
    if (role == TT_DSV41_SHARED_WO_A && !dsv41_o_sections_in(job, s, w)) {
        return false;
    }
    if (role == TT_DSV41_SHARED_WO_B &&
        !dsv41_words_ready(
            1u, TT_DSV41_WO_A_PIECES, [&](uint32_t) { return uint32_t(job.router_coord[k]); },
            TT_DSV41_ROUTER_WO_A_FLAGS_ADDR + dsv41_wave_slot(dsv41_job_shape, w) * TT_DSV41_WO_A_PIECES * 16u,
            TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID, dsv41_job_wave(job, s.layer, w), s.polling)) {
        return false;
    }
    const uint32_t bytes = dsv41_shared_x_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS, rows / TT_MVMUL_TILE_DIM);
    const Dsv41Caster c{NOC0_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC0_BASE)};
    const uint32_t rect = tt_noc_rect_swap(job.rect), local1 = noc_local_coord(NOC1_BASE);
    const auto feed = [&](uint32_t addr, uint32_t n) {
        for (uint32_t f = 0; fed && f < TT_DSV41_WO_B_FED; ++f) {
            for (uint32_t done = 0; done < n; done += TT_NOC_MAX_BULK_BYTES) {
                const uint32_t m = n - done < TT_NOC_MAX_BULK_BYTES ? n - done : TT_NOC_MAX_BULK_BYTES;
                noc_write_ordered(NOC1_BASE, local1, job.wo_b_fed[f], addr + done, addr + done, m,
                                  DSV41_SHARED_WRITE_ID);
            }
        }
    };
#if TT_DSV41_LOWLAT
    dsv41_part_read(job, role, k, w, rows, first_section);
    for (uint32_t section = first_section; section < end_section; ++section) {
#else
    dsv41_part_read(job, role, k, w, rows, 0u);
    for (uint32_t section = 0; section < TT_DSV41_PART_SECTIONS; ++section) {
#endif
#if defined(TT_FW_PREFILL)
        while (!noc_idle(pf_part_x_noc(role), DSV41_SHARED_X_ID)) {
        }
#else
        while (!noc_idle(NOC1_BASE, DSV41_SHARED_X_ID)) {
        }
#endif
#if TT_DSV41_LOWLAT
        if (section + 1u < end_section) {
#else
        if (section + 1u < TT_DSV41_PART_SECTIONS) {
#endif
            dsv41_part_read(job, role, k, w, rows, section + 1u);
        }
#if !defined(TT_FW_PREFILL)
        if (role == TT_DSV41_SHARED_WO_A && !dsv41_o_by_block(dsv41_front_shape())) {
            FENCE();
            dsv41_part_o_exps_place(job, w, rows, section);
        }
#endif
        feed(dsv41_part_x(section), bytes);
        for (uint32_t done = 0; done < bytes; done += NOC_PACKET_BYTES) {
            const uint32_t n = bytes - done < NOC_PACKET_BYTES ? bytes - done : NOC_PACKET_BYTES;
            dsv41_cast(c, rect, job.tiles, dsv41_part_x(section) + done, dsv41_part_x(section) + done, n);
        }
    }
#if TT_DSV41_LOWLAT
    const uint32_t slot = dsv41_wave_slot(dsv41_job_shape, w);
    const uint32_t flag =
        split ? dsv41_part_section_flag(role, slot, first_section) : dsv41_part_flag(role, false, slot);
#else
    const uint32_t flag = dsv41_part_flag(role, false, dsv41_wave_slot(dsv41_job_shape, w));
#endif
    store_settled(dsv41_shared_word(role), dsv41_job_wave(job, s.layer, w));
    for (uint32_t f = 0; fed && f < TT_DSV41_WO_B_FED; ++f) {
        noc_write_ordered(NOC1_BASE, local1, job.wo_b_fed[f], flag, dsv41_shared_word(role), 16u,
                          DSV41_SHARED_WRITE_ID);
    }
    dsv41_cast(c, rect, job.tiles, flag, dsv41_shared_word(role), 16u);
    noc_clear_outstanding(NOC0_BASE, broadcast_id);
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_SHARED_WRITE_ID)) {
    }
    return true;
}

// A part's window a step at a time: its weights once its x's makers are done with the window (where the q_a
// and q_b jobs' lay: every q_b job of the chip for a wo_a part, the chip's wo_a output for a wo_b part; read again a
// pair, the next pair's casts over them), then for each wave of the window's pair its x in (dsv41_part_x_in) and, once
// its x flag and (but for a chain's first) part k - 1's words flag of the wave show the wave's nonce, its matmul. False
// until the pair's last wave is done.
static bool dsv41_part_run(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, uint32_t role, uint32_t index) {
    const uint32_t waves = dsv41_job_shape.waves, w = dsv41_slot_wave(s.step / 2u);
#if defined(TT_FW_PREFILL)
    // By pair: its "in" at its pair's first wave.
    volatile uint32_t *stamps = pf_pair_stamps(s, false);
    const bool first = w == dsv41_slot_wave(0u);
#else
    volatile uint32_t *stamps = s.stamps + 2u * s.at;
    const bool first = w == 0u;
#endif
#if TT_DSV41_LOWLAT
    if (!s.made) {
#else
    if (s.w.ahead == 0u) {
#endif
#if defined(TT_FW_PREFILL)
        // Under W + N the member's units lie between the chip's q_b jobs and its part: no weights before them.
        if (pf_back_held) {
            return false;
        }
        if (role == TT_DSV41_SHARED_WO_A ? !pf_wo_a_free(job, s) : !dsv41_wo_a_done(job, s)) {
            return false;
        }
#else
        if (role == TT_DSV41_SHARED_WO_A ? !dsv41_q_b_done(job, s) : !dsv41_wo_a_done(job, s)) {
            return false;
        }
#endif
#if TT_DSV41_LOWLAT
        s.made = true;
#endif
        s.w.ahead = s.w.slots;
    }
    if (s.step % 2u == 0u) {
        if (!dsv41_part_x_in(job, s, role, index, w)) {
            return false;
        }
        s.freed = false;
        ++s.step;
    }
    const uint32_t wave = dsv41_job_wave(job, s.layer, w), slot = dsv41_wave_slot(dsv41_job_shape, w);
#if TT_DSV41_LOWLAT
    if (!dsv41_part_x_cast(job, role, slot, wave) ||
#else
    if (tt_nonce_before(poll_word(dsv41_part_flag(role, false, slot)), wave) ||
#endif
        (index % dsv41_chain_parts(role) && tt_nonce_before(poll_word(dsv41_part_flag(role, true, slot)), wave))) {
        return false;
    }
    if (first) {
        stamps[0] = wall_clock();
    }
    dsv41_shared_part(job, role, index, w, waves, s.w, s.layer);
    ++s.step;
    if (s.step < 2u * dsv41_job_shape.slots) {
        return false;
    }
    stamps[1] = wall_clock();
    return true;
}

// Whether attention member `index`'s rows have every q piece of layer `layer`.
#if TT_DSV41_LOWLAT
static bool dsv41_attended(uint32_t index, uint32_t layer) {
    const uint32_t rows = dsv41_job_shape.attend_rows;
    for (uint32_t slot = 0; slot < TT_DSV41_ATTEND_ROWS && index * TT_DSV41_ATTEND_ROWS + slot < rows; ++slot) {
#else
static bool dsv41_attended(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer) {
    for (uint32_t slot = 0; slot < TT_DSV41_ATTEND_ROWS && index * TT_DSV41_ATTEND_ROWS + slot < job.users; ++slot) {
#endif
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            if (poll_word(dsv41_attend_flag(slot, p)) != layer) {
                return false;
            }
        }
    }
    return true;
}

// Whether repacker `index`'s row group has every o piece of its wave, of nonce `wave`.
static bool dsv41_o_in(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t wave) {
#if defined(TT_FW_PREFILL)
    // A row past the prompt's end has no o (dsv41_pf_row_none): the group's rows that are rows alone.
    const uint32_t n = pf_repack_rows(job, index);
#else
    const uint32_t n = dsv41_repack_o_rows(dsv41_job_shape, index);
#endif
    for (uint32_t slot = 0; slot < n; ++slot) {
        if (poll_word(dsv41_repack_o_flag(slot)) != wave) {
            return false;
        }
    }
    return true;
}

// Whether a repacker's q_a sums of squares of its wave, of nonce `wave`, are in, every q_a job's.
static bool dsv41_repack_squares_in(uint32_t wave) {
    for (uint32_t j = 0; j < TT_DSV41_QKV_Q_A_JOBS; ++j) {
        if (poll_word(dsv41_repack_squares_flag(j)) != wave) {
            return false;
        }
    }
    return true;
}

#if TT_DSV41_LOWLAT
// The row among the chip's attention rows of a row job (an attention member's, or a unit's of its round) of index
// `index`.
static uint32_t dsv41_unit_row(uint32_t role, uint32_t index) {
    return role == TT_DSV41_SHARED_ATTEND
               ? index
               : index / (dsv41_job_row_members() - 1u) +
                     (role == TT_DSV41_SHARED_LATE_UNIT) * (dsv41_job_shape.attend_rows / dsv41_job_unit_rounds());
#else
// The chip's row of a row job (an attention member's, or a unit's of its round) of index `index`.
static uint32_t dsv41_unit_row(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t index) {
    const uint32_t block_rows = dsv41_block_rows(job.users);
    return role == TT_DSV41_SHARED_ATTEND ? index
                                          : index / (TT_DSV41_ROW_UNITS - 1u) +
                                                (role == TT_DSV41_SHARED_LATE_UNIT) *
                                                    (block_rows / TT_DSV41_BLOCK_CHIPS / dsv41_unit_rounds(block_rows));
#endif
}

#if TT_DSV41_LOWLAT
// Whether the gather of the launch's pass `pass` is sent: a window's jobs start then.
static bool dsv41_pass_sent(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    return !tt_nonce_before(poll_word(TT_DSV41_MOE_SENT_ADDR), tt_nonce_add(job.nonce, pass));
}

// An attention member's row `index`'s reads of the launch's window `ordinal`: its entry, its window,
// its write-back's lines and its append's. False for an entry or a write-back the step does not run.
static bool dsv41_attend_reads(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t index, uint32_t ordinal) {
    if (!dsv41_row_in(job, coord, index, ordinal - 1u)) {
        return false;
    }
    dsv41_window_in(job, ordinal - 1u);
    if (!dsv41_append_lines(job, ordinal - 1u)) {
        return false;
    }
    dsv41_append_reads(job, coord, ordinal - 1u);
    dsv41_row_unit_in(0u, dsv41_entry_positions(0u));
    return true;
}

// By heads the member's row job's reads of the launch's window `ordinal` (of the router tiles' layer `layer`, from
// the member's DRAM channel `coord`), once a window (dsv41_row_ahead_in its ordinal), ahead of the job's turn: the
// units' areas lie in the ring's run 0 (dsv41_unit_lay_heads), which is free from the end of a window's jobs to the
// next window's row job's end, and a member has one row job. An attention member's (dsv41_attend_reads); a unit's
// entry and, off an index layer, its selections gathered (dsv41_row_keys_in), none on a window layer. An unscanned
// row's own selections are in the chip's copy by then: a unit with keys waited for its source's new entries in the
// layer that made them (dsv41_row_made_in). A refused entry fails the job.
static uint32_t dsv41_row_ahead_in;
static bool dsv41_row_keys_in;
static void dsv41_row_ahead(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t at, uint32_t ordinal,
                            uint32_t layer) {
    const uint32_t role = job.shared_roles[at], index = job.shared_indices[at], l = ordinal - 1u;
    if (dsv41_row_ahead_in == ordinal) {
        return;
    }
    dsv41_row_ahead_in = ordinal;
    dsv41_row_keys_in = false;
    if (role == TT_DSV41_SHARED_ATTEND) {
        if (!dsv41_attend_reads(job, coord, index, ordinal)) {
            ep32_fail(TT_EP32_ERROR_JOB);
        }
        return;
    }
    if (dsv41_layer_window(job, l)) {
        return;
    }
    const uint32_t row = dsv41_unit_row(role, index), unit = index % (dsv41_job_row_members() - 1u) + 1u;
    if (!dsv41_row_in(job, coord, row, l)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    if (!dsv41_layer_indexed(job, l)) {
        dsv41_row_keys_in = dsv41_row_selections_in(job, coord, row, unit, false, layer, ordinal, false);
    }
}

// By heads the reads of the member's row job of window `ordinal` (dsv41_row_ahead), if it has one: at the end of the
// pass before (dsv41_moe: a summer's idle time before its FFN site's sum, any other member's right after its window's
// jobs), from a step's second window on.
static void dsv41_rows_ahead(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t ordinal, uint32_t layer) {
    if (!dsv41_job_heads() || dsv41_row_ahead_in == ordinal) {
        return;
    }
    for (uint32_t e = 0; e < TT_DSV41_MEMBER_JOBS; ++e) {
        if (job.shared_roles[e] == TT_DSV41_SHARED_ATTEND || job.shared_roles[e] == TT_DSV41_SHARED_UNIT) {
            dsv41_row_ahead(job, coord, e, ordinal, layer);
            return;
        }
    }
}

// By heads whether the member's row job's reads of the window `s` is on are in, read here if the pass before left
// them: a step's first window's, once the pass's gather is sent and the layer's go flag is in. A looped launch's
// users' positions of a step reach a chip's DRAM at its owners' edge, not at a member's: the go flag is a caster's,
// cast behind the layer's x_attn, and the q_b jobs' RoPE reads take the positions from it too.
static bool dsv41_rows_in(const volatile TtDsv41MoeJob &job, const Dsv41SharedWindow &s) {
    if (dsv41_row_ahead_in == s.ordinal) {
        return true;
    }
    if (!dsv41_pass_sent(job, s.ordinal - 1u) ||
        tt_nonce_before(poll_word(TT_DSV41_MOE_Q_B_GO_ADDR), dsv41_job_wave(job, s.layer, dsv41_team_wave(job)))) {
        return false;
    }
    dsv41_rows_ahead(job, s.w.coord, s.ordinal, s.layer);
    return true;
}

#endif
// Whether job `at` of the window's is done for the pair the window is on, run if its inputs are in. A row's jobs run
// in its pair alone.
static bool dsv41_shared_run(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, ByteRing &r) {
    const uint32_t role = job.shared_roles[s.at], index = job.shared_indices[s.at];
#if defined(TT_FW_PREFILL)
    // The job's words by pair, taken once a front role's shape stands: its one run a layer is its pass's row's.
    const PfFront front(dsv41_front_role(role));
    volatile uint32_t *stamps = pf_pair_stamps(s, false);
#else
    volatile uint32_t *stamps = s.stamps + 2u * s.at;
#endif
    if (role == TT_DSV41_SHARED_DOWN) {
        // The layer's last pair's runs in the pass (dsv41_moe); an earlier pair's here, its y for the pair's summers
        // (dsv41_sum_shared_early) before the next pair's hidden lands.
        if (!dsv41_window_early()) {
            return true;
        }
        if (!dsv41_shared_down_ready(job, index, s.layer, s.polling)) {
            return false;
        }
        dsv41_shared_down(job, index, s.w, r, s.layer);
        return true;
    }
#if TT_DSV41_LOWLAT
    const bool sent = dsv41_pass_sent(job, s.ordinal - 1u);
#else
    const bool sent = !tt_nonce_before(poll_word(TT_DSV41_MOE_SENT_ADDR), tt_nonce_add(job.nonce, s.ordinal - 1u));
#endif
    const bool indexed = dsv41_layer_indexed(job, s.ordinal - 1u),
               skipped = dsv41_job_skipped(job, s.at, s.ordinal - 1u);
    if (role == TT_DSV41_SHARED_REPACK) {
        // Its group's wave's q, kv, sums of squares and o; its q pieces name their rows and carry the layer.
        const uint32_t slot = dsv41_repack_group_slot(dsv41_job_shape, index % dsv41_job_shape.place_groups),
                       wave = dsv41_job_wave(job, s.layer, dsv41_slot_wave(slot));
#if TT_DSV41_LOWLAT
        if (s.step == DSV41_REPACK_KV_STEP) {
            if (!sent || poll_word(TT_DSV41_REPACK_KV_FLAG_ADDR) != wave || !dsv41_repack_squares_in(wave)) {
#else
        if (s.step == 0u) {
            const uint32_t waves = dsv41_window_slot_waves(job, s.ordinal, slot);
            if (poll_word(dsv41_count(0u)) < TT_DSV41_Q_JOBS * waves || !sent ||
                poll_word(TT_DSV41_REPACK_KV_FLAG_ADDR) != wave || !dsv41_repack_squares_in(wave)) {
#endif
                return false;
            }
#if TT_DSV41_LOWLAT
            // By heads its kv piece leaves as its kv lands, under the casts and the q_b jobs.
            if (dsv41_job_heads()) {
                dsv41_kv_out(job, index, s.layer);
            }
            s.step = DSV41_REPACK_Q_STEP;
        }
        if (s.step == DSV41_REPACK_Q_STEP) {
            if (poll_word(dsv41_count(0u)) < TT_DSV41_Q_JOBS * dsv41_window_slot_waves(job, s.ordinal, slot)) {
                return false;
            }
#endif
#if defined(TT_FW_PREFILL)
            if (pf_q_held(job, index, s.layer)) {
                return false;
            }
            sum_record_repack_turn(job);
#endif
            dsv41_q_repack(job, index, s.layer);
            stamps[0] = wall_clock();
#if TT_DSV41_LOWLAT
            s.step = DSV41_REPACK_O_STEP;
#else
            s.step = 1u;
#endif
        }
        if (!dsv41_o_in(job, index, wave)) {
            return false;
        }
#if defined(TT_FW_PREFILL)
        pf_o_none(job, index);
#endif
        dsv41_o_repack(job, index, wave);
        stamps[1] = wall_clock();
        return true;
    }
    if (role == TT_DSV41_SHARED_SCAN) {
        if (s.step != DSV41_SCAN_COMPRESS_STEP && s.step != DSV41_SCAN_KEYS_STEP) {
            if (s.step == 0u && !sent) {
                return false;
            }
            // Off an index layer it only gives up its area, once the layer's q_b x casts are in as its scan would.
#if defined(TT_FW_PREFILL)
            // Under the prefill image a scanner only compresses: its layers are those whose compressors run, and an
            // index layer past the candidate has no descriptor for it.
            if (!dsv41_job_compresses(job, s.ordinal - 1u)) {
#else
            if (!indexed) {
#endif
                if (!dsv41_q_b_x_in(dsv41_job_wave(job, s.layer, dsv41_team_wave(job)))) {
                    return false;
                }
                dsv41_merges_done(job);
                return true;
            }
            if (!dsv41_step_scan(job, s.w.coord, index, s.layer, s.ordinal - 1u, s.step, s.polling, stamps[0])) {
                return false;
            }
            stamps[1] = wall_clock();
            dsv41_scan_debug(s.w.coord);
            dsv41_merges_done(job);
            dsv41_keys_written[0] = 0u;
            dsv41_keys_written[1] = 0u;
            s.step = DSV41_SCAN_COMPRESS_STEP;
        }
        if (s.step == DSV41_SCAN_COMPRESS_STEP) {
            if (!dsv41_scan_compress(job, s.w.coord, s.layer, s.ordinal - 1u)) {
                return false;
            }
            s.step = DSV41_SCAN_KEYS_STEP;
        }
        return dsv41_scan_keys(s.layer);
    }
#if TT_DSV41_LOWLAT
    const bool row_role =
        role == TT_DSV41_SHARED_ATTEND || role == TT_DSV41_SHARED_UNIT || role == TT_DSV41_SHARED_LATE_UNIT;
    if (row_role && dsv41_job_attends(job) == 0u) {
#else
    if ((role == TT_DSV41_SHARED_ATTEND || role == TT_DSV41_SHARED_UNIT || role == TT_DSV41_SHARED_LATE_UNIT) &&
        dsv41_wave_pair(dsv41_job_shape, dsv41_unit_row(job, role, index) / dsv41_job_shape.wave_rows) !=
            dsv41_window_pair) {
#endif
        return true;
    }
#if TT_DSV41_LOWLAT
    if (row_role && dsv41_wave_pair(dsv41_job_shape, dsv41_job_attend_home(job, dsv41_unit_row(role, index)).chip_row /
                                                         dsv41_job_shape.wave_rows) != dsv41_window_pair) {
        return true;
    }
#endif
#if defined(TT_FW_PREFILL)
    // Under the prefill image a chain's rows attend on their run's home chip (dsv41_prefill_map.h): a member's
    // attention row or unit only counts its merges done, as the chip's part casters wait for them, and fails
    // without its launch's chain line.
    if (role == TT_DSV41_SHARED_ATTEND || role == TT_DSV41_SHARED_UNIT || role == TT_DSV41_SHARED_LATE_UNIT) {
        if (!pf_launch_runs(((const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR)->nonce, job.nonce,
                            job.step_ends)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return true;
        }
        if (!sent) {
            return false;
        }
        dsv41_merges_done(job);
        return true;
    }
#endif
    if (role == TT_DSV41_SHARED_ATTEND) {
#if TT_DSV41_LOWLAT
        const bool late = dsv41_late_row(index);
        if (s.step != 0u && indexed && dsv41_job_heads()) {
            dsv41_top_units(
                job, index, s.layer, late,
                dsv41_layer_compresses(job.index_layers[0], job.index_layers[1], job.candidate_layer, s.ordinal - 1u));
        }
        const bool heads = dsv41_job_heads();
#else
        const bool late = dsv41_late_row(job, index);
#endif
        if (s.step == 0u) {
#if TT_DSV41_LOWLAT
            if (!sent || !(heads ? dsv41_rows_in(job, s) : dsv41_row_free(job, late, s.layer, s.ordinal))) {
#else
            if (!sent || !dsv41_row_free(job, late, s.layer, s.ordinal)) {
#endif
                return false;
            }
#if TT_DSV41_LOWLAT
            if (!heads && !dsv41_attend_reads(job, s.w.coord, index, s.ordinal)) {
#else
            if (!dsv41_row_in(job, s.w.coord, index, s.ordinal - 1u)) {
#endif
                ep32_fail(TT_EP32_ERROR_JOB);
#if !TT_DSV41_LOWLAT
                return true;
#endif
            }
#if TT_DSV41_LOWLAT
            if (dsv41_job_failed()) {
#else
            dsv41_window_in(job, s.ordinal - 1u);
            if (!dsv41_append_lines(job, s.ordinal - 1u)) {
                ep32_fail(TT_EP32_ERROR_JOB);
#endif
                return true;
            }
#if !TT_DSV41_LOWLAT
            dsv41_append_reads(job, s.w.coord, s.ordinal - 1u);
            dsv41_row_unit_in(0u, dsv41_entry_positions(0u));
#endif
            s.step = 1u;
        }
        if (s.step == 1u) {
#if TT_DSV41_LOWLAT
            if (!dsv41_attended(index, s.layer)) {
#else
            if (!dsv41_attended(job, index, s.layer)) {
#endif
                return false;
            }
            stamps[0] = wall_clock();
#if TT_DSV41_LOWLAT
            if (!dsv41_job_heads()) {
                dsv41_q_reorder(dsv41_attend_q(0u), TT_DSV41_UNIT_Q_ADDR);
            }
#else
            dsv41_q_reorder(dsv41_attend_q(0u), TT_DSV41_UNIT_Q_ADDR);
#endif
            dsv41_unit_q_out(job, index, s.layer);
            if (!dsv41_append_out(index, s.layer)) {
                ep32_fail(TT_EP32_ERROR_PIECE);
                return true;
            }
            dsv41_run_pull_begin();
            s.step = 2u;
        }
        if (s.step == 2u) {
            if (!dsv41_append_keys(index, s.layer)) {
                return false;
            }
#if TT_DSV41_LOWLAT
            dsv41_turn_out(job, index, s.ordinal - 1u, s.layer);
            s.step = DSV41_TURN_STEP;
        }
        if (s.step == DSV41_TURN_STEP) {
            if (!dsv41_turn_in(job, s.ordinal - 1u, s.layer)) {
                return false;
            }
            dsv41_row_unit(job, s.w.coord, index, 0u, dsv41_member_q(), dsv41_row_flag(late));
#else
            dsv41_row_unit(job, s.w.coord, index, 0u, TT_DSV41_UNIT_Q_ADDR, dsv41_row_flag(late));
#endif
            dsv41_unit_done(dsv41_row_flag(late), 0u, late);
            dsv41_append_earlier();
            s.step = 3u;
        }
        if (!dsv41_row_pulls(job, s.w.coord, 0u, dsv41_row_flag(late), late, s.ordinal)) {
            return false;
        }
        dsv41_row_merges(job, s.w.coord, index, 0u, dsv41_row_flag(late));
        dsv41_merges_out(job, index, 0u, s.layer);
        dsv41_merges_done(job);
        stamps[1] = wall_clock();
        dsv41_append_window();
        return true;
    }
    if (role == TT_DSV41_SHARED_UNIT || role == TT_DSV41_SHARED_LATE_UNIT) {
        const bool late = role == TT_DSV41_SHARED_LATE_UNIT;
#if TT_DSV41_LOWLAT
        const uint32_t row = dsv41_unit_row(role, index);
        const uint32_t unit = index % (dsv41_job_row_members() - 1u) + 1u;
        // By heads the row's attention member merges alone (dsv41_unit_done_base): a unit ends at once on a window
        // layer or without keys. With keys it makes its partial, which lies in the ring's run 0, the member's next
        // job's: the job ends once the row's member has pulled it.
        if (dsv41_job_heads()) {
            if (s.step == 0u) {
                if (!sent) {
                    return false;
                }
                if (dsv41_layer_window(job, s.ordinal - 1u)) {
                    dsv41_merges_done(job);
                    return true;
                }
                if (!dsv41_rows_in(job, s)) {
                    return false;
                }
                if (dsv41_job_failed()) {
                    return true;
                }
                dsv41_made_begin();
                s.step = 1u;
            }
            if (s.step == 1u) {
                if (!dsv41_row_keys_in &&
                    !dsv41_row_selections_in(job, s.w.coord, row, unit, late, s.layer, s.ordinal, indexed)) {
                    return false;
                }
                dsv41_row_keys_in = true;
                if (!dsv41_row_unit_keys(unit)) {
                    dsv41_merges_done(job);
                    return true;
                }
                s.step = 2u;
            }
            if (s.step == 2u) {
                if (!dsv41_unit_q_in(late, s.layer)) {
                    return false;
                }
                stamps[0] = wall_clock();
                dsv41_unit_pulled_base = dsv41_round_count(TT_DSV41_MOE_COUNT_PULLED, late);
                dsv41_row_unit(job, s.w.coord, row, unit, TT_DSV41_UNIT_Q_ADDR, dsv41_row_flag(late));
                dsv41_unit_done(dsv41_row_flag(late), unit, late);
                s.step = 3u;
            }
            if (dsv41_round_count(TT_DSV41_MOE_COUNT_PULLED, late) == dsv41_unit_pulled_base) {
                return false;
            }
            dsv41_merges_done(job);
            stamps[1] = wall_clock();
            return true;
        }
#else
        const uint32_t row = dsv41_unit_row(job, role, index);
        const uint32_t unit = index % (TT_DSV41_ROW_UNITS - 1u) + 1u;
#endif
        if (s.step == 0u) {
            if (!sent || !dsv41_row_free(job, late, s.layer, s.ordinal)) {
                return false;
            }
            if (!dsv41_row_in(job, s.w.coord, row, s.ordinal - 1u)) {
                ep32_fail(TT_EP32_ERROR_JOB);
                return true;
            }
            dsv41_made_begin();
            s.step = 1u;
        }
        if (s.step == 1u) {
            if (!dsv41_row_selections_in(job, s.w.coord, row, unit, late, s.layer, s.ordinal, indexed)) {
                return false;
            }
            s.step = 2u;
        }
        if (s.step == 2u) {
            if (!dsv41_unit_q_in(late, s.layer)) {
                return false;
            }
            stamps[0] = wall_clock();
            dsv41_row_unit(job, s.w.coord, row, unit, late ? dsv41_attend_q(0u) : TT_DSV41_UNIT_Q_ADDR,
                           dsv41_row_flag(late));
            dsv41_unit_done(dsv41_row_flag(late), unit, late);
            s.step = 3u;
        }
        if (!dsv41_row_pulls(job, s.w.coord, unit, dsv41_row_flag(late), late, s.ordinal)) {
            return false;
        }
        dsv41_row_merges(job, s.w.coord, row, unit, dsv41_row_flag(late));
        dsv41_merges_out(job, row, unit, s.layer);
        dsv41_merges_done(job);
        stamps[1] = wall_clock();
        return true;
    }
    if (role == TT_DSV41_SHARED_HOLDER || role == TT_DSV41_SHARED_ATTN_HOLDER) {
        // The shared expert's of its span of the pair, the attention's of its slot's wave of the pair. An FFN holder
        // of a pair before the layer's last tells its router tile, whose next relay takes the spans.
        const bool attn = role == TT_DSV41_SHARED_ATTN_HOLDER;
        const uint32_t q = index % TT_DSV41_BLOCK_CHIPS, span = index / TT_DSV41_BLOCK_CHIPS,
                       wave = dsv41_job_wave(job, s.layer, attn ? dsv41_slot_wave(span) : dsv41_window_span_wave(span));
        const uint32_t done = attn ? TT_DSV41_ROUTER_ATTN_WAVE_ADDR : TT_DSV41_ROUTER_SPANS_DONE_ADDR;
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[q]); }, done, TT_DSV41_MOE_SHARED_STAGE_ADDR,
                DSV41_SHARED_POLL_ID, wave, s.polling)) {
            return false;
        }
        stamps[0] = wall_clock();
        dsv41_hold(job, role, index,
                   attn ? dsv41_wave_block_rows(dsv41_job_shape) : uint32_t(dsv41_job_shape.span_rows), wave,
                   attn                   ? TT_DSV41_ROUTER_ATTN_PULLED_ADDR
                   : dsv41_window_early() ? TT_DSV41_ROUTER_FFN_PULLED_ADDR
                                          : 0u);
        stamps[1] = wall_clock();
        return true;
    }
    if (role == TT_DSV41_SHARED_CAST) {
        const uint32_t h = index / TT_DSV41_BLOCK_CHIPS, q = index % TT_DSV41_BLOCK_CHIPS;
        const uint32_t rows = dsv41_wave_block_rows(dsv41_job_shape),
                       wave = dsv41_job_wave(job, s.layer, dsv41_slot_wave(h));
        const uint32_t bytes = dsv41_shared_x_section_bytes(TT_DSV41_Q_A_CHUNKS, rows / TT_MVMUL_TILE_DIM);
        static_assert(TT_DSV41_Q_A_PIECES <= TT_DSV41_BLOCK_CHIPS);
#if defined(TT_FW_PREFILL)
        if (s.step == PF_CAST_TURN) {
            return pf_cast_turn(job, s, h, q, wave, bytes, stamps[1]);
        }
        // The front credit of the pipelined front: a later slot's casts, the go first, follow the chip's q_b jobs of
        // the slot before, counted at its place's router tile, as one q_b rectangle takes a layer's fronts in turn.
        // Its step is free for it: the q_a ring is under no q_b x here.
        if (pf_job_fronts && h != 0u && s.step == 0u) {
            const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
            if (!dsv41_words_ready(
                    1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[own]); },
                    TT_DSV41_ROUTER_Q_B_DONE_ADDR + (h - 1u) * 16u, TT_DSV41_MOE_SHARED_STAGE_ADDR,
                    DSV41_SHARED_POLL_ID, TT_DSV41_Q_B_ROLE_JOBS * dsv41_window_slot_waves(job, s.ordinal, h - 1u),
                    s.polling)) {
                return false;
            }
            s.step = 1u;
        }
#endif
        if (!s.freed) {
            const uint32_t tiles = *((const volatile uint32_t *)TT_DSV41_MOE_Q_B_RECTS_ADDR + 2u * h + 1u);
            if (!dsv41_words_ready(
                    1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[0]); },
                    TT_DSV41_ROUTER_READY_ADDR + h * 16u, TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID,
                    tiles * (dsv41_passes_before(job) + s.ordinal), s.polling)) {
                return false;
            }
            if (q == 0u) {
                dsv41_shared_cast(h, TT_DSV41_MOE_Q_B_GO_ADDR, 0u, 0u, TT_DSV41_MOE_Q_B_GO_ADDR, wave);
            }
            s.freed = true;
        }
        // At one slot the q_a ring lies under the q_b x (TT_DSV41_Q_A_HALF_SLOTS): its place's q_a out first, step 1.
        if (s.step == 0u && dsv41_job_shape.slots == 1u) {
            const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
            if (!dsv41_words_ready(
                    1u, TT_DSV41_Q_A_PIECES, [&](uint32_t) { return uint32_t(job.router_coord[own]); },
                    TT_DSV41_ROUTER_Q_A_FLAGS_ADDR + h * TT_DSV41_Q_A_PIECES * 16u, TT_DSV41_MOE_SHARED_STAGE_ADDR,
                    DSV41_SHARED_POLL_ID, wave, s.polling)) {
                return false;
            }
            s.step = 1u;
        }
        if (!dsv41_words_ready(
                1u, TT_DSV41_Q_A_PIECES, [&](uint32_t) { return uint32_t(job.router_coord[q]); },
                TT_DSV41_ROUTER_Q_A_FLAGS_ADDR + h * TT_DSV41_Q_A_PIECES * 16u, TT_DSV41_MOE_SHARED_STAGE_ADDR,
                DSV41_SHARED_POLL_ID, wave, s.polling)) {
            return false;
        }
        stamps[0] = wall_clock();
#if defined(TT_FW_PREFILL)
        pf_cast_read(job.router_coord[q], TT_DSV41_ROUTER_Q_A_ADDR + h * TT_DSV41_ROUTER_Q_A_BYTES, bytes);
        s.step = PF_CAST_TURN;
        return pf_cast_turn(job, s, h, q, wave, bytes, stamps[1]);
#else
        mvmul_read_strip(DramRef{job.router_coord[q], 0u}, TT_DSV41_ROUTER_Q_A_ADDR + h * TT_DSV41_ROUTER_Q_A_BYTES,
                         bytes, TT_DSV41_MOE_CAST_X_ADDR, DSV41_SHARED_X_ID);
        while (!noc_done_id(DSV41_SHARED_X_ID)) {
        }
        dsv41_shared_cast(h, dsv41_q_b_x(q), TT_DSV41_MOE_CAST_X_ADDR, bytes, TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + q * 16u,
                          wave);
        stamps[1] = wall_clock();
        return true;
#endif
    }
    if (role == TT_DSV41_SHARED_WKV) {
        return dsv41_wkv_run(job, s, index);
    }
    if (dsv41_parts(role)) {
        return dsv41_part_run(job, s, role, index);
    }
    if (role == TT_DSV41_SHARED_Q_B && s.w.ahead == 0u) {
        if (tt_nonce_before(poll_word(TT_DSV41_MOE_Q_B_GO_ADDR), dsv41_job_wave(job, s.layer, dsv41_team_wave(job)))) {
            return false;
        }
        s.w.ahead = s.w.slots;
        if (!skipped) {
            dsv41_q_b_rope_ahead(job, s.w.coord, s.ordinal - 1u);
        }
    }
    if (role == TT_DSV41_SHARED_Q_B) {
        if (!dsv41_q_b_x_in(dsv41_job_wave(job, s.layer, dsv41_team_wave(job)))) {
            return false;
        }
        if (skipped) {
            dsv41_q_b_count(job, index / TT_DSV41_Q_B_ROLE_JOBS);
            return true;
        }
        stamps[0] = wall_clock();
        dsv41_shared_q_b(job, index, s.at - dsv41_job_of(job, TT_DSV41_SHARED_Q_B), s.w, s.layer);
        stamps[1] = wall_clock();
        return true;
    }
    if (role == TT_DSV41_SHARED_QKV && skipped) {
        return true;
    }
    if (role == TT_DSV41_SHARED_QKV && s.w.ahead < s.w.slots) {
        const uint32_t tiles = *((const volatile uint32_t *)TT_DSV41_MOE_Q_B_RECTS_ADDR + 1u);
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[0]); }, TT_DSV41_ROUTER_READY_ADDR,
                TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID, tiles * (dsv41_passes_before(job) + s.ordinal),
                s.polling)) {
            return false;
        }
        s.w.ahead = s.w.slots;
    }
    const uint32_t holders = role == TT_DSV41_SHARED_QKV ? TT_DSV41_QKV_JOBS : TT_DSV41_SHARED_GATE_UP_JOBS;
    const uint32_t span = index / holders;
    const volatile uint16_t *coords = dsv41_holders(role, span);
    if (!dsv41_words_ready(
            TT_DSV41_BLOCK_CHIPS, 1u, [&](uint32_t q) { return uint32_t(coords[q]); },
            dsv41_shared_word(role == TT_DSV41_SHARED_QKV ? TT_DSV41_SHARED_ATTN_HOLDER : TT_DSV41_SHARED_HOLDER),
            TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID,
            dsv41_job_wave(job, s.layer,
                           role == TT_DSV41_SHARED_QKV ? dsv41_slot_wave(span) : dsv41_window_span_wave(span)),
            s.polling)) {
        return false;
    }
    stamps[0] = wall_clock();
    if (role == TT_DSV41_SHARED_GATE_UP) {
        dsv41_shared_gate_up(job, index, s.w, s.layer);
        // The last pair's hidden goes on once the member's next rows are in (dsv41_moe); an earlier pair's now.
#if TT_DSV41_LOWLAT
        // An unrouted launch's too: no dispatch is on the links.
        if (dsv41_window_early() || dsv41_levers(job)) {
#else
        if (dsv41_window_early()) {
#endif
            dsv41_shared_send(job, s.layer);
        }
    } else {
        dsv41_shared_qkv(job, index, s.w, s.layer, s.ordinal - 1u, indexed);
    }
    stamps[1] = wall_clock();
    return true;
}
// The weight bytes of the member's jobs before job `at` in pass l: each job's lie after the jobs' before it, a
// member's q_b jobs' as one stream.
static uint32_t dsv41_jobs_weights(const volatile TtDsv41MoeJob &job, uint32_t l, uint32_t at) {
    uint32_t bytes = 0;
    for (uint32_t e = 0; e < at; ++e) {
        if (job.shared_roles[e] == TT_DSV41_SHARED_Q_B && job.shared_roles[e + 1u] == TT_DSV41_SHARED_Q_B) {
            continue;
        }
        const Dsv41SharedReads w = dsv41_job_reads(job, e, l, 0u, 0u);
        bytes += w.sections * w.bytes;
    }
    return bytes;
}

// The address of the weights of the member's job 0 of the window's pass, from its job `at`'s reads.
static uint32_t dsv41_window_weights(const volatile TtDsv41MoeJob &job, const Dsv41SharedWindow &s) {
    return s.w.src - dsv41_jobs_weights(job, s.ordinal - 1u, s.at);
}

// Whether a role's jobs take a layer's pairs in turn: the chain's, from x_attn's holders to wo_b, and the shared
// expert's behind them. A wkv run follows the layer's last pair's chain.
static bool dsv41_pair_role(uint32_t role) {
    return role != TT_DSV41_SHARED_NONE && role != TT_DSV41_SHARED_WKV;
}
static_assert(TT_DSV41_SHARED_ATTN_HOLDER < TT_DSV41_SHARED_WKV && TT_DSV41_SHARED_WO_B < TT_DSV41_SHARED_WKV &&
              TT_DSV41_SHARED_WKV < TT_DSV41_SHARED_HOLDER && TT_DSV41_SHARED_HOLDER < TT_DSV41_SHARED_GATE_UP &&
              TT_DSV41_SHARED_GATE_UP < TT_DSV41_SHARED_DOWN);

#if defined(TT_FW_PREFILL)
// Whether, under the pipelined front, a job of role `role` ran in the window's first round and has no run in the
// pair the window is on (dsv41_fronts_pair_role).
static bool pf_front_ran(uint32_t role) {
    return pf_job_fronts && !dsv41_fronts_pair_role(role, dsv41_window_pair);
}
#endif

// The member's first job from `e` on that runs in the pair its window is on, TT_DSV41_MEMBER_JOBS for none: every job
// in the layer's last pair, the pairs' (dsv41_pair_role) before it; under the prefill image's pipelined front but
// those that ran in the first round (pf_front_ran).
static uint32_t dsv41_pair_job(const volatile TtDsv41MoeJob &job, uint32_t e) {
    while (e < TT_DSV41_MEMBER_JOBS && job.shared_roles[e] != TT_DSV41_SHARED_NONE &&
           ((dsv41_window_early() && !dsv41_pair_role(job.shared_roles[e]))
#if defined(TT_FW_PREFILL)
            || pf_front_ran(job.shared_roles[e])
#endif
                )) {
        ++e;
    }
    return e < TT_DSV41_MEMBER_JOBS && job.shared_roles[e] != TT_DSV41_SHARED_NONE ? e : TT_DSV41_MEMBER_JOBS;
}

// The member's first job of the pair its window is on, the window moved on past the pairs it has no job in;
// TT_DSV41_MEMBER_JOBS for a member with no job.
static uint32_t dsv41_window_first(const volatile TtDsv41MoeJob &job) {
    uint32_t e = dsv41_pair_job(job, 0u);
    while (e == TT_DSV41_MEMBER_JOBS && dsv41_window_early()) {
        ++dsv41_window_pair;
        e = dsv41_pair_job(job, 0u);
    }
    return e;
}

// The window's jobs in turn, a pair at a time (pairs in time): after the pair's last job the window goes back to
// its first with the layer's next pair, the weights read again from the first job's. The last pair's down job ends
// the window: it runs in the pass.
static void dsv41_shared_window(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, ByteRing &r, bool wait) {
    while (!s.done) {
#if TT_DSV41_LOWLAT
        if (dsv41_job_heads()) {
            (void)dsv41_rows_in(job, s);
        }
#endif
        dsv41_shared_reads(s.w);
        if (dsv41_shared_run(job, s, r)) {
            const uint32_t role = job.shared_roles[s.at], l = s.ordinal - 1u, after = dsv41_pair_job(job, s.at + 1u);
            const bool ends = after == TT_DSV41_MEMBER_JOBS;
            const bool again = ends && dsv41_window_early();
            s.done = !again && (role == TT_DSV41_SHARED_DOWN || ends);
            if (!s.done) {
                uint32_t next = after;
                if (again) {
                    const uint32_t first = dsv41_window_weights(job, s);
                    ++dsv41_window_pair;
                    next = dsv41_window_first(job);
#if defined(TT_FW_PREFILL)
                    // Under the pipelined front a member whose jobs all ran in the first round (a repacker) has none
                    // in a later pair: its window ends, on the layer's last pair as any other's.
                    if (next == TT_DSV41_MEMBER_JOBS) {
                        s.done = true;
                        return;
                    }
#endif
                    s.w = dsv41_job_reads(job, next, l, s.w.coord, first + dsv41_jobs_weights(job, l, next));
                } else if (role != TT_DSV41_SHARED_Q_B || job.shared_roles[next] != role) {
                    const uint32_t src = next == s.at + 1u
                                             ? s.w.src + s.w.sections * s.w.bytes
                                             : dsv41_window_weights(job, s) + dsv41_jobs_weights(job, l, next);
                    s.w = dsv41_job_reads(job, next, l, s.w.coord, src);
                }
                s.freed = false;
                s.all_o = false;
                s.merged = false;
#if TT_DSV41_LOWLAT
                s.made = false;
#endif
                s.wo_a_waves = 0u;
                s.step = 0u;
                s.at = next;
                s.polling = false;
            }
        }
#if defined(TT_FW_PREFILL)
        // Under W + N a window forced ahead of the member's units ends at its first back job, or at a repack, whose
        // member takes no unit: they follow the units (dsv41_moe).
        if (pf_back_held && !s.done &&
            (job.shared_roles[s.at] == TT_DSV41_SHARED_REPACK || !dsv41_front_role(job.shared_roles[s.at]))) {
            return;
        }
#endif
        if (!wait) {
            return;
        }
    }
}

// A gate/up member's hidden piece of the router tiles' layer `layer`, of the pair its window is on, under
// its span's wave's nonce. The layer's last pair's is sent once the member's next rows are in: past the layer's
// dispatch on the links, which it slowed by 10-15 us at C1024 sent at once.
static void dsv41_shared_send(const volatile TtDsv41MoeJob &job, uint32_t layer) {
    const uint32_t e = dsv41_job_of(job, TT_DSV41_SHARED_GATE_UP);
    if (e == TT_DSV41_MEMBER_JOBS) {
        return;
    }
    const uint32_t index = job.shared_indices[e];
    dsv41_send_chunks(job, index,
                      dsv41_job_wave(job, layer, dsv41_window_span_wave(index / TT_DSV41_SHARED_GATE_UP_JOBS)),
                      TT_DSV41_PIECE_HIDDEN, index, TT_DSV41_MOE_SHARED_HIDDEN_ADDR,
                      dsv41_job_hidden_bytes(dsv41_job_shape.span_rows), 1u, 1u);
}

// The window of the router tiles' layer `layer`, its weights the member's layer `l` (pass_stride apart from the first
// at addr; none for no job), stamped as pass l's.
static Dsv41SharedWindow dsv41_shared_window_of(const volatile TtDsv41MoeJob &job, const ByteRing &r, uint32_t l,
                                                uint32_t layer) {
    dsv41_window_pair = 0u;
    const uint32_t first = dsv41_window_first(job), at = first == TT_DSV41_MEMBER_JOBS ? 0u : first;
    return {dsv41_job_reads(job, at, l, r.coord,
                            r.addr + dsv41_pass_slot(r.slot, dsv41_pass_layer(l), r.pass_stride) * r.pass_stride +
                                dsv41_jobs_weights(job, l, at)),
            layer,
            at,
            l + 1u,
            0u,
            false,
            false,
            first == TT_DSV41_MEMBER_JOBS,
            false,
            false,
#if TT_DSV41_LOWLAT
            false,
#endif
            0u,
            (volatile uint32_t *)TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                2u * TT_DSV41_MEMBER_JOBS * (l % TT_DSV41_MOE_PROFILE_PASSES)};
}

// Pass `pass`'s words of the member's timeline (TT_DSV41_MOE_TIMELINE_ADDR).
static volatile uint32_t *dsv41_timeline(uint32_t pass) {
    return (volatile uint32_t *)TT_DSV41_MOE_TIMELINE_ADDR + 4u * (pass % TT_DSV41_MOE_PROFILE_PASSES);
}

// Slot s's tail in the pass's landed rows at `rows`.
static uint32_t dsv41_slot_tail(uint32_t rows, uint32_t s) {
    return rows + s * TT_DSV41_MOE_SLOT_BYTES + TT_DSV41_MOE_SLOT_TAIL;
}

// The member's base b, out of its table's volatile L1.
static TtDsv41Base dsv41_base_of(const volatile TtDsv41Bases &bases, uint32_t b) {
    const volatile TtDsv41Base &base = bases.base[b];
    return {base.lane, {base.endpoint[0], base.endpoint[1]}, 0u, base.addr, base.stride};
}

// The member's base a line's expert `named` names (TtDsv41Bases); one the member does not hold fails
// TT_EP32_ERROR_JOB and reads as the base read ahead.
static TtDsv41Base dsv41_named_base(const ByteRing &r, uint32_t named) {
    const volatile TtDsv41Bases &bases = *(const volatile TtDsv41Bases *)TT_DSV41_MOE_BASES_ADDR;
    if (named >= bases.count) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return r.ahead;
    }
    return dsv41_base_of(bases, named);
}

// Slot s of a team's landed rows.
constexpr uint32_t dsv41_slot_addr(uint32_t s) {
    return TT_DSV41_MOE_ROWS_ADDR + s * TT_DSV41_MOE_SLOT_BYTES;
}

// A member's reads of its unit's parked rows and of its home unit's early rows, on NoC 0 under their own transaction
// (dsv41_pull_as).
#define DSV41_PARK_READ_ID 8u
static void dsv41_pull_as(uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t id);

// The layer `nonce`'s `rows` rows from row `first` of the chip's expert `expert`'s park, each with its tail into its
// slot of the member, all in flight at once. A slot's tail is cleared first (a later unit's slots hold the unit
// before's, the same layer's): the row's own lands last. The park is the caller's: its row r on the endpoint
// Coord(expert, r), at Dram(nonce, expert, r) there.
template<auto Coord, auto Dram>
static void dsv41_read_parked(uint32_t nonce, uint32_t expert, uint32_t first, uint32_t rows) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t t = 0; t < rows; ++t) {
        store_settled(dsv41_slot_addr(t) + TT_DSV41_ROW_BYTES, 0u);
        dsv41_pull_as(local, Coord(expert, first + t), Dram(nonce, expert, first + t), dsv41_slot_addr(t),
                      TT_DSV41_SLOT_BYTES, DSV41_PARK_READ_ID);
    }
}

#if defined(TT_FW_PREFILL)
// The prefill image's line of a team's next unit, by expert (dsv41_prefill_fw.cpp), where decode's is dsv41_wait_rows.
template<typename Idle>
static uint32_t pf_wait_rows(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass, uint32_t nonce,
                             uint32_t unit, bool first, uint32_t &seq, TtDsv41DealLine &line, Idle idle);
// Its plan of the ring's unit after that line's, where decode's is dsv41_plan_next.
static void pf_plan_next(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass, uint32_t unit,
                         const TtDsv41DealLine &line);
// Its stamps of a turn (TtDsv41PfUnitStamp): the team's token flags in, and at the end of a turn of layer `pass`.
static void pf_stamp_tokens();
static void pf_stamp_turn(const ByteRing &r, uint32_t pass);
#endif

// The team's `rows` home rows of the layer `nonce` once each is on its way into its slot: cast there by its caster, or
// early (TT_DSV41_MOE_SLOT_COUNT_ADDR), its early word up, and then read from the home park into the slot by the
// member, its tail last. A claim's index is one row's, so a slot with both a cast and an early word fails
// TT_EP32_ERROR_JOB; so does an early word of the layer's parity that holds a later layer's nonce, which no claim
// writes while a member still waits here.
static void dsv41_take_home_rows(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t nonce, uint32_t rows) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t t = 0; t < rows; ++t) {
        bool cast = false, early = false;
        while (!cast && !early) {
            byte_ring_pump(r);
            FENCE();
            cast = !tt_nonce_before(PHYS_RD32(dsv41_slot_tail(job.rows_addr, t)), nonce);
            const uint32_t word = PHYS_RD32(dsv41_early_addr(nonce, t));
            if (tt_nonce_before(nonce, word)) {
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            early = word == nonce;
        }
        if ((cast && early) || (early && job.rows_addr != TT_DSV41_MOE_ROWS_ADDR)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        if (early) {
            store_settled(TT_DSV41_MOE_EARLY_TAKEN_ADDR, poll_word(TT_DSV41_MOE_EARLY_TAKEN_ADDR) + 1u);
            dsv41_pull_as(local, dsv41_park_coord(job.team, t), dsv41_home_park_row_dram(nonce, job.team, t),
                          dsv41_slot_addr(t), TT_DSV41_SLOT_BYTES, DSV41_PARK_READ_ID);
        }
    }
}

// The ring's unit after `unit`, a unit of layer `pass` whose line is `line`: the team's next unit of the layer, from
// the base of the expert the line names, else the next layer's first, read ahead; past the launch's last layer the
// units' strips end. The next layer's are held in a quiet lay (TT_DSV41_STREAM_HOLD), until the team's next rows are
// in and pace its ring.
static void dsv41_plan_next(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass, uint32_t unit,
                            const TtDsv41DealLine &line) {
#if !defined(TT_FW_PREFILL)
    r.held = false;
#endif
    if (line.flags & TT_DSV41_LINE_NEXT) {
        byte_ring_plan(r, unit + 1u, pass, dsv41_named_base(r, line.next));
        return;
    }
    byte_ring_plan(r, unit + 1u, pass + 1u, r.ahead);
    if (pass + 1u == job.passes) {
        r.count = (unit + 1u) * r.per_pass;
    }
#if !defined(TT_FW_PREFILL)
    r.held = r.quiet && pass + 1u != job.passes;
#endif
}

// The team's line of its sequence's place `seq` once it is in (TtDsv41DealLine), out of the lines' L1, running `idle`
// while it waits; `seq` moves past it, and past the places its layer's last line passes over.
template<typename Idle>
static TtDsv41DealLine dsv41_take_line(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t &seq, Idle idle) {
    static_assert(sizeof(TtDsv41DealLine) == TT_EP32_FLAG_STRIDE);
    const uint32_t at = dsv41_line_addr(job.lines_addr, seq, job.team);
    byte_ring_wait_flags_idle(r, at, 1u, tt_nonce_add(job.nonce, seq), idle);
    TtDsv41DealLine line;
    copy_words(&line, (const volatile TtDsv41DealLine *)at, sizeof(line));
    seq += 1u + (line.flags & TT_DSV41_LINE_LAST ? line.skip : 0u);
    return line;
}

// The rows of the team's next unit of layer `pass` once landed, and its line in `line`; `nonce` the layer's, `unit`
// the team's units since the launch (TtDsv41MoeJob), `first` for its first of the layer, `seq` its sequence. The
// layer's first line is waited for running `idle` and gives the layer's pace; a line without a row that is not the
// layer's last is the plan of a first unit whose rows are parked: the ring starts over from its expert's base and the
// unit's own line follows. A home unit's rows land in the slots by claim. A parked unit's are whole in the park once
// its line is in: the member reads them from there (dsv41_read_parked), a later unit's once the unit before is sent:
// its NCRISC reads the slots' tails until then. A team whose first line says so has its member 0 then store the
// layer's slot count closed (TT_DSV41_MOE_SLOT_COUNT_ADDR): every claim of this layer has its row in, and the count
// is the layer's two on.
template<typename Idle>
static uint32_t dsv41_wait_rows(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass, uint32_t nonce,
                                uint32_t unit, bool first, uint32_t &seq, TtDsv41DealLine &line, Idle idle) {
    constexpr uint32_t slots = TT_DSV41_MOE_SLOTS;
    // A line after its layer's first is the parked unit the line before named.
    TtDsv41DealLine before = line;
    const auto follows = [&] {
        return (before.flags & TT_DSV41_LINE_NEXT) && line.expert == before.next && line.unit && line.rows;
    };
    line = first ? dsv41_take_line(job, r, seq, idle) : dsv41_take_line(job, r, seq, [] {});
    const bool closes = first && (line.flags & TT_DSV41_LINE_CLEARS) && job.member == 0u && job.forward;
    if (first) {
        dsv41_timeline(pass)[0] = wall_clock();
        byte_ring_busy(r, line.busy, line.units);
        byte_ring_rebase(r, unit, dsv41_named_base(r, line.expert));
    }
    const bool plan = first && line.rows == 0u && !(line.flags & TT_DSV41_LINE_LAST);
    if (plan) {
        before = line;
        line = dsv41_take_line(job, r, seq, [] {});
    }
    const uint32_t rows = line.rows, parked = line.unit, expert = line.expert;
    if (!dsv41_unit_parks(parked, rows, slots, TT_DSV41_MOE_HOME_ROWS, TT_DSV41_PARK_ROWS) ||
        ((plan || !first) && !follows())) {
        ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
        return slots;
    }
    if (parked && job.rows_addr != TT_DSV41_MOE_ROWS_ADDR) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return slots;
    }
    if (parked) {
        if (!first) {
            byte_ring_wait_flags(r, TT_DSV41_MOE_UNIT_SENT_ADDR, 1u, tt_nonce_add(job.nonce, unit - 1u));
        }
        dsv41_read_parked<dsv41_park_coord, dsv41_park_row_dram>(nonce, expert, (parked - 1u) * slots, rows);
    } else {
        dsv41_take_home_rows(job, r, nonce, rows);
    }
    for (uint32_t t = 0; t < rows; ++t) {
        byte_ring_wait_flags(r, dsv41_slot_tail(job.rows_addr, t), 1u, nonce);
    }
    if (closes) {
        // Once it reads open: both gatherers' halves of this layer's opening are off it.
        const uint32_t count = dsv41_slot_count_addr(nonce);
        while (dsv41_claim_closed(poll_word(count))) {
            byte_ring_pump(r);
        }
        store_settled(count, TT_DSV41_COUNT_CLOSED);
    }
    return rows;
}

// The scales of the first `tokens` landed rows (TtDsv41SlotTail), as bits.
static void dsv41_slot_scales(uint32_t rows, uint32_t tokens, uint32_t *scales) {
    for (uint32_t t = 0; t < tokens; ++t) {
        scales[t] = std::bit_cast<uint32_t>(((const volatile TtDsv41SlotTail *)dsv41_slot_tail(rows, t))->scale);
    }
}

// Unit u's gate strip (`up` false) or up strip at `stage` against the pass's token blocks; the up strip then leaves the
// unit's SwiGLU (its tokens' scales `scales`) in its chunk of each block of the hidden layer, and the matmul set up
// for the next strip.
template<typename Between>
static void dsv41_unit(const Dsv41Moe &m, uint32_t stage, uint32_t u, bool up, uint32_t blocks, const uint32_t *scales,
                       Between between) {
    constexpr uint32_t tile = TT_DSV41_TILE_BYTES, gate_z = 0u, up_z = TT_DSV41_MOE_MAX_BLOCKS;
    for (uint32_t b = 0; b < blocks; ++b) {
        matmul_block<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS_BFP8, DataFormat::BF16>(
            stage, m.tokens + b * TT_DSV41_TOKEN_BLOCK_BYTES, m.gate + ((up ? up_z : gate_z) + b) * tile,
            TT_DSV41_GATE_UP_K_TILES);
    }
    if (!up) {
        return;
    }
    matmul_end();
    for (uint32_t b = 0; b < blocks; ++b) {
        dsv41_swiglu(m.gate, gate_z + b, up_z + b, scales + b * TT_EP32_TOKEN_BLOCK,
                     m.hidden + b * TT_DSV41_HIDDEN_BLOCK_BYTES + (m.first_chunk + u) * tile);
    }
    between();
    if (u + 1u < m.units) {
        matmul_begin<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS_BFP8, DataFormat::BF16, false>(TT_DSV41_GATE_UP_K_TILES);
    } else {
        matmul_begin<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS, DataFormat::BF16, false>(TT_DSV41_DOWN_K_TILES);
    }
}

// Down strip d at `stage` against the hidden layer, token-major (dsv41.h).
static void dsv41_down(const Dsv41Moe &m, uint32_t stage, uint32_t d, uint32_t blocks) {
    const uint32_t token_bytes = m.downs * TT_DSV41_DOWN_TOKEN_BYTES;
    for (uint32_t b = 0; b < blocks; ++b) {
        matmul_block_dst<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS>(stage, m.hidden + b * TT_DSV41_HIDDEN_BLOCK_BYTES,
                                                                 TT_DSV41_DOWN_K_TILES);
        pack_rows_strided(0u, TT_EP32_TOKEN_BLOCK,
                          m.down + b * TT_EP32_TOKEN_BLOCK * token_bytes + d * TT_DSV41_DOWN_TOKEN_BYTES, token_bytes);
    }
}

// The gather's writes, on NoC 1 (the strips' reads on NoC 0 split into packets that hold up the tile's other requests
// there) and its own initiator, apart from the team's broadcasts.
#define DSV41_GATHER_ID 11u
#define DSV41_GATHER_BUF 3u
static_assert(DSV41_GATHER_ID != broadcast_id);
// A gatherer's claims and credit reads, on NoC 1 apart from its writes.
#define DSV41_GATHER_CLAIM_ID 12u
#define DSV41_GATHER_CREDIT_ID 13u

// A claim line awaiting its returned count (an atomic's count can drop before its returned value shows).
#define DSV41_UNCLAIMED 0xFFFFFFFFu

// The count the atomic issued on `noc`'s buffer `buf` under `id` returned to `line` over DSV41_UNCLAIMED. A count not
// in L1 once the id's responses are in is lost (ep32_atomic_returned): TT_EP32_ERROR_ATOMIC_LOST, and DSV41_UNCLAIMED.
// A pump's claim (`pump`) is not: a pump's counts run free for its fabric's whole life and wrap at 2^32, so its count
// may be 0xFFFFFFFF, the sentinel's own value, which the line holds as the count. The
// image holds no room to read the pump's claim word back and tell that count from one lost (a member's image is 60
// bytes under its limit), and no pump count has been lost but at the wrap.
static uint32_t dsv41_claimed(uint32_t noc, uint32_t buf, uint32_t id, uint32_t line, bool pump = false) {
    noc_wait_accepted(noc, buf);
    while (poll_word(line) == DSV41_UNCLAIMED && !noc_idle(noc, id)) {
    }
    if (!ep32_atomic_returned(line, DSV41_UNCLAIMED) && !pump) {
        ep32_fail(TT_EP32_ERROR_ATOMIC_LOST);
    }
    return PHYS_RD32(line);
}

// Whether a landing row whose claim of its team's slots returned the count `claimed` (landing protocol) has a place:
// a slot of the expert's home unit, or past them a row of the expert's park (dsv41_park_dram). A claim past both is
// refused, TT_EP32_ERROR_EXPERT_PAIRS: its row would land over another's.
static bool dsv41_claim_placed(uint32_t claimed) {
    if (claimed < TT_DSV41_MOE_HOME_ROWS + TT_DSV41_PARK_ROWS) {
        return true;
    }
    ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
    return false;
}

// A producer's place in its chip's pumps (TtDsv41Pumps): each pump's next piece to write and the credit last read. Its
// lines: a claim line and a credit line a pump, 32 bytes apart from `lines`, on NoC `noc`.
struct Dsv41Producer {
    uint32_t next[TT_EP32_PUMP_NEXT];
    uint32_t credit[TT_EP32_PUMP_NEXT];
    uint32_t lines, noc, claim_id, credit_id;
};

static Dsv41Producer dsv41_producer(uint32_t lines, uint32_t noc, uint32_t claim_id, uint32_t credit_id) {
    Dsv41Producer p;
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        p.next[q] = 0u;
        p.credit[q] = 0u;
    }
    p.lines = lines;
    p.noc = noc;
    p.claim_id = claim_id;
    p.credit_id = credit_id;
    return p;
}

// A producer's claims and credit reads go out on initiator `Buf`, the atomic one unless it is given. Given its
// pieces' own (a producer on one initiator, Engram's), each claim and credit read leaves that initiator reserved for
// the pieces again (noc_reserve_ordered_unacked_writes).
template<uint32_t Buf> static void dsv41_producer_reserve(const Dsv41Producer &p) {
    if constexpr (Buf != NOC_ATOMIC_BUF) {
        noc_reserve_ordered_unacked_writes(p.noc, Buf, noc_local_coord(p.noc));
    }
}

// Claims count[q] pieces in each pump q, one atomic a pump; each pump's first in p.next once its count returns.
// True: a pump's count is never lost (dsv41_claimed); a caller's check of it stays.
template<uint32_t Buf = NOC_ATOMIC_BUF>
[[nodiscard]] static bool dsv41_claim(const TtDsv41Pumps &pumps, Dsv41Producer &p, const uint32_t *count) {
    const uint32_t local = noc_local_coord(p.noc);
    for (uint32_t q = 0; q < pumps.count; ++q) {
        if (count[q]) {
            store_settled(p.lines + 32u * q, DSV41_UNCLAIMED);
            noc_atomic_add_on(p.noc, Buf, local, pumps.pump[q].coord, TT_PUMP_CLAIM_ADDR, p.lines + 32u * q, count[q],
                              p.claim_id);
        }
    }
    for (uint32_t q = 0; q < pumps.count; ++q) {
        if (!count[q]) {
            continue;
        }
        p.next[q] = dsv41_claimed(p.noc, Buf, p.claim_id, p.lines + 32u * q, true);
    }
    dsv41_producer_reserve<Buf>(p);
    return true;
}

// Whether pump q has a slot for its next piece, reading its credit over the NoC when the last read shows none. A
// credit of 0 is one never read (dsv41_producer) and is read: past the counts' wrap at 2^32 a new producer's first
// pieces stand within a ring of 0, and taken as the credit it would write over pieces the pump has yet to send.
template<uint32_t Buf = NOC_ATOMIC_BUF>
static bool dsv41_room(const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t q) {
    const TtDsv41Pump &pump = pumps.pump[q];
    if (p.credit[q] != 0u && p.next[q] - p.credit[q] < pump.slots) {
        return true;
    }
    volatile uint32_t *line = (volatile uint32_t *)(p.lines + 32u * q + 16u);
    store_settled((uint32_t)&line[1], DSV41_UNCLAIMED);
    // On the producer's buffer, a member's the atomic one: its NCRISC produces while its BRISC and TRISC0 read on
    // NoC 1's read buffer (a reserved read's registers must stay its own).
    noc_read_on(p.noc, Buf, noc_local_coord(p.noc), pump.coord, TT_ETH_CREDIT_ADDR, (uint32_t)line, 16u, p.credit_id);
    while (poll_word((uint32_t)&line[1]) == DSV41_UNCLAIMED) {
    }
    dsv41_producer_reserve<Buf>(p);
    p.credit[q] = line[1] == pumps.xfer_nonce ? line[0] : 0u;
    return p.next[q] - p.credit[q] < pump.slots;
}

// Stages the tail of pump q's next piece at `stage` + 32, its header's 32 bytes before it: of `kind`, on route `route`
// (tt_pump_route), to the chips of `dests`.
static void dsv41_stage_tail(const TtDsv41Pumps &pumps, const Dsv41Producer &p, uint32_t q, uint32_t stage,
                             uint32_t kind, uint32_t route, uint32_t dests) {
    volatile uint32_t *t = (volatile uint32_t *)(stage + 32u);
    const uint32_t tag = tt_pump_piece_tag(pumps.pump[q].tag, p.next[q]);
    t[1] = route;
    t[2] = 0u;
    t[3] = p.next[q];
    t[5] = kind;
    t[6] = dests;
    t[7] = 0u;
    t[0] = tag;
    store_settled((uint32_t)&t[4], tag);
}

// Stages a piece's header and tail at `stage` (TT_DSV41_PIECE_STAGE_BYTES): {nonce, owner, user, rank, experts}
// (TtDsv41PieceHeader) and the tail of pump q's next piece, of `kind`, to the chips of `dests` on the grid's routes.
static void dsv41_stage(const TtDsv41Pumps &pumps, const Dsv41Producer &p, uint32_t q, uint32_t stage, uint32_t kind,
                        uint32_t dests, uint32_t nonce, uint32_t owner, uint32_t user, uint32_t rank,
                        const uint32_t *experts) {
    volatile uint32_t *h = (volatile uint32_t *)stage;
    h[0] = nonce;
    h[1] = owner;
    h[2] = user;
    h[3] = rank;
    for (uint32_t w = 0; w < 4u; ++w) {
        h[4u + w] = experts ? experts[w] : 0u;
    }
    dsv41_stage_tail(pumps, p, q, stage, kind, tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID), dests);
}

// Writes `runs` runs packed in order, run i of run_bytes(i) bytes from src[i], and then the header and tail staged at
// `stage` into pump q's next slot on initiator `buf` (reserved for ordered writes) under `id`, the tail landing last.
template<typename F>
static void dsv41_put_runs(const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t q, const uint32_t *src, uint32_t runs,
                           F run_bytes, uint32_t stage, uint32_t stage_bytes, uint32_t buf, uint32_t id) {
    const TtDsv41Pump &pump = pumps.pump[q];
    const uint32_t slot = pump.ring + p.next[q] % pump.slots * TT_DSV41_PIECE_SLOT_BYTES;
    for (uint32_t i = 0, at = slot; i < runs; at += run_bytes(i), ++i) {
        noc_write_reserved_tagged_to(p.noc, buf, pump.coord, at, src[i], run_bytes(i), id);
    }
    noc_write_reserved_tagged_to(p.noc, buf, pump.coord, slot + TT_DSV41_PIECE_SLOT_BYTES - stage_bytes, stage,
                                 stage_bytes, id);
    ++p.next[q];
}

// Piece p of a row's q (its exponents and then its datums at `piece`, then its kv) into slot `slot` of
// the attention member at `coord`, and its flag (the layer, the first word at `stage`) after it on one virtual channel.
static void dsv41_land_q(uint32_t local, uint32_t coord, uint32_t slot, uint32_t p, uint32_t piece, uint32_t stage,
                         uint32_t id) {
    constexpr uint32_t exps = TT_DSV41_Q_PIECE_EXPS;
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_q(slot) + p * exps, piece, exps, id);
    noc_write_ordered(NOC0_BASE, local, coord,
                      dsv41_attend_q(slot) + (TT_DSV41_BLOCK_CHIPS + p * TT_MVMUL_TILE_DIM) * exps, piece + exps,
                      exps * TT_MVMUL_TILE_DIM, id);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_kv(slot, p), piece + TT_DSV41_Q_PIECE_BYTES,
                      TT_DSV41_KV_SLOT_BYTES, id);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_flag(slot, p), stage, 16u, id);
}

#if TT_DSV41_LOWLAT
// By heads a row's one piece on its chip (place p's, as dsv41_land_q's) into slot `slot` of the attention member at
// `coord` whole, its unit's q of the chip's head group as it lies (dsv41_member_q), then its kv and its flag.
static void dsv41_land_group_q(uint32_t local, uint32_t coord, uint32_t slot, uint32_t p, uint32_t piece,
                               uint32_t stage, uint32_t id) {
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_q(slot), piece, TT_DSV41_Q_PIECE_BYTES, id);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_kv(slot, p), piece + TT_DSV41_Q_PIECE_BYTES,
                      TT_DSV41_KV_SLOT_BYTES, id);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_flag(slot, p), stage, 16u, id);
}

#endif
// A row's o piece (its exponents at `exps`, its datums at `datums`) into slot `slot` of the repacker at
// `coord`, and its flag (its row's wave's nonce, the first word at `stage`) after it on one virtual channel.
static void dsv41_land_o(uint32_t local, uint32_t coord, uint32_t slot, uint32_t exps, uint32_t datums, uint32_t stage,
                         uint32_t id) {
    constexpr uint32_t bytes = TT_DSV41_Q_PIECE_EXPS;
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_repack_o_exps(slot), exps, bytes, id);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_repack_o_datums(slot), datums, bytes * TT_MVMUL_TILE_DIM, id);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_repack_o_flag(slot), stage, 16u, id);
}

// dsv41_put_runs of one run of `bytes` from `src`.
static void dsv41_put(const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t q, uint32_t src, uint32_t bytes,
                      uint32_t stage, uint32_t stage_bytes, uint32_t buf, uint32_t id) {
    dsv41_put_runs(pumps, p, q, &src, 1u, [=](uint32_t) { return bytes; }, stage, stage_bytes, buf, id);
}

// A piece of `kind` to the chips of `to`, a bit a chip and none the sender's, one down each first hop of lane `lane`
// on the grid's routes: pump q's header (`header`, 8 words) and tail staged at `tails` + q *
// TT_DSV41_PIECE_STAGE_BYTES, then its `bytes` from `src`, on initiator `buf` under `id`.
template<uint32_t Buf = NOC_ATOMIC_BUF>
static void dsv41_put_to(const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t lane, uint32_t to, uint32_t kind,
                         const uint32_t *header, uint32_t tails, uint32_t src, uint32_t bytes, uint32_t buf,
                         uint32_t id) {
    uint32_t dests[TT_EP32_PUMP_NEXT], count[TT_EP32_PUMP_NEXT];
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        dests[q] = 0u;
    }
    for (uint32_t bits = to; bits; bits &= bits - 1u) {
        const uint32_t chip = uint32_t(__builtin_ctz(bits));
        dests[pumps.next[lane][chip]] |= 1u << chip;
    }
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        count[q] = dests[q] ? 1u : 0u;
    }
    if (!dsv41_claim<Buf>(pumps, p, count)) {
        return;
    }
    // Each pump's piece as the pump has room, none waiting on another's: a claimed piece held behind a full pump would
    // hold up its own pump's other producers (ep32_fw.cpp, pump_send_batch).
    uint32_t left = 0u;
    for (uint32_t q = 0; q < pumps.count; ++q) {
        left |= uint32_t(dests[q] != 0u) << q;
    }
    while (left) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t q = uint32_t(__builtin_ctz(bits));
            if (!dsv41_room<Buf>(pumps, p, q)) {
                continue;
            }
            const uint32_t stage = tails + q * TT_DSV41_PIECE_STAGE_BYTES;
            for (uint32_t w = 0; w < 8u; ++w) {
                PHYS_WR32(stage + 4u * w, header[w]);
            }
            dsv41_stage_tail(pumps, p, q, stage, kind, tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID), dests[q]);
            dsv41_put(pumps, p, q, src, bytes, stage, TT_DSV41_PIECE_STAGE_BYTES, buf, id);
            left &= ~(1u << q);
        }
    }
}

// dsv41_put_to from chip `own` to every other of `chips`.
template<uint32_t Buf = NOC_ATOMIC_BUF>
static void dsv41_put_grid(const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t lane, uint32_t own, uint32_t chips,
                           uint32_t kind, const uint32_t *header, uint32_t tails, uint32_t src, uint32_t bytes,
                           uint32_t buf, uint32_t id) {
    dsv41_put_to<Buf>(pumps, p, lane, low_bits(chips) & ~(1u << own), kind, header, tails, src, bytes, buf, id);
}

// The layer parity of a piece of nonce `layer` in a launch of nonce `nonce` (TtDsv41RouterTile's layer l: nonce + l +
// 1).
constexpr uint32_t dsv41_router_parity(uint32_t nonce, uint32_t layer) {
    return ((layer - nonce - 1u) & TT_NONCE_COUNT_MASK) % 2u;
}
// dsv41_router_parity of an x_ffn piece, whose nonce `fed` is that of the pass it feeds (dsv41_fed_pass of its
// router layer).
#if defined(TT_FW_PREFILL)
static uint32_t dsv41_fed_parity(uint32_t nonce, uint32_t fed) {
    return dsv41_router_parity(nonce, fed + 1u - (1u << pf_group_shift));
}
#else
constexpr uint32_t dsv41_fed_parity(uint32_t nonce, uint32_t fed) {
    return dsv41_router_parity(nonce, fed);
}
#endif

// An AG8 piece's payload (two groups, [exponents][values] each, as landed at `payload`) as piece `piece`'s rows of a
// router tile's sections from `sections` (dsv41_router_section's layout), by write(dst, src, bytes).
template<typename Write>
static void dsv41_router_rows(Write write, uint32_t sections, uint32_t piece, uint32_t payload) {
    constexpr uint32_t exponents = TT_DSV41_GROUP_ROWS * TT_DSV41_SLICE_EXPONENTS;
    static_assert(TT_DSV41_GROUP_SLICE_BYTES == exponents + TT_DSV41_GROUP_ROWS * TT_DSV41_SLICE &&
                  TT_DSV41_AG8_ROWS == 2u * TT_DSV41_GROUP_ROWS);
    const uint32_t section = sections + piece / TT_DSV41_ROUTER_MAX_PIECES * TT_DSV41_ROUTER_X_BYTES;
    for (uint32_t g = 0; g < 2u; ++g) {
        const uint32_t src = payload + g * TT_DSV41_GROUP_SLICE_BYTES;
        const uint32_t row = piece % TT_DSV41_ROUTER_MAX_PIECES * TT_DSV41_AG8_ROWS + g * TT_DSV41_GROUP_ROWS;
        write(section + row * TT_DSV41_SLICE_EXPONENTS, src, exponents);
        write(section + TT_DSV41_ROUTER_X_EXPONENTS + row * TT_DSV41_SLICE, src + exponents,
              TT_DSV41_GROUP_ROWS * TT_DSV41_SLICE);
    }
}

// AG8 piece `piece` of a layer of parity `parity` to its router tile (TtDsv41RouterTile) by write(dst, src, bytes), in
// order: its rows into its section, its rows' sums of squares from `squares`, then its flag from `flag` (16 bytes, the
// piece's layer nonce first).
template<typename Write>
static void dsv41_router_forward(Write write, uint32_t parity, uint32_t piece, uint32_t payload, uint32_t squares,
                                 uint32_t flag) {
    dsv41_router_rows(write, dsv41_router_section(0u), piece, payload);
    write(dsv41_router_squares(parity, piece), squares, TT_DSV41_AG8_ROWS * 4u);
    write(dsv41_router_flag(parity, piece), flag, 16u);
}

// x_attn piece `piece` to its router tile: its rows into the attention's sections, a step's end's rows' sums
// of squares from `squares` (TT_DSV41_STEP_HEAD; 0 for a piece without), then its flag.
template<typename Write>
static void dsv41_router_forward_attn(Write write, uint32_t piece, uint32_t payload, uint32_t squares, uint32_t flag) {
    dsv41_router_rows(write, TT_DSV41_ROUTER_ATTN_SECTIONS_ADDR, piece, payload);
    if (squares) {
        write(dsv41_router_attn_squares(piece), squares, TT_DSV41_AG8_ROWS * 4u);
    }
    write(dsv41_router_attn_flag(piece), flag, 16u);
}

// The member's down outputs of `tokens` tokens in half h to its gatherer, then its flag there (the pass's nonce, staged
// at TT_DSV41_MOE_GATHER_STAGE_ADDR), landing after them.
static void dsv41_send_half(const volatile TtDsv41MoeJob &job, uint32_t h, uint32_t tokens) {
    const Dsv41HalfStrips s = dsv41_half_strips(job.first_down, job.downs, h);
    if (s.lo >= s.hi) {
        return;
    }
    const uint32_t coord = job.gather_coord[h], token_bytes = job.downs * TT_DSV41_DOWN_TOKEN_BYTES;
    const uint32_t bytes = (s.hi - s.lo) * TT_DSV41_DOWN_TOKEN_BYTES;
    uint32_t src = job.down_addr + (s.lo - job.first_down) * TT_DSV41_DOWN_TOKEN_BYTES;
    uint32_t dst = TT_DSV41_MOE_GATHER_ADDR + (s.lo - h * TT_DSV41_GATHER_STRIPS) * TT_DSV41_DOWN_TOKEN_BYTES;
    for (uint32_t t = 0; t < tokens; ++t) {
        noc_write_reserved_tagged_to(NOC1_BASE, DSV41_GATHER_BUF, coord, dst, src, bytes, DSV41_GATHER_ID);
        src += token_bytes;
        dst += TT_DSV41_GATHER_TOKEN_BYTES;
    }
    noc_write_reserved_tagged_to(NOC1_BASE, DSV41_GATHER_BUF, coord,
                                 TT_DSV41_MOE_GATHER_FLAGS_ADDR + job.member * TT_EP32_FLAG_STRIDE,
                                 TT_DSV41_MOE_GATHER_STAGE_ADDR, TT_EP32_FLAG_STRIDE, DSV41_GATHER_ID);
}

// Writes `bytes` (whole words) from `src` to `dst` on `coord`, on NoC `noc` under `id`, ordered: directly if they agree
// mod 16, as an L1 write's source and destination must, else through `stage` (bytes + 16 of room), realigned there.
static void dsv41_write_aligned(uint32_t noc, uint32_t local, uint32_t coord, uint32_t dst, uint32_t src,
                                uint32_t bytes, uint32_t stage, uint32_t id) {
    if ((dst - src) % 16u == 0u) {
        noc_write_ordered(noc, local, coord, dst, src, bytes, id);
        return;
    }
    const uint32_t at = stage + dst % 16u;
    const volatile uint32_t *from = (const volatile uint32_t *)src;
    volatile uint32_t *to = (volatile uint32_t *)at;
    for (uint32_t w = 0; w < bytes / 4u; ++w) {
        to[w] = from[w];
    }
    settle(at + bytes - 4u);
    noc_write_ordered(noc, local, coord, dst, at, bytes, id);
}

// Writes row i's slice of the BFP8 slices of `rows` rows at `slices` (their exponents, then their values) over place
// `place`'s of the BFP8 row at `row` on `owner`, on NoC `noc` under `id`, ordered: its exponents (through `stage`, 64
// bytes) and its values.
static void dsv41_write_slice(uint32_t noc, uint32_t local, uint32_t owner, uint32_t row, uint32_t place,
                              uint32_t slices, uint32_t rows, uint32_t i, uint32_t stage, uint32_t id) {
    constexpr uint32_t exponents = TT_DSV41_SLICE_EXPONENTS;
    dsv41_write_aligned(noc, local, owner, row + place * exponents, slices + i * exponents, exponents, stage, id);
    noc_write_ordered(noc, local, owner, row + TT_DSV41_DIM / 16u + place * TT_DSV41_SLICE,
                      slices + rows * exponents + i * TT_DSV41_SLICE, TT_DSV41_SLICE, id);
}
static_assert(TT_DSV41_SLICE_EXPONENTS % 4u == 0u && TT_DSV41_SLICE % 16u == 0u);

// The gathered half of each of the pass's `rows` tokens to the summers of its block row
// (TtDsv41MoeJob forward): at each of the half's 4 places, the token's slice to that place's chip; to a summer here
// directly, then its flag (its slot tail's first words, the pass's nonce and the row's weight of the rank) landing
// after it; to another chip in a column piece of up to
// TT_DSV41_COLUMN_PIECE_ROWS tokens of one block through the pumps, each with its weight in the header, on its
// gatherer's lane (dsv41_column_lane), each pump's in order and none waiting on another's.
static void dsv41_forward(const volatile TtDsv41MoeJob &job, const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t half,
                          uint32_t rows, uint32_t nonce) {
    constexpr uint32_t blocks = TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS, half_places = TT_DSV41_BLOCK_CHIPS / 2u;
#if TT_DSV41_LOWLAT
    const uint32_t block_rows = dsv41_job_block_rows(job), lane = dsv41_column_lane(half, job.team);
#else
    const uint32_t users = job.users, block_rows = dsv41_block_rows(users), lane = dsv41_column_lane(half, job.team);
#endif
    uint32_t block_of[TT_DSV41_MOE_SLOTS], row_of[TT_DSV41_MOE_SLOTS], rank_of[TT_DSV41_MOE_SLOTS];
    uint32_t weight_of[TT_DSV41_MOE_SLOTS];
#if defined(TT_FW_PREFILL)
    // Where a deal takes a pair (pf_deal_shift) a unit's row is of the unit's pass or of the one after, by its tail.
    uint32_t later = 0;
#endif
    for (uint32_t t = 0; t < rows; ++t) {
        const volatile TtDsv41SlotTail &tail = *(const volatile TtDsv41SlotTail *)dsv41_slot_tail(job.rows_addr, t);
        if (!dsv41_row_named(tail.owner, tail.user, tail.rank, half)) {
            return;
        }
#if defined(TT_FW_PREFILL)
        if (!pf_unit_row(tail.nonce, nonce)) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        later |= uint32_t(pf_unit_later(tail.nonce, nonce)) << t;
#else
        // A row of another layer over the unit's: the team's slot count let a claim in while the unit was here.
        if (tail.nonce != nonce) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
#endif
        weight_of[t] = PHYS_RD32(dsv41_slot_tail(job.rows_addr, t) + offsetof(TtDsv41SlotTail, weight));
        const uint32_t place = job.places[tail.owner / TT_DSV41_CHIP_OWNERS];
        block_of[t] = place / TT_DSV41_BLOCK_CHIPS;
        row_of[t] = dsv41_block_row(dsv41_job_shape, place % TT_DSV41_BLOCK_CHIPS, tail.owner % TT_DSV41_CHIP_OWNERS,
                                    tail.user);
        rank_of[t] = tail.rank;
    }
    // The pieces: for each place of the half and each block, the block's tokens in turn, TT_DSV41_COLUMN_PIECE_ROWS a
    // piece.
    uint32_t pieces = 0, count[TT_EP32_PUMP_NEXT];
    uint32_t piece_pump[TT_DSV41_MOE_PIECES], piece_place[TT_DSV41_MOE_PIECES], piece_rows[TT_DSV41_MOE_PIECES];
    uint8_t piece_token[TT_DSV41_MOE_PIECES][TT_DSV41_COLUMN_PIECE_ROWS];
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        count[q] = 0u;
    }
    for (uint32_t i = 0; i < half_places; ++i) {
        const uint32_t place = half * half_places + i;
        const uint32_t src = TT_DSV41_MOE_GATHER_ADDR + i * TT_DSV41_SLICE_BYTES;
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint32_t chip = job.block_chips[b * TT_DSV41_BLOCK_CHIPS + place];
            const uint32_t pump = chip == job.chip ? TT_EP32_PUMP_LAND : pumps.next[lane][chip];
            if (pump != TT_EP32_PUMP_LAND && pump >= pumps.count) {
                ep32_fail(TT_EP32_ERROR_PIECE);
                return;
            }
            for (uint32_t t = 0; t < rows; ++t) {
                if (block_of[t] != b) {
                    continue;
                }
                if (pump == TT_EP32_PUMP_LAND) {
                    const uint32_t s = dsv41_row_summer(row_of[t], block_rows, job.summer_count);
                    const uint32_t summer = ((const volatile uint16_t *)TT_DSV41_MOE_SUMMERS_ADDR)[s],
                                   row = row_of[t] - dsv41_summer_first(s, block_rows, job.summer_count);
#if defined(TT_FW_PREFILL)
                    sum_record_forward(job, nonce, later >> t & 1u, row_of[t], rank_of[t], summer,
                                       dsv41_sum_flag(row, rank_of[t]), src + t * TT_DSV41_GATHER_TOKEN_BYTES,
                                       dsv41_slot_tail(job.rows_addr, t));
#else
                    noc_write_reserved_tagged_to(NOC1_BASE, DSV41_GATHER_BUF, summer, dsv41_sum_slot(row, rank_of[t]),
                                                 src + t * TT_DSV41_GATHER_TOKEN_BYTES, TT_DSV41_SLICE_BYTES,
                                                 DSV41_GATHER_ID);
                    noc_write_reserved_tagged_to(NOC1_BASE, DSV41_GATHER_BUF, summer, dsv41_sum_flag(row, rank_of[t]),
                                                 dsv41_slot_tail(job.rows_addr, t), TT_EP32_FLAG_STRIDE,
                                                 DSV41_GATHER_ID);
#endif
                    continue;
                }
                if (pieces == 0u || piece_place[pieces - 1u] != place || piece_pump[pieces - 1u] != pump ||
                    piece_rows[pieces - 1u] == TT_DSV41_COLUMN_PIECE_ROWS ||
                    block_of[piece_token[pieces - 1u][0]] != b) {
                    piece_pump[pieces] = pump;
                    piece_place[pieces] = place;
                    piece_rows[pieces] = 0u;
                    ++count[pump];
                    ++pieces;
                }
                piece_token[pieces - 1u][piece_rows[pieces - 1u]++] = uint8_t(t);
            }
        }
    }
    if (!dsv41_claim(pumps, p, count)) {
        return;
    }
    // Each pump's pieces in order: next_of[q] is pump q's next piece.
    uint32_t left = pieces, next_of[TT_EP32_PUMP_NEXT];
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        next_of[q] = 0u;
    }
    while (left) {
        for (uint32_t q = 0; q < pumps.count; ++q) {
            for (; next_of[q] < pieces && piece_pump[next_of[q]] != q; ++next_of[q]) {
            }
            while (next_of[q] < pieces && dsv41_room(pumps, p, q)) {
                const uint32_t k = next_of[q], stage = TT_DSV41_MOE_PIECE_TAILS_ADDR + k * TT_DSV41_PIECE_STAGE_BYTES;
                const uint32_t chip =
                    job.block_chips[block_of[piece_token[k][0]] * TT_DSV41_BLOCK_CHIPS + piece_place[k]];
                volatile TtDsv41ColumnHeader &h = *(volatile TtDsv41ColumnHeader *)stage;
                uint32_t src[TT_DSV41_COLUMN_PIECE_ROWS];
                for (uint32_t r = 0; r < piece_rows[k]; ++r) {
                    const uint32_t t = piece_token[k][r];
                    h.rows[r] = uint16_t(row_of[t] | rank_of[t] << TT_DSV41_COLUMN_ROW_BITS);
                    h.weights[r] = weight_of[t];
                    src[r] = TT_DSV41_MOE_GATHER_ADDR + t * TT_DSV41_GATHER_TOKEN_BYTES +
                             (piece_place[k] - half * half_places) * TT_DSV41_SLICE_BYTES;
                }
                h.nonce = nonce;
                h.count = piece_rows[k];
#if defined(TT_FW_PREFILL)
                for (uint32_t r = 0; r < piece_rows[k]; ++r) {
                    h.count = h.count | (later >> piece_token[k][r] & 1u) << (8u + r);
                }
#endif
                dsv41_stage_tail(pumps, p, q, stage, TT_DSV41_PIECE_COLUMN, tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID),
                                 1u << chip);
                dsv41_put_runs(
                    pumps, p, q, src, piece_rows[k], [](uint32_t) { return TT_DSV41_SLICE_BYTES; }, stage,
                    TT_DSV41_PIECE_STAGE_BYTES, DSV41_GATHER_BUF, DSV41_GATHER_ID);
                --left;
                for (++next_of[q]; next_of[q] < pieces && piece_pump[next_of[q]] != q; ++next_of[q]) {
                }
            }
        }
    }
}

// The NCRISC's gather of each unit's down outputs (TtDsv41MoeJob), its job's address at TT_DSV41_MOE_NC_JOB_ADDR: unit
// by unit as its BRISC's downs-done line shows each (TtDsv41DownsDone), until its BRISC halts it. What stays in the
// team (the gatherers' flags, the unit's sent word) goes by the unit, what leaves it by the layer.
extern "C" void dsv41_nc_main() {
    const volatile TtDsv41MoeJob &job = *(const volatile TtDsv41MoeJob *)PHYS_RD32(TT_DSV41_MOE_NC_JOB_ADDR);
    const uint32_t half = job.gather_half, senders = job.gather_senders;
    volatile uint32_t *profile = (volatile uint32_t *)TT_DSV41_MOE_GATHER_PROFILE_ADDR;
    const volatile TtDsv41DownsDone &done = *(const volatile TtDsv41DownsDone *)TT_DSV41_MOE_DOWNS_DONE_ADDR;
    noc_reserve_ordered_unacked_writes(NOC1_BASE, DSV41_GATHER_BUF, noc_local_coord(NOC1_BASE));
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    Dsv41Producer producer =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC1_BASE, DSV41_GATHER_CLAIM_ID, DSV41_GATHER_CREDIT_ID);
    for (uint32_t unit = 0;; ++unit) {
        const uint32_t flag = tt_nonce_add(job.nonce, unit);
        // A start's pass 0 has no downs: sent as it begins, for the window jobs that wait on it.
        if (unit < dsv41_first_units(job.step_ends)) {
            store_settled(TT_DSV41_MOE_UNIT_SENT_ADDR, flag);
            store_settled(TT_DSV41_MOE_SENT_ADDR, flag);
            continue;
        }
        while (tt_nonce_before(poll_word(TT_DSV41_MOE_DOWNS_DONE_ADDR), flag)) {
        }
        const uint32_t tokens = done.blocks * TT_EP32_TOKEN_BLOCK, rows = done.rows, pass = done.pass;
        const bool last = done.last;
        store_settled(TT_DSV41_MOE_GATHER_STAGE_ADDR, flag);
        dsv41_send_half(job, 0u, tokens);
        dsv41_send_half(job, 1u, tokens);
        if (half != TT_DSV41_GATHER_NONE) {
            for (uint32_t bits = senders; bits; bits &= bits - 1u) {
                const uint32_t sender =
                    TT_DSV41_MOE_GATHER_FLAGS_ADDR + uint32_t(__builtin_ctz(bits)) * TT_EP32_FLAG_STRIDE;
                while (tt_nonce_before(poll_word(sender), flag)) {
                }
            }
            profile[2u * (pass % TT_DSV41_MOE_PROFILE_PASSES) + 1u] = wall_clock();
            if (job.forward) {
                dsv41_forward(job, pumps, producer, half, rows, tt_nonce_add(job.nonce, pass));
            }
        }
#if defined(TT_FW_PREFILL)
        sum_record_forwarded();
#endif
        noc_wait_accepted(NOC1_BASE, DSV41_GATHER_BUF);
        while (!noc_writes_sent(NOC1_BASE, DSV41_GATHER_ID)) {
        }
        // The unit's tails are read: this gatherer's half comes off the next layer's slot count, issued before the
        // sent words its BRISC may halt it on.
        if (last && half != TT_DSV41_GATHER_NONE && job.forward) {
            noc_atomic_add_on(NOC1_BASE, NOC_ATOMIC_BUF, noc_local_coord(NOC1_BASE), job.gather_coord[0],
                              dsv41_slot_count_addr(tt_nonce_add(job.nonce, pass + 1u)), TT_DSV41_MOE_OPEN_SINK_ADDR,
                              0u - TT_DSV41_COUNT_HALF, DSV41_GATHER_CLAIM_ID);
            noc_wait_accepted(NOC1_BASE, NOC_ATOMIC_BUF);
        }
        store_settled(TT_DSV41_MOE_UNIT_SENT_ADDR, flag);
        if (last) {
            store_settled(TT_DSV41_MOE_SENT_ADDR, tt_nonce_add(job.nonce, pass));
        }
    }
}

// The NCRISC's entry: a stack at the top of its 8 KiB local data RAM.
TT_NCRISC_ENTRY(dsv41_nc_start, dsv41_nc_main);

#include "decode/dsv41_math_fw.cpp"

#include "decode/dsv41_sum_fw.cpp"

// The step's start on a member (TT_DSV41_STEP_START), all of its pass 0: its window given free as after a pass's
// downs and, on a summer, its rows' streams and x_attn (dsv41_sum_start). Whether it then waits for its attention.
#if defined(TT_FW_PREFILL)
// Pass `pass`'s, a cohort's start: a group has one a cohort (dsv41_first_units).
static bool dsv41_start(const volatile TtDsv41MoeJob &job, bool sums, uint32_t pass) {
    dsv41_shared_free(job, tt_nonce_add(job.nonce, pass));
    if (sums) {
        dsv41_sum_start(job, pass);
    }
    return sums;
}
#else
static bool dsv41_start(const volatile TtDsv41MoeJob &job, bool sums) {
    dsv41_shared_free(job, job.nonce);
    if (sums) {
        dsv41_sum_start(job);
    }
    return sums;
}
#endif

static void dsv41_moe(const volatile TtDsv41MoeJob &job) {
    dsv41_job_shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#if TT_DSV41_LOWLAT
    if (dsv41_levers(job) & TT_DSV41_UNROUTED_HEADS) {
        dsv41_job_shape.attend_rows = dsv41_heads_shape(dsv41_job_shape).attend_rows;
    }
#endif
    dsv41_job_draft = job.step_ends & TT_DSV41_STEP_DRAFT;
#if TT_DSV41_LOWLAT
#if !defined(TT_FW_PAIRS)
    dsv41_job_pairs = dsv41_moe_pairs(job);
#endif
    dsv41_row_ahead_in = 0u;
#endif
#if defined(TT_FW_PREFILL)
    pf_cast_begin(job.nonce);
    pf_job_fronts = dsv41_fronts_cap(job.bench_wave_rows) != dsv41_slots_cap(job.bench_wave_rows);
    pf_job_front = pf_fronts_shape(job.users, job.user_rows, job.bench_wave_rows);
    copy_words(&pf_job_back, &dsv41_job_shape, sizeof(Dsv41Shape));
    if (!pf_wave_agrees(job.nonce, job.router_coord[0], job.bench_wave_rows, TT_DSV41_MOE_READY_RESULT_ADDR,
                        wall_clock())) {
        return;
    }
#endif
    if (!dsv41_moe_runs(job)) {
        return;
    }
    if (!dsv41_slot_whole && (job.step_ends & TT_DSV41_STEP_HEAD)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const Dsv41Moe m{job.units,     job.first_chunk, job.downs,        job.tokens_addr,
                     job.gate_addr, job.hidden_addr, job.down_addr,    job.flags_addr,
                     job.member,    job.members,     job.rect,         job.tiles,
                     job.rows_addr, job.share_first, job.share_chunks, job.token_flags_addr};
    ByteRing r; // Its slots are written before they are read: zeroing them would call memset.
    r.coord = job.weight_coord;
    r.addr = job.weight_addr;
    r.pass_stride = job.pass_stride;
    r.slot = job.slot;
    const volatile TtDsv41Bases &bases = *(const volatile TtDsv41Bases *)TT_DSV41_MOE_BASES_ADDR;
    r.ahead = dsv41_base_of(bases, bases.ahead);
    r.dealt_unit = dsv41_no_pass;
    r.order[0] = dsv41_order_of(bases, 0u);
    r.order[1] = dsv41_order_of(bases, 1u);
    for (uint32_t i = 0; i < 2u; ++i) {
        r.base[i] = job.ring_addr[i];
        r.end[i] = job.ring_addr[i] + job.ring_bytes[i];
    }
#if TT_DSV41_LOWLAT
    // An unrouted launch's high ring holds its hc_fn stages (dsv41_hc_member_stage), cast to every member until the
    // launch's last site, past the passes of a member with no job in them: its ring is run 0 alone.
    if (dsv41_levers(job)) {
        r.end[1] = r.base[1];
    }
#endif
    r.per_pass = 2u * m.units + m.downs;
    r.gate_up = 2u * m.units;
    r.count = dsv41_ring_open;
    r.flight = job.flight;
    r.boost = job.boost;
#if defined(TT_FW_PREFILL)
    if (!pf_ring_flight(job, r)) {
        return;
    }
#endif
    r.pass_bytes = 2u * m.units * TT_DSV41_GATE_UP_STRIP_BYTES + m.downs * TT_DSV41_DOWN_STRIP_BYTES;
    r.pass_cycles = job.pass_cycles;
    r.stagger = job.stagger;
    r.late = job.late;
    r.stream = job.stream;
    r.job_cycles = job.pass_cycles;
#if !defined(TT_FW_PREFILL)
    r.quiet = (r.stream & TT_DSV41_STREAM_HOLD) && dsv41_quiet(job.step_ends);
    r.held = r.quiet;
    r.piece = 0;
#endif
    r.knee = 0;
    r.fair_end = 0;
    r.head_sections = 0;
    r.markov_sections = 0;
    const bool head = job.step_ends & TT_DSV41_STEP_HEAD;
    if (head && !dsv41_head_ring(job, r)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
#if TT_DSV41_LOWLAT
    // An unrouted launch's ring is its passes' own (the hc_fn stages, a job's weights read ahead) and holds no strip
    // the head's sections would follow: they are read once its passes are done.
    const uint32_t head_sections = r.head_sections, markov_sections = r.markov_sections;
    if (dsv41_levers(job)) {
        r.head_sections = 0u;
        r.markov_sections = 0u;
    }
#endif
    // The ring begins at the first pass with an FFN half: a start's pass 0 has no strips.
    const uint32_t first_ffn = dsv41_first_units(job.step_ends), windows = dsv41_windows(job.passes, job.step_ends);
    // A row's counts are halves of a word (dsv41_round_count), which the launch's windows must not pass.
    if ((TT_DSV41_ROW_UNITS - 1u) * (dsv41_windows_before(job) + windows) > 0xFFFFu) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    byte_ring_plan(r, first_ffn, first_ffn, r.ahead);
#if TT_DSV41_LOWLAT
    // An unrouted launch reads no strip: its teams have no unit (dsv41_unrouted_pass).
    if (first_ffn == job.passes || dsv41_levers(job)) {
#else
    if (first_ffn == job.passes) {
#endif
        r.count = first_ffn * r.per_pass;
    }
    r.landed_bytes = first_ffn * r.pass_bytes;
    r.pass_first_byte = r.landed_bytes;
    r.pass_start = wall_clock();
    r.pass_end = 0;
    r.issued = first_ffn * r.per_pass;
    r.landed = r.issued;
    r.consumed = r.issued;
    r.head = job.ring_addr[0];
    byte_ring_pump(r);
    store_settled(TT_DSV41_MOE_NC_JOB_ADDR, (uint32_t)&job);
#if defined(TT_FW_PREFILL)
    sum_record_push_begin();
#endif
    ncrisc_launch(dsv41_nc_start);
    const bool sums = job.sum_index != TT_DSV41_NO_SUMMER, reduces = job.reduce_index != TT_DSV41_NO_REDUCER;
    if (sums) {
        TTI_SEMINIT(2u, 0u, group_full_halves);
    }
    const bool shares = job.shared_roles[0] != TT_DSV41_SHARED_NONE;
    const uint32_t down_at = dsv41_job_of(job, TT_DSV41_SHARED_DOWN);
    const bool math = sums || reduces || shares || head;
    if (math) {
        trisc_start(1u, dsv41_math_start);
    }
    Dsv41Reducer red{0u, 0u, wall_clock() - DSV41_REDUCE_POLL, false, false};
    volatile uint32_t *profile = (volatile uint32_t *)TT_EP32_PROFILE_ADDR;
    volatile uint32_t *gather = (volatile uint32_t *)TT_DSV41_MOE_GATHER_PROFILE_ADDR;
    // A start's summers have no FFN site of pass 0: their hc_fn work begins at its attention site's.
#if defined(TT_FW_PREFILL)
    const uint32_t first_site = dsv41_first_ffn(job.step_ends);
    HcSummer hc{first_site * TT_DSV41_HC_SLOTS, first_site, first_site, first_site};
#else
    HcSummer hc{first_ffn * TT_DSV41_HC_SLOTS, first_ffn, first_ffn, first_ffn};
#endif
    // A summer's phase B of the pass before, once its attention is in: its attention site's mixes first,
    // their dots of the streams the pass's sum left taken while it waits for the attention.
    // A summer of a pair before the layer's last then takes the pair's shared expert's y (dsv41_sum_shared_early),
    // attending until it has.
    bool attending = false, attention_polling = false, attended = false;
    uint32_t attention_pass = 0;
    const auto attend = [&] {
        if (!attending) {
            return;
        }
        if (!attended) {
            if (!dsv41_hc_site_dots(job, r, hc, dsv41_hc_sequence(attention_pass, TT_DSV41_SITE_ATTENTION), false) ||
#if defined(TT_FW_PREFILL)
                !pf_hc_take_whole(job, r, hc) ||
                !sum_record_mixed(job, dsv41_hc_sequence(attention_pass, TT_DSV41_SITE_ATTENTION)) ||
#endif
                !dsv41_sum_attention_ready(job, attention_pass, attention_polling)) {
                return;
            }
            dsv41_hc_work(job, r, hc, attention_pass, TT_DSV41_SITE_ATTENTION, true);
            dsv41_sum_attention(job, attention_pass);
#if defined(TT_FW_PREFILL)
            attended = pf_sum_takes_y(job, attention_pass);
#else
            attended = dsv41_sum_early(job);
#endif
            attention_polling = false;
        }
#if defined(TT_FW_PREFILL)
        if (attended && !pf_sum_shared_early(job, attention_pass, attention_polling)) {
#else
        if (attended && !dsv41_sum_shared_early(job, attention_pass, attention_polling)) {
#endif
            return;
        }
        attended = false;
        attending = false;
    };
#if defined(TT_FW_PREFILL)
    // A group's summer's take of the shared expert's y of the pass before, once its phase B's own work is done: under
    // its units, between two strips.
    const auto take_y = [&] {
        if (attended) {
            attend();
        }
    };
#endif
    // The team's units since the launch, a layer without rows one: its ring's, its flags' and its NCRISC's count.
    // Its lines' places since the launch: its sequence.
    uint32_t unit = 0, seq = 0;
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        const uint32_t nonce = tt_nonce_add(job.nonce, pass), ffn_site = dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN);
        volatile uint32_t *timeline = dsv41_timeline(pass);
        if (pass < first_ffn) {
#if defined(TT_FW_PREFILL)
            // A cohort's start past the first (a group's): the window and the attention site of the start before
            // it whole first, as the launch's last pass's are below, then its FFN site's exchange, whose mix the
            // start leaves for its own (dsv41_first_units).
            if (pass) {
                Dsv41SharedWindow before = dsv41_shared_window_of(job, r, pass - 1u, nonce);
                // The window's down job as soon as its hidden is in: the summers' phase B takes its y
                // (pf_sum_shared_early).
                bool down = down_at < TT_DSV41_MEMBER_JOBS, down_polling = false, sent = false;
                while (!before.done || attending || down) {
                    dsv41_shared_window(job, before, r, false);
                    attend();
                    // A group of four's third and fourth starts' phase B waits the parked word of a pass with units
                    // (pf_parked_wait), whose routes are these reductions': no line's wait runs them before it.
                    if (reduces) {
                        dsv41_reduce_work(job, r, red, pass, false);
                    }
                    if (before.done && !sent) {
                        dsv41_shared_send(job, before.layer);
                        sent = true;
                    }
                    if (sent && down &&
                        dsv41_shared_down_ready(job, job.shared_indices[down_at], before.layer, down_polling)) {
                        dsv41_shared_down(job, job.shared_indices[down_at], before.w, r, before.layer);
                        down = false;
                    }
                }
                if (sums) {
                    dsv41_hc_work(job, r, hc, pass, TT_DSV41_SITE_FFN, true);
                }
            }
            attending = dsv41_start(job, sums, pass);
            attention_pass = pass;
            attention_polling = false;
#else
            attending = dsv41_start(job, sums);
#endif
            ++unit;
            continue;
        }
        Dsv41SharedWindow shared =
            pass ? dsv41_shared_window_of(job, r, pass - 1u, nonce)
#if TT_DSV41_LOWLAT
                 : Dsv41SharedWindow{{}, 0u, 0u, 0u, 0u, false, false, true, false, false, false, 0u, timeline};
#else
                 : Dsv41SharedWindow{{}, 0u, 0u, 0u, 0u, false, false, true, false, false, 0u, timeline};
#endif
        // A down member's job of the window's layer: in the pass, once its hidden is in.
        bool down = pass && down_at < TT_DSV41_MEMBER_JOBS, down_polling = false;
        const auto down_ready = [&](bool wait) {
            while (down && !dsv41_shared_down_ready(job, job.shared_indices[down_at], shared.layer, down_polling)) {
                if (!wait) {
                    return false;
                }
            }
            return down;
        };
        const auto run_down = [&] {
#if TT_DSV41_LOWLAT
            volatile uint32_t *stamp = shared.stamps + 2u * down_at;
            stamp[0] = wall_clock();
#endif
            dsv41_shared_down(job, job.shared_indices[down_at], shared.w, r, shared.layer);
#if TT_DSV41_LOWLAT
            stamp[1] = wall_clock();
#endif
            down = false;
        };
        // The layer's units on the team, one where it has no row: each its rows, their tokens re-laid and shared, its
        // strips and its downs out. The layer's window, reductions and sums run once, around them. The team's own
        // flags go by the unit, so a later unit's tokens and hidden layer wait as a later layer's would.
        TtDsv41DealLine line{};
#if TT_DSV41_LOWLAT
        // An unrouted launch's pass (the fast track): the team has no line, unit or flag. The
        // window with the summer's and the reducer's work, then the unit's record of no row for the NCRISC, whose
        // sent word the next window's jobs wait for.
        if (dsv41_levers(job)) {
            timeline[0] = wall_clock();
            while (!shared.done || attending) {
                dsv41_shared_window(job, shared, r, false);
                attend();
                if (sums && !attending) {
                    dsv41_hc_take(job, r, hc, ffn_site, false);
                }
                if (reduces) {
                    dsv41_reduce_work(job, r, red, pass, false);
                }
            }
            timeline[1] = wall_clock();
            dsv41_wkv_casts_in(job, r, pass);
            timeline[2] = 0u;
            if (reduces) {
                dsv41_reduce_work(job, r, red, pass, true);
            }
            if (unit) {
                byte_ring_wait_flags(r, TT_DSV41_MOE_UNIT_SENT_ADDR, 1u, tt_nonce_add(job.nonce, unit - 1u));
            }
            volatile uint32_t *stamp = profile + 2u * (pass % TT_DSV41_MOE_PROFILE_PASSES);
            stamp[0] = wall_clock();
            stamp[1] = stamp[0];
            gather[2u * (pass % TT_DSV41_MOE_PROFILE_PASSES)] = stamp[0];
            timeline[3] = stamp[0];
            volatile TtDsv41DownsDone &done = *(volatile TtDsv41DownsDone *)TT_DSV41_MOE_DOWNS_DONE_ADDR;
            done.blocks = uint8_t(0);
            done.last = uint8_t(1);
            done.pass = uint16_t(pass);
            done.rows = 0u;
            store_settled(TT_DSV41_MOE_DOWNS_DONE_ADDR, tt_nonce_add(job.nonce, unit));
            ++unit;
        }
        for (uint32_t turn = 0; !dsv41_levers(job) && (turn == 0u || !(line.flags & TT_DSV41_LINE_LAST));
             ++turn, ++unit) {
#else
        for (uint32_t turn = 0; turn == 0u || !(line.flags & TT_DSV41_LINE_LAST); ++turn, ++unit) {
#endif
            const uint32_t flag = tt_nonce_add(job.nonce, unit), first = unit * r.per_pass;
#if defined(TT_FW_PREFILL)
            const uint32_t rows = pf_wait_rows(job, r, pass, nonce, unit, turn == 0u, seq, line, [&] {
#else
            const uint32_t rows = dsv41_wait_rows(job, r, pass, nonce, unit, turn == 0u, seq, line, [&] {
#endif
                dsv41_shared_window(job, shared, r, false);
                attend();
                if (sums && !attending) {
                    dsv41_hc_take(job, r, hc, ffn_site, false);
                }
#if defined(TT_FW_PREFILL)
                // Under W + N the pass's FFN site's hc work is ahead of the phase B before it (pf_hc_before_closed).
                if (sums && pf_under) {
                    dsv41_hc_work(job, r, hc, pass, TT_DSV41_SITE_FFN, false);
                }
#endif
                if (reduces) {
                    dsv41_reduce_work(job, r, red, pass, false);
                }
            });
#if defined(TT_FW_PREFILL)
            // A summer's phase B of the pass before, whose streams this pass's sum takes: whole before the pass's
            // units. In a launch of one cohort the line follows it; a group's hand-off is a group on
            // (dsv41_fed_pass), so its line does not. A group's phase B then takes the window's shared expert's y
            // (pf_sum_shared_early), which its down members make under their units as a launch of one cohort's do:
            // that take goes under the summer's units too (take_y) and is whole before its sum. Under W + N
            // (pf_under) the phase follows the units with the window's back jobs, the hidden piece behind them.
            bool hidden_sent = pf_under;
            while (!pf_under && attending && (pf_group_shift == 0u || !attended)) {
                dsv41_shared_window(job, shared, r, false);
                attend();
                if (shared.done && !hidden_sent) {
                    dsv41_shared_send(job, shared.layer);
                    hidden_sent = true;
                }
                if (hidden_sent && down_ready(false)) {
                    run_down();
                }
            }
            pf_plan_next(job, r, pass, unit, line);
#else
            dsv41_plan_next(job, r, pass, unit, line);
#endif
            if (turn == 0u) {
                timeline[1] = wall_clock();
                dsv41_shared_window(job, shared, r, true);
                dsv41_wkv_casts_in(job, r, pass);
                dsv41_send_flag(m, TT_DSV41_MOE_WINDOWS_DONE_ADDR, nonce);
#if defined(TT_FW_PREFILL)
                if (pass && !hidden_sent) {
#else
                if (pass) {
#endif
                    dsv41_shared_send(job, shared.layer);
                }
                timeline[2] = byte_ring_ahead(r);
                if (reduces) {
#if defined(TT_FW_PREFILL)
                    // Under W + N the phase B that feeds the layer before's reduction follows these units.
                    dsv41_reduce_work(job, r, red, pass - (pf_under && pass ? 1u : 0u), true);
#else
                    dsv41_reduce_work(job, r, red, pass, true);
#endif
                }
            }
            const uint32_t blocks = (rows + TT_EP32_TOKEN_BLOCK - 1u) / TT_EP32_TOKEN_BLOCK;
            // A unit with no row has no strip to run: its strips are left unread, the next unit's read ahead.
            const bool dropped = rows == 0u && (job.stream & TT_DSV41_STREAM_DROP);
            if (dropped) {
                byte_ring_restart(r, unit + 1u);
            }
            // A unit paced from its line with the ring's lead keeps that pace: its rows are the park's, later than
            // the other teams', and it ends with them by reading at `boost`.
            const bool line_paced = unit == r.dealt_unit && (job.stream & TT_DSV41_STREAM_LINE_LEAD);
            if (!line_paced) {
                byte_ring_pace(r, unit, 0u);
            }
            uint32_t scales[TT_DSV41_MOE_SLOTS];
            dsv41_slot_scales(m.rows, blocks * TT_EP32_TOKEN_BLOCK, scales);
            dsv41_relayout(m, r, blocks);
            if (turn == 0u) {
                byte_ring_wait_flags(r, TT_DSV41_MOE_WINDOWS_DONE_ADDR, m.members, nonce);
            }
            dsv41_send_share(m, m.tokens, TT_DSV41_TOKEN_BLOCK_BYTES, dsv41_token_section(m.share_first),
                             dsv41_token_section(m.share_chunks), blocks, m.token_flags, flag);
            byte_ring_wait_flags(r, m.token_flags, m.members, flag);
            // Every member holds the unit's line by now: the team's sequence, for the dealer.
            store_settled(dsv41_taken_addr(job.lines_addr), tt_nonce_add(job.nonce, seq));
#if defined(TT_FW_PREFILL)
            pf_stamp_tokens();
#endif
            matmul_begin<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS_BFP8, DataFormat::BF16, false>(
                TT_DSV41_GATE_UP_K_TILES);
            for (uint32_t j = 0; !dropped && j < r.gate_up; ++j) {
                dsv41_unit(m, byte_ring_strip(r, first + j), j / 2u, j % 2u, blocks, scales, [&] {
                    if (sums) {
                        dsv41_hc_work(job, r, hc, pass, TT_DSV41_SITE_FFN, false);
                    }
#if defined(TT_FW_PREFILL)
                    take_y();
#endif
                    if (down_ready(false)) {
                        run_down();
                    }
                });
                ++r.consumed;
                byte_ring_pump(r);
            }
            dsv41_send_share(m, m.hidden, TT_DSV41_HIDDEN_BLOCK_BYTES, m.first_chunk * TT_DSV41_TILE_BYTES,
                             m.units * TT_DSV41_TILE_BYTES, blocks, m.flags, flag);
            volatile uint32_t *stamp = profile + 2u * (pass % TT_DSV41_MOE_PROFILE_PASSES);
            stamp[0] = wall_clock();
            byte_ring_wait_flags(r, m.flags, m.members, flag);
            stamp[1] = wall_clock();
            if (unit) {
                byte_ring_wait_flags(r, TT_DSV41_MOE_UNIT_SENT_ADDR, 1u, tt_nonce_add(job.nonce, unit - 1u));
            }
            for (uint32_t d = 0; !dropped && d < m.downs; ++d) {
                dsv41_down(m, byte_ring_strip(r, first + r.gate_up + d), d, blocks);
                ++r.consumed;
                byte_ring_pump(r);
                if (sums) {
                    dsv41_hc_between(job, r, hc, pass, [] {
                        matmul_begin<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS, DataFormat::BF16, false>(
                            TT_DSV41_DOWN_K_TILES);
                    });
                }
                if (down_ready(false)) {
                    matmul_end();
                    run_down();
                    matmul_begin<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS, DataFormat::BF16, false>(
                        TT_DSV41_DOWN_K_TILES);
                }
            }
            matmul_end();
            gather[2u * (pass % TT_DSV41_MOE_PROFILE_PASSES)] = wall_clock();
            timeline[3] = gather[2u * (pass % TT_DSV41_MOE_PROFILE_PASSES)];
            volatile TtDsv41DownsDone &done = *(volatile TtDsv41DownsDone *)TT_DSV41_MOE_DOWNS_DONE_ADDR;
            done.blocks = uint8_t(blocks);
            done.last = uint8_t(line.flags & TT_DSV41_LINE_LAST ? 1u : 0u);
            done.pass = uint16_t(pass);
            done.rows = rows;
            store_settled(TT_DSV41_MOE_DOWNS_DONE_ADDR, flag);
#if defined(TT_FW_PREFILL)
            pf_stamp_turn(r, pass);
#endif
        }
        if (job.forward) {
#if defined(TT_FW_PREFILL)
            // Under W + N the window's parts' flags are yet to come: the reset is to the pass before's first wave.
            dsv41_shared_free(job, pf_under ? tt_nonce_add(job.nonce, pass - 1u) : nonce);
#else
            dsv41_shared_free(job, nonce);
#endif
        }
#if defined(TT_FW_PREFILL)
        // Under W + N the window's back jobs of the pass before, the summer's phase B of it and the reductions it
        // feeds follow the member's units, the gate/up member's hidden piece and the down job behind them.
        pf_back_hold(false);
        for (bool sent = false; pf_under && (!shared.done || (attending && !attended) || down);) {
            dsv41_shared_window(job, shared, r, false);
            attend();
            // The FFN site's slots are taken through every wait: a summer that held its credits here would hold
            // the chip's others at their takes.
            if (sums) {
                dsv41_hc_work(job, r, hc, pass, TT_DSV41_SITE_FFN, false);
            }
            if (reduces) {
                dsv41_reduce_work(job, r, red, pass, false);
            }
            if (shared.done && !sent) {
                dsv41_shared_send(job, shared.layer);
                sent = true;
            }
            if (sent && down_ready(false)) {
                run_down();
            }
        }
#endif
        if (down_ready(true)) {
            run_down();
        }
#if TT_DSV41_LOWLAT
        if (pass != 0u && pass < windows) {
            dsv41_rows_ahead(job, r.coord, pass + 1u, tt_nonce_add(job.nonce, pass + 1u));
        }
#endif
        if (sums) {
#if defined(TT_FW_PREFILL)
            // A group's sum reads the pass's y in from its rows' records, over the y the take leaves.
            while (attending) {
                attend();
                if (pf_under) {
                    dsv41_hc_work(job, r, hc, pass, TT_DSV41_SITE_FFN, false);
                }
            }
#endif
#if TT_DSV41_LOWLAT
            dsv41_hc_site_dots(job, r, hc, ffn_site, true);
            dsv41_sum(job, r, pass, [&] { dsv41_hc_work(job, r, hc, pass, TT_DSV41_SITE_FFN, true); });
#else
            dsv41_hc_work(job, r, hc, pass, TT_DSV41_SITE_FFN, true);
            dsv41_sum(job, r, pass);
#endif
            attending = pass < windows;
            attention_pass = pass;
            attention_polling = false;
        }
    }
#if defined(TT_FW_PREFILL)
    // Under W + N the last pass's units ran ahead of the layer before's reduction: it is whole before the member's
    // last window, whose part the next layer's pieces follow (a router tile's done words hold one layer's).
    if (pf_under && reduces) {
        dsv41_reduce_work(job, r, red, job.passes - 1u, true);
    }
#endif
    // The window after the last pass; a step's end launches none.
    if (windows == job.passes) {
        Dsv41SharedWindow last = dsv41_shared_window_of(job, r, job.passes - 1u, tt_nonce_add(job.nonce, job.passes));
        while (!last.done || attending) {
            dsv41_shared_window(job, last, r, false);
            attend();
        }
#if TT_DSV41_LOWLAT
        if (!dsv41_levers(job)) {
            dsv41_shared_send(job, last.layer);
        }
#else
        dsv41_shared_send(job, last.layer);
#endif
        if (down_at < TT_DSV41_MEMBER_JOBS) {
            bool down_polling = false;
            while (!dsv41_shared_down_ready(job, job.shared_indices[down_at], last.layer, down_polling)) {
            }
            dsv41_shared_down(job, job.shared_indices[down_at], last.w, r, last.layer);
        }
    }
    byte_ring_wait_flags(r, TT_DSV41_MOE_SENT_ADDR, 1u, tt_nonce_add(job.nonce, job.passes - 1u));
    if (reduces) {
        dsv41_reduce_work(job, r, red, windows, true);
        noc_wait_done(NOC0_BASE, DSV41_REDUCE_ID);
    }
    if (head) {
#if TT_DSV41_LOWLAT
        r.head_sections = head_sections;
        r.markov_sections = markov_sections;
#endif
        dsv41_head(job, r);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    ncrisc_halt();
    if (math) {
        trisc_stop(1u);
    }
    if (sums) {
        noc_wait_done(NOC0_BASE, DSV41_SUM_ID);
        noc_wait_done(NOC0_BASE, DSV41_HC_CREDIT_ID);
    }
}

// The owner's NoC 1 atomics, apart from its broadcasts; its pieces' writes (initiator DSV41_OWNER_BUF, reserved for
// them) and its credit reads.
#define DSV41_OWNER_ID 12u
#define DSV41_OWNER_PUMP_ID 13u
#define DSV41_OWNER_CREDIT_ID 14u
#define DSV41_OWNER_BUF 3u
static_assert(DSV41_OWNER_ID != broadcast_id && DSV41_OWNER_ID != DSV41_GATHER_ID);

// An owner's marker of the layer `nonce` at `at`: its rows for each of a chip's teams, from `rows`, then the nonce.
static void dsv41_stage_marker(uint32_t at, uint32_t nonce, const volatile uint8_t *rows) {
    volatile TtDsv41Marker &marker = *(volatile TtDsv41Marker *)at;
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        marker.rows[t] = rows[t];
    }
    store_settled(at, nonce);
}

// Where the row at `row` keeps its scale (TtDsv41SlotTail): after it, with the rest of its tail once it is cast.
constexpr uint32_t dsv41_row_scale_addr(uint32_t row) {
    return row + TT_DSV41_ROW_BYTES + uint32_t(offsetof(TtDsv41SlotTail, scale));
}

// The tail {nonce, weight, owner, user, rank} of the row at `row`, its weight's bits `weight`, staged after it beside
// the scale it keeps (dsv41_row_scale_addr).
static void dsv41_stage_tail(uint32_t row, uint32_t nonce, uint32_t weight, uint32_t owner, uint32_t user,
                             uint32_t rank) {
    static_assert(offsetof(TtDsv41SlotTail, owner) == 8u && offsetof(TtDsv41SlotTail, user) == 10u &&
                  offsetof(TtDsv41SlotTail, rank) == 11u);
    volatile uint32_t *tail = (volatile uint32_t *)(row + TT_DSV41_ROW_BYTES);
    tail[0] = nonce;
    tail[1] = weight;
    store_settled((uint32_t)&tail[2], owner | user << 16 | rank << 24);
}

// The row at `row` with its staged tail to a team's slot at `dst`: one packet, whose tail lands last.
static void dsv41_cast_row(const Dsv41Caster &c, uint32_t rect, uint32_t tiles, uint32_t dst, uint32_t row) {
    static_assert(TT_DSV41_SLOT_BYTES <= NOC_PACKET_BYTES);
    dsv41_cast(c, rect, tiles, dst, row, TT_DSV41_SLOT_BYTES);
}

// The layer `nonce` to a team's early word of home slot `slot` (dsv41_early_addr), whose row its caster has put in the
// home park: staged in the 16 bytes at `stage`, at the word's place in its line.
static void dsv41_cast_early(const Dsv41Caster &c, uint32_t rect, uint32_t tiles, uint32_t slot, uint32_t nonce,
                             uint32_t stage) {
    const uint32_t at = dsv41_early_addr(nonce, slot), from = stage + at % 16u;
    store_settled(from, nonce);
    dsv41_cast(c, rect, tiles, at, from, 4u);
}

// The row at `row`, its tail staged, to its place by its claim `claimed` of the chip's team t in the layer `nonce`
// (TT_DSV41_MOE_SLOT_COUNT_ADDR; the team's members in `rect`, `tiles` of them). An index past the home unit: the
// expert's park, by `park` (the row among the parked ones). A home slot of a closed team: the row and its tail to the
// home park by `write` (a park slot's bytes to DRAM, acknowledged) and then the team's early word of the slot, staged
// at `stage`. A home slot of an open team: cast into it.
template<typename Write, typename Park>
static void dsv41_place_row(const Dsv41Caster &caster, uint32_t rect, uint32_t tiles, uint32_t nonce, uint32_t t,
                            uint32_t claimed, uint32_t row, uint32_t stage, Write write, Park park) {
    const uint32_t index = dsv41_claim_index(claimed);
    if (index >= TT_DSV41_MOE_HOME_ROWS) {
        park(index - TT_DSV41_MOE_HOME_ROWS);
        return;
    }
    if (!dsv41_slot_whole) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    if (!dsv41_claim_closed(claimed)) {
        dsv41_cast_row(caster, rect, tiles, dsv41_slot_addr(index), row);
        return;
    }
    write(dsv41_park_coord(t, index), dsv41_home_park_dram(nonce, t, index), row - dsv41_park_shift(index));
    dsv41_cast_early(caster, rect, tiles, index, nonce, stage);
}

// User u's experts of `layer` (global), and the chips of those not on this chip, by the pump of each's first hop.
struct OwnerUser {
    uint32_t expert[TT_DSV41_TOP_K];
    uint32_t dests[TT_EP32_PUMP_NEXT];
};

#if TT_DSV41_LOWLAT
// User u's rank k's expert of `layer` under the farm's routes' word (TT_DSV41_OWNER_PICKS_FARM_ROUTES): its route's
// (dsv41_farm_route_expert), the release's. The dispatch has waited for the layer's route.
static uint32_t owner_farm_route_expert(const TtDsv41OwnerJob &job, uint32_t u, uint32_t k, uint32_t layer) {
    const uint32_t slot = dsv41_pass_slot(job.hc_slot, dsv41_pass_layer(layer), job.hc_stride);
    const volatile TtDsv41Route &route = ((const volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR)[u];
    const uint32_t e =
        dsv41_farm_route_expert([&](uint32_t rank) { return uint32_t(route.expert[rank]); }, dsv41_slot_top_k(slot), k);
    if (e < TT_DSV41_EXPERTS) {
        return e;
    }
    ep32_fail(TT_EP32_ERROR_JOB);
    return 0u;
}
#endif

// User u's rank k's expert of `layer` (global), by the owner's picks word (TT_DSV41_OWNER_PICKS_ADDR): its route's
// (TT_DSV41_OWNER_PICKS_ROUTE; the dispatch has waited for the layer's), the owner's pick when its table holds
// layers, else the synthetic balanced one. Under the farm's word any of the model's experts, whatever the launch's
// chips.
static uint32_t owner_expert(const TtDsv41OwnerJob &job, uint32_t u, uint32_t k, uint32_t layer) {
#if TT_DSV41_LOWLAT
    const uint32_t word = PHYS_RD32(TT_DSV41_OWNER_PICKS_ADDR), layers = dsv41_owner_picks_layers(word);
    const uint32_t experts = dsv41_owner_picks_farm(word) ? TT_DSV41_EXPERTS : job.experts;
    if (dsv41_owner_picks_farm_routes(word)) {
        return owner_farm_route_expert(job, u, k, layer);
    }
#else
    const uint32_t layers = *(const volatile uint32_t *)TT_DSV41_OWNER_PICKS_ADDR;
#endif
    if (!layers) {
#if TT_DSV41_LOWLAT
        return dsv41_synthetic_expert(job.first_user + u, k, layer, experts);
#else
        return dsv41_synthetic_expert(job.first_user + u, k, layer, job.experts);
#endif
    }
    const uint32_t e = layers == TT_DSV41_OWNER_PICKS_ROUTE
                           ? ((const volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR)[u].slot[k]
                           : *(const volatile uint16_t *)dsv41_owner_pick(layer % layers, u, k);
#if TT_DSV41_LOWLAT
    if (e < experts) {
#else
    if (e < job.experts) {
#endif
        return e;
    }
    ep32_fail(TT_EP32_ERROR_JOB);
    return 0u;
}

#if TT_DSV41_LOWLAT
// Whether the owner's rows go to the farm (TT_DSV41_OWNER_PICKS_FARM). Never the prefill image's, whose places lie
// where the picks do.
static bool owner_farm() {
#if defined(TT_FW_PREFILL) || defined(TT_FW_PAIRS)
    return false;
#else
    return dsv41_owner_picks_farm(PHYS_RD32(TT_DSV41_OWNER_PICKS_ADDR));
#endif
}
// Whether the owner's users are pairs (TT_DSV41_OWNER_PICKS_PAIRS), as every launch's of the pairs image are.
static bool owner_pairs() {
#if defined(TT_FW_PREFILL)
    return false;
#elif defined(TT_FW_PAIRS)
    return true;
#else
    return dsv41_owner_picks_pairs(PHYS_RD32(TT_DSV41_OWNER_PICKS_ADDR));
#endif
}
// Whether the owner's launch attends by heads (TT_DSV41_OWNER_PICKS_HEADS).
static bool owner_heads() {
#if defined(TT_FW_PREFILL) || defined(TT_FW_PAIRS)
    return false;
#else
    return dsv41_owner_picks_heads(PHYS_RD32(TT_DSV41_OWNER_PICKS_ADDR));
#endif
}
// The farm's chips as a piece's dests on `lane`, by the pump of each's first hop.
static void owner_farm_dests(const TtDsv41OwnerJob &job, uint32_t lane, OwnerUser &user) {
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        user.dests[q] = 0u;
    }
    for (uint32_t bits = TT_DSV41_FARM_CHIPS_MASK; bits; bits &= bits - 1u) {
        const uint32_t chip = uint32_t(__builtin_ctz(bits));
        user.dests[job.pumps.next[lane][chip]] |= 1u << chip;
    }
}

// The experts a row of the owner's pass `layer` is routed to (dsv41_slot_top_k of the pass's layer slot), none under
// TT_DSV41_OWNER_PICKS_NONE.
#else
// The experts a row of the owner's pass `layer` is routed to (dsv41_slot_top_k of the pass's layer slot).
#endif
static uint32_t owner_top_k(const TtDsv41OwnerJob &job, uint32_t layer) {
#if TT_DSV41_LOWLAT
    if (*(const volatile uint32_t *)TT_DSV41_OWNER_PICKS_ADDR == TT_DSV41_OWNER_PICKS_NONE) {
        return 0u;
    }
#endif
#if defined(TT_FW_PAIRS)
    // None on an idle chip either: its owners count and dispatch no row.
    if (dsv41_idle(job.step_ends)) {
        return 0u;
    }
#endif
    return dsv41_slot_top_k(dsv41_pass_slot(job.hc_slot, dsv41_pass_layer(layer), job.hc_stride));
}

// A rank past the pass's is TT_DSV41_NO_SLOT, which no chip's dispatcher or lander lands. The farm takes every
// rank's pick of any pass, a drafter's stage's too: its tiles and summers run a row's TT_DSV41_TOP_K terms.
static void owner_user(const TtDsv41OwnerJob &job, uint32_t u, uint32_t layer, OwnerUser &user) {
#if TT_DSV41_LOWLAT
    const bool farm = owner_farm();
    const uint32_t lane = (u + layer) % 2u, top_k = farm ? TT_DSV41_TOP_K : owner_top_k(job, layer);
#else
    const uint32_t lane = (u + layer) % 2u, top_k = owner_top_k(job, layer);
#endif
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        user.dests[q] = 0u;
    }
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        const uint32_t e = k < top_k ? owner_expert(job, u, k, layer) : TT_DSV41_NO_SLOT;
        const uint32_t chip = e / TT_DSV41_CHIP_EXPERTS;
        user.expert[k] = e;
#if TT_DSV41_LOWLAT
        if (!farm && e != TT_DSV41_NO_SLOT && chip != job.chip) {
#else
        if (e != TT_DSV41_NO_SLOT && chip != job.chip) {
#endif
            user.dests[job.pumps.next[lane][chip]] |= 1u << chip;
        }
    }
#if TT_DSV41_LOWLAT
    if (farm) {
        owner_farm_dests(job, lane, user);
    }
#endif
}

// AG8 piece j's rows' sums of squares (each row's flag's second word; the column rows' flags from `flags`)
// into `at`.
static void owner_stage_squares(uint32_t flags, uint32_t j, uint32_t at) {
    static_assert(TT_DSV41_AG8_ROWS * 4u <= TT_DSV41_PIECE_SQUARES_BYTES);
    for (uint32_t r = 0; r < TT_DSV41_AG8_ROWS; ++r) {
        const uint32_t flag = flags + (TT_DSV41_AG8_ROWS * j + r) * TT_EP32_FLAG_STRIDE;
        *(volatile uint32_t *)(at + 4u * r) = *(const volatile uint32_t *)(flag + 4u);
    }
}

// Whether the owner's x_attn pieces of layer `layer` are a step's end's on its way to the head (TT_DSV41_STEP_HEAD):
// their stages carry their rows' sums of squares.
static bool owner_head_x(const TtDsv41OwnerJob &job, uint32_t layer) {
    return (job.step_ends & TT_DSV41_STEP_HEAD) && layer == tt_nonce_add(job.nonce, job.layers);
}

// The owner's AG8 pieces of a kind as they become ready, on its TRISC0: piece j is ready at a layer once ready(j)
// gives it (a nonce past sent[j], piece j's layer last sent). Each newly ready piece goes down its tree, a piece a
// first hop (TtDsv41OwnerJob ag8_*), claimed together, each pump's in piece order and none waiting on another's; its
// stages at `tails` (TT_DSV41_AG8_HOPS a piece of TT_DSV41_OWNER_STAGE_BYTES: an AG8 piece's rows' sums of squares,
// the header with its buffer `buffer`, the tail) and its payload source(j), bytes(j). A slice piece and an x_attn piece
// then go to the owner's place's router tile here: forward(write, layer, piece of the layer, payload, stage).
template<typename Ready, typename Source, typename Bytes, typename Forward>
static void owner_send_pieces(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t *sent, uint32_t pieces,
                              uint32_t kind, uint32_t tails, uint32_t buffer, Ready ready_of, Source source,
                              Bytes bytes, Forward forward) {
    uint32_t mine = 0u, count[TT_EP32_PUMP_NEXT], ready[TT_DSV41_OWNER_AG8_PIECES];
    FENCE();
    for (uint32_t j = 0; j < pieces; ++j) {
        ready[j] = ready_of(j);
        mine |= uint32_t(tt_nonce_before(sent[j], ready[j])) << j;
    }
    if (!mine) {
        return;
    }
    // A piece's stages are stored again here, a layer or an exchange after their last writes (its hops' and, from its
    // first hop's header, its flag at the router tile): those have left L1 first, before any pump is claimed.
    noc_wait_accepted(p.noc, DSV41_OWNER_BUF);
    while (!noc_writes_sent(p.noc, DSV41_OWNER_PUMP_ID)) {
    }
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        count[q] = 0u;
    }
    for (uint32_t bits = mine; bits; bits &= bits - 1u) {
        const uint32_t cls = uint32_t(__builtin_ctz(bits)) % TT_EP32_PUMP_CLASSES;
        for (uint32_t k = 0; k < job.ag8_hops[cls]; ++k) {
            ++count[job.ag8_pump[cls][k]];
        }
    }
    if (!dsv41_claim(job.pumps, p, count)) {
        return;
    }
    uint32_t left[TT_EP32_PUMP_NEXT], any = 0u; // Each pump's pieces left, bit j piece j.
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        left[q] = 0u;
    }
    for (uint32_t bits = mine; bits; bits &= bits - 1u) {
        const uint32_t j = uint32_t(__builtin_ctz(bits)), cls = j % TT_EP32_PUMP_CLASSES;
        for (uint32_t k = 0; k < job.ag8_hops[cls]; ++k) {
            left[job.ag8_pump[cls][k]] |= 1u << j;
        }
    }
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        any |= left[q];
    }
    while (any) {
        any = 0u;
        for (uint32_t q = 0; q < job.pumps.count; ++q) {
            while (left[q] && dsv41_room(job.pumps, p, q)) {
                const uint32_t j = uint32_t(__builtin_ctz(left[q])), cls = j % TT_EP32_PUMP_CLASSES;
                uint32_t k = 0;
                for (; job.ag8_pump[cls][k] != q; ++k) {
                }
                const uint32_t stage = tails + (j * TT_DSV41_AG8_HOPS + k) * TT_DSV41_OWNER_STAGE_BYTES;
                const uint32_t header = stage + TT_DSV41_PIECE_SQUARES_BYTES;
                volatile TtDsv41Ag8Header &h = *(volatile TtDsv41Ag8Header *)header;
                h.nonce = ready[j];
                h.place = job.place;
                h.owner = job.owner % TT_DSV41_CHIP_OWNERS;
                h.piece = j;
                h.buffer = buffer;
                const bool head_x = kind == TT_DSV41_PIECE_X_ATTN && owner_head_x(job, ready[j]);
                h.squares = head_x;
                if (kind == TT_DSV41_PIECE_AG8) {
                    owner_stage_squares(TT_DSV41_OWNER_COLUMN_FLAGS_ADDR, j, stage);
                }
                if (head_x) {
                    owner_stage_squares(TT_DSV41_OWNER_ATTN_FLAGS_ADDR, j, stage);
                }
                dsv41_stage_tail(job.pumps, p, q, header, kind, tt_pump_route(0u, cls, TT_EP32_PUMP_AG8),
                                 job.ag8_dests[cls][k]);
                dsv41_put(job.pumps, p, q, source(j), bytes(j), stage, TT_DSV41_OWNER_STAGE_BYTES, DSV41_OWNER_BUF,
                          DSV41_OWNER_PUMP_ID);
                left[q] &= left[q] - 1u;
            }
            any |= left[q];
        }
    }
    for (uint32_t bits = mine; bits; bits &= bits - 1u) {
        const uint32_t j = uint32_t(__builtin_ctz(bits));
        const uint32_t stage = tails + j * TT_DSV41_AG8_HOPS * TT_DSV41_OWNER_STAGE_BYTES,
                       piece = job.owner % TT_DSV41_CHIP_OWNERS * pieces + j;
        const auto write = [&](uint32_t dst, uint32_t src, uint32_t n) {
            noc_write_reserved_tagged_to(p.noc, DSV41_OWNER_BUF, job.router_coord, dst, src, n, DSV41_OWNER_PUMP_ID);
        };
        forward(write, ready[j], piece, source(j), stage);
        sent[j] = ready[j];
    }
}

// The common nonce of the flags `first`.. `first + n - 1`, `stride` apart from `flags`, or `none` if they differ.
static uint32_t owner_flags_ready(uint32_t flags, uint32_t first, uint32_t n, uint32_t stride, uint32_t none) {
    const uint32_t nonce = *(const volatile uint32_t *)(flags + first * stride);
    for (uint32_t i = 1; i < n; ++i) {
        if (*(const volatile uint32_t *)(flags + (first + i) * stride) != nonce) {
            return none;
        }
    }
    return nonce;
}

// What the owner's TRISC0 has sent of its AG8 pieces: each slice piece's layer, and of each table (Dsv41Table) each
// piece's layer and the layers all sent.
struct OwnerTable {
    uint32_t sent[TT_DSV41_OWNER_AG8_PIECES];
    uint32_t layer;
};
struct OwnerSent {
    uint32_t ag8[TT_DSV41_OWNER_AG8_PIECES], attn[TT_DSV41_OWNER_AG8_PIECES];
    OwnerTable hc, candidates;
    // The members' counts of their windows given free (TT_DSV41_OWNER_FREED_ADDR) in the launch's steps before this
    // one.
    uint32_t freed;
    // The shape the launch's x_attn pieces go by (its own; under the prefill image its front roles',
    // dsv41_fronts_shape), and the rows the chip's summers counted through (TT_DSV41_OWNER_ATTN_CREDIT_ADDR) in the
    // launch's steps before this one.
    Dsv41Shape shape;
    uint32_t credited;
};
static_assert(TT_DSV41_OWNER_HC_PIECES <= TT_DSV41_OWNER_AG8_PIECES &&
              TT_DSV41_OWNER_CANDIDATE_PIECES <= TT_DSV41_OWNER_AG8_PIECES);

// The owner's pieces of its place's rows of table t, of `kind`, one layer at a time: piece j of the layer once its
// rows' flags (from flags(buffer), one each `flag_rows` column rows, 16 B apart) show it.
template<typename Flags>
static void owner_send_table(const TtDsv41OwnerJob &job, Dsv41Producer &p, const Dsv41Table &t, uint32_t kind,
                             uint32_t tails, Flags flags, uint32_t flag_rows, OwnerTable &s) {
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), pieces = dsv41_table_pieces(t, column_rows);
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.chip_users), pieces = dsv41_table_pieces(t, column_rows);
#endif
#if defined(TT_FW_PREFILL)
    // The candidates' layer is named for the pass it feeds (dsv41_fed_pass); the hc partials' is an exchange, one on.
    const uint32_t buffer = s.layer % 2u,
                   next = tt_nonce_add(job.nonce,
                                       kind == TT_DSV41_PIECE_CANDIDATES ? dsv41_fed_pass(s.layer) : s.layer + 1u);
#else
    const uint32_t buffer = s.layer % 2u, next = tt_nonce_add(job.nonce, s.layer + 1u);
#endif
    owner_send_pieces(
        job, p, s.sent, pieces, kind, tails, buffer,
        [&](uint32_t j) {
            const uint32_t ready =
                owner_flags_ready(flags(buffer), j * t.piece_rows / flag_rows,
                                  dsv41_table_piece_rows(t, column_rows, j) / flag_rows, 16u, s.sent[j]);
            return ready == next ? ready : s.sent[j];
        },
        [&](uint32_t j) { return dsv41_table_row(t, buffer, job.place, j * t.piece_rows); },
        [&](uint32_t j) { return dsv41_table_piece_rows(t, column_rows, j) * t.row_bytes; },
        [](auto, uint32_t, uint32_t, uint32_t, uint32_t) {});
    for (uint32_t j = 0; j < pieces; ++j) {
        if (s.sent[j] != next) {
            return;
        }
    }
    ++s.layer;
}

// Whether x_attn piece `piece` of the layer (dsv41_attn_slot's) of the step's window `window` (from 1) may leave its
// owner: one of the layer's first pair at once, a later pair's once the chip's summers have counted the block's
// rows through the pair before (TT_DSV41_OWNER_ATTN_CREDIT_ADDR), whose slots at the router tiles it takes.
static bool owner_attn_credited(const OwnerSent &s, uint32_t piece, uint32_t window) {
    const uint32_t pair = s.shape.pairs == 1u ? 0u : piece / dsv41_pair_pieces(s.shape);
    return pair == 0u ||
           poll_word(TT_DSV41_OWNER_ATTN_CREDIT_ADDR) >= s.credited + dsv41_pairs_rows(s.shape, window, pair - 1u);
}

// The 16 B an x_attn piece's flag at its router tile is written from, the nonce it holds first
// (dsv41_attn_flag_nonce): the piece's header at `header` in a layer of one pair, the layer `layer` its first word;
// else the owner's staged word (TT_DSV41_OWNER_ATTN_FLAG_ADDR), restaged for another pair once the writes from it
// have left L1.
static uint32_t owner_attn_flag(const TtDsv41OwnerJob &job, const Dsv41Producer &p, const Dsv41Shape &shape,
                                uint32_t layer, uint32_t piece, uint32_t header) {
    if (shape.pairs == 1u) {
        return header;
    }
    const uint32_t nonce = dsv41_attn_flag_nonce(shape, job.nonce, layer, piece);
    if (poll_word(TT_DSV41_OWNER_ATTN_FLAG_ADDR) != nonce) {
        noc_wait_accepted(p.noc, DSV41_OWNER_BUF);
        while (!noc_writes_sent(p.noc, DSV41_OWNER_PUMP_ID)) {
        }
        store_settled(TT_DSV41_OWNER_ATTN_FLAG_ADDR, nonce);
    }
    return TT_DSV41_OWNER_ATTN_FLAG_ADDR;
}

// The owner's x_attn pieces (as its slice pieces, the attention's input), its slice pieces (8 column rows of
// slices, a row's next layer needs them), its hc_fn partials pieces (TT_DSV41_HC_PIECE_ROWS column rows of
// this place's partials of a layer, each row with its summer's flag) and its candidates pieces (each
// TT_DSV41_AG8_ROWS column rows with a reducer's flag), each once its rows' flags show the layer.
static void owner_send_ag8(const TtDsv41OwnerJob &job, Dsv41Producer &p, OwnerSent &s) {
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), pieces = column_rows / TT_DSV41_AG8_ROWS;
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.chip_users), pieces = column_rows / TT_DSV41_AG8_ROWS;
#endif
    const uint32_t first = job.owner % TT_DSV41_CHIP_OWNERS * pieces;
    owner_send_pieces(
        job, p, s.attn, pieces, TT_DSV41_PIECE_X_ATTN, TT_DSV41_OWNER_ATTN_TAILS_ADDR, 0u,
        [&](uint32_t j) {
            const uint32_t ready = owner_flags_ready(TT_DSV41_OWNER_ATTN_FLAGS_ADDR, TT_DSV41_AG8_ROWS * j,
                                                     TT_DSV41_AG8_ROWS, TT_EP32_FLAG_STRIDE, s.attn[j]);
            const uint32_t passes = (ready - job.nonce) & TT_NONCE_COUNT_MASK;
            return *(const volatile uint32_t *)TT_DSV41_OWNER_FREED_ADDR >= s.freed + job.members_tiles * passes &&
                           owner_attn_credited(s, first + j, passes)
                       ? ready
                       : s.attn[j];
        },
        [](uint32_t j) { return dsv41_owner_attn_group(2u * j); },
        [](uint32_t) { return 2u * TT_DSV41_GROUP_SLICE_BYTES; },
        [&](auto write, uint32_t layer, uint32_t piece, uint32_t payload, uint32_t stage) {
            dsv41_router_forward_attn(
                write, dsv41_attn_slot(s.shape, piece), payload, owner_head_x(job, layer) ? stage : 0u,
                owner_attn_flag(job, p, s.shape, layer, piece, stage + TT_DSV41_PIECE_SQUARES_BYTES));
        });
    owner_send_pieces(
        job, p, s.ag8, pieces, TT_DSV41_PIECE_AG8, TT_DSV41_OWNER_AG8_TAILS_ADDR, 0u,
        [&](uint32_t j) {
            return owner_flags_ready(TT_DSV41_OWNER_COLUMN_FLAGS_ADDR, TT_DSV41_AG8_ROWS * j, TT_DSV41_AG8_ROWS,
                                     TT_EP32_FLAG_STRIDE, s.ag8[j]);
        },
        [](uint32_t j) { return dsv41_owner_group(2u * j); }, [](uint32_t) { return 2u * TT_DSV41_GROUP_SLICE_BYTES; },
        [&](auto write, uint32_t layer, uint32_t piece, uint32_t payload, uint32_t stage) {
            dsv41_router_forward(write, dsv41_fed_parity(job.nonce, layer), piece, payload, stage,
                                 stage + TT_DSV41_PIECE_SQUARES_BYTES);
        });
    owner_send_table(
        job, p, dsv41_hc_table, TT_DSV41_PIECE_PARTIALS, TT_DSV41_OWNER_HC_TAILS_ADDR,
        [](uint32_t buffer) { return dsv41_owner_partial_flag(buffer, 0u); }, 1u, s.hc);
    const uint32_t layer = s.candidates.layer;
    owner_send_table(
        job, p, dsv41_candidate_table, TT_DSV41_PIECE_CANDIDATES, TT_DSV41_OWNER_CANDIDATE_TAILS_ADDR,
        [](uint32_t buffer) { return dsv41_owner_candidate_flag(buffer, 0u); }, TT_DSV41_AG8_ROWS, s.candidates);
    if (s.candidates.layer != layer) {
        *(volatile uint32_t *)(TT_DSV41_OWNER_ROUTE_STAMPS_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u + 8u) =
            wall_clock();
    }
}

// The owner's counts of `layer` (nonce `nonce`), its rows a global expert: its chip's teams' as a marker to the chip's
// dealer (dsv41_deal_count: stored on the dealer's own tile, written from the owner's stage on the other), and all of
// them as a marker piece a first hop to the other chips.
static void owner_send_counts(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t local, uint32_t layer,
                              uint32_t nonce) {
    volatile uint8_t *rows = (volatile uint8_t *)TT_DSV41_OWNER_MARKER_ADDR;
    for (uint32_t e = 0; e < job.experts; ++e) {
        rows[e] = 0u;
    }
    const uint32_t top_k = owner_top_k(job, layer);
    for (uint32_t i = 0; i < job.users * top_k; ++i) {
        const uint32_t e = owner_expert(job, i / top_k, i % top_k, layer);
        rows[e] = uint8_t(rows[e] + 1u);
    }
    const bool dealer = job.owner % TT_DSV41_CHIP_OWNERS == TT_DSV41_DEALER;
    const uint32_t count = dsv41_deal_count(nonce, job.owner), at = dealer ? count : TT_DSV41_OWNER_MARKERS_ADDR;
    dsv41_stage_marker(at, nonce, rows + job.chip * TT_DSV41_CHIP_EXPERTS);
    if (!dealer) {
        noc_write(NOC1_BASE, local, job.owner_coord[TT_DSV41_DEALER], count, at, uint32_t(sizeof(TtDsv41Marker)),
                  DSV41_OWNER_ID, true);
    }
    const uint32_t header[8] = {nonce, job.owner, 0u, 0u, 0u, 0u, 0u, 0u};
    dsv41_put_grid(job.pumps, p, layer % 2u, job.chip, job.chips, TT_DSV41_PIECE_MARKER, header,
                   TT_DSV41_OWNER_MARKER_TAILS_ADDR, TT_DSV41_OWNER_MARKER_ADDR, (job.experts + 15u) / 16u * 16u,
                   DSV41_OWNER_BUF, DSV41_OWNER_PUMP_ID);
}

// The owner's write of a parked row to DRAM, on NoC 0's atomic initiator (NoC 0's read and write initiators are the
// hc_fn broadcaster's and the dealer's).
#define DSV41_OWNER_PARK_ID 10u

// A park slot's bytes from `src` to `dram` on the endpoint `coord`, acknowledged.
static void owner_park_write(uint32_t coord, uint32_t dram, uint32_t src) {
    noc_write_ordered_on(NOC0_BASE, NOC_ATOMIC_BUF, noc_local_coord(NOC0_BASE), coord, dram, src,
                         TT_DSV41_PARK_SLOT_BYTES, DSV41_OWNER_PARK_ID);
    noc_wait_accepted(NOC0_BASE, NOC_ATOMIC_BUF);
    while (!noc_idle(NOC0_BASE, DSV41_OWNER_PARK_ID)) {
    }
}

// The row at `row`, its tail staged, parked as row `parked` of the chip's expert t in the layer `nonce`: the row and
// its tail to DRAM (its park slot, the row at dsv41_park_row_dram) and, once that is acknowledged, one more row in
// its unit's count at the dealer (dsv41_park_count): stored on the dealer's own tile, an atomic add from the other,
// beside the claims' on NoC 1.
static void owner_park(const TtDsv41OwnerJob &job, uint32_t local, uint32_t nonce, uint32_t t, uint32_t parked,
                       uint32_t row) {
    owner_park_write(dsv41_park_coord(t, parked), dsv41_park_dram(nonce, t, parked), row - dsv41_park_shift(parked));
    const bool dealer = job.owner % TT_DSV41_CHIP_OWNERS == TT_DSV41_DEALER;
    const uint32_t count = dsv41_park_count(nonce, dealer, t, parked / TT_DSV41_MOE_SLOTS);
    if (dealer) {
        store_settled(count, poll_word(count) + 1u);
        return;
    }
    noc_atomic_increment(NOC1_BASE, local, job.owner_coord[TT_DSV41_DEALER], count, TT_DSV41_OWNER_PARK_SINK_ADDR,
                         DSV41_OWNER_ID);
}

#if TT_DSV41_LOWLAT
// The farm's dispatch of a layer: a user's row goes to the farm's
// chips as BRISC hands it over, ahead of its route (TT_DSV41_FARM_PIECE_ROW), and the users' tails as one piece once
// every route of the layer is in (TT_DSV41_FARM_PIECE_TAILS), staged in the claims' area, which the farm leaves free,
// down user 0's lane. No count, claim or place here. Piece i's stages are user i's, the tails' the first past the
// users'. An owner of dead rows (dsv41_farm_takes; an owner's rows are a run of block rows) sends none.
static void owner_dispatch_farm(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t layer, OwnerSent &s) {
    constexpr uint32_t tail_bytes = uint32_t(sizeof(TtDsv41XsliceTail));
    static_assert(TT_DSV41_OWNER_USERS * tail_bytes <= TT_DSV41_OWNER_USERS * TT_DSV41_TOP_K * 16u &&
                  TT_DSV41_OWNER_USERS * tail_bytes <= TT_DSV41_ROW_BYTES);
    const uint32_t nonce = tt_nonce_add(job.nonce, layer), users = job.users, all = low_bits(users);
    // An owner with no user (its chip homes no row) has its column rows' pieces alone.
    if (users == 0u) {
        owner_send_ag8(job, p, s);
        return;
    }
    const bool live =
        dsv41_farm_takes(dsv41_block_row(dsv41_bench_shape(job.chip_users, job.user_rows, job.bench_wave_rows),
                                         job.place, job.owner % TT_DSV41_CHIP_OWNERS, 0u));
    const volatile uint32_t *ready_layer = (const volatile uint32_t *)TT_DSV41_OWNER_READY_ADDR;
    const volatile TtDsv41Route *routes = (const volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR;
    if (users >= TT_DSV41_OWNER_USERS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    // A row goes ahead of its route: its experts are staged with the tails.
    OwnerUser to[TT_DSV41_OWNER_USERS];
    for (uint32_t i = 0; i <= users; ++i) {
        owner_farm_dests(job, (i % users + layer) % 2u, to[i]);
    }
    // Stages the users' tails, their routes in: each row's scale, its experts and its route's weights, the layer's
    // nonce last.
    const auto stage_tails = [&] {
        for (uint32_t u = 0; u < users; ++u) {
            const uint32_t at = TT_DSV41_OWNER_CLAIMS_ADDR + u * tail_bytes;
            owner_user(job, u, layer, to[u]);
            PHYS_WR32(at + offsetof(TtDsv41XsliceTail, scale), PHYS_RD32(dsv41_row_scale_addr(dsv41_owner_row(u))));
            for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
                *(volatile uint16_t *)(at + offsetof(TtDsv41XsliceTail, experts) + 2u * k) = uint16_t(to[u].expert[k]);
                PHYS_WR32(at + offsetof(TtDsv41XsliceTail, weights) + 4u * k,
                          std::bit_cast<uint32_t>(routes[u].weight[k]));
            }
            store_settled(at + offsetof(TtDsv41XsliceTail, nonce), nonce);
        }
    };
    // The pieces of `pieces` (bit i user i's row, bit `users` the tails), each pump's in piece order and none
    // waiting on another's. False when a claim is lost.
    const auto send = [&](uint32_t pieces) {
        uint32_t count[TT_EP32_PUMP_NEXT], pending[TT_EP32_PUMP_NEXT], left = 0u;
        for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
            count[q] = 0u;
            pending[q] = 0u;
        }
        for (uint32_t bits = pieces; bits; bits &= bits - 1u) {
            const uint32_t i = uint32_t(__builtin_ctz(bits));
            for (uint32_t q = 0; q < job.pumps.count; ++q) {
                count[q] += to[i].dests[q] ? 1u : 0u;
                pending[q] |= to[i].dests[q] ? 1u << i : 0u;
                left |= pending[q];
            }
        }
        if (!dsv41_claim(job.pumps, p, count)) {
            return false;
        }
        while (left) {
            left = 0u;
            for (uint32_t q = 0; q < job.pumps.count; ++q) {
                while (pending[q] && dsv41_room(job.pumps, p, q)) {
                    const uint32_t i = uint32_t(__builtin_ctz(pending[q]));
                    const bool row = i < users;
                    const uint32_t stage =
                        TT_DSV41_OWNER_PIECE_TAILS_ADDR + (i * TT_EP32_PUMP_NEXT + q) * TT_DSV41_PIECE_STAGE_BYTES;
                    const uint32_t src = row ? dsv41_owner_row(i) : TT_DSV41_OWNER_CLAIMS_ADDR;
                    const uint32_t bytes = row ? TT_DSV41_ROW_BYTES : users * tail_bytes;
                    dsv41_stage(job.pumps, p, q, stage, TT_DSV41_PIECE_ROW, to[i].dests[q], nonce, job.owner, i,
                                row ? TT_DSV41_FARM_PIECE_ROW : TT_DSV41_FARM_PIECE_TAILS, nullptr);
                    dsv41_put_runs(
                        job.pumps, p, q, &src, 1u, [=](uint32_t) { return bytes; }, stage, TT_DSV41_PIECE_STAGE_BYTES,
                        DSV41_OWNER_BUF, DSV41_OWNER_PUMP_ID);
                    pending[q] &= pending[q] - 1u;
                }
                left |= pending[q];
            }
        }
        return true;
    };
    uint32_t rows = 0u;
    bool tailed = false;
    while (rows != all || !tailed) {
        owner_send_ag8(job, p, s);
        FENCE();
        uint32_t routed = 0u, handed = 0u;
        for (uint32_t u = 0; u < users; ++u) {
            routed |= uint32_t(routes[u].nonce == nonce) << u;
            handed |= uint32_t(ready_layer[u] == nonce) << u;
        }
        const uint32_t early = handed & ~rows;
        const bool tails = !tailed && routed == all;
        if (tails) {
            *(volatile uint32_t *)(TT_DSV41_OWNER_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u + 12u) =
                wall_clock();
            stage_tails();
        }
        if (live && (early || tails) && !send(early | uint32_t(tails) << users)) {
            return;
        }
        rows |= early;
        tailed |= tails;
    }
    noc_wait_done(NOC1_BASE, DSV41_OWNER_ID);
    noc_wait_accepted(NOC1_BASE, DSV41_OWNER_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_OWNER_PUMP_ID)) {
    }
    *(volatile uint32_t *)(TT_DSV41_OWNER_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u) = wall_clock();
}

#endif
// The owner's dispatch, on its TRISC0 (TtDsv41OwnerJob): layer by layer, its users' rows as BRISC hands them over
// (owner_hand). Once every user's route of the layer is in, its counts go (owner_send_counts), ahead of the rows that
// waited for a route. For each new batch the rows to other chips go first, a row piece a (user, first hop) through the
// pumps, each pump's in user order and none waiting on another's; then those to this chip's teams by the landing
// protocol, their claims first, each row with its tail as one broadcast to the team, or parked when its claim is past
// the team's slots (owner_park). Between batches it sends the AG8
// pieces BRISC has readied (owner_send_ag8). The counts and the rows out are profiled, and its last word to BRISC ends
// the job.
static void owner_dispatch(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t local, uint32_t layer, OwnerSent &s) {
    const Dsv41Caster caster{NOC1_BASE, NOC_WRITE_BUF, broadcast_id, local};
    const uint32_t nonce = tt_nonce_add(job.nonce, layer), all = low_bits(job.users);
    const volatile uint32_t *ready_layer = (const volatile uint32_t *)TT_DSV41_OWNER_READY_ADDR;
    const volatile TtDsv41Route *routes = (const volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR;
    // A bench's hold of the first user's rows of this layer (TtDsv41Hold), the launch's.
    const volatile TtDsv41Hold &hold = *(const volatile TtDsv41Hold *)TT_DSV41_OWNER_HOLD_ADDR;
    const uint32_t hold_cycles = hold.nonce == nonce ? hold.cycles : 0u;
#if TT_DSV41_LOWLAT
    if (owner_farm()) {
        owner_dispatch_farm(job, p, layer, s);
        return;
    }
#endif
    uint32_t sent = 0, counted_at = 0;
    bool counted = false;
    OwnerUser users[TT_DSV41_OWNER_USERS];
    while (sent != all) {
        owner_send_ag8(job, p, s);
        FENCE();
        uint32_t routed = 0, ready = 0, count[TT_EP32_PUMP_NEXT];
        for (uint32_t u = 0; u < job.users; ++u) {
            routed |= uint32_t(routes[u].nonce == nonce) << u;
            ready |= uint32_t(!(sent >> u & 1u) && ready_layer[u] == nonce) << u;
        }
        ready &= routed;
        if (!counted && routed == all) {
            owner_send_counts(job, p, local, layer, nonce);
            counted_at = wall_clock();
            *(volatile uint32_t *)(TT_DSV41_OWNER_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u + 12u) =
                counted_at;
            counted = true;
        }
        if (hold_cycles && (!counted || wall_clock() - counted_at < hold_cycles)) {
            ready &= ~1u;
        }
        for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
            count[q] = 0u;
        }
        for (uint32_t bits = ready; bits; bits &= bits - 1u) {
            const uint32_t u = uint32_t(__builtin_ctz(bits));
            owner_user(job, u, layer, users[u]);
            for (uint32_t q = 0; q < job.pumps.count; ++q) {
                count[q] += users[u].dests[q] ? 1u : 0u;
            }
        }
        if (!dsv41_claim(job.pumps, p, count)) {
            return;
        }
        for (uint32_t i = 0; i < job.users * TT_DSV41_TOP_K; ++i) {
            const uint32_t e = users[i / TT_DSV41_TOP_K].expert[i % TT_DSV41_TOP_K];
            if ((ready >> (i / TT_DSV41_TOP_K) & 1u) && e / TT_DSV41_CHIP_EXPERTS == job.chip) {
                store_settled(TT_DSV41_OWNER_CLAIMS_ADDR + 16u * i, DSV41_UNCLAIMED);
                noc_atomic_increment(NOC1_BASE, local, job.team_coord[e % TT_DSV41_CHIP_EXPERTS],
                                     dsv41_slot_count_addr(nonce), TT_DSV41_OWNER_CLAIMS_ADDR + 16u * i,
                                     DSV41_OWNER_ID);
            }
        }
        // Each pump's next user, from its bits left in `pending`.
        uint32_t pending[TT_EP32_PUMP_NEXT], left = 0;
        for (uint32_t q = 0; q < job.pumps.count; ++q) {
            pending[q] = 0u;
            for (uint32_t bits = ready; bits; bits &= bits - 1u) {
                const uint32_t u = uint32_t(__builtin_ctz(bits));
                pending[q] |= users[u].dests[q] ? 1u << u : 0u;
            }
            left |= pending[q];
        }
        while (left) {
            left = 0u;
            for (uint32_t q = 0; q < job.pumps.count; ++q) {
                while (pending[q] && dsv41_room(job.pumps, p, q)) {
                    const uint32_t u = uint32_t(__builtin_ctz(pending[q]));
                    const uint32_t stage =
                        TT_DSV41_OWNER_PIECE_TAILS_ADDR + (u * TT_EP32_PUMP_NEXT + q) * TT_DSV41_PIECE_STAGE_BYTES;
                    uint32_t experts[4];
                    for (uint32_t w = 0; w < 3u; ++w) {
                        experts[w] = users[u].expert[2u * w] | users[u].expert[2u * w + 1u] << 16;
                    }
                    experts[3] = PHYS_RD32(dsv41_row_scale_addr(dsv41_owner_row(u)));
                    dsv41_stage(job.pumps, p, q, stage, TT_DSV41_PIECE_ROW, users[u].dests[q], nonce, job.owner, u, 0u,
                                experts);
                    // The row, then the user's route from where it lies, onto the piece's squares area.
                    static_assert(sizeof(TtDsv41Route) == TT_DSV41_PIECE_SQUARES_BYTES);
                    const uint32_t runs[2] = {dsv41_owner_row(u), (uint32_t)&routes[u]};
                    dsv41_put_runs(
                        job.pumps, p, q, runs, 2u,
                        [](uint32_t i) { return i ? uint32_t(sizeof(TtDsv41Route)) : TT_DSV41_ROW_BYTES; }, stage,
                        TT_DSV41_PIECE_STAGE_BYTES, DSV41_OWNER_BUF, DSV41_OWNER_PUMP_ID);
                    pending[q] &= pending[q] - 1u;
                }
                left |= pending[q];
            }
        }
        for (uint32_t i = 0; i < job.users * TT_DSV41_TOP_K; ++i) {
            if (!(ready >> (i / TT_DSV41_TOP_K) & 1u)) {
                continue;
            }
            const uint32_t u = i / TT_DSV41_TOP_K, k = i % TT_DSV41_TOP_K, e = users[u].expert[k];
            if (e / TT_DSV41_CHIP_EXPERTS != job.chip) {
                continue;
            }
            const uint32_t t = e % TT_DSV41_CHIP_EXPERTS;
            const uint32_t claimed =
                dsv41_claimed(NOC1_BASE, NOC_ATOMIC_BUF, DSV41_OWNER_ID, TT_DSV41_OWNER_CLAIMS_ADDR + 16u * i);
            if (claimed == DSV41_UNCLAIMED || !dsv41_claim_placed(dsv41_claim_index(claimed))) {
                return;
            }
            const uint32_t row = dsv41_owner_row(u);
            dsv41_stage_tail(row, nonce, std::bit_cast<uint32_t>(routes[u].weight[k]), job.owner, u, k);
            dsv41_place_row(caster, job.team_rect[t], job.team_tiles[t], nonce, t, claimed, row,
                            TT_DSV41_OWNER_EARLY_STAGE_ADDR, owner_park_write,
                            [&](uint32_t parked) { owner_park(job, local, nonce, t, parked, row); });
        }
        sent |= ready;
    }
    noc_wait_done(NOC1_BASE, DSV41_OWNER_ID);
    noc_wait_accepted(NOC1_BASE, DSV41_OWNER_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_OWNER_PUMP_ID)) {
    }
    *(volatile uint32_t *)(TT_DSV41_OWNER_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u) = wall_clock();
}

#if defined(TT_FW_PREFILL)
// The prefill image's dispatch of a layer, by expert (dsv41_prefill_fw.cpp).
static void pf_dispatch(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t local, uint32_t layer, OwnerSent &s);
// Its TRISC0 through a layer (the order rule's parked word).
static void pf_parked(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t nonce, OwnerSent &s);
#endif

extern "C" void dsv41_owner_tx_main() {
    TtDsv41OwnerJob job;
    copy_words(&job, (const volatile TtDsv41OwnerJob *)mailbox_pop(MAILBOX_BRISC), sizeof(job));
    const uint32_t local = noc_local_coord(NOC1_BASE);
    noc_reserve_ordered_unacked_writes(NOC1_BASE, DSV41_OWNER_BUF, local);
    Dsv41Producer producer =
        dsv41_producer(TT_DSV41_OWNER_PUMP_LINES_ADDR, NOC1_BASE, DSV41_OWNER_ID, DSV41_OWNER_CREDIT_ID);
    OwnerSent sent;
    for (uint32_t j = 0; j < TT_DSV41_OWNER_AG8_PIECES; ++j) {
        sent.ag8[j] = job.nonce;
        sent.attn[j] = job.nonce;
        sent.hc.sent[j] = job.nonce;
        sent.candidates.sent[j] = job.nonce;
    }
    sent.freed = job.members_tiles * dsv41_before(job.step_ends, [](uint32_t kind) -> uint32_t {
                     return dsv41_kind_job<TtDsv41OwnerJob>(kind).layers;
                 });
#if defined(TT_FW_PREFILL)
    // Under the pipelined front a layer's x_attn is one pair's of every slot: no piece waits for a pair before it.
    sent.shape = pf_fronts_shape(job.chip_users, job.user_rows, job.bench_wave_rows);
#else
    sent.shape = dsv41_bench_shape(job.chip_users, job.user_rows, job.bench_wave_rows);
#endif
    sent.credited = sent.shape.block_rows * dsv41_before(job.step_ends, [](uint32_t kind) {
                        const volatile TtDsv41OwnerJob &of = dsv41_kind_job<TtDsv41OwnerJob>(kind);
                        return dsv41_windows(of.layers, of.step_ends);
                    });
    sent.hc.layer = 0u;
    sent.candidates.layer = 0u;
    for (uint32_t layer = dsv41_first_units(job.step_ends); layer < job.layers; ++layer) {
#if defined(TT_FW_PREFILL)
        pf_dispatch(job, producer, local, layer, sent);
#else
        owner_dispatch(job, producer, local, layer, sent);
#endif
    }
    // The pieces of the rows past the last window, which the check reads, the last pass's x_attn (a step's end's x
    // out) and the last partials and candidates.
    const uint32_t windows = dsv41_windows(job.layers, job.step_ends);
    const uint32_t last = tt_nonce_add(job.nonce, job.layers),
                   last_rows = tt_nonce_add(job.nonce, dsv41_fed_pass(windows - 1u));
#if defined(TT_FW_PREFILL)
    // A group's hand-offs past the last dispatch, each the columns the next is written over.
    for (uint32_t layer = job.layers; layer + 1u < dsv41_fed_pass(windows); ++layer) {
        pf_parked(job, producer, tt_nonce_add(job.nonce, layer), sent);
    }
#endif
#if TT_DSV41_LOWLAT
    for (uint32_t j = 0; j < dsv41_job_column_rows(job) / TT_DSV41_AG8_ROWS; ++j) {
#else
    for (uint32_t j = 0; j < dsv41_owner_column_rows(job.chip_users) / TT_DSV41_AG8_ROWS; ++j) {
#endif
        while (sent.ag8[j] != last_rows || sent.attn[j] != last) {
            owner_send_ag8(job, producer, sent);
        }
    }
    while (sent.hc.layer != job.hc_exchanges || sent.candidates.layer != windows) {
        owner_send_ag8(job, producer, sent);
    }
    noc_wait_accepted(NOC1_BASE, DSV41_OWNER_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_OWNER_PUMP_ID)) {
    }
    mailbox_push(MAILBOX_BRISC, 0u);
}

TT_TRISC_ENTRY(dsv41_owner_tx_start, dsv41_owner_tx_main);

// Whether all 8 slices of user u's row of the layer `nonce` are in.
static bool owner_row_in(uint32_t u, uint32_t nonce) {
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        if (tt_nonce_before(poll_word(dsv41_owner_row_flag(u, place)), nonce)) {
            return false;
        }
    }
    return true;
}

// Whether every one of the owner's `rows` column rows' flags shows the layer `nonce`.
static bool owner_columns_in(uint32_t rows, uint32_t nonce) {
    for (uint32_t i = 0; i < rows; ++i) {
        if (tt_nonce_before(poll_word(dsv41_owner_column_flag(i)), nonce)) {
            return false;
        }
    }
    return true;
}

// The scale of user u's row, its slices all in: the norm's inverse RMS of the x behind it, from its places' sums of
// squares (dsv41_owner_row_flag's second words) in place order, as a reducer makes it (router_scales).
static float owner_row_scale(uint32_t u) {
    return dsv41_places_scale(dsv41_owner_row_flag(u, 0u) + 4u, TT_EP32_FLAG_STRIDE);
}

// Hands user u's row, its scale `scale` kept with it, to the dispatch for the layer of the given nonce.
static void owner_hand(uint32_t u, uint32_t nonce, float scale) {
    PHYS_WR32(dsv41_row_scale_addr(dsv41_owner_row(u)), std::bit_cast<uint32_t>(scale));
    store_settled(TT_DSV41_OWNER_READY_ADDR + 4u * u, nonce);
}

// Whether the job's AG8 hops are in range: each class's (dsv41_ag8_hops_run).
static bool owner_ag8_hops_run(const volatile TtDsv41OwnerJob &job) {
    for (uint32_t c = 0; c < TT_EP32_PUMP_CLASSES; ++c) {
        if (!dsv41_ag8_hops_run(job.ag8_hops[c], job.ag8_pump[c], job.pumps.count)) {
            return false;
        }
    }
    return true;
}

// The hc_fn broadcaster's NoC 0 transactions (the owner's other traffic is on NoC 1): its DRAM reads and broadcasts.
#define DSV41_HC_READ_ID 1u
#define DSV41_HC_CAST_ID 2u

// The layer slot whose sets pass `pass` of the job's sites read (TtDsv41OwnerJob hc_slot, hc_stride).
static uint32_t dsv41_hc_pass_slot(const volatile TtDsv41OwnerJob &job, uint32_t pass) {
    return dsv41_pass_slot(job.hc_slot, dsv41_pass_layer(pass), job.hc_stride);
}

// Site `site`'s mix params of layer slot `slot` from the layer tables to every member's
// TT_DSV41_MOE_HC_PARAMS_ADDR, through `stage`:
// the 64-byte lines that hold them read whole, then the params moved to the stage's start, as a transfer's source
// and destination must agree. The summers' credits of the site before's last slots say its mixes, the params'
// readers, are made.
static void dsv41_hc_cast_params(const volatile TtDsv41OwnerJob &job, const Dsv41Caster &c, uint32_t rect,
                                 uint32_t tiles, uint32_t slot, uint32_t site, uint32_t stage) {
    constexpr uint32_t lines = (63u + sizeof(TtDsv41MhcParams) + 63u) / 64u * 64u;
    static_assert(TT_DSV41_HC_PARAMS_BYTES + lines <= TT_DSV41_HC_SLOT_BYTES);
    const uint32_t from = dsv41_dram_slot_params_addr(slot, site), at = stage + TT_DSV41_HC_PARAMS_BYTES;
    noc_read(NOC0_BASE, c.local, job.hc_coord[0], from & ~63u, at, lines, DSV41_HC_READ_ID);
    noc_wait_reads(NOC0_BASE, DSV41_HC_READ_ID);
    FENCE();
    for (uint32_t w = 0; w < sizeof(TtDsv41MhcParams) / 4u; ++w) {
        ((volatile uint32_t *)stage)[w] = ((const volatile uint32_t *)(at + from % 64u))[w];
    }
    settle(stage + sizeof(TtDsv41MhcParams) - 4u);
    dsv41_cast(c, rect, tiles, TT_DSV41_MOE_HC_PARAMS_ADDR, stage, TT_DSV41_HC_PARAMS_BYTES);
}

#if TT_DSV41_LOWLAT
// Whether the owner's launch is unrouted (TT_DSV41_OWNER_PICKS_NONE). Never the prefill image's, whose places lie
// where the picks do.
static bool owner_unrouted() {
#if defined(TT_FW_PREFILL) || defined(TT_FW_PAIRS)
    return false;
#else
    return PHYS_RD32(TT_DSV41_OWNER_PICKS_ADDR) == TT_DSV41_OWNER_PICKS_NONE || owner_farm();
#endif
#else
// The slots a stage of the hc_fn broadcaster takes in a step of the owner's job `of`: half its sites', a start's pass 0
// without an FFN site and a step's end without an attention site.
static uint32_t dsv41_hc_stage_slots(const volatile TtDsv41OwnerJob &of) {
    static_assert(TT_DSV41_HC_SLOTS % 2u == 0u);
    return (of.layers + dsv41_windows(of.layers, of.step_ends) - dsv41_first_ffn(of.step_ends)) *
           (TT_DSV41_HC_SLOTS / 2u);
#endif
}

#if TT_DSV41_LOWLAT
// The slots the members' stage `stage` of `stages` takes in a step of the owner's job `of`: of its sites' slots in
// turn (a start's pass 0 without an FFN site, a step's end without an attention site), those whose sequence is the
// stage's.
static uint32_t dsv41_hc_stage_slots(const volatile TtDsv41OwnerJob &of, uint32_t stage, uint32_t stages) {
    const auto below = [&](uint32_t end) { return (end + stages - 1u - stage) / stages; };
    return below((of.layers + dsv41_windows(of.layers, of.step_ends)) * TT_DSV41_HC_SLOTS) -
           below(dsv41_first_ffn(of.step_ends) * TT_DSV41_HC_SLOTS);
}

#endif
// The hc_fn broadcaster, the chip's first owner's NCRISC: slot s of the job's (each layer's
// TT_DSV41_HC_SLOTS of its FFN site, then of its attention site, in turn: the summers' site sequence) read from DRAM
// (TtDsv41OwnerJob hc_coord) into stage s % 2, its line the nonce s past the job's, and broadcast to the members'
// stage s % 2 once every summer has credited each earlier use of that stage; then its done line. Each stage keeps its
// own count: one count of both would let fast summers' credits stand in for a slow one's. A layer's FFN slots wait
// for the owner to hand its first user's row of the layer: cast during the sums and AG8, they slowed the chain
// (measured, C1024). Its attention slots follow the summers' credits alone: their dots run under the attention. A
// site's params go ahead of its first slot, through the other stage (dsv41_hc_cast_params); not on the prefill
// image, whose mixes the column owners make (sum_record_mixer_main, which reads them itself). A pass's slots and
// params are its layer slot's (dsv41_hc_pass_slot).
extern "C" void dsv41_hc_cast_main() {
    const volatile TtDsv41OwnerJob &job = *(const volatile TtDsv41OwnerJob *)PHYS_RD32(TT_DSV41_OWNER_HC_JOB_ADDR);
    // A step's end has no attention site.
    const uint32_t local = noc_local_coord(NOC0_BASE),
                   slots = (job.layers + dsv41_windows(job.layers, job.step_ends)) * TT_DSV41_HC_SLOTS;
    static_assert(TT_DSV41_SITES == 2u);
    const uint32_t rect = tt_noc_rect_swap(job.members_rect), tiles = job.members_tiles, summers = job.hc_summers;
    const Dsv41Caster c{NOC0_BASE, NOC_WRITE_BUF, DSV41_HC_CAST_ID, local};
    // A start's pass 0 has no FFN site.
    const uint32_t first = dsv41_first_ffn(job.step_ends) * TT_DSV41_HC_SLOTS;
#if TT_DSV41_LOWLAT
    // An unrouted launch's members hold the slots in more stages (dsv41_hc_member_stage), and none of its casts meets
    // a dispatch: a layer's FFN slots wait for no row.
    const bool unrouted = owner_unrouted();
    const uint32_t stages = dsv41_hc_stages(unrouted), credits_addr = dsv41_owner_hc_credits(unrouted);
    // The summers' credits of each stage in the launch's steps before this one.
    uint32_t credited[TT_DSV41_HC_UNROUTED_STAGES];
    for (uint32_t stage = 0; stage < stages; ++stage) {
        credited[stage] = dsv41_before(job.step_ends, [&](uint32_t kind) {
            return dsv41_hc_stage_slots(dsv41_kind_job<TtDsv41OwnerJob>(kind), stage, stages);
        });
    }
    // A stage's credits count once every summer has credited the step's slots of slot s - back's stage through it. A
    // count a stage, not a parity: with more stages than two a summer credits slots ahead of another's, and its
    // credits of a later slot of a parity would stand in for the other's of an earlier one, whose stage the cast
    // would then take from under it.
    const auto credits = [&](uint32_t s, uint32_t back) {
        return summers * (credited[(s + stages - back % stages) % stages] +
                          (s < first + back ? 0u : (s - back - first) / stages + 1u));
    };
    const auto credits_of = [&](uint32_t s) { return poll_word(credits_addr + s % stages * 4u); };
    static_assert(TT_DSV41_HC_UNROUTED_STAGES % 2u == 0u &&
                  (TT_DSV41_HC_UNROUTED_STAGES == 2u || TT_DSV41_HC_UNROUTED_STAGES < TT_DSV41_HC_SLOTS));
#else
    // The summers' credits of a stage in the launch's steps before this one.
    const uint32_t credited = dsv41_before(
        job.step_ends, [](uint32_t kind) { return dsv41_hc_stage_slots(dsv41_kind_job<TtDsv41OwnerJob>(kind)); });
#endif
    for (uint32_t s = first; s < slots; ++s) {
        const uint32_t stage = TT_DSV41_OWNER_HC_STAGES_ADDR + s % 2u * TT_DSV41_HC_STAGE_BYTES;
        const uint32_t k = s % TT_DSV41_HC_SLOTS, q = s / TT_DSV41_HC_SLOTS, site = q % TT_DSV41_SITES;
        const uint32_t slot = dsv41_hc_pass_slot(job, q / TT_DSV41_SITES);
        // An FFN site's slots wait for the rows the pass before fed (dsv41_fed_pass), not for a group ahead's.
#if defined(TT_FW_PREFILL)
        // But under W + N, where they follow the summers' credits alone: the summers take them under their units,
        // ahead of the phase B that feeds those rows (pf_hc_before_closed).
        while (!pf_under && k == 0u && site == TT_DSV41_SITE_FFN &&
               tt_nonce_before(poll_word(TT_DSV41_OWNER_READY_ADDR),
                               tt_nonce_add(job.nonce, dsv41_fed_pass(q / TT_DSV41_SITES - 1u)))) {
        }
#else
#if TT_DSV41_LOWLAT
        while (!unrouted && k == 0u && site == TT_DSV41_SITE_FFN &&
#else
        while (k == 0u && site == TT_DSV41_SITE_FFN &&
#endif
               tt_nonce_before(poll_word(TT_DSV41_OWNER_READY_ADDR),
                               tt_nonce_add(job.nonce, dsv41_fed_pass(q / TT_DSV41_SITES - 1u)))) {
        }
#endif
        noc_read(NOC0_BASE, local, job.hc_coord[k % TT_DSV41_HC_CHANNELS],
                 dsv41_dram_slot_hc_addr(slot, site) + k / TT_DSV41_HC_CHANNELS * TT_DSV41_HC_SLOT_BYTES, stage,
                 TT_DSV41_HC_SLOT_BYTES, DSV41_HC_READ_ID);
        noc_wait_reads(NOC0_BASE, DSV41_HC_READ_ID);
        store_settled(stage + TT_DSV41_HC_SLOT_BYTES, tt_nonce_add(job.nonce, s));
#if TT_DSV41_LOWLAT
        while (credits_of(s) < credits(s, stages)) {
#else
        while (poll_word(TT_DSV41_OWNER_HC_CREDITS_ADDR + s % 2u * 4u) < summers * (credited + (s - first) / 2u)) {
#endif
        }
#if TT_DSV41_LOWLAT
        // With more stages than two a site's first slots are in before the site before's mixes, whose params its
        // own replace. An FFN site's go ahead so (few casts meet the layer's FFN half) and its params follow the
        // credit of its first slot, which a summer gives past those mixes. An attention site's first slot follows
        // the FFN site's last slot's credit, which its mixes give: its dots wait for the FFN site anyway.
        const bool ahead = stages != 2u && site == TT_DSV41_SITE_FFN;
        while (stages != 2u && !ahead && k == 0u && s != first && credits_of(s - 1u) < credits(s, 1u)) {
        }
#endif
#if !defined(TT_FW_PREFILL)
#if TT_DSV41_LOWLAT
        if (k == (ahead ? stages : 0u)) {
#else
        if (k == 0u) {
#endif
            dsv41_hc_cast_params(job, c, rect, tiles, slot, site,
                                 TT_DSV41_OWNER_HC_STAGES_ADDR + (s + 1u) % 2u * TT_DSV41_HC_STAGE_BYTES);
        }
#endif
#if TT_DSV41_LOWLAT
        dsv41_cast(c, rect, tiles, dsv41_hc_member_stage(unrouted, s), stage, TT_DSV41_HC_CAST_BYTES);
#else
        dsv41_cast(c, rect, tiles, TT_DSV41_MOE_HC_STAGES_ADDR + s % 2u * TT_DSV41_HC_STAGE_BYTES, stage,
                   TT_DSV41_HC_CAST_BYTES);
#endif
    }
    store_settled(TT_DSV41_OWNER_HC_DONE_ADDR, job.nonce);
    for (;;) {
    }
}

TT_NCRISC_ENTRY(dsv41_hc_cast_start, dsv41_hc_cast_main);

// Candidate c of place p as a route ranks it (TtDsv41Ranked), a place scoring `experts` experts
// (dsv41_slot_place_experts): one past them, a pad of its tile, is no expert (TT_DSV41_NO_SLOT).
static TtDsv41Ranked dsv41_ranked(const volatile TtDsv41Candidate &c, uint32_t p, uint32_t experts) {
    const uint32_t high = c.key & ~63u, e = dsv41_router_key_expert(c.key);
    return {((high >> 31 ? ~high : high | 0x80000000u) & ~63u) | (TT_DSV41_BLOCK_CHIPS - 1u - p),
            e < experts ? p * experts + e : TT_DSV41_NO_SLOT, c.score};
}

// Place p's candidates of user u in buffer `buffer` merged into the user's running top 6 (the first place's taken as
// they are), a place scoring `experts` experts.
static void owner_merge(uint32_t buffer, uint32_t p, uint32_t u, bool first, uint32_t experts) {
    const volatile TtDsv41Candidate *in = (const volatile TtDsv41Candidate *)dsv41_route_candidates(buffer, p, u);
    volatile TtDsv41Ranked *run = (volatile TtDsv41Ranked *)TT_DSV41_OWNER_ROUTE_RUNNING_ADDR + u * TT_DSV41_TOP_K;
    TtDsv41Ranked out[TT_DSV41_TOP_K], a = {0u, 0u, 0.0f}, b = dsv41_ranked(in[0], p, experts);
    uint32_t i = 0, j = 0;
    if (!first) {
        a = {run[0].order, run[0].expert, run[0].score};
    }
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        if (first || b.order > a.order) {
            out[k] = b;
            b = dsv41_ranked(in[++j], p, experts);
        } else {
            out[k] = a;
            if (++i < TT_DSV41_TOP_K) {
                a = {run[i].order, run[i].expert, run[i].score};
            }
        }
    }
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        run[k].order = out[k].order;
        run[k].expert = out[k].expert;
        run[k].score = out[k].score;
    }
}

// The entry of release expert e among a layer slot's `entries` places `list` (in the order of their experts), found by
// halving; `entries` when it has none.
static uint32_t owner_placed_at(const volatile TtDsv41Placed *list, uint32_t entries, uint32_t e) {
    uint32_t low = 0u, high = entries;
    while (low < high) {
        const uint32_t mid = (low + high) / 2u;
        if (list[mid].expert < e) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    return low < entries && list[low].expert == e ? low : entries;
}

// The slot that holds release expert e's strips in layer slot `slot` (the owner's places, dsv41_owner_placed): its
// entry's, or its own. The places are the backbone's layers': a drafter's stage's expert is in its own slot
// (dsv41_draft_expert_slot).
static uint32_t owner_placed(uint32_t slot, uint32_t e) {
#ifdef TT_FW_PREFILL
    // Under the route word the prefill placement's total tables (TtDsv41PfPlaces).
    const volatile TtDsv41PfPlaces &places = *(const volatile TtDsv41PfPlaces *)TT_DSV41_OWNER_PICKS_ADDR;
    const uint32_t table = slot - places.first;
    if (places.route == TT_DSV41_OWNER_PICKS_ROUTE && table >= places.slots) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return TT_DSV41_NO_SLOT;
    }
    if (places.route == TT_DSV41_OWNER_PICKS_ROUTE) {
        return dsv41_pf_place_of(*(const volatile uint32_t *)dsv41_pf_placed(table, e), e);
    }
#endif
    if (slot >= TT_DSV41_OWNER_PLACED_LAYERS) {
        return dsv41_draft_expert_slot(e);
    }
    const uint32_t entries = *(const volatile uint32_t *)(TT_DSV41_OWNER_PICKS_ADDR + 4u);
    const volatile TtDsv41Placed *list = (const volatile TtDsv41Placed *)dsv41_owner_placed(slot, entries);
    const uint32_t at = owner_placed_at(list, entries, e);
    return at < entries ? list[at].slot : e;
}

// Whether a routes launch's places are a permutation of `experts` experts a layer slot: no more entries than the
// area holds, a layer slot's in the order of their experts with the unused ones last, and its slots those experts'
// own, each once.
static bool owner_places_run(uint32_t experts) {
    const uint32_t entries = *(const volatile uint32_t *)(TT_DSV41_OWNER_PICKS_ADDR + 4u);
    if (*(const volatile uint32_t *)TT_DSV41_OWNER_PICKS_ADDR != TT_DSV41_OWNER_PICKS_ROUTE) {
        return true;
    }
#ifdef TT_FW_PREFILL
    // The prefill placement's total tables: every expert's slot (dsv41_pf_slot) a held expert's of one of the job's
    // chips, a chip the owners' table names.
    const volatile TtDsv41PfPlaces &places = *(const volatile TtDsv41PfPlaces *)TT_DSV41_OWNER_PICKS_ADDR;
    if (places.slots == 0u || places.slots > TT_DSV41_PF_PLACED_SLOTS) {
        return false;
    }
    for (uint32_t i = 0; i < places.slots * TT_DSV41_EXPERTS; ++i) {
        const uint32_t e = i % TT_DSV41_EXPERTS;
        const uint32_t placed =
            dsv41_pf_place_of(*(const volatile uint32_t *)dsv41_pf_placed(i / TT_DSV41_EXPERTS, e), e);
        if (placed >= dsv41_pf_slot(experts / TT_DSV41_CHIP_EXPERTS, 0u) ||
            !dsv41_pf_owner_counts(placed / TT_DSV41_PF_HELD * TT_DSV41_CHIP_OWNERS)) {
            return false;
        }
    }
    return true;
#endif
    if (entries > TT_DSV41_PLACED_ENTRIES) {
        return false;
    }
    for (uint32_t i = 0; i < TT_DSV41_OWNER_PLACED_LAYERS * entries; ++i) {
        const volatile TtDsv41Placed *list = (const volatile TtDsv41Placed *)dsv41_owner_placed(i / entries, entries);
        const uint32_t at = i % entries, expert = list[at].expert, slot = list[at].slot;
        if (expert == TT_DSV41_PLACED_NONE && slot == TT_DSV41_PLACED_NONE) {
            continue;
        }
        if (expert >= experts || (at && list[at - 1u].expert >= expert) ||
            owner_placed_at(list, entries, slot) == entries) {
            return false;
        }
        for (uint32_t before = 0; before < at; ++before) {
            if (list[before].slot == slot) {
                return false;
            }
        }
    }
    return true;
}

// User u's route from its running top 6, its first ranks the experts a row of layer slot `slot` is routed to
// (dsv41_slot_top_k): its experts, their weights (its scores over their sum in rank order, times
// TT_DSV41_ROUTE_SCALE), their slots of the layer slot, then the layer's nonce. A rank past them has no expert
// (TT_DSV41_NO_SLOT) and a weight of zero. A routed rank that is a tile's pad (the layer slot's router is not its
// own) fails TT_EP32_ERROR_JOB.
static void owner_route_user(uint32_t u, uint32_t nonce, uint32_t slot) {
    volatile TtDsv41Route &route = ((volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR)[u];
    const volatile TtDsv41Ranked *run =
        (const volatile TtDsv41Ranked *)TT_DSV41_OWNER_ROUTE_RUNNING_ADDR + u * TT_DSV41_TOP_K;
    const uint32_t top_k = dsv41_slot_top_k(slot);
    float score[TT_DSV41_TOP_K], sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        if (run[k].expert == TT_DSV41_NO_SLOT) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        route.expert[k] = run[k].expert;
        route.slot[k] = uint16_t(owner_placed(slot, run[k].expert));
        score[k] = run[k].score;
        sum = k ? sum + score[k] : score[k];
    }
    const float scale = rv32f_recip_approx(sum) * TT_DSV41_ROUTE_SCALE;
    for (uint32_t k = 0; k < top_k; ++k) {
        route.weight[k] = score[k] * scale;
    }
    for (uint32_t k = top_k; k < TT_DSV41_TOP_K; ++k) {
        route.expert[k] = TT_DSV41_NO_SLOT;
        route.slot[k] = uint16_t(TT_DSV41_NO_SLOT);
        route.weight[k] = 0.0f;
    }
    route.nonce = nonce;
}

#if TT_DSV41_LOWLAT
// An owner's users: half its chip's rows where the chip homes rows of the launch, none where it homes none (its
// owners then hold their column rows alone).
static uint32_t owner_home_users(const volatile TtDsv41OwnerJob &job) {
    return job.place < dsv41_homes_of(job.bench_wave_rows) ? job.chip_users / TT_DSV41_CHIP_OWNERS : 0u;
}

#endif
// The dispatcher's routing: the router layer it routes next and the places whose candidates it has merged.
struct OwnerRouting {
    uint32_t layer, merged;
};

// Whether the owner's users' routes of router layer `layer` are made: each place's candidates merged once its groups'
// flags show the layer, the last place's a user at a time with that user's route (owner_route_user).
static bool owner_route(const volatile TtDsv41OwnerJob &job, OwnerRouting &r) {
    // The route's nonce and slot are those of the pass it feeds (dsv41_fed_pass). Decode's as they were, word for
    // word: its images keep their bytes.
#if defined(TT_FW_PREFILL)
    const uint32_t fed = dsv41_fed_pass(r.layer);
    const uint32_t buffer = r.layer % 2u, nonce = tt_nonce_add(job.nonce, fed), all = low_bits(TT_DSV41_BLOCK_CHIPS),
                   group = dsv41_route_group_users(
                       job.users, dsv41_launch_wave_rows(job.chip_users, dsv41_image_bench_wave(job.bench_wave_rows)));
    const uint32_t slot = dsv41_pass_slot(job.hc_slot, dsv41_pass_layer(fed), job.hc_stride);
#else
    const uint32_t buffer = r.layer % 2u, nonce = tt_nonce_add(job.nonce, r.layer + 1u),
                   all = low_bits(TT_DSV41_BLOCK_CHIPS),
                   group = dsv41_route_group_users(
                       job.users, dsv41_launch_wave_rows(job.chip_users, dsv41_image_bench_wave(job.bench_wave_rows)));
    const uint32_t slot = dsv41_pass_slot(job.hc_slot, dsv41_pass_layer(r.layer + 1u), job.hc_stride);
#endif
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        bool in = !(r.merged >> p & 1u);
        for (uint32_t g = 0; in && g * group < job.users; ++g) {
            in = poll_word(dsv41_route_flag(buffer, p, g)) == nonce;
        }
        if (!in) {
            continue;
        }
        const bool last = (r.merged | 1u << p) == all;
        if (last) {
            *(volatile uint32_t *)(TT_DSV41_OWNER_ROUTE_STAMPS_ADDR + r.layer % TT_DSV41_MOE_PROFILE_PASSES * 16u) =
                wall_clock();
        }
#if defined(TT_FW_PREFILL)
        // A user past the prompt's end takes no rank (dsv41_pf_row_none).
        const uint32_t none = last ? pf_users_none(job) : 0u;
#endif
        for (uint32_t u = 0; u < job.users; ++u) {
            owner_merge(buffer, p, u, !r.merged, dsv41_slot_place_experts(slot));
#if defined(TT_FW_PREFILL)
            if (none >> u & 1u) {
                pf_route_none(u, nonce);
                continue;
            }
#endif
            if (last) {
                owner_route_user(u, nonce, slot);
            }
        }
        r.merged |= 1u << p;
    }
    return r.merged == all;
}

// The routes of the router layers before `layers`, stamping each layer (TT_DSV41_OWNER_ROUTE_STAMPS_ADDR): all of
// them with `wait`, else at most one pass over the places' flags, so that rows are handed between.
static void owner_routes(const volatile TtDsv41OwnerJob &job, OwnerRouting &r, uint32_t layers, bool wait) {
    while (r.layer < layers) {
        if (owner_route(job, r)) {
            *(volatile uint32_t *)(TT_DSV41_OWNER_ROUTE_STAMPS_ADDR + r.layer % TT_DSV41_MOE_PROFILE_PASSES * 16u +
                                   4u) = wall_clock();
            ++r.layer;
            r.merged = 0u;
        } else if (!wait) {
            return;
        }
    }
}

// The dealer's broadcasts, its writes and its reads of the teams' taken lines, on NoC 0 (an owner's TRISC0 holds NoC
// 1's initiators).
#define DSV41_DEAL_CAST_ID 7u
#define DSV41_DEAL_WRITE_ID 9u
#define DSV41_DEAL_READ_ID 8u

// Whether each of `owners` owners' counts of the layer `nonce` are in (dsv41_deal_count).
static bool dealer_counts_in(uint32_t owners, uint32_t nonce) {
    FENCE();
    for (uint32_t o = 0; o < owners; ++o) {
        if (PHYS_RD32(dsv41_deal_count(nonce, o)) != nonce) {
            return false;
        }
    }
    return true;
}

// The chip's experts' rows of the layer `nonce`, each the sum of `owners` owners' counts: a marker's rows are 12
// bytes in three words, added two byte lanes at a time (an owner's rows of an expert are below 256, 64 owners' below
// 65,536).
static void dealer_sum(uint32_t owners, uint32_t nonce, uint16_t *rows) {
    static_assert(TT_DSV41_CHIP_EXPERTS == 12u && offsetof(TtDsv41Marker, rows) == 4u &&
                  TT_DSV41_MOE_MAX_OWNERS * 255u < 65536u);
    uint32_t even[3] = {0u, 0u, 0u}, odd[3] = {0u, 0u, 0u};
    for (uint32_t o = 0; o < owners; ++o) {
        const volatile uint32_t *words = (const volatile uint32_t *)(dsv41_deal_count(nonce, o) + 4u);
        for (uint32_t w = 0; w < 3u; ++w) {
            const uint32_t word = words[w];
            even[w] += word & 0x00FF00FFu;
            odd[w] += word >> 8 & 0x00FF00FFu;
        }
    }
    for (uint32_t w = 0; w < 3u; ++w) {
        rows[4u * w] = uint16_t(even[w]);
        rows[4u * w + 1u] = uint16_t(odd[w]);
        rows[4u * w + 2u] = uint16_t(even[w] >> 16);
        rows[4u * w + 3u] = uint16_t(odd[w] >> 16);
    }
}

// The line `line` staged at `at`, its nonce last.
static void dealer_stage_line(uint32_t at, const TtDsv41DealLine &line) {
    copy_words((void *)(at + 4u), (const uint8_t *)&line + 4u, uint32_t(sizeof(line)) - 4u);
    store_settled(at, line.seq);
}

// The chip's sequence at the dealer: the launch's nonce, the place of the layer's first lines, where every team's
// sequence is at its start, the place past the layer's lines, and each team's places taken as its member 0 last
// showed (TT_DSV41_MOE_TAKEN_ADDR).
struct DealerSeq {
    uint32_t start, next, end;
    uint32_t taken[TT_DSV41_CHIP_EXPERTS];
};

// Reads every team's taken line, in flight.
static void dealer_read_taken(const volatile TtDsv41OwnerJob &job, uint32_t local) {
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        noc_read(NOC0_BASE, local, job.team_coord[t], TT_DSV41_MOE_TAKEN_ADDR, TT_DSV41_OWNER_DEAL_TAKEN_ADDR + t * 16u,
                 16u, DSV41_DEAL_READ_ID);
    }
}

// The teams' places taken off the lines read (dealer_read_taken), once they are in. A team that shows fewer than
// before or more than the layer's lines reach fails TT_EP32_ERROR_JOB.
static bool dealer_taken(DealerSeq &s) {
    noc_wait_reads(NOC0_BASE, DSV41_DEAL_READ_ID);
    FENCE();
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        const uint32_t taken = (PHYS_RD32(TT_DSV41_OWNER_DEAL_TAKEN_ADDR + t * 16u) - s.start) & TT_NONCE_COUNT_MASK;
        if (taken < s.taken[t] || taken > s.end) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
        s.taken[t] = taken;
    }
    return true;
}

// Whether team t has taken its lines to within TT_DSV41_MOE_LINES_AHEAD places of its sequence's place `seq`, so that
// a line cast there lands on no line the team has yet to take, as of the taken lines last read. Without room the wait
// line names the place and, one up, the team (the host's hang report reads it).
static bool dealer_room(const DealerSeq &s, uint32_t t, uint32_t seq) {
    if (seq - s.taken[t] <= TT_DSV41_MOE_LINES_AHEAD) {
        return true;
    }
    PHYS_WR32(TT_DSV41_OWNER_DEAL_WAIT_ADDR, tt_nonce_add(s.start, seq));
    store_settled(TT_DSV41_OWNER_DEAL_WAIT_ADDR + 4u, t + 1u);
    return false;
}

// The teams' taken lines read again after a line found no room (dealer_room).
static bool dealer_retake(const volatile TtDsv41OwnerJob &job, DealerSeq &s, uint32_t local) {
    dealer_read_taken(job, local);
    if (!dealer_taken(s)) {
        return false;
    }
    store_settled(TT_DSV41_OWNER_DEAL_WAIT_ADDR + 4u, 0u);
    return true;
}

#if !defined(TT_FW_PREFILL)
// The teams' taken lines put back to a step's first place, its nonce `start`, by their reader at its own start of
// the step, each acknowledged, before the step's first read of them and first cast: a team's sequence begins again at
// each step's nonce, and a member takes no line before one is cast. Staged in the reads' first line. Decode's
// dealer's; the prefill image's dealer puts its own back (pf_step_begin).
static void dealer_put_taken(const volatile TtDsv41OwnerJob &job, uint32_t local, uint32_t start) {
    volatile uint32_t *line = (volatile uint32_t *)TT_DSV41_OWNER_DEAL_TAKEN_ADDR;
    line[1] = 0u;
    line[2] = 0u;
    line[3] = 0u;
    store_settled(TT_DSV41_OWNER_DEAL_TAKEN_ADDR, start);
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        noc_write(NOC0_BASE, local, job.team_coord[t], TT_DSV41_MOE_TAKEN_ADDR, TT_DSV41_OWNER_DEAL_TAKEN_ADDR, 16u,
                  DSV41_DEAL_WRITE_ID, true);
        noc_wait_done(NOC0_BASE, DSV41_DEAL_WRITE_ID);
    }
}
#endif

// Holds until team t has room for a line at its sequence's place `seq` (dealer_room).
static bool dealer_wait_room(const volatile TtDsv41OwnerJob &job, DealerSeq &s, uint32_t local, uint32_t t,
                             uint32_t seq) {
    while (!dealer_room(s, t, seq)) {
        if (!dealer_retake(job, s, local)) {
            return false;
        }
    }
    return true;
}

// A layer's deal at the dealer: its experts' rows, their deal, the layer's pass and nonce, the nonce of its first
// lines' place and the places it takes.
struct DealerLayer {
    const uint16_t *rows;
    Dsv41ChipDeal deal;
    uint32_t pass, nonce, first, places;
};

#if !defined(TT_FW_PREFILL)
// Keeps a verify's layer's rows for the host (TtDsv41DealRows).
static void dealer_keep_rows(uint32_t step_ends, const DealerLayer &l) {
    if (step_ends & TT_DSV41_STEP_DRAFT) {
        return;
    }
    volatile TtDsv41DealRows &kept =
        ((volatile TtDsv41DealRows *)TT_DSV41_OWNER_DEAL_ROWS_ADDR)[l.pass % TT_DSV41_MOE_PROFILE_PASSES];
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        kept.rows[t] = l.rows[t];
    }
    kept.nonce = l.nonce;
}
#endif

// Team t's line of its place i of the layer, staged at `at`.
static void dealer_stage(const DealerLayer &l, uint32_t at, uint32_t t, uint32_t i) {
    dealer_stage_line(at, dsv41_deal_line(l.deal, l.rows, TT_DSV41_MOE_SLOTS, TT_DSV41_MOE_HOME_ROWS, l.first, l.pass,
                                          l.places, t, i));
}

// A team and its place of a layer's lines.
struct DealerPlace {
    uint32_t team, place;
};

// Where the line of the chip's expert e's parked unit `unit` (TT_DSV41_MOE_SLOTS rows from the unit's first of its
// park) goes: its dealt team and that team's place of it.
static DealerPlace dealer_place(const DealerLayer &l, uint32_t e, uint32_t unit) {
    constexpr uint32_t slots = TT_DSV41_MOE_SLOTS, home = TT_DSV41_MOE_HOME_ROWS;
    const Dsv41Dealt to = dsv41_dealt(l.deal, slots, home, e, home + unit * slots);
    // A team whose first unit is parked has that unit's plan at its first place.
    return {to.team, to.turn + (dsv41_deal_unit(l.deal, l.rows, slots, home, to.team, 0u).unit ? 1u : 0u)};
}

// A parked unit of the layer, all in the park: its line to its team at the team's place of it, one broadcast from the
// lines' stage, whose cast is acknowledged by then.
static void dealer_cast_unit(const volatile TtDsv41OwnerJob &job, const Dsv41Caster &c, const DealerSeq &s,
                             const DealerLayer &l, DealerPlace at) {
    dealer_stage(l, TT_DSV41_OWNER_DEAL_STAGE_ADDR, at.team, at.place);
    dsv41_cast(c, tt_noc_rect_swap(job.team_rect[at.team]), job.team_tiles[at.team],
               dsv41_line_addr(TT_DSV41_MOE_LINES_ADDR, s.next + at.place, at.team), TT_DSV41_OWNER_DEAL_STAGE_ADDR,
               uint32_t(sizeof(TtDsv41DealLine)));
}

// The rows of the chip's expert e's parked unit `unit` of the layer `nonce` in the park: its casters' adds and the
// tile's own dispatcher's stores (dsv41_park_count).
static uint32_t dealer_parked(uint32_t nonce, uint32_t e, uint32_t unit) {
    FENCE();
    return PHYS_RD32(dsv41_park_count(nonce, false, e, unit)) + PHYS_RD32(dsv41_park_count(nonce, true, e, unit));
}

// That unit's counts zeroed for the next layer of the parity, once its rows are all in: no caster adds to them until
// then.
static void dealer_clear_parked(uint32_t nonce, uint32_t e, uint32_t unit) {
    PHYS_WR32(dsv41_park_count(nonce, false, e, unit), 0u);
    store_settled(dsv41_park_count(nonce, true, e, unit), 0u);
}

// Whether held expert e has parked rows in the layer and its last parked unit is whole: every claim of its rows is
// made.
static bool dealer_claims_done(const DealerLayer &l, uint32_t e) {
    constexpr uint32_t slots = TT_DSV41_MOE_SLOTS, home = TT_DSV41_MOE_HOME_ROWS;
    if (l.rows[e] <= home) {
        return false;
    }
    const uint32_t parked = l.rows[e] - home, last = (parked - 1u) / slots;
    return dealer_parked(l.nonce, e, last) == parked - last * slots;
}

// Whether held expert e's team's slot count of the layer `nonce` reads open at its member 0: both gatherers' halves
// of the layer's opening are off it.
static bool dealer_count_open(const volatile TtDsv41OwnerJob &job, uint32_t local, uint32_t e, uint32_t nonce) {
    noc_read(NOC0_BASE, local, job.team_coord[e], dsv41_slot_count_addr(nonce), TT_DSV41_OWNER_DEAL_COUNT_ADDR, 16u,
             DSV41_DEAL_READ_ID);
    noc_wait_reads(NOC0_BASE, DSV41_DEAL_READ_ID);
    return !dsv41_claim_closed(poll_word(TT_DSV41_OWNER_DEAL_COUNT_ADDR));
}

// The layer's parked units' lines, the units' rows in `parked`. A unit is in the park once its count is its rows
// (dealer_parked), which its casters add to in any order; an expert's units go in order, cast[e] of them so far, each
// line to its team (dealer_cast_unit) once the unit is in and the team has room for the line (dealer_room; else the
// unit waits for a later sweep of the experts, which reads the teams' taken lines first, so that a team's earlier
// line is never held behind a later one). Once an expert's last unit is whole its own team's slot count of the layer
// is stored closed (TT_DSV41_MOE_SLOT_COUNT_ADDR): that unit in means every claim of the layer on the team is made,
// and its line goes only after the store is acknowledged. A unit counted past its rows fails TT_EP32_ERROR_JOB.
static bool dealer_cast_units(const volatile TtDsv41OwnerJob &job, const Dsv41Caster &c, DealerSeq &s,
                              const DealerLayer &l, uint32_t &parked) {
    constexpr uint32_t slots = TT_DSV41_MOE_SLOTS, home = TT_DSV41_MOE_HOME_ROWS;
    uint32_t cast[TT_DSV41_CHIP_EXPERTS], left = 0u, closed = 0u;
    parked = 0u;
    for (uint32_t e = 0; e < TT_DSV41_CHIP_EXPERTS; ++e) {
        const uint32_t rows = l.rows[e] > home ? l.rows[e] - home : 0u;
        cast[e] = 0u;
        parked += rows;
        left += (rows + slots - 1u) / slots;
    }
    bool held = false;
    for (uint32_t e = 0; left; e = (e + 1u) % TT_DSV41_CHIP_EXPERTS) {
        if (e == 0u && held && !dealer_retake(job, s, c.local)) {
            return false;
        }
        held = held && e != 0u;
        // An expert's claims are done once its last parked unit is whole: its team's count is stored then, whatever
        // lines are held.
        if (!(closed >> e & 1u) && dealer_claims_done(l, e) && dealer_count_open(job, c.local, e, l.nonce)) {
            noc_write(NOC0_BASE, c.local, job.team_coord[e], dsv41_slot_count_addr(l.nonce),
                      TT_DSV41_OWNER_DEAL_CLOSED_ADDR, 16u, DSV41_DEAL_WRITE_ID, true);
            noc_wait_done(NOC0_BASE, DSV41_DEAL_WRITE_ID);
            closed |= 1u << e;
        }
        const uint32_t before = home + cast[e] * slots;
        if (before >= l.rows[e]) {
            continue;
        }
        const uint32_t rows = l.rows[e] - before < slots ? l.rows[e] - before : slots;
        const uint32_t in = dealer_parked(l.nonce, e, cast[e]);
        if (in > rows) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
        if (in < rows || (before + rows == l.rows[e] && !(closed >> e & 1u))) {
            continue;
        }
        const DealerPlace at = dealer_place(l, e, cast[e]);
        if (!dealer_room(s, at.team, s.next + at.place)) {
            held = true;
            continue;
        }
        dealer_cast_unit(job, c, s, l, at);
        dealer_clear_parked(l.nonce, e, cast[e]);
        ++cast[e];
        --left;
    }
    return true;
}

// The chip's dealer (the unit queue), the NCRISC of the chip's owner TT_DSV41_DEALER: layer by layer, once every
// owner's counts are in, the chip's experts' rows (dealer_sum), their deal (dsv41_deal_chip: units of
// TT_DSV41_MOE_SLOTS rows, as many as the rows take) and the layer's first lines of the chip's teams, staged and
// broadcast to every member as one cast; then the layer's parked units' lines, each as its rows are in the park
// (dealer_cast_units). A layer's lines go at the chip's sequence, which then moves on by the most places a team took.
// An expert's rows past its park fail TT_EP32_ERROR_EXPERT_PAIRS and end the dealing.
extern "C" void dsv41_dealer_main() {
    const volatile TtDsv41OwnerJob &job = *(const volatile TtDsv41OwnerJob *)PHYS_RD32(TT_DSV41_OWNER_DEAL_JOB_ADDR);
    const uint32_t owners = TT_DSV41_CHIP_OWNERS * job.chips, layers = job.layers;
    const uint32_t rect = tt_noc_rect_swap(job.members_rect), tiles = job.members_tiles;
    const Dsv41Caster c{NOC0_BASE, NOC_WRITE_BUF, DSV41_DEAL_CAST_ID, noc_local_coord(NOC0_BASE)};
    DealerSeq s;
    s.start = job.nonce;
    s.next = 0u;
    store_settled(TT_DSV41_OWNER_DEAL_CLOSED_ADDR, TT_DSV41_COUNT_CLOSED);
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        s.taken[t] = 0u;
    }
#if !defined(TT_FW_PREFILL)
    dealer_put_taken(job, c.local, s.start);
#endif
#if TT_DSV41_LOWLAT
    // An unrouted launch's teams take no line (dsv41_moe): nothing is dealt.
    const bool deals = !owner_unrouted();
    for (uint32_t layer = dsv41_first_ffn(job.step_ends); deals && layer < layers; ++layer) {
#else
    for (uint32_t layer = dsv41_first_ffn(job.step_ends); layer < layers; ++layer) {
#endif
        volatile uint32_t *stamp =
            (volatile uint32_t *)(TT_DSV41_OWNER_DEAL_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u);
        uint16_t rows[TT_DSV41_CHIP_EXPERTS];
        DealerLayer l;
        l.rows = rows;
        l.pass = layer;
        l.nonce = tt_nonce_add(s.start, layer);
        l.first = tt_nonce_add(s.start, s.next);
        while (!dealer_counts_in(owners, l.nonce)) {
        }
        stamp[0] = wall_clock();
        dealer_sum(owners, l.nonce, rows);
#if !defined(TT_FW_PREFILL)
        dealer_keep_rows(job.step_ends, l);
#endif
        if (!dsv41_deal_chip(rows, TT_DSV41_MOE_SLOTS, TT_DSV41_MOE_HOME_ROWS, TT_DSV41_PARK_ROWS, l.deal)) {
            ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
            break;
        }
        l.places = dsv41_deal_places(l.deal, rows, TT_DSV41_MOE_SLOTS, TT_DSV41_MOE_HOME_ROWS);
        s.end = s.next + l.places;
        bool room = true;
        for (uint32_t t = 0; room && t < TT_DSV41_CHIP_EXPERTS; ++t) {
            room = dealer_wait_room(job, s, c.local, t, s.next);
            dealer_stage(l, TT_DSV41_OWNER_DEAL_STAGE_ADDR + t * uint32_t(sizeof(TtDsv41DealLine)), t, 0u);
        }
        if (!room) {
            break;
        }
        dsv41_cast(c, rect, tiles, dsv41_line_addr(TT_DSV41_MOE_LINES_ADDR, s.next, 0u), TT_DSV41_OWNER_DEAL_STAGE_ADDR,
                   TT_DSV41_CHIP_EXPERTS * uint32_t(sizeof(TtDsv41DealLine)));
        stamp[1] = wall_clock();
        uint32_t parked;
        if (!dealer_cast_units(job, c, s, l, parked)) {
            break;
        }
        stamp[2] = wall_clock();
        stamp[3] = parked;
        s.next = s.end;
        // The teams' sequences, read while the dealer waits for the next layer's counts, so that a layer's lines
        // wait for none of them in the common case.
        dealer_read_taken(job, c.local);
        if (!dealer_taken(s)) {
            break;
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_DEAL_WRITE_ID);
    store_settled(TT_DSV41_OWNER_DEAL_DONE_ADDR, s.start);
    for (;;) {
    }
}

TT_NCRISC_ENTRY(dsv41_dealer_start, dsv41_dealer_main);

#if defined(TT_FW_PREFILL)
// The prefill image's dealer, by expert (dsv41_prefill_fw.cpp).
extern "C" void dsv41_pf_dealer_start();
#endif

// The step's lookups on the owner's TRISC1 (dsv41_engram_fw.cpp).
extern "C" void dsv41_engram_step_start();

// A looped launch's users' positions for its next step (dsv41.h, TT_DSV41_OWNER_POSITIONS_ADDR): this column owner's
// users' lines' positions as its accept left them, staged in the block's order and written to the schedule's words on
// each of its chip's DRAM channels, every write acknowledged before the tile counts the step done. On the owner's
// BRISC once the tile's other cores are halted, through NoC 0's initiator the lookups' asker held, under an id of its
// own. Fails TT_EP32_ERROR_JOB for a schedule's address no host wrote.
#define DSV41_POSITIONS_ID 15u
#define DSV41_POSITIONS_BUF 3u
static void owner_positions_out(const volatile TtDsv41OwnerJob &job) {
#if TT_DSV41_LOWLAT
    const uint32_t users = dsv41_job_column_rows(job) / job.user_rows;
#else
    const uint32_t users = dsv41_owner_column_rows(job.chip_users) / job.user_rows;
#endif
    const uint32_t first = job.owner % TT_DSV41_CHIP_OWNERS * users, schedule = poll_word(TT_DSV41_OWNER_SCHEDULE_ADDR);
    if (schedule == 0u || schedule % 64u != 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t stage = TT_DSV41_OWNER_POSITIONS_ADDR + first * 4u, local = noc_local_coord(NOC0_BASE);
    volatile uint32_t *stamps = (volatile uint32_t *)(TT_DSV41_OWNER_SCHEDULE_ADDR + 4u);
    stamps[0] = wall_clock();
    for (uint32_t u = 0; u < users; ++u) {
        PHYS_WR32(stage + u * 4u, ((const volatile TtDsv41UserLine *)dsv41_owner_user_line(u))->position);
    }
    settle(stage + (users - 1u) * 4u);
    noc_clear_outstanding(NOC0_BASE, DSV41_POSITIONS_ID);
    for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
        noc_write_ctrl_on(NOC0_BASE, DSV41_POSITIONS_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local,
                          tt_bh_dram_coord(channel, 0u), schedule + TT_DSV41_ROPE_USERS_AT + first * 4u, stage,
                          users * 4u, DSV41_POSITIONS_ID);
    }
    noc_wait_accepted(NOC0_BASE, DSV41_POSITIONS_BUF);
    while (!noc_idle(NOC0_BASE, DSV41_POSITIONS_ID)) {
    }
    stamps[1] = wall_clock();
}

#if defined(TT_FW_PREFILL)
// The prefill image's mixer on an owner's TRISC2 (dsv41_sum_record_fw.cpp, sum_record_mixer_main): its transactions
// on NoC 0 are no other core's of an owner there, its caster's, its dealer's or its TRISC0's park writes.
constexpr bool sum_mixer_id_free(uint32_t id) {
    return id != DSV41_HC_READ_ID && id != DSV41_HC_CAST_ID && id != DSV41_DEAL_CAST_ID && id != DSV41_DEAL_WRITE_ID &&
           id != DSV41_DEAL_READ_ID && id != DSV41_OWNER_PARK_ID;
}
static_assert(sum_mixer_id_free(SUM_MIXER_PARAMS_ID) && sum_mixer_id_free(SUM_MIXER_TAILS_ID) &&
              sum_mixer_id_free(SUM_MIXER_WORDS_ID));
#endif

static void owner_edge_mark(const volatile TtDsv41OwnerJob &job, uint32_t next);

// The start of the owner's step, the lookups' go line's: the host's, or the owner's clock now where the host posts
// none (dsv41_step_unposted). The lookups wait on it as a signed difference and stamp their ticks from it, so it is
// never the start of a launch that has run 2^31 cycles. The 64-row prefill image keeps the host's.
static uint32_t owner_step_start(const volatile TtDsv41OwnerJob &job) {
#if !defined(TT_FW_PREFILL) || defined(TT_FW_PF_PARK)
    const uint32_t go = poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, go));
    if (dsv41_step_unposted(go, dsv41_steps_done(job.step_ends))) {
        return wall_clock();
    }
#endif
    return job.start;
}

static void dsv41_owner(const volatile TtDsv41OwnerJob &job) {
    // A launch's places are its first step's to check: nothing writes them after.
    const bool placed = dsv41_steps_done(job.step_ends) != 0u || owner_places_run(job.experts);
    if (!dsv41_shape_runs(dsv41_bench_shape(job.chip_users, job.user_rows, job.bench_wave_rows)) ||
#if TT_DSV41_LOWLAT
        job.users != owner_home_users(job) || job.place >= TT_DSV41_BLOCK_CHIPS || job.chip >= job.chips ||
        !dsv41_owner_chips_run(job.chips, poll_word(TT_DSV41_OWNER_PICKS_ADDR)) ||
        job.experts != job.chips * TT_DSV41_CHIP_EXPERTS || job.pumps.count == 0u ||
        job.pumps.count > TT_EP32_PUMP_NEXT || !owner_ag8_hops_run(job) || job.hc_caster > 1u ||
#else
        job.chip_users != TT_DSV41_CHIP_OWNERS * job.users || job.place >= TT_DSV41_BLOCK_CHIPS ||
        job.chip >= job.chips || job.chips != TT_EP32_CHIPS || job.experts != job.chips * TT_DSV41_CHIP_EXPERTS ||
        job.pumps.count == 0u || job.pumps.count > TT_EP32_PUMP_NEXT || !owner_ag8_hops_run(job) ||
        job.hc_caster > 1u ||
#endif
        (job.hc_caster &&
         (job.hc_summers == 0u || job.hc_summers > TT_DSV41_MAX_SUMMERS || job.hc_slot >= dsv41_dram_slots)) ||
        (job.step_ends & ~TT_DSV41_STEP_ENDS) || dsv41_head_alone(job.step_ends) || dsv41_engram_alone(job.step_ends) ||
        dsv41_loop_alone(job.step_ends) || dsv41_rings_alone(job.layers, job.step_ends) ||
        dsv41_draft_alone(job.step_ends) ||
        (job.step_ends & (TT_DSV41_STEP_RINGS | TT_DSV41_STEP_ENGRAM)) == TT_DSV41_STEP_RINGS ||
        ((job.step_ends & TT_DSV41_STEP_HEAD) && job.hc_exchanges == 0u) ||
#if TT_DSV41_LOWLAT
        (dsv41_draft_turns(job.step_ends) &&
         !dsv41_owner_turns_run(owner_pairs(), job.user_rows, job.layers, job.hc_exchanges)) ||
#else
        (dsv41_draft_turns(job.step_ends) && !dsv41_owner_turns_run(job.user_rows, job.layers, job.hc_exchanges)) ||
#endif
        dsv41_windows(job.layers, job.step_ends) < dsv41_first_ffn(job.step_ends) ||
        !dsv41_owner_picks_run(poll_word(TT_DSV41_OWNER_PICKS_ADDR), job.step_ends) || !placed) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
#if defined(TT_FW_PREFILL)
    if (!pf_wave_agrees(job.nonce, job.router_coord, job.bench_wave_rows, TT_DSV41_OWNER_PARK_SINK_ADDR,
                        wall_clock())) {
        return;
    }
    if (!sum_mixer_runs(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const bool mixes = job.hc_exchanges != 0u;
    if (mixes) {
        trisc_launch(2u, sum_record_mixer_start);
        mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    }
#endif
    const bool engram = job.step_ends & TT_DSV41_STEP_ENGRAM;
    if (engram) {
        PHYS_WR32(TT_DSV41_ENGRAM_GO_ADDR, owner_step_start(job));
        store_settled(TT_DSV41_ENGRAM_GO_ADDR + 4u, tt_nonce_add(job.nonce, 1u));
        trisc_launch(1u, dsv41_engram_step_start);
        mailbox_push(MAILBOX_TRISC(1u), (uint32_t)&job);
    }
#if TT_DSV41_LOWLAT
    const uint32_t users = job.users, column_rows = dsv41_job_column_rows(job);
#else
    const uint32_t users = job.users, column_rows = dsv41_owner_column_rows(job.chip_users);
#endif
    // A step's end has no rows after its x_attn.
    const uint32_t windows = dsv41_windows(job.layers, job.step_ends);
    static_assert(TT_DSV41_OWNER_USERS <= 32u, "the owner's mask");
    // The host's rows are pass 0's; a start has none, so its rows read as the pass before's until its attention
    // site's are in.
    const uint32_t held = dsv41_first_ffn(job.step_ends) ? tt_nonce_add(job.nonce, TT_NONCE_COUNT_MASK) : job.nonce;
    for (uint32_t u = 0; u < users; ++u) {
        owner_hand(u, held, 1.0f);
    }
#if defined(TT_FW_PREFILL)
    // No dispatch goes before the first pass with an FFN: the parked word begins the pass before it.
    store_settled(TT_DSV41_PF_PARKED_ADDR, tt_nonce_add(job.nonce, dsv41_first_units(job.step_ends) - 1u));
#endif
    trisc_launch(0u, dsv41_owner_tx_start);
    mailbox_push(MAILBOX_TRISC(0u), (uint32_t)&job);
    if (job.hc_caster) {
        store_settled(TT_DSV41_OWNER_HC_JOB_ADDR, (uint32_t)&job);
        ncrisc_launch(dsv41_hc_cast_start);
    }
    const bool dealer = job.owner % TT_DSV41_CHIP_OWNERS == TT_DSV41_DEALER;
    if (dealer) {
        store_settled(TT_DSV41_OWNER_DEAL_JOB_ADDR, (uint32_t)&job);
#if defined(TT_FW_PREFILL)
        ncrisc_launch(dsv41_pf_dealer_start);
#else
        ncrisc_launch(dsv41_dealer_start);
#endif
    }
    OwnerRouting routing{0u, 0u};
    for (uint32_t layer = 0; layer < windows; ++layer) {
        const uint32_t next = tt_nonce_add(job.nonce, dsv41_fed_pass(layer));
        volatile uint32_t *stamp =
            (volatile uint32_t *)(TT_DSV41_OWNER_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u);
        bool summed = false;
        uint32_t handed = 0; // Bit u: user u's next row is handed.
        while (!summed || handed != low_bits(users)) {
            if (!summed && owner_columns_in(column_rows, next)) {
                stamp[1] = wall_clock();
                summed = true;
            }
            for (uint32_t u = 0; u < users; ++u) {
                if (!(handed >> u & 1u) && owner_row_in(u, next)) {
                    owner_hand(u, next, owner_row_scale(u));
                    handed |= 1u << u;
                }
            }
            owner_routes(job, routing, layer, false);
        }
        stamp[2] = wall_clock();
    }
    owner_routes(job, routing, windows, true);
    if (job.step_ends & TT_DSV41_STEP_HEAD) {
        dsv41_owner_head(job);
    }
    (void)mailbox_pop(MAILBOX_TRISC(0u));
    trisc_halt(0u);
#if defined(TT_FW_PREFILL)
    if (mixes) {
        (void)mailbox_pop(MAILBOX_TRISC(2u));
        trisc_halt(2u);
    }
#endif
    // A control's owner marks here, before its TRISC1's join, in a step an edge follows.
    if (dsv41_step_control() == TT_DSV41_CONTROL_MARK_EARLY &&
        dsv41_steps_done(job.step_ends) + 1u < poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, steps))) {
        owner_edge_mark(job, dsv41_next_step(job.nonce));
    }
    if (engram) {
        const uint32_t begin = wall_clock();
        (void)mailbox_pop(MAILBOX_TRISC(1u));
        trisc_halt(1u);
        if (job.step_ends & TT_DSV41_STEP_RINGS) {
            volatile TtDsv41RingRowsStamps &stamps =
                *(volatile TtDsv41RingRowsStamps *)TT_DSV41_OWNER_RING_ROWS_STAMPS_ADDR;
            stamps.join = begin;
            stamps.joined = wall_clock() - begin;
        }
    }
    if (job.hc_caster) {
        while (poll_word(TT_DSV41_OWNER_HC_DONE_ADDR) != job.nonce) {
        }
        ncrisc_halt();
        noc_clear_outstanding(NOC0_BASE, DSV41_HC_CAST_ID);
    }
    if (dealer) {
        while (poll_word(TT_DSV41_OWNER_DEAL_DONE_ADDR) != job.nonce) {
        }
        ncrisc_halt();
        noc_clear_outstanding(NOC0_BASE, DSV41_DEAL_CAST_ID);
    }
#if !defined(TT_FW_PREFILL)
    // The prefill image's writer of the schedule's words is its owner hook (dsv41_owner_lines_next), behind the edge.
    if ((job.step_ends & TT_DSV41_STEP_LOOP) && !dsv41_job_failed()) {
        owner_positions_out(job);
    }
#endif
}

#if !defined(TT_FW_PREFILL)
// Decode's member at its end of a looped launch's step of nonce `step`, for the step of nonce `next`, as a load
// leaves it at a launch, by the next step's kind's job. Its slots' tails back to `step`, for the rows' waits
// (dsv41_wait_rows): the end's x lay over them (dsv41_head_x). Its taken line is its reader's to put back, the chip's
// dealer's at its start of the next step (dealer_put_taken). A team's member 0 sets its slot counts as a load does
// (TT_DSV41_MOE_SLOT_COUNT_ADDR), once one of them reads open, the one the step's last layer opened (the other is
// that layer's own, stored closed): no gatherer's add is on its way then. An unrouted launch's teams claim no slot
// and open no count: nothing to set.
static void dsv41_member_end(const volatile TtDsv41MoeJob &job, uint32_t step, uint32_t next) {
    const volatile TtDsv41MoeJob &after =
        dsv41_kind_job<TtDsv41MoeJob>(dsv41_kind_of_step(dsv41_steps_done(job.step_ends) + 1u));
    for (uint32_t t = 0; t < TT_DSV41_MOE_SLOTS; ++t) {
        store_settled(dsv41_slot_tail(after.rows_addr, t), step);
    }
#if TT_DSV41_LOWLAT
    if (after.member != 0u || !after.forward || after.unrouted) {
#else
    if (after.member != 0u || !after.forward) {
#endif
        return;
    }
    while (dsv41_claim_closed(poll_word(TT_DSV41_MOE_SLOT_COUNT_ADDR)) &&
           dsv41_claim_closed(poll_word(TT_DSV41_MOE_SLOT_COUNT_ODD_ADDR))) {
    }
    const uint32_t first = tt_nonce_add(next, dsv41_first_ffn(after.step_ends));
    store_settled(dsv41_slot_count_addr(first), 0u);
    store_settled(dsv41_slot_count_addr(tt_nonce_add(first, 1u)), TT_DSV41_COUNT_CLOSED);
}
#endif

// A looped launch's edge between two of a tile's steps: the launch's nonce, the nonce of the step the tile has run
// and the next step's.
struct Dsv41StepEdge {
    uint32_t launch, step, next;
};

// A mark of the step edge at `at` on the tile (TtDsv41EdgeMark): the next step's nonce and the wall clock, and in a
// chip's flag the latch's epoch its owner 0 sent (`armed`; 0 in a worker's mark).
static void dsv41_edge_mark(uint32_t at, uint32_t next, uint32_t armed) {
    volatile TtDsv41EdgeMark &mark = *(volatile TtDsv41EdgeMark *)at;
    mark.clock = wall_clock();
    mark.armed = armed;
    mark.zero = 0u;
    store_settled((uint32_t)&mark.nonce, next);
}

// A member's end of a looped launch's step (dsv41.h, the step edge): its own state for the next step
// (dsv41_member_end), then its mark into its slot on its chip's owner 0, acknowledged before the tile counts the step
// done. On NoC 0's write initiator under DSV41_SHARED_WRITE_ID, its own acknowledged writes' transaction: its job
// ends by waiting that one done (dsv41_moe) and issues nothing under it after, and its pieces' initiator is waited
// here, so the count this waits on is the mark's alone. Every other core of the tile is halted. A control's member
// (dsv41_step_control) marks first and puts its state back after an idle, or not at all.
static void dsv41_step_edge(const volatile TtDsv41MoeJob &job, const Dsv41StepEdge &edge) {
    const uint32_t control = dsv41_step_control();
    const bool mark_first = control == TT_DSV41_CONTROL_MARK_FIRST, no_hook = control == TT_DSV41_CONTROL_NO_HOOK;
    if (!mark_first && !no_hook) {
        dsv41_member_end(job, edge.step, edge.next);
    }
    if (dsv41_job_failed()) {
        return;
    }
    dsv41_edge_mark(TT_DSV41_EDGE_STAGE_ADDR, edge.next, 0u);
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    noc_write(NOC0_BASE, noc_local_coord(NOC0_BASE), job.owner_coord[0], dsv41_owner_edge_worker(dsv41_edge_slot(job)),
              TT_DSV41_EDGE_STAGE_ADDR, uint32_t(sizeof(TtDsv41EdgeMark)), DSV41_SHARED_WRITE_ID, true);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    if (mark_first) {
        dsv41_control_idle(TT_DSV41_CONTROL_MEMBER_CYCLES);
        dsv41_member_end(job, edge.step, edge.next);
    }
}

// Whether `nonce` is one of the launch's step of nonce `step`.
constexpr bool dsv41_step_holds(uint32_t step, uint32_t nonce) {
    return ((nonce ^ step) & ~TT_NONCE_COUNT_MASK) == 0u &&
           ((nonce - step) & TT_NONCE_COUNT_MASK) < TT_DSV41_STEP_NONCES;
}

// Whether an owner at its step's end holds no flag of the step of nonce `next`. None can: no step starts before every
// looping worker's mark, this owner's among them. Its users' rows' flags, a place each (a block mate's AG8 rows), and
// on decode's dealer every owner's marker of either parity (the prefill image's dealer's lines are its own). One that
// is there fails TT_EP32_ERROR_EDGE, what it found in the edge's line: a chip started on a stale edge.
static bool owner_edge_clear(const volatile TtDsv41OwnerJob &job, uint32_t next) {
    const uint32_t rows = job.users * TT_DSV41_BLOCK_CHIPS;
#if defined(TT_FW_PREFILL)
    const uint32_t markers = 0u;
#else
    const bool dealer = job.owner % TT_DSV41_CHIP_OWNERS == TT_DSV41_DEALER;
    const uint32_t markers = dealer ? 2u * TT_DSV41_MOE_MAX_OWNERS : 0u;
#endif
    for (uint32_t i = 0; i < rows + markers; ++i) {
        const uint32_t addr = i < rows ? TT_DSV41_OWNER_ROW_FLAGS_ADDR + i * TT_EP32_FLAG_STRIDE
                                       : TT_DSV41_OWNER_COUNTS_ADDR + (i - rows) * uint32_t(sizeof(TtDsv41Marker));
        const uint32_t nonce = poll_word(addr);
        if (!dsv41_step_holds(next, nonce)) {
            continue;
        }
        volatile TtDsv41EdgeLine &line = *(volatile TtDsv41EdgeLine *)TT_DSV41_OWNER_EDGE_LINE_ADDR;
        line.found_addr = addr;
        line.found_nonce = nonce;
        store_settled((uint32_t)&line.found_next, next);
        ep32_fail(TT_EP32_ERROR_EDGE);
        return false;
    }
    return true;
}

// An owner's 16 B at `src` to `dst` on its chip's other owner, acknowledged: on NoC 0 through the initiator and under
// the transaction its positions go by (owner_positions_out), idle since, the tile's other cores halted.
static void owner_edge_write(uint32_t coord, uint32_t dst, uint32_t src) {
    noc_clear_outstanding(NOC0_BASE, DSV41_POSITIONS_ID);
    noc_write_ctrl_on(NOC0_BASE, DSV41_POSITIONS_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, noc_local_coord(NOC0_BASE),
                      coord, dst, src, uint32_t(sizeof(TtDsv41EdgeMark)), DSV41_POSITIONS_ID);
    noc_wait_accepted(NOC0_BASE, DSV41_POSITIONS_BUF);
    while (!noc_idle(NOC0_BASE, DSV41_POSITIONS_ID)) {
    }
}

// A chip's owner past its first: its mark of the step of nonce `next` into its slot on owner 0, acknowledged.
static void owner_edge_mark(const volatile TtDsv41OwnerJob &job, uint32_t next) {
    dsv41_edge_mark(TT_DSV41_EDGE_STAGE_ADDR, next, 0u);
    owner_edge_write(job.owner_coord[0], dsv41_owner_edge_worker(dsv41_edge_slot(job)), TT_DSV41_EDGE_STAGE_ADDR);
}

// Owner 0's part of its chip's edge of the step of nonce `edge.next`: its own mark in its slot, then, its chip's line
// whole (the target's slots at that nonce), its own chip's flag at the chip's two owners and one EDGE piece to the
// mask's other chips. The piece goes on its dispatcher's producer's lines, initiator
// and transactions, that core halted with its writes sent (dsv41_owner_tx_main); its tail is staged where the marker
// piece's are and the edge's line is its payload. On decode's images the launch's first chip's owner 0 reads the
// latch's arm word here, once an edge, and it goes with the flag and in the piece's header (dsv41.h, the step-edge
// latch): the one read every owner of the launch takes its records by.
static void owner_edge_send(const volatile TtDsv41OwnerJob &job, const Dsv41StepEdge &edge, uint32_t mask) {
    volatile TtDsv41EdgeLine &line = *(volatile TtDsv41EdgeLine *)TT_DSV41_OWNER_EDGE_LINE_ADDR;
    const uint32_t flag = dsv41_owner_edge_flag(job.chip), target = line.target;
    static_assert(TT_DSV41_CHIP_OWNERS == 2u, "owner 0's flag of its own chip goes to the chip's one other owner");
#if defined(TT_FW_PREFILL)
    const uint32_t armed = 0u;
#else
    const uint32_t armed = job.chip == dsv41_latch_chip(mask) ? poll_word(TT_DSV41_LATCH_ARM_ADDR) : 0u;
#endif
    dsv41_edge_mark(dsv41_owner_edge_worker(dsv41_edge_slot(job)), edge.next, 0u);
    for (uint32_t whole = 0; whole != target;) {
        whole = 0u;
        for (uint32_t i = 0; i < TT_DSV41_EDGE_SLOTS; ++i) {
            whole += poll_word(dsv41_owner_edge_worker(i)) == edge.next ? 1u : 0u;
        }
    }
    store_settled((uint32_t)&line.whole, edge.next);
    dsv41_edge_mark(flag, edge.next, armed);
    owner_edge_write(job.owner_coord[1], flag, flag);
    line.sent = wall_clock();
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    noc_reserve_ordered_unacked_writes(NOC1_BASE, DSV41_OWNER_BUF, noc_local_coord(NOC1_BASE));
    Dsv41Producer p = dsv41_producer(TT_DSV41_OWNER_PUMP_LINES_ADDR, NOC1_BASE, DSV41_OWNER_ID, DSV41_OWNER_CREDIT_ID);
    const uint32_t header[8] = {edge.next, job.owner, armed, 0u, 0u, 0u, 0u, 0u};
    dsv41_put_to(pumps, p, 0u, mask & ~(1u << job.chip), TT_DSV41_PIECE_EDGE, header, TT_DSV41_OWNER_MARKER_TAILS_ADDR,
                 TT_DSV41_OWNER_EDGE_LINE_ADDR, uint32_t(sizeof(TtDsv41EdgeLine)), DSV41_OWNER_BUF,
                 DSV41_OWNER_PUMP_ID);
    noc_wait_accepted(NOC1_BASE, DSV41_OWNER_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_OWNER_PUMP_ID)) {
    }
}

// An owner's end of a looped launch's step (dsv41.h, the step edge), its job returned: every other core of the tile
// joined and halted, its positions acknowledged. Its mark to its chip's line (owner 0 goes on to the chip's edge,
// owner_edge_send); then, once every flag of the launch's mask holds the next step's nonce, its lines' step words
// (dsv41_owner_lines_next), and the edge's stamps in the line, the hook's time by itself. Between the last flag and
// the store is the step-edge latch's place: every looping worker of the launch has ended its step and no step word of
// the next exists.
static void dsv41_step_edge(const volatile TtDsv41OwnerJob &job, const Dsv41StepEdge &edge) {
    volatile TtDsv41EdgeLine &line = *(volatile TtDsv41EdgeLine *)TT_DSV41_OWNER_EDGE_LINE_ADDR;
    const uint32_t mask = line.mask;
    const bool first = job.owner % TT_DSV41_CHIP_OWNERS == 0u;
    if (line.nonce != edge.launch || !(mask >> job.chip & 1u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t control = dsv41_step_control();
    if (control == TT_DSV41_CONTROL_LATE_CHECK) {
        dsv41_control_idle(TT_DSV41_CONTROL_LATE_CYCLES);
    }
    if (!owner_edge_clear(job, edge.next)) {
        return;
    }
    if (first) {
        owner_edge_send(job, edge, mask);
    } else if (control != TT_DSV41_CONTROL_MARK_EARLY) {
        owner_edge_mark(job, edge.next);
    }
    for (uint32_t bits = control == TT_DSV41_CONTROL_STALE_START ? 0u : mask; bits; bits &= bits - 1u) {
        while (poll_word(dsv41_owner_edge_flag(uint32_t(__builtin_ctz(bits)))) != edge.next) {
        }
    }
    const uint32_t flagged = wall_clock();
#if !defined(TT_FW_PREFILL)
    const volatile TtDsv41EdgeMark &sampled =
        *(const volatile TtDsv41EdgeMark *)dsv41_owner_edge_flag(dsv41_latch_chip(mask));
    dsv41_owner_latch(job, edge.next, sampled.armed);
#endif
#if !defined(TT_FW_PF_PARK)
    if (!dsv41_owner_lines_next(job, edge.launch, edge.next)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
#endif
    const uint32_t stored = wall_clock(), flag_cycles = first ? flagged - line.sent : 0u;
    line.flagged = flagged;
    line.stored = stored;
    line.edges = line.edges + 1u;
    line.flag_cycles = line.flag_cycles + flag_cycles;
    line.store_cycles = line.store_cycles + (stored - flagged);
    line.flag_most = flag_cycles > line.flag_most ? flag_cycles : line.flag_most;
    line.store_most = stored - flagged > line.store_most ? stored - flagged : line.store_most;
}

// A tile's tables that differ by step kind, `words` words at `addr` (TtDsv41KindStore tables).
struct Dsv41KindTables {
    uint32_t addr, words;
};

// Step `step`'s kind's job and tables from its store (TtDsv41KindStore) over the tile's job at `job` and `tables`, the
// job's nonce, start and kind apart. No other core of the tile may read a job half copied: every one is held in reset
// by then (the job halts each at its end, a load leaves each so), which the soft reset word must show before the first
// word goes, a read the register serves after BRISC's stores to it. False, failing TT_EP32_ERROR_STEP_CORE, where it
// does not. The caller stores the step's nonce after, settled, before it starts a core.
[[gnu::noinline]] static bool dsv41_kind_copy(uint32_t job, uint32_t step, Dsv41KindTables tables) {
    constexpr uint32_t cores = SOFT_RESET_NCRISC | SOFT_RESET_TRISC(0u) | SOFT_RESET_TRISC(1u) | SOFT_RESET_TRISC(2u);
    static_assert((dsv41_step_core_bits[0] | dsv41_step_core_bits[1] | dsv41_step_core_bits[2] |
                   dsv41_step_core_bits[3]) == cores &&
                  dsv41_step_core_bits[0] == SOFT_RESET_NCRISC);
    const uint32_t held = PHYS_RD32(SOFT_RESET);
    if ((held & cores) != cores) {
        volatile TtDsv41StepCores &found = *(volatile TtDsv41StepCores *)TT_DSV41_LOOP_OVER_ADDR;
        found.held = held;
        found.step = step;
        ep32_fail(TT_EP32_ERROR_STEP_CORE);
        return false;
    }
    constexpr uint32_t header = 3u;
    static_assert(__builtin_offsetof(TtDsv41MoeJob, kind) == (header - 1u) * 4u &&
                  __builtin_offsetof(TtDsv41OwnerJob, kind) == (header - 1u) * 4u);
    const uint32_t kind = dsv41_kind_of_step(step);
    for (uint32_t w = header; w < TT_EP32_JOB_BYTES / 4u; ++w) {
        PHYS_WR32(job + 4u * w, PHYS_RD32(dsv41_kind_store(kind) + 4u * w));
    }
    for (uint32_t w = 0; w < tables.words; ++w) {
        PHYS_WR32(tables.addr + 4u * w, PHYS_RD32(dsv41_kind_tables(kind) + 4u * w));
    }
    return true;
}

// A member's or an owner's job `run` once, or with TT_DSV41_STEP_LOOP once a step of the tile's loop line
// (TtDsv41Loop): step s as its kind's job and `tables` (dsv41_kind_copy), the job's nonce in L1 the step's meanwhile,
// which the tile's other cores read as the job's, then the tile's part of the step's edge (dsv41_step_edge; none
// after the launch's last step or a failed one), then the tile's count of steps. A step's start follows from data,
// the users' lines' step words and each role's own nonce'd waits, behind the edge. The bench's pause stands at the
// loop's top: a step waits the host's go past it and, past the first, the start the host posts before that go; a
// free launch's line (TT_DSV41_LOOP_FREE) has neither, no host between two steps. The launch's nonce is back in the
// job after. The 64-row prefill image has the pause alone, no hold of a free launch.
#if defined(TT_FW_PREFILL) && !defined(TT_FW_PF_PARK)
constexpr bool dsv41_loop_holds = false;
#else
constexpr bool dsv41_loop_holds = true;
#endif
// Whether a tile's loop line's `go` releases step `s`, and whether the host posts that step's start.
constexpr bool dsv41_step_released(uint32_t go, uint32_t s) {
    return (dsv41_loop_holds ? dsv41_loop_released(go) : go) > s;
}
constexpr bool dsv41_loop_ended(uint32_t go) {
    return dsv41_loop_holds && go == TT_DSV41_LOOP_END;
}
constexpr bool dsv41_step_posted(uint32_t go) {
    return dsv41_loop_holds ? !dsv41_loop_free(go) : go != TT_DSV41_LOOP_FREE;
}
#if defined(TT_FW_PF_PARK)
// A tile's part of a step's top on the park's image, behind the step's go and under its nonce `step`: an owner's
// users' lines for the step (the step edge's owner hook, here so that the host lays a step's tokens while the launch
// waits at the step); a member has none. False for lines the owner does not lay.
static bool dsv41_step_top(const volatile TtDsv41OwnerJob &job, uint32_t launch, uint32_t step) {
    return dsv41_owner_lines_next(job, launch, step);
}
static bool dsv41_step_top(const volatile TtDsv41MoeJob &, uint32_t, uint32_t) {
    return true;
}
#endif
template<typename Job>
static void dsv41_steps(const volatile Job &job, Dsv41KindTables tables, void (*run)(const volatile Job &)) {
    if (!(job.step_ends & TT_DSV41_STEP_LOOP)) {
        run(job);
        return;
    }
    volatile TtDsv41Loop &loop = *(volatile TtDsv41Loop *)TT_DSV41_LOOP_ADDR;
    const uint32_t nonce = job.nonce, steps = poll_word((uint32_t)&loop.steps);
    if (steps == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    for (uint32_t s = 0; s < steps && !dsv41_job_failed(); ++s) {
        uint32_t go = poll_word((uint32_t)&loop.go);
        while (!dsv41_step_released(go, s) && !dsv41_loop_ended(go)) {
            go = poll_word((uint32_t)&loop.go);
        }
        if (dsv41_loop_ended(go)) {
            break;
        }
        const uint32_t step = tt_nonce_add(nonce, s * TT_DSV41_STEP_NONCES);
        if (!dsv41_kind_copy((uint32_t)&job, s, tables)) {
            break;
        }
        // The first step's start is the launch's; a later step's the host posts before its go.
        if (s && dsv41_step_posted(go)) {
            (void)wait_for_start(job.start);
        }
        store_settled((uint32_t)&job.nonce, step);
#if defined(TT_FW_PF_PARK)
        if (s && !dsv41_step_top(job, nonce, step)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            break;
        }
#endif
        run(job);
        if (!dsv41_job_failed() && s + 1u < steps) {
            dsv41_step_edge(job, Dsv41StepEdge{nonce, step, dsv41_next_step(step)});
        }
        store_settled((uint32_t)&loop.done, s + 1u);
    }
    store_settled((uint32_t)&job.nonce, nonce);
}

// The lander's requests, each kind under a transaction of its own (the hub's TRISC0 holds initiator 3 of each NoC,
// BRISC NoC 1's atomics and writes, its RX reads on the write initiator). Its claims and broadcasts take NoC 1's read
// initiator, as the owners' take NoC 1: a NoC 0 claim on a team's slot count, beside the owners' on NoC 1, lost its
// returned value. Its combine writes take NoC 0's write initiator.
#define DSV41_LANDER_CAST_ID 15u
#define DSV41_LANDER_CLAIM_ID 4u
#define DSV41_LANDER_WRITE_ID 6u
// A second transaction of its NoC 0 writes, the prefill image's: a home chip's q pieces go under the two in turn, so
// that a piece's acknowledgements are counted apart from the next piece's (pf_lander_q). On a hub's NoC 0 the pump's
// sends hold PUMP_OUT_ID's, its landing PUMP_LAND_ID and the router's reads DSV41_ROUTER_GATE_ID, all past it; the
// pump hub clears both of the lander's at its start.
#define DSV41_LANDER_WRITE2_ID 7u
static_assert(DSV41_LANDER_WRITE2_ID != DSV41_LANDER_WRITE_ID && DSV41_LANDER_WRITE2_ID < PUMP_OUT_ID(0u) &&
              PUMP_OUT_ID(0u) < PUMP_LAND_ID);
#define DSV41_LANDER_BUF NOC_READ_BUF
// The lander's flag stage.
#define DSV41_LANDER_FLAG_STAGE (TT_DSV41_HUB_STAGE_ADDR + 16u * (TT_DSV41_TOP_K + 1u))
// Its writes into the router tiles' and owners' column, on NoC 1 under their own transaction (the pump hub's are 0 to
// 3, 5 to 8 and 10 to 14 there): NoC 0's way into that column runs down it, beside every other tile's traffic into
// the column (NoC 1's arrives along the rows). On a dynamic virtual channel, a flag (from DSV41_LANDER_FLAG_STAGE) once
// the writes before it are acknowledged: on the static one, beside the hubs' ordered pieces and lines in the same
// column, they deadlocked it at C512.
#define DSV41_LANDER_COLUMN_ID 9u
static void lander_column_write(uint32_t local, uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes) {
    if (src == DSV41_LANDER_FLAG_STAGE) {
        // The buffer's last write counted before its count is read (tt-isa-documentation NoC/Counters.md).
        noc_wait_accepted(NOC1_BASE, DSV41_LANDER_BUF);
        while (!noc_idle(NOC1_BASE, DSV41_LANDER_COLUMN_ID)) {
        }
    }
    noc_write_ctrl_on(NOC1_BASE, DSV41_LANDER_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local, coord, dst, src, bytes,
                      DSV41_LANDER_COLUMN_ID);
}

// The lander's flag stage is free once each write that reads it has read it out of L1: a flag's write is not waited
// for, and a stage that changed under it would send the next piece's nonce in its place. Decode's.
#if !defined(TT_FW_PREFILL)
[[gnu::noinline]] static void lander_stage_free() {
    noc_wait_accepted(NOC1_BASE, DSV41_LANDER_BUF);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_LANDER_COLUMN_ID) || !noc_writes_sent(NOC1_BASE, DSV41_LANDER_CAST_ID) ||
           !noc_writes_sent(NOC0_BASE, DSV41_LANDER_WRITE_ID)) {
    }
}
#endif
// A flag's nonce into the lander's flag stage.
[[gnu::always_inline]] static inline void lander_stage_flag(uint32_t nonce) {
#if !defined(TT_FW_PREFILL)
    lander_stage_free();
#endif
    store_settled(DSV41_LANDER_FLAG_STAGE, nonce);
}

// The lander's claim line for rank k, staged at the hub.
static uint32_t lander_claim_line(uint32_t k) {
    return TT_DSV41_HUB_STAGE_ADDR + 16u * k;
}

// Where the lander's atomic adds to the park's counts return the count before, which nothing reads.
#define DSV41_LANDER_PARK_SINK (TT_DSV41_HUB_STAGE_ADDR + 16u * TT_DSV41_TOP_K)

// A park slot's bytes from `src` to `dram` on the endpoint `coord`, from the lander's NoC 0 coordinate `local0`,
// acknowledged.
static void lander_park_write(uint32_t local0, uint32_t coord, uint32_t dram, uint32_t src) {
    noc_write_ordered(NOC0_BASE, local0, coord, dram, src, TT_DSV41_PARK_SLOT_BYTES, DSV41_LANDER_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_LANDER_WRITE_ID);
}

// The row at `slot`, its tail staged, parked as row `parked` of the chip's expert t in the layer `nonce`: the row and
// its tail to DRAM (its park slot, the row at dsv41_park_row_dram) and, once that is acknowledged, one more row in
// its unit's count at the dealer (dsv41_park_count), an atomic add into the owners' column as the lander's writes
// there.
static void lander_park(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local, uint32_t nonce, uint32_t t,
                        uint32_t parked, uint32_t slot) {
    lander_park_write(local0, dsv41_park_coord(t, parked), dsv41_park_dram(nonce, t, parked),
                      slot - dsv41_park_shift(parked));
    noc_atomic_add_on(NOC1_BASE, DSV41_LANDER_BUF, local, job.owner_coord[TT_DSV41_DEALER],
                      dsv41_park_count(nonce, false, t, parked / TT_DSV41_MOE_SLOTS), DSV41_LANDER_PARK_SINK, 1u,
                      DSV41_LANDER_COLUMN_ID);
}

// A row piece at `slot`: in each of its experts' teams on this chip, a slot claimed and the row and its tail (the
// header's scale in it, and the rank's weight of the row's route, which the piece carries in its squares area), over
// the squares area's first words, broadcast; or, its claim past the team's slots, parked (lander_park; `local0` the
// lander's NoC 0 coordinate).
static void lander_row(const TtDsv41LanderJob &job, const Dsv41Caster &caster, uint32_t local0, uint32_t slot) {
    static_assert(offsetof(TtDsv41Route, weight) >= sizeof(TtDsv41SlotTail), "a tail staged clear of the weights");
    TtDsv41PieceHeader h;
    copy_words(&h, (const volatile TtDsv41PieceHeader *)(slot + TT_DSV41_PIECE_HEADER_AT), sizeof(h));
    if (!dsv41_row_named(h.owner, h.user, 0u, 0u)) {
        return;
    }
    const volatile uint32_t *weights =
        (const volatile uint32_t *)(slot + TT_DSV41_ROW_BYTES + offsetof(TtDsv41Route, weight));
    uint32_t mine = 0u;
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        const uint32_t e = h.experts[k];
        if (e / TT_DSV41_CHIP_EXPERTS == job.chip) {
            mine |= 1u << k;
            store_settled(lander_claim_line(k), DSV41_UNCLAIMED);
            noc_atomic_add_on(NOC1_BASE, DSV41_LANDER_BUF, caster.local, job.team_coord[e % TT_DSV41_CHIP_EXPERTS],
                              dsv41_slot_count_addr(h.nonce), lander_claim_line(k), 1u, DSV41_LANDER_CLAIM_ID);
        }
    }
    PHYS_WR32(dsv41_row_scale_addr(slot), std::bit_cast<uint32_t>(h.scale));
    for (uint32_t bits = mine; bits; bits &= bits - 1u) {
        const uint32_t k = uint32_t(__builtin_ctz(bits)), t = h.experts[k] % TT_DSV41_CHIP_EXPERTS;
        const uint32_t claimed =
            dsv41_claimed(NOC1_BASE, DSV41_LANDER_BUF, DSV41_LANDER_CLAIM_ID, lander_claim_line(k));
        if (claimed == DSV41_UNCLAIMED || !dsv41_claim_placed(dsv41_claim_index(claimed))) {
            return;
        }
        dsv41_stage_tail(slot, h.nonce, weights[k], h.owner, h.user, k);
#if !defined(TT_FW_PREFILL)
        lander_stage_free();
#endif
        dsv41_place_row(
            caster, job.team_rect[t], job.team_tiles[t], h.nonce, t, claimed, slot, DSV41_LANDER_FLAG_STAGE,
            [&](uint32_t coord, uint32_t dram, uint32_t src) { lander_park_write(local0, coord, dram, src); },
            [&](uint32_t parked) { lander_park(job, local0, caster.local, h.nonce, t, parked, slot); });
    }
}

#if TT_DSV41_LOWLAT
#if !defined(TT_FW_PREFILL)
// A farm chip's row piece at `slot`, by its rank: a row
// (TT_DSV41_FARM_PIECE_ROW) to its chip summer at its block row's slot, the layer's nonce its tail's; an owner's
// users' tails (TT_DSV41_FARM_PIECE_TAILS, `user` of them from user 0) to the first chip summer's table.
static void lander_farm_row(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local, uint32_t slot) {
    static_assert(TT_DSV41_HUB_LAND_ADDR % 16u == TT_DSV41_FARM_ROWS_ADDR % 16u &&
                      TT_DSV41_PIECE_SLOT_BYTES % 16u == 0u && TT_DSV41_ROW_BYTES % 16u == 0u,
                  "a write's source and destination agree mod 16");
    TtDsv41PieceHeader h;
    copy_words(&h, (const volatile TtDsv41PieceHeader *)(slot + TT_DSV41_PIECE_HEADER_AT), sizeof(h));
    if (!dsv41_row_named(h.owner, h.user, h.rank, 0u)) {
        return;
    }
    const uint32_t place = h.owner / TT_DSV41_CHIP_OWNERS % TT_DSV41_BLOCK_CHIPS,
                   owner = h.owner % TT_DSV41_CHIP_OWNERS;
    if ((h.rank != TT_DSV41_FARM_PIECE_ROW && h.rank != TT_DSV41_FARM_PIECE_TAILS) ||
        dsv41_block_row(shape, place, owner, h.user - (h.rank == TT_DSV41_FARM_PIECE_TAILS)) >= TT_DSV41_XSLICE_ROWS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    if (h.rank == TT_DSV41_FARM_PIECE_TAILS) {
        for (uint32_t u = 0; u < h.user; ++u) {
            noc_write_ordered(NOC0_BASE, local, job.summers[dsv41_farm_lander_sum(0u)],
                              dsv41_farm_table(dsv41_block_row(shape, place, owner, u)),
                              slot + u * uint32_t(sizeof(TtDsv41XsliceTail)), uint32_t(sizeof(TtDsv41XsliceTail)),
                              DSV41_LANDER_WRITE_ID);
        }
        return;
    }
    const uint32_t row = dsv41_block_row(shape, place, owner, h.user);
    store_settled(slot + TT_DSV41_ROW_BYTES + offsetof(TtDsv41XsliceTail, nonce), h.nonce);
    noc_write_ordered(NOC0_BASE, local, job.summers[dsv41_farm_lander_sum(row / TT_DSV41_FARM_SUM_ROWS)],
                      dsv41_farm_row(row), slot, TT_DSV41_XSLICE_ROW_SLOT_BYTES, DSV41_LANDER_WRITE_ID);
}

// A farm piece at `slot`: a part of a row's partial of a chip at its ring summer's place for the chip, then its flag
// (the layer's nonce, staged in the piece's squares area) landing after it.
static void lander_farm_part(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot) {
    const volatile TtDsv41FarmHeader &h = *(const volatile TtDsv41FarmHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t row = h.row, part = h.part, term = h.term;
    if (!job.farm || row >= TT_DSV41_XSLICE_ROWS || part >= TT_DSV41_FARM_PARTS || term >= TT_DSV41_FARM_RING_CHIPS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t summer = job.summers[row / TT_DSV41_FARM_RING_ROWS], r = row % TT_DSV41_FARM_RING_ROWS;
    const uint32_t flag = slot + TT_DSV41_ROW_BYTES;
    store_settled(flag, h.nonce);
    noc_write_ordered(NOC0_BASE, local, summer, dsv41_farm_ring_slot(r, term, part), slot, TT_DSV41_FARM_PART_BYTES,
                      DSV41_LANDER_WRITE_ID);
    noc_write_ordered(NOC0_BASE, local, summer, dsv41_farm_ring_flag(r, term, part), flag, 16u, DSV41_LANDER_WRITE_ID);
}
#endif

#endif
// A marker piece at `slot`: its owner's rows for each team here into the chip's dealer (dsv41_deal_count), as a
// marker staged over the piece's sums of squares.
static void lander_marker(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot) {
    const volatile TtDsv41PieceHeader &h = *(const volatile TtDsv41PieceHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (!dsv41_row_named(h.owner, 0u, 0u, 0u)) {
        return;
    }
    const uint32_t stage = slot + TT_DSV41_ROW_BYTES;
    dsv41_stage_marker(stage, h.nonce, (const volatile uint8_t *)slot + job.chip * TT_DSV41_CHIP_EXPERTS);
    lander_column_write(local, job.owner_coord[TT_DSV41_DEALER], dsv41_deal_count(h.nonce, h.owner), stage,
                        uint32_t(sizeof(TtDsv41Marker)));
}

// An EDGE piece at `slot` (dsv41.h, the step edge): its sender's chip's flag, the nonce of the step it releases and
// the lander's wall clock, at this chip's two owners, staged over the piece's sums of squares. On decode's images the
// flag takes the latch's epoch the sender's owner 0 read, the header's `user` word.
static void lander_edge(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot) {
    const volatile TtDsv41PieceHeader &h = *(const volatile TtDsv41PieceHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t chip = h.owner / TT_DSV41_CHIP_OWNERS, stage = slot + TT_DSV41_ROW_BYTES;
    if (chip >= TT_EP32_CHIPS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
#if defined(TT_FW_PREFILL)
    const uint32_t armed = 0u;
#else
    const uint32_t armed = h.user;
#endif
    dsv41_edge_mark(stage, h.nonce, armed);
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        lander_column_write(local, job.owner_coord[o], dsv41_owner_edge_flag(chip), stage,
                            uint32_t(sizeof(TtDsv41EdgeMark)));
    }
}

// For row i of an AG8 piece, its exponents' stage, and its flag's in the stage's last line.
constexpr uint32_t lander_slice_stage(uint32_t i) {
    return TT_DSV41_HUB_STAGE_ADDR + 16u * (TT_DSV41_TOP_K + 2u) + 64u * i;
}
constexpr uint32_t lander_row_flag_stage(uint32_t i) {
    return lander_slice_stage(i) + 48u;
}
static_assert(TT_DSV41_SLICE_EXPONENTS <= 48u);

// A column piece at `slot`: each row's slice at its summer's place for its rank, then its flag (the layer's nonce and
// the row's weight of the rank, a line a row staged in the piece's squares area) landing after it.
static void lander_column(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot) {
    const volatile TtDsv41ColumnHeader &h = *(const volatile TtDsv41ColumnHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), block_rows = dsv41_job_block_rows(job), count = h.count;
    if (count == 0u || count > TT_DSV41_COLUMN_PIECE_ROWS ||
        !dsv41_summers_run(job.summer_count, dsv41_job_block_rows(job))) {
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users), block_rows = dsv41_block_rows(job.users),
                   count = h.count;
    if (count == 0u || count > TT_DSV41_COLUMN_PIECE_ROWS || !dsv41_summers_run(job.summer_count, job.users)) {
#endif
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t named = h.rows[i];
        const uint32_t row = named & low_bits(TT_DSV41_COLUMN_ROW_BITS), rank = named >> TT_DSV41_COLUMN_ROW_BITS;
        if (row >= TT_DSV41_CHIP_OWNERS * column_rows || rank >= TT_DSV41_TOP_K) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        const uint32_t s = dsv41_row_summer(row, block_rows, job.summer_count);
        const uint32_t summer = job.summers[s], summer_row = row - dsv41_summer_first(s, block_rows, job.summer_count);
        const uint32_t flag = slot + TT_DSV41_ROW_BYTES + i * TT_EP32_FLAG_STRIDE;
        PHYS_WR32(flag, h.nonce);
        store_settled(flag + 4u, h.weights[i]);
        noc_write_ordered(NOC0_BASE, local, summer, dsv41_sum_slot(summer_row, rank), slot + i * TT_DSV41_SLICE_BYTES,
                          TT_DSV41_SLICE_BYTES, DSV41_LANDER_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, summer, dsv41_sum_flag(summer_row, rank), flag, TT_EP32_FLAG_STRIDE,
                          DSV41_LANDER_WRITE_ID);
    }
}

// An AG8 piece at `slot`: each of its rows of this chip's users written into its user's row as its source place's
// slice (dsv41_write_slice), then its flag, the slice's sum of squares its second word (as a summer's own rows',
// dsv41_owner_row_flag); then the piece to its place's router tile (dsv41_router_forward).
static void lander_ag8(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local, uint32_t local1,
                       uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), place = h.place;
#else
    const uint32_t users = job.users, column_rows = dsv41_owner_column_rows(users), place = h.place;
#endif
    const uint32_t first = h.owner * column_rows + h.piece * TT_DSV41_AG8_ROWS;
    if (place >= TT_DSV41_BLOCK_CHIPS || h.owner >= TT_DSV41_CHIP_OWNERS ||
        (h.piece + 1u) * TT_DSV41_AG8_ROWS > column_rows) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_stage_flag(h.nonce);
    const Dsv41PlaceRows own = dsv41_place_rows(shape, job.place, first, TT_DSV41_AG8_ROWS);
    for (uint32_t k = 0; k < own.rows; ++k) {
        const Dsv41RowHome home = dsv41_chip_row_home(shape, job.place, own.chip_row + k);
        const uint32_t i = own.first - first + k;
        dsv41_write_slice(NOC0_BASE, local, job.owner_coord[home.owner], dsv41_owner_row(home.user), place,
                          slot + i / TT_DSV41_GROUP_ROWS * TT_DSV41_GROUP_SLICE_BYTES, TT_DSV41_GROUP_ROWS,
                          i % TT_DSV41_GROUP_ROWS, lander_slice_stage(i), DSV41_LANDER_WRITE_ID);
        PHYS_WR32(lander_row_flag_stage(i), h.nonce);
        store_settled(lander_row_flag_stage(i) + 4u, PHYS_RD32(slot + TT_DSV41_ROW_BYTES + 4u * i));
        noc_write_ordered(NOC0_BASE, local, job.owner_coord[home.owner], dsv41_owner_row_flag(home.user, place),
                          lander_row_flag_stage(i), 16u, DSV41_LANDER_WRITE_ID);
    }
    dsv41_router_forward([&](uint32_t dst, uint32_t src,
                             uint32_t n) { lander_column_write(local1, job.router_coord[place], dst, src, n); },
                         dsv41_fed_parity(job.nonce, h.nonce), h.owner * (column_rows / TT_DSV41_AG8_ROWS) + h.piece,
                         slot, slot + TT_DSV41_ROW_BYTES, DSV41_LANDER_FLAG_STAGE);
}

// A table piece at `slot` (hc_fn partials): its rows into the same column rows of its source place, in its
// buffer, of table t at its column owner here, then the piece's flag of that place.
static void lander_table(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot, const Dsv41Table &t) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), first = h.piece * t.piece_rows;
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users), first = h.piece * t.piece_rows;
#endif
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.owner >= TT_DSV41_CHIP_OWNERS ||
        h.piece >= dsv41_table_pieces(t, column_rows) || h.buffer > 1u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_stage_flag(h.nonce);
    lander_column_write(local, job.owner_coord[h.owner], dsv41_table_row(t, h.buffer, h.place, first), slot,
                        dsv41_table_piece_rows(t, column_rows, h.piece) * t.row_bytes);
    lander_column_write(local, job.owner_coord[h.owner], dsv41_table_piece_flag(t, h.buffer, h.piece, h.place),
                        DSV41_LANDER_FLAG_STAGE, 16u);
}

// An x_attn piece at `slot`: its rows, and the sums of squares it carries, to router tile `place` here
// (dsv41_router_forward_attn), in the layer's piece's slot under its flag's nonce (dsv41_attn_slot).
static void lander_x_attn(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job);
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users);
#endif
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.owner >= TT_DSV41_CHIP_OWNERS ||
        (h.piece + 1u) * TT_DSV41_AG8_ROWS > column_rows || h.squares > 1u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t piece = h.owner * (column_rows / TT_DSV41_AG8_ROWS) + h.piece;
    lander_stage_flag(dsv41_attn_flag_nonce(shape, job.nonce, h.nonce, piece));
    dsv41_router_forward_attn([&](uint32_t dst, uint32_t src,
                                  uint32_t n) { lander_column_write(local, job.router_coord[h.place], dst, src, n); },
                              dsv41_attn_slot(shape, piece), slot, h.squares ? slot + TT_DSV41_ROW_BYTES : 0u,
                              DSV41_LANDER_FLAG_STAGE);
}

// Whether a job's chunk pieces go as few as hold them (dsv41_chunk_group), their chunks' exponents first
// (dsv41_put_piece): decode's images. The prefill images send each piece of TT_DSV41_SHARED_CHUNKS chunks as its job
// packed it, its header's count unread: dsv41_prefill_u64's member part has no room for the sender's runs.
#if defined(TT_FW_PREFILL)
constexpr bool dsv41_chunk_runs = false;
#else
constexpr bool dsv41_chunk_runs = true;
#endif

// `count` flags 16 B apart from `dst` on `coord` from the lander's flag stage, once the writes before them are
// acknowledged (lander_column_write).
static void lander_column_flags(uint32_t local, uint32_t coord, uint32_t dst, uint32_t count) {
    lander_column_write(local, coord, dst, DSV41_LANDER_FLAG_STAGE, 16u);
    for (uint32_t i = 1; i < count; ++i) {
        noc_write_ctrl_on(NOC1_BASE, DSV41_LANDER_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local, coord, dst + 16u * i,
                          DSV41_LANDER_FLAG_STAGE, 16u, DSV41_LANDER_COLUMN_ID);
    }
}

// A chunk piece at `slot` (a hidden piece, of a half; a q_a piece, or a wo_a piece, of a wave in
// its slot; `pieces` a span, of the block's `spans` of `rows` rows): its pieces of TT_DSV41_SHARED_CHUNKS chunks
// (TtDsv41Ag8Header's count) into router tile `place`'s span here (span h's section of `section` K chunks at
// bases[h]), in two runs where their exponents lie first (dsv41_chunk_runs), then each one's flag (`flags` on, 16 B
// apart) there.
static void lander_chunks(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot, uint32_t spans, uint32_t rows,
                          uint32_t pieces, const uint32_t (&bases)[2], uint32_t section, uint32_t flags) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t count = dsv41_chunk_runs ? h.count : 1u, at = h.piece % pieces;
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.piece >= spans * pieces || count == 0u || at + count > pieces ||
        count * dsv41_job_hidden_bytes(rows) > TT_DSV41_ROW_BYTES) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t base = bases[h.piece / pieces], router = job.router_coord[h.place];
    const uint32_t first = at * TT_DSV41_SHARED_CHUNKS, exps = count * TT_DSV41_SHARED_CHUNKS * rows;
    const auto write = [&](uint32_t dst, uint32_t src, uint32_t n) { lander_column_write(local, router, dst, src, n); };
    lander_stage_flag(h.nonce);
    if (dsv41_chunk_runs) {
        write(base + dsv41_section_exps_at(first, rows), slot, exps);
        write(base + dsv41_section_datums_at(section, first, rows), slot + exps, exps * TT_MVMUL_TILE_DIM);
    } else {
        dsv41_write_chunks(write, base, section, first, count * TT_DSV41_SHARED_CHUNKS, rows, slot);
    }
    lander_column_flags(local, router, flags + h.piece * 16u, count);
}

// An index piece at `slot` (piece k of `jobs` a half, `user_bytes` a user): to router tile place's
// holder of piece k at `holders` + k `half_bytes`, its flag at `flags` + 16 k after it. Decode's: under the prefill
// image an index piece is the launch's scanning chip's (pf_lander_index).
#if !defined(TT_FW_PREFILL)
static void lander_index(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local, uint32_t slot,
                         uint32_t jobs, uint32_t holders, uint32_t half_bytes, uint32_t user_bytes, uint32_t flags) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.piece >= shape.halves * jobs) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t router = job.router_coord[h.place];
    lander_stage_flag(h.nonce);
    lander_column_write(local, router, holders + h.piece * half_bytes, slot,
                        shape.half_rows / shape.user_rows * user_bytes);
    lander_column_write(local, router, flags + h.piece * 16u, DSV41_LANDER_FLAG_STAGE, 16u);
}
#endif

// A compress piece at `slot`: its place's compressor job's slabs of this chip's users of one half (h.owner
// the first of them), each to its user's compressor scanner, then their flags.
static void lander_compress(const TtDsv41LanderJob &job, const Dsv41Shape &shape, const TtDsv41HubCoords &coords,
                            uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t users = dsv41_half_chip_users(shape), chip_users = shape.waves * shape.cell_users;
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.piece >= TT_DSV41_COMPRESS_JOBS || h.owner > chip_users - users ||
        h.owner % users) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t bytes = dsv41_compress_user_bytes(shape.user_rows);
    lander_stage_flag(h.nonce);
    for (uint32_t u = 0; u < users; ++u) {
        lander_column_write(local, coords.compress[h.owner + u],
                            dsv41_compress_slab_addr(shape.user_rows, h.place, h.piece), slot + u * bytes, bytes);
    }
    for (uint32_t u = 0; u < users; ++u) {
        lander_column_write(local, coords.compress[h.owner + u],
                            dsv41_compress_slab_flag(shape.user_rows, h.place, h.piece), DSV41_LANDER_FLAG_STAGE, 16u);
    }
}

#if !defined(TT_FW_PREFILL)
// A KEYS piece's flag line staged at `flag`, its layer in: the piece at `piece`'s first entry and keys behind it, by
// which a looped launch's key writer takes the flag for its layer's piece (dsv41_keys_flag_own). Decode's.
static void dsv41_keys_flag_stage(uint32_t flag, uint32_t piece) {
    const volatile TtDsv41KeysLine &l = *(const volatile TtDsv41KeysLine *)piece;
    PHYS_WR32(flag + 4u, l.entry);
    store_settled(flag + 8u, l.keys);
}
#endif

// A KEYS piece at `slot`: place h.place's piece h.piece (its user's new keys of a chunk, a
// run's user's by its place in the run) to this chip's key writer of chip user h.owner (that user's compressor
// scanner; a run's first user's), then its flag.
static void lander_keys(const Dsv41Shape &shape, const TtDsv41HubCoords &coords, uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.piece >= dsv41_keys_pieces(shape.user_rows) ||
        h.owner >= shape.chip_rows / shape.user_rows) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t writer = coords.compress[h.owner];
    lander_stage_flag(h.nonce);
#if !defined(TT_FW_PREFILL)
    dsv41_keys_flag_stage(DSV41_LANDER_FLAG_STAGE, slot);
#endif
    lander_column_write(local, writer, dsv41_keys_slot(shape.user_rows, h.place, h.piece), slot,
                        dsv41_keys_piece_bytes(shape.user_rows));
    lander_column_write(local, writer, dsv41_keys_flag(shape.user_rows, h.place, h.piece), DSV41_LANDER_FLAG_STAGE,
                        16u);
}

// An index tau piece at `slot`: its place's tau lines, whole, to router tile place's index tau holder, then
// its flag.
static void lander_tau(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.piece != 0u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_stage_flag(h.nonce);
    lander_column_write(local, job.router_coord[h.place], TT_DSV41_ROUTER_INDEX_TAU_ADDR, slot,
#if TT_DSV41_LOWLAT
                        dsv41_job_block_rows(job) * 16u);
#else
                        dsv41_block_rows(job.users) * 16u);
#endif
    lander_column_write(local, job.router_coord[h.place], TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR, DSV41_LANDER_FLAG_STAGE,
                        16u);
}

// A histogram piece's flag's second word, decode's: its place and piece. A read's data can show in L1 after the
// read's count has dropped, so a poll's line that shows late is known from the next poll's by it
// (dsv41_select_swap_in).
constexpr uint32_t dsv41_swap_flag_of(uint32_t place, uint32_t piece) {
    return place << 16 | piece;
}

// An index histogram piece at `slot`: its place's swap lines from row TT_DSV41_SWAP_PIECE_ROWS h on, to
// router tile place's index histogram holder, then its flag.
static void lander_hist(const TtDsv41LanderJob &job, uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
#if TT_DSV41_LOWLAT
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.piece >= dsv41_swap_pieces(dsv41_job_block_rows(job))) {
#else
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.piece >= dsv41_swap_pieces(dsv41_block_rows(job.users))) {
#endif
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_stage_flag(h.nonce);
#if !defined(TT_FW_PREFILL)
    store_settled(DSV41_LANDER_FLAG_STAGE + 4u, dsv41_swap_flag_of(h.place, h.piece));
#endif
    lander_column_write(local, job.router_coord[h.place],
                        TT_DSV41_ROUTER_INDEX_HIST_ADDR + h.piece * TT_DSV41_SWAP_PIECE_BYTES, slot,
                        TT_DSV41_SWAP_PIECE_BYTES);
    lander_column_write(local, job.router_coord[h.place], TT_DSV41_ROUTER_INDEX_HIST_FLAGS_ADDR + 16u * h.piece,
                        DSV41_LANDER_FLAG_STAGE, 16u);
}

// An emit run's line at `run`: its bytes (dsv41_emit_run_bytes) from its offsets and counts.
static uint32_t dsv41_emit_run_at(uint32_t run) {
    const uint32_t a = PHYS_RD32(run + 4u), e = PHYS_RD32(run + 8u);
    return dsv41_emit_run_bytes(a & 0xFFFFu, a >> 16, e & 0xFFFFu, e >> 16);
}

// A positions piece at `slot`: each row's emit run to its home collect's result, its positions and edge
// entries at its offsets, then its line to the piece's place's.
static void lander_positions(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local, uint32_t slot) {
    const volatile TtDsv41PositionsHeader &h =
        *(const volatile TtDsv41PositionsHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.place == job.place || !h.rows || h.rows > TT_DSV41_POSITIONS_PIECE_ROWS ||
        h.set >= TT_DSV41_SCAN_SETS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const volatile TtDsv41HubHomes &homes = ((const volatile TtDsv41HubHomes *)TT_DSV41_HUB_HOMES_ADDR)[h.set];
    for (uint32_t i = 0, run = slot; i < h.rows; run += dsv41_emit_run_at(run), ++i) {
        const Dsv41RowHome at = dsv41_row_home(shape, h.row[i]);
        const uint32_t home = at.chip_row, a = PHYS_RD32(run + 4u), e = PHYS_RD32(run + 8u);
        const uint32_t above_at = a & 0xFFFFu, above = a >> 16, edge_at = e & 0xFFFFu, ties = e >> 16;
        if (h.row[i] >= shape.block_rows || at.place != job.place || PHYS_RD32(run) != h.nonce ||
            PHYS_RD32(run + 12u) != h.row[i] || above_at + above > TT_DSV41_SELECT_TOP ||
            edge_at + ties > TT_DSV41_SELECT_HOME_EDGE ||
            run + dsv41_emit_run_at(run) > slot + TT_DSV41_PIECE_HEADER_AT) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        const uint32_t coord = homes.coord[home], result = homes.addr[home];
        if (above) {
            noc_write_ordered(NOC0_BASE, local, coord, result + 4u * above_at, run + 16u + 4u * (above_at % 4u),
                              4u * above, DSV41_LANDER_WRITE_ID);
        }
        if (ties) {
            noc_write_ordered(NOC0_BASE, local, coord, result + TT_DSV41_SELECT_HOME_EDGES_AT + 8u * edge_at,
                              run + dsv41_emit_edges_at(above_at, above) + 8u * (edge_at % 2u), 8u * ties,
                              DSV41_LANDER_WRITE_ID);
        }
        noc_write_ordered(NOC0_BASE, local, coord, result + TT_DSV41_SELECT_HOME_LINES_AT + 16u * h.place, run, 16u,
                          DSV41_LANDER_WRITE_ID);
    }
}

// A q piece at `slot`: to its row's attention member, its flag after it (dsv41_land_q).
static void lander_q(const TtDsv41LanderJob &job, const TtDsv41HubCoords &coords, uint32_t local, uint32_t slot) {
    const volatile TtDsv41QHeader &h = *(const volatile TtDsv41QHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.row >= job.users) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_stage_flag(h.nonce);
    dsv41_land_q(local, coords.attend[h.row / TT_DSV41_ATTEND_ROWS], h.row % TT_DSV41_ATTEND_ROWS, h.place, slot,
                 DSV41_LANDER_FLAG_STAGE, DSV41_LANDER_WRITE_ID);
}

#if TT_DSV41_LOWLAT
// A kv piece at `slot` (TT_DSV41_PIECE_KV, attention by heads): each of its row group's rows' kv slot of the sender's
// place to the row's attention member here, the row's flag of that place (the layer) after it. A layer is one pair
// by heads, so the group's rows are its first pair's.
static void lander_kv(const TtDsv41LanderJob &job, const Dsv41Shape &shape, const TtDsv41HubCoords &coords,
                      uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.place == job.place || !dsv41_heads_run(shape) ||
        h.piece >= shape.homes * shape.place_groups) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t d = h.piece / shape.place_groups, g = h.piece % shape.place_groups;
    const uint32_t first = dsv41_repack_group_first(shape, g), p = h.place;
    store_settled(DSV41_LANDER_FLAG_STAGE, h.nonce);
    for (uint32_t r = 0; r < dsv41_repack_group_rows(shape, g); ++r) {
        const uint32_t coord = coords.attend[dsv41_chip_block_row(shape, d, first + r) / TT_DSV41_ATTEND_ROWS];
        noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_kv(0u, p), slot + r * TT_DSV41_KV_SLOT_BYTES,
                          TT_DSV41_KV_SLOT_BYTES, DSV41_LANDER_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, coord, dsv41_attend_flag(0u, p), DSV41_LANDER_FLAG_STAGE, 16u,
                          DSV41_LANDER_WRITE_ID);
    }
}

// A top piece at `slot` (TT_DSV41_PIECE_TOP, attention by heads): its block row's top and line to the row's attention
// member here (dsv41_attend_top), which hands its units their slices (dsv41_top_units).
static void lander_top(const TtDsv41LanderJob &job, const Dsv41Shape &shape, const TtDsv41HubCoords &coords,
                       uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.place == job.place || !dsv41_heads_run(shape) ||
        h.piece >= shape.block_rows) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    noc_write_ordered(NOC0_BASE, local, coords.attend[h.piece / TT_DSV41_ATTEND_ROWS], dsv41_attend_top, slot,
                      TT_DSV41_TOP_PIECE_BYTES, DSV41_LANDER_WRITE_ID);
}

// A turn's made piece (TT_DSV41_PIECE_MADE off attention by heads), its entries written to this chip's copy: at a
// later place than its sender's `place`, layer `nonce` to the word of that place's chip user `user` among the made
// flags at this chip's first user's scanner (dsv41_turn_made_flags), staged at the word's offset in its line. An
// earlier place's rows wait for none.
static void lander_turn_made(const TtDsv41LanderJob &job, const Dsv41Shape &shape, const TtDsv41HubCoords &coords,
                             uint32_t local, uint32_t place, uint32_t user, uint32_t nonce) {
    if (user >= TT_DSV41_TURN_USERS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    if (place > job.place) {
        return;
    }
    const uint32_t word = dsv41_turn_made_word(place, user), stage = DSV41_LANDER_FLAG_STAGE + word % 16u;
    store_settled(stage, nonce);
    noc_write_ordered(NOC0_BASE, local, coords.compress[0], dsv41_turn_made_flags(shape.user_rows) + word, stage, 4u,
                      DSV41_LANDER_WRITE_ID);
}

// A made piece at `slot` (TT_DSV41_PIECE_MADE, attention by heads): its user's new main KV entries into this chip's
// copy in DRAM, where its line's page words put them, each entry's exponents and datums from its slot; then, those
// writes acknowledged (the lander's NoC 0 transaction, with every write of the pieces before it), the layer to the
// user's line of the attention members here of its home's rows from the user on, a run's later users' among them.
static void lander_made(const TtDsv41LanderJob &job, const Dsv41Shape &shape, const TtDsv41HubCoords &coords,
                        uint32_t local, uint32_t slot) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    static_assert(TT_DSV41_HUB_LAND_ADDR % 16u == 0u && TT_DSV41_PIECE_SLOT_BYTES % 16u == 0u &&
                      TT_DSV41_COMPRESS_ENTRY_BYTES % 16u == 0u && exps % 16u == 0u && datums % 16u == 0u,
                  "an entry's two writes leave L1 at their DRAM addresses' offsets mod 16 B");
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t users = shape.chip_rows / shape.user_rows;
    TtDsv41MadeLine l;
    copy_words(&l,
               (const volatile TtDsv41MadeLine *)(slot + dsv41_made_piece_bytes(shape.user_rows) -
                                                  uint32_t(sizeof(TtDsv41MadeLine))),
               sizeof(l));
    if (h.place >= shape.homes || h.place == job.place || h.piece >= users || l.keys > shape.user_rows ||
        l.page[0] == 0u || l.page[1] == 0u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t page0 = l.entry / TT_DSV41_KV_PAGE_ENTRIES;
    for (uint32_t k = 0; k < l.keys; ++k) {
        const uint32_t e = l.entry + k, at = e % TT_DSV41_KV_CHUNK_ENTRIES;
        const TtDsv41DramChunk in = dsv41_kv_chunk(l.page[e / TT_DSV41_KV_PAGE_ENTRIES - page0], e);
        const uint32_t coord = tt_bh_dram_coord(in.channel, k % TT_BH_DRAM_ENDPOINTS),
                       entry = slot + k * TT_DSV41_COMPRESS_ENTRY_BYTES;
        noc_write_ordered(NOC0_BASE, local, coord, in.addr + at * exps, entry, exps, DSV41_LANDER_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, coord, in.addr + TT_DSV41_KV_CHUNK_ENTRIES * exps + at * datums,
                          entry + exps, datums, DSV41_LANDER_WRITE_ID);
    }
    noc_wait_done(NOC0_BASE, DSV41_LANDER_WRITE_ID);
    if (!dsv41_heads_run(shape)) {
        lander_turn_made(job, shape, coords, local, h.place, h.piece, h.nonce);
        return;
    }
    store_settled(DSV41_LANDER_FLAG_STAGE, h.nonce);
    const uint32_t end = h.piece + TT_DSV41_MAX_RUN_USERS < users ? h.piece + TT_DSV41_MAX_RUN_USERS : users;
    for (uint32_t r = h.piece * shape.user_rows; r < end * shape.user_rows; ++r) {
        noc_write_ordered(NOC0_BASE, local, coords.attend[dsv41_chip_block_row(shape, h.place, r)],
                          dsv41_attend_made(h.piece), DSV41_LANDER_FLAG_STAGE, 16u, DSV41_LANDER_WRITE_ID);
    }
}

// An entries piece at `slot` (TT_DSV41_PIECE_ENTRIES): at a later place than its sender's, the half's blocks' rows
// into this chip's copy of the ring, a chunk's exponents (its line's first TT_DSV41_TURN_ROWS, staged at their slots'
// offset in the line) and its datums; then, those writes acknowledged, the layer to the half's flag at each of the
// chip's attention members.
static void lander_entries(const TtDsv41LanderJob &job, const TtDsv41HubCoords &coords, uint32_t local, uint32_t slot) {
    constexpr uint32_t rows = TT_DSV41_TURN_ROWS, blocks = TT_DSV41_ATTN_BLOCKS / TT_DSV41_TURN_HALVES,
                       block = TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_ATTN_BLOCKS,
                       lines = TT_DSV41_ATTN_BLOCK_CHUNKS * 16u;
    static_assert(TT_DSV41_HUB_LAND_ADDR % 16u == 0u && TT_DSV41_PIECE_SLOT_BYTES % 16u == 0u && block % 16u == 0u &&
                      rows == 8u,
                  "a half's writes leave L1 at their DRAM addresses' offsets mod 16 B");
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t half = h.piece % TT_DSV41_TURN_HALVES, at = h.piece / TT_DSV41_TURN_HALVES,
                   s = at % TT_DSV41_WINDOW_SLOTS, ring = at / TT_DSV41_WINDOW_SLOTS;
    const uint32_t dram = dsv41_dram_base(dsv41_dram_region_windows) + ring * TT_DSV41_WINDOW_BYTES;
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.place == job.place || s % rows != 0u ||
        dram + TT_DSV41_WINDOW_BYTES > dsv41_dram_region(dsv41_dram_region_windows).end) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    if (h.place > job.place) {
        return;
    }
    const uint32_t coord = tt_bh_dram_coord(0u, 0u);
    for (uint32_t k = 0; k < blocks * TT_DSV41_ATTN_BLOCK_CHUNKS; ++k) {
        const uint32_t from = slot + k / TT_DSV41_ATTN_BLOCK_CHUNKS * block, c = k % TT_DSV41_ATTN_BLOCK_CHUNKS,
                       chunk = half * blocks * TT_DSV41_ATTN_BLOCK_CHUNKS + k, line = from + c * 16u;
        if (s % 16u != 0u) {
            store_settled(line + 8u, PHYS_RD32(line));
            store_settled(line + 12u, PHYS_RD32(line + 4u));
        }
        noc_write_ordered(NOC0_BASE, local, coord, dram + dsv41_window_exp_at(chunk, s), line + s % 16u, rows,
                          DSV41_LANDER_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, coord, dram + dsv41_window_datums_at(chunk, s), from + lines + c * 256u,
                          rows * 16u, DSV41_LANDER_WRITE_ID);
    }
    noc_wait_done(NOC0_BASE, DSV41_LANDER_WRITE_ID);
    store_settled(DSV41_LANDER_FLAG_STAGE, h.nonce);
    for (uint32_t r = 0; r < job.users; ++r) {
        noc_write_ordered(NOC0_BASE, local, coords.attend[r / TT_DSV41_ATTEND_ROWS], dsv41_turn_flag(h.place, half),
                          DSV41_LANDER_FLAG_STAGE, 16u, DSV41_LANDER_WRITE_ID);
    }
}

#endif
// An o piece at `slot`: to its row group's repacker here, its flag (its row's wave's nonce of the piece's
// layer) after it (dsv41_land_o).
static void lander_o(const TtDsv41LanderJob &job, const Dsv41Shape &shape, const TtDsv41HubCoords &coords,
                     uint32_t local, uint32_t slot) {
    const volatile TtDsv41QHeader &h = *(const volatile TtDsv41QHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.row >= job.users) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const Dsv41OSlot at = dsv41_o_slot(shape, h.place, h.row);
    lander_stage_flag(dsv41_o_flag_nonce(shape, job.nonce, h.nonce, h.row));
    dsv41_land_o(local, coords.repack[at.repacker], at.slot, slot, slot + TT_DSV41_Q_PIECE_EXPS,
                 DSV41_LANDER_FLAG_STAGE, DSV41_LANDER_WRITE_ID);
}

// A candidates piece at `slot`: the rows of this chip's users to their owners, with their flags
// (dsv41_push_candidates).
static void lander_candidates(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local, uint32_t slot) {
    const volatile TtDsv41Ag8Header &h = *(const volatile TtDsv41Ag8Header *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const Dsv41Table &t = dsv41_candidate_table;
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job);
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users);
#endif
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.owner >= TT_DSV41_CHIP_OWNERS ||
        h.piece >= dsv41_table_pieces(t, column_rows) || h.buffer > 1u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_stage_flag(h.nonce);
    const bool pushed = dsv41_push_candidates(
        [&](uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes) {
            noc_write_ordered(NOC0_BASE, local, coord, dst, src, bytes, DSV41_LANDER_WRITE_ID);
        },
        job.owner_coord, shape, job.place, h.place, h.buffer, h.owner * column_rows + h.piece * t.piece_rows,
        dsv41_table_piece_rows(t, column_rows, h.piece), slot, DSV41_LANDER_FLAG_STAGE);
    if (!pushed) {
        ep32_fail(TT_EP32_ERROR_PIECE);
    }
}

// An Engram request at `slot`: its lines of the chip's buckets into the server's table, each then flagged.
static void lander_engram_request(const TtDsv41LanderJob &job, const TtDsv41HubCoords &coords, uint32_t local,
                                  uint32_t slot) {
    const volatile TtDsv41EngramHeader &h = *(const volatile TtDsv41EngramHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t asker = h.asker, server = job.owner_coord[TT_DSV41_ENGRAM_SERVER];
    if (asker >= TT_DSV41_ENGRAM_ASKERS ||
        dsv41_engram_steps_past(h.nonce, dsv41_step_base(h.nonce, job.nonce)) == 0u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_stage_flag(h.nonce);
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        const uint32_t lookup = coords.engram_lookup[m];
        if (lookup >= TT_DSV41_ENGRAM_LOOKUPS) {
            continue;
        }
        lander_column_write(local, server, dsv41_engram_request(m, asker), slot + dsv41_engram_request_line(m, lookup),
                            TT_DSV41_ENGRAM_LINE_BYTES);
        lander_column_write(local, server, dsv41_engram_request_flag(m, asker), DSV41_LANDER_FLAG_STAGE,
                            TT_EP32_FLAG_STRIDE);
    }
}

// An x piece's bytes at `slot` to `dram` on the channel of its section in the chip's DRAM (`local0` on NoC 0) and,
// once that is acknowledged, its flag at `flag` on the landed flags' owner.
static void lander_x_write(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local, uint32_t slot,
                           const TtDsv41EngramHeader &h, uint32_t dram, uint32_t flag) {
    noc_write_ordered(NOC0_BASE, local0,
                      tt_bh_dram_coord(h.lookup % TT_BH_DRAM_CHANNELS, h.piece % TT_BH_DRAM_ENDPOINTS), dram, slot,
                      h.bytes, DSV41_LANDER_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_LANDER_WRITE_ID);
    lander_stage_flag(h.nonce);
    lander_column_write(local, job.owner_coord[TT_DSV41_ENGRAM_LANDED], flag, DSV41_LANDER_FLAG_STAGE,
                        TT_EP32_FLAG_STRIDE);
}

// A piece of the drafter's means at `slot` (header `h`): a place's piece of a section of the launch's, to its
// offset in the section in the chip's DRAM, then flagged (lander_x_write).
static void lander_means_x(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local0, uint32_t local,
                           uint32_t slot, const TtDsv41EngramHeader &h) {
    const uint32_t half = h.piece / TT_DSV41_MEANS_MAX_PIECES, i = h.piece % TT_DSV41_MEANS_MAX_PIECES;
    if (h.lookup >= TT_DSV41_MEANS_SECTIONS || h.group >= dsv41_engram_groups(shape) || half > 1u ||
        ((h.nonce ^ job.nonce) & ~TT_NONCE_COUNT_MASK) != 0u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t rows = dsv41_engram_group_rows(shape, h.group);
    if (i >= dsv41_means_pieces(rows) || h.bytes != dsv41_means_piece_bytes(rows, i) ||
        h.offset != dsv41_means_piece_offset(rows, half, i)) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_x_write(job, local0, local, slot, h, dsv41_means_x_dram(h.group, h.lookup) + h.offset,
                   dsv41_owner_means_x_flag(h.group, h.lookup, h.piece));
}

// A piece of the ring rows' kv at `slot` (header `h`): the rows of this chip from a place of its block, a group
// and stage of the launch's, to their slot in the chip's DRAM on that place's channel, then flagged (lander_x_write).
static void lander_ring_rows(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local0, uint32_t local,
                             uint32_t slot, const TtDsv41EngramHeader &h) {
#if TT_DSV41_LOWLAT
    // By heads a piece is a home group's rows of the block (dsv41_rings_home_rows).
    const uint32_t groups = dsv41_rings_home_groups(shape, job.heads),
                   bytes = dsv41_rings_home_rows(shape, job.heads) * TT_DSV41_ENGRAM_PARK_ROW_BYTES;
    if (!dsv41_rings_home_shape_runs(shape) || (job.heads && !dsv41_rings_heads_run(shape)) ||
        h.lookup >= TT_DSV41_BLOCK_CHIPS || h.group >= groups || h.piece >= TT_DSV41_DRAFT_STAGES || h.bytes != bytes ||
        h.offset != 0u || ((h.nonce ^ job.nonce) & ~TT_NONCE_COUNT_MASK) != 0u) {
#else
    if (!dsv41_rings_home_shape_runs(shape) || h.lookup >= TT_DSV41_BLOCK_CHIPS ||
        h.group >= dsv41_engram_groups(shape) || h.piece >= TT_DSV41_DRAFT_STAGES ||
        h.bytes != dsv41_rings_home_bytes(shape) || h.offset != 0u ||
        ((h.nonce ^ job.nonce) & ~TT_NONCE_COUNT_MASK) != 0u) {
#endif
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_x_write(job, local0, local, slot, h, dsv41_rings_home_dram(h.group, h.piece),
                   dsv41_owner_ring_rows_flag(h.group, h.piece, h.lookup));
}

// An Engram x piece at `slot`: its bytes to their place in the chip's x area in DRAM (`local0` on NoC 0) and,
// once that is acknowledged, its flag at the landed flags' owner (lander_x_write).
static void lander_engram_x(const TtDsv41LanderJob &job, const Dsv41Shape &shape, uint32_t local0, uint32_t local,
                            uint32_t slot) {
    TtDsv41EngramHeader h;
    copy_words(&h, (const volatile TtDsv41EngramHeader *)(slot + TT_DSV41_PIECE_HEADER_AT), sizeof(h));
    if (h.module == TT_DSV41_MEANS_MODULE) {
        lander_means_x(job, shape, local0, local, slot, h);
        return;
    }
    if (h.module == TT_DSV41_RING_ROWS_MODULE) {
        lander_ring_rows(job, shape, local0, local, slot, h);
        return;
    }
    if (h.module >= TT_DSV41_ENGRAM_MODULES || h.lookup >= TT_DSV41_ENGRAM_LOOKUPS ||
        h.group >= dsv41_engram_groups(shape) ||
        dsv41_engram_steps_past(h.nonce, dsv41_step_base(h.nonce, job.nonce)) == 0u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t rows = dsv41_engram_group_rows(shape, h.group);
    if (h.piece >= dsv41_engram_x_pieces(rows) || h.bytes != dsv41_engram_x_piece_bytes(rows, h.piece)) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    lander_x_write(job, local0, local, slot, h,
                   dsv41_engram_x_dram(h.module, h.group, h.lookup) + h.piece * TT_DSV41_ENGRAM_X_PIECE_BYTES,
                   dsv41_engram_x_flag(h.module, h.group, h.lookup, h.piece));
}

#if defined(TT_FW_PREFILL)
// The prefill image's own piece, a run's tops on its home chip (dsv41_prefill_fw.cpp).
static void pf_lander_top(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot);
// The prefill image's own piece, a chain's compress job's entries on its run's home chip (dsv41_prefill_fw.cpp).
static void pf_lander_entries(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot);
// A chain's index piece on the launch's scanning chip (dsv41_prefill_fw.cpp).
[[gnu::noinline]] static void pf_lander_index(const TtDsv41LanderJob &job, uint32_t kind, uint32_t local0,
                                              uint32_t local1, uint32_t slot);
// A q piece's flag that waits for the piece's writes to be acknowledged: its line on the run's dealer (0: none), its
// layer and the lander's wall clock at the take. A lander holds one a write transaction, and counts its q pieces. With
// them it holds the run rows it lands pieces of in the step of its last q piece (pf_lander_rows): `step` is that step
// plus one, 0 before its first. And its home line, once a piece has found it its job's launch's (`lined`).
struct PfLanderFlag {
    uint32_t line, layer, taken;
};
struct PfLanderFlags {
    PfLanderFlag held[2];
    uint32_t pieces;
    uint32_t step, rows;
    TtDsv41PfHomeLine line;
    bool lined;
};
// A q piece on a run's home chip (dsv41_prefill_fw.cpp); false on a hub with no home line of its launch.
static bool pf_lander_q(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot,
                        PfLanderFlags &flags);
// The held flags whose writes are acknowledged sent, each of them once its writes are with `wait`.
static void pf_lander_flags(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, PfLanderFlags &flags,
                            bool wait);
// A row piece and a marker piece on a chain's chip, by expert (dsv41_prefill_fw.cpp).
static void pf_land_row(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot);
static void pf_land_marker(const TtDsv41LanderJob &job, uint32_t local1, uint32_t slot);
#endif

// The hub's lander (TtDsv41LanderJob), on its NCRISC: each piece of the land ring in turn by its kind, its slot freed
// once its writes have left L1; done once the hub's stop line shows the nonce and no piece is waiting.
extern "C" void dsv41_lander_main() {
    TtDsv41LanderJob job;
    copy_words(&job, (const volatile TtDsv41LanderJob *)TT_DSV41_HUB_LANDER_ADDR, sizeof(job));
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#if defined(TT_FW_PREFILL)
    // The chain's front pieces (x_attn, q_a, o) land by the launch's front roles' shape.
    const Dsv41Shape fronts = pf_fronts_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape &fronts = shape;
#endif
    TtDsv41HubCoords coords;
    copy_words(&coords, (const volatile TtDsv41HubCoords *)TT_DSV41_HUB_COORDS_ADDR, sizeof(coords));
    const uint32_t local = noc_local_coord(NOC0_BASE);
    const Dsv41Caster caster{NOC1_BASE, DSV41_LANDER_BUF, DSV41_LANDER_CAST_ID, noc_local_coord(NOC1_BASE)};
    volatile uint32_t *freed = (volatile uint32_t *)TT_DSV41_HUB_LAND_LINE_ADDR;
    freed[0] = 0u;
    store_settled((uint32_t)&freed[1], job.xfer_nonce);
#if defined(TT_FW_PREFILL)
    // Its home line is read at its first q piece (`lined`), so none is laid here.
    PfLanderFlags pf_flags;
    pf_flags.held[0] = {0u, 0u, 0u};
    pf_flags.held[1] = {0u, 0u, 0u};
    pf_flags.pieces = 0u;
    pf_flags.step = 0u;
    pf_flags.rows = 0u;
    pf_flags.lined = false;
    SumRecordLander records = sum_record_land_begin(DSV41_LANDER_WRITE_ID, DSV41_LANDER_WRITE2_ID);
#endif
    for (uint32_t i = 0;;) {
        const uint32_t slot = TT_DSV41_HUB_LAND_ADDR + i % TT_DSV41_HUB_LAND_SLOTS * TT_DSV41_PIECE_SLOT_BYTES;
        const volatile uint32_t *tail = (const volatile uint32_t *)(slot + TT_DSV41_PIECE_BYTES);
        const uint32_t tag = tt_pump_piece_tag(job.land_tag, i);
        FENCE(); // The pieces land behind the data cache.
        if (tail[0] != tag || tail[4] != tag) {
#if defined(TT_FW_PREFILL)
            pf_lander_flags(job, local, caster.local, pf_flags, false);
            sum_record_land_flush(records, local);
#endif
            if (PHYS_RD32(job.stop_addr) == job.nonce) {
                break;
            }
            continue;
        }
        const uint32_t kind = tail[5];
#if defined(TT_FW_PREFILL)
        if (kind == TT_DSV41_PIECE_ROW) {
            pf_land_row(job, local, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_MARKER) {
            pf_land_marker(job, caster.local, slot);
#else
#if TT_DSV41_LOWLAT
        if (kind == TT_DSV41_PIECE_ROW && job.farm) {
            lander_farm_row(job, shape, local, slot);
        } else if (kind == TT_DSV41_PIECE_FARM) {
            lander_farm_part(job, local, slot);
        } else if (kind == TT_DSV41_PIECE_ROW) {
#else
        if (kind == TT_DSV41_PIECE_ROW) {
#endif
            lander_row(job, caster, local, slot);
        } else if (kind == TT_DSV41_PIECE_MARKER) {
            lander_marker(job, caster.local, slot);
#endif
        } else if (kind == TT_DSV41_PIECE_COLUMN) {
#if defined(TT_FW_PREFILL)
            sum_record_column(job, records, local, slot);
#else
            lander_column(job, local, slot);
#endif
        } else if (kind == TT_DSV41_PIECE_AG8) {
            lander_ag8(job, shape, local, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_PARTIALS) {
            lander_table(job, caster.local, slot, dsv41_hc_table);
        } else if (kind == TT_DSV41_PIECE_CANDIDATES) {
            lander_candidates(job, shape, local, slot);
        } else if (kind == TT_DSV41_PIECE_HIDDEN) {
            lander_chunks(job, caster.local, slot, shape.spans, shape.span_rows, TT_DSV41_SHARED_GATE_UP_JOBS,
                          {TT_DSV41_ROUTER_HIDDEN_ADDR, TT_DSV41_ROUTER_HIDDEN_ADDR + TT_DSV41_ROUTER_HIDDEN_BYTES},
                          TT_DSV41_SHARED_DOWN_SECTION_CHUNKS, TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR);
        } else if (kind == TT_DSV41_PIECE_X_ATTN) {
            lander_x_attn(job, fronts, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_Q_A) {
            lander_chunks(job, caster.local, slot, fronts.slots, dsv41_wave_block_rows(fronts), TT_DSV41_Q_A_PIECES,
                          {TT_DSV41_ROUTER_Q_A_ADDR, TT_DSV41_ROUTER_Q_A_ADDR + TT_DSV41_ROUTER_Q_A_BYTES},
                          TT_DSV41_Q_A_CHUNKS, TT_DSV41_ROUTER_Q_A_FLAGS_ADDR);
#if defined(TT_FW_PREFILL)
        } else if (kind == TT_DSV41_PIECE_Q && pf_lander_q(job, local, caster.local, slot, pf_flags)) {
#endif
        } else if (kind == TT_DSV41_PIECE_Q) {
            lander_q(job, coords, local, slot);
        } else if (kind == TT_DSV41_PIECE_O) {
            lander_o(job, fronts, coords, local, slot);
#if TT_DSV41_LOWLAT
        } else if (kind == TT_DSV41_PIECE_KV) {
            lander_kv(job, shape, coords, local, slot);
        } else if (kind == TT_DSV41_PIECE_TOP) {
            lander_top(job, shape, coords, local, slot);
        } else if (kind == TT_DSV41_PIECE_MADE) {
            lander_made(job, shape, coords, local, slot);
        } else if (kind == TT_DSV41_PIECE_ENTRIES) {
            lander_entries(job, coords, local, slot);
#endif
#if defined(TT_FW_PREFILL)
        } else if (kind == TT_DSV41_PIECE_INDEX_Q || kind == TT_DSV41_PIECE_INDEX_W) {
            pf_lander_index(job, kind, local, caster.local, slot);
#else
        } else if (kind == TT_DSV41_PIECE_INDEX_Q) {
            lander_index(job, shape, caster.local, slot, TT_DSV41_INDEX_Q_JOBS, dsv41_router_index_q(0u, 0u),
                         TT_DSV41_INDEX_Q_HALF_BYTES, dsv41_index_piece_bytes(shape.user_rows),
                         TT_DSV41_ROUTER_INDEX_Q_FLAGS_ADDR);
        } else if (kind == TT_DSV41_PIECE_INDEX_W) {
            lander_index(job, shape, caster.local, slot, 1u, dsv41_router_index_w(0u), TT_DSV41_INDEX_W_HALF_BYTES,
                         dsv41_index_w_user_bytes(shape.user_rows), TT_DSV41_ROUTER_INDEX_W_FLAGS_ADDR);
#endif
        } else if (kind == TT_DSV41_PIECE_INDEX_TAU) {
            lander_tau(job, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_POSITIONS) {
            lander_positions(job, shape, local, slot);
        } else if (kind == TT_DSV41_PIECE_INDEX_HIST) {
            lander_hist(job, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_COMPRESS) {
            lander_compress(job, shape, coords, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_KEYS) {
            lander_keys(shape, coords, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_WO_A) {
            lander_chunks(job, caster.local, slot, shape.slots, dsv41_wave_block_rows(shape), TT_DSV41_WO_A_PIECES,
                          {dsv41_router_wo_a(0u), dsv41_router_wo_a(1u)}, TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM,
                          TT_DSV41_ROUTER_WO_A_FLAGS_ADDR);
        } else if (kind == TT_DSV41_PIECE_ENGRAM_REQUEST) {
            lander_engram_request(job, coords, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_ENGRAM_X) {
            lander_engram_x(job, shape, local, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_EDGE) {
            lander_edge(job, caster.local, slot);
#if defined(TT_FW_PREFILL)
        } else if (kind == TT_DSV41_PIECE_PF_TOP) {
            pf_lander_top(job, local, caster.local, slot);
        } else if (kind == TT_DSV41_PIECE_PF_ENTRIES) {
            pf_lander_entries(job, local, caster.local, slot);
#endif
        } else {
            ep32_fail(TT_EP32_ERROR_ROUTE);
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        noc_wait_accepted(NOC1_BASE, DSV41_LANDER_BUF);
        while (!noc_writes_sent(NOC0_BASE, DSV41_LANDER_WRITE_ID) ||
#if defined(TT_FW_PREFILL)
               !noc_writes_sent(NOC0_BASE, DSV41_LANDER_WRITE2_ID) ||
#endif
               !noc_writes_sent(NOC1_BASE, DSV41_LANDER_COLUMN_ID)) {
        }
        ++i;
        store_settled((uint32_t)&freed[0], i);
    }
#if defined(TT_FW_PREFILL)
    pf_lander_flags(job, local, caster.local, pf_flags, true);
    sum_record_land_end(records, local);
#endif
    noc_wait_accepted(NOC1_BASE, DSV41_LANDER_BUF);
    while (!noc_idle(NOC1_BASE, DSV41_LANDER_CLAIM_ID)) {
    }
    noc_wait_done(NOC0_BASE, DSV41_LANDER_WRITE_ID);
    noc_wait_done(NOC1_BASE, DSV41_LANDER_COLUMN_ID);
    store_settled(TT_DSV41_HUB_DONE_ADDR, job.nonce);
}

TT_NCRISC_ENTRY(dsv41_lander_start, dsv41_lander_main);

static void dsv41_mhc(const volatile TtDsv41MhcJob &job) {
    if (job.rows == 0u || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtDsv41MhcMix *mix = (const volatile TtDsv41MhcMix *)job.mix_addr;
    const uint32_t begin = wall_clock();
    uint32_t sfpu = 0;
    setup_f32_sfpu<DataFormat::FP32>();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t first = 0; first < job.rows; first += mhc_group) {
            const uint32_t n = job.rows - first < mhc_group ? job.rows - first : mhc_group;
            set_base_cfg(L1Base::Unpack0, job.input_addr + first * uint32_t(sizeof(TtDsv41MhcRow)));
            for (uint32_t r = 0; r < n; ++r) {
                unpack_f32_to_dst_blocks(r * mhc_in_blocks, mhc_in_blocks, r * mhc_row_rows);
            }
            wait_tensix(WAIT_UNPACK0);
            set_base_cfg(L1Base::Unpack0, job.weight_addr);
            for (uint32_t r = 0; r < n; ++r) {
                unpack_f32_to_dst_blocks(0u, mhc_weight_blocks, r * mhc_row_rows + mhc_in_blocks * 4u);
            }
            wait_tensix(WAIT_UNPACK0);
            const uint32_t t = wall_clock();
            PHYS_WR32(PC_BUF(1u), DSV41_MATH_SITE);
            PHYS_WR32(PC_BUF(1u), n);
            for (uint32_t r = 0; r < n; ++r) {
                PHYS_WR32(PC_BUF(1u), (uint32_t)(mix + first + r));
            }
            pcbuf_wait_idle(1u);
            sfpu += wall_clock() - t;
            for (uint32_t r = 0; r < n; ++r) {
                pack_dst_rows(r * mhc_row_rows + mhc_out_row, mhc_out_rows,
                              job.output_addr + (first + r) * uint32_t(sizeof(TtDsv41MhcOut)), 64u);
            }
        }
    }
    trisc_stop(1u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = sfpu;
}

// TRISC1's part: a group's dots of each row BRISC hands it.
extern "C" void dsv41_mhc_dots_math_main() {
    trisc_thread_init();
    TTI_REPLAY(0u, mhc_dots_replay, 0u, 1u);
    sfpu_mhc_dots6_body<0u>();
    TTI_REPLAY(mhc_dots_replay, mhc_dots_replay, 0u, 1u);
    sfpu_mhc_dots6_body<6u>();
    for (;;) {
        (void)pcbuf_pop();
        mhc_dots6<0u>();
        mhc_dots6<6u>();
        for (uint32_t d = 0; d < TT_DSV41_MHC_DOT_GROUP; ++d) {
            tensix_instruction(TT_OP_SETC16(1u, 4u * d));
            sfpu_mhc_dot_total();
        }
        TTI_SETC16(1u, 0u);
    }
}

TT_TRISC_ENTRY(dsv41_mhc_dots_math_start, dsv41_mhc_dots_math_main);

static void dsv41_mhc_dots(const volatile TtDsv41MhcDotsJob &job) {
    if (job.rows == 0u || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    constexpr uint32_t group_bytes = TT_DSV41_MHC_DOT_GROUP * TT_DSV41_MHC_K * 4u;
    const uint32_t begin = wall_clock();
    uint32_t sfpu = 0;
    setup_f32_sfpu<DataFormat::FP32>();
    trisc_start(1u, dsv41_mhc_dots_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t g = 0; g < TT_DSV41_MHC_DOTS / TT_DSV41_MHC_DOT_GROUP; ++g) {
            set_base_cfg(L1Base::Unpack0, job.fn_addr + g * group_bytes);
            unpack_f32_to_dst_blocks(0u, TT_DSV41_MHC_DOT_GROUP * mhc_k_blocks, 0u);
            for (uint32_t r = 0; r < job.rows; ++r) {
                set_base_cfg(L1Base::Unpack0, job.streams_addr + r * TT_DSV41_MHC_K * 4u);
                unpack_f32_to_dst_blocks(0u, mhc_k_blocks, mhc_dots_h_row);
                wait_tensix(WAIT_UNPACK0);
                const uint32_t t = wall_clock();
                PHYS_WR32(PC_BUF(1u), r);
                pcbuf_wait_idle(1u);
                sfpu += wall_clock() - t;
                pack_dst_rows(
                    mhc_dots_out_row, TT_DSV41_MHC_DOT_GROUP * 4u,
                    job.output_addr + r * uint32_t(sizeof(TtDsv41MhcDots)) + g * TT_DSV41_MHC_DOT_GROUP * 256u, 64u);
            }
        }
    }
    trisc_stop(1u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = sfpu;
}

extern "C" void dsv41_router_tile_start();

// A router tile's reads of its weights, TRISC2's on NoC 0's read initiator under a transaction of their own. No other
// core of the tile has either: a hub's TRISC0 holds initiator 3 of each NoC, its TRISC1 NoC 0's atomic one, its
// lander NoC 0's write one and NoC 1's read one, its BRISC NoC 1's; a spare's other cores issue nothing. The
// transaction is past those the pump hub clears at its start.
#define DSV41_ROUTER_GATE_BUF NOC_READ_BUF
#define DSV41_ROUTER_GATE_ID 15u
static_assert(DSV41_ROUTER_GATE_BUF != PUMP_PIECE_BUF && DSV41_ROUTER_GATE_BUF != PUMP_LAND_BUF &&
              DSV41_ROUTER_GATE_BUF != NOC_WRITE_BUF && DSV41_ROUTER_GATE_ID > PUMP_TAKEN_ID &&
              DSV41_ROUTER_GATE_ID > PUMP_LAND_ID && DSV41_ROUTER_GATE_ID != DSV41_LANDER_WRITE_ID);

// A router tile's launch's shape: a home's chip's rows from its pieces, a bench's wave and the homes from its line's
// word (TT_DSV41_ROUTER_BENCH_WAVE_ADDR). The chain's waves and the block's halves are the same at any rows a user.
static Dsv41Shape dsv41_router_tile_shape(const volatile TtDsv41RouterTile &t) {
#if TT_DSV41_LOWLAT
    const uint32_t bench_wave = poll_word(TT_DSV41_ROUTER_BENCH_WAVE_ADDR);
    return dsv41_bench_shape(t.pieces * TT_DSV41_AG8_ROWS / dsv41_homes_of(bench_wave), TT_DSV41_STEP_USER_ROWS,
                             bench_wave);
#else
    return dsv41_bench_shape(t.pieces * TT_DSV41_AG8_ROWS / TT_DSV41_BLOCK_CHIPS, TT_DSV41_STEP_USER_ROWS,
                             poll_word(TT_DSV41_ROUTER_BENCH_WAVE_ADDR));
#endif
}
#if defined(TT_FW_PREFILL)
// The shape a router tile's launch's front roles go by (dsv41_fronts_shape), from the same word: x_attn's half's.
static Dsv41Shape pf_router_tile_fronts(const volatile TtDsv41RouterTile &t) {
    return pf_fronts_shape(t.pieces * TT_DSV41_AG8_ROWS / TT_DSV41_BLOCK_CHIPS, TT_DSV41_STEP_USER_ROWS,
                           poll_word(TT_DSV41_ROUTER_BENCH_WAVE_ADDR));
}
#endif

// The layers and source of a step of kind `kind` of a router tile's launch: the table's, or under a loop the kind's
// (TtDsv41RouterKind, in the kind's store's tables).
static TtDsv41RouterKind dsv41_router_kind(const volatile TtDsv41RouterTile &t, uint32_t kind) {
    if (!(t.step_ends & TT_DSV41_STEP_LOOP)) {
        return {t.layers, t.source};
    }
    const volatile TtDsv41RouterKind &stored = *(const volatile TtDsv41RouterKind *)dsv41_kind_tables(kind);
    return {stored.layers, stored.source};
}

// TRISC2 started as the tile's router (TtDsv41RouterTile) if it has layers, which a `required` router and a head's
// must: false on a shape, a bench's wave, ends or a step kind's layers and source it does not take, failing
// TT_EP32_ERROR_JOB.
static bool dsv41_router_tile_launch(bool required) {
    const volatile TtDsv41RouterTile &t = *(const volatile TtDsv41RouterTile *)TT_DSV41_ROUTER_TILE_ADDR;
    const bool routes = t.layers != 0u;
    bool sourced = poll_word(TT_DSV41_ROUTER_CHANNEL_ADDR) < TT_BH_DRAM_CHANNELS;
    for (uint32_t k = 0; k < TT_DSV41_STEP_KINDS; ++k) {
        const TtDsv41RouterKind kind = dsv41_router_kind(t, k);
        const uint32_t slot = kind.source & ~TT_DSV41_ROUTER_SOURCE_STRIDE;
        sourced = sourced && slot < TT_DSV41_TABLE_LAYERS && (!routes || kind.layers != 0u) &&
                  dsv41_wave_layers_fit(kind.layers) &&
                  (slot == kind.source || kind.layers <= dsv41_slot_cycle(slot).slots);
    }
    if (((required || t.step_ends) && !routes) || (t.step_ends & ~(TT_DSV41_STEP_HEAD | TT_DSV41_STEP_LOOP)) ||
#if defined(TT_FW_PREFILL)
        // The prefill image's steps have no head: a loop's router tile's ends are the loop's alone.
        (t.step_ends & TT_DSV41_STEP_HEAD) ||
#else
        (t.step_ends & (TT_DSV41_STEP_HEAD | TT_DSV41_STEP_LOOP)) == TT_DSV41_STEP_LOOP ||
#endif
        (routes && (t.pieces == 0u || t.pieces > TT_DSV41_ROUTER_LAYER_PIECES || !sourced ||
                    (poll_word(TT_DSV41_ROUTER_BENCH_WAVE_ADDR) && !dsv41_shape_runs(dsv41_router_tile_shape(t)))))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    if (routes) {
        trisc_launch(2u, dsv41_router_tile_start);
    }
    return true;
}
static void router_tile_wait(uint32_t nonce);

// A dsv41 hub (TT_EP32_KIND_DSV41_HUB): the pump hub, its NCRISC the lander (of a shape the step runs), which it waits
// out, and with router tile layers its TRISC2 the router, which it waits out after.
static void dsv41_hub(const volatile TtEp32PumpHubJob &job) {
    const bool routes = poll_word(TT_DSV41_ROUTER_TILE_ADDR + offsetof(TtDsv41RouterTile, layers)) != 0u;
    if (!dsv41_shape_runs(
            dsv41_bench_shape(poll_word(TT_DSV41_HUB_LANDER_ADDR + offsetof(TtDsv41LanderJob, users)),
                              poll_word(TT_DSV41_HUB_LANDER_ADDR + offsetof(TtDsv41LanderJob, user_rows)),
                              poll_word(TT_DSV41_HUB_LANDER_ADDR + offsetof(TtDsv41LanderJob, bench_wave_rows))))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
#if defined(TT_FW_PREFILL)
    if (!pf_hub_waves_agree(job.nonce)) {
        return;
    }
#endif
    if (!dsv41_router_tile_launch(false)) {
        return;
    }
    ncrisc_launch(dsv41_lander_start);
    ep32_pump_hub(job);
    while (poll_word(TT_DSV41_HUB_DONE_ADDR) != job.nonce) {
    }
    ncrisc_halt();
    noc_clear_outstanding(NOC1_BASE, DSV41_LANDER_CAST_ID);
    if (routes) {
        router_tile_wait(job.nonce);
    }
}

// The mHC mix bench (TtDsv41MhcMixJob).
static void dsv41_mhc_mix(const volatile TtDsv41MhcMixJob &job) {
    if (job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    uint32_t sfpu = 0;
    setup_f32_sfpu<DataFormat::FP32>();
    trisc_start(1u, dsv41_mhc_mix_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        set_base_cfg(L1Base::Unpack0, job.input_addr);
        unpack_f32_to_dst_blocks(0u, TT_DSV41_MHC_MIX_IN, 0u);
        wait_tensix(WAIT_UNPACK0);
        const uint32_t t = wall_clock();
        PHYS_WR32(PC_BUF(1u), job.params_addr);
        pcbuf_wait_idle(1u);
        sfpu += wall_clock() - t;
        pack_dst_rows(0u, TT_DSV41_MHC_DOTS * 4u, job.output_addr, 64u);
    }
    trisc_stop(1u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = sfpu;
}

// Unpacker 0 tileizes K block `block` of the bank's rows (its base) transposed into SrcA (in tileize mode a step of
// the input Y counter is 16 datums, measured), unpacker 1 the block's plane `plane` into SrcB (input Y the plane, Z
// the block). The planes held a K block are the form's (`planes` below): TT_DSV41_HC_PLANES here, a dot member's
// TT_DSV41_HC_DOT_PLANES (dsv41_hc_dots_fw.cpp).
static void hc_dots_unpack(uint32_t block, uint32_t plane) {
    tensix_instruction(TT_OP_SETADC(1u, 0u, 1u, 2u * block));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, plane));
    tensix_instruction(TT_OP_SETADC(2u, 0u, 2u, block));
    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

template<uint32_t planes> static void hc_dots_setup(uint32_t planes_addr) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, false);
    unpack0_config(DataFormat::BF16, 32u, 2u * TT_DSV41_HC_K_BLOCKS, 0u, true, false);
    cfg(72, uint32_t(DataFormat::BF16) | 1u << 8 | 1u << 9 | TT_DSV41_HC_K * 2u >> 4 << 16); // transpose, tileize
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BF16, TT_DSV41_HC_BLOCK_DATUMS);
    cfg(113u, planes); // unpack1: Y dimension, a K block's planes
    set_base_cfg(L1Base::Unpack1, planes_addr);
    TTI_SETADCXX(1u, TT_DSV41_HC_BANK_ROWS * 32u - 1u, 0u);
    TTI_SETADCXX(2u, TT_DSV41_HC_BLOCK_DATUMS - 1u, 0u);
    mvmul_reset_state();
}

// Puts back hw_init's unpacker 1 descriptor, Y dimension and X span, and ep32's AddrMods.
static void hc_dots_end() {
    mvmul_reset_state();
    unpack1_descriptor(DataFormat::BF16, 4u * TT_MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113u, 8u);
    TTI_SETADCXX(2u, 63u, 0u);
    ep32_addrmods();
}

// The dots of `rows` rows at `rows_addr` into Dst from row 0, TRISC1 (hc_dots_math) issuing the MVMULs: each bank's
// K blocks and their planes in turn.
template<uint32_t planes> static void hc_dots(uint32_t rows_addr, uint32_t rows) {
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_HC_DOTS);
    PHYS_WR32(PC_BUF(1u), rows);
    for (uint32_t first = 0; first < rows; first += TT_DSV41_HC_BANK_ROWS) {
        TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, rows_addr + first * TT_DSV41_HC_K * 2u);
        for (uint32_t block = 0; block < TT_DSV41_HC_K_BLOCKS; ++block) {
            for (uint32_t plane = 0; plane < planes; ++plane) {
                hc_dots_unpack(block, plane);
            }
        }
    }
    pcbuf_wait_idle(1u);
}

static void dsv41_hc_dots(const volatile TtDsv41HcDotsJob &job) {
    const uint32_t rows = job.rows;
    if (rows == 0u || rows % TT_DSV41_HC_BANK_ROWS || rows > TT_DSV41_HC_MAX_ROWS || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    hc_dots_setup<TT_DSV41_HC_PLANES>(job.planes_addr);
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        hc_dots<TT_DSV41_HC_PLANES>(job.rows_addr, rows);
        pack_dst_rows(0u, rows / 8u * TT_DSV41_HC_FACE_ROWS, job.output_addr, 64u);
    }
    trisc_stop(1u);
    hc_dots_end();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

#include "decode/dsv41_router_fw.cpp"

// The shared expert's unpackers (TtDsv41SharedJob) for `blocks` blocks and sections of `section` K chunks: unpacker 0
// a K chunk's tiles a bank (W a section's banks), unpacker 1 a block's span a bank (X a span, Y a section's spans).
static void shared_setup(uint32_t blocks, uint32_t section) {
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
    unpack0_config(DataFormat::BFP8, 16u, 16u, TT_DSV41_SHARED_TILES, true, false);
    cfg(66, section); // unpack0: W dimension, a section's banks
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BFP8, TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM);
    cfg(113u, section * blocks);           // unpack1: Y dimension, a section's spans
    cfg(120u, uint32_t(DataFormat::BFP8)); // unpack1: out format
    TTI_SETADCXX(1u, TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
    TTI_SETADCXX(2u, TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
    mvmul_reset_state();
}

// shared_setup once the unpackers' counters are zero again (an FP32 unpack or a matmul before leaves them past it).
static void shared_begin(uint32_t blocks, uint32_t section) {
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    shared_setup(blocks, section);
}

// TRISC1's MVMULs of a shared matmul of `blocks` blocks over `k_chunks` K chunks started in `mode`
// (DSV41_SHARED_SWIGLU, its rows' scales FP32 at `scales`; DSV41_SHARED_KEEP), the unpackers back at their sections'
// starts.
static void shared_math_begin(uint32_t blocks, uint32_t k_chunks, uint32_t mode, uint32_t scales) {
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_SHARED);
    PHYS_WR32(PC_BUF(1u), blocks);
    PHYS_WR32(PC_BUF(1u), k_chunks);
    PHYS_WR32(PC_BUF(1u), mode);
    PHYS_WR32(PC_BUF(1u), scales);
    matmul_unpack_rewind();
}

// A section of `section` K chunks: its weights' banks at `w` and its spans of `blocks` blocks at `x`.
static void shared_section(uint32_t w, uint32_t x, uint32_t section, uint32_t blocks) {
    matmul_next_section(w);
    matmul_next_b_section(x);
    for (uint32_t i = 0; i < section; ++i) {
        matmul_unpack_a();
        for (uint32_t b = 0; b < blocks; ++b) {
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
    }
}

// Unpacker 1 for x sections laid by block (dsv41_o_by_block), after shared_begin: Y a block's K chunks, Z the blocks,
// so a block's tiles are a run of exponents and a run of datums.
static void shared_x_by_block(uint32_t blocks, uint32_t section) {
    cfg(113u, blocks << 16 | section);
}

// shared_section of an x section laid by block: a K chunk's span of each block in turn (the input Z), then the input
// Z back to block 0 and the input Y on to the next chunk.
static void shared_section_by_block(uint32_t w, uint32_t x, uint32_t section, uint32_t blocks) {
    matmul_next_section(w);
    matmul_next_b_section(x);
    for (uint32_t i = 0; i < section; ++i) {
        matmul_unpack_a();
        for (uint32_t b = 0; b < blocks; ++b) {
            TTI_UNPACR(1u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
    }
}

// K chunks `first` to first + chunks (whole sections) of the matmul of `blocks` blocks into Dst, cleared at the K's
// start and kept past it; TRISC1 (shared_math) issues the MVMULs: each K chunk's bank of weights, then its spans, each
// section from its ring slot. One thread issues both unpackers: they share the start of their pipeline, so an UNPACR
// waiting on a SrcA bank holds up the other's.
static void shared_matmul(const volatile TtDsv41SharedJob &job, uint32_t blocks, uint32_t first, uint32_t chunks) {
    const uint32_t section = dsv41_shared_section_chunks(job.k_chunks);
    const uint32_t w_bytes = dsv41_shared_w_section_bytes(section),
                   x_bytes = dsv41_shared_x_section_bytes(section, blocks);
    shared_math_begin(blocks, chunks,
                      (job.output == TT_DSV41_SHARED_OUT_HIDDEN ? DSV41_SHARED_SWIGLU : 0u) |
                          (first ? DSV41_SHARED_KEEP : 0u),
                      job.scales_addr);
    // Counters, not divisions: at few rows BRISC's issue binds, and a section of 20 K chunks is not a power of two.
    uint32_t w_slot = first / section % job.weight_slots, x_slot = first / section % job.x_slots;
    for (uint32_t c = 0; c < chunks; c += section) {
        shared_section(job.weights_addr + w_slot * w_bytes, job.x_addr + x_slot * x_bytes, section, blocks);
        w_slot = w_slot + 1u == job.weight_slots ? 0u : w_slot + 1u;
        x_slot = x_slot + 1u == job.x_slots ? 0u : x_slot + 1u;
    }
    pcbuf_wait_idle(1u);
}

// The first `chunks` tiles' columns of `rows` rows from Dst (the hidden chunks over the gate tiles after
// shared_swiglu) to `output` as BFP8, each chunk its rows' exponents and then their datums; the packer back to FP32
// Dst words.
static void shared_pack_chunks(uint32_t rows, uint32_t output, uint32_t chunks) {
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::BF16, true);
    pack_bfp8_config(rows * TT_MVMUL_TILE_DIM);
    pack_source_y_stride(32u);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU | WAIT_SFPU);
    for (uint32_t c = 0; c < chunks; ++c) {
        set_base_cfg(L1Base::Pack, output + c * rows * (TT_MVMUL_TILE_DIM + 1u));
        pack_dst_quads(c * TT_DSV41_SHARED_TILE_ROWS, rows);
        wait_tensix(WAIT_PACK);
    }
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// TRISC1 takes tile t's weights from their 4 Dst rows (sfpu_dsv41_q_a_spread's).
static void q_a_take_weights(uint32_t t) {
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_Q_A_WEIGHTS);
    PHYS_WR32(PC_BUF(1u), 4u + 4u * t);
}

// TRISC1 weighs `rows` rows from Dst row `first` by the weights it took last.
static void q_a_weigh(uint32_t first, uint32_t rows) {
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_Q_A_WEIGH);
    PHYS_WR32(PC_BUF(1u), first);
    PHYS_WR32(PC_BUF(1u), rows);
}

// A q_a job's `chunks` tiles of `rows` rows out of Dst: each row's sum of squares over them
// (row_squares_math) to at.squares, taken from its first column a pass of Dst rows at a time, then the tiles times
// q_norm's weights (at.norm) to at.output as shared_pack_chunks packs them. Dst is full at TT_DSV41_SHARED_TILE_ROWS
// rows and the squares land over tile 0, so its words wait at at.save and come back once the squares are out; the
// tiles' weights take their place first (a Dst row a tile, then spread), and tile 0's stay in TRISC1's LRegs across
// its unpack. shared_q_a_weigh leaves the weighed tiles in Dst for whoever packs them.
static void shared_q_a_weigh(uint32_t rows, uint32_t chunks, const Dsv41QAOut &at) {
    constexpr uint32_t pass = TT_DSV41_Q_A_SQUARES_PASS_ROWS, row_bytes = TT_MVMUL_TILE_DIM * 4u;
    pack_dst_rows(0u, rows, at.save, row_bytes);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_ROW_SQUARES);
    PHYS_WR32(PC_BUF(1u), rows);
    PHYS_WR32(PC_BUF(1u), chunks);
    pcbuf_wait_idle(1u);
    volatile float *squares = (volatile float *)at.squares;
    for (uint32_t first = 0; first < rows; first += pass) {
        const uint32_t n = rows - first < pass ? rows - first : pass;
        pack_dst_rows(first, n, at.stage, row_bytes);
        FENCE();
        for (uint32_t r = 0; r < n; ++r) {
            squares[first + r] = *(const volatile float *)(at.stage + r * row_bytes);
        }
    }
    settle(at.squares + 4u * (rows - 1u));
    pack_source_y_stride(0u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, at.norm);
    unpack_f32_to_dst_blocks(0u, 1u, 0u);
    wait_tensix(WAIT_UNPACK0);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_Q_A_SPREAD);
    for (uint32_t t = 1; t < chunks; ++t) {
        pcbuf_wait_idle(1u);
        q_a_take_weights(t);
        q_a_weigh(t * TT_DSV41_SHARED_TILE_ROWS, rows);
    }
    q_a_take_weights(0u);
    pcbuf_wait_idle(1u);
    TTI_STALLWAIT(STALL_UNPACK, WAIT_SFPU);
    set_base_cfg(L1Base::Unpack0, at.save);
    unpack_f32_to_dst_blocks(0u, rows / 4u, 0u);
    wait_tensix(WAIT_UNPACK0);
    q_a_weigh(0u, rows);
    pcbuf_wait_idle(1u);
}

static void shared_q_a_out(uint32_t rows, uint32_t chunks, const Dsv41QAOut &at) {
    shared_q_a_weigh(rows, chunks, at);
    shared_pack_chunks(rows, at.output, chunks);
}

// dsv41_put of a piece of `bytes` at `src`: a chunk piece's `chunks` chunks (each its exponents then its datums) as
// their exponents and then their datums, which its lander writes on in two runs (lander_chunks); any other piece's
// (`chunks` 0, and every piece where dsv41_chunk_runs is off) as it lies.
static void dsv41_put_piece(const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t q, uint32_t src, uint32_t bytes,
                            uint32_t chunks, uint32_t stage) {
    constexpr uint32_t chunk_row = TT_MVMUL_TILE_DIM + 1u;
    if (!dsv41_chunk_runs) {
        dsv41_put(pumps, p, q, src, bytes, stage, TT_DSV41_PIECE_STAGE_BYTES, DSV41_HIDDEN_BUF, DSV41_SHARED_WRITE_ID);
        return;
    }
    // The first runs' bytes: a chunk's exponents (its rows), or the whole of a piece sent as it lies.
    const uint32_t head = chunks ? bytes / chunks / chunk_row : bytes;
    uint32_t runs[2u * TT_DSV41_SHARED_TILES];
    runs[0] = src;
    for (uint32_t c = 0; c < chunks; ++c) {
        runs[c] = src + c * head * chunk_row;
        runs[chunks + c] = runs[c] + head;
    }
    const auto run_bytes = [=](uint32_t r) { return r < chunks || chunks == 0u ? head : head * TT_MVMUL_TILE_DIM; };
    dsv41_put_runs(pumps, p, q, runs, chunks ? 2u * chunks : 1u, run_bytes, stage, TT_DSV41_PIECE_STAGE_BYTES,
                   DSV41_HIDDEN_BUF, DSV41_SHARED_WRITE_ID);
}

// Job `index`'s `n` pieces of `bytes` from `src` under `nonce`, pieces `piece` on, of `kind` (hidden pieces,
// q_a or wo_a pieces, under their wave's; an index piece under its layer's) down its AG8 class's
// first hops (TT_DSV41_MOE_AG8_HOPS_ADDR), on NoC 0: one claim for them all, then each pump's written as it has room. A
// pump sends its slots in claim order, so a claimed slot left unwritten idles its link. A hidden, q_a or wo_a piece
// carries `group` pieces of TT_DSV41_SHARED_CHUNKS chunks (TtDsv41Ag8Header's count) where dsv41_chunk_runs is on; any
// other kind's `group` is 0.
static void dsv41_send_chunks(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t nonce, uint32_t kind,
                              uint32_t piece, uint32_t src, uint32_t bytes, uint32_t n, uint32_t group) {
    static_assert(TT_DSV41_SHARED_TILES * TT_DSV41_AG8_HOPS <= TT_DSV41_MOE_PIECES &&
                  TT_DSV41_SHARED_TILES * TT_DSV41_AG8_HOPS < 32u);
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    const volatile TtDsv41Ag8Hops &ag8 = *(const volatile TtDsv41Ag8Hops *)TT_DSV41_MOE_AG8_HOPS_ADDR;
    const uint32_t cls = index % TT_EP32_PUMP_CLASSES, hops = ag8.hops[cls];
    const uint32_t carried = dsv41_chunk_runs ? group : 0u;
    if (n * hops > TT_DSV41_SHARED_TILES * TT_DSV41_AG8_HOPS ||
        carried * TT_DSV41_SHARED_CHUNKS > TT_DSV41_SHARED_TILES) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    uint32_t count[TT_EP32_PUMP_NEXT] = {};
    for (uint32_t k = 0; k < hops; ++k) {
        count[ag8.pump[cls][k]] += n;
    }
    if (!dsv41_claim(pumps, p, count)) {
        return;
    }
    noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, noc_local_coord(NOC0_BASE));
    // Bit i hops + k: piece i down hop k, left to write.
    for (uint32_t left = (1u << n * hops) - 1u; left;) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t b = uint32_t(__builtin_ctz(bits)), i = b / hops, k = b % hops, q = ag8.pump[cls][k];
            if (!dsv41_room(pumps, p, q)) {
                continue;
            }
            const uint32_t stage = TT_DSV41_MOE_PIECE_TAILS_ADDR + b * TT_DSV41_PIECE_STAGE_BYTES;
            volatile TtDsv41Ag8Header &h = *(volatile TtDsv41Ag8Header *)stage;
            h.nonce = nonce;
            h.place = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
            h.owner = 0u;
            h.piece = piece + i * (carried ? carried : 1u);
            h.buffer = 0u;
            h.count = carried;
            dsv41_stage_tail(pumps, p, q, stage, kind, tt_pump_route(0u, cls, TT_EP32_PUMP_AG8), ag8.dests[cls][k]);
            dsv41_put_piece(pumps, p, q, src + i * bytes, bytes, carried * TT_DSV41_SHARED_CHUNKS, stage);
            left &= ~(1u << b);
        }
    }
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// A shared matmul section's x: the NoC coordinate of the tile that holds it, and its address there.
struct Dsv41Source {
    uint32_t coord, addr;
};

// A shared member's matmul of `blocks` blocks over `sections` sections of `section` K chunks into Dst (in `mode`, as
// shared_math_begin's, a SwiGLU's scales the gate/up job's, TT_DSV41_GATE_UP_SCALES_ADDR): section s's x at x(s), in
// L1 once it returns, its weights as `w` lands them (its stream's next sections, from those consumed), and between()
// after each. With `by_block` the x sections are laid by block (shared_section_by_block): a template's, so an image
// whose shapes never lay one (dsv41_o_by_block) holds no code for it.
template<bool by_block, typename X, typename Between>
static void dsv41_shared_sections(Dsv41SharedReads &w, uint32_t sections, uint32_t section, uint32_t blocks,
                                  uint32_t mode, X x, Between between) {
    shared_begin(blocks, section);
    if constexpr (by_block) {
        shared_x_by_block(blocks, section);
    }
    shared_math_begin(blocks, sections * section, mode, TT_DSV41_GATE_UP_SCALES_ADDR);
    const uint32_t first = w.consumed;
    for (uint32_t s = 0; s < sections; ++s) {
        const uint32_t at = x(s), g = first + s;
        while (w.landed <= g) {
            dsv41_shared_reads(w);
        }
        if constexpr (by_block) {
            shared_section_by_block(w.addr + g % w.slots * w.bytes, at, section, blocks);
        } else {
            shared_section(w.addr + g % w.slots * w.bytes, at, section, blocks);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        w.consumed = g + 1u;
        dsv41_shared_reads(w);
        between();
    }
    pcbuf_wait_idle(1u);
}

// `bytes` from src on tile coord to dst on `noc` under transaction `id`, TT_NOC_MAX_BULK_BYTES a read. DRAM on NoC 1
// fails TT_EP32_ERROR_JOB (tt_bh_dram_coord: DRAM is asked on NoC 0 only).
static void dsv41_read_bulk(uint32_t noc, uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes,
                            uint32_t id) {
    if (noc != NOC0_BASE && tt_bh_dram_tile(coord)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t n = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
        noc_read(noc, local, coord, src + done, dst + done, n, id);
    }
}

// dsv41_shared_sections with section s's x pulled into the two slots from x (`stride` apart) by read(s, noc, local,
// dst) on NoC s % 2 (either NoC alone slowed C1024's dispatch), the next one's read while a section unpacks.
template<typename Read, typename Between>
static void dsv41_shared_pulled(Dsv41SharedReads &w, uint32_t sections, uint32_t section, uint32_t blocks,
                                uint32_t mode, uint32_t x, uint32_t stride, Read read, Between between) {
    const uint32_t nocs[2] = {NOC0_BASE, NOC1_BASE},
                   locals[2] = {noc_local_coord(NOC0_BASE), noc_local_coord(NOC1_BASE)};
    const auto read_x = [&](uint32_t s) {
        read(s, nocs[s % 2u], locals[s % 2u], x + s % 2u * stride);
        noc_wait_accepted(nocs[s % 2u], NOC_READ_BUF);
    };
    dsv41_shared_sections<false>(
        w, sections, section, blocks, mode,
        [&](uint32_t s) {
            if (s == 0u) {
                read_x(0u);
            }
            while (!noc_idle(nocs[s % 2u], DSV41_SHARED_X_ID)) {
            }
            if (s + 1u < sections) {
                read_x(s + 1u);
            }
            return x + s % 2u * stride;
        },
        between);
}

// dsv41_shared_pulled with section s's x_bytes of x read from source(s) (Dsv41Source) into the scratch's x slots.
template<typename Source, typename Between>
static void dsv41_shared_matmul(Dsv41SharedReads &w, uint32_t sections, uint32_t section, uint32_t blocks,
                                uint32_t mode, Source source, Between between) {
    const uint32_t x_bytes = dsv41_shared_x_section_bytes(section, blocks);
    dsv41_shared_pulled(
        w, sections, section, blocks, mode, TT_DSV41_MOE_SHARED_X_ADDR, TT_DSV41_ROUTER_SPANS_BYTES,
        [&](uint32_t s, uint32_t noc, uint32_t local, uint32_t dst) {
            const auto [coord, src] = source(s);
            dsv41_read_bulk(noc, local, coord, src, dst, x_bytes, DSV41_SHARED_X_ID);
        },
        between);
}

// A gate/up or q_a/kv job's matmul of role `role` of the `rows` rows of half h over the model's
// dim, its 16 x sections from the half's holders (place q's two at dsv41_holders' q), in `mode`.
static void dsv41_holders_matmul(uint32_t role, uint32_t h, Dsv41SharedReads &w, uint32_t rows, uint32_t mode) {
    constexpr uint32_t section = TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS, sections = TT_DSV41_GATE_UP_K_TILES / section;
    const uint32_t blocks = rows / TT_MVMUL_TILE_DIM, x_bytes = dsv41_shared_x_section_bytes(section, blocks);
    const volatile uint16_t *coords = dsv41_holders(role, h);
    dsv41_shared_matmul(
        w, sections, section, blocks, mode,
        [&](uint32_t s) { return Dsv41Source{coords[s / 2u], TT_DSV41_MOE_HOLDER_SPANS_ADDR + s % 2u * x_bytes}; },
        [] {});
}

// A job's `chunks` packed chunks `src` of `rows` rows into its place's router tile here as chunks `first` on of the
// section of `section` K chunks at `base`, then its wave's nonce `wave` into the `flags` words from `flag` on, staged
// in its role `role`'s word. On NoC 1: NoC 0's path runs down the router tiles' column, which their landing loads (
// a wo_a output took 50-76 us from a team's top members to router tile 6).
static void dsv41_shared_out(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t base, uint32_t section,
                             uint32_t first, uint32_t chunks, uint32_t rows, uint32_t flag, uint32_t flags,
                             uint32_t src, uint32_t wave) {
    const uint32_t local = noc_local_coord(NOC1_BASE),
                   router = job.router_coord[job.places[job.chip] % TT_DSV41_BLOCK_CHIPS];
    dsv41_write_chunks(
        [&](uint32_t dst, uint32_t src, uint32_t n) {
            noc_write_ordered(NOC1_BASE, local, router, dst, src, n, DSV41_SHARED_WRITE_ID);
        },
        base, section, first, chunks, rows, src);
    store_settled(dsv41_shared_word(role), wave);
    for (uint32_t i = 0; i < flags; ++i) {
        noc_write_ordered(NOC1_BASE, local, router, flag + i * 16u, dsv41_shared_word(role), 16u,
                          DSV41_SHARED_WRITE_ID);
    }
    noc_wait_done(NOC1_BASE, DSV41_SHARED_WRITE_ID);
}

// dsv41_shared_out of job `index`'s chunks of wave slot h under the wave's nonce `wave` (`pieces` pieces a slot, their
// flags from `flags`), then on down the AG8 at once as `kind` pieces (a q_a job's, or a wo_a job's), as
// few as hold them (dsv41_chunk_group).
static void dsv41_shared_publish(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t index, uint32_t kind,
                                 uint32_t base, uint32_t section, uint32_t flags, uint32_t pieces, uint32_t h,
                                 uint32_t first, uint32_t chunks, uint32_t rows, uint32_t src, uint32_t wave) {
    const uint32_t piece = h * pieces + first / TT_DSV41_SHARED_CHUNKS, n = chunks / TT_DSV41_SHARED_CHUNKS,
                   group = dsv41_chunk_runs ? dsv41_chunk_group(n, rows) : 1u;
    dsv41_shared_out(job, role, base, section, first, chunks, rows, flags + piece * 16u, n, src, wave);
    dsv41_send_chunks(job, index, wave, kind, piece, src, group * dsv41_job_hidden_bytes(rows), n / group, group);
}

// A gate/up job's rows' scales (TT_DSV41_GATE_UP_SCALES_ADDR): the `rows` rows' from block row `first` sums of squares
// of the router tiles' layer `layer` pulled from the chip's router tiles, a row's added in place order
// (router_scales).
static void dsv41_gate_up_scales(const volatile TtDsv41MoeJob &job, uint32_t first, uint32_t rows, uint32_t layer) {
    const uint32_t local = noc_local_coord(NOC0_BASE), bytes = rows * 4u;
    const uint32_t src = dsv41_router_squares(dsv41_router_parity(job.nonce, layer), 0u) + first * 4u;
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        dsv41_pull(local, job.router_coord[q], src, TT_DSV41_GATE_UP_SQUARES_ADDR + q * bytes, bytes);
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    volatile float *scales = (volatile float *)TT_DSV41_GATE_UP_SCALES_ADDR;
    for (uint32_t r = 0; r < rows; ++r) {
        scales[r] = dsv41_places_scale(TT_DSV41_GATE_UP_SQUARES_ADDR + 4u * r, bytes);
    }
    settle((uint32_t)&scales[rows - 1u]);
}

// A gate/up job `index`: span h (index / jobs) of the pair the member's window is on through place p's
// hidden chunks 2 g and 2 g + 1 (g = index % jobs), under the rows' scales (dsv41_gate_up_scales). Its SwiGLU packed
// BFP8 of layer `layer` goes into router tile p's hidden
// (TT_DSV41_ROUTER_HIDDEN_ADDR) with its flag, its span's wave's nonce (dsv41_shared_send sends it on), and the
// unpackers back as the routed matmuls and the summers' work take them.
static void dsv41_shared_gate_up(const volatile TtDsv41MoeJob &job, uint32_t index, Dsv41SharedReads &w,
                                 uint32_t layer) {
    const uint32_t h = index / TT_DSV41_SHARED_GATE_UP_JOBS, g = index % TT_DSV41_SHARED_GATE_UP_JOBS,
                   rows = dsv41_job_shape.span_rows;
    dsv41_gate_up_scales(job, dsv41_span_first(dsv41_job_shape, dsv41_window_pair, h), rows, layer);
    dsv41_holders_matmul(TT_DSV41_SHARED_GATE_UP, h, w, rows, DSV41_SHARED_SWIGLU);
    shared_pack_chunks(rows, TT_DSV41_MOE_SHARED_HIDDEN_ADDR, TT_DSV41_SHARED_CHUNKS);
    dsv41_shared_out(job, TT_DSV41_SHARED_GATE_UP, TT_DSV41_ROUTER_HIDDEN_ADDR + h * TT_DSV41_ROUTER_HIDDEN_BYTES,
                     TT_DSV41_SHARED_DOWN_SECTION_CHUNKS, TT_DSV41_SHARED_CHUNKS * g, TT_DSV41_SHARED_CHUNKS, rows,
                     TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR + index * 16u, 1u, TT_DSV41_MOE_SHARED_HIDDEN_ADDR,
                     dsv41_job_wave(job, layer, dsv41_window_span_wave(h)));
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// A q_a/kv job `index`: half h (index / jobs) of the block rows through place p's job j's columns
// (j = index % jobs, dsv41_qkv_chunks), x_attn's from the half's attention holders. A q_a job's packed BFP8 of layer
// `layer` goes into router tile p's q_a (TT_DSV41_ROUTER_Q_A_ADDR) with its pieces' flags, then on as q_a pieces at
// once (the next rows wait on them); kv's stays (TT_DSV41_MOE_SHARED_HIDDEN_ADDR) with its half's wave's nonce
// in its role's word. A q_a job's flags and pieces carry that nonce too; a compressor column job's slabs and the index
// weights carry the layer.
// `out(coord, first, n)` for each of the chip's repackers of wave w's row groups: its coordinates, its
// group's first row in the wave and its rows.
template<typename Out> static void dsv41_wave_repackers(uint32_t w, Out out) {
    const Dsv41Shape &s = dsv41_job_shape;
    const volatile uint16_t *repackers = (const volatile uint16_t *)TT_DSV41_MOE_REPACKERS_ADDR;
    for (uint32_t i = 0, groups = dsv41_wave_groups(s); i < groups; ++i) {
        const Dsv41CellsGroup g = dsv41_wave_group(s, w, i);
        out(uint32_t(repackers[g.at]), g.first, g.rows);
    }
}

// A kv job's rows of wave w (`rows` rows, its chunks packed at TT_DSV41_MOE_SHARED_HIDDEN_ADDR) to the
// chip's repackers of the wave's row groups: each group's span (dsv41_kv_span) of every chunk, then the wave's nonce
// (the job's word) to its flag, on one virtual channel, acknowledged.
static void dsv41_kv_out(uint32_t w, uint32_t rows) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    dsv41_wave_repackers(w, [&](uint32_t coord, uint32_t first, uint32_t n) {
        const Dsv41KvSpan span = dsv41_kv_span(first, n, rows);
        for (uint32_t c = 0; c < TT_DSV41_KV_CHUNKS; ++c) {
            const uint32_t chunk = TT_DSV41_MOE_SHARED_HIDDEN_ADDR + c * rows * (TT_MVMUL_TILE_DIM + 1u);
            noc_write_ordered(NOC0_BASE, local, coord, dsv41_repack_kv(c), chunk + span.first, span.rows,
                              DSV41_SHARED_WRITE_ID);
            noc_write_ordered(NOC0_BASE, local, coord, dsv41_repack_kv(c) + TT_DSV41_REPACK_KV_ROWS,
                              chunk + rows + span.first * TT_MVMUL_TILE_DIM, span.rows * TT_MVMUL_TILE_DIM,
                              DSV41_SHARED_WRITE_ID);
        }
        noc_write_ordered(NOC0_BASE, local, coord, TT_DSV41_REPACK_KV_FLAG_ADDR, dsv41_shared_word(TT_DSV41_SHARED_QKV),
                          16u, DSV41_SHARED_WRITE_ID);
    });
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// q_a job j's sums of squares of wave w's rows (shared_q_a_out's at TT_DSV41_Q_A_SQUARES_ADDR) to the chip's
// repackers of the wave's row groups: each group's, then the wave's nonce (the job's word) to job j's flag, on one
// virtual channel, acknowledged.
static void dsv41_q_a_squares_out(uint32_t w, uint32_t j) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    dsv41_wave_repackers(w, [&](uint32_t coord, uint32_t first, uint32_t n) {
        noc_write_ordered(NOC0_BASE, local, coord, dsv41_repack_squares(j), TT_DSV41_Q_A_SQUARES_ADDR + first * 4u,
                          n * 4u, DSV41_SHARED_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, coord, dsv41_repack_squares_flag(j), dsv41_shared_word(TT_DSV41_SHARED_QKV),
                          16u, DSV41_SHARED_WRITE_ID);
    });
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A compressor column job's rows' x_attn flags (half h's `rows` rows', each the layer and its sum of squares of this
// place's slice) on their way from the chip's column owners to TT_DSV41_COMPRESS_X_FLAGS_ADDR, on
// DSV41_SHARED_POLL_ID. The summers wrote them before the job's x went out.
static void dsv41_compress_x_flags_read(const volatile TtDsv41MoeJob &job, uint32_t h, uint32_t rows) {
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), first = dsv41_half_first(dsv41_job_block_rows(job), h),
                   local = noc_local_coord(NOC0_BASE);
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users),
                   first = dsv41_half_first(dsv41_block_rows(job.users), h), local = noc_local_coord(NOC0_BASE);
#endif
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        const uint32_t lo = first > o * column_rows ? first : o * column_rows,
                       end = first + rows < (o + 1u) * column_rows ? first + rows : (o + 1u) * column_rows;
        if (lo < end) {
            noc_read(NOC0_BASE, local, job.owner_coord[o], dsv41_owner_attn_flag(lo - o * column_rows),
                     TT_DSV41_COMPRESS_X_FLAGS_ADDR + (lo - first) * TT_EP32_FLAG_STRIDE,
                     (end - lo) * TT_EP32_FLAG_STRIDE, DSV41_SHARED_POLL_ID);
        }
    }
}

// User u's compressor slab (dsv41_compress_user_bytes at `dst`) of a column job's `rows` rows packed at
// TT_DSV41_MOE_SHARED_HIDDEN_ADDR, its rows `first` on: row r's chunks' exponents in word r, its sum of squares in
// word r of the next line (its x_attn flag's of `layer`, TT_DSV41_COMPRESS_X_FLAGS_ADDR), then each row's datums.
// False for a row whose flag is not `layer`'s: its sum is another layer's.
static bool dsv41_compress_slab(uint32_t dst, uint32_t rows, uint32_t first, uint32_t layer) {
    static_assert(TT_DSV41_KV_CHUNKS == 4u, "a row's exponents a word");
    const uint32_t user_rows = dsv41_job_shape.user_rows, squares = dst + dsv41_compress_line_bytes(user_rows),
                   datums = dst + dsv41_compress_datums_at(user_rows);
    for (uint32_t r = 0; r < user_rows; ++r) {
        const uint32_t flag = TT_DSV41_COMPRESS_X_FLAGS_ADDR + (first + r) * TT_EP32_FLAG_STRIDE;
        if (PHYS_RD32(flag) != layer) {
            return false;
        }
        uint32_t exps = 0;
        for (uint32_t c = 0; c < TT_DSV41_KV_CHUNKS; ++c) {
            const uint32_t chunk = TT_DSV41_MOE_SHARED_HIDDEN_ADDR + c * rows * (TT_MVMUL_TILE_DIM + 1u);
            exps |= uint32_t(*(const volatile uint8_t *)(chunk + first + r)) << (8u * c);
            copy_words((void *)(datums + r * TT_DSV41_COMPRESS_ROW_DATUMS + c * TT_MVMUL_TILE_DIM),
                       (const volatile void *)(chunk + rows + (first + r) * TT_MVMUL_TILE_DIM), TT_MVMUL_TILE_DIM);
        }
        PHYS_WR32(dst + 4u * r, exps);
        PHYS_WR32(squares + 4u * r, PHYS_RD32(flag + 4u));
    }
    return true;
}

// Pieces of `kind` on the block's route: for each place d in `places` (never this chip's), `bytes`
// from src[d] in one write on lane d % 2, its TtDsv41Ag8Header {layer, this chip's place, owner, piece[d]}.
static void dsv41_block_pieces(const volatile TtDsv41MoeJob &job, uint32_t places, uint32_t kind, uint32_t owner,
                               const uint32_t *piece, const uint32_t *src, uint32_t bytes, uint32_t layer) {
    const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, first = job.places[job.chip] - own;
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    uint32_t count[TT_EP32_PUMP_NEXT] = {};
    for (uint32_t bits = places; bits; bits &= bits - 1u) {
        const uint32_t d = uint32_t(__builtin_ctz(bits));
        if (job.block_chips[first + d] == job.chip || dsv41_block_next(pumps, d % 2u, d) >= pumps.count) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        ++count[dsv41_block_next(pumps, d % 2u, d)];
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    if (!dsv41_claim(pumps, p, count)) {
        return;
    }
    noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, noc_local_coord(NOC0_BASE));
    for (uint32_t left = places; left;) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t d = uint32_t(__builtin_ctz(bits)), q = dsv41_block_next(pumps, d % 2u, d);
            if (!dsv41_room(pumps, p, q)) {
                continue;
            }
            const uint32_t stage = TT_DSV41_MOE_PIECE_TAILS_ADDR + d * TT_DSV41_PIECE_STAGE_BYTES;
            volatile TtDsv41Ag8Header &hd = *(volatile TtDsv41Ag8Header *)stage;
            hd.nonce = layer;
            hd.place = own;
            hd.owner = owner;
            hd.piece = piece[d];
            hd.buffer = 0u;
            dsv41_stage_tail(pumps, p, q, stage, kind, tt_pump_route(0u, 0u, TT_EP32_PUMP_BLOCK),
                             1u << job.block_chips[first + d]);
            dsv41_put(pumps, p, q, src[d], bytes, stage, TT_DSV41_PIECE_STAGE_BYTES, DSV41_HIDDEN_BUF,
                      DSV41_SHARED_WRITE_ID);
            left &= ~(1u << d);
        }
    }
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    // The pieces are unacknowledged: their stages and sources are the next producer's once they have left L1.
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// Compressor job k's columns of half h (its `rows` rows' chunks packed at TT_DSV41_MOE_SHARED_HIDDEN_ADDR) to
// each place that homes rows: that chip's users of the half (its cells' in wave order, the same users of every chip),
// their slabs staged at TT_DSV41_COMPRESS_STAGE_ADDR by place (with its rows' sums of squares of x's slice here, from
// the chip's column owners), each into its user's compressor scanner's slab (own, k) and then the layer (the job's
// word) to its flag: on its own chip directly, else in one write on the block's route on lane d % 2
// (TT_DSV41_PIECE_COMPRESS, its owner word the first of those users, the lander writing them). A slab that cannot be
// made (dsv41_compress_slab) fails the job before any slab or flag leaves: no scanner compresses a stale one.
static void dsv41_compress_columns_out(const volatile TtDsv41MoeJob &job, uint32_t h, uint32_t rows, uint32_t k,
                                       uint32_t layer) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS;
    const Dsv41Shape &s = dsv41_job_shape;
    const uint32_t users = dsv41_half_chip_users(s), slab = dsv41_compress_user_bytes(s.user_rows),
                   bytes = users * slab;
    const uint32_t user = dsv41_half_chip_user(s, h), cells = dsv41_half_cells(s);
    const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, local = noc_local_coord(NOC0_BASE);
    if (!dsv41_compress_stage_fits(s)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    dsv41_compress_x_flags_read(job, h, rows);
    noc_read(NOC0_BASE, local, job.router_coord[0],
             TT_DSV41_HUB_COORDS_ADDR + uint32_t(__builtin_offsetof(TtDsv41HubCoords, compress)),
             TT_DSV41_COMPRESS_STAGE_COORDS_ADDR, TT_DSV41_MAX_CHIP_USERS * 2u, DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    for (uint32_t c = 0; c < cells; ++c) {
        for (uint32_t u = 0; u < s.cell_users; ++u) {
            if (!dsv41_compress_slab(TT_DSV41_COMPRESS_STAGE_ADDR + dsv41_half_slab(s, c, u) * slab, rows,
                                     dsv41_cell_first(s, c) + u * s.user_rows, layer)) {
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
        }
    }
#if TT_DSV41_LOWLAT
    settle(TT_DSV41_COMPRESS_STAGE_ADDR + s.homes * bytes - 4u);
#else
    settle(TT_DSV41_COMPRESS_STAGE_ADDR + places * bytes - 4u);
#endif
    store_settled(dsv41_shared_word(TT_DSV41_SHARED_QKV), layer);
    const volatile uint16_t *compress = (const volatile uint16_t *)TT_DSV41_COMPRESS_STAGE_COORDS_ADDR;
    uint32_t piece[places], src[places];
#if TT_DSV41_LOWLAT
    for (uint32_t d = 0; d < s.homes; ++d) {
#else
    for (uint32_t d = 0; d < places; ++d) {
#endif
        piece[d] = k;
        src[d] = TT_DSV41_COMPRESS_STAGE_ADDR + d * bytes;
    }
#if TT_DSV41_LOWLAT
    for (uint32_t u = 0; own < s.homes && u < users; ++u) {
#else
    for (uint32_t u = 0; u < users; ++u) {
#endif
        noc_write_ordered(NOC0_BASE, local, compress[user + u], dsv41_compress_slab_addr(s.user_rows, own, k),
                          src[own] + u * slab, slab, DSV41_SHARED_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, compress[user + u], dsv41_compress_slab_flag(s.user_rows, own, k),
                          dsv41_shared_word(TT_DSV41_SHARED_QKV), 16u, DSV41_SHARED_WRITE_ID);
    }
#if TT_DSV41_LOWLAT
    dsv41_block_pieces(job, low_bits(s.homes) & ~(1u << own), TT_DSV41_PIECE_COMPRESS, user, piece, src, bytes, layer);
#else
    dsv41_block_pieces(job, low_bits(places) & ~(1u << own), TT_DSV41_PIECE_COMPRESS, user, piece, src, bytes, layer);
#endif
}

// q_a job j's tiles' q_norm weights of the member's pass l (dsv41_dram_q_norm_addr's table on DRAM channel `coord`,
// place p's columns from its job's first) on their way to TT_DSV41_Q_A_NORM_ADDR; dsv41_q_a_norm_in waits for them.
// The table's row is the pass's layer slot's (dsv41_table_row).
static void dsv41_q_a_norm_read(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t j, uint32_t l) {
    const uint32_t place = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, row = dsv41_table_row(job, l);
    mvmul_read_strip(DramRef{coord, 0u},
                     dsv41_dram_q_norm_addr + row * TT_DSV41_Q_NORM_LAYER_BYTES +
                         (place * TT_DSV41_Q_A_CHUNKS + j * TT_DSV41_SHARED_TILES) * TT_MVMUL_TILE_DIM * 4u,
                     dsv41_qkv_chunks(j) * TT_MVMUL_TILE_DIM * 4u, TT_DSV41_Q_A_NORM_ADDR, DSV41_SHARED_POLL_ID);
}

static void dsv41_q_a_norm_in() {
    while (!noc_done_id(DSV41_SHARED_POLL_ID)) {
    }
    FENCE();
}

static void dsv41_shared_qkv(const volatile TtDsv41MoeJob &job, uint32_t index, Dsv41SharedReads &w, uint32_t layer,
                             uint32_t l, bool indexed) {
    const uint32_t h = index / TT_DSV41_QKV_JOBS, j = index % TT_DSV41_QKV_JOBS,
                   rows = dsv41_wave_block_rows(dsv41_job_shape), chunks = dsv41_qkv_chunks(j);
#if defined(TT_FW_PREFILL)
    // Under the prefill image no chain scans: weights_proj's tile is packed out only where the launch's scanning chip
    // takes it (pf_layer_scanned).
    const bool index_w = indexed && pf_layer_scanned(job, l) && j == TT_DSV41_INDEX_W_JOB,
               q_a = j < TT_DSV41_QKV_Q_A_JOBS;
#else
    const bool index_w = indexed && j == TT_DSV41_INDEX_W_JOB, q_a = j < TT_DSV41_QKV_Q_A_JOBS;
#endif
    const uint32_t of = dsv41_slot_wave(h), wave = dsv41_job_wave(job, layer, of);
    if (q_a) {
        dsv41_q_a_norm_read(job, w.coord, j, l);
    }
    dsv41_holders_matmul(TT_DSV41_SHARED_QKV, h, w, rows, 0u);
    if (q_a) {
        dsv41_q_a_norm_in();
        shared_q_a_out(rows, chunks, dsv41_step_q_a);
    } else {
        shared_pack_chunks(rows, TT_DSV41_MOE_SHARED_HIDDEN_ADDR, chunks);
    }
    if (index_w) {
        pack_dst_rows(TT_DSV41_INDEX_W_TILE * TT_DSV41_SHARED_TILE_ROWS, rows, TT_DSV41_Q_A_W_STAGE_ADDR, 64u);
        pack_source_y_stride(0u);
    }
    if (j == TT_DSV41_QKV_Q_A_JOBS) {
        store_settled(dsv41_shared_word(TT_DSV41_SHARED_QKV), wave);
        dsv41_kv_out(of, rows);
    } else if (j > TT_DSV41_QKV_Q_A_JOBS) {
        dsv41_compress_columns_out(job, h, rows, j - dsv41_qkv_compress_job(0u), layer);
    } else {
        dsv41_shared_publish(job, TT_DSV41_SHARED_QKV, index, TT_DSV41_PIECE_Q_A,
                             TT_DSV41_ROUTER_Q_A_ADDR + h * TT_DSV41_ROUTER_Q_A_BYTES, TT_DSV41_Q_A_CHUNKS,
                             TT_DSV41_ROUTER_Q_A_FLAGS_ADDR, TT_DSV41_Q_A_PIECES, h, j * TT_DSV41_SHARED_TILES, chunks,
                             rows, TT_DSV41_MOE_SHARED_HIDDEN_ADDR, wave);
        dsv41_q_a_squares_out(of, j);
    }
    if (index_w) {
        dsv41_index_w_out(job, index, h, rows, layer);
    }
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// Whether the hidden flags of down job `index`'s span on router tiles 0 to 7 here show the span's wave of layer
// `layer` in the pair the member's window is on.
static bool dsv41_shared_down_ready(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer, bool &polling) {
    const uint32_t h = index / TT_DSV41_SHARED_DOWN_JOBS;
    return dsv41_words_ready(
        TT_DSV41_BLOCK_CHIPS, TT_DSV41_SHARED_GATE_UP_JOBS, [&](uint32_t q) { return uint32_t(job.router_coord[q]); },
        TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR + h * TT_DSV41_SHARED_GATE_UP_JOBS * 16u, TT_DSV41_MOE_DOWN_STAGE_ADDR,
        DSV41_SHARED_POLL_ID, dsv41_job_wave(job, layer, dsv41_window_span_wave(h)), polling);
}

// The Dst words of `rows` rows to `y` as BF16 ([tile][rows][16], a down or wo_b job's y), the packer back to FP32.
static void shared_pack_y(uint32_t rows, uint32_t y) {
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::BF16, true);
    pack_config(true, false, false);
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        pack_dst_rows(t * TT_DSV41_SHARED_TILE_ROWS, rows, y + t * rows * 32u, 32u);
    }
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// The Dst words of `rows` rows to `park` as BF16, a row's 4 tiles side by side (a park slot's rows), the packer
// back to FP32.
static void shared_pack_park(uint32_t rows, uint32_t park) {
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::BF16, true);
    pack_config(true, false, false);
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        pack_rows_strided(t * TT_DSV41_SHARED_TILE_ROWS, rows, park + t * 32u, TT_DSV41_ENGRAM_PARK_ROW_BYTES);
    }
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// A down job `index`: span h (index / jobs) of the pair the member's window is on through its place's slice
// columns 64 d on (d = index % jobs), K section q place q's hidden from router tile q here, the member's ring pumped
// between sections. Its y of layer `layer` goes to TT_DSV41_MOE_DOWN_Y_ADDR as BF16, then its span's wave's nonce to
// its role's word, and the unpackers back as the routed matmuls take them.
static void dsv41_shared_down(const volatile TtDsv41MoeJob &job, uint32_t index, Dsv41SharedReads &w, ByteRing &r,
                              uint32_t layer) {
    constexpr uint32_t section = TT_DSV41_SHARED_DOWN_SECTION_CHUNKS;
    const uint32_t h = index / TT_DSV41_SHARED_DOWN_JOBS, rows = dsv41_job_shape.span_rows;
    dsv41_shared_matmul(
        w, TT_DSV41_BLOCK_CHIPS, section, rows / TT_MVMUL_TILE_DIM, 0u,
        [&](uint32_t q) {
            return Dsv41Source{job.router_coord[q], TT_DSV41_ROUTER_HIDDEN_ADDR + h * TT_DSV41_ROUTER_HIDDEN_BYTES};
        },
        [&] { byte_ring_pump(r); });
    shared_pack_y(rows, TT_DSV41_MOE_DOWN_Y_ADDR);
    store_settled(dsv41_shared_word(TT_DSV41_SHARED_DOWN), dsv41_job_wave(job, layer, dsv41_window_span_wave(h)));
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// The shared expert's matmul bench (TtDsv41SharedJob): the gate/up (with or without its hidden) or the down.
// The Dst words of `rows` rows to `output` FP32 ([tile][rows][16]).
static void shared_pack_words(uint32_t rows, uint32_t output) {
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        pack_dst_rows(t * TT_DSV41_SHARED_TILE_ROWS, rows, output + t * rows * 64u, 64u);
    }
}

// RoPE of `rows` rows' words at `words` ([tile][rows][16] FP32) by their cosines and sines at `table` (the same
// shape, each pair's cosine then sine), a tile at a time through Dst (its rows, the table's 256 rows on), back over
// its words FP32 (the q_b job then packs them as a plain one does). The matmul leaves the unpackers' counters
// past zero (W a section's banks), so they are zeroed first.
static void shared_rope(uint32_t rows, uint32_t words, uint32_t table, uint32_t table_stride) {
    constexpr uint32_t table_row = 256u;
    static_assert(TT_DSV41_SHARED_TILE_ROWS <= table_row);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    setup_f32_sfpu<DataFormat::FP32>();
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        set_base_cfg(L1Base::Unpack0, words + t * rows * 64u);
        unpack_f32_to_dst_blocks(0u, rows / 4u, 0u);
        wait_tensix(WAIT_UNPACK0);
        set_base_cfg(L1Base::Unpack0, table + t * table_stride);
        unpack_f32_to_dst_blocks(0u, rows / 4u, table_row);
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t g = 0; g < rows / 4u; ++g) {
            sfpu_dsv41_rope_body();
        }
        pack_dst_rows(0u, rows, words + t * rows * 64u, 64u);
    }
    pack_source_y_stride(0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

// Dst from `rows` rows' words at `words` ([tile][rows][16] FP32, as shared_pack_words leaves them) where the column job
// keeps its tiles (a part's from part k - 1's).
static void shared_unpack_words(uint32_t rows, uint32_t words) {
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    setup_f32_sfpu<DataFormat::FP32>();
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        set_base_cfg(L1Base::Unpack0, words + t * rows * 64u);
        unpack_f32_to_dst_blocks(0u, rows / 4u, t * TT_DSV41_SHARED_TILE_ROWS);
        wait_tensix(WAIT_UNPACK0);
    }
}

// A sender's q repack (TtDsv41QRepackJob; a repacker's). A row group's staging is one BFP8 tensor, Z
// the slot, Y the row, X a job's 4 chunks. A fill is a row: an UNPACR a slot, its 4 chunks to Dst rows 4 slot of the
// fill's half, so chunk 4 g + c of head h sits at row 32 g + 8 (h % 4) + 4 (h / 4) + c. The packer takes the row in
// [chunk][head] order, 4 heads a strided PACR (interfaces 8 rows apart; AddrMod 1 the other 4 heads, AddrMod 2 the
// next chunk), the row's own BFP8 run (its piece). In the bench BRISC unpacks a row while TRISC2 packs the one before.
constexpr uint32_t q_repack_dst_rows = TT_DSV41_ATTN_CHUNKS * TT_DSV41_Q_PIECE_HEADS;

// The unpacker on a group of `rows` rows staged at `staging`, once its unpacks before are done.
static void q_repack_group(uint32_t staging, uint32_t rows) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, staging);
    set_dma_reg((TT_DSV41_Q_JOBS << 16) | rows, 3u);
    tensix_instruction(TT_OP_WRCFG(3u, 0, 65u)); // unpack0: Z the slot, Y the group's rows
}

// The unpacker and packer for the rows (each group's: q_repack_group; the packer's AddrMods are the packing thread's:
// q_repack_addrmods).
static void q_repack_config() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP8, TT_DSV41_Q_JOB_CHUNKS * TT_MVMUL_TILE_DIM, 1u, TT_DSV41_Q_JOBS, false, true);
    unpack0_destination(TT_DSV41_Q_JOB_CHUNKS * TT_MVMUL_TILE_DIM);
    cfg(56, TT_DSV41_Q_JOB_CHUNKS * TT_MVMUL_TILE_DIM << 16); // unpack0: a destination Y a job's 4 rows
    TTI_SETADCXX(1u, TT_DSV41_Q_JOB_CHUNKS * TT_MVMUL_TILE_DIM - 1u, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    pack_bfp8_config(TT_DSV41_ATTN_CHUNKS * TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM);
    cfg(18, 0u);                                       // the packer reads Dst as 16-bit
    pack_source_y_stride(4u * TT_MVMUL_TILE_DIM * 2u); // 4 rows: heads h + 4
    cfg(13, TT_MVMUL_TILE_DIM * 2u);                   // pack source Z stride: a row
}

static void q_repack_addrmods() {
    TTI_SETC16(38u, 0x0001u); // pack AddrMod1: source Y += 1 (the other 4 heads)
    TTI_SETC16(39u, 0x1020u); // pack AddrMod2: clear source Y, Z += 1 (the next chunk)
}

// The unpacker and packer back (the packer's AddrMods are the packing thread's).
static void q_repack_cleanup() {
    pack_source_y_stride(0u);
    cfg(13, 0u);
    cfg(56, 0x00100000u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// A repacker's step state back after its repack and cleanup: the packer's AddrMods, unpacker 1's out format and the
// rest of hc_dots_end's.
static void repack_step_end() {
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0020u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// Row `row` (`in_group` of its group's tensor) to its half of Dst.
static void q_repack_unpack_row(uint32_t row, uint32_t in_group) {
    tensix_instruction(TT_OP_SETADC(1u, 0u, 1u, in_group));
    TTI_SETADC(1u, 0u, 2u, 0u);
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, row % 2u * TT_DSV41_Q_JOBS));
    for (uint32_t j = 0; j < TT_DSV41_Q_JOBS; ++j) {
        TTI_UNPACR(0u, 0x41u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u); // the next job, 4 rows on
    }
}

// Row `row`'s half of Dst to its piece at `piece`, leaving the packer's Z at zero.
static void q_repack_pack_row(uint32_t row, uint32_t piece) {
    set_pack_output_base_pipelined(piece);
    TTI_SETADC(4u, 0u, 1u, 0u);
    for (uint32_t g = 0; g < TT_DSV41_Q_B_HEAD_JOBS; ++g) {
        tensix_instruction(TT_OP_SETADC(4u, 0u, 2u, row % 2u * q_repack_dst_rows + 32u * g));
        for (uint32_t c = 0; c < TT_DSV41_Q_JOB_CHUNKS; ++c) {
            TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
            if (g + 1u < TT_DSV41_Q_B_HEAD_JOBS || c + 1u < TT_DSV41_Q_JOB_CHUNKS) {
                TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
            } else {
                TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 1u);
            }
        }
    }
    TTI_SETADC(4u, 0u, 2u, 0u);
}

// A q_b job's rows of `users` from `first`, BFP8 row-major ([row][4 chunks]) to the pack base as one run: a Dst row a
// PACR, AddrMod 2 the next chunk (Z, 128 rows on), AddrMod 3 the next row's first chunk.
static void q_pack_place(uint32_t first, uint32_t users) {
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, first));
    TTI_SETADC(4u, 0u, 2u, 0u);
    for (uint32_t u = 0; u < users; ++u) {
        for (uint32_t c = 0; c + 1u < TT_DSV41_Q_JOB_CHUNKS; ++c) {
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0x1u, 0u, 0u, 0u, 0u, 0u);
        }
        if (u + 1u < users) {
            TTI_PACR(0u, 0u, 0u, 3u, 0u, 0u, 0x1u, 0u, 0u, 0u, 0u, 0u);
        } else {
            TTI_PACR(0u, 0u, 0u, 3u, 0u, 0u, 0x1u, 0u, 0u, 0u, 0u, 1u);
        }
    }
}

// A column job's index q pieces (TT_DSV41_SHARED_OUT_INDEX): its `rows` rows in Dst (tile t's from row 128 t)
// on their BFP4 grids on TRISC1, then each user's `user_rows` rows BFP4 [row][tile] to `output` as one run
// (q_pack_place), its exponents in whole 16 B lines (dsv41_index_piece_datums_at).
static void shared_pack_index(uint32_t rows, uint32_t user_rows, uint32_t output) {
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_INDEX_PIECES);
    PHYS_WR32(PC_BUF(1u), rows);
    pcbuf_wait_idle(1u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::BF16, true);
    pack_bfp_config(DataFormat::BFP4, dsv41_index_piece_datums_at(user_rows) * TT_MVMUL_TILE_DIM);
    pack_source_y_stride(32u);
    cfg(13, TT_DSV41_SHARED_TILE_ROWS * 32u);
    TTI_SETC16(39u, 0x1000u);
    TTI_SETC16(40u, 0x2001u);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU | WAIT_SFPU);
    for (uint32_t u = 0; u < rows / user_rows; ++u) {
        set_pack_output_base_pipelined(output + u * dsv41_index_piece_bytes(user_rows));
        q_pack_place(user_rows * u, user_rows);
    }
    wait_tensix(WAIT_PACK);
    TTI_SETC16(39u, 0x0020u);
    TTI_SETC16(40u, 0x0008u);
    cfg(13, 0u);
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// A q_b job's rows for the repackers: its wave w's `rows` rows in Dst (chunk c's from row 128 c),
// each place's BFP8 row-major to TT_DSV41_MOE_Q_B_ROWS_ADDR, then each row group's exponents and datums to
// its repacker's staging at the job's slot (dsv41_q_slot) and, once in, its count 0.
static void dsv41_q_b_rows(uint32_t index, uint32_t w, uint32_t rows) {
    constexpr uint32_t chunks = TT_DSV41_Q_JOB_CHUNKS;
    const Dsv41Shape &s = dsv41_job_shape;
#if TT_DSV41_LOWLAT
    const uint32_t cell_rows = s.wave_rows, cells = s.homes;
#else
    const uint32_t cell_rows = s.wave_rows, cells = TT_DSV41_BLOCK_CHIPS;
#endif
    const uint32_t cell_bytes = cell_rows * chunks * (TT_MVMUL_TILE_DIM + 1u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::BF16, true);
    pack_bfp8_config(cell_rows * chunks * TT_MVMUL_TILE_DIM);
    pack_source_y_stride(32u);
    cfg(13, TT_DSV41_SHARED_TILE_ROWS * 32u);
    TTI_SETC16(39u, 0x1000u);
    TTI_SETC16(40u, 0x2001u);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU | WAIT_SFPU);
    for (uint32_t c = 0; c < cells; ++c) {
        set_pack_output_base_pipelined(TT_DSV41_MOE_Q_B_ROWS_ADDR + c * cell_bytes);
        q_pack_place(c * cell_rows, cell_rows);
    }
    wait_tensix(WAIT_PACK);
    TTI_SETC16(39u, 0x0020u);
    TTI_SETC16(40u, 0x0008u);
    cfg(13, 0u);
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
    const uint32_t j = index % TT_DSV41_Q_B_ROLE_JOBS, local = noc_local_coord(NOC0_BASE);
    const uint32_t slot = dsv41_q_slot(j / TT_DSV41_Q_B_HEAD_JOBS, j % TT_DSV41_Q_B_HEAD_JOBS);
    const volatile uint16_t *repackers = (const volatile uint16_t *)TT_DSV41_MOE_REPACKERS_ADDR;
    const uint32_t groups = dsv41_wave_groups(s);
    for (uint32_t i = 0; i < groups; ++i) {
        const Dsv41CellsGroup g = dsv41_wave_group(s, w, i);
        const uint32_t src = TT_DSV41_MOE_Q_B_ROWS_ADDR + g.cell * cell_bytes, coord = repackers[g.at],
                       first = g.first - g.cell * cell_rows, n = g.rows;
        noc_write(NOC0_BASE, local, coord, TT_DSV41_REPACK_STAGING_ADDR + slot * n * chunks, src + first * chunks,
                  n * chunks, DSV41_SHARED_WRITE_ID, true);
        noc_write(NOC0_BASE, local, coord,
                  TT_DSV41_REPACK_STAGING_ADDR + (TT_DSV41_Q_JOBS + slot * TT_MVMUL_TILE_DIM) * n * chunks,
                  src + (cell_rows + first * TT_MVMUL_TILE_DIM) * chunks, n * chunks * TT_MVMUL_TILE_DIM,
                  DSV41_SHARED_WRITE_ID, true);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    for (uint32_t i = 0; i < groups; ++i) {
        noc_atomic_increment(NOC0_BASE, local, repackers[dsv41_wave_group(s, w, i).at], dsv41_count(0u),
                             TT_DSV41_MOE_READY_RESULT_ADDR, DSV41_SHARED_WRITE_ID);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// Row r of a repacker's landed q_a sums of squares into a q piece at `dst`: its jobs' added in job order.
static void dsv41_piece_squares(uint32_t dst, uint32_t r) {
    float sum = *(const volatile float *)(dsv41_repack_squares(0u) + 4u * r);
    for (uint32_t j = 1; j < TT_DSV41_QKV_Q_A_JOBS; ++j) {
        sum += *(const volatile float *)(dsv41_repack_squares(j) + 4u * r);
    }
    *(volatile float *)dst = sum;
}

// Row `at` of a repacker's landed kv into a q piece's kv at `dst`: each chunk's exponent, then their datums.
static void dsv41_piece_kv(uint32_t dst, uint32_t at) {
    static_assert(TT_DSV41_KV_CHUNKS == 4u);
    uint32_t exps = 0;
    for (uint32_t c = 0; c < TT_DSV41_KV_CHUNKS; ++c) {
        exps |= uint32_t(*(const volatile uint8_t *)(dsv41_repack_kv(c) + at)) << (8u * c);
        copy_words((void *)(dst + TT_DSV41_KV_CHUNKS + c * TT_MVMUL_TILE_DIM),
                   (const volatile void *)(dsv41_repack_kv(c) + TT_DSV41_REPACK_KV_ROWS + at * TT_MVMUL_TILE_DIM),
                   TT_MVMUL_TILE_DIM);
    }
    store_settled(dst, exps);
}

#if TT_DSV41_LOWLAT
// The row of a repacker's landed kv of its row group `index`'s (place d, group g) first row.
static uint32_t dsv41_repack_kv_at(uint32_t index) {
    const Dsv41Shape &s = dsv41_job_shape;
    const uint32_t d = index / s.place_groups, g = index - d * s.place_groups;
    const Dsv41SpanRow in_wave =
        dsv41_row_in_wave(s, dsv41_chip_block_row(s, d, dsv41_pair_group_first(s, dsv41_window_pair, g)));
    return in_wave.row - dsv41_kv_span(in_wave.row, dsv41_repack_group_rows(s, g), in_wave.rows).first;
}

// A repacker's row group's kv piece (TT_DSV41_PIECE_KV, attention by heads): its rows' kv of the chip's place and
// q_a sums of squares there, a q piece's kv slot each, staged where its q pieces are packed later (its q staging is
// the q_b jobs' to write by then), then to the block's other chips down the AG8, piece `index`.
static void dsv41_kv_out(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer) {
    static_assert(TT_DSV41_Q_GROUP_ROWS * TT_DSV41_KV_SLOT_BYTES <=
                  TT_DSV41_REPACK_PIECE_SLOTS * TT_DSV41_Q_KV_PIECE_BYTES);
    const uint32_t n = dsv41_repack_group_rows(dsv41_job_shape, index % dsv41_job_shape.place_groups),
                   kv_at = dsv41_repack_kv_at(index);
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t slot = TT_DSV41_REPACK_PIECES_ADDR + r * TT_DSV41_KV_SLOT_BYTES;
        dsv41_piece_squares(slot + TT_DSV41_KV_ROW_BYTES, r);
        dsv41_piece_kv(slot, kv_at + r);
    }
    dsv41_send_chunks(job, index, layer, TT_DSV41_PIECE_KV, index, TT_DSV41_REPACK_PIECES_ADDR,
                      n * TT_DSV41_KV_SLOT_BYTES, 1u, 0u);
}

#endif
// A repacker's q: row group `index` (place d, group g) of the chip's q_b jobs' staging, a row at a time
// to a piece in its ring (with the row's kv) and on to the row's attention member on place d's chip,
// its flag after it: on the
// block's cube (TT_DSV41_PIECE_Q, the lander writing both), or on its own chip directly (its attention members as its
// first router tile's lander job, a hub's, holds them). Its producer lines are its gatherer's, free once the pass's
// gather is sent.
static void dsv41_q_repack(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer) {
    const Dsv41Shape &s = dsv41_job_shape;
    const uint32_t d = index / s.place_groups, g = index - d * s.place_groups;
    const uint32_t n = dsv41_repack_group_rows(s, g), own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
#if defined(TT_FW_PREFILL)
    // Under the prefill image every row's piece goes to its run's home chip on the grid's routes, the run's row in
    // its header (TtDsv41PfChainLine, host-laid).
    TtDsv41PfChainLine line;
    copy_words(&line, (const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR, sizeof(line));
    if (!pf_launch_runs(line.nonce, job.nonce, job.step_ends) || line.home >= TT_EP32_CHIPS || line.home == job.chip) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t chip = line.home, local = noc_local_coord(NOC0_BASE);
#else
#if TT_DSV41_LOWLAT
    // By heads a row's piece stays on its chip, whose member of the row takes it.
    const uint32_t chip = dsv41_by_heads(s) ? job.chip : job.block_chips[job.places[job.chip] - own + d],
                   local = noc_local_coord(NOC0_BASE);
#else
    const uint32_t chip = job.block_chips[job.places[job.chip] - own + d], local = noc_local_coord(NOC0_BASE);
#endif
#endif
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
#if defined(TT_FW_PREFILL)
    const uint32_t q = pumps.next[g % 2u][chip];
    if (q == TT_EP32_PUMP_LAND) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
#else
    const uint32_t q = chip == job.chip ? TT_EP32_PUMP_LAND : dsv41_block_next(pumps, g % 2u, d);
#endif
    if (q != TT_EP32_PUMP_LAND && q >= pumps.count) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    if (q == TT_EP32_PUMP_LAND) {
        dsv41_attends_in(job);
    } else {
        noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, local);
    }
    q_repack_config();
    q_repack_addrmods();
    q_repack_group(TT_DSV41_REPACK_STAGING_ADDR, n);
#if TT_DSV41_LOWLAT
    const uint32_t group_first = dsv41_pair_group_first(s, dsv41_window_pair, g), kv_at = dsv41_repack_kv_at(index);
#else
    const uint32_t group_first = dsv41_pair_group_first(s, dsv41_window_pair, g),
                   first = dsv41_chip_block_row(s, d, group_first);
    const Dsv41SpanRow in_wave = dsv41_row_in_wave(s, first);
    const uint32_t kv_at = in_wave.row - dsv41_kv_span(in_wave.row, n, in_wave.rows).first;
#endif
#if defined(TT_FW_PREFILL)
#if TT_DSV41_LOWLAT
    const uint32_t first = dsv41_chip_block_row(s, d, group_first);
#endif
    // A row past the prompt's end sends no piece (dsv41_pf_row_none): the group's rows that are rows alone.
    const uint32_t pieces = pf_chain_rows(job.nonce, job.step_ends, first, n);
#else
    const uint32_t pieces = n;
#endif
    // The pump sends in claim order, so a run of rows is claimed only once packed: a slot claimed ahead of its piece
    // would hold every producer's pieces behind it.
    for (uint32_t at = 0; at < pieces; at += TT_DSV41_REPACK_PIECE_SLOTS) {
        const uint32_t run = pieces - at < TT_DSV41_REPACK_PIECE_SLOTS ? pieces - at : TT_DSV41_REPACK_PIECE_SLOTS;
        if (at) {
            noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
            }
        }
        for (uint32_t r = at; r < at + run; ++r) {
            const uint32_t piece = TT_DSV41_REPACK_PIECES_ADDR + (r - at) * TT_DSV41_Q_KV_PIECE_BYTES;
            const uint32_t stage = TT_DSV41_MOE_PIECE_TAILS_ADDR + r * TT_DSV41_PIECE_STAGE_BYTES;
            q_repack_unpack_row(r, r);
            TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
            q_repack_pack_row(r, piece);
            dsv41_piece_squares(piece + TT_DSV41_Q_PIECE_BYTES + TT_DSV41_KV_ROW_BYTES, r);
            dsv41_piece_kv(piece + TT_DSV41_Q_PIECE_BYTES, kv_at + r);
            wait_tensix(WAIT_PACK);
            volatile TtDsv41QHeader &h = *(volatile TtDsv41QHeader *)stage;
            h.nonce = layer;
            h.place = own;
#if defined(TT_FW_PREFILL)
            h.reserved[0] = line.first_row + first + r;
#endif
            store_settled((uint32_t)&h.row, group_first + r);
            if (q == TT_EP32_PUMP_LAND) {
#if TT_DSV41_LOWLAT
                const uint32_t row = dsv41_attend_row(s, d, h.row);
                (dsv41_by_heads(s) ? dsv41_land_group_q : dsv41_land_q)(local, dsv41_attend_coord(row),
                                                                        row % TT_DSV41_ATTEND_ROWS, own, piece, stage,
                                                                        DSV41_SHARED_WRITE_ID);
#else
                const uint32_t coord =
                    ((const volatile uint16_t *)TT_DSV41_REPACK_ATTENDS_ADDR)[h.row / TT_DSV41_ATTEND_ROWS];
                dsv41_land_q(local, coord, h.row % TT_DSV41_ATTEND_ROWS, own, piece, stage, DSV41_SHARED_WRITE_ID);
#endif
            }
        }
        if (q == TT_EP32_PUMP_LAND) {
            continue;
        }
        uint32_t count[TT_EP32_PUMP_NEXT] = {};
        count[q] = run;
        if (!dsv41_claim(pumps, p, count)) {
            return;
        }
        for (uint32_t r = at; r < at + run; ++r) {
            const uint32_t stage = TT_DSV41_MOE_PIECE_TAILS_ADDR + r * TT_DSV41_PIECE_STAGE_BYTES;
            while (!dsv41_room(pumps, p, q)) {
            }
#if defined(TT_FW_PREFILL)
            dsv41_stage_tail(pumps, p, q, stage, TT_DSV41_PIECE_Q, tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID),
                             1u << chip);
#else
            dsv41_stage_tail(pumps, p, q, stage, TT_DSV41_PIECE_Q, tt_pump_route(0u, 0u, TT_EP32_PUMP_BLOCK),
                             1u << chip);
#endif
            dsv41_put(pumps, p, q, TT_DSV41_REPACK_PIECES_ADDR + (r - at) * TT_DSV41_Q_KV_PIECE_BYTES,
                      TT_DSV41_Q_KV_PIECE_BYTES, stage, TT_DSV41_PIECE_STAGE_BYTES, DSV41_HIDDEN_BUF,
                      DSV41_SHARED_WRITE_ID);
        }
    }
    q_repack_cleanup();
    repack_step_end();
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// Unit `unit`'s merged o pieces of row `row` (at TT_DSV41_UNIT_MERGE_OUT_ADDR, each its exponents then its
// datums, as an o piece): group g's to place g's chip, into the row group's repacker there, its flag after it: on its
// own chip directly, else in one write on the block's route on lane g % 2 (TT_DSV41_PIECE_O, the lander writing both),
// each pump's in order and none waiting on another's. A piece's header carries the layer and the flag its row's wave's
// nonce (dsv41_o_flag_nonce). Its producer lines are its member's, free once the pass's gather is sent, as a
// repacker's.
// It finds a repacker by the job's own shape, not the front roles' (dsv41_front_shape): no launch of the prefill
// image runs it, whose rows attend on their home chip (dsv41_shared_run returns for a row's job before it).
// `row` is the chip's attention row. By heads the unit's one piece is the chip's own group's (dsv41_unit_groups), to
// its row's home's group's repacker here: the other groups' are their own chips' to make.
static void dsv41_merges_out(const volatile TtDsv41MoeJob &job, uint32_t row, uint32_t unit, uint32_t layer) {
    constexpr uint32_t exps = TT_DSV41_Q_PIECE_EXPS;
    static_assert(TT_DSV41_MERGE_OUT_BYTES == TT_DSV41_Q_PIECE_BYTES && TT_DSV41_UNIT_MERGES <= TT_DSV41_MOE_PIECES);
    const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    const uint32_t first = job.places[job.chip] - own, local = noc_local_coord(NOC0_BASE);
#if TT_DSV41_LOWLAT
    const Dsv41RowHome home = dsv41_job_attend_home(job, row);
    const Dsv41UnitGroups merged = dsv41_unit_groups(job, unit);
#endif
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    uint32_t count[TT_EP32_PUMP_NEXT] = {}, left = 0u; // Bit j: merge j's piece, to send.
#if TT_DSV41_LOWLAT
    for (uint32_t j = 0; j < merged.count; ++j) {
        const uint32_t g = merged.first + j, chip = job.block_chips[first + g];
        const uint32_t out = dsv41_unit_at(TT_DSV41_UNIT_MERGE_OUT_ADDR) + j * TT_DSV41_MERGE_OUT_BYTES;
#else
    for (uint32_t j = 0; j < TT_DSV41_UNIT_MERGES; ++j) {
        const uint32_t g = TT_DSV41_UNIT_MERGES * unit + j, chip = job.block_chips[first + g];
        const uint32_t out = TT_DSV41_UNIT_MERGE_OUT_ADDR + j * TT_DSV41_MERGE_OUT_BYTES;
#endif
        const uint32_t stage = TT_DSV41_MOE_PIECE_TAILS_ADDR + j * TT_DSV41_PIECE_STAGE_BYTES;
        volatile TtDsv41QHeader &h = *(volatile TtDsv41QHeader *)stage;
#if TT_DSV41_LOWLAT
        h.nonce = chip == job.chip ? dsv41_o_flag_nonce(dsv41_job_shape, job.nonce, layer, home.chip_row) : layer;
#else
        h.nonce = chip == job.chip ? dsv41_o_flag_nonce(dsv41_job_shape, job.nonce, layer, row) : layer;
#endif
        h.place = own;
#if TT_DSV41_LOWLAT
        store_settled((uint32_t)&h.row, home.chip_row);
#else
        store_settled((uint32_t)&h.row, row);
#endif
        if (chip == job.chip) {
#if TT_DSV41_LOWLAT
            const Dsv41OSlot at = dsv41_o_slot(dsv41_job_shape, home.place, home.chip_row);
#else
            const Dsv41OSlot at = dsv41_o_slot(dsv41_job_shape, own, row);
#endif
            const uint32_t repacker = ((const volatile uint16_t *)TT_DSV41_MOE_REPACKERS_ADDR)[at.repacker];
            dsv41_land_o(local, repacker, at.slot, out, out + exps, stage, DSV41_SHARED_WRITE_ID);
            continue;
        }
        if (dsv41_block_next(pumps, g % 2u, g) >= pumps.count) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        ++count[dsv41_block_next(pumps, g % 2u, g)];
        left |= 1u << j;
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    if (!dsv41_claim(pumps, p, count)) {
        return;
    }
    noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, local);
    while (left) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
#if TT_DSV41_LOWLAT
            const uint32_t j = uint32_t(__builtin_ctz(bits)), g = merged.first + j;
#else
            const uint32_t j = uint32_t(__builtin_ctz(bits)), g = TT_DSV41_UNIT_MERGES * unit + j;
#endif
            const uint32_t chip = job.block_chips[first + g], q = dsv41_block_next(pumps, g % 2u, g);
            if (!dsv41_room(pumps, p, q)) {
                continue;
            }
            const uint32_t stage = TT_DSV41_MOE_PIECE_TAILS_ADDR + j * TT_DSV41_PIECE_STAGE_BYTES;
            dsv41_stage_tail(pumps, p, q, stage, TT_DSV41_PIECE_O, tt_pump_route(0u, 0u, TT_EP32_PUMP_BLOCK),
                             1u << chip);
#if TT_DSV41_LOWLAT
            dsv41_put(pumps, p, q, dsv41_unit_at(TT_DSV41_UNIT_MERGE_OUT_ADDR) + j * TT_DSV41_MERGE_OUT_BYTES,
#else
            dsv41_put(pumps, p, q, TT_DSV41_UNIT_MERGE_OUT_ADDR + j * TT_DSV41_MERGE_OUT_BYTES,
#endif
                      TT_DSV41_MERGE_OUT_BYTES, stage, TT_DSV41_PIECE_STAGE_BYTES, DSV41_HIDDEN_BUF,
                      DSV41_SHARED_WRITE_ID);
            left &= ~(1u << j);
        }
    }
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// A q_b RoPE job's half h's `rows` rows' cosines and sines of `tiles` tiles from `first` into `table`
// ([tile][row][16], as shared_rope takes them) from its weights' DRAM channel `coord`: its users' positions past the
// table, then each user's rows of each tile from rope_addr's table, on the window's idle poll transaction. `plain`: a
// window pass's, from the plain table's tiles (their line staged past the users' positions).
static void dsv41_q_b_rope_in(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t h, uint32_t rows,
                              uint32_t table, uint32_t first, uint32_t tiles, bool plain) {
    constexpr uint32_t row_bytes = TT_MVMUL_TILE_DIM * 4u;
    const uint32_t user_rows = dsv41_job_shape.user_rows, users = rows / user_rows,
                   stage = table + tiles * rows * row_bytes;
    const volatile TtDsv41RopeTiles *line =
        plain ? (const volatile TtDsv41RopeTiles *)(stage + TT_DSV41_USERS_STAGE_BYTES) : nullptr;
    if (line) {
        dsv41_plain_rope_read(job, coord, (uint32_t)line);
    }
    // From the line of the wave's first user: a wave of fewer users than a line may start inside one.
    const uint32_t user = dsv41_wave_first(dsv41_job_shape, dsv41_slot_wave(h)) / user_rows,
                   at = user % dsv41_users_line;
    dsv41_users_in(job, coord, user - at, at + users, stage);
#if defined(TT_FW_PREFILL)
    pf_cohort_positions(pf_rope_pass, stage, at + users);
#endif
    TtDsv41RopeTiles from;
    if (!dsv41_rope_tiles(job, coord, line, from)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    for (uint32_t u = 0; u < users; ++u) {
        const uint32_t position = ((const volatile uint32_t *)stage)[at + u];
        for (uint32_t t = 0; t < tiles; ++t) {
            mvmul_read_strip(DramRef{from.coord[first + t], 0u}, from.addr[first + t] + position * row_bytes,
                             user_rows * row_bytes, table + (t * rows + u * user_rows) * row_bytes,
                             DSV41_SHARED_POLL_ID);
        }
    }
}

// The member's RoPE jobs' table (dsv41_q_b_rope_in; its half's, its q_b jobs all of one half) read ahead from
// its go flag, its downs done and so the window area free: q_b's every tile at the window's start (pass l's table: a
// window pass's the plain one), an index job's chunk at TT_DSV41_CASTER_ROPE_ADDR (an index layer's, never
// plain).
static void dsv41_q_b_rope_ahead(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t l) {
#if defined(TT_FW_PREFILL)
    pf_rope_pass = l;
#endif
    for (uint32_t e = 0; e < TT_DSV41_MEMBER_JOBS; ++e) {
        const uint32_t index = job.shared_indices[e], h = index / TT_DSV41_Q_B_ROLE_JOBS,
                       j = index % TT_DSV41_Q_B_ROLE_JOBS;
        if (job.shared_roles[e] != TT_DSV41_SHARED_Q_B || !dsv41_q_b_ropes(j)) {
            continue;
        }
        const uint32_t rows = dsv41_wave_block_rows(dsv41_job_shape);
        if (dsv41_q_b_window_table(j)) {
            dsv41_q_b_rope_in(job, coord, h, rows, TT_DSV41_MOE_WINDOW_ADDR, 0u, TT_DSV41_SHARED_TILES,
                              dsv41_layer_window(job, l));
        } else {
            dsv41_q_b_rope_in(job, coord, h, rows, TT_DSV41_CASTER_ROPE_ADDR, dsv41_index_q_rope_chunk(j), 1u, false);
        }
        return;
    }
}

// A job's index pieces: `bytes` at `out` written whole to router tile p's holder `holder` here with
// the layer (the role's word) at `flag`, then on down the AG8 as piece `piece` of `kind`.
static void dsv41_index_out(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t role, uint32_t kind,
                            uint32_t piece, uint32_t holder, uint32_t flag, uint32_t out, uint32_t bytes,
                            uint32_t layer) {
#if defined(TT_FW_PF_INDEX)
    // Under the 32-row prefill image the piece goes to the launch's scanning chip alone (pf_index_out).
    pf_index_out(job, kind, piece, out, bytes, layer);
#else
    const uint32_t local = noc_local_coord(NOC1_BASE),
                   router = job.router_coord[job.places[job.chip] % TT_DSV41_BLOCK_CHIPS];
    noc_write_ordered(NOC1_BASE, local, router, holder, out, bytes, DSV41_SHARED_WRITE_ID);
    store_settled(dsv41_shared_word(role), layer);
    noc_write_ordered(NOC1_BASE, local, router, flag, dsv41_shared_word(role), 16u, DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC1_BASE, DSV41_SHARED_WRITE_ID);
    dsv41_send_chunks(job, index, layer, kind, piece, out, bytes, 1u, 0u);
#endif
}

// An index q job's output, piece `piece` of the AG8's (its half and chunk): its rows on their BFP4 grids,
// packed as its users' pieces (shared_pack_index) at `out`, to the index q holders.
static void dsv41_index_q_out(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t piece, uint32_t rows,
                              uint32_t out, uint32_t layer) {
    const uint32_t user_rows = dsv41_job_shape.user_rows;
    shared_pack_index(rows, user_rows, out);
    dsv41_index_out(job, index, TT_DSV41_SHARED_Q_B, TT_DSV41_PIECE_INDEX_Q, piece,
                    dsv41_router_index_q(piece / TT_DSV41_INDEX_Q_JOBS, piece % TT_DSV41_INDEX_Q_JOBS),
                    TT_DSV41_ROUTER_INDEX_Q_FLAGS_ADDR + piece * 16u, out,
                    rows / user_rows * dsv41_index_piece_bytes(user_rows), layer);
}

// q_a job `index`'s index weights of half h (its `rows` rows' words at TT_DSV41_Q_A_W_STAGE_ADDR): each
// row's heads in place to [row][head], then to the index weights holders.
static void dsv41_index_w_out(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t h, uint32_t rows,
                              uint32_t layer) {
    volatile uint32_t *w = (volatile uint32_t *)TT_DSV41_Q_A_W_STAGE_ADDR;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < TT_DSV41_INDEX_CHIP_HEADS; ++k) {
            w[r * TT_DSV41_INDEX_CHIP_HEADS + k] = w[r * TT_MVMUL_TILE_DIM + k];
        }
    }
    settle(TT_DSV41_Q_A_W_STAGE_ADDR + (rows * TT_DSV41_INDEX_CHIP_HEADS - 1u) * 4u);
    dsv41_index_out(job, index, TT_DSV41_SHARED_QKV, TT_DSV41_PIECE_INDEX_W, h, dsv41_router_index_w(h),
                    TT_DSV41_ROUTER_INDEX_W_FLAGS_ADDR + h * 16u, TT_DSV41_Q_A_W_STAGE_ADDR,
                    rows * TT_DSV41_INDEX_CHIP_HEADS * 4u, layer);
}

// A q_b job of half h counted done at router tile p (TT_DSV41_ROUTER_Q_B_DONE_ADDR): each layer, an index q job's
// off an index layer too (the wo_a parts wait for every job's count).
static void dsv41_q_b_count(const volatile TtDsv41MoeJob &job, uint32_t h) {
    noc_atomic_increment(
        NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[job.places[job.chip] % TT_DSV41_BLOCK_CHIPS],
        TT_DSV41_ROUTER_Q_B_DONE_ADDR + h * 16u, dsv41_shared_word(TT_DSV41_SHARED_Q_B), DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A q_b job `index` in the member's q_b slot `slot`: half h (index / jobs) of the block rows through its
// head's job j's columns (j = index % TT_DSV41_Q_B_HEAD_JOBS), K section q the half's q_a section q as cast here
// (dsv41_q_b_x). A plain job packs its BFP8 columns; the RoPE job (the head's last) packs its Dst words FP32
// over its q_b ring's consumed slots (TT_DSV41_MOE_SHARED_X_ADDR, a caster's index job's TT_DSV41_CASTER_Q_B_ADDR) and
// rotates them by its rows' cosines and sines (dsv41_q_b_rope_ahead's, in the window area) first, back to Dst. Its q
// goes to dsv41_q_b_out(slot) and its rows to the repackers; an index q job's (dsv41_index_q_out)
// to the index q holders. Then it counts itself done at router tile p (TT_DSV41_ROUTER_Q_B_DONE_ADDR, its half's), and
// the unpackers go back as the routed matmuls take them.
static void dsv41_shared_q_b(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t slot, Dsv41SharedReads &w,
                             uint32_t layer) {
    const uint32_t h = index / TT_DSV41_Q_B_ROLE_JOBS, j = index % TT_DSV41_Q_B_ROLE_JOBS,
                   rows = dsv41_wave_block_rows(dsv41_job_shape);
    const uint32_t out = dsv41_q_b_out(slot);
    const bool indexer = j >= TT_DSV41_Q_B_JOBS;
    dsv41_shared_sections<false>(w, TT_DSV41_BLOCK_CHIPS, TT_DSV41_Q_B_SECTION_CHUNKS, rows / TT_MVMUL_TILE_DIM, 0u,
                                 dsv41_q_b_x, [] {});
    if (dsv41_q_b_ropes(j)) {
        const uint32_t words = indexer ? TT_DSV41_CASTER_Q_B_ADDR : TT_DSV41_MOE_SHARED_X_ADDR;
        shared_pack_words(rows, words);
        while (!noc_done_id(DSV41_SHARED_POLL_ID)) {
        }
        // An index job's 4 tiles are 4 heads' same RoPE dims.
        shared_rope(rows, words, indexer ? TT_DSV41_CASTER_ROPE_ADDR : TT_DSV41_MOE_WINDOW_ADDR,
                    indexer ? 0u : rows * 64u);
        shared_unpack_words(rows, words);
    }
    if (indexer) {
        dsv41_index_q_out(job, index, h * TT_DSV41_INDEX_Q_JOBS + j - TT_DSV41_Q_B_JOBS, rows, out, layer);
    } else {
        shared_pack_chunks(rows, out, TT_DSV41_SHARED_TILES);
        dsv41_q_b_rows(index, dsv41_slot_wave(h), rows);
    }
    dsv41_q_b_count(job, h);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// Part k of wo_a or wo_b column group j (`index` j parts + k) on wave `wave` of the layer's
// `waves`: Dst from part k - 1's words of the wave (dsv41_part_words; none for a chain's first), then its x
// (dsv41_part_x) through its weights, held for every wave, into the group's 64 columns. Every part counts a wave's x
// used, but the last's, at its caster's router tile (a wo_b part's at router tile k). Its words go on to part k + 1
// with the wave's nonce in its words flag of the wave's slot. A wo_a group's last part packs its BFP8 columns to
// dsv41_wo_a_out and publishes them (router tile p's wo_a and on down the AG8, as wo_a pieces); a wo_b chain's leaves
// its words in its words slot and counts itself done at every router tile of its chip (TT_DSV41_ROUTER_WO_B_DONE_ADDR,
// the wave's slot's).
static void dsv41_shared_part(const volatile TtDsv41MoeJob &job, uint32_t role, uint32_t index, uint32_t wave,
                              uint32_t waves, Dsv41SharedReads &w, uint32_t layer) {
    const uint32_t parts = dsv41_parts(role), chain = dsv41_chain_parts(role), j = index / parts, k = index % parts,
                   rows = dsv41_wave_block_rows(dsv41_job_shape), slot = dsv41_wave_slot(dsv41_job_shape, wave),
                   words = dsv41_part_words(slot), local = noc_local_coord(NOC0_BASE);
    if (k % chain) {
        shared_unpack_words(rows, words);
    }
    w.consumed = 0u;
    const uint32_t mode = k % chain ? DSV41_SHARED_KEEP : 0u;
    if (role == TT_DSV41_SHARED_WO_A && dsv41_o_by_block(dsv41_job_shape)) {
        dsv41_shared_sections<true>(w, TT_DSV41_PART_SECTIONS, TT_DSV41_WO_B_SECTION_CHUNKS, rows / TT_MVMUL_TILE_DIM,
                                    mode, dsv41_part_x, [] {});
    } else {
        dsv41_shared_sections<false>(w, TT_DSV41_PART_SECTIONS, TT_DSV41_WO_B_SECTION_CHUNKS, rows / TT_MVMUL_TILE_DIM,
                                     mode, dsv41_part_x, [] {});
    }
    if (wave + 1u < waves) {
        noc_atomic_increment(NOC0_BASE, local, job.router_coord[role == TT_DSV41_SHARED_WO_B ? k : job.team],
                             dsv41_router_parts_free(role), TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_WRITE_ID);
    }
    if ((k + 1u) % chain) {
        const uint32_t bytes = TT_DSV41_SHARED_TILES * rows * 64u, next = job.part_next[role == TT_DSV41_SHARED_WO_B];
        shared_pack_words(rows, words);
        store_settled(dsv41_shared_word(role), dsv41_job_wave(job, layer, wave));
        for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
            const uint32_t n = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
            noc_write_ordered(NOC0_BASE, local, next, words + done, words + done, n, DSV41_SHARED_WRITE_ID);
        }
        noc_write_ordered(NOC0_BASE, local, next, dsv41_part_flag(role, true, slot), dsv41_shared_word(role), 16u,
                          DSV41_SHARED_WRITE_ID);
    } else if (role == TT_DSV41_SHARED_WO_A) {
        shared_pack_chunks(rows, dsv41_wo_a_out(slot), TT_DSV41_SHARED_TILES);
        dsv41_shared_publish(job, role, wave * TT_DSV41_WO_A_JOBS + j, TT_DSV41_PIECE_WO_A, dsv41_router_wo_a(slot),
                             TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM, TT_DSV41_ROUTER_WO_A_FLAGS_ADDR, TT_DSV41_WO_A_PIECES,
                             slot, j * TT_DSV41_SHARED_TILES, TT_DSV41_SHARED_TILES, rows, dsv41_wo_a_out(slot),
                             dsv41_job_wave(job, layer, wave));
    } else {
        shared_pack_words(rows, words);
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            noc_atomic_increment(NOC0_BASE, local, job.router_coord[p], TT_DSV41_ROUTER_WO_B_DONE_ADDR + slot * 16u,
                                 dsv41_shared_word(role), DSV41_SHARED_WRITE_ID);
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// Engram's wkv. A member's steps on a job of its run: its group's x in, the job's matmul, its words on.
#define DSV41_WKV_X 0u
#define DSV41_WKV_JOB 1u
#define DSV41_WKV_SEND 2u
#define DSV41_WKV_STEPS 3u
static_assert(TT_DSV41_PART_SECTIONS * TT_DSV41_ENGRAM_MAX_X_PIECES <= TT_DSV41_WO_A_PIECES,
              "the parts' stage holds a K part's lookups' pieces' flags");

// The weight sections of the member's wkv job in hand.
static Dsv41SharedReads dsv41_wkv_w;

// DRAM channel `channel` through the member's endpoint of it (its wkv line's, host-written); a table that names no
// endpoint fails TT_EP32_ERROR_JOB before a request is built from it.
static uint32_t dsv41_wkv_dram(uint32_t channel) {
    const volatile TtDsv41WkvLine &line = *(const volatile TtDsv41WkvLine *)TT_DSV41_MOE_WKV_LINE_ADDR;
    const uint32_t endpoint = dsv41_wkv_endpoint(line.endpoints, channel);
    if (endpoint >= TT_BH_DRAM_ENDPOINTS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return tt_bh_dram_coord(channel, 0u);
    }
    return tt_bh_dram_coord(channel, endpoint);
}

// Part `part` of `module`'s sections from the chip's DRAM (dsv41_engram_wkv_dram, the rings' dsv41_rings_w_dram)
// through the member's slots.
static void dsv41_wkv_reads(const Dsv41WkvRules &rules, uint32_t module, uint32_t part) {
    dsv41_wkv_w = {dsv41_wkv_dram(part % TT_BH_DRAM_CHANNELS),
                   rules.weights(module, part),
                   dsv41_shared_w_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS),
                   TT_DSV41_PART_SECTIONS,
                   TT_DSV41_MOE_PART_W_ADDR,
                   TT_DSV41_WKV_W_SLOTS,
                   TT_DSV41_WKV_W_SLOTS,
                   0u,
                   0u,
                   0u};
    dsv41_shared_reads(dsv41_wkv_w);
}

// Whether the word at `addr` on tile `coord` is `value`, polled into the parts' stage (dsv41_words_poll).
static bool dsv41_wkv_word_is(uint32_t coord, uint32_t addr, uint32_t value, bool &polling) {
    return dsv41_words_poll(
        1u, 1u, [&](uint32_t) { return coord; }, addr, TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID, polling,
        [&](uint32_t word) { return word == value; });
}

// Whether the drafter's means' x sections are in the chip's DRAM, every stage's: the landed owner's line at the
// last stage's nonce (TT_DSV41_OWNER_MEANS_LANDED_ADDR, which the host clears at a load: an earlier stage's is before
// it). A line past it is a later step's sections over them: the launch fails (TT_EP32_ERROR_DRAFT_LANDED) and the
// caster casts nothing.
static bool dsv41_rings_x_landed(const volatile TtDsv41MoeJob &job, uint32_t, uint32_t, uint32_t, bool &polling) {
    const uint32_t nonce = tt_nonce_add(job.nonce, dsv41_rings_pass(job.passes));
    if (!dsv41_words_ready(
            1u, 1u, [&](uint32_t) { return uint32_t(job.owner_coord[TT_DSV41_ENGRAM_LANDED]); },
            TT_DSV41_OWNER_MEANS_LANDED_ADDR, TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID, nonce, polling)) {
        return false;
    }
    if (poll_word(TT_DSV41_MOE_PART_STAGE_ADDR) != nonce) {
        ep32_fail(TT_EP32_ERROR_DRAFT_LANDED);
        return false;
    }
    return true;
}

// Whether K part q's lookups' x sections of `module`'s group are in the chip's DRAM: their pieces' flags at the landed
// owner under the launch's lookups' nonce, polled into the parts' stage.
static bool dsv41_wkv_x_landed(const volatile TtDsv41MoeJob &job, uint32_t module, uint32_t q, uint32_t group,
                               bool &polling) {
    const uint32_t pieces = dsv41_engram_x_pieces(dsv41_engram_group_rows(dsv41_job_shape, group));
    const uint32_t nonce = tt_nonce_add(job.nonce, 1u), stage = TT_DSV41_MOE_PART_STAGE_ADDR;
    if (polling && !noc_done_id(DSV41_SHARED_POLL_ID)) {
        return false;
    }
    bool in = polling;
    for (uint32_t i = 0; in && i < TT_DSV41_PART_SECTIONS * pieces; ++i) {
        in = poll_word(stage + i * TT_EP32_FLAG_STRIDE) == nonce;
    }
    polling = !in;
    for (uint32_t k = 0; !in && k < TT_DSV41_PART_SECTIONS; ++k) {
        mvmul_read_strip(DramRef{job.owner_coord[TT_DSV41_ENGRAM_LANDED], 0u},
                         dsv41_engram_x_flag(module, group, q * TT_DSV41_PART_SECTIONS + k, 0u),
                         pieces * TT_EP32_FLAG_STRIDE, stage + k * pieces * TT_EP32_FLAG_STRIDE, DSV41_SHARED_POLL_ID);
    }
    return in;
}

// A wkv caster's cast of `group`'s x of `module` for its team's K part q, the window's cast `cast`: once the chip's
// wo_b is done with the parts' areas (every wave's chains counted at its place's router tile), its team's other
// members with the cast before (Engram's: every part member; the rings': those with a stage's job) and the K part's
// sections in the chip's DRAM, it reads them into the parts' x (on NoC 0, as every request to DRAM: tt_bh_dram_coord)
// and multicasts them to its team, then its count of casts to their lines. False while it waits.
static bool dsv41_wkv_cast(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, volatile TtDsv41WkvLine &line,
                           const Dsv41WkvRules &rules, uint32_t module, uint32_t q, uint32_t group, uint32_t cast) {
    const uint32_t made = line.made;
    const uint32_t place = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    if (!s.merged) {
        if (!dsv41_words_ready(
                1u, dsv41_job_shape.slots, [&](uint32_t) { return uint32_t(job.router_coord[place]); },
                TT_DSV41_ROUTER_WO_B_DONE_ADDR, TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_SHARED_POLL_ID,
                TT_DSV41_WO_B_CHAINS * TT_DSV41_WO_B_JOBS *
                    dsv41_slot_waves(dsv41_job_shape, dsv41_job_shape.waves, dsv41_windows_before(job) + s.ordinal,
                                     dsv41_job_shape.waves - 1u),
                s.polling)) {
            return false;
        }
        s.merged = true;
    }
    // The count runs on over a looped launch's steps: the steps before, the step's windows before, the window's casts.
    const uint32_t before = dsv41_before(job.step_ends, [](uint32_t kind) {
        const volatile TtDsv41MoeJob &of = dsv41_kind_job<TtDsv41MoeJob>(kind);
        return dsv41_wkv_used(of, of.passes);
    });
    if (poll_word((uint32_t)&line.used) != before + dsv41_wkv_used(job, s.ordinal) + (rules.members - 1u) * cast) {
        return false;
    }
    if (!rules.landed(job, module, q, group, s.polling)) {
        return false;
    }
    const uint32_t bytes = dsv41_shared_x_section_bytes(
        TT_DSV41_WO_B_SECTION_CHUNKS, dsv41_engram_group_rows(dsv41_job_shape, group) / TT_MVMUL_TILE_DIM);
    const uint32_t rect = tt_noc_rect_swap(job.rect);
    for (uint32_t k = 0; k < TT_DSV41_PART_SECTIONS; ++k) {
        const uint32_t lookup = q * TT_DSV41_PART_SECTIONS + k;
        mvmul_read_strip(DramRef{dsv41_wkv_dram(lookup % TT_BH_DRAM_CHANNELS), 0u}, rules.x(module, group, lookup),
                         bytes, dsv41_part_x(k), DSV41_SHARED_X_ID);
    }
    while (!noc_done_id(DSV41_SHARED_X_ID)) {
    }
    const Dsv41Caster c{NOC0_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC0_BASE)};
    for (uint32_t i = 0; i < TT_DSV41_PART_SECTIONS * ((bytes + NOC_PACKET_BYTES - 1u) / NOC_PACKET_BYTES); ++i) {
        const uint32_t packets = (bytes + NOC_PACKET_BYTES - 1u) / NOC_PACKET_BYTES;
        const uint32_t done = i % packets * NOC_PACKET_BYTES, at = dsv41_part_x(i / packets) + done;
        dsv41_cast(c, rect, job.tiles, at, at, bytes - done < NOC_PACKET_BYTES ? bytes - done : NOC_PACKET_BYTES);
    }
    store_settled((uint32_t)&line.stage, made + 1u);
    dsv41_cast(c, rect, job.tiles, (uint32_t)&line.cast, (uint32_t)&line.stage, 16u);
    noc_clear_outstanding(NOC0_BASE, broadcast_id);
    line.made = made + 1u;
    return true;
}

// The words of the member's job in its slot on to the same run's next K part's member, once that has taken the ones
// before (its count read back from it), then the member's count of words sent to its line. False while it waits.
static bool dsv41_wkv_send(volatile TtDsv41WkvLine &line, uint32_t rows, bool &polling) {
    const uint32_t local = noc_local_coord(NOC0_BASE), next = line.next, sent = line.sent;
    const uint32_t words = TT_DSV41_MOE_WKV_WORDS_ADDR, bytes = TT_DSV41_SHARED_TILES * rows * 64u;
    if (!dsv41_wkv_word_is(next, (uint32_t)&line.taken, sent, polling)) {
        return false;
    }
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t n = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
        noc_write_ordered(NOC0_BASE, local, next, words + done, words + done, n, DSV41_SHARED_WRITE_ID);
    }
    store_settled((uint32_t)&line.stage, sent + 1u);
    noc_write_ordered(NOC0_BASE, local, next, (uint32_t)&line.words, (uint32_t)&line.stage, 16u, DSV41_SHARED_WRITE_ID);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
    line.sent = sent + 1u;
    return true;
}

// A chain's last part's columns, BF16 rows in its slot, to column job `column`'s park slot of `module`'s group in the
// chip's DRAM (the rings': stage `column`'s park, dsv41_rings_park), then the job counted at the landed owner once the
// write is acknowledged.
static void dsv41_wkv_park(const volatile TtDsv41MoeJob &job, const Dsv41WkvRules &rules, uint32_t module,
                           uint32_t group, uint32_t column, uint32_t rows) {
    const uint32_t local = noc_local_coord(NOC0_BASE), slot = rules.park_slot(column);
    noc_write(NOC0_BASE, local, dsv41_wkv_dram(slot % TT_BH_DRAM_CHANNELS), rules.park(module, group, slot),
              TT_DSV41_MOE_WKV_WORDS_ADDR, rows * TT_DSV41_ENGRAM_PARK_ROW_BYTES, DSV41_SHARED_WRITE_ID, true);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    noc_atomic_increment(NOC0_BASE, local, job.owner_coord[TT_DSV41_ENGRAM_LANDED], rules.parked(module, group),
                         TT_DSV41_MOE_READY_RESULT_ADDR, DSV41_SHARED_WRITE_ID);
}

// A member's wkv job (`index`: its run and its team's K part q) in a window, done at once in a window that is no
// module's (dsv41_wkv_module). A group at a time, its x as the team's caster casts it (dsv41_wkv_cast; the member has
// it once its line's count of casts is one past those it has run through), each column job of its run through the
// group's x: its weights read (the next job's as soon as its own are consumed), Dst from the words of K part q - 1 once
// its line's count of words is one past those it has taken, the job's sections, then its words on (dsv41_wkv_send) or,
// from a chain's last part, its columns to the park (dsv41_wkv_park), and its count of words taken, which frees its
// slot for its feeder. A member but the caster counts a group before the last done at its caster. False while it
// waits; the tile's Tensix is then as others take it.
// In the rings' window a side's run r < TT_DSV41_DRAFT_STAGES takes stage r's job and the others none: a cast a
// group for each of its team's rounds, the cast's one job through the round's ring part k (dsv41_rings_part). Part 0
// on a team with a later round holds its slot, where its own words lie, from that round's feeder: its count of words
// taken is one behind until its last group's are sent.
static bool dsv41_wkv_run(const volatile TtDsv41MoeJob &job, Dsv41SharedWindow &s, uint32_t index) {
    volatile TtDsv41WkvLine &line = *(volatile TtDsv41WkvLine *)TT_DSV41_MOE_WKV_LINE_ADDR;
    const uint32_t module = dsv41_wkv_module(job, s.ordinal);
    const uint32_t q = index % TT_DSV41_WKV_PARTS, run = index / TT_DSV41_WKV_PARTS;
    if (module == TT_DSV41_WKV_MODULES) {
        return true;
    }
    const Dsv41WkvRules &rules = dsv41_wkv_rules(module);
    if (run % TT_DSV41_PART_TEAM >= rules.members) {
        // A member with no job in the window takes its team's casts all the same: its count of them goes past them,
        // for the windows of a looped launch's steps after.
        line.casts = dsv41_wkv_casts_through(job, s.ordinal);
        return true;
    }
    const uint32_t jobs = rules.jobs(run), rounds = rules.rounds(job.team);
    const uint32_t groups = dsv41_engram_groups(dsv41_job_shape), at = s.step / DSV41_WKV_STEPS;
    const uint32_t cast = at / jobs, i = at % jobs, group = cast % groups;
    const uint32_t rows = dsv41_engram_group_rows(dsv41_job_shape, group);
    const uint32_t k = rules.part(job.team, q, cast / groups);
    const uint32_t column = rules.column(run, i), casts = line.casts, taken = line.taken;
    const bool last = k + 1u == rules.parts;
    const bool held = k == 0u && rounds > 1u;
    // The weights' part of the member's job `a` of the window.
    const auto part = [&](uint32_t a) {
        return rules.column(run, a % jobs) * rules.parts + rules.part(job.team, q, a / jobs / groups);
    };
    volatile uint32_t *stamps = s.stamps + 2u * s.at;
    line.at = module << 24 | cast << 16 | i << 8 | s.step % DSV41_WKV_STEPS;
    if (s.step % DSV41_WKV_STEPS == DSV41_WKV_X) {
        if (job.member == TT_DSV41_PART_CASTER && line.made == casts &&
            !dsv41_wkv_cast(job, s, line, rules, module, k, group, cast)) {
            return false;
        }
        if (poll_word((uint32_t)&line.cast) != casts + 1u) {
            return false;
        }
        line.casts = casts + 1u;
        if (at == 0u) {
            dsv41_wkv_reads(rules, module, part(0u));
        }
        ++s.step;
    }
    if (s.step % DSV41_WKV_STEPS == DSV41_WKV_JOB) {
        if (k && poll_word((uint32_t)&line.words) != taken + 1u) {
            return false;
        }
        if (at == 0u) {
            stamps[0] = wall_clock();
        }
        // Without the hold the wrap's feeder, ring part 11's member, finds this count equal to its words sent from
        // the window's start, and could write part 12's words into the slot while a group's part 0 words are packed
        // in it or sent from it.
        if (held && at == 0u) {
            store_settled((uint32_t)&line.taken, taken - 1u);
        }
        if (k) {
            shared_unpack_words(rows, TT_DSV41_MOE_WKV_WORDS_ADDR);
        }
        dsv41_shared_sections<false>(dsv41_wkv_w, TT_DSV41_PART_SECTIONS, TT_DSV41_WO_B_SECTION_CHUNKS,
                                     rows / TT_MVMUL_TILE_DIM, k ? DSV41_SHARED_KEEP : 0u, dsv41_part_x, [] {});
        if (at + 1u < rounds * groups * jobs) {
            dsv41_wkv_reads(rules, module, part(at + 1u));
        }
        if (last) {
            shared_pack_park(rows, TT_DSV41_MOE_WKV_WORDS_ADDR);
        } else {
            shared_pack_words(rows, TT_DSV41_MOE_WKV_WORDS_ADDR);
        }
        cfg(120u, uint32_t(DataFormat::BF16));
        hc_dots_end();
        ++s.step;
    }
    if (last) {
        dsv41_wkv_park(job, rules, module, group, column, rows);
    } else if (!dsv41_wkv_send(line, rows, s.polling)) {
        return false;
    }
    if (k || (held && group + 1u == groups)) {
        store_settled((uint32_t)&line.taken, line.taken + 1u);
    }
    if (i + 1u == jobs && cast + 1u < rounds * groups && job.member != TT_DSV41_PART_CASTER) {
        noc_atomic_increment(NOC0_BASE, noc_local_coord(NOC0_BASE), line.caster, (uint32_t)&line.used,
                             TT_DSV41_MOE_READY_RESULT_ADDR, DSV41_SHARED_WRITE_ID);
    }
    s.step = uint16_t((at + 1u) * DSV41_WKV_STEPS + (i + 1u == jobs ? DSV41_WKV_X : DSV41_WKV_JOB));
    if (at + 1u < rounds * groups * jobs) {
        return false;
    }
    line.at = TT_DSV41_WKV_AT_REST;
    stamps[1] = wall_clock();
    return true;
}

static void dsv41_shared_bench(const volatile TtDsv41SharedJob &job) {
    const uint32_t rows = job.rows, blocks = rows / TT_MVMUL_TILE_DIM, k_chunks = job.k_chunks, output = job.output;
    const bool index = output == TT_DSV41_SHARED_OUT_INDEX || output == TT_DSV41_SHARED_OUT_INDEX_ROPE;
    const bool roped = output == TT_DSV41_SHARED_OUT_ROPE || output == TT_DSV41_SHARED_OUT_INDEX_ROPE;
    const bool words = output == TT_DSV41_SHARED_OUT_WORDS;
    const bool output_ok = words || output == TT_DSV41_SHARED_OUT_COLUMNS || output == TT_DSV41_SHARED_OUT_BF16 ||
                           output == TT_DSV41_SHARED_OUT_ROPE || output == TT_DSV41_SHARED_OUT_Q_A ||
                           (index && job.user_rows >= TT_DSV41_MIN_USER_ROWS &&
                            job.user_rows <= TT_DSV41_MAX_USER_ROWS && rows % job.user_rows == 0u) ||
                           (output == TT_DSV41_SHARED_OUT_HIDDEN && k_chunks == TT_DSV41_GATE_UP_K_TILES);
    const uint32_t section = dsv41_shared_section_chunks(k_chunks), parts = job.parts;
    if (rows % TT_MVMUL_TILE_DIM || blocks == 0u || blocks > TT_DSV41_SHARED_MAX_BLOCKS || section == 0u ||
        !output_ok || job.passes == 0u || job.weight_slots == 0u || job.x_slots == 0u || parts == 0u ||
        parts > k_chunks / section || k_chunks / section % parts ||
        (parts > 1u && !words && output != TT_DSV41_SHARED_OUT_BF16)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t first = 0; first < k_chunks; first += k_chunks / parts) {
            if (first) {
                shared_pack_words(rows, job.output_addr);
                shared_unpack_words(rows, job.output_addr);
            }
            shared_begin(blocks, section);
            shared_matmul(job, blocks, first, k_chunks / parts);
        }
        if (output == TT_DSV41_SHARED_OUT_HIDDEN) {
            shared_pack_chunks(rows, job.output_addr, TT_DSV41_SHARED_CHUNKS);
        } else if (output == TT_DSV41_SHARED_OUT_COLUMNS) {
            shared_pack_chunks(rows, job.output_addr, TT_DSV41_SHARED_TILES);
        } else if (output == TT_DSV41_SHARED_OUT_BF16) {
            shared_pack_y(rows, job.output_addr);
        } else if (output == TT_DSV41_SHARED_OUT_Q_A) {
            shared_q_a_out(rows, TT_DSV41_SHARED_TILES, dsv41_bench_q_a(job.q_a_addr, job.output_addr, rows));
        } else if (output != TT_DSV41_SHARED_OUT_INDEX) {
            shared_pack_words(rows, job.output_addr);
        }
        if (roped) {
            shared_rope(rows, job.output_addr, job.rope_addr, rows * 64u);
            shared_unpack_words(rows, job.output_addr);
        }
        if (output == TT_DSV41_SHARED_OUT_ROPE) {
            shared_pack_chunks(rows, job.output_addr, TT_DSV41_SHARED_TILES);
        }
        if (index) {
            shared_pack_index(rows, job.user_rows, job.output_addr);
        }
    }
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

#include "decode/dsv41_attn_fw.cpp"

// The indexer's scan (TtDsv41ScanJob): BRISC unpacks, TRISC1 multiplies (dsv41_scan_math) and TRISC2 packs,
// a slot a (group, span) through the attention unit's ring of Dst halves.

// A span's D packed (TRISC2 to BRISC, the Tensix semaphore's mask).
constexpr uint32_t scan_d = 1u << 3;

// Span s's D of the run's g-th group.
static uint32_t dsv41_scan_d(const volatile TtDsv41ScanJob &job, uint32_t g, uint32_t s) {
    return job.d_addr + (g % job.d_groups * job.spans + s) * TT_DSV41_SCAN_D_SPAN_BYTES;
}

// A group of the run: its segment and its index there; next() steps through the segments, pass after pass.
struct Dsv41ScanCursor {
    const volatile TtDsv41ScanSegment *segments;
    uint32_t count;
    uint32_t segment;
    uint32_t group;

    const volatile TtDsv41ScanSegment &at() const {
        return segments[segment];
    }

    void next() {
        if (++group == segments[segment].groups) {
            group = 0;
            segment = segment + 1u == count ? 0u : segment + 1u;
        }
    }
};

// Whether a ring job's last segment is its user's new entries' (TT_DSV41_SCAN_NEW_GROUP), scanned apart
// (dsv41_scan_new).
static bool dsv41_scan_has_new(const volatile TtDsv41ScanJob &job) {
    const volatile TtDsv41ScanSegment *segments = (const volatile TtDsv41ScanSegment *)job.segments_addr;
    return job.ring_groups && job.segments && segments[job.segments - 1u].first_group == TT_DSV41_SCAN_NEW_GROUP;
}

// The segments a job's run scans: all but a ring job's new entries'.
static uint32_t dsv41_scan_run_segments(const volatile TtDsv41ScanJob &job) {
    return job.segments - (dsv41_scan_has_new(job) ? 1u : 0u);
}

static Dsv41ScanCursor dsv41_scan_cursor(const volatile TtDsv41ScanJob &job) {
    return {(const volatile TtDsv41ScanSegment *)job.segments_addr, dsv41_scan_run_segments(job), 0u, 0u};
}

static uint32_t dsv41_scan_run_groups(const volatile TtDsv41ScanJob &job) {
    const volatile TtDsv41ScanSegment *segments = (const volatile TtDsv41ScanSegment *)job.segments_addr;
    uint32_t groups = 0;
    for (uint32_t i = 0; i < dsv41_scan_run_segments(job); ++i) {
        groups += segments[i].groups;
    }
    return job.passes * groups;
}

// BRISC: the DRAM reads of the run's group at `c` into ring slot `slot`, on the slot's NoC ID.
static void dsv41_scan_fetch(const volatile TtDsv41ScanJob &job, const Dsv41ScanCursor &c, uint32_t slot) {
    const uint32_t group = c.at().first_group % TT_DSV41_INDEX_PAGE_GROUPS + c.group;
    const uint32_t page = ((const volatile uint32_t *)c.at().keys_addr)[group / TT_DSV41_INDEX_PAGE_GROUPS];
    for (uint32_t k = 0; k < 2u; ++k) {
        const TtDsv41DramChunk chunk = dsv41_index_page_chunk(page, 2u * group + k);
        noc_read_to_l1_async_id(slot, job.coord[chunk.channel], chunk.addr,
                                job.ring_addr + slot * TT_DSV41_SCAN_GROUP_BYTES + k * TT_DSV41_INDEX_CHUNK_BYTES,
                                TT_DSV41_INDEX_CHUNK_BYTES);
    }
}

// A run's ring reads (TtDsv41ScanJob with ring_groups): the next group's cursor and the groups issued.
struct Dsv41ScanFetch {
    Dsv41ScanCursor next;
    uint32_t fetched;
};

// BRISC: the ring's reads through the run's group `through`.
static void dsv41_scan_fill(const volatile TtDsv41ScanJob &job, Dsv41ScanFetch &f, uint32_t through) {
    const uint32_t groups = dsv41_scan_run_groups(job);
    for (; f.fetched < groups && f.fetched <= through; ++f.fetched) {
        dsv41_scan_fetch(job, f.next, f.fetched % job.ring_groups);
        f.next.next();
    }
}

// BRISC: a run's first ring_groups - 1 groups' reads (none without a ring). The keys don't depend on q, so a step's
// scanner issues them before pulling its users' q.
static Dsv41ScanFetch dsv41_scan_prefetch(const volatile TtDsv41ScanJob &job) {
    Dsv41ScanFetch f{dsv41_scan_cursor(job), 0u};
    if (job.ring_groups) {
        dsv41_scan_fill(job, f, job.ring_groups - 1u);
    }
    return f;
}

// BRISC: unpacker 1 a span's index chunk a UNPACR, unpacker 0 a key chunk's two tiles of an index chunk (W),
// transposed, the group's first key chunk from context 0 and its second from context 1.
static void dsv41_scan_unpack_setup() {
    unpack0_config(DataFormat::BFP4, 16u, 16u, TT_DSV41_INDEX_CHUNK_TILES, true, false);
    cfg(66, TT_DSV41_INDEX_CHUNKS); // unpack0: W dimension
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BFP4, TT_DSV41_SCAN_PAIRS * TT_MVMUL_TILE_DIM);
    cfg(113u, TT_DSV41_INDEX_CHUNKS);      // unpack1: Y dimension
    cfg(120u, uint32_t(DataFormat::BFP4)); // unpack1: out format
    cfg(93u, 0u);                          // unpack0: context 1's offset
    TTI_SETADCXX(2u, TT_DSV41_SCAN_PAIRS * TT_MVMUL_TILE_DIM - 1u, 0u);
    TTI_SETADCXX(1u, TT_DSV41_INDEX_CHUNK_TILES * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
    mvmul_reset_state();
    matmul_unpack_rewind();
}

// BRISC: a group's slots, a span at a time: TRISC1's command, then each index chunk's span of q (at `q`) and the
// group's two key chunks' tiles of it (at `keys`).
static void dsv41_scan_group(const volatile TtDsv41ScanJob &job, uint32_t q, uint32_t keys, uint32_t *slot) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, keys);
    set_dma_reg((keys + TT_DSV41_INDEX_CHUNK_BYTES) / 16u - 1u, 1u);
    tensix_instruction(TT_OP_WRCFG(1u, 0, uint32_t(L1Base::Unpack0) + 1u)); // context 1's base
    for (uint32_t s = 0; s < job.spans; ++s) {
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_SCAN);
        PHYS_WR32(PC_BUF(1u), *slot % 2u);
        ++*slot;
        matmul_next_b_section(q + s * TT_DSV41_SCAN_SPAN_BYTES);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 2u); // W0: the first index chunk
        for (uint32_t c = 0; c < TT_DSV41_INDEX_CHUNKS; ++c) {
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 1u, 0u);
        }
    }
}

// BRISC: the run's g-th group's scores slot (after the next group's slots), the unpackers set for it and back: each
// span's weights (at `w`; unpacker 1, 8 rows of each pair chunk) once TRISC2 has packed its D, then D's 4 faces of
// keys (unpacker 0, W the face, its 4 pair chunks a bank). `drained` runs once the unpackers are done with every
// group before.
template<class Drained>
static void dsv41_scan_scores(const volatile TtDsv41ScanJob &job, uint32_t g, uint32_t w, uint32_t *slot,
                              Drained drained) {
    constexpr uint32_t w_datums = TT_DSV41_SCAN_W_SPAN_BYTES / 2u;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    drained();
    unpack0_config(DataFormat::BF16, 16u, 16u, TT_DSV41_SCAN_PAIR_CHUNKS, false, false);
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BF16, w_datums);
    cfg(120u, uint32_t(DataFormat::BF16)); // unpack1: out format
    TTI_SETADCXX(2u, w_datums - 1u, 0u);
    TTI_SETADCXX(1u, TT_DSV41_SCAN_PAIR_CHUNKS * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
    mvmul_reset_state();
    matmul_unpack_rewind();
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_SCAN_SCORES);
    PHYS_WR32(PC_BUF(1u), *slot % 2u);
    PHYS_WR32(PC_BUF(1u), job.spans);
    ++*slot;
    for (uint32_t s = 0; s < job.spans; ++s) {
        TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, scan_d, SEM_WHILE_ZERO);
        TTI_SEMGET(scan_d);
        matmul_next_b_section(w + s * TT_DSV41_SCAN_W_SPAN_BYTES);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, dsv41_scan_d(job, g, s));
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 2u); // W0: the first face
        for (uint32_t f = 0; f < TT_DSV41_SCAN_FACES; ++f) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 1u, 0u);
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    dsv41_scan_unpack_setup();
}

// BRISC: the run, each group's scores slot after the next group's slots; with a ring, the groups' reads issued
// ring_groups - 1 ahead (from dsv41_scan_prefetch's) and refilled as the unpackers finish with each slot.
static void dsv41_scan_unpacks(const volatile TtDsv41ScanJob &job, Dsv41ScanFetch &fetch) {
    const uint32_t groups = dsv41_scan_run_groups(job), ring = job.ring_groups;
    Dsv41ScanCursor c = dsv41_scan_cursor(job), last = c;
    uint32_t slot = 0;
    dsv41_scan_unpack_setup();
    for (uint32_t g = 0; g < groups; ++g) {
        uint32_t keys = c.at().keys_addr + c.group * TT_DSV41_SCAN_GROUP_BYTES;
        if (ring) {
            noc_wait_outstanding_id(g % ring);
            keys = job.ring_addr + g % ring * TT_DSV41_SCAN_GROUP_BYTES;
        }
        dsv41_scan_group(job, c.at().q_addr, keys, &slot);
        if (g) {
            dsv41_scan_scores(job, g - 1u, last.at().w_addr, &slot, [&] {
                if (ring) {
                    dsv41_scan_fill(job, fetch, g + ring);
                }
            });
            last.next();
        }
        c.next();
    }
    dsv41_scan_scores(job, groups - 1u, last.at().w_addr, &slot, [] {});
}

// TRISC2: the dots' packs with ReLU as BF16 (STACC_RELU_ApplyRelu ZERO_RELU) or the scores' as FP32.
static void dsv41_scan_pack_setup(bool scores) {
    dsv41_attn_pack_setup(scores);
    cfg(2, scores ? 0u : 1u << 2);
}

// TRISC2: the run's g-th group's span slots, each's dots out with ReLU as BF16 once its MVMULs are done (BRISC told
// once it is out); each half given back after its slot.
[[gnu::always_inline]] static inline void dsv41_scan_dots_out(const volatile TtDsv41ScanJob &job, uint32_t g,
                                                              Dsv41AttnRing &ring, uint32_t *slot) {
    dsv41_scan_pack_setup(false);
    for (uint32_t s = 0; s < job.spans; ++s) {
        ring.take();
        ring.give_back();
        dsv41_attn_pack(dsv41_attn_half((*slot)++), TT_DSV41_SCAN_SLOT_ROWS, dsv41_scan_d(job, g, s));
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        TTI_SEMPOST(scan_d);
    }
}

// LReg `reg` as the order of its Dst load at `offset` (0, 2, 8 or 10 rows from the chunk's first) holds it: each
// score's 5 low bits replaced by its entry's index in the chunk row (LReg 4 the mask, LReg 6 twice the lane's column
// pair).
template<uint32_t reg, uint32_t offset> [[gnu::always_inline]] static inline void dsv41_scan_indexed() {
    TTI_SFPAND(0u, 4u, reg, 0u);
    TTI_SFPOR(0u, 6u, reg, 0u);
    if constexpr (offset != 0u) {
        TTI_SFPIADD((offset & 8u ? 16u : 0u) + (offset & 2u ? 1u : 0u), reg, reg, 5u);
    }
}

// TRISC2's SFPU: chunk `chunk`'s two largest indexed scores (dsv41_scan_indexed) for the quad of rows from `quad`,
// lane-wise (the largest a lane to the quad's unit rows, TT_DSV41_SCAN_UNIT_ROW) then across each row's lanes (each
// rotation's pairs disjoint), to the chunk's column parity of the quad's first and second rows (TT_DSV41_SCAN_TOP_ROW,
// TT_DSV41_SCAN_SECOND_ROW).
template<uint32_t quad, uint32_t chunk> [[gnu::always_inline]] static inline void dsv41_scan_chunk_top2() {
    constexpr uint32_t row = 16u * chunk + quad;
    load_bits32_to_lreg<4u>(0xFFFFFFE0u);
    TTI_SFPLOAD(0u, 3u, 0u, row);
    TTI_SFPLOAD(1u, 3u, 0u, row + 2u);
    TTI_SFPLOAD(2u, 3u, 0u, row + 8u);
    TTI_SFPLOAD(3u, 3u, 0u, row + 10u);
    dsv41_scan_indexed<0u, 0u>();
    dsv41_scan_indexed<1u, 2u>();
    dsv41_scan_indexed<2u, 8u>();
    dsv41_scan_indexed<3u, 10u>();
    dsv41_scan_order<0u, 1u>();
    dsv41_scan_order<2u, 3u>();
    dsv41_scan_order<1u, 3u>();
    dsv41_scan_order<0u, 2u>();
    dsv41_scan_order<2u, 1u>();
    TTI_SFPSTORE(3u, 3u, 0u, TT_DSV41_SCAN_UNIT_ROW + quad + 2u * chunk);
    for (uint32_t rotations = 1u; rotations < 8u; rotations *= 2u) {
        row_rotate<3u>(rotations);
        TTI_SFPMOV(0u, 7u, 4u, 0u);
        row_rotate<1u>(rotations);
        dsv41_scan_order<4u, 3u>();
        dsv41_scan_order<7u, 1u>();
        dsv41_scan_order<4u, 1u>();
    }
    TTI_SFPSTORE(3u, 3u, 0u, TT_DSV41_SCAN_TOP_ROW + quad + 2u * chunk);
    TTI_SFPSTORE(1u, 3u, 0u, TT_DSV41_SCAN_SECOND_ROW + quad + 2u * chunk);
}

// LReg `reg`'s lanes each the largest of a window of four lanes, its own and the three before it in its row (a
// rotation takes lane i - 1 into lane i).
template<uint32_t reg> [[gnu::always_inline]] static inline void dsv41_scan_window4() {
    row_rotate<reg>(1u);
    dsv41_scan_order<7u, reg>();
    row_rotate<reg>(2u);
    dsv41_scan_order<7u, reg>();
}

// TRISC2's SFPU: the chunk from Dst row `row` (a quad's), each face's column pairs' larger score lane-wise, then
// windowed (dsv41_scan_window4): the first face's blocks in LReg 1, the second's in LReg 3, lanes 3 and 7.
template<uint32_t row> [[gnu::always_inline]] static inline void dsv41_scan_block_maxima() {
    TTI_SFPLOAD(0u, 3u, 0u, row);
    TTI_SFPLOAD(1u, 3u, 0u, row + 2u);
    TTI_SFPLOAD(2u, 3u, 0u, row + 8u);
    TTI_SFPLOAD(3u, 3u, 0u, row + 10u);
    dsv41_scan_order<0u, 1u>();
    dsv41_scan_order<2u, 3u>();
    dsv41_scan_window4<1u>();
    dsv41_scan_window4<3u>();
}

// TRISC2's SFPU: the quad of rows from `quad`'s block row (TT_DSV41_SCAN_BLOCK_ROW, dsv41_scan_block_column): chunk 1's
// blocks rotated a lane into lanes 0 and 4 (LReg 6's twice the column pair, masked by 6, zero) of chunk 0's; then each
// chunk's floor (the lesser of the faces' blocks, then of the lanes four apart) rotated two lanes into lanes 1, 2, 5
// and 6 of the first face's (dsv41_scan_floor_column).
template<uint32_t quad> [[gnu::always_inline]] static inline void dsv41_scan_blocks() {
    dsv41_scan_block_maxima<quad>();
    TTI_SFPMOV(0u, 1u, 4u, 0u);
    TTI_SFPMOV(0u, 3u, 5u, 0u);
    dsv41_scan_block_maxima<16u + quad>();
    row_rotate<1u>(1u);
    TTI_SFPMOV(0u, 7u, 2u, 0u);
    row_rotate<3u>(1u);
    load_bits32_to_lreg<0u>(6u);
    TTI_SFPAND(0u, 6u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 0u, 0u, 6u);
    TTI_SFPMOV(0u, 2u, 4u, 0u);
    TTI_SFPMOV(0u, 7u, 5u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMOV(0u, 4u, 1u, 0u);
    TTI_SFPMOV(0u, 5u, 3u, 0u);
    dsv41_scan_order<1u, 3u>();
    row_rotate<1u>(4u);
    dsv41_scan_order<1u, 7u>();
    row_rotate<1u>(2u);
    load_bits32_to_lreg<0u>(6u);
    TTI_SFPAND(0u, 6u, 0u, 0u);
    TTI_SFPIADD(2u, 0u, 0u, 5u);
    load_bits32_to_lreg<2u>(4u);
    TTI_SFPAND(0u, 2u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 0u, 0u, 2u);
    TTI_SFPMOV(0u, 7u, 4u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPSTORE(4u, 3u, 0u, TT_DSV41_SCAN_BLOCK_ROW + quad);
    TTI_SFPSTORE(5u, 3u, 0u, TT_DSV41_SCAN_BLOCK_ROW + quad + 2u);
}

// TRISC2: a Dst block's first K rows from `first` onward in the pack's run (a quad, at 6 then two rows), `last` ending
// the run.
template<uint32_t K> [[gnu::always_inline]] static inline void dsv41_scan_pack_block(uint32_t first, bool last) {
    static_assert(K == 4u || K == 6u);
    if constexpr (K == 6u) {
        pack_dst_quads_open(first, 4u);
        if (last) {
            pack_output_rows(2u);
            return;
        }
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 3u, 0u, 0u, 0u, 0u, 0u);
        return;
    }
    if (last) {
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, first));
        pack_output_rows(4u);
        return;
    }
    pack_dst_quads_open(first, 4u);
}

// TRISC2: a group's scores slot, with its chunk rows' two largest indexed scores (0 past the job's `rows`) and with
// `blocks` its block row, out as FP32 to `out`.
template<uint32_t K>
[[gnu::always_inline]] static inline void dsv41_scan_scores_out(uint32_t out, uint32_t rows, bool blocks,
                                                                Dsv41AttnRing &ring, uint32_t *slot) {
    static_assert(TT_DSV41_SCAN_FACES == 4u && TT_DSV41_SCAN_TOP_ROW == TT_DSV41_SCAN_SCORES_ROWS);
    ring.take();
    ring.give_back();
    const uint32_t first = dsv41_attn_half((*slot)++);
    tensix_instruction(TT_OP_SETC16(1u, first)); // DEST_TARGET_REG_CFG_MATH_Offset
    load_bits32_to_lreg<6u>(14u);
    TTI_SFPAND(0u, 15u, 6u, 0u);
    dsv41_scan_chunk_top2<0u, 0u>();
    dsv41_scan_chunk_top2<0u, 1u>();
    if (blocks) {
        dsv41_scan_blocks<0u>();
    }
    if (rows > 4u) {
        dsv41_scan_chunk_top2<4u, 0u>();
        dsv41_scan_chunk_top2<4u, 1u>();
        if (blocks) {
            dsv41_scan_blocks<4u>();
        }
    } else {
        load_bits32_to_lreg<0u>(0u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_TOP_ROW + 4u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_TOP_ROW + 6u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_SECOND_ROW + 4u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_SECOND_ROW + 6u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_UNIT_ROW + 4u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_UNIT_ROW + 6u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_BLOCK_ROW + 4u);
        TTI_SFPSTORE(0u, 3u, 0u, TT_DSV41_SCAN_BLOCK_ROW + 6u);
    }
    wait_tensix(WAIT_PACK);
    dsv41_scan_pack_setup(true);
    const auto pack_blocks = [&](uint32_t out, uint32_t b0, uint32_t b1) {
        set_pack_output_base_pipelined(out);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        for (uint32_t b = b0; b + 1u < b1; ++b) {
            dsv41_scan_pack_block<K>(first + 8u * b, false);
        }
        dsv41_scan_pack_block<K>(first + 8u * (b1 - 1u), true);
    };
    constexpr uint32_t staged = TT_DSV41_SCAN_UNIT_ROW / 8u + 1u;
    pack_blocks(out, 0u, blocks ? staged + 1u : staged);
    wait_tensix(WAIT_PACK);
}

// TRISC2: where the group at `c` packs its slot: in L1 when held; else on the last pass in the spill's stage
// `*spilled` once TRISC0 has freed it (which counts it on), and before it in stage 0, which nothing reads.
template<uint32_t K>
[[gnu::always_inline]] static inline uint32_t
dsv41_scan_slot_out(const volatile TtDsv41ScanJob &job, const Dsv41ScanCursor &c, bool last_pass, uint32_t *spilled) {
    if (c.group < c.at().held) {
        return dsv41_scan_slot_at(K, c.at().scores_addr, c.group, job.blocks);
    }
    if (!last_pass) {
        return job.spill_stage_addr;
    }
    while (*spilled - poll_word(job.spill_line_addr) >= job.spill_stages) {
    }
    return job.spill_stage_addr + (*spilled)++ % job.spill_stages * dsv41_scan_slot_bytes(K, job.blocks);
}

// TRISC2: the run's groups in BRISC's order, each group's scores after the next group's dots, counted at slots_addr
// for the select's TRISC0.
template<uint32_t K> [[gnu::noinline]] static void dsv41_scan_packs(const volatile TtDsv41ScanJob &job) {
    Dsv41AttnRing ring{false};
    Dsv41ScanCursor last = dsv41_scan_cursor(job);
    uint32_t slot = 0, spilled = 0;
    const uint32_t groups = dsv41_scan_run_groups(job), last_pass = groups - groups / job.passes;
    // Group g's dots, then group g - 1's scores: one site each, so an instance's loop is one run of code.
    for (uint32_t g = 0; g <= groups; ++g) {
        if (g < groups) {
            dsv41_scan_dots_out(job, g, ring, &slot);
        }
        if (g == 0u) {
            continue;
        }
        const uint32_t out = dsv41_scan_slot_out<K>(job, last, g > last_pass, &spilled);
        dsv41_scan_scores_out<K>(out, 2u * job.spans, job.blocks, ring, &slot);
        last.next();
        if (job.staged_addr) {
            store_settled(job.slots_addr, g);
        }
    }
    ring.drain();
}

extern "C" void dsv41_scan_trisc2_main() {
    const volatile TtDsv41ScanJob &job = *(const volatile TtDsv41ScanJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    trisc_disable_ttinsn_fusion();
    dsv41_scan_packs<dsv41_image_rows>(job);
    TTI_SETC16(1u, 0u);
    cfg(2, 0u);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_scan_trisc2_start, dsv41_scan_trisc2_main);

// The select's TRISC0 (TtDsv41ScanJob with a staged_addr): its writes' NoC ID, and the wall clock cycles between its
// polls of the collects' slots while it waits for its own scan, so as to leave L1 to the scan.
#define DSV41_SELECT_ID 1u
#define DSV41_SELECT_READ_ID 2u
#define DSV41_SELECT_SPILL_ID 3u
#define DSV41_SELECT_POLL_CYCLES 1024u

// `key` into a min-heap of `*count` keys (TT_DSV41_SELECT_CHIP_MAXIMA at most, the least at its root) if it is
// among the best.
static void dsv41_select_insert(uint32_t *heap, uint32_t *count, uint32_t key) {
    uint32_t i = *count;
    if (i < TT_DSV41_SELECT_CHIP_MAXIMA) {
        *count = i + 1u;
        while (i > 0u && heap[(i - 1u) / 2u] > key) {
            heap[i] = heap[(i - 1u) / 2u];
            i = (i - 1u) / 2u;
        }
        heap[i] = key;
        return;
    }
    if (heap[0] >= key) {
        return;
    }
    i = 0;
    for (;;) {
        const uint32_t l = 2u * i + 1u;
        if (l >= TT_DSV41_SELECT_CHIP_MAXIMA) {
            break;
        }
        const uint32_t c = l + 1u < TT_DSV41_SELECT_CHIP_MAXIMA && heap[l + 1u] < heap[l] ? l + 1u : l;
        if (heap[c] >= key) {
            break;
        }
        heap[i] = heap[c];
        i = c;
    }
    heap[i] = key;
}

// A slot's key (0 for none) into the heap, the common case of one below its root rejected inline.
[[gnu::always_inline]] static inline void dsv41_select_take(uint32_t *heap, uint32_t *count, uint32_t key) {
    if (key && (*count < TT_DSV41_SELECT_CHIP_MAXIMA || key > heap[0])) {
        dsv41_select_insert(heap, count, key);
    }
}

// A slot's 16 B line of keys at `at` into the heap, its words loaded together.
[[gnu::always_inline]] static inline void dsv41_select_take_line(uint32_t *heap, uint32_t *count, uint32_t at) {
    const uint32_t k0 = PHYS_RD32(at), k1 = PHYS_RD32(at + 4u), k2 = PHYS_RD32(at + 8u), k3 = PHYS_RD32(at + 12u);
    dsv41_select_take(heap, count, k0);
    dsv41_select_take(heap, count, k1);
    dsv41_select_take(heap, count, k2);
    dsv41_select_take(heap, count, k3);
}

// TRISC0: a segment's rows' collectors, read once a segment.
struct Dsv41SelectSends {
    uint32_t collector[2u * TT_DSV41_SCAN_SPANS];
    uint32_t slots_addr[2u * TT_DSV41_SCAN_SPANS];
    uint32_t count_addr[2u * TT_DSV41_SCAN_SPANS];
};

// TRISC0: segment `seg`'s masked group g (one of its mask's last groups; dsv41_scan_mask_group), its slot at
// `scores`.
template<uint32_t K>
static void dsv41_select_mask(const volatile TtDsv41ScanSegment &seg, uint32_t g, uint32_t rows, uint32_t scores,
                              bool blocks) {
    TtDsv41ScanMask m;
    copy_words(&m, (const volatile void *)seg.mask_addr, sizeof(m));
    FENCE(); // The packer's writes land behind the data cache.
    dsv41_scan_mask_group([&](uint32_t k) { return (volatile uint32_t *)(scores + dsv41_scan_slot_row(K, k)); }, m,
                          rows, seg.first_position + 2u * g * seg.chunk_stride, seg.chunk_stride, blocks);
    settle(scores + dsv41_scan_slot_row(K, (blocks ? TT_DSV41_SCAN_BLOCK_ROW : TT_DSV41_SCAN_UNIT_ROW) + rows - 1u) +
           60u);
}

// TRISC0: each row's two chunk keys of the group whose scores are at `scores`, from score row `from` (the maxima's or
// the seconds', dsv41_chunk_key), at keys[r][at].
template<uint32_t K>
static void dsv41_select_chunk_keys(uint32_t scores, uint32_t from, uint32_t rows,
                                    uint32_t (*keys)[TT_DSV41_SELECT_SLOT_KEYS], uint32_t at) {
    const volatile uint32_t *in = (const volatile uint32_t *)(scores + dsv41_scan_slot_row(K, from));
    for (uint32_t r = 0; r < rows; ++r) {
        keys[r][at] = in[r * TT_MVMUL_TILE_DIM];
        keys[r][at + 1u] = in[r * TT_MVMUL_TILE_DIM + 1u];
    }
    for (uint32_t r = 0; r < rows; ++r) {
        keys[r][at] = dsv41_chunk_key(keys[r][at]);
        keys[r][at + 1u] = dsv41_chunk_key(keys[r][at + 1u]);
    }
}

// TRISC0: a spilled group's tops (dsv41_scan_tops_at) at `tops` from its slot in the stage at `scores`, with `blocks`
// then its block maxima.
template<uint32_t K> static void dsv41_select_tops(uint32_t scores, uint32_t tops, bool blocks) {
    constexpr uint32_t rows = K;
    for (uint32_t i = 0; blocks && i < rows * TT_DSV41_SCAN_GROUP_BLOCKS; ++i) {
        const volatile uint32_t *in =
            (const volatile uint32_t *)(scores + dsv41_scan_slot_row(K, TT_DSV41_SCAN_BLOCK_ROW +
                                                                            i / TT_DSV41_SCAN_GROUP_BLOCKS));
        PHYS_WR32(tops + dsv41_scan_tops_bytes(K) + 4u * i,
                  in[dsv41_scan_group_block_column(i % TT_DSV41_SCAN_GROUP_BLOCKS)]);
    }
    for (uint32_t k = 0; k < 2u; ++k) {
        const volatile uint32_t *in =
            (const volatile uint32_t *)(scores + dsv41_scan_slot_row(K, TT_DSV41_SCAN_TOP_ROW + 8u * k));
        const uint32_t out = tops + k * dsv41_scan_tops_bytes(K) / 2u;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t c0 = in[r * TT_MVMUL_TILE_DIM], c1 = in[r * TT_MVMUL_TILE_DIM + 1u];
            PHYS_WR32(out + 8u * r, c0);
            PHYS_WR32(out + 8u * r + 4u, c1);
        }
    }
}

// TRISC0: each row's chunk floors of the group whose scores are at `scores`, the SFPU's, at keys[r][at].
template<uint32_t K>
static void dsv41_select_floor_keys(uint32_t scores, uint32_t rows, uint32_t (*keys)[TT_DSV41_SELECT_SLOT_KEYS],
                                    uint32_t at) {
    for (uint32_t r = 0; r < rows; ++r) {
        const volatile uint32_t *in =
            (const volatile uint32_t *)(scores + dsv41_scan_slot_row(K, TT_DSV41_SCAN_BLOCK_ROW + r));
        keys[r][at] = in[dsv41_scan_floor_column(0u)];
        keys[r][at + 1u] = in[dsv41_scan_floor_column(1u)];
    }
    for (uint32_t r = 0; r < rows; ++r) {
        keys[r][at] = dsv41_order_key(keys[r][at]);
        keys[r][at + 1u] = dsv41_order_key(keys[r][at + 1u]);
    }
}

// TRISC0: group g of a segment's keys (a row's two chunk keys, then with seconds its two seconds, then with blocks its
// two chunk floors) staged in each row's slot of its pair of groups at `staged` (dsv41_select_staged_bytes); with
// `entries` (the group's scores) only the chunk keys' line, and each row's 64 scores (its faces' rows) written
// to its half of the pair's slot at its collector (an even last group's odd half the pad line's, at `lines` past the
// collects'). Once the pair is whole, or g is the segment's last of `groups`, each row's staged slot (its last `slot`
// bytes, dsv41_select_slot_bytes; none for entries) written to its collector and then, in order behind it, the row's
// count line {nonce, pairs written, 0, 0} to its count_addr there, staged in the row's line at `lines`.
template<uint32_t K>
static void dsv41_select_forward(const Dsv41SelectSends &to, uint32_t rows,
                                 const uint32_t (*keys)[TT_DSV41_SELECT_SLOT_KEYS], uint32_t entries, uint32_t slot,
                                 uint32_t staged, uint32_t lines, uint32_t g, uint32_t groups, uint32_t nonce,
                                 uint32_t local) {
    constexpr uint32_t face = TT_MVMUL_TILE_DIM * 4u;
    const uint32_t half = 8u * (g % 2u), stage = entries ? 16u : slot;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t line = 0; line < stage / 16u; ++line) {
            const uint32_t at = staged + stage * r + 16u * line;
            PHYS_WR32(at + half, keys[r][2u * line]);
            PHYS_WR32(at + half + 4u, keys[r][2u * line + 1u]);
            if (g + 1u == groups && half == 0u) {
                PHYS_WR32(at + 8u, 0u);
                PHYS_WR32(at + 12u, 0u);
            }
        }
    }
    for (uint32_t r = 0; r < rows && entries; ++r) {
        const uint32_t at = to.slots_addr[r] + slot * (g / 2u) + (slot / 2u) * (g % 2u);
        for (uint32_t f = 0; f < TT_DSV41_SCAN_FACES; ++f) {
            noc_write_ordered(NOC1_BASE, local, to.collector[r], at + face * f,
                              entries + dsv41_scan_slot_row(K, 8u * f + r), face, DSV41_SELECT_ID);
        }
        if (g + 1u == groups && half == 0u) {
            noc_write_ordered(NOC1_BASE, local, to.collector[r], at + slot / 2u, lines + TT_DSV41_SELECT_PAD_AT,
                              TT_DSV41_SELECT_PAD_BYTES, DSV41_SELECT_ID);
        }
    }
    if (half == 0u && g + 1u < groups) {
        return;
    }
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_SELECT_ID)) {
    }
    for (uint32_t r = 0; r < rows; ++r) {
        PHYS_WR32(lines + 16u * r, nonce);
        PHYS_WR32(lines + 16u * r + 4u, g / 2u + 1u);
    }
    settle(staged + stage * rows - 4u);
    settle(lines + 16u * rows - 12u);
    for (uint32_t r = 0; r < rows; ++r) {
        if (!entries) {
            noc_write_ordered(NOC1_BASE, local, to.collector[r], to.slots_addr[r] + slot * (g / 2u),
                              staged + stage * r + stage - slot, slot, DSV41_SELECT_ID);
        }
        noc_write_ordered(NOC1_BASE, local, to.collector[r], to.count_addr[r], lines + 16u * r, 16u, DSV41_SELECT_ID);
    }
}

#if !defined(TT_FW_PREFILL)
// A wait of the select by name (TtDsv41SelectShort's waits): the line waited for by item and part, and where it stands.
struct Dsv41SelectWait {
    TtDsv41SelectShort wait;
    uint32_t item, part, nonce, line;
};
// 0.2 s at 1350 MHz, ten steps.
constexpr uint32_t DSV41_SELECT_WAIT_TICKS = 1u << 28;
[[gnu::noinline]] static void dsv41_select_waited(const Dsv41SelectWait &w) {
    if (dsv41_job_failed()) {
        return;
    }
    volatile TtDsv41SelectOver &over = *(volatile TtDsv41SelectOver *)TT_DSV41_SELECT_OVER_ADDR;
    over.room_kind = w.wait;
    over.part = uint8_t(w.part);
    over.item = uint16_t(w.item);
    over.nonce = w.nonce;
    over.needed = 0u;
    over.room = w.line ? PHYS_RD32(w.line) : 0u;
    ep32_fail(TT_EP32_ERROR_SELECT_SHORT);
}
// Waits while `pending`. Decode's alone: a wait that stands DSV41_SELECT_WAIT_TICKS, or a job that has failed, ends it,
// the first failing the job as `named` gives it. A prefill image's members have no room for it: their waits stand
// as they were.
template<typename Pending, typename Named>
[[gnu::always_inline]] static inline void dsv41_select_wait(Pending pending, Named named) {
    for (const uint32_t since = wall_clock(); pending();) {
        if (dsv41_job_failed() || wall_clock() - since >= DSV41_SELECT_WAIT_TICKS) {
            dsv41_select_waited(named());
            return;
        }
    }
}
#endif

// TRISC0: once the ready line (ready_addr) on `coord` holds the nonce, read to `scratch`. A read's count can drop
// before its data shows in L1, and the scratch holds the nonce from the line read before: it is cleared of it ahead of
// each read. The line of the tile read before can still show after that: decode's ready line holds its tile's
// coordinates in its second word (dsv41_select_start), and a line of another tile's is not this one's.
static void dsv41_select_await_ready(uint32_t coord, uint32_t ready_addr, uint32_t nonce, uint32_t scratch,
                                     uint32_t local) {
#if defined(TT_FW_PREFILL)
    do {
        store_settled(scratch, ~nonce);
        noc_read(NOC1_BASE, local, coord, ready_addr, scratch, 16u, DSV41_SELECT_READ_ID);
        noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
    } while (poll_word(scratch) != nonce);
#else
    dsv41_select_wait(
        [&] {
            store_settled(scratch, ~nonce);
            noc_read(NOC1_BASE, local, coord, ready_addr, scratch, 16u, DSV41_SELECT_READ_ID);
            noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
            return poll_word(scratch) != nonce || PHYS_RD32(scratch + 4u) != coord;
        },
        [&] { return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_READY, coord, 0u, nonce, scratch}; });
#endif
}

// TRISC0: each row's collector's ready line (at ready_addr there, read to `scratch`) once it holds the nonce.
static void dsv41_select_ready(const Dsv41SelectSends &to, uint32_t rows, uint32_t ready_addr, uint32_t nonce,
                               uint32_t scratch, uint32_t local) {
    for (uint32_t r = 0; r < rows; ++r) {
        dsv41_select_await_ready(to.collector[r], ready_addr, nonce, scratch, local);
    }
}

// TRISC0: a collector's entry collects' sources, each its first and next slot, its end (its count line), its collect
// and with blocks its block collect (whose twin it is); the job's nonce, the count lines' tag.
struct Dsv41SelectSources {
    uint32_t base[TT_DSV41_SELECT_SOURCES];
    uint32_t next[TT_DSV41_SELECT_SOURCES];
    uint32_t end[TT_DSV41_SELECT_SOURCES];
    uint32_t collect[TT_DSV41_SELECT_SOURCES];
    uint32_t floors[TT_DSV41_SELECT_SOURCES];
    uint32_t slot[TT_DSV41_SELECT_SOURCES];
    uint8_t lines[TT_DSV41_SELECT_SOURCES];
    uint32_t collect_left[TT_DSV41_SELECT_COLLECTS];
    bool blocks;
    bool take;
    uint32_t count;
    uint32_t left;
    uint32_t nonce;
    uint32_t ready_addr;
    uint32_t ready;
};

// In L1 (the image's .bss), so that TRISC0's 4 KiB stack holds dsv41_scan_select_main's frame and its callees'.
static Dsv41SelectSources dsv41_scan_select_sources;

static void dsv41_select_sources(const volatile TtDsv41ScanJob &job, Dsv41SelectSources &src) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    src.count = 0;
    src.left = 0;
    src.blocks = job.block_select;
    src.take = job.kth_addr == 0u;
    src.nonce = job.nonce;
    src.ready_addr = job.kth_addr ? job.kth_addr + TT_DSV41_SELECT_KTH_READY_AT : 0u;
    src.ready = 0u;
    for (uint32_t c = 0; c < job.collects; ++c) {
        src.collect_left[c] = 0u;
        if (collects[c].blocks) {
            continue;
        }
        uint32_t floors = c;
        for (uint32_t d = 0; d < job.collects; ++d) {
            floors = collects[d].blocks && collects[d].twin == c ? d : floors;
        }
        const volatile TtDsv41SelectSource *sources = (const volatile TtDsv41SelectSource *)collects[c].sources_addr;
        for (uint32_t i = 0; i < collects[c].sources; ++i) {
            const uint32_t kind = sources[i].key_kind;
            src.lines[src.count] = uint8_t(dsv41_select_key_lines(kind));
            src.slot[src.count] = dsv41_select_slot_bytes(kind, job.block_select);
            src.base[src.count] = sources[i].slots_addr;
            src.next[src.count] = sources[i].slots_addr;
            const uint32_t slots = dsv41_select_pairs(sources[i].groups);
            src.end[src.count] = sources[i].count_addr;
            src.collect[src.count] = c;
            src.floors[src.count] = floors;
            src.left += slots;
            src.collect_left[c] += slots;
            ++src.count;
        }
    }
}

// TRISC0: one pass over the sources' count lines (two words each, four sources' loaded at once, so that the loads
// overlap), each source's slots up to its count (its line tagged with the nonce) taking their keys (a pair of groups'
// chunk maxima, then with seconds their seconds; with units their unit keys) into its collect's heap of the best, and
// with blocks their floors into its twin's; without `take` (the SFPU's tau_s) only counted in, each collect's bit set
// in the ready mask at ready_addr once its sources' slots are all in.
static void dsv41_select_poll(Dsv41SelectSources &src, uint32_t (*tops)[TT_DSV41_SELECT_CHIP_MAXIMA],
                              uint32_t *counts) {
    FENCE();
    for (uint32_t i = 0; i < src.count; i += 4u) {
        uint32_t tag[4], landed[4];
        const uint32_t n = src.count - i < 4u ? src.count - i : 4u;
        const uint32_t a0 = src.end[i], a1 = n > 1u ? src.end[i + 1u] : a0;
        const uint32_t a2 = n > 2u ? src.end[i + 2u] : a0, a3 = n > 3u ? src.end[i + 3u] : a0;
        const uint32_t t0 = PHYS_RD32(a0), t1 = PHYS_RD32(a1), t2 = PHYS_RD32(a2), t3 = PHYS_RD32(a3);
        const uint32_t c0 = PHYS_RD32(a0 + 4u), c1 = PHYS_RD32(a1 + 4u), c2 = PHYS_RD32(a2 + 4u),
                       c3 = PHYS_RD32(a3 + 4u);
        tag[0] = t0;
        tag[1] = t1;
        tag[2] = t2;
        tag[3] = t3;
        landed[0] = c0;
        landed[1] = c1;
        landed[2] = c2;
        landed[3] = c3;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t j = i + k;
            if (tag[k] != src.nonce) {
                continue;
            }
            const uint32_t c = src.collect[j], f = src.floors[j], end = src.base[j] + src.slot[j] * landed[k];
            FENCE();
            for (uint32_t at = src.next[j]; at < end; at += src.slot[j]) {
                if (src.blocks && src.take) {
                    dsv41_select_take_line(tops[f], &counts[f], at + src.slot[j] - 16u);
                }
                for (uint32_t line = 0; line < src.lines[j] && src.take; ++line) {
                    dsv41_select_take_line(tops[c], &counts[c], at + 16u * line);
                }
                --src.left;
                if (--src.collect_left[c] == 0u && src.ready_addr) {
                    src.ready |= 1u << c;
                    store_settled(src.ready_addr, src.ready);
                }
            }
            src.next[j] = end > src.next[j] ? end : src.next[j];
        }
    }
}

// A 16 B line {a, b, c, d} staged at `staged` (sent by now), settled for the NoC.
static void dsv41_select_stage_line(uint32_t staged, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    PHYS_WR32(staged + 4u, b);
    PHYS_WR32(staged + 8u, c);
    PHYS_WR32(staged + 12u, d);
    store_settled(staged, a);
}

// TRISC0: a 16 B line {a, b, c, d} staged at `staged` (sent by now) and written to `addr` on `coord`, in order behind
// the writes before it.
static void dsv41_select_line(uint32_t staged, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t coord,
                              uint32_t addr, uint32_t local) {
    dsv41_select_stage_line(staged, a, b, c, d);
    noc_write_ordered(NOC1_BASE, local, coord, addr, staged, 16u, DSV41_SELECT_ID);
}

// TRISC0: whether the tau sender has written its done line to the job's lines-in line; without a lines_flag_addr, the
// lines are read at once.
static bool dsv41_select_lines_in(const volatile TtDsv41ScanJob &job) {
    return job.lines_flag_addr == 0u || poll_word(job.times_addr + TT_DSV41_SELECT_LINES_IN_AT) == job.nonce;
}

// A select's count came up short (TT_EP32_ERROR_SELECT_SHORT), named as a room passed is: which count
// (TtDsv41SelectShort), its collect's block row and shard, and what was held against what was needed. Decode's
// alone: the prefill images' members have no room for it.
#if defined(TT_FW_PREFILL)
[[gnu::always_inline]] static inline void dsv41_select_short(TtDsv41SelectShort, uint32_t, uint32_t, uint32_t, uint32_t,
                                                             uint32_t) {
    ep32_fail(TT_EP32_ERROR_SELECT_SHORT);
}
#else
[[gnu::noinline]] static void dsv41_select_short(TtDsv41SelectShort count, uint32_t row, uint32_t shard, uint32_t nonce,
                                                 uint32_t held, uint32_t needed) {
    if (!dsv41_job_failed()) {
        volatile TtDsv41SelectOver &over = *(volatile TtDsv41SelectOver *)TT_DSV41_SELECT_OVER_ADDR;
        over.room_kind = count;
        over.part = uint8_t(shard);
        over.item = uint16_t(row);
        over.nonce = nonce;
        over.needed = needed;
        over.room = held;
    }
    ep32_fail(TT_EP32_ERROR_SELECT_SHORT);
}
#endif

// TRISC0: each collect's tau_s and bound to taus and bounds: its heap's root and largest key, or with a kth_addr the
// SFPU's (BRISC's, once the keys are counted in, dsv41_select_kths). Fewer keys than the heap's fail.
static void dsv41_select_shard_taus(const volatile TtDsv41ScanJob &job,
                                    const uint32_t (*tops)[TT_DSV41_SELECT_CHIP_MAXIMA], const uint32_t *counts,
                                    uint32_t *taus, uint32_t *bounds) {
    if (job.kth_addr) {
        store_settled(job.kth_addr, job.nonce);
#if defined(TT_FW_PREFILL)
        while (poll_word(job.kth_addr + 4u) != job.nonce) {
        }
#else
        dsv41_select_wait(
            [&] { return poll_word(job.kth_addr + 4u) != job.nonce; },
            [&] { return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_KTH, 0u, 0u, job.nonce, job.kth_addr + 4u}; });
#endif
    }
    for (uint32_t c = 0; c < job.collects; ++c) {
        if (job.kth_addr) {
            taus[c] = PHYS_RD32(job.kth_addr + 16u + 16u * c);
            bounds[c] = PHYS_RD32(job.kth_addr + 20u + 16u * c);
        } else {
            taus[c] = counts[c] < TT_DSV41_SELECT_CHIP_MAXIMA ? 0u : tops[c][0];
            bounds[c] = 0u;
            for (uint32_t k = 0; k < counts[c] && k < TT_DSV41_SELECT_CHIP_MAXIMA; ++k) {
                bounds[c] = tops[c][k] > bounds[c] ? tops[c][k] : bounds[c];
            }
            bounds[c] |= 31u;
        }
        if (taus[c] == 0u) {
            const volatile TtDsv41ScanCollect &collect = ((const volatile TtDsv41ScanCollect *)job.collects_addr)[c];
            dsv41_select_short(TT_DSV41_SELECT_SHORT_MAXIMA, collect.row, collect.shard, job.nonce, counts[c],
                               TT_DSV41_SELECT_CHIP_MAXIMA);
        }
    }
}

// TRISC0: each collect's shard lines still `left` read into its exchange. A run of collects whose lines of a shard lie
// at consecutive addresses on one tile is read at once into the swap lines (free until the swap; a read a line
// put about 2K reads on the tau sender at once) and copied out.
static void dsv41_select_read_lines(const volatile TtDsv41ScanJob &job, const volatile TtDsv41ScanCollect *collects,
                                    const uint32_t *left, uint32_t local) {
    static_assert(TT_DSV41_SWAP_EMIT_BYTES >= 16u * TT_DSV41_BLOCK_CHIPS * TT_DSV41_SELECT_COLLECTS);
    const auto peer = [&](uint32_t c, uint32_t p)->const volatile TtDsv41SelectPeer & {
        return ((const volatile TtDsv41SelectPeer *)collects[c].lines_addr)[p];
    };
    const auto joins = [&](uint32_t c, uint32_t n, uint32_t p) {
        return c + n < job.collects && job.swap_lines_addr && left[c + n] >> p & 1u &&
               peer(c + n, p).collector == peer(c, p).collector &&
               peer(c + n, p).exchange_addr == peer(c, p).exchange_addr + 16u * n;
    };
    const auto run_at = [&](uint32_t c, uint32_t p) {
        return job.swap_lines_addr + 16u * (p * TT_DSV41_SELECT_COLLECTS + c);
    };
    uint32_t staged[TT_DSV41_SELECT_COLLECTS] = {};
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        for (uint32_t c = 0, n = 1; c < job.collects; c += n) {
            n = 1u;
            if (!(left[c] >> p & 1u)) {
                continue;
            }
            while (joins(c, n, p)) {
                ++n;
            }
            noc_read(NOC1_BASE, local, peer(c, p).collector, peer(c, p).exchange_addr,
                     n == 1u ? collects[c].tau_addr + 16u * p : run_at(c, p), 16u * n, DSV41_SELECT_READ_ID);
            for (uint32_t i = 0; n > 1u && i < n; ++i) {
                staged[c + i] |= 1u << p;
            }
        }
    }
    noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
    for (uint32_t c = 0; c < job.collects; ++c) {
        for (uint32_t bits = staged[c]; bits; bits &= bits - 1u) {
            const uint32_t p = uint32_t(__builtin_ctz(bits));
            copy_words((void *)(collects[c].tau_addr + 16u * p), (const void *)run_at(c, p), 16u);
        }
    }
}

// TRISC0: each collect's tau_s (`taus`, its bound `bounds`); a collect with lines writes {nonce, key, bound, 0} to its
// out line, staged in its line at staged_addr, then reads each shard's line into its exchange (once the lines' flag is
// in) until every one carries the nonce, then acks: tau the least key, its bound the largest. Each collect's tau key to
// taus.
static void dsv41_select_taus(const volatile TtDsv41ScanJob &job, uint32_t local, uint32_t *taus, uint32_t *bounds) {
    constexpr uint32_t shards = (1u << TT_DSV41_BLOCK_CHIPS) - 1u;
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    noc_wait_done(NOC1_BASE, DSV41_SELECT_ID);
    uint32_t left[TT_DSV41_SELECT_COLLECTS], waiting = 0;
    for (uint32_t c = 0; c < job.collects; ++c) {
        const uint32_t key = taus[c];
        left[c] = collects[c].lines_addr ? shards : 0u;
        waiting |= left[c];
        if (!collects[c].lines_addr) {
            PHYS_WR32(collects[c].tau_addr, dsv41_order_bits(key));
            continue;
        }
        dsv41_select_await_ready(collects[c].out_coord, job.ready_addr, job.nonce,
                                 collects[c].tau_addr + 16u * TT_DSV41_BLOCK_CHIPS, local);
        dsv41_select_line(job.staged_addr + 16u * c, job.nonce, key, bounds[c], 0u, collects[c].out_coord,
                          collects[c].out_addr, local);
    }
    noc_wait_done(NOC1_BASE, DSV41_SELECT_ID);
    PHYS_WR32(job.times_addr + 12u, wall_clock());
    for (uint32_t in = 0, polled = wall_clock(); waiting;) {
        in = in || dsv41_select_lines_in(job);
        if (in) {
            dsv41_select_read_lines(job, collects, left, local);
        }
        waiting = 0u;
        for (uint32_t c = 0; c < job.collects; ++c) {
            for (uint32_t bits = in ? left[c] : 0u; bits; bits &= bits - 1u) {
                const uint32_t p = uint32_t(__builtin_ctz(bits));
                left[c] &= poll_word(collects[c].tau_addr + 16u * p) == job.nonce ? ~(1u << p) : ~0u;
            }
            waiting |= left[c];
        }
        while (waiting && wall_clock() - polled < DSV41_SELECT_POLL_CYCLES) {
        }
        polled = wall_clock();
    }
    if (job.lines_flag_addr && job.collects) {
        dsv41_select_line(job.staged_addr, job.nonce, 0u, 0u, 0u, job.lines_flag_coord, job.lines_ack_addr, local);
    }
    for (uint32_t c = 0; c < job.collects; ++c) {
        if (collects[c].lines_addr == 0u) {
            continue;
        }
        const uint32_t exchange = collects[c].tau_addr;
        uint32_t least = ~0u;
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            const uint32_t key = PHYS_RD32(exchange + 16u * p + 4u), bound = PHYS_RD32(exchange + 16u * p + 8u);
            least = key < least ? key : least;
            bounds[c] = bound > bounds[c] ? bound : bounds[c];
        }
        PHYS_WR32(exchange + 16u * TT_DSV41_BLOCK_CHIPS, dsv41_order_bits(least));
        taus[c] = least;
    }
}

// TRISC0: each collect's {tau key, nonce} to each of its sources' tau slots, staged in the first of staged_addr's
// slots.
static void dsv41_select_tell(const volatile TtDsv41ScanJob &job, const uint32_t *taus, uint32_t local) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    noc_wait_done(NOC1_BASE, DSV41_SELECT_ID);
    for (uint32_t c = 0; c < job.collects; ++c) {
        const volatile TtDsv41SelectSource *from = (const volatile TtDsv41SelectSource *)collects[c].sources_addr;
        for (uint32_t i = 0; i < collects[c].sources; ++i) {
            dsv41_select_line(job.staged_addr + 16u * c, taus[c], job.nonce, 0u, 0u, from[i].source, from[i].tau_addr,
                              local);
        }
    }
}

// A segment's place in the survivor scan: its scores, its staged keys and where its entries lie.
struct Dsv41SelectSegment {
    uint32_t scores_addr;
    uint32_t held;
    uint32_t spill_addr;
    uint32_t groups;
    uint32_t keys_addr;
    uint32_t slot;
    uint32_t first_position;
    uint32_t chunk_stride;
    uint32_t pinned;
    bool blocks;
};

// Fails the job for a select's room passed, the tile's first leaving which (TtDsv41SelectOver).
static void dsv41_select_over(TtDsv41SelectRoom room_kind, uint32_t item, uint32_t part, uint32_t nonce,
                              uint32_t needed, uint32_t room) {
    if (!dsv41_job_failed()) {
        volatile TtDsv41SelectOver &over = *(volatile TtDsv41SelectOver *)TT_DSV41_SELECT_OVER_ADDR;
        over.room_kind = room_kind;
        over.part = uint8_t(part);
        over.item = uint16_t(item);
        over.nonce = nonce;
        over.needed = needed;
        over.room = room;
    }
    ep32_fail(TT_EP32_ERROR_SELECT_CAPACITY);
}

// A filter part's end of its scanner's pool (dsv41.h): the tops' line, the pool's entries, what the part has staged
// and reserved of them, and, once it finds the room passed, the other part's top as it read it. For a pool that
// turns (dsv41_select_turn): the rows' lines, the job's nonce, the row the part filters, its rows known pulled, the
// room a part leaves the other (0: the pool does not turn), the count a row's run is cut back at and to, the part's
// turns, and its floor: what it staged of its user's new entries' rows, first, which no turn gives back. A prefill
// image's pool does not turn and holds of these the count a run is cut back to.
struct Dsv41SelectPool {
    uint32_t tops;
    uint32_t room;
    uint32_t part;
    uint32_t used;
    uint32_t top;
    uint32_t other;
    bool passed;
#if !defined(TT_FW_PREFILL)
    uint32_t lines;
    uint32_t nonce;
    uint32_t item;
    uint32_t pulled;
    uint32_t reserve;
    uint32_t cut;
#endif
    uint32_t keep;
#if !defined(TT_FW_PREFILL)
    uint32_t turns;
    uint32_t floor;
#endif
};

#if defined(TT_FW_PREFILL)
// A prefill image's member has no room for the select's cuts: they live in the image's tail, and these words are
// their addresses on a tile that holds the tail and runs a launch's scan (dsv41_pf_scan_run sets them), 0 on any
// other: a collect's of its region (dsv41_select_pull_best) and a filter part's of its row's run where it reserves
// (dsv41_select_room_cut).
static uint32_t dsv41_tail_pull_best, dsv41_tail_room_cut;
#endif

// The part's next entry in the pool, and the step from an entry to the next: part 0's up, part 1's down.
static uint32_t dsv41_select_pool_next(const Dsv41SelectPool &pool) {
    const uint32_t entries = pool.tops + TT_DSV41_SELECT_POOL_ENTRIES_AT;
    return pool.part ? entries + 8u * (pool.room - 1u - pool.used) : entries + 8u * pool.used;
}

static uint32_t dsv41_select_pool_stride(const Dsv41SelectPool &pool) {
    return pool.part ? uint32_t(-8) : 8u;
}

// The k-th (from 0, dsv41_select_before order) of n (position, key) entries at `at`, partly ordered in place: the
// k before it lie ahead of it.
static TtDsv41Survivor dsv41_select_nth(uint32_t at, uint32_t n, uint32_t k);

#if defined(TT_FW_PREFILL)
static bool dsv41_select_crowds(const Dsv41SelectPool &) {
    return false;
}
static bool dsv41_select_turn(Dsv41SelectPool &, uint32_t) {
    return false;
}
#else
// Whether the part's top leaves the other part less than its room of a pool that turns.
static bool dsv41_select_crowds(const Dsv41SelectPool &pool) {
    return pool.top + pool.reserve > pool.room;
}

// A row's run of `n` entries from `out` moved to start at `to`, an entry at a time from its first: `to` lies before
// `out` in the part's direction, or the run is its own.
static void dsv41_select_run_move(const Dsv41SelectPool &pool, uint32_t out, uint32_t to, uint32_t n) {
    const uint32_t stride = dsv41_select_pool_stride(pool);
    for (uint32_t k = 0; k < n && to != out; ++k) {
        PHYS_WR32(to + stride * k, PHYS_RD32(out + stride * k));
        PHYS_WR32(to + stride * k + 4u, PHYS_RD32(out + stride * k + 4u));
    }
}
#endif

// A row's run of `n` entries from `out` cut back to its best pool.keep (dsv41_select_before), which stay a run from
// `out`: no other entry of it is among the best its collect keeps of the shard (dsv41_select_pull_best). Returns
// pool.keep. Part 1's run lies down from `out`: its best are ordered to its low end, then moved up to `out`.
[[gnu::noinline]] static uint32_t dsv41_select_run_cut(const Dsv41SelectPool &pool, uint32_t out, uint32_t n) {
    const uint32_t low = pool.part ? out - 8u * (n - 1u) : out;
    (void)dsv41_select_nth(low, n, pool.keep - 1u);
    for (uint32_t k = pool.keep; pool.part && k-- > 0u;) {
        PHYS_WR32(low + 8u * (k + n - pool.keep), PHYS_RD32(low + 8u * k));
        PHYS_WR32(low + 8u * (k + n - pool.keep) + 4u, PHYS_RD32(low + 8u * k + 4u));
    }
    return pool.keep;
}

#if !defined(TT_FW_PREFILL)
// A part that finds no room for its row's `n` entries (dsv41_select_reserve) turns its end of the pool (dsv41.h):
// it shows what it holds, waits until its finished rows' collectors have pulled them (each row's pulled line), and
// moves its row's run to its end's first entry past its floor. False for a pool that does not turn, or a part with
// no finished row left to give back.
[[gnu::noinline]] static bool dsv41_select_turn(Dsv41SelectPool &pool, uint32_t n) {
    if (pool.reserve == 0u || pool.used == pool.floor) {
        return false;
    }
    store_settled(pool.tops + 4u * pool.part, pool.used + n);
    for (; pool.pulled < pool.item; ++pool.pulled) {
#if defined(TT_FW_PREFILL)
        while (poll_word(pool.lines + pool.pulled * TT_DSV41_SELECT_ROW_LINES_BYTES + TT_DSV41_SELECT_ROW_PULLED_AT) !=
               pool.nonce) {
        }
#else
        const uint32_t pulled =
            pool.lines + pool.pulled * TT_DSV41_SELECT_ROW_LINES_BYTES + TT_DSV41_SELECT_ROW_PULLED_AT;
        dsv41_select_wait(
            [&] { return poll_word(pulled) != pool.nonce; },
            [&] { return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_TURN, pool.pulled, pool.part, pool.nonce, pulled}; });
#endif
    }
    const uint32_t out = dsv41_select_pool_next(pool);
    pool.used = pool.floor;
    dsv41_select_run_move(pool, out, dsv41_select_pool_next(pool), n);
    PHYS_WR32(pool.tops + TT_DSV41_SELECT_POOL_TURNS_AT + 4u * pool.part, ++pool.turns);
    return true;
}
#endif

// The part's reservation taken to TT_DSV41_SELECT_POOL_AHEAD entries past its row's `n` staged ones; false, and
// nothing more written, where the two parts' tops then pass the room, or the part's would leave the other less than
// pool.reserve, and the part's end does not turn (dsv41_select_turn).
//
// The ends cannot overlap. A part writes only entries below a top it stored here, and it stores that top (settled:
// in L1) before it reads the other's (after a fence: from L1), and tops only grow but at a turn, where a part holds
// no more than the lower top it shows. Take a top of each part that
// together pass the room. If this part's read came before the other's store, then this part's store, earlier still,
// is before the other's read, which follows its own store: the other part reads this top or a later one and stops.
// If not, this part's read sees the other's top or a later one and stops. Either way one of the two never writes
// past its earlier top, which passed its check against a top of the other no larger than now.
//
// A prefill image's returns `n`, pool.passed saying whether it fits: its caller's count behind a cut
// (dsv41_select_room).
#if defined(TT_FW_PREFILL)
[[gnu::noinline]] static uint32_t dsv41_select_reserve(Dsv41SelectPool &pool, uint32_t n) {
#else
[[gnu::noinline]] static bool dsv41_select_reserve(Dsv41SelectPool &pool, uint32_t n) {
#endif
    do {
        pool.top = pool.used + n + TT_DSV41_SELECT_POOL_AHEAD;
        store_settled(pool.tops + 4u * pool.part, pool.top);
        pool.other = poll_word(pool.tops + 4u * (1u - pool.part));
        pool.passed = pool.top + pool.other > pool.room || dsv41_select_crowds(pool);
    } while (pool.passed && dsv41_select_turn(pool, n));
#if defined(TT_FW_PREFILL)
    return n;
#else
    return !pool.passed;
#endif
}

// Whether the part holds room for a chunk row's survivors past its row's `n` at `out`, reserved now if not. On a
// pool that turns a run of pool.cut entries is cut back first (dsv41_select_run_cut), and a turn moves `out`. A
// prefill image's part reserves through the cut on a tile that holds it (dsv41_tail_room_cut), where a run of
// dsv41_select_cut_at(pool.keep) entries is cut back first: its run and reservation stay within
// dsv41_select_run_room's entries. A tile without the cut fails by name as before. Both return the run's
// count, pool.passed saying whether it fits.
#if defined(TT_FW_PREFILL)
static uint32_t dsv41_select_room_cut(Dsv41SelectPool &pool, uint32_t n) {
    if (n >= dsv41_select_cut_at(pool.keep)) {
        n = dsv41_select_run_cut(pool, dsv41_select_pool_next(pool), n);
    }
    return pool.used + n + TT_DSV41_SELECT_CHUNK_MOST <= pool.top ? n : dsv41_select_reserve(pool, n);
}
[[gnu::noinline]] static uint32_t dsv41_select_room(Dsv41SelectPool &pool, uint32_t n) {
    const uint32_t cut = poll_word((uint32_t)&dsv41_tail_room_cut);
    return cut != 0u ? ((decltype(&dsv41_select_room_cut))cut)(pool, n) : dsv41_select_reserve(pool, n);
}
static inline bool dsv41_select_fits(Dsv41SelectPool &pool, uint32_t &n, uint32_t &) {
    if (pool.used + n + TT_DSV41_SELECT_CHUNK_MOST <= pool.top) {
        return true;
    }
    n = dsv41_select_room(pool, n);
    return !pool.passed;
}
#else
[[gnu::noinline]] static bool dsv41_select_room(Dsv41SelectPool &pool, uint32_t &n, uint32_t &out) {
    if (n >= pool.cut) {
        n = dsv41_select_run_cut(pool, out, n);
    }
    if (pool.used + n + TT_DSV41_SELECT_CHUNK_MOST <= pool.top) {
        return true;
    }
    const bool fits = dsv41_select_reserve(pool, n);
    out = dsv41_select_pool_next(pool);
    return fits;
}
static inline bool dsv41_select_fits(Dsv41SelectPool &pool, uint32_t &n, uint32_t &out) {
    return (n < pool.cut && pool.used + n + TT_DSV41_SELECT_CHUNK_MOST <= pool.top) || dsv41_select_room(pool, n, out);
}
#endif

// Filter part `part`'s end of a job's pool. It turns (dsv41.h) on decode's images where the job's select runs
// through the collect with no blocks and the pool holds two parts' rooms.
#if defined(TT_FW_PREFILL)
static Dsv41SelectPool dsv41_select_pool(const volatile TtDsv41ScanJob &job, uint32_t part) {
    return {job.survivors_addr, job.pool_survivors, part, 0u, 0u, 0u, false, job.region_keep};
}
static void dsv41_select_pool_row(Dsv41SelectPool &, uint32_t, bool) {}
#else
static Dsv41SelectPool dsv41_select_pool(const volatile TtDsv41ScanJob &job, uint32_t part) {
    Dsv41SelectPool pool{};
    pool.tops = job.survivors_addr;
    pool.room = job.pool_survivors;
    pool.part = part;
    pool.cut = ~0u;
    const uint32_t keep = job.region_keep,
                   room = dsv41_select_part_room(keep) +
                          (dsv41_scan_has_new(job) ? 2u * job.spans * dsv41_select_row_most(1u) : 0u);
    if (job.through == TT_DSV41_SELECT_THROUGH_COLLECT && job.block_select == 0u && 2u * room <= pool.room) {
        pool.lines = job.row_lines_addr;
        pool.nonce = job.nonce;
        pool.reserve = room;
        pool.cut = dsv41_select_cut_at(keep);
        pool.keep = keep;
    }
    return pool;
}
// The row the part filters next, item `i` of the job's: of its user's new entries' segment (`floors`), staged first
// and kept under the part's floor, or its `i` rows before it finished.
static void dsv41_select_pool_row(Dsv41SelectPool &pool, uint32_t i, bool floors) {
    pool.floor = floors ? pool.used : pool.floor;
    pool.item = floors ? 0u : i;
}
#endif

// A row's n survivors from `out`, `stride` apart, padded to an even count with {~0, 0}; returns the count.
static uint32_t dsv41_select_pad(uint32_t out, uint32_t stride, uint32_t n) {
    if (n % 2u) {
        PHYS_WR32(out + stride * n, ~0u);
        PHYS_WR32(out + stride * n + 4u, 0u);
        ++n;
    }
    return n;
}

// A select filter: row r of chunk c of the group whose scores are at `scores` (its first entry at `position`; its
// faces' row r at `faces`, a block apart), the entries whose key is at least `tau` written from
// `out`, `stride` apart, past the n survivors before them; returns the survivors' count.
// `top` is tau truncated as the index truncates (0 unless tau is a normal positive number, so that no passing entry's
// indexed score is flushed). When the second largest indexed score is below it, only the largest's entry can pass;
// otherwise only the units whose largest indexed score is not below it.
template<uint32_t K>
static uint32_t dsv41_select_chunk(uint32_t scores, uint32_t c, uint32_t r, uint32_t position, uint32_t tau,
                                   uint32_t top, uint32_t out, uint32_t stride, uint32_t n, uint32_t faces) {
    const uint32_t first = scores + dsv41_scan_slot_row(K, TT_DSV41_SCAN_TOP_ROW + r) + c * 4u;
    const uint32_t largest = PHYS_RD32(first), second = PHYS_RD32(first + dsv41_scan_block_bytes(K));
    const auto take = [&](uint32_t e, uint32_t bits) {
        const uint32_t key = dsv41_order_key(bits);
        if (key >= tau) {
            PHYS_WR32(out + stride * n, position + e);
            PHYS_WR32(out + stride * n + 4u, key);
            ++n;
        }
    };
    if (dsv41_order_key(second) < top) [[likely]] {
        const uint32_t e = largest & 31u;
        take(e, PHYS_RD32(faces + e / TT_MVMUL_TILE_DIM * dsv41_scan_block_bytes(K) + e % TT_MVMUL_TILE_DIM * 4u));
        return n;
    }
    const volatile uint32_t *units = (const volatile uint32_t *)(first + 2u * dsv41_scan_block_bytes(K));
    const uint32_t u0 = units[0], u1 = units[2], u2 = units[4], u3 = units[6], u4 = units[8], u5 = units[10],
                   u6 = units[12], u7 = units[14];
    const uint32_t unit[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
    for (uint32_t j = 0; j < 8u; ++j) {
        if (dsv41_order_key(unit[j]) < top) {
            continue;
        }
        const volatile uint32_t *in = (const volatile uint32_t *)(faces + 8u * j);
        const uint32_t b0 = in[0], b1 = in[1], b2 = in[dsv41_scan_block_bytes(K) / 4u],
                       b3 = in[dsv41_scan_block_bytes(K) / 4u + 1u];
        take(2u * j, b0);
        take(2u * j + 1u, b1);
        take(TT_MVMUL_TILE_DIM + 2u * j, b2);
        take(TT_MVMUL_TILE_DIM + 2u * j + 1u, b3);
    }
    return n;
}

// dsv41_select_chunk for a spilled group's chunk row, from its tops' words (`largest`, `second`) and its faces' row
// read back at `faces`: its units are not kept, so every unit is tried when the second may pass.
template<uint32_t K>
static uint32_t dsv41_select_spilled_chunk(uint32_t largest, uint32_t second, uint32_t position, uint32_t tau,
                                           uint32_t top, uint32_t out, uint32_t stride, uint32_t n, uint32_t faces) {
    const auto take = [&](uint32_t e, uint32_t bits) {
        const uint32_t key = dsv41_order_key(bits);
        if (key >= tau) {
            PHYS_WR32(out + stride * n, position + e);
            PHYS_WR32(out + stride * n + 4u, key);
            ++n;
        }
    };
    if (dsv41_order_key(second) < top) [[likely]] {
        const uint32_t e = largest & 31u;
        take(e, PHYS_RD32(faces + e / TT_MVMUL_TILE_DIM * dsv41_scan_block_bytes(K) + e % TT_MVMUL_TILE_DIM * 4u));
        return n;
    }
    for (uint32_t j = 0; j < 8u; ++j) {
        const volatile uint32_t *in = (const volatile uint32_t *)(faces + 8u * j);
        const uint32_t b0 = in[0], b1 = in[1], b2 = in[dsv41_scan_block_bytes(K) / 4u],
                       b3 = in[dsv41_scan_block_bytes(K) / 4u + 1u];
        take(2u * j, b0);
        take(2u * j + 1u, b1);
        take(TT_MVMUL_TILE_DIM + 2u * j, b2);
        take(TT_MVMUL_TILE_DIM + 2u * j + 1u, b3);
    }
    return n;
}

// The spilled faces BRISC's filter part reads back (NoC 0, its read initiator, free once the scan's ring drains).
#define DSV41_SPILL_READ_ID 6u
// The read slots a spill stage's faces hold once the ring drains (dsv41_select_read_slot).
template<uint32_t K>
constexpr uint32_t dsv41_spill_stage_slots = dsv41_scan_faces_bytes(K) / (2u * TT_MVMUL_TILE_DIM * 4u);

// Read-back slot j of a spilled chunk's face rows: as many chunks' first faces' rows as a block keeps rows in a block,
// their second faces' in the next (as a slot's faces, a block apart).
template<uint32_t K> constexpr uint32_t dsv41_select_read_slot(uint32_t read, uint32_t j) {
    return read + j / K * 2u * dsv41_scan_block_bytes(K) + j % K * TT_MVMUL_TILE_DIM * 4u;
}
// A stage's last read slot ends its faces.
template<uint32_t K>
constexpr bool dsv41_spill_stage_holds = dsv41_select_read_slot<K>(0u, dsv41_spill_stage_slots<K> - 1u) +
                                             dsv41_scan_block_bytes(K) + TT_MVMUL_TILE_DIM * 4u ==
                                         dsv41_scan_faces_bytes(K);
static_assert(dsv41_spill_stage_holds<4u> && dsv41_spill_stage_holds<6u>);

// The chunks of pair `pair` whose group spilled, as bits (bits 2 h and 2 h + 1 group 2 pair + h's).
constexpr uint32_t dsv41_select_spilled_chunks(uint32_t held, uint32_t pair) {
    return (2u * pair >= held ? 3u : 0u) | (2u * pair + 1u >= held ? 12u : 0u);
}

constexpr uint32_t dsv41_bits4(uint32_t x) {
    return (x & 1u) + (x >> 1 & 1u) + (x >> 2 & 1u) + (x >> 3 & 1u);
}

// Pair `pair`'s chunks of segment row r whose key is at least `tau`, as bits.
static uint32_t dsv41_select_pair_chunks(const Dsv41SelectSegment &seg, uint32_t rows, uint32_t r, uint32_t pair,
                                         uint32_t tau) {
    const volatile uint32_t *keys = (const volatile uint32_t *)(seg.keys_addr + seg.slot * (pair * rows + r));
    return uint32_t(keys[0] >= tau) | uint32_t(keys[1] >= tau) << 1 | uint32_t(keys[2] >= tau) << 2 |
           uint32_t(keys[3] >= tau) << 3;
}

// Spilled chunks `chunks` (bits) of pair `pair`: row r of both their faces read back on the reserved read initiator
// (from the spill area) into read slots `used` on; returns the slots then used. Out of line, so the filter's loop stays
// in the instruction cache.
template<uint32_t K>
[[gnu::noinline]] static uint32_t dsv41_select_spill_read(const Dsv41SelectSegment &seg, uint32_t pair, uint32_t chunks,
                                                          uint32_t r, uint32_t read, uint32_t used) {
    constexpr uint32_t bytes = TT_MVMUL_TILE_DIM * 4u;
    for (uint32_t q = 0; chunks >> q; ++q) {
        if (!(chunks >> q & 1u)) {
            continue;
        }
        const uint32_t at = seg.spill_addr + (2u * pair + q / 2u - seg.held) * dsv41_scan_faces_bytes(K) +
                            dsv41_scan_slot_row(K, 2u * (q % 2u) * 8u + r),
                       out = dsv41_select_read_slot<K>(read, used++);
        noc_read_reserved(NOC0_BASE, NOC_READ_BUF, at, out, bytes);
        noc_read_reserved(NOC0_BASE, NOC_READ_BUF, at + dsv41_scan_block_bytes(K), out + dsv41_scan_block_bytes(K),
                          bytes);
    }
    return used;
}

// A select filter: row r's survivors of segment `seg`'s pairs of groups of part `pool.part`
// (dsv41_select_part_pairs, spreading a row's nearby keys over the parts) against `tau` staged at the part's end of
// the pool, each chunk row's once the part holds room for them, padded to an even count; returns their count, or with
// pool.passed nothing (as the two filters below). A pair's staged keys are its chunks' in order.
template<uint32_t K>
static uint32_t dsv41_select_survivors(const Dsv41SelectSegment &seg, uint32_t rows, uint32_t r, uint32_t tau,
                                       Dsv41SelectPool &pool) {
    const uint32_t top = tau & 0x80000000u && tau & 0x7F800000u ? tau & ~31u : 0u;
    const Dsv41SelectPairs pairs = dsv41_select_part_pairs(pool.part, seg.held, seg.groups);
    const uint32_t stride = dsv41_select_pool_stride(pool);
    uint32_t out = dsv41_select_pool_next(pool);
    uint32_t n = 0;
    for (uint32_t pair = pairs.first; pair < pairs.end; pair += pairs.step) {
        const volatile uint32_t *keys = (const volatile uint32_t *)(seg.keys_addr + seg.slot * (pair * rows + r));
        const uint32_t scores = seg.scores_addr + 2u * pair * dsv41_scan_slot_bytes(K, seg.blocks),
                       position = seg.first_position + 4u * pair * seg.chunk_stride;
        const uint32_t k0 = keys[0], k1 = keys[1], k2 = keys[2], k3 = keys[3];
        const uint32_t m01 = k0 > k1 ? k0 : k1, m23 = k2 > k3 ? k2 : k3;
        if ((m01 > m23 ? m01 : m23) < tau) {
            continue;
        }
        const uint32_t chunks =
            uint32_t(k0 >= tau) | uint32_t(k1 >= tau) << 1 | uint32_t(k2 >= tau) << 2 | uint32_t(k3 >= tau) << 3;
        for (uint32_t q = 0; chunks >> q; ++q) {
            if (!(chunks >> q & 1u)) {
                continue;
            }
            if (!dsv41_select_fits(pool, n, out)) {
                return 0u;
            }
            const uint32_t slot = scores + q / 2u * dsv41_scan_slot_bytes(K, seg.blocks);
            n = dsv41_select_chunk<K>(slot, q % 2u, r, position + q * seg.chunk_stride, tau, top, out, stride, n,
                                      slot + dsv41_scan_slot_row(K, 2u * (q % 2u) * 8u + r));
        }
    }
    return dsv41_select_pad(out, stride, n);
}

// Filter part 0 of a segment that spills: its pairs' survivors as dsv41_select_survivors stages them, in rounds: the
// passing spilled chunks of as many pairs as `slots` read slots at `read` hold, read back at once, then those pairs.
template<uint32_t K>
static uint32_t dsv41_select_spilled_survivors(const Dsv41SelectSegment &seg, uint32_t rows, uint32_t r, uint32_t tau,
                                               Dsv41SelectPool &pool, uint32_t spill_coord, uint32_t read,
                                               uint32_t slots) {
    const uint32_t top = tau & 0x80000000u && tau & 0x7F800000u ? tau & ~31u : 0u;
    const Dsv41SelectPairs pairs = dsv41_select_part_pairs(0u, seg.held, seg.groups);
    const uint32_t stride = dsv41_select_pool_stride(pool);
    uint32_t out = dsv41_select_pool_next(pool);
    noc_reserve_reads(NOC0_BASE, NOC_READ_BUF, noc_local_coord(NOC0_BASE), spill_coord, DSV41_SPILL_READ_ID);
    uint32_t n = 0;
    for (uint32_t pair = pairs.first; pair < pairs.end;) {
        uint32_t end = pair, used = 0;
        for (; end < pairs.end; end += pairs.step) {
            const uint32_t spilled =
                dsv41_select_pair_chunks(seg, rows, r, end, tau) & dsv41_select_spilled_chunks(seg.held, end);
            if (used + dsv41_bits4(spilled) > slots) {
                break;
            }
            used = dsv41_select_spill_read<K>(seg, end, spilled, r, read, used);
        }
        if (used) {
            noc_wait_reads(NOC0_BASE, DSV41_SPILL_READ_ID);
            // The slots' last round's words may sit in the L0 data cache (poll_word).
            FENCE();
        }
        used = 0;
        for (; pair < end; pair += pairs.step) {
            const uint32_t chunks = dsv41_select_pair_chunks(seg, rows, r, pair, tau),
                           position = seg.first_position + 4u * pair * seg.chunk_stride;
            for (uint32_t q = 0; chunks >> q; ++q) {
                if (!(chunks >> q & 1u)) {
                    continue;
                }
                const uint32_t g = 2u * pair + q / 2u, at = position + q * seg.chunk_stride;
                if (!dsv41_select_fits(pool, n, out)) {
                    return 0u;
                }
                if (g < seg.held) {
                    const uint32_t slot = dsv41_scan_slot_at(K, seg.scores_addr, g, seg.blocks);
                    n = dsv41_select_chunk<K>(slot, q % 2u, r, at, tau, top, out, stride, n,
                                              slot + dsv41_scan_slot_row(K, 2u * (q % 2u) * 8u + r));
                } else {
                    const volatile uint32_t *tops =
                        (const volatile uint32_t *)dsv41_scan_tops_at(K, seg.scores_addr, seg.held, g, seg.blocks);
                    const uint32_t largest = tops[2u * r + q % 2u],
                                   second = tops[dsv41_scan_tops_bytes(K) / 8u + 2u * r + q % 2u];
                    n = dsv41_select_spilled_chunk<K>(largest, second, at, tau, top, out, stride, n,
                                                      dsv41_select_read_slot<K>(read, used++));
                }
            }
        }
    }
    return dsv41_select_pad(out, stride, n);
}

// Row r's block maxima of segment `seg`'s group g: its block row's in its slot, a spilled group's past its tops.
template<uint32_t K>
static void dsv41_select_group_blocks(const Dsv41SelectSegment &seg, uint32_t g, uint32_t r, uint32_t *bits) {
    constexpr uint32_t n = TT_DSV41_SCAN_GROUP_BLOCKS;
    constexpr uint32_t columns[n] = {dsv41_scan_group_block_column(0u), dsv41_scan_group_block_column(1u),
                                     dsv41_scan_group_block_column(2u), dsv41_scan_group_block_column(3u),
                                     dsv41_scan_group_block_column(4u), dsv41_scan_group_block_column(5u),
                                     dsv41_scan_group_block_column(6u), dsv41_scan_group_block_column(7u)};
    if (g >= seg.held) {
        const volatile uint32_t *in =
            (const volatile uint32_t *)(dsv41_scan_tops_at(K, seg.scores_addr, seg.held, g, true) +
                                        dsv41_scan_tops_bytes(K)) +
            r * n;
        for (uint32_t k = 0; k < n; ++k) {
            bits[k] = in[k];
        }
        return;
    }
    const volatile uint32_t *in = (const volatile uint32_t *)(dsv41_scan_slot_at(K, seg.scores_addr, g, true) +
                                                              dsv41_scan_slot_row(K, TT_DSV41_SCAN_BLOCK_ROW + r));
    for (uint32_t k = 0; k < n; ++k) {
        bits[k] = in[columns[k]];
    }
}

// A select filter: row r's blocks (TT_DSV41_SCAN_BLOCK_ROW) of segment `seg`'s pairs of groups of part `pool.part`
// (as dsv41_select_survivors takes them) whose key is at least `tau`, but for its pinned block, staged as
// dsv41_select_survivors stages entries, a group's once the part holds room for them; returns their count. A spilled
// group's block maxima are past its tops.
template<uint32_t K>
static uint32_t dsv41_select_blocks(const Dsv41SelectSegment &seg, uint32_t r, uint32_t tau, Dsv41SelectPool &pool) {
    const Dsv41SelectPairs pairs = dsv41_select_part_pairs(pool.part, seg.held, seg.groups);
    const uint32_t end = 2u * pairs.end < seg.groups ? 2u * pairs.end : seg.groups;
    const uint32_t stride = dsv41_select_pool_stride(pool);
    uint32_t out = dsv41_select_pool_next(pool);
    uint32_t n = 0;
    for (uint32_t g = 2u * pairs.first; g < end; g += g % 2u ? 2u * pairs.step - 1u : 1u) {
        if (!dsv41_select_fits(pool, n, out)) {
            return 0u;
        }
        uint32_t bits[TT_DSV41_SCAN_GROUP_BLOCKS];
        dsv41_select_group_blocks<K>(seg, g, r, bits);
        const uint32_t position = seg.first_position + 2u * g * seg.chunk_stride;
        for (uint32_t k = 0; k < TT_DSV41_SCAN_GROUP_BLOCKS; ++k) {
            const uint32_t key = dsv41_order_key(bits[k]), at = position + k / 4u * seg.chunk_stride + 8u * (k % 4u);
            if (key >= tau && at != seg.pinned) {
                PHYS_WR32(out + stride * n, at);
                PHYS_WR32(out + stride * n + 4u, key);
                ++n;
            }
        }
    }
    return dsv41_select_pad(out, stride, n);
}

// Segment row i's lines (TT_DSV41_SELECT_ROW_LINES_BYTES).
static uint32_t dsv41_select_row_lines(const volatile TtDsv41ScanJob &job, uint32_t i) {
    return job.row_lines_addr + i * TT_DSV41_SELECT_ROW_LINES_BYTES;
}

// Filter `part` (BRISC, then TRISC2): part `part` of each item's pairs of groups (dsv41_select_survivors; each segment
// row's entries, then with `block_select` its blocks), once the item's tau lands (the tau slot's nonce), its survivors
// appended at the part's end of the pool, their run's first entry and count and then the nonce to its control line. A
// part that finds the pool's room passed (dsv41_select_reserve) fails the job and stages nothing more: its rows from
// that one on have no survivors.
template<uint32_t K> static void dsv41_select_filter_kept(const volatile TtDsv41ScanJob &job, uint32_t part) {
    const volatile TtDsv41ScanSegment *segments = (const volatile TtDsv41ScanSegment *)job.segments_addr;
    const uint32_t rows = 2u * job.spans;
    // Part 0, BRISC's, reads the spilled faces back once TRISC0's writes of them are acknowledged.
    while (part == 0u && job.spill_stages && poll_word(job.spill_line_addr + 4u) != job.nonce) {
    }
    Dsv41SelectPool pool = dsv41_select_pool(job, part);
    const uint32_t keys_at = job.staged_addr + TT_DSV41_SELECT_LINES;
    // Segment s's rows of `kind`, its staged keys at `keys_addr`; returns those keys' bytes. `floors`: its user's new
    // entries' segment on a pool that turns.
    const auto filter = [&](uint32_t kind, uint32_t s, uint32_t keys_addr, bool floors) {
        const uint32_t slot = dsv41_select_staged_bytes(segments[s].key_kind, job.block_select);
        Dsv41SelectSegment seg{segments[s].scores_addr,
                               segments[s].held,
                               segments[s].spill_addr,
                               segments[s].groups,
                               keys_addr,
                               slot,
                               segments[s].first_position,
                               segments[s].chunk_stride,
                               segments[s].pinned,
                               job.blocks != 0u};
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t i = (kind * job.segments + s) * rows + r;
#if defined(TT_FW_PREFILL)
            while (poll_word(job.taus_addr + 16u * i + 4u) != job.nonce) {
            }
#else
            dsv41_select_wait([&] { return poll_word(job.taus_addr + 16u * i + 4u) != job.nonce; },
                              [&] {
                                  return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_TAU, i, 0u, job.nonce,
                                                         job.taus_addr + 16u * i + 4u};
                              });
#endif
            const uint32_t tau = PHYS_RD32(job.taus_addr + 16u * i),
                           control = dsv41_select_row_lines(job, i) + 16u * part;
            const auto stage = [&]() {
                if (kind) {
                    return dsv41_select_blocks<K>(seg, r, tau, pool);
                }
                if (part == 0u && seg.held < seg.groups) {
                    return dsv41_select_spilled_survivors<K>(seg, rows, r, tau, pool, job.spill_coord,
                                                             job.spill_stage_addr,
                                                             job.spill_stages * dsv41_spill_stage_slots<K>);
                }
                return dsv41_select_survivors<K>(seg, rows, r, tau, pool);
            };
            const bool was = pool.passed;
            dsv41_select_pool_row(pool, i, floors);
            const uint32_t n = was ? 0u : stage();
            if (pool.passed && !was) {
                dsv41_select_over(TT_DSV41_SELECT_ROOM_POOL, i, part, job.nonce, pool.top + pool.other, pool.room);
            }
            // The run's first entry, part 1's its last staged. Its collector reads the survivors over the NoC
            // once the control line shows the nonce.
            const uint32_t first = part ? pool.room - pool.used - n : pool.used,
                           entries = pool.tops + TT_DSV41_SELECT_POOL_ENTRIES_AT + 8u * first;
            if (n) {
                settle(part ? entries + 4u : entries + 8u * n - 4u);
            }
            PHYS_WR32(control, first);
            PHYS_WR32(control + 4u, n);
            store_settled(control + 8u, job.nonce);
            pool.used += n;
        }
        dsv41_select_pool_row(pool, (kind * job.segments + s + 1u) * rows, floors);
        return dsv41_select_pairs(seg.groups) * rows * slot;
    };
#if defined(TT_FW_PREFILL)
    for (uint32_t kind = 0; kind <= job.block_select; ++kind) {
        uint32_t keys_addr = keys_at;
        for (uint32_t s = 0; s < job.segments; ++s) {
            keys_addr += filter(kind, s, keys_addr, false);
        }
    }
#else
    // On a pool that turns, the new entries' segment (the job's last) first: its rows wait for no collector, so the
    // rest, taken in the segments' order, are every scanner's in one order (dsv41.h).
    const uint32_t last = job.segments - 1u;
    const bool news = pool.reserve != 0u && dsv41_scan_has_new(job);
    uint32_t keys_addr = keys_at;
    for (uint32_t s = 0; news && s < last; ++s) {
        keys_addr += dsv41_select_pairs(segments[s].groups) * rows *
                     dsv41_select_staged_bytes(segments[s].key_kind, job.block_select);
    }
    if (news) {
        (void)filter(0u, last, keys_addr, true);
    }
    for (uint32_t kind = 0; kind <= job.block_select; ++kind) {
        keys_addr = keys_at;
        for (uint32_t s = 0; s < job.segments - (news ? 1u : 0u); ++s) {
            keys_addr += filter(kind, s, keys_addr, false);
        }
    }
#endif
}

// Filter `part` in the image's instance, its job's kept rows (dsv41_scan_job_ok).
static void dsv41_select_filter(const volatile TtDsv41ScanJob &job, uint32_t part) {
    dsv41_select_filter_kept<dsv41_image_rows>(job, part);
}

// Entries by key (larger first), then position (lower first).
static bool dsv41_select_before(uint32_t pos_a, uint32_t key_a, uint32_t pos_b, uint32_t key_b) {
    return key_a != key_b ? key_a > key_b : pos_a < pos_b;
}

// A TRISC after the scan: the select's filter `part`.
template<uint32_t part> static void dsv41_select_filter_trisc() {
    const volatile TtDsv41ScanJob &job = *(const volatile TtDsv41ScanJob *)mailbox_pop(MAILBOX_BRISC);
    dsv41_select_filter(job, part);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

extern "C" void dsv41_select_filter1_main() {
    dsv41_select_filter_trisc<1u>();
}

TT_TRISC_ENTRY(dsv41_select_filter1_start, dsv41_select_filter1_main);

// TRISC0: each segment row's parts' survivors, once filtered, claimed room in the row's
// collect region (each part's own claim); then each's written there, a row's flag line after its parts.
static void dsv41_select_survive(const volatile TtDsv41ScanJob &job, uint32_t kind, uint32_t local) {
    static_assert(TT_DSV41_SELECT_PARTS == 2u);
    const volatile TtDsv41SelectSend *sends = (const volatile TtDsv41SelectSend *)job.sends_addr;
    const uint32_t items = job.segments * 2u * job.spans;
    for (uint32_t i = kind * items; i < (kind + 1u) * items; ++i) {
        const uint32_t lines = dsv41_select_row_lines(job, i);
        uint32_t n[TT_DSV41_SELECT_PARTS], at[TT_DSV41_SELECT_PARTS];
        for (uint32_t part = 0; part < TT_DSV41_SELECT_PARTS; ++part) {
            while (poll_word(lines + 16u * part + 8u) != job.nonce) {
            }
            at[part] = (TT_DSV41_SELECT_POOL_ENTRIES_AT + 8u * PHYS_RD32(lines + 16u * part)) / 16u;
            n[part] = PHYS_RD32(lines + 16u * part + 4u);
        }
        dsv41_select_line(lines + TT_DSV41_SELECT_ROW_FLAG_AT, job.nonce, at[0] | at[1] << 16, n[0] | n[1] << 16, 0u,
                          sends[i].collector, sends[i].flag_addr, local);
    }
}

#if !defined(TT_FW_PREFILL)
// TRISC0: segment row i's flag line to its collector (as dsv41_select_survive sends it) if both its parts are
// filtered; false while one is not.
static bool dsv41_select_survived(const volatile TtDsv41ScanJob &job, uint32_t i, uint32_t local) {
    const volatile TtDsv41SelectSend *sends = (const volatile TtDsv41SelectSend *)job.sends_addr;
    const uint32_t lines = dsv41_select_row_lines(job, i);
    if (poll_word(lines + 8u) != job.nonce || poll_word(lines + 16u + 8u) != job.nonce) {
        return false;
    }
    const uint32_t at[TT_DSV41_SELECT_PARTS] = {(TT_DSV41_SELECT_POOL_ENTRIES_AT + 8u * PHYS_RD32(lines)) / 16u,
                                                (TT_DSV41_SELECT_POOL_ENTRIES_AT + 8u * PHYS_RD32(lines + 16u)) / 16u};
    dsv41_select_line(lines + TT_DSV41_SELECT_ROW_FLAG_AT, job.nonce, at[0] | at[1] << 16,
                      PHYS_RD32(lines + 4u) | PHYS_RD32(lines + 16u + 4u) << 16, 0u, sends[i].collector,
                      sends[i].flag_addr, local);
    return true;
}
#endif

// A row's bucket of a survivor's key: (key - tau) >> shift, below TT_DSV41_SELECT_BUCKETS for keys in [tau, bound].
static uint32_t dsv41_select_shift(uint32_t tau, uint32_t bound) {
    constexpr uint32_t bits = uint32_t(__builtin_ctz(TT_DSV41_SELECT_BUCKETS));
    static_assert(TT_DSV41_SELECT_BUCKETS == 1u << bits);
    const uint32_t span = 32u - uint32_t(__builtin_clz((bound - tau) | 1u));
    return span > bits ? span - bits : 0u;
}

// A collect's histograms from its peers of round `round`, slot `shard` of them: two sets, the rounds alternating
// between them (a shard sends round k + 1 only once every round k histogram is in, so after every peer has read its
// round k - 1).
static uint32_t dsv41_select_histogram(const volatile TtDsv41ScanCollect &collect, uint32_t round, uint32_t shard) {
    return collect.tau_addr + 16u * (TT_DSV41_BLOCK_CHIPS + 1u) +
           (round % 2u * TT_DSV41_BLOCK_CHIPS + shard) * TT_DSV41_SELECT_HISTOGRAM_BYTES;
}

// A block collect's threshold line, past both sets of histograms.
static uint32_t dsv41_select_threshold_line(const volatile TtDsv41ScanCollect &collect) {
    return collect.tau_addr + 16u * (TT_DSV41_BLOCK_CHIPS + 1u) +
           2u * TT_DSV41_BLOCK_CHIPS * TT_DSV41_SELECT_HISTOGRAM_BYTES;
}

// A collect's kind: how many it selects, its region's survivors, its edge's room and the positions before the edge in
// its owner's result.
struct Dsv41SelectKind {
    uint32_t top;
    uint32_t survivors;
    uint32_t edge;
    uint32_t positions;
};

static Dsv41SelectKind dsv41_select_kind(const volatile TtDsv41ScanCollect &collect) {
    if (collect.blocks) {
        return {TT_DSV41_SELECT_BLOCKS - 1u, TT_DSV41_SELECT_SHARD_BLOCKS, TT_DSV41_SELECT_BLOCK_EDGE, 0u};
    }
    return {TT_DSV41_SELECT_TOP, TT_DSV41_SELECT_SHARD_SURVIVORS, TT_DSV41_SELECT_EDGE, TT_DSV41_SELECT_TOP};
}

// A collect's flag lines, a source each, after its region's survivors.
static uint32_t dsv41_select_flags(const volatile TtDsv41ScanCollect &collect) {
    return collect.survivors_addr + 8u * dsv41_select_kind(collect).survivors;
}

// The shards' lines in a row's owner result, then its done line.
static uint32_t dsv41_select_lines(const Dsv41SelectKind &kind, uint32_t result) {
    return result + 4u * kind.positions + 8u * kind.edge;
}

// Whether n lines `stride` apart from `first` all carry `nonce` in their first word.
static bool dsv41_select_landed(uint32_t first, uint32_t stride, uint32_t n, uint32_t nonce) {
    for (uint32_t i = 0; i < n; ++i) {
        if (poll_word(first + i * stride) != nonce) {
            return false;
        }
    }
    return true;
}

// `body` on each collect of `mask` as soon as it is `ready`, in the order they become ready.
template<typename Ready, typename Body> static void dsv41_select_as_ready(uint32_t mask, Ready ready, Body body) {
    while (mask) {
        for (uint32_t c = 0; mask >> c; ++c) {
            if (mask >> c & 1u && ready(c)) {
                mask &= ~(1u << c);
                body(c);
            }
        }
    }
}

// The job's collects of `kind` (0 entry collects, 1 block collects), a bit each.
static uint32_t dsv41_select_kind_mask(const volatile TtDsv41ScanJob &job, uint32_t kind) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    uint32_t mask = 0;
    for (uint32_t c = 0; c < job.collects; ++c) {
        mask |= uint32_t(collects[c].blocks == kind) << c;
    }
    return mask;
}

// Collect c's copy of place q's swap line.
static uint32_t dsv41_select_swap_copy(const volatile TtDsv41ScanJob &job, uint32_t c, uint32_t q) {
    return job.swap_lines_addr + c * TT_DSV41_SWAP_COPY_BYTES + q * TT_DSV41_SELECT_SWAP_BYTES;
}

// TRISC0: the best `keep` (dsv41_select_before order; padding's key, 0, is last) of what a collect's sources staged
// for it, more than `keep`, into its region: all a shard gives its row's top, which holds no more than
// TT_DSV41_SELECT_TOP of one shard. The parts are read in turn into the scanner's emit area, free until the swap's
// emit, and each fill is cut back to its best `keep` at the area's head.
static void dsv41_select_pull_best(const volatile TtDsv41ScanJob &job, const volatile TtDsv41ScanCollect &collect,
                                   uint32_t flags, uint32_t local, uint32_t keep) {
    constexpr uint32_t most = TT_DSV41_SWAP_EMIT_BYTES / 8u;
    static_assert(most % 2u == 0u && most >= TT_DSV41_SELECT_SHARD_SURVIVORS + TT_DSV41_SELECT_CHUNK_MOST &&
                  TT_DSV41_SELECT_SHARD_SURVIVORS >= TT_DSV41_SELECT_TOP);
    const volatile TtDsv41SelectSource *from = (const volatile TtDsv41SelectSource *)collect.sources_addr;
    const uint32_t area = dsv41_select_swap_copy(job, job.collects, 0u);
    uint32_t held = 0;
    const auto cut = [&] {
        noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
        FENCE();
        (void)dsv41_select_nth(area, held, keep - 1u);
        held = keep;
    };
    for (uint32_t j = 0; j < collect.sources; ++j) {
        const uint32_t line = flags + 16u * j, ats = PHYS_RD32(line + 4u), packed = PHYS_RD32(line + 8u);
        const uint32_t n[TT_DSV41_SELECT_PARTS] = {packed & 0xFFFFu, packed >> 16},
                       offset[TT_DSV41_SELECT_PARTS] = {ats & 0xFFFFu, ats >> 16};
        for (uint32_t part = 0; part < TT_DSV41_SELECT_PARTS; ++part) {
            for (uint32_t done = 0; done < n[part];) {
                if (held == most) {
                    cut();
                }
                const uint32_t left = n[part] - done, free = most - held, take = left < free ? left : free;
                noc_read(NOC1_BASE, local, from[j].source, from[j].pools_addr + 16u * offset[part] + 8u * done,
                         area + 8u * held, 8u * take, DSV41_SELECT_READ_ID);
                done += take;
                held += take;
            }
        }
    }
    cut();
    copy_words((void *)collect.survivors_addr, (const volatile void *)area, 8u * keep);
}

// TRISC0: a collect's survivors, once its sources' flags have landed, read from each source's parts into its region
// in turn; the flags zeroed. Returns their count (padding included). A collect of entries whose sources staged more
// than the job's region_keep keeps the best of them (dsv41_select_pull_best) where its scanner has the swap's areas.
static uint32_t dsv41_select_pull(const volatile TtDsv41ScanJob &job, const volatile TtDsv41ScanCollect &collect,
                                  uint32_t flags, uint32_t local) {
    const volatile TtDsv41SelectSource *from = (const volatile TtDsv41SelectSource *)collect.sources_addr;
    const uint32_t room = dsv41_select_kind(collect).survivors;
    uint32_t at = 0, over = 0, staged = 0;
    for (uint32_t j = 0; j < collect.sources; ++j) {
        const uint32_t packed = PHYS_RD32(flags + 16u * j + 8u);
        staged += (packed & 0xFFFFu) + (packed >> 16);
    }
    // A prefill image's tile with no cut of its own (dsv41_tail_pull_best) fails by name as before.
#if defined(TT_FW_PREFILL)
    const uint32_t cut = !collect.blocks && job.swap_lines_addr != 0u && staged > job.region_keep
                             ? poll_word((uint32_t)&dsv41_tail_pull_best)
                             : 0u;
    const bool best = cut != 0u;
    if (best) {
        ((decltype(&dsv41_select_pull_best))cut)(job, collect, flags, local, job.region_keep);
        at = job.region_keep;
    }
#else
    const bool best = !collect.blocks && job.swap_lines_addr != 0u && staged > job.region_keep;
    if (best) {
        dsv41_select_pull_best(job, collect, flags, local, job.region_keep);
        at = job.region_keep;
    }
#endif
    for (uint32_t j = 0; !best && j < collect.sources; ++j) {
        const uint32_t line = flags + 16u * j, ats = PHYS_RD32(line + 4u), packed = PHYS_RD32(line + 8u);
        const uint32_t n[TT_DSV41_SELECT_PARTS] = {packed & 0xFFFFu, packed >> 16},
                       offset[TT_DSV41_SELECT_PARTS] = {ats & 0xFFFFu, ats >> 16};
        for (uint32_t part = 0; part < TT_DSV41_SELECT_PARTS; ++part) {
            if (at + n[part] > room) {
                over += n[part];
                continue;
            }
            if (n[part]) {
                noc_read(NOC1_BASE, local, from[j].source, from[j].pools_addr + 16u * offset[part],
                         collect.survivors_addr + 8u * at, 8u * n[part], DSV41_SELECT_READ_ID);
            }
            at += n[part];
        }
    }
    if (over) {
        dsv41_select_over(TT_DSV41_SELECT_ROOM_SHARD, collect.row, collect.shard, job.nonce, at + over, room);
    }
    noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
    FENCE();
    for (uint32_t j = 0; j < collect.sources; ++j) {
        const uint32_t line = flags + 16u * j;
        noc_write_ordered(NOC1_BASE, local, from[j].source, from[j].pulled_addr, line, 16u, DSV41_SELECT_ID);
    }
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_SELECT_ID)) {
    }
    for (uint32_t j = 0; j < collect.sources; ++j) {
        PHYS_WR32(flags + 16u * j, 0u);
    }
    return at;
}

// A collect's range of keys (dsv41_select_edges): its histograms' buckets of keys lo + (b << shift).., the edge
// bucket and the `need` it takes of it, and the shards before it's entries above and in it.
struct Dsv41SelectRange {
    uint32_t lo;
    uint32_t shift;
    uint32_t edge;
    uint32_t need;
    uint32_t above_at;
    uint32_t edge_at;
};

// TRISC0: collect c's histogram of round `round` over its `n` survivors (padding included) in `range` (16-bit counts,
// staged at scratch_addr), then {nonce, entries, round}, to its slot on each peer. Round 0's range holds every key
// from tau to the bound.
static void dsv41_select_send_histogram(const volatile TtDsv41ScanJob &job, uint32_t c, uint32_t n,
                                        const Dsv41SelectRange &range, uint32_t round, uint32_t local) {
    // A collect holds at most TT_DSV41_SELECT_SHARD_BLOCKS entries, so a bucket's count and the edge's lane sums over
    // the shards fit 16 bits.
    static_assert(TT_DSV41_BLOCK_CHIPS * TT_DSV41_SELECT_SHARD_BLOCKS < 0x10000u &&
                  TT_DSV41_SELECT_SHARD_SURVIVORS <= TT_DSV41_SELECT_SHARD_BLOCKS);
    const volatile TtDsv41ScanCollect &collect = ((const volatile TtDsv41ScanCollect *)job.collects_addr)[c];
    uint32_t words[TT_DSV41_SELECT_COUNTS_BYTES / 4u];
    for (uint32_t w = 0; w < TT_DSV41_SELECT_COUNTS_BYTES / 4u; ++w) {
        words[w] = 0u;
    }
    uint16_t *histogram = (uint16_t *)words;
    const uint32_t *e = (const uint32_t *)collect.survivors_addr;
    uint32_t entries = 0;
    const auto count = [&](uint32_t key) {
        // Padding's key, 0, is below every tau.
        if (key < range.lo) {
            return;
        }
        const uint32_t b = (key - range.lo) >> range.shift;
        if (b >= TT_DSV41_SELECT_BUCKETS) {
            if (round == 0u) {
                dsv41_select_over(TT_DSV41_SELECT_ROOM_BUCKET, c, collect.shard, job.nonce, key,
                                  range.lo + (TT_DSV41_SELECT_BUCKETS << range.shift) - 1u);
            }
            return;
        }
        ++histogram[b];
        ++entries;
    };
    // Parts are padded to even counts: two entries' keys loaded at once.
    for (uint32_t i = 0; i < n; i += 2u) {
        const uint32_t k0 = e[2u * i + 1u], k1 = e[2u * i + 3u];
        count(k0);
        count(k1);
    }
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_SELECT_ID)) {
    }
    const uint32_t staged_histogram = job.scratch_addr + c * TT_DSV41_SELECT_COUNTS_BYTES;
    for (uint32_t w = 0; w < TT_DSV41_SELECT_COUNTS_BYTES / 4u; ++w) {
        PHYS_WR32(staged_histogram + 4u * w, words[w]);
    }
    dsv41_select_stage_line(job.staged_addr + 16u * c, job.nonce, entries, round, 0u);
    const volatile TtDsv41SelectPeer *peers = (const volatile TtDsv41SelectPeer *)collect.peers_addr;
    const uint32_t slot = dsv41_select_histogram(collect, round, collect.shard) - collect.tau_addr;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        noc_write_ordered(NOC1_BASE, local, peers[p].collector, peers[p].exchange_addr + slot, staged_histogram,
                          TT_DSV41_SELECT_COUNTS_BYTES, DSV41_SELECT_ID);
        noc_write_ordered(NOC1_BASE, local, peers[p].collector,
                          peers[p].exchange_addr + slot + TT_DSV41_SELECT_COUNTS_BYTES, job.staged_addr + 16u * c, 16u,
                          DSV41_SELECT_ID);
    }
}

// f(position, key) for each of the `n` (position, key) survivors at `e` whose key is at least `least`, four at a time
// so that TRISC0's L1 loads overlap.
template<typename F> static void dsv41_select_each(const uint32_t *e, uint32_t n, uint32_t least, F f) {
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u, e += 8) {
        const uint32_t w0 = e[0], w1 = e[1], w2 = e[2], w3 = e[3], w4 = e[4], w5 = e[5], w6 = e[6], w7 = e[7];
        if (w1 >= least) {
            f(w0, w1);
        }
        if (w3 >= least) {
            f(w2, w3);
        }
        if (w5 >= least) {
            f(w4, w5);
        }
        if (w7 >= least) {
            f(w6, w7);
        }
    }
    for (; i < n; ++i, e += 2) {
        if (e[1] >= least) {
            f(e[0], e[1]);
        }
    }
}

// TRISC0: each collect's ceiling (dsv41_select_entries_ceiling over its exchange's shard lines; without
// lines its bound of `bounds`) to `ceilings`.
static void dsv41_select_ceilings(const volatile TtDsv41ScanJob &job, const uint32_t *bounds, uint32_t *ceilings) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    for (uint32_t c = 0; c < job.collects; ++c) {
        uint32_t most = 0;
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            const uint32_t key = PHYS_RD32(collects[c].tau_addr + 16u * p + 4u);
            most = key > most ? key : most;
        }
        ceilings[c] = collects[c].lines_addr ? dsv41_select_entries_ceiling(most, bounds[c]) : bounds[c];
    }
}

// TRISC0: each collect's `counts` survivors (its region's) over its row's [tau, ceiling] (`taus`, `ceilings`)
// and their count into its own place's copy line, written to its block row's line on the tau sender, then in order
// behind it the row's flag {nonce}.
static void dsv41_select_swap_out(const volatile TtDsv41ScanJob &job, const uint32_t *counts, const uint32_t *taus,
                                  const uint32_t *ceilings, uint32_t local) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    for (uint32_t c = 0; c < job.collects; ++c) {
        uint16_t histogram[TT_DSV41_SELECT_SWAP_BUCKETS];
        for (uint32_t b = 0; b < TT_DSV41_SELECT_SWAP_BUCKETS; ++b) {
            histogram[b] = 0u;
        }
        const uint32_t tau = taus[c], ceiling = ceilings[c], shift = dsv41_select_swap_shift(tau, ceiling);
        uint32_t n = 0;
        dsv41_select_each((const uint32_t *)collects[c].survivors_addr, counts[c], tau, [&](uint32_t, uint32_t key) {
            ++histogram[dsv41_select_swap_bucket(key, tau, ceiling, shift)];
            ++n;
        });
        const uint32_t line = dsv41_select_swap_copy(job, c, collects[c].shard),
                       flag = dsv41_select_swap_copy(job, c, TT_DSV41_BLOCK_CHIPS);
        copy_words((void *)(line + 16u), histogram, sizeof(histogram));
        dsv41_select_stage_line(line, n, 0u, 0u, 0u);
        settle(line + TT_DSV41_SELECT_SWAP_BYTES - 4u);
        noc_write_ordered(NOC1_BASE, local, job.swap_coord,
                          job.swap_addr + collects[c].row * TT_DSV41_SELECT_SWAP_BYTES, line,
                          TT_DSV41_SELECT_SWAP_BYTES, DSV41_SELECT_ID);
        dsv41_select_line(flag, job.nonce, 0u, 0u, 0u, job.swap_coord, job.swap_flags_addr + 16u * collects[c].row,
                          local);
    }
}

// TRISC0: each collect's other places' swap lines, once the flags of their rows' pieces on the chip's router
// tiles show the nonce (each polled once, NoC 1), read into its copies together.
static void dsv41_select_swap_in(const volatile TtDsv41ScanJob &job, uint32_t local) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    const uint32_t flag = dsv41_select_swap_copy(job, 0u, TT_DSV41_BLOCK_CHIPS);
    uint32_t pieces = 0;
    for (uint32_t c = 0; c < job.collects; ++c) {
        pieces |= 1u << (collects[c].row / TT_DSV41_SWAP_PIECE_ROWS);
    }
    // The polls land in collect 0's flag line, which dsv41_select_swap_out's write of its row's flag reads.
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_SELECT_ID)) {
    }
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS && pieces; ++q) {
        for (uint32_t bits = q == collects[0].shard ? 0u : pieces; bits; bits &= bits - 1u) {
            const uint32_t piece = uint32_t(__builtin_ctz(bits));
            // The flag line holds the nonce from the row's own flag and from the piece polled before: cleared of it
            // ahead of each read, and decode's taken by its place and piece (dsv41_select_await_ready).
#if defined(TT_FW_PREFILL)
            do {
                store_settled(flag, ~job.nonce);
                noc_read(NOC1_BASE, local, job.router_coord[q], TT_DSV41_ROUTER_INDEX_HIST_FLAGS_ADDR + 16u * piece,
                         flag, 16u, DSV41_SELECT_READ_ID);
                noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
            } while (poll_word(flag) != job.nonce);
#else
            dsv41_select_wait(
                [&] {
                    store_settled(flag, ~job.nonce);
                    noc_read(NOC1_BASE, local, job.router_coord[q], TT_DSV41_ROUTER_INDEX_HIST_FLAGS_ADDR + 16u * piece,
                             flag, 16u, DSV41_SELECT_READ_ID);
                    noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
                    return poll_word(flag) != job.nonce || PHYS_RD32(flag + 4u) != dsv41_swap_flag_of(q, piece);
                },
                [&] { return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_SWAP, piece, q, job.nonce, flag}; });
#endif
        }
    }
    for (uint32_t c = 0; c < job.collects; ++c) {
        for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
            if (q != collects[c].shard) {
                noc_read(NOC1_BASE, local, job.router_coord[q],
                         TT_DSV41_ROUTER_INDEX_HIST_ADDR + collects[c].row * TT_DSV41_SELECT_SWAP_BYTES,
                         dsv41_select_swap_copy(job, c, q), TT_DSV41_SELECT_SWAP_BYTES, DSV41_SELECT_READ_ID);
            }
        }
    }
    noc_wait_reads(NOC1_BASE, DSV41_SELECT_READ_ID);
}

// TRISC0: a home collect's top to its row's units: unit m's slice (dsv41_unit_keys of the top from
// dsv41_unit_first) to its round's positions mailbox, then its flag {nonce, count, 0, 0}, staged past the top's line,
// on one virtual channel; the units' are not waited for. Without a top (`took` false) the flags alone go, count 0, so
// that the units fail rather than gather.
static void dsv41_select_home_units(const volatile TtDsv41ScanCollect &collect, bool took, uint32_t nonce,
                                    uint32_t local) {
#if TT_DSV41_LOWLAT
    const bool late = collect.late != 0u, heads = dsv41_job_heads();
    for (uint32_t m = 1; m < dsv41_job_row_members(); ++m) {
        const uint32_t keys = took ? dsv41_unit_keys(TT_DSV41_SELECT_TOP, m, heads) : 0u, coord = collect.units[m - 1u];
#else
    const bool late = collect.late != 0u;
    for (uint32_t m = 1; m < TT_DSV41_ROW_UNITS; ++m) {
        const uint32_t keys = took ? dsv41_unit_keys(TT_DSV41_SELECT_TOP, m) : 0u, coord = collect.units[m - 1u];
#endif
        if (keys) {
            noc_write_ordered(NOC1_BASE, local, coord, dsv41_positions(late),
#if TT_DSV41_LOWLAT
                              collect.selector_addr + 4u * dsv41_unit_first(m, heads), 4u * keys, DSV41_SELECT_ID);
#else
                              collect.selector_addr + 4u * dsv41_unit_first(m), 4u * keys, DSV41_SELECT_ID);
#endif
        }
        dsv41_select_line(collect.selector_addr + 4u * TT_DSV41_SELECT_TOP + 16u * m, nonce, keys, 0u, 0u, coord,
#if TT_DSV41_LOWLAT
                          dsv41_positions_flag_of(heads, late), local);
#else
                          dsv41_positions_flag(late), local);
#endif
    }
}

// TRISC0: collect c's survivors pulled, their count (padding included) after its tau line; with peers, their
// round 0 histogram (dsv41_select_send_histogram) over its range from tau. Its count to `counts`, its range to
// `ranges`.
[[gnu::always_inline]] static inline void dsv41_select_collect_one(const volatile TtDsv41ScanJob &job, uint32_t c,
                                                                   const uint32_t *taus, const uint32_t *bounds,
                                                                   uint32_t local, uint32_t *counts,
                                                                   Dsv41SelectRange *ranges) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    const uint32_t peers_addr = collects[c].peers_addr;
    counts[c] = dsv41_select_pull(job, collects[c], dsv41_select_flags(collects[c]), local);
    const uint32_t tau_line =
        collects[c].tau_addr + (peers_addr || collects[c].lines_addr ? 16u * TT_DSV41_BLOCK_CHIPS : 0u);
    PHYS_WR32(tau_line + 4u, counts[c]);
    PHYS_WR32(tau_line + 8u, wall_clock());
    if (!peers_addr) {
        return;
    }
    ranges[c] = {taus[c], dsv41_select_shift(taus[c], bounds[c]), 0u, 0u, 0u, 0u};
    dsv41_select_send_histogram(job, c, counts[c], ranges[c], 0u, local);
}

// TRISC0: each collect of `kind` once its sources' flags have landed (dsv41_select_collect_one).
static void dsv41_select_collect(const volatile TtDsv41ScanJob &job, uint32_t kind, const uint32_t *taus,
                                 const uint32_t *bounds, uint32_t local, uint32_t *counts, Dsv41SelectRange *ranges) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    noc_wait_done(NOC1_BASE, DSV41_SELECT_ID);
    const auto ready = [&](uint32_t c) {
        return dsv41_select_landed(dsv41_select_flags(collects[c]), 16u, collects[c].sources, job.nonce);
    };
    dsv41_select_as_ready(dsv41_select_kind_mask(job, kind), ready,
                          [&](uint32_t c) { dsv41_select_collect_one(job, c, taus, bounds, local, counts, ranges); });
}

#if !defined(TT_FW_PREFILL)
// TRISC0: the job's entry collects of `mask` whose sources' flags have landed, each as dsv41_select_collect takes
// it; returns the mask of those still waiting.
static uint32_t dsv41_select_collect_landed(const volatile TtDsv41ScanJob &job, uint32_t mask, const uint32_t *taus,
                                            const uint32_t *bounds, uint32_t local, uint32_t *counts,
                                            Dsv41SelectRange *ranges) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    for (uint32_t left = mask; left; left &= left - 1u) {
        const uint32_t c = uint32_t(__builtin_ctz(left));
        if (!dsv41_select_landed(dsv41_select_flags(collects[c]), 16u, collects[c].sources, job.nonce)) {
            continue;
        }
        mask &= ~(1u << c);
        noc_wait_done(NOC1_BASE, DSV41_SELECT_ID);
        dsv41_select_collect_one(job, c, taus, bounds, local, counts, ranges);
    }
    return mask;
}

// TRISC0: the segment rows of `unsent` (row `base` its bit 0) whose parts are filtered, each's flag sent
// (dsv41_select_survived); returns those still waiting.
static uint32_t dsv41_select_survived_of(const volatile TtDsv41ScanJob &job, uint32_t unsent, uint32_t base,
                                         uint32_t local) {
    for (uint32_t left = unsent; left; left &= left - 1u) {
        const uint32_t bit = uint32_t(__builtin_ctz(left));
        unsent &= dsv41_select_survived(job, base + bit, local) ? ~(1u << bit) : ~0u;
    }
    return unsent;
}

// TRISC0: dsv41_select_survive and dsv41_select_collect of a step job's entry collects as one loop, a row's flag
// once its parts are filtered, in whatever order they are, and a collect once its sources' flags have landed. A filter
// part whose pool is full waits for its finished rows' collectors (dsv41_select_turn), so no collector may wait for its
// own scanner's filters.
static void dsv41_select_survive_collect(const volatile TtDsv41ScanJob &job, const uint32_t *taus,
                                         const uint32_t *bounds, uint32_t local, uint32_t *counts,
                                         Dsv41SelectRange *ranges) {
    const uint32_t items = job.segments * 2u * job.spans;
    if (items > 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const auto first = [](uint32_t n) { return n >= 32u ? ~0u : (1u << n) - 1u; };
    uint32_t unsent[2] = {first(items), first(items > 32u ? items - 32u : 0u)};
    uint32_t mask = dsv41_select_kind_mask(job, 0u);
    dsv41_select_wait(
        [&] {
            unsent[0] = dsv41_select_survived_of(job, unsent[0], 0u, local);
            unsent[1] = dsv41_select_survived_of(job, unsent[1], 32u, local);
            mask = dsv41_select_collect_landed(job, mask, taus, bounds, local, counts, ranges);
            return unsent[0] || unsent[1] || mask;
        },
        [&] {
            return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_FLAGS, mask, (unsent[0] ? 2u : 0u) | (unsent[1] ? 1u : 0u),
                                   job.nonce, 0u};
        });
}
#endif

// A histogram's entries in buckets below `b`, its words' two counts summed in 16-bit lanes.
static uint32_t dsv41_select_below(const uint32_t *histogram, uint32_t b) {
    uint32_t lanes = b % 2u ? histogram[b / 2u] & 0xFFFFu : 0u;
    for (uint32_t w = 0; w < b / 2u; ++w) {
        lanes += histogram[w];
    }
    return (lanes & 0xFFFFu) + (lanes >> 16);
}

// The row's edge over the shards' histograms of `buckets` (`entries` in all): the bucket of the `top`-th largest key,
// counted up from the smallest a histogram word at a time (the edge sits near tau), and how many of its entries are
// taken (`need`); `buckets` if the shards hold fewer.
static uint32_t dsv41_select_edge(const uint32_t *const *histograms, uint32_t buckets, uint32_t entries, uint32_t top,
                                  uint32_t *need) {
    if (entries < top) {
        return buckets;
    }
    const uint32_t skip = entries - top;
    uint32_t below = 0;
    for (uint32_t w = 0; w < buckets / 2u; ++w) {
        uint32_t lanes = 0;
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            lanes += histograms[p][w];
        }
        const uint32_t sums[2] = {lanes & 0xFFFFu, lanes >> 16};
        if (below + sums[0] + sums[1] <= skip) {
            below += sums[0] + sums[1];
            continue;
        }
        for (uint32_t b = 0; b < 2u; ++b) {
            if (below + sums[b] > skip) {
                *need = below + sums[b] - skip;
                return 2u * w + b;
            }
            below += sums[b];
        }
    }
    return buckets;
}

// The job's collects of `kind` with peers, a bit each.
static uint32_t dsv41_select_peered(const volatile TtDsv41ScanJob &job, uint32_t kind) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    uint32_t mask = 0;
    for (uint32_t c = 0; c < job.collects; ++c) {
        mask |= uint32_t(collects[c].peers_addr != 0u) << c;
    }
    return mask & dsv41_select_kind_mask(job, kind);
}

// TRISC0: each collect with peers, a round at a time as its histograms land: the edge over the shards' histograms in
// its range and the entries above it before its shard; while the edge holds more than its kind's room and its buckets
// are wider than a key, the next round histograms the edge bucket alone, 8 bits finer, for the edge's `need`.
static void dsv41_select_edges(const volatile TtDsv41ScanJob &job, uint32_t kind, const uint32_t *counts,
                               uint32_t local, Dsv41SelectRange *ranges) {
    constexpr uint32_t bits = uint32_t(__builtin_ctz(TT_DSV41_SELECT_BUCKETS));
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    uint32_t rounds[TT_DSV41_SELECT_COLLECTS], tops[TT_DSV41_SELECT_COLLECTS];
    for (uint32_t c = 0; c < job.collects; ++c) {
        rounds[c] = 0u;
        tops[c] = dsv41_select_kind(collects[c]).top;
    }
    const auto landed = [&](uint32_t c) {
        const uint32_t first = dsv41_select_histogram(collects[c], rounds[c], 0u) + TT_DSV41_SELECT_COUNTS_BYTES;
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            const uint32_t line = first + p * TT_DSV41_SELECT_HISTOGRAM_BYTES;
            if (poll_word(line) != job.nonce || PHYS_RD32(line + 8u) != rounds[c]) {
                return false;
            }
        }
        return true;
    };
    for (uint32_t mask = dsv41_select_peered(job, kind); mask;) {
        for (uint32_t c = 0; mask >> c; ++c) {
            if (!(mask >> c & 1u) || !landed(c)) {
                continue;
            }
            Dsv41SelectRange &r = ranges[c];
            const uint32_t shard = collects[c].shard, landed_at = wall_clock();
            const uint32_t *histograms[TT_DSV41_BLOCK_CHIPS];
            uint32_t entries = 0, shard_entries[TT_DSV41_BLOCK_CHIPS];
            for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
                const uint32_t at = dsv41_select_histogram(collects[c], rounds[c], p);
                histograms[p] = (const uint32_t *)at;
                shard_entries[p] = PHYS_RD32(at + TT_DSV41_SELECT_COUNTS_BYTES + 4u);
                entries += shard_entries[p];
            }
            r.edge = dsv41_select_edge(histograms, TT_DSV41_SELECT_BUCKETS, entries, tops[c], &r.need);
            if (r.edge == TT_DSV41_SELECT_BUCKETS) {
                dsv41_select_short(TT_DSV41_SELECT_SHORT_ROUND, collects[c].row, shard, job.nonce, entries, tops[c]);
                mask &= ~(1u << c);
                continue;
            }
            uint32_t total = 0;
            r.edge_at = 0u;
            for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
                const uint32_t in = ((const uint16_t *)histograms[p])[r.edge];
                total += in;
                if (p < shard) {
                    r.above_at += shard_entries[p] - dsv41_select_below(histograms[p], r.edge + 1u);
                    r.edge_at += in;
                }
            }
            if (total <= dsv41_select_kind(collects[c]).edge || r.shift == 0u) {
                // An entry collect's split, in its unused threshold line: round 0's histograms in, the rounds, the
                // edge found.
                const uint32_t split = dsv41_select_threshold_line(collects[c]);
                if (!collects[c].blocks) {
                    PHYS_WR32(split + (rounds[c] ? 0u : 4u), landed_at);
                    PHYS_WR32(split + 8u, rounds[c] + 1u);
                    PHYS_WR32(split + 12u, wall_clock());
                }
                mask &= ~(1u << c);
                continue;
            }
            if (rounds[c] == 0u && !collects[c].blocks) {
                PHYS_WR32(dsv41_select_threshold_line(collects[c]) + 4u, landed_at);
            }
            r.lo += r.edge << r.shift;
            r.shift = r.shift > bits ? r.shift - bits : 0u;
            tops[c] = r.need;
            ++rounds[c];
            dsv41_select_send_histogram(job, c, counts[c], r, rounds[c], local);
        }
    }
}

// TRISC0: each collect with peers, its range's edge found (dsv41_select_edges): its positions above the edge (an entry
// collect's) and its entries in the edge bucket (staged at scratch_addr past the histograms, at the owner's offsets mod
// 16 as the NoC keeps them) to the owner after the shards before it, then {nonce, above, edge} to its line there. Each
// one's edge's `need` to `needs`.
static void dsv41_select_emit(const volatile TtDsv41ScanJob &job, uint32_t kind, const Dsv41SelectRange *ranges,
                              const uint32_t *counts, uint32_t local, uint32_t *needs) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    const uint32_t staging = job.scratch_addr + TT_DSV41_SELECT_COLLECTS * TT_DSV41_SELECT_COUNTS_BYTES;
    for (uint32_t mask = dsv41_select_peered(job, kind), c = 0; mask >> c; ++c) {
        if (!(mask >> c & 1u)) {
            continue;
        }
        const uint32_t shard = collects[c].shard;
        const Dsv41SelectKind kind = dsv41_select_kind(collects[c]);
        const Dsv41SelectRange &r = ranges[c];
        const uint32_t above_at = r.above_at, edge_at = r.edge_at, edge = r.edge;
        needs[c] = edge < TT_DSV41_SELECT_BUCKETS ? r.need : 0u;
        noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
        while (!noc_writes_sent(NOC1_BASE, DSV41_SELECT_ID)) {
        }
        const uint32_t positions = staging + 4u * (above_at % 4u),
                       edges = staging + 4u * kind.positions + 16u + 8u * (edge_at % 2u);
        const uint32_t *e = (const uint32_t *)collects[c].survivors_addr;
        uint32_t above = 0, ties = 0;
        const auto take = [&](uint32_t position, uint32_t key) {
            const uint32_t b = (key - r.lo) >> r.shift;
            if (key < r.lo || b < edge) {
                return;
            }
            if (b > edge) {
                if (kind.positions) {
                    PHYS_WR32(positions + 4u * above, position);
                }
                ++above;
                return;
            }
            if (ties < kind.edge) {
                PHYS_WR32(edges + 8u * ties, position);
                PHYS_WR32(edges + 8u * ties + 4u, key);
            }
            ++ties;
        };
        for (uint32_t i = 0; i < counts[c]; i += 2u) {
            const uint32_t p0 = e[2u * i], k0 = e[2u * i + 1u], p1 = e[2u * i + 2u], k1 = e[2u * i + 3u];
            take(p0, k0);
            take(p1, k1);
        }
        if (edge_at + ties > kind.edge) {
            dsv41_select_over(TT_DSV41_SELECT_ROOM_EDGE, c, shard, job.nonce, edge_at + ties, kind.edge);
            ties = edge_at < kind.edge ? kind.edge - edge_at : 0u;
        }
        const uint32_t owner = collects[c].selector, result = collects[c].selector_addr;
        if (above && kind.positions) {
            settle(positions + 4u * above - 4u);
            noc_write_ordered(NOC1_BASE, local, owner, result + 4u * above_at, positions, 4u * above, DSV41_SELECT_ID);
        }
        if (ties) {
            settle(edges + 8u * ties - 4u);
            noc_write_ordered(NOC1_BASE, local, owner, result + 4u * kind.positions + 8u * edge_at, edges, 8u * ties,
                              DSV41_SELECT_ID);
        }
        PHYS_WR32(collects[c].tau_addr + 16u * TT_DSV41_BLOCK_CHIPS + 12u, wall_clock());
        dsv41_select_line(job.staged_addr + 16u * c, job.nonce, above, ties, 0u, owner,
                          dsv41_select_lines(kind, result) + 16u * shard, local);
    }
}

static TtDsv41Survivor dsv41_select_nth(uint32_t at, uint32_t n, uint32_t k) {
    volatile uint32_t *e = (volatile uint32_t *)at;
    const auto swap = [&](uint32_t a, uint32_t b) {
        const uint32_t p = e[2u * a], q = e[2u * a + 1u];
        e[2u * a] = e[2u * b];
        e[2u * a + 1u] = e[2u * b + 1u];
        e[2u * b] = p;
        e[2u * b + 1u] = q;
    };
    uint32_t lo = 0, hi = n;
    while (hi - lo > 1u) {
        swap(lo + (hi - lo) / 2u, hi - 1u);
        const uint32_t pivot_position = e[2u * (hi - 1u)], pivot_key = e[2u * (hi - 1u) + 1u];
        uint32_t store = lo;
        for (uint32_t i = lo; i + 1u < hi; ++i) {
            if (dsv41_select_before(e[2u * i], e[2u * i + 1u], pivot_position, pivot_key)) {
                swap(i, store++);
            }
        }
        swap(store, hi - 1u);
        if (store == k) {
            break;
        }
        if (k < store) {
            hi = store;
        } else {
            lo = store + 1u;
        }
    }
    return {e[2u * k], e[2u * k + 1u]};
}

// TRISC0: a block row's owner: the edge's need-th entry (of `ties`, at `result`) as the row's threshold, written to
// each shard's threshold line, staged at `staged`.
static void dsv41_select_threshold(const volatile TtDsv41ScanCollect &collect, uint32_t result, uint32_t ties,
                                   uint32_t need, uint32_t nonce, uint32_t staged, uint32_t local) {
    if (need == 0u) {
        dsv41_select_over(TT_DSV41_SELECT_ROOM_THRESHOLD, collect.row, collect.shard, nonce, need, ties);
        return;
    }
    const TtDsv41Survivor t = dsv41_select_nth(result, ties, need - 1u);
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_SELECT_ID)) {
    }
    dsv41_select_stage_line(staged, nonce, t.key, t.position, 0u);
    const volatile TtDsv41SelectPeer *peers = (const volatile TtDsv41SelectPeer *)collect.peers_addr;
    const uint32_t line = dsv41_select_threshold_line(collect) - collect.tau_addr;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        noc_write(NOC1_BASE, local, peers[p].collector, peers[p].exchange_addr + line, staged, 16u, DSV41_SELECT_ID,
                  true);
    }
}

// TRISC0: each row it owns (shard 0's collects with peers), once every shard's line has landed: an entry collect's
// edge entries ordered in local memory (the first `need` of them exactly), those positions after the shards'; a block
// collect's threshold (dsv41_select_threshold); then {nonce, the wall clock}.
static void dsv41_select_finish(const volatile TtDsv41ScanJob &job, uint32_t kind, const uint32_t *needs,
                                uint32_t local) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    uint32_t mask = 0;
    for (uint32_t c = 0; c < job.collects; ++c) {
        mask |= uint32_t(collects[c].peers_addr != 0u && collects[c].shard == 0u) << c;
    }
    mask &= dsv41_select_kind_mask(job, kind);
    const auto lines_of = [&](uint32_t c) {
        return dsv41_select_lines(dsv41_select_kind(collects[c]), collects[c].selector_addr);
    };
    const auto ready = [&](uint32_t c) {
        return dsv41_select_landed(lines_of(c), 16u, TT_DSV41_BLOCK_CHIPS, job.nonce);
    };
    dsv41_select_as_ready(mask, ready, [&](uint32_t c) {
        const uint32_t result = collects[c].selector_addr, lines = lines_of(c);
        uint32_t ties = 0;
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            ties += PHYS_RD32(lines + 16u * p + 8u);
        }
        const uint32_t need = needs[c] < ties ? needs[c] : ties;
        const uint32_t done = lines + 16u * TT_DSV41_BLOCK_CHIPS;
        if (collects[c].blocks) {
            dsv41_select_threshold(collects[c], result, ties, need, job.nonce, job.staged_addr + 16u * c, local);
            PHYS_WR32(done + 4u, wall_clock());
            store_settled(done, job.nonce);
            return;
        }
        const uint32_t *from = (const uint32_t *)(result + 4u * TT_DSV41_SELECT_TOP);
        uint32_t position[TT_DSV41_SELECT_EDGE], key[TT_DSV41_SELECT_EDGE];
        for (uint32_t i = 0; i < ties; ++i) {
            uint32_t j = i < need ? i : need;
            const uint32_t p = from[2u * i], k = from[2u * i + 1u];
            for (; j > 0u && dsv41_select_before(p, k, position[j - 1u], key[j - 1u]); --j) {
                if (j < need) {
                    position[j] = position[j - 1u];
                    key[j] = key[j - 1u];
                }
            }
            if (j < need) {
                position[j] = p;
                key[j] = k;
            }
        }
        for (uint32_t i = 0; i < need; ++i) {
            PHYS_WR32(result + 4u * (TT_DSV41_SELECT_TOP - need + i), position[i]);
        }
        PHYS_WR32(done + 4u, wall_clock());
        store_settled(done, job.nonce);
    });
}

// TRISC0: the emit runs staged for collects `first` to `c` handed to BRISC (`first | c << 16` in its mailbox,
// dsv41_select_send_emitted), and its answer awaited: they have left, and the area is staged again from its start.
// Decode's alone: the prefill images' members have no room for it, and their runs past the area fail by name. With
// it, what a scanner stages of its runs at a time: its job's emit_bytes, the area whole in a prefill image.
#if defined(TT_FW_PREFILL)
static bool dsv41_select_emit_hand(uint32_t &, uint32_t, uint32_t &) {
    return false;
}
static uint32_t dsv41_select_emit_room(const volatile TtDsv41ScanJob &) {
    return TT_DSV41_SWAP_EMIT_BYTES;
}
#else
static uint32_t dsv41_select_emit_room(const volatile TtDsv41ScanJob &job) {
    return job.emit_bytes;
}
static bool dsv41_select_emit_hand(uint32_t &first, uint32_t c, uint32_t &emitted) {
    mailbox_push(MAILBOX_BRISC, first | c << 16);
    while (!mailbox_ready(MAILBOX_BRISC)) {
    }
    (void)mailbox_pop(MAILBOX_BRISC);
    first = c;
    emitted = 0u;
    return true;
}
#endif

// Whether this image takes a row's edge in the swap's last bucket, the keys over the ceiling (dsv41_select_swap_lo).
// Decode's alone: the prefill images' members have no room for it, and their row with its edge there fails by name.
#if defined(TT_FW_PREFILL)
constexpr bool dsv41_swap_last_edge = false;
#else
constexpr bool dsv41_swap_last_edge = true;
#endif
// The bits a row's edge bucket's keys span from `lo` on.
constexpr uint32_t dsv41_select_edge_span(uint32_t lo, uint32_t tau, uint32_t ceiling) {
    const uint32_t shift = dsv41_select_swap_shift(tau, ceiling);
    return dsv41_swap_last_edge ? dsv41_select_swap_span(lo, ceiling, shift) : shift;
}

// TRISC0: each collect's row edge over the places' swap lines (dsv41_select_edge) and its offsets in the
// places' order; then one pass over its `counts` survivors (from its row's tau, `taus`, its buckets over [tau,
// ceiling] of `ceilings`) emits its positions above the edge and its edge entries: a home collect's to its result with
// its line, another's staged as its emit run (packed after the job's collects' swap areas in collect order), its line
// at the head, for BRISC. Its edge bucket's least key to `edge_lo`. A run that does not fit behind the runs staged
// waits for them to leave (dsv41_select_emit_hand). Returns the first collect still staged.
static uint32_t dsv41_select_swap_emit(const volatile TtDsv41ScanJob &job, const uint32_t *counts, const uint32_t *taus,
                                       const uint32_t *ceilings, uint32_t *edge_lo) {
    // A run alone fits the area: a region's entries, each a position or an edge entry.
    static_assert(dsv41_emit_run_most(TT_DSV41_SELECT_SHARD_SURVIVORS) <= TT_DSV41_SWAP_EMIT_BYTES);
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    const uint32_t room = dsv41_select_emit_room(job);
    uint32_t emitted = 0, first = 0;
    for (uint32_t c = 0; c < job.collects; ++c) {
        const uint32_t shard = collects[c].shard;
        const uint32_t *histograms[TT_DSV41_BLOCK_CHIPS];
        uint32_t entries = 0;
        for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
            histograms[q] = (const uint32_t *)(dsv41_select_swap_copy(job, c, q) + 16u);
            entries += PHYS_RD32(dsv41_select_swap_copy(job, c, q));
        }
        uint32_t need = 0;
        const uint32_t edge =
            dsv41_select_edge(histograms, TT_DSV41_SELECT_SWAP_BUCKETS, entries, TT_DSV41_SELECT_TOP, &need);
        if (edge >= TT_DSV41_SELECT_SWAP_BUCKETS) {
            dsv41_select_short(TT_DSV41_SELECT_SHORT_SWAP, collects[c].row, shard, job.nonce, entries,
                               TT_DSV41_SELECT_TOP);
            return first;
        }
        uint32_t above_at = 0, edge_at = 0, above = 0, ties = 0, held_all = 0;
        for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
            const uint32_t below = dsv41_select_below(histograms[q], edge),
                           held = ((const uint16_t *)histograms[q])[edge],
                           over = PHYS_RD32(dsv41_select_swap_copy(job, c, q)) - below - held;
            above_at += q < shard ? over : 0u;
            edge_at += q < shard ? held : 0u;
            above = q == shard ? over : above;
            ties = q == shard ? held : ties;
            held_all += held;
        }
        if (held_all > TT_DSV41_SELECT_HOME_EDGE) {
            ep32_fail(TT_EP32_ERROR_SELECT_HOME_EDGE);
            return first;
        }
        const bool home = collects[c].home_addr != 0u;
        const uint32_t bytes = home ? 0u : dsv41_emit_run_bytes(above_at, above, edge_at, ties);
        if (emitted + bytes > room && !dsv41_select_emit_hand(first, c, emitted)) {
            dsv41_select_over(TT_DSV41_SELECT_ROOM_EMIT, c, shard, job.nonce, emitted + bytes, room);
            return first;
        }
        const uint32_t run = dsv41_select_swap_copy(job, job.collects, 0u) + emitted,
                       result = collects[c].selector_addr;
        emitted += bytes;
        const uint32_t positions = home ? result + 4u * above_at : run + 16u + 4u * (above_at % 4u),
                       edges = home ? result + TT_DSV41_SELECT_HOME_EDGES_AT + 8u * edge_at
                                    : run + dsv41_emit_edges_at(above_at, above) + 8u * (edge_at % 2u);
        const uint32_t tau = taus[c], ceiling = ceilings[c], shift = dsv41_select_swap_shift(tau, ceiling);
        edge_lo[c] = dsv41_swap_last_edge ? dsv41_select_swap_lo(edge, tau, ceiling, shift) : tau + (edge << shift);
        uint32_t m = 0, t = 0;
        dsv41_select_each((const uint32_t *)collects[c].survivors_addr, counts[c], edge_lo[c],
                          [&](uint32_t position, uint32_t key) {
                              if (dsv41_select_swap_bucket(key, tau, ceiling, shift) > edge) {
                                  PHYS_WR32(positions + 4u * (m < above ? m : 0u), position);
                                  ++m;
                                  return;
                              }
                              PHYS_WR32(edges + 8u * (t < ties ? t : 0u), position);
                              PHYS_WR32(edges + 8u * (t < ties ? t : 0u) + 4u, key);
                              ++t;
                          });
        if (m != above || t != ties) {
            dsv41_select_short(TT_DSV41_SELECT_SHORT_REGION, collects[c].row, shard, job.nonce, m << 16 | t,
                               above << 16 | ties);
            return first;
        }
        dsv41_select_stage_line(home ? result + TT_DSV41_SELECT_HOME_LINES_AT + 16u * shard : run, job.nonce,
                                above_at | above << 16, edge_at | ties << 16, collects[c].row);
    }
    return first;
}

// TRISC0: the `need` best (dsv41_select_before) of `ties` edge entries at `edges`, their keys in [lo, lo + (1
// << shift)), every key from lo on at a shift of 32: histogram rounds (each the edge bucket alone, 8 bits finer) until
// the edge bucket holds at most TT_DSV41_SELECT_EDGE entries; one pass then takes the positions above it to `result`
// and stashes its entries, which are ordered to take the rest after them. An edge bucket of one key with more entries
// than the stash takes the key's lowest positions by rounds over the position's bytes. The last taken key to `key` and
// its entries taken to `taken`. Returns whether it took them. Inlined, so that its histogram and stash share TRISC0's 4
// KiB stack with dsv41_scan_select_main's frame.
[[gnu::always_inline]] static inline bool dsv41_select_edge_top(uint32_t edges, uint32_t ties, uint32_t need,
                                                                uint32_t lo, uint32_t shift, uint32_t result,
                                                                uint32_t &key, uint32_t &taken, uint32_t row,
                                                                uint32_t nonce) {
    constexpr uint32_t buckets = TT_DSV41_SELECT_BUCKETS, most = TT_DSV41_SELECT_EDGE;
    const uint32_t *e = (const uint32_t *)edges;
    uint32_t span = shift, s = shift > 8u ? shift - 8u : 0u, above = 0, edge = 0, held = 0;
    for (;;) {
        uint16_t histogram[buckets];
        for (uint32_t b = 0; b < buckets; ++b) {
            histogram[b] = 0u;
        }
        dsv41_select_each(e, ties, lo, [&](uint32_t, uint32_t k) {
            if ((dsv41_swap_last_edge && span == 32u) || (k - lo) >> span == 0u) {
                ++histogram[(k - lo) >> s];
            }
        });
        for (edge = buckets; edge-- > 0u && above + histogram[edge] < need;) {
            above += histogram[edge];
        }
        if (edge >= buckets) {
            dsv41_select_short(TT_DSV41_SELECT_SHORT_TIES, row, 0u, nonce, above, need);
            return false;
        }
        held = histogram[edge];
        if (held <= most || s == 0u) {
            break;
        }
        lo += edge << s;
        span = s;
        s = s > 8u ? s - 8u : 0u;
    }
    const uint32_t from = lo + (edge << s);
    uint32_t m = 0, t = 0;
    if (held > most) {
        // More entries than the stash share the edge's key (s is 0), as a context that repeats itself gives: the row
        // takes the key's lowest positions, and the last of them is found a byte of the position at a time. Decode's
        // alone: the prefill images' members have no room for it.
#if defined(TT_FW_PREFILL)
        ep32_fail(TT_EP32_ERROR_SELECT_HOME_EDGE);
        return false;
#else
        const uint32_t want = need - above;
        uint32_t last = 0, before = 0;
        for (uint32_t byte = 4u; byte-- > 0u;) {
            uint16_t histogram[buckets];
            for (uint32_t b = 0; b < buckets; ++b) {
                histogram[b] = 0u;
            }
            dsv41_select_each(e, ties, from, [&](uint32_t position, uint32_t k) {
                if (k == from && ((position ^ last) >> 8u * byte) >> 8 == 0u) {
                    ++histogram[position >> 8u * byte & 0xFFu];
                }
            });
            uint32_t b = 0;
            for (; b + 1u < buckets && before + histogram[b] < want; ++b) {
                before += histogram[b];
            }
            last |= b << 8u * byte;
        }
        dsv41_select_each(e, ties, from, [&](uint32_t position, uint32_t k) {
            if (k != from) {
                PHYS_WR32(result + 4u * (m < above ? m : 0u), position);
                ++m;
            } else if (position <= last) {
                PHYS_WR32(result + 4u * (above + (t < want ? t : 0u)), position);
                ++t;
            }
        });
        if (m != above || t != want) {
            dsv41_select_short(TT_DSV41_SELECT_SHORT_STASH, row, 0u, nonce, m << 16 | t, above << 16 | want);
            return false;
        }
        key = from;
        taken = want;
        return true;
#endif
    }
    TtDsv41Survivor stash[most];
    dsv41_select_each(e, ties, from, [&](uint32_t position, uint32_t k) {
        if ((k - from) >> s != 0u) {
            PHYS_WR32(result + 4u * (m < above ? m : 0u), position);
            ++m;
        } else if (t < most) {
            stash[t++] = {position, k};
        }
    });
    if (m != above || t != held) {
        dsv41_select_short(TT_DSV41_SELECT_SHORT_STASH, row, 0u, nonce, m << 16 | t, above << 16 | held);
        return false;
    }
    for (uint32_t i = 1; i < t; ++i) {
        for (uint32_t j = i;
             j > 0u && dsv41_select_before(stash[j].position, stash[j].key, stash[j - 1u].position, stash[j - 1u].key);
             --j) {
            const TtDsv41Survivor x = stash[j];
            stash[j] = stash[j - 1u];
            stash[j - 1u] = x;
        }
    }
    key = stash[need - above - 1u].key;
    taken = 0u;
    for (uint32_t i = 0; i < need - above; ++i) {
        PHYS_WR32(result + 4u * (above + i), stash[i].position);
        taken += stash[i].key == key ? 1u : 0u;
    }
    return true;
}

#if defined(TT_FW_PAIRS) || defined(TT_LAB_ORDER_TOP)
// All shard writes and edge selection are complete. Reuse only the retired
// edge records. Never touch the publish line, unit flags or shard mailboxes.
// Three stable base-128 passes cover every legal position including padding.
static void dsv41_order_top(volatile uint32_t *top, volatile uint32_t *work) {
    constexpr uint32_t n = TT_DSV41_SELECT_TOP, bins = 128u;
    static_assert(TT_DSV41_ROPE_POSITIONS <= (1u << 21));
    static_assert(4u * (n + bins) <= TT_DSV41_SELECT_HOME_LINES_AT - TT_DSV41_SELECT_HOME_EDGES_AT);
    volatile uint32_t *counts = work + n;
    for (uint32_t shift = 0; shift < 21u; shift += 7u) {
        volatile uint32_t *src = shift == 7u ? work : top;
        volatile uint32_t *dst = shift == 7u ? top : work;
        for (uint32_t b = 0; b < bins; ++b) {
            counts[b] = 0u;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t b = (src[i] >> shift) & (bins - 1u);
            counts[b] = counts[b] + 1u;
        }
        uint32_t next = 0;
        for (uint32_t b = 0; b < bins; ++b) {
            const uint32_t size = counts[b];
            counts[b] = next;
            next += size;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pos = src[i], b = (pos >> shift) & (bins - 1u), at = counts[b];
            counts[b] = at + 1u;
            dst[at] = pos;
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        top[i] = work[i];
    }
}
#endif

// TRISC0: each home collect, once every place's line holds the nonce (then the wall clock at times + 24): the
// row's edge's need (the top less the places' positions above it) of the places' edge entries (dsv41_select_edge_top,
// the edge bucket from `edge_lo` over its row's buckets of `taus` and `ceilings`) after their positions, its line
// {nonce, the edge key, its entries taken, 0}, and its units' slices (then the wall clock at times + 28).
[[gnu::always_inline]] static inline void dsv41_select_home_finish(const volatile TtDsv41ScanJob &job,
                                                                   const uint32_t *taus, const uint32_t *ceilings,
                                                                   const uint32_t *edge_lo, uint32_t local) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    for (uint32_t c = 0; c < job.collects; ++c) {
        for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS && collects[c].home_addr; ++q) {
#if defined(TT_FW_PREFILL)
            while (poll_word(collects[c].selector_addr + TT_DSV41_SELECT_HOME_LINES_AT + 16u * q) != job.nonce) {
            }
#else
            dsv41_select_wait(
                [&] {
                    return poll_word(collects[c].selector_addr + TT_DSV41_SELECT_HOME_LINES_AT + 16u * q) != job.nonce;
                },
                [&] {
                    return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_HOME, collects[c].row, q, job.nonce,
                                           collects[c].selector_addr + TT_DSV41_SELECT_HOME_LINES_AT + 16u * q};
                });
#endif
        }
    }
    PHYS_WR32(job.times_addr + 24u, wall_clock());
    for (uint32_t c = 0; c < job.collects; ++c) {
        if (!collects[c].home_addr) {
            continue;
        }
        const uint32_t result = collects[c].selector_addr, lines = result + TT_DSV41_SELECT_HOME_LINES_AT;
        uint32_t above = 0, ties = 0, key = 0, taken = 0;
        for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
            above += PHYS_RD32(lines + 16u * q + 4u) >> 16;
            ties += PHYS_RD32(lines + 16u * q + 8u) >> 16;
        }
        bool took = above < TT_DSV41_SELECT_TOP && TT_DSV41_SELECT_TOP - above <= ties;
        if (!took) {
            dsv41_select_short(TT_DSV41_SELECT_SHORT_HOME, collects[c].row, collects[c].shard, job.nonce,
                               above << 16 | ties, TT_DSV41_SELECT_TOP);
        } else {
            took = dsv41_select_edge_top(result + TT_DSV41_SELECT_HOME_EDGES_AT, ties, TT_DSV41_SELECT_TOP - above,
                                         edge_lo[c], dsv41_select_edge_span(edge_lo[c], taus[c], ceilings[c]),
                                         result + 4u * above, key, taken, collects[c].row, job.nonce);
        }
        if (took) {
#if defined(TT_FW_PAIRS) || defined(TT_LAB_ORDER_TOP)
            dsv41_order_top((volatile uint32_t *)result,
                            (volatile uint32_t *)(result + TT_DSV41_SELECT_HOME_EDGES_AT));
#endif
            dsv41_select_stage_line(result + 4u * TT_DSV41_SELECT_TOP, job.nonce, key, taken, 0u);
        }
        if (collects[c].units[0]) {
            dsv41_select_home_units(collects[c], took, job.nonce, local);
        }
    }
    PHYS_WR32(job.times_addr + 28u, wall_clock());
}

// TRISC0: the select from the taus on (TT_DSV41_SELECT_THROUGH_TOP): the taus to the sources, its own survivors and
// the collects' to their selectors, the top.
static void dsv41_select_top(const volatile TtDsv41ScanJob &job, const uint32_t *taus, uint32_t *bounds,
                             uint32_t local) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    for (uint32_t c = 0; c < job.collects; ++c) {
        if (collects[c].blocks) {
            bounds[c] = bounds[collects[c].twin];
        }
    }
    dsv41_select_tell(job, taus, local);
    // The entry select first (on layer 20's own path), then the block select (for the Reindex layers).
    uint32_t survivors[TT_DSV41_SELECT_COLLECTS], needs[TT_DSV41_SELECT_COLLECTS];
    Dsv41SelectRange ranges[TT_DSV41_SELECT_COLLECTS];
    for (uint32_t kind = 0; kind <= job.block_select; ++kind) {
        dsv41_select_survive(job, kind, local);
        dsv41_select_collect(job, kind, taus, bounds, local, survivors, ranges);
        if (kind == 0u) {
            PHYS_WR32(job.times_addr + 8u, wall_clock());
        }
        dsv41_select_edges(job, kind, survivors, local, ranges);
        dsv41_select_emit(job, kind, ranges, survivors, local, needs);
        dsv41_select_finish(job, kind, needs, local);
    }
}

// TRISC0: the spill's k-th group, g of `seg`, its staged faces to its spill area and, as they leave, its tops to L1
// (the stage's line store orders them before any reader's cue), its stage freed once the faces have left L1 (out of
// line, as dsv41_select_spill_read).
template<uint32_t K>
[[gnu::noinline]] static void dsv41_select_spill(const volatile TtDsv41ScanJob &job,
                                                 const volatile TtDsv41ScanSegment &seg, uint32_t g, uint32_t k,
                                                 uint32_t local) {
    const uint32_t stage = job.spill_stage_addr + k % job.spill_stages * dsv41_scan_slot_bytes(K, job.blocks);
    noc_write(NOC1_BASE, local, job.spill_coord, seg.spill_addr + (g - seg.held) * dsv41_scan_faces_bytes(K), stage,
              dsv41_scan_faces_bytes(K), DSV41_SELECT_SPILL_ID, true);
    dsv41_select_tops<K>(stage, dsv41_scan_tops_at(K, seg.scores_addr, seg.held, g, job.blocks), job.blocks);
    // An entries segment's faces go to their collectors from the stage too (dsv41_select_forward), under the select's
    // transaction.
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_SELECT_SPILL_ID) || !noc_writes_sent(NOC1_BASE, DSV41_SELECT_ID)) {
    }
    store_settled(job.spill_line_addr, k + 1u);
}

// TRISC0: the last pass's groups forwarded in the instance of the job's kept rows, the collects' keys taken in
// meanwhile (`tops`, `counts`); its cycles forwarding and polling to `cycles`.
template<uint32_t K>
[[gnu::noinline]] static void dsv41_select_forwards(const volatile TtDsv41ScanJob &job, Dsv41SelectSources &src,
                                                    uint32_t (*tops)[TT_DSV41_SELECT_CHIP_MAXIMA], uint32_t *counts,
                                                    uint32_t local, uint32_t *cycles) {
    const volatile TtDsv41ScanSegment *segments = (const volatile TtDsv41ScanSegment *)job.segments_addr;
    const volatile TtDsv41SelectSend *sends = (const volatile TtDsv41SelectSend *)job.sends_addr;
    const uint32_t rows = 2u * job.spans, count = job.segments;
    const uint32_t groups = dsv41_scan_run_groups(job);
    uint32_t packed = groups - groups / job.passes, staged = job.staged_addr + TT_DSV41_SELECT_LINES;
    uint32_t polled = wall_clock(), forwarding = 0, polling = 0, spilled = 0;
    for (uint32_t s = 0; s < count; ++s) {
        const uint32_t n = segments[s].groups, slot = dsv41_select_slot_bytes(segments[s].key_kind, job.block_select);
        Dsv41SelectSends to;
        for (uint32_t r = 0; r < rows; ++r) {
            to.collector[r] = sends[s * rows + r].collector;
            to.slots_addr[r] = sends[s * rows + r].slots_addr;
            to.count_addr[r] = sends[s * rows + r].count_addr;
        }
        dsv41_select_ready(to, rows, job.ready_addr, job.nonce, job.staged_addr + 16u * rows, local);
        for (uint32_t g = 0; g < n; ++g) {
            ++packed;
            while (poll_word(job.slots_addr) < packed) {
                if (src.left && wall_clock() - polled >= DSV41_SELECT_POLL_CYCLES) {
                    const uint32_t at = wall_clock();
                    dsv41_select_poll(src, tops, counts);
                    polled = wall_clock();
                    polling += polled - at;
                }
            }
            const uint32_t forward_at = wall_clock();
            // A spilled group's slot is in its stage.
            const bool held = g < segments[s].held;
            const uint32_t scores =
                held ? dsv41_scan_slot_at(K, segments[s].scores_addr, g, job.blocks)
                     : job.spill_stage_addr + spilled % job.spill_stages * dsv41_scan_slot_bytes(K, job.blocks);
            if (segments[s].mask_addr && g + ((const volatile TtDsv41ScanMask *)segments[s].mask_addr)->groups >= n) {
                dsv41_select_mask<K>(segments[s], g, rows, scores, job.blocks);
            }
            uint32_t keys[2u * TT_DSV41_SCAN_SPANS][TT_DSV41_SELECT_SLOT_KEYS];
            dsv41_select_chunk_keys<K>(scores, TT_DSV41_SCAN_TOP_ROW, rows, keys, 0u);
            if (segments[s].key_kind == TT_DSV41_SELECT_KEYS_SECONDS) {
                dsv41_select_chunk_keys<K>(scores, TT_DSV41_SCAN_SECOND_ROW, rows, keys, 2u);
            }
            if (job.block_select) {
                dsv41_select_floor_keys<K>(scores, rows, keys, slot / 8u - 2u);
            }
            const uint32_t entries = segments[s].key_kind == TT_DSV41_SELECT_KEYS_ENTRIES ? scores : 0u;
            dsv41_select_forward<K>(to, rows, keys, entries, slot, staged, job.staged_addr, g, n, job.nonce, local);
            staged +=
                g % 2u || g + 1u == n ? dsv41_select_staged_bytes(segments[s].key_kind, job.block_select) * rows : 0u;
            if (!held) {
                dsv41_select_spill<K>(job, segments[s], g, spilled++, local);
            }
            forwarding += wall_clock() - forward_at;
        }
    }
    cycles[0] = forwarding;
    cycles[1] = polling;
}

// TRISC0 (its instruction cache holds the loop, NCRISC's does not): on the last pass each group's chunk maxima
// forwarded to the rows' collectors once TRISC2 has packed them, while the keys of its own collects are taken in as
// they land; then the collects' taus and, through the collect, the taus to the sources and its
// collects' survivors, or through the top, the rest (dsv41_select_top).
extern "C" void dsv41_scan_select_main() {
    const volatile TtDsv41ScanJob &job = *(const volatile TtDsv41ScanJob *)mailbox_pop(MAILBOX_BRISC);
    const uint32_t local = noc_local_coord(NOC1_BASE);
    uint32_t tops[TT_DSV41_SELECT_COLLECTS][TT_DSV41_SELECT_CHIP_MAXIMA], counts[TT_DSV41_SELECT_COLLECTS];
    for (uint32_t c = 0; c < job.collects; ++c) {
        counts[c] = 0u;
    }
    Dsv41SelectSources &src = dsv41_scan_select_sources;
    dsv41_select_sources(job, src);
    for (uint32_t w = 0; w < TT_DSV41_SELECT_PAD_BYTES; w += 4u) {
        PHYS_WR32(job.staged_addr + TT_DSV41_SELECT_PAD_AT + w, ~0u);
    }
    settle(job.staged_addr + TT_DSV41_SELECT_PAD_AT + TT_DSV41_SELECT_PAD_BYTES - 4u);
    uint32_t cycles[2];
    dsv41_select_forwards<dsv41_image_rows>(job, src, tops, counts, local, cycles);
    const uint32_t forwarding = cycles[0], polling = cycles[1];
    if (job.spill_stages) {
        noc_wait_done(NOC1_BASE, DSV41_SELECT_SPILL_ID);
        store_settled(job.spill_line_addr + 4u, job.nonce);
    }
    // The select's TRISC0 split: its last key forwarded, its cycles forwarding and polling.
    PHYS_WR32(job.times_addr + 40u, wall_clock());
    PHYS_WR32(job.times_addr + 44u, forwarding);
    const uint32_t tail_at = wall_clock();
    while (src.left) {
        dsv41_select_poll(src, tops, counts);
    }
    PHYS_WR32(job.times_addr + 48u, polling + (wall_clock() - tail_at));
    uint32_t taus[TT_DSV41_SELECT_COLLECTS], bounds[TT_DSV41_SELECT_COLLECTS];
    dsv41_select_shard_taus(job, tops, counts, taus, bounds);
    dsv41_select_taus(job, local, taus, bounds);
    PHYS_WR32(job.times_addr + 4u, wall_clock());
    if (job.through == TT_DSV41_SELECT_THROUGH_COLLECT) {
        uint32_t survivors[TT_DSV41_SELECT_COLLECTS];
        Dsv41SelectRange ranges[TT_DSV41_SELECT_COLLECTS];
        dsv41_select_tell(job, taus, local);
#if defined(TT_FW_PREFILL)
        dsv41_select_survive(job, 0u, local);
        dsv41_select_collect(job, 0u, taus, bounds, local, survivors, ranges);
#else
        dsv41_select_survive_collect(job, taus, bounds, local, survivors, ranges);
#endif
        uint32_t ceilings[TT_DSV41_SELECT_COLLECTS];
        dsv41_select_ceilings(job, bounds, ceilings);
        dsv41_select_swap_out(job, survivors, taus, ceilings, local);
        PHYS_WR32(job.times_addr + 52u, wall_clock());
        dsv41_select_swap_in(job, local);
        uint32_t edge_lo[TT_DSV41_SELECT_COLLECTS];
        const uint32_t staged = dsv41_select_swap_emit(job, survivors, taus, ceilings, edge_lo);
        PHYS_WR32(job.times_addr + 56u, wall_clock());
        mailbox_push(MAILBOX_BRISC, staged | job.collects << 16);
        for (uint32_t i = 0; i < job.segments * 2u * job.spans; ++i) {
#if defined(TT_FW_PREFILL)
            while (poll_word(dsv41_select_row_lines(job, i) + TT_DSV41_SELECT_ROW_PULLED_AT) != job.nonce) {
            }
#else
            dsv41_select_wait(
                [&] { return poll_word(dsv41_select_row_lines(job, i) + TT_DSV41_SELECT_ROW_PULLED_AT) != job.nonce; },
                [&] {
                    return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_PULLED, i, 0u, job.nonce,
                                           dsv41_select_row_lines(job, i) + TT_DSV41_SELECT_ROW_PULLED_AT};
                });
#endif
        }
        dsv41_select_home_finish(job, taus, ceilings, edge_lo, local);
    } else {
        dsv41_select_top(job, taus, bounds, local);
    }
#if defined(TT_FW_PREFILL)
    noc_wait_done(NOC1_BASE, DSV41_SELECT_ID);
#else
    noc_wait_accepted(NOC1_BASE, NOC_WRITE_BUF);
    noc_wait_accepted(NOC1_BASE, NOC_ATOMIC_BUF);
    dsv41_select_wait([&] { return !noc_idle(NOC1_BASE, DSV41_SELECT_ID); },
                      [&] { return Dsv41SelectWait{TT_DSV41_SELECT_WAIT_ACKS, 0u, 0u, job.nonce, 0u}; });
#endif
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_scan_select_start, dsv41_scan_select_main);

// A collect's keys: its sources' slots, contiguous with a kth_addr.
static uint32_t dsv41_select_collect_keys(const volatile TtDsv41ScanCollect &collect, bool blocks) {
    const volatile TtDsv41SelectSource *from = (const volatile TtDsv41SelectSource *)collect.sources_addr;
    uint32_t keys = 0;
    for (uint32_t i = 0; i < collect.sources; ++i) {
        keys += dsv41_select_pairs(from[i].groups) * dsv41_select_slot_bytes(from[i].key_kind, blocks) / 4u;
    }
    return keys;
}

static bool dsv41_scan_job_ok(const volatile TtDsv41ScanJob &job) {
    if (job.passes == 0u || job.spans == 0u || job.spans > TT_DSV41_SCAN_SPANS ||
        dsv41_scan_kept_rows(job.spans) != dsv41_image_rows || job.segments == 0u || job.blocks > 1u ||
        job.block_select > job.blocks || job.d_groups < 2u || job.ring_groups > TT_DSV41_SCAN_RING_GROUPS ||
        job.segments_addr % 16u || job.d_addr % 16u || job.ring_addr % 64u) {
        return false;
    }
    const volatile TtDsv41ScanSegment *segments = (const volatile TtDsv41ScanSegment *)job.segments_addr;
    bool spills = false;
    for (uint32_t i = 0; i < job.segments; ++i) {
        const volatile TtDsv41ScanSegment &s = segments[i];
        if (s.groups == 0u || s.key_kind > TT_DSV41_SELECT_KEYS_ENTRIES ||
            (s.key_kind == TT_DSV41_SELECT_KEYS_ENTRIES && job.block_select) || s.q_addr % 64u || s.w_addr % 16u ||
            s.scores_addr % 16u || s.keys_addr % (job.ring_groups ? 16u : 64u) || s.held > s.groups ||
            (s.held < s.groups && (s.key_kind == TT_DSV41_SELECT_KEYS_ENTRIES || s.spill_addr % 64u)) ||
            (s.mask_addr && (s.mask_addr % 16u || job.block_select || job.staged_addr == 0u))) {
            return false;
        }
        // A host-written mask covers the segment's last one or two groups (the new entries' is the member's).
        const uint32_t masked = s.mask_addr && s.first_group != TT_DSV41_SCAN_NEW_GROUP
                                    ? ((const volatile TtDsv41ScanMask *)s.mask_addr)->groups
                                    : 1u;
        if (masked == 0u || masked > 2u || masked > s.groups) {
            return false;
        }
        if (job.ring_groups && s.first_group == TT_DSV41_SCAN_NEW_GROUP &&
            (i + 1u != job.segments || job.passes != 1u || s.groups != 1u || s.held != 1u || s.mask_addr == 0u ||
             s.keys_addr % 64u)) {
            return false;
        }
        spills = spills || s.held < s.groups;
    }
    // A spill's faces are written by the select's TRISC0 (its last pass's), so a spilling run takes a select; BRISC
    // reads them back into the drained stage ring (DSV41_SPILL_STAGE_SLOTS chunks a stage). Stages without a spill
    // would leave its lines unchecked.
    if (spills != (job.spill_stages != 0u) ||
        (spills && (job.spill_stages < 2u || job.staged_addr == 0u || job.spill_stage_addr % 64u ||
                    job.spill_line_addr == 0u || job.spill_line_addr % 16u))) {
        return false;
    }
    if (job.staged_addr == 0u) {
        return job.collects == 0u;
    }
    if (job.staged_addr % 16u || job.taus_addr % 16u || job.survivors_addr % 16u || job.sends_addr % 16u ||
        job.slots_addr % 16u || job.collects_addr % 16u || job.scratch_addr % 16u || job.ready_addr == 0u ||
        job.ready_addr % 16u || job.lines_flag_addr % 16u || job.lines_ack_addr % 16u ||
        job.collects > TT_DSV41_SELECT_COLLECTS || job.pool_survivors == 0u || job.pool_survivors % 2u ||
        job.region_keep == 0u || job.region_keep % 2u || job.region_keep > TT_DSV41_SELECT_SHARD_SURVIVORS ||
        dsv41_select_emit_room(job) % 16u || dsv41_select_emit_room(job) > TT_DSV41_SWAP_EMIT_BYTES ||
        dsv41_select_emit_room(job) < dsv41_emit_run_most(job.region_keep) || job.row_lines_addr == 0u ||
        job.row_lines_addr % 16u ||
        job.survivors_addr + dsv41_select_pool_bytes(job.pool_survivors) > job.row_lines_addr ||
        (job.through != TT_DSV41_SELECT_THROUGH_COLLECT && job.through != TT_DSV41_SELECT_THROUGH_TOP)) {
        return false;
    }
    if ((job.through == TT_DSV41_SELECT_THROUGH_COLLECT) != (job.swap_addr != 0u) || job.swap_addr % 16u ||
        job.swap_flags_addr % 16u || job.swap_lines_addr % 16u) {
        return false;
    }
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    uint32_t sources = 0;
    for (uint32_t i = 0; i < job.collects; ++i) {
        const volatile TtDsv41SelectSource *from = (const volatile TtDsv41SelectSource *)collects[i].sources_addr;
        sources += collects[i].sources;
        // A chunk collect's exact tau_s reads its sources' scores into the scanner's read area.
        const bool chunks = collects[i].sources && from[0].key_kind != TT_DSV41_SELECT_KEYS_ENTRIES;
        const bool exact = job.kth_addr && chunks;
        if (exact && job.swap_lines_addr == 0u) {
            return false;
        }
        // The swap's ceiling takes a tau_s as exact (dsv41_select_entries_ceiling): a chunk collect's heap's is not.
        if (chunks && !exact && job.swap_addr) {
            return false;
        }
        if (((collects[i].peers_addr || collects[i].lines_addr) &&
             (collects[i].peers_addr % 8u || collects[i].lines_addr % 8u || collects[i].tau_addr % 16u ||
              collects[i].shard >= TT_DSV41_BLOCK_CHIPS)) ||
            collects[i].survivors_addr % 16u || collects[i].selector_addr % 16u || collects[i].out_addr % 16u ||
            collects[i].blocks > job.block_select) {
            return false;
        }
        if (collects[i].blocks &&
            (collects[i].peers_addr == 0u || collects[i].twin >= job.collects || collects[collects[i].twin].blocks)) {
            return false;
        }
        // A collect's units are all named or all absent.
#if TT_DSV41_LOWLAT
        for (uint32_t m = 1; m + 1u < dsv41_job_row_members(); ++m) {
#else
        for (uint32_t m = 1; m + 1u < TT_DSV41_ROW_UNITS; ++m) {
#endif
            if ((collects[i].units[m] != 0u) != (collects[i].units[0] != 0u)) {
                return false;
            }
        }
        uint32_t twins = 0;
        for (uint32_t k = 0; k < job.collects; ++k) {
            twins += collects[k].blocks && collects[k].twin == i;
        }
        if (!collects[i].blocks && twins != job.block_select) {
            return false;
        }
        for (uint32_t k = 0; k < collects[i].sources; ++k) {
            if (from[k].slots_addr % 16u || from[k].count_addr % 16u ||
                from[k].key_kind > TT_DSV41_SELECT_KEYS_ENTRIES || from[k].key_kind != from[0].key_kind) {
                return false;
            }
            const uint32_t slots =
                dsv41_select_pairs(from[k].groups) * dsv41_select_slot_bytes(from[k].key_kind, false);
            if (job.kth_addr && k + 1u < collects[i].sources && from[k + 1u].slots_addr != from[k].slots_addr + slots) {
                return false;
            }
            const bool spills = from[k].held < from[k].groups;
            if (exact && (from[k].scores_addr == 0u || from[k].scores_addr % 16u || from[k].held > from[k].groups ||
                          from[k].row >= 2u * job.spans ||
                          (spills && (from[k].spill_addr % 64u || from[k].spill_channel >= TT_BH_DRAM_CHANNELS ||
                                      from[k].spill_line_addr == 0u || from[k].spill_line_addr % 16u)))) {
                return false;
            }
        }
        // A collect with no keys would never set its ready bit.
        const uint32_t collect_keys = dsv41_select_collect_keys(collects[i], false);
        if (job.kth_addr && (collect_keys == 0u || collect_keys > TT_DSV41_KTH_KEYS)) {
            return false;
        }
    }
    if (job.kth_addr && (job.block_select || job.kth_addr % 16u)) {
        return false;
    }
    return sources <= TT_DSV41_SELECT_SOURCES;
}

// TRISC1's k-th (kth_math, its math server running) of `count` keys at keys_addr (`order`: order keys, else FP32 bits)
// to `bits` bits, issued.
static void dsv41_kth(uint32_t keys_addr, uint32_t count, uint32_t k, uint32_t bits, bool order) {
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, keys_addr);
    unpack_f32_to_dst_blocks(0u, (count + 63u) / 64u, 0u);
    wait_tensix(WAIT_UNPACK0);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_KTH);
    PHYS_WR32(PC_BUF(1u), k);
    PHYS_WR32(PC_BUF(1u), count);
    PHYS_WR32(PC_BUF(1u), bits);
    PHYS_WR32(PC_BUF(1u), order ? 1u : 0u);
}

// A scanner's read area for its chunk collects' exact tau_s (dsv41.h): a home's result where it holds one, else its
// swap copies and emit runs.
struct Dsv41SelectReadArea {
    uint32_t addr;
    uint32_t cells;
};

static Dsv41SelectReadArea dsv41_select_read_area(const volatile TtDsv41ScanJob &job) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    for (uint32_t c = 0; c < job.collects; ++c) {
        if (collects[c].home_addr) {
            return {dsv41_select_read_addr(collects[c].selector_addr), dsv41_select_read_cells(job.collects, true)};
        }
    }
    return {dsv41_select_read_addr(job.swap_lines_addr), dsv41_select_read_cells(job.collects, false)};
}

// BRISC's reserved read initiator on NoC 0 (DSV41_SPILL_READ_ID, as its filter's) for reads of a face's row, reserved
// again as its reads' source changes; its reads in flight, under a transaction's 8-bit count (noc_idle).
#define DSV41_SELECT_READS_FLYING 128u
#define DSV41_SELECT_FACE_BYTES (TT_MVMUL_TILE_DIM * 4u)
struct Dsv41SelectReads {
    uint32_t local;
    uint32_t target;
    uint32_t flying;
};

static void dsv41_select_reads_from(Dsv41SelectReads &reads, uint32_t coord) {
    if (reads.target != coord) {
        noc_reserve_reads_of(NOC0_BASE, NOC_READ_BUF, reads.local, coord, DSV41_SPILL_READ_ID, DSV41_SELECT_FACE_BYTES);
        reads.target = coord;
    }
}

static void dsv41_select_reads_land(Dsv41SelectReads &reads) {
    noc_wait_reads(NOC0_BASE, DSV41_SPILL_READ_ID);
    reads.flying = 0u;
}

// BRISC: once source `s`'s spilled faces are in DRAM: its spill line, read to the 16 B line `stage`, shows the nonce (a
// source's count line can precede its last group's spill write).
static void dsv41_select_await_spilled(const volatile TtDsv41SelectSource &s, uint32_t nonce, uint32_t stage,
                                       Dsv41SelectReads &reads) {
    do {
        noc_read(NOC0_BASE, reads.local, s.source, s.spill_line_addr, stage, 16u, DSV41_SPILL_READ_ID);
        dsv41_select_reads_land(reads);
    } while (poll_word(stage + 4u) != nonce);
    reads.target = 0u;
}

// A source's rows of scores as BRISC reads them, loaded once a source: its segment row in group 0's slot and in its
// spill area's first group, a held slot's bytes, the source and the scanner's endpoint of its spill channel.
struct Dsv41SelectRows {
    uint32_t held, slot, held_at, spill_at, source, endpoint;
};

template<uint32_t K>
static Dsv41SelectRows dsv41_select_rows(const volatile TtDsv41ScanJob &job, const volatile TtDsv41SelectSource &s) {
    const uint32_t row = dsv41_scan_slot_row(K, s.row);
    return {s.held,
            dsv41_scan_slot_bytes(K, job.blocks),
            s.scores_addr + row,
            s.spill_addr + row,
            s.source,
            job.coord[s.spill_channel]};
}

// BRISC: a source's group g's chunk `chunk`'s row of scores (its two faces') read into the cell at `to`: from the
// source's slot of a held group, else from its spill area through the scanner's endpoint of that channel.
template<uint32_t K>
static void dsv41_select_read_row(const Dsv41SelectRows &rows, uint32_t g, uint32_t chunk, uint32_t to,
                                  Dsv41SelectReads &reads) {
    const bool held = g < rows.held;
    const uint32_t src =
        (held ? rows.held_at + g * rows.slot : rows.spill_at + (g - rows.held) * dsv41_scan_faces_bytes(K)) +
        dsv41_scan_slot_row(K, 2u * chunk * 8u);
    if (reads.flying == DSV41_SELECT_READS_FLYING) {
        dsv41_select_reads_land(reads);
    }
    dsv41_select_reads_from(reads, held ? rows.source : rows.endpoint);
    noc_read_next(NOC0_BASE, NOC_READ_BUF, src, to);
    noc_read_next(NOC0_BASE, NOC_READ_BUF, src + dsv41_scan_block_bytes(K), to + DSV41_SELECT_FACE_BYTES);
    reads.flying += 2u;
}

// Whether this image's exact tau_s counts its collect's tied chunks' keys (dsv41_select_chunk_ties), or gives the
// tau_s's key for each of TT_DSV41_SELECT_CHIP_MAXIMA its rows and lone keys are short of, whatever the ties (a
// prefill image's, dsv41.h).
#if defined(TT_FW_PREFILL)
constexpr bool dsv41_exact_counts_ties = false;
#else
constexpr bool dsv41_exact_counts_ties = true;
#endif

// BRISC: a chunk collect's exact tau_s (dsv41.h) from its chunk keys' `tau`: its sources' chunk rows by
// dsv41_select_chunk_gives, a row of scores read into a cell of the read area (a spilled group's once its source's
// spill writes are acknowledged), a lone key written as its FP32 bits into a cell of such keys, the last one's rest the
// least (a prefill image's: the tau_s's key, behind those its ties stand for); then the SFPU's k-th of the cells as the
// entries kind's, staged at `out`. Returns it, 0 for fewer keys than it takes; more cells than the area's fail. Its
// cycles reading and on the SFPU are added to `cycles`.
template<uint32_t K>
[[gnu::noinline]] static uint32_t
dsv41_select_exact(const volatile TtDsv41ScanJob &job, const volatile TtDsv41ScanCollect &collect,
                   const Dsv41SelectReadArea &area, uint32_t tau, uint32_t out, uint32_t *cycles) {
    constexpr uint32_t cell_keys = TT_DSV41_INDEX_CHUNK_KEYS;
    const volatile TtDsv41SelectSource *from = (const volatile TtDsv41SelectSource *)collect.sources_addr;
    const uint32_t begin = wall_clock();
    Dsv41SelectReads reads{noc_local_coord(NOC0_BASE), 0u, 0u};
    uint32_t cells = 0, lone = 0, lone_at = 0, tied = 0;
    const auto cell = [&]() {
        const uint32_t addr = cells < area.cells ? area.addr + cells * TT_DSV41_SELECT_READ_CELL_BYTES : 0u;
        ++cells;
        return addr;
    };
    const auto lone_key = [&](uint32_t bits) {
        if (lone % cell_keys == 0u) {
            lone_at = cell();
        }
        if (lone_at) {
            PHYS_WR32(lone_at + 4u * (lone % cell_keys), bits);
        }
        ++lone;
    };
    // The sources' slots land behind the data cache.
    FENCE();
    for (uint32_t j = 0; j < collect.sources; ++j) {
        const volatile TtDsv41SelectSource &s = from[j];
        const Dsv41SelectRows rows = dsv41_select_rows<K>(job, s);
        const bool seconds = s.key_kind == TT_DSV41_SELECT_KEYS_SECONDS;
        const uint32_t pairs = dsv41_select_pairs(s.groups), slot = dsv41_select_slot_bytes(s.key_kind, false);
        bool spilled = false;
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            const volatile uint32_t *keys = (const volatile uint32_t *)(s.slots_addr + slot * pair);
            const uint32_t k0 = keys[0], k1 = keys[1], k2 = keys[2], k3 = keys[3];
            const uint32_t m01 = k0 > k1 ? k0 : k1, m23 = k2 > k3 ? k2 : k3;
            if ((m01 > m23 ? m01 : m23) < tau) {
                continue;
            }
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t second = seconds ? keys[4u + q] : ~0u,
                               gives = dsv41_select_chunk_gives(keys[q], second, tau, true), g = 2u * pair + q / 2u;
                if (gives == TT_DSV41_SELECT_GIVES_KEY) {
                    lone_key(dsv41_order_bits(keys[q]));
                }
                for (uint32_t ties = dsv41_exact_counts_ties ? dsv41_select_chunk_ties(gives, second, tau) : 0u;
                     ties && tied < TT_DSV41_SELECT_CHIP_MAXIMA; --ties, ++tied) {
                    lone_key(dsv41_order_bits(tau));
                }
                const uint32_t to = gives == TT_DSV41_SELECT_GIVES_ROW ? cell() : 0u;
                if (to == 0u) {
                    continue;
                }
                if (g >= rows.held && !spilled) {
                    dsv41_select_await_spilled(s, job.nonce, out, reads);
                    spilled = true;
                }
                dsv41_select_read_row<K>(rows, g, q % 2u, to, reads);
            }
        }
    }
#if defined(TT_FW_PREFILL)
    for (uint32_t n = cells - (lone + cell_keys - 1u) / cell_keys + lone;
         n < TT_DSV41_SELECT_CHIP_MAXIMA || lone % cell_keys; ++n) {
        lone_key(dsv41_order_bits(tau));
    }
#else
    for (; lone % cell_keys; lone_key(~0u)) {
    }
#endif
    if (lone_at) {
        settle(lone_at + TT_DSV41_SELECT_READ_CELL_BYTES - 4u);
    }
    dsv41_select_reads_land(reads);
    const uint32_t read = wall_clock();
    cycles[0] += read - begin;
    if (cells > area.cells) {
        dsv41_select_over(TT_DSV41_SELECT_ROOM_READ, collect.row, collect.shard, job.nonce, cells, area.cells);
        return 0u;
    }
    if (cells * cell_keys < TT_DSV41_SELECT_CHIP_MAXIMA) {
        return 0u;
    }
    dsv41_kth(area.addr, cells * cell_keys, TT_DSV41_SELECT_CHIP_MAXIMA, TT_DSV41_SELECT_KTH_BITS, false);
    pcbuf_wait_idle(1u);
    pack_dst_rows(kth_out_row, 8u, out, 64u);
    FENCE();
    cycles[1] += wall_clock() - read;
    return PHYS_RD32(out);
}

// BRISC: with a kth_addr, each collect's tau_s on the SFPU once TRISC0 has counted its sources' keys in
// (its bit in the ready mask; a collect's keys are in before the chip's last scans, the slowest's), in that
// order (TRISC1's math server running): the TT_DSV41_SELECT_CHIP_MAXIMA-th largest of its keys (entries' FP32 scores to
// TT_DSV41_SELECT_KTH_BITS bits, or chunks' order keys to their every bit; 0 with fewer keys, which fails), the
// largest's order key as its bound, its keys and those above tau_s; a chunk collect's tau_s then the exact one, of the
// chunks that one names (dsv41_select_exact). Then the exact ones' cycles reading and on the SFPU to the job's times
// (64 cycles a count, 16 bits each) and the nonce to word 1.
static void dsv41_select_kths(const volatile TtDsv41ScanJob &job) {
    if (job.kth_addr == 0u || job.collects == 0u) {
        return;
    }
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)job.collects_addr;
    const uint32_t out = job.kth_addr + TT_DSV41_SELECT_KTH_OUT_AT, all = (1u << job.collects) - 1u;
    const Dsv41SelectReadArea area = dsv41_select_read_area(job);
    uint32_t cycles[2] = {};
    for (uint32_t done = 0, c = 0; done != all; done |= 1u << c) {
        uint32_t ready;
        while ((ready = poll_word(job.kth_addr + TT_DSV41_SELECT_KTH_READY_AT) & ~done) == 0u) {
        }
        c = uint32_t(__builtin_ctz(ready));
        const uint32_t keys = dsv41_select_collect_keys(collects[c], false);
        const uint32_t k = keys < TT_DSV41_SELECT_CHIP_MAXIMA ? keys : TT_DSV41_SELECT_CHIP_MAXIMA;
        const volatile TtDsv41SelectSource &first = ((const volatile TtDsv41SelectSource *)collects[c].sources_addr)[0];
        const bool entries = first.key_kind == TT_DSV41_SELECT_KEYS_ENTRIES;
        dsv41_kth(first.slots_addr, keys, k, entries ? TT_DSV41_SELECT_KTH_BITS : TT_DSV41_SELECT_CHUNK_BITS, !entries);
        pcbuf_wait_idle(1u);
        pack_dst_rows(kth_out_row, 8u, out, 64u);
        FENCE();
        const uint32_t at = job.kth_addr + 16u + 16u * c;
        const uint32_t tau = keys < TT_DSV41_SELECT_CHIP_MAXIMA ? 0u : PHYS_RD32(out);
        PHYS_WR32(at + 4u, dsv41_order_key(PHYS_RD32(out + 256u)) | 31u);
        PHYS_WR32(at + 8u, keys);
        PHYS_WR32(at + 12u, uint32_t(-int32_t(PHYS_RD32(out + 4u))));
        PHYS_WR32(at, tau && !entries ? dsv41_select_exact<dsv41_image_rows>(job, collects[c], area, tau, out, cycles)
                                      : tau);
    }
    const auto counts = [](uint32_t c) { return c / 64u < 0xFFFFu ? c / 64u : 0xFFFFu; };
    PHYS_WR32(job.times_addr + 60u, counts(cycles[0]) | counts(cycles[1]) << 16);
    store_settled(job.kth_addr + 4u, job.nonce);
}

// A scan job's dots and scores (TRISC1's math server running): BRISC unpacks, TRISC2 packs.
static void dsv41_scan_run(const volatile TtDsv41ScanJob &job, Dsv41ScanFetch &fetch) {
    math_pack_config(DataFormat::BFP4, DataFormat::BFP4, DataFormat::FP32, true);
    TTI_SEMINIT(2u, 0u, attn_slots);
    TTI_SEMINIT(2u, 2u, attn_empty);
    TTI_SEMINIT(2u * TT_DSV41_SCAN_SPANS, 0u, scan_d);
    trisc_launch(2u, dsv41_scan_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    dsv41_scan_unpacks(job, fetch);
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    pack_config(true, true, false);
    pack_source_y_stride(0u);
}

// A scan job's select on TRISC0 (with a staged_addr), its slots' count from 0 and its ready line the nonce (decode's
// with the tile's coordinates behind it, dsv41_select_await_ready).
static void dsv41_select_start(const volatile TtDsv41ScanJob &job) {
    store_settled(job.slots_addr, 0u);
    // The spill line: none freed, not done (a step's nonce is its layer, the same each step).
    if (job.spill_stages) {
        PHYS_WR32(job.spill_line_addr, 0u);
        store_settled(job.spill_line_addr + 4u, ~job.nonce);
    }
    store_settled(job.times_addr + TT_DSV41_SELECT_LINES_IN_AT, ~job.nonce);
    // The pool's tops: neither filter part has reserved an entry, or turned its end.
#if !defined(TT_FW_PREFILL)
    PHYS_WR32(job.survivors_addr + TT_DSV41_SELECT_POOL_TURNS_AT, 0u);
    PHYS_WR32(job.survivors_addr + TT_DSV41_SELECT_POOL_TURNS_AT + 4u, 0u);
#endif
    PHYS_WR32(job.survivors_addr, 0u);
    store_settled(job.survivors_addr + 4u, 0u);
    if (job.kth_addr) {
        store_settled(job.kth_addr + 4u, ~job.nonce);
        store_settled(job.kth_addr + TT_DSV41_SELECT_KTH_READY_AT, 0u);
    }
#if !defined(TT_FW_PREFILL)
    PHYS_WR32(job.ready_addr + 4u, noc_local_coord(NOC1_BASE));
#endif
    store_settled(job.ready_addr, job.nonce);
    trisc_launch(0u, dsv41_scan_select_start);
    mailbox_push(MAILBOX_TRISC(0u), (uint32_t)&job);
}

// Once the select's TRISC0 is done, halted and its writes' ID cleared.
static void dsv41_select_end() {
    while (!mailbox_ready(MAILBOX_TRISC(0u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(0u));
    trisc_halt(0u);
    noc_clear_outstanding(NOC1_BASE, DSV41_SELECT_ID);
}

static void dsv41_scan_bench(const volatile TtDsv41ScanJob &job) {
    if (!dsv41_scan_job_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    if (job.staged_addr) {
        dsv41_select_start(job);
    }
    Dsv41ScanFetch fetch = dsv41_scan_prefetch(job);
    dsv41_scan_run(job, fetch);
    const uint32_t end = wall_clock();
    dsv41_select_kths(job);
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    *(volatile uint32_t *)job.cycles_addr = end - begin;
    if (job.staged_addr) {
        PHYS_WR32(job.times_addr, end);
        trisc_launch(2u, dsv41_select_filter1_start);
        mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
        dsv41_select_filter(job, 0u);
        while (!mailbox_ready(MAILBOX_TRISC(2u))) {
        }
        (void)mailbox_pop(MAILBOX_TRISC(2u));
        trisc_halt(2u);
        dsv41_select_end();
    }
}

// Whether every router tile's index weights (step 0) or q (step 1) holders show `layer`: every chip's index
// jobs done, so every q_b x cast landed too. The weights (q_a job 2's) come first, so the q's last poll ends the wait.
static bool dsv41_index_in(const volatile TtDsv41MoeJob &job, uint32_t step, uint32_t layer, bool &polling) {
#if TT_DSV41_LOWLAT
    const uint32_t halves = dsv41_shared_halves(dsv41_job_block_rows(job));
#else
    const uint32_t halves = dsv41_shared_halves(dsv41_block_rows(job.users));
#endif
    const auto router = [&](uint32_t q) { return uint32_t(job.router_coord[q]); };
    return step == 0u ? dsv41_words_ready(TT_DSV41_BLOCK_CHIPS, halves, router, TT_DSV41_ROUTER_INDEX_W_FLAGS_ADDR,
                                          TT_DSV41_MOE_DOWN_STAGE_ADDR, DSV41_SHARED_POLL_ID, layer, polling)
                      : dsv41_words_ready(TT_DSV41_BLOCK_CHIPS, halves * TT_DSV41_INDEX_Q_JOBS, router,
                                          TT_DSV41_ROUTER_INDEX_Q_FLAGS_ADDR, TT_DSV41_MOE_DOWN_STAGE_ADDR,
                                          DSV41_SHARED_POLL_ID, layer, polling);
}

// FP32 to BF16, to nearest even (the weights are finite).
static uint16_t dsv41_bf16_rne(uint32_t bits) {
    return uint16_t((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

// A chip's index heads of a row run consecutive and word-aligned in the scan's weights (dsv41_index_w_at).
static_assert(TT_DSV41_INDEX_CHIP_HEADS == 4u && [] {
    for (uint32_t h = 0; h < TT_DSV41_INDEX_HEADS; ++h) {
        for (uint32_t r = 0; r < dsv41_image_rows; ++r) {
            const uint32_t first = dsv41_index_w_at(dsv41_image_rows, h - h % 4u, r);
            if (first % 2u || dsv41_index_w_at(dsv41_image_rows, h, r) != first + h % 4u) {
                return false;
            }
        }
    }
    return true;
}());

// Whether every chip's pairs of a user of `user_rows` rows are whole 16 B lines of exponents in one span (4 rows a
// user), which a local read places. At 6 rows a chip's are 24, from every 8 B on.
constexpr bool dsv41_index_exps_lines(uint32_t user_rows) {
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        if (dsv41_index_q_run_pairs(user_rows, p, 1u) || p * dsv41_index_chip_pairs(user_rows) % 16u ||
            dsv41_index_chip_pairs(user_rows) % 16u) {
            return false;
        }
    }
    return true;
}

// Chip p's staged piece of dim chunk c (`piece`) to its place in the user's q at `q`, by local reads: its datums, a
// read a run of its pairs, and before them its exponents where they are whole lines (dsv41_index_exps_lines).
static inline void dsv41_scan_place(uint32_t piece, uint32_t q, uint32_t p, uint32_t c) {
    constexpr uint32_t rows = dsv41_image_rows, pairs = dsv41_index_chip_pairs(rows), buf = NOC_READ_BUF;
    constexpr uint32_t datum = TT_MVMUL_TILE_DIM / 2u, datums = dsv41_index_piece_datums_at(rows);
    constexpr bool lines = dsv41_index_exps_lines(rows);
    const uint32_t first = p * pairs, head = lines ? pairs : dsv41_index_q_run_pairs(rows, p, 0u);
    if (lines) {
        noc_read_reserved(NOC1_BASE, buf, piece, q + dsv41_scan_q_exp_at(first, c), pairs);
    }
    noc_read_reserved(NOC1_BASE, buf, piece + datums, q + dsv41_scan_q_datums_at(first, c), head * datum);
    if (head < pairs) {
        noc_read_reserved(NOC1_BASE, buf, piece + datums + head * datum, q + dsv41_scan_q_datums_at(first + head, c),
                          (pairs - head) * datum);
    }
}

// A user's exponents from its staged pieces at `stage` to its q at `q` as words, a (chip, row)'s four of a dim chunk
// each, where no local read places them (dsv41_index_exps_lines; the NoC addresses 16 B).
static void dsv41_scan_place_exps(uint32_t stage, uint32_t q) {
    constexpr uint32_t rows = dsv41_image_rows, pairs = dsv41_index_chip_pairs(rows);
    for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * TT_DSV41_INDEX_Q_JOBS; ++i) {
        const uint32_t first = i / TT_DSV41_INDEX_Q_JOBS * pairs, c = i % TT_DSV41_INDEX_Q_JOBS;
        const uint32_t piece = stage + i * dsv41_index_piece_bytes(rows),
                       head = dsv41_index_q_run_pairs(rows, i / TT_DSV41_INDEX_Q_JOBS, 0u);
        copy_words((void *)(q + dsv41_scan_q_exp_at(first, c)), (const volatile void *)piece, head);
        copy_words((void *)(q + dsv41_scan_q_exp_at(first + head, c)), (const volatile void *)(piece + head),
                   pairs - head);
    }
}

// The index q and weights of the image's rows a user (TtDsv41StepScan's) for half h's user uh, from the 8 router tiles
// `router`'s holders to `q`: its pieces whole to the stage at `stage`, then placed (dsv41_scan_place,
// dsv41_scan_place_exps); its weights BF16.
template<typename Coords>
static void dsv41_scan_pull_user(const Coords &router, uint32_t h, uint32_t uh, uint32_t q, uint32_t stage) {
    constexpr uint32_t user_rows = dsv41_image_rows, chips = TT_DSV41_BLOCK_CHIPS, buf = NOC_READ_BUF;
    constexpr uint32_t piece_bytes = dsv41_index_piece_bytes(user_rows), q_bytes = dsv41_index_q_user_bytes(user_rows),
                       w_bytes = dsv41_index_w_user_bytes(user_rows), spans = dsv41_index_q_spans(user_rows);
    const uint32_t local = noc_local_coord(NOC1_BASE), weights_at = stage + chips * q_bytes;
    const uint32_t w = q + spans * TT_DSV41_SCAN_SPAN_BYTES;
    noc_reserve_reads(NOC1_BASE, buf, local, local, DSV41_SHARED_POLL_ID);
    for (uint32_t p = 0; p < chips; ++p) {
        noc_retarget_reads(NOC1_BASE, buf, router[p]);
        for (uint32_t c = 0; c < TT_DSV41_INDEX_Q_JOBS; ++c) {
            noc_read_reserved(NOC1_BASE, buf, dsv41_router_index_q(h, c) + uh * piece_bytes,
                              stage + p * q_bytes + c * piece_bytes, piece_bytes);
        }
        noc_read_reserved(NOC1_BASE, buf, dsv41_router_index_w(h) + uh * w_bytes, weights_at + p * w_bytes, w_bytes);
    }
    volatile uint32_t *zero = (volatile uint32_t *)w;
    for (uint32_t k = 0; k < spans * TT_DSV41_SCAN_W_SPAN_BYTES / 4u; ++k) {
        zero[k] = 0u;
    }
    noc_wait_reads(NOC1_BASE, DSV41_SHARED_POLL_ID);
    noc_retarget_reads(NOC1_BASE, buf, local);
    for (uint32_t p = 0; p < chips; ++p) {
        for (uint32_t c = 0; c < TT_DSV41_INDEX_Q_JOBS; ++c) {
            dsv41_scan_place(stage + p * q_bytes + c * piece_bytes, q, p, c);
        }
    }
    FENCE();
    if (!dsv41_index_exps_lines(user_rows)) {
        dsv41_scan_place_exps(stage, q);
    }
    for (uint32_t p = 0; p < chips; ++p) {
        for (uint32_t r = 0; r < user_rows; ++r) {
            const volatile uint32_t *f =
                (const volatile uint32_t *)weights_at + (p * user_rows + r) * TT_DSV41_INDEX_CHIP_HEADS;
            volatile uint32_t *b =
                (volatile uint32_t *)w + dsv41_index_w_at(user_rows, p * TT_DSV41_INDEX_CHIP_HEADS, r) / 2u;
            b[0] = dsv41_bf16_rne(f[0]) | uint32_t(dsv41_bf16_rne(f[1])) << 16;
            b[1] = dsv41_bf16_rne(f[2]) | uint32_t(dsv41_bf16_rne(f[3])) << 16;
        }
    }
    noc_wait_reads(NOC1_BASE, DSV41_SHARED_POLL_ID);
    settle(w + spans * TT_DSV41_SCAN_W_SPAN_BYTES - 4u);
}

// A scanner's user i's index q and weights (TtDsv41StepScan) from its chip's router tiles.
static void dsv41_scan_pull(const volatile TtDsv41MoeJob &job, const volatile TtDsv41StepScan &d, uint32_t i) {
    constexpr uint32_t user_rows = dsv41_image_rows;
#if TT_DSV41_LOWLAT
    const uint32_t block_rows = dsv41_job_block_rows(job), h = dsv41_row_half(block_rows, d.user[i] * user_rows),
#else
    const uint32_t block_rows = dsv41_block_rows(job.users), h = dsv41_row_half(block_rows, d.user[i] * user_rows),
#endif
                   uh = d.user[i] - dsv41_half_first(block_rows, h) / user_rows;
    dsv41_scan_pull_user(job.router_coord, h, uh, d.q_addr + i * dsv41_scan_user_bytes(user_rows), d.stage_addr);
}

static void dsv41_scan_pull_bench(const volatile TtDsv41ScanPullJob &job) {
    if (job.user_rows != dsv41_image_rows || job.half > 1u || job.users == 0u || job.q_addr % 64u ||
        job.stage_addr % 16u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    for (uint32_t u = 0; u < job.users; ++u) {
        dsv41_scan_pull_user(job.router_coord, job.half, u, job.q_addr + u * dsv41_scan_user_bytes(dsv41_image_rows),
                             job.stage_addr);
    }
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// A scanner's user i's index q and weights copied from its home scanner once placed there (`mark`, the layer + 1),
// then its copier's line there.
static void dsv41_scan_copy(const volatile TtDsv41StepScan &d, uint32_t i, uint32_t mark) {
    constexpr uint32_t bytes = dsv41_scan_user_bytes(dsv41_image_rows);
    const uint32_t local = noc_local_coord(NOC1_BASE), home = d.home[i], scratch = dsv41_scan_ack(i, 0u);
    for (;;) {
        noc_read(NOC1_BASE, local, home, dsv41_scan_placed(d.home_slot[i]), scratch, 16u, DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC1_BASE, DSV41_SHARED_POLL_ID);
        if (poll_word(scratch) == mark) {
            break;
        }
    }
    dsv41_read_bulk(NOC1_BASE, local, home, d.q_addr + d.home_slot[i] * bytes, d.q_addr + i * bytes, bytes,
                    DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC1_BASE, DSV41_SHARED_POLL_ID);
    store_settled(dsv41_scan_placed(i), mark);
    noc_write_ordered(NOC1_BASE, local, home, dsv41_scan_ack(d.home_slot[i], d.copier[i]), dsv41_scan_placed(i), 16u,
                      DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC1_BASE, DSV41_SHARED_WRITE_ID);
}

// A scanner's users' index q and weights (TtDsv41StepScan): the users it pulls first, each's line then `mark`, so no
// two scanners wait on each other; then the users it copies.
static void dsv41_scan_users_in(const volatile TtDsv41MoeJob &job, const volatile TtDsv41StepScan &d, uint32_t mark) {
    for (uint32_t i = 0; i < d.users; ++i) {
        if (!d.home[i]) {
            dsv41_scan_pull(job, d, i);
            store_settled(dsv41_scan_placed(i), mark);
        }
    }
    for (uint32_t i = 0; i < d.users; ++i) {
        if (d.home[i]) {
            dsv41_scan_copy(d, i, mark);
        }
    }
}

// A scan job's collects `from` to `to` homed on other chips, once emitted: their emit runs
// (dsv41_select_swap_emit, staged from the emit area's start) to their homes in positions pieces on the block route,
// the collects of one home in order, at most TT_DSV41_POSITIONS_PIECE_ROWS runs and TT_DSV41_PIECE_HEADER_AT bytes a
// piece.
static void dsv41_select_send_positions(const volatile TtDsv41MoeJob &job, const volatile TtDsv41ScanJob &s,
                                        uint32_t layer, uint32_t set, uint32_t from, uint32_t to) {
    constexpr uint32_t chips = TT_DSV41_BLOCK_CHIPS, most = TT_DSV41_SELECT_COLLECTS;
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)s.collects_addr;
    const uint32_t own = job.places[job.chip] % chips, local = noc_local_coord(NOC0_BASE);
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    const auto stage = [](uint32_t i) { return TT_DSV41_MOE_PIECE_TAILS_ADDR + i * TT_DSV41_PIECE_STAGE_BYTES; };
    const auto header = [&](uint32_t i) { return (volatile TtDsv41PositionsHeader *)stage(i); };
    uint32_t pieces = 0, home[most], bytes[most], src[most][TT_DSV41_POSITIONS_PIECE_ROWS], runs[most],
             count[TT_EP32_PUMP_NEXT] = {};
    for (uint32_t c = from, at = s.swap_lines_addr + s.collects * TT_DSV41_SWAP_COPY_BYTES; c < to; ++c) {
        runs[c] = at;
        at += collects[c].home_addr ? 0u : dsv41_emit_run_at(at);
    }
    for (uint32_t g = 0; g < chips; ++g) {
        for (uint32_t c = from; c < to; ++c) {
            if (collects[c].home_addr || collects[c].home != g) {
                continue;
            }
            const uint32_t run = runs[c], run_bytes = dsv41_emit_run_at(run);
            volatile TtDsv41PositionsHeader *h = pieces ? header(pieces - 1u) : nullptr;
            if (!h || home[pieces - 1u] != g || h->rows == TT_DSV41_POSITIONS_PIECE_ROWS ||
                bytes[pieces - 1u] + run_bytes > TT_DSV41_PIECE_HEADER_AT) {
                h = header(pieces);
                h->nonce = layer;
                h->place = uint16_t(own);
                h->set = uint16_t(set);
                h->rows = 0u;
                bytes[pieces] = 0u;
                home[pieces++] = g;
            }
            h->row[h->rows] = collects[c].row;
            src[pieces - 1u][h->rows] = run;
            bytes[pieces - 1u] += run_bytes;
            h->rows = uint16_t(h->rows + 1u);
        }
    }
    for (uint32_t i = 0; i < pieces; ++i) {
        const uint32_t q = dsv41_block_next(pumps, i % 2u, home[i]);
        if (home[i] == own || q >= pumps.count) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        ++count[q];
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    if (!dsv41_claim(pumps, p, count)) {
        return;
    }
    noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, local);
    for (uint32_t left = (1u << pieces) - 1u; left;) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t i = uint32_t(__builtin_ctz(bits)), q = dsv41_block_next(pumps, i % 2u, home[i]);
            if (!dsv41_room(pumps, p, q)) {
                continue;
            }
            dsv41_stage_tail(pumps, p, q, stage(i), TT_DSV41_PIECE_POSITIONS, tt_pump_route(0u, 0u, TT_EP32_PUMP_BLOCK),
                             1u << job.block_chips[job.places[job.chip] - own + home[i]]);
            dsv41_put_runs(
                pumps, p, q, src[i], header(i)->rows, [&](uint32_t r) { return dsv41_emit_run_at(src[i][r]); },
                stage(i), TT_DSV41_PIECE_STAGE_BYTES, DSV41_HIDDEN_BUF, DSV41_SHARED_WRITE_ID);
            left &= ~(1u << i);
        }
    }
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// A scan job's emit runs as its TRISC0 hands them over (dsv41_select_swap_emit): each word's collects sent
// (dsv41_select_send_positions), a word short of the job's last collect answered once its runs have left, so that the
// next are staged over them. The last word's clock to the job's times. A prefill image's TRISC0 hands over once, its
// job's collects whole.
static void dsv41_select_send_emitted(const volatile TtDsv41MoeJob &job, const volatile TtDsv41ScanJob &s,
                                      uint32_t layer, uint32_t set) {
#if defined(TT_FW_PREFILL)
    while (!mailbox_ready(MAILBOX_TRISC(0u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(0u));
    PHYS_WR32(s.times_addr + 16u, wall_clock());
    dsv41_select_send_positions(job, s, layer, set, 0u, s.collects);
#else
    for (;;) {
        while (!mailbox_ready(MAILBOX_TRISC(0u))) {
        }
        const uint32_t staged = mailbox_pop(MAILBOX_TRISC(0u)), to = staged >> 16;
        if (to > s.collects || (staged & 0xFFFFu) > to) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        if (to == s.collects) {
            PHYS_WR32(s.times_addr + 16u, wall_clock());
        }
        dsv41_select_send_positions(job, s, layer, set, staged & 0xFFFFu, to);
        if (to == s.collects) {
            return;
        }
        mailbox_push(MAILBOX_TRISC(0u), staged);
    }
#endif
}

// Each of a block's `lines` rows whose user goes unscanned (bits of unscanned by block user) to `line`.
template<typename Line>
static void dsv41_unscanned_lines(const volatile TtDsv41StepScan &d, uint32_t lines, Line line) {
    const uint32_t user_rows = dsv41_job_shape.user_rows;
    for (uint32_t u = 0; u * user_rows < lines; ++u) {
        if (!(d.unscanned[u / 32u] >> (u % 32u) & 1u)) {
            continue;
        }
        for (uint32_t r = u * user_rows; r < (u + 1u) * user_rows; ++r) {
            line(r);
        }
    }
}

// A chip's tau sender (its lines at send_addr): the lines of its place's rows of unscanned block users (bits
// of unscanned) it writes itself {layer, 0, 0, 0}; once every block row's line of its place carries the
// layer, they go down the AG8 as the place's piece (scanner `index`'s class); then each other place's, once its router
// tile's flag shows the layer, read from there on NoC 0 (TRISC0 holds NoC 1), the flags polled every
// DSV41_SELECT_POLL_CYCLES into the scratch lines; then the layer to its done line (after it the wall clocks when its
// place's lines were in, when they were sent and when the last place's landed), and it returns once every collecting
// scanner's ack shows it.
static void dsv41_scan_send_taus(const volatile TtDsv41MoeJob &job, const volatile TtDsv41StepScan &d, uint32_t index,
                                 uint32_t layer) {
    constexpr uint32_t chips = TT_DSV41_BLOCK_CHIPS;
#if TT_DSV41_LOWLAT
    const uint32_t lines = dsv41_job_block_rows(job), local = noc_local_coord(NOC0_BASE),
#else
    const uint32_t lines = dsv41_block_rows(job.users), local = noc_local_coord(NOC0_BASE),
#endif
                   place = job.places[job.chip] % chips, done = d.send_addr + 16u * chips * lines, scratch = done + 16u,
                   acks = scratch + 16u * chips;
    const auto at = [&](uint32_t q) { return d.send_addr + 16u * q * lines; };
    dsv41_unscanned_lines(d, lines,
                          [&](uint32_t r) { dsv41_select_stage_line(at(place) + 16u * r, layer, 0u, 0u, 0u); });
    for (uint32_t r = 0; r < lines; ++r) {
        while (poll_word(at(place) + 16u * r) != layer) {
        }
    }
    PHYS_WR32(done + 4u, wall_clock());
    dsv41_send_chunks(job, index, layer, TT_DSV41_PIECE_INDEX_TAU, 0u, at(place), 16u * lines, 1u, 0u);
    PHYS_WR32(done + 8u, wall_clock());
    for (uint32_t left = ((1u << chips) - 1u) & ~(1u << place), polled = wall_clock(); left;) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t q = uint32_t(__builtin_ctz(bits));
            noc_read(NOC0_BASE, local, job.router_coord[q], TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR, scratch + 16u * q, 16u,
                     DSV41_SHARED_POLL_ID);
        }
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t q = uint32_t(__builtin_ctz(bits));
            if (poll_word(scratch + 16u * q) == layer) {
                dsv41_read_bulk(NOC0_BASE, local, job.router_coord[q], TT_DSV41_ROUTER_INDEX_TAU_ADDR, at(q),
                                16u * lines, DSV41_SHARED_POLL_ID);
                left &= ~(1u << q);
            }
        }
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        while (left && wall_clock() - polled < DSV41_SELECT_POLL_CYCLES) {
        }
        polled = wall_clock();
    }
    PHYS_WR32(done + 12u, wall_clock());
    store_settled(done, layer);
    const volatile TtDsv41SelectPeer *collectors = (const volatile TtDsv41SelectPeer *)d.collectors_addr;
    for (uint32_t a = 0; a < d.acks; ++a) {
        noc_write_ordered(NOC0_BASE, local, collectors[a].collector, collectors[a].exchange_addr, done, 16u,
                          DSV41_SHARED_WRITE_ID);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    for (uint32_t a = 0; a < d.acks; ++a) {
        while (poll_word(acks + 16u * a) != layer) {
        }
    }
}

// A chip's tau sender for the swap: the lines of its place's rows of unscanned block users it zeroes and flags
// itself; once every block row's flag carries the layer, its place's lines go down the AG8 in index histogram pieces
// (at most 4 a send, as dsv41_send_chunks takes them); the wall clocks when the lines were in and when sent to the line
// after the flags.
static void dsv41_scan_send_swap(const volatile TtDsv41MoeJob &job, const volatile TtDsv41StepScan &d, uint32_t index,
                                 uint32_t layer) {
#if TT_DSV41_LOWLAT
    const uint32_t lines = dsv41_job_block_rows(job), pieces = dsv41_swap_pieces(lines),
#else
    const uint32_t lines = dsv41_block_rows(job.users), pieces = dsv41_swap_pieces(lines),
#endif
                   stamps = d.job.swap_flags_addr + 16u * lines;
    dsv41_unscanned_lines(d, lines, [&](uint32_t r) {
        for (uint32_t w = 0; w < TT_DSV41_SELECT_SWAP_BYTES; w += 4u) {
            PHYS_WR32(d.job.swap_addr + r * TT_DSV41_SELECT_SWAP_BYTES + w, 0u);
        }
        store_settled(d.job.swap_flags_addr + 16u * r, layer);
    });
    for (uint32_t r = 0; r < lines; ++r) {
        while (poll_word(d.job.swap_flags_addr + 16u * r) != layer) {
        }
    }
    PHYS_WR32(stamps, wall_clock());
    for (uint32_t i = 0; i < pieces; i += 4u) {
        dsv41_send_chunks(job, index, layer, TT_DSV41_PIECE_INDEX_HIST, i,
                          d.job.swap_addr + i * TT_DSV41_SWAP_PIECE_BYTES, TT_DSV41_SWAP_PIECE_BYTES,
                          pieces - i < 4u ? pieces - i : 4u, 0u);
    }
    PHYS_WR32(stamps + 4u, wall_clock());
}

// Whether every copier of the users a scanner pulls has its line in (`mark`).
static bool dsv41_scan_copied(const volatile TtDsv41StepScan &d, uint32_t mark) {
    for (uint32_t i = 0; i < d.users; ++i) {
        for (uint32_t c = 0; !d.home[i] && c < d.copier[i]; ++c) {
            if (poll_word(dsv41_scan_ack(i, c)) != mark) {
                return false;
            }
        }
    }
    return true;
}

// Fails a looped launch's member for a value it derived that parts from the host's or from what arrived, the tile's
// first leaving which (TtDsv41LoopOver). Out of line: a dozen sites call it.
[[gnu::noinline]] static void dsv41_loop_over(TtDsv41LoopWhat what, uint32_t place, uint32_t user, uint32_t want,
                                              uint32_t got, uint32_t want_keys, uint32_t got_keys) {
    if (!dsv41_job_failed()) {
        volatile TtDsv41LoopOver &over = *(volatile TtDsv41LoopOver *)TT_DSV41_LOOP_OVER_ADDR;
        over.what = what;
        over.place = uint8_t(place);
        over.user = uint16_t(user);
        over.want = want;
        over.got = got;
        over.want_keys = uint16_t(want_keys);
        over.got_keys = uint16_t(got_keys);
    }
    ep32_fail(TT_EP32_ERROR_LOOP);
}

// The block user of the job's shape that is chip user `user` of the chip at `place` (dsv41_chip_block_user), out of
// line: each of a looped launch's derivations asks.
[[gnu::noinline]] static uint32_t dsv41_place_user(uint32_t place, uint32_t user) {
    return dsv41_chip_block_user(dsv41_job_shape, place, user);
}

// A block's users' positions words whole (dsv41_users_in) from DRAM channel `coord` to `stage` (64 B aligned).
static const volatile uint32_t *dsv41_block_users_in(const volatile TtDsv41MoeJob &job, uint32_t coord,
                                                     uint32_t stage) {
    constexpr uint32_t line = 16u;
#if TT_DSV41_LOWLAT
    const uint32_t users = dsv41_rows_users(dsv41_job_shape, dsv41_job_block_rows(job));
#else
    const uint32_t users = dsv41_rows_users(dsv41_job_shape, dsv41_block_rows(job.users));
#endif
    dsv41_users_in(job, coord, 0u, (users + line - 1u) / line * line, stage);
    return (const volatile uint32_t *)stage;
}

// Pass `pass`'s source's ratio (dsv41_layer_ratio).
static uint32_t dsv41_job_ratio(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    return dsv41_layer_ratio(job.index_layers[0], job.index_layers[1], job.candidate_layer, dsv41_pass_layer(pass));
}

#if TT_DSV41_LOWLAT
// The users of a looped launch's run: a pair's two under the pairs (TT_DSV41_UNROUTED_PAIRS, every user one of a
// pair, slot B's position word slot A's plus a user's rows: dsv41_row_in holds it), else each user alone.
static uint32_t dsv41_loop_run_users() {
    return dsv41_job_pairs ? 2u : 1u;
}

#endif
// Whether a mask the host wrote for segment `s` (its slot at `slot`) is `m`: none where m masks no group.
static bool dsv41_mask_is(const volatile TtDsv41ScanSegment &s, uint32_t slot, const TtDsv41ScanMask &m) {
    if (m.groups == 0u || s.mask_addr != slot) {
        return m.groups == 0u && s.mask_addr == 0u;
    }
    const volatile TtDsv41ScanMask &host = *(const volatile TtDsv41ScanMask *)slot;
    bool same = host.lo == m.lo && host.groups == m.groups;
    for (uint32_t r = 0; r < TT_DSV41_MAX_USER_ROWS; ++r) {
        same = same && host.hi[r] == m.hi[r];
    }
    return same;
}

// A looped launch's scanner's masks of pass `pass`, its descriptor in and the layer's q_b x
// landed: each segment's but its new entries' by dsv41_scan_mask from its user's position word on the chip's DRAM
// channel `coord` (the block's words staged in D's groups, free until the users' q are pulled), in the segment's slot
// past the segments' lists, its mask_addr 0 where no group is masked. The launch's first step's are the host's too:
// one that parts fails the job (TT_DSV41_LOOP_MASK), as does one over more than two groups (a user the deal is not
// for). False for a job it fails.
static bool dsv41_scan_loop_masks(const volatile TtDsv41MoeJob &job, const volatile TtDsv41StepScan &d, uint32_t coord,
                                  uint32_t pass) {
    if (d.stage_addr % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    const uint32_t rows = dsv41_job_shape.user_rows, ratio = dsv41_job_ratio(job, pass);
    const bool appends = dsv41_job_compresses(job, pass), first = dsv41_steps_done(job.step_ends) == 0u;
    const volatile uint32_t *words = dsv41_block_users_in(job, coord, d.stage_addr);
    volatile TtDsv41ScanSegment *segments = (volatile TtDsv41ScanSegment *)d.job.segments_addr;
    uint32_t slot = d.job.segments_addr + d.job.segments * uint32_t(sizeof(TtDsv41ScanSegment));
    for (uint32_t i = 0; i < d.job.segments; ++i) {
        slot += dsv41_segment_list_bytes(segments[i].first_group, segments[i].groups);
    }
    for (uint32_t i = 0; i < d.job.segments; ++i, slot += uint32_t(sizeof(TtDsv41ScanMask))) {
        volatile TtDsv41ScanSegment &s = segments[i];
        if (s.first_group == TT_DSV41_SCAN_NEW_GROUP) {
            continue;
        }
        const uint32_t slot_user = (s.q_addr - d.q_addr) / dsv41_scan_user_bytes(rows);
        if (slot_user >= d.users) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
        const uint32_t user = d.user[slot_user], position = words[user];
#if TT_DSV41_LOWLAT
        // Under the pairs a set holds its stream's entries: from slot A's position, the pair's rows.
        const uint32_t before = dsv41_pair_follows(dsv41_job_pairs, user) ? rows : 0u;
        const TtDsv41ScanMask m = dsv41_scan_mask(
            position, ratio, dsv41_set_entries(position - before, dsv41_loop_run_users() * rows, ratio, appends),
            appends, s.first_group, s.groups);
#else
        const TtDsv41ScanMask m = dsv41_scan_mask(position, ratio, dsv41_set_entries(position, rows, ratio, appends),
                                                  appends, s.first_group, s.groups);
#endif
        if (m.groups > 2u) {
            dsv41_loop_over(TT_DSV41_LOOP_SPAN, i, user, m.hi[0], s.first_group, m.groups, s.groups);
            return false;
        }
        if (first && !dsv41_mask_is(s, slot, m)) {
            const volatile TtDsv41ScanMask &host = *(const volatile TtDsv41ScanMask *)slot;
            dsv41_loop_over(TT_DSV41_LOOP_MASK, i, user, m.hi[0], s.mask_addr ? host.hi[0] : ~0u, m.groups,
                            s.mask_addr ? host.groups : 0u);
            return false;
        }
        copy_words((void *)slot, &m, sizeof(m));
        s.mask_addr = m.groups ? slot : 0u;
        settle((uint32_t)&s.mask_addr);
    }
    return true;
}

// The key writer's lines for a hang's report (TT_DSV41_KEYS_DERIVED_ADDR, TT_DSV41_KEYS_LINE_ADDR), on a compressor's
// scanner alone: its scratch.
static void dsv41_keys_line() {
    PHYS_WR32(TT_DSV41_KEYS_DERIVED_ADDR, dsv41_loop_ratio);
    PHYS_WR32(TT_DSV41_KEYS_DERIVED_ADDR + 4u, dsv41_loop_steps);
    PHYS_WR32(TT_DSV41_KEYS_DERIVED_ADDR + 8u, dsv41_loop_positions[dsv41_loop_own]);
    PHYS_WR32(TT_DSV41_KEYS_LINE_ADDR, dsv41_compress_step.keys[0]);
    PHYS_WR32(TT_DSV41_KEYS_LINE_ADDR + 4u, dsv41_compress_step.keys[1]);
    PHYS_WR32(TT_DSV41_KEYS_LINE_ADDR + 8u, dsv41_keys_written[0]);
    PHYS_WR32(TT_DSV41_KEYS_LINE_ADDR + 12u, dsv41_keys_written[1]);
}

// A looped launch's compressor's scanner at the start of pass `pass`, its descriptor's
// TtDsv41CompressStep taken: its block's users' positions words from its chip's DRAM channel `coord`, staged in its
// keys' chunk area (idle since its last piece of the layer before). It keeps the 8 places' users' of its chip user's
// number, its own job's among them, and as a key writer expects the pieces the senders' arithmetic gives: place q's
// user's new keys' chunks in this place's shard, but its own job's, which writes its own. The launch's first step's
// are the host's too (TT_DSV41_LOOP_KEYS). False for a job it fails.
static bool dsv41_scan_loop_keys(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t pass) {
    TtDsv41CompressStep &d = dsv41_compress_step;
    const Dsv41Shape &shape = dsv41_job_shape;
    const uint32_t rows = shape.user_rows, own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    if (d.user >= dsv41_rows_users(shape, shape.chip_rows)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    const volatile uint32_t *words = dsv41_block_users_in(job, coord, dsv41_keys_chunk(rows));
    dsv41_loop_ratio = dsv41_job_ratio(job, pass);
    dsv41_loop_steps = dsv41_steps_done(job.step_ends);
    dsv41_loop_own = own;
#if TT_DSV41_LOWLAT
    // A pair's keys all go to slot A's writer, its own place's too (piece i + 2 v of the pair's user v), none to B's.
    const uint32_t run = dsv41_loop_run_users();
#endif
    uint32_t keys[2] = {0u, 0u};
#if TT_DSV41_LOWLAT
    for (uint32_t k = 0; k < shape.homes * run; ++k) {
        const uint32_t q = k / run, v = k % run;
#else
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
#endif
        dsv41_loop_positions[q] = words[dsv41_place_user(q, d.user)];
        // Under the prefill image it expects none: a job's keys ride its entries piece to the run's home chip.
#if !defined(TT_FW_PREFILL)
#if TT_DSV41_LOWLAT
        const Dsv41NewKeys n = dsv41_rows_new_keys(dsv41_loop_positions[q] + v * rows, rows, dsv41_loop_ratio);
#else
        const Dsv41NewKeys n = dsv41_rows_new_keys(dsv41_loop_positions[q], rows, dsv41_loop_ratio);
#endif
        for (uint32_t i = 0; i < 2u; ++i) {
#if TT_DSV41_LOWLAT
            const uint32_t bit = TT_DSV41_KEYS_PIECES * q + i + 2u * v;
            keys[bit / 32u] |= uint32_t(d.earlier == 0u && (run > 1u || q != own) && dsv41_new_chunk_here(n, i, own))
                               << bit % 32u;
#else
            const uint32_t bit = TT_DSV41_KEYS_PIECES * q + i;
            keys[bit / 32u] |= uint32_t(q != own && dsv41_new_chunk_here(n, i, own)) << bit % 32u;
#endif
        }
#endif
    }
    if (dsv41_loop_steps == 0u && (keys[0] != d.keys[0] || keys[1] != d.keys[1])) {
        dsv41_loop_over(TT_DSV41_LOOP_KEYS, own, dsv41_place_user(own, d.user), keys[0] ^ keys[1],
                        d.keys[0] ^ d.keys[1], 0u, 0u);
        return false;
    }
    d.keys[0] = keys[0];
    d.keys[1] = keys[1];
#if TT_DSV41_LOWLAT
    // A writer with no job (a chip that homes no row) has no other store of its line before its first piece: a
    // hang's report reads there what it waits for.
    dsv41_keys_line();
#endif
    return true;
}

// Whether a scanner's descriptor is one it runs: idle (no segments, users, collects or sends), or its users in range
// and of the image's rows (dsv41_scan_pull places that many), each pulled or copied from a slot and copier in range,
// its addresses aligned, its scan job's select through the collect. A key writer is its user's compressor's scanner:
// pieces to expect come with a compress job, which is where a looped launch derives them, or on a chip that homes
// no row with its writer word and no job.
static bool dsv41_step_scan_ok(const volatile TtDsv41StepScan &d, uint32_t place) {
#if TT_DSV41_LOWLAT
    const bool writer = d.compress.writer == 1u && d.compress.extras == 0u && place >= dsv41_job_shape.homes;
    if (d.compress.writer != 0u && !writer) {
#else
    if (d.compress.extras == 0u && (d.compress.keys[0] | d.compress.keys[1]) != 0u) {
#endif
        return false;
    }
#if TT_DSV41_LOWLAT
    if (d.compress.extras == 0u && !writer && (d.compress.keys[0] | d.compress.keys[1]) != 0u) {
        return false;
    }
#endif
    if (d.job.segments == 0u) {
        return d.users == 0u && d.job.collects == 0u && d.send_addr == 0u;
    }
    if (d.users > TT_DSV41_STEP_SCAN_USERS || d.q_addr % 64u || d.stage_addr % 16u || !dsv41_scan_job_ok(d.job) ||
        dsv41_job_shape.user_rows != dsv41_image_rows ||
        (d.acks && (d.collectors_addr == 0u || d.collectors_addr % 16u)) || d.job.staged_addr == 0u ||
        d.job.block_select || d.job.through != TT_DSV41_SELECT_THROUGH_COLLECT ||
        d.job.ready_addr != dsv41_scan_ready()) {
        return false;
    }
    for (uint32_t i = 0; i < d.users; ++i) {
        if (d.home_slot[i] >= TT_DSV41_STEP_SCAN_USERS || d.copier[i] > TT_DSV41_SCAN_COPIERS ||
            (d.home[i] && d.copier[i] == TT_DSV41_SCAN_COPIERS)) {
            return false;
        }
    }
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)d.job.collects_addr;
    for (uint32_t c = 0; c < d.job.collects; ++c) {
        if (collects[c].home >= TT_DSV41_BLOCK_CHIPS || collects[c].home_addr % 16u ||
            (collects[c].home == place) != (collects[c].home_addr != 0u) ||
            (collects[c].home_addr && (collects[c].selector_addr != collects[c].home_addr || collects[c].late > 1u ||
                                       collects[c].units[0] == 0u))) {
            return false;
        }
    }
    return true;
}

#if !defined(TT_FW_PREFILL)
// A scanner's select lines hold no nonce before its select starts. They lie past its scores, in an area the layers
// between cast over, and a word left there can equal the layer's nonce: a wait then passed on it. Each word a wait of
// the select polls for the nonce is cleared here, on its own tile, before the ready line lets its writer write it
// (every writer of one acts behind this tile's ready line or its TRISC0, which start after it). Decode's.
static void dsv41_select_lines_clear(const volatile TtDsv41MoeJob &job, const volatile TtDsv41StepScan &d) {
    constexpr uint32_t chips = TT_DSV41_BLOCK_CHIPS;
    const volatile TtDsv41ScanJob &s = d.job;
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)s.collects_addr;
    const uint32_t none = ~s.nonce, items = s.segments * 2u * s.spans;
    for (uint32_t i = 0; i < items; ++i) {
        const uint32_t lines = dsv41_select_row_lines(s, i);
        PHYS_WR32(s.taus_addr + 16u * i + 4u, none);
        for (uint32_t part = 0; part < TT_DSV41_SELECT_PARTS; ++part) {
            PHYS_WR32(lines + 16u * part + 8u, none);
        }
        PHYS_WR32(lines + TT_DSV41_SELECT_ROW_PULLED_AT, none);
    }
    for (uint32_t c = 0; c < s.collects; ++c) {
        const volatile TtDsv41SelectSource *from = (const volatile TtDsv41SelectSource *)collects[c].sources_addr;
        const uint32_t flags = dsv41_select_flags(collects[c]);
        for (uint32_t p = 0; p <= chips; ++p) {
            PHYS_WR32(collects[c].tau_addr + 16u * p, none);
        }
        for (uint32_t j = 0; j < collects[c].sources; ++j) {
            PHYS_WR32(from[j].count_addr, none);
            PHYS_WR32(flags + 16u * j, none);
        }
        for (uint32_t q = 0; q < chips && collects[c].home_addr; ++q) {
            PHYS_WR32(collects[c].selector_addr + TT_DSV41_SELECT_HOME_LINES_AT + 16u * q, none);
        }
    }
    if (d.send_addr == 0u) {
        return;
    }
    // The tau sender's: its place's rows' lines and swap flags, then its done line, its scratch lines and its acks.
#if TT_DSV41_LOWLAT
    const uint32_t lines = dsv41_job_block_rows(job), place = job.places[job.chip] % chips;
#else
    const uint32_t lines = dsv41_block_rows(job.users), place = job.places[job.chip] % chips;
#endif
    const uint32_t done = d.send_addr + 16u * chips * lines;
    for (uint32_t r = 0; r < lines; ++r) {
        PHYS_WR32(d.send_addr + 16u * (place * lines + r), none);
        PHYS_WR32(s.swap_flags_addr + 16u * r, none);
    }
    for (uint32_t a = 0; a <= chips + d.acks; ++a) {
        PHYS_WR32(done + 16u * a, none);
    }
}
#endif

// A scanner's layer `layer` (TtDsv41StepScan `index` from DRAM channel `coord`): step 0 reads its
// descriptor (which nothing else on the member holds since its window's last layer) and takes the layer as its job's
// nonce, steps 1 and 2 wait on the index holders; then it issues its ring's first reads (the rest of the area, the q_b
// x among it, is free once every q_b job is done), pulls its users' q and weights, starts its select (TRISC0's NoC 1
// requests after BRISC's) and scans; a chip's tau sender then gathers the block's tau lines and swaps its histograms;
// once TRISC0 has emitted, BRISC sends the collects' runs homed elsewhere; it is done once its select is.
// Its ring shares NoC IDs with the
// member's strip and shared reads: those in flight land within its first waits.
static bool dsv41_step_scan(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t index, uint32_t layer,
                            uint32_t pass, uint16_t &step, bool &polling, volatile uint32_t &begin) {
    const volatile TtDsv41StepScan &d = *(const volatile TtDsv41StepScan *)TT_DSV41_SCAN_AREA_ADDR;
    if (step == 0u) {
        if (dsv41_job_set(job, pass) >= TT_DSV41_SCAN_SETS) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return true;
        }
        mvmul_read_strip(DramRef{coord, 0u},
                         TT_DSV41_SCANS_DRAM_ADDR +
                             (dsv41_job_set(job, pass) * job.scanners + index) * TT_DSV41_STEP_SCAN_BYTES,
                         TT_DSV41_STEP_SCAN_BYTES, TT_DSV41_SCAN_AREA_ADDR, DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE();
        if (!dsv41_step_scan_ok(d, job.places[job.chip] % TT_DSV41_BLOCK_CHIPS)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return true;
        }
        PHYS_WR32((uint32_t)&d.job.nonce, layer);
        for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
            PHYS_WR32((uint32_t)&d.job.router_coord[q], job.router_coord[q]);
        }
        // The compress job and the key writer outlast the scan area. Not in the scratch: an attention holder's is its
        // spans, which the layer's last q_a/kv jobs still read as its scan begins.
        copy_words(&dsv41_compress_step, &d.compress, sizeof(d.compress));
        dsv41_loop_ratio = 0u;
#if TT_DSV41_LOWLAT
        if ((job.step_ends & TT_DSV41_STEP_LOOP) &&
            (dsv41_compress_step.extras != 0u || dsv41_compress_step.writer != 0u) &&
#else
        if ((job.step_ends & TT_DSV41_STEP_LOOP) && dsv41_compress_step.extras != 0u &&
#endif
            !dsv41_scan_loop_keys(job, coord, pass)) {
            return true;
        }
        step = 1u;
    }
    if (d.job.segments == 0u) {
        begin = wall_clock();
        return true;
    }
    for (; step < 3u; ++step) {
        if (!dsv41_index_in(job, step - 1u, layer, polling)) {
            return false;
        }
    }
    // The member's window takes the layer's q_b x casts over the area, so they land first.
    if (!dsv41_q_b_x_in(dsv41_job_wave(job, layer, dsv41_team_wave(job)))) {
        return false;
    }
    begin = wall_clock();
    PHYS_WR32(d.job.times_addr + 32u, begin);
    if ((job.step_ends & TT_DSV41_STEP_LOOP) && !dsv41_scan_loop_masks(job, d, coord, pass)) {
        return true;
    }
    Dsv41ScanFetch fetch = dsv41_scan_prefetch(d.job);
    dsv41_scan_users_in(job, d, layer + 1u);
    PHYS_WR32(d.job.times_addr + 36u, wall_clock());
#if !defined(TT_FW_PREFILL)
    dsv41_select_lines_clear(job, d);
#endif
    dsv41_select_start(d.job);
    // A scanner may hold only its user's new entries' segment.
    if (dsv41_scan_run_groups(d.job)) {
        dsv41_scan_run(d.job, fetch);
    }
    PHYS_WR32(d.job.times_addr, wall_clock());
    if (dsv41_scan_has_new(d.job)) {
        dsv41_scan_new(job, d.job, coord, layer, pass);
    }
    dsv41_select_kths(d.job);
    trisc_launch(2u, dsv41_select_filter1_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&d.job);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    while (!dsv41_scan_copied(d, layer + 1u)) {
    }
    if (d.send_addr) {
        dsv41_scan_send_taus(job, d, index, layer);
    }
    dsv41_select_filter(d.job, 0u);
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    if (d.send_addr) {
        dsv41_scan_send_swap(job, d, index, layer);
    }
    dsv41_select_send_emitted(job, d.job, layer, dsv41_job_set(job, pass));
    PHYS_WR32(d.job.times_addr + 20u, wall_clock());
    dsv41_select_end();
#if TT_DSV41_LOWLAT
    if (dsv41_job_heads()) {
        dsv41_tops_out(job, d.job, index, layer);
    }
#endif
    PHYS_WR32(d.job.times_addr + 8u, wall_clock());
    return true;
}

#if TT_DSV41_LOWLAT
// By heads a scanner's home collects' tops (TT_DSV41_PIECE_TOP: each its top's positions and its line, staged by its
// select's finish) to the block's other chips down the AG8, a piece a collect under its block row.
static void dsv41_tops_out(const volatile TtDsv41MoeJob &job, const volatile TtDsv41ScanJob &s, uint32_t index,
                           uint32_t layer) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)s.collects_addr;
    for (uint32_t c = 0; c < s.collects; ++c) {
        if (collects[c].home_addr) {
            dsv41_send_chunks(job, index, layer, TT_DSV41_PIECE_TOP, collects[c].row, collects[c].selector_addr,
                              TT_DSV41_TOP_PIECE_BYTES, 1u, 0u);
        }
    }
}

#endif
// A scanner's scores and select lines (TtDsv41StepScan's debug_dram) to DRAM channel `coord`, if asked.
static void dsv41_scan_debug(uint32_t coord) {
    const volatile TtDsv41StepScan &d = *(const volatile TtDsv41StepScan *)TT_DSV41_SCAN_AREA_ADDR;
    if (d.debug_dram) {
        const uint32_t local = noc_local_coord(NOC0_BASE);
        for (uint32_t done = 0; done < d.debug_bytes; done += NOC_PACKET_BYTES) {
            const uint32_t n = d.debug_bytes - done < NOC_PACKET_BYTES ? d.debug_bytes - done : NOC_PACKET_BYTES;
            noc_write_ordered(NOC0_BASE, local, coord, d.debug_dram + done, d.scores_addr + done, n,
                              DSV41_SHARED_WRITE_ID);
        }
        noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    }
}

static bool dsv41_merge_job_ok(const volatile TtDsv41MergeJob &job) {
    const auto aligned = [](uint32_t addr) { return addr % 16u == 0u; };
    if (job.passes == 0u || job.partials == 0u || job.partials > TT_DSV41_MERGE_PARTIALS || !aligned(job.sink_addr) ||
        !aligned(job.rope_addr) || !aligned(job.weights_addr) || !aligned(job.output_addr) || !aligned(job.in_stride) ||
        !aligned(job.sink_stride) || !aligned(job.output_stride)) {
        return false;
    }
    for (uint32_t u = 0; u < job.partials; ++u) {
        if (!aligned(job.o_addr[u]) || !aligned(job.stats_addr[u])) {
            return false;
        }
    }
    return true;
}

// The merger's passes (TtDsv41MergeJob) on the math server (TRISC1, started) and TRISC2, the packer's state back.
static void dsv41_merge_run(const volatile TtDsv41MergeJob &job) {
    math_pack_config(DataFormat::BF16, DataFormat::BFP8, DataFormat::BF16, true);
    pack_config(true, false, false);
    pack_source_y_stride(32u);
    mvmul_reset_state();
    TTI_SEMINIT(1u, 0u, merge_stats);
    TTI_SEMINIT(TT_DSV41_MERGE_PARTIALS, 0u, merge_weights);
    TTI_SEMINIT(1u, 1u, merge_packed);
    TTI_SEMINIT(1u, 0u, merge_folded);
    TTI_SEMINIT(1u, 0u, merge_sources);
    TTI_SEMINIT(1u, 1u, merge_sums);
    TTI_SEMINIT(1u, 0u, merge_roped);
    trisc_launch(2u, dsv41_merge_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    merge_dst_setup();
    merge_stats_unpacks(job, 0u);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        dsv41_merge_unpacks(job, pass);
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

static void dsv41_merge_bench(const volatile TtDsv41MergeJob &job) {
    if (!dsv41_merge_job_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    dsv41_merge_run(job);
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

#if TT_DSV41_LOWLAT
// A unit member's `merges` merges in the step (pipelined, a pass each): its `partials` partials, sinks,
// the row's RoPE from its entry, at the units' scale `scale_bits` on the member's math server and TRISC2, then
// the step's state back.
static void dsv41_unit_merges(uint32_t partials, uint32_t merges, uint32_t scale_bits) {
    volatile TtDsv41MergeJob &job = *(volatile TtDsv41MergeJob *)dsv41_ul().job;
    job.passes = merges;
#else
// A unit member's merges in the step (pipelined, a pass each): its `partials` partials, sinks, the
// row's RoPE from its entry, at the units' scale `scale_bits` on the member's math server and TRISC2, then the
// step's state back.
static void dsv41_unit_merges(uint32_t partials, uint32_t scale_bits) {
    volatile TtDsv41MergeJob &job = *(volatile TtDsv41MergeJob *)TT_DSV41_UNIT_JOB_ADDR;
    job.passes = TT_DSV41_UNIT_MERGES;
#endif
    job.partials = partials;
    job.scale_bits = scale_bits;
#if TT_DSV41_LOWLAT
    job.sink_addr = dsv41_unit_at(TT_DSV41_UNIT_MERGE_SINKS_ADDR);
    job.rope_addr = dsv41_ul().row + uint32_t(__builtin_offsetof(TtDsv41RowEntry, rope));
    job.weights_addr = dsv41_unit_at(TT_DSV41_UNIT_MERGE_WEIGHTS_ADDR);
    job.output_addr = dsv41_unit_at(TT_DSV41_UNIT_MERGE_OUT_ADDR);
    job.cycles_addr = dsv41_unit_at(TT_DSV41_UNIT_MERGE_CYCLES_ADDR);
    job.in_stride = dsv41_unit_at(dsv41_unit_merge_in(1u, 0u)) - dsv41_unit_at(dsv41_unit_merge_in(0u, 0u));
#else
    job.sink_addr = TT_DSV41_UNIT_MERGE_SINKS_ADDR;
    job.rope_addr = TT_DSV41_UNIT_ROW_ADDR + uint32_t(__builtin_offsetof(TtDsv41RowEntry, rope));
    job.weights_addr = TT_DSV41_UNIT_MERGE_WEIGHTS_ADDR;
    job.output_addr = TT_DSV41_UNIT_MERGE_OUT_ADDR;
    job.cycles_addr = TT_DSV41_UNIT_MERGE_CYCLES_ADDR;
    job.in_stride = dsv41_unit_merge_in(1u, 0u) - dsv41_unit_merge_in(0u, 0u);
#endif
    job.sink_stride = TT_DSV41_MERGE_STATS_BYTES;
    job.output_stride = TT_DSV41_MERGE_OUT_BYTES;
    for (uint32_t u = 0; u < partials; ++u) {
#if TT_DSV41_LOWLAT
        job.o_addr[u] = dsv41_unit_at(dsv41_unit_merge_in(0u, u));
        job.stats_addr[u] = dsv41_unit_at(dsv41_unit_merge_in(0u, u)) + TT_DSV41_MERGE_O_BYTES;
#else
        job.o_addr[u] = dsv41_unit_merge_in(0u, u);
        job.stats_addr[u] = dsv41_unit_merge_in(0u, u) + TT_DSV41_MERGE_O_BYTES;
#endif
    }
    settle((uint32_t)&job.cycles_addr);
    const uint32_t begin = wall_clock();
    dsv41_merge_run(job);
    repack_step_end();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// BRISC, or the core of Tensix thread `adc` (unpack_bf16_to_srca_block): `faces` faces of 16 rows of 16 at `addr` in
// `format` (BFP8: its rows' exponents, then their datums; BF16) through SrcA (a face an UNPACR) into FP32 Dst, row c
// at row `row` + c.
template<uint32_t adc = 0u> static void faces_to_dst(DataFormat format, uint32_t addr, uint32_t row, uint32_t faces) {
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(format, 16u, 16u, faces, false, false);
    unpack0_destination(16u);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    set_base_cfg(L1Base::Unpack0, addr);
    for (uint32_t f = 0; f < faces; ++f) {
        unpack_bf16_to_srca_block<adc>(f);
        tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, row + 16u * f));
        tensix_instruction(TT_OP_MOVA2D(0u, 8u, 0u, 2u, row + 16u * f + 8u));
        TTI_CLEARDVALID(1u, 0u);
    }
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
}

// BRISC, or thread `adc`'s core: a block of TT_DSV41_ATTN_CHUNKS rows (a window entry's layout in BFP8) into Dst from
// row `row`.
template<uint32_t adc = 0u> static void block_to_dst(DataFormat format, uint32_t addr, uint32_t row) {
    faces_to_dst<adc>(format, addr, row, TT_DSV41_ATTN_CHUNKS / 16u);
}

// A window entry's inputs in L1: kv_norm's weights (FP32 a dim), the row's kv as a block of TT_DSV41_ATTN_CHUNKS rows
// of 16 in `format` (BFP8: the rows' exponents, then their datums; BF16), its RoPE chunks' rows (FP32), and where the
// kv's sum of squares is packed.
struct KvEntryAt {
    DataFormat format;
    uint32_t norm, block, rope, total;
};

// A window entry from `at` to `out`, on the core that unpacks and packs, Tensix thread `adc`'s
// (unpack_bf16_to_srca_block): kv_norm's weights and the RoPE rows into Dst, the block through SrcA (a face an
// UNPACR) into Dst; the math thread's sum of squares (`squares`:
// kv_squares_math), packed for the scale (dsv41_inverse_rms); its scaled and rotated kv (`entry` with the scale:
// kv_entry_math) packed BFP8 (rounded to BF16 first), then the step's state back. `squares` and `entry` return once
// the SFPU is done with Dst.
template<uint32_t adc, typename Squares, typename Entry>
[[gnu::always_inline]] static inline void kv_entry_make(const KvEntryAt &at, uint32_t out, Squares squares,
                                                        Entry entry) {
    pack_config(true, true, false);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::FP32, true);
    merge_dst_setup();
    merge_unpack<adc>(at.norm, TT_DSV41_ATTN_CHUNKS, kv_weight_row);
    merge_unpack<adc>(at.rope, TT_DSV41_MERGE_ROPE_CHUNKS, kv_rope_row);
    block_to_dst<adc>(at.format, at.block, 0u);
    squares();
    pack_dst_rows(kv_total_row, 4u, at.total, 64u);
    FENCE();
    const float r = dsv41_inverse_rms(*(const volatile float *)at.total, TT_DSV41_HEAD_DIM);
    entry(r);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_bfp8_config(TT_DSV41_HEAD_DIM);
    pack_dst_rows(0u, TT_DSV41_ATTN_CHUNKS, out, 32u);
    FENCE();
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// The row's window entry from its kv's block (dsv41_kv_block) to `out` on the member's math server:
// kv_norm's weights and the RoPE rows into Dst, the block through SrcA (a face an UNPACR) into Dst; TRISC1's sum of
// squares, packed for BRISC's scale (dsv41_inverse_rms); TRISC1's scaled and rotated kv packed BFP8 (rounded to BF16
// first), then the step's state back.
static void dsv41_kv_entry(uint32_t out) {
    constexpr KvEntryAt at{DataFormat::BFP8, TT_DSV41_KV_NORM_ADDR, TT_DSV41_KV_BLOCK_ADDR, TT_DSV41_KV_ROPE_ADDR,
                           TT_DSV41_KV_TOTAL_ADDR};
    kv_entry_make<0u>(
        at, out,
        [] {
            PHYS_WR32(PC_BUF(1u), DSV41_MATH_KV_SQUARES);
            pcbuf_wait_idle(1u);
        },
        [](float r) {
            PHYS_WR32(PC_BUF(1u), DSV41_MATH_KV_ENTRY);
            PHYS_WR32(PC_BUF(1u), std::bit_cast<uint32_t>(r));
            pcbuf_wait_idle(1u);
        });
}

// The compressor's state slot of position p in its layer's ring in DRAM.
static uint32_t dsv41_compress_state_slot(const volatile TtDsv41CompressJob &job, uint32_t p) {
    return job.state_dram + dsv41_state_slot(p) * TT_DSV41_COMPRESS_STATE_BYTES;
}

// BRISC: row j of the compressor's user (TtDsv41CompressJob) into Dst; true once Dst holds an entry before
// its norm. At ratio 2 its kv and gate are first multiplied by its scale (scales_addr's) on TRISC1; then a row at an
// even position leaves them as FP32 state instead (staged, then written to its slot), and a row at an odd position
// pools with its pair's state on TRISC1.
static bool dsv41_compress_row_in(const volatile TtDsv41CompressJob &job, uint32_t j) {
    constexpr uint32_t kv_bytes = TT_DSV41_HEAD_DIM * 4u;
    const uint32_t kv = job.kv_addr + j * TT_DSV41_COMPRESS_ROW_BYTES;
    pack_config(true, true, false);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::FP32, true);
    if (job.ratio == 1u) {
        block_to_dst(DataFormat::BFP8, kv, 0u);
        return true;
    }
    block_to_dst(DataFormat::BFP8, kv, compress_kv1_row);
    block_to_dst(DataFormat::BFP8, kv + TT_DSV41_WINDOW_ENTRY_BYTES, compress_gate1_row);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_COMPRESS_WEIGH);
    PHYS_WR32(PC_BUF(1u), PHYS_RD32(job.scales_addr + 4u * j));
    pcbuf_wait_idle(1u);
    TTI_STALLWAIT(STALL_PACK | STALL_UNPACK, WAIT_SFPU);
    if ((job.position + j) % 2u == 0u) {
        const uint32_t state = job.states_addr + j / 2u * TT_DSV41_COMPRESS_STATE_BYTES;
        pack_dst_rows(compress_kv1_row, TT_DSV41_ATTN_CHUNKS, state, 64u);
        pack_dst_rows(compress_gate1_row, TT_DSV41_ATTN_CHUNKS, state + kv_bytes, 64u);
        FENCE();
        noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), job.state_coord,
                          dsv41_compress_state_slot(job, job.position + j), state, TT_DSV41_COMPRESS_STATE_BYTES,
                          DSV41_SHARED_WRITE_ID);
        return false;
    }
    const uint32_t state = j == 0u ? job.state_addr : job.states_addr + (j - 1u) / 2u * TT_DSV41_COMPRESS_STATE_BYTES;
    merge_dst_setup();
    merge_unpack(state, TT_DSV41_ATTN_CHUNKS, 0u);
    merge_unpack(state + kv_bytes, TT_DSV41_ATTN_CHUNKS, compress_gate0_row);
    wait_tensix(WAIT_UNPACK0);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_COMPRESS_POOL);
    pcbuf_wait_idle(1u);
    return true;
}

// BRISC: the entry in Dst (dsv41_compress_row_in) normalized: TRISC1's sum of squares, BRISC's scale (through
// `scratch`), TRISC1's scaled entry packed BF16 to its token's column of the latents' block at `latent`, then its RoPE
// and BFP4 grid packed BFP4 to `entry`; the step's state back.
static void dsv41_compress_entry(uint32_t latent, uint32_t entry, uint32_t scratch) {
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_KV_SQUARES);
    pcbuf_wait_idle(1u);
    pack_dst_rows(kv_total_row, 4u, scratch, 64u);
    FENCE();
    const float r = dsv41_inverse_rms(*(const volatile float *)scratch, TT_DSV41_HEAD_DIM);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_COMPRESS_SCALE);
    PHYS_WR32(PC_BUF(1u), std::bit_cast<uint32_t>(r));
    pcbuf_wait_idle(1u);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_config(true, false, false);
    pack_rows_strided(0u, TT_DSV41_ATTN_CHUNKS, latent, TT_EP32_TOKEN_BLOCK * 32u);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_COMPRESS_ENTRY);
    pcbuf_wait_idle(1u);
    pack_bfp_config(DataFormat::BFP4, TT_DSV41_HEAD_DIM);
    pack_dst_rows(0u, TT_DSV41_ATTN_CHUNKS, entry, 32u);
    FENCE();
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// BRISC: entry k's main KV entry (packed at entries_addr) written into its chunk of the layer's paged main KV:
// its exponents, then its datums.
static void dsv41_compress_kv_write(const volatile TtDsv41CompressJob &job, uint32_t k, uint32_t e) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    const uint32_t page = ((const volatile uint32_t *)job.table_addr)[e / TT_DSV41_KV_PAGE_ENTRIES];
    if (page == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const TtDsv41DramChunk at = dsv41_kv_chunk(page, e);
    const uint32_t chunk = at.addr, slot = e % TT_DSV41_KV_CHUNK_ENTRIES, coord = job.kv_coord[at.channel];
    const uint32_t entry = job.entries_addr + k * TT_DSV41_COMPRESS_ENTRY_BYTES, local = noc_local_coord(NOC0_BASE);
    noc_write_ordered(NOC0_BASE, local, coord, chunk + slot * exps, entry, exps, DSV41_SHARED_WRITE_ID);
    noc_write_ordered(NOC0_BASE, local, coord, chunk + TT_DSV41_KV_CHUNK_ENTRIES * exps + slot * datums, entry + exps,
                      datums, DSV41_SHARED_WRITE_ID);
}

// The index K chunks `keys` keys from entry `e` touch.
static uint32_t dsv41_index_key_chunks(uint32_t e, uint32_t keys) {
    static_assert(TT_DSV41_MAX_USER_ROWS <= TT_DSV41_INDEX_CHUNK_KEYS, "a user's keys touch at most two chunks");
    return (e % TT_DSV41_INDEX_CHUNK_KEYS + keys - 1u) / TT_DSV41_INDEX_CHUNK_KEYS + 1u;
}

// The keys of `keys` from entry `e` (packed at `from` as a compress job's index_addr, a job of `rows` rows) that fall
// in their chunk c, into that chunk at `chunk`: key k's exponent and datums a dim chunk to its position's row
// of each of its tiles.
static void dsv41_index_keys_place(uint32_t chunk, uint32_t c, uint32_t from, uint32_t rows, uint32_t e,
                                   uint32_t keys) {
    constexpr uint32_t dims = TT_DSV41_INDEX_CHUNKS, tiles = TT_DSV41_INDEX_CHUNK_TILES;
    constexpr uint32_t exps = dims * tiles * TT_MVMUL_TILE_DIM;
    const uint32_t key_exps = rows * dims;
    for (uint32_t k = 0; k < keys; ++k) {
        if ((e % TT_DSV41_INDEX_CHUNK_KEYS + k) / TT_DSV41_INDEX_CHUNK_KEYS != c) {
            continue;
        }
        const uint32_t n = (e + k) % TT_DSV41_INDEX_CHUNK_KEYS;
        for (uint32_t d = 0; d < dims; ++d) {
            const uint32_t row = (d * tiles + n / TT_MVMUL_TILE_DIM) * TT_MVMUL_TILE_DIM + n % TT_MVMUL_TILE_DIM;
            *(volatile uint8_t *)(chunk + row) = *(const volatile uint8_t *)(from + k * dims + d);
            copy_words((void *)(chunk + exps + row * TT_DSV41_INDEX_KEY_DATUMS),
                       (const volatile void *)(from + key_exps + (k * dims + d) * TT_DSV41_INDEX_KEY_DATUMS),
                       TT_DSV41_INDEX_KEY_DATUMS);
        }
    }
}

// BRISC: the `keys` index keys (packed at index_addr, first entry index `e`) read-modify-written into their index K
// chunks of index_mask: each read to chunk_addr, its keys placed, written back.
static void dsv41_compress_index_write(const volatile TtDsv41CompressJob &job, uint32_t keys, uint32_t e) {
    constexpr uint32_t chunk_bytes = TT_DSV41_INDEX_CHUNK_BYTES;
    const uint32_t chunks = dsv41_index_key_chunks(e, keys);
    for (uint32_t c = 0; c < chunks; ++c) {
        if (job.index_mask >> c & 1u) {
            mvmul_read_strip(DramRef{job.index_coord[c], job.index_dram[c]}, 0u, chunk_bytes,
                             job.chunk_addr + c * chunk_bytes, DSV41_SHARED_POLL_ID);
        }
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    for (uint32_t c = 0; c < chunks; ++c) {
        if (job.index_mask >> c & 1u) {
            dsv41_index_keys_place(job.chunk_addr + c * chunk_bytes, c, job.index_addr, job.rows, e, keys);
        }
    }
    FENCE();
    for (uint32_t c = 0; c < chunks; ++c) {
        if (job.index_mask >> c & 1u) {
            noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), job.index_coord[c], job.index_dram[c],
                              job.chunk_addr + c * chunk_bytes, chunk_bytes, DSV41_SHARED_WRITE_ID);
        }
    }
}

// BRISC: the `keys` index keys of the latents' block: wk's strips streamed from DRAM (BF16, a strip's rows
// of the block's first tokens, one a row of the job, through the scratch, key k's 128 at 256 k), into Dst a key's
// chunks at a time with k_norm's weights and the keys' RoPE rows; TRISC1's sums of squares, BRISC's scales, TRISC1's
// keys; packed BFP4 to index_addr (a key a row of the job, dsv41_compress_keys_bytes).
static void dsv41_compress_index(const volatile TtDsv41CompressJob &job, uint32_t keys) {
    constexpr uint32_t k_tiles = TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM, key_bytes = TT_DSV41_INDEX_DIM * 2u;
    const uint32_t user_rows = job.rows, rows = user_rows * index_key_rows;
    const uint32_t totals = job.scratch_addr + user_rows * key_bytes;
    matmul_begin<DataFormat::BF16, TT_EP32_INPUT_BLOCKS, DataFormat::BF16, false>(k_tiles);
    stream_strips(DramRef{job.wk_coord, job.wk_dram}, TT_DSV41_COMPRESS_WK_STRIP_BYTES,
                  TT_DSV41_COMPRESS_WK_STRIP_BYTES, job.stage_addr, index_key_rows, [&](uint32_t stage, uint32_t s) {
                      matmul_block_dst<DataFormat::BF16, TT_EP32_INPUT_BLOCKS, true>(stage, job.latent_addr, k_tiles);
                      pack_rows_strided(0u, user_rows, job.scratch_addr + s * 32u, key_bytes);
                  });
    matmul_end();
    pack_config(true, true, false);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::FP32, true);
    FENCE();
    static_assert(2u * index_key_rows == 16u, "two keys a face");
    faces_to_dst(DataFormat::BF16, job.scratch_addr, 0u, user_rows / 2u);
    merge_dst_setup();
    merge_unpack(job.knorm_addr, index_key_rows, index_weight_row);
    for (uint32_t k = 0; k < keys; ++k) {
        merge_unpack(job.rope_addr + k * TT_DSV41_COMPRESS_ROPE_BYTES, TT_DSV41_MERGE_ROPE_CHUNKS,
                     index_rope_row + 4u * k);
    }
    wait_tensix(WAIT_UNPACK0);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_INDEX_NORM);
    PHYS_WR32(PC_BUF(1u), keys);
    pcbuf_wait_idle(1u);
    pack_dst_rows(index_total_row, 4u * keys, totals, 64u);
    FENCE();
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_INDEX_ENTRY);
    PHYS_WR32(PC_BUF(1u), keys);
    for (uint32_t k = 0; k < keys; ++k) {
        const float total = *(const volatile float *)(totals + k * 4u * 64u);
        PHYS_WR32(PC_BUF(1u), std::bit_cast<uint32_t>(dsv41_inverse_rms(total, TT_DSV41_INDEX_DIM)));
    }
    pcbuf_wait_idle(1u);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_bfp_config(DataFormat::BFP4, rows * TT_MVMUL_TILE_DIM);
    pack_dst_rows(0u, rows, job.index_addr, 32u);
    FENCE();
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

static bool dsv41_compress_job_ok(const volatile TtDsv41CompressJob &job) {
    const auto aligned = [](uint32_t addr) { return addr % 16u == 0u; };
    const auto dram = [](uint32_t addr) { return addr % 64u == 0u; };
    const bool pairs = job.ratio == 2u, stated = job.position % 2u == 0u || dram(job.state_addr);
    return job.passes != 0u && (pairs || job.ratio == 1u) && job.rows != 0u && job.rows <= TT_DSV41_MAX_USER_ROWS &&
           job.rows % 2u == 0u && aligned(job.kv_addr) && aligned(job.norm_addr) && aligned(job.rope_addr) &&
           aligned(job.latent_addr) && job.entries_addr % 64u == 0u && aligned(job.table_addr) && dram(job.wk_dram) &&
           dram(job.stage_addr) && aligned(job.knorm_addr) && aligned(job.index_addr) && dram(job.chunk_addr) &&
           dram(job.index_dram[0]) && dram(job.index_dram[1]) && aligned(job.scratch_addr) &&
           (!pairs || (dram(job.state_dram) && aligned(job.states_addr) && stated && job.scales_addr != 0u &&
                       aligned(job.scales_addr)));
}

// A compressor job's first new entry: its first row that completes one, over the ratio.
static uint32_t dsv41_compress_entry0(const volatile TtDsv41CompressJob &job) {
    return dsv41_rows_new_keys(job.position, job.rows, job.ratio).entry;
}

// A compressor job's pass begun (TtDsv41CompressJob) on BRISC and the math server (TRISC1, started): the norm's
// weights in Dst, then its last row first where that row leaves state (ratio 2, an even position: the pair of the
// next position's row, its run's next user's first). Returns the rows left.
static uint32_t dsv41_compress_tail(const volatile TtDsv41CompressJob &job) {
    merge_dst_setup();
    merge_unpack(job.norm_addr, TT_DSV41_ATTN_CHUNKS, kv_weight_row);
    if (job.ratio != 2u || (job.position + job.rows) % 2u == 0u) {
        return job.rows;
    }
    dsv41_compress_row_in(job, job.rows - 1u);
    return job.rows - 1u;
}

// The rest of the pass, its first `rows` rows: from an odd position at ratio 2 the first one's pair's state from the
// ring, each row, then the index keys, the writes acknowledged. Returns its new entries (keys).
static uint32_t dsv41_compress_pass(const volatile TtDsv41CompressJob &job, uint32_t rows) {
    const uint32_t e = dsv41_compress_entry0(job);
    if (job.ratio == 2u && job.position % 2u == 1u) {
        mvmul_read_strip(DramRef{job.state_coord, dsv41_compress_state_slot(job, job.position - 1u)}, 0u,
                         TT_DSV41_COMPRESS_STATE_BYTES, job.state_addr, DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    }
    uint32_t k = 0;
    for (uint32_t j = 0; j < rows; ++j) {
        if (!dsv41_compress_row_in(job, j)) {
            continue;
        }
        merge_dst_setup();
        merge_unpack(job.rope_addr + k * TT_DSV41_COMPRESS_ROPE_BYTES, TT_DSV41_MERGE_ROPE_CHUNKS, kv_rope_row);
        wait_tensix(WAIT_UNPACK0);
        dsv41_compress_entry(job.latent_addr + k * 32u, job.entries_addr + k * TT_DSV41_COMPRESS_ENTRY_BYTES,
                             job.scratch_addr);
#if defined(TT_FW_PREFILL)
        // A chain's scanner's job has no page table: its entries go to the run's home chip, whose lander writes the
        // stream's main KV (pf_entries_out).
        if (job.table_addr != 0u) {
            dsv41_compress_kv_write(job, k, e + k);
        }
#else
        dsv41_compress_kv_write(job, k, e + k);
#endif
        ++k;
    }
    if (k != 0u) {
        dsv41_compress_index(job, k);
        dsv41_compress_index_write(job, k, e);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    return k;
}

static void dsv41_compress(const volatile TtDsv41CompressJob &job) {
    if (!dsv41_compress_job_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        dsv41_compress_pass(job, dsv41_compress_tail(job));
    }
    trisc_stop(1u);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// A compress job's stage (dsv41_run_stage) once it has run: its scratch.
static_assert(64u + DSV41_RUN_KEYS_AT + 64u + dsv41_compress_keys_bytes(TT_DSV41_MIN_USER_ROWS) <=
                  dsv41_compress_scratch_bytes(TT_DSV41_MIN_USER_ROWS) &&
              64u + DSV41_RUN_KEYS_AT + 64u + dsv41_compress_keys_bytes(TT_DSV41_MAX_USER_ROWS) <=
                  dsv41_compress_scratch_bytes(TT_DSV41_MAX_USER_ROWS));
static uint32_t dsv41_compress_stage(const volatile TtDsv41CompressJob &c) {
    return (c.scratch_addr + 63u) & ~63u;
}

// A KEYS piece staged at `src` to the chip's own key writer of chip user `writer` (a run's keys of its
// chip's shard), as a lander leaves one: its slot of this place's piece `piece`, then its flag, acknowledged.
static void dsv41_keys_local(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c, uint32_t writer,
                             uint32_t piece, uint32_t src, uint32_t layer) {
    const uint32_t local = noc_local_coord(NOC0_BASE), own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    const uint32_t base = dsv41_compress_stage(c);
    const uint32_t coord = dsv41_compressors_in(job, base)[writer], flag = base + DSV41_RUN_FLAG_AT;
    store_settled(flag, layer);
#if !defined(TT_FW_PREFILL)
    dsv41_keys_flag_stage(flag, src);
#endif
    const uint32_t user_rows = dsv41_job_shape.user_rows;
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_keys_slot(user_rows, own, piece), src,
                      dsv41_keys_piece_bytes(user_rows), DSV41_SHARED_WRITE_ID);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_keys_flag(user_rows, own, piece), flag, 16u,
                      DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A compress job's new keys (`keys` of them packed at its index_addr) of the chunks it does not write
// itself (index_mask): each chunk's KEYS piece (its TtDsv41KeysLine and the keys, staged at chunk_addr) to its shard's
// chip on the block's route, for that chip's key writer of chip user `writer`, as its piece i + 2 `rank` (
// a run's first user and the job's user's place in its run; the user itself and 0 alone). A run's own shard's chunks
// go to its chip's key writer too (dsv41_keys_local).
static void dsv41_keys_out(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c, uint32_t writer,
                           uint32_t rank, uint32_t keys, uint32_t layer) {
    const uint32_t e = dsv41_compress_entry0(c), g0 = e / TT_DSV41_INDEX_CHUNK_KEYS;
    const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    const uint32_t keys_bytes = dsv41_compress_keys_bytes(c.rows), piece_bytes = dsv41_keys_piece_bytes(c.rows);
    uint32_t places = 0u, piece[TT_DSV41_BLOCK_CHIPS], src[TT_DSV41_BLOCK_CHIPS], last = 0u;
    for (uint32_t i = 0; keys != 0u && i < dsv41_index_key_chunks(e, keys); ++i) {
        if (c.index_mask >> i & 1u) {
            continue;
        }
        const uint32_t d = (g0 + i) % TT_DSV41_BLOCK_CHIPS, stage = c.chunk_addr + i * piece_bytes;
        volatile TtDsv41KeysLine &l = *(volatile TtDsv41KeysLine *)stage;
        l.coord = c.index_coord[i];
        l.dram = c.index_dram[i];
        l.entry = e;
        l.keys = keys;
        copy_words((void *)(stage + uint32_t(sizeof(TtDsv41KeysLine))), (const volatile void *)c.index_addr,
                   keys_bytes);
        places |= 1u << d;
        piece[d] = i + 2u * rank;
        src[d] = stage;
        last = stage + piece_bytes - 4u;
    }
    if (places == 0u) {
        return;
    }
    settle(last);
    if (places >> own & 1u) {
        dsv41_keys_local(job, c, writer, piece[own], src[own], layer);
        places &= ~(1u << own);
    }
    if (places != 0u) {
        dsv41_block_pieces(job, places, TT_DSV41_PIECE_KEYS, writer, piece, src, piece_bytes, layer);
    }
}

// Whether a compress job's 16 slabs are in: each one's flag at the layer.
static bool dsv41_compress_slabs_in(uint32_t layer) {
    FENCE(); // The flags land behind the data cache.
    const uint32_t flags = dsv41_compress_slab_flag(dsv41_job_shape.user_rows, 0u, 0u);
    for (uint32_t i = 0; i < TT_DSV41_COMPRESS_SLABS; ++i) {
        if (PHYS_RD32(flags + i * 16u) != layer) {
            return false;
        }
    }
    return true;
}

// A compress job's rows from its slabs: row j's kv and gate blocks at kv_addr + j *
// TT_DSV41_COMPRESS_ROW_BYTES, each its chunks' exponents then their datums, place p's chunk c the block's chunk
// TT_DSV41_KV_CHUNKS p + c: the exponents a word each, the datums a row's run of a slab each on NoC 0.
static void dsv41_compress_rows(const volatile TtDsv41CompressJob &c) {
    static_assert(TT_DSV41_ATTN_CHUNKS == TT_DSV41_BLOCK_CHIPS * TT_DSV41_KV_CHUNKS &&
                  TT_DSV41_ATTN_CHUNKS % 16u == 0u && TT_DSV41_COMPRESS_ROW_DATUMS % 16u == 0u);
    const uint32_t local = noc_local_coord(NOC0_BASE), user_rows = dsv41_job_shape.user_rows;
    uint32_t last = c.kv_addr;
    for (uint32_t j = 0; j < c.rows; ++j) {
        for (uint32_t k = 0; k < TT_DSV41_COMPRESS_JOBS; ++k) {
            const uint32_t block = c.kv_addr + j * TT_DSV41_COMPRESS_ROW_BYTES + k * TT_DSV41_WINDOW_ENTRY_BYTES;
            for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
                const uint32_t slab = dsv41_compress_slab_addr(user_rows, p, k);
                last = block + 4u * p;
                PHYS_WR32(last, PHYS_RD32(slab + 4u * j));
                noc_write_ordered(NOC0_BASE, local, local,
                                  block + TT_DSV41_ATTN_CHUNKS + p * TT_DSV41_COMPRESS_ROW_DATUMS,
                                  slab + dsv41_compress_datums_at(user_rows) + j * TT_DSV41_COMPRESS_ROW_DATUMS,
                                  TT_DSV41_COMPRESS_ROW_DATUMS, DSV41_SHARED_WRITE_ID);
            }
        }
    }
    settle(last);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A compress job's rows' scales to its scales_addr: row j's the norm's inverse RMS of the x behind its
// columns, from its places' sums of squares (the kv jobs' slabs') in place order, as an owner makes a row's
// (owner_row_scale).
static void dsv41_compress_scales(const volatile TtDsv41CompressJob &c) {
    volatile float *scales = (volatile float *)c.scales_addr;
    const uint32_t user_rows = dsv41_job_shape.user_rows;
    const uint32_t squares = dsv41_compress_slab_addr(user_rows, 0u, 0u) + dsv41_compress_line_bytes(user_rows);
    for (uint32_t j = 0; j < c.rows; ++j) {
        scales[j] = dsv41_places_scale(squares + 4u * j, dsv41_compress_slab_addr(user_rows, 1u, 0u) -
                                                             dsv41_compress_slab_addr(user_rows, 0u, 0u));
    }
    settle(c.scales_addr + 4u * (c.rows - 1u));
}

// A compress job's pair across its run's users, its last row's state left (dsv41_compress_tail): that
// write acknowledged, then its line's word of layer `layer` (TT_DSV41_COMPRESS_STATE_AT), which says its stream's ring
// holds the state. From an odd position at ratio 2 with users before it in its run, its first row's pair is the
// state its run's user before left this layer: it waits for that job's word, through its own scratch. A job's last
// row's state is its own row's alone, so no wait reaches further back than one user. False for a failed scanner
// (TT_EP32_ERROR_PEER): the job then writes nothing more.
static bool dsv41_compress_pair_in(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c,
                                   uint32_t layer) {
    const TtDsv41CompressStep &d = dsv41_compress_step;
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    store_settled(TT_DSV41_COMPRESS_RAN_ADDR + TT_DSV41_COMPRESS_STATE_AT, layer);
    if (c.ratio != 2u || c.position % 2u == 0u || d.earlier == 0u) {
        return true;
    }
    const uint32_t base = dsv41_compress_stage(c);
    return dsv41_compress_wait(dsv41_compressors_in(job, base)[d.user - 1u], base, TT_DSV41_COMPRESS_STATE_AT, layer);
}

// A looped launch's compress job's block as its user's position word has it (the word its
// scanner took at the layer's start, dsv41_scan_loop_keys): its position, its new entries' RoPE rows from the YaRN
// table on DRAM channel `coord` (dsv41_entry_rope_position), and its two index chunks' addresses and its own shard's
// from its user's page words (dsv41_new_chunk). The launch's first step's are the host's too, the host's rows kept
// in the job's scratch for the compare; a user whose rows complete an entry past its dealt groups, or a chunk on a
// page the block does not grant, fails the job. False for a job it fails.
static bool dsv41_compress_loop(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c,
                                uint32_t coord) {
    constexpr uint32_t row_bytes = TT_DSV41_COMPRESS_ROPE_BYTES / TT_DSV41_MERGE_ROPE_CHUNKS;
    const TtDsv41CompressStep &d = dsv41_compress_step;
    const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, position = dsv41_loop_positions[own];
    const uint32_t user = dsv41_place_user(own, d.user);
    const bool first = dsv41_steps_done(job.step_ends) == 0u;
    const Dsv41NewKeys n = dsv41_rows_new_keys(position, c.rows, c.ratio);
#if TT_DSV41_LOWLAT
    if (c.rope_addr % 64u || c.ratio != dsv41_loop_ratio || d.earlier >= dsv41_loop_run_users()) {
#else
    if (c.rope_addr % 64u || c.ratio != dsv41_loop_ratio || d.earlier != 0u) {
#endif
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    if (n.entry + n.keys > d.dealt) {
        dsv41_loop_over(TT_DSV41_LOOP_DEALT, own, user, n.entry + n.keys, d.dealt, 0u, 0u);
        return false;
    }
    if (first && c.position != position) {
        dsv41_loop_over(TT_DSV41_LOOP_POSITION, own, user, position, c.position, 0u, 0u);
        return false;
    }
    PHYS_WR32((uint32_t)&c.position, position);
    const uint32_t kept = dsv41_compress_stage(c), rope_bytes = n.keys * TT_DSV41_COMPRESS_ROPE_BYTES;
    if (first) {
        copy_words((void *)kept, (const volatile void *)c.rope_addr, rope_bytes);
    }
    for (uint32_t j = 0, k = 0; j < c.rows; ++j) {
        const uint32_t p = position + j;
        if (c.ratio == 2u && p % 2u == 0u) {
            continue;
        }
        for (uint32_t t = 0; t < TT_DSV41_MERGE_ROPE_CHUNKS; ++t) {
            mvmul_read_strip(
                DramRef{coord, 0u},
                job.rope_addr + t * TT_DSV41_ROPE_TILE_BYTES + dsv41_entry_rope_position(p, c.ratio) * row_bytes,
                row_bytes, c.rope_addr + k * TT_DSV41_COMPRESS_ROPE_BYTES + t * row_bytes, DSV41_SHARED_POLL_ID);
        }
        ++k;
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    for (uint32_t w = 0; first && w < rope_bytes; w += 4u) {
        if (PHYS_RD32(kept + w) != PHYS_RD32(c.rope_addr + w)) {
            dsv41_loop_over(TT_DSV41_LOOP_ROPE, w / TT_DSV41_COMPRESS_ROPE_BYTES, user, PHYS_RD32(c.rope_addr + w),
                            PHYS_RD32(kept + w), 0u, 0u);
            return false;
        }
    }
#if defined(TT_FW_PREFILL)
    // Under the prefill image a chain holds no index chunk of its stream: the job's block names none.
    settle((uint32_t)&c.position);
    return true;
#else
    uint32_t mask = 0;
    for (uint32_t i = 0; i < 2u; ++i) {
        const Dsv41NewChunk at = dsv41_new_chunk(n.entry, i);
        const uint32_t page = at.page - c.index_page < 2u ? c.index_pages[at.page - c.index_page] : 0u;
        if (page == 0u) {
            dsv41_loop_over(TT_DSV41_LOOP_PAGE, i, user, at.page, c.index_page, 0u, 0u);
            return false;
        }
        const TtDsv41DramChunk in = dsv41_index_page_chunk(page, at.chunk);
        if (first && (c.index_coord[i] != c.kv_coord[in.channel] || c.index_dram[i] != in.addr)) {
            dsv41_loop_over(TT_DSV41_LOOP_CHUNK, i, user, in.addr, c.index_dram[i], 0u, 0u);
            return false;
        }
        PHYS_WR32((uint32_t)&c.index_coord[i], c.kv_coord[in.channel]);
        PHYS_WR32((uint32_t)&c.index_dram[i], in.addr);
#if TT_DSV41_LOWLAT
        // A run's user writes no chunk itself: its run's key writer does.
        mask |= uint32_t(dsv41_loop_run_users() == 1u && at.place == own) << i;
#else
        mask |= uint32_t(at.place == own) << i;
#endif
    }
    if (first && c.index_mask != mask) {
        dsv41_loop_over(TT_DSV41_LOOP_CHUNK, 2u, user, mask, c.index_mask, 0u, 0u);
        return false;
    }
    PHYS_WR32((uint32_t)&c.index_mask, mask);
    settle((uint32_t)&c.index_mask);
    return true;
#endif
}

#if TT_DSV41_LOWLAT
// By heads a compress job's `keys` new entries of layer `layer` (TT_DSV41_PIECE_MADE), its own chip's writes
// acknowledged: its entries' slots with their line, down the AG8 to the copies on the block's other chips.
static void dsv41_made_out(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c, uint32_t keys,
                           uint32_t layer) {
    const uint32_t user = dsv41_compress_step.user, e = dsv41_compress_entry0(c), last = e + (keys ? keys - 1u : 0u);
    const uint32_t bytes = dsv41_made_piece_bytes(c.rows);
    const volatile uint32_t *table = (const volatile uint32_t *)c.table_addr;
    volatile TtDsv41MadeLine &l =
        *(volatile TtDsv41MadeLine *)(c.entries_addr + bytes - uint32_t(sizeof(TtDsv41MadeLine)));
    l.entry = e;
    l.keys = keys;
    l.page[0] = table[e / TT_DSV41_KV_PAGE_ENTRIES];
    l.page[1] = table[last / TT_DSV41_KV_PAGE_ENTRIES];
    settle((uint32_t)&l.page[1]);
    dsv41_send_chunks(job, user, layer, TT_DSV41_PIECE_MADE, user, c.entries_addr, bytes, 1u, 0u);
}

#endif
// A scanner's compress job (its TtDsv41CompressStep dsv41_compress_step) of pass `pass`, its
// slabs in: its block of the step and the pass's weights from DRAM channel `coord`, the pass's wk, its rows, then the
// job's body on the member's math server; its clocks at its begin, reads, rows and end to its cycles_addr, the one
// at its pair's state (dsv41_compress_pair_in) past its new entries' scan's two. Its new keys' count kept for the KEYS
// pieces, and its line of layer `nonce` left (TT_DSV41_COMPRESS_RAN_ADDR).
static uint32_t dsv41_compress_keys;
static bool dsv41_compress_ran;
static void dsv41_compress_job(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t nonce, uint32_t pass) {
    const TtDsv41CompressStep &d = dsv41_compress_step;
    const volatile TtDsv41CompressJob &c = *(const volatile TtDsv41CompressJob *)TT_DSV41_COMPRESS_JOB_ADDR;
    const uint32_t begin = wall_clock();
    const uint32_t user_rows = dsv41_job_shape.user_rows;
    mvmul_read_strip(DramRef{coord, 0u}, d.extras, dsv41_compress_extras_bytes(user_rows), TT_DSV41_COMPRESS_JOB_ADDR,
                     DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    if (!dsv41_compress_job_ok(c) || c.passes != 1u || c.rows != user_rows ||
        d.user >= dsv41_job_shape.chip_rows / user_rows || d.earlier > d.user ||
        2u * d.earlier >= dsv41_keys_pieces(user_rows)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    dsv41_keys_line();
    if ((job.step_ends & TT_DSV41_STEP_LOOP) && !dsv41_compress_loop(job, c, coord)) {
        return;
    }
    const uint32_t layer = dsv41_table_row(job, pass), weights = d.weights + layer * TT_DSV41_COMPRESS_WEIGHTS_BYTES;
    mvmul_read_strip(DramRef{coord, 0u}, weights, TT_DSV41_HEAD_DIM * 4u, c.norm_addr, DSV41_SHARED_POLL_ID);
    mvmul_read_strip(DramRef{coord, 0u}, weights + TT_DSV41_HEAD_DIM * 4u, TT_DSV41_INDEX_DIM * 4u, c.knorm_addr,
                     DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    const uint32_t read = wall_clock();
    PHYS_WR32((uint32_t)&c.wk_dram, c.wk_dram + layer * d.wk_bytes);
    dsv41_compress_rows(c);
    if (c.ratio == 2u) {
        dsv41_compress_scales(c);
    }
    const uint32_t rows = wall_clock();
    const uint32_t left = dsv41_compress_tail(c);
    if (!dsv41_compress_pair_in(job, c, nonce)) {
        return;
    }
    const uint32_t paired = wall_clock();
    dsv41_compress_keys = dsv41_compress_pass(c, left);
#if TT_DSV41_LOWLAT
    if (dsv41_job_heads() || dsv41_turn_now(job, d.turn)) {
        dsv41_made_out(job, c, dsv41_compress_keys, nonce);
    }
#endif
    dsv41_compress_ran = true;
    PHYS_WR32(TT_DSV41_COMPRESS_RAN_ADDR + 4u, dsv41_compress_keys);
    PHYS_WR32(TT_DSV41_COMPRESS_RAN_ADDR + 8u, c.index_addr);
    store_settled(TT_DSV41_COMPRESS_RAN_ADDR, nonce);
    PHYS_WR32(c.cycles_addr, begin);
    PHYS_WR32(c.cycles_addr + 4u, read);
    PHYS_WR32(c.cycles_addr + 8u, rows);
    PHYS_WR32(c.cycles_addr + 12u, wall_clock());
    PHYS_WR32(c.cycles_addr + 24u, paired);
}

// A scanner's compress job of layer `layer` once its slabs are in: whether it has run. A failed job is
// not run again.
static bool dsv41_compress_ready(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t layer, uint32_t pass) {
    if (!dsv41_compress_ran && !dsv41_job_failed() && dsv41_compress_slabs_in(layer)) {
        dsv41_compress_job(job, coord, layer, pass);
    }
    return dsv41_compress_ran;
}

// A scanner's compress step after its select, of layer `nonce`: done at once with no job; else the job,
// unless its new entries' scan ran it (dsv41_scan_new); then its new keys' KEYS pieces. Never done for a failed job,
// which sends none.
static bool dsv41_scan_compress(const volatile TtDsv41MoeJob &job, uint32_t coord, uint32_t nonce, uint32_t pass) {
    const TtDsv41CompressStep &d = dsv41_compress_step;
    if (d.extras == 0u) {
        return true;
    }
    if (!dsv41_compress_ready(job, coord, nonce, pass) || dsv41_job_failed()) {
        return false;
    }
    dsv41_compress_ran = false;
    const volatile TtDsv41CompressJob &c = *(const volatile TtDsv41CompressJob *)TT_DSV41_COMPRESS_JOB_ADDR;
#if defined(TT_FW_PREFILL)
    pf_entries_out(job, c, d.user, dsv41_compress_keys, nonce);
#else
    dsv41_keys_out(job, c, d.user - d.earlier, d.earlier, dsv41_compress_keys, nonce);
#endif
    return true;
}

// A run's earlier users' new keys of layer `layer` into the group at `group`, in order from its first
// entry: each user's from its compressor scanner once that job's line shows the layer (polled with the scanner's
// result DSV41_RUN_POLL_CYCLES apart; a failed one ends the wait, TT_EP32_ERROR_PEER), through the job's scratch.
// Returns their count.
static uint32_t dsv41_run_keys_in(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c,
                                  uint32_t group, uint32_t layer) {
    const TtDsv41CompressStep &d = dsv41_compress_step;
    const uint32_t local = noc_local_coord(NOC0_BASE), base = dsv41_compress_stage(c);
    const uint32_t line = dsv41_compress_line(base), block = dsv41_run_stage(base, DSV41_RUN_KEYS_AT, c.index_addr);
    const volatile uint16_t *coords = dsv41_compressors_in(job, base);
    uint32_t before = 0;
    for (uint32_t v = d.user - d.earlier; v < d.user; ++v) {
        const uint32_t coord = coords[v];
        if (!dsv41_compress_wait(coord, base, 0u, layer)) {
            return before;
        }
        const uint32_t keys = PHYS_RD32(line + 4u);
        if (keys > c.rows || before + keys > TT_DSV41_INDEX_CHUNK_KEYS || PHYS_RD32(line + 8u) != c.index_addr) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return before;
        }
        noc_read(NOC0_BASE, local, coord, PHYS_RD32(line + 8u), block, dsv41_compress_keys_bytes(c.rows),
                 DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE();
        dsv41_index_keys_place(group, 0u, block, c.rows, before, keys);
        before += keys;
    }
    return before;
}

// BRISC: a step scanner's new entries (its ring job `scan`'s last segment, TT_DSV41_SCAN_NEW_GROUP), once
// its run is done: its user's compress job (on the member's state between scans; its slabs land about when the scan
// begins), the job's new keys into the segment's first chunk's first entries (past its run's earlier users',
// dsv41_run_keys_in), the segment's mask (row r sees entry e when (e + 1) ratio <= its position + 1), then the
// segment scanned as a job of its own and its slot counted for the select's TRISC0. Its clocks at its begin and end
// follow the job's at its cycles_addr.
static TtDsv41ScanJob dsv41_scan_new_job;
static void dsv41_scan_new(const volatile TtDsv41MoeJob &job, const volatile TtDsv41ScanJob &scan, uint32_t coord,
                           uint32_t layer, uint32_t pass) {
    const TtDsv41CompressStep &d = dsv41_compress_step;
    const volatile TtDsv41CompressJob &c = *(const volatile TtDsv41CompressJob *)TT_DSV41_COMPRESS_JOB_ADDR;
    const uint32_t segment = scan.segments_addr + (scan.segments - 1u) * uint32_t(sizeof(TtDsv41ScanSegment));
    const volatile TtDsv41ScanSegment &seg = *(const volatile TtDsv41ScanSegment *)segment;
    if (d.extras == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    while (!dsv41_compress_ready(job, coord, layer, pass)) {
        if (dsv41_job_failed()) {
            return;
        }
    }
    const uint32_t keys = dsv41_compress_keys, e0 = dsv41_compress_entry0(c);
    const uint32_t before = d.earlier ? dsv41_run_keys_in(job, c, seg.keys_addr, layer) : 0u;
    if (dsv41_job_failed()) {
        return;
    }
    // A looped launch's later step's first entry is the job's own; its first step's is the
    // host's too.
    if ((job.step_ends & TT_DSV41_STEP_LOOP) && seg.first_position != e0 - before) {
        if (dsv41_steps_done(job.step_ends) == 0u) {
            const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
            dsv41_loop_over(TT_DSV41_LOOP_FIRST, own, dsv41_place_user(own, d.user), e0 - before, seg.first_position,
                            0u, 0u);
            return;
        }
        PHYS_WR32((uint32_t)&seg.first_position, e0 - before);
    }
    if (seg.first_position != e0 - before || seg.chunk_stride != TT_DSV41_INDEX_CHUNK_KEYS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    dsv41_index_keys_place(seg.keys_addr, 0u, c.index_addr, c.rows, before, keys);
    volatile TtDsv41ScanMask &m = *(volatile TtDsv41ScanMask *)seg.mask_addr;
    m.groups = 1u;
    m.lo = e0 - before;
    for (uint32_t r = 0; r < TT_DSV41_MAX_USER_ROWS; ++r) {
        const uint32_t seen = r < c.rows ? (c.position + r + 1u) / c.ratio : e0;
        m.hi[r] = seen < e0 + keys ? seen : e0 + keys;
    }
    TtDsv41ScanJob &n = dsv41_scan_new_job;
    copy_words(&n, &scan, sizeof(n));
    n.segments_addr = segment;
    n.segments = 1u;
    n.ring_groups = 0u;
    n.staged_addr = 0u;
    n.spill_stages = 0u;
    settle((uint32_t)&n + uint32_t(sizeof(n)) - 4u);
    Dsv41ScanFetch fetch = dsv41_scan_prefetch(n);
    dsv41_scan_run(n, fetch);
    store_settled(scan.slots_addr, dsv41_scan_run_groups(scan) + 1u);
    PHYS_WR32(c.cycles_addr + 16u, begin);
    PHYS_WR32(c.cycles_addr + 20u, wall_clock());
}

#if TT_DSV41_LOWLAT
// The new keys a looped launch's key writer's own chip's words give place q's run's user v (a pair's slot): what its
// piece's line and its flag's line both hold.
static Dsv41NewKeys dsv41_loop_new_keys(uint32_t q, uint32_t v) {
    const uint32_t rows = dsv41_job_shape.user_rows;
    return dsv41_rows_new_keys(dsv41_loop_positions[q] + v * rows, rows, dsv41_loop_ratio);
}
#endif

// Whether place q's KEYS piece's line `l` is the one a looped launch's key writer's own chip's words give:
// the sender took its user's position from its chip's words, and a piece of another entry or count is
// two chips apart, which fails the job (TT_DSV41_LOOP_PIECE).
#if TT_DSV41_LOWLAT
static bool dsv41_keys_line_own(const volatile TtDsv41KeysLine &l, uint32_t q, uint32_t v) {
    const Dsv41NewKeys own = dsv41_loop_new_keys(q, v);
#else
static bool dsv41_keys_line_own(const volatile TtDsv41KeysLine &l, uint32_t q) {
    const Dsv41NewKeys own = dsv41_rows_new_keys(dsv41_loop_positions[q], dsv41_job_shape.user_rows, dsv41_loop_ratio);
#endif
    if (l.entry == own.entry && l.keys == own.keys) {
        return true;
    }
    dsv41_loop_over(TT_DSV41_LOOP_PIECE, q, dsv41_place_user(q, dsv41_compress_step.user), own.entry, l.entry, own.keys,
                    l.keys);
    return false;
}

#if !defined(TT_FW_PREFILL)
// Whether the KEYS flag line at `flag` is of the piece a looped launch's key writer's own words give for place q. A
// place's piece comes only while its user's keys fall in this shard, so a flag can lie from an earlier launch, and that
// launch's nonce of the same step and layer can be this one's: its piece was another entry's. Decode's.
#if TT_DSV41_LOWLAT
static bool dsv41_keys_flag_own(uint32_t flag, uint32_t q, uint32_t v) {
    const Dsv41NewKeys own = dsv41_loop_new_keys(q, v);
#else
static bool dsv41_keys_flag_own(uint32_t flag, uint32_t q) {
    const Dsv41NewKeys own = dsv41_rows_new_keys(dsv41_loop_positions[q], dsv41_job_shape.user_rows, dsv41_loop_ratio);
#endif
    return PHYS_RD32(flag + 4u) == own.entry && PHYS_RD32(flag + 8u) == own.keys;
}
#endif

// A key writer's KEYS piece i of place q of layer `nonce`, once its flag shows the layer: its keys
// read-modify-written into their chunk through dsv41_keys_chunk, acknowledged. False while it is not in.
static bool dsv41_keys_piece(uint32_t q, uint32_t i, uint32_t nonce) {
    const uint32_t c = i % 2u, user_rows = dsv41_job_shape.user_rows;
    if (i >= dsv41_keys_pieces(user_rows)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return true;
    }
    const uint32_t slot = dsv41_keys_slot(user_rows, q, i), chunk = dsv41_keys_chunk(user_rows);
    if (PHYS_RD32(dsv41_keys_flag(user_rows, q, i)) != nonce) {
        return false;
    }
#if !defined(TT_FW_PREFILL)
#if TT_DSV41_LOWLAT
    if (dsv41_loop_ratio && !dsv41_keys_flag_own(dsv41_keys_flag(user_rows, q, i), q, i / 2u)) {
#else
    if (dsv41_loop_ratio && !dsv41_keys_flag_own(dsv41_keys_flag(user_rows, q, i), q)) {
#endif
        return false;
    }
#endif
    const volatile TtDsv41KeysLine &l = *(const volatile TtDsv41KeysLine *)slot;
    if (l.keys == 0u || l.keys > user_rows || dsv41_index_key_chunks(l.entry, l.keys) <= c) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return true;
    }
#if TT_DSV41_LOWLAT
    if (dsv41_loop_ratio && !dsv41_keys_line_own(l, q, i / 2u)) {
#else
    if (dsv41_loop_ratio && !dsv41_keys_line_own(l, q)) {
#endif
        return true;
    }
    mvmul_read_strip(DramRef{l.coord, l.dram}, 0u, TT_DSV41_INDEX_CHUNK_BYTES, chunk, DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    dsv41_index_keys_place(chunk, c, slot + uint32_t(sizeof(TtDsv41KeysLine)), user_rows, l.entry, l.keys);
    FENCE();
    noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), l.coord, l.dram, chunk, TT_DSV41_INDEX_CHUNK_BYTES,
                      DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    return true;
}

// A key writer's layer `nonce`: each KEYS piece its TtDsv41CompressStep expects, one at a time (so a
// run's pieces of a chunk each find the ones before them); done once every one is written.
static bool dsv41_scan_keys(uint32_t nonce) {
    const TtDsv41CompressStep &d = dsv41_compress_step;
    FENCE(); // The pieces land behind the data cache.
    bool done = true;
    for (uint32_t w = 0; w < 2u; ++w) {
        for (uint32_t bits = d.keys[w] & ~dsv41_keys_written[w]; bits; bits &= bits - 1u) {
            const uint32_t b = 32u * w + uint32_t(__builtin_ctz(bits));
            if (dsv41_keys_piece(b / TT_DSV41_KEYS_PIECES, b % TT_DSV41_KEYS_PIECES, nonce)) {
                dsv41_keys_written[w] |= bits & -bits;
                dsv41_keys_line();
            }
        }
        done = done && dsv41_keys_written[w] == d.keys[w];
    }
    if (!done) {
        return false;
    }
    dsv41_keys_written[0] = 0u;
    dsv41_keys_written[1] = 0u;
    return true;
}

// The unit's append tile from its user's first `rows` rows' entries (dsv41_run_entry: a run's first
// `earlier` its earlier users'), on BRISC: Dst cleared, each entry through SrcA (a face an UNPACR) a chunk
// a MOVA2D, chunk c of row j to Dst row 128 (c / 8) + 16 (c % 8) + j, each block's 128 rows then packed BFP8 as one
// run (the section's [chunk][position] exponents, then datums); the step's state back.
static void dsv41_append_tile(uint32_t earlier, uint32_t rows) {
    constexpr uint32_t faces = TT_DSV41_ATTN_CHUNKS / 16u, block_rows = TT_DSV41_ATTN_BLOCK_CHUNKS * 16u;
    static_assert(TT_DSV41_APPEND_TILES == 1u && TT_DSV41_ATTN_BLOCKS * block_rows <= 512u, "Dst's FP32 rows");
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(DataFormat::BFP8, 16u, 16u, faces, false, false);
    unpack0_destination(16u);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    for (uint32_t j = 0; j < rows; ++j) {
        TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, dsv41_run_entry(dsv41_job_shape.user_rows, earlier, j));
        for (uint32_t f = 0; f < faces; ++f) {
            unpack_bf16_to_srca_block(f);
            for (uint32_t r = 0; r < 16u; ++r) {
                const uint32_t c = 16u * f + r;
                tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 0u,
                                                c / TT_DSV41_ATTN_BLOCK_CHUNKS * block_rows +
                                                    c % TT_DSV41_ATTN_BLOCK_CHUNKS * 16u + j));
            }
            TTI_CLEARDVALID(1u, 0u);
        }
    }
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    pack_bfp8_config(block_rows * 16u);
    for (uint32_t b = 0; b < TT_DSV41_ATTN_BLOCKS; ++b) {
        pack_dst_rows(b * block_rows, block_rows,
#if TT_DSV41_LOWLAT
                      dsv41_ul().append + b * TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_ATTN_BLOCKS, 32u);
#else
                      TT_DSV41_UNIT_APPEND_ADDR + b * TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_ATTN_BLOCKS, 32u);
#endif
    }
    FENCE();
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// x into spans (TtDsv41SpansJob): unpacker 0 a row's K chunk an UNPACR (X 16, Y the slice's K chunks, Z a router
// section's rows) into 16-bit Dst at its span's row (BFP8 unpacks to Dst only as BF16); the packer the spans as BFP8,
// a section a run.
static void spans_setup() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP8, 16u, TT_DSV41_ROUTER_CHUNKS, TT_DSV41_ROUTER_ROWS, false, true);
    unpack0_destination(16u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 15u, 0u);
    pack_source_y_stride(32u);
}

// K chunks [first, first + chunks) of every row into Dst from row 0, [chunk][block][row]: each router section's rows
// (2 blocks) of a K chunk in turn. The UNPACRs take ADCs `adc`, the issuing thread's, which its SETADCs set.
template<uint32_t adc> static void spans_unpack_batch(uint32_t input, uint32_t rows, uint32_t first, uint32_t chunks) {
    constexpr uint32_t section_blocks = TT_DSV41_ROUTER_ROWS / 16u;
    const uint32_t blocks = rows / 16u;
    for (uint32_t s = 0; s < rows / TT_DSV41_ROUTER_ROWS; ++s) {
        TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, input + s * TT_DSV41_ROUTER_X_BYTES);
        for (uint32_t c = 0; c < chunks; ++c) {
            tensix_instruction(TT_OP_SETADC(1u, 0u, 1u, first + c));
            TTI_SETADC(1u, 0u, 2u, 0u);
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (c * blocks + s * section_blocks) * 16u));
#pragma GCC unroll 32
            for (uint32_t r = 0; r < TT_DSV41_ROUTER_ROWS; ++r) {
                TTI_UNPACR(0u, 0x41u, 0u, 0u, adc, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
    }
}

// A place's slice of `rows` rows in the router sections at `input` to its two gate/up x sections at `output`, in Dst
// batches of dsv41_spans_batch_chunks K chunks, each section's batches one pack run.
// Issue-bound: aligned so that code elsewhere does not move its loops (about 2% measured).
template<uint32_t adc>
[[gnu::noinline, gnu::aligned(64)]] static void dsv41_spans(uint32_t input, uint32_t output, uint32_t rows) {
    constexpr uint32_t section = TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS, n = TT_DSV41_ROUTER_ROWS;
    // By rows / n - 1: the derivation divides, too slow on BRISC each pass.
    constexpr uint32_t batch_chunks[] = {dsv41_spans_batch_chunks(n), dsv41_spans_batch_chunks(2u * n),
                                         dsv41_spans_batch_chunks(3u * n), dsv41_spans_batch_chunks(4u * n)};
    static_assert(TT_DSV41_SHARED_TILE_ROWS == 4u * n);
    const uint32_t chunks = batch_chunks[rows / n - 1u], batch_rows = chunks * rows;
    const uint32_t bytes = dsv41_shared_x_section_bytes(section, rows / 16u);
    pack_bfp8_config(section * rows * 16u);
    cfg(18, 0u); // pack: 16-bit Dst
    for (uint32_t o = 0; o < TT_DSV41_ROUTER_CHUNKS / section; ++o) {
        set_base_cfg(L1Base::Pack, output + o * bytes);
        for (uint32_t first = 0; first < section; first += chunks) {
            spans_unpack_batch<adc>(input, rows, o * section + first, chunks);
            TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
            if (first + chunks < section) {
                pack_dst_quads_open(0u, batch_rows);
            } else {
                pack_dst_quads(0u, batch_rows);
            }
            wait_tensix(WAIT_PACK);
        }
    }
}

#if defined(TT_FW_PREFILL)
#include "prefill/dsv41_hc_dots_fw.cpp"
#endif
#include "decode/dsv41_bench_fw.cpp"

#include "decode/dsv41_engram_fw.cpp"
// The drafter's owners run after the lookups, on their initiator and ids.
#include "decode/dsv41_draft_fw.cpp"
#if defined(TT_FW_PREFILL)
// Prefill ends one token short: its image holds no head, and a job that asks for
// one fails.
static bool dsv41_head_ring(const volatile TtDsv41MoeJob &, ByteRing &) {
    return false;
}
static void dsv41_head(const volatile TtDsv41MoeJob &, ByteRing &) {}
static void dsv41_owner_head(const volatile TtDsv41OwnerJob &) {
    ep32_fail(TT_EP32_ERROR_JOB);
}
// The prefill image's member stores nothing at its end of a looped launch's step: its team's taken word is put back
// by its chip's dealer at the next step's start (pf_step_begin). The owner's hook, dsv41_owner_lines_next, is in
// dsv41_prefill_fw.cpp.
static void dsv41_member_end(const volatile TtDsv41MoeJob &, uint32_t, uint32_t) {}
#else
// The head's relays of x at a router tile in the launch's steps before the one a member runs: one a step with a head.
[[gnu::noinline]] static uint32_t dsv41_head_relays_before(const volatile TtDsv41MoeJob &job) {
    return dsv41_before(job.step_ends, [](uint32_t kind) {
        return dsv41_kind_job<TtDsv41MoeJob>(kind).step_ends & TT_DSV41_STEP_HEAD ? 1u : 0u;
    });
}
#include "decode/dsv41_head_fw.cpp"
#endif

static_assert(TT_FW_IMAGE_LIMIT == TT_DSV41_IMAGE_END, "rules.py links the dsv41 image below the owners' L1");
static_assert(TT_FW_MEMBER_LIMIT == TT_DSV41_MEMBER_IMAGE_END,
              "rules.py links the dsv41 image's tail above the members' L1");

// The jobs no member tile runs (dsv41_member_kind) but the owners' (dsv41_owner_run) and the benches'
// (dsv41_bench_run), the pump hub among them; false for any other kind. The first function of the image's tail
// (rules.py, brisc.ld), which a member's L1 does not hold: the members' code reaches it only as __tail_entry, the
// linker's symbol, so the build's split (tools/image_tail.py) leaves in the tail whatever only these jobs call. Not
// marked against inlining as the other entries are: the prefill image's entry calls it, on purpose.
extern "C" bool dsv41_tail_run(uint32_t kind, const volatile uint32_t *job) {
    if (kind == TT_EP32_KIND_PUMP_HUB) {
        ep32_pump_hub(*(const volatile TtEp32PumpHubJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_HUB) {
        dsv41_hub(*(const volatile TtEp32PumpHubJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ROUTER_TILE) {
        dsv41_router_tile(*(const volatile TtDsv41RouterTileJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_COMPRESS) {
        dsv41_compress(*(const volatile TtDsv41CompressJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ENGRAM_FILL) {
        dsv41_engram_fill(*(const volatile TtDsv41EngramFillJob *)job);
#if defined(TT_FW_PREFILL) && !defined(TT_FW_UNIT_ROWS)
    } else if (kind == TT_EP32_KIND_DSV41_HC_DOT) {
        dsv41_hc_dot(*(const volatile TtDsv41HcDotJob *)job);
#endif
    } else {
        return false;
    }
    return true;
}
extern "C" bool __tail_entry(uint32_t kind, const volatile uint32_t *job);

#if defined(TT_FW_PREFILL)
static_assert(TT_FW_BENCH_START == TT_DSV41_NPF_PART_ADDR &&
                  TT_FW_BENCH_LIMIT == TT_DSV41_NPF_PART_ADDR + TT_DSV41_NPF_PART_BYTES,
              "rules.py links the prefill image's benches' part in the L1 for it");
#else
static_assert(TT_FW_BENCH_START == TT_DSV41_BENCH_PART_ADDR &&
                  TT_FW_BENCH_LIMIT == TT_DSV41_BENCH_PART_ADDR + TT_DSV41_BENCH_PART_BYTES,
              "rules.py links the dsv41 image's benches' part in the L1 for it");
#endif

// The jobs only a bench launches (dsv41_bench_kind); false for any other kind. The first function of the image's
// benches' part (rules.py, brisc.ld), which only such a job's tile holds: the rest of the image reaches it only as
// __bench_entry, the linker's symbol, so the build's split (tools/image_tail.py) places there all only these jobs
// call, and never inlined, as dsv41_owner_run. The prefill image (TT_FW_PREFILL) leaves these kinds out: a program of
// them loads decode's image (ep32_firmware_of). It keeps the tile test, whose float and dots cases are its own
// (run_ep32_chip_on), and holds next prefill's jobs here (npf_run, npf_fw.cpp), whose tiles have no low map.
#if defined(TT_FW_PREFILL)
static bool npf_run(uint32_t kind, const volatile uint32_t *job);
#endif
extern "C" [[gnu::noinline]] bool dsv41_bench_run(uint32_t kind, const volatile uint32_t *job) {
#if defined(TT_FW_PREFILL)
    if (npf_kind(kind)) {
        return npf_run(kind, job);
    }
    if (kind != TT_EP32_KIND_DSV41_TILE_TEST) {
        return false;
    }
    dsv41_tile_test(*(const volatile TtDsv41TileTestJob *)job);
    return true;
#else
#if defined(TT_FW_LOWLAT)
    // The low-latency image's benches' part holds the farm's jobs and has no room for every bench beside them. It
    // leaves out these, which no low-latency launch runs: their commands load decode's image.
    if (kind == TT_EP32_KIND_DSV41_MHC || kind == TT_EP32_KIND_DSV41_MHC_DOTS || kind == TT_EP32_KIND_DSV41_MHC_MIX ||
        kind == TT_EP32_KIND_DSV41_SFPU_GAP) {
        return false;
    }
#endif
    if (kind == TT_EP32_KIND_DSV41_MHC) {
        dsv41_mhc(*(const volatile TtDsv41MhcJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_MHC_DOTS) {
        dsv41_mhc_dots(*(const volatile TtDsv41MhcDotsJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_MHC_MIX) {
        dsv41_mhc_mix(*(const volatile TtDsv41MhcMixJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_HC_DOTS) {
        dsv41_hc_dots(*(const volatile TtDsv41HcDotsJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_CAST) {
        dsv41_cast_bench(*(const volatile TtDsv41CastJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_READ) {
        dsv41_read_bench(*(const volatile TtDsv41ReadJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_HC_ROW_DOTS) {
        dsv41_hc_row_dots(*(const volatile TtDsv41HcRowDotsJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ROUTER) {
        dsv41_router_bench(*(const volatile TtDsv41RouterJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ROUTER_SCORE) {
        dsv41_router_score_bench(*(const volatile TtDsv41RouterScoreJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ROUTER_TOP6) {
        dsv41_router_top6_bench(*(const volatile TtDsv41RouterTop6Job *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ROUTER_REDUCE) {
        dsv41_router_reduce_bench(*(const volatile TtDsv41RouterReduceJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_SHARED) {
        dsv41_shared_bench(*(const volatile TtDsv41SharedJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_SPANS) {
        dsv41_spans_bench(*(const volatile TtDsv41SpansJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ATTN) {
        dsv41_attn_bench(*(const volatile TtDsv41AttnJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_MERGE) {
        dsv41_merge_bench(*(const volatile TtDsv41MergeJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_KV) {
        dsv41_kv_bench(*(const volatile TtDsv41KvJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_GATHER) {
        dsv41_gather_bench(*(const volatile TtDsv41GatherJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_Q) {
        dsv41_q_bench(*(const volatile TtDsv41QJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_Q_REPACK) {
        dsv41_q_repack_bench(*(const volatile TtDsv41QRepackJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_Q_PACK) {
        dsv41_q_pack_bench(*(const volatile TtDsv41QPackJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_O_REPACK) {
        dsv41_o_repack_bench(*(const volatile TtDsv41ORepackJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_SCAN) {
        dsv41_scan_bench(*(const volatile TtDsv41ScanJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ENGRAM_HASH) {
        dsv41_engram_hash_bench(*(const volatile TtDsv41EngramHashJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_ENGRAM_GATE) {
        dsv41_engram_gate_bench(*(const volatile TtDsv41EngramGateJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_KTH) {
        dsv41_kth_bench(*(const volatile TtDsv41KthJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_LOGITS) {
        dsv41_logits_bench(*(const volatile TtDsv41LogitsJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_SAMPLE) {
        dsv41_sample_bench(*(const volatile TtDsv41SampleJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_SCAN_PULL) {
        dsv41_scan_pull_bench(*(const volatile TtDsv41ScanPullJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_HEAD_FILL) {
        dsv41_head_fill(*(const volatile TtDsv41HeadFillJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_SFPU_GAP) {
        dsv41_sfpu_gap(*(const volatile TtDsv41SfpuGapJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_TILE_TEST) {
        dsv41_tile_test(*(const volatile TtDsv41TileTestJob *)job);
#if TT_DSV41_LOWLAT
    } else if (kind == TT_EP32_KIND_DSV41_XSLICE_DOWN) {
        dsv41_xslice_down_bench(*(const volatile TtDsv41XsliceDownJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_XSLICE) {
        dsv41_xslice_bench(*(const volatile TtDsv41XsliceJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_XSLICE_TILE) {
        dsv41_xslice_tile(*(const volatile TtDsv41XsliceTileJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_XSLICE_SUM) {
        dsv41_xslice_sum(*(const volatile TtDsv41XsliceSumJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_FARM_TILE) {
        dsv41_farm_tile(*(const volatile TtDsv41FarmTileJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_FARM_SUM) {
        dsv41_farm_sum(*(const volatile TtDsv41FarmSumJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_FARM_RING) {
        dsv41_farm_ring(*(const volatile TtDsv41FarmRingJob *)job);
#endif
    } else {
        return false;
    }
    return true;
#endif
}
extern "C" bool __bench_entry(uint32_t kind, const volatile uint32_t *job);

static_assert(TT_FW_HIGH_START == TT_DSV41_MEMBER_HIGH_ADDR &&
                  TT_FW_HIGH_LIMIT == TT_DSV41_MEMBER_HIGH_ADDR + TT_DSV41_MEMBER_HIGH_BYTES,
              "rules.py links the dsv41 image's high part in a member's L1 for it");

// A member tile's job (dsv41_member_kind). The first function of the image's high part (rules.py, brisc.ld), which
// only a member's L1 holds: the rest of the image reaches it only as __high_entry, the linker's symbol, so the build's
// split (tools/image_tail.py) can place there whatever only this job calls. Never inlined, as dsv41_owner_run.
extern "C" [[gnu::noinline]] void dsv41_member_run(const volatile uint32_t *job) {
    const volatile TtDsv41MoeJob &member = *(const volatile TtDsv41MoeJob *)job;
    dsv41_steps(member, {TT_DSV41_MOE_BASES_ADDR, sizeof(TtDsv41Bases) / 4u}, dsv41_moe);
}
extern "C" void __high_entry(const volatile uint32_t *job);

static_assert(TT_FW_OWNER_START == TT_DSV41_OWNER_PART_ADDR &&
                  TT_FW_OWNER_LIMIT == TT_DSV41_OWNER_PART_ADDR + TT_DSV41_OWNER_PART_BYTES,
              "rules.py links the dsv41 image's owners' part in an owner's L1 for it");

// An owner tile's jobs (dsv41_owner_kind); false for any other kind. The first function of the image's owners' part
// (rules.py, brisc.ld), which only an owner's L1 holds: the rest of the image reaches it only as __owner_entry, the
// linker's symbol, so the build's split (tools/image_tail.py) places there all only these jobs call. Never inlined:
// a direct call would copy the owners' code into its caller's part unseen, and as a call it fails the split.
extern "C" [[gnu::noinline]] bool dsv41_owner_run(uint32_t kind, const volatile uint32_t *job) {
    if (kind == TT_EP32_KIND_DSV41_OWNER) {
        const volatile TtDsv41OwnerJob &owner = *(const volatile TtDsv41OwnerJob *)job;
        dsv41_steps(owner, {0u, 0u}, dsv41_owner);
    } else if (kind == TT_EP32_KIND_DSV41_ENGRAM_OWNER) {
        dsv41_engram_owner(*(const volatile TtDsv41EngramOwnerJob *)job);
    } else if (kind == TT_EP32_KIND_DSV41_RING_WRITE) {
        dsv41_ring_write_owner(*(const volatile TtDsv41RingWriteJob *)job);
    } else {
        return false;
    }
    return true;
}
extern "C" bool __owner_entry(uint32_t kind, const volatile uint32_t *job);

// The pump hub's and DeepSeek V4.1's jobs; false for any other kind.
static bool dsv41_run(uint32_t kind, const volatile uint32_t *job) {
    if (dsv41_owner_kind(kind)) {
        return __owner_entry(kind, job);
    }
#if defined(TT_FW_PREFILL)
    if (npf_kind(kind)) {
        return __bench_entry(kind, job);
    }
#endif
    if (dsv41_bench_kind(kind)) {
        return __bench_entry(kind, job);
    }
    if (!dsv41_member_kind(kind)) {
        return __tail_entry(kind, job);
    }
    __high_entry(job);
    return true;
}

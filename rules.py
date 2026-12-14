# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

def rules(ctx):
    # The bit-exact proxies fuse a multiply and add only where they call std::fma; GNU modes would let GCC fuse others.
    cxx = ctx.env.get('CXX', 'g++-12')
    compile_opts = [
        '-DTT_LAB_JSON_BLOCKS',
        '-O3', '-std=gnu++20', '-ffp-contract=off', '-I_out', '-Isrc',
        '-Wall', '-Wextra', '-Wpedantic', '-Wconversion', '-Wshadow', '-Werror', '-Wno-unused-parameter',
    ]
    if ctx.host.arch == 'x86_64':
        compile_opts += ['-march=x86-64-v3']

    sfpi_path = ctx.env.get('SFPI_PATH', ctx.path.expanduser('~/sfpi-7.76.0'))
    sfpi_gxx = f'{sfpi_path}/compiler/bin/riscv-tt-elf-g++'
    sfpi_objcopy = f'{sfpi_path}/compiler/bin/riscv-tt-elf-objcopy'

    dsl_kernels = ['gpt_oss_layer', 'gpt_oss_logits', 'gpt_oss_matvec']
    cpp_files = ['main.cpp', 'gpt_oss/gguf.cpp', 'gpt_oss/tokenizer.cpp', 'gpt_oss/tensor.cpp', 'gpt_oss/model.cpp',
                 'weights/requant.cpp', 'runtime/tt_backend.cpp', 'common/json.cpp', 'common/safetensors.cpp',
                 'weights/dsv41_weights.cpp', 'runtime/dsv41_images.cpp']
    o_files = []
    for file in cpp_files:
        src_file = f'src/{file}'
        o_file = f'_out/{file.rsplit("/", 1)[-1].replace(".cpp", ".o")}'
        d_file = o_file.replace('.o', '.d')
        inputs = [src_file]
        if file == 'runtime/tt_backend.cpp':
            inputs += ['_out/brisc.inc', '_out/dsl.inc', '_out/erisc_bench.inc', '_out/erisc_a2a.inc', '_out/erisc_ag.inc', '_out/erisc_xfer.inc', '_out/erisc_pump.inc', '_out/dram_bench.inc', '_out/mcast_stress.inc', '_out/ep32.inc', 'src/runtime/ep32.h', 'src/runtime/tt_ep32.cpp', 'src/gpt_oss/tt_ep32_attn.cpp', 'src/gpt_oss/tt_ep32_owner.cpp', 'src/gpt_oss/tt_ep32_moe.cpp', 'src/gpt_oss/tt_ep32_qkv.cpp', 'src/gpt_oss/tt_ep32_o.cpp', 'src/gpt_oss/tt_ep32_head.cpp', 'src/decode/tt_dsv41.cpp', 'src/decode/tt_dsv41_engram.cpp', 'src/decode/tt_dsv41_draft.cpp', 'src/decode/tt_dsv41_head.cpp', 'src/decode/tt_dsv41_sfpu_gap.cpp', 'src/decode/tt_dsv41_tile_test.cpp', 'src/fw/ckernel_ops.h', 'src/decode/tt_dsv41_row.cpp', 'src/decode/tt_dsv41_state.cpp', 'src/decode/tt_dsv41_load.cpp', 'src/prefill/tt_dsv41_prefill_load.cpp', 'src/prefill/tt_dsv41_prefill_make.cpp', 'src/npf/tt_npf_inplace_make.cpp', 'src/npf/tt_npf_inplace_state.cpp', 'src/npf/tt_npf_host_chain.cpp', 'src/decode/tt_dsv41_march.cpp', 'src/prefill/tt_dsv41_prefill_select.cpp', 'src/decode/tt_dsv41_draft_row.cpp', 'src/decode/tt_dsv41_draft_load.cpp', 'src/prefill/tt_dsv41_prefill.cpp', 'src/prefill/tt_dsv41_prefill_layer.cpp', 'src/prefill/tt_dsv41_pf_unit.cpp', 'src/prefill/dsv41_pf_unit.h', 'src/npf/tt_npf.cpp', 'src/npf/tt_npf_cast.cpp', 'src/npf/tt_npf_real.cpp', 'src/vision/tt_npf_tower.cpp', 'src/vision/npf_tower.h', 'src/npf/npf.h', 'src/npf/npf_plan.h', 'src/npf/npf_pairs.h', 'src/npf/npf_engram.h', 'src/npf/npf_place.h', 'src/npf/npf_state.h', 'src/npf/npf_live.h', 'src/npf/tt_npf_serve.cpp', 'src/prefill/tt_dsv41_prefill_scan8.cpp', 'src/prefill/tt_dsv41_sum_record.cpp', 'src/prefill/tt_dsv41_prefill_chain.cpp', 'src/prefill/dsv41_sum_record.h', 'src/decode/dsv41_route_counts.h', 'src/prefill/dsv41_prefill_map.h', 'src/decode/dsv41_dram.h', 'src/decode/dsv41_rope.h', 'src/decode/dsv41_engram.h', 'src/runtime/tt_pump.cpp', 'src/decode/dsv41.h', 'src/runtime/tt_eth.cpp', 'src/fw/eth_abi.h', 'src/runtime/tt_dram.cpp',
                       'src/probes/dram_bench.h', 'src/probes/mcast_stress.h', 'src/probes/tt_mcast_stress.cpp',
                       *[f'_out/dsl/{k}.hpp' for k in dsl_kernels]]
        # The dsv41 images' bytes are an object of their own: a firmware change does not compile the backend again.
        if file == 'runtime/dsv41_images.cpp':
            inputs += ['_out/dsv41.inc', '_out/dsv41_rows6.inc', '_out/dsv41_ctl.inc', '_out/dsv41_ll.inc',
                       '_out/dsv41_pairs.inc', '_out/dsv41_prefill_image.inc',
                       '_out/dsv41_prefill_u64.inc', 'src/decode/dsv41.h', 'src/prefill/dsv41_prefill_map.h']
        # The backend is one translation unit, most of a build: -O2 takes 21 s less of the build host than -O3 for 1% of
        # a step bench's host time (its hot kernels are tt_matvec.cpp's).
        opts = ['-O2'] if file == 'runtime/tt_backend.cpp' else []
        cmd = [cxx, *compile_opts, *opts, '-MMD', '-c', src_file, '-o', o_file]
        ctx.rule(o_file, inputs, cmd=cmd, depfile=d_file)
        o_files += [o_file]

    matvec_objects = []
    for isa in ('v3', 'v4'):
        obj = f'_out/tt_matvec_{isa}.o'
        ctx.rule(obj, 'src/runtime/tt_matvec.cpp',
                 cmd=[cxx, *compile_opts, f'-march=x86-64-{isa}', '-Wno-psabi', '-MMD',
                      '-c', 'src/runtime/tt_matvec.cpp', '-o', obj], depfile=obj.replace('.o', '.d'))
        matvec_objects.append(obj)
    o_files += matvec_objects

    # The chat completions server (tt-lab dsv41-serve): its objects' rules are below.
    o_files += ['_out/dsv41_serve.o', '_out/dsv41_chat.o', '_out/dsv41_http.o', '_out/dsv41_tokenizer.o',
                '_out/dsv41_prefix.o', '_out/dsv41_grammar.o', '_out/dsv41_sample.o', '_out/dsv41_galaxy.o',
                '_out/dsv41_handoff.o', '_out/dsv41_kv_share.o', '_out/dsv41_front.o', '_out/dsv41_reply_reuse.o']
    # The host image tower (tt-lab dsv41-tower-bench): its kernels are one source built in
    # AVX-512 with BF16 dot products and as their one-lane model.
    tower_kernels = {'avx512': ['-DDSV41_TOWER_LANES=16', '-mavx512f', '-mavx512bw', '-mavx512vl', '-mavx512dq',
                                '-mavx512bf16'],
                     'model': ['-DDSV41_TOWER_LANES=1']}
    tower_objects = ['_out/dsv41_tower.o', *[f'_out/dsv41_tower_kernels_{kind}.o' for kind in tower_kernels]]
    ctx.rule('_out/dsv41_tower.o', 'src/vision/dsv41_tower.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/vision/dsv41_tower.cpp', '-o', '_out/dsv41_tower.o'],
             depfile='_out/dsv41_tower.d')
    for kind, flags in tower_kernels.items():
        obj = f'_out/dsv41_tower_kernels_{kind}.o'
        ctx.rule(obj, 'src/vision/dsv41_tower_kernels.cpp',
                 cmd=[cxx, *compile_opts, *flags, '-MMD', '-c', 'src/vision/dsv41_tower_kernels.cpp', '-o', obj],
                 depfile=obj.replace('.o', '.d'))
    o_files += tower_objects
    # The tower as a server (tt-lab dsv41-tower-serve).
    ctx.rule('_out/dsv41_tower_serve.o', 'src/vision/dsv41_tower_serve.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/vision/dsv41_tower_serve.cpp', '-o', '_out/dsv41_tower_serve.o'],
             depfile='_out/dsv41_tower_serve.d')
    o_files += ['_out/dsv41_tower_serve.o']
    # A request's image as the tower takes it (tt-lab dsv41-image-check).
    ctx.rule('_out/dsv41_image.o', 'src/vision/dsv41_image.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/vision/dsv41_image.cpp', '-o', '_out/dsv41_image.o'],
             depfile='_out/dsv41_image.d')
    o_files += ['_out/dsv41_image.o']
    # Recorded chat requests as prompt ids (tt-lab npf-ids), by the server's own calls.
    ctx.rule('_out/npf_ids.o', 'src/npf/npf_ids.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/npf/npf_ids.cpp', '-o', '_out/npf_ids.o'],
             depfile='_out/npf_ids.d')
    o_files += ['_out/npf_ids.o']
    # Recorded requests as a pipeline's passes, counted (tt-lab npf-replay).
    ctx.rule('_out/npf_replay.o', 'src/npf/npf_replay.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/npf/npf_replay.cpp', '-o', '_out/npf_replay.o'],
             depfile='_out/npf_replay.d')
    o_files += ['_out/npf_replay.o']
    target = '_out/tt-lab'
    ctx.rule(target, o_files, cmd=[cxx, *compile_opts, *o_files, '-o', target, '-ldl', '-pthread'])

    # DeepSeek V4.1's tokenizer (src/serve/dsv41_tokenizer.cpp).
    ctx.rule('_out/dsv41_tokenizer.o', 'src/serve/dsv41_tokenizer.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_tokenizer.cpp', '-o', '_out/dsv41_tokenizer.o'],
             depfile='_out/dsv41_tokenizer.d')

    # DeepSeek V4.1's chat template and completion parse (src/serve/dsv41_chat.cpp).
    ctx.rule('_out/dsv41_chat.o', 'src/serve/dsv41_chat.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_chat.cpp', '-o', '_out/dsv41_chat.o'],
             depfile='_out/dsv41_chat.d')

    # The reply-reuse measurement (src/serve/dsv41_reply_reuse.cpp).
    ctx.rule('_out/dsv41_reply_reuse.o', 'src/serve/dsv41_reply_reuse.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_reply_reuse.cpp', '-o', '_out/dsv41_reply_reuse.o'],
             depfile='_out/dsv41_reply_reuse.d')

    # DeepSeek V4.1's prefix index (src/serve/dsv41_prefix.cpp).
    ctx.rule('_out/dsv41_prefix.o', 'src/serve/dsv41_prefix.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_prefix.cpp', '-o', '_out/dsv41_prefix.o'],
             depfile='_out/dsv41_prefix.d')

    # DeepSeek V4.1's hand-off of a user's state between two hosts (src/serve/dsv41_handoff.cpp).
    # Its target holds the forms' cache (src/serve/dsv41_grammar.h), which reads a compiled form's header.
    ctx.rule('_out/dsv41_handoff.o', 'src/serve/dsv41_handoff.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_handoff.cpp', '-o', '_out/dsv41_handoff.o'],
             depfile='_out/dsv41_handoff.d')

    # Model-agnostic CPU KV sharing store, TCP server, and multi-peer client (src/serve/dsv41_kv_share.cpp).
    ctx.rule('_out/dsv41_kv_share.o', 'src/serve/dsv41_kv_share.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_kv_share.cpp', '-o', '_out/dsv41_kv_share.o'],
             depfile='_out/dsv41_kv_share.d')

    # DeepSeek V4.1's sampling filters (src/serve/dsv41_sample.cpp).
    ctx.rule('_out/dsv41_sample.o', 'src/serve/dsv41_sample.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_sample.cpp', '-o', '_out/dsv41_sample.o'],
             depfile='_out/dsv41_sample.d')

    # DeepSeek V4.1's grammar compiler (src/serve/dsv41_grammar.cpp).
    ctx.rule('_out/dsv41_grammar.o', 'src/serve/dsv41_grammar.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_grammar.cpp', '-o', '_out/dsv41_grammar.o'],
             depfile='_out/dsv41_grammar.d')

    # The DeepSeek V4.1 server's HTTP on buffers: a request's head and the writers (src/serve/dsv41_http.cpp).
    ctx.rule('_out/dsv41_http.o', 'src/serve/dsv41_http.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_http.cpp', '-o', '_out/dsv41_http.o'],
             depfile='_out/dsv41_http.d')

    # The Galaxy device behind the DeepSeek V4.1 server (src/serve/dsv41_galaxy.cpp).
    ctx.rule('_out/dsv41_galaxy.o', 'src/serve/dsv41_galaxy.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_galaxy.cpp', '-o', '_out/dsv41_galaxy.o'],
             depfile='_out/dsv41_galaxy.d')

    # The DeepSeek V4.1 chat completions server (src/serve/dsv41_serve.cpp).
    ctx.rule('_out/dsv41_serve.o', 'src/serve/dsv41_serve.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_serve.cpp', '-o', '_out/dsv41_serve.o'],
             depfile='_out/dsv41_serve.d')

    ctx.rule('_out/dsv41_front.o', 'src/serve/dsv41_front.cpp',
             cmd=[cxx, *compile_opts, '-MMD', '-c', 'src/serve/dsv41_front.cpp', '-o', '_out/dsv41_front.o'],
             depfile='_out/dsv41_front.d')

    sfpi_opts = [
        '-O2', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
        '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics',
        '-ffreestanding', '-fno-builtin', '-ffp-contract=fast',
        '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei', '-mabi=ilp32f',
    ]
    ctx.rule('_out/kernels_sfpu.inc', ['src/fw/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/fw/kernels.sfpu', '-o', '_out/kernels_sfpu.inc'])
    ctx.rule('_out/kernels_sfpu.effects', ['src/fw/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/fw/kernels.sfpu', '--effects', '-o', '_out/kernels_sfpu.effects'])
    ctx.rule('_out/brisc.elf', ['src/fw/brisc_entry.S', 'src/fw/brisc.cpp', 'src/fw/brisc.ld', '_out/kernels_sfpu.inc'],
             cmd=[sfpi_gxx, *sfpi_opts, '-I_out', '-Isrc', '-MMD', '-MF', '_out/brisc.d', '-nostdlib',
                  '-Wl,-T,src/fw/brisc.ld', '-Wl,--defsym=__image_limit=0x6000', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/brisc.elf', 'src/fw/brisc_entry.S', 'src/fw/brisc.cpp'],
             depfile='_out/brisc.d')
    ctx.rule('_out/brisc.bin', '_out/brisc.elf',
             cmd=[sfpi_objcopy, '-O', 'binary', '_out/brisc.elf', '_out/brisc.bin'])
    ctx.rule('_out/brisc.inc', '_out/brisc.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc.inc"])
    # EP32 image (ep32.h): brisc.cpp's BRISC kernels under the EP32 entry point, which uses only some of them. It
    # leaves the main image's control block (TT_L1_SENTINEL_ADDR) alone, so its text may run on over it, up to its own
    # data (TT_BFP8_STAGE_L1_ADDR and up).
    # The dsv41 image: the same sources with only the pump hub's and DeepSeek V4.1's jobs (TT_FW_DSV41), linked below
    # TT_DSV41_IMAGE_END (dsv41.h), where its owners' L1 starts. Its tail is what only dsv41_tail_run's jobs reach
    # (tools/image_tail.py finds it, _out/dsv41.tail lists it), linked after the rest, which ends below
    # TT_DSV41_MEMBER_IMAGE_END, where the L1 of a member, loaded without the tail, starts. Its high part is
    # dsv41_member_run and the largest of what only it reaches that fit a member's L1 from TT_DSV41_MEMBER_HIGH_ADDR,
    # where only a member is loaded with it. Of the tail, a part is all only its entry reaches, linked in the L1 its
    # kinds' tiles have free and loaded on them alone: the owners' (dsv41_owner_run) from TT_DSV41_OWNER_PART_ADDR
    # and the benches' (dsv41_bench_run) from TT_DSV41_BENCH_PART_ADDR.
    # _out/dsv41.ends has the three ends, then a part's each, and the bytes free under each.
    # It is built once a rows-a-user (TT_FW_USER_ROWS: dsv41 for 4, dsv41_rows6 for 6), each holding the scan slot's
    # code for its kept rows alone; a launch loads the one of its rows. Sources, limits and entries are one tuple, and
    # tools/image_tail.py same checks that two images hold to the same limits and data.
    dsv41_parts = (('owner', '0x6C000', '0x7C000', 'dsv41_owner_run'),
                   ('bench', '0x60000', '0x6C000', 'dsv41_bench_run'))
    # An owner tile's Tensix is its TRISC1's alone (dsv41.h, the ring rows' writer): what its other cores run, BRISC's
    # jobs, TRISC0 and NCRISC's two, holds no Tensix instruction (tools/tensix_free.py), or the image is not built.
    dsv41_tensix_free = ('dsv41_owner_run', 'dsv41_owner_tx_main', 'dsv41_hc_cast_main', 'dsv41_dealer_main')
    # The prefill image's dealer is its own (dsv41_prefill_fw.cpp), in place of decode's. An owner's Tensix there is
    # its TRISC2's alone, the hc mixes' (dsv41_sum_record.h): the same cores hold none.
    prefill_tensix_free = (*dsv41_tensix_free[:3], 'dsv41_pf_dealer_main')
    tensix_free = {'dsv41_prefill_image': prefill_tensix_free, 'dsv41_prefill_u64': prefill_tensix_free}
    dsv41 = (['src/decode/dsv41_fw.cpp', 'src/decode/dsv41_engram_fw.cpp', 'src/decode/dsv41_draft_fw.cpp', 'src/decode/dsv41_head_fw.cpp', 'src/decode/dsv41_math_fw.cpp', 'src/decode/dsv41_sum_fw.cpp', 'src/decode/dsv41_router_fw.cpp', 'src/decode/dsv41_attn_fw.cpp', 'src/decode/dsv41_bench_fw.cpp', 'src/decode/dsv41.h', 'src/decode/dsv41_dram.h', 'src/decode/dsv41_engram.h'], ['-DTT_FW_EP32', '-DTT_FW_DSV41'], '0x44000',
             ('0x36940', 'dsv41_tail_run', '0xD8000', '0xDE000', 'dsv41_member_run', dsv41_parts))
    images = {'ep32': ([], ['-DTT_FW_EP32'], '0x18000', None)}
    # dsv41_ctl is dsv41 with the step bench's controls' switches (TT_FW_STEP_CONTROL, dsv41.h TtDsv41StepControl):
    # only `dsv41-step-bench --control` loads it, and no served image holds a switch.
    # dsv41_ll is dsv41 with the low-latency track's code (TT_FW_LOWLAT, dsv41.h TT_DSV41_LOWLAT):
    # an unrouted launch alone loads it, and the other images hold none of that code.
    # dsv41_pairs is that image for a routed launch whose users are pairs (TT_FW_PAIRS):
    # 8 rows a user as a chip's two 4-row users, with none of an unrouted launch's code.
    for image, user_rows, control in (('dsv41', 4, ['-DTT_LAB_ORDER_TOP']), ('dsv41_rows6', 6, []),
                                      ('dsv41_ctl', 4, ['-DTT_FW_STEP_CONTROL']),
                                      ('dsv41_ll', 4, ['-DTT_FW_LOWLAT']),
                                      ('dsv41_pairs', 4, ['-DTT_FW_LOWLAT', '-DTT_FW_PAIRS'])):
        sources, defines, limit, tail = dsv41
        images[image] = (sources, [*defines, f'-DTT_FW_USER_ROWS={user_rows}', *control], limit, tail)
    # The prefill image: decode's sources and prefill's own after them
    # (TT_FW_PREFILL), under the dsv41 image's limits; its tail's entry takes prefill's job kinds and hands decode's on.
    # It is built once a unit's rows of the expert stage (dsv41.h, the member's map): dsv41_prefill_image for 32 and
    # dsv41_prefill_u64 for 64 (TT_FW_UNIT_ROWS), whose member's L1 starts at its own limit (TT_DSV41_U64_MEMBER_END).
    # A launch loads the one of its units' rows on every tile.
    # It has a part more, the home part: all only the home chip's kinds' entry (dsv41_pf_home_run) reaches, linked
    # from the image's limit, where those kinds' tiles' L1 starts past it (TT_DSV41_PF_HOME_PART_END,
    # dsv41_prefill_map.h), and loaded on them alone. It is fitted: of what only its entry reaches it takes the
    # largest that fit its L1 (tools/image_tail.py), and the rest stays in the tail.
    # Its benches' part holds next prefill's jobs alone (npf_fw.cpp), whose tiles are never owners: it starts at
    # TT_DSV41_NPF_PART_ADDR and runs on over the owners' part's L1 (TT_DSV41_NPF_PART_BYTES), which the linker is
    # told not to check.
    sources, defines, limit, (member_limit, _, *high, parts) = dsv41
    prefill_parts = (parts[0], ('bench', '0x50000', '0x7C000', 'dsv41_bench_run'),
                     ('home', limit, '0x4C000', 'dsv41_pf_home_run'))
    overlapping = {'dsv41_prefill_image', 'dsv41_prefill_u64'}
    fitted_parts = ('home',)
    for image, unit_rows, unit_member_limit in (('dsv41_prefill_image', [], member_limit),
                                                ('dsv41_prefill_u64', ['-DTT_FW_UNIT_ROWS=64'], '0x29800')):
        images[image] = ([*sources, 'src/prefill/dsv41_prefill_fw.cpp', 'src/prefill/dsv41_prefill_map.h',
                          'src/prefill/dsv41_sum_record_fw.cpp', 'src/prefill/dsv41_sum_record.h', 'src/prefill/dsv41_hc_dots_fw.cpp',
                          'src/prefill/dsv41_pf_unit_fw.cpp', 'src/prefill/dsv41_pf_unit.h', 'src/npf/npf_fw.cpp', 'src/npf/npf.h', 'src/npf/npf_plan.h',
                          'src/npf/npf_pairs.h', 'src/vision/npf_tower_fw.cpp', 'src/vision/npf_tower.h'],
                         [*defines, '-DTT_FW_PREFILL', '-DTT_FW_USER_ROWS=4', *unit_rows], limit,
                         (unit_member_limit, 'dsv41_prefill_tail_run', *high, prefill_parts))
    for image, (sources, defines, limit, tail) in images.items():
        elf, depfile = f'_out/{image}.elf', f'_out/{image}.d'
        inputs = ['src/fw/brisc.cpp', 'src/runtime/ep32_fw.cpp', *sources, '_out/kernels_sfpu.inc']
        compile = [sfpi_gxx, *sfpi_opts, *defines, f'-DTT_FW_IMAGE_LIMIT={limit}', '-Wno-unused-function', '-I_out', '-Isrc',
                   '-MMD', '-MF', depfile]
        linker = ['-nostdlib', '-Wl,-T,src/fw/brisc.ld', '-Wl,--no-warn-rwx-segments',
                  *(['-Wl,--no-check-sections'] if image in overlapping else [])]
        link = [*linker, f'-Wl,--defsym=__image_limit={limit}']
        if tail is None:
            ctx.rule(elf, ['src/fw/brisc_entry.S', *inputs, 'src/fw/brisc.ld'],
                     cmd=[*compile, *link, '-o', elf, 'src/fw/brisc_entry.S', 'src/fw/brisc.cpp'], depfile=depfile)
        else:
            member_limit, entry, high_start, high_limit, high_entry, parts = tail
            obj, split = f'_out/{image}.o', f'_out/{image}.split.o'
            part_entries = [f'{part}={part_entry}' +
                            (f':{int(part_limit, 0) - int(start, 0)}' if part in fitted_parts else '')
                            for part, start, part_limit, part_entry in parts]
            part_bounds = [(f'{part}_{bound}', at) for part, start, part_limit, _ in parts
                           for bound, at in (('start', start), ('limit', part_limit))]
            link = [sfpi_gxx, *sfpi_opts, *link, f'-Wl,--defsym=__high_start={high_start}',
                    f'-Wl,--defsym=__high_limit={high_limit}',
                    *[f'-Wl,--defsym=__{bound}={at}' for bound, at in part_bounds]]
            ctx.rule(obj, inputs,
                     cmd=[*compile, f'-DTT_FW_MEMBER_LIMIT={member_limit}', f'-DTT_FW_HIGH_START={high_start}',
                          f'-DTT_FW_HIGH_LIMIT={high_limit}',
                          *[f'-DTT_FW_{bound.upper()}={at}' for bound, at in part_bounds],
                          '-ffunction-sections', '-fdata-sections', '-c', '-o', obj, 'src/fw/brisc.cpp'],
                     depfile=depfile)
            # Two kinds of link. The split's (tools/image_tail.py: one keeping every entry, one each entry but one, one
            # the high entry alone) only learn what each entry reaches: they hold the object whole, the tail and the
            # parts in its .text, so their limit is the L1's size. The image's link, of the split object, is the one the
            # limits bind: brisc.ld's asserts on the member end, the full end, the high part and each part.
            reached = f'_out/{image}.reached.elf'
            ctx.rule([split, f'_out/{image}.tail', reached],
                     [obj, 'src/fw/brisc_entry.S', 'src/fw/brisc.ld', 'tools/image_tail.py'],
                     cmd=['python3', 'tools/image_tail.py', 'split', sfpi_objcopy, obj, split, f'_out/{image}.tail',
                          entry, high_entry, str(int(high_limit, 0) - int(high_start, 0)), *part_entries, '--',
                          sfpi_gxx, *sfpi_opts, *linker, '-Wl,--defsym=__image_limit=0x180000',
                          '-Wl,--gc-sections,--print-gc-sections', '-o', reached, 'src/fw/brisc_entry.S', obj])
            ctx.rule(elf, [split, 'src/fw/brisc_entry.S', 'src/fw/brisc.ld'],
                     cmd=[*link, f'-Wl,--defsym=__member_limit={member_limit}', '-o', elf, 'src/fw/brisc_entry.S',
                          split])
            ctx.rule(f'_out/{image}.ends', [elf, 'tools/image_tail.py'],
                     cmd=['python3', 'tools/image_tail.py', 'ends', elf, f'_out/{image}.ends', entry, high_entry,
                          *part_entries])
        checked = []
        if tail is not None:
            checked = [f'_out/{image}.tensix']
            ctx.rule(checked[0], [elf, 'tools/tensix_free.py'],
                     cmd=['python3', 'tools/tensix_free.py', elf, checked[0],
                          *tensix_free.get(image, dsv41_tensix_free)])
        ctx.rule(f'_out/{image}.bin', [f'_out/{image}.elf', *checked],
                 cmd=[sfpi_objcopy, '-O', 'binary', f'_out/{image}.elf', f'_out/{image}.bin'])
        ctx.rule(f'_out/{image}.inc', f'_out/{image}.bin',
                 cmd=['/bin/sh', '-c',
                      f"od -An -v -t x1 _out/{image}.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/{image}.inc"])
    # BRISC DRAM bench image (dram_bench.h), loaded on every reader worker in place of the firmware.
    ctx.rule('_out/dram_bench.elf', ['src/fw/brisc_entry.S', 'src/probes/dram_bench.cpp', 'src/fw/brisc.ld'],
             cmd=[sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/dram_bench.d', '-nostdlib',
                  '-Wl,-T,src/fw/brisc.ld', '-Wl,--defsym=__image_limit=0x6000', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/dram_bench.elf', 'src/fw/brisc_entry.S', 'src/probes/dram_bench.cpp'],
             depfile='_out/dram_bench.d')
    ctx.rule('_out/dram_bench.bin', '_out/dram_bench.elf',
             cmd=[sfpi_objcopy, '-O', 'binary', '_out/dram_bench.elf', '_out/dram_bench.bin'])
    ctx.rule('_out/dram_bench.inc', '_out/dram_bench.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/dram_bench.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/dram_bench.inc"])

    # BRISC NoC multicast stress image (mcast_stress.h), loaded on every worker in place of the firmware.
    ctx.rule('_out/mcast_stress.elf', ['src/fw/brisc_entry.S', 'src/probes/mcast_stress.cpp', 'src/fw/brisc.ld'],
             cmd=[sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/mcast_stress.d', '-nostdlib',
                  '-Wl,-T,src/fw/brisc.ld', '-Wl,--defsym=__image_limit=0x6000', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/mcast_stress.elf', 'src/fw/brisc_entry.S', 'src/probes/mcast_stress.cpp'],
             depfile='_out/mcast_stress.d')
    ctx.rule('_out/mcast_stress.bin', '_out/mcast_stress.elf',
             cmd=[sfpi_objcopy, '-O', 'binary', '_out/mcast_stress.elf', '_out/mcast_stress.bin'])
    ctx.rule('_out/mcast_stress.inc', '_out/mcast_stress.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/mcast_stress.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/mcast_stress.inc"])

    # The DSL firmware: ttpy compiles every kernel in src/dsl into C++ (one file per kernel, its library headers,
    # the kernel table), linked with the firmware loop into one resident image.
    dsl_libs = ['gptoss']
    dsl_generated = [f'_out/dsl/{k}.cpp' for k in dsl_kernels] + [f'_out/dsl/{k}.hpp' for k in dsl_kernels]
    dsl_generated += [f'_out/dsl/lib/{lib}.h' for lib in dsl_libs] + ['_out/dsl/kernels.inc']
    ctx.rule(dsl_generated, [f'src/dsl/{k}.py' for k in dsl_kernels],
             cmd=['/usr/bin/env', 'PYTHONPATH=ttpy', 'python3', '-m', 'ttpy.dsl',
                  *[f'src/dsl/{k}.py' for k in dsl_kernels], '--out-dir', '_out/dsl', '--depfile', '_out/dsl/gen.d'],
             depfile='_out/dsl/gen.d')
    dsl_opts = [opt if opt != '-ffp-contract=fast' else '-ffp-contract=off' for opt in sfpi_opts] + ['-Isrc', '-I_out']
    dsl_objects = []
    # A kernel's images are specializations: a value may be used only by the code another image keeps.
    specialized = ['-Wno-unused-variable', '-Wno-unused-but-set-variable']
    for name, src, opts in [(k, f'_out/dsl/{k}.cpp', specialized) for k in dsl_kernels] + [('fw', 'src/dsl/fw.cpp', [])]:
        obj = f'_out/dsl/{name}.o'
        ctx.rule(obj, sorted({src, *dsl_generated}),
                 cmd=[sfpi_gxx, *dsl_opts, *opts, '-MMD', '-MF', obj.replace('.o', '.d'), '-c', src, '-o', obj],
                 depfile=obj.replace('.o', '.d'))
        dsl_objects.append(obj)
    ctx.rule('_out/dsl.elf', ['src/fw/brisc_entry.S', 'src/dsl/fw.ld'] + dsl_objects,
             cmd=[sfpi_gxx, *dsl_opts, '-nostdlib', '-Wl,-T,src/dsl/fw.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/dsl.elf', 'src/fw/brisc_entry.S', *dsl_objects, '-lgcc'])
    ctx.rule('_out/dsl.bin', '_out/dsl.elf', cmd=[sfpi_objcopy, '-O', 'binary', '_out/dsl.elf', '_out/dsl.bin'])
    ctx.rule('_out/dsl.inc', '_out/dsl.bin',
             cmd=['/bin/sh', '-c', "od -An -v -t x1 _out/dsl.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/dsl.inc"])

    # ERISC1 images: integer only, NoC 1 only (the base ETH firmware drives NoC 0 from ERISC0).
    erisc_opts = [opt for opt in sfpi_opts if not opt.startswith(('-march=', '-mabi='))]
    erisc_opts += ['-march=rv32im_zicsr', '-mabi=ilp32', '-Isrc', '-nostdlib']
    for image in ('erisc_bench', 'erisc_a2a', 'erisc_ag', 'erisc_xfer', 'erisc_pump'):
        elf, binary, inc = f'_out/{image}.elf', f'_out/{image}.bin', f'_out/{image}.inc'
        ctx.rule(elf, ['src/fw/erisc/erisc_entry.S', f'src/fw/erisc/{image}.cpp', 'src/fw/erisc/erisc.ld'],
                 cmd=[sfpi_gxx, *erisc_opts, '-MMD', '-MF', f'_out/{image}.d', '-Wl,-T,src/fw/erisc/erisc.ld',
                      '-Wl,--no-warn-rwx-segments', '-o', elf, 'src/fw/erisc/erisc_entry.S', f'src/fw/erisc/{image}.cpp'],
                 depfile=f'_out/{image}.d')
        ctx.rule(binary, elf, cmd=[sfpi_objcopy, '-O', 'binary', elf, binary])
        ctx.rule(inc, binary,
                 cmd=['/bin/sh', '-c', f"od -An -v -t x1 {binary} | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > {inc}"])

    ctx.rule(':build', ['_out/tt-lab', '_out/kernels_sfpu.effects', '_out/dsl.inc',
                        '_out/dsv41.ends', '_out/dsv41_rows6.ends', '_out/dsv41_prefill_image.ends',
                        '_out/dsv41_prefill_u64.ends', '_out/dsv41_ctl.ends', '_out/dsv41_ll.ends',
                        '_out/dsv41_pairs.ends'])


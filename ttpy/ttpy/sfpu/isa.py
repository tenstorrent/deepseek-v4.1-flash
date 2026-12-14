# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SFPU instruction encodings (Blackhole).

The field layouts are tt-lab's `src/fw/ckernel_ops.h` (`TT_OP_SFP*` macros and their `*_VALID` field
widths), copied here so that ttpy needs nothing outside the standard library at run time.

Each encoder takes the macro's parameters in order and returns the 32-bit word; a field value that
does not fit its width raises `ValueError` (the header's `is_valid` check).
"""

# name -> (opcode, ((field, shift, width), ...)) in the macro's parameter order
_STD = (("imm12_math", 12, 12), ("lreg_c", 8, 4), ("lreg_dest", 4, 4), ("instr_mod1", 0, 4))
_MAD = (("lreg_src_a", 16, 8), ("lreg_src_b", 12, 4), ("lreg_src_c", 8, 4), ("lreg_dest", 4, 4),
        ("instr_mod1", 0, 4))
_LDST = (("lreg_ind", 20, 4), ("instr_mod0", 16, 4), ("sfpu_addr_mode", 13, 3), ("dest_reg_addr", 0, 13))

ENCODINGS = {
    "sfpabs": (0x7D, _STD),
    "sfpadd": (0x85, _MAD),
    "sfpaddi": (0x75, (("imm16_math", 8, 16), ("lreg_dest", 4, 4), ("instr_mod1", 0, 4))),
    "sfpand": (0x7E, _STD),
    "sfparecip": (0x99, _STD),
    "sfpcast": (0x90, (("lreg_src_c", 8, 16), ("lreg_dest", 4, 4), ("instr_mod1", 0, 4))),
    "sfpcompc": (0x8B, _STD),
    "sfpconfig": (0x91, (("imm16_math", 8, 16), ("config_dest", 4, 4), ("instr_mod1", 0, 4))),
    "sfpdivp2": (0x76, _STD),
    "sfpencc": (0x8A, _STD),
    "sfpexexp": (0x77, _STD),
    "sfpexman": (0x78, _STD),
    "sfpgt": (0x97, _STD),
    "sfpiadd": (0x79, _STD),
    "sfple": (0x96, _STD),
    "sfpload": (0x70, _LDST),
    "sfploadi": (0x71, (("lreg_ind", 20, 4), ("instr_mod0", 16, 4), ("imm16", 0, 16))),
    "sfploadmacro": (0x93, _LDST),
    "sfplut": (0x73, (("lreg_ind", 20, 4), ("instr_mod0", 16, 4), ("dest_reg_addr", 0, 16))),
    "sfplutfp32": (0x95, (("lreg_dest", 4, 20), ("instr_mod1", 0, 4))),
    "sfplz": (0x81, _STD),
    "sfpmad": (0x84, _MAD),
    "sfpmov": (0x7C, _STD),
    "sfpmul": (0x86, _MAD),
    "sfpmul24": (0x98, _MAD),
    "sfpmuli": (0x74, (("imm16_math", 8, 16), ("lreg_dest", 4, 4), ("instr_mod1", 0, 4))),
    "sfpnop": (0x8F, ()),
    "sfpnot": (0x80, _STD),
    "sfpor": (0x7F, _STD),
    "sfppopc": (0x88, _STD),
    "sfppushc": (0x87, _STD),
    "sfpsetcc": (0x7B, _STD),
    "sfpsetexp": (0x82, _STD),
    "sfpsetman": (0x83, _STD),
    "sfpsetsgn": (0x89, _STD),
    "sfpshft": (0x7A, _STD),
    "sfpshft2": (0x94, (("imm12_math", 12, 12), ("lreg_src_c", 8, 4), ("lreg_dest", 4, 4), ("instr_mod1", 0, 4))),
    "sfpstore": (0x72, _LDST),
    "sfpswap": (0x92, (("imm12_math", 12, 12), ("lreg_src_c", 8, 4), ("lreg_dest", 4, 4), ("instr_mod1", 0, 4))),
    "sfptransp": (0x8C, _STD),
    "sfpxor": (0x8D, _STD),
    "sfp_stoch_rnd": (0x8E, (("rnd_mode", 21, 3), ("imm8_math", 16, 5), ("lreg_src_b", 12, 4), ("lreg_src_c", 8, 4),
                             ("lreg_dest", 4, 4), ("instr_mod1", 0, 4))),
}


def encode(name, *args):
    opcode, fields = ENCODINGS[name]
    if len(args) != len(fields):
        raise TypeError(f"{name} takes {len(fields)} fields, got {len(args)}")
    w = opcode << 24
    for (field, shift, width), v in zip(fields, args):
        if v < 0 or v >> width:
            raise ValueError(f"{name}: {field} = {v} does not fit {width} bits")
        w += v << shift
    return w


def _make(name):
    def enc(*args):
        return encode(name, *args)
    enc.__name__ = name
    return enc


for _n in ENCODINGS:
    globals()[_n] = _make(_n)

SFPNOP = encode("sfpnop")

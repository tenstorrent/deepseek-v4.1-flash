#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fails unless the functions of a firmware image hold no Tensix instruction in what they reach by direct calls
(Python 3.12+, standard library only).

Usage: python3 tools/tensix_free.py ELF OUT ROOT...

ELF is an RV32 image without compressed instructions, so a word of a function whose low two bits are not 11 is a
Tensix instruction (.ttinsn). From each ROOT, a function's symbol, the calls are followed: a jal, or an auipc and the
jalr through its register, to an address outside the function. A Tensix word in a function so reached fails, with the
function and the root, and so does a jump through a register the check cannot follow (any other jalr but a return):
the check says nothing of what such a jump reaches. Code a root starts on another core by its address is not reached,
and an instruction a core pushes as data, a store to the instruction port, is not seen. OUT gets a line a root: the
functions it reaches and their bytes.
"""

import bisect
import re
import struct
import sys

SYMTAB = 2
FUNCTION = 2
EXECUTABLE = 4
PROGBITS = 1
JAL, JALR, AUIPC, ADDI = 0x6F, 0x67, 0x17, 0x13
RA = 1


def elf(path):
    """The bytes and the section headers of the ELF32 little-endian file at `path`."""
    data = open(path, 'rb').read()
    if data[:6] != b'\x7fELF\x01\x01':
        raise ValueError(f'{path}: not an ELF32 little-endian file')
    offset, = struct.unpack_from('<I', data, 32)
    entry_size, count = struct.unpack_from('<HH', data, 46)
    return data, [struct.unpack_from('<10I', data, offset + i * entry_size) for i in range(count)]


def string(data, at):
    return data[at:data.index(b'\0', at)].decode()


def functions(data, headers):
    """Each function of the image by its section and its address: its name and its words. An image's parts may lie
    over one another in L1 (rules.py), so an address alone does not name a function."""
    tables = [h for h in headers if h[1] == SYMTAB]
    if len(tables) != 1:
        raise ValueError(f'{len(tables)} symbol tables')
    _, _, _, _, offset, size, strings, *_ = tables[0]
    found = {}
    for at in range(offset, offset + size, 16):
        name, value, length, info, _, section = struct.unpack_from('<IIIBBH', data, at)
        if info & 15 != FUNCTION or not length or section >= len(headers) or (section, value) in found:
            continue
        _, kind, flags, start, file, held, *_ = headers[section]
        if kind == PROGBITS and flags & EXECUTABLE and start <= value and value + length <= start + held:
            words = struct.unpack_from(f'<{length // 4}I', data, file + value - start)
            found[section, value] = (string(data, headers[strings][4] + name), words)
    return found


def signed(value, bits):
    return value - (1 << bits) if value >> (bits - 1) & 1 else value


def named(name):
    """A function for a message: a mangled one's own name before its symbol; any other as it is."""
    m = re.match(r'_ZL?(\d+)', name)
    return f'{name[m.end():m.end() + int(m.group(1))]} ({name})' if m else name


def instruction(word):
    """The Tensix instruction a .ttinsn word holds: the word rotated right by two."""
    return (word >> 2 | word << 30) & 0xFFFFFFFF


def scan(start, words):
    """The Tensix words of the function at `start` (address, word), the addresses outside it that it calls, and the
    addresses of its jumps through a register that are neither such a call nor a return."""
    end = start + 4 * len(words)
    tensix, calls, blind = [], set(), []
    far = {}
    for pc, w in zip(range(start, end, 4), words):
        opcode, rd, rs1 = w & 0x7F, w >> 7 & 31, w >> 15 & 31
        if w & 3 != 3:
            tensix.append((pc, w))
        elif opcode == AUIPC:
            far[rd] = (pc + signed(w & 0xFFFFF000, 32)) & 0xFFFFFFFF
            continue
        elif opcode == JAL:
            offset = (w >> 31) << 20 | (w >> 12 & 0xFF) << 12 | (w >> 20 & 1) << 11 | (w >> 21 & 0x3FF) << 1
            target = (pc + signed(offset, 21)) & 0xFFFFFFFF
            if not start <= target < end:
                calls.add(target)
        elif opcode == JALR and rs1 in far:
            calls.add((far[rs1] + signed(w >> 20, 12)) & 0xFFFFFFFF)
        elif opcode == JALR and not (rd == 0 and rs1 == RA):
            blind.append(pc)
        # An auipc's register is a call's only in the next instruction (call, tail and la are such pairs).
        far = {}
    return tensix, calls, blind


def reached(found, root):
    """The functions `root`'s calls reach (each its section and address), itself first. A call to an address two
    sections hold is its caller's section's: a part calls into itself and into the image all tiles hold."""
    starts = {}
    for section, at in sorted(found):
        starts.setdefault(section, []).append(at)
    by_name = {name: key for key, (name, _) in found.items()}
    if root not in by_name:
        raise ValueError(f'no function {root}')

    def holder(section, target):
        held = starts.get(section, [])
        i = bisect.bisect_right(held, target) - 1
        return i >= 0 and target < held[i] + 4 * len(found[section, held[i]][1]) and (section, held[i])

    seen, order, stack = set(), [], [(by_name[root][0], by_name[root][1])]
    while stack:
        home, target = stack.pop()
        holders = [key for key in (holder(section, target) for section in starts) if key]
        own = [key for key in holders if key[0] == home]
        if not holders or (len(holders) > 1 and not own):
            raise ValueError(f'{root} reaches {target:#x}, which is in {len(holders)} functions')
        key = own[0] if own else holders[0]
        if key in seen:
            continue
        seen.add(key)
        order.append(key)
        stack.extend((key[0], call) for call in scan(key[1], found[key][1])[1])
    return order


def check(image, out, *roots):
    if not roots:
        raise ValueError(__doc__)
    data, headers = elf(image)
    found = functions(data, headers)
    lines = []
    for root in roots:
        order = reached(found, root)
        for key in order:
            name, words = found[key]
            at = key[1]
            tensix, _, blind = scan(at, words)
            where = f'{image}: {named(name)} at {at:#x}, which {root} reaches by direct calls,'
            if tensix:
                raise ValueError(f'{where} holds Tensix instructions, {len(tensix)} with the first, '
                                 f'{instruction(tensix[0][1]):#010x} at {tensix[0][0]:#x}: {root} and what it calls '
                                 'must issue none')
            if blind:
                raise ValueError(f'{where} jumps through a register at {blind[0]:#x}: the check cannot follow it')
        lines.append(f'{image}: {root} reaches {len(order)} functions, '
                     f'{sum(4 * len(found[key][1]) for key in order)} B, with no Tensix instruction\n')
    with open(out, 'w') as f:
        f.writelines(lines)


def main():
    try:
        check(*sys.argv[1:])
    except (ValueError, TypeError) as e:
        sys.exit(f'tensix_free: error: {e}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Splits a firmware image's object by which of its entries reaches its code (Python 3.12+, standard library only).

Usage: python3 tools/image_tail.py split OBJCOPY OBJECT SPLIT LIST TAIL_ENTRY HIGH_ENTRY HIGH_BYTES
                                         [PART=ENTRY[:BYTES]]... -- LINK...
       python3 tools/image_tail.py ends ELF OUT TAIL_ENTRY HIGH_ENTRY [PART=ENTRY[:BYTES]]...
       python3 tools/image_tail.py same ELF ELF [PART]...

split: LINK is a link of OBJECT (compiled with -ffunction-sections -fdata-sections) under src/fw/brisc.ld with
-Wl,--gc-sections,--print-gc-sections, under a limit that holds OBJECT whole. The functions TAIL_ENTRY and HIGH_ENTRY are called only as the linker's
__tail_entry and __high_entry, and a part PART's ENTRY only as __PART_entry, so a link that keeps some of them (-u)
drops the code and constants only the others' callees use. What the link with HIGH_ENTRY alone drops is the image's
tail, which a tile running HIGH_ENTRY's jobs is loaded without. Of the tail, a part is what the link with every entry
but its own drops and the link with them all keeps: all only its entry reaches, which only a tile running that entry's
jobs is loaded with, at an address of its own. What two entries share stays in the tail. A part given BYTES is its
ENTRY and then the largest of those sections that fit them, and the rest stays in the tail. Of what only HIGH_ENTRY
reaches, HIGH_ENTRY and then the largest sections that fit HIGH_BYTES are the image's high part, which only such a
tile is loaded with, at an address of its own. SPLIT is OBJECT with the tail's sections renamed .tail* (TAIL_ENTRY's
.tail.entry), the high part's .high* (HIGH_ENTRY's .high.entry) and a part's .PART* (its ENTRY's .PART.entry), which
brisc.ld places, and LIST their sizes and names. Data and .bss stay in the first part, where _start zeroes them.

ends: writes to OUT one line with the ends of the image ELF (linked from SPLIT), the three and then a part's each, and
the bytes free under each limit, once the entries are where __tail_entry, __high_entry and each __PART_entry call. An
image with initialized data is refused: a launch begun behind another's end takes a tile to hold its image as loaded
(load_ep32_program_on), and .data a run wrote would not be.

same: fails unless the two image ELFs, builds of one image for two values of a parameter, are linked under the same
limits, each PART's among them, and hold the same data: each object of .data and .bss by name and size. Their code may
differ.
"""

import re
import struct
import subprocess
import sys

MOVED = ('.text', '.rodata', '.srodata')
DATA = ('.data', '.bss')
LIMITS = ('__member_limit', '__image_limit', '__high_start', '__high_limit')
SYMTAB = 2
OBJECT = 1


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


def sections(path):
    """The (name, size, alignment) of each section of the file at `path`."""
    data, headers = elf(path)
    names_index, = struct.unpack_from('<H', data, 50)
    return [(string(data, headers[names_index][4] + h[0]), h[5], h[8]) for h in headers]


def symbol_table(path):
    """The (name, value, size, type, section index) of each symbol of the file at `path`."""
    data, headers = elf(path)
    tables = [h for h in headers if h[1] == SYMTAB]
    if len(tables) != 1:
        raise ValueError(f'{path}: {len(tables)} symbol tables')
    _, _, _, _, offset, size, strings, *_ = tables[0]
    rows = (struct.unpack_from('<IIIBBH', data, at) for at in range(offset, offset + size, 16))
    return [(string(data, headers[strings][4] + name), value, size, info & 15, section)
            for name, value, size, info, _, section in rows]


def symbols(path):
    """The value of each named symbol of the file at `path`."""
    return {name: value for name, value, *_ in symbol_table(path)}


def objects(path):
    """The (name, size) of each object in the DATA sections of the file at `path`, sorted."""
    names = [name for name, _, _ in sections(path)]
    return sorted((name, size) for name, _, size, kind, section in symbol_table(path)
                  if kind == OBJECT and section < len(names) and names[section] in DATA)


def unused(link, obj, entries):
    """The names of `obj`'s code and constant sections the link `link` drops when it keeps the functions `entries`."""
    done = subprocess.run([*link, *(f'-Wl,-u,{entry}' for entry in entries)], stderr=subprocess.PIPE, text=True)
    if done.returncode:
        sys.stderr.write(done.stderr)
        raise ValueError(f'the link that keeps {" ".join(entries)} failed')
    # A section of a group is printed with the group's name in brackets after its own.
    dropped = re.findall(r"removing unused section '([^'\[]+)(?:\[[^']*\])?' in file '([^']+)'", done.stderr)
    return {name for name, file in dropped if file == obj and name.startswith(MOVED)}


def part_entries(args):
    """The entry of each part of `args`, each a PART=ENTRY or a PART=ENTRY:BYTES, and the bytes of those given them."""
    pairs = [arg.split('=') for arg in args]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        raise ValueError(__doc__)
    specs = {part: spec.split(':') for part, spec in pairs}
    if any(len(spec) > 2 or not all(spec) for spec in specs.values()):
        raise ValueError(__doc__)
    return ({part: spec[0] for part, spec in specs.items()},
            {part: int(spec[1], 0) for part, spec in specs.items() if len(spec) == 2})


def fitting(sizes, part, entry, candidates, room):
    """`entry` and then the largest of `candidates` that fit the `room` bytes of the part `part` with it in any order:
    each padded to the largest alignment among them."""
    align = max(1, *(align for name, _, align in sizes if name in candidates))
    padded = {name: -(-size // align) * align for name, size, _ in sizes if name in candidates}
    taken = [entry]
    used = padded[entry]
    if used > room:
        raise ValueError(f'{entry} ({used} B) does not fit the {part} part ({room} B)')
    for name in sorted(candidates - {entry}, key=lambda name: (-padded[name], name)):
        if used + padded[name] <= room:
            taken.append(name)
            used += padded[name]
    return taken


def split(objcopy, obj, out, listing, tail_entry, high_entry, high_bytes, *rest):
    if '--' not in rest:
        raise ValueError(__doc__)
    link = rest[rest.index('--') + 1:]
    parts, rooms = part_entries(rest[:rest.index('--')])
    entries = {'tail': tail_entry, 'high': high_entry} | parts
    rooms = {'high': int(high_bytes, 0)} | rooms
    never = unused(link, obj, entries.values())
    # What only a part's entry reaches, the high part's among them.
    only = {part: unused(link, obj, [other for other in entries.values() if other != entry]) - never
            for part, entry in entries.items() if part != 'tail'}
    without_high = unused(link, obj, [high_entry])
    reached = {'tail': without_high.difference(*only.values())} | only
    for part, entry in entries.items():
        if f'.text.{entry}' not in reached[part]:
            raise ValueError(f'{obj}: .text.{entry} is reached without its entry (or missing): only __{part}_entry '
                             'may call it')
    sizes = sections(obj)
    names = [name for name, _, _ in sizes]
    fitted = {part: fitting(sizes, part, f'.text.{entries[part]}', only[part], rooms[part]) if part in rooms
              else only[part] for part in only}
    moved = {'tail': without_high.difference(*fitted.values())} | fitted
    twice = sorted({name for taken in moved.values() for name in taken if names.count(name) != 1})
    if twice:
        raise ValueError(f'{obj}: sections named alike cannot be told apart to move: {" ".join(twice)}')
    renamed = ({name: f'.{part}{name}' for part, taken in moved.items() for name in taken} |
               {f'.text.{entry}': f'.{part}.entry' for part, entry in entries.items()})
    subprocess.run([objcopy, *[f'--rename-section={old}={new}' for old, new in renamed.items()], obj, out], check=True)
    with open(listing, 'w') as f:
        for part, taken in moved.items():
            rows = sorted(((size, name) for name, size, _ in sizes if name in taken), reverse=True)
            title = part if part == 'tail' else f'{part} part'
            f.write(f'{title}: {sum(size for size, _ in rows)} bytes in {len(rows)} sections\n')
            f.writelines(f'{size:6} {name}\n' for size, name in rows)


def ends(image, out, tail_entry, high_entry, *parts):
    at = symbols(image)
    parts, _ = part_entries(parts)
    entries = {'tail': tail_entry, 'high': high_entry} | parts
    pairs = [('member', '__member_end', '__member_limit'), ('high', '__high_end', '__high_limit'),
             ('full', '__image_end', '__image_limit'),
             *((part, f'__{part}_end', f'__{part}_limit') for part in parts)]
    called = {f'__{part}_entry': entry for part, entry in entries.items()}
    missing = [name for name in (*(name for _, *pair in pairs for name in pair), *called, *called.values())
               if name not in at]
    if missing:
        raise ValueError(f'{image}: no symbol {" ".join(missing)}')
    for symbol, entry in called.items():
        if at[entry] != at[symbol]:
            raise ValueError(f'{image}: {entry} is at {at[entry]:#x}, not at {symbol} ({at[symbol]:#x})')
    written = [f'{name} ({size} B)' for name, size, _ in sections(image) if name == '.data' and size]
    if written:
        raise ValueError(f'{image}: initialized data, {written[0]}: a tile is taken to hold its image across launches')
    free = (f'{name} end {at[end]:#x}, {at[limit] - at[end]} B free under {at[limit]:#x}' for name, end, limit in pairs)
    with open(out, 'w') as f:
        f.write(f'{image}: {"; ".join(free)}\n')


def same(first, second, *parts):
    at = [symbols(image) for image in (first, second)]
    named = (*LIMITS, *(f'__{part}_{bound}' for part in parts for bound in ('start', 'limit')))
    missing = [f'{image}: no symbol {name}' for image, known in zip((first, second), at) for name in named
               if name not in known]
    if missing:
        raise ValueError('; '.join(missing))
    limits = [f'{name} {at[0][name]:#x} and {at[1][name]:#x}' for name in named if at[0][name] != at[1][name]]
    if limits:
        raise ValueError(f'{first} and {second} are linked under different limits: {", ".join(limits)}')
    held = [objects(image) for image in (first, second)]
    if held[0] != held[1]:
        named = ', '.join(f'{name} ({size} B)' for name, size in sorted(set(held[0]) ^ set(held[1]))[:8])
        raise ValueError(f'{first} and {second} hold different data in {" and ".join(DATA)}: {named or "by count"}')


def main():
    commands = {'split': split, 'ends': ends, 'same': same}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    try:
        commands[sys.argv[1]](*sys.argv[2:])
    except ValueError as e:
        sys.exit(f'image_tail: error: {e}')


if __name__ == '__main__':
    main()

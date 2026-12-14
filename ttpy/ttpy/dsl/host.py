# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host outputs of a kernel file, generated from the same source (host code never imports the kernel's
.py): the C++ header `<kernel>.hpp` with the module constants, the flag / choice values of the
launch-argument schema, each image's index in the firmware's kernel table, the launch-argument struct
with its wire writer (src/dsl/host.h) and `scratch_bytes_<image>(args)`.

`scratch_bytes_<image>` is the L1 the kernel's layout takes for given launch arguments: the
`take` / `align` sequence on the kernel's scratch region, with every value its sizes depend on
recomputed from the launch arguments (a backward slice of the kernel, translated). A layout that
depends on anything else is a compile error.
"""

from .front import DslError
from .infer import walk

FMT_CODES = {"Bf16": 0, "Fp32": 1, "Int32": 2, "Bfp8": 3, "Bfp4": 4, "Uint16": 5, "Uint8": 6}  # Fmt wire codes


class Slice:
    """Translate the values a layout depends on into C++."""

    def __init__(self, kernel):
        self.defs = {}
        self.args = None
        for st in kernel.body:
            if st.kind == "let" and st.pat == "one":
                self.defs.setdefault(st.bs[0], st.x)
            elif st.kind == "args":
                self.args = st.b
        self.needed = []

    def need(self, b, at):
        if b is self.args or b in [x for x, _ in self.needed]:
            return
        if b not in self.defs:
            raise DslError(f"the L1 layout depends on {b.name}, which the host cannot recompute (assigned in "
                           "control flow or not from the launch arguments)", at)
        code = self.x(self.defs[b])
        self.needed.append((b, code))

    def x(self, e):
        k = e.kind
        if k == "lit":
            if isinstance(e.value, bool):
                return "true" if e.value else "false"
            return f"{e.value}u"
        if k == "const":
            return e.name
        if k == "var":
            self.need(e.b, e.at)
            return e.b.name
        if k == "arg":
            return f"a.{e.field}"
        if k == "enum" and e.enum == "Fmt":
            return f"{FMT_CODES[e.member]}u"
        if k == "index" and e.base.ty in ("Words", "&Words", None) or k == "index" and e.base.kind == "arg":
            # a word of a Words / array launch argument (C++: the writer's vector / array)
            return f"{self.x(e.base)}[{self.x(e.idx)}]"
        if k == "bin":
            return f"({self.x(e.a)} {e.op} {self.x(e.b)})"
        if k == "cmp":
            return f"({self.x(e.a)} {e.op} {self.x(e.b)})"
        if k == "not":
            return f"!{self.x(e.a)}"
        if k == "boolop":
            return "(" + f" {e.op} ".join(self.x(v) for v in e.vals) + ")"
        if k == "ifx":
            return f"({self.x(e.c)} ? uint64_t({self.x(e.a)}) : uint64_t({self.x(e.b)}))"
        if k == "builtin" and e.name == "int":
            return f"uint32_t({self.x(e.args[0])})"
        if k == "builtin" and e.name == "len":
            return f"uint32_t({self.x(e.args[0])}.size())"
        if k == "builtin" and e.name in ("min", "max"):
            a, b = self.x(e.args[0]), self.x(e.args[1])
            return f"std::{e.name}<uint64_t>({a}, {b})"
        if k == "builtin" and e.name == "cdiv":
            a, b = self.x(e.args[0]), self.x(e.args[1])
            return f"(({a} + {b} - 1) / {b})"
        if k == "call" and e.fn in ("fmt", "fmt_in") and e.recv is None:
            return self.x(e.args[0][1])  # format codes: the device checks them
        if k == "field" and e.name == "num_banks" and e.base.kind == "arg":
            return f"(a.{e.base.field} ? 1u : 0u)"
        raise DslError(f"the L1 layout depends on a value the host cannot compute ({k} {getattr(e, 'fn', '')})", e.at)


def layout(kernel):
    """(region binding, [size exprs], Slice): the kernel's scratch layout; a mid-layout align(n) adds
    n - 1 bytes of slack (the device aligns at run time)."""
    c = Slice(kernel)
    region = None
    sizes = []
    for st in kernel.body:
        for x in walk(st):
            if x.kind == "call" and x.fn == "align" and x.recv is not None:
                r = x.recv
                if r.kind == "call" and r.fn == "scratch":
                    region = st.bs[0] if st.kind == "let" else None
                    sizes.append(str(x.args[0][1].value))
                elif r.kind == "var" and r.b is region:
                    sizes.append(str(x.args[0][1].value - 1))
            elif x.kind == "call" and x.fn == "take" and x.recv is not None and x.recv.kind == "var" and x.recv.b is region:
                sizes.append(c.x(x.args[0][1]))
            elif x.kind == "slots" and x.region.kind == "var" and x.region.b is region:
                sizes.append(f"{x.n} * ({c.x(x.size)})")
    return region, sizes, c


def combo_key(m):
    """SHAPE[_VALUE...]: the names of a launch shape and its variant values in the host outputs."""
    return m.kernel.shape.upper() + "".join(f"_{v.upper()}" for v in m.kernel.variant.values())


def c_header(src, mods, first_index):
    """The tt-lab host side of a kernel file: module constants, each image's index in the firmware's kernel
    table, the launch-argument struct with its wire writer, and `scratch_bytes_<image>(args)`."""
    f0, m0 = mods[0]
    k0 = m0.kernel
    ns = k0.name
    lines = [f"// Generated from {src} by ttpy.dsl. Do not edit.", "#pragma once", "#include \"dsl/host.h\"", "",
             f"namespace dsl_host::{ns} {{", ""]
    for name, val, _ in m0.consts:
        lines.append(f"constexpr float {name} = {val!r}f;" if isinstance(val, float) else f"constexpr uint32_t {name} = {val}u;")
    for name, val in f0.arg_classes[k0.args_struct][1]:
        lines.append(f"constexpr uint32_t {name} = {val}u;")
    lines.append("")
    for i, (f, m) in enumerate(mods):
        lines.append(f"constexpr uint32_t KERNEL_{combo_key(m)} = {first_index + i}u; // {m.kernel.name}")
    fields, writes = [], []
    # the wire offsets of the fields before the first variable-length one (for patching written arguments)
    word = 0
    for fname, (kind, count) in f0.schema.items():
        if kind != "u32":
            break
        lines.append(f"constexpr uint32_t WORD_{fname.upper()} = {word}u;")
        word += 1 if count is None else count
    for fname, (kind, count) in f0.schema.items():
        if kind == "u32" and count is None:
            fields.append(f"    uint32_t {fname} = 0;")
            writes.append(f"        words_.push_back({fname});")
        elif kind == "u32":
            fields.append(f"    uint32_t {fname}[{count}] = {{}};")
            writes.append(f"        words_.insert(words_.end(), {fname}, {fname} + {count});")
        elif kind == "words":
            fields.append(f"    std::vector<uint32_t> {fname};")
            writes.append(f"        dsl_put_words(words_, {fname});")
        elif kind == "buffer":
            fields.append(f"    DslBuffer {fname};")
            writes.append(f"        dsl_put_buffer(words_, {fname});")
        else:
            raise DslError(f"launch argument {fname} of kind {kind} has no host writer")
    lines += ["", f"struct {k0.args_struct} {{", *fields, "", "    void write(std::vector<uint32_t> &words_) const {",
              *writes, "    }", "};", ""]
    for f, m in mods:
        region, sizes, c = layout(m.kernel)
        if region is None:
            continue
        lines.append(f"// L1 scratch bytes of image {m.kernel.name} for launch arguments `a` (the device aligns the")
        lines.append("// start and aligned slots at run time: included as slack).")
        lines.append(f"inline uint64_t scratch_bytes_{combo_key(m).lower()}(const {k0.args_struct} &a) {{")
        lines.append("    (void)a;")
        for b, code in c.needed:
            lines.append(f"    const auto {b.name} = {code};")
            lines.append(f"    (void){b.name};")
        lines.append("    return " + " + ".join(f"uint64_t({s})" for s in sizes) + ";")
        lines.append("}")
        lines.append("")
    lines.append(f"}} // namespace dsl_host::{ns}")
    return "\n".join(lines) + "\n"

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""C backend: typed kernel IR -> GNU C++20 on the DSL HAL (src/dsl/hal.h), built by sfpi g++ into the
resident DSL firmware image.

Code generation is *line preserving*: the code for the statement on DSL line N is on line N after a
`#line 1` directive naming the kernel file, so compiler diagnostics and the device's fail line
(`0xDEAD0000 | line`) are DSL line numbers as they are. Helpers are inlined by the inference; pure value
helpers are lambdas. The generated code is checked only by check.py: C++ adds no safety of its own.

Each image is one translation unit: its constants and code in namespace `dsl_<image>`, its entry
`extern "C" uint32_t dsl_<image>(const uint32_t *args, uint32_t count)`, its launch-argument reader
generated from the in-file schema. Constructs this backend does not lower are errors, not guesses.
"""

import struct

from .front import DslError

SCALAR = {"u32": "uint32_t", "f32": "float", "bool": "bool", "Fmt": "uint32_t"}


def f32_lit(v):
    """An f32 value as an exact C++ expression (its bits)."""
    return f"dsl::from_bits({struct.unpack('<I', struct.pack('<f', v))[0]:#010x}u)"


def const_decl(name, val):
    if isinstance(val, float):
        return f"static constexpr float {name} = {f32_lit(val)};"
    return f"static constexpr uint32_t {name} = {val}u;"


def args_reader(name, schema):
    """The launch-argument reader of an in-file schema: a struct read in wire order (u32 fields by value,
    u32 arrays as pointers into the arguments, since peers increment group counters there)."""
    fields, reads = [], []
    for fname, (kind, count) in schema.items():
        if kind == "u32" and count is None:
            fields.append(f"uint32_t {fname};")
            reads.append(f"r.{fname} = a.next();")
        elif kind == "u32":
            fields.append(f"const uint32_t *{fname};")
            reads.append(f"r.{fname} = a.take({count});")
        elif kind == "words":
            fields.append(f"dsl::Words {fname};")
            reads.append(f"r.{fname} = a.words();")
        elif kind == "buffer":
            fields.append(f"dsl::BufferArg {fname};")
            reads.append(f"r.{fname} = a.buffer();")
        else:
            raise DslError(f"C backend: launch argument {fname} of kind {kind} is not supported")
    return (f"struct {name} {{ {' '.join(fields)} static {name} read(dsl::Args &a) {{ {name} r; {' '.join(reads)} "
            "return r; } };")


class C:
    PRELUDE = '#include "dsl/hal.h"'

    def __init__(self, lines):
        self.lines = lines
        self.out = [""] * (len(lines) + 2)
        self.scopes = [set()]
        self.tuples = 0

    force = None  # emit everything on this line (inlined copies of a static loop's body)

    def emit(self, line, text):
        line = self.force or line
        if self.out[line] and not self.out[line].endswith(" "):
            self.out[line] += " "
        self.out[line] += text

    def prefix(self, line, text):
        if self.force:
            self.emit(line, text)
            return
        self.out[line] = text + (" " + self.out[line] if self.out[line] else "")

    def unsupported(self, what, at=None):
        raise DslError(f"C backend: {what} is not supported", at)

    def body_text(self):
        body = []
        for i, text in enumerate(self.out[1:len(self.lines) + 1]):
            src = self.lines[i]
            body.append((src[: len(src) - len(src.lstrip())] + text) if text else "")
        return "\n".join(body)

    # ---- module ----
    def module(self, m, path, image, schema, libs=()):
        """The translation unit of one image of kernel `m` (the kernel file at `path`)."""
        for name, val, line in m.consts:
            self.emit(line, const_decl(name, val))
        k = m.kernel
        self.emit(k.at.line, f'extern "C" uint32_t dsl_{image}(const uint32_t *__args, uint32_t __count) {{ '
                             "dsl::Args args{__args, __count}; dsl::Noc noc; dsl::Txns txn; [[maybe_unused]] dsl::Tensix tensix; "
                             "[[maybe_unused]] dsl::L1Claim l1;")
        if self.has_local(k.body):
            self.emit(k.at.line, "const uint32_t __my_xy = dsl::my_xy();")
        self.block(k.body)
        self.emit(k.at.end_line, "}")
        head = [self.PRELUDE] + [f'#include "dsl/lib/{lib}.h"' for lib in libs] + [f"namespace dsl_{image} {{"]
        head += [f"using namespace {lib}_lib;" for lib in libs]
        head.append(args_reader(k.args_struct, schema))
        head.append(f'#line 1 "{path}"')
        return "\n".join(head) + "\n" + self.body_text() + "\n} // namespace\n"

    @staticmethod
    def has_local(x):
        if getattr(x, "kind", None) == "local_addr":
            return True
        if isinstance(x, (list, tuple)):
            return any(C.has_local(v) for v in x)
        return hasattr(x, "kind") and any(C.has_local(v) for v in x.__dict__.values())

    # ---- statements ----
    def block(self, body):
        for st in body:
            getattr(self, "st_" + st.kind, self.st_unknown)(st)

    def st_unknown(self, st):
        self.unsupported(f"statement {st.kind}", st.at)

    def scoped(self, fn):
        self.scopes.append(set())
        try:
            fn()
        finally:
            self.scopes.pop()

    def declare(self, b, x):
        """`T name = x;`, or an assignment when this scope already declared the name."""
        if b.name in self.scopes[-1]:
            return f"{b.name} = {x};"
        self.scopes[-1].add(b.name)
        return f"{SCALAR.get(b.ty, 'auto')} {b.name} = {x};"

    def st_args(self, st):
        self.emit(st.at.line, f"const auto {st.b.name} = {st.struct}::read(args);")

    def st_let(self, st):
        x = st.x
        if x.kind == "rring_new":
            return self.rr_let(st)
        if x.kind == "local_ram":
            self.unsupported(x.kind, st.at)
        code = self.x(x)
        if st.pat == "one":
            self.emit(st.at.line, self.declare(st.bs[0], code))
        elif st.pat == "array":
            self.emit(st.at.line, f"auto [{', '.join(b.name for b in st.bs)}] = ({code}).v;")
        else:
            # unique element names: a specialized-away `if` leaves its bindings in the enclosing scope
            self.tuples += 1
            names = [f"__e{self.tuples}_{i}" for i in range(len(st.bs))]
            # a one-element tuple is its element (group gathers return just the transaction)
            self.emit(st.at.line, f"auto {names[0]} = {code};" if len(names) == 1 else
                      f"auto [{', '.join(names)}] = {code};")
            for b, n, f in zip(st.bs, names, st.fresh):
                self.emit(st.at.line, self.declare(b, n) if f else f"{b.name} = {n};")

    def st_assign(self, st):
        t = st.target
        if t.kind == "index" and self.typed_view(t.base.ty) is not None:
            return self.view_store(st)
        if t.kind == "var" and t.ty.startswith("Queue"):
            self.unsupported("Tensix pipelines", st.at)
        self.emit(st.at.line, f"{self.x(t)} {st.op or ''}= {self.x(st.x)};")

    def st_with(self, st):
        def body():
            lets = " ".join(self.declare(b, self.x(x)) for b, x in st.items)
            self.emit(st.at.line, "{ " + lets)
            self.block(st.body)
        self.scoped(body)
        self.emit(st.at.end_line, "dsl::fence(); }" if any(x.kind == "rview" and x.mut for _b, x in st.items) else "}")

    def st_eval(self, st):
        self.emit(st.at.line, self.x(st.x) + ";")

    def st_check(self, st):
        self.emit(st.at.line, f"DSL_CHECK({self.x(st.x)});")

    def st_return(self, st):
        self.emit(st.at.line, f"return {self.x(st.x) if st.x is not None else '0'};")

    def st_break(self, st):
        self.emit(st.at.line, "break;")

    def st_continue(self, st):
        self.emit(st.at.line, "continue;")

    def st_if(self, st, prefix=False):
        text = f"if ({self.x(st.cond)}) {{"
        if prefix:
            self.prefix(st.at.line, "} else " + text)
        else:
            self.emit(st.at.line, text)
        self.scoped(lambda: self.block(st.then))
        if st.elif_:
            self.st_if(st.orelse[0], prefix=True)
            return
        if st.orelse:
            if st.else_line is None:
                self.emit(getattr(st, "then_line", st.at.line), "} else {")
            else:
                self.prefix(st.else_line, "} else {")
            self.scoped(lambda: self.block(st.orelse))
        self.emit(st.at.end_line, "}")

    def st_while(self, st):
        self.emit(st.at.line, f"while ({self.x(st.cond)}) {{")
        self.scoped(lambda: self.block(st.body))
        self.emit(st.at.end_line, "}")

    def st_for(self, st):
        if st.loop == "units" and st.group:
            # single-trip on grouped cores (host contract, checked once per launch)
            self.emit(st.at.line, f"DSL_CHECK({st.group.name}.is_none() || {self.x(st.count)} == 1);")
        i = st.b.name
        rev = getattr(st, "rev", False)
        hoisted = self.hoisted_views(st)
        checks = " ".join(self.hoist_check(v, es, form) for v, es, form in hoisted)
        head = f"{{ const uint32_t __lo = {self.x(st.lo)}; const uint32_t __hi = {self.x(st.hi)};"
        if checks:
            head += f" if (__lo < __hi) {{ {checks} }}"
        if rev:
            head += f" for (uint32_t {i} = __hi; {i}-- > __lo;) {{"
        else:
            head += f" for (uint32_t {i} = __lo; {i} < __hi; ++{i}) {{"
        self.emit(st.at.line, head)
        saved = self.unchecked
        self.unchecked = saved | {(v.id, st.b.id if form is None else id(form[2])) for v, _es, form in hoisted}
        self.scoped(lambda: self.block(st.body))
        self.unchecked = saved
        self.emit(st.at.end_line, "} }")

    unchecked = frozenset()

    def unchecked_index(self, base, idx):
        """A view element index within the view's bound checked before the loop: the hoisted loop variable
        itself, or it shifted right by a constant."""
        if base.kind != "var":
            return False
        if (base.b.id, id(idx)) in self.unchecked:
            return True
        if idx.kind == "bin" and idx.op == ">>" and idx.b.kind == "lit":
            idx = idx.a
        return idx.kind == "var" and (base.b.id, idx.b.id) in self.unchecked

    def hoist_check(self, v, es, form):
        """The bound check before a loop of a view indexed by its variable i (form None: i itself or i >> c)
        or by c * i + k (k loop-invariant): the largest index is within the view, without overflow."""
        if form is None:
            return f"DSL_CHECK(__hi <= {v.name}.len / {es});"
        c, k, _node = form
        kk = "0u" if k is None else self.x(k)
        return (f"{{ const uint32_t __m = {v.name}.len / {es}; const uint32_t __k = {kk}; "
                f"DSL_CHECK(__m > __k && __hi - 1 <= (__m - 1 - __k) / {c}); }}")

    @staticmethod
    def affine(idx, b, invariant):
        """(c, k) when idx is c * i + k of loop variable binding b (c a literal >= 1, k None or a
        loop-invariant expression), else None."""
        def term(x):
            if x.kind == "var" and x.b is b:
                return 1
            if x.kind == "bin" and x.op == "*":
                for p, q in ((x.a, x.b), (x.b, x.a)):
                    if p.kind == "lit" and isinstance(p.value, int) and p.value >= 1 and q.kind == "var" and q.b is b:
                        return p.value
            return None
        c = term(idx)
        if c is not None:
            return (c, None) if c != 1 else None  # (i itself: the plain rule)
        if idx.kind == "bin" and idx.op == "+":
            for p, q in ((idx.a, idx.b), (idx.b, idx.a)):
                c = term(p)
                if c is not None and invariant(q):
                    return (c, q)
        return None

    def hoisted_views(self, st):
        """Typed views declared outside loop `st` that its body indexes with exactly the loop variable
        (and the loop variable is never assigned): [(view binding, element bytes)]."""
        from .ext_views import ELEM_BYTES, view_elem
        from .infer import walk

        found, inner, assigned = {}, set(), set()
        for y in walk(st.body):
            if y.kind in ("let", "with"):
                for b in (y.bs if y.kind == "let" else [b for b, _x in y.items]):
                    inner.add(b.id)
            if y.kind == "assign" and getattr(y.target, "kind", None) == "var":
                assigned.add(y.target.b.id)
            if y.kind == "for" and getattr(y, "b", None) is not None:
                inner.add(y.b.id)  # (a nested loop's variable is not invariant here)
            if y.kind == "assign" and getattr(y.target, "kind", None) == "var" and y.target.b is st.b:
                return []

        def invariant(x):
            """Loop-invariant: literals and variables bound outside the loop and not assigned in it."""
            return all(z.kind in ("lit", "var", "bin") and (z.kind != "var" or (z.b is not st.b and z.b.id not in inner
                                                                                 and z.b.id not in assigned))
                       for z in walk(x))

        affine = []
        for y in walk(st.body):
                idx = y.idx.a if y.kind == "index" and y.idx.kind == "bin" and y.idx.op == ">>" and \
                    y.idx.b.kind == "lit" else getattr(y, "idx", None)  # (i >> c is within the view when i is)
                if y.kind == "index" and y.base.kind == "var" and idx.kind == "var" and idx.b is st.b:
                    v = view_elem(y.base.ty)
                    if v is not None and y.base.ty != "View":
                        found[y.base.b.id] = (y.base.b, ELEM_BYTES[v[0]], None)
                elif y.kind == "index" and y.base.kind == "var" and idx is not None:
                    v = view_elem(y.base.ty)
                    f = self.affine(y.idx, st.b, invariant) if v is not None and y.base.ty != "View" else None
                    if f is not None:
                        affine.append((y.base.b, ELEM_BYTES[v[0]], (f[0], f[1], y.idx)))
        return [v for k, v in found.items() if k not in inner] + [v for v in affine if v[0].id not in inner]

    def st_static_copies(self, st):
        """A static loop's lowered copies, inline on the loop's last line."""
        saved = self.force
        self.force = st.at.end_line
        for c in st.copies:
            self.st_block(c)
        self.force = saved

    def st_inline(self, st):
        saved = self.force
        self.force = self.force or st.line  # nested inlining stays on the outermost line
        if getattr(st, "outline", False):
            self.emit(st.line, "dsl::outline([&]() {")
            self.scoped(lambda: self.block(st.body))
            self.emit(st.line, "});")
        else:
            self.block(st.body)
        self.force = saved

    def st_block(self, st):
        self.emit(st.at.line, "{")
        self.scoped(lambda: self.block(st.body))
        self.emit(st.at.line, "}")

    def st_inline_noscope(self, st):
        self.block(st.body)

    def st_closure(self, st):
        ps = ", ".join(f"{SCALAR[b.ty]} {b.name}" for b in st.params)
        self.scopes[-1].add(st.name)
        self.emit(st.at.line, f"auto {st.name} = [&]({ps}) {{")
        self.scoped(lambda: self.block(st.body))
        self.emit(st.ret_line or st.at.end_line, f"return {self.x(st.ret)}; }};")

    # ---- expressions ----
    def x(self, e):
        return getattr(self, "x_" + e.kind, self.x_unknown)(e)

    def x_unknown(self, e):
        self.unsupported(f"expression {e.kind}", getattr(e, "at", None))

    def x_lit(self, e):
        if e.value is None:
            self.unsupported("a None value", getattr(e, "at", None))
        if isinstance(e.value, bool):
            return "true" if e.value else "false"
        if isinstance(e.value, float):
            return f32_lit(e.value)
        return f"{e.value}u" if e.value < 2**31 else f"{e.value:#x}u"

    def x_neg(self, e):
        return f"(-{self.x(e.a)})"

    def x_enum(self, e):
        return f"{e.enum}::{e.member}"

    def x_var(self, e):
        return e.b.name

    def x_const(self, e):
        return e.name

    def x_res(self, e):
        return e.name

    def x_arg(self, e):
        return f"{self.x(e.base)}.{e.field}"

    def x_field(self, e):
        return f"{self.x(e.base)}.{e.name}"

    def x_index(self, e):
        v = self.view_load(e.base, e.idx)
        if v is not None:
            return v
        if e.base.ty == "Words":
            return f"{self.x(e.base)}[{self.x(e.idx)}]"
        return f"{self.x(e.base)}.at({self.x(e.idx)}, __LINE__)"

    def x_bin(self, e):
        return f"({self.x(e.a)} {e.op} {self.x(e.b)})"

    def x_cmp(self, e):
        return f"({self.x(e.a)} {e.op} {self.x(e.b)})"

    def x_not(self, e):
        return f"!{self.x(e.a)}"

    def x_boolop(self, e):
        return "(" + f" {e.op} ".join(self.x(v) for v in e.vals) + ")"

    def x_ifx(self, e):
        return f"({self.x(e.c)} ? {self.x(e.a)} : {self.x(e.b)})"

    def x_tuple(self, e):
        return f"dsl::tup({', '.join(self.x(v) for v in e.elts)})"

    def x_array(self, e):
        if len(e.elts) > 1 and all(v is e.elts[0] for v in e.elts) and e.elts[0].kind == "lit":
            v = e.elts[0]
            return f"dsl::array_rep<{SCALAR[v.ty]}, {len(e.elts)}>({self.x(v)})"
        return f"dsl::array_of({', '.join(self.x(v) for v in e.elts)})"

    def x_lambda(self, e):
        ps = ", ".join(f"{SCALAR.get(b.ty, 'uint32_t')} {b.name}" for b in e.params)
        return f"[&]({ps}) {{ return {self.x(e.body)}; }}"

    def arg(self, mode, x):
        if mode in ("noc_mut", "noc"):
            return "noc"
        return self.x(x)

    def x_call(self, e):
        if any(a is not None and a.kind == "rslot" for _m, a in e.args):
            self.unsupported("read-ahead ring slots as call operands", getattr(e, "at", None))
        args = [self.arg(m, x) for m, x in e.args]
        if e.recv is None:
            from . import hal

            ns = "dsl::" if e.fn in hal.FUNCTIONS else ""
            return f"{ns}{e.fn.replace('.', '::')}({', '.join(args)})"
        if getattr(e.recv, "ty", None) == "Tensix":
            # a library engine's init: a free function of the library taking the Tensix
            return f"{e.fn}({', '.join([self.x(e.recv)] + args)})"
        return f"{self.x(e.recv)}.{e.fn}({', '.join(args)})"

    def x_slots(self, e):
        return f"{self.x(e.region)}.slots<{e.n}>({self.x(e.size)})"

    def x_split(self, e):
        return f"{self.x(e.txns)}.into_array()"

    def x_builtin(self, e):
        a = [self.x(v) for v in e.args]
        n = e.name
        if n in ("min", "max", "cdiv", "clip", "mulhi", "clz", "fma", "bits", "from_bits", "stamp"):
            return f"dsl::{n}({', '.join(a)})"
        if n == "int":
            return f"uint32_t({a[0]})"
        if n == "float":
            return f"float({a[0]})"
        if n == "len":
            return self.view_len(e.args[0]) or f"{a[0]}.len()"
        self.unsupported(f"builtin {n}", getattr(e, "at", None))

    def x_struct(self, e):
        return f"{e.name}{{{', '.join(self.x(v) for _n, v in e.fields)}}}"

    def x_ring(self, e):
        self.unsupported("write rings", getattr(e, "at", None))

    def x_hcall(self, e):
        return f"{e.name}({', '.join(self.x(a) for a in e.args)})"

    def x_group_new(self, e):
        a = e.args.name
        rb = e.round_bytes if isinstance(e.round_bytes, int) else self.x(e.round_bytes)
        # a member is (xy, lo, hi): its L1 behind the PCIe tile when on another chip
        return (f"({{ dsl::Opt<dsl::Mailbox> __g; if ({a}.peers.len() > 3u) {{ DSL_CHECK({a}.peers.len() <= "
                f"{3 * e.max_members}u); __g.value = dsl::Mailbox({self.x(e.recv)}, {self.x(e.ret)}, {a}.peers, "
                f"{a}.me, uint32_t(uintptr_t({a}.sync)), {e.rounds}u, {rb}); __g.has = true; }} __g; }})")

    def x_viewtuple(self, e):
        self.unsupported("views passed to the runtime", getattr(e, "at", None))

    def x_srange(self, e):
        return self.x(e.slot)

    def x_checked16(self, e):
        return f"({{ const uint32_t __n = {self.x(e.n)}; DSL_CHECK(__n % 16 == 0); __n; }})"

    def x_capped(self, e):
        return f"({{ const uint32_t __n = {self.x(e.n)}; DSL_CHECK(__n <= {self.x(e.cap)}); __n; }})"

    def x_gather(self, e):
        n, stride = (self.x(e.repeat[0]), self.x(e.repeat[1])) if e.repeat else ("1u", "0u")
        first, count = (self.x(e.among[0]), self.x(e.among[1])) if e.among else ("0u", "__m.members()")
        return (f"({{ auto &__m = {self.x(e.group)}.get(); auto __t = __m.gather(noc, {self.x(e.txn)}, "
                f"{self.x(e.src)}, {self.x(e.dst)}, {e.round}u, {n}, {stride}, {self.x(e.part)}, {first}, {count}); "
                "__t; })")

    def x_exchange(self, e):
        r = e.round
        g = f"auto &__m = {self.x(e.group)}.get();"
        if getattr(e, "to", None) is not None:
            to = self.x(e.to)
            return (f"({{ {g} auto __t = __m.publish_to(noc, {self.x(e.txn)}, {self.x(e.src)}, {r}u, "
                    f"dsl::array_of({self.x(e.record)}), {to}); const uint32_t __o = __m.offset({r}u); "
                    f"dsl::tup(__t, __m.me == {to} ? __m.wait({r}u) : __m.area(), __o); }})")
        if getattr(e, "scatter", None) is not None:
            f, n = e.scatter[0], e.scatter[1]
            me, c = self.x(e.me), (e.size if isinstance(e.size, int) else self.x(e.size))
            cnt = self.x(e.scatter[2]) if len(e.scatter) > 2 else f"{n}u"
            return (f"({{ {g} auto __f = {self.x(f)}; const uint32_t __cs = {c}; const uint32_t __c = {cnt}; "
                    f"DSL_CHECK(__c <= {n}u); dsl::Tup4<uint32_t, uint32_t, uint32_t, uint32_t> __p[{n}]; "
                    f"for (uint32_t __j = 0; __j < __c; ++__j) {{ auto __q = __f(__j); DSL_CHECK(__q.c + __q.d <= __cs); "
                    f"__p[__j] = {{__q.a, __q.b, {me} * __cs + __q.c, __q.d}}; }} "
                    f"auto __t = __m.publish_scatter(noc, {self.x(e.txn)}, {self.x(e.src)}, {r}u, __p, __c); "
                    f"const uint32_t __o = __m.offset({r}u); dsl::tup(__t, __m.wait({r}u), __o); }})")
        return (f"({{ {g} auto __t = __m.publish(noc, {self.x(e.txn)}, {self.x(e.src)}, {r}u, "
                f"dsl::array_of({self.x(e.record)})); const uint32_t __o = __m.offset({r}u); "
                f"dsl::tup(__t, __m.wait({r}u), __o); }})")

    # ---- read-ahead rings: one L1 slot of n items and ids first .. first + n of the library range ----
    def rr_let(self, st):
        x, b = st.x, st.bs[0]
        sz = f"__sz_{b.name}"
        self.rr_info = getattr(self, "rr_info", {})
        self.rr_info[b] = (x.n, x.first, sz)
        self.scopes[-1].add(b.name)
        self.emit(st.at.line, f"const uint32_t {sz} = {self.x(x.slots.size)}; auto {b.name} = "
                              f"{self.x(x.slots.region)}.take({x.n}u * {sz});")

    def rr_item(self, ring, idx):
        """(slot, item byte offset, transaction id, item size) code of item idx of a ring."""
        n, first, sz = self.rr_info[ring.b]
        k = f"(({self.x(idx)}) % {n}u)"
        return self.x(ring), f"({k} * {sz})", f"dsl::txn({first}u + {k})", sz

    def x_rslot(self, e):
        return self.x(e.ring)

    def x_rrnoc(self, e):
        slot, base, txn, sz = self.rr_item(e.slot.ring, e.slot.idx)
        off = self.x(e.off)
        if e.op == "read_range":
            tb, cnt = self.x(e.tb), self.x(e.count)
            return (f"({{ const dsl::Txn __t = {txn}; const uint32_t __b = {base} + {off}; const uint32_t __n = {cnt}; "
                    f"DSL_CHECK({off} + __n * {tb} <= {sz}); for (uint32_t __j = 0; __j < __n; ++__j) {{ "
                    f"dsl::read(noc, __t, {self.x(e.buf)}.locate({self.x(e.start)} + __j), {slot}, __b + __j * {tb}, "
                    f"{tb}); }} }})")
        if e.op in ("read_pieces", "write_pieces"):
            op = (f"dsl::read(noc, __t, __q.a, {slot}, __b + __q.b, __q.c)" if e.op == "read_pieces" else
                  f"dsl::write(noc, __t, {slot}, __b + __q.b, __q.a, __q.c)")
            return (f"({{ const dsl::Txn __t = {txn}; const uint32_t __b = {base}; auto __f = {self.x(e.fn)}; "
                    f"for (uint32_t __j = 0; __j < {self.x(e.n)}; ++__j) {{ auto __q = __f(__j); "
                    f"DSL_CHECK(__q.b + __q.c <= {sz}); {op}; }} }})")
        ln = self.x(e.len)
        if e.op == "read" and e.addr.kind == "local_addr":
            # a local copy: from a byte range of a slot of this core (at least the piece's length)
            src, soff, sn = self.x(e.addr.slot), self.x(e.addr.off), self.x(e.addr.n)
            return (f"({{ const uint32_t __l = {ln}; const uint32_t __so = {soff}; DSL_CHECK({off} + __l <= {sz} && "
                    f"__l <= {sn} && __so + {sn} <= {src}.len()); dsl::read(noc, {txn}, dsl::NocAddr{{__my_xy, "
                    f"{src}.addr() + __so}}, {slot}, {base} + {off}, __l); }})")
        if e.op == "read":
            return (f"({{ DSL_CHECK({off} + {ln} <= {sz}); dsl::read(noc, {txn}, {self.x(e.addr)}, {slot}, "
                    f"{base} + {off}, {ln}); }})")
        fn = "write_burst" if getattr(e, "burst", False) else "write"
        return (f"({{ DSL_CHECK({off} + {ln} <= {sz}); dsl::{fn}(noc, {txn}, {slot}, {base} + {off}, "
                f"{self.x(e.addr)}, {ln}); }})")

    def x_rring_wait(self, e):
        if e.idx is None:
            n, first, _sz = self.rr_info[e.ring.b]
            return f"({{ for (uint32_t __k = 0; __k < {n}u; ++__k) {{ noc.barrier_raw(dsl::txn({first}u + __k)); }} }})"
        return f"noc.barrier_raw({self.rr_item(e.ring, e.idx)[2]})"

    # ---- typed RISC views (ext_views.py): an address and a length; elements through the HAL ----
    def x_rview(self, e):
        t = e.target
        if t.kind == "rslot":
            slot, base, _txn, sz = self.rr_item(t.ring, t.idx)
            return f"dsl::View{{{slot}.addr() + {base}, {sz}}}"
        return f"dsl::View{{{self.x(t)}.addr(), {self.x(t)}.len()}}"

    @staticmethod
    def typed_view(ty):
        from .ext_views import view_elem

        return view_elem(ty) if ty != "View" else None

    VIEW_FN = {"u32": ("32", 4), "f32": ("32", 4), "u16": ("16", 2), "bf16": ("16", 2), "u8": ("8", 1)}

    def view_load(self, base, idx):
        """An element read of a typed view (None: not one): u16 / u8 widened to u32, bf16 to f32 (exact)."""
        v = self.typed_view(base.ty)
        if v is None:
            return None
        w, i = self.x(base), self.x(idx)
        ld = f"dsl::ld{self.VIEW_FN[v[0]][0]}{'u' if self.unchecked_index(base, idx) else ''}({w}, {i})"
        if v[0] == "bf16":
            return f"dsl::from_bits({ld} << 16)"
        return f"dsl::from_bits({ld})" if v[0] == "f32" else ld

    def view_len(self, x):
        v = self.typed_view(x.ty)
        if v is None:
            return None
        return f"({self.x(x)}.len / {self.VIEW_FN[v[0]][1]}u)"

    def view_store(self, st):
        t = st.target
        v = self.typed_view(t.base.ty)
        w, i = self.x(t.base), self.x(t.idx)
        val = self.x(st.x)
        if st.op is not None:
            val = f"({self.view_load(t.base, t.idx)} {st.op} {val})"
        val = {"u32": val, "u16": val, "u8": val, "f32": f"dsl::bits({val})", "bf16": f"dsl::bf16_bits({val})"}[v[0]]
        u = "u" if self.unchecked_index(t.base, t.idx) else ""
        self.emit(st.at.line, f"dsl::st{self.VIEW_FN[v[0]][0]}{u}({w}, {i}, {val});")

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The runtime surface the DSL knows: the declared HAL table (surface_hal.py: every exposed method and
function with its argument modes, types and result), plus what is not a HAL item (EXTRA_METHODS),
fields, structs and enums.

The C backend (c.py) emits calls of these as members and `dsl::` functions of src/dsl/hal.h. The table
is wider than hal.h: a kernel calling an entry hal.h does not define fails when its C++ is compiled.
"""

from . import surface_hal

# not HAL items: methods of a slot view
EXTRA_METHODS = {("View", "fill"): (["v:u32"], None)}

# engines written as DSL libraries (ttpy/dsl/lib/*.py) add their methods when a kernel imports them
METHODS = dict(surface_hal.METHODS)
METHODS.update(EXTRA_METHODS)
FUNCTIONS = dict(surface_hal.FUNCTIONS)
CONSUMES = set(surface_hal.CONSUMES)
RECV_MUT = set(surface_hal.RECV_MUT)

# methods that end the validity of references handed out by their receiver (ring slots)
INVALIDATES = {("Ring", "send"): "handed back to the ring"}

# struct fields with a DSL type (`usize` fields are converted to u32 where read)
FIELDS = {
    ("Params", "slot"): "Slot",
    ("Params", "fmt"): "Fmt",
    ("Params", "per_use"): "bool",
    ("Plan", "n"): "usize",
    ("Txns", "t0"): "Txn",
    ("Buffer", "num_banks"): "u32",
    ("Buffer", "base"): "u32",  # its address in every bank, and the bytes between its pages in a bank
    ("Buffer", "page_stride"): "u32",
    ("NocAddr", "xy"): "u32",  # a NOC address's endpoint and byte address (RISC address math, alignment)
    ("NocAddr", "addr"): "u32",
}

# structs built with keyword calls: name -> {field: type}
STRUCTS = {
    "Params": {"slot": "Slot", "fmt": "Fmt", "per_use": "bool"},
    "Runner": {"last": None},
    "NocAddr": {"xy": "u32", "addr": "u32"},  # NocAddr(xy=..., addr=...): an address built from its parts
}

# names the runtime provides: name -> DSL type
GLOBALS = {"NONE": "S"}

ENUMS = {
    "Plan": ("EMPTY",),
    "Fmt": ("Bf16", "Fp32", "Bfp8", "Int32", "Bfp4", "Uint16", "Uint8"),
    "FpuOp": ("Add", "Sub", "Mul"),
    "DstBlock": tuple(f"B{i}" for i in range(8)),
    "Bcast": ("Row", "Col", "Scalar"),
    "L1Base": ("Pack",),
}

# SFPU constant registers the kernels set per launch
LREGS = ("LABS", "LRND", "LONEF")

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Operator checks with unique host answers, shared by the PyTorch and JAX backends.

Every operator declares:
  axes      its shape and categorical parameters (shapes are first-class; see shapes.py);
  make      inputs (NumPy) and the host answer computed only with operations whose result is
            uniquely defined (integer arithmetic, exact copies, comparisons, IEEE conversions of
            exactly representable values);
  torch/jax backend implementations, or a stated reason why the operator does not apply;
  note      why the host answer is unique.

Categories: exact (zero tolerance), special (complex tan/tanh at large arguments, own criterion),
precision (precision-setting effects, reported separately from wrong results), sparse (embedding and
segment operations).

Shapes and values follow the plan of shapes.py: general rules (powers of two and their neighbours,
block multiples with small remainders, the limits of each integer type, log-spaced magnitudes over a
wide range, seeded random draws), together with every point of earlier builds.

Value bounds: float data are small integers. For an output with L contributing terms of
magnitude <= v, every partial sum is an integer of magnitude <= L*v^2 <= 2^s - 1 for the output
format (s = 8 bf16, 11 fp16, 24 fp32), so any summation order, tiling, split or reduced-precision
reduction is exact, and operands of <= 2 significant bits are exact under every matmul precision
setting (including JAX's default bf16 passes on TPU).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from . import shapes
from .run_profiles import COVERAGE_SHARE_S
from .shapes import Axes, boundary_values, powers_and_neighbours

OUT_LIMIT = {"fp32": 2 ** 24 - 1, "tf32": 2 ** 24 - 1, "bf16": 255, "fp16": 2047}  # tf32: FP32 accumulate and output
FLOAT_DTYPES = ("fp32", "bf16", "fp16")
# Multiply-add operators are crossed with every precision path (tensor-core paths included) and
# convolutions with both algorithm policies; see Op.cross. Operands keep <= 2 significant bits, so
# TF32 (11 bits) and BF16 (8 bits) represent them exactly; output limits above.
MULADD_PATHS = ("fp32", "tf32", "bf16", "fp16")
CONV_POLICIES = ("pinned", "library_default")


@dataclass
class Case:
    inputs: tuple
    expected: tuple
    alternates: dict = field(default_factory=dict)  # precision class: name -> (setting, tuple)
    compare: str = "exact"
    desc: str = ""


@dataclass
class Op:
    name: str
    category: str
    axes: Axes
    make: object
    torch: object = None
    jax: object = None
    torch_na: str | None = None
    jax_na: str | None = None
    note: str = ""
    cost: object = None          # params -> work estimate (elements or MACs)
    requires: tuple = ()          # ("x64",), ("ml_dtypes",)
    modes: tuple = ("jit", "eager")
    valid: object = None          # params -> bool: shapes outside the path's shape rule are not generated
    grid: object = ()             # a dense scan run on top of the sweep (standard and full): axis -> values, the full product
    max_cases: int | None = None  # per-operator case limit overriding the run's default
    cross: dict = field(default_factory=dict)  # Axis -> values run for EVERY shape case (precision paths, conv policy)
    cuda_points: tuple = ()        # Extra large shapes run on CUDA only (tensor-core scan), with cuda_budget and cuda_repeats
    cuda_budget: int | None = None
    cuda_repeats: int = 1
    reduced_reduction: bool | None = None  # Rounding checks pin cuBLAS half split-K reductions off (False)
    points_fn: object = None      # (level, device_kind) -> ordered explicit points, instead of the boundary sweep
    large_order: object = None    # points -> the CUDA large points in run order
    time_share: dict = field(default_factory=dict)  # Level -> seconds; later points are not run once it is used


def ints(rng, shape, lo, hi):
    return rng.randint(lo, hi + 1, size=shape).astype(np.int64)


def flt(x):
    return np.asarray(x, dtype=np.float32)


def _tdt(torch, name):
    return {"fp32": torch.float32, "tf32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "fp64": torch.float64}[name]


def _jdt(jnp, name):
    return {"fp32": jnp.float32, "tf32": jnp.float32, "bf16": jnp.bfloat16, "fp16": jnp.float16, "fp64": jnp.float64}[name]


def int_limits(lo, hi):
    """The values at and next to the limits of an integer type [lo, hi]: lo, lo + 1, lo + 2, hi - 2, hi - 1, hi, the values
    -2..2 that the type holds and, for an unsigned type, the signed boundary of the same width (2^(w-1) - 1, 2^(w-1),
    2^(w-1) + 1)."""
    vals = {lo, lo + 1, lo + 2, hi - 2, hi - 1, hi} | {v for v in (-2, -1, 0, 1, 2) if lo <= v <= hi}
    if lo == 0:
        half = (hi + 1) // 2
        vals |= {half - 1, half, half + 1}
    return sorted(v for v in vals if lo <= v <= hi)


def log_values(lo, hi, per_octave):
    """Magnitudes 2^(j / per_octave) from the first at or above lo up to hi (log-spaced over the whole range)."""
    j0, j1 = int(np.ceil(per_octave * np.log2(lo))), int(np.floor(per_octave * np.log2(hi)))
    return tuple(float(2.0 ** (j / per_octave)) for j in range(j0, j1 + 1))


def near(a):
    """2^a - 1, 2^a and 2^a + 1."""
    return (2 ** a - 1, 2 ** a, 2 ** a + 1)


def _bound(dtype, terms):
    """Largest v in 1..3 with terms*v^2 <= limit, or 0 if even v=1 is too large (then sparsify)."""
    for v in (3, 2, 1):
        if terms * v * v <= OUT_LIMIT[dtype]:
            return v
    return 0


# =========================================================================== exact: matmul
def make_matmul(p, rng):
    b, m, k, n, dt = p["batch"], p["m"], p["k"], p["n"], p["dtype"]
    if p.get("scan") == "tensor_core":  # Soak's signed-unit data: +/-1 on at most 128 active columns of A
        L = min(k, 128)
        a = np.zeros((b, m, k), np.int64)
        bb = rng.choice([-1, 1], (b, k, n)).astype(np.int64)
        e = np.zeros((b, m, n), np.int64)
        tail = int(p.get("tail", 0))  # The last `tail` columns are always active
        for i in range(b):
            if tail:
                act = np.sort(np.concatenate([rng.choice(k - tail, L - tail, replace=False), np.arange(k - tail, k)]))
            else:
                act = np.sort(rng.choice(k, L, replace=False))
            a1 = rng.choice([-1, 1], (m, L)).astype(np.int64)
            a[i][:, act] = a1
            e[i] = np.rint(a1.astype(np.float64) @ bb[i][act, :].astype(np.float64)).astype(np.int64)  # exact: |sums| <= 128
        if b == 1 and p["op"] == "mm":
            a, bb, e = a[0], bb[0], e[0]
        return Case((flt(a), flt(bb)), (e,), desc=f"tensor-core scan {p['op']} {b}x{m}x{k}x{n} {dt} A:{p['layout_a']}")
    v = _bound(dt, k)
    a = ints(rng, (b, m, k), -max(v, 1), max(v, 1))
    if v == 0:  # keep at most limit nonzeros per row so the bound holds
        keep = OUT_LIMIT[dt]
        mask = np.zeros((b, m, k), bool)
        for i in range(b):
            cols = rng.choice(k, keep, replace=False)
            mask[i][:, cols] = True
        a = np.where(mask, a, 0)
    bb = ints(rng, (b, k, n), -1 if v == 0 else -v, 1 if v == 0 else v)
    e = a @ bb
    if b == 1 and p["op"] == "mm":
        a, bb, e = a[0], bb[0], e[0]
    return Case((flt(a), flt(bb)), (e,), desc=f"{p['op']} {b}x{m}x{k}x{n} {dt} A:{p['layout_a']} B:{p['layout_b']}")


def torch_matmul(p, ctx):
    torch = ctx.torch

    def fn(a, b):
        dt = _tdt(torch, p["dtype"])
        a, b = a.to(dt), b.to(dt)
        if p["layout_a"] == "transposed":
            a = a.transpose(-1, -2).contiguous().transpose(-1, -2)
        if p["layout_b"] == "transposed":
            b = b.transpose(-1, -2).contiguous().transpose(-1, -2)
        return torch.matmul(a, b)
    return fn


def jax_matmul(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax

    def fn(a, b):
        dt = _jdt(jnp, p["dtype"])
        a, b = a.astype(dt), b.astype(dt)
        nd = a.ndim
        batch = (tuple(range(nd - 2)), tuple(range(nd - 2)))
        # "transposed" layout: pass the transposed array and contract the other dimension, so the
        # compiler sees different dimension numbers for the same mathematical product
        if p["layout_a"] == "transposed":
            a = jnp.swapaxes(a, -1, -2)
            ca = nd - 2
        else:
            ca = nd - 1
        if p["layout_b"] == "transposed":
            b = jnp.swapaxes(b, -1, -2)
            cb = nd - 1
        else:
            cb = nd - 2
        return lax.dot_general(a, b, (((ca,), (cb,)), batch))
    return fn


MATMUL_AXES = Axes(numeric={"m": (1, 4097), "k": (1, 4097), "n": (1, 4097), "batch": (1, 9)},
                   categorical={"layout_a": ["contiguous", "transposed"], "layout_b": ["contiguous", "transposed"],
                                "dtype": list(FLOAT_DTYPES), "op": ["mm", "bmm"]},
                   base={"m": 33, "k": 256, "n": 31, "batch": 1, "op": "mm"})


# On CUDA the matmul also runs large shapes with soak's signed-unit data, each case repeated 4 times like soak's
# device_repeats. Rule: (m, n, k) take every combination of exponents 7..13 with a + b + c = 30, i.e. every shape of
# about 2^30 multiply-adds whose sides are powers of two from 2^7 to 2^13 (each exponent in each role); each side is
# 2^x - 1, 2^x or 2^x + 1 in turn, and each shape runs on two of the four layouts, the pairs alternating. Batched products
# (batch 4): exponents 7..11 with a + b + c = 28, one layout each in turn. The last eight columns of A are always active
# ("tail"), so the end of every contraction carries data. The large points of earlier builds run with them, the
# whole list in rotation over K ranges, shapes and layouts (large_order).
LAYOUTS4 = (("contiguous", "contiguous"), ("transposed", "contiguous"), ("contiguous", "transposed"), ("transposed", "transposed"))


def exponent_triples(lo, hi, total):
    """Every (a, b, c) with lo <= a, b, c <= hi and a + b + c = total."""
    return [(a, b, c) for a in range(lo, hi + 1) for b in range(lo, hi + 1) for c in range(lo, hi + 1) if a + b + c == total]


def _near(x, j):
    return 2 ** x + (-1, 0, 1)[j % 3]


TENSOR_CORE_SCAN = tuple(
    {"m": _near(a, j), "n": _near(b, j + 1), "k": _near(c, j + 2), "batch": 1, "layout_a": la, "layout_b": lb, "op": "mm",
     "scan": "tensor_core", "tail": 8}
    for j, (a, b, c) in enumerate(exponent_triples(7, 13, 30)) for la, lb in (LAYOUTS4[::3], LAYOUTS4[1:3])[j % 2]) + tuple(
    {"m": _near(a, j), "n": _near(b, j + 1), "k": _near(c, j + 2), "batch": 4, "layout_a": LAYOUTS4[j % 4][0],
     "layout_b": LAYOUTS4[j % 4][1], "op": "bmm", "scan": "tensor_core", "tail": 8}
    for j, (a, b, c) in enumerate(exponent_triples(7, 11, 28)))


def large_order(points):
    """Large points in rotation: consecutive points step through the K ranges (powers of two), within each through the
    shapes, then the layouts."""
    return shapes.rotate(points, lambda p: p["k"].bit_length(),
                         lambda p: (p["m"].bit_length(), p["n"].bit_length(), p.get("batch", 1), p.get("path", "")),
                         lambda p: (p.get("layout_a", ""), p.get("layout_b", "")))


def cost_matmul(p):
    return p["batch"] * p["m"] * p["k"] * p["n"]


# =========================================================================== contraction coverage
# Every index of the contraction is checked to take part in the sum. [0, K) is split into groups of at most P indices,
# either in contiguous blocks (group = k // P) or by stride (group = k mod G). Group g is assigned to the output cell
# (row (g // n) mod m, column g mod n); A[i, k] = 1 where group(k) lands in row i, B[k, j] = 1 where it lands in column j,
# so C[i, j] is the number of indices of the groups in that cell, a small exact integer: a lost index makes some output
# short by one. P is chosen so that every cell stays exactly representable in the output format.
#
# Points, by the same rules at every level (the level's time share decides how far a run gets):
#   output shapes  m and n each 1, 15, 16, 17, 255, 256 or 257: 49 shapes, 1 x N, N x 1, square and flat among them;
#   contraction    every power of two and its neighbours, and K = B q + r for the block sizes B = 32, 64, 128 and 256,
#                  q a power of two or its neighbour up to 257 and r from -3 to 3; from 1 up to 2^15 + 3;
#   layouts        A and B each contiguous or a transposed view; partitions: contiguous blocks and stride;
#   paths          bf16, fp16, fp32, tf32 and fp64, each case on every path the device supports.
# Order: consecutive points step through the K ranges (powers of two), within each through the shapes, then the layouts
# and partitions (shapes.rotate), each of them starting every K range at another of its values. Every point of earlier
# builds (ops_runner.kept_points) is spread through the
# first part of the list, two points of the rules to each of them; quick then runs on to one point of every (K range,
# shape, layout) cell, standard and full through the whole grid.
COVER_LIMIT = {"bf16": 256, "fp16": 2048, "fp32": 2 ** 24, "tf32": 2 ** 24, "fp64": 2 ** 53}
COVER_PATHS = ("bf16", "fp16", "fp32", "tf32", "fp64")
COVER_SIDES = (1, 15, 16, 17, 255, 256, 257)
COVER_BLOCKS = (32, 64, 128, 256)
COVER_K_MAX = 2 ** 15 + 3
COVER_K = tuple(sorted({b * q + r for b in COVER_BLOCKS for q in powers_and_neighbours(1, 257) for r in range(-3, 4)
                        if 1 <= b * q + r <= COVER_K_MAX} | set(powers_and_neighbours(1, COVER_K_MAX))))
COVER_LAYOUTS = (("transposed", "contiguous"), ("contiguous", "contiguous"), ("contiguous", "transposed"),
                 ("transposed", "transposed"))
COVER_PARTITIONS = ("block", "stride")


def _cover_plan(m, k, n, dtype, part):
    """(P, G, group(k) array) or None when no group size keeps every cell exact."""
    cells = max(1, m * n)
    for P in (128, 64, 32, 16, 8, 4, 2, 1):
        G = -(-k // P)
        per_cell = -(-G // cells)
        if per_cell * P <= COVER_LIMIT[dtype]:
            idx = np.arange(k)
            return P, G, (idx // P if part == "block" else idx % G)
    return None


def cover_valid(p):
    return _cover_plan(p["m"], p["k"], p["n"], p.get("dtype", "fp32"), p.get("partition", "block")) is not None


def make_coverage(p, rng):
    m, k, n = p["m"], p["k"], p["n"]
    dtype, part = p.get("dtype", "fp32"), p.get("partition", "block")
    plan = _cover_plan(m, k, n, dtype, part)
    if plan is None:  # e.g. a shrunk shape: no group size keeps every output exact in this format
        raise ValueError("SHAPE_NOT_VALID_FOR_COVERAGE: no group size keeps every output exact in " + str(dtype))
    P, G, grp = plan
    row = (grp // n) % m
    col = grp % n
    a = np.zeros((m, k), np.float32)
    a[row, np.arange(k)] = 1.0
    b = np.zeros((k, n), np.float32)
    b[np.arange(k), col] = 1.0
    e = np.zeros((m, n), np.int64)
    np.add.at(e, (row, col), 1)
    return Case((a, b), (e,), desc=f"coverage {m}x{k}x{n} {part} P={P} A:{p.get('layout_a')} B:{p.get('layout_b')} {dtype}")


_COVER_GRID = []


def cover_grid():
    """The rule grid in its rotation order (computed once). The c-th (shape, layout) starts each K range at value c of the
    range (modulo its count; the stride partition half a range further), so the first round already meets every K."""
    if not _COVER_GRID:
        ranges = {}
        for k in COVER_K:
            ranges.setdefault(k.bit_length(), []).append(k)
        cells = [(m, n, la, lb) for m in COVER_SIDES for n in COVER_SIDES for la, lb in COVER_LAYOUTS]
        pts = []
        for c, (m, n, la, lb) in enumerate(cells):
            for i, part in enumerate(COVER_PARTITIONS):
                for ks in ranges.values():
                    s = (c + i * (len(ks) // 2)) % len(ks)
                    pts += [{"m": m, "k": k, "n": n, "layout_a": la, "layout_b": lb, "partition": part, "op": "mm",
                             "batch": 1} for k in ks[s:] + ks[:s]]
        _COVER_GRID.extend(shapes.rotate(pts, lambda p: p["k"].bit_length(), lambda p: (p["m"], p["n"]),
                                         lambda p: (p["layout_a"], p["layout_b"]), lambda p: p["partition"]))
    return _COVER_GRID


def coverage_points(level=None, kind=None):
    """The ordered list of a level (rules above): the kept points spread through the first part, then the rest of the
    rotation (quick: up to one point of every (K range, shape, layout) cell)."""
    from .ops_runner import kept_points
    grid = cover_grid()
    kept = kept_points("matmul_coverage", level or "standard")
    head = shapes.interleave(grid[:2 * len(kept)], kept)
    end = len(grid)
    if level == "quick":
        end = max(2 * len(kept), len({(p["k"].bit_length(), p["m"], p["n"], p["layout_a"], p["layout_b"]) for p in grid}))
    seen = {shapes._key(p) for p in head}
    return head + [p for p in grid[2 * len(kept):end] if shapes._key(p) not in seen]


# =========================================================================== exact: FP8 / INT8 matmul
def fp4_case_params(p):
    """Data kind and scale mode of an FP4 case: given by a large-scan point, else derived from its shape (the sweep axes
    are shared with INT8/FP8)."""
    from .fp4 import SCALE_MODES
    if "fp4_kind" in p:
        return p["fp4_kind"], SCALE_MODES[int(p["fp4_scale"]) % len(SCALE_MODES)]
    h = p["m"] * 7 + p["k"] * 3 + p["n"]
    return ("rich_mantissa", "zero_sum", "signed_unit")[h % 3], SCALE_MODES[(h // 3) % 3]


FP8_ACC = {}  # Path -> accumulator bits measured in this run's platform measurement (ops_runner sets it)


def fp8_case(p):
    """(kind, scale mode, output dtype) of an FP8 case, from its shape; +/-1 with tensor scales when this run has
    no measured accumulator width for the path; zero-sum needs k > 4n."""
    from .fp8 import SCALE_MODES, OUT_DTYPES
    if FP8_ACC.get(p["path"]) is None:
        return "signed_unit", "tensor", "fp32"
    h = p["m"] * 5 + p["k"] * 3 + p["n"] * 7
    kind = ("rich_mantissa", "zero_sum", "signed_unit")[h % 3]
    if kind == "zero_sum" and p["k"] < 4 * p["n"] + 16:
        kind = "rich_mantissa"
    mode = "tensor" if kind == "signed_unit" else SCALE_MODES[(h // 3) % 2]
    out = OUT_DTYPES[(h // 6) % 2] if kind == "rich_mantissa" else "fp32"
    return kind, mode, out


def make_lowp(p, rng):
    m, k, n, path = p["m"], p["k"], p["n"], p["path"]
    if path == "fp4_e2m1":  # Codes, flat scales and global scales as the device takes them; int64 host answer
        from . import fp4
        kind, mode = fp4_case_params(p)
        if kind == "zero_sum" and k < (n // 16 + (n // 16) % 2 + 2) * 16:
            kind = "rich_mantissa"  # too few blocks for a source/negation pair plus the targets at this shape
        gen = fp4.generate({"m": m, "k": k, "n": n, "kind": kind, "seed32": int(rng.randint(2 ** 31)),
                            "scale_mode": "ones" if kind == "signed_unit" else mode})
        return Case(fp4.device_inputs(gen), (gen["expected"],), desc=f"fp4_e2m1 {kind} {mode} {m}x{k}x{n}")
    if path == "int8":
        from .lowp import INT8_V_MAX
        v = INT8_V_MAX if k * INT8_V_MAX ** 2 <= 2 ** 31 - 1 else 1
        a, b = ints(rng, (m, k), -v, v), ints(rng, (k, n), -v, v)
    else:  # FP8 from fp8.py (data kinds x tensor/row-wise scales x fp32/bf16 output)
        from . import fp8
        kind, mode, out = fp8_case(p)
        gen = fp8.generate({"m": m, "k": k, "n": n, "kind": kind, "seed32": int(rng.randint(2 ** 31)), "scale_mode": mode,
                            "out_dtype": out, "acc_bits": FP8_ACC.get(path) or 24})
        return Case(fp8.device_inputs(gen), (gen["expected"],),
                    desc=f"{path} {kind} {mode} out {out} {m}x{k}x{n} (accumulator {FP8_ACC.get(path)} bits)")
    return Case((a.astype(np.float32), b.astype(np.float32)), (a @ b,), desc=f"{path} {m}x{k}x{n}")


def lowp_valid(p):
    from .lowp import shape_rule
    return shape_rule(p["path"], p["m"], p["k"], p["n"]) == (p["m"], p["k"], p["n"])


_LOWP_SUPPORT = {}


def torch_lowp(p, ctx):
    from .lowp import torch_support
    t, path = ctx.torch, p["path"]
    key = (ctx.device, path)
    if key not in _LOWP_SUPPORT:
        _LOWP_SUPPORT[key] = torch_support(t, ctx.device, path)
    state, why = _LOWP_SUPPORT[key]
    if state != "SUPPORTED":
        return why
    if path == "fp4_e2m1":
        from . import fp4
        _, mode = fp4_case_params(p)
        use_global = mode == "block_global"
        return lambda a, bt, sa, sb, gl: fp4.torch_call(t, ctx.device, a, bt, sa, sb, gl if use_global else None, "fp32")

    def fn(a, b):
        if path == "int8":
            from .lowp import _INT8_B_LAYOUT
            b8 = b.to(t.int8)
            if _INT8_B_LAYOUT.get(ctx.device) == "col":
                b8 = b8.t().contiguous().t()
            return t._int_mm(a.to(t.int8).contiguous(), b8)
        return None
    if path.startswith("fp8"):  # Fp8.py, staged errors
        from . import fp8
        _, mode, out = fp8_case(p)
        return lambda a, bt, sa, sb: fp8.torch_call(t, ctx.device, a, bt, sa, sb, mode, out, fast=path.endswith("fast"))
    return fn


def jax_lowp(p, ctx):
    from .lowp import jax_support
    j, lax, path = ctx.jnp, ctx.lax, p["path"]
    state, why = jax_support(ctx, path)
    if state != "SUPPORTED":
        return why
    if path == "int8":
        return lambda a, b: lax.dot_general(a.astype(j.int8), b.astype(j.int8), (((1,), (0,)), ((), ())), preferred_element_type=j.int32)
    _, mode, out = fp8_case(p)  # The same operands and scales as for PyTorch, applied after the fp32-accumulated dot

    def fn(a, bt, sa, sb):
        y = lax.dot_general(a.astype(j.float8_e4m3fn), bt.astype(j.float8_e4m3fn), (((1,), (1,)), ((), ())),
                            preferred_element_type=j.float32)
        y = y * (sa.reshape(-1, 1) if mode == "rowwise" else sa.reshape(-1)[0]) * (sb.reshape(1, -1) if mode == "rowwise" else sb.reshape(-1)[0])
        return y.astype(j.bfloat16) if out == "bf16" else y
    return fn


# FP4 and FP8 shapes run on CUDA in addition to the sweep, by the rule of the matmul scan: m = 2^a, n = 16 x 2^b and
# k = 32 x 2^c (the paths' shape rules: n a multiple of 16, k of 32 for FP4 and of 16 for FP8) for every a = 0..12,
# b = 0..8, c = 0..7 with a + b + c = 15 (about 2^24 multiply-adds), m being 2^a - 1, 2^a or 2^a + 1 in turn; the
# cube 2^11 x 2^11 x 2^11 (2^33); and the smallest shape each path allows. FP4 points take the three data kinds and the
# three scale modes in turn (all nine pairs); FP8 points run on both accumulation modes. The large points of the previous
# release run with them (large_order).
_LOWP_SHAPES = tuple((max(1, 2 ** a + (-1, 0, 1)[j % 3]), 16 * 2 ** b, 32 * 2 ** c)
                     for j, (a, b, c) in enumerate((a, b, c) for a in range(13) for b in range(9) for c in range(8)
                                                   if a + b + c == 15)) + ((2 ** 11, 2 ** 11, 2 ** 11),)
FP4_KINDS = ("rich_mantissa", "zero_sum", "signed_unit")
FP4_CUDA_POINTS = tuple({"m": m, "k": k, "n": n, "path": "fp4_e2m1", "fp4_kind": FP4_KINDS[j % 3], "fp4_scale": (j // 3) % 3}
                        for j, (m, n, k) in enumerate(((1, 16, 32),) + _LOWP_SHAPES))
FP8_CUDA_POINTS = tuple({"m": m, "k": k, "n": n, "path": path} for path in ("fp8_e4m3", "fp8_e4m3_fast")
                        for m, n, k in ((1, 16, 16),) + _LOWP_SHAPES)


# k and n: multiples of 16 (the shape rule): 16 times a power of two or its neighbour (16 x 1, 2, 3, 4, 5, 7, 8, 9, ...,
# 255, 256), and the multiples of 16 in the boundary table
LOWP_EDGES = sorted({16 * v for v in powers_and_neighbours(1, 256)} | {v for v in boundary_values(4096, 16) if v % 16 == 0})
LOWP_AXES = Axes(numeric={"m": (1, 4097), "k": (16, 4096), "n": (16, 4096)},
                 categorical={"path": ["int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1"]},
                 values={"k": LOWP_EDGES, "n": LOWP_EDGES},
                 base={"m": 33, "k": 256, "n": 64})


# =========================================================================== exact: convolution
def conv_ref(x, w, s, d, p, lhs_d=1):
    x, w = x.astype(np.int64), w.astype(np.int64)
    if lhs_d > 1:  # input dilation (transposed-convolution style): insert lhs_d-1 zeros between pixels
        N, C, H, W = x.shape
        xd = np.zeros((N, C, (H - 1) * lhs_d + 1, (W - 1) * lhs_d + 1), np.int64)
        xd[:, :, ::lhs_d, ::lhs_d] = x
        x = xd
    N, C, H, W = x.shape
    O, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    Ho = (H + 2 * p - d * (kh - 1) - 1) // s + 1
    Wo = (W + 2 * p - d * (kw - 1) - 1) // s + 1
    out = np.zeros((N, O, max(Ho, 0), max(Wo, 0)), np.int64)
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, :, i * d: i * d + s * (Ho - 1) + 1: s, j * d: j * d + s * (Wo - 1) + 1: s]
            out += np.einsum("nchw,oc->nohw", patch, w[:, :, i, j])
    return out


def _conv_valid(p):
    h, w = p["h"], p["w"]
    if p.get("lhs_d", 1) > 1:
        h, w = (h - 1) * p["lhs_d"] + 1, (w - 1) * p["lhs_d"] + 1
    eff = p["d"] * (p["k"] - 1) + 1
    return h + 2 * p["pad"] >= eff and w + 2 * p["pad"] >= eff


def make_conv(p, rng):
    if not _conv_valid(p):
        raise ValueError("SHAPE_NOT_VALID_FOR_KERNEL")
    terms = p["c"] * p["k"] * p["k"]
    v = max(1, _bound(p["dtype"], terms) or 1)
    x = ints(rng, (p["n"], p["c"], p["h"], p["w"]), -v, v)
    wt = ints(rng, (p["o"], p["c"], p["k"], p["k"]), -1 if terms * v > OUT_LIMIT[p["dtype"]] else -v, 1 if terms * v > OUT_LIMIT[p["dtype"]] else v)
    e = conv_ref(x, wt, p["s"], p["d"], p["pad"], p.get("lhs_d", 1))
    if p.get("reduce"):
        e = e.sum(axis=tuple(p["reduce"]))
    return Case((flt(x), flt(wt)), (e,), desc=_desc(p))


def _desc(p):
    return " ".join(f"{k}={v}" for k, v in p.items())


def torch_conv(p, ctx):
    torch, F = ctx.torch, ctx.torch.nn.functional
    if p.get("lhs_d", 1) > 1:
        return "input (lhs) dilation is not a conv2d argument in PyTorch"

    def fn(x, wt):
        dt = _tdt(torch, p["dtype"])
        x, wt = x.to(dt), wt.to(dt)
        # the convolution policy (pinned direct/GEMM or library default) and the TF32 switches are set
        # by the runner's path context for this case
        y = F.conv2d(x, wt, stride=p["s"], padding=p["pad"], dilation=p["d"])
        if p.get("bitcast"):
            y = y.float().view(torch.int32).view(torch.float32)
        if p.get("reduce"):
            y = y.float().sum(dim=tuple(p["reduce"]))
        return y
    return fn


def jax_conv(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax

    def fn(x, wt):
        dt = _jdt(jnp, p["dtype"])
        x, wt = x.astype(dt), wt.astype(dt)
        y = lax.conv_general_dilated(x, wt, (p["s"], p["s"]), ((p["pad"], p["pad"]), (p["pad"], p["pad"])),
                                     lhs_dilation=(p.get("lhs_d", 1),) * 2, rhs_dilation=(p["d"], p["d"]),
                                     dimension_numbers=("NCHW", "OIHW", "NCHW"))
        if p.get("bitcast"):  # a bit-preserving round trip (float32 -> int32 -> float32) between the convolution and the reduction
            y = lax.bitcast_convert_type(lax.bitcast_convert_type(y.astype(jnp.float32), jnp.int32), jnp.float32)
        if p.get("reduce"):
            y = y.astype(jnp.float32).sum(axis=tuple(p["reduce"]))
        return y
    return fn


# ------------------------------------------------------------------ cases that expose precision below the declared type
CANCEL_L = {"bf16": 512, "fp16": 4096, "fp32": 4096}


def make_matmul_cancel(p, rng):
    """Each row of A holds +L, +s and -L in three different 512-wide segments of the contraction (s = +-1), B is all
    ones, so every output is s: exact with an FP32 accumulator, 0 when the running sum is kept in the half format
    (L + 1 is not representable there: L = 2^(s + 1) for a format of s significant bits, 512 for bf16, 4096 for fp16)."""
    m, k, n, dt = p["m"], p["k"], p["n"], p["dtype"]
    if k < 1100:
        raise ValueError("SHAPE_NOT_VALID_FOR_CANCELLATION: k >= 1100 needed for three 512-wide segments")
    L = CANCEL_L[dt]
    a = np.zeros((m, k), np.int64)
    s = rng.choice([-1, 1], m).astype(np.int64)
    p0 = rng.randint(0, 512, m)
    p1 = rng.randint(512, 1024, m)
    p2 = rng.randint(1024, k, m)
    order = rng.randint(0, 3, m)  # which segment holds +s: the cancelling pair is not always adjacent in the sum
    for i in range(m):
        pos = [p0[i], p1[i], p2[i]]
        j = order[i]
        small = pos[j]
        big = [q for t, q in enumerate(pos) if t != j]
        a[i, big[0]], a[i, big[1]], a[i, small] = L, -L, s[i]
    b = np.ones((k, n), np.int64)
    e = np.repeat(s[:, None], n, axis=1)
    return Case((flt(a), flt(b)), (e,), desc=f"cancellation L={L} {m}x{k}x{n} {dt} A:{p['layout_a']} B:{p['layout_b']}")


def jax_matmul_cancel(p, ctx):
    """XLA's CPU backend does not promise an FP32-width accumulator for FP16 dots on x86-64 (KNOWN §5): not applicable."""
    import platform as _pf
    if p["dtype"] == "fp16" and getattr(ctx, "platform", None) == "cpu" and _pf.machine() in ("x86_64", "AMD64"):
        return "XLA_CPU_FP16_ACCUMULATOR_WIDTH_NOT_GUARANTEED (KNOWN_SOFTWARE_STACK_ISSUES.md §5)"
    return jax_matmul(p, ctx)


CANCEL_AXES = Axes(numeric={"m": (2, 65), "k": (1100, 4097), "n": (2, 65)},
                   categorical={"layout_a": ["contiguous", "transposed"], "layout_b": ["contiguous", "transposed"],
                                "dtype": ["bf16", "fp16", "fp32"]},
                   base={"m": 33, "k": 2049, "n": 31})


def make_conv_wide(p, rng):
    """float64 convolution with inputs 2^30 + r (|r| <= 255) and weights in {-1, 1}: exact in float64 (sums < 2^53), but
    not representable in float32, so a convolution computed in float32 must be wrong."""
    if not _conv_valid(p):
        raise ValueError("SHAPE_NOT_VALID_FOR_KERNEL")
    x = (2 ** 30 + ints(rng, (p["n"], p["c"], p["h"], p["w"]), -255, 255)).astype(np.int64)
    wt = rng.choice([-1, 1], (p["o"], p["c"], p["k"], p["k"])).astype(np.int64)
    e = conv_ref(x, wt, p["s"], p["d"], p["pad"])
    return Case((x.astype(np.float64), wt.astype(np.float64)), (e,), desc="wide fp64 " + _desc(p))


def jax_conv_wide(p, ctx):
    return jax_conv(p, ctx)


WIDE_CONV_AXES = Axes(numeric={"n": (1, 3), "c": (1, 9), "o": (1, 5), "h": (3, 33), "w": (3, 33), "k": (1, 4), "s": (1, 2),
                               "d": (1, 2), "pad": (0, 2)}, categorical={"dtype": ["fp64"]},
                      base={"n": 1, "c": 3, "o": 4, "h": 8, "w": 8, "k": 3, "s": 1, "d": 1, "pad": 0})


def cost_conv(p):
    return p["n"] * p["o"] * p["c"] * p["k"] * p["k"] * p["h"] * p["w"] * max(1, p.get("lhs_d", 1)) ** 2


CONV_AXES = Axes(numeric={"n": (1, 9), "c": (1, 65), "o": (1, 65), "h": (1, 129), "w": (1, 257), "k": (1, 5),
                          "s": (1, 3), "d": (1, 3), "pad": (0, 2), "lhs_d": (1, 3)},  # lhs_d: input dilation
                 categorical={"dtype": list(FLOAT_DTYPES)},
                 base={"n": 2, "c": 3, "o": 4, "h": 17, "w": 17, "k": 3, "s": 1, "d": 1, "pad": 0, "lhs_d": 1})


# =========================================================================== exact: window reductions
def window_valid(p):
    return p["h"] >= p["kh"] and p["w"] >= p["kw"]


def make_window(p, rng):
    if p["h"] < p["kh"] or p["w"] < p["kw"]:
        raise ValueError("SHAPE_NOT_VALID_FOR_WINDOW")
    dt = p.get("dtype", "fp32")
    lo, hi = (-99, 99) if p["op"] == "max" else (-3, 3)
    if dt in ("int8",):
        lo, hi = (-120, 120) if p["op"] == "max" else (-3, 3)
    x = ints(rng, (p["n"], p["c"], p["h"], p["w"]), lo, hi)
    H, W = p["h"], p["w"]
    Ho, Wo = (H - p["kh"]) // p["sh"] + 1, (W - p["kw"]) // p["sw"] + 1
    patches = [x[:, :, i: i + p["sh"] * (Ho - 1) + 1: p["sh"], j: j + p["sw"] * (Wo - 1) + 1: p["sw"]]
               for i in range(p["kh"]) for j in range(p["kw"])]
    e = np.sum(patches, axis=0) if p["op"] == "sum" else np.max(patches, axis=0)
    return Case((x,), (e,), desc=_desc(p))


def _wdt_t(torch, name):
    return {"int8": torch.int8, "int16": torch.int16, "int32": torch.int32}.get(name) or _tdt(torch, name)


def _wdt_j(jnp, name):
    return {"int8": jnp.int8, "int16": jnp.int16, "int32": jnp.int32}.get(name) or _jdt(jnp, name)


def torch_window(p, ctx):
    torch, F = ctx.torch, ctx.torch.nn.functional

    def fn(x):
        x = x.to(_wdt_t(torch, p.get("dtype", "fp32")))
        if p["op"] == "max":
            return F.max_pool2d(x, (p["kh"], p["kw"]), (p["sh"], p["sw"]))
        # window sum as an exact sum over an unfolded view; NOT avg_pool * window size (1/9 is not exact)
        return x.unfold(2, p["kh"], p["sh"]).unfold(3, p["kw"], p["sw"]).sum(dim=(-1, -2))
    return fn


def jax_window(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax

    def fn(x):
        x = x.astype(_wdt_j(jnp, p.get("dtype", "fp32")))
        init = (jnp.array(-jnp.inf, x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else jnp.array(jnp.iinfo(x.dtype).min, x.dtype)) \
            if p["op"] == "max" else jnp.array(0, x.dtype)
        return lax.reduce_window(x, init, lax.max if p["op"] == "max" else lax.add,
                                 (1, 1, p["kh"], p["kw"]), (1, 1, p["sh"], p["sw"]), "VALID")
    return fn


WINDOW_AXES = Axes(numeric={"n": (1, 3), "c": (1, 4), "h": (1, 257), "w": (1, 513), "kh": (1, 4), "kw": (1, 4), "sh": (1, 4), "sw": (1, 4)},
                   categorical={"op": ["sum", "max"], "dtype": ["fp32", "bf16", "fp16", "int8", "int16"]},
                   base={"n": 1, "c": 3, "h": 9, "w": 16, "kh": 3, "kw": 3, "sh": 1, "sw": 1})


# =========================================================================== exact: reductions
def make_reduce(p, rng):
    a, b, c = p["a"], p["b"], p["c"]
    if p["op"] == "arg":
        x = np.stack([rng.permutation(a * 2)[:a] for _ in range(b * c)], axis=1).reshape(a, b, c)  # distinct values per column
        return Case((flt(x),), (np.argmax(x, axis=0), np.argmin(x, axis=0)), desc=_desc(p))
    x = ints(rng, (a, b, c), -50, 50)
    ax = (0, 2)
    return Case((flt(x),), (x.sum(axis=ax), x.max(axis=ax), x.min(axis=ax), np.abs(x).sum(axis=ax)), desc=_desc(p))


def torch_reduce(p, ctx):
    torch = ctx.torch

    def fn(x):
        if p["op"] == "arg":
            return torch.argmax(x, dim=0), torch.argmin(x, dim=0)
        return x.sum(dim=(0, 2)), x.amax(dim=(0, 2)), x.amin(dim=(0, 2)), x.abs().sum(dim=(0, 2))
    return fn


def jax_reduce(p, ctx):
    jnp = ctx.jnp

    def fn(x):
        if p["op"] == "arg":
            return jnp.argmax(x, axis=0), jnp.argmin(x, axis=0)
        return x.sum(axis=(0, 2)), x.max(axis=(0, 2)), x.min(axis=(0, 2)), jnp.abs(x).sum(axis=(0, 2))
    return fn


REDUCE_AXES = Axes(numeric={"a": (1, 4097), "b": (1, 1025), "c": (1, 9)}, categorical={"op": ["values", "arg"]},
                   base={"a": 33, "b": 17, "c": 2})


# =========================================================================== exact: cumulative sum of truncated values
def make_cumsum(p, rng):
    x = rng.randint(-40, 41, size=(p["r"], p["c"])) / 4.0
    t = np.trunc(x).astype(np.int64)
    ax = p["axis"]
    e = np.flip(np.cumsum(np.flip(t, ax), ax), ax) if p["reverse"] else np.cumsum(t, ax)
    return Case((flt(x),), (e,), desc=_desc(p))


def torch_cumsum(p, ctx):
    torch = ctx.torch

    def fn(x):
        t = x.to(torch.int32)
        if p["reverse"]:
            return torch.flip(torch.cumsum(torch.flip(t, (p["axis"],)), p["axis"]), (p["axis"],))
        return torch.cumsum(t, p["axis"])
    return fn


def jax_cumsum(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax
    return lambda x: lax.cumsum(x.astype(jnp.int32), axis=p["axis"], reverse=p["reverse"])


CUMSUM_AXES = Axes(numeric={"r": (1, 1025), "c": (1, 4097)}, categorical={"axis": [0, 1], "reverse": [False, True]},
                   base={"r": 17, "c": 33})


# =========================================================================== exact: scatter / gather
IDX_T = {"int8": np.int8, "uint8": np.uint8, "int16": np.int16, "int32": np.int32, "int64": np.int64}
IDX_MAX = {"int8": 127, "uint8": 255, "int16": 32767, "int32": 2 ** 31 - 1, "int64": 2 ** 63 - 1}


def _idx(n, dt):
    if n - 1 > IDX_MAX[dt]:
        raise ValueError(f"INDEX_TYPE_{dt}_CANNOT_ADDRESS_{n}")
    return IDX_T[dt]


def make_scatter(p, rng):
    """Indices stay within what the index type holds; the array may be longer than that (the low-level scatter writes
    into it with a narrow index). With `at`, a single element is written at that index (at index 0 when the index is
    not below the array length and what the type holds)."""
    n, dt = p["n"], IDX_T[p["idx"]]
    span = min(n, IDX_MAX[p["idx"]] + 1)
    if p.get("at") is not None:
        idx = np.array([p["at"] if p["at"] < span else 0])
        v = ints(rng, (1,), 1, 99)
        e = np.zeros(n, np.int64)
        e[idx] = v
        return Case((np.zeros(n, np.float32), idx.astype(dt), flt(v)), (e,), desc=_desc(p))
    q = min(p["q"], span)
    if p["op"] == "set":  # distinct indices: the result does not depend on update order
        idx = rng.choice(span, q, replace=False)
        v = ints(rng, (q,), 1, 99)
        e = np.zeros(n, np.int64)
        e[idx] = v
    else:  # duplicate indices allowed: integer sums are order-independent
        idx = rng.randint(0, span, size=q)
        v = ints(rng, (q,), -9, 9)
        e = np.zeros(n, np.int64)
        np.add.at(e, idx, v)
    return Case((np.zeros(n, np.float32), idx.astype(dt), flt(v)), (e,), desc=_desc(p))


def torch_scatter(p, ctx):
    torch = ctx.torch
    if p["idx"] in ("int8", "int16", "uint8"):
        return None
    if p.get("lowlevel"):
        return "no PyTorch equivalent of the low-level XLA scatter (lax.scatter); the indexing case covers PyTorch"

    def fn(z, i, v):
        i = i.to(torch.int64)
        return z.index_put((i,), v, accumulate=p["op"] == "add")
    return fn


def jax_scatter(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax
    if p.get("lowlevel"):  # lax.scatter directly: it takes any index type, also into an array longer than the type holds
        def fn(z, i, v):
            dn = lax.ScatterDimensionNumbers(update_window_dims=(), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(0,))
            idx = i.reshape(-1, 1)
            if p["op"] == "set":
                return lax.scatter(z, idx, v, dn, indices_are_sorted=False, unique_indices=True, mode="promise_in_bounds")
            return lax.scatter_add(z, idx, v, dn, mode="promise_in_bounds")
        return fn
    if p["n"] > IDX_MAX[p["idx"]]:
        return None  # jnp .at[] refuses: it normalises negative indices with n in the index type (OverflowError)
    return lambda z, i, v: z.at[i].set(v) if p["op"] == "set" else z.at[i].add(v)


SCATTER_AXES = Axes(numeric={"n": (1, 32769), "q": (1, 513)},
                    categorical={"op": ["set", "add"], "idx": ["int32", "int16", "int8", "uint8"], "lowlevel": [False, True]},
                    base={"n": 129, "q": 3})
# Array lengths at the limits of the index types (rule: 1, 2 and 2^7, 2^8, 2^15 with their neighbours, the largest
# values int8, uint8 and int16 hold)
INDEX_LENGTHS = (1, 2) + near(7) + near(8) + near(15)


def make_gather(p, rng):
    n, c, q, dt = p["n"], p["c"], p["q"], _idx(p["n"], p["idx"])
    x = ints(rng, (n, c), -99, 99)
    if p["op"] == "take":
        idx = rng.randint(0, n, size=q)
        return Case((flt(x), idx.astype(dt)), (x[idx],), desc=_desc(p))
    idx2 = rng.randint(0, c, size=(n, 2))
    return Case((flt(x), idx2.astype(np.int32)), (np.take_along_axis(x, idx2, axis=1),), desc=_desc(p))


def torch_gather(p, ctx):
    torch = ctx.torch
    if p["op"] == "take" and p["idx"] in ("int8", "int16", "uint8"):
        return None
    if p["op"] == "take":
        return lambda x, i: torch.index_select(x, 0, i.to(torch.int64))
    return lambda x, i: torch.gather(x, 1, i.to(torch.int64))


def jax_gather(p, ctx):
    jnp = ctx.jnp
    if p["op"] == "take":
        return lambda x, i: jnp.take(x, i, axis=0)
    return lambda x, i: jnp.take_along_axis(x, i, axis=1)


GATHER_AXES = Axes(numeric={"n": (1, 4097), "c": (1, 9), "q": (1, 1025)}, categorical={"op": ["take", "along"], "idx": ["int32", "int16", "int8", "uint8"]},
                   base={"n": 129, "c": 3, "q": 5})


# =========================================================================== exact: nested dynamic slice
def make_dslice(p, rng):
    H, W = p["H"], p["W"]
    h, w = max(1, min(H, p["h"])), max(1, min(W, p["w"]))
    edge = p["edge"]
    i = 0 if edge == "low" else (H - h if edge == "high" else rng.randint(0, H - h + 1))
    j = 0 if edge == "low" else (W - w if edge == "high" else rng.randint(0, W - w + 1))
    h2, w2 = max(1, h // 2), max(1, w // 2)
    i2 = 0 if edge == "low" else (h - h2 if edge == "high" else rng.randint(0, h - h2 + 1))
    j2 = 0 if edge == "low" else (w - w2 if edge == "high" else rng.randint(0, w - w2 + 1))
    dt = IDX_T[p["idx"]]
    if max(i, j, i2, j2) > IDX_MAX[p["idx"]]:
        raise ValueError(f"INDEX_TYPE_{p['idx']}_CANNOT_ADDRESS_START")
    x = ints(rng, (H, W), -99, 99)
    p2 = dict(p, h=h, w=w, h2=h2, w2=w2)
    return Case((flt(x), np.array(i, dt), np.array(j, dt), np.array(i2, dt), np.array(j2, dt)),
                (x[i:i + h, j:j + w][i2:i2 + h2, j2:j2 + w2],), desc=_desc(p2))


def _dsizes(p):
    h, w = max(1, min(p["H"], p["h"])), max(1, min(p["W"], p["w"]))
    return h, w, max(1, h // 2), max(1, w // 2)


def torch_dslice(p, ctx):
    torch = ctx.torch
    h, w, h2, w2 = _dsizes(p)

    def fn(x, i, j, i2, j2):  # starts arrive as device tensors; index arithmetic happens on the device
        r = torch.arange(h, device=x.device) + i.to(torch.int64)
        c = torch.arange(w, device=x.device) + j.to(torch.int64)
        y = x.index_select(0, r).index_select(1, c)
        r2 = torch.arange(h2, device=x.device) + i2.to(torch.int64)
        c2 = torch.arange(w2, device=x.device) + j2.to(torch.int64)
        return y.index_select(0, r2).index_select(1, c2)
    return fn


def jax_dslice(p, ctx):
    lax = ctx.lax
    h, w, h2, w2 = _dsizes(p)
    return lambda x, i, j, i2, j2: lax.dynamic_slice(lax.dynamic_slice(x, (i, j), (h, w)), (i2, j2), (h2, w2))


DSLICE_AXES = Axes(numeric={"H": (1, 4097), "W": (1, 1025), "h": (1, 1025), "w": (1, 513)},
                   categorical={"edge": ["low", "high", "random"], "idx": ["int32", "int16", "int8", "uint8"]},
                   base={"H": 65, "W": 33, "h": 17, "w": 9})


# =========================================================================== exact: top-k and sort
def _topk_axis(p):
    return 0 if p["op"].endswith("_axis0") else 1


def make_topk(p, rng):
    """top-k and sort of a [rows, cols] matrix along either axis; distinct values along that axis, so order and indices
    are unique."""
    r, c = p["rows"], p["cols"]
    if _topk_axis(p) == 1:
        x = np.stack([rng.permutation(c * 3)[:c] for _ in range(r)])
        if p["op"].startswith("topk"):
            k = min(c, p["k"])
            order = np.argsort(-x, axis=1, kind="stable")[:, :k]
            return Case((flt(x),), (np.take_along_axis(x, order, axis=1), order), desc=_desc(p))
        return Case((flt(x),), (np.sort(x, axis=1), np.argsort(x, axis=1, kind="stable")), desc=_desc(p))
    x = np.stack([rng.permutation(r * 2)[:r] for _ in range(c)], axis=1)
    if p["op"].startswith("topk"):
        k = min(r, p["k"])
        order0 = np.argsort(-x, axis=0, kind="stable")[:k]
        return Case((flt(x),), (np.take_along_axis(x, order0, axis=0), order0), desc=_desc(p))
    return Case((flt(x),), (np.sort(x, axis=0), np.argsort(x, axis=0, kind="stable")), desc=_desc(p))


def torch_topk(p, ctx):
    torch = ctx.torch
    ax = _topk_axis(p)
    if p["op"].startswith("topk"):
        k = min(p["cols"] if ax == 1 else p["rows"], p["k"])
        return lambda x: torch.topk(x, k, dim=ax)
    return lambda x: torch.sort(x, dim=ax, stable=True)


def jax_topk(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax
    ax = _topk_axis(p)
    if p["op"] == "topk":
        return lambda x: lax.top_k(x, min(p["cols"], p["k"]))
    if p["op"] == "topk_axis0":
        k = min(p["rows"], p["k"])

        def fn(x):  # top-k along dimension 0 as a key-value sort with an index iota
            idx = lax.broadcasted_iota(jnp.int32, x.shape, 0)
            v, i = lax.sort_key_val(-x, idx, dimension=0, is_stable=False)
            return -v[:k], i[:k]
        return fn
    return lambda x: (jnp.sort(x, axis=ax), jnp.argsort(x, axis=ax))


TOPK_OPS = ["topk", "topk_axis0", "sort", "sort_axis0"]  # along the last axis, or along axis 0
TOPK_AXES = Axes(numeric={"rows": (1, 4097), "cols": (1, 1025), "k": (1, 17)}, categorical={"op": TOPK_OPS},
                 base={"rows": 129, "cols": 4, "k": 8})


# =========================================================================== exact: casts, bitcasts, integer arithmetic
def make_cast(p, rng):
    n, w = p["n"], p["which"]
    if w == "int8->int32":
        x = ints(rng, (n,), -128, 127).astype(np.int8); return Case((x,), (x.astype(np.int64) * 3,), desc=w)
    if w == "uint8->int32":
        x = ints(rng, (n,), 0, 255).astype(np.uint8); return Case((x,), (x.astype(np.int64) + 1,), desc=w)
    if w == "int16->int32":
        x = ints(rng, (n,), -32768, 32767).astype(np.int16); return Case((x,), (x.astype(np.int64) - 7,), desc=w)
    if w == "int32->int8 (wrap)":
        x = ints(rng, (n,), -2 ** 31, 2 ** 31 - 1).astype(np.int32); return Case((x,), (x.astype(np.int8),), desc=w)
    if w == "int32->uint8 (wrap)":
        x = ints(rng, (n,), -2 ** 31, 2 ** 31 - 1).astype(np.int32); return Case((x,), (x.astype(np.uint8),), desc=w)
    if w == "float32->int32 (trunc)":
        x = (ints(rng, (n,), -4000, 4000) / 8.0).astype(np.float32); return Case((x,), (np.trunc(x).astype(np.int64),), desc=w)
    if w == "int32->float32 (exact range)":
        x = ints(rng, (n,), -2 ** 24 + 1, 2 ** 24 - 1).astype(np.int32); return Case((x,), (x.astype(np.float64),), desc=w)
    x = ints(rng, (n,), -2 ** 15, 2 ** 15 - 1).astype(np.int32); return Case((x,), (x.astype(np.int64),), desc=w)


CAST_KINDS = ["int8->int32", "uint8->int32", "int16->int32", "int32->int8 (wrap)", "int32->uint8 (wrap)",
              "float32->int32 (trunc)", "int32->float32 (exact range)", "int32->int16->int32"]


def torch_cast(p, ctx):
    t, w = ctx.torch, p["which"]
    return {"int8->int32": lambda x: x.to(t.int32) * 3, "uint8->int32": lambda x: x.to(t.int32) + 1,
            "int16->int32": lambda x: x.to(t.int32) - 7, "int32->int8 (wrap)": lambda x: x.to(t.int8),
            "int32->uint8 (wrap)": lambda x: x.to(t.uint8), "float32->int32 (trunc)": lambda x: x.to(t.int32),
            "int32->float32 (exact range)": lambda x: x.to(t.float32),
            "int32->int16->int32": lambda x: x.to(t.int16).to(t.int32)}[w]


def jax_cast(p, ctx):
    j, w = ctx.jnp, p["which"]
    return {"int8->int32": lambda x: x.astype(j.int32) * 3, "uint8->int32": lambda x: x.astype(j.int32) + 1,
            "int16->int32": lambda x: x.astype(j.int32) - 7, "int32->int8 (wrap)": lambda x: x.astype(j.int8),
            "int32->uint8 (wrap)": lambda x: x.astype(j.uint8), "float32->int32 (trunc)": lambda x: x.astype(j.int32),
            "int32->float32 (exact range)": lambda x: x.astype(j.float32),
            "int32->int16->int32": lambda x: x.astype(j.int16).astype(j.int32)}[w]


CAST_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"which": CAST_KINDS}, base={"n": 129})


def make_bitcast(p, rng):
    n = p["n"]
    if p["dir"] == "f32->i32":
        x = (rng.standard_normal(n) * 10.0 ** rng.randint(-20, 20, size=n)).astype(np.float32)
        x = np.where(np.isfinite(x) & (np.abs(x) >= 1e-30), x, np.float32(1.5)).astype(np.float32)
        return Case((x,), (x.view(np.int32).astype(np.int64),), desc="float32 bits -> int32")
    bits = rng.randint(-2 ** 31, 2 ** 31 - 1, size=n, dtype=np.int64).astype(np.int32)
    expo = (bits.view(np.uint32) >> 23) & 0xFF
    bits = np.where((expo == 0) | (expo == 255), np.int32(0x40490FDB), bits).astype(np.int32)  # no zero/subnormal/inf/NaN
    return Case((bits,), (bits.view(np.float32).astype(np.float64),), desc="int32 bits -> float32")


def torch_bitcast(p, ctx):
    t = ctx.torch
    return (lambda x: x.view(t.int32)) if p["dir"] == "f32->i32" else (lambda b: b.view(t.float32))


def jax_bitcast(p, ctx):
    j, lax = ctx.jnp, ctx.lax
    return (lambda x: lax.bitcast_convert_type(x, j.int32)) if p["dir"] == "f32->i32" else (lambda b: lax.bitcast_convert_type(b, j.float32))


BITCAST_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"dir": ["f32->i32", "i32->f32"]}, base={"n": 129})


def make_int32(p, rng):
    n, w = p["n"], p["which"]
    a = rng.randint(-2 ** 31 + 1, 2 ** 31 - 1, size=n, dtype=np.int64).astype(np.int32)
    b = rng.randint(-2 ** 31 + 1, 2 ** 31 - 1, size=n, dtype=np.int64).astype(np.int32)
    with np.errstate(over="ignore"):
        if w == "a*b+c (wrap)":
            c = rng.randint(-2 ** 31, 2 ** 31 - 1, size=n, dtype=np.int64).astype(np.int32)
            return Case((a, b, c), ((a * b + c),), desc=w)
        if w == "floor_divide":
            d = np.where(b % 1000 == 0, 7, b % 1000).astype(np.int32); return Case((a, d), (a // d,), desc=w)
        if w == "remainder":
            d = np.where(b % 1000 == 0, -13, b % 1000).astype(np.int32); return Case((a, d), (np.remainder(a, d),), desc=w)
        if w == "shifts":
            s = rng.randint(0, 32, size=n).astype(np.int32)
            left = (a.astype(np.int64) << s.astype(np.int64)) & 0xFFFFFFFF
            left = np.where(left >= 2 ** 31, left - 2 ** 32, left)  # two's-complement wrap of the 32-bit result
            return Case((a, s), (left, np.right_shift(a, s)), desc=w)
        return Case((a, b), (a & b, a | b, a ^ b), desc="bitwise and/or/xor")


INT32_KINDS = ["a*b+c (wrap)", "floor_divide", "remainder", "shifts", "bitwise"]


def torch_int32(p, ctx):
    t, w = ctx.torch, p["which"]
    if w == "a*b+c (wrap)":
        return lambda a, b, c: a * b + c
    if w == "floor_divide":
        return lambda a, d: t.div(a, d, rounding_mode="floor")
    if w == "remainder":
        return lambda a, d: t.remainder(a, d)
    if w == "shifts":
        return lambda a, s: (t.bitwise_left_shift(a, s), t.bitwise_right_shift(a, s))
    return lambda a, b: (a & b, a | b, a ^ b)


def jax_int32(p, ctx):
    j, w = ctx.jnp, p["which"]
    if w == "a*b+c (wrap)":
        return lambda a, b, c: a * b + c
    if w == "floor_divide":
        return lambda a, d: j.floor_divide(a, d)
    if w == "remainder":
        return lambda a, d: j.remainder(a, d)
    if w == "shifts":
        return lambda a, s: (j.left_shift(a, s), j.right_shift(a, s))
    return lambda a, b: (a & b, a | b, a ^ b)


INT32_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"which": INT32_KINDS}, base={"n": 129})


# Values next to the limits of the 32- and 64-bit integer types: +/-2^31, +/-2^32, +/-2^62, +/-2^63, each with its
# neighbours (those int64 holds), and -1, 0, 1
INT64_LIMITS = tuple(sorted({s * b + d for b in (2 ** 31, 2 ** 32, 2 ** 62, 2 ** 63) for s in (1, -1) for d in (-1, 0, 1)
                             if -2 ** 63 <= s * b + d <= 2 ** 63 - 1} | {-1, 0, 1}))


def _limit_pairs(limits, n):
    """Every pair of limit values, ordered by the difference of their positions (equal pairs first), truncated to n."""
    L = len(limits)
    a = [limits[i] for s in range(L) for i in range(L)]
    b = [limits[(i + s) % L] for s in range(L) for i in range(L)]
    return np.array(a[:n], np.int64), np.array(b[:n], np.int64)


# The values earlier builds started every case with (a holds them in order, b reversed)
INT64_EARLIER = np.array([2 ** 31 - 2, 2 ** 31 - 1, 2 ** 31, 2 ** 31 + 1, -2 ** 31 - 1, -2 ** 31, 2 ** 62, 2 ** 63 - 2,
                          2 ** 63 - 1, -2 ** 63 + 1, -2 ** 32, 2 ** 32 + 7], dtype=np.int64)


def make_int64(p, rng):
    """64-bit integer arithmetic: the values of earlier builds, then every pair of limit values, then random
    values. No division by zero (undefined) and no INT64_MIN // -1 (overflow)."""
    n, w = p["n"], p["which"]
    la, lb = _limit_pairs(INT64_LIMITS, n)
    a = np.concatenate([INT64_EARLIER, la, rng.randint(-2 ** 62, 2 ** 62, size=n, dtype=np.int64)])[:n]
    b = np.concatenate([INT64_EARLIER[::-1], lb, rng.randint(-2 ** 62, 2 ** 62, size=n, dtype=np.int64)])[:n]
    if w == "sign-extend":
        x8, x16, x32 = (np.concatenate([np.array(int_limits(lo, hi), np.int64), ints(rng, (n,), lo, hi)])[:n].astype(t_)
                        for lo, hi, t_ in ((-128, 127, np.int8), (-32768, 32767, np.int16), (-2 ** 31, 2 ** 31 - 1, np.int32)))
        return Case((x8, x16, x32), (x8.astype(np.int64), x16.astype(np.int64), x32.astype(np.int64)), desc=w)
    if w in ("div", "rem"):
        d = np.where(b == 0, 3, b)
        d = np.where((a == -2 ** 63) & (d == -1), 5, d)
        q = np.array([int(x) // int(y) for x, y in zip(a, d)], dtype=np.int64)  # Python ints: exact
        r = np.array([int(x) % int(y) for x, y in zip(a, d)], dtype=np.int64)
        return Case((a, d), (q,) if w == "div" else (r,), desc=w)
    if w == "mul (wrap)":
        prod = np.array([((int(x) * int(y) + 2 ** 63) % 2 ** 64) - 2 ** 63 for x, y in zip(a, b)], dtype=np.int64)
        return Case((a, b), (prod,), desc=w)
    return Case((a, b), ((a < b), (a == b), np.maximum(a, b)), desc="compare/max")


INT64_KINDS = ["div", "rem", "mul (wrap)", "compare", "sign-extend"]


def torch_int64(p, ctx):
    t, w = ctx.torch, p["which"]
    if w == "sign-extend":
        return lambda a, b, c: (a.to(t.int64), b.to(t.int64), c.to(t.int64))
    if w == "div":
        return lambda a, d: t.div(a, d, rounding_mode="floor")
    if w == "rem":
        return lambda a, d: t.remainder(a, d)
    if w == "mul (wrap)":
        return lambda a, b: a * b
    return lambda a, b: (a < b, a == b, t.maximum(a, b))


def jax_int64(p, ctx):
    j, w = ctx.jnp, p["which"]
    if w == "sign-extend":
        return lambda a, b, c: (a.astype(j.int64), b.astype(j.int64), c.astype(j.int64))
    if w == "div":
        return lambda a, d: j.floor_divide(a, d)
    if w == "rem":
        return lambda a, d: j.remainder(a, d)
    if w == "mul (wrap)":
        return lambda a, b: a * b
    return lambda a, b: (a < b, a == b, j.maximum(a, b))


INT64_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"which": INT64_KINDS}, base={"n": 129})


UNSIGNED_BITS = {"uint8": 8, "uint16": 16, "uint32": 32}


UNSIGNED_BAND = {"uint8": 20, "uint16": 300, "uint32": 2 ** 20}


def make_unsigned(p, rng):
    """Half of the pairs in a band around the signed boundary (the first third of them equal), then every pair of the
    type's limit values (int_limits: 0, 1, 2, the signed boundary and the maximum, with their neighbours), then random
    pairs over the whole range, every third of them equal."""
    n, dt = p["n"], p["dtype"]
    hi = 2 ** UNSIGNED_BITS[dt] - 1
    w, nb = UNSIGNED_BAND[dt], (n + 1) // 2
    ba = rng.randint(-w, w, size=nb, dtype=np.int64) + (hi + 1) // 2
    bb = rng.randint(-w, w, size=nb, dtype=np.int64) + (hi + 1) // 2
    bb[: nb // 3] = ba[: nb // 3]
    la, lb = _limit_pairs(int_limits(0, hi), n)
    ra, rb = rng.randint(0, hi + 1, size=n, dtype=np.int64), rng.randint(0, hi + 1, size=n, dtype=np.int64)
    rb[::3] = ra[::3]
    a = np.concatenate([ba, la, ra])[:n]
    b = np.concatenate([bb, lb, rb])[:n]
    a, b = a.astype(dt), b.astype(dt)
    return Case((a, b), ((a < b), (a >= b), np.maximum(a, b), np.minimum(a, b)), desc=dt)


def torch_unsigned(p, ctx):
    t = ctx.torch
    return lambda a, b: (a < b, a >= b, t.maximum(a, b), t.minimum(a, b))


def jax_unsigned(p, ctx):
    j = ctx.jnp
    return lambda a, b: (a < b, a >= b, j.maximum(a, b), j.minimum(a, b))


UNSIGNED_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"dtype": ["uint8", "uint16", "uint32"]}, base={"n": 129})


# =========================================================================== exact: data movement
def make_moves(p, rng):
    x = ints(rng, (p["a"], p["b"], p["c"]), -99, 99)
    s = p["roll"]
    y = np.flip(np.pad(np.roll(x.transpose(1, 0, 2), s, 0), ((1, 2), (0, 0), (0, 1))), 0)[:, ::2]
    return Case((flt(x),), (np.tile(np.concatenate([y, y[::-1]], axis=1), (1, 1, 2)),), desc=_desc(p))


def torch_moves(p, ctx):
    t, F = ctx.torch, ctx.torch.nn.functional

    def fn(x):
        y = t.roll(x.permute(1, 0, 2), p["roll"], 0)
        y = F.pad(y, (0, 1, 0, 0, 1, 2))
        y = t.flip(y, (0,))[:, ::2]
        return t.cat([y, t.flip(y, (0,))], dim=1).repeat(1, 1, 2)
    return fn


def jax_moves(p, ctx):
    j = ctx.jnp

    def fn(x):
        y = j.flip(j.pad(j.roll(x.transpose(1, 0, 2), p["roll"], 0), ((1, 2), (0, 0), (0, 1))), 0)[:, ::2]
        return j.tile(j.concatenate([y, y[::-1]], axis=1), (1, 1, 2))
    return fn


MOVES_AXES = Axes(numeric={"a": (1, 1025), "b": (1, 1025), "c": (1, 5), "roll": (0, 5)},
                  base={"a": 17, "b": 9, "c": 3, "roll": 1})


def make_transpose(p, rng):
    x = ints(rng, (p["b"], p["r"], p["c"]), -99, 99)
    return Case((flt(x),), (x.transpose(0, 2, 1), x.transpose(2, 1, 0)), desc=_desc(p))


def torch_transpose(p, ctx):
    return lambda x: (x.transpose(1, 2).contiguous(), x.permute(2, 1, 0).contiguous())


def jax_transpose(p, ctx):
    j = ctx.jnp
    return lambda x: (j.transpose(x, (0, 2, 1)), j.transpose(x, (2, 1, 0)))


TRANSPOSE_AXES = Axes(numeric={"b": (1, 9), "r": (1, 1025), "c": (1, 1025)},
                      base={"b": 1, "r": 8, "c": 128})


def make_onehot(p, rng):
    d, n, dt = p["depth"], p["n"], _idx(p["depth"], p["idx"])
    idx = rng.randint(0, d, size=n)
    a, b = ints(rng, (n, d), -9, 9), ints(rng, (n, d), -9, 9)
    e = np.where(np.eye(d, dtype=bool)[idx], a, b)
    return Case((idx.astype(dt), flt(a), flt(b)), (e,), desc=_desc(p))


def torch_onehot(p, ctx):
    t, F = ctx.torch, ctx.torch.nn.functional
    return lambda i, a, b: t.where(F.one_hot(i.to(t.int64), p["depth"]) > 0, a, b)


def jax_onehot(p, ctx):
    j = ctx.jnp
    import jax
    return lambda i, a, b: j.where(jax.nn.one_hot(i, p["depth"], dtype=j.float32) > 0, a, b)


ONEHOT_AXES = Axes(numeric={"depth": (1, 4097), "n": (1, 1025)}, categorical={"idx": ["int32", "int16", "int8", "uint8"]},
                   base={"depth": 129, "n": 33})


# =========================================================================== exact: loops and constant folding (JAX)
def make_loop(p, rng):
    """Trip count T from 0: a scan runs over T rows; fori and while run T iterations over an array of max(T, 1) rows; the
    bound of while is a value on the device, of while_constant a constant written into the function."""
    T, d = p["T"], p["d"]
    x = ints(rng, (T if p["kind"] == "scan" else max(T, 1), d), -9, 9)
    if p["kind"] == "scan":
        return Case((flt(x),), (np.cumsum(x, axis=0),), desc=_desc(p))
    if p["kind"] == "fori":
        return Case((flt(x),), ((x[:T] * np.arange(1, T + 1)[:, None]).sum(axis=0),), desc=_desc(p))
    if p["kind"] == "while_constant":
        return Case((flt(x),), (x[:T].sum(axis=0),), desc=_desc(p))
    bound = p["T"] if p.get("bound") is None else p["bound"]
    bound = min(bound, T)
    return Case((flt(x), np.int32(bound)), (x[:bound].sum(axis=0),), desc=_desc(p))


def jax_loop(p, ctx):
    j, lax = ctx.jnp, ctx.lax
    T, d = p["T"], p["d"]
    if p["kind"] == "scan":
        def fn(x):
            def step(c, row):
                c = c + row
                return c, c
            return lax.scan(step, j.zeros((d,), j.float32), x)[1]
        return fn
    if p["kind"] == "fori":
        return lambda x: lax.fori_loop(0, T, lambda i, acc: acc + x[i] * j.asarray(i + 1, j.float32), j.zeros((d,), j.float32))
    if p["kind"] == "while_constant":
        return lambda x: lax.while_loop(lambda s: s[0] < T, lambda s: (s[0] + 1, s[1] + x[s[0]]),
                                        (j.int32(0), j.zeros((d,), j.float32)))[1]
    return lambda x, n: lax.while_loop(lambda s: s[0] < n, lambda s: (s[0] + 1, s[1] + x[s[0]]), (j.int32(0), j.zeros((d,), j.float32)))[1]


LOOP_KINDS = ["scan", "fori", "while", "while_constant"]
LOOP_AXES = Axes(numeric={"T": (0, 1025), "d": (1, 257)}, categorical={"kind": LOOP_KINDS},
                 base={"T": 7, "d": 8})


CONST_KINDS = ["cumsum(int32(1.75))", "cumsum(int32(broadcast constant))", "cumsum(trunc consts)", "int16 wrap chain",
               "int8 wrap chain", "slice/pad/convert chain"]


def _consts(p):
    rng = np.random.RandomState(1234 + p["n"])
    return (rng.randint(-40, 41, size=p["n"]) / 4.0).astype(np.float32), rng.randint(-70000, 70000, size=p["n"]).astype(np.int64)


def broadcast_constant(p):
    """A constant m + f/4 (|m| <= 10, f = 1..3, so truncation drops a fraction), seeded by n."""
    rng = np.random.RandomState(4321 + p["n"])
    return float(rng.randint(-10, 11) + rng.randint(1, 4) / 4)


def make_const(p, rng):
    n, w = p["n"], p["kind"]
    c, big = _consts(p)
    x = ints(rng, (n,), -9, 9)
    if w == "cumsum(int32(1.75))":
        e = x + np.cumsum(np.full(n, 1, np.int64))
    elif w == "cumsum(int32(broadcast constant))":
        e = x + np.cumsum(np.full(n, int(np.trunc(broadcast_constant(p))), np.int64))
    elif w == "cumsum(trunc consts)":
        e = x + np.cumsum(np.trunc(c).astype(np.int64))
    elif w == "int16 wrap chain":
        e = x + big.astype(np.int32).astype(np.int16).astype(np.int64)
    elif w == "int8 wrap chain":
        e = x + big.astype(np.int32).astype(np.int8).astype(np.int64)
    else:
        q = np.pad(np.trunc(c).astype(np.int64), (2, 3))[::-1][1:n + 1]
        e = x + q
    return Case((flt(x),), (e,), desc=w)


def jax_const(p, ctx):
    """The constants are written into the traced function, so a compiler may fold them."""
    j = ctx.jnp
    n, w = p["n"], p["kind"]
    c, big = _consts(p)
    if w in ("cumsum(int32(1.75))", "cumsum(int32(broadcast constant))"):
        c0 = 1.75 if w == "cumsum(int32(1.75))" else broadcast_constant(p)
        return lambda x: x + j.cumsum(j.broadcast_to(c0, (n,)).astype(j.int32).astype(j.float32))
    if w == "cumsum(trunc consts)":
        return lambda x: x + j.cumsum(j.asarray(c).astype(j.int32)).astype(j.float32)
    if w == "int16 wrap chain":
        return lambda x: x + j.asarray(big.astype(np.int32)).astype(j.int16).astype(j.float32)
    if w == "int8 wrap chain":
        return lambda x: x + j.asarray(big.astype(np.int32)).astype(j.int8).astype(j.float32)
    return lambda x: x + j.pad(j.asarray(c).astype(j.int32).astype(j.float32), (2, 3))[::-1][1:n + 1]


CONST_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"kind": CONST_KINDS}, base={"n": 4})


# =========================================================================== exact: space-to-batch and narrow-integer unpack
def make_s2b(p, rng):
    """Space-to-batch with padding and its inverse, defined by reshape/transpose (TensorFlow's
    definition); host answer by the same index permutation in NumPy."""
    n, h, w, c, bs, pad = p["n"], p["h"], p["w"], p["c"], p["block"], p["pad"]
    H, W = h + 2 * pad, w + 2 * pad
    if H % bs or W % bs:
        raise ValueError("PADDED_SIZE_NOT_DIVISIBLE_BY_BLOCK")
    x = ints(rng, (n, h, w, c), -99, 99)
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    y = xp.reshape(n, H // bs, bs, W // bs, bs, c).transpose(2, 4, 0, 1, 3, 5).reshape(bs * bs * n, H // bs, W // bs, c)
    back = y.reshape(bs, bs, n, H // bs, W // bs, c).transpose(2, 3, 0, 4, 1, 5).reshape(n, H, W, c)[:, pad:pad + h, pad:pad + w]
    return Case((flt(x),), (y, back), desc=_desc(p))


def _s2b_impl(lib, p, pad_fn):
    n, h, w, c, bs, pad = p["n"], p["h"], p["w"], p["c"], p["block"], p["pad"]
    torch_lib = getattr(lib, "__name__", "") == "torch"
    H, W = h + 2 * pad, w + 2 * pad

    def fn(x):
        xp = pad_fn(x)
        y = xp.reshape(n, H // bs, bs, W // bs, bs, c)
        perm = (lambda a, *ax: a.permute(*ax)) if torch_lib else (lambda a, *ax: a.transpose(*ax))  # By library, not attribute
        y = perm(y, 2, 4, 0, 1, 3, 5).reshape(bs * bs * n, H // bs, W // bs, c)
        b = y.reshape(bs, bs, n, H // bs, W // bs, c)
        b = perm(b, 2, 3, 0, 4, 1, 5).reshape(n, H, W, c)
        return y, b[:, pad:pad + h, pad:pad + w]
    return fn


def torch_s2b(p, ctx):
    F, pad = ctx.torch.nn.functional, p["pad"]
    return _s2b_impl(ctx.torch, p, lambda x: F.pad(x, (0, 0, pad, pad, pad, pad)))


def jax_s2b(p, ctx):
    j, pad = ctx.jnp, p["pad"]
    return _s2b_impl(j, p, lambda x: j.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))))


# Sides 2^k - 2 and 2^k (k = 1..7), so that the padded side (pad 0, 1 or 2) is a multiple of the power-of-two blocks
S2B_SIDES = sorted({2 ** k for k in range(1, 8)} | {2 ** k - 2 for k in range(2, 8)})
S2B_AXES = Axes(numeric={"n": (1, 3), "h": (1, 130), "w": (1, 130), "c": (1, 9), "block": (1, 4), "pad": (0, 2)},
                values={"h": S2B_SIDES, "w": S2B_SIDES, "block": [1, 2, 4]},
                base={"n": 2, "h": 8, "w": 8, "c": 3, "block": 2, "pad": 1})


def make_unpack(p, rng):
    n, dt = p["n"], p["dtype"]
    lo, hi = {"int4": (-8, 7), "uint4": (0, 15), "int8": (-128, 127), "uint8": (0, 255)}[dt]
    x = np.concatenate([np.array(int_limits(lo, hi), np.int64), ints(rng, (n,), lo, hi)])[:n]  # the type's limits first
    return Case((x.astype(np.int8 if dt in ("int4", "int8") else np.uint8),), (x * 3 - 1,), desc=dt)


def jax_unpack(p, ctx):
    j = ctx.jnp
    narrow = {"int4": j.int4, "uint4": j.uint4, "int8": j.int8, "uint8": j.uint8}[p["dtype"]]
    return lambda x: x.astype(narrow).astype(j.int32) * 3 - 1


def torch_unpack(p, ctx):
    t = ctx.torch
    if p["dtype"] in ("int4", "uint4"):
        return None
    return lambda x: x.to(t.int32) * 3 - 1


UNPACK_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"dtype": ["int4", "uint4", "int8", "uint8"]}, base={"n": 129})


# =========================================================================== sparse / embedding
def make_embedding(p, rng):
    v, d, q, dt = p["vocab"], p["dim"], p["q"], _idx(p["vocab"], p["idx"])
    table = ints(rng, (v, d), -99, 99)
    idx = rng.randint(0, v, size=q)
    return Case((flt(table), idx.astype(dt)), (table[idx],), desc=_desc(p))


def torch_embedding(p, ctx):
    t, F = ctx.torch, ctx.torch.nn.functional
    if p["idx"] in ("int8", "int16", "uint8"):
        return None  # F.embedding accepts only int32/int64 indices
    return lambda table, i: F.embedding(i, table)


def jax_embedding(p, ctx):
    j = ctx.jnp
    return lambda table, i: j.take(table, i, axis=0)


EMBED_AXES = Axes(numeric={"vocab": (1, 65537), "dim": (1, 1025), "q": (1, 4097)},
                  categorical={"idx": ["int64", "int32", "int16", "int8", "uint8"]},
                  base={"vocab": 129, "dim": 8, "q": 7})


def make_sparse_add(p, rng):
    n, q, d = p["n"], p["q"], p["d"]
    idx = rng.randint(0, min(n, p["distinct"]), size=q)  # few distinct indices -> many duplicates
    v = ints(rng, (q, d), -9, 9)
    e = np.zeros((n, d), np.int64)
    np.add.at(e, idx, v)
    return Case((np.zeros((n, d), np.float32), idx.astype(np.int32), flt(v)), (e,), desc=_desc(p))


def torch_sparse_add(p, ctx):
    t = ctx.torch
    return lambda z, i, v: z.index_add(0, i.to(t.int64), v)


def jax_sparse_add(p, ctx):
    return lambda z, i, v: z.at[i].add(v)


SPARSE_ADD_AXES = Axes(numeric={"n": (1, 4097), "q": (1, 4097), "d": (1, 257), "distinct": (1, 129)},
                       base={"n": 129, "q": 257, "d": 8, "distinct": 3})


def make_segment(p, rng):
    q, s, d = p["q"], p["segments"], p["d"]
    seg = np.sort(rng.randint(0, s, size=q)) if p["sorted"] else rng.randint(0, s, size=q)
    v = ints(rng, (q, d), -9, 9)
    e = np.zeros((s, d), np.int64)
    np.add.at(e, seg, v)
    return Case((flt(v), seg.astype(np.int32)), (e,), desc=_desc(p))


def torch_segment(p, ctx):
    t = ctx.torch
    s, d = p["segments"], p["d"]
    return lambda v, seg: t.zeros((s, d), dtype=v.dtype, device=v.device).index_add(0, seg.to(t.int64), v)


def jax_segment(p, ctx):
    import jax
    s = p["segments"]
    return lambda v, seg: jax.ops.segment_sum(v, seg, num_segments=s, indices_are_sorted=p["sorted"])


SEGMENT_AXES = Axes(numeric={"q": (1, 4097), "segments": (1, 1025), "d": (1, 129)}, categorical={"sorted": [True, False]},
                    base={"q": 129, "segments": 17, "d": 4})


def make_f2idx(p, rng):
    n, q = p["n"], p["q"]
    table = ints(rng, (n,), -99, 99)
    idx = rng.randint(0, n, size=q)
    f = (idx + np.array([0.0, 0.25, 0.5, 0.75])[rng.randint(0, 4, size=q)]).astype(np.float32)  # exactly representable
    return Case((flt(table), f), (table[idx],), desc=_desc(p))


def torch_f2idx(p, ctx):
    t = ctx.torch
    return lambda table, f: table[t.floor(f).to(t.int64)]


def jax_f2idx(p, ctx):
    j = ctx.jnp
    return lambda table, f: table[j.floor(f).astype(j.int32)]


F2IDX_AXES = Axes(numeric={"n": (1, 2 ** 20), "q": (1, 4097)}, base={"n": 129, "q": 33})


# Arguments: the large part (Re for tanh, Im for tan) at the magnitudes of earlier builds, each with a small other
# part drawn from -3..3 in steps of 1/8; and log-spaced, 16 per octave, from 20 to 2^14, against the other part 0 or
# log-spaced, 16 per octave, from 2^-10 to 2^10; both parts with both signs. 20 is where the criterion starts to hold.
COMPLEX_EARLIER = (20.0, 43.6, 43.7, 44.0, 44.3, 44.4, 45.0, 50.0, 88.0, 100.0, 1.0e4)
COMPLEX_LARGE = log_values(20.0, 2.0 ** 14, 16)
COMPLEX_OTHER = log_values(2.0 ** -10, 2.0 ** 10, 16)


def complex_arguments(rng):
    """(large part, other part) of every argument."""
    kept = np.concatenate([COMPLEX_EARLIER, -np.array(COMPLEX_EARLIER)])
    kept_other = rng.randint(-24, 25, size=kept.size) / 8.0
    large = np.array(COMPLEX_LARGE)
    other = np.array(COMPLEX_OTHER)
    big, small = np.meshgrid(np.concatenate([large, -large]), np.concatenate([[0.0], other, -other]), indexing="ij")
    return (np.concatenate([kept, big.ravel()]).astype(np.float32), np.concatenate([kept_other, small.ravel()]).astype(np.float32))


def make_complex(p, rng):
    big, small = complex_arguments(rng)
    if p["fn"] == "tanh":  # tanh(a+bi) -> sign(a) as |a| grows; |error| < 1e-16 for |a| >= 20
        z = (big + 1j * small).astype(np.complex64)
        return Case((z,), (np.sign(big).astype(np.complex128),), compare="complex_unit",
                    desc=f"tanh(a+bi), |a| from 20 to 2^14, {z.size} arguments")
    z = (small + 1j * big).astype(np.complex64)  # tan(x+yi) -> i*sign(y) as |y| grows
    return Case((z,), ((1j * np.sign(big)).astype(np.complex128),), compare="complex_unit",
                desc=f"tan(x+yi), |y| from 20 to 2^14, {z.size} arguments")


def torch_complex(p, ctx):
    t = ctx.torch
    return (lambda z: t.tanh(z)) if p["fn"] == "tanh" else (lambda z: t.tan(z))


def jax_complex(p, ctx):
    j = ctx.jnp
    return (lambda z: j.tanh(z)) if p["fn"] == "tanh" else (lambda z: j.tan(z))


COMPLEX_AXES = Axes(categorical={"fn": ["tanh", "tan"]}, base={})


# =========================================================================== special: approximate top-k (JAX)
# Criterion, not an exact answer (NOTES["approx_topk"]). Every vector holds distinct values that bfloat16 and float32 both
# represent exactly (1 + j/128 times a power of two), shuffled, so the exact top-k it is compared with is unique.
APPROX_MARGIN = 0.1  # recall may fall this far below the target
APPROX_MIN_RESULTS = 128  # recall is judged on at least this many results (rows x k), below that only the other conditions


def distinct_bf16(count):
    """The first `count` values from 1 upward that bfloat16 represents exactly (8 significant bits)."""
    j = np.arange(count)
    return (2.0 ** (j // 128)) * (1 + (j % 128) / 128)


def make_approx_topk(p, rng):
    axis = p["axis"]
    n, m = (p["cols"], p["rows"]) if axis == 1 else (p["rows"], p["cols"])  # n: the searched length, m: the vectors
    k = min(p["k"], n)
    x = np.stack([rng.permutation(distinct_bf16(n)) for _ in range(m)])  # [m, n]
    exact = np.argsort(x if p["op"] == "min" else -x, axis=1, kind="stable")[:, :k]
    case = Case(((x if axis == 1 else x.T).astype(np.float32),), (exact,), compare="custom", desc=_desc(p))
    case.checker = lambda outs, family: approx_topk_verdict(x, exact, outs, p)
    return case


def approx_topk_verdict(x, exact, outs, p):
    """(verdict, detail, None) under the criterion of NOTES["approx_topk"]; x [vectors, searched length]."""
    from .ops_runner import PASS, RESULT_ERROR
    if len(outs) < 2:
        return RESULT_ERROR, f"{len(outs)} outputs, expected values and indices", None
    vals, idx = (np.asarray(o) for o in outs[:2])
    if p["axis"] == 0:
        vals, idx = vals.T, idx.T
    m, n = x.shape
    k = exact.shape[1]
    want = f"[{m}, {k}]" if p["aggregate"] else f"[{m}, >= {k}]"
    if vals.shape != idx.shape or vals.ndim != 2 or vals.shape[0] != m or vals.shape[1] < k or (p["aggregate"] and vals.shape[1] != k):
        return RESULT_ERROR, f"values {vals.shape} and indices {idx.shape}, expected {want} (vectors along axis {p['axis']})", None
    v, i = vals.astype(np.float64), idx.astype(np.int64)
    if np.isnan(v).any():
        return RESULT_ERROR, "NaN among the returned values", None
    pad = np.zeros(v.shape, bool) if p["aggregate"] else (i == -1) & (v == (-np.inf if p["op"] == "max" else np.inf))
    real = ~pad  # without aggregation an implementation may return unused slots as (index -1, the identity value)
    if ((i < 0) | (i >= n))[real].any():
        return RESULT_ERROR, f"a returned index outside [0, {n})", None
    if (np.take_along_axis(x, np.where(real, i, 0), axis=1) != v)[real].any():
        r, c = np.argwhere(real & (np.take_along_axis(x, np.where(real, i, 0), axis=1) != v))[0]
        return RESULT_ERROR, f"vector {r}: value {v[r, c]} returned for index {i[r, c]}, where the input holds {x[r, i[r, c]]}", None
    if any(len(set(row[ok])) != ok.sum() for row, ok in zip(i, real)):
        return RESULT_ERROR, "an index returned twice for one vector", None
    if p["aggregate"] and (np.diff(v, axis=1) > 0 if p["op"] == "max" else np.diff(v, axis=1) < 0).any():
        return RESULT_ERROR, "the aggregated values are not in sorted order", None
    hits = sum(len(set(row[ok]) & set(e)) for row, ok, e in zip(i, real, exact))
    recall = hits / (m * k)
    if m * k >= APPROX_MIN_RESULTS and recall < p["recall"] - APPROX_MARGIN:
        return RESULT_ERROR, f"recall {recall:.3f} against the exact top-{k}, below the target {p['recall']} minus {APPROX_MARGIN}", None
    return PASS, "", None


def approx_valid(p):
    return p["k"] <= (p["cols"] if p["axis"] == 1 else p["rows"])


def jax_approx_topk(p, ctx):
    lax, j = ctx.lax, ctx.jnp
    fn = lax.approx_max_k if p["op"] == "max" else lax.approx_min_k
    dt = _jdt(j, p["dtype"])
    return lambda x: fn(x.astype(dt), p["k"], reduction_dimension=p["axis"], recall_target=float(p["recall"]),
                        aggregate_to_topk=bool(p["aggregate"]))


APPROX_AXES = Axes(numeric={"rows": (1, 4097), "cols": (1, 4097), "k": (1, 257)},
                   categorical={"op": ["max", "min"], "axis": [1, 0], "recall": [0.95, 0.5, 0.9, 0.99],
                                "aggregate": [True, False], "dtype": ["fp32", "bf16"]},
                   base={"rows": 16, "cols": 1024, "k": 16})


# =========================================================================== precision-setting class
def _ml():
    import ml_dtypes
    return ml_dtypes


def make_roundtrip(p, rng):
    """x - f32(narrow(x)): with every cast honoured the residual is the narrow rounding error;
    if a compiler keeps the value in 32 bits (excess precision) the residual is 0."""
    ml = _ml()
    x = (rng.standard_normal((p["r"], p["c"])) * 100).astype(np.float32)
    narrow = {"fp16": np.float16, "bf16": ml.bfloat16, "fp8_e4m3fn": ml.float8_e4m3fn, "fp8_e5m2": ml.float8_e5m2}[p["dtype"]]
    if p["dtype"].startswith("fp8"):
        x = np.clip(x, -400, 400).astype(np.float32)
    res = (x - x.astype(narrow).astype(np.float32)).astype(np.float64)
    return Case((x,), (res,), alternates={"excess_precision": ("xla_allow_excess_precision", (np.zeros_like(res),))},
                desc=f"x - f32({p['dtype']}(x))")


def torch_roundtrip(p, ctx):
    t = ctx.torch
    dt = {"fp16": t.float16, "bf16": t.bfloat16, "fp8_e4m3fn": t.float8_e4m3fn, "fp8_e5m2": t.float8_e5m2}[p["dtype"]]
    device = str(ctx.device)
    if not device.startswith("cuda"):  # a backend without this narrow type rejects the cast itself; CUDA has every type
        key = (device, p["dtype"])
        if key not in _ROUNDTRIP_SUPPORT:
            try:
                t.zeros(1, dtype=t.float32, device=ctx.device).to(dt).to(t.float32)
                _ROUNDTRIP_SUPPORT[key] = None
            except (RuntimeError, TypeError, NotImplementedError) as exc:
                _ROUNDTRIP_SUPPORT[key] = (f"NARROW_TYPE_NOT_SUPPORTED_ON_DEVICE: the library rejects the {p['dtype']} cast on {device} "
                                           f"({type(exc).__name__}: {str(exc)[:120]})")
        if _ROUNDTRIP_SUPPORT[key]:
            return _ROUNDTRIP_SUPPORT[key]
    return lambda x: x - x.to(dt).to(t.float32)


_ROUNDTRIP_SUPPORT = {}  # (device, dtype) -> None when a one-element cast works, else the reason it is not applicable


def jax_roundtrip(p, ctx):
    j = ctx.jnp
    dt = {"fp16": j.float16, "bf16": j.bfloat16, "fp8_e4m3fn": j.float8_e4m3fn, "fp8_e5m2": j.float8_e5m2}[p["dtype"]]
    return lambda x: x - x.astype(dt).astype(j.float32)


ROUNDTRIP_AXES = Axes(numeric={"r": (1, 1025), "c": (1, 1025)}, categorical={"dtype": ["fp16", "bf16", "fp8_e4m3fn", "fp8_e5m2"]},
                      base={"r": 17, "c": 129})


def make_excess(p, rng):
    """(x + 1) - x on 16-bit arrays: rounded after every operation it is 0 for |x| >= 2^(s+1)
    and 1 for small |x|; computed in 32-bit without intermediate rounding it is always 1."""
    ml = _ml()
    dt = np.float16 if p["dtype"] == "fp16" else ml.bfloat16
    s = 11 if p["dtype"] == "fp16" else 8
    big = 2.0 ** (s + 2)
    x = np.where(rng.rand(p["n"]) < 0.5, big * rng.randint(1, 4, size=p["n"]), rng.randint(-50, 50, size=p["n"])).astype(dt)
    strict = ((x + dt(1)) - x).astype(np.float64)  # NumPy / ml_dtypes round each operation to the narrow type
    loose = ((x.astype(np.float32) + 1) - x.astype(np.float32)).astype(np.float64)
    return Case((x.astype(np.float32),), (strict,), alternates={"excess_precision": ("xla_allow_excess_precision", (loose,))},
                desc=f"(x+1)-x in {p['dtype']}")


def torch_excess(p, ctx):
    t = ctx.torch
    dt = t.float16 if p["dtype"] == "fp16" else t.bfloat16
    return lambda x: (lambda y: (y + 1) - y)(x.to(dt))


def jax_excess(p, ctx):
    j = ctx.jnp
    dt = j.float16 if p["dtype"] == "fp16" else j.bfloat16
    return lambda x: (lambda y: (y + j.asarray(1, dt)) - y)(x.astype(dt))


EXCESS_AXES = Axes(numeric={"n": (1, 4097)}, categorical={"dtype": ["fp16", "bf16"]}, base={"n": 129})


def make_opbits(p, rng):
    """How many significant bits of an operand survive a matmul or convolution: a = 1 + 2^-j
    (j = 1..s-1), b = 1. With full input precision the product keeps every bit; a path that
    rounds operands to bf16 (JAX's default matmul precision on TPU) keeps only 8."""
    s = {"fp32": 24, "bf16": 8, "fp16": 11}[p["dtype"]]
    js = np.arange(1, s)
    a = (1.0 + 2.0 ** -js).astype(np.float64)
    expected = a.copy()
    alt = {}
    for bits, name in ((8, "bf16_operands"), (11, "tf32_operands")):
        if bits < s:
            trunc = np.where(js < bits, a, 1.0)  # bits beyond the kept significand are dropped
            alt[name] = ("matmul precision setting (e.g. jax_default_matmul_precision, TF32)", (trunc,))
    return Case((a.astype(np.float32), np.ones(len(js), np.float32)), (expected,), alternates=alt, desc=f"operand bits {p['op']} {p['dtype']}")


def torch_opbits(p, ctx):
    t, F = ctx.torch, ctx.torch.nn.functional
    dt = _tdt(t, p["dtype"])
    if p["op"] == "matmul":
        return lambda a, b: (a.to(dt)[:, None] @ b.to(dt)[None, :1]).reshape(-1).to(t.float32)
    return lambda a, b: F.conv1d(a.to(dt).reshape(1, 1, -1), b.to(dt)[:1].reshape(1, 1, 1)).reshape(-1).to(t.float32)


def jax_opbits(p, ctx):
    j, lax = ctx.jnp, ctx.lax
    dt = _jdt(j, p["dtype"])
    if p["op"] == "matmul":
        return lambda a, b: (a.astype(dt)[:, None] @ b.astype(dt)[None, :1]).reshape(-1).astype(j.float32)
    return lambda a, b: lax.conv_general_dilated(a.astype(dt).reshape(1, 1, -1), b.astype(dt)[:1].reshape(1, 1, 1), (1,), "VALID").reshape(-1).astype(j.float32)


OPBITS_AXES = Axes(categorical={"op": ["matmul", "conv"], "dtype": ["fp32", "bf16", "fp16"]}, base={})


# =========================================================================== catalog
NOTES = {
    "lowp": ("INT8: |v| <= 127 with L*v^2 <= 2^31-1, so the int32 result cannot overflow. FP8 E4M3 (fp8.py): integers "
             "E4M3 holds exactly, power-of-two tensor or row-wise scales, fp32 or bf16 output; rich-mantissa and zero-sum data are "
             "generated for the accumulator width measured in this run's platform measurement (default and fast accumulation "
             "separately); without a measurement, +/-1 data with at most 128 nonzeros per row (exact for any accumulator of "
             ">= 8 bits). Block-wise FP8 scaling is only probed, not judged. FP4: see fp4.py."),
    "matmul": "Integer operands with L*v^2 below the output format's exact-integer limit: every product and partial sum is an "
              "integer below 2^s, so any order, tiling or split-K gives the same exact result; operands have <= 2 significant bits.",
    "conv": "Integer data under the same bound; the host answer is a direct sum of products in int64. PyTorch CPU runs with oneDNN "
            "and NNPACK disabled (direct/GEMM path) and CUDA with cuDNN disabled, because Winograd and FFT algorithms use non-dyadic "
            "constants (1/6, 1/3, complex roots) that are not exact even on integers.",
    "window": "Window sum is an int64 sum over the window (never avg_pool times the window size: 1/9 is not exact); window max is "
              "a comparison and therefore unique.",
    "reduce": "Integer sums below 2^24 are exact in any order; max/min are comparisons; argmax/argmin use distinct values per "
              "column, so ties cannot occur.",
    "cumsum": "Values k/4 truncated toward zero are integers; their prefix sums are exact integers.",
    "scatter": "set uses distinct indices (no write-order dependence); add sums small integers (order-independent). Indices "
               "stay within what the index type holds; the array may be longer. Single-element writes at each of the first "
               "eight indices as well.",
    "gather": "Pure copies selected by in-range integer indices; no arithmetic is involved, so the result is the indexed input values.",
    "dslice": "Pure copies; starts are in range, so no clamping rule is involved.",
    "topk": "Distinct values along the sorted axis, so order and indices are unique; stable argsort ties cannot occur.",
    "cast": "Integer to integer conversions wrap modulo 2^w (two's complement), float-to-int truncation of k/8 values, int-to-float "
            "only for |v| < 2^24: all uniquely defined.",
    "bitcast": "Bit reinterpretation; zero, subnormal, inf and NaN bit patterns are excluded.",
    "int32": "Two's-complement wrapping arithmetic, floor division and remainder with nonzero divisors, shifts 0..31.",
    "int64": "Exact Python-integer arithmetic for division, remainder and wrapping products on the values of the previous "
             "release, every pair of the 32- and 64-bit limit values, then random values; no division by zero and no "
             "INT64_MIN // -1.",
    "unsigned": "Comparisons and min/max of pairs in a band around the signed boundary, of every pair of the type's limit "
                "values (0, the signed boundary, the maximum and their neighbours), then of random pairs over the whole range.",
    "moves": "Transposes, rolls, pads, flips, strided slices, tiles and concatenations are copies.",
    "onehot": "Select between two arrays by an exact one-hot mask.",
    "loop": "Integer sums in the exact range; loop semantics fixed by the bound; trip counts from 0, the while bound as a "
            "device value or as a constant.",
    "const": "Constant chains with truncating and wrapping conversions (a broadcast constant 1.75 or m + f/4, per-element "
             "constants k/4, wrapping 16- and 8-bit chains) evaluated step by step in NumPy.",
    "s2b": "Space-to-batch and batch-to-space defined as reshape/transpose permutations of a padded array; copies only.",
    "unpack": "Narrow integers, the type's limit values first, widened exactly, then small integer arithmetic.",
    "embedding": "Row copies selected by in-range indices of every supported integer type; no arithmetic, so the rows are the table rows.",
    "sparse_add": "Small integer sums with duplicate indices; integer sums are order-independent.",
    "segment": "Small integer sums per segment id; empty segments are 0.",
    "f2idx": "floor(k + {0, 0.25, 0.5, 0.75}) = k exactly; then a row copy.",
    "complex": "Criterion, not an exact answer: tanh(a+bi) equals sign(a) and tan(x+yi) equals i*sign(y) to within 1e-16 for "
               "|a|, |y| >= 20, so a result is accepted if finite and within 1e-5 of that limit. The large part runs log-spaced "
               "from 20 to 2^14 (16 per octave), the other part is 0 or log-spaced from 2^-10 to 2^10, both signs; the large "
               "magnitudes of earlier builds run as well, with a small other part.",
    "approx_topk": ("Criterion, not an exact answer: every returned index lies in the searched range and holds the returned "
                    "value, no index comes twice for one vector, no value is NaN, aggregated results are sorted (unaggregated "
                    "ones may also hold unused slots, index -1 with the identity value); and over the whole case at least "
                    "recall_target - 0.1 of the exact top-k indices are found, judged once the case returns at least 128 "
                    "results (rows x k). Every vector holds distinct values, so the exact top-k is unique."),
    "roundtrip": "IEEE round-to-nearest-even conversion of each value (NumPy/ml_dtypes); the alternate answer 0 is what a compiler "
                 "produces when it skips the narrow casts (excess precision).",
    "excess": "Each operation rounded to the 16-bit type (NumPy/ml_dtypes); the alternate is the 32-bit result without intermediate "
              "rounding.",
    "opbits": "1 + 2^-j times 1 keeps bit j exactly with full input precision; alternates drop bits beyond 8 (bf16) or 11 (TF32).",
}

NA_EAGER_TORCH = "PyTorch eager has no traced loop or compiler constant folding to exercise; a Python loop would only repeat other checks"
NA_NARROW_IDX = "PyTorch indexing accepts only int32/int64 indices (uint8 means a boolean mask), so this index type has no equivalent"


# Every non-empty subset of the four output axes (N, C, H, W) of a convolution, reduced after it
REDUCE_SUBSETS = [s for r in range(1, 5) for s in itertools.combinations((0, 1, 2, 3), r)]


def catalog() -> list[Op]:
    from .shapes import thin_values
    E, S, P, SP = "exact", "special", "precision", "sparse"
    small = [1, 2, 3]
    conv_reduce_axes = Axes(numeric=dict(CONV_AXES.numeric),
                            categorical={"dtype": list(FLOAT_DTYPES), "reduce": REDUCE_SUBSETS, "bitcast": [False, True]},
                            values=CONV_AXES.values, base=dict(CONV_AXES.base))
    ops = [
        Op("matmul", E, MATMUL_AXES, make_matmul, torch_matmul, jax_matmul, note=NOTES["matmul"], cost=cost_matmul,
           cross={"dtype": MULADD_PATHS}, cuda_points=TENSOR_CORE_SCAN, cuda_budget=2 ** 31, cuda_repeats=4, large_order=large_order),
        Op("matmul_coverage", E, Axes(numeric={"m": (1, 1025), "k": (1, COVER_K_MAX), "n": (1, 4097)},
                                      categorical={"layout_a": ["contiguous", "transposed"], "layout_b": ["contiguous", "transposed"],
                                                   "partition": ["block", "stride"], "dtype": list(COVER_PATHS)},
                                      base={"m": 16, "k": 129, "n": 16, "layout_a": "transposed", "layout_b": "contiguous",
                                            "partition": "block", "dtype": "fp32"}),
           make_coverage, torch_matmul, jax_matmul, valid=cover_valid, cross={"dtype": COVER_PATHS},  # no cost: the time share bounds it
           note=("every contraction index is checked to take part in the sum (groups of at most 128 indices in contiguous "
                 "blocks or by stride, 0/1 data, small exact answers); output sides m, n in {1, 15, 16, 17, 255, 256, 257}, "
                 "K = Bq + r for blocks B = 32..256 with q a power of two or a neighbour and r from -3 to 3, four layouts, "
                 "every path, in rotation over K ranges, shapes and layouts, with every point of earlier builds"),
           points_fn=coverage_points, time_share={"quick": float(COVERAGE_SHARE_S), "standard": 180.0, "full": 900.0}),
        Op("matmul_lowp", E, LOWP_AXES, make_lowp, torch_lowp, jax_lowp, note=NOTES["lowp"], valid=lowp_valid,
           cost=lambda p: p["m"] * p["k"] * p["n"], cuda_points=FP4_CUDA_POINTS + FP8_CUDA_POINTS, cuda_budget=2 ** 33,
           cuda_repeats=2, large_order=large_order),
        Op("matmul_cancellation", E, CANCEL_AXES, make_matmul_cancel, torch_matmul, jax_matmul_cancel,
           note=("+L, +-1, -L in different 512-wide contraction segments; exact only with an FP32-width accumulator (exposes "
                 "a running sum kept at half width). CUDA's reduced-precision split-K reduction is pinned off for it."),
           cost=lambda p: p["m"] * p["k"] * p["n"], cross={"dtype": ("bf16", "fp16", "fp32")}),
        Op("conv2d_wide_fp64", E, WIDE_CONV_AXES, make_conv_wide, torch_conv, jax_conv_wide,
           note=("float64 convolution with inputs that need 31 significant bits; exact in float64, wrong if computed "
                 "in float32"),
           cost=cost_conv, valid=lambda p: _conv_valid(p) and p["d"] == 1, requires=("x64",),
           cross={"dtype": ("fp64",), "conv_alg": CONV_POLICIES}),
        Op("conv2d", E, CONV_AXES, make_conv, torch_conv, jax_conv, note=NOTES["conv"], cost=cost_conv, valid=_conv_valid,
           cross={"dtype": MULADD_PATHS, "conv_alg": CONV_POLICIES}),
        # dense scan: 1 or 2 output channels, spatial and kernel sizes 1..3, every reduction subset, with and without a
        # bit-preserving round trip between the convolution and the reduction
        Op("conv2d_reduce", E, conv_reduce_axes, make_conv, torch_conv, jax_conv, note=NOTES["conv"], cost=cost_conv,
           valid=_conv_valid, cross={"dtype": MULADD_PATHS, "conv_alg": CONV_POLICIES},
           grid={"o": [1, 2], "h": small, "w": small, "k": small, "reduce": REDUCE_SUBSETS, "bitcast": [False, True]}),
        # dense scan: every dtype and window op, the thin widths, window widths and strides 1..4
        Op("window_reduce", E, WINDOW_AXES, make_window, torch_window, jax_window, note=NOTES["window"], valid=window_valid,
           cost=lambda p: p["n"] * p["c"] * p["h"] * p["w"] * p["kh"] * p["kw"],
           grid={"dtype": WINDOW_AXES.categorical["dtype"], "op": ["sum", "max"], "w": thin_values(513),
                 "kw": [1, 2, 3, 4], "sw": [1, 2, 3, 4]}),
        Op("reduce", E, REDUCE_AXES, make_reduce, torch_reduce, jax_reduce, note=NOTES["reduce"], cost=lambda p: p["a"] * p["b"] * p["c"]),
        Op("cumsum_cast", E, CUMSUM_AXES, make_cumsum, torch_cumsum, jax_cumsum, note=NOTES["cumsum"], cost=lambda p: p["r"] * p["c"]),
        # dense scan: one element written at each of the first eight indices of arrays at every index-type limit length,
        # with every index type, op and API
        Op("scatter", E, SCATTER_AXES, make_scatter, torch_scatter, jax_scatter, note=NOTES["scatter"], torch_na=NA_NARROW_IDX,
           jax_na=("jnp .at[] with an index type that cannot hold the array length raises OverflowError while normalising "
                   "negative indices; the low-level lax.scatter case covers this length"), cost=lambda p: p["n"],
           grid={"n": INDEX_LENGTHS, "q": [1], "at": list(range(8)), "idx": SCATTER_AXES.categorical["idx"],
                 "op": ["set", "add"], "lowlevel": [False, True]}),
        Op("gather", E, GATHER_AXES, make_gather, torch_gather, jax_gather, note=NOTES["gather"], torch_na=NA_NARROW_IDX, cost=lambda p: p["n"] * p["c"]),
        # dense scan: slices of 2 (the nested slice of 1 starts 0 or 1 into the outer one, so the combined start crosses
        # each limit) at every start next to the int8 and uint8 limits, every edge and index type
        Op("dynamic_slice", E, DSLICE_AXES, make_dslice, torch_dslice, jax_dslice, note=NOTES["dslice"], cost=lambda p: p["H"] * p["W"],
           grid={"H": [v for v in INDEX_LENGTHS if v <= 4097], "W": [v for v in INDEX_LENGTHS if v <= 1025], "h": [2], "w": [2],
                 "edge": ["low", "high", "random"], "idx": DSLICE_AXES.categorical["idx"]}),
        # dense scan: top-k and sort along both axes, the thin row counts, 1..9 columns
        Op("topk_sort", E, TOPK_AXES, make_topk, torch_topk, jax_topk, note=NOTES["topk"], cost=lambda p: p["rows"] * p["cols"],
           grid={"op": TOPK_OPS, "rows": thin_values(4097), "cols": powers_and_neighbours(1, 9)}),
        Op("casts", E, CAST_AXES, make_cast, torch_cast, jax_cast, note=NOTES["cast"], cost=lambda p: p["n"]),
        Op("bitcast", E, BITCAST_AXES, make_bitcast, torch_bitcast, jax_bitcast, note=NOTES["bitcast"], cost=lambda p: p["n"]),
        Op("int32_arith", E, INT32_AXES, make_int32, torch_int32, jax_int32, note=NOTES["int32"], cost=lambda p: p["n"]),
        Op("int64_arith", E, INT64_AXES, make_int64, torch_int64, jax_int64, note=NOTES["int64"], requires=("x64",), cost=lambda p: p["n"],
           grid={"n": thin_values(4097), "which": INT64_KINDS}),
        Op("unsigned_compare", E, UNSIGNED_AXES, make_unsigned, torch_unsigned, jax_unsigned, note=NOTES["unsigned"], cost=lambda p: p["n"]),
        Op("data_movement", E, MOVES_AXES, make_moves, torch_moves, jax_moves, note=NOTES["moves"], cost=lambda p: p["a"] * p["b"] * p["c"]),
        Op("transpose", E, TRANSPOSE_AXES, make_transpose, torch_transpose, jax_transpose, note=NOTES["moves"], cost=lambda p: p["b"] * p["r"] * p["c"]),
        Op("one_hot_select", E, ONEHOT_AXES, make_onehot, torch_onehot, jax_onehot, note=NOTES["onehot"], cost=lambda p: p["depth"] * p["n"]),
        # dense scan: trip counts 0..3 with every loop kind and the thin widths
        Op("loops", E, LOOP_AXES, make_loop, None, jax_loop, torch_na=NA_EAGER_TORCH, note=NOTES["loop"], cost=lambda p: max(p["T"], 1) * p["d"],
           grid={"T": [0, 1, 2, 3], "kind": LOOP_KINDS, "d": thin_values(257)}),
        Op("constant_folding", E, CONST_AXES, make_const, None, jax_const, torch_na=NA_EAGER_TORCH, note=NOTES["const"], cost=lambda p: p["n"],
           grid={"n": thin_values(4097), "kind": CONST_KINDS}),
        Op("space_to_batch", E, S2B_AXES, make_s2b, torch_s2b, jax_s2b, note=NOTES["s2b"], cost=lambda p: p["n"] * p["h"] * p["w"] * p["c"]),
        Op("narrow_int_unpack", E, UNPACK_AXES, make_unpack, torch_unpack, jax_unpack, note=NOTES["unpack"],
           torch_na="PyTorch has no int4/uint4 arithmetic (torch.int4 is a placeholder dtype)", cost=lambda p: p["n"]),
        # ---------------- sparse / embedding
        Op("embedding_lookup", SP, EMBED_AXES, make_embedding, torch_embedding, jax_embedding, note=NOTES["embedding"],
           torch_na="torch.nn.functional.embedding accepts only int32/int64 indices", cost=lambda p: p["vocab"] * p["dim"] + p["q"] * p["dim"]),
        Op("sparse_accumulate", SP, SPARSE_ADD_AXES, make_sparse_add, torch_sparse_add, jax_sparse_add, note=NOTES["sparse_add"],
           cost=lambda p: p["n"] * p["d"] + p["q"] * p["d"]),
        Op("segment_sum", SP, SEGMENT_AXES, make_segment, torch_segment, jax_segment, note=NOTES["segment"], cost=lambda p: p["q"] * p["d"]),
        Op("float_to_index", SP, F2IDX_AXES, make_f2idx, torch_f2idx, jax_f2idx, note=NOTES["f2idx"], cost=lambda p: p["n"] + p["q"]),
        # ---------------- special
        Op("complex_tan_tanh", S, COMPLEX_AXES, make_complex, torch_complex, jax_complex, note=NOTES["complex"],
           cost=lambda p: 2 * len(COMPLEX_EARLIER) + 2 * len(COMPLEX_LARGE) * (2 * len(COMPLEX_OTHER) + 1)),
        # dense scan: every categorical combination at the base shape
        Op("approx_topk", S, APPROX_AXES, make_approx_topk, None, jax_approx_topk, valid=approx_valid,
           torch_na="PyTorch has no approximate top-k (the exact torch.topk is checked by topk_sort)",
           note=NOTES["approx_topk"], cost=lambda p: p["rows"] * p["cols"], grid=dict(APPROX_AXES.categorical)),
        # ---------------- precision settings
        Op("narrow_roundtrip", P, ROUNDTRIP_AXES, make_roundtrip, torch_roundtrip, jax_roundtrip, note=NOTES["roundtrip"], requires=("ml_dtypes",),
           cost=lambda p: p["r"] * p["c"]),
        Op("excess_precision", P, EXCESS_AXES, make_excess, torch_excess, jax_excess, note=NOTES["excess"], requires=("ml_dtypes",), cost=lambda p: p["n"]),
        Op("operand_bits", P, OPBITS_AXES, make_opbits, torch_opbits, jax_opbits, note=NOTES["opbits"], cost=lambda p: 24),
    ]
    return _pin_reductions(ops)


def _pin_reductions(ops):
    for op in ops:
        if op.name == "matmul_cancellation":
            op.reduced_reduction = False  # The runner pins allow_{bf16,fp16}_reduced_precision_reduction off on CUDA
    return ops


def by_name() -> dict:
    return {op.name: op for op in catalog()}

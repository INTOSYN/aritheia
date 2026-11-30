# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Measured platform behaviour: what a path actually does, reported apart from wrong results.

For every matrix-multiply and convolution path:

  operand bits        a = 1 + 2^-j (j = 1, 2, ...) times b = 1: the largest j that still comes out
                      unchanged gives the number of operand significand bits the multiply keeps.
                      Mapped to a format name: 4 -> "fp8 e4m3", 8 -> "bf16", 11 -> "fp16/tf32",
                      24 -> "fp32", 53 -> "fp64", otherwise "<n> bits". (FP8 E4M3 has 4 significant
                      bits; "8 significant bits" is bf16, not FP8.)
  accumulation width  the dot product [1, 2^-w, -1] . [1, 1, 1] is 2^-w only if the accumulator keeps
                      w+1 bits for orders that add 1 + 2^-w first; three element orders are tried and
                      the largest w for which all are exact is reported as "at least w+1 bits"
                      (2^-w stays representable in the output, also in fp16 down to 2^-24).
                      An order that cancels first hides narrow accumulators, so this is a lower
                      bound in the tested orders, not a proof of the hardware width.
  algorithm           a fingerprint for multiply-then-add: large-magnitude integer data on which the
                      naive algorithm is exact (sum of |products| < 2^24) while transform algorithms
                      (Winograd, FFT for convolution; Strassen-type for matrix multiplication) create
                      intermediate values that cannot all be represented, so they round.

Judgement rules. A conclusion rests only on an exact answer or a derived bound. Observations (kernel
names, the size of a deviation, whether it repeats) are reported and never decide. A fingerprint that
differs from what is expected can come from the platform (an algorithm the library selects, a documented
precision setting) or from a fault, and a fault must never be reported as platform behaviour. So:

  CONSISTENT_WITH_NAIVE  every output of every data set and repeat is exact.
  NON_NAIVE_ALGORITHM    (recorded, not judged, not an anomaly) the outputs that deviate or vary are all on
                         convolution shapes whose exactness is not provable: the library selects the algorithm
                         (cuDNN, oneDNN, MPS, XLA, MLX) or PyTorch names a transform algorithm
                         (Winograd3x3Depthwise, NnpackSpatial), and this tool has no derived error bound for
                         it. Exactness is provable only where PyTorch's own selection function
                         (torch._C._select_conv_backend) names a direct sum of products (DIRECT_BACKENDS) on a
                         CUDA or CPU device (direct_sum): on the probes' integer data every product and partial
                         sum is exactly representable in the path's format, so any summation order is exact.
                         This assumes that those backends' GEMM sums products in that format, the same
                         assumption the matrix checks make; the fingerprint tests it on every run.
  NEEDS_ATTENTION        a deviation or a varying output where exactness is provable (every matrix path, a
                         convolution shape run as a direct sum), or exact +/-1 data wrong there; on any
                         convolution, an output no algorithm explains (no_information: non-finite values, or a
                         deviation above the largest absolute mass of the outputs). Reported as an anomaly (exit
                         code 1), with the advice to re-check with `aritheia check` and `aritheia soak`.

The same applies to operand bits below the declared precision: they are a precision-setting
difference only if three repeats with three scalings agree bitwise, every bit position past the
measured width rounds cleanly to 1, and the width is a known format (4, 8, 11, 24, 53 bits);
otherwise NEEDS_ATTENTION. An unstable accumulation measurement is NEEDS_ATTENTION as well.
"""
from __future__ import annotations

import numpy as np

from .shapes import PRIMES, powers_and_neighbours

FORMATS = {2: "fp4 e2m1", 4: "fp8 e4m3", 8: "bf16", 11: "fp16 or tf32", 24: "fp32", 53: "fp64"}
DECLARED_BITS = {"bf16": 8, "fp16": 11, "tf32": 11, "fp32": 24, "fp64": 53}
WIDTH_LIMIT = {"bf16": 60, "fp16": 24, "fp32": 60, "tf32": 60, "fp64": 60}


def format_name(bits: int) -> str:
    return f"{FORMATS[bits]} ({bits} bits)" if bits in FORMATS else f"{bits} bits"


# --------------------------------------------------------------------- per-backend kernels
def _torch_mm(backend, dtype, tf32=None):
    t = backend.torch
    from .exact import matmul_mode
    dt = {"fp32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[dtype]

    def fn(a, b):
        if tf32 is None:
            return (a.to(dt) @ b.to(dt)).to(t.float32 if dtype != "fp64" else t.float64)
        with matmul_mode(t, "tf32" if tf32 else "fp32"):
            return (a.to(dt) @ b.to(dt)).to(t.float32)
    return fn


def _torch_conv(backend, dtype):
    t, F = backend.torch, backend.torch.nn.functional
    dt = {"fp32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[dtype]
    return lambda x, w: F.conv2d(x.to(dt), w.to(dt)).to(t.float32 if dtype != "fp64" else t.float64)


def _jax_mm(backend, dtype, precision=None):
    j, lax = backend.jnp, backend.lax
    dt = {"fp32": j.float32, "bf16": j.bfloat16, "fp16": j.float16, "fp64": j.float64}[dtype]
    prec = {"highest": lax.Precision.HIGHEST, None: None}[precision]
    return lambda a, b: lax.dot_general(a.astype(dt), b.astype(dt), (((a.ndim - 1,), (0,)), ((), ())), precision=prec).astype(
        j.float64 if dtype == "fp64" else j.float32)


def _jax_conv(backend, dtype, precision=None):
    j, lax = backend.jnp, backend.lax
    dt = {"fp32": j.float32, "bf16": j.bfloat16, "fp16": j.float16, "fp64": j.float64}[dtype]
    prec = {"highest": lax.Precision.HIGHEST, None: None}[precision]
    return lambda x, w: lax.conv_general_dilated(x.astype(dt), w.astype(dt), (1, 1), "VALID", precision=prec,
                                                 dimension_numbers=("NCHW", "OIHW", "NCHW")).astype(j.float64 if dtype == "fp64" else j.float32)


# --------------------------------------------------------------------- measurements
CONSISTENT, NON_NAIVE, ATTENTION = "CONSISTENT_WITH_NAIVE", "NON_NAIVE_ALGORITHM", "NEEDS_ATTENTION"
REDUCED = "REDUCED_OPERAND_PRECISION"  # Every deviation equals the answer for operands rounded to a narrower format
NOT_JUDGED_ROW = "recorded, not judged"  # How a row's conclusion starts when its reading is not judged
# Probe sizes: a backend can run tiny dots (a contraction of 1 or 3) outside its matrix unit, at full fp32, so a tiny
# probe would report 24 bits while large products use bf16 operands. Every measurement therefore runs inside a product of
# realistic size; the extra entries are zeros.
PROBE_M, PROBE_K, PROBE_N, PROBE_C = 128, 256, 128, 64
PROBE_COUT, PROBE_W = 64, 32  # Convolution probe output channels and width (8 and 8)
# Every behaviour probe runs on several shapes that straddle known implementation switch points, and
# the report gives the result per shape; the path's value is the narrowest one (conservative for every consumer).
#   tiny       contraction 1 (operands) or 3 (accumulation): such dots may run outside the matrix unit, and libraries
#              may pick non-tensor-core kernels for them
#   then a grid over the contraction K and the output width N:
#     K 256 / 600 / 1500   below and above 512, deliberately not powers of two: an implementation may accumulate at the
#                          half width only above a contraction length, and round sizes often take special fast paths
#     N 1                  matrix-vector path (BLAS sgemv, MPS FP16 n = 1 fallback)
#     N 4                  narrow outputs (small-N kernels)
#     N 128                tiled GEMM (tensor-core / matrix-unit / vectorised kernels); long K: split-K reductions
# (label, M, K, N); M = 0 means "as many rows as probe values"
_GRID = tuple((f"K{k} N{n}", 128, k, n) for k in (256, 600, 1500) for n in (1, 4, 128))
MATMUL_PROBE_SHAPES = (("tiny", 0, 1, 1),) + _GRID
ACCUMULATION_SHAPES = (("tiny", 1, 3, 1),) + _GRID
# (label, input channels, output channels, width) of the 1x1 convolution probe
CONV_PROBE_SHAPES = (("tiny", 1, 1, 1), ("medium", PROBE_C, PROBE_COUT, PROBE_W), ("wide", 200, 96, 40))  # not all powers of two


class CalShape(tuple):
    """(label, M, K, N) of a calibration product, with the batch size and the operand layouts of its call."""

    def __new__(cls, label, M, K, N, batch=1, layout=("contiguous", "contiguous")):
        self = super().__new__(cls, (label, M, K, N))
        self.batch, self.layout = batch, tuple(layout)
        return self


# Calibration shapes. Every measurement takes the narrowest result over all its shapes (and an unclean or unstable result
# on any shape needs attention, as on the shapes above), so data generated for that width stay exact on every shape. Besides
# the shapes above and below, kept from earlier builds, by rule: the contraction K takes 1, 2, 3, the primes of the
# boundary table, every power of two and its neighbours from 4 to 2^14, and 3 or 5 times 16, 64 or 256 plus or minus 1;
# the i-th K value goes with output (M, N) number i mod 6 of 1 x 1, 1 x 128, 128 x 1, 128 x 128, 4 x 256 and 256 x 4,
# and with call i mod 8: a product or a batch of 3, with A and B each contiguous or a transposed view (layouts on PyTorch
# and MLX; XLA chooses its own). Standard and full measure them all, quick every fifth (all outputs and calls among them).
CAL_OUTPUTS = ((1, 1), (1, 128), (128, 1), (128, 128), (4, 256), (256, 4))
CAL_CALLS = tuple((b, lay) for b in (1, 3) for lay in (("contiguous", "contiguous"), ("transposed", "contiguous"),
                                                       ("contiguous", "transposed"), ("transposed", "transposed")))
CAL_K = tuple(sorted({1, 2, 3} | set(PRIMES) | set(powers_and_neighbours(4, 2 ** 14 + 1))
                     | {m * b + r for m in (3, 5) for b in (16, 64, 256) for r in (-1, 1)}))
CAL_RULE = tuple(CalShape(f"K{k} {m}x{n}" + (f" batch {b}" if b > 1 else "")
                          + ("" if lay == ("contiguous", "contiguous") else f" A {lay[0][0]} B {lay[1][0]}"), m, k, n, b, lay)
                 for i, k in enumerate(CAL_K) for (m, n), (b, lay) in [(CAL_OUTPUTS[i % 6], CAL_CALLS[i % 8])])


def calibration_shapes(level="standard"):
    """The rule shapes measured at a level."""
    return CAL_RULE[::5] if level == "quick" else CAL_RULE


def matmul_probe_shapes(level="standard"):
    return MATMUL_PROBE_SHAPES + calibration_shapes(level)


def accumulation_shapes(level="standard"):
    """The accumulation and product probes place three values along K, so they take K >= 3."""
    return ACCUMULATION_SHAPES + tuple(s for s in calibration_shapes(level) if s[2] >= 3)


_CALLS = {}


def _run(backend, fn, shape, inputs, mode):
    """The first output of fn on the 2-D inputs, called as the shape says: as a batch (the inputs repeated, the first
    entry returned) and with each operand contiguous or a transposed view of the same values. One wrapper per (fn, batch,
    layouts), so a compiling backend compiles it once."""
    b, lay = getattr(shape, "batch", 1), getattr(shape, "layout", ("contiguous", "contiguous"))
    if b == 1 and lay == ("contiguous", "contiguous"):
        return backend.run(fn, inputs, mode)[0]
    key = (id(fn), b, lay)
    if key not in _CALLS or _CALLS[key][0] is not fn:
        _CALLS[key] = (fn, _batched(backend, fn, b, lay))
    return backend.run(_CALLS[key][1], inputs, mode)[0]


def _batched(backend, fn, b, lay):
    """fn called as a batch of b copies with the operand layouts, for the arrays it is given: host arrays (a backend that
    computes on the host; a batch adds nothing there, so only the layouts), PyTorch tensors, MLX arrays or JAX arrays."""
    def host(x, how):
        return np.ascontiguousarray(np.swapaxes(x, -1, -2)).swapaxes(-1, -2) if how == "transposed" else x

    def torch_(x, how):
        x = x.unsqueeze(0).repeat(b, 1, 1)
        return x.transpose(-1, -2).contiguous().transpose(-1, -2) if how == "transposed" else x

    def mlx_(x, how):
        mx = backend.mx
        x = mx.repeat(x[None], b, axis=0)
        return mx.swapaxes(mx.contiguous(mx.swapaxes(x, -1, -2)), -1, -2) if how == "transposed" else x

    def call(a, c):
        if isinstance(a, np.ndarray):
            return fn(host(a, lay[0]), host(c, lay[1]))
        if hasattr(a, "unsqueeze"):
            return fn(torch_(a, lay[0]), torch_(c, lay[1]))[0]
        if backend.name == "mlx":
            return fn(mlx_(a, lay[0]), mlx_(c, lay[1]))[0]
        jnp, jax = backend.jnp, backend.jax  # JAX: a batched product; XLA chooses the layouts
        return jax.vmap(fn)(jnp.broadcast_to(a, (b,) + a.shape), jnp.broadcast_to(c, (b,) + c.shape))[0]
    return call


TENSOR_CORE_MARKS = ("tf32", "xmma", "hmma", "1688", "16816", "tensorop", "s1688", "s16816", "sm80_", "ampere_", "cutlass")
SIMT_MARKS = ("sgemm", "ffma", "implicit_convolve_sgemm", "fprop_implicit_gemm_sgemm", "direct", "winograd")
ATTENTION_TEXT = ("needs attention: the algorithm fingerprint is not consistent with multiply-then-add, and the tool cannot "
                  "distinguish a non-naive algorithm from a hardware fault; treated as an anomaly. Re-check this device with "
                  "`aritheia check` and `aritheia soak`.")
# On a software-stack check (a PyTorch passthrough device such as TorchTPU, the CPU, MPS, JAX, MLX) neither the
# hardware sentence nor `aritheia check` applies; the same finding is worded as in soak
ATTENTION_TEXT_SOFTWARE = ("needs attention: a platform measurement listed above (the algorithm fingerprint or a precision "
                           "measurement) does not behave like multiply-then-add in one fixed format on this platform. This "
                           "is a software-stack check, so it says nothing about hardware; counted as needing attention (exit "
                           "code 1).")


def attention_text(backend_info):
    """The fingerprint attention text for a backend info dict (`backend`, `device`) or a backend object."""
    info = backend_info if isinstance(backend_info, dict) else {"backend": getattr(backend_info, "name", None),
                                                                 "device": getattr(backend_info, "device", None)}
    hardware = info.get("backend") == "torch" and str(info.get("device") or "").startswith("cuda")
    return ATTENTION_TEXT if hardware else ATTENTION_TEXT_SOFTWARE


REPEATS = 3
FINGERPRINT_SEEDS = (7, 8, 9)
DENSE_FRACTION = 0.01
SCALES = ((1.0, 1.0), (16.0, 1.0), (1.0, -1.0))  # (scale of a, value of b): exact for every format


def _mlx_mm(backend, dtype):
    mx = backend.mx
    dt = {"fp32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16, "fp64": mx.float64}[dtype]
    return lambda a, b: mx.matmul(a.astype(dt), b.astype(dt)).astype(mx.float64 if dtype == "fp64" else mx.float32)


def _mlx_conv(backend, dtype):
    mx = backend.mx
    dt = {"fp32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16, "fp64": mx.float64}[dtype]

    def fn(x, w):  # NCHW / OIHW host layout; MLX convolves NHWC with (O, H, W, I) weights
        y = mx.conv2d(mx.transpose(x.astype(dt), (0, 2, 3, 1)), mx.transpose(w.astype(dt), (0, 2, 3, 1)))
        return mx.transpose(y, (0, 3, 1, 2)).astype(mx.float64 if dtype == "fp64" else mx.float32)
    return fn


def _host(dtype):
    return np.float64 if dtype == "fp64" else np.float32


def _default_shape(kind):
    return (("tile", PROBE_M, PROBE_K, PROBE_N) if kind == "matmul" else ("medium", PROBE_C, PROBE_COUT, PROBE_W))


def _operand_out(backend, fn, mode, kind, dtype, scale, sign, shape=None):
    s = DECLARED_BITS[dtype if dtype != "tf32" else "fp32"]
    js = np.arange(1, s)
    a = (1.0 + 2.0 ** -js) * scale
    h = _host(dtype)
    shape = shape or _default_shape(kind)
    if kind == "matmul":  # rows j of a (M x K) hold 1 + 2^-j in column 0; b (K x N) holds `sign` in row 0
        _, M, K, N = shape
        A = np.zeros((max(M, len(js)), K), h)
        A[:len(js), 0] = a
        B = np.zeros((K, N), h)
        B[0, :] = sign
        out = np.asarray(_run(backend, fn, shape, [A, B], mode), np.float64)[:len(js), 0]
    else:  # 1x1 convolution over C input channels: channel 0 holds the values, the kernel picks channel 0
        _, C, CO, W = shape
        X = np.zeros((1, C, len(js), W), h)
        X[0, 0, :, 0] = a
        Wt = np.zeros((CO, C, 1, 1), h)
        Wt[:, 0, 0, 0] = sign
        out = np.asarray(backend.run(fn, [X, Wt], mode)[0], np.float64)[0, 0, :, 0]
    return js, out.reshape(-1) / (scale * sign)


def operand_bits(backend, fn, mode, kind, dtype):
    """Kept operand bits of one measurement (the first unchanged run of 1 + 2^-j)."""
    js, out = _operand_out(backend, fn, mode, kind, dtype, 1.0, 1.0)
    return _kept(js, out)


def _kept(js, out):
    kept = 1
    for j, v in zip(js, out):
        if v == 1.0 + 2.0 ** -j:
            kept = int(j) + 1
        else:
            break
    return kept


def operand_bits_checked(backend, fn, mode, kind, dtype, shape=None):
    """Operand bits with the stability rules, on one probe shape: {'bits', 'stable', 'clean', 'reason'}."""
    runs, kepts, clean = [], [], True
    for scale, sign in SCALES:
        for _ in range(REPEATS):
            js, out = _operand_out(backend, fn, mode, kind, dtype, scale, sign, shape)
            runs.append(out)
            k = _kept(js, out)
            kepts.append(k)
            if not np.all(out[js >= k] == 1.0):  # past the width every value must round (or truncate) to 1
                clean = False
    stable = all(np.array_equal(runs[0], r) for r in runs[1:]) and len(set(kepts)) == 1
    bits = min(kepts)
    reason = None
    if not stable:
        reason = "operand-precision measurement differs between repeats or scalings (intermittent)"
    elif not clean:
        reason = "bit positions past the measured width do not round cleanly (not a format truncation)"
    elif bits not in FORMATS:
        reason = f"measured width of {bits} bits is not a known format"
    return {"bits": bits, "stable": stable, "clean": clean, "reason": reason}


def accumulation_bits(backend, fn, mode, dtype, repeats=1, shape=None):
    """Largest w + 1 such that [1, 2^-w, -1] sums to 2^-w in every tested order and position, on one shape.
    Positions: adjacent (first three entries) and, when K allows, spread over the contraction (first, middle, last), so a
    library that sums blocks of K separately (split-K) is seen too. Binary search over w (exactness is monotone in w for
    any fixed accumulator width); the repeat measurement in accumulation_checked guards against intermittent results."""
    limit = WIDTH_LIMIT[dtype if dtype in WIDTH_LIMIT else "fp32"]
    _, M, K, N = shape or ("tile", PROBE_M, PROBE_K, PROBE_N)
    # Besides adjacent and spread placements, a pair in the last (first) positions with the third value at the other
    # end: a library that splits K into chunks and reduces the chunk partials at a narrower width is seen whatever the
    # chunk size, because two values share the end chunk and the third sits in another (spread placement only sees it when
    # K/2 and K-1 happen to share a chunk)
    places = [(0, 1, 2)] + ([(0, K // 2, K - 1), (0, K - 2, K - 1), (0, 1, K - 1)] if K >= 16 else [])
    perms = ([0, 1, 2], [1, 0, 2], [0, 2, 1])
    h = _host(dtype)
    b = np.ones((K, N), h)

    def ok(w):
        for pos in places:
            for order in perms:
                a = np.zeros((max(M, 1), K), h)
                a[0, list(pos)] = np.array([1.0, 2.0 ** -w, -1.0])[order]
                for _ in range(repeats):
                    if float(np.asarray(_run(backend, fn, shape, [a, b], mode))[0, 0]) != 2.0 ** -w:
                        return False
        return True
    lo, hi = 0, limit  # invariant: ok(w) for every w <= lo; find the largest w in 1..limit with ok(w)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    best = lo + 1 if lo else 0
    return best, best >= limit + 1


def accumulation_checked(backend, fn, mode, dtype, shape=None):
    first = accumulation_bits(backend, fn, mode, dtype, shape=shape)
    again = accumulation_bits(backend, fn, mode, dtype, repeats=2, shape=shape)
    return first, (None if first == again else "accumulation-width measurement differs between repeats (intermittent)")


def product_bits(backend, fn, mode, dtype, shape, t_max, repeats=2):
    """Are products of t-bit integers kept exactly before they are summed? Every row of a holds 2^t - 1 and
    -(2^(t-1) - 1) against 2^t - 1 and 2^(t+1) in b, so the products (2^t - 1)^2 (2t significant bits, lowest bit set)
    and -(2^(2t) - 2^(t+1)) cancel to 1; a product rounded to fewer than 2t bits gives another value. The operand and
    accumulation probes multiply by +/-1 or 1 and cannot see this (a backend can round every BF16 product to BF16 on a
    small product while its accumulator reads >= 24 bits).
    Placements adjacent, spread and at the end of the contraction, both orders. Returns (bits, saturated): bits = 2t for
    the largest t <= t_max that was exact in every placement and repeat (0 if none), saturated when t = t_max."""
    _, M, K, N = shape
    h = _host(dtype)
    places = [(0, 1)] + ([(0, K - 1), (K - 2, K - 1)] if K >= 4 else [])

    def ok(t):
        big, small = 2.0 ** t - 1.0, -(2.0 ** (t - 1) - 1.0)
        for i, j in places:
            for p, q in ((i, j), (j, i)):
                a = np.zeros((max(M, 1), K), h)
                b = np.zeros((K, N), h)
                a[:, p], b[p, :] = big, big
                a[:, q], b[q, :] = small, 2.0 ** (t + 1)
                for _ in range(repeats):
                    if not np.all(np.asarray(_run(backend, fn, shape, [a, b], mode), np.float64) == 1.0):
                        return False
        return True
    for t in range(int(t_max), 0, -1):  # first one tried is the limit: one pass when products are exact
        if ok(t):
            return 2 * t, t == t_max
    return 0, False


def _dims(kind, shape, n_values):
    if kind == "matmul":
        _, M, K, N = shape
        return f"{max(M, n_values)}x{K}x{N}"
    _, C, CO, W = shape
    return f"1x{C}x{n_values}x{W} * {CO}x{C}x1x1"


def operand_bits_by_shape(backend, fn, mode, kind, dtype, level="standard"):
    """Operand bits on every probe shape. Returns (combined, per_shape): combined has the narrowest bits and the
    first reason found; per_shape lists {'shape', 'dims', 'bits', 'stable', 'clean', 'reason'}."""
    n_values = DECLARED_BITS[dtype if dtype != "tf32" else "fp32"] - 1
    rows = []
    for shape in (matmul_probe_shapes(level) if kind == "matmul" else CONV_PROBE_SHAPES):
        ob = operand_bits_checked(backend, fn, mode, kind, dtype, shape)
        rows.append({"shape": shape[0], "dims": _dims(kind, shape, n_values), **ob})
    worst = min(rows, key=lambda r: r["bits"])
    reason = next((r["reason"] for r in rows if r["reason"]), None)
    return {"bits": worst["bits"], "stable": all(r["stable"] for r in rows), "clean": all(r["clean"] for r in rows),
            "reason": reason, "shape_dependent": len({r["bits"] for r in rows}) > 1}, rows


# Shapes of the split-K scan (CUDA BF16/FP16). The half-width split-K reduction appears on a different subset of these 45
# shapes on different GPUs: the library chooses by hardware and shape, so a fixed small grid can miss it entirely.
SPLITK_SCAN = tuple((M, K, N) for M in (4, 128, 1024) for K in (256, 600, 1500, 4096, 16384) for N in (4, 128, 1024))
SPLITK_TEST_W = {"bf16": 9, "fp16": 12}  # 1 + 2^-w is lost by an accumulator of the half format's width


def split_k_scan(backend, fn, mode, dtype, shapes=SPLITK_SCAN):
    """One fixed-width test per placement on each shape: [1, 2^-w, -1] at the start, spread and the end of the
    contraction; a shape is narrow if any placement loses 2^-w. Returns {"tested", "narrow", "narrow_count"}."""
    w = SPLITK_TEST_W[dtype]
    h = _host(dtype)
    narrow = []
    for M, K, N in shapes:
        b = np.ones((K, N), h)
        bad = False
        for pos in ((0, 1, K - 1), (0, K // 2, K - 1), (0, K - 2, K - 1)):
            a = np.zeros((M, K), h)
            a[0, list(pos)] = (1.0, 2.0 ** -w, -1.0)
            if float(np.asarray(backend.run(fn, [a, b], mode)[0])[0, 0]) != 2.0 ** -w:
                bad = True
                break
        if bad:
            narrow.append(f"{M}x{K}x{N}")
    return {"tested": len(shapes), "narrow": narrow, "narrow_count": len(narrow), "test": f"[1, 2^-{w}, -1], three placements"}


RANGE_SHAPES = (("tiny", 1, 3, 1), ("K256 N1", 64, 256, 1), ("K1539 N1", 63, 1539, 1), ("K1500 N4", 128, 1500, 4),
                ("K600 N128", 128, 600, 128))


def range_shapes(level="standard"):
    return RANGE_SHAPES + tuple(s for s in calibration_shapes(level) if s[2] >= 3)


def accumulation_range(backend, fn, mode, dtype, shapes=None, level="standard"):
    """FP16: do intermediate sums keep a range beyond FP16's (65,504)? Rows hold 256, -256 and 1 against 256, 256
    and 1, so two products of +/-65,536 cancel and the answer is 1; an accumulator or partial result kept in the FP16
    range overflows (inf - inf = NaN). Measured adjacent and spread over the contraction, including matrix-vector shapes
    (a library can overflow zero-sum FP16 data on matrix-vector shapes).
    Returns {"ok", "failed": [shape names], "tested"}."""
    h = _host(dtype)
    failed = []
    for shape in (shapes or range_shapes(level)):
        name, M, K, N = shape
        places = [(0, 1, 2)] + ([(0, K // 2, K - 1)] if K >= 16 else [])
        bad = False
        for pos in places:
            a = np.zeros((max(M, 1), K), h)
            b = np.zeros((K, N), h)
            a[:, list(pos)] = (256.0, -256.0, 1.0)
            b[list(pos), :] = np.array([256.0, 256.0, 1.0])[:, None]
            out = np.asarray(_run(backend, fn, shape, [a, b], mode), np.float64)
            if not np.all(out == 1.0):
                bad = True
                break
        if bad:
            failed.append(f"{name} ({max(M, 1)}x{K}x{N})")
    return {"ok": not failed, "failed": failed, "tested": len(shapes)}


def accumulation_by_shape(backend, fn, mode, dtype, level="standard"):
    """Accumulation width on every accumulation shape: ((narrowest, saturated), reason, per_shape)."""
    rows, reason = [], None
    for shape in accumulation_shapes(level):
        (acc, sat), why = accumulation_checked(backend, fn, mode, dtype, shape)
        _, M, K, N = shape
        rows.append({"shape": shape[0], "dims": f"{max(M, 1)}x{K}x{N}", "bits": acc, "saturated": sat, "reason": why})
        reason = reason or why
    worst = min(rows, key=lambda r: r["bits"])
    return (worst["bits"], all(r["saturated"] for r in rows)), reason, rows


FINGERPRINT_MATMUL = ((512, 512, 512, 16), (512, 512, 1, 16), (16, 16, 16, 16), (128, 2048, 128, 16),
                      (256, 600, 4, 16))  # M, K, N, nonzeros/row (+ narrow N with K > 512, not a power of two)


def _matmul_data(seed):
    """Five shapes (tiled, matrix-vector, small, long contraction, narrow output with K > 512). Each row of a has `nz` nonzeros of magnitude
    <= 1000 and b is dense with magnitude <= 1000, so every sum of |products| is < 2^24 and multiply-then-add is exact."""
    rng = np.random.RandomState(seed)
    out = []
    for m, k, n, nz in FINGERPRINT_MATMUL:
        a = np.zeros((m, k), np.int64)
        for i in range(m):
            cols = rng.choice(k, nz, replace=False)
            a[i, cols] = rng.randint(-1000, 1001, size=nz)
        b = rng.randint(-1000, 1001, size=(k, n)).astype(np.int64)
        assert (np.abs(a) @ np.abs(b)).max() < 2 ** 24
        out.append(((a.astype(np.float32), b.astype(np.float32)), (a @ b).astype(np.float64)))
    return out


# (input channels, kernel size, magnitude, spatial size): single-channel 3/5/7 plus multi-channel 3x3 and 1x1
FINGERPRINT_CONV = ((1, 3, 1300, 32), (1, 5, 800, 32), (1, 7, 580, 32), (8, 3, 480, 32), (32, 1, 700, 16))


def _conv_data(seed):
    from .ops_catalog import conv_ref
    rng = np.random.RandomState(seed)
    sets = []
    for c, k, mag, hw in FINGERPRINT_CONV:
        x = rng.randint(-mag, mag + 1, size=(2, c, hw, hw)).astype(np.int64)
        w = rng.randint(-mag, mag + 1, size=(4, c, k, k)).astype(np.int64)
        assert c * k * k * mag * mag < 2 ** 24
        sets.append(((x.astype(np.float32), w.astype(np.float32)), conv_ref(x, w, 1, 1, 0).astype(np.float64)))
    return sets


def _unit_data(kind, seed):
    """Exact +/-1 data (the exact probes' premise): products +/-1, at most 128 terms per output."""
    rng = np.random.RandomState(seed)
    if kind == "matmul":
        out = []
        for m, k, n in ((64, 128, 64), (513, 128, 1), (127, 128, 129)):
            a, b = rng.choice([-1, 1], (m, k)), rng.choice([-1, 1], (k, n))
            out.append(((a.astype(np.float32), b.astype(np.float32)), (a @ b).astype(np.float64)))
        return out
    from .ops_catalog import conv_ref
    out = []
    for c, kk in ((3, 3), (2, 5), (1, 7)):
        x, w = rng.choice([-1, 1], (2, c, 17, 17)), rng.choice([-1, 1], (4, c, kk, kk))
        out.append(((x.astype(np.float32), w.astype(np.float32)), conv_ref(x, w, 1, 1, 0).astype(np.float64)))
    return out


TRANSFORM_BACKENDS = ("Winograd3x3Depthwise", "NnpackSpatial")
# PyTorch convolution backends that compute every output as a direct sum of products (im2col and GEMM, or a direct
# kernel). Every other backend selects or uses an algorithm this tool has no derived error bound for.
DIRECT_BACKENDS = ("Slow2d", "SlowDilated2d", "SlowTranspose2d", "Slow3d", "SlowDilated3d", "SlowTranspose3d",
                   "CudaDepthwise2d", "CudaDepthwise3d", "Empty")


def no_information(inputs, out, exact):
    """A convolution output that no algorithm explains: non-finite values from finite integer inputs, or a deviation
    above the largest absolute mass of the outputs (the sum of |x|*|w| over an output's terms). Any algorithm's error
    can be written e times that mass; above it e > 1, a result with no information about the answer."""
    out = np.asarray(out, np.float64)
    if out.shape != np.shape(exact) or not np.all(np.isfinite(out)):
        return True
    from .ops_catalog import conv_ref
    x, w = (np.abs(np.rint(np.asarray(a, np.float64))).astype(np.int64) for a in inputs)
    mass = int(conv_ref(x, w, 1, 1, 0).max())
    return bool(mass) and float(np.max(np.abs(out - np.asarray(exact, np.float64)))) > mass


def direct_sum(backend, algo):
    """Whether a convolution's exactness is provable: PyTorch's own selection function names a direct sum of products
    (`algo` from torch_conv_algorithm) on a CUDA or CPU device. On the integer data of the exact checks every product and
    every partial sum is exactly representable in the path's format, so any summation order gives the exact answer."""
    device = str(getattr(backend, "device", ""))
    return (backend.name == "torch" and (device.startswith("cuda") or device == "cpu")
            and bool(algo) and algo.get("backend") in DIRECT_BACKENDS)


def _selected_backend(t, x, w, stride=1, padding=0, dilation=1):
    """The name of the convolution backend PyTorch's own selection function picks for these tensors."""
    return str(t._C._select_conv_backend(x, w, None, [stride] * 2, [padding] * 2, [dilation] * 2, False, [0, 0], 1,
                                         None)).split(".")[-1]


def conv_exactness_provable(backend, shapes, dtype="fp32", alg="pinned"):
    """Whether PyTorch runs every (input shape, weight shape) in `shapes` as a direct sum under the path context
    (direct_sum). Only the selection function runs, no kernel; False for every other framework and on any error."""
    if backend.name != "torch":
        return False
    t = backend.torch
    try:
        dt = {"fp32": t.float32, "tf32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[dtype]
        with backend.path_context(dtype, alg):
            return all(direct_sum(backend, {"backend": _selected_backend(t, t.zeros(xs, dtype=dt, device=backend.device),
                                                                         t.zeros(ws, dtype=dt, device=backend.device))})
                       for xs, ws in shapes)
    except Exception:
        return False


def torch_conv_algorithm(backend, x_shape, w_shape, dtype="fp32", alg="pinned", stride=1, padding=0, dilation=1):
    """The convolution algorithm PyTorch selects for these shapes under the path context, named by the
    library: {'backend', 'transform', 'kernels'}. Data independent; never raises."""
    t = backend.torch
    try:
        dt = {"fp32": t.float32, "tf32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[dtype]
        with backend.path_context(dtype, alg):
            x = t.zeros(tuple(x_shape), dtype=dt, device=backend.device)
            w = t.zeros(tuple(w_shape), dtype=dt, device=backend.device)
            name = _selected_backend(t, x, w, stride, padding, dilation)
            info = {"backend": name, "transform": name in TRANSFORM_BACKENDS, "kernels": []}
            if backend.device.startswith("cuda") and name.startswith("Cudnn"):
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    t.nn.functional.conv2d(x, w, stride=stride, padding=padding, dilation=dilation)
                    t.cuda.synchronize(backend.device)
                names = sorted({e.name for e in prof.events() if e.device_type == t.autograd.DeviceType.CUDA})
                info["kernels"] = names[:8]
                info["transform"] = any(("winograd" in n.lower() or "fft" in n.lower()) for n in names)
            return info
    except Exception as exc:
        return {"backend": "unknown", "transform": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def cuda_conv_kernels(backend):
    """PyTorch/CUDA only: kernel names the profiler records for a 3x3 convolution under the library default
    (cuDNN enabled, TF32 off), for the report. Per-shape judgements use torch_conv_algorithm. Never raises."""
    t = backend.torch
    try:
        from torch.profiler import ProfilerActivity, profile
        with backend.path_context("fp32", "library_default"):
            x = t.ones((2, 8, 32, 32), device=backend.device)
            w = t.ones((8, 8, 3, 3), device=backend.device)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                t.nn.functional.conv2d(x, w)
                t.cuda.synchronize(backend.device)
        names = sorted({e.name for e in prof.events() if e.device_type == t.autograd.DeviceType.CUDA})
        lowered = " ".join(names).lower()
        kind = "transform (Winograd/FFT)" if ("winograd" in lowered or "fft" in lowered) else "direct/GEMM" if names else "unknown"
        return {"kernels": names[:12], "classification": kind}
    except Exception as exc:
        return {"kernels": [], "classification": "unknown", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def needed_bits(declared, what):
    """The width a judgement needs: the declared significand for multiplies; for accumulation 24 bits (53 for fp64)."""
    if what == "multiply":
        return DECLARED_BITS.get(declared, 24)
    return 53 if declared == "fp64" else 24


def meaningful_spread(rows, need):
    """SHAPE-DEPENDENT only when the shapes differ and at least one is below what the judgement needs; lower bounds
    that differ only above it (for example >= 36 and >= 24 bits for a 24-bit need) are limits of the probe, not behaviour."""
    bits = [r["bits"] for r in rows if r.get("bits") is not None]
    return len(set(bits)) > 1 and min(bits) < need


def _kernels_by_shape(backend, fn, declared, acc_rows):
    """CUDA kernels that ran the accumulation probe on each narrow shape and on one wide shape (for comparison),
    so a narrow reading can be tied to a kernel (for example a split-K reduction) instead of being explained by inference."""
    top = max(r["bits"] for r in acc_rows)
    chosen = [r for r in acc_rows if r["bits"] < top] + [next(r for r in acc_rows if r["bits"] == top)]
    out = {}
    for r in chosen:
        shape = next(s for s in accumulation_shapes() if s[0] == r["shape"])
        _, M, K, N = shape
        a = np.zeros((max(M, 1), K), np.float32)
        a[0, [0, max(K - 2, 1), K - 1]] = [1.0, 2.0 ** -12, -1.0]
        out[r["shape"]] = {"bits": r["bits"], **cuda_probe_kernels(backend, fn, [a, np.ones((K, N), np.float32)])}
    return out


def classify_kernels(names):
    """'tensor-core' if any kernel name marks a tensor-core (TF32/FP16 MMA) kernel, 'fp32 SIMT (no tensor cores)' if
    only SIMT FP32 kernels ran, else 'unknown'."""
    low = [n.lower() for n in names]
    # A name with "simt" is never a tensor-core kernel (cutlass_80_simt_sgemm matched "cutlass" before)
    if any(m in n for n in low if "simt" not in n for m in TENSOR_CORE_MARKS):
        return "tensor-core"
    if any(m in n for n in low for m in SIMT_MARKS + ("simt",)):
        return "fp32 SIMT (no tensor cores)"
    return "unknown"


def cuda_probe_kernels(backend, fn, inputs):
    """CUDA kernels the profiler records for one call of `fn` on `inputs`, classified as tensor-core (TF32/FP16
    capable) or SIMT FP32. Used to explain a TF32 path that measures full FP32 width. Never raises."""
    t = backend.torch
    try:
        from torch.profiler import ProfilerActivity, profile
        args = [backend.put(x) for x in inputs]
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn(*args)
            t.cuda.synchronize(backend.device)
        names = sorted({e.name for e in prof.events() if e.device_type == t.autograd.DeviceType.CUDA})
        return {"kernels": names[:8], "classification": classify_kernels(names)}
    except Exception as exc:
        return {"kernels": [], "classification": "unknown", "error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def round_bits(x, bits):
    """Round to `bits` significant bits, to nearest even (the operand rounding of bf16/fp16-style formats)."""
    x = np.asarray(x, np.float64)
    m, e = np.frexp(x)
    return np.ldexp(np.round(m * 2.0 ** bits), e - bits)


def _conv_float(x, w):
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(x, w.shape[2:], axis=(2, 3))  # N, C, Ho, Wo, kh, kw
    return np.einsum("nchwij,ocij->nohw", win, w)


def _reduced_model(kind, inputs, bits):
    """(answer for operands rounded to `bits` with exact products, sum of |products|, terms per output)."""
    a, b = (round_bits(v, bits) for v in inputs)
    if kind == "matmul":
        return a @ b, np.abs(a) @ np.abs(b), a.shape[1]
    return _conv_float(a, b), _conv_float(np.abs(a), np.abs(b)), b.shape[1] * b.shape[2] * b.shape[3]


def explained_by_bits(kind, inputs, out, bits, acc_bits=24):
    """True if `out` equals the reduced-operand answer within the accumulation rounding bound gamma_n * sum|p|."""
    ref, mag, n = _reduced_model(kind, inputs, bits)
    u = 2.0 ** -acc_bits
    gamma = n * u / (1 - n * u)
    out = np.asarray(out, np.float64)
    return out.shape == ref.shape and bool(np.all(np.isfinite(out))) and bool(np.all(np.abs(out - ref) <= gamma * mag + 1e-300))


def classify_algorithm(backend, fn, mode, kind, identify=None, data=None, unit=None, reduced_bits=()):
    """Judgement as in the module docstring. `identify(inputs) -> {'backend', ...} | None` names the convolution
    algorithm PyTorch selects for those inputs (torch_conv_algorithm). A convolution input is judged only where
    direct_sum holds or no algorithm explains its output (no_information); elsewhere what deviates or varies is
    recorded and not judged. Matrix multiplication is always judged. `data(seed)` / `unit(seed)` override the
    fingerprint and +/-1 data (tests). Returns {'verdict', 'reason', 'detail'}."""
    data = data or (_matmul_data if kind == "matmul" else _conv_data)
    unit = unit or (lambda seed: _unit_data(kind, seed))

    def judged(inputs, outs, exact):  # (judged, exactness provable, the algorithm PyTorch names for these inputs)
        if kind != "conv":
            return True, True, None
        algo = identify(inputs) if identify else None
        provable = direct_sum(backend, algo)
        # Where exactness is not provable, only what no algorithm explains is judged (no_information)
        return provable or any(no_information(inputs, o, exact) for o in outs), provable, algo

    detail, unexplained, unexplainable, not_judged, stable = {}, [], [], [], True
    candidates = {b: True for b in reduced_bits}  # Narrower operand formats that might explain every judged deviation
    for seed in FINGERPRINT_SEEDS:
        for idx, (inputs, exact) in enumerate(data(seed)):
            outs = [np.asarray(backend.run(fn, list(inputs), mode)[0], np.float64) for _ in range(REPEATS)]
            same = all(np.array_equal(outs[0], o) for o in outs[1:])
            bad = outs[0] != exact
            name = f"seed{seed}.{idx}"
            row = {"mismatch_fraction": round(float(bad.mean()), 6), "stable": same,
                   "dims": "x".join(map(str, inputs[0].shape)) + " * " + "x".join(map(str, inputs[1].shape))}
            if bad.any() or not same:
                ok, provable, algo = judged(inputs, outs, exact)
                if bad.any():
                    row["max_deviation"] = float(np.max(np.abs(np.where(bad, outs[0] - exact, 0)))) if np.all(np.isfinite(outs[0])) else "non-finite"
                    row["library_algorithm"] = algo
                if not ok:
                    not_judged.append(name)
                else:
                    stable = stable and same
                    if bad.any():
                        for b in candidates:
                            candidates[b] = candidates[b] and same and explained_by_bits(kind, inputs, outs[0], b)
                        (unexplained if provable else unexplainable).append(name)
            detail[name] = row
    unit_ok, unit_not_judged = True, False
    for seed in FINGERPRINT_SEEDS:
        for inputs, exact in unit(seed):
            wrong = [o for o in (np.asarray(backend.run(fn, list(inputs), mode)[0], np.float64) for _ in range(REPEATS))
                     if not np.array_equal(o, exact)]
            if wrong:
                if judged(inputs, wrong, exact)[0]:
                    unit_ok = False
                else:
                    unit_not_judged = True
    detail["unit_data_exact"] = unit_ok and not unit_not_judged
    if not unit_ok:
        return {"verdict": ATTENTION, "reason": "exact +/-1 data is also wrong on this path", "detail": detail}
    if unexplainable:  # On a library-selected algorithm: values no algorithm produces from these inputs
        return {"verdict": ATTENTION, "detail": detail,
                "reason": ("outputs that no algorithm explains: non-finite values, or a deviation above the largest absolute "
                           "mass of the outputs (" + ", ".join(unexplainable) + ")")}
    if not stable:
        return {"verdict": ATTENTION, "reason": "outputs differ between identical runs (intermittent: points to a fault, "
                                                "not to an algorithm)", "detail": detail}
    if not unexplained:
        if not_judged or unit_not_judged:
            where = ", ".join(not_judged + (["+/-1 data"] if unit_not_judged else []))
            return {"verdict": NON_NAIVE, "detail": detail,
                    "reason": (f"deviations on convolution shapes for which the library selects the algorithm ({where}); "
                               "this tool has no derived error bound for it, so they are recorded, not judged")}
        return {"verdict": CONSISTENT, "reason": None, "detail": detail}
    explaining = sorted(b for b, ok in candidates.items() if ok)
    if explaining:
        bits = explaining[-1]  # the widest narrower format that explains every judged deviation
        detail["explained_by_operand_bits"] = bits
        return {"verdict": REDUCED, "bits": bits,
                "reason": f"every deviation equals the answer for operands rounded to {format_name(bits)} with exact products "
                          f"and fp32 accumulation, bitwise stable over {REPEATS} repeats, while +/-1 data stays exact",
                "detail": detail}
    return {"verdict": ATTENTION, "reason": "deviations on data for which multiply-then-add is exact on this path "
                                            "(" + ", ".join(unexplained) + ")", "detail": detail}


# --------------------------------------------------------------------- report
def path_key(kind, dtype, alg=None):
    return f"{kind}:{dtype}" + (f":{alg}" if alg else "")


def _torch_conv_policy(backend, dtype, alg):
    t, F = backend.torch, backend.torch.nn.functional
    dt = {"fp32": t.float32, "tf32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[dtype]

    def fn(x, w):
        with backend.path_context(dtype, alg):
            return F.conv2d(x.to(dt), w.to(dt)).to(t.float64 if dtype == "fp64" else t.float32)
    return fn


def paths(backend):
    """Dicts (label, key, kind, declared, fn, transform_possible) for this backend."""
    rows = []
    if backend.name == "torch":
        cuda, mps = backend.device.startswith("cuda"), backend.device == "mps"
        dts = ["fp32"] + (["tf32"] if cuda else []) + ["bf16", "fp16"] + ([] if mps else ["fp64"])
        dts = [d for d in dts if backend.op_path_support(d) is None]
        for dt in dts:
            label = {"fp32": "matmul fp32 (TF32 off)", "tf32": "matmul fp32 (TF32 on)"}.get(dt, f"matmul {dt}")
            fn = _torch_mm(backend, "fp32" if dt == "tf32" else dt, {"fp32": False, "tf32": True}.get(dt))
            rows.append({"label": label, "key": path_key("matmul", dt), "kind": "matmul", "declared": dt, "fn": fn,
                         "transform_possible": False})  # cuBLAS/CPU BLAS/MPS use no Strassen-type algorithm
        algs = ["library_default"] if mps else ["pinned", "library_default"]
        for dt in dts:
            for alg in algs:
                label = f"conv2d {'fp32 (TF32 on)' if dt == 'tf32' else dt} [{alg.replace('_', ' ')}]"
                rows.append({"label": label, "key": path_key("conv", dt, alg), "kind": "conv", "declared": dt,
                             "fn": _torch_conv_policy(backend, dt, alg), "transform_possible": alg == "library_default",
                             "alg": alg})
    elif backend.name == "mlx":
        dts = ["fp32", "bf16", "fp16"] + (["fp64"] if backend.x64 else [])
        for dt in dts:
            rows.append({"label": f"matmul {dt}", "key": path_key("matmul", dt), "kind": "matmul", "declared": dt,
                         "fn": _mlx_mm(backend, dt), "transform_possible": False})
        for dt in dts:
            rows.append({"label": f"conv2d {dt} (library default)", "key": path_key("conv", dt, "library_default"), "kind": "conv",
                         "declared": dt, "fn": _mlx_conv(backend, dt), "transform_possible": True, "alg": "library_default"})
    else:
        dts = ["fp32", "bf16", "fp16"] + (["fp64"] if backend.x64 else [])
        for dt in dts:
            rows.append({"label": f"matmul {dt} (default precision)", "key": path_key("matmul", dt), "kind": "matmul",
                         "declared": dt, "fn": _jax_mm(backend, dt), "transform_possible": False})
        rows.append({"label": "matmul fp32 (precision=HIGHEST)", "key": path_key("matmul", "fp32", "highest"), "kind": "matmul",
                     "declared": "fp32", "fn": _jax_mm(backend, "fp32", "highest"), "transform_possible": False})
        for dt in dts:
            rows.append({"label": f"conv2d {dt} (default precision)", "key": path_key("conv", dt, "library_default"), "kind": "conv",
                         "declared": dt, "fn": _jax_conv(backend, dt), "transform_possible": True, "alg": "library_default"})
        rows.append({"label": "conv2d fp32 (precision=HIGHEST)", "key": path_key("conv", "fp32", "highest"), "kind": "conv",
                     "declared": "fp32", "fn": _jax_conv(backend, "fp32", "highest"), "transform_possible": True})
    return rows


TF32_BITS = 11


def jax_default_precision_setting(rows):
    """JAX on NVIDIA GPUs (jax 0.12.1): with the default matmul precision, FP32
    products multiply 11-bit (TF32-class) operands on some shapes, and the bits past that width do not round to nearest
    (the operand conversion of the platform is not round-to-nearest), which the clean-rounding test reported as needing
    attention. That is JAX's documented default precision, a setting. A default-precision FP32 row is taken as the setting
    only when all of these hold: its single attention item is that rounding; it is stable; every narrow shape is exactly
    11 bits; and the precision=HIGHEST row of the same kind and mode multiplies at 24 bits, stably, on every shape."""
    by = {(r.get("kind"), r.get("mode"), r.get("path")): r for r in rows}
    for r in rows:
        if not str(r.get("path", "")).endswith("fp32 (default precision)"):
            continue
        att = r.get("attention") or []
        ob = r.get("operand_check") or {}
        if len(att) != 1 or "do not round cleanly" not in att[0] or not ob.get("stable"):
            continue
        hi = by.get((r.get("kind"), r.get("mode"), f"{r['kind'] if r['kind'] != 'conv' else 'conv2d'} fp32 (precision=HIGHEST)"))
        shapes = r.get("operand_bits_by_shape") or []
        if not hi or hi.get("attention") or hi.get("multiply_bits") != 24 or not (hi.get("operand_check") or {}).get("stable"):
            continue
        hi_bits = {x["shape"]: x["bits"] for x in hi.get("operand_bits_by_shape") or []}
        narrow = [x for x in shapes if x["bits"] < 24]
        if not narrow or any(x["bits"] != TF32_BITS for x in narrow) or any(hi_bits.get(x["shape"]) != 24 for x in shapes):
            continue
        r.pop("attention", None)
        r["precision_setting"] = "jax_default_matmul_precision (default) / precision= on the call"
        r["conclusion"] = (f"precision-setting difference, not a wrong result: declared fp32; with JAX's default matmul "
                           f"precision the multiplies keep {TF32_BITS} bits (TF32-class) on {len(narrow)} of {len(shapes)} "
                           "shapes, and the platform's operand conversion is not round-to-nearest; with precision=HIGHEST "
                           "the same shapes multiply at 24 bits. Set precision=HIGHEST or jax_default_matmul_precision="
                           "'float32' for full precision")


def measure(backend, modes=None, level="standard"):
    modes = list(modes or backend.modes)
    out = []
    recorded_only = set()  # Rows whose below-declared reading is recorded, not judged (classify_platform)
    kernels = None
    if backend.name == "torch" and backend.device.startswith("cuda"):
        kernels = cuda_conv_kernels(backend)
    for spec in paths(backend):
        label, declared, kind, fn = spec["label"], spec["declared"], spec["kind"], spec["fn"]
        identify = None
        if kind == "conv" and backend.name == "torch":
            identify = (lambda inputs, dt=declared, alg=spec.get("alg", "pinned"):
                        torch_conv_algorithm(backend, inputs[0].shape, inputs[1].shape, dt, alg))
        for mode in modes:
            row = {"path": label, "key": spec["key"], "kind": kind, "mode": mode, "declared": declared}
            if backend.name == "torch":  # Recorded with every row (a passthrough device may default to 'medium')
                try:
                    row["float32_matmul_precision"] = backend.torch.get_float32_matmul_precision()
                except Exception:
                    pass
            attention = []
            try:
                ob, ob_rows = operand_bits_by_shape(backend, fn, mode, kind, declared, level)
                bits = ob["bits"]
                acc, saturated, acc_reason, acc_rows = None, False, None, []
                acc_off, acc_off_rows = None, []
                if kind == "matmul":
                    (acc, saturated), acc_reason, acc_rows = accumulation_by_shape(backend, fn, mode, declared, level)
                    acc_off = None
                    if backend.name == "torch" and backend.device.startswith("cuda") and declared in ("bf16", "fp16"):
                        # PyTorch's default allow_bf16/fp16_reduced_precision_reduction = True lets cuBLAS reduce split-K
                        # partial sums at BF16/FP16 width; measure with it pinned off too (rounding checks and zero-sum pin it)
                        from .exact import reduction_mode
                        with reduction_mode(backend.torch, False):
                            (acc_off, _), _, acc_off_rows = accumulation_by_shape(backend, fn, mode, declared, level)
                want = DECLARED_BITS[declared]
                # Candidates for a precision setting: the measured width if lower, and (JAX, whose default matmul
                # precision is a documented setting) the narrower known formats
                cands = tuple(sorted({b for b in ([bits] if bits < want else []) + ([8, 11] if backend.name == "jax" else [])
                                      if b < want and b in FORMATS}))
                alg = (classify_algorithm(backend, fn, mode, kind, identify, reduced_bits=cands)
                       if declared in ("fp32", "tf32") else None)
            except Exception as exc:
                row.update(error=f"{type(exc).__name__}: {' '.join(str(exc).split())[:160]}")
                out.append(row)
                continue
            row.update(multiply_bits=bits, multiply_format=format_name(bits), operand_check=ob,
                       accumulation=(None if acc is None else (f">= {acc} bits" + (" (test limit)" if saturated else ""))),
                       accumulation_bits=acc, operand_bits_by_shape=ob_rows, accumulation_by_shape=acc_rows,
                       **({"accumulation_bits_reduced_reduction_off": acc_off,
                           "accumulation_by_shape_reduced_reduction_off": acc_off_rows} if kind == "matmul" and acc_off is not None else {}),
                       measured_on=", ".join(f"{r['shape']} {r['dims']}" for r in ob_rows))
            # The operand probe reads exact values only through a direct sum; on a convolution whose algorithm the library
            # selects, a reading below the declared width is recorded, not judged (a registered entry still applies)
            provable = kind != "conv" or conv_exactness_provable(
                backend, [((1, C, DECLARED_BITS[declared if declared != "tf32" else "fp32"] - 1, W), (CO, C, 1, 1))
                          for _, C, CO, W in CONV_PROBE_SHAPES], declared, spec.get("alg", "pinned"))
            if not provable and (bits < want or not ob["stable"]):
                recorded_only.add(id(row))
                row["conclusion"] = (f"{NOT_JUDGED_ROW}: the multiplies measured {format_name(bits)}"
                                     + ("" if ob["stable"] else ", not the same on every repeat")
                                     + f" (declared {declared}) on a path whose convolution algorithm the library selects; "
                                       "the probe reads exact values only through a direct sum, which cannot be proven "
                                       "here, so the reading is not judged (not an anomaly)")
            elif ob["reason"] and (bits < want or not ob["stable"]):
                attention.append("operand precision: " + ob["reason"])
                row["conclusion"] = f"needs attention: {ob['reason']}; not treated as a precision setting"
            elif bits < want:
                row["conclusion"] = (f"precision-setting difference, not a wrong result: declared {declared}, multiplies use "
                                     f"{format_name(bits)} (stable over {REPEATS} repeats x {len(SCALES)} scalings)")
                if backend.name == "jax":
                    row["conclusion"] += "; set the matmul precision (precision=HIGHEST or jax_default_matmul_precision='float32') for full precision"
                elif backend.name == "torch" and declared in ("fp32", "tf32") and not backend.device.startswith("cuda"):
                    # The same kind of setting as JAX's default matmul precision (a passthrough device may default to 'medium')
                    row["conclusion"] += (f"; PyTorch's float32 matmul precision is '{row.get('float32_matmul_precision')}': "
                                          "torch.set_float32_matmul_precision('highest') gives full fp32 multiplies")
            elif bits > want:
                row["conclusion"] = f"multiplies keep more bits than declared ({format_name(bits)}); exact probes unaffected"
                if declared == "tf32" and backend.name == "torch" and backend.device.startswith("cuda"):
                    # Say WHY a TF32 path measured fp32: which kernel ran the probe (TF32 is allowed, not required)
                    s_ = DECLARED_BITS["fp32"]
                    js_ = np.arange(1, s_)
                    if kind == "matmul":
                        A_ = np.zeros((max(PROBE_M, len(js_)), PROBE_K), np.float32)
                        A_[:len(js_), 0] = 1.0 + 2.0 ** -js_
                        B_ = np.zeros((PROBE_K, PROBE_N), np.float32)
                        B_[0, :] = 1.0
                        probe_inputs = [A_, B_]
                    else:
                        X_ = np.zeros((1, PROBE_C, len(js_), PROBE_W), np.float32)
                        X_[0, 0, :, 0] = 1.0 + 2.0 ** -js_
                        W_ = np.zeros((PROBE_COUT, PROBE_C, 1, 1), np.float32)
                        W_[:, 0, 0, 0] = 1.0
                        probe_inputs = [X_, W_]
                    pk = cuda_probe_kernels(backend, fn, probe_inputs)
                    row["probe_kernels"] = pk
                    if pk["classification"] == "fp32 SIMT (no tensor cores)":
                        row["conclusion"] = ("TF32 is allowed on this path (cuDNN/cuBLAS allow_tf32 = True during the probe), but "
                                             f"the library ran the probe with an FP32 SIMT kernel ({pk['kernels'][0] if pk['kernels'] else '?'}), "
                                             "which keeps full fp32 operands. TF32 is an allowance, not a requirement: the switch is on, "
                                             "the library did not use tensor cores at this shape. Exact probes unaffected")
                    elif pk["classification"] == "tensor-core":
                        row["conclusion"] = ("a tensor-core kernel ran the probe yet the operands kept fp32 width "
                                             f"({pk['kernels'][0] if pk['kernels'] else '?'}); exact probes unaffected. Reported for review")
                    else:
                        row["conclusion"] += "; the kernel that ran the probe could not be classified (see probe_kernels)"
            else:
                row["conclusion"] = f"multiplies use the declared precision ({format_name(bits)})"
            acc_dep = meaningful_spread(acc_rows, needed_bits(declared, "accumulation"))
            ob["shape_dependent"] = meaningful_spread(ob_rows, needed_bits(declared, "multiply"))
            if ob.get("shape_dependent") or acc_dep:  # Report every shape, never one merged number
                row["shape_dependent"] = True
                parts = []
                if ob.get("shape_dependent"):
                    top = max(r["bits"] for r in ob_rows)
                    parts.append("multiplies " + ", ".join(f"{format_name(r['bits'])} on {r['shape']} ({r['dims']})" for r in ob_rows
                                                          if r["bits"] < top) + f", {format_name(top)} on the other shapes")
                if acc_dep:
                    top = max(r["bits"] for r in acc_rows)
                    parts.append("accumulation " + ", ".join(f">= {r['bits']} bits on {r['shape']} ({r['dims']})" for r in acc_rows
                                                            if r["bits"] < top) + f", >= {top} bits on the other shapes")
                row["conclusion"] += ("; SHAPE-DEPENDENT: " + "; ".join(parts) +
                                      ". The narrowest value is used for this path")
            if (kind == "matmul" and backend.name == "torch" and backend.device.startswith("cuda") and declared in ("bf16", "fp16")
                    and (acc_dep or (acc_off is not None and acc_off > acc))):
                row["accumulation_kernels_by_shape"] = _kernels_by_shape(backend, fn, declared, acc_rows)
            elif kind == "matmul" and backend.name == "torch" and backend.device.startswith("cuda") and declared in ("bf16", "fp16"):
                # Recorded only for narrow shapes; say so instead of leaving the field out
                row["accumulation_kernels_by_shape"] = {"note": "no narrow shape measured; kernels not recorded"}
            if kind == "matmul" and acc_off is not None and acc_off > acc:
                row["conclusion"] += (f"; accumulation >= {acc} bits under PyTorch's default allow_{declared}_reduced_precision_reduction"
                                      f" = True (split-K partial sums reduced at {declared.upper()} width), >= {acc_off} bits with it "
                                      "off: a documented precision setting, not a fault. Rounding checks and zero-sum data pin it off")
            if (kind == "matmul" and backend.name == "torch" and backend.device.startswith("cuda") and declared in ("bf16", "fp16")):
                # The conclusion follows the setting, not whether a few probe shapes happened to show it
                t = backend.torch
                allowed = bool(getattr(t.backends.cuda.matmul, f"allow_{declared}_reduced_precision_reduction", False))
                info = {"setting": f"torch.backends.cuda.matmul.allow_{declared}_reduced_precision_reduction", "value": allowed}
                try:
                    scan = split_k_scan(backend, fn, mode, declared)
                    from .exact import reduction_mode
                    with reduction_mode(t, False):
                        off = split_k_scan(backend, fn, mode, declared,
                                           shapes=tuple(tuple(int(x) for x in d.split("x")) for d in scan["narrow"]))
                    info.update(scan_default=scan, scan_off_on_narrow=off)
                    if off["narrow_count"]:
                        attention.append(f"split-K scan: {off['narrow_count']} shape(s) still lose precision with "
                                         f"allow_{declared}_reduced_precision_reduction off ({', '.join(off['narrow'][:4])})")
                except Exception as exc:
                    info["scan_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                row["split_k"] = info
                if allowed:
                    sc = info.get("scan_default") or {}
                    row["conclusion"] += (f"; the default setting (allow_{declared}_reduced_precision_reduction = True) allows "
                                          f"split-K partial sums to be reduced at {declared.upper()} width: whether it happens depends "
                                          f"on the shape and the GPU model. Observed on {sc.get('narrow_count', '?')} of "
                                          f"{sc.get('tested', '?')} scanned shapes" + (f" (e.g. {', '.join(sc.get('narrow', [])[:4])})"
                                                                                     if sc.get("narrow") else "")
                                          + "; not observed on a shape does not mean it cannot happen there")
                elif (info.get("scan_default") or {}).get("narrow_count"):
                    sc = info["scan_default"]
                    attention.append(f"split-K scan: {sc['narrow_count']} shape(s) lose precision although "
                                     f"allow_{declared}_reduced_precision_reduction is off ({', '.join(sc['narrow'][:4])})")
            # Every fixed-grid measurement says how many shapes it rests on
            row["shapes_measured"] = {"multiply": len(ob_rows), **({"accumulation": len(acc_rows)} if kind == "matmul" else {})}
            row["conclusion"] += (f". Measured on {len(ob_rows)} shape(s) for the multiplies"
                                  + (f" and {len(acc_rows)} for the accumulation" if kind == "matmul" else "")
                                  + ": a narrower width not observed on these shapes may still occur on others")
            if acc_reason:
                attention.append("accumulation: " + acc_reason)
            if alg is not None:
                row["algorithm"] = {"verdict": alg["verdict"], "consistent_with_naive": alg["verdict"] == CONSISTENT,
                                    "reason": alg["reason"], "detail": alg["detail"]}
                if alg["verdict"] == NON_NAIVE:
                    row["algorithm"]["note"] = ("recorded, not judged (not an anomaly): " + alg["reason"] +
                                                "; a case deviation on such a shape is not judged either")
                elif alg["verdict"] == ATTENTION:
                    attention.append("algorithm fingerprint: " + alg["reason"])
                    row["algorithm"]["note"] = attention_text(backend)
                elif alg["verdict"] == REDUCED:
                    eb = alg["bits"]
                    row["effective_bits_large_products"] = eb
                    setting = ("the default matmul precision (jax_default_matmul_precision, or precision= on the call): set "
                               "precision=HIGHEST or jax_default_matmul_precision='float32' for full fp32" if backend.name == "jax"
                               else "the math-mode setting of this path")
                    row["algorithm"]["note"] = (f"precision-setting difference, not a wrong result: on large products this path "
                                                f"multiplies {format_name(eb)} operands; the setting is {setting}")
                    if eb < bits:
                        row["conclusion"] = (f"precision-setting difference, not a wrong result: declared {declared}; large products "
                                             f"multiply {format_name(eb)} operands (small products measured {format_name(bits)}). "
                                             f"Setting: {setting}")
            if attention:
                row["attention"] = attention
            out.append(row)
    if backend.name == "torch" and backend.device.startswith("cuda"):  # Block-scaled FP4 row where it runs
        from . import fp4
        from .lowp import fp4_support
        try:
            state, why = fp4_support(backend.torch, backend.device)
        except Exception as exc:  # never let the FP4 row break the other measurements
            state, why = "UNSUPPORTED", " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
        if state == "SUPPORTED":
            try:
                t = backend.torch

                def call(a, bt, sa, sb, glob, out_dtype):
                    c = fp4.torch_call(t, backend.device, a, bt, sa, sb, glob, out_dtype)
                    t.cuda.synchronize(backend.device)
                    return c.to("cpu").to(t.float64).numpy()
                out.append(fp4.measure(call))
            except Exception as exc:
                out.append({"path": "matmul fp4_e2m1 (block-scaled, F.scaled_mm)", "key": "matmul:fp4_e2m1", "kind": "matmul",
                            "mode": "eager", "declared": "fp4_e2m1",
                            "error": " ".join(f"{type(exc).__name__}: {exc}".split())[:600]})
    if kernels is not None:
        out.append({"path": "conv2d kernels (CUDA profiler, library default)", "kind": "conv", "mode": "eager", **kernels})
    if backend.name == "torch":  # The FP8 accumulator width (default and fast), where the device runs FP8
        from .lowp import torch_support
        from .random_probes import measure_fp8
        for path in ("fp8_e4m3", "fp8_e4m3_fast"):
            try:
                ok = torch_support(backend.torch, backend.device, path)[0] == "SUPPORTED"
            except Exception:
                ok = False
            if ok:
                out.append(measure_fp8(backend.torch, backend.device, path))
    if backend.name == "jax":
        jax_default_precision_setting(out)
    from .known_issues import classify_platform  # Precision below the declared type, with no setting to change it
    classify_platform(out, backend.name, getattr(backend, "platform", None) or backend.device, recorded_only)
    return out


def effective_bits(rows, kind, declared, mode=None):
    """Smallest cleanly measured operand bits for (kind, declared[, mode]); None if not measured or not clean."""
    vals = [min(r["multiply_bits"], r.get("effective_bits_large_products") or r["multiply_bits"]) for r in rows
            if r.get("kind") == kind and r.get("declared") == declared and "multiply_bits" in r
            and not r.get("attention") and (mode is None or r["mode"] == mode) and "HIGHEST" not in r["path"]]
    return min(vals) if vals else None


def verdict_for(rows, key, mode=None):
    """Algorithm verdict of the path `key` (None if not fingerprinted)."""
    for r in rows:
        if r.get("key") == key and (mode is None or r.get("mode") == mode) and r.get("algorithm"):
            return r["algorithm"]["verdict"]
    return None


def non_naive(rows, key, mode=None):
    """True only if the path `key` is confirmed NON_NAIVE_ALGORITHM (per path, never per operator kind)."""
    return verdict_for(rows, key, mode) == NON_NAIVE


def attention_rows(rows):
    return [r for r in rows if r.get("attention")]

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Unbounded random exact probes ("long-run" / soak mode).

Every round draws a fresh shape, layout, data kind and operands from a recorded
seed; the host computes the exact answer with int64 arithmetic at run time, so no
bundled reference is involved and the bundled reference bytes stay untouched.
A round is fully determined by (GENERATOR, run seed, round index, data kind,
precision path, budget profile); any mismatch can be replayed offline.

Data kinds and why each is exact on a correct implementation
-------------------------------------------------------------
Notation: s_in, s_out = significand bits of the path's input / output format,
s_acc = significand bits of its accumulator. bf16: s_in=s_out=8; fp16: 11/11;
tf32: s_in=11, s_out=24; fp32: 24/24; fp64: 53/53. s_acc = 24 (FP32 accumulate)
for bf16/fp16/tf32/fp32 and 53 for fp64.

Lemma used throughout: if every product, every partial sum in ANY order or
grouping, and the output are integers of magnitude <= 2^s - 1, then a format
with >= s significand bits represents all of them exactly, and because every
such value is < 2^s its ulp is <= 1, so aligning integer addends to it drops no
bit even under truncating (non-round-to-nearest) alignment. Since every partial
sum's magnitude is bounded by S = sum_l |a_il * b_lj|, it suffices that S <= 2^s - 1.

signed_unit  the exact contract with random shapes: <= 128 active columns, A = ±2^e,
             B = ±2^-e, e in {0, 8, -8}. S <= 128, exact on every path.
rich_mantissa  Integers uniform in [-V, V] on L active columns, with
             L * V^2 <= 2^s - 1, s = min(s_out, s_acc), and V <= 2^s_in (inputs exact).
             bf16: S <= 255; fp16: S <= 2047 -- exact even with reduced-precision
             (half) split-K reductions and when the output is stored in bf16/fp16.
             fp32/tf32: S <= 2^24 - 1; fp64: S <= 2^53 - 1 (capped further by V).
zero_sum     Large mantissa-filled intermediates that cancel to a small target T.
             A = [A1 | A2], B = [B1 ; B2] with A1, B1 rich_mantissa (L columns,
             values in [-V, V]), T uniform in [-64, 64], P = A1 @ B1, R = T - P.
             R is split in sign-magnitude base 256: |R| = sum_t d_t 256^t, d_t in 0..255
             (two's-complement bytes would be wrong for negative R). For each digit t
             and output column j, A2 gets the column sign(R[:, j]) * d_t * 2^a_t and B2
             gets 2^b_t at (row t*n+j, column j), with a_t = min(8t, 8), b_t = 8t - a_t.
             So (A2 @ B2)[i, j] = R[i, j] and C = T exactly.
             Representability: |A2| <= 255 * 256 = 65280 <= 65504 (FP16 max; the
             naive scale 2^16 = 65536 on the B side would overflow FP16), 8
             significant bits (exact in bf16/fp16/tf32); B2 entries are powers of two
             <= 2^8 for three digits. Bound: S = sum|A1 B1| + sum_t d_t 256^t
             <= S1 + |R| <= 2 S1 + 64, and the generator enforces 2 S1 + 64 <= 2^s_acc - 1.
             The output |T| <= 64 is exact in every format. This requires the
             accumulator to really be >= s_acc bits wide: on CUDA the zero_sum
             rounds therefore disable PyTorch's reduced-precision (half) split-K
             reductions for bf16/fp16. Assumption: cuBLAS/tensor cores accumulate
             BF16/FP16/TF32 GEMMs with a >= 24-bit significand. Columns are randomly
             permuted along K so cancellation is spread across split-K partitions.
"""
from __future__ import annotations

import hashlib
import math
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from .common import save_json
from .exact import PRECISION_PATHS, compare_exact, matmul_mode

# v1 stays reproducible for recorded seeds; v2 draws dimensions from the shared
# boundary table in shapes.py (powers of two +/-1 up to 4096, tile multiples +/-1, primes).
GENERATOR_V1 = "aritheia-random-probe-v1"
GENERATOR_V2 = "aritheia-random-probe-v2"
GENERATOR = GENERATOR_V2
GENERATORS = (GENERATOR_V1, GENERATOR_V2)
SCHEMA_FAILURE = "computeproof.failure.random.v1"
KINDS = ("signed_unit", "rich_mantissa", "zero_sum")
BOUNDARY = (1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 8191, 8192)
PROFILES = {
    # device_macs bounds b*m*k*n (device work); host_macs bounds b*m*L*n (int64 host work).
    # device_repeats: the same operands are multiplied this many times per round and every
    # output is checked against the one host answer (intermittent faults; amortises host cost).
    "cuda": {"max_dim": 4096, "max_k": 8192, "max_batch": 8, "device_macs": 2 ** 31,
             "host_macs": 2 ** 25, "max_elements": 2 ** 24, "device_repeats": 4},
    "local": {"max_dim": 2048, "max_k": 4096, "max_batch": 4, "device_macs": 2 ** 27,
              "host_macs": 2 ** 24, "max_elements": 2 ** 22, "device_repeats": 1},
}
SIG_IN = {"bf16": 8, "fp16": 11, "tf32": 11, "fp32": 24, "fp64": 53, "int8": 31, "fp8_e4m3": 4, "fp8_e4m3_fast": 4, "fp4_e2m1": 2}
SIG_OUT = {"bf16": 8, "fp16": 11, "tf32": 24, "fp32": 24, "fp64": 53, "int8": 31, "fp8_e4m3": 24, "fp8_e4m3_fast": 24, "fp4_e2m1": 24}
SIG_ACC = {"bf16": 24, "fp16": 24, "tf32": 24, "fp32": 24, "fp64": 53, "int8": 31, "fp8_e4m3": 24, "fp8_e4m3_fast": 8, "fp4_e2m1": 24}
V_CAP = {"bf16": 255, "fp16": 2047, "tf32": 2047, "fp32": 4095, "fp64": 2 ** 20, "int8": 127, "fp8_e4m3": 1, "fp8_e4m3_fast": 1,
         "fp4_e2m1": 6}
LOWP = ("int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1")
ZERO_SUM_TARGET = 64
MAX_SAVED_FAILURES = 20
MAX_CONSECUTIVE_MEMORY_SKIPS = 200


def round_seed(run_seed: int, round_index: int, kind: str, path: str, generator: str = GENERATOR_V1, sep: str = chr(0)) -> int:
    """The separator is chr(0), not an escape inside an f-string: earlier compiled builds hashed the two
    characters backslash and 0 there instead (every TorchTPU record of those builds; same value in source builds)."""
    h = hashlib.sha256(sep.join((str(generator), str(int(run_seed)), str(int(round_index)), str(kind), str(path))).encode()).digest()
    return int.from_bytes(h[:4], "little")  # RandomState (legacy, frozen across NumPy versions)


COMPILED_LEGACY_SEP = chr(92) + "0"  # Backslash, 0 (records of earlier compiled builds; replay only)


def schedule(round_index: int, kinds, paths, excluded=()):
    """Round-robin over the supported (kind, path) pairs, path-major, so every pair recurs.
    Depends only on the given order and exclusions (none: identical to kinds x paths)."""
    pairs = [(k, p) for p in paths for k in kinds if (k, p) not in set(excluded)]
    return pairs[round_index % len(pairs)]


def kind_support(device: str, kind: str, path: str, fp8_measured=(), range_narrow=()):
    """Backend facts that break a data kind's contract, decided before any round runs.

    zero_sum needs an accumulator of >= 24 significant bits. PyTorch does not promise
    that for FP16 on MPS, and the MPS FP16 matrix-vector fallback ("MPS mm implementation
    has a known issue with this shape, dtype and slice. Dispatching to metal
    implementation") can overflow to inf/NaN on exactly representable zero-sum data,
    while the same data in FP32 on MPS is exact. That is backend behaviour outside the
    contract, not a fault."""
    if device == "mps" and kind == "zero_sum" and path == "fp16":
        return "UNSUPPORTED", "MPS_FP16_ACCUMULATOR_WIDTH_NOT_GUARANTEED"
    # XLA on x86-64 Linux CPU can fail zero-sum FP16 rounds while arm64 macOS passes: XLA CPU does not promise an
    # FP32-width accumulator for FP16 dots, so the contract does not hold there either.
    if device == "jax:cpu" and kind == "zero_sum" and path == "fp16":
        return "UNSUPPORTED", "XLA_CPU_FP16_ACCUMULATOR_WIDTH_NOT_GUARANTEED"
    if kind == "zero_sum" and path in range_narrow:  # Measured on the device (after the documented reasons)
        return "UNSUPPORTED", ("FP16_ACCUMULATOR_RANGE_MEASURED_NARROW: intermediate sums beyond the FP16 range overflow on "
                               "this device (measured); zero-sum data rely on that range")
    if path.startswith("fp8") and kind != "signed_unit" and path not in fp8_measured:
        # Rich and zero-sum FP8 data are generated for the accumulator width measured on the device (fp8.py)
        return "UNSUPPORTED", ("FP8_ACCUMULATOR_WIDTH_NOT_MEASURED: rich and zero-sum FP8 data need the accumulator width "
                               "measured on this device (the fast-accumulation width is undocumented); +/-1 data run")
    if path == "int8" and kind == "zero_sum":
        return "UNSUPPORTED", "ZERO_SUM_NEEDS_SCALED_DIGITS_THAT_INT8_CANNOT_HOLD"
    return "SUPPORTED", None


def _dim(rng, cap, generator=GENERATOR_V1):
    if rng.rand() < 0.5:
        if generator == GENERATOR_V1:
            values = [d for d in BOUNDARY if d <= cap]
        else:
            from .shapes import boundary_values
            values = boundary_values(cap)
        return int(values[rng.randint(len(values))])
    return int(min(cap, max(1, round(math.exp(rng.uniform(0, math.log(cap)))))))


def bounds(kind: str, path: str, limits: dict | None = None) -> dict:
    """Per-path exactness bound S_max on sum_l |a_il b_lj| (see module docstring). `limits`
    lowers the operand/accumulator significand bits to what the platform measurably uses."""
    lim = limits or {}
    s_acc = min(SIG_ACC[path], lim.get("s_acc", 999))
    if kind == "signed_unit":
        return {"S_max": 128, "s": None}
    if kind == "rich_mantissa":
        s = min(SIG_OUT[path], min(SIG_ACC[path], lim.get("s_acc_default", lim.get("s_acc", 999))), lim.get("s_in_bound", 999))
        return {"S_max": 2 ** s - 1, "s": s}
    s = s_acc
    return {"S_max": 2 ** s - 1, "s": s, "S1_max": (2 ** s - 1 - ZERO_SUM_TARGET) // 2}


def plan(run_seed: int, round_index: int, kind: str, path: str, profile: str, generator: str = GENERATOR, limits: dict | None = None,
         lowp_rule: int | None = None, seed_sep: str = chr(0)) -> dict:
    """Shape and value parameters of one round; deterministic in its arguments."""
    if kind not in KINDS or path not in PRECISION_PATHS or profile not in PROFILES or generator not in GENERATORS:
        raise ValueError("Unknown kind, precision path, budget profile or generator")
    budget = PROFILES[profile]
    seed = round_seed(run_seed, round_index, kind, path, generator, seed_sep)
    rng = np.random.RandomState(seed)
    op = "bmm" if rng.rand() < 0.3 else "mm"
    batch = int(rng.randint(2, budget["max_batch"] + 1)) if op == "bmm" else 1
    m, n = _dim(rng, budget["max_dim"], generator), _dim(rng, budget["max_dim"], generator)
    k = _dim(rng, budget["max_k"], generator)
    layout_a, layout_b = ("transposed" if rng.rand() < 0.5 else "contiguous" for _ in range(2))
    exponent = int(rng.choice([0, 8, -8])) if kind == "signed_unit" else 0
    if path in LOWP:  # 2-D, fixed layouts (B column-major for FP8), unscaled operands, the path's shape rule
        from .lowp import shape_rule
        op, batch, exponent = "mm", 1, 0
        from .lowp import SHAPE_RULE_VERSION
        lowp_rule = lowp_rule or SHAPE_RULE_VERSION
        layout_a, layout_b = "contiguous", ("transposed" if path.startswith("fp8") else "contiguous")
        m, k, n = shape_rule(path, m, k, n, lowp_rule)
    b = bounds(kind, path, limits)
    s_in = min(SIG_IN[path], (limits or {}).get("s_in", 999))
    if kind == "signed_unit":
        L, V = min(k, 128), 1
    else:
        L_cap = 512 if kind == "zero_sum" else min(4096, b["S_max"])
        L = int(min(L_cap, max(1, round(math.exp(rng.uniform(0, math.log(L_cap)))))))
        limit = b["S1_max"] if kind == "zero_sum" else b["S_max"]
        V = min(V_CAP[path], 2 ** s_in, math.isqrt(limit // L))
        if (limits or {}).get("s_prod") is not None:  # Measured product rounding: |a b| <= V^2 < 2^s_prod
            V = min(V, max(1, math.isqrt(2 ** int(limits["s_prod"]) - 1)))
        if V < 1:
            L, V = limit, 1
        k = max(k, L)
    if kind == "zero_sum":
        n = min(n, 1024)
    digits = 0

    def size():
        kk = k + (digits * n if kind == "zero_sum" else 0)
        return kk, batch * m * kk * n, batch * m * L * n, max(batch * m * kk, batch * kk * n, batch * m * n)

    while True:
        if kind == "zero_sum":
            digits = max(1, math.ceil((L * V * V + ZERO_SUM_TARGET).bit_length() / 8))
        kk, dev, host, elems = size()
        if dev <= budget["device_macs"] and host <= budget["host_macs"] and elems <= budget["max_elements"]:
            break
        if k > L and k >= max(m, n):
            k = max(L, k // 2)
        elif m >= n and m > 1:
            m = (m + 1) // 2
        elif n > 1:
            n = (n + 1) // 2
        elif batch > 1:
            batch -= 1
        elif L > 1:
            L = max(1, L // 2); k = max(L, min(k, L))
        else:
            break
    if path in LOWP:
        from .lowp import shape_rule
        m, k_rule, n = shape_rule(path, m, k, n, lowp_rule)
        k = max(k_rule, L)
    kk = size()[0]
    fp4_fields = {}
    if path == "fp4_e2m1":  # FP4 shape rule, scale mode and output dtype (fp4.py); k leaves room for zero-sum blocks
        from .fp4 import SCALE_MODES
        m, kk, n = shape_rule(path, max(1, m), kk, n, lowp_rule)
        if kind == "zero_sum":
            nt = n // 16
            kk = max(kk, -(-((nt + nt % 2 + 2) * 16) // 32) * 32)
        mode = "ones" if kind == "signed_unit" else SCALE_MODES[rng.randint(len(SCALE_MODES))]
        out_dt = "bf16" if (kind == "rich_mantissa" and rng.rand() < 0.25) else "fp32"
        fp4_fields = {"scale_mode": mode, "out_dtype": out_dt}
    fp8_fields = {}
    if path.startswith("fp8") and (limits or {}).get("fp8_acc_bits"):
        # FP8 rounds from fp8.py: data kinds for the measured accumulator, tensor or row-wise power-of-two scales,
        # fp32 or (a quarter of rich rounds) bf16 output; zero-sum needs 4 digit columns per output column
        from .fp8 import SCALE_MODES as F8M
        if kind == "zero_sum":
            n = min(n, 256)
            kk = max(kk, -(-(4 * n + 16) // 16) * 16)
        fp8_fields = {"fp8_gen": 3, "scale_mode": "tensor" if kind == "signed_unit" else F8M[rng.randint(len(F8M))],  # Generator 3 is vectorised (2 is replayed as it was)
                      "out_dtype": "bf16" if (kind == "rich_mantissa" and rng.rand() < 0.25) else "fp32",
                      "acc_bits": int(limits["fp8_acc_bits"])}
    return {"generator": generator, "run_seed": int(run_seed), "round": int(round_index), "kind": kind,
            "precision_path": path, "profile": profile, "seed32": seed, "op": op, "batch": batch,
            "m": m, "k": kk, "n": n, "active_columns": L, "value_bound": V, "exponent": exponent,
            "layout_a": layout_a, "layout_b": layout_b, "zero_sum_digits": digits,
            "device_repeats": budget["device_repeats"],
            **({"limits": dict(limits)} if limits else {}),
            **({"lowp_shape_rule": lowp_rule} if path in LOWP else {}),
            "sum_abs_products_bound": (L * V * V if kind != "zero_sum" else 2 * L * V * V + ZERO_SUM_TARGET) if kind != "signed_unit" else min(L, 128),
            "exactness_bound": b["S_max"], **fp4_fields, **fp8_fields}


def _exact_mm(a, b, bound):
    """Exact integer product. Every partial sum is an integer of magnitude <= bound; below 2^53 float64
    BLAS represents all of them, so it is exact in any order (and much faster than NumPy's int64 matmul,
    which has no BLAS). Otherwise int64."""
    if bound < 2 ** 53:
        return np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)
    return a @ b


def operands(p: dict):
    """Exact integer operands (int64, unscaled) plus the exact integer host answer and scaling.
    FP4: the effective operand values and the exact expected output (fp4.generate, int64 host answer)."""
    if p["precision_path"] == "fp4_e2m1":
        g = _fp4_gen(p)
        return g["a_values"], g["b_values"], g["expected"]
    if p.get("fp8_gen") in (2, 3):
        g = _fp8_gen(p)
        return g["a_values"], g["b_values"], g["expected"]
    rng = np.random.RandomState(p["seed32"] ^ 0x5EED)
    b, m, k, n, L, V = (p[x] for x in ("batch", "m", "k", "n", "active_columns", "value_bound"))
    A = np.zeros((b, m, k), np.int64)
    B = np.zeros((b, k, n), np.int64)
    E = np.zeros((b, m, n), np.int64)
    for i in range(b):
        if p["kind"] == "zero_sum":
            k1 = k - p["zero_sum_digits"] * n
            perm = rng.permutation(k)
            act = perm[:L]
            digit_cols = perm[k1:] if k1 < k else perm[:0]
            A1 = rng.randint(-V, V + 1, size=(m, L)).astype(np.int64)
            B1 = rng.randint(-V, V + 1, size=(L, n)).astype(np.int64)
            T = rng.randint(-ZERO_SUM_TARGET, ZERO_SUM_TARGET + 1, size=(m, n)).astype(np.int64)
            P = _exact_mm(A1, B1, p["sum_abs_products_bound"])
            R = T - P
            sign, mag = np.sign(R), np.abs(R)
            A[i][:, act] = A1
            B[i][act, :] = B1
            rebuilt = np.zeros_like(R)
            for t in range(p["zero_sum_digits"]):
                a_t = min(8 * t, 8)
                b_t = 8 * t - a_t
                cols = digit_cols[t * n:(t + 1) * n]
                A[i][:, cols] = sign * ((mag >> (8 * t)) & 255) * (1 << a_t)
                B[i][cols, np.arange(n)] = 1 << b_t
                rebuilt += sign * ((mag >> (8 * t)) & 255) << (8 * t)
            if not np.array_equal(rebuilt, R) or not np.array_equal(P + rebuilt, T):
                raise AssertionError("zero_sum construction failed its own integer check")
            E[i] = T
        else:
            act = np.sort(rng.choice(k, L, replace=False))
            if p["kind"] == "signed_unit":
                A1 = rng.choice([-1, 1], (m, L)).astype(np.int64)
                B[i] = rng.choice([-1, 1], (k, n)).astype(np.int64)
            else:
                A1 = rng.randint(-V, V + 1, size=(m, L)).astype(np.int64)
                B[i] = rng.randint(-V, V + 1, size=(k, n)).astype(np.int64)
            A[i][:, act] = A1
            E[i] = _exact_mm(A1, B[i][act, :], p["sum_abs_products_bound"])  # exact host answer on the active columns only
    if p["op"] == "mm":
        A, B, E = A[0], B[0], E[0]
    return A, B, E


_FP4_CACHE = {}
_FP8_CACHE = {}


def _fp8_gen(p):
    from .fp8 import generate
    key = (p["seed32"], p["m"], p["k"], p["n"], p["kind"], p.get("scale_mode"), p.get("out_dtype"), p.get("acc_bits"))
    if key not in _FP8_CACHE:
        while len(_FP8_CACHE) >= 3:
            _FP8_CACHE.pop(next(iter(_FP8_CACHE)))
        _FP8_CACHE[key] = generate(p)
    return _FP8_CACHE[key]


def _fp4_gen(p):
    from .fp4 import generate
    key = (p["seed32"], p["m"], p["k"], p["n"], p["kind"], p.get("scale_mode"), p.get("out_dtype"))
    if key not in _FP4_CACHE:
        while len(_FP4_CACHE) >= 3:  # The prefetching thread prepares the next round meanwhile
            _FP4_CACHE.pop(next(iter(_FP4_CACHE)))
        _FP4_CACHE[key] = generate(p)
    return _FP4_CACHE[key]


def float_operands(p, A, B):
    e = p["exponent"]
    return np.ldexp(A.astype(np.float64), e), np.ldexp(B.astype(np.float64), -e)


@contextmanager
def fp32_precision_mode(torch, xm):
    """The PyTorch soak's second pass on a passthrough device: torch.set_float32_matmul_precision('highest')."""
    if torch is None or xm != "highest":
        yield
        return
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


@contextmanager
def round_mode(torch, path: str, kind: str):
    """TF32 pinned per path; zero_sum additionally forbids reduced-precision (half)
    split-K reductions, which its large intermediates cannot survive by design."""
    with ExitStack() as stack:
        flags = dict(stack.enter_context(matmul_mode(torch, path)))
        if kind == "zero_sum" and path in ("bf16", "fp16"):
            m = torch.backends.cuda.matmul
            attr = f"allow_{path}_reduced_precision_reduction"
            old = getattr(m, attr)
            setattr(m, attr, False)
            stack.callback(setattr, m, attr, old)
            flags[attr] = False
        yield flags


def execute(torch, p: dict, device: str, A, B):
    if p["precision_path"] == "fp4_e2m1":
        from . import fp4
        g = _fp4_gen(p)
        outputs = fp4.torch_execute(torch, device, g, int(p.get("device_repeats", 1)))
        try:
            a_back, b_back = fp4.torch_readback(torch, device, g)
        except Exception as exc:  # a readback the installed PyTorch cannot do must not turn the round into an error
            p["fp4_readback"] = "UNAVAILABLE: " + " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
            a_back, b_back = g["a_values"], g["b_values"]
        return outputs, a_back, b_back, g["a_values"], g["b_values"]
    if p.get("fp8_gen") in (2, 3):  # Fp8.py (staged errors as for FP4)
        from . import fp8
        g = _fp8_gen(p)
        outputs = fp8.torch_execute(torch, device, g, p["precision_path"], int(p.get("device_repeats", 1)))
        a_back, b_back = fp8.torch_readback(torch, device, g)
        return outputs, a_back, b_back, g["a_values"], g["b_values"]
    if p["precision_path"] in LOWP:
        from .lowp import torch_execute, torch_readback
        path = p["precision_path"]
        outputs = [torch_execute(torch, device, path, A, B) for _ in range(max(1, int(p.get("device_repeats", 1))))]
        a_np, b_np = float_operands(p, A, B)
        return outputs, torch_readback(torch, device, path, A), torch_readback(torch, device, path, B), a_np, b_np
    dtype = getattr(torch, PRECISION_PATHS[p["precision_path"]]["dtype"])
    a_np, b_np = float_operands(p, A, B)
    # exact: all values <= 2^24 there; a passthrough device (e.g. TorchTPU) also transfers in float32 except fp64
    from .backends import torch_device_kind
    narrow_io = device == "mps" or (torch_device_kind(device) == "passthrough" and p["precision_path"] != "fp64")
    host_dtype = torch.float32 if narrow_io else torch.float64
    a = torch.from_numpy(a_np).to(host_dtype).to(device=device, dtype=dtype)
    b = torch.from_numpy(b_np).to(host_dtype).to(device=device, dtype=dtype)
    if p["layout_a"] == "transposed":
        a = a.transpose(-1, -2).contiguous().transpose(-1, -2)
    if p["layout_b"] == "transposed":
        b = b.transpose(-1, -2).contiguous().transpose(-1, -2)
    to = torch.float32 if narrow_io else torch.float64
    outputs = []
    with torch.inference_mode():
        for _ in range(max(1, int(p.get("device_repeats", 1)))):
            c = torch.mm(a, b) if p["op"] == "mm" else torch.bmm(a, b)
            outputs.append(c.to(to).cpu().numpy().astype(np.float64))
            del c
        a_back = a.to(to).cpu().numpy().astype(np.float64)
        b_back = b.to(to).cpu().numpy().astype(np.float64)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    return outputs, a_back, b_back, a_np, b_np


# The exact control of each CUDA-only path on a device that cannot run it. The operands of these paths are exact
# in the control's format (TF32 data: fp32; INT8 sums up to 2^31 and FP8/FP4 values: fp64), so a right device gives the
# exact answer. On MPS (no fp64) INT8 and FP4 have no control; FP8 uses fp32 (its data stay below 2^24 there).
EQUIVALENT = {"tf32": ("fp32", "fp32"), "int8": ("fp64", None), "fp8_e4m3": ("fp64", "fp32"),
              "fp8_e4m3_fast": ("fp64", "fp32"), "fp4_e2m1": ("fp64", None)}


def equivalent_path(path, device):
    """The control path for `path` on `device` (cpu: first entry, mps: second), or None."""
    if path not in EQUIVALENT:
        return None
    cpu, mps = EQUIVALENT[path]
    return mps if str(device) == "mps" else cpu


def execute_equivalent(torch, p: dict, device: str, A, B, eq_path: str):
    """The same operands as the round, multiplied in `eq_path` (fp32 with TF32 off, or fp64) on `device`.
    For FP4 the operands are the effective (dequantized) values. Returns (outputs, a_back, b_back, a_np, b_np)."""
    if p["precision_path"] == "fp4_e2m1":
        a_np, b_np = np.asarray(A, np.float64), np.asarray(B, np.float64)
    else:
        a_np, b_np = float_operands(p, A, B)
    dtype = torch.float64 if eq_path == "fp64" else torch.float32
    with matmul_mode(torch, eq_path):
        a = torch.from_numpy(a_np).to(device=device, dtype=dtype)
        b = torch.from_numpy(b_np).to(device=device, dtype=dtype)
        if p.get("layout_a") == "transposed":
            a = a.transpose(-1, -2).contiguous().transpose(-1, -2)
        if p.get("layout_b") == "transposed":
            b = b.transpose(-1, -2).contiguous().transpose(-1, -2)
        with torch.inference_mode():
            c = torch.mm(a, b) if a.dim() == 2 else torch.bmm(a, b)
            out = c.to(torch.float64 if eq_path == "fp64" else torch.float32).cpu().numpy().astype(np.float64)
            a_back = a.cpu().numpy().astype(np.float64)
            b_back = b.cpu().numpy().astype(np.float64)
    if p.get("fp8_gen") in (2, 3) and p.get("out_dtype") == "bf16":  # The host answer is rounded to the bf16 output
        from .fp4 import _round_bf16
        out = _round_bf16(out)
    if p["precision_path"] == "fp4_e2m1":  # the host answer includes the global scale and the bf16 output rounding
        from .fp4 import _round_bf16
        g = _fp4_gen(p)
        out = np.ldexp(out, int(g["global"][0]) + int(g["global"][1]))
        if g["out_dtype"] == "bf16":
            out = _round_bf16(out)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return [out], a_back, b_back, a_np, b_np


def check_inputs(a_back, b_back, a_np, b_np):
    """The input read-back check alone (the soak loop compares every output repeat itself)."""
    return compare_exact(a_back, a_np)[0] + compare_exact(b_back, b_np)[0]


def check_round(actual, E, a_back, b_back, a_np, b_np):
    out_bad, witnesses = compare_exact(actual, E.astype(np.float64))
    in_bad = compare_exact(a_back, a_np)[0] + compare_exact(b_back, b_np)[0]
    return out_bad, in_bad, witnesses


DEFAULT_GPU_MEM_FRACTION = 0.5


def device_bytes(p: dict) -> int:
    """Conservative peak device-memory estimate for one round (bytes).

    Per operand element: an FP64 staging copy, the operand in its dtype, a second copy
    for a transposed layout, and the FP64 read-back copy. Per output element: the output
    in its dtype plus its FP64 read-back copy (one repeat is alive at a time). 25%
    headroom plus 64 MiB for library workspaces (cuBLAS split-K, allocator rounding)."""
    item = PRECISION_PATHS[p["precision_path"]]["itemsize"]
    b, m, k, n = p["batch"], p["m"], p["k"], p["n"]
    operands = b * (m * k + k * n)
    output = b * m * n
    return int((operands * (8 + 2 * item + 8) + output * (item + 8)) * 1.25) + 64 * 1024 ** 2


def parse_bytes(text: str) -> int:
    import re
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(B|KiB|MiB|GiB|KB|MB|GB)?\s*", str(text), re.IGNORECASE)
    if not match:
        raise ValueError("Memory format: e.g. 2048MiB, 4GiB or a byte count")
    unit = (match.group(2) or "B").lower()
    scale = {"b": 1, "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3, "kb": 1000, "mb": 1000 ** 2, "gb": 1000 ** 3}[unit]
    value = int(float(match.group(1)) * scale)
    if value < 64 * 1024 ** 2:
        raise ValueError("--max-gpu-mem must be at least 64MiB")
    return value


def _free_memory(torch, device: str):
    """(free, total) bytes on a CUDA device, read right before a round; None elsewhere."""
    if not device.startswith("cuda"):
        return None
    return torch.cuda.mem_get_info(device)


def memory_gate(p: dict, free_total, *, max_bytes=None, fraction=DEFAULT_GPU_MEM_FRACTION):
    """Admit a round only if its estimate fits in `fraction` of the memory that is free
    right now (and under --max-gpu-mem). A shared card keeps the rest for its other users."""
    need = device_bytes(p)
    if free_total is None:
        return True, {"estimate_bytes": need}
    free, total = (int(x) for x in free_total)
    allowed = int(free * fraction)
    if max_bytes is not None:
        allowed = min(allowed, int(max_bytes))
    return need <= allowed, {"estimate_bytes": need, "free_bytes": free, "total_bytes": total, "allowed_bytes": allowed}


def measure_fp8(torch, device, path):
    """The accumulator width of the FP8 product the soak runs (default or fast accumulation), fp8.py."""
    from . import fp8
    try:
        one = np.ones(1, np.float32)
        call = lambda a, bt: fp8.torch_execute(torch, device, {"a": a, "bt": bt, "sa": one, "sb": one, "scale_mode": "tensor",
                                                                "out_dtype": "fp32"}, path)[0]
        bits, rows = fp8.measure_accumulation(call)
        row = {"path": path, "key": f"matmul_lowp:{path}", "mode": "eager", "declared": path, "kind": "matmul_lowp",
               "label": f"matmul {path}" + (" (fast accumulation)" if path.endswith("fast") else ""),
               "multiply_bits": 4, "multiply_format": "fp8 e4m3 (4 bits)",
               "accumulation_bits": bits, "accumulation": (f">= {bits} bits" if bits else "not measured"), "accumulation_rows": rows}
        if bits:
            row["notice"] = (f"FP8 accumulator measured at >= {bits} bits"
                             + (" (fast accumulation)" if path.endswith("fast") else "")
                             + ": rich-mantissa and zero-sum FP8 data are generated for this width")
        row["conclusion"] = row.get("notice") or "FP8 accumulator width not measured: +/-1 data only"
        if bits:  # One shape family (16 x k x 16, k growing with L); other shapes may use another kernel
            row["shapes_measured"] = {"accumulation": 1}
            row["conclusion"] += ("; measured on one shape family (16 x k x 16, tensor scales, fp32 output): a narrower "
                                  "accumulator on other shapes or scale modes is not excluded")
        return row
    except Exception as exc:
        return {"path": path, "error": f"{type(exc).__name__}: {' '.join(str(exc).split())[:160]}"}


def measure_range(jb, torch, device, path, level="standard"):
    """Platform_probe.accumulation_range for the product the soak runs (zero-sum rounds: reduced-precision reduction
    off on CUDA). {"ok": None, "error": ...} when it cannot run."""
    from . import platform_probe as pp
    try:
        if jb is not None:
            backend = jb
            fn = pp._mlx_mm(jb, path) if jb.name == "mlx" else pp._jax_mm(jb, path, None)
            mode = jb.modes[0]
            return pp.accumulation_range(backend, fn, mode, path, level=level)
        from .backends import TorchBackend
        backend = TorchBackend(device)
        fn = pp._torch_mm(backend, path, None)
        if str(device).startswith("cuda"):
            from .exact import reduction_mode
            with reduction_mode(torch, False):
                return pp.accumulation_range(backend, fn, "eager", path, level=level)
        return pp.accumulation_range(backend, fn, "eager", path, level=level)
    except Exception as exc:
        return {"ok": None, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


# M = 1 (a vector-matrix product) and other small M and N too: small and matrix-vector products may take another
# implementation, with a narrower accumulator or rounded products
SMALL_ACC_SHAPES = (("M8 K26 N1", 8, 26, 1), ("M1 K40 N9", 1, 40, 9), ("M4 K170 N2", 4, 170, 2), ("M64 K175 N1", 64, 175, 1),
                    ("M1 K655 N5", 1, 655, 5), ("M1 K256 N1", 1, 256, 1), ("M1 K1500 N16", 1, 1500, 16),
                    ("M2 K300 N3", 2, 300, 3), ("M3 K1024 N2", 3, 1024, 2), ("M1 K4096 N4", 1, 4096, 4))


def measure_path(jb, torch, device, path, level="standard"):
    """Operand bits and accumulation width of the matmul the soak actually runs for `path`."""
    from . import platform_probe as pp
    declared = "fp32" if path == "tf32" else path
    try:
        if jb is not None:
            backend, mode = jb, "jit"
            fn = (pp._mlx_mm(jb, declared) if jb.name == "mlx" else
                  pp._jax_mm(jb, declared, "highest" if declared in ("fp32", "fp64") else None))
            mode = jb.modes[0]
        else:
            from .backends import TorchBackend
            backend, mode = TorchBackend(device), "eager"
            fn = pp._torch_mm(backend, declared, (path == "tf32") if declared == "fp32" else None)
        # Measured on every probe shape (tiny, matrix-vector, tiled, long contraction), which span the soak's own
        # shape range (1..max_dim per dimension, matrix-vector rounds included); the NARROWEST width is used to generate
        # data, so the data stay exact on every shape the platform treats differently
        ob, ob_rows = pp.operand_bits_by_shape(backend, fn, mode, "matmul", path if path == "tf32" else declared, level)
        (acc, saturated), acc_reason, acc_rows = pp.accumulation_by_shape(backend, fn, mode, declared, level)
        # Small and matrix-vector products may take another implementation, with a narrower accumulator than the
        # M = 128 probe shapes: measure them too and generate data for the narrowest width
        for name_, M_, K_, N_ in SMALL_ACC_SHAPES:
            try:
                (a_, s_), why_ = pp.accumulation_checked(backend, fn, mode, declared, (name_, M_, K_, N_))
            except Exception:
                continue
            acc_rows = acc_rows + [{"shape": name_, "dims": f"{M_}x{K_}x{N_}", "bits": a_, "saturated": s_, "reason": why_}]
            if a_ < acc:
                acc, saturated = a_, s_
            acc_reason = acc_reason or why_
        acc_default = acc
        if jb is None and str(device).startswith("cuda") and declared in ("bf16", "fp16"):
            # Zero-sum rounds pin allow_{bf16,fp16}_reduced_precision_reduction off (round_mode), so their data must be
            # generated for the accumulator measured in that mode, not under the default (True), where cuBLAS split-K
            # reductions narrow the accumulator to the output width and would weaken zero-sum data.
            from .exact import reduction_mode
            with reduction_mode(torch, False):
                (acc, saturated), acc_reason, acc_rows = pp.accumulation_by_shape(backend, fn, mode, declared, level)
        # Products kept exactly before summation, on the same shapes (the operand and accumulation probes multiply
        # by +/-1 or 1, so a product rounded to the operand format is invisible to them); measured in the mode zero-sum
        # rounds use, up to the largest operand the data use (V_CAP) that the measured widths still hold exactly
        t_max = max(1, min(V_CAP[path].bit_length(), ob["bits"], acc // 2))
        prod_rows = []
        with ExitStack() as stack:
            if jb is None and str(device).startswith("cuda") and declared in ("bf16", "fp16"):
                from .exact import reduction_mode
                stack.enter_context(reduction_mode(torch, False))
            for shape in pp.accumulation_shapes(level) + SMALL_ACC_SHAPES:
                try:
                    pb, psat = pp.product_bits(backend, fn, mode, declared, shape, t_max)
                except Exception:
                    continue
                prod_rows.append({"shape": shape[0], "dims": f"{max(shape[1], 1)}x{shape[2]}x{shape[3]}", "bits": pb,
                                  "saturated": psat})
        prod = min((r["bits"] for r in prod_rows), default=None)
        row = {"path": path, "declared": declared, "kind": "matmul", "accumulation_by_shape": acc_rows,
               "multiply_bits": ob["bits"], "multiply_format": pp.format_name(ob["bits"]), "accumulation_bits": acc,
               "accumulation": f">= {acc} bits" + (" (test limit)" if saturated else ""), "operand_check": ob,
               **({"accumulation_bits_default_reduction": acc_default} if acc_default != acc else {}),
               "product_bits": prod, "product_bits_tested": 2 * t_max, "product_by_shape": prod_rows,
               "by_shape": [{"shape": o["shape"], "dims": o["dims"], "multiply_bits": o["bits"], "accumulation_bits": a_["bits"]}
                            for o, a_ in zip(ob_rows, acc_rows)],
               "shape_dependent": (pp.meaningful_spread(ob_rows, pp.needed_bits(declared, "multiply"))
                                   or pp.meaningful_spread(acc_rows, pp.needed_bits(declared, "accumulation")))}
        attention = [r for r in (("operand precision: " + ob["reason"]) if ob["reason"] and (ob["bits"] < SIG_IN[path] or not ob["stable"]) else None,
                                 ("accumulation: " + acc_reason) if acc_reason else None) if r]
        if attention:
            row["attention"] = attention
        return row
    except Exception as exc:
        return {"path": path, "error": f"{type(exc).__name__}: {' '.join(str(exc).split())[:120]}"}


def parse_duration(text: str) -> float:
    import re
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", str(text))
    if not match:
        raise ValueError("Duration format: 90s, 30m or 2h")
    seconds = float(match.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[match.group(2)]
    if not 1 <= seconds <= 7 * 24 * 3600:
        raise ValueError("Duration must be between 1 second and 7 days")
    return seconds


HOST_BOUND_RATIO = 3.0


class _KnownCrash(Exception):
    """A round that would crash the process (tried first in a separate process, isolated.py); not run."""


def run_soak(job: dict, device: str, out: Path, emit) -> dict:
    """Run rounds until the round count or the time budget is reached."""
    import json
    from .capabilities import worker_stack
    from .exact import SUPPORTED, matmul_flags, parse_precisions, path_support
    out.mkdir(parents=True, exist_ok=True)
    jb = None
    if job.get("backend") in ("jax", "mlx"):  # JAX / MLX backend: software-stack check, both modes per round
        from .backends import make_backend
        jb = make_backend(job["backend"], job.get("platform"), x64=bool(job.get("x64")))
        torch, device, xmodes = None, jb.device, list(jb.modes)
    else:
        import torch
        xmodes = [None]
        from .backends import torch_device_kind
        if torch_device_kind(device) == "passthrough" and torch.get_float32_matmul_precision() != "highest":
            # Rounds run at the default setting (data generated for the measured operand width) and again with
            # torch.set_float32_matmul_precision('highest'), reported separately
            xmodes = [None, "highest"]
    generator = job.get("generator", GENERATOR)
    kinds = [k for k in KINDS if k in job["kinds"]]  # (fp4 supports all three kinds: fp4.py)
    paths = parse_precisions(",".join(job["precisions"]))
    support = []
    for path in paths:
        state, why = jb.path_support(path) if jb else path_support(torch, device, path)
        support.append({"path": path, "label": PRECISION_PATHS[path]["label"], "support": state, "reason": why})
    runnable = [s["path"] for s in support if s["support"] == SUPPORTED]
    profile = job.get("profile") or ("cuda" if device.startswith("cuda") else "local")
    start, rounds, seconds = int(job.get("start_round", 0)), job.get("rounds"), job.get("duration_s")
    deadline = None  # Set when the rounds start, so --duration is the time of the random probes themselves
    limits_by_path, measured = {}, []
    fp8_measured = []
    t_measure = time.monotonic()  # How long the precision measurements before the rounds take (recorded)
    if jb is None and job.get("measure_precision", True):  # The FP8 accumulator width, measured on the device
        for path in [x for x in runnable if x.startswith("fp8")]:
            row = measure_fp8(torch, device, path)
            measured.append(row)
            if row.get("accumulation_bits"):
                limits_by_path[path] = {"fp8_acc_bits": int(row["accumulation_bits"])}
                fp8_measured.append(path)
    range_narrow, range_rows = [], {}
    if job.get("measure_precision", True) and "fp16" in runnable and "zero_sum" in kinds:  # Measured, not by name
        rr = measure_range(jb, torch, device, "fp16", job.get("level", "quick"))
        range_rows["fp16"] = rr
        if rr.get("ok") is False:
            range_narrow.append("fp16")
    kind_rows = [{"kind": k, "precision_path": p, "support": kind_support(device, k, p, fp8_measured, range_narrow)[0],
                  "reason": kind_support(device, k, p, fp8_measured, range_narrow)[1]}
                 for p in runnable for k in kinds]
    excluded = [(r["kind"], r["precision_path"]) for r in kind_rows if r["support"] != "SUPPORTED"]
    if job.get("measure_precision", True):
        for path in runnable:
            if path in LOWP:
                continue
            row = measure_path(jb, torch, device, path, job.get("level", "quick"))
            measured.append(row)
            lim = {}
            if row.get("attention"):
                # An unclean or unstable measurement may be a fault: bounds are NOT narrowed for it, and the run
                # needs attention (exit code 1) instead of treating lower precision as a platform setting
                row["notice"] = (("needs attention: the precision measurement is unstable or not a known format, so it cannot be "
                                  "told apart from a hardware fault; declared bounds kept; re-check with `aritheia check`")
                                 if str(device).startswith("cuda") and jb is None else
                                 ("needs attention: the precision measurement is unstable or not a known format: the "
                                  "platform's arithmetic on this path does not behave like one fixed format (a software-stack "
                                  "check, not a hardware result); declared bounds kept"))
                continue
            if row.get("multiply_bits") is not None and row["multiply_bits"] < SIG_IN[path]:
                lim["s_in"] = row["multiply_bits"]
                lim["s_in_bound"] = row["multiply_bits"]  # rich data must also stay exact in the narrower operand format
            if row.get("accumulation_bits") is not None and row["accumulation_bits"] < SIG_ACC[path]:
                lim["s_acc"] = row["accumulation_bits"]  # zero-sum (measured in the mode its rounds use)
            if row.get("product_bits") is not None and row["product_bits"] < row["product_bits_tested"]:
                lim["s_prod"] = row["product_bits"]  # Rich and zero-sum operands kept so every product is exact
            if row.get("accumulation_bits_default_reduction") is not None and row["accumulation_bits_default_reduction"] < SIG_ACC[path]:
                lim["s_acc_default"] = row["accumulation_bits_default_reduction"]  # rich-mantissa rounds run with the default
            if lim:
                limits_by_path[path] = lim
                row["notice"] = ("measured precision is lower than declared: rich-mantissa and zero-sum bounds use the measured "
                                 f"precision {lim} so real errors can still be detected; the path is not judged anomalous for this")
                if "s_prod" in lim:
                    where = ", ".join(r_["dims"] for r_ in row["product_by_shape"] if r_["bits"] < row["product_bits_tested"])
                    row["notice"] += (f"; products are kept to {lim['s_prod']} bits before they are summed (measured on "
                                      f"{where}), so operands are at most {math.isqrt(2 ** lim['s_prod'] - 1)} in magnitude")

    for path, lim in limits_by_path.items():
        # Zero-sum digit columns multiply 8-bit digits by powers of two; products kept to fewer than 8 bits (measured)
        # cannot hold them, so zero-sum data are not run there
        if lim.get("s_prod") is not None and lim["s_prod"] < 8 and "zero_sum" in kinds and ("zero_sum", path) not in excluded:
            why = (f"PRODUCTS_MEASURED_NARROW: products are kept to {lim['s_prod']} bits on this device (measured); zero-sum "
                   "digit columns need 8")
            for r_ in kind_rows:
                if r_["kind"] == "zero_sum" and r_["precision_path"] == path:
                    r_.update(support="UNSUPPORTED", reason=why)
            excluded.append(("zero_sum", path))
    if measured:  # Precision below the declared type with no setting to change it (known_issues.classify_platform)
        from .known_issues import classify_platform
        classify_platform(measured, jb.name if jb else "torch", jb.platform if jb else device)

    def ckey(k, p, m):
        return f"{k}@{p}" + (f"@{m}" if m else "")
    cells = {ckey(k, p, m): {"kind": k, "precision_path": p, "exec_mode": m, "rounds": 0, "passed": 0, "failed": 0, "errors": 0,
                             "not_applicable": 0,
                             "skipped_memory": 0, "checked_values": 0, "bad_values": 0}
             for k in kinds for p in runnable for m in xmodes if (k, p) not in excluded}
    summary = {"schema": "aritheia.soak-result.v1", "generator": generator, "run_seed": int(job["seed"]),
               "start_round": start, "profile": profile, "budget": PROFILES[profile], "kinds": kinds,
               "precisions_requested": paths, "precision_paths": support,
               "stack": ({"device_backend": jb.name, **jb.info()} if jb else worker_stack(torch, device)), "exec_modes": [m for m in xmodes if m],
               "unsupported_pairs": [r for r in kind_rows if r["support"] != "SUPPORTED"],
               **({"accumulation_range": range_rows} if range_rows else {}),
               "measured_precision": measured,
               "math_flags": (matmul_flags(torch) if torch else {}), "rounds_completed": 0, "rounds_failed": 0, "rounds_error": 0, "rounds_known_issue": 0,
               "rounds_skipped_memory": 0, "memory_policy": {"fraction_of_free": float(job.get("gpu_mem_fraction") or DEFAULT_GPU_MEM_FRACTION),
                                                              "max_bytes": job.get("max_gpu_mem"),
                                                              "applies": device.startswith("cuda")},
               "host_seconds": 0.0, "device_seconds": 0.0, "cells": cells, "failures": [], "status": "RUNNING",
               "rounds_not_applicable": 0, "error_samples": [],
               "attention": [{"path": r["path"], "reasons": r["attention"]} for r in measured if r.get("attention")],
               "stop_reason": None}
    for row in measured:  # Registered below-declared rows are known software-stack issues of this stack
        if row.get("known_issue"):
            k = row["known_issue"]
            grp = summary.setdefault("known_issues", {}).setdefault(k["entry"], {**{x: v for x, v in k.items() if x != "detail"}, "count": 0})
            grp["count"] += 1
            grp.setdefault("first", {"platform_row": row["path"], "detail": k.get("detail")})
    summary["precision_below_declared"] = [{"path": r["path"], "texts": r["precision_below_declared"],
                                            "entry": (r.get("known_issue") or {}).get("entry")}
                                           for r in measured if r.get("precision_below_declared")]
    save_json(out / "soak.json", summary)
    if not runnable or not kinds or not cells:
        summary.update(status="INCOMPLETE", stop_reason="NO_SUPPORTED_PRECISION_PATH" if not runnable else "NO_DATA_KIND")
        save_json(out / "soak.json", summary)
        return summary
    log = (out / "rounds.jsonl").open("a", encoding="utf-8")
    r = start
    skips_in_a_row = 0
    from .attribution import Groups
    attr_groups, attr_failed, finished = Groups(), [], False
    # Prepare the next round's plan and exact host answer in a background thread while this round runs on the
    # device (NumPy's BLAS releases the GIL); plans and operands are deterministic in the round index
    from concurrent.futures import ThreadPoolExecutor
    prefetch = ThreadPoolExecutor(max_workers=1) if job.get("prefetch", True) else None
    prepared = {}

    def _prepare(ri):
        k_, p_ = schedule(ri, kinds, runnable, excluded)
        pl = plan(job["seed"], ri, k_, p_, profile, generator, limits_by_path.get(p_))
        try:
            return k_, p_, pl, operands(pl)
        except Exception as exc:  # raised when the round runs, as before
            return k_, p_, pl, exc
    summary["precision_measurement"] = {"seconds": round(time.monotonic() - t_measure, 1), "level": job.get("level", "quick")}
    deadline = time.monotonic() + seconds if seconds else None  # The precision measurements above do not count
    try:
        while True:
            done = r - start
            if rounds is not None and done >= rounds:
                summary["stop_reason"] = "ROUNDS_REACHED"; break
            if deadline is not None and time.monotonic() >= deadline:
                summary["stop_reason"] = "DURATION_REACHED"; break
            if r in prepared:
                kind, path, p, ready = prepared.pop(r).result()
            else:
                kind, path, p, ready = _prepare(r)
            if prefetch is not None and (rounds is None or r + 1 - start < rounds):
                prepared[r + 1] = prefetch.submit(_prepare, r + 1)  # The host answer of the next round meanwhile
            cell = cells[ckey(kind, path, xmodes[0])]
            admitted, mem = memory_gate(p, _free_memory(torch, device), max_bytes=job.get("max_gpu_mem"),
                                        fraction=float(job.get("gpu_mem_fraction") or DEFAULT_GPU_MEM_FRACTION))
            if not admitted:
                # Neither an error nor a pass: the round was not run, and is counted separately.
                cell["skipped_memory"] += 1
                summary["rounds_skipped_memory"] += 1
                skips_in_a_row += 1
                row = {k: p[k] for k in ("round", "kind", "precision_path", "op", "batch", "m", "k", "n", "seed32")}
                row.update(status="SKIPPED_MEMORY", **mem)
                log.write(json.dumps(row, allow_nan=False) + "\n"); log.flush()
                emit({"event": "soak_round", "round": r, "done": done + 1, "kind": kind, "precision": path,
                      "status": "SKIPPED_MEMORY", "bad_values": 0, "shape": [p["batch"], p["m"], p["k"], p["n"]]})
                r += 1
                if skips_in_a_row >= MAX_CONSECUTIVE_MEMORY_SKIPS:
                    summary["stop_reason"] = "MEMORY_UNAVAILABLE"
                    break
                continue
            skips_in_a_row = 0
            t0 = time.monotonic()
            if isinstance(ready, BaseException):
                raise ready
            A, B, E = ready if ready is not None else operands(p)
            host_s = time.monotonic() - t0  # Time the round waited for its host answer (prepared in parallel)
            row0 = {k: p[k] for k in ("round", "kind", "precision_path", "op", "batch", "m", "k", "n",
                                      "active_columns", "value_bound", "exponent", "layout_a", "layout_b", "seed32", "generator")}
            for xm in xmodes:
                cell = cells[ckey(kind, path, xm)]
                row = dict(row0, **({"exec_mode": xm} if xm else {}))
                try:
                    t1 = time.monotonic()
                    if jb is not None:
                        a_np, b_np = float_operands(p, A, B)
                        from . import isolated  # General process isolation, every MLX round is tried apart first
                        if isolated.applies(jb.name) and isolated.ended_abnormally(
                                "soak", {"platform": jb.platform, "x64": bool(getattr(jb, "x64", False)), "path": path,
                                         "op": p["op"], "layout_a": p["layout_a"], "layout_b": p["layout_b"], "mode": xm,
                                         "repeats": p["device_repeats"]}, [a_np, b_np]):
                            if isolated.consistent_with_known(jb.platform, path, True):
                                raise _KnownCrash(("KNOWN-7e", isolated.KNOWN_TEXT))
                            raise RuntimeError(isolated.SKIP_TEXT)
                        outputs, a_back, b_back = jb.matmul(a_np, b_np, path, p["op"], p["layout_a"], p["layout_b"], xm,
                                                            repeats=p["device_repeats"])
                        flags = {"backend": jb.name, "exec_mode": xm}
                    else:
                        with round_mode(torch, path, kind) as flags, fp32_precision_mode(torch, xm):
                            outputs, a_back, b_back, a_np, b_np = execute(torch, p, device, A, B)
                        if xm:
                            flags = dict(flags, float32_matmul_precision=xm)
                    device_s = time.monotonic() - t1
                    t2 = time.monotonic()
                    repeat_bad, actual, witnesses, out_bad = [], outputs[0], [], 0
                    in_bad = check_inputs(a_back, b_back, a_np, b_np)
                    E64 = E if E.dtype == np.float64 else E.astype(np.float64)  # Once per round, not per repeat
                    for j, output in enumerate(outputs):
                        n_bad, w = compare_exact(output, E64)
                        repeat_bad.append(n_bad)
                        if n_bad and not out_bad:
                            actual, witnesses, out_bad, row["first_failing_repeat"] = output, w, n_bad, j
                    row["repeat_bad_values"] = repeat_bad
                    out_bad = sum(repeat_bad)
                    host_s += time.monotonic() - t2
                    bad = out_bad + in_bad
                    status = "FAIL_NUMERICAL" if bad else "PASS_OBSERVED"
                    if bad and jb is None:  # Static conditions of a registered entry; the evidence comes after the run
                        from .known_issues import match_soak
                        hit = match_soak(p, path, device, outputs, E, in_bad, inputs=(A, B))
                        if hit:
                            row["known_candidate"] = {"entry": hit[0], "detail": hit[1]}
                except _KnownCrash as kc:
                    device_s, bad, out_bad, in_bad, witnesses, status = 0.0, 0, 0, 0, [], "KNOWN_STACK_ISSUE"
                    row["known_issue"] = {"entry": kc.args[0][0], "detail": kc.args[0][1]}
                    flags = {}
                except Exception as exc:
                    device_s, bad, out_bad, in_bad, witnesses, status = 0.0, 0, 0, 0, [], "RUNTIME_ERROR"
                    row["error_type"] = type(exc).__name__
                    row["error"] = " ".join(f"{type(exc).__name__}: {exc}".split())[:2000]  # Keep library text whole
                    if path == "fp4_e2m1" or p.get("fp8_gen") in (2, 3):
                        # FP4 and FP8 (fp8.py): only an exception of the library call itself can be the
                        # library rejecting a call; our own errors are internal errors with their stage and location
                        from .fp4 import LibraryError, describe, describe_text, internal_error_text
                        from .lowp import interface_error
                        tag = "FP4" if path == "fp4_e2m1" else "FP8"
                        if isinstance(exc, LibraryError):
                            if interface_error(exc):
                                status = "NOT_APPLICABLE"
                            row["error"] = f"{tag}_LIBRARY_ERROR: " + describe_text(exc)[:2000]
                        else:
                            row["error"] = f"{tag}_INTERNAL_ERROR: " + internal_error_text(exc)[:2000]
                        row["error_detail"] = describe(exc)
                        # Every FP4 error, grouped by data kind x scale mode x output x stage x type, with its count
                        # and first example, so one run shows all distinct problems, not only the first
                        key = "/".join(str(x) for x in (kind, p.get("scale_mode"), p.get("out_dtype"), row["error_detail"]["stage"],
                                                        row["error_detail"]["type"]))
                        grp = summary.setdefault(f"{tag.lower()}_errors", {}).setdefault(key, {"count": 0, "status": status})
                        grp["count"] += 1
                        if "first" not in grp:
                            grp["first"] = {"round": r, "shape": [p["m"], p["k"], p["n"]], **row["error_detail"]}
                    elif path in LOWP:  # The private entry point rejected the arguments: not applicable, not an error
                        from .lowp import interface_error
                        if interface_error(exc):
                            status = "NOT_APPLICABLE"
                    if status == "NOT_APPLICABLE":  # Distribution of the rejected dimensions (shape-rule evidence)
                        rej = summary.setdefault("lowp_rejected", {"count": 0, "dims": {}, "examples": []})
                        rej["count"] += 1
                        for dim in ("m", "k", "n"):
                            d = rej["dims"].setdefault(dim, {f"mod{q}": {} for q in (8, 16, 32, 64)})
                            for q in (8, 16, 32, 64):
                                key = str(p[dim] % q)
                                d[f"mod{q}"][key] = d[f"mod{q}"].get(key, 0) + 1
                        if len(rej["examples"]) < 20:
                            rej["examples"].append([p["m"], p["k"], p["n"]])
                    if len(summary["error_samples"]) < (40 if (path == "fp4_e2m1" or p.get("fp8_gen") in (2, 3)) else 10):
                        summary["error_samples"].append({"round": r, "precision_path": path, "status": status, "error": row["error"],
                                                         "shape": [p["batch"], p["m"], p["k"], p["n"]],
                                                         **({"error_detail": row["error_detail"], "kind": kind,
                                                             "scale_mode": p.get("scale_mode"), "out_dtype": p.get("out_dtype")}
                                                            if "error_detail" in row else {})})
                    flags = {}
                row.update(status=status, bad_values=bad, output_bad_values=out_bad, input_bad_values=in_bad,
                           checked_values=int(E.size * p["device_repeats"] + A.size + B.size) if status not in ("RUNTIME_ERROR", "NOT_APPLICABLE") else 0,
                           host_s=round(host_s, 4), device_s=round(device_s, 4))
                cell["rounds"] += 1
                cell["checked_values"] += row["checked_values"]
                cell["bad_values"] += bad
                summary["rounds_completed"] += 1
                summary["host_seconds"] += host_s
                summary["device_seconds"] += device_s
                if status == "FAIL_NUMERICAL":
                    cell["failed"] += 1
                    summary["rounds_failed"] += 1
                    group = f"{path}" + (f"@{xm}" if xm else "")
                    rec_f = {"round": r, "kind": kind, "path": path, "xm": xm, "group": group, "cell": ckey(kind, path, xm),
                             "candidate": row.get("known_candidate"),
                             "index": len(summary["failures"]) if len(summary["failures"]) < MAX_SAVED_FAILURES else None}
                    if attr_groups.take(group):  # Kept for the attribution after the run (bounded)
                        rec_f.update(plan=dict(p), outputs=[np.array(o, copy=True) for o in outputs])
                    attr_failed.append(rec_f)
                    if len(summary["failures"]) < MAX_SAVED_FAILURES:
                        folder = out / "failures" / (f"round-{r:09d}" + (f"-{xm}" if xm else ""))
                        folder.mkdir(parents=True, exist_ok=True)
                        meta = {"schema": SCHEMA_FAILURE, "plan": p, "math_flags": flags, "witnesses": witnesses[:32],
                                "output_bad_values": out_bad, "input_bad_values": in_bad, "device_backend": device.split(":")[0]}
                        save_json(folder / "first_failure.json", meta)
                        np.savez_compressed(folder / "first_failure.npz", actual=actual, input_a_actual=a_back, input_b_actual=b_back)
                        summary["failures"].append({"round": r, "kind": kind, "precision_path": path, "exec_mode": xm,
                                                    "bad_values": bad, "evidence": str(folder.relative_to(out))})
                elif status == "KNOWN_STACK_ISSUE":  # Not run (KNOWN-7e); counted apart, never as a pass
                    from .known_issues import describe as describe_known
                    cell["known_issue"] = cell.get("known_issue", 0) + 1
                    summary["rounds_known_issue"] += 1
                    k_id = row["known_issue"]["entry"]
                    grp = summary.setdefault("known_issues", {}).setdefault(k_id, {**describe_known(k_id), "count": 0})
                    grp["count"] += 1
                    grp.setdefault("first", {"round": r, "kind": kind, "precision_path": path,
                                             "shape": [p["batch"], p["m"], p["k"], p["n"]], "detail": row["known_issue"]["detail"]})
                elif status == "RUNTIME_ERROR":
                    cell["errors"] += 1
                    summary["rounds_error"] += 1
                elif status == "NOT_APPLICABLE":
                    cell["not_applicable"] += 1
                    summary["rounds_not_applicable"] += 1
                else:
                    cell["passed"] += 1
                log.write(json.dumps(row, allow_nan=False) + "\n"); log.flush()
                emit({"event": "soak_round", "round": r, "done": done + 1, "kind": kind, "precision": path, "exec_mode": xm,
                      "status": status, "bad_values": bad, "qualified": status not in ("RUNTIME_ERROR", "NOT_APPLICABLE"),
                      "matched": status == "PASS_OBSERVED", "shape": [p["batch"], p["m"], p["k"], p["n"]]})
            if done % 25 == 0:
                save_json(out / "soak.json", summary)
            r += 1
            del A, B, E
        finished = True
    finally:
        if prefetch is not None:
            prefetch.shutdown(wait=True, cancel_futures=True)
        log.close()
        if finished and job.get("throughput") in ("large", "all"):  # After the rounds, so the soak keeps its duration
            from . import throughput as TP
            try:
                summary["throughput"] = TP.measure(jb.name if jb else "torch", jb.platform if jb else device, jb,
                                                   "quick" if job["throughput"] == "large" else "standard", torch=torch)
            except Exception as exc:
                summary["throughput"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}", "statement": TP.STATEMENT}
        if finished and attr_failed and job.get("attribution", True):
            try:
                attribute_soak(summary, attr_failed, jb, torch, device, emit)
            except Exception as exc:  # attribution must never lose the run's own results
                summary["attribution"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        summary["status"] = ("NUMERICAL_ANOMALY_DETECTED" if summary["rounds_failed"] else
                             "NEEDS_ATTENTION" if summary["attention"] else
                             "INCOMPLETE" if (summary["rounds_error"] or not summary["rounds_completed"] or summary["stop_reason"] is None
                                              or summary["stop_reason"] == "MEMORY_UNAVAILABLE")
                             else "KNOWN_SOFTWARE_STACK_ISSUE" if (summary["rounds_known_issue"] or
                                                                    any(r.get("entry") for r in summary["precision_below_declared"]))
                             else "NO_ANOMALY_OBSERVED")
        if (summary.get("attribution") or {}).get("classes"):
            from .attribution import headline
            at_ = summary["attribution"]
            summary["headline"] = headline(at_["all_classes"], incomplete=summary["status"] == "INCOMPLETE",
                                           paths=at_.get("all_paths"), evidence=(at_.get("device_level") or {}).get("run_evidence", ()))
        if summary["precision_below_declared"]:
            from .known_issues import precision_headline
            summary["headline"] = precision_headline(summary["precision_below_declared"]) + (
                " " + summary["headline"] if summary.get("headline") else "")
        summary["host_seconds"] = round(summary["host_seconds"], 3)
        summary["device_seconds"] = round(summary["device_seconds"], 3)
        summary["host_to_device_time_ratio"] = (round(summary["host_seconds"] / summary["device_seconds"], 3)
                                                if summary["device_seconds"] else None)
        if (summary["host_to_device_time_ratio"] or 0) > HOST_BOUND_RATIO:  # Say so instead of degrading quietly
            summary["host_bound_warning"] = (f"the host spent {summary['host_to_device_time_ratio']}x the device time on the "
                                             "exact answers and checks: the run is limited by the host, so fewer rounds ran "
                                             "than the device allows")
        save_json(out / "soak.json", summary)
    return summary


def attribute_soak(summary, failed, jb, torch, device, emit):
    """Attribution of failed rounds (attribution.py): repeat, other device, wider path, registered entries.
    Changes a round from failed to known software-stack issue only under the entry's evidence rule."""
    from . import attribution as AT
    from . import known_issues as KI
    from .exact import compare_exact, path_support, SUPPORTED
    other_name = AT.other_device(jb.name if jb else "torch", jb.platform if jb else device)
    other_jb, other_why = None, (None if other_name else "no second device on this machine")
    if jb is not None and other_name:
        try:
            from .backends import make_backend
            other_jb = make_backend(jb.name, other_name, x64=getattr(jb, "x64", False))
        except Exception as exc:
            other_name, other_why = None, f"could not open {other_name}: {type(exc).__name__}"

    def run_on(p, path, which, xm, equivalent=None):
        """(failed, outputs) for this round on 'same' or 'other' device, on precision path `path`; with `equivalent`,
        the round's own operands multiplied in that control path."""
        q = dict(p, precision_path=path)
        A, B, E = operands(q)
        if equivalent:
            dev = device if which == "same" else other_name
            outs, a_back, b_back, a_np, b_np = execute_equivalent(torch, q, dev, A, B, equivalent)
            in_bad = check_round(outs[0], E, a_back, b_back, a_np, b_np)[1]
            bad = in_bad + sum(compare_exact(np.asarray(o), E.astype(np.float64))[0] for o in outs)
            return bool(bad), [np.asarray(o) for o in outs]
        if jb is not None:
            b = jb if which == "same" else other_jb
            a_np, b_np = float_operands(q, A, B)
            outs, a_back, b_back = b.matmul(a_np, b_np, path, q["op"], q["layout_a"], q["layout_b"], xm, repeats=1)
        else:
            dev = device if which == "same" else other_name
            with round_mode(torch, path, q["kind"]), fp32_precision_mode(torch, xm if which == "same" else None):
                outs, a_back, b_back, a_np, b_np = execute(torch, q, dev, A, B)
        in_bad = check_round(outs[0], E, a_back, b_back, a_np, b_np)[1]
        bad = in_bad + sum(compare_exact(np.asarray(o), E.astype(np.float64))[0] for o in outs)
        return bool(bad), [np.asarray(o) for o in outs]

    results, by_group = [], {}
    for f in failed:
        if "plan" not in f:
            continue
        p, path, xm, orig = f["plan"], f["path"], f["xm"], f["outputs"]
        table = [AT.table_row("original", device, path, 1, 1, True)]
        rep = []
        for _ in range(AT.REPEATS):
            try:
                rep.append(run_on(p, path, "same", xm))
            except Exception:
                rep.append((True, None))
        rs = AT.runs_summary(orig, rep)
        table.append(AT.table_row("repeat", device, path, rs["runs"], rs["failed"], rs["bitwise_identical"]))
        work = int(p["batch"]) * int(p["m"]) * int(p["k"]) * int(p["n"])
        cross = {"device": None, "why": other_why}
        cand = f.get("candidate")
        xpath, xeq = path, None
        if other_name and jb is None and (path in EQUIVALENT or path_support(torch, other_name, path)[0] != SUPPORTED):
            # A CUDA-only path always uses its exact control on the other device, even where that device emulates
            # the path (the CPU's FP8 emulation runs through the very FP32 BLAS that KNOWN-1 concerns)
            # A registered entry may name the path that computes the same thing on the other device (KNOWN-1: FP8
            # on the CPU goes through FP32 BLAS, and MPS has no FP8); otherwise the path's exact control
            named = KI.ENTRIES[cand["entry"]].get("cross_equivalent", {}).get(path) if cand else None
            xeq = named or equivalent_path(path, other_name)  # the round's own operands in the control path
            xpath = xeq or path
        if other_name:
            if path in LOWP and jb is None and xeq is None and xpath == path and path_support(torch, other_name, path)[0] != SUPPORTED:
                cross["why"] = f"{path} has no exact control on {other_name}"
            elif work > AT.MAX_CROSS_WORK:
                cross["why"] = f"too large to re-run on {other_name} ({work} multiply-adds)"
            elif jb is None and xeq is None and path_support(torch, other_name, xpath)[0] != SUPPORTED:
                cross["why"] = f"{path} is not supported on {other_name}"
            elif other_jb is not None and other_jb.path_support(path)[0] != SUPPORTED:
                cross["why"] = f"{path} is not supported on {other_name}"
            else:
                try:
                    cr = [(run_on(p, path, "other", xm, equivalent=xeq) if xeq else run_on(p, xpath, "other", xm))
                          for _ in range(AT.CROSS_RUNS)]
                    cross = {"device": other_name, **AT.runs_summary(orig, cr, across_devices=True),
                             **({"equivalent_path": xpath} if xpath != path else {})}
                    table.append(AT.table_row("other device", other_name,
                                              xpath if xpath == path else f"{xpath} (control for {path})",
                                              cross["runs"], cross["failed"], cross["bitwise_identical"]))
                except Exception as exc:
                    cross["why"] = f"the run on {other_name} failed: {type(exc).__name__}: {str(exc)[:120]}"
        nb = AT.neighbour_path(path, device if jb is None else jb.platform)
        if nb and (jb is None and path_support(torch, device, nb)[0] == SUPPORTED or jb is not None and jb.path_support(nb)[0] == SUPPORTED):
            try:
                # FP4 and INT8 controls use the round's own operands (FP4 data come from their own generator)
                nf, _ = (run_on(p, path, "same", xm, equivalent=nb) if path in LOWP and jb is None
                         else run_on(p, nb, "same", xm))
                table.append(AT.table_row("wider path", device, nb if nb != path else nb, 1, int(nf), None))
            except Exception:
                pass
        ent = KI.entry(cand["entry"]) if cand else None
        evidence = None
        if ent and ent.get("intermittent") and cand["entry"] == "KNOWN-1":
            E = operands(p)[2]
            a = np.asarray(orig[0], dtype=np.float64).reshape(E.shape)
            axis = 1 if int(p["m"]) == 1 else 0
            bad = (a != E) | ~np.isfinite(a)
            evidence = KI.reproduce_known1(p, np.nonzero(bad)[axis if a.ndim == 2 else axis + 1])
        if ent and cand["entry"] == "KNOWN-8" and jb is None:  # Reproduced on this device, or not matched
            evidence = KI.reproduce_tail_drop(torch, device, path, p["m"], p["k"], p["n"], p.get("layout_a", "contiguous"),
                                              p.get("layout_b", "contiguous"))
        cls, basis = AT.classify(device if jb is None else jb.platform, rs, cross, entry=ent, entry_evidence=evidence)
        f["result"] = {"class": cls, "basis": basis, "table": table, "inherited": False,
                       **({"entry": cand["entry"]} if cls == AT.KNOWN else {})}
        by_group.setdefault(f["group"], []).append((cls, basis, cand["entry"] if cls == AT.KNOWN else None))
        results.append({"round": f["round"], "kind": f["kind"], "precision_path": path, "exec_mode": xm,
                        "shape": [p["batch"], p["m"], p["k"], p["n"]], **f["result"]})
        emit({"event": "attribution", "round": f["round"], "precision": path, "class": cls})
    classes, paths = [], []
    for f in failed:
        if "result" not in f:
            cand = f.get("candidate")
            cls, basis = AT.inherited(by_group.get(f["group"], []), cand["entry"] if cand else None)
            f["result"] = {"class": cls, "basis": basis, "inherited": True, **({"entry": cand["entry"]} if cls == AT.KNOWN else {})}
        res = f["result"]
        classes.append(res["class"])
        paths.append(f["path"])
        if f["index"] is not None:
            summary["failures"][f["index"]]["attribution"] = {k: v for k, v in res.items() if k != "table"}
        if res["class"] == AT.KNOWN:
            cell = summary["cells"][f["cell"]]
            cell["failed"] -= 1
            cell["known_issue"] = cell.get("known_issue", 0) + 1
            summary["rounds_failed"] -= 1
            summary["rounds_known_issue"] += 1
            if f["index"] is not None:
                summary["failures"][f["index"]]["known_issue"] = res["entry"]
            grp = summary.setdefault("known_issues", {}).setdefault(res["entry"], {**KI.describe(res["entry"]), "count": 0})
            grp["count"] += 1
            grp.setdefault("first", {"round": f["round"], "kind": f["kind"], "precision_path": f["path"],
                                     "detail": (f.get("candidate") or {}).get("detail"), "basis": res["basis"]})
    summary["attribution"] = {"cases": results, "classes": {c: classes.count(c) for c in AT.CLASSES if c in classes},
                              "all_classes": classes, "all_paths": paths, "attributed": len(results),
                              "inherited": len(classes) - len(results),
                              "limits": {"per_group": AT.CAP_PER_GROUP, "total": AT.CAP_TOTAL, "repeats": AT.REPEATS,
                                         "cross_runs": AT.CROSS_RUNS}, "other_device": other_name}
    ev = AT.run_evidence(classes, paths)  # Device-level conclusion (per-failure classes unchanged)
    summary["attribution"]["device_level"] = {**AT.device_counts(classes, paths, ev), "run_evidence": ev}


def replay_random(meta: dict, arrays: dict) -> dict:
    """Regenerate a round from its recorded parameters and recheck the saved output.
    No GPU and no stored reference: the host answer is recomputed with int64."""
    p = meta["plan"]
    regenerated = plan(p["run_seed"], p["round"], p["kind"], p["precision_path"], p["profile"], p.get("generator", GENERATOR_V1),
                       p.get("limits"), p.get("lowp_shape_rule", 1))
    if "lowp_shape_rule" not in p:  # the earliest records: rule v1, key not recorded
        regenerated.pop("lowp_shape_rule", None)
    if regenerated != p:  # A record of an earlier compiled build (seed hashed with backslash-0 separators)
        legacy = plan(p["run_seed"], p["round"], p["kind"], p["precision_path"], p["profile"], p.get("generator", GENERATOR_V1),
                      p.get("limits"), p.get("lowp_shape_rule", 1), seed_sep=COMPILED_LEGACY_SEP)
        if "lowp_shape_rule" not in p:
            legacy.pop("lowp_shape_rule", None)
        if legacy != p:
            raise ValueError("Recorded round parameters do not match the generator; refusing to replay")
    A, B, E = operands(p)
    a_np, b_np = float_operands(p, A, B)
    if arrays["actual"].shape != E.shape:
        raise ValueError("Stored output shape differs from the regenerated round")
    out_bad, in_bad, witnesses = check_round(arrays["actual"], E, arrays["input_a_actual"], arrays["input_b_actual"], a_np, b_np)
    bad = out_bad + in_bad
    return {"schema": "computeproof.replay.v1", "channel": "random", "generator": GENERATOR, "round": p["round"],
            "kind": p["kind"], "precision_path": p["precision_path"],
            "arithmetic_verdict": "FAIL_NUMERICAL" if bad else "PASS_OBSERVED", "bad_values": bad,
            "output_bad_values": out_bad, "input_bad_values": in_bad, "bad_value_count_kind": "exact",
            "witnesses": witnesses[:32], "verification": "regenerated from seed; int64 host answer; no GPU"}

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""FP8 (E4M3) exact matrix multiply with richer data and scaling, for `soak` and `ops`.

Call (PyTorch's private entry point, CUDA compute capability >= 8.9; on the CPU an emulation through FP32 BLAS):

  out = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=..., use_fast_accum=fast)
  a: (M, K) float8_e4m3fn row-major; b: (K, N) float8_e4m3fn column-major (built as the rows of B^T, then .t())
  tensor-wise scales: 0-d float32; row-wise scales: sa (M, 1) and sb (1, N) float32 (PyTorch documents bf16 output for
  row-wise scaling on some releases: a library rejection is reported as such, with its text)

Exactness. Every operand value is an integer that E4M3 holds exactly (|v| <= 16, or a digit <= 15 times a power of two
<= 2^8). Scales are powers of two 2^e with e in [-3, 3], so E = (A @ B) * sa_i * sb_j is exact in float64 from the int64
product. The data bound keeps sum |a| |b| <= 2^S - 1 on every output, where S is the accumulator width that matters:
  signed_unit    +/-1 with at most 128 nonzeros per row of A (exact for any accumulator of >= 8 bits)
  rich_mantissa  integers in [-16, 16] on a number of active columns chosen so that sum |a| |b| < 2^S, S = min(measured
                 accumulator bits, 24) - 1
  zero_sum       a product P with |P| close to 2^S', S' = min(measured bits - 1, 15) (A1 positive, one sign per column
                 of B1, so the partial sums really reach it), plus digit columns that cancel it to a
                 small target T: R = T - P in base 16 (digits <= 15), each digit d_t * 16^t written as A = d_t * 2^a and
                 B = 2^b with a + b = 4t, a <= 4, b <= 8 (t <= 3), all exact in E4M3
The accumulator width is measured on the device (`measure_accumulation`); without a measurement only signed_unit data
run. Output float32 is compared exactly; bfloat16 output with the host answer rounded to 8 significant
bits (round to nearest even), as for FP4.

Block-wise scaling (1x128 / 128x128 blocks through torch.nn.functional.scaled_mm) is only evaluated here: a smoke call
reports whether the installed PyTorch and device accept it, and with what text (`blockwise_probe`). Its scale layout
is not established, so no exact block-wise cases are generated.
"""
from __future__ import annotations

import numpy as np

PATHS = ("fp8_e4m3", "fp8_e4m3_fast")
SCALE_MODES = ("tensor", "rowwise")
OUT_DTYPES = ("fp32", "bf16")
SCALE_EXP = (-3, 3)
V_RICH = 16
SIGNED_UNIT_ACTIVE = 128


def _round_bf16(x):
    from .fp4 import _round_bf16 as r
    return r(x)


def _active(k, cap, rng):
    if k <= cap:
        return np.arange(k)
    return np.sort(rng.choice(k, cap, replace=False))


def _active_mask(m, k, cap, rng):
    """Every row's active columns in one draw (a uniform subset of `cap` per row), instead of one
    full permutation per row; for m = 4096, k = 8192 that was most of the host time."""
    if k <= cap:
        return np.ones((m, k), bool)
    keys = rng.random_sample((m, k))
    idx = np.argpartition(keys, cap - 1, axis=1)[:, :cap]
    mask = np.zeros((m, k), bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return mask


def _exact_product(A, B):
    """A @ B for int64 operands whose sum of |products| stays far below 2^53: float64 BLAS, then exact rounding back
    (NumPy's int64 matmul does not use BLAS and was the other large part of the host time)."""
    return np.rint(A.astype(np.float64) @ B.astype(np.float64)).astype(np.int64)


def generate(p):
    """Operands (float32 values exact in E4M3), scales and the exact expected output for an FP8 plan `p`
    (m, k, n, kind, seed32, scale_mode, out_dtype, acc_bits)."""
    m, k, n = int(p["m"]), int(p["k"]), int(p["n"])
    kind = p.get("kind", "signed_unit")
    mode = p.get("scale_mode", "tensor")
    out = p.get("out_dtype", "fp32")
    acc = int(p.get("acc_bits") or 24)
    rng = np.random.RandomState(int(p.get("seed32", 0)) ^ 0xF8F8)
    gen = int(p.get("fp8_gen", 2))
    A = np.zeros((m, k), np.int64)
    B = np.zeros((k, n), np.int64)
    if kind == "signed_unit":
        if gen >= 3:  # at most 128 active columns per row, drawn as m x 128 positions (repeats only lower the count)
            if k <= SIGNED_UNIT_ACTIVE:
                A = (rng.randint(0, 2, (m, k)) * 2 - 1).astype(np.int64)
            else:
                cols = rng.randint(0, k, (m, SIGNED_UNIT_ACTIVE))
                A[np.arange(m)[:, None], cols] = rng.randint(0, 2, (m, SIGNED_UNIT_ACTIVE)) * 2 - 1
        else:  # generator 2, kept for replay
            for i in range(m):
                act = _active(k, SIGNED_UNIT_ACTIVE, rng)
                A[i, act] = rng.choice([-1, 1], len(act))
        B[:] = (rng.randint(0, 2, (k, n)) * 2 - 1) if gen >= 3 else rng.choice([-1, 1], (k, n))
    elif kind == "rich_mantissa":
        S = min(acc, 24) - 1
        L = max(1, min(k, (2 ** S - 1) // (V_RICH * V_RICH)))
        if gen >= 3:
            if L >= k:
                A = rng.randint(-V_RICH, V_RICH + 1, (m, k)).astype(np.int64)
            else:  # at most L active columns per row (repeats only lower the count, so the bound still holds)
                cols = rng.randint(0, k, (m, L))
                A[np.arange(m)[:, None], cols] = rng.randint(-V_RICH, V_RICH + 1, (m, L))
        else:
            for i in range(m):
                act = _active(k, L, rng)
                A[i, act] = rng.randint(-V_RICH, V_RICH + 1, len(act))
        B[:] = rng.randint(-V_RICH, V_RICH + 1, (k, n))
    elif kind == "zero_sum":
        S = max(4, min(acc - 1, 15))
        digits = 4                                             # base-16 digits t = 0..3 cover |R| < 2^16
        need = digits * n
        if k < need + 1:
            raise ValueError(f"FP8_ZERO_SUM_NEEDS_K_GREATER_THAN_{need}")
        perm = rng.permutation(k)
        digit_cols, free = perm[:need], perm[need:]
        L = max(1, min(len(free), (2 ** S - 1) // (V_RICH * V_RICH)))
        act = free[:L]
        # positive A1 and one sign per column of B1: |P| really reaches the bound (random signs would keep the partial
        # sums near sqrt(L) * V^2 and never stress the accumulator)
        A1 = rng.randint(V_RICH // 2, V_RICH + 1, (m, L)).astype(np.int64)
        B1 = rng.randint(V_RICH // 2, V_RICH + 1, (L, n)).astype(np.int64) * rng.choice([-1, 1], n)[None, :]
        T = rng.randint(-15, 16, (m, n)).astype(np.int64)
        P = _exact_product(A1, B1)
        R = T - P
        if np.abs(R).max(initial=0) >= 16 ** digits:
            raise AssertionError("FP8 zero-sum residual does not fit the digit columns")
        A[:, act] = A1
        B[act, :] = B1
        sign, mag = np.sign(R), np.abs(R)
        rebuilt = np.zeros_like(R)
        for t in range(digits):
            a_t = min(4 * t, 4)
            b_t = 4 * t - a_t
            cols = digit_cols[t * n:(t + 1) * n]
            d = (mag >> (4 * t)) & 15
            A[:, cols] = sign * d * (1 << a_t)
            B[cols, np.arange(n)] = 1 << b_t
            rebuilt += sign * d << (4 * t)
        if not np.array_equal(rebuilt, R) or not np.array_equal(_exact_product(A, B), T):
            raise AssertionError("FP8 zero-sum construction failed its own integer check")
    else:
        raise ValueError(f"unknown FP8 data kind {kind}")
    if np.abs(A).max(initial=0) > 448 or np.abs(B).max(initial=0) > 448:
        raise AssertionError("FP8 operand outside E4M3 range")
    lo, hi = SCALE_EXP
    if mode == "rowwise":
        ea = rng.randint(lo, hi + 1, m)
        eb = rng.randint(lo, hi + 1, n)
    elif mode == "tensor":
        ea = np.full(m, rng.randint(lo, hi + 1) if kind != "signed_unit" else 0)
        eb = np.full(n, rng.randint(lo, hi + 1) if kind != "signed_unit" else 0)
    else:
        raise ValueError(f"unknown FP8 scale mode {mode}")
    units = _exact_product(A, B)                               # exact: every |sum| is far below 2^53
    E = np.ldexp(units.astype(np.float64), ea[:, None] + eb[None, :])
    if out == "bf16":
        E = _round_bf16(E)
    return {"a": A.astype(np.float32), "bt": np.ascontiguousarray(B.T).astype(np.float32),
            "sa": np.exp2(ea).astype(np.float32), "sb": np.exp2(eb).astype(np.float32), "scale_mode": mode,
            "out_dtype": out, "expected": E, "a_values": A.astype(np.float64) * np.exp2(ea)[:, None],
            "b_values": B.astype(np.float64) * np.exp2(eb)[None, :], "units": units,
            # an upper bound on max_ij sum_l |a_il| |b_lj| (informational; the exact value needed a second full product)
            "sum_abs_max": float(np.abs(A).sum(axis=1).max(initial=0) * (np.abs(B).max(initial=0))), "kind": kind}


def device_inputs(gen):
    return gen["a"], gen["bt"], gen["sa"], gen["sb"]


def torch_call(torch, device, a, bt, sa, sb, scale_mode="tensor", out_dtype="fp32", fast=False):
    """The FP8 product on `device`; exceptions of torch._scaled_mm itself become fp4.LibraryError (stage 'call')."""
    from .fp4 import LibraryError, StageError
    try:
        f8 = torch.float8_e4m3fn
        ta = a if isinstance(a, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a))
        tb = bt if isinstance(bt, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(bt))
        A8 = ta.to(device).to(f8).contiguous()                 # row-major (M, K)
        B8 = tb.to(device).to(f8).contiguous().t()             # column-major (K, N)
        def scale(x, shape):
            t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(np.asarray(x, np.float32)))
            t = t.to(device=device, dtype=torch.float32)
            return t.reshape(shape).contiguous() if shape is not None else t.reshape(-1)[0].clone()
        if scale_mode == "rowwise":
            SA, SB = scale(sa, (-1, 1)), scale(sb, (1, -1))
        else:
            SA, SB = scale(sa, None), scale(sb, None)
        out = {"fp32": torch.float32, "bf16": torch.bfloat16}[out_dtype]
    except Exception as exc:
        raise StageError("prepare", exc) from exc
    try:
        c = torch._scaled_mm(A8, B8, scale_a=SA, scale_b=SB, out_dtype=out, use_fast_accum=bool(fast))
        if isinstance(c, tuple):  # older releases returned (out, amax)
            c = c[0]
    except Exception as exc:
        raise LibraryError(exc) from exc
    return c


def torch_execute(torch, device, gen, path="fp8_e4m3", repeats=1):
    from .fp4 import LibraryError, StageError
    outs = []
    for _ in range(max(1, int(repeats))):
        c = torch_call(torch, device, gen["a"], gen["bt"], gen["sa"], gen["sb"], gen["scale_mode"], gen["out_dtype"],
                       fast=path.endswith("fast"))
        if str(device).startswith("cuda"):
            try:
                torch.cuda.synchronize(device)
            except Exception as exc:
                raise LibraryError(exc) from exc
        try:
            outs.append(c.to("cpu").to(torch.float64).numpy())
        except Exception as exc:
            raise StageError("readback", exc) from exc
    return outs


def torch_readback(torch, device, gen):
    """The operand values as the device holds them (E4M3 round trip, unscaled) times the scales: exact for these data."""
    f8 = torch.float8_e4m3fn
    a = torch.from_numpy(gen["a"]).to(device).to(f8).to(torch.float32).cpu().numpy().astype(np.float64)
    bt = torch.from_numpy(gen["bt"]).to(device).to(f8).to(torch.float32).cpu().numpy().astype(np.float64)
    sa = np.asarray(gen["sa"], np.float64)
    sb = np.asarray(gen["sb"], np.float64)
    return a * sa[:, None], bt.T * sb[None, :]


def simulate(a, bt, sa, sb, scale_mode="tensor", out_dtype="fp32", acc_bits=None):
    """Host model of the call: exact products; with `acc_bits`, every partial sum (sequential order) rounded to that many
    significant bits (a narrow fast accumulator); then the scales and the output rounding."""
    A = np.asarray(a, np.float64)
    B = np.asarray(bt, np.float64).T
    if acc_bits is None:
        acc = A @ B
    else:
        from .platform_probe import round_bits
        acc = np.zeros((A.shape[0], B.shape[1]))
        for j in range(A.shape[1]):
            acc = round_bits(acc + np.outer(A[:, j], B[j]), acc_bits)
    sa = np.asarray(sa, np.float64).reshape(-1)
    sb = np.asarray(sb, np.float64).reshape(-1)
    out = acc * (sa[:, None] if scale_mode == "rowwise" else sa[0]) * (sb[None, :] if scale_mode == "rowwise" else sb[0])
    if out_dtype == "bf16":
        out = _round_bf16(out)
    return out


# ------------------------------------------------------------------ accumulation width, measured on the device
def accumulation_inputs(L, k_pad=16):
    """One output row: T terms of +2^p, one +1, T terms of -2^p with T * 2^p = 2^L (p = min(16, L), each term 2^(p/2) *
    2^(p/2) or 2^8 * 2^(p-8)); the exact answer is 1, kept only by an accumulator of more than L bits."""
    p = min(16, L)
    T = 2 ** (L - p)
    k = 2 * T + 1
    k = -(-k // k_pad) * k_pad
    ha = min(8, p)
    hb = p - ha
    a = np.zeros((16, k), np.float32)
    b = np.zeros((k, 16), np.float32)
    a[0, :T] = 2.0 ** ha
    a[0, T] = 1.0
    a[0, T + 1:2 * T + 1] = -(2.0 ** ha)
    b[:2 * T + 1, 0] = 2.0 ** hb
    b[T, 0] = 1.0
    return a, np.ascontiguousarray(b.T), 1.0


def measure_accumulation(call, lo=4, hi=24):
    """Largest L in [lo, hi] for which 2^L + 1 - 2^L stays exact; returns (bits, rows) with bits = L + 1 (a lower bound
    under the order the device sums in), or (None, rows) when even L = lo fails. `call(a, bt) -> (M, N) float64`."""
    rows, best = [], None
    for L in range(lo, hi + 1):
        a, bt, want = accumulation_inputs(L)
        got = float(np.asarray(call(a, bt))[0, 0])
        ok = got == want
        rows.append({"L": L, "k": int(a.shape[1]), "got": got, "exact": ok})
        if ok:
            best = L
        else:
            break
    return (None if best is None else best + 1), rows


def blockwise_probe(torch, device):
    """Evaluation only: does torch.nn.functional.scaled_mm accept FP8 block-wise scaling (1x128 x 128x128) here?
    Returns {"state": SUPPORTED/REJECTED/UNAVAILABLE, "text": ...}. No exact block-wise case is generated."""
    F = torch.nn.functional
    if not hasattr(F, "scaled_mm") or not hasattr(F, "ScalingType"):
        return {"state": "UNAVAILABLE", "text": "torch.nn.functional.scaled_mm or ScalingType missing in this PyTorch"}
    ST = F.ScalingType
    if not (hasattr(ST, "BlockWise1x128") and hasattr(ST, "BlockWise128x128")):
        return {"state": "UNAVAILABLE", "text": "ScalingType has no BlockWise1x128 / BlockWise128x128 in this PyTorch"}
    try:
        m = k = n = 256
        a = torch.ones((m, k), device=device).to(torch.float8_e4m3fn)
        b = torch.ones((n, k), device=device).to(torch.float8_e4m3fn).t()
        sa = torch.ones((m, k // 128), dtype=torch.float32, device=device)
        sb = torch.ones((k // 128, n // 128), dtype=torch.float32, device=device)
        c = F.scaled_mm(a, b, sa, ST.BlockWise1x128, sb, ST.BlockWise128x128, output_dtype=torch.bfloat16)
        got = float(c.float().cpu()[0, 0])
        return {"state": "SUPPORTED", "text": f"smoke call returned {got} (expected {k}); semantics not measured yet"}
    except Exception as exc:
        return {"state": "REJECTED", "text": " ".join(f"{type(exc).__name__}: {exc}".split())[:500]}

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Known software-stack issues: recognise a failure that matches an entry of docs/KNOWN_SOFTWARE_STACK_ISSUES.md.

The rule is conservative. A failure is classified as KNOWN_SOFTWARE_STACK_ISSUE only when EVERY condition of one
registered entry holds; anything else stays a result error. This is not a waiver list:
- the environment must match: backend, device, operating system, math library and the measured version range;
- the operator, precision path and shape must match the measured trigger;
- every wrong value must have the registered form, at the registered positions;
- the inputs read back must be correct.
Each entry has tests showing that a similar failure outside its conditions is not classified (tests/test_fp4_inputs_and_run_profiles.py).

The numbers are still wrong: the user's computation on this stack is affected, so a run with known issues does not
exit 0 (exit code 3, see REPORT_FORMAT). A hardware fault cannot hide here: none of the entries applies to an NVIDIA GPU.
"""
from __future__ import annotations

import platform as _platform
import re

import numpy as np

KNOWN = "KNOWN_SOFTWARE_STACK_ISSUE"

ENTRIES = {
    "KNOWN-1": {
        "section": "docs/KNOWN_SOFTWARE_STACK_ISSUES.md §1",
        "title": "Apple Accelerate single-precision sgemv/sgemm with beta = 0 reads the output buffer",
        "summary": "Apple Accelerate computes 0 × the old output for the trailing rows when beta = 0, so a NaN left in freed "
                   "memory comes back as NaN (FP32 and the CPU FP8 path, which computes through FP32 BLAS).",
        "versions": "macOS 26.0 with PyTorch 2.12.1 (BLAS_INFO=accelerate); not reproduced on macOS 27.2.1",
        "intermittent": True,
        "mechanism": "whether it shows depends on what the freed output buffer held: only a stale NaN or Inf survives 0 × x",
        "deterministic_reproduction": "call Accelerate sgemm_(N, N, M=L, n=1, k) directly with NaN written into C and beta = 0; "
                                      "the trailing L mod 512 rows come back NaN every time (reproduce_known1)",
        "cross": "other_device_right",
        # the CPU FP8 path computes through FP32 BLAS (measured, §1); MPS has no FP8, so its control is the FP32 path there
        "cross_equivalent": {"fp8_e4m3": "fp32", "fp8_e4m3_fast": "fp32"},
        "remedy": "a software-stack problem of macOS Accelerate, not of the GPU; results on the Apple GPU (mps) are not "
                  "affected. Not worked around by Aritheia.",
    },
    "KNOWN-7a": {
        "section": "docs/KNOWN_SOFTWARE_STACK_ISSUES.md §7a",
        "title": "MLX integer floor division rounds toward zero",
        "summary": "mx.floor_divide on int32/int64 returns the truncated quotient when the operands have opposite signs "
                   "and do not divide evenly (-7 // 2 = -3).",
        "versions": "MLX 0.31.2; fixed in MLX 0.32.5",
        "intermittent": False,
        "mechanism": "deterministic: the same inputs give the same truncated quotient on every run",
        "deterministic_reproduction": "mx.floor_divide(mx.array([-7]), mx.array([2])) returns -3",
        "cross": "both_devices_identical",
        "remedy": "upgrade MLX to 0.32.5 or later",
    },
}

# ------------------------------------------------------------------ precision below declared (platform measurement rows)
PLATFORM_ENTRIES = {
    "KNOWN-7c": {
        "section": "docs/KNOWN_SOFTWARE_STACK_ISSUES.md §7c",
        "title": "MLX on the CPU device: BF16/FP16 matrix multiply accumulates at half precision (Apple Accelerate BNNS)",
        "summary": "BNNS keeps the running sum between contraction segments in the half format; the result is computed less "
                   "precisely than an FP32-accumulated product, and no setting changes it.",
        "versions": "MLX 0.31.2 and 0.32.5 (macOS)",
        "remedy": "run half-precision matrix products on the MLX GPU device (it accumulates at FP32 width), or in FP32 on the CPU",
        "intermittent": False,
    },
    "KNOWN-7d": {
        "section": "docs/KNOWN_SOFTWARE_STACK_ISSUES.md §7d",
        "title": "MLX on the CPU device: float64 convolution computes in float32",
        "summary": "conv1d/conv2d/conv_general with float64 inputs return float64 arrays computed with float32 multiplies "
                   "(cblas_sgemm); the results are labelled float64 but have single precision, and no setting changes it.",
        "versions": "MLX 0.31.2 and 0.32.5 (macOS)",
        "remedy": "do not rely on float64 convolution on the MLX CPU device; compute it elsewhere (e.g. NumPy/SciPy or PyTorch CPU)",
        "intermittent": False,
    },
}
DECLARED_BITS = {"fp64": 53, "fp32": 24, "tf32": 11, "fp16": 11, "bf16": 8}
# The same two entries at case level (ops matmul_cancellation / conv2d_wide_fp64 expose them as result errors)
ENTRIES["KNOWN-7c"] = {**PLATFORM_ENTRIES["KNOWN-7c"], "intermittent": False,
                       "mechanism": "deterministic: the same inputs give the same lost contribution on every run",
                       "deterministic_reproduction": "ops matmul_cancellation on the MLX CPU device (+L, +1, -L give 0)",
                       "cross": "other_device_right"}
ENTRIES["KNOWN-7d"] = {**PLATFORM_ENTRIES["KNOWN-7d"], "intermittent": False,
                       "mechanism": "deterministic: float32 multiplies (cblas_sgemm) on every run",
                       "deterministic_reproduction": "ops conv2d_wide_fp64 on the MLX CPU device",
                       # the MLX GPU has no float64, so there is no second MLX device to run it on
                       "cross": "unavailable_on_other_device"}


def below_declared(row, backend_name, device):
    """What in a platform measurement row is below the declared precision and cannot be changed by a setting.
    [] when nothing. A narrower multiply on fp32/tf32 under PyTorch (TF32, matmul precision) or under JAX (its default
    matmul precision) is a precision setting and is reported as such elsewhere, not here; CUDA BF16/FP16 split-K at half
    width is the reduced-precision-reduction setting unless it stays narrow with the setting off."""
    out = []
    decl, bits = row.get("declared"), row.get("multiply_bits")
    want = DECLARED_BITS.get(decl)
    if want and bits is not None and bits < want and not row.get("attention"):
        switchable = backend_name == "jax" or (backend_name == "torch" and decl in ("fp32", "tf32"))
        if not switchable:
            out.append(f"declared {decl}, multiplies keep only {bits} bits; no setting changes it")
    acc = row.get("accumulation_bits")
    if row.get("kind") == "matmul" and decl in ("bf16", "fp16") and acc is not None and acc < 24 and backend_name != "jax":
        off = row.get("accumulation_bits_reduced_reduction_off")
        cuda = str(device).startswith("cuda")
        if not cuda or (off is not None and off < 24):
            narrow = [f"{r.get('shape')}" for r in row.get("accumulation_by_shape", []) if r.get("bits") is not None and r["bits"] < 24]
            out.append(f"{decl} matrix product accumulates at {acc} bits (narrower than FP32)" +
                       (f" on {', '.join(narrow[:4])}" if narrow else "") + "; no setting changes it")
    return out


def match_platform_row(row, backend_name, device, env=None):
    """The registered entry for a below-declared platform row, or None (then it needs attention). All conditions:
    KNOWN-7c: MLX, CPU device, macOS arm64, MLX 0.31.2 or 0.32.5, matmul bf16/fp16 accumulating below 24 bits;
    KNOWN-7d: MLX, CPU device, macOS arm64, MLX 0.31.2 or 0.32.5, conv2d fp64 multiplying with 24 bits.
    The measurement itself is repeated (3 repeats x 3 scalings) and must be stable."""
    env = env or environment()
    if backend_name != "mlx" or str(device) not in ("cpu", "mlx:cpu") or env.get("system") != "Darwin" or env.get("machine") != "arm64":
        return None
    if env.get("mlx") not in ("0.31.2", "0.32.5") or not (row.get("operand_check") or {}).get("stable", True):
        return None
    if row.get("kind") == "matmul" and row.get("declared") in ("bf16", "fp16") and (row.get("accumulation_bits") or 99) < 24:
        return "KNOWN-7c"
    if row.get("kind") == "conv" and row.get("declared") == "fp64" and row.get("multiply_bits") == 24:
        return "KNOWN-7d"
    return None


def describe_platform(entry_id, detail=""):
    e = PLATFORM_ENTRIES[entry_id]
    return {"entry": entry_id, "section": e["section"], "title": e["title"], "summary": e["summary"], "versions": e["versions"],
            "remedy": e["remedy"], "intermittent": False, **({"detail": detail} if detail else {})}


def classify_platform(rows, backend_name, device, recorded_only=()):
    """Annotate below-declared rows in place: row['precision_below_declared'] (texts), and either row['known_issue'] (a
    registered entry) or row['attention'] (unregistered: needs attention, exit code 1). A row in `recorded_only` (ids of
    convolution rows whose algorithm the library selects) gets a registered entry if one matches and is otherwise left
    as recorded, not judged. Returns (n_known, n_attention)."""
    n_known = n_att = 0
    for row in rows:
        if "error" in row:
            continue
        texts = below_declared(row, backend_name, device)
        if not texts:
            continue
        hit = match_platform_row(row, backend_name, device)
        if not hit and id(row) in recorded_only:
            continue
        row["precision_below_declared"] = texts
        if hit:
            row["known_issue"] = describe_platform(hit, "; ".join(texts))
            row["conclusion"] = (f"PRECISION BELOW DECLARED ({hit}, a known software-stack issue): " + "; ".join(texts) +
                                 ". The results are labelled with the declared type but are less precise.")
            n_known += 1
        else:
            row.setdefault("attention", []).append("precision below declared: " + "; ".join(texts))
            row["conclusion"] = ("PRECISION BELOW DECLARED (not registered; needs attention): " + "; ".join(texts) +
                                 ". The results are labelled with the declared type but are less precise.")
            n_att += 1
    return n_known, n_att


def precision_headline(rows):
    """First-line text for platform rows below the declared precision."""
    known = [r for r in rows if r.get("entry")]
    att = [r for r in rows if not r.get("entry")]
    paths = sorted({r["path"] for r in rows})
    parts = ([f"{len(known)} row(s) a known software-stack issue"] if known else []) + \
            ([f"{len(att)} row(s) not registered, needs attention"] if att else [])
    return (f"PRECISION BELOW DECLARED on {len(paths)} path(s): {', '.join(paths)} ({'; '.join(parts)}). "
            "Results there are labelled with the declared type but are less precise.")


# ------------------------------------------------------------------ environment facts (overridable in tests)
_ENV_CACHE: dict = {}


def environment(torch=None):
    """The facts the entries depend on. Cached; tests replace it with set_environment()."""
    if "env" not in _ENV_CACHE:
        env = {"system": _platform.system(), "machine": _platform.machine(), "macos": _platform.mac_ver()[0] or None,
               "torch": None, "blas": None, "mlx": None}
        try:
            import torch as _t  # noqa: F811
            env["torch"] = _t.__version__.split("+")[0]
            m = re.search(r"BLAS_INFO=(\w+)", _t.__config__.show())
            env["blas"] = m.group(1) if m else None
        except Exception:
            pass
        try:
            import mlx.core as mx
            env["mlx"] = mx.__version__
        except Exception:
            pass
        _ENV_CACHE["env"] = env
    return _ENV_CACHE["env"]


def set_environment(env):
    """Tests only: pin the environment facts (None restores detection)."""
    _ENV_CACHE.clear()
    if env is not None:
        _ENV_CACHE["env"] = dict(env)


def describe(entry_id, detail=""):
    e = ENTRIES[entry_id]
    return {"entry": entry_id, "section": e["section"], "title": e["title"], "summary": e["summary"],
            "versions": e["versions"], "remedy": e["remedy"], "intermittent": e["intermittent"],
            **({"detail": detail} if detail else {})}


def entry(entry_id):
    """The registered entry with its id, for attribution.classify."""
    return {**ENTRIES[entry_id], "id": entry_id}


def reproduce_known1(plan, wrong_positions):
    """KNOWN-1's deterministic reproduction on this machine: the BLAS call PyTorch makes for this shape, made directly into
    Accelerate with NaN in the output buffer. ok when it gives wrong rows and every wrong position of the failure is
    one of them. On a machine without the defect (or without Accelerate) it is not ok, and nothing is classified."""
    import ctypes
    m, k, n = int(plan["m"]), int(plan["k"]), int(plan["n"])
    L = n if m == 1 else m
    try:
        acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    except OSError as exc:
        return {"ok": False, "detail": f"Accelerate not loadable ({exc})"}
    I, F = ctypes.c_int, ctypes.c_float
    P = ctypes.POINTER(F)
    rng = np.random.default_rng(0)
    A = np.asfortranarray(rng.integers(-1, 2, (L, k)).astype(np.float32))
    B = np.asfortranarray(rng.integers(-1, 2, (k, 1)).astype(np.float32))
    C = np.asfortranarray(np.full((L, 1), np.nan, np.float32))
    acc.sgemm_(ctypes.c_char_p(b"N"), ctypes.c_char_p(b"N"), ctypes.byref(I(L)), ctypes.byref(I(1)), ctypes.byref(I(k)),
               ctypes.byref(F(1.0)), A.ctypes.data_as(P), ctypes.byref(I(L)), B.ctypes.data_as(P), ctypes.byref(I(k)),
               ctypes.byref(F(0.0)), C.ctypes.data_as(P), ctypes.byref(I(L)))
    rows = set(np.flatnonzero((C[:, 0] != (A.astype(np.float64) @ B.astype(np.float64))[:, 0])).tolist())
    want = set(int(x) for x in wrong_positions)
    ok = bool(rows) and want <= rows
    return {"ok": ok, "detail": f"sgemm_(N, N, {L}, 1, {k}) with NaN in C, beta = 0: wrong rows "
                                + (f"{min(rows)}..{max(rows)} ({len(rows)})" if rows else "none")
                                + ("" if ok else "; the failure's positions are not all among them" if rows else "")}


# ------------------------------------------------------------------ KNOWN-1: soak rounds on the PyTorch CPU
_K1_PATHS = {"fp32": ("n1_layout_a", "transposed", "m1_layout_b", "contiguous"),
             "fp8_e4m3": ("n1_layout_a", None, "m1_layout_b", "transposed"),
             "fp8_e4m3_fast": ("n1_layout_a", None, "m1_layout_b", "transposed")}


def _k1_env_ok(env):
    return (env.get("system") == "Darwin" and env.get("machine") == "arm64" and str(env.get("macos") or "").split(".")[0] == "26"
            and env.get("blas") == "accelerate" and str(env.get("torch") or "").startswith("2.12."))


def match_soak(plan, path, device, outputs, expected, in_bad, backend_name="torch", env=None, inputs=None):
    """(entry_id, detail) when a failed soak round matches a registered entry, else None.

    KNOWN-1, all of:
    - PyTorch on the CPU, macOS 26 on arm64, BLAS_INFO=accelerate, PyTorch 2.12;
    - precision path fp32, fp8_e4m3 or fp8_e4m3_fast;
    - a single (batch 1) matrix-vector product: m = 1, or n = 1, with the operand layout measured to fail for that path
      (fp32: n = 1 with A transposed, m = 1 with B contiguous; FP8: m = 1 with B transposed; FP8 with n = 1 was never
      seen and is not matched);
    - the vector length L (n when m = 1, m when n = 1) is above 512 with L mod 512 in 1..63, and k >= 256;
    - the inputs read back correctly;
    - every wrong output, in every repeat, is NaN or ±Inf and lies in the trailing L mod 512 positions.
    Batched matrix-vector failures (batch > 1) are not matched: their trigger does not follow this rule (§1).
    """
    env = env or environment()
    if backend_name == "torch" and str(device).startswith("cuda") and inputs is not None and not in_bad:  # KNOWN-8
        return match_tail_drop(path, device, plan["m"], plan["k"], plan["n"], inputs[0], inputs[1], outputs)
    if backend_name != "torch" or not str(device).startswith("cpu") or path not in _K1_PATHS or not _k1_env_ok(env):
        return None
    if in_bad or int(plan.get("batch", 1)) != 1:
        return None
    m, k, n = int(plan["m"]), int(plan["k"]), int(plan["n"])
    rule = _K1_PATHS[path]
    if n == 1 and m > 1:
        if rule[1] is None or plan.get("layout_a") != rule[1]:
            return None
        L, axis = m, 0
    elif m == 1 and n > 1:
        if plan.get("layout_b") != rule[3]:
            return None
        L, axis = n, 1
    else:
        return None
    if not (L > 512 and 1 <= L % 512 <= 63 and k >= 256):
        return None
    tail = (L // 512) * 512
    want = np.asarray(expected, dtype=np.float64)
    any_bad = False
    for out in outputs:
        a = np.asarray(out, dtype=np.float64)
        a = a.reshape(want.shape)
        bad = (a != want) | ~np.isfinite(a)
        if not bad.any():
            continue
        any_bad = True
        if np.isfinite(a[bad]).any():  # a finite wrong value is not this defect
            return None
        idx = np.nonzero(bad)[axis if a.ndim == 2 else axis + 1]
        if idx.min() < tail:
            return None
    if not any_bad:
        return None
    return "KNOWN-1", f"{path} {m}x{k} @ {k}x{n}: NaN/Inf only in positions {tail}..{L - 1} (L mod 512 = {L % 512}, k = {k})"


# ------------------------------------------------------------------ KNOWN-7a: ops cases on MLX
_K7A_CASES = {("int32_arith", "floor_divide"), ("int64_arith", "div")}


def _mlx_cpu_env(env, device):
    return (str(device) in ("cpu", "mlx:cpu") and env.get("system") == "Darwin" and env.get("machine") == "arm64"
            and env.get("mlx") in ("0.31.2", "0.32.5"))


def match_ops(op_name, params, backend_name, inputs, outputs, expected, env=None, device=None):
    """(entry_id, detail) when a RESULT_ERROR ops case matches a registered entry, else None.

    KNOWN-7a, all of:
    - the MLX backend, MLX version 0.31.2 (the measured affected version);
    - int32_arith floor_divide or int64_arith div;
    - one output, integer, same shape as the answer;
    - every wrong element equals the truncated quotient, and its operands have opposite signs and do not divide evenly
      (so the floor and the truncated quotient differ by exactly 1); every other element is correct.
    """
    env = env or environment()
    if (backend_name == "torch" and op_name in ("matmul", "matmul_coverage") and str(device).startswith("cuda") and len(inputs) == 2
            and params.get("dtype") in _K8_PATHS):  # KNOWN-8
        return match_tail_drop(params["dtype"], device, np.asarray(inputs[0]).shape[-2], np.asarray(inputs[0]).shape[-1],
                               np.asarray(inputs[1]).shape[-1], inputs[0], inputs[1], outputs)
    if op_name in K9_OPS and k9_device_ok(backend_name, device):  # KNOWN-9
        return match_complex_trig(params, inputs, outputs, expected)
    if backend_name == "mlx" and op_name in ("matmul_cancellation", "conv2d_wide_fp64") and _mlx_cpu_env(env, device):
        return _match_7cd(op_name, params, outputs, expected)
    if backend_name != "mlx" or env.get("mlx") != "0.31.2" or (op_name, params.get("which")) not in _K7A_CASES:
        return None
    if len(outputs) != 1 or len(expected) != 1 or len(inputs) != 2:
        return None
    got = np.asarray(outputs[0])
    want = np.asarray(expected[0])
    a, d = (np.asarray(x).astype(np.int64) for x in inputs)
    if got.shape != want.shape or not np.issubdtype(got.dtype, np.integer) or a.shape != want.shape or d.shape != want.shape:
        return None
    bad = got.astype(np.int64) != want.astype(np.int64)
    if not bad.any():
        return None
    ab, db, gb = a[bad], d[bad], got.astype(np.int64)[bad]
    # exact truncated quotient in Python integers (no float rounding)
    trunc = np.array([abs(int(x)) // abs(int(y)) * (1 if (x < 0) == (y < 0) else -1) for x, y in zip(ab, db)], dtype=np.int64)
    opposite = (ab < 0) != (db < 0)
    uneven = np.array([int(x) % int(y) != 0 for x, y in zip(ab, db)])
    if not (np.array_equal(gb, trunc) and opposite.all() and uneven.all()):
        return None
    return "KNOWN-7a", f"{int(bad.sum())} of {bad.size} quotients truncated toward zero (operands of opposite sign)"


def _match_7cd(op_name, params, outputs, expected):
    """KNOWN-7c: matmul_cancellation bf16/fp16, every wrong element is 0 where the answer is +-1 (the +-1 was lost to a
    half-width running sum). KNOWN-7d: conv2d_wide_fp64, every output is a float32 value (24-bit significand) and at
    least one differs from the exact answer, which needs more bits."""
    if len(outputs) != 1 or len(expected) != 1:
        return None
    got = np.asarray(outputs[0], dtype=np.float64)
    want = np.asarray(expected[0], dtype=np.float64)
    if got.shape != want.shape or not np.isfinite(got).all():
        return None
    bad = got != want
    if not bad.any():
        return None
    if op_name == "matmul_cancellation":
        if params.get("dtype") not in ("bf16", "fp16"):
            return None
        if not (np.all(got[bad] == 0) and np.all(np.abs(want[bad]) == 1)):
            return None
        return "KNOWN-7c", f"{int(bad.sum())} of {bad.size} outputs are 0 instead of +-1 ({params.get('dtype')}, k = {params.get('k')})"
    if params.get("dtype") != "fp64":
        return None
    if not np.array_equal(got.astype(np.float32).astype(np.float64), got):
        return None
    return "KNOWN-7d", f"{int(bad.sum())} of {bad.size} outputs wrong; every output is a float32 value although float64 was declared"


# ------------------------------------------------------------------ KNOWN-7e: a crash, checked in a separate process
ENTRIES["KNOWN-7e"] = {
    "section": "docs/KNOWN_SOFTWARE_STACK_ISSUES.md §7e",
    "title": "MLX on the CPU device: some BF16 matrix products end the process abnormally",
    "summary": "process terminated abnormally; case skipped. The case is consistent with this entry's category (MLX, CPU "
               "device, BF16 matrix product); the trigger is not described here until it is fixed.",
    "versions": "MLX 0.31.2 and 0.32.5 (macOS); other versions are checked at run time",
    "intermittent": False,
    "mechanism": "the process ends abnormally during the product",
    "deterministic_reproduction": "the same case, with the same inputs, in a separate Python process (isolated.py)",
    "cross": "not_applicable_crash",
    "remedy": "run on the MLX GPU device",
}
# ------------------------------------------------------------------ KNOWN-8: cuBLAS split-K, CUB-6580689
# A published cuBLAS defect (NVIDIA cuBLAS release notes, CUB-6580689; PyTorch issue #203481; arXiv:2609.11356, appendix):
# with split-K, a BF16/FP16 product leaves out one to eight terms at the end of the contraction; a fixed cuBLAS under the
# same PyTorch is right. Attributed by the features the defect's records give, never by a list of K values or shapes: an
# affected cuBLAS version and compute capability, a BF16/FP16 path, the output signature (every repeat equals, bitwise,
# the product without its last j terms), the CPU right, and a deterministic reproduction on this device with the failing
# case's own shape and layouts; otherwise a result error.
ENTRIES["KNOWN-8"] = {
    "section": "docs/KNOWN_SOFTWARE_STACK_ISSUES.md §8",
    "title": "cuBLAS split-K defect (NVIDIA CUB-6580689): BF16/FP16 matrix products lose terms at the end of the contraction for some K",
    "summary": "cublasLtMatmul may return wrong results with split-K when the split count does not divide K and the integer "
               "quotient is a multiple of the stage size (algorithm configuration 66; compute capability 9.0, 10.x, 11.x): one "
               "to eight terms at the end of the contraction are left out. A published library defect, not a fault of the card.",
    "versions": "introduced in cuBLAS 12.6.3; resolved in 12.9.3, 13.1.2, 13.4.3 and 13.6.3 (NVIDIA release notes) and in 13.8.0 "
                "(13.7.0.27 still affected; PyTorch issue #203481)",
    "intermittent": False,
    "requires_reproduction": True,
    "mechanism": "deterministic: the same inputs give the same wrong result on every run",
    "deterministic_reproduction": "the same product on this device with only the last contraction column of A and row of B "
                                  "nonzero (reproduce_tail_drop)",
    "cross": "other_device_right",
    "remedy": "upgrade cuBLAS to a resolved version (nvidia-cublas 13.1.2, 13.4.3, 13.6.3, or 13.8.0.4 and later; the "
              "PyTorch cu130 and cu132 wheels up to 2.15.0 bundle 13.1.1.3 and 13.4.1.3, before the fix; PyTorch merged the "
              "upgrade on 2026-11-11 for 2.16.0). Making the operand contiguous does not avoid it on every shape",
}
_K8_PATHS = ("bf16", "fp16")
K8_MAX_LOST = 8
_K8_REPRO: dict = {}


def _k8_device_ok(device):
    """An affected compute capability and cuBLAS version (capabilities.cub6580689_affected is True)."""
    if not str(device).startswith("cuda"):
        return False
    try:
        import torch
        from .capabilities import cub6580689_affected, cublas_version, cublas_package_version
        d = torch.device(str(device))
        cc = tuple(torch.cuda.get_device_capability(d.index or 0))
        return bool(cub6580689_affected(cublas_version(torch) or cublas_package_version(), cc))
    except Exception:
        return False


def _round_to(x, path):
    """float64 -> the path's format (round to nearest even) -> float64; BF16 without ml_dtypes (bit arithmetic)."""
    f = np.asarray(x, np.float64).astype(np.float32)
    if path == "fp16":
        return f.astype(np.float16).astype(np.float64)
    u = f.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).astype(np.float64)


def match_tail_drop(path, device, m, k, n, A, B, outputs):
    """KNOWN-8 static conditions and output signature: every repeat equals, bitwise, the product without its last j
    contraction terms (one j in 1..K8_MAX_LOST), rounded to the path's format, and differs from the full product. Neither
    K nor the layout is a condition: the deterministic reproduction (reproduce_tail_drop) runs with the case's own shape
    and layouts."""
    if path not in _K8_PATHS or not _k8_device_ok(device):
        return None
    A = np.asarray(A, np.float64).reshape(-1, int(m), int(k))
    B = np.asarray(B, np.float64).reshape(-1, int(k), int(n))
    full = _round_to(A @ B, path)
    for r in range(1, min(K8_MAX_LOST, int(k) - 1) + 1):  # One to eight terms are lost (PyTorch issue #203481)
        drop = _round_to(A[:, :, :int(k) - r] @ B[:, :int(k) - r, :], path)
        if np.array_equal(drop, full):
            continue
        if all(np.array_equal(np.asarray(o, np.float64).reshape(drop.shape), drop) for o in outputs):
            return "KNOWN-8", (f"{path} {m}x{k}x{n}: equals the product without its last {r} contraction term(s) "
                               "(CUB-6580689 signature)")
    return None


def reproduce_tail_drop(torch, device, path, m, k, n, layout_a="contiguous", layout_b="contiguous"):
    """KNOWN-8's deterministic reproduction on this device: A with only its last column, B with only its last row equal
    to 1, so the right answer is all ones; reproduced when the device returns all zeros, bitwise the same, twice."""
    key = (str(device), path, int(m), int(k), int(n), layout_a, layout_b)
    if key in _K8_REPRO:
        return _K8_REPRO[key]
    try:
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16}[path]
        a = torch.zeros(int(m), int(k), dtype=dt, device=device)
        a[:, -1] = 1
        b = torch.zeros(int(k), int(n), dtype=dt, device=device)
        b[-1, :] = 1
        if layout_a == "transposed":
            a = a.t().contiguous().t()
        if layout_b == "transposed":
            b = b.t().contiguous().t()
        outs = [(a @ b).float().cpu().numpy() for _ in range(2)]
        torch.cuda.synchronize(device)
        ok = all((o == 0).all() for o in outs)
        res = {"ok": bool(ok), "detail": ("reproduced on this device: the product came back all zeros (answer: all ones)"
                                          if ok else "not reproduced on this device: the reproduction case was right")}
    except Exception as exc:
        res = {"ok": False, "detail": f"the reproduction could not run: {type(exc).__name__}: {str(exc)[:120]}"}
    _K8_REPRO[key] = res
    return res


# KNOWN-7e has no built-in condition or reproduction here. Every case of the MLX backend is first run in a
# supervised separate process with its own inputs (isolated.py, general process isolation); a case that ends that
# process abnormally is skipped.


# ------------------------------------------------------------------ KNOWN-9: XLA:TPU complex tan/tanh
# Published in arXiv:2611.00624 (Listing 1, bug1_complex_trig): complex64 tan returns NaN for |Im z| > 44.36 and tanh is
# flushed to 0 for |Re z| in [43.67, 44.36], through TorchTPU 0.2.0 and under JAX alike. No fixed version is known, so the entry has no version range; instead the published
# trigger must reproduce on this device (reproduce_complex_trig), every repeat must fail bitwise the same and the CPU must
# be right.
ENTRIES["KNOWN-9"] = {
    "section": "docs/KNOWN_SOFTWARE_STACK_ISSUES.md §9",
    "title": "XLA:TPU: complex tan returns NaN or 0 for |Im z| > 44.36 and complex tanh returns 0 for |Re z| in [43.67, 44.36]",
    "summary": "a published defect (arXiv:2611.00624, Listing 1, bug1_complex_trig), not yet fixed in the version you run: "
               "complex64 tan(x + yi) is NaN (measured: 0 just above the threshold, NaN further up) instead of about i*sign(y), "
               "and tanh(a + bi) is 0 instead of about sign(a), for arguments in these ranges. A software-stack issue of the TPU compiler stack, not a fault of the device.",
    "versions": "published in arXiv:2611.00624; reproduced with TorchTPU 0.2.0 and with JAX 0.11.2 (libtpu 0.0.50); no "
                "fixed version known",
    "intermittent": False,
    "requires_reproduction": True,
    "mechanism": "deterministic: the same inputs give the same NaN or 0 on every run, identical through TorchTPU and JAX",
    "deterministic_reproduction": "tanh(43.7 + 0i) and tanh(44.0 + 0i) give 0, tan(0 + 45i) gives 0 or a non-finite value and "
                                  "tan(0 + 50i) a non-finite value on this device (reproduce_complex_trig)",
    "cross": "other_device_right",
    "remedy": "not yet fixed in the version you run; compute complex tan/tanh of arguments in these ranges elsewhere (the "
              "CPU gives the right result in this run)",
}
K9_OPS = ("complex_tan_tanh",)
K9_TANH = (43.67, 44.36)  # |Re z| range where tanh is flushed to 0 (published)
K9_TAN = 44.36            # |Im z| above which tan is NaN (published)
K9_TOL = 1e-5             # ops_runner.COMPLEX_TOL: what the case counts as right


def k9_device_ok(backend_name, device):
    """A TPU: PyTorch's native TPU device ('tpu' or 'tpu:N') or the JAX platform 'tpu'."""
    d = str(device or "").strip().lower()
    if backend_name == "torch":
        return d == "tpu" or bool(re.fullmatch(r"tpu:\d+", d))
    return backend_name == "jax" and d == "tpu"


def match_complex_trig(params, inputs, outputs, expected):
    """(entry_id, detail) when every wrong value has the published form at the published arguments, else None."""
    fn = params.get("fn")
    if fn not in ("tanh", "tan") or len(inputs) != 1 or len(outputs) != 1 or len(expected) != 1:
        return None
    z = np.asarray(inputs[0])
    got = np.asarray(outputs[0]).astype(np.complex128)
    want = np.asarray(expected[0]).astype(np.complex128)
    if not (np.iscomplexobj(z) and z.shape == got.shape == want.shape):
        return None
    z = z.astype(np.complex128)
    finite = np.isfinite(got.real) & np.isfinite(got.imag)
    bad = ~finite | (np.abs(np.where(finite, got, 0) - want) > K9_TOL)
    if not bad.any():
        return None
    if fn == "tanh":
        a = np.abs(z.real[bad])
        if not (np.all((a >= K9_TANH[0]) & (a <= K9_TANH[1])) and np.all(finite[bad]) and np.all(got[bad] == 0)):
            return None
        return "KNOWN-9", (f"tanh: {int(bad.sum())} of {bad.size} values are 0 instead of sign(a), all with |a| in "
                           f"[{K9_TANH[0]}, {K9_TANH[1]}]")
    # with libtpu 0.0.50, through TorchTPU and JAX: 0 at |y| = 44.4 and 45, NaN from 46 (the paper says NaN)
    flushed = finite[bad] & (got[bad] == 0)
    if not (np.all(np.abs(z.imag[bad]) > K9_TAN) and np.all(~finite[bad] | flushed)):
        return None
    return "KNOWN-9", (f"tan: {int(bad.sum())} of {bad.size} values are non-finite or 0, all with |y| > {K9_TAN} "
                       f"({int((~finite[bad]).sum())} non-finite, {int(flushed.sum())} zero)")


def reproduce_complex_trig(backend, fn, which, mode):
    """{"ok", "detail"}: the published trigger on this device, through the operator's own function."""
    z = (np.array([43.7, 44.0]) if which == "tanh" else np.array([45.0, 50.0]) * 1j).astype(np.complex64)
    try:
        out = np.asarray(backend.run(fn, [z], mode)[0]).astype(np.complex128)
    except Exception as exc:
        return {"ok": False, "detail": f"the reproduction raised {type(exc).__name__}"}
    if which == "tanh":
        ok = bool(np.all(out == 0))
        return {"ok": ok, "detail": ("tanh(43.7) and tanh(44.0) gave 0" if ok else f"tanh(43.7), tanh(44.0) gave {out.tolist()}")}
    fin = np.isfinite(out.real) & np.isfinite(out.imag)
    ok = bool((not fin[0] or out[0] == 0) and not fin[1])  # Tan(45i) is 0 or non-finite, tan(50i) non-finite
    return {"ok": ok, "detail": ("tan(45i) gave " + ("0" if fin[0] else "a non-finite value") + " and tan(50i) a non-finite value"
                                 if ok else f"tan(45i), tan(50i) gave {out.tolist()}")}


# ------------------------------------------------------------------ wording shared by the commands
def headline(n_known, unexplained, incomplete=False):
    """The first line of a conclusion when known issues were matched: three counts kept apart, so that a reader of this
    line alone cannot take a known software-stack issue for a hardware fault, nor overlook an unexplained error."""
    if not n_known:
        return None
    if unexplained:
        s = (f"UNEXPLAINED RESULT ERRORS: {unexplained} (an anomaly, see below). Also {n_known} failure(s) matching known "
             "software-stack issues (listed below).")
    else:
        s = (f"No hardware-type anomaly observed. Known software-stack issues: {n_known} failure(s), listed below "
             "(the values are wrong on this software stack). Unexplained result errors: none.")
    return s + (" The run is incomplete." if incomplete else "")


EXIT_KNOWN = 3

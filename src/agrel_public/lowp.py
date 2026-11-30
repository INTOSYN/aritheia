# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""FP8 and INT8 matrix-multiply paths, for `soak` and `ops` only (not the bundled-probe check).

Entry points are private PyTorch functions that change between releases, so every use is probed
first (attribute present, device and compute capability, a tiny call with valid shapes).
Anything that does not qualify is reported as not supported with the reason: never an error, never
a failure.

  int8           torch._int_mm(int8, int8) -> int32           | JAX: lax.dot_general(..., preferred_element_type=int32)
  fp8_e4m3       torch._scaled_mm(e4m3, e4m3, scale 1, out fp32, use_fast_accum=False) | JAX: float8_e4m3fn dot -> fp32
  fp8_e4m3_fast  the same with use_fast_accum=True (PyTorch/CUDA only)
  fp4_e2m1       block-scaled FP4 through torch.nn.functional.scaled_mm: see fp4.py for the interface, data and
                 exactness argument
Exactness
---------
FP8 E4M3: 1 sign, 4 exponent and 3 explicit mantissa bits, i.e. 4 significant bits; largest finite
value 448; every integer of magnitude <= 16 is exact. Inputs are restricted to {-1, 0, +1}, each row
of A has at most 128 nonzeros, and both scale factors are 1, so _scaled_mm computes
(A * 1) @ (B * 1) with no rescaling. Every product is exactly +/-1 and every partial sum is an
integer of magnitude <= 128. The output is FP32 (24 significant bits), so the result is exact for
any accumulator with at least 8 significant bits. The width of the fast-accumulation mode is not
publicly documented; assuming at least 8 bits is a stated assumption, and the +/-1, <= 128 data are
the conservative choice for both modes (the standard mode is documented to accumulate in FP32).
E5M2 x E5M2 is rejected by PyTorch (ValueError), so it is not offered.

INT8: inputs are integers of magnitude <= V <= 127 (-128 is never generated) on at most L
contributing terms per output with L * V^2 <= 2^31 - 1, so every partial sum and the int32 output
fit without overflow. On CUDA, torch._int_mm checks m > 16 and k, n multiples of 8. On some GPUs every INT8 case
with m not a multiple of 8 (m = 97, 127, 129, ..., 641; k = 256, n = 64) raises an error. Shape rule v2 therefore
conservatively generates m a multiple of 8 and >= 24, k and n multiples of 8. cublasLtMatmul can still return
CUBLAS_STATUS_NOT_SUPPORTED for k = 8, 16, 24, 80 and 104 (cuBLASLt's "k" is our k; its m and n are our n and m),
none a multiple of 32: rule v3 generates k as a multiple of 32. It can also reject k = 32 with our n = 104, 488 or
1544 (multiples of 8, not of 32): rule v4 makes m, k and n multiples of 32 (m was not shown to need it; aligning it too is the conservative
choice). soak summarises the dimensions of every rejected shape so the rule can be confirmed; rule v1 (m >= 17) is kept so recorded rounds replay. The same rule is used on
every backend. On CUDA the B layout is probed (row-major, then column-major) and the first that the
installed PyTorch accepts is used. An interface error that still occurs (the private entry point
rejects a shape or layout) is reported as not applicable with its original text, never as a
runtime error. FP8 shapes use k and n multiples of 16 (the _scaled_mm requirement), A row-major and
B column-major.
"""
from __future__ import annotations

import numpy as np

LOWP_PATHS = ("int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1")
INT8_V_MAX = 127
FP8_TERMS_MAX = 128


SHAPE_RULE_VERSION = 4
INTERFACE_PATTERNS = ("needs to be", "multiple of", "must be", "cublas_status_not_supported", "cublas_status_invalid_value",
                      "not supported", "expected", "invalid argument", "unsupported", "only supports")
_INT8_B_LAYOUT = {}


def shape_rule(path, m, k, n, version=SHAPE_RULE_VERSION):
    """Round a generated shape onto the path's shape rule (deterministic, device independent)."""
    if path == "int8":
        if version >= 4:  # v4: every dimension a multiple of 32 (cuBLASLt rejected n = 104, 488, 1544 with k = 32)
            return max(32, -(-m // 32) * 32), max(32, -(-k // 32) * 32), max(32, -(-n // 32) * 32)
        m = max(m, 17) if version == 1 else max(24, -(-m // 8) * 8)
        kq = 32 if version >= 3 else 8  # v3: cuBLASLt can reject k = 8, 16, 24, 80, 104 (none a multiple of 32)
        k, n = max(kq, -(-k // kq) * kq), max(8, -(-n // 8) * 8)
    elif path.startswith("fp8"):
        k, n = max(16, -(-k // 16) * 16), max(16, -(-n // 16) * 16)
    elif path == "fp4_e2m1":  # K a multiple of 32, N of 16, M any
        from .fp4 import shape_rule as fp4_rule
        return fp4_rule(m, k, n)
    return m, k, n


def interface_error(exc):
    """A private entry point rejecting arguments (shape, layout, dtype): the reason with the original text, else None.
    For FP4 callers pass only fp4.LibraryError here: our own errors are never an interface rejection."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    if any(p in text.lower() for p in INTERFACE_PATTERNS):
        return "LOWP_INTERFACE_REJECTED_ARGUMENTS: " + text[:1000]
    return None


def _probe_int8_layout(torch, device):
    """CUDA: which B layout torch._int_mm accepts for rule-v2 shapes ('row' or 'col'); errors keep their text."""
    errors = {}
    a = np.ones((24, 64), np.int64)
    b = np.ones((64, 32), np.int64)
    for layout in ("row", "col"):
        _INT8_B_LAYOUT[device] = layout
        try:
            out = torch_execute(torch, device, "int8", a, b)
            if np.array_equal(out, a @ b):
                return layout, errors
        except Exception as exc:
            errors[layout] = " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
    _INT8_B_LAYOUT.pop(device, None)
    return None, errors


def fp4_support(torch, device: str):
    """Static rules, then one small call compared with the integer host answer; errors keep their full text."""
    from . import fp4
    state, why = fp4.torch_static_support(torch, device)
    if state != "SUPPORTED":
        return state, why
    try:
        gen = fp4.generate({"m": 129, "k": 96, "n": 32, "kind": "rich_mantissa", "seed32": 4, "scale_mode": "block_global"})
        out = fp4.torch_execute(torch, device, gen)[0]
        if not np.array_equal(out, gen["expected"]):
            pass  # a wrong smoke result is not "unsupported"; the real cases will report it
    except fp4.LibraryError as exc:
        # the device qualifies (compute capability and entry points checked above) and F.scaled_mm itself raised: the library
        # rejected this call (layout, recipe, scale format, version), not missing hardware; keep the library text whole.
        # Reported as not supported, with the library's text, as FP8 and INT8 do when their probe call fails: on an
        # architecture newer than the ones measured (or with a library that does not serve this recipe) a rejected call
        # is a missing capability, not a numerical result
        return "UNSUPPORTED", f"FP4_PROBE_CALL_REJECTED_BY_LIBRARY ({_qualifies(torch, device)}): " + str(exc)[:1200]
    except Exception as exc:
        # raised by our own code before or after the call; never reported as the library's rejection
        return "SUPPORTED", f"SMOKE_PROBE_FAILED: FP4_INTERNAL_ERROR ({_qualifies(torch, device)}): " + fp4.internal_error_text(exc)[:1200]
    return "SUPPORTED", None


def _qualifies(torch, device):
    try:
        props = torch.cuda.get_device_properties(torch.device(device).index or 0)
        cc = f"{props.major}.{props.minor}"
    except Exception:
        cc = "?"
    return f"device qualifies: compute capability {cc}, torch {torch.__version__}"


def torch_support(torch, device: str, path: str):
    from .backends import torch_device_kind
    if torch_device_kind(device) == "passthrough":  # _int_mm / _scaled_mm / F.scaled_mm are CUDA (and CPU) entry points
        return "UNSUPPORTED", ("CUDA_ONLY_ENTRY_POINT_ON_PASSTHROUGH_DEVICE: " +
                               {"int8": "torch._int_mm", "fp4_e2m1": "torch.nn.functional.scaled_mm (block-scaled FP4)"}.get(path, "torch._scaled_mm")
                               + " is a CUDA entry point; not applicable on this device")
    if path == "fp4_e2m1":
        return fp4_support(torch, device)
    if path == "int8":
        if not hasattr(torch, "_int_mm"):
            return "UNSUPPORTED", "TORCH_HAS_NO__INT_MM"
    else:
        if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
            return "UNSUPPORTED", "TORCH_HAS_NO__SCALED_MM_OR_FLOAT8_E4M3FN"
        if device.startswith("cuda"):
            props = torch.cuda.get_device_properties(torch.device(device).index or 0)
            if (props.major, props.minor) < (8, 9):
                return "UNSUPPORTED", "FP8_MATMUL_REQUIRES_COMPUTE_CAPABILITY_8_9"
    if path == "int8" and device.startswith("cuda"):
        layout, errors = _probe_int8_layout(torch, device)
        if layout is None:
            return "UNSUPPORTED", "INT8_PROBE_FAILED_FOR_BOTH_B_LAYOUTS: " + "; ".join(f"{k}: {v}" for k, v in errors.items())
    try:
        a = np.ones((32, 32), np.int64)
        out = torch_execute(torch, device, path, a, a)
        if not np.array_equal(out, a @ a):
            pass  # a wrong smoke result is not "unsupported"; the real cases will report it
    except Exception as exc:
        return "UNSUPPORTED", f"PROBE_CALL_FAILED_{type(exc).__name__.upper()}: " + " ".join(str(exc).split())[:120]
    return "SUPPORTED", None


def torch_execute(torch, device: str, path: str, A, B):
    """A (m, k), B (k, n): exact integers. Returns the product as float64 NumPy."""
    if path == "int8":
        a = torch.from_numpy(np.ascontiguousarray(A.astype(np.int8))).to(device)
        if _INT8_B_LAYOUT.get(device) == "col":  # column-major B, as some cuBLASLt int8 kernels require
            b = torch.from_numpy(np.ascontiguousarray(B.T.astype(np.int8))).to(device).t()
        else:
            b = torch.from_numpy(np.ascontiguousarray(B.astype(np.int8))).to(device)
        c = torch._int_mm(a, b)
    else:
        f8 = torch.float8_e4m3fn
        a = torch.from_numpy(np.ascontiguousarray(A.astype(np.float32))).to(device).to(f8)              # row-major
        b = torch.from_numpy(np.ascontiguousarray(B.T.astype(np.float32))).to(device).to(f8).t()        # column-major
        one = torch.tensor(1.0, device=device)
        c = torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.float32, use_fast_accum=path.endswith("fast"))
        if isinstance(c, tuple):  # older releases returned (out, amax)
            c = c[0]
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    return c.to("cpu").to(torch.float64).numpy()


def torch_readback(torch, device, path, A):
    dt = torch.int8 if path == "int8" else torch.float8_e4m3fn
    src = A.astype(np.int8) if path == "int8" else A.astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(src)).to(device).to(dt).to(torch.float32).to("cpu").numpy().astype(np.float64)


def jax_support(jb, path):
    if path == "fp4_e2m1":
        from .fp4 import REASON_DEVICE
        return "UNSUPPORTED", REASON_DEVICE
    if path == "fp8_e4m3_fast":
        return "UNSUPPORTED", "JAX_HAS_NO_FAST_ACCUMULATION_SWITCH"
    try:
        a = np.ones((32, 32), np.int64)
        jax_execute(jb, path, a, a, "jit")
    except Exception as exc:
        return "UNSUPPORTED", f"PROBE_CALL_FAILED_{type(exc).__name__.upper()}: " + " ".join(str(exc).split())[:120]
    return "SUPPORTED", None


def jax_execute(jb, path, A, B, mode):
    j, lax = jb.jnp, jb.lax
    if path == "int8":
        fn = lambda a, b: lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=j.int32)
        a, b = A.astype(np.int8), B.astype(np.int8)
    else:
        fn = lambda a, b: lax.dot_general(a.astype(j.float8_e4m3fn), b.astype(j.float8_e4m3fn), (((1,), (0,)), ((), ())),
                                          preferred_element_type=j.float32)
        a, b = A.astype(np.float32), B.astype(np.float32)
    return np.asarray(jb.run(fn, [a, b], mode)[0], dtype=np.float64)

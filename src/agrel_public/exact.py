# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Exact signed-unit probes at representative GEMM shapes of each scenario configuration.

Contract `torch-signed-unit-exact-v1` (unchanged from Aritheia 0.3.1):
  * A has at most 128 nonzero entries per row, each ±2^e; B entries are ±2^-e,
    e ∈ {-8, 0, 8}. Every nonzero product is exactly ±1 and every partial sum of
    any ordinary summation order lies in [-128, 128].
  * Inputs, products, partial sums and outputs are therefore exactly representable
    in BF16, FP16, FP32 and FP64: no rounding, subnormal, overflow or final
    quantisation ambiguity exists on any correct implementation, whatever
    accumulation order, split-K strategy or intermediate precision a kernel uses.
  * The GPU executes dense mm/bmm. Publisher data, qualified on independent GPUs, supply
    fixed whole-output and block hashes; the client never rebuilds a host GEMM.
    This contract applies to ordinary multiply/add implementations, not arbitrary
    approximate algorithms. It does not certify full neural network outputs.

A mismatch is a counterexample against the computation/transfer stack of the
selected card in its current software environment. It is not by itself a claim
about a particular physical tensor core, SM or memory bank.

Precision paths
---------------------------------------------------------------
The same 68 probes and the same pinned output hashes are reused for every path.
The reference stores float32 renderings of integer outputs in [-128, 128]; the
integers do not depend on the operand dtype, so no new reference is needed.

  bf16  8 significant bits: operands ±1, ±2^8, ±2^-8 (one significant bit) and
        all integers |x| <= 256 are exact; partial sums are integers in [-128, 128].
  fp16  11 significant bits, normal range 2^-14..65504: same argument; this also
        holds if cuBLAS uses reduced-precision (FP16) accumulation, because every
        partial sum is an integer with |x| <= 128 < 2048.
  fp32  24 significant bits; TF32 explicitly disabled for this path.
  tf32  FP32 tensors with TF32 tensor-core matmul allowed (CUDA, compute
        capability >= 8.0 only). TF32 keeps the 8-bit FP32 exponent and 10
        explicit mantissa bits (11 significant). Why zero tolerance still holds:
        (1) every operand ±2^e has a single significant bit, so FP32->TF32
            conversion is exact whether the hardware truncates or rounds;
        (2) each product of two such values is exactly ±1;
        (3) tensor cores accumulate TF32 products in FP32, and every partial sum
            is an integer with |x| <= 128 -- exact in FP32, and would even be exact
            in an 11-bit significand (integers up to 2048).
        TF32 is not exact FP32 in general; it is exact *for this probe contract*,
        so the comparison stays bit-exact against the same hashes.
  fp64  53 significant bits; trivially exact.

INT8 is deliberately not a path of these probes. PyTorch exposes int8
GEMM only through the private torch._int_mm, which on CUDA requires m > 16 and
k, n multiples of 8 -- most of the 68 pinned shapes do not qualify, padding would
change the shapes (and cuBLASLt kernel selection) under test, the ±2^e scaling has
no integer analogue, and MPS does not implement the operator.
"""
from __future__ import annotations
import hashlib
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
import numpy as np
from .common import digest, save_json

CONTRACT = "torch-signed-unit-exact-v1"
MEMORY_CONTRACT = "torch-byte-roundtrip-v1"
ACTIVE = 128
EXPONENTS = (0, 8, -8)
PASS = "PASS_OBSERVED"
FAIL = "FAIL_NUMERICAL"
MAX_DIM = 65536
MAX_ELEMENTS = 64_000_000  # per operand/output, hard budget independent of config

# User-call-layer precision paths, in default execution order. "tf32" means FP32
# tensors with TF32 matmul allowed; "fp32" means FP32 with TF32 disabled.
PRECISION_PATHS = {
    "bf16": {"dtype": "bfloat16", "itemsize": 2, "tf32": None, "label": "BF16"},
    "fp16": {"dtype": "float16", "itemsize": 2, "tf32": None, "label": "FP16"},
    "fp32": {"dtype": "float32", "itemsize": 4, "tf32": False, "label": "FP32 (TF32 off)"},
    "tf32": {"dtype": "float32", "itemsize": 4, "tf32": True, "label": "FP32 (TF32 on)"},
    "fp64": {"dtype": "float64", "itemsize": 8, "tf32": None, "label": "FP64"},
    # Low-precision paths for `soak` and `ops` only (see lowp.py); never part of the default check
    "int8": {"dtype": "int8", "itemsize": 1, "tf32": None, "label": "INT8 (int32 accumulate)", "default": False},
    "fp8_e4m3": {"dtype": "float8_e4m3fn", "itemsize": 1, "tf32": None, "label": "FP8 E4M3 (fp32 accumulate)", "default": False},
    "fp8_e4m3_fast": {"dtype": "float8_e4m3fn", "itemsize": 1, "tf32": None, "label": "FP8 E4M3 (fast accumulate)", "default": False},
    # Block-scaled FP4 (fp4.py); Blackwell (compute capability >= 10.0), soak and ops only
    "fp4_e2m1": {"dtype": "float4_e2m1fn_x2", "itemsize": 1, "tf32": None, "label": "FP4 E2M1 (block-scaled, fp32 accumulate)",
                 "default": False},
}
DEFAULT_PRECISIONS = tuple(k for k, v in PRECISION_PATHS.items() if v.get("default", True))
LOWP_PATHS = ("int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1")
LOWP_CHECK_REASON = ("FP8_INT8_FP4_ARE_SOAK_AND_OPS_PATHS: the bundled probes use +/-2^8 scaling and dense layouts these entry "
                     "points do not take")
SUPPORTED, UNSUPPORTED = "SUPPORTED", "UNSUPPORTED"


def parse_precisions(scope: str | None) -> list[str]:
    """`all` (default), or a comma-separated subset; returned in canonical order."""
    if scope is None or scope.strip() == "all":
        return list(DEFAULT_PRECISIONS)
    requested = [name.strip().lower() for name in scope.split(",") if name.strip()]
    unknown = [name for name in requested if name not in PRECISION_PATHS]
    if unknown or not requested:
        raise ValueError("Unknown precisions: " + (", ".join(repr(n) for n in unknown) or "none given")
                         + ". Choose from: all, " + ", ".join(PRECISION_PATHS))
    return [name for name in PRECISION_PATHS if name in requested]


def matmul_flags(torch) -> dict:
    """Read the cuBLAS math-mode flags without mixing PyTorch's legacy and new TF32 APIs
    (PyTorch >= 2.9 raises if both are used in one process)."""
    m = torch.backends.cuda.matmul
    flags = {}
    try:
        new = getattr(m, "fp32_precision", None)
    except Exception:
        new = None
    try:
        if isinstance(new, str):
            flags["fp32_precision"] = new
            flags["allow_tf32"] = True if new == "tf32" else (False if new == "ieee" else None)
        else:
            flags["allow_tf32"] = bool(m.allow_tf32)
    except Exception:
        flags["allow_tf32"] = None
    for key in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction"):
        try:
            value = getattr(m, key, None)
            flags[key] = value if type(value) is bool else None
        except Exception:
            flags[key] = None
    return flags


def tf32_new_api(torch) -> bool:
    """True if this PyTorch has the per-operator TF32 API (backends.cuda.matmul.fp32_precision ...)."""
    try:
        return isinstance(getattr(torch.backends.cuda.matmul, "fp32_precision", None), str)
    except Exception:
        return False


def tf32_flags(torch) -> dict:
    """Read every TF32 switch without touching the other API. With the new API, only the
    per-operator fp32_precision values are read; the legacy cudnn.allow_tf32 property is never read,
    because it raises when conv and rnn differ."""
    b = torch.backends
    out = {}
    if tf32_new_api(torch):
        out["matmul_fp32_precision"] = b.cuda.matmul.fp32_precision
        for part in ("conv", "rnn"):
            obj = getattr(b.cudnn, part, None)
            value = getattr(obj, "fp32_precision", None) if obj is not None else None
            out[f"cudnn_{part}_fp32_precision"] = value if isinstance(value, str) else None
    else:
        out["matmul_allow_tf32"] = bool(b.cuda.matmul.allow_tf32)
        out["cudnn_allow_tf32"] = bool(b.cudnn.allow_tf32)
    return out


@contextmanager
def tf32_mode(torch, matmul=None, cudnn=None):
    """THE one place that writes TF32 switches. `matmul` / `cudnn`: True (TF32), False (IEEE fp32)
    or None (leave unchanged). With the new per-operator API only that API is used, and cuDNN conv and
    rnn are always set together (PyTorch raises when they differ and a generic cuDNN TF32 query runs);
    otherwise only the legacy allow_tf32 flags. Every change is undone on exit, in reverse order."""
    b = torch.backends
    changes = []

    def put(obj, attr, value):
        changes.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, value)
    try:
        if tf32_new_api(torch):
            if matmul is not None:
                put(b.cuda.matmul, "fp32_precision", "tf32" if matmul else "ieee")
            if cudnn is not None:
                parts = [getattr(b.cudnn, p, None) for p in ("conv", "rnn")]
                parts = [o for o in parts if o is not None and isinstance(getattr(o, "fp32_precision", None), str)]
                for o in parts:
                    put(o, "fp32_precision", "tf32" if cudnn else "ieee")
        else:
            if matmul is not None:
                put(b.cuda.matmul, "allow_tf32", bool(matmul))
            if cudnn is not None:
                put(b.cudnn, "allow_tf32", bool(cudnn))
        yield tf32_flags(torch)
    finally:
        for obj, attr, old in reversed(changes):
            setattr(obj, attr, old)


@contextmanager
def reduction_mode(torch, allow: bool):
    """Pin cuBLAS half-precision split-K reductions (allow_bf16/fp16_reduced_precision_reduction, PyTorch default
    True). Off means partial sums of BF16/FP16 GEMMs are reduced in FP32. Restored on exit; yields the values in force."""
    m = torch.backends.cuda.matmul
    changes = []
    try:
        for attr in ("allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"):
            if hasattr(m, attr):
                changes.append((attr, getattr(m, attr)))
                setattr(m, attr, bool(allow))
        yield {attr: getattr(m, attr) for attr, _ in changes}
    finally:
        for attr, old in reversed(changes):
            setattr(m, attr, old)


@contextmanager
def matmul_mode(torch, path: str):
    """Pin TF32 off for `fp32` and on for `tf32`; leave other paths untouched (through tf32_mode)."""
    want = PRECISION_PATHS[path]["tf32"]
    if want is None:
        yield matmul_flags(torch)
        return
    with tf32_mode(torch, matmul=want):
        yield matmul_flags(torch)


def path_support(torch, device: str, path: str) -> tuple[str, str | None]:
    """Decide whether a precision path can run on `device`, before any probe runs.

    On CUDA only declared capability rules make a path UNSUPPORTED (an exception
    there may itself be a fault symptom, so it must surface as an incomplete probe,
    never be silently reclassified). On CPU/MPS, a tiny smoke matmul that raises
    means the framework does not implement that dtype on this backend."""
    if path not in PRECISION_PATHS:
        raise ValueError("Unknown precision path")
    if path in LOWP_PATHS:
        from .lowp import torch_support
        return torch_support(torch, device, path)
    if device.startswith("cuda"):
        index = torch.device(device).index or 0
        major = int(torch.cuda.get_device_properties(index).major)
        if path == "tf32" and major < 8:
            return UNSUPPORTED, "TF32_REQUIRES_COMPUTE_CAPABILITY_8_0"
        if path == "bf16":
            from .capabilities import native_bf16_supported
            if not native_bf16_supported(torch):
                return UNSUPPORTED, "NATIVE_BF16_UNSUPPORTED"
        return SUPPORTED, None
    if path == "tf32":
        return UNSUPPORTED, "TF32_IS_CUDA_ONLY"
    if device == "mps" and path == "fp64":
        return UNSUPPORTED, "MPS_HAS_NO_FLOAT64"
    try:
        dtype = getattr(torch, PRECISION_PATHS[path]["dtype"])
        with matmul_mode(torch, path):
            x = torch.ones((2, 2), dtype=torch.float32).to(device=device, dtype=dtype)
            torch.mm(x, x).float().cpu()
    except Exception as exc:
        return UNSUPPORTED, "BACKEND_DTYPE_UNAVAILABLE_" + type(exc).__name__.upper()[:40]
    return SUPPORTED, None


def check_label(row: dict) -> str:
    """Probe IDs are shared across precision paths (and JAX execution modes); labels keep them distinct."""
    path = row.get("precision_path")
    label = f"{row['probe_id']}@{path}" if path else row["probe_id"]
    return f"{label}/{row['exec_mode']}" if row.get("exec_mode") else label


def validate_spec(spec: dict) -> None:
    import re
    from .common import strict_keys
    strict_keys(spec, {"id", "scenario", "config", "op", "batch", "m", "k", "n", "layout", "exponent", "precision", "seeds"},
                {"expected_sha256", "operand_sha256", "expected_blocks_sha256"})
    if not re.fullmatch(r"[A-Za-z0-9_./:-]{1,120}", spec["id"]):
        raise ValueError("Invalid probe ID")
    if spec["op"] not in ("mm", "bmm"):
        raise ValueError("Only mm/bmm are covered by the exact contract")
    for key in ("batch", "m", "k", "n"):
        if type(spec[key]) is not int or not 1 <= spec[key] <= MAX_DIM:
            raise ValueError("Probe dimensions must be integers in 1..65536")
    if spec["op"] == "mm" and spec["batch"] != 1:
        raise ValueError("mm probes have batch 1")
    b, m, k, n = (spec[x] for x in ("batch", "m", "k", "n"))
    if max(b * m * k, b * k * n, b * m * n) > MAX_ELEMENTS:
        raise ValueError("Probe exceeds the finite element budget")
    if spec["layout"] not in ("contiguous", "transposed"):
        raise ValueError("Invalid layout")
    if spec["exponent"] not in EXPONENTS:
        raise ValueError("Invalid exact scaling exponent")
    if spec["precision"] not in ("bf16", "fp16", "fp32"):
        raise ValueError("Invalid probe precision")
    seeds = spec["seeds"]
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 32 or any(type(s) is not int or not 0 <= s < 2 ** 32 for s in seeds):
        raise ValueError("Invalid seed list")
    for key in ("expected_sha256", "operand_sha256"):
        if key in spec and (len(spec[key]) != len(seeds) or any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in spec[key])):
            raise ValueError("Reference digest list does not match seeds")

    if "expected_blocks_sha256" in spec:
        nblocks = (b*m*n+4095)//4096
        rows = spec["expected_blocks_sha256"]
        if len(rows) != len(seeds) or any(len(row) != nblocks or any(not isinstance(h,str) or not re.fullmatch(r"[0-9a-f]{64}",h) for h in row) for row in rows):
            raise ValueError("Block reference shape/digests do not match probe")


def operands(spec: dict, seed: int):
    """Declared signed-unit operands (int8) and the indices of the ≤128 active columns."""
    b, m, k, n = (spec[x] for x in ("batch", "m", "k", "n"))
    rng = np.random.RandomState(seed)  # legacy generator: frozen across NumPy versions
    active = np.sort(rng.choice(k, min(k, ACTIVE), replace=False))
    prefix = (b,) if spec["op"] == "bmm" else ()
    a = np.zeros(prefix + (m, k), np.int8)
    a[..., active] = rng.choice([-1, 1], prefix + (m, len(active))).astype(np.int8)
    bm = rng.choice([-1, 1], prefix + (k, n)).astype(np.int8)
    return a, bm, active


def canonical_bytes(array) -> bytes:
    v = np.array(array, dtype="<f4", order="C", copy=True)
    v[v == 0] = 0.0  # signed zero is a legal outcome of summing zero products
    return v.tobytes(order="C")


def output_digest(array) -> str:
    return digest(canonical_bytes(array))


def operand_digest(a, b) -> str:
    h = hashlib.sha256(str((a.shape, b.shape)).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    h.update(np.ascontiguousarray(b).tobytes())
    return h.hexdigest()


def first_bad(bad: np.ndarray, limit: int = 32):
    flat = np.flatnonzero(bad.reshape(-1))[:limit]
    return [np.unravel_index(int(i), bad.shape) for i in flat]


def compare_exact(actual: np.ndarray, expected: np.ndarray):
    if actual.shape != expected.shape:
        raise ValueError("Output shape does not match the exact contract")
    if np.array_equal(actual, expected):  # One pass when everything matches (NaN never equals; answers are finite)
        exp = np.asarray(expected)
        if exp.dtype.kind in "iub" or np.isfinite(exp).all():
            return 0, []
    bad = (actual != expected) | ~np.isfinite(actual)
    witnesses = []
    for ix in first_bad(bad):
        witnesses.append({"index": [int(v) for v in ix], "expected": float(expected[ix]), "actual": float(actual[ix]) if np.isfinite(actual[ix]) else None,
                          "actual_f32_bits": f"{int(np.float32(actual[ix]).view(np.uint32)):08x}"})
    return int(bad.sum()), witnesses


def estimate_bytes(spec: dict, itemsize: int = 2) -> int:
    b, m, k, n = (spec[x] for x in ("batch", "m", "k", "n"))
    return b * ((m * k + k * n) * (itemsize + 8) + m * n * (itemsize + 4))


def run_probe(spec: dict, device: str, out: Path, emit, *, frozen: dict | None = None, path: str | None = None,
              backend=None, exec_mode: str | None = None, evidence_arrays: bool = True) -> dict:
    """Compare device outputs with publisher-frozen block hashes; no CPU GEMM oracle.

    `path` selects the precision path (see PRECISION_PATHS); the pinned hashes are the
    same for every path because the exact integer outputs are dtype-independent.
    `backend` is None for the PyTorch path (unchanged code below) or a JaxBackend,
    which then executes the same operands in `exec_mode` ("jit" or "eager")."""
    if backend is None:
        import torch
    from .frozen import compare_blocks, json_number, ReferenceIntegrityError
    validate_spec(spec)
    frozen = frozen or spec
    if not all(k in frozen for k in ("expected_sha256", "operand_sha256", "expected_blocks_sha256")):
        raise ValueError("Publisher-frozen output and operand hashes are required")
    path = path or spec["precision"]
    if path not in PRECISION_PATHS:
        raise ValueError("Unknown precision path")
    dtype = getattr(torch, PRECISION_PATHS[path]["dtype"]) if backend is None else None
    flags = {} if backend is None else {"backend": backend.name, "exec_mode": exec_mode}
    records, out_digests, values = [], [], []
    checked = bad_total = mismatch_total = 0
    first = None
    started = time.monotonic()
    status, reason = "COMPLETED", None
    reference_ok = True
    out.mkdir(parents=True, exist_ok=True)
    mode = ExitStack()  # holds the TF32 setting for this path; restored in `finally`
    def result():
        return dict(probe_id=spec["id"], scenario=spec["scenario"], config=spec["config"], op=spec["op"],
            shape=[spec["batch"], spec["m"], spec["k"], spec["n"]], layout=spec["layout"], exponent=spec["exponent"],
            precision=path, precision_path=path, precision_label=PRECISION_PATHS[path]["label"],
            reference_precision=spec["precision"], matmul_flags=flags, contract=CONTRACT,
            **({"exec_mode": exec_mode, "backend": backend.name} if backend is not None else {}), status=("RUNNING" if status == "COMPLETED" and len(records) < len(spec["seeds"]) else status), reason=reason,
            arithmetic_verdict=FAIL if bad_total else (PASS if status == "COMPLETED" and len(records) == len(spec["seeds"]) else "NOT_ASSESSED"),
            iterations_completed=len(records), iterations_requested=len(spec["seeds"]), checked_values=int(checked),
            bad_values=int(bad_total), bad_value_count_kind="lower_bound", mismatch_blocks=mismatch_total,
            first_anomaly_s=first, output_sha256=out_digests,
            expected_sha256=frozen["expected_sha256"][:len(records)], frozen_reference_match=reference_ok,
            values=values, failed=bool(bad_total), runtime_reference="frozen_output_hashes_no_host_gemm",
            coverage={"sm_coverage_measured": False, "physical_unit_mapping": "NOT_OBSERVABLE"})
    try:
        if backend is None and device.startswith("cuda"):
            free, _ = torch.cuda.mem_get_info(device)
            if estimate_bytes(spec, PRECISION_PATHS[path]["itemsize"]) + 256 * 1024 ** 2 > free:
                status, reason = "RESOURCE_LIMIT", "INSUFFICIENT_DEVICE_MEMORY"
                return result()
        if backend is None:
            flags.update(mode.enter_context(matmul_mode(torch, path)))
        for iteration, seed in enumerate(spec["seeds"]):
            a_i, b_i, _ = operands(spec, seed)
            if operand_digest(a_i, b_i) != frozen["operand_sha256"][iteration]:
                reference_ok = False
                status, reason = "REFERENCE_MISMATCH", "HOST_INPUT_DIGEST_MISMATCH"
                break
            e = spec["exponent"]
            a_np = np.ldexp(a_i.astype(np.float32), e)
            b_np = np.ldexp(b_i.astype(np.float32), -e)
            if backend is not None:
                outs, a_back, b_back = backend.matmul(a_np, b_np, path, spec["op"], spec["layout"], spec["layout"], exec_mode)
                actual, a, b, c = outs[0], None, None, None
            else:
                a = torch.from_numpy(a_np).to(device=device, dtype=dtype)
                b = torch.from_numpy(b_np).to(device=device, dtype=dtype)
                if spec["layout"] == "transposed":
                    a = a.transpose(-1, -2).contiguous().transpose(-1, -2)
                    b = b.transpose(-1, -2).contiguous().transpose(-1, -2)
                with torch.inference_mode():
                    c = torch.mm(a, b) if spec["op"] == "mm" else torch.bmm(a, b)
                    a_back = a.float().cpu().numpy()
                    b_back = b.float().cpu().numpy()
                    actual = c.float().cpu().numpy()
                if device.startswith("cuda"):
                    torch.cuda.synchronize(device)
            checks, row_bad = [], 0
            for name, got, want in (("input_a", a_back, a_np), ("input_b", b_back, b_np)):
                n_bad, witnesses = compare_exact(got, want)
                checks.append(dict(name=name, checked_values=int(got.size), bad_values=n_bad,
                                   bad_value_count_kind="exact", witnesses=witnesses))
                checked += got.size
                row_bad += n_bad
            diff = compare_blocks(actual, frozen["expected_blocks_sha256"][iteration], expected_hash=frozen["expected_sha256"][iteration])
            checks.append(dict(name=spec["op"], checked_values=int(actual.size), **diff))
            checked += actual.size
            row_bad += diff["bad_values"]
            bad_total += row_bad
            mismatch_total += diff["mismatch_blocks"]
            out_digests.append(diff["actual_sha256"])
            records.append(dict(iteration=iteration, seed=seed, checks=checks,
                                output_sha256=diff["actual_sha256"], reference_sha256=frozen["expected_sha256"][iteration]))
            values = [json_number(x) for x in actual.reshape(-1)[:32]]
            if row_bad and first is None:
                first = round(time.monotonic() - started, 3)
            emit({"event": "probe_iteration", "probe": spec["id"], "precision": path, "iteration": iteration,
                  "matched": row_bad == 0, "qualified": True, "bad_values": row_bad})
            save_json(out / "result.json", result())
            save_json(out / "checks.json", records)
            if row_bad and not (out / "first_failure.json").exists():
                meta = dict(schema="computeproof.failure.exact.v1", probe=spec, iteration=iteration,
                            seed=seed, precision_path=path, checks=checks, expected_sha256=frozen["expected_sha256"][iteration])
                if not evidence_arrays:  # Quick budget; the first failing probes of the run keep their arrays
                    meta["evidence_arrays"] = ("not saved: the quick profile keeps the arrays of the first 8 failing probes "
                                               "only; run the standard profile or check without --seed-budget for all")
                save_json(out / "first_failure.json", meta)
                if evidence_arrays:
                    np.savez_compressed(out / "first_failure.npz", a=a_i, b=b_i,
                                        input_a_actual=a_back, input_b_actual=b_back, actual=actual)
            del a, b, c, a_np, b_np, a_back, b_back, actual
    except ReferenceIntegrityError:
        status, reason, reference_ok = "REFERENCE_MISMATCH", "FROZEN_OUTPUT_HASH_CONFLICT", False
    except Exception as exc:
        status, reason = "RUNTIME_ERROR", type(exc).__name__
        # No exception message is exported; errors never erase prior qualified FAILs.
    finally:
        mode.close()
    r = result()
    try:
        save_json(out / "result.json", r)
    except OSError:
        r["evidence_complete"] = False
    return r


def run_memory(memory_mib: int, iterations: int, seed: int, device: str, out: Path, emit) -> dict:
    """Byte round trip with exact XOR; not a host matrix reference or a whole-VRAM test."""
    import torch
    if not 1 <= memory_mib <= 1024 or not 1 <= iterations <= 32:
        raise ValueError("Memory probe budget out of range")
    out.mkdir(parents=True, exist_ok=True)
    checked = bad_total = 0
    records = []
    status, reason = "COMPLETED", None
    def result():
        return dict(probe_id="memory_roundtrip", scenario=None, config=None, op="memory", shape=[memory_mib],
                    contract=MEMORY_CONTRACT, status=("RUNNING" if status == "COMPLETED" and len(records) < iterations else status), reason=reason,
                    arithmetic_verdict=FAIL if bad_total else (PASS if status == "COMPLETED" and len(records) == iterations else "NOT_ASSESSED"),
                    iterations_completed=len(records), iterations_requested=iterations, checked_values=int(checked),
                    bad_values=int(bad_total), bad_value_count_kind="exact", failed=bool(bad_total), values=[],
                    frozen_reference_match=True, coverage={"whole_vram_tested": False, "allocated_memory_mib": memory_mib})
    try:
        if device.startswith("cuda"):
            free, _ = torch.cuda.mem_get_info(device)
            if memory_mib * 1024 ** 2 * 3 + 256 * 1024 ** 2 > free:
                status, reason = "RESOURCE_LIMIT", "INSUFFICIENT_DEVICE_MEMORY"
                return result()
        for iteration in range(iterations):
            s = (seed + iteration * 104729) % 2 ** 32
            rng = np.random.RandomState(s)
            source = rng.randint(0, 256, size=memory_mib * 1024 ** 2, dtype=np.uint8)
            if iteration % 4 != 3:
                source[:] = (0x00, 0xff, 0xaa)[iteration % 4]
                source[1::2] ^= np.uint8(0xff)
            gpu = torch.from_numpy(source).to(device)
            copied = gpu.clone()
            copied.bitwise_xor_(0xff)
            actual = copied.cpu().numpy()
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            n_bad, witnesses = compare_exact(actual, source ^ np.uint8(0xff))
            checked += actual.size
            bad_total += n_bad
            records.append(dict(iteration=iteration, seed=s, bad_values=n_bad, witnesses=witnesses))
            emit({"event": "probe_iteration", "probe": "memory_roundtrip", "iteration": iteration,
                  "matched": n_bad == 0, "qualified": True, "bad_values": n_bad})
            save_json(out / "result.json", result())
            save_json(out / "checks.json", records)
            if n_bad and not (out / "first_failure.json").exists():
                save_json(out / "first_failure.json", dict(schema="computeproof.failure.memory.v1", seed=s, iteration=iteration,
                                                           source_sha256=digest(source.tobytes()), bytes=int(source.size)))
                np.savez_compressed(out / "first_failure.npz", source=source, actual=actual)
            del gpu, copied
    except Exception as exc:
        status, reason = "RUNTIME_ERROR", type(exc).__name__
    return result()


SEED_KEYS = ("seeds", "expected_sha256", "operand_sha256", "expected_blocks_sha256")


def cut_seeds(spec: dict, start: int, stop: int) -> dict:
    """The probe restricted to reference seeds start..stop-1 (with their pinned digests)."""
    s = dict(spec)
    for key in SEED_KEYS:
        if key in s:
            s[key] = s[key][start:stop]
    return s


def merge_seed_results(r1: dict, r2: dict) -> dict:
    """One probe's result from two passes over consecutive seed ranges (seed budget of the quick profile)."""
    out = dict(r1)
    for key in ("iterations_completed", "iterations_requested", "checked_values", "bad_values", "mismatch_blocks"):
        out[key] = int(r1.get(key) or 0) + int(r2.get(key) or 0)
    for key in ("output_sha256", "expected_sha256"):
        out[key] = list(r1.get(key) or []) + list(r2.get(key) or [])
    out["failed"] = bool(r1.get("failed")) or bool(r2.get("failed"))
    out["frozen_reference_match"] = bool(r1.get("frozen_reference_match", True)) and bool(r2.get("frozen_reference_match", True))
    if out.get("first_anomaly_s") is None:
        out["first_anomaly_s"] = r2.get("first_anomaly_s")
    if r2.get("status") != "COMPLETED":
        out["status"], out["reason"] = r2.get("status"), r2.get("reason")
    out["arithmetic_verdict"] = (FAIL if FAIL in (r1.get("arithmetic_verdict"), r2.get("arithmetic_verdict")) else
                                 PASS if r1.get("arithmetic_verdict") == PASS and r2.get("arithmetic_verdict") == PASS else "NOT_ASSESSED")
    out["seed_passes"] = [{"seeds": r1.get("iterations_requested"), "verdict": r1.get("arithmetic_verdict")},
                          {"seeds": r2.get("iterations_requested"), "verdict": r2.get("arithmetic_verdict")}]
    return out


def assess(results: list[dict], *, expected_total: int | None = None) -> dict:
    """Qualified failures are monotonic; incomplete execution is a separate axis."""
    failed = [check_label(r) for r in results if r.get("arithmetic_verdict") == FAIL]
    gaps = [check_label(r) for r in results if r.get("status") != "COMPLETED" or r.get("iterations_completed", 1) != r.get("iterations_requested", 1) or r.get("arithmetic_verdict") not in (PASS, FAIL)]
    missing = expected_total is not None and len(results) < expected_total
    status = "NUMERICAL_ANOMALY_DETECTED" if failed else ("INCOMPLETE" if not results or gaps or missing else "NO_ANOMALY_OBSERVED")
    return dict(status=status, failed_probes=failed, gaps=[g for g in gaps if g not in failed],
                execution_complete=bool(results) and not gaps and not missing,
                probes_completed=sum(r.get("status") == "COMPLETED" for r in results), probes_total=expected_total or len(results),
                checked_values=sum(r.get("checked_values", 0) for r in results),
                bad_values=sum(r.get("bad_values", 0) for r in results),
                bad_value_count_kind="lower_bound" if any(r.get("bad_value_count_kind") == "lower_bound" for r in results) else "exact")


def replay_failure(probe_dir: Path) -> dict:
    """Verify stored evidence against pinned output hashes, without a GPU or CPU GEMM."""
    from .common import load_json
    from .frozen import compare_blocks
    from . import reference as published
    probe_dir = Path(probe_dir)
    meta = load_json(probe_dir / "first_failure.json")
    if not (probe_dir / "first_failure.npz").is_file():  # e.g. a runtime error: the library raised, so no output was saved
        why = f" ({str(meta.get('detail'))[:160]})" if meta.get("verdict") == "RUNTIME_ERROR" and meta.get("detail") else ""
        raise ValueError(f"{probe_dir.name}: this record has no saved output{why}, so there is nothing to recheck offline")
    with np.load(probe_dir / "first_failure.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    schema = meta.get("schema")
    if schema == "computeproof.failure.native.v1":
        from .native_smid import replay_native
        return replay_native(meta, arrays)
    if schema == "aritheia.failure.ops.v1":
        from .ops_runner import replay_ops
        return replay_ops(meta, arrays)
    if schema == "computeproof.failure.random.v1":
        from .random_probes import replay_random
        return replay_random(meta, arrays)
    if schema == "computeproof.failure.memory.v1":
        source, actual = arrays["source"], arrays["actual"]
        if source.dtype != np.uint8 or source.size != meta["bytes"] or digest(source.tobytes()) != meta["source_sha256"]:
            raise ValueError("Stored memory input digest mismatch")
        bad, witnesses = compare_exact(actual, source ^ np.uint8(0xff))
        return dict(schema="computeproof.replay.v1", channel="memory", arithmetic_verdict=FAIL if bad else PASS,
                    bad_values=bad, bad_value_count_kind="exact", witnesses=witnesses)
    if schema != "computeproof.failure.exact.v1":
        raise ValueError("Unsupported evidence schema; use the original version's publisher replay for historical evidence")
    matches = [s for s in published.load()["probes"] if s["id"] == meta["probe"]["id"]]
    if len(matches) != 1:
        raise ValueError("Probe is not in this pinned reference")
    spec = matches[0]
    i = meta["iteration"]
    if not 0 <= i < len(spec["seeds"]) or spec["seeds"][i] != meta["seed"]:
        raise ValueError("Evidence seed is not in the pinned reference")
    a, b = arrays["a"], arrays["b"]
    if operand_digest(a, b) != spec["operand_sha256"][i]:
        raise ValueError("Stored operands differ from the pinned reference")
    expected_shape = ((spec["batch"],) if spec["op"] == "bmm" else ()) + (spec["m"], spec["n"])
    if arrays["actual"].shape != expected_shape:
        raise ValueError("Stored output shape differs from reference")
    bad = 0
    channels = []
    for name, want in (("input_a_actual", np.ldexp(a.astype(np.float32), spec["exponent"])),
                       ("input_b_actual", np.ldexp(b.astype(np.float32), -spec["exponent"]))):
        n, _ = compare_exact(arrays[name], want)
        bad += n
        channels.append({"channel": name, "bad_values": n, "bad_value_count_kind": "exact"})
    diff = compare_blocks(arrays["actual"], spec["expected_blocks_sha256"][i], expected_hash=spec["expected_sha256"][i])
    bad += diff["bad_values"]
    return dict(schema="computeproof.replay.v1", probe_id=spec["id"], arithmetic_verdict=FAIL if bad else PASS,
                bad_values=bad, bad_value_count_kind="lower_bound", channels=channels, output=diff,
                verification="pinned_reference_hashes; no host GEMM; no GPU", operands_match_declared_seed=True)

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Run operator checks on a backend, with three separate conclusions:

  PASS                          the output equals the unique host answer
  RESULT_ERROR                  the output differs from the host answer and from every documented alternate
  PRECISION_SETTING_DIFFERENCE  the output equals the answer a documented precision setting produces
                                (excess precision, bf16 operand rounding, ...), named in the record

plus NOT_APPLICABLE (the backend lacks the operation or the semantics differ), RUNTIME_ERROR,
SKIPPED_BUDGET and INVALID_SHAPE. Every case is reproducible from (generator, operator,
parameters, seed); failures are shrunk to a minimal failing shape and attributed to shape
conditions, and the record can be replayed offline against the saved output.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import shapes
from .backends import not_applicable_reason
from .common import save_json

GENERATOR = "aritheia-ops-v2"  # v2: the general-rule grids of 0.1.0 (v1 records are refused by replay)
FAILURE_SCHEMA = "aritheia.failure.ops.v1"
PASS, RESULT_ERROR, PRECISION, NA, ERROR, SKIPPED, INVALID = (
    "PASS", "RESULT_ERROR", "PRECISION_SETTING_DIFFERENCE", "NOT_APPLICABLE", "RUNTIME_ERROR", "SKIPPED_BUDGET", "INVALID_SHAPE")
PRECONDITION = "PRECONDITION_NOT_MET"  # a convolution deviation where exactness is not provable: not judged (downgrade_reason)
BOUND = "BOUND_EXCEEDED"  # layer (b): outside the derived bound; the platform's arithmetic may differ from the bound's model
BOUND_TEXT = ("outside the derived bound: the platform's arithmetic may differ from the assumptions of the bound (for example "
              "reduced-precision reductions); not a result error unless the exact layer or the self-consistency layer also "
              "points to a fault in the same run")
SUSPECT = "SUSPECT_REFERENCE"  # user operators: device != reference, every environment agrees; an anomaly
CONFIRMED = "USER_CONFIRMED_REFERENCE_LIMITATION"  # The same, where the user confirmed it; listed, not counted
KNOWN = "KNOWN_SOFTWARE_STACK_ISSUE"  # Every condition of a registered entry holds (known_issues.py); exit code 3
SELF_DIFF = "SELF_CONSISTENCY_DIFFERENCE"  # layer (c): expected of deterministic code, not required by IEEE; never an anomaly
ATTENTION_STATUS = "NEEDS_ATTENTION"   # A platform measurement cannot be told apart from a fault; exit code 1
CONV_OPS = {"conv2d", "conv2d_reduce"}
MATMUL_OPS = {"matmul"}
CONVOLUTION_OPS = CONV_OPS | {"conv2d_wide_fp64"}  # Judged exactly only where exactness is provable (downgrade_reason)
NOT_JUDGED_TEXT = ("Not judged: the library selects the convolution algorithm on this path ({who}), and this tool has no "
                   "derived error bound for the algorithms it may select, so a deviation from the exact answer is not judged.")
NO_INFORMATION_TEXT = ("Result error whatever algorithm the library selected: the deviation ({dev}) is larger than the largest "
                       "absolute mass of any output of this case (the sum of |x|*|w| over an output's terms, {mass:,}), so "
                       "the result carries no information about the answer.")
NON_FINITE_TEXT = ("Result error whatever algorithm the library selected: the output has non-finite values although every "
                   "input is a small finite integer.")
DEVIATION_MARK = " Largest deviation from the exact integer answer: "
KERNELS_MARK = " Kernels named by the profiler: "
NO_KERNELS = " No kernel names were captured."
COMPLEX_TOL = 1e-5
STATEMENT_ROUNDING = ("Rounding checks have three layers. (a) Exact: IEEE 754 correctly rounded operations, required special values, "
                      "exact identities and exact composite cases, with zero tolerance. (b) Bounded: results within a derived "
                      "conservative bound of a high-precision host reference; a pass means the error stayed within that bound, not "
                      "that it was zero. (c) Self-consistency: mathematical relations within derived bounds, plus bitwise properties "
                      "expected of deterministic code (not required by IEEE 754; a difference there is not an anomaly). Flush-to-zero "
                      "of subnormals is a precision-setting difference.")
STATEMENT_SWEEP = ("Systematic cases compare each operator with a unique host answer (approximate top-k and complex tan/tanh: "
                   "a stated criterion) over shapes and values from general rules (boundary sizes, type limits, log-spaced "
                   "magnitudes, seeded random draws), together with every case point of earlier builds. A pass applies "
                   "to the listed operators, shapes, dtypes and software versions only.")


def _path_ctx(backend, dtype, alg, reduction=None):
    ctx = getattr(backend, "path_context", None)
    if ctx is None:
        return backend.exact_conv()
    return ctx(dtype, alg, reduction) if reduction is not None else ctx(dtype, alg)


def case_seed(op_name, params, run_seed):
    return shapes.seed_for(GENERATOR, op_name, json.dumps(params, sort_keys=True, default=str), run_seed)


def _equal(out, exp):
    out = np.asarray(out)
    exp = np.asarray(exp)
    if out.shape != exp.shape:
        return False, f"shape {out.shape} != expected {exp.shape}"
    if exp.dtype.kind in "iub":
        if out.dtype.kind == "f" and not np.all(np.isfinite(out.astype(np.float64))):
            return False, "non-finite values in an integer result"
        o = out.astype(np.int64) if out.dtype.kind in "iub" else out.astype(np.float64)
        bad = o != exp.astype(np.int64 if out.dtype.kind in "iub" else np.float64)
    else:
        o = out.astype(np.float64) if out.dtype.kind != "c" else out
        bad = ~(o == exp.astype(np.float64))
    if not bad.any():
        return True, ""
    where = np.argwhere(bad)[:4]
    return False, "; ".join(f"at {tuple(int(v) for v in w)} got {np.asarray(o)[tuple(w)]!r} want {np.asarray(exp)[tuple(w)]!r}" for w in where) \
        + f" ({int(bad.sum())} of {bad.size} differ)"


def _complex_ok(out, want):
    out = np.asarray(out).astype(np.complex128)
    finite = np.isfinite(out.real) & np.isfinite(out.imag)
    if not finite.all():
        i = int(np.argmax(~finite))
        return False, f"{int((~finite).sum())} non-finite values, e.g. index {i}: {out.flat[i]!r}"
    err = np.abs(out - want)
    if float(err.max()) <= COMPLEX_TOL:
        return True, ""
    i = int(err.argmax())
    return False, f"max |error| {float(err.max()):.3g} at index {i}: got {out.flat[i]!r}, want {want.flat[i]!r}"


def _ieee_equal(out, exp):
    """Bitwise IEEE comparison: NaN matches NaN, zeros must have the same sign."""
    o, e = np.asarray(out, np.float64), np.asarray(exp, np.float64)
    if o.shape != e.shape:
        return False, f"shape {o.shape} != expected {e.shape}"
    same = (o == e) & (np.signbit(o) == np.signbit(e)) | (np.isnan(o) & np.isnan(e))
    if same.all():
        return True, ""
    idx = np.argwhere(~same)
    i = tuple(idx[0])
    return False, f"{len(idx)} of {o.size} values differ; first at {list(map(int, i))}: got {o[i]!r}, expected {e[i]!r}"


def _within(out, exp, rad):
    o, e = np.asarray(out, np.float64), np.asarray(exp, np.float64)
    if o.shape != e.shape:
        return False, f"shape {o.shape} != expected {e.shape}", float("inf")
    r = np.broadcast_to(np.asarray(rad, np.float64), e.shape)
    finite = np.isfinite(e)
    with np.errstate(invalid="ignore", over="ignore"):
        err = np.where(finite, np.abs(o - e), 0.0)
        ok = np.where(finite, np.isfinite(o) & (err <= r), (o == e) | (np.isnan(o) & np.isnan(e)))
        ratio = float(np.max(np.where(finite & (r > 0), err / np.where(r > 0, r, 1), 0.0), initial=0.0))
    if not np.all(np.isfinite(np.where(finite, o, 0))):
        ratio = float("inf")
    if ok.all():
        return True, "", ratio
    i = tuple(np.argwhere(~ok)[0])
    return False, (f"{int((~ok).sum())} of {o.size} values outside the bound; first at {list(map(int, i))}: got {o[i]!r}, "
                   f"reference {e[i]!r}, bound {r[i]!r}"), ratio


def model_name(family):
    return "FP32 'opmath' model" if family == "opmath" else "every step rounded to the tensor's format"


def family_of(backend):
    """Rounding model for half formats (rounding_catalog.Model): PyTorch CPU/CUDA compute in fp32 ('opmath')."""
    dev = getattr(backend, "device", "")
    return "opmath" if getattr(backend, "name", "") == "torch" and (dev == "cpu" or str(dev).startswith("cuda")) else "narrow"


def judge(case, outputs, family="narrow"):
    """Returns (verdict, detail, setting); case.ratio is set for bound comparisons."""
    if case.compare == "custom":  # linear algebra: the case's own checker (residual bounds from the outputs)
        try:
            verdict, detail, ratio = case.checker(outputs, family)
        except Exception as exc:
            return BOUND, f"checker could not evaluate the outputs: {type(exc).__name__}: {str(exc)[:160]}", None
        case.ratio = ratio
        return verdict, detail, None
    if case.compare == "self":  # layer (c): first half of the outputs must equal the second half bitwise
        h = len(outputs) // 2
        floor = getattr(case, "self_floor", 0.0)
        pairs = []
        for a, b in zip(outputs[:h], outputs[h:]):
            a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
            keep = (np.abs(a) >= floor) & (np.abs(b) >= floor) | np.isnan(a) | np.isnan(b)
            pairs.append((np.where(keep, a, 0.0), np.where(keep, b, 0.0)))
        bad = [_ieee_equal(a, b)[1] for a, b in pairs if not _ieee_equal(a, b)[0]]
        return (PASS, "", None) if not bad else (SELF_DIFF, " | ".join(bad), None)
    if case.compare == "bound":
        radius = case.radius.get(family) or case.radius["narrow"]
        for e, r in zip(case.expected, radius):  # An infinite derived bound is not judged
            if np.any(np.isfinite(np.asarray(e, np.float64)) & ~np.isfinite(np.broadcast_to(np.asarray(r, np.float64), np.shape(e)))):
                why = (getattr(case, "na_reasons", {}) or {}).get(family) or (getattr(case, "na_reasons", {}) or {}).get("narrow") or []
                return NA, ("NOT_JUDGED: the derived bound is infinite for this input (" + model_name(family) + "): "
                            + ("; ".join(why) if why else "a quantity is not separated from zero by its own error bound")), None
        res = [_within(o, e, r) for o, e, r in zip(outputs, case.expected, radius)]
        case.ratio = max((x[2] for x in res), default=0.0)
        if len(outputs) == len(case.expected) and all(ok for ok, _, _ in res):
            return PASS, "", None
        return BOUND, " | ".join(d for ok, d, _ in res if not ok) or "output count differs", None
    if case.compare == "ieee":
        if len(outputs) != len(case.expected):
            return RESULT_ERROR, f"{len(outputs)} outputs, expected {len(case.expected)}", None
        res = [_ieee_equal(o, e) for o, e in zip(outputs, case.expected)]
        if all(ok for ok, _ in res):
            return PASS, "", None
        for name, (setting, alt) in case.alternates.items():
            if all(_ieee_equal(o, a)[0] for o, a in zip(outputs, alt)):
                return PRECISION, f"output equals the '{name}' answer", setting
        return RESULT_ERROR, " | ".join(d for ok, d in res if not ok), None
    if len(outputs) != len(case.expected):
        return RESULT_ERROR, f"{len(outputs)} outputs, expected {len(case.expected)}", None
    if case.compare == "values_any_order":  # Top-k ties, the same values per row in any order
        res = []
        for o, e in zip(outputs, case.expected):
            o_, e_ = np.sort(np.asarray(o), axis=-1), np.sort(np.asarray(e), axis=-1)
            res.append(_equal(o_, e_))
        return (PASS, "", None) if all(ok for ok, _ in res) else (RESULT_ERROR, " | ".join(d for ok, d in res if not ok), None)
    check = _complex_ok if case.compare == "complex_unit" else _equal
    results = [check(o, e) for o, e in zip(outputs, case.expected)]
    if all(ok for ok, _ in results):
        return PASS, "", None
    for name, (setting, alt) in case.alternates.items():
        if all(_equal(o, a)[0] for o, a in zip(outputs, alt)):
            return PRECISION, f"output equals the '{name}' answer", setting
    return RESULT_ERROR, " | ".join(d for ok, d in results if not ok), None


def _lowp_variant(params):
    """The low-precision case's variant: path/kind/scale/output (FP8 from fp8_case, FP4 from fp4_case_params)."""
    from . import ops_catalog as oc
    path = params.get("path")
    try:
        if path and path.startswith("fp8"):
            kind, mode, out = oc.fp8_case(params)
            return f"{path}/{kind}/{mode}/{out}"
        if path == "fp4_e2m1":
            kind, mode = oc.fp4_case_params(params)
            return f"{path}/{kind}/{mode}/fp32"
    except Exception:
        pass
    return str(path)


def _path_dtype(params, op):
    """The precision path to pin for a case (TF32 switches etc.): only for dtypes that are Aritheia precision paths
    (a user operator's int32 or bool is not one)."""
    from .exact import PRECISION_PATHS
    d = params.get("dtype") if op.cross else None
    return d if d in PRECISION_PATHS else None


def implementation(backend, op):
    """(builder, not-applicable reason) of an operator on this backend (MLX builders live in mlx_ops)."""
    if backend.name == "torch":
        return op.torch, op.torch_na
    if backend.name == "mlx" and getattr(op, "user", False):  # A user operator's own MLX function
        return op.mlx_impl, (None if op.mlx_impl else "no MLX function given for this user operator")
    if backend.name == "mlx":
        from . import mlx_ops
        return mlx_ops.resolve(op)
    return op.jax, op.jax_na


MEMORY_FACTOR = 3.0   # device copies of the inputs, the outputs and library workspace, against the inputs' size
MEMORY_FRACTION = 0.9


def memory_short(backend, case):
    """On CUDA, {"need_mib", "free_mib"} when the case would not fit in the memory free now (memory free on the
    device plus memory PyTorch holds unused); None otherwise. Cards in data centres often run other work beside us."""
    dev = str(getattr(backend, "device", ""))
    if backend.name != "torch" or not dev.startswith("cuda"):
        return None
    try:
        t = backend.torch
        d = t.device(dev)
        free = t.cuda.mem_get_info(d)[0] + t.cuda.memory_reserved(d) - t.cuda.memory_allocated(d)
        need = MEMORY_FACTOR * sum(np.asarray(x).nbytes for x in case.inputs) + sum(np.asarray(x).nbytes for x in case.expected)
    except Exception:
        return None
    if need > MEMORY_FRACTION * free:
        return {"need_mib": round(need / 2**20, 1), "free_mib": round(free / 2**20, 1)}
    return None


MEMORY_TEXT = "SKIPPED_FOR_MEMORY: the case does not fit in the device memory free now (other processes may use this card)"


def run_case(backend, op, params, seed, mode, repeats=1):
    """One case in one mode -> dict (verdict, detail, ...); also returns the outputs of the first failing repeat."""
    impl, na = implementation(backend, op)
    if impl is None:
        return {"verdict": NA, "detail": na or "no implementation for this backend"}, None
    if "x64" in op.requires and not backend.x64 and not (backend.name == "mlx" and not op.name.endswith("_fp64")):
        return {"verdict": NA, "detail": ("MLX_FLOAT64_IS_CPU_ONLY" if backend.name == "mlx"
                                          else "requires 64-bit integers: JAX x64 is disabled in this pass")}, None
    if "ml_dtypes" in op.requires:
        try:
            import ml_dtypes  # noqa: F401
        except ImportError:
            return {"verdict": NA, "detail": "MISSING_ML_DTYPES: the host answer needs ml_dtypes for exact bf16/fp8 rounding, which is "
                                             "not installed (it is a required dependency: reinstall aritheia, or python -m pip install 'ml_dtypes>=0.5')"}, None
    # ask the implementation first, so a path that cannot run here (FP8/FP4 below their compute capability) does not
    # build its inputs and exact host answer only to discard them
    fn = impl(params, backend)
    if fn is None:
        return {"verdict": NA, "detail": na or "this parameter combination has no equivalent on this backend"}, None
    if isinstance(fn, str):  # the implementation probed the backend and states why it cannot run
        return {"verdict": NA, "detail": fn}, None
    rng = np.random.RandomState(seed)
    try:
        case = op.make(params, rng)
    except ValueError as exc:
        return {"verdict": INVALID, "detail": str(exc)}, None
    short = memory_short(backend, case)
    if short:
        return {"verdict": NA, "detail": MEMORY_TEXT, "memory": short, "desc": case.desc}, None
    extra = {}
    if getattr(op, "user", False) and case.compare == "exact":  # Would this case have a unique answer here?
        from . import operators as _U
        why, state = _U.exact_precondition(backend, params, case)
        if why:
            return {"verdict": NA, "detail": why, "desc": case.desc, "exact_precondition": state}, None
        extra["exact_precondition"] = state
    if case.compare == "bound" and getattr(case, "bound_source", None):
        extra["bound_source"] = case.bound_source
    first_bad = None
    worst = {"verdict": PASS, "detail": "", "desc": case.desc, **extra}
    ctx_dtype = _path_dtype(params, op)
    ctx_alg = params.get("conv_alg", "pinned" if backend.name == "torch" else "library_default")
    from . import isolated  # General process isolation, every case of the MLX backend is tried apart first
    if isolated.applies(backend.name) and not getattr(op, "user", False):
        spec = {"platform": backend.platform, "x64": bool(getattr(backend, "x64", False)), "op": op.name,
                "params": params, "mode": mode, "ctx_dtype": ctx_dtype, "ctx_alg": ctx_alg}
        if isolated.ended_abnormally("ops", spec, list(case.inputs)):
            if isolated.consistent_with_known(backend.platform, params.get("dtype", params.get("path")),
                                              op.name.startswith("matmul")):
                from .known_issues import describe as describe_known
                return {"verdict": KNOWN, "detail": isolated.KNOWN_TEXT, "desc": case.desc,
                        "known_issue": describe_known("KNOWN-7e", isolated.KNOWN_TEXT)}, None
            return {"verdict": ERROR, "detail": isolated.SKIP_TEXT, "desc": case.desc}, None
    for r in range(max(1, repeats)):
        try:
            with _path_ctx(backend, ctx_dtype, ctx_alg, getattr(op, 'reduced_reduction', None)):
                outputs = backend.run(fn, list(case.inputs), mode)
        except Exception as exc:
            from .fp4 import StageError as _StageError
            if op.name == "matmul_lowp" and (params.get("path") == "fp4_e2m1" or isinstance(exc, _StageError)):
                # FP4 and FP8 (fp8.py): only an exception of the library call itself may make a case
                # not applicable; anything raised by our own code is a runtime error with its type and location
                from .fp4 import LibraryError, describe, internal_error_text
                from .lowp import interface_error
                tag = "FP4" if params.get("path") == "fp4_e2m1" else "FP8"
                detail = describe(exc)
                if isinstance(exc, LibraryError):
                    reason = interface_error(exc)
                    return {"verdict": NA if reason else ERROR, "detail": reason or (f"{tag}_LIBRARY_ERROR: " + str(exc))[:1500],
                            "desc": case.desc, "error_detail": detail}, None
                return {"verdict": ERROR, "detail": f"{tag}_INTERNAL_ERROR: " + internal_error_text(exc)[:1500], "desc": case.desc,
                        "error_detail": detail}, None
            reason = not_applicable_reason(exc)
            if reason is None and op.name == "matmul_lowp":
                from .lowp import interface_error
                reason = interface_error(exc)
            if reason is None and op.category == "linalg":  # A numerically singular / indefinite input is refused
                low = str(exc).lower()
                if "singular" in low or "positive-definite" in low or "positive definite" in low:
                    reason = ("NOT_JUDGED: the backend refused a numerically singular or indefinite input (condition number "
                              "beyond 1/u of this format): " + " ".join(str(exc).split())[:200])
            return {"verdict": NA if reason else ERROR, "detail": reason or f"{type(exc).__name__}: {' '.join(str(exc).split())[:300]}",
                    "desc": case.desc}, None
        verdict, detail, setting = judge(case, outputs, family_of(backend))
        if getattr(case, "ratio", None) is not None and np.isfinite(case.ratio):
            worst["max_ratio"] = max(worst.get("max_ratio", 0.0), case.ratio)
        if verdict != PASS:
            worst = {"verdict": verdict, "detail": detail, "desc": case.desc, "repeat": r, **extra,
                     **({"max_ratio": worst["max_ratio"]} if "max_ratio" in worst else {})}
            if setting:
                worst["precision_setting"] = setting
            first_bad = outputs
            if verdict == RESULT_ERROR:
                from .known_issues import match_ops, describe as describe_known
                hit = match_ops(op.name, params, backend.name, case.inputs, outputs, case.expected,
                                device=getattr(backend, "platform", None) or getattr(backend, "device", None))
                if hit:  # The static conditions of a registered entry hold; the evidence comes after the run
                    worst["known_candidate"] = {"entry": hit[0], "detail": hit[1]}
                break
    if worst["verdict"] == PRECISION:
        # A precision-setting difference is run once more and that output judged by the same exact rule: the exact answer
        # of the declared precision or of another precision. Two exact answers need not agree bitwise; an output that
        # equals neither is a wrong result
        with _path_ctx(backend, ctx_dtype, ctx_alg, getattr(op, 'reduced_reduction', None)):
            again = backend.run(fn, list(case.inputs), mode)
        v2, d2, _ = judge(case, again, family_of(backend))
        if v2 not in (PASS, PRECISION):
            worst.update(verdict=RESULT_ERROR, detail=("the repeat equals neither the exact answer nor the exact answer of "
                                                       f"another precision: {d2} | first run: {worst['detail']}"))
            worst.pop("precision_setting", None)
            first_bad = again
    return worst, first_bad


def downgrade_reason(backend, op, params, seed, outputs):
    """(why a convolution's RESULT_ERROR is 'precondition not met', why it stays a result error) for a failing case.

    A convolution is judged exactly only where exactness is provable (platform_probe.direct_sum): PyTorch's own selection
    function names a direct sum of products for this case on a CUDA or CPU device; there it stays a result error,
    (None, None). Everywhere else the library selects the algorithm (cuDNN, oneDNN, MPS, XLA, MLX) or PyTorch names a
    transform algorithm, and this tool has no derived error bound for it, so a deviation is not judged, with two
    exceptions that hold for every algorithm and stay result errors: non-finite outputs of small finite integer inputs, and
    a deviation larger than the largest absolute mass S of the case's outputs (the sum of |x|*|w| over an output's terms).
    Any algorithm's error can be written e*S; a deviation above S means e > 1, a result with no information about the
    answer, which no rounding produces. The size of the deviation and, on CUDA, the kernel names the profiler saw are
    reported; neither decides."""
    from . import platform_probe as pp
    if op.name not in CONVOLUTION_OPS:
        return None, None
    case = op.make(params, np.random.RandomState(seed))
    x, w = case.inputs
    algo = None
    if backend.name == "torch":
        algo = pp.torch_conv_algorithm(backend, x.shape, w.shape, params.get("dtype", "fp32"), params.get("conv_alg", "pinned"),
                                       params.get("s", 1), params.get("pad", 0), params.get("d", 1))
        if pp.direct_sum(backend, algo):
            return None, None
        name = algo.get("backend") or "unknown"
        native = backend.device.startswith("cuda") or backend.device == "cpu"
        who = (f"PyTorch names the transform algorithm {name}" if name in pp.TRANSFORM_BACKENDS
               else f"PyTorch backend {name}" + ("" if native else f" on {backend.device}, which cannot be pinned")
               + (f"; the selection could not be read: {algo['error']}" if algo.get("error") else ""))
    else:
        who = {"jax": "XLA", "mlx": "MLX"}.get(backend.name, backend.name) + ", which cannot be pinned"
    worst = _largest_deviation(outputs, case.expected)
    if worst is None:
        return None, NON_FINITE_TEXT
    mass = _absolute_mass(params, case)
    if mass and worst > mass:
        return None, NO_INFORMATION_TEXT.format(dev=f"{worst:.3g}", mass=mass)
    text = NOT_JUDGED_TEXT.format(who=who) + DEVIATION_MARK + f"{worst:.3g}."
    if algo is not None and backend.device.startswith("cuda") and str(algo.get("backend")).startswith("Cudnn"):
        names = [_kernel_name(k) for k in algo.get("kernels") or []]
        text += (KERNELS_MARK + "; ".join(names[:4]) + ".") if names else NO_KERNELS
    return text, None


def _largest_deviation(outputs, expected):
    """The largest |output - exact answer| over a case's outputs; None if an output is not finite (or not of the answer's
    shape)."""
    worst = 0.0
    for o, e in zip(outputs, expected):
        o, e = np.asarray(o, np.float64), np.asarray(e, np.float64)
        if o.shape != e.shape or not np.all(np.isfinite(o)):
            return None
        if o.size:
            worst = max(worst, float(np.max(np.abs(o - e))))
    return worst


def _absolute_mass(params, case):
    """The largest absolute mass of the case's outputs: for each output the sum of |x_i| * |w_i| over its terms, exact in
    integers (an output of conv2d_reduce sums the masses of the convolution outputs it adds up). 0 when every product is 0,
    and then no deviation is above it: without a positive mass the zero-information test does not apply."""
    from .ops_catalog import conv_ref
    x, w = (np.abs(np.rint(np.asarray(a, np.float64))).astype(np.int64) for a in case.inputs)
    m = conv_ref(x, w, params.get("s", 1), params.get("d", 1), params.get("pad", 0), params.get("lhs_d", 1))
    if params.get("reduce"):
        m = m.sum(axis=tuple(params["reduce"]))
    return int(m.max()) if m.size else 0


def _kernel_name(name):
    """A CUDA kernel name without its return type and parameter list."""
    name = str(name)
    name = name[5:] if name.startswith("void ") else name
    return name.split("(", 1)[0].strip()


def not_judged_cases(result):
    """The convolution failures of one result that were not judged (precondition not met), from their own records."""
    return [dict(f, op=f.get("op") or name) for name, e in (result.get("ops") or {}).items() if name in CONVOLUTION_OPS
            for f in e.get("failures") or [] if f.get("verdict") == PRECONDITION]


def not_judged_warning(results):
    """The one warning for what was observed but not judged in one or more results (an `ops` run, or every step of
    `aritheia run`): a heading and a few lines of plain text, or [] when there is nothing. It changes no verdict,
    conclusion or exit code; the per-case details are in report.json and report.html."""
    from .platform_probe import NON_NAIVE, NOT_JUDGED_ROW
    count, worst, kernels, rows, backend = 0, None, [], [], {}
    for r in results:
        backend = backend or (r.get("backend") or {})
        count += sum(c.get(PRECONDITION, 0) for name, e in (r.get("ops") or {}).items() if name in CONVOLUTION_OPS
                     for c in e.get("by_mode", {}).values())
        for f in not_judged_cases(r):
            text = str(f.get("detail") or "")
            if DEVIATION_MARK in text:
                value = text.split(DEVIATION_MARK, 1)[1].split(". ", 1)[0].rstrip(".")
                worst = max(worst or 0.0, float(value))
            if KERNELS_MARK in text:
                for k in text.split(KERNELS_MARK, 1)[1].split(". ", 1)[0].rstrip(".").split("; "):
                    if k and k not in kernels:
                        kernels.append(k)
        for row in r.get("platform") or []:
            path = str(row.get("path") or "")
            for policy in ("library default", "library_default", "pinned"):
                path = path.replace(f"[{policy}]", f"({policy.replace('_', ' ')})")
            recorded = ((row.get("algorithm") or {}).get("verdict") == NON_NAIVE
                        or str(row.get("conclusion") or "").startswith(NOT_JUDGED_ROW))
            if recorded and path not in rows:
                rows.append(path)
    if not count and not rows:
        return []
    device = str(backend.get("device") or "")
    torch_native = backend.get("backend") == "torch" and (device.startswith("cuda") or device == "cpu")
    lines = ["Warning: some convolution results were not judged",
             "  Some convolution results differ slightly from the exact integer answer on paths where the library chooses the "
             "algorithm. Aritheia has no derived error bound for those algorithms, so these cases are not judged; a "
             "difference so large that the result carries no information about the answer is still reported as a result "
             "error. Such differences are usually normal rounding of transform algorithms (FFT, Winograd) and do not "
             "necessarily indicate a problem."]
    if count:
        line = f"  {count:,} case(s), largest difference " + ("not recorded" if worst is None else f"{worst:.3g}")
        if backend.get("backend") == "torch" and device.startswith("cuda"):
            line += ("; kernels the profiler saw: " + ", ".join(kernels[:4])) if kernels else "; no kernel names were captured"
        lines.append(line + ".")
    if rows:
        lines.append("  The platform measurement also recorded differences it does not judge on " + ", ".join(rows) + ".")
    lines.append("  Shapes that PyTorch runs as a direct sum (the pinned algorithm) are checked exactly." if torch_native
                 else "  This backend cannot pin its convolution algorithm, so these differences are not judged here.")
    lines.append("  This changes neither the conclusion nor the exit code. Details are in report.json and report.html.")
    return lines


def case_path_key(op, params):
    """platform_probe key of the path a multiply-add case runs on (None for other operators)."""
    from .platform_probe import path_key
    if op.name in MATMUL_OPS:
        return path_key("matmul", params.get("dtype", "fp32"))
    if op.name in CONV_OPS:
        return path_key("conv", params.get("dtype", "fp32"), params.get("conv_alg", "library_default"))
    return None


def _strip(axes, names):
    """The op's shape axes without the crossed axes."""
    if not names:
        return axes
    return shapes.Axes(numeric={k: v for k, v in axes.numeric.items() if k not in names},
                       categorical={k: v for k, v in axes.categorical.items() if k not in names},
                       base={k: v for k, v in axes.base.items() if k not in names},
                       values={k: v for k, v in axes.values.items() if k not in names})


def suite_catalog(suite="exact"):
    """exact (operator checks), rounding (three-layer rounding checks), linalg or all."""
    from .linalg_catalog import catalog as linalg
    from .ops_catalog import catalog
    from .rounding_catalog import catalog as rounding
    if suite not in ("exact", "rounding", "linalg", "all"):
        raise ValueError("suite must be exact, rounding, linalg or all")
    return ((catalog() if suite in ("exact", "all") else []) + (rounding() if suite in ("rounding", "all") else [])
            + (linalg() if suite in ("linalg", "all") else []))


KEPT_POINTS = "kept_points_v1.json"
USER_CASE_LIMIT = {"quick": 64, "standard": 256, "full": 1024}  # cases per user operator unless --max-cases is given
_KEPT = {}


def kept_points(op_name, level):
    """Every shape point this operator ran in earlier builds at this level ("cuda": its CUDA-only large points),
    from assets/kept_points_v1.json."""
    if not _KEPT:
        doc = json.loads((Path(__file__).parent / "assets" / KEPT_POINTS).read_text(encoding="utf-8"))
        bits = {"quick": 1, "standard": 2, "full": 4, "cuda": 8}
        for name, d in doc["ops"].items():
            pts = [{k: (tuple(v) if isinstance(v, list) else v) for k, v in zip(d["keys"], vals) if v is not None}
                   for vals in d["points"]]
            _KEPT[name] = {lv: [p for p, m in zip(pts, d["levels"]) if m & b] for lv, b in bits.items()}
    return [dict(p) for p in _KEPT.get(op_name, {}).get(level, [])]


def shape_points(op, level, mode_sel="sweep", device="", max_cases=None, run_seed=0, random_count=24):
    """(points, large, cut): the shape points of one operator in run order, before the crossed paths and the validity
    rule; the keys of the CUDA-only large points; and the points a case limit left out. Sweep: the operator's own
    ordered list (matmul_coverage), or the plan of shapes.py: the sweep, the dense grid in standard and full, and the kept
    points of earlier builds spread evenly through them. A case limit (max_cases, or USER_CASE_LIMIT for a user
    operator) cuts the list; on CUDA the large points (the operator's and the kept ones) follow."""
    shape_axes = _strip(op.axes, set(op.cross))
    if getattr(op, "points_fn", None):  # An explicit, ordered point list (matmul_coverage), kept points included
        points = [dict(q) for q in op.points_fn(level, device)]
    elif mode_sel == "sweep":
        points = shapes.sweep(shape_axes, level, seed=shapes.seed_for("plan", op.name))
        if op.grid and level != "quick":  # The operator's dense grid
            spec = ({k: v for k, v in op.grid.items() if k not in op.cross} if isinstance(op.grid, dict)
                    else [g for g in op.grid if g not in op.cross])
            points = shapes.interleave(points, shapes.grid(shape_axes, spec))
        points = shapes.interleave(points, kept_points(op.name, level))
    else:
        points = [p["params"] for p in shapes.random_points(shape_axes, run_seed, random_count)]
    limit = max_cases or (USER_CASE_LIMIT.get(level) if getattr(op, "user", False) else None)
    cut = []
    if mode_sel == "sweep" and limit and not getattr(op, "points_fn", None) and len(points) > limit:
        cut, points = points[limit:], points[:limit]
    large = set()
    if str(device).startswith("cuda"):  # Large-shape scan
        big = shapes.interleave([dict(q) for q in op.cuda_points], kept_points(op.name, "cuda"))
        for q in (op.large_order(big) if getattr(op, "large_order", None) else big):
            points.append(dict(q))
            large.add(json.dumps(q, sort_keys=True))
    return points, large, cut


def run_ops(job, backend, out: Path, emit) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    from . import operators as _uops  # User operators (aritheia.operators), registered in this process
    for path in job.get("plugins") or []:
        if path not in _uops.LOADED:  # paths are never reported: only file names and SHA-256 (operators.SOURCES)
            _uops.load_plugin(path)
            _uops.LOADED.add(path)
    catalog_ops = suite_catalog(job.get("suite", "exact")) + _uops.registered()
    ops = [op for op in catalog_ops if (job.get("ops") in (None, "all") or op.name in job["ops"]
                                        or (job.get("ops") == "user" and getattr(op, "user", False)))
           and (not job.get("categories") or op.category in job["categories"] or getattr(op, "user", False))]
    if job.get("only_requires"):
        ops = [op for op in ops if set(job["only_requires"]) & set(op.requires)]
    if job.get("skip_requires"):
        ops = [op for op in ops if not set(job["skip_requires"]) & set(op.requires)]
    if backend.name in ("torch", "mlx"):  # JAX-only x64 twins (PyTorch and MLX run FP64 in the main operator)
        ops = [op for op in ops if not (op.torch is None and "x64" in op.requires and op.name.endswith("_fp64"))]
    mode_sel = job.get("shape_mode", "sweep")
    level = job.get("level", "standard")
    run_seed = int(job.get("seed", 0))
    budget = int(job.get("budget", 2 ** 24))
    max_cases = int(job["max_cases_per_op"]) if job.get("max_cases_per_op") else None  # None: the whole plan
    repeats = int(job.get("repeats", 1))
    modes = [m for m in backend.modes if not job.get("modes") or m in job["modes"]]
    summary = {"schema": "aritheia.ops-result.v1", "generator": GENERATOR, "shape_table": shapes.SHAPE_TABLE,
               "backend": backend.info(), "shape_mode": mode_sel, "level": level, "seed": run_seed, "budget": budget,
               "modes": modes, "repeats": repeats, "ops": {}, "failures": [], "status": "RUNNING",
               "statements": {"systematic": STATEMENT_SWEEP}}
    failures_dir = out / "failures"
    saved = 0
    t0 = time.monotonic()
    from . import platform_probe
    try:
        summary["platform"] = platform_probe.measure(backend, modes, level) if job.get("platform_probe", True) else []
    except Exception as exc:
        summary["platform"] = [{"error": f"{type(exc).__name__}: {exc}"[:200]}]
    if job.get("throughput") in ("large", "all"):  # Observed throughput, recorded only (never judged)
        from . import throughput as TP
        try:
            summary["throughput"] = TP.measure(backend.name, getattr(backend, "device", None), backend,
                                               "quick" if job["throughput"] == "large" else "standard")
        except Exception as exc:
            summary["throughput"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}", "statement": TP.STATEMENT}
    from . import ops_catalog as _oc  # FP8 cases use the accumulator width measured in this run (else +/-1 data)
    from . import operators as _Uops  # Measured accumulation widths only tighten the user exact precondition
    _Uops.PLATFORM_ACC.clear()
    for r in summary["platform"]:
        if r.get("kind") == "matmul" and r.get("accumulation_bits") and r.get("declared") in _Uops.FORMAT_BITS:
            d_ = r["declared"]
            _Uops.PLATFORM_ACC[d_] = min(int(r["accumulation_bits"]), _Uops.PLATFORM_ACC.get(d_, 99))
    _oc.FP8_ACC.clear()
    for r in summary["platform"]:
        if str(r.get("key", "")).startswith("matmul_lowp:fp8") and r.get("accumulation_bits"):
            _oc.FP8_ACC[r["declared"]] = int(r["accumulation_bits"])
    # The rounding / linear-algebra bounds assume IEEE fp32 division and sqrt and FN_ULPS-accurate functions;
    # measure that premise on this device first (arith_precheck), per execution mode
    skip_bounds = {}
    if any(op.category in ("rounding", "linalg") for op in ops):
        from . import arith_precheck
        summary["arithmetic_precheck"] = {}
        for m in modes:
            try:
                pc = arith_precheck.check(backend, m)
            except Exception as exc:
                pc = {"verdict": arith_precheck.NOT_CONCLUSIVE, "why": f"pre-check could not run: {type(exc).__name__}: {str(exc)[:120]}",
                      "items": {}}
            summary["arithmetic_precheck"][m] = pc
            basic_outside = pc.get("basic_verdict", pc["verdict"]) == arith_precheck.OUTSIDE
            if pc["verdict"] == arith_precheck.OUTSIDE or basic_outside:
                # rounding: its bounds assume correctly rounded division and square root as well as the elementary
                # functions; division and square root outside the model are enough (TorchTPU 0.2.0 on a Google TPU:
                # x/x, x/1 and sqrt(x^2) were reported as 273 result errors although the pre-check had measured them)
                skip_bounds[(m, "rounding")] = arith_precheck.NOT_JUDGED.format(why=pc["why"])
            if pc.get("basic_verdict", pc["verdict"]) == arith_precheck.OUTSIDE:  # linalg: division and square root only
                skip_bounds[(m, "linalg")] = arith_precheck.NOT_JUDGED.format(why=pc["why"])
    save_json(out / "ops.json", summary)
    from .attribution import Groups
    attr_groups, attr_failed = Groups(), []
    shrunk = {}
    for op in ops:
        points, large, cut = shape_points(op, level, mode_sel, str(getattr(backend, "device", "")), max_cases, run_seed,
                                          int(job.get("random_count", 24)))
        entry = {"category": op.category, "note": op.note, "cases": 0,
                 "layer": getattr(op, "layer", None),
                 "by_mode": {m: {} for m in modes}, "failures": [], "not_applicable": None}
        combos = [{}]
        if op.cross:  # Every shape case runs on every crossed path the backend supports
            import itertools
            names = list(op.cross)
            combos, run_paths, not_run = [], [], {}
            for values in itertools.product(*(op.cross[n] for n in names)):
                combo = dict(zip(names, values))
                support = getattr(backend, "op_path_support", None)
                from .exact import PRECISION_PATHS as _PP
                d_ = combo.get("dtype")
                why = support(d_ if d_ in _PP else None, combo.get("conv_alg")) if support else None
                label = " / ".join(str(v) for v in values)
                if why:
                    not_run[label] = why
                else:
                    combos.append(combo)
                    run_paths.append(label)
            entry["paths"] = {"run": run_paths, "not_run": not_run}
            points = [dict(p, **c) for p in points for c in combos]
        if cut:  # Points beyond the case limit: counted as skipped for the budget, on every mode and path
            entry["case_limit"] = {"limit": max_cases or USER_CASE_LIMIT.get(level), "shape_points_not_run": len(cut)}
            cut_x = [dict(p_, **c) for p_ in cut for c in combos]
            if op.valid:
                cut_x = [q for q in cut_x if op.valid(q)]
            for m in modes:
                for q in cut_x:
                    entry["by_mode"][m][SKIPPED] = entry["by_mode"][m].get(SKIPPED, 0) + 1
                    bp = entry.setdefault("by_path", {}).setdefault(str(q.get("path") or q.get("dtype") or q.get("idx") or "-"), {})
                    bp[SKIPPED] = bp.get(SKIPPED, 0) + 1
                    if op.name == "matmul_lowp":
                        bv = entry.setdefault("by_variant", {}).setdefault(_lowp_variant(q), {})
                        bv[SKIPPED] = bv.get(SKIPPED, 0) + 1
        summary["ops"][op.name] = entry
        results_by_mode = {m: [] for m in modes}
        op_t0 = time.monotonic()
        if op.valid:
            points = [p for p in points if op.valid(p)]  # shapes outside the path's shape rule are not generated
        share = (getattr(op, "time_share", None) or {}).get(level)
        if job.get("time_share_s") is not None and share is not None:
            share = float(job["time_share_s"])
        from .isolated import seconds_spent  # Separate-process trials (MLX only) do not use up a time share
        trial0 = seconds_spent()
        for params in points:
            if share is not None and time.monotonic() - op_t0 - (seconds_spent() - trial0) > share:  # Later points are not run
                entry["time_share"] = {"seconds": share, "stopped_after_cases": entry["cases"], "points_total": len(points)}
                break
            is_large = json.dumps({k: v for k, v in params.items() if k not in op.cross}, sort_keys=True) in large
            cost = op.cost(params) if op.cost else 0
            if cost > (max(budget, op.cuda_budget or 0) if is_large else budget):
                for m in modes:
                    entry["by_mode"][m][SKIPPED] = entry["by_mode"][m].get(SKIPPED, 0) + 1
                    bp = entry.setdefault("by_path", {}).setdefault(str(params.get("path") or params.get("dtype") or params.get("idx") or "-"), {})
                    bp[SKIPPED] = bp.get(SKIPPED, 0) + 1
                    if op.name == "matmul_lowp":
                        bv = entry.setdefault("by_variant", {}).setdefault(_lowp_variant(params), {})
                        bv[SKIPPED] = bv.get(SKIPPED, 0) + 1
                continue
            seed = case_seed(op.name, params, run_seed if mode_sel == "random" else "sweep")
            entry["cases"] += 1
            if getattr(op, "points_fn", None):  # What the coverage cases reached
                cov = entry.setdefault("coverage", {"k": set(), "layouts": set(), "partitions": set(), "shapes": set(),
                                                    "paths": set()})
                cov["k"].add(params["k"]); cov["layouts"].add(f"A {params['layout_a']} / B {params['layout_b']}")
                cov["partitions"].add(params["partition"]); cov["shapes"].add(f"{params['m']}x{params['n']}")
                cov["paths"].add(params.get("dtype"))
            for m in modes:
                if backend.name == "jax" and m not in op.modes:
                    continue
                if backend.name == "mlx" and {"compiled": "jit"}.get(m, m) not in op.modes:
                    continue
                if (m, op.category) in skip_bounds:
                    res, bad_outputs = {"verdict": NA, "detail": skip_bounds[(m, op.category)]}, None
                else:
                    t_case = time.monotonic()
                    res, bad_outputs = run_case(backend, op, params, seed, m, max(repeats, op.cuda_repeats) if is_large else repeats)
                    t_case = time.monotonic() - t_case
                    slow = entry.setdefault("slowest_cases", [])  # Where an operator's time goes (top 5)
                    if len(slow) < 5 or t_case > slow[-1]["seconds"]:
                        slow.append({"seconds": round(t_case, 3), "mode": m, "verdict": res["verdict"],
                                     "params": {k: v_ for k, v_ in params.items()}})
                        slow.sort(key=lambda x: -x["seconds"])
                        del slow[5:]
                v = res["verdict"]
                if getattr(op, "user", False):  # Exact precondition and bound source, counted per operator
                    st_ = res.get("exact_precondition")
                    if st_:
                        ep = entry.setdefault("exact_precondition", {})
                        ep[st_] = ep.get(st_, 0) + 1
                    src_ = res.get("bound_source")
                    if src_:
                        bs = entry.setdefault("bound_sources", {})
                        bs[src_] = bs.get(src_, 0) + 1
                        if src_ == "user" and v in (BOUND, RESULT_ERROR):
                            res["detail"] = ("violates the bound declared by the user (the user's bound, not a bound derived "
                                             "by this tool): " + str(res.get("detail", "")))
                key = case_path_key(op, params)
                if key:
                    res["path_key"] = key
                not_judged = None
                if v == RESULT_ERROR and bad_outputs is not None and op.name in CONVOLUTION_OPS:
                    why, error = downgrade_reason(backend, op, params, seed, bad_outputs)
                    if why and res.get("known_candidate"):
                        # A registered entry's conditions and output signature hold: the attribution decides, and a
                        # failure it does not confirm is not judged either (_settle_not_judged)
                        not_judged = why
                    elif why:
                        v = res["verdict"] = PRECONDITION
                        res["detail"] = why + " " + res["detail"]
                    elif error:  # No information left, or non-finite: a result error whatever the algorithm
                        res["detail"] = error + " " + res["detail"]
                entry["by_mode"][m][v] = entry["by_mode"][m].get(v, 0) + 1
                if getattr(op, "user", False) and v != NA:  # The size range a user operator really ran
                    from . import operators as _U
                    sz, basis = _U.case_size(op, params)
                    if sz is not None and sz > entry.get("_max_size", (-1, None))[0]:
                        entry["_max_size"] = (sz, basis)
                    if v not in (SKIPPED, INVALID):  # The range of every numeric axis that cases really ran
                        rng_ = entry.setdefault("_axis_tested", {})
                        for a in op.axes.numeric:
                            if isinstance(params.get(a), (int, float)) and not isinstance(params.get(a), bool):
                                lo_hi = rng_.setdefault(a, [params[a], params[a]])
                                lo_hi[0], lo_hi[1] = min(lo_hi[0], params[a]), max(lo_hi[1], params[a])
                # Verdict counts per precision path (dtype or path) for every operator, and for matmul_lowp per
                # variant (path / data kind / scale / output), so "how many FP8 rich cases ran" can be answered
                pkey = params.get("path") or params.get("dtype") or params.get("idx") or "-"
                bp = entry.setdefault("by_path", {}).setdefault(str(pkey), {})
                bp[v] = bp.get(v, 0) + 1
                if op.name == "matmul_lowp":
                    vkey = _lowp_variant(params)
                    bv = entry.setdefault("by_variant", {}).setdefault(vkey, {})
                    bv[v] = bv.get(v, 0) + 1
                if v == NA and entry["not_applicable"] is None:
                    entry["not_applicable"] = res["detail"]
                if v == NA:  # Every not-applicable / not-judged reason with its count, by dtype
                    key = (f"{params['dtype']}: " if "dtype" in params else "") + str(res.get("detail"))[:200]
                    entry.setdefault("na_reasons", {})[key] = entry.setdefault("na_reasons", {}).get(key, 0) + 1
                if "max_ratio" in res:
                    mr = entry.setdefault("max_ratio", {})
                    if res["max_ratio"] >= mr.get(m, {}).get("ratio", -1):
                        mr[m] = {"ratio": res["max_ratio"], "params": params}
                if v in (PASS, RESULT_ERROR):
                    results_by_mode[m].append((params, v == RESULT_ERROR))
                if v == KNOWN and res.get("known_issue"):  # A case-time known issue (KNOWN-7e: not run, crashes)
                    k_id = res["known_issue"]["entry"]
                    grp = summary.setdefault("known_issues", {}).setdefault(
                        k_id, {**{x: y for x, y in res["known_issue"].items() if x != "detail"}, "count": 0})
                    grp["count"] += 1
                    grp.setdefault("first", {"op": op.name, "mode": m, "params": params, "detail": res["known_issue"].get("detail")})
                if v in (RESULT_ERROR, PRECISION, ERROR, PRECONDITION, SELF_DIFF, BOUND, KNOWN):
                    rec = {"op": op.name, "category": op.category, "mode": m, "params": params, "seed": seed, **res}
                    shrink_key = (op.name, params.get("dtype") or params.get("path"), m)
                    if v == RESULT_ERROR and job.get("shrink", True) and shrunk.get(shrink_key, 0) >= int(job.get("shrink_per_group", 3)):
                        # shrinking every failure of a card with a hardware fault would dominate the run; the first few of
                        # each operator and path are shrunk, the rest are recorded as is
                        rec["minimal_params"] = None
                        rec["shrink_note"] = "not shrunk: the first failures of this operator and path were (limit)"
                    elif v == RESULT_ERROR and job.get("shrink", True):
                        shrunk[shrink_key] = shrunk.get(shrink_key, 0) + 1
                        def still_fails(trial, m=m):
                            if op.cost and op.cost(trial) > budget:
                                return False
                            r2, _ = run_case(backend, op, trial, case_seed(op.name, trial, run_seed if mode_sel == "random" else "sweep"),
                                             m, max(repeats, int(job.get("shrink_repeats", 2))))
                            return r2["verdict"] == RESULT_ERROR
                        minimal, trace = shapes.shrink(params, op.axes, still_fails, budget=lambda tr: not op.cost or op.cost(tr) <= budget)
                        rec["minimal_params"] = minimal
                        rec["minimal_seed"] = case_seed(op.name, minimal, run_seed if mode_sel == "random" else "sweep")
                        rec["shrink_steps"] = len(trace)
                    if saved < int(job.get("max_saved_failures", 30)) and (bad_outputs is not None or v == ERROR):
                        # A runtime error has no outputs, but its first_failure.json (parameters, seed, error detail)
                        # is saved too, so a remote run can be diagnosed from the files
                        folder = failures_dir / f"{len(summary['failures']):04d}-{op.name}-{m}"
                        folder.mkdir(parents=True, exist_ok=True)
                        meta = {"schema": FAILURE_SCHEMA, "generator": GENERATOR, "backend": backend.info(), **rec,
                                **({"plugin": dict(getattr(op, "source", {}) or {})} if getattr(op, "user", False) else {}),
                                "seed_source": "random" if mode_sel == "random" else "sweep", "run_seed": run_seed}
                        save_json(folder / "first_failure.json", meta)
                        if bad_outputs is not None:
                            np.savez_compressed(folder / "first_failure.npz", **{f"out{i}": np.asarray(o) for i, o in enumerate(bad_outputs)})
                        rec["evidence"] = str(folder.relative_to(out))
                        saved += 1
                    entry["failures"].append(rec)
                    summary["failures"].append({k: rec[k] for k in ("op", "category", "mode", "verdict", "params", "path_key", "shrink_note") if k in rec}
                                               | {"minimal_params": rec.get("minimal_params"), "detail": str(rec.get("detail", ""))[:300]})
                    if v == RESULT_ERROR:  # Kept for the attribution after the run (outputs only for a bounded number)
                        group = f"{op.name}@{params.get('dtype') or params.get('path') or ''}@{m}"
                        f_rec = {"op": op, "params": params, "seed": seed, "mode": m, "group": group, "rec": rec,
                                 "flat": summary["failures"][-1], "entry": entry, "candidate": res.get("known_candidate")}
                        if not_judged:  # Where it is counted, so that an unconfirmed entry can be undone
                            f_rec.update(not_judged=not_judged, path=str(pkey), results=results_by_mode,
                                         slot=len(results_by_mode[m]) - 1)
                        if attr_groups.take(group):
                            f_rec["outputs"] = bad_outputs
                        attr_failed.append(f_rec)
                emit({"event": "ops_case", "op": op.name, "mode": m, "verdict": v, "params": params, "path": res.get("path_key"),
                      "detail": str(res.get("detail") or "")[:300] if v != PASS else ""})
        entry["seconds"] = round(time.monotonic() - op_t0, 2)
        if isinstance(entry.get("coverage"), dict):  # JSON-friendly, sorted
            entry["coverage"] = {k_: sorted(v_, key=str) for k_, v_ in entry["coverage"].items()}
            entry["coverage"]["cases"] = entry["cases"]
        entry["attribution"] = shape_attribution(op, results_by_mode)
        save_json(out / "ops.json", summary)
    if attr_failed and job.get("attribution", True):
        try:
            attribute_ops(summary, backend, attr_failed, emit)
        except Exception as exc:  # attribution must never lose the run's own results
            summary["attribution"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    for f in attr_failed:  # Kept for a registered entry that no attribution confirmed (not run, or failed)
        if f.get("not_judged") and not f.get("settled") and (f.get("result") or {}).get("class") != KNOWN:
            _settle_not_judged(f)
    escalate_bounds(summary)
    split_user_ops(summary, ops)
    summary["seconds"] = round(time.monotonic() - t0, 2)
    summary["totals"] = totals(summary)
    summary["attention"] = [{"path": r["path"], "mode": r.get("mode"), "reasons": r["attention"]}
                            for r in platform_probe.attention_rows(summary.get("platform") or [])]
    known_rows = platform_known_issues(summary)
    summary["status"] = overall_status(summary["totals"]["all"], summary["attention"], known_rows=known_rows)
    if "user_ops" in summary:  # Separate conclusions, one combined status (exit code) that says where it comes from
        summary["builtin_status"] = summary["status"]
        summary["user_status"] = overall_status(summary["user_totals"], [])
        summary["status"] = worst_status(summary["builtin_status"], summary["user_status"])
    save_json(out / "ops.json", summary)
    return summary


STATUS_ORDER = ("NUMERICAL_ANOMALY_DETECTED", "NEEDS_ATTENTION", "INCOMPLETE", "BOUND_NOT_CONFIRMED", KNOWN, "NO_ANOMALY_OBSERVED")


def worst_status(*statuses):
    present = [s for s in statuses if s]
    return min(present, key=lambda s: STATUS_ORDER.index(s) if s in STATUS_ORDER else 2) if present else "INCOMPLETE"


USER_STATEMENT = ("User operators are the user's own code and reference answers, run on this machine. Their results are "
                  "reported apart from the built-in operators and never leave the machine (no contribution, no upload). "
                  "A pass applies to the listed operators, shapes, dtypes and software versions only.")


def split_user_ops(summary, ops):
    """Move user operators' entries and failures out of the built-in result (result.user_ops)."""
    from . import operators as U
    names = {op.name for op in ops if getattr(op, "user", False)}
    if not names:
        return
    summary["user_ops"] = {n: summary["ops"].pop(n) for n in list(summary["ops"]) if n in names}
    for op in ops:
        if op.name in summary["user_ops"]:
            e = summary["user_ops"][op.name]
            e["interface"] = U.INTERFACE
            tested = e.pop("_axis_tested", {})
            e["axis_ranges"] = {a: {"declared": list(op.axes.numeric[a]), "tested": tested.get(a)} for a in op.axes.numeric}
            e["axes_short_of_declared"] = [a for a, r in e["axis_ranges"].items()
                                           if r["tested"] is None or r["tested"][1] < r["declared"][1]
                                           or r["tested"][0] > r["declared"][0]]
            mx_, basis = e.pop("_max_size", (None, None))
            if mx_ is not None:
                e["max_case_size"] = {"size": mx_, "basis": basis}
                hint = U.shape_range_hint(op, mx_, basis, int(summary.get("budget") or 0))
                if hint:
                    e["shape_range_hint"] = hint
            e["self_check"] = getattr(op, "self_check", {"done": False, "detail": "not registered through register_operator"})
            if getattr(op, "source", None):
                e["source"] = dict(op.source)
    summary["user_failures"] = [f for f in summary["failures"] if f.get("op") in names]
    summary["failures"] = [f for f in summary["failures"] if f.get("op") not in names]
    t = {}
    for e in summary["user_ops"].values():
        for counts in e["by_mode"].values():
            for v, c in counts.items():
                t[v] = t.get(v, 0) + c
    summary["user_totals"] = t
    summary["plugins"] = [{k: v for k, v in src.items() if k in ("file", "sha256", "operators", "kernel_files", "integrity")}
                          for src in U.SOURCES]
    summary["user_statement"] = USER_STATEMENT


def platform_known_issues(summary):
    """Platform rows below the declared precision that match a registered entry: added to known_issues; returns
    their number (each such row makes the run at least KNOWN_SOFTWARE_STACK_ISSUE)."""
    rows = [r for r in summary.get("platform") or [] if r.get("known_issue")]
    summary["precision_below_declared"] = [{"path": r["path"], "mode": r.get("mode"), "texts": r["precision_below_declared"],
                                            "entry": (r.get("known_issue") or {}).get("entry")}
                                           for r in summary.get("platform") or [] if r.get("precision_below_declared")]
    for r in rows:
        k = r["known_issue"]
        grp = summary.setdefault("known_issues", {}).setdefault(k["entry"], {**{x: v for x, v in k.items() if x != "detail"}, "count": 0})
        grp["count"] += 1
        grp.setdefault("first", {"platform_row": r["path"], "mode": r.get("mode"), "detail": k.get("detail")})
    return len(rows)


def shape_attribution(op, results_by_mode):
    """'Fails when' per mode: the parameter predicates that separate an operator's failing cases from its passing ones."""
    axes = op.axes if not op.cross else shapes.Axes(
        numeric=op.axes.numeric, values=op.axes.values, base=op.axes.base,
        categorical={**op.axes.categorical, **{k: list(v) for k, v in op.cross.items()}})
    return {m: shapes.attribute(axes, [r for r in rs if r is not None]) for m, rs in results_by_mode.items()
            if any(r[1] for r in rs if r is not None)}


def _settle_not_judged(f):
    """A convolution failure kept for a registered known issue that the attribution did not confirm: it is not judged
    (precondition not met), like every other deviation where exactness is not provable."""
    entry, m = f["entry"], f["mode"]
    for counts in (entry["by_mode"][m], entry["by_path"][f["path"]]):
        counts[RESULT_ERROR] -= 1
        if not counts[RESULT_ERROR]:
            counts.pop(RESULT_ERROR)
        counts[PRECONDITION] = counts.get(PRECONDITION, 0) + 1
    for r in (f["rec"], f["flat"]):
        r["verdict"] = PRECONDITION
        r["detail"] = f["not_judged"] + " " + str(r.get("detail", ""))
    f["flat"]["detail"] = f["flat"]["detail"][:300]
    f["results"][m][f["slot"]] = None  # No longer a failure for the 'fails when' summary
    entry["attribution"] = shape_attribution(f["op"], f["results"])
    f["settled"] = True


def attribute_ops(summary, backend, failed, emit):
    """Attribution of RESULT_ERROR cases (attribution.py). Only the registered entries under their evidence rule
    change a verdict (to KNOWN_SOFTWARE_STACK_ISSUE); every other conclusion is added to the failure as information."""
    from . import attribution as AT
    from . import known_issues as KI
    plat = getattr(backend, "platform", None) or getattr(backend, "device", "unknown")
    other_name = AT.other_device(backend.name, plat)
    other, other_why = None, (None if other_name else "no second device on this machine")
    if other_name:
        try:
            from .backends import make_backend
            other = make_backend(backend.name, other_name, x64=getattr(backend, "x64", False))
        except Exception as exc:
            other_name, other_why = None, f"could not open {other_name}: {type(exc).__name__}"
    results, by_group = [], {}
    for f in failed:
        if "outputs" not in f:
            continue
        op, params, seed, m, orig = f["op"], f["params"], f["seed"], f["mode"], f["outputs"]
        table = [AT.table_row("original", plat, params.get("dtype"), 1, 1, True)]
        rep = []
        for _ in range(AT.REPEATS):
            r2, o2 = run_case(backend, op, params, seed, m, 1)
            rep.append((r2["verdict"] == RESULT_ERROR, o2 if r2["verdict"] == RESULT_ERROR else None))
        rs = AT.runs_summary(orig, rep)
        table.append(AT.table_row("repeat", plat, params.get("dtype"), rs["runs"], rs["failed"], rs["bitwise_identical"]))
        cross = {"device": None, "why": other_why}
        # A CUDA tensor-core scan point ran under the operator's CUDA budget; compare it with that budget (capped
        # at MAX_CROSS_WORK), not the ordinary case budget, or every scan failure stays unattributed and splits its group
        allowed = summary.get("budget") or 0
        if params.get("scan") and op.cuda_budget:
            allowed = min(max(allowed, op.cuda_budget), AT.MAX_CROSS_WORK)
        if other is not None and op.cost and allowed and op.cost(params) > allowed:
            cross["why"] = f"too large to re-run on {other_name} (above the case budget it ran under)"
        elif other is not None:
            cr = []
            for _ in range(AT.CROSS_RUNS):
                r3, o3 = run_case(other, op, params, seed, m, 1)
                if r3["verdict"] not in (PASS, RESULT_ERROR):
                    cross["why"] = f"{other_name}: {r3['verdict']} ({str(r3.get('detail'))[:120]})"
                    cr = []
                    break
                cr.append((r3["verdict"] == RESULT_ERROR, o3 if r3["verdict"] == RESULT_ERROR else None))
            if cr:
                cross = {"device": other_name, **AT.runs_summary(orig, cr, across_devices=True)}
                table.append(AT.table_row("other device", other_name, params.get("dtype"), cross["runs"], cross["failed"],
                                          cross["bitwise_identical"]))
        nb = AT.neighbour_path(params.get("dtype"), plat) if "dtype" in params else None
        if nb and nb in (op.cross or {}).get("dtype", ()):
            r4, _ = run_case(backend, op, dict(params, dtype=nb), seed, m, 1)
            if r4["verdict"] in (PASS, RESULT_ERROR):
                table.append(AT.table_row("wider path", plat, nb, 1, int(r4["verdict"] == RESULT_ERROR), None))
        cand = f.get("candidate")
        ent = KI.entry(cand["entry"]) if cand else None
        ev = None
        if ent and cand["entry"] == "KNOWN-8":  # Reproduced on this device, or not matched
            ev = KI.reproduce_tail_drop(backend.torch, backend.device, params["dtype"], params["m"], params["k"], params["n"],
                                        params.get("layout_a", "contiguous"), params.get("layout_b", "contiguous"))
        elif ent and cand["entry"] == "KNOWN-9":  # The published trigger, through the operator's own function
            impl = implementation(backend, op)[0]
            ev = KI.reproduce_complex_trig(backend, impl(params, backend), params["fn"], m)
        cls, basis = AT.classify(plat, rs, cross, entry=ent, entry_evidence=ev)
        f["result"] = {"class": cls, "basis": basis, "table": table, "inherited": False,
                       **({"entry": cand["entry"]} if cls == AT.KNOWN else {})}
        by_group.setdefault(f["group"], []).append((cls, basis, cand["entry"] if cls == AT.KNOWN else None))
        f["attributed_row"] = {"op": op.name, "mode": m, "params": params, **f["result"]}
        results.append(f["attributed_row"])
        emit({"event": "attribution", "op": op.name, "mode": m, "class": cls})
    classes, paths, dropped = [], [], set()
    for f in failed:
        if "result" not in f:
            cand = f.get("candidate")
            cls, basis = AT.inherited(by_group.get(f["group"], []), cand["entry"] if cand else None)
            f["result"] = {"class": cls, "basis": basis, "inherited": True, **({"entry": cand["entry"]} if cls == AT.KNOWN else {})}
        res = f["result"]
        if f.get("not_judged") and res["class"] != AT.KNOWN:  # Kept for a registered entry the evidence did not confirm
            _settle_not_judged(f)
            if "attributed_row" in f:
                dropped.add(id(f["attributed_row"]))
            continue
        classes.append(res["class"])
        paths.append(f["group"].split("@")[1] or None)  # The precision path (dtype) of the failure
        info = {k: v for k, v in res.items() if k != "table"}
        f["rec"]["attribution"] = res
        f["flat"]["attribution"] = info
        if res["class"] == AT.BOTH and getattr(f["op"], "user", False):  # User operators: the reference may be wrong
            from . import operators as U
            new = CONFIRMED if U.limitation_applies(getattr(f["op"], "public", None), f["params"]) else SUSPECT
            counts = f["entry"]["by_mode"][f["mode"]]
            counts[RESULT_ERROR] -= 1
            if not counts[RESULT_ERROR]:
                counts.pop(RESULT_ERROR)
            counts[new] = counts.get(new, 0) + 1
            for r in (f["rec"], f["flat"]):
                r["verdict"] = new
                r["detail"] = (U.SUSPECT_TEXT + ("; confirmed by the user in known_reference_limitations" if new == CONFIRMED else "")
                               + " | " + str(r.get("detail", ""))[:300])
        if res["class"] == AT.KNOWN:
            counts = f["entry"]["by_mode"][f["mode"]]
            counts[RESULT_ERROR] -= 1
            if not counts[RESULT_ERROR]:
                counts.pop(RESULT_ERROR)
            counts[KNOWN] = counts.get(KNOWN, 0) + 1
            ki = KI.describe(res["entry"], (f.get("candidate") or {}).get("detail", ""))
            for r in (f["rec"], f["flat"]):
                r["verdict"] = KNOWN
            f["rec"]["known_issue"] = ki
            grp = summary.setdefault("known_issues", {}).setdefault(res["entry"], {**KI.describe(res["entry"]), "count": 0})
            grp["count"] += 1
            grp.setdefault("first", {"op": f["op"].name, "mode": f["mode"], "params": f["params"], "detail": ki.get("detail"),
                                     "basis": res["basis"]})
    results = [r for r in results if id(r) not in dropped]
    summary["attribution"] = {"cases": results, "classes": {c: classes.count(c) for c in AT.CLASSES if c in classes},
                              "all_classes": classes, "all_paths": paths, "attributed": len(results),
                              "inherited": len(classes) - len(results),
                              "limits": {"per_group": AT.CAP_PER_GROUP, "total": AT.CAP_TOTAL, "repeats": AT.REPEATS,
                                         "cross_runs": AT.CROSS_RUNS}, "other_device": other_name}


def escalate_bounds(summary):
    """A bound exceeded in layer (b)/(c) becomes a result error only if, in the same run, the exact layer (a) has a
    result error or the self-consistency layer shows a bitwise difference (evidence of a fault, not of a different
    arithmetic model). Otherwise it stays BOUND_EXCEEDED."""
    ops = summary["ops"]
    fault = any((e.get("layer") == "a" and any(c.get(RESULT_ERROR) for c in e["by_mode"].values())) or
                (e.get("layer") == "c" and any(c.get(SELF_DIFF) for c in e["by_mode"].values())) for e in ops.values())
    summary["bound_policy"] = {"fault_evidence_in_exact_or_self_consistency_layer": bool(fault), "text": BOUND_TEXT,
                               "half_reductions": "rounding checks pin allow_bf16/fp16_reduced_precision_reduction off on CUDA"}
    if not fault:
        return
    for e in ops.values():
        for counts in e["by_mode"].values():
            if counts.get(BOUND):
                counts[RESULT_ERROR] = counts.get(RESULT_ERROR, 0) + counts.pop(BOUND)
        for f in e["failures"]:
            if f.get("verdict") == BOUND:
                f["verdict"] = RESULT_ERROR
                f["detail"] = "bound exceeded while the exact or self-consistency layer points to a fault: " + str(f.get("detail"))
    for f in summary["failures"]:
        if f.get("verdict") == BOUND:
            f["verdict"] = RESULT_ERROR


def overall_status(counts, attention, incomplete=False, known_rows=0):
    if counts.get(RESULT_ERROR) or counts.get(SUSPECT):
        return "NUMERICAL_ANOMALY_DETECTED"
    if attention:
        return ATTENTION_STATUS
    if counts.get(BOUND):
        return "BOUND_NOT_CONFIRMED"  # Neither a pass nor an anomaly (exit code 2)
    if counts.get(ERROR) or incomplete:
        return "INCOMPLETE"
    if counts.get(KNOWN) or known_rows:
        return KNOWN  # Only registered software-stack issues (cases or platform rows); no unexplained result error
    return "NO_ANOMALY_OBSERVED"


def totals(summary):
    out = {"systematic": {}, "all": {}}
    for name, e in summary["ops"].items():
        group = e["category"] if e["category"] in ("rounding", "linalg") else "systematic"
        out.setdefault(group, {})
        for counts in e["by_mode"].values():
            for v, c in counts.items():
                out[group][v] = out[group].get(v, 0) + c
                out["all"][v] = out["all"].get(v, 0) + c
    return out


def replay_ops(meta, arrays):
    """Offline: regenerate the case from (operator, parameters, seed) and recheck the saved output."""
    builtin = {o.name: o for o in suite_catalog("all")}
    warning = None
    if meta["op"] in builtin:
        op = builtin[meta["op"]]
    else:  # A user operator: its plugin must be loaded (aritheia replay --plugin FILE FOLDER)
        from . import operators as U
        op = U.REGISTRY.get(meta["op"])
        if op is None:
            raise ValueError(f"{meta['op']!r} is a user operator: load its plugin to replay it "
                             f"(aritheia replay --plugin <file> <failure folder>)")
        saved, now = meta.get("plugin") or {}, dict(getattr(op, "source", {}) or {})
        if saved and (saved.get("sha256") != now.get("sha256") or
                      sorted((k["file"], k["sha256"]) for k in saved.get("kernel_files") or []) !=
                      sorted((k["file"], k["sha256"]) for k in now.get("kernel_files") or [])):
            warning = ("the plugin or its kernel files changed since the failure was recorded: this replay cannot be "
                       "compared directly with the recorded result")
    if meta.get("generator") != GENERATOR:
        raise ValueError("Recorded generator differs from this client; refusing to replay")
    if case_seed(op.name, meta["params"], meta["run_seed"] if meta.get("seed_source") == "random" else "sweep") != meta["seed"]:
        raise ValueError("Recorded seed does not match the parameters; refusing to replay")
    case = op.make(meta["params"], np.random.RandomState(meta["seed"]))
    outputs = tuple(arrays[f"out{i}"] for i in range(len([k for k in arrays if k.startswith("out")])))
    family = "opmath" if (meta.get("backend") or {}).get("backend") == "torch" and (
        str((meta.get("backend") or {}).get("device", "")) in ("cpu",) or str((meta.get("backend") or {}).get("device", "")).startswith("cuda")) else "narrow"
    verdict, detail, setting = judge(case, outputs, family)
    arithmetic = "PASS_OBSERVED" if verdict == PASS else "FAIL_NUMERICAL"
    if verdict == RESULT_ERROR and meta.get("verdict") == PRECONDITION and op.name in CONVOLUTION_OPS:
        # The run did not judge this convolution: the library selects the algorithm (downgrade_reason). The two tests that
        # hold for every algorithm are repeated on the saved output; inside them the record stays not judged here too.
        worst, mass = _largest_deviation(outputs, case.expected), _absolute_mass(meta["params"], case)
        if worst is not None and not (mass and worst > mass):
            verdict, arithmetic = PRECONDITION, "NOT_ASSESSED"
            detail = (str(meta.get("detail") or "Not judged: the library selects the convolution algorithm on this path.")
                      + f" Rechecked offline: the saved output is finite and differs from the exact integer answer by at most {worst:.3g}"
                      + (f", within the largest absolute mass of the outputs ({mass})." if mass else "."))
    return {"schema": "computeproof.replay.v1", "channel": "ops", "op": op.name, "params": meta["params"], "mode": meta.get("mode"),
            "verdict": verdict, "arithmetic_verdict": arithmetic,
            "detail": detail, "precision_setting": setting, "minimal_params": meta.get("minimal_params"),
            "verification": "regenerated from operator, parameters and seed; host answer recomputed; no device",
            **({"code_changed_warning": warning} if warning else {})}

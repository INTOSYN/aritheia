# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Custom operators. Public import path: `aritheia.operators`.

A user's operator runs through the same shape sweep, verdicts, attribution, shrinking, replay and reports as the built-in
operators, without changes to Aritheia's source and without handing the operator to anyone. It runs on the user's own
machine with the user's permissions; plugins are the user's own code and are not sandboxed.

This module is a thin adapter: an `Operator` is converted to the internal `Op` at registration. The built-in operators
are defined and registered exactly as before (the interface is tested by re-writing some of them through it:
examples/builtin_rewrites/ and tests/test_user_operators.py).

Stable fields (adding an optional field is compatible; removing one or changing its meaning needs a new version):
  Operator  name, description, shapes, dtypes, make, torch, jax, mlx, cost, valid, known_reference_limitations
  Case      inputs, expected, alternates, compare, radius, desc
  Axes      numeric, categorical, values, base

Registration checks (a failure raises OperatorRejected with its code):
  NAME_INVALID / NAME_TAKEN        the name is empty, has characters other than [A-Za-z0-9_], or is already used
  NONDETERMINISTIC_MAKE            make(params, rng) called twice with the same parameters and seed gives different bytes
                                   (inputs or answers; dtype and shape included). Randomness must come from `rng` only.
                                   A generator that depends on process state but happens to agree twice is not detected.
  REFERENCE_SELF_CHECK_FAILED      on a few small shapes, the user's own torch function on the host CPU in float64 (or
                                   the case's own integer/boolean dtype) disagrees with the user's answer; the first
                                   mismatch is reported (parameters, output, index, answer, CPU value, radius)
  If the operator has no torch function, or it cannot run on the CPU or in float64, the self-check is skipped (not a
  rejection) and the report says "reference not self-checked" with the reason. A reference that is wrong in the same way
  as the implementation is not detected by this check.

Verdicts specific to user operators:
  SUSPECT_REFERENCE   the device differs from the reference and every execution environment agrees (the same wrong
                      values on the other device): "the device results differ from the reference, and the execution
                      environments agree: either the reference implementation is wrong or a framework or compiler problem
                      common to the environments; this tool cannot tell which". Counted as an anomaly (exit code 1),
                      listed apart from result errors. Not counted only where the user confirmed it in
                      `known_reference_limitations` (then: USER_CONFIRMED_REFERENCE_LIMITATION, still listed).
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .shapes import Axes  # noqa: F401  (public: aritheia.operators.Axes)

INTERFACE = "aritheia.operator.v1"
SUSPECT = "SUSPECT_REFERENCE"
CONFIRMED = "USER_CONFIRMED_REFERENCE_LIMITATION"
SUSPECT_TEXT = ("the device results differ from the reference, and the execution environments agree: either the reference "
                "implementation is wrong or a framework or compiler problem common to the environments; this tool cannot "
                "tell which")
FLOAT_PATHS = ("fp64", "fp32", "tf32", "bf16", "fp16")
INT_DTYPES = ("int8", "int16", "int32", "int64", "uint8", "bool")
SELF_CHECK_SHAPE_VALUES = (1, 2, 3, 5)


class OperatorRejected(ValueError):
    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


@dataclass
class Case:
    """One generated case: inputs, the reference answer(s) and how to compare.
    compare: "exact" (default; integers, booleans and exactly representable values), "bound" (|output - expected| <=
    radius elementwise; give `radius`, one array or scalar per output), "self" (outputs[:h] must equal outputs[h:]
    bitwise; self-consistency only: "consistent, not correct"), "values_any_order" (top-k ties: the same multiset of
    values per row). alternates: name -> (setting, answers) for a documented precision-setting answer."""
    inputs: tuple
    expected: tuple = ()
    alternates: dict = field(default_factory=dict)
    compare: str = "exact"
    radius: object = None        # one array/scalar per output, or {"narrow": (...), "opmath": (...)} from bound_case
    desc: str = ""
    self_floor: float | None = None  # compare="self": values below this magnitude are not compared (subnormals)
    # Compare="exact": what the case needs from the arithmetic to have a unique answer, any of
    # {"operand_bits": significand bits the operands need, "accumulator_bits": bits the running sums need,
    #  "max_partial_sum": largest |partial sum| (gives accumulator_bits)}. exact_matmul_case() fills it in.
    requires: dict | None = None


@dataclass
class Operator:
    name: str
    shapes: Axes
    make: object
    description: str = ""
    dtypes: tuple = ()
    torch: object = None
    jax: object = None
    mlx: object = None
    cost: object = None
    valid: object = None
    known_reference_limitations: tuple = ()  # each: dict of params that must all match, or callable(params) -> bool
    modes: tuple = ("jit", "eager")
    size: object = None   # optional: size(params) -> the case's problem size (e.g. m*k*n); else cost, else input elements
    kernel_files: tuple = ()  # optional: files of the implementation (relative to the plugin file); hashed and recorded


REGISTRY: dict = {}     # name -> internal Op
SOURCES: list = []      # plugin files: {"file": name, "sha256": ...} (never a path: reports are passed on)
LOADED: set = set()     # paths loaded in this process (kept here only, never written to a report)


def _internal_case(case: Case):
    from .ops_catalog import Case as ICase
    c = ICase(tuple(case.inputs), tuple(case.expected), dict(case.alternates or {}),
              "bound" if case.compare == "bound" else ("self" if case.compare == "self" else
                                                       "values_any_order" if case.compare == "values_any_order" else "exact"),
              case.desc)
    if case.compare == "bound":
        if isinstance(case.radius, dict):  # from bound_case: one radius per rounding family
            c.radius = {fam: tuple(np.asarray(x, np.float64) for x in r) for fam, r in case.radius.items()}
            c.na_reasons = getattr(case, "na_reasons", {})
        else:
            r = case.radius if isinstance(case.radius, (list, tuple)) else [case.radius] * len(case.expected)
            c.radius = {"narrow": [np.asarray(x, np.float64) for x in r]}
    if case.self_floor is not None:
        c.self_floor = float(case.self_floor)
    c.requires = dict(case.requires) if case.requires else None
    if case.compare == "bound":  # Derived by bound_case (Aritheia's interval arithmetic) or given by the user
        c.bound_source = "derived" if isinstance(case.radius, dict) else "user"
    return c


# ------------------------------------------------------------------ the exact-comparison precondition
FORMAT_BITS = {"bf16": 8, "fp16": 11, "tf32": 24, "fp32": 24, "fp64": 53}   # significand bits of the output format
OPERAND_BITS = {"bf16": 8, "fp16": 11, "tf32": 11, "fp32": 24, "fp64": 53}
PRECONDITION_TEXT = "EXACT_PRECONDITION_NOT_MET"
PLATFORM_ACC: dict = {}   # dtype -> narrowest accumulation width measured in this run (only tightens)


def _significand_bits(values):
    """Significand bits needed to hold every value exactly (integers or binary fractions; inf/nan -> None)."""
    v = np.asarray(values, np.float64).ravel()
    if v.size == 0:
        return 0
    if not np.all(np.isfinite(v)):
        return None
    m, _ = np.frexp(np.abs(v[v != 0]))
    if m.size == 0:
        return 0
    bits = 1
    for k in range(1, 54):  # smallest k with m * 2^k integral for every value
        if np.all(np.ldexp(m, k) == np.rint(np.ldexp(m, k))):
            return k
    return 53 if bits else None


def exact_matmul_case(a, b, desc=""):
    """A compare="exact" Case for a @ b of integer-valued or binary-fraction operands, with its expected answer and
    `requires` (operand bits, largest |partial sum| and the accumulator bits it needs) filled in."""
    a = np.asarray(a)
    b = np.asarray(b)
    A, B = a.astype(np.float64), b.astype(np.float64)
    exp = A @ B
    S = float((np.abs(A) @ np.abs(B)).max(initial=0.0))
    if S >= 2.0 ** 53:
        raise ValueError("exact_matmul_case: the partial sums exceed 2^53; no exact float64 answer")
    ob = max(_significand_bits(A) or 0, _significand_bits(B) or 0)
    integral = np.all(A == np.rint(A)) and np.all(B == np.rint(B))
    expected = np.rint(exp).astype(np.int64) if integral else exp
    req = {"operand_bits": ob, "max_partial_sum": S}
    if integral:
        req["accumulator_bits"] = max(1, int(S).bit_length())
    return Case((a, b), (expected,), desc=desc, requires=req)


def _settings(backend, dtype):
    """(operand bits, accumulator bits, why) available on this backend for `dtype`, from the settings in force; a
    measurement of this run only lowers them."""
    why = []
    ob = OPERAND_BITS.get(dtype)
    acc = 53 if dtype == "fp64" else 24
    name, dev = getattr(backend, "name", ""), str(getattr(backend, "device", "") or getattr(backend, "platform", ""))
    if name == "torch":
        t = backend.torch
        if dtype == "fp32":
            prec = None
            try:
                prec = t.get_float32_matmul_precision()
            except Exception:
                pass
            if prec == "medium":
                ob = min(ob, 8)
                why.append("torch float32_matmul_precision 'medium' (BF16 operands)")
            elif prec == "high":
                ob = min(ob, 11)
                why.append("torch float32_matmul_precision 'high' (TF32 operands)")
        if dtype == "tf32":
            why.append("TF32 path (11-bit operands)")
        if dev.startswith("cuda") and dtype in ("bf16", "fp16"):
            flag = getattr(t.backends.cuda.matmul, f"allow_{dtype}_reduced_precision_reduction", False)
            if flag:
                acc = FORMAT_BITS[dtype]
                why.append(f"allow_{dtype}_reduced_precision_reduction = True (split-K sums may be reduced at "
                           f"{dtype.upper()} width)")
    elif name == "jax" and dtype == "fp32" and dev not in ("cpu", ""):
        ob = min(ob, 8)
        why.append(f"JAX default matmul precision on {dev} (BF16 operands unless precision=HIGHEST)")
    meas = PLATFORM_ACC.get(dtype)
    if meas is not None and meas < acc:
        acc = meas
        why.append(f"accumulation measured at >= {meas} bits in this run")
    return ob, acc, why


def exact_precondition(backend, params, case):
    """(reason or None, state) for a user exact case: state "verified", "not_verified" or "not_met". The output
    format's exact range is a hard constraint; the rest follows the settings, conservatively."""
    dtype = params.get("dtype")
    if dtype not in FORMAT_BITS:
        return None, "not_verified"
    fmt = "fp32" if dtype == "tf32" else dtype
    for e in case.expected:
        e = np.asarray(e)
        if e.dtype.kind in "iuf" and e.size:
            ef = e.astype(np.float64)
            if not np.array_equal(quantize(ef, fmt), ef):
                return (f"{PRECONDITION_TEXT}: an expected value is not exactly representable in the {dtype} output "
                        "(the output format's exact range); not judged"), "not_met"
    req = getattr(case, "requires", None)
    if not req:
        return None, "not_verified"
    ob, acc, why = _settings(backend, dtype)
    need_acc = req.get("accumulator_bits")
    if need_acc is None and req.get("max_partial_sum") is not None:
        need_acc = max(1, int(float(req["max_partial_sum"])).bit_length())
    if req.get("operand_bits") is not None and ob is not None and int(req["operand_bits"]) > ob:
        return (f"{PRECONDITION_TEXT}: the case needs {int(req['operand_bits'])}-bit operands, {dtype} here gives {ob}"
                + (f" ({'; '.join(why)})" if why else "") + "; not judged"), "not_met"
    if need_acc is not None and int(need_acc) > acc:
        return (f"{PRECONDITION_TEXT}: the case needs a {int(need_acc)}-bit accumulator, {dtype} here may accumulate at "
                f"{acc} bits" + (f" ({'; '.join(why)})" if why else "") + "; not judged"), "not_met"
    return None, "verified"


# ------------------------------------------------------------------ helpers for reference answers
def quantize(x, fmt):
    """Round float64 values to fmt (fp64, fp32, bf16, fp16): round to nearest even, subnormals, overflow to inf."""
    from .rounding_catalog import quantize as q
    return q(x, fmt)


def bound_case(inputs, formula, fmt, desc=""):
    """A Case with compare="bound": the expected values and a guaranteed radius derived by Aritheia's midpoint-radius
    arithmetic (the same model as the built-in rounding checks, for both rounding families), so the user does not
    write the error bound by hand. `formula(*leaves)` uses the leaves' arithmetic (+, -, *, /, @, .sum(), .mean(),
    .rsqrt(), .sqrt(), .exp(), .log(), .tanh(), .erf(), .T, indexing) and returns one leaf or a tuple of leaves.
    `inputs` should already be representable in fmt (see quantize)."""
    from .rounding_catalog import _bound_case
    ic = _bound_case([np.asarray(x, np.float64) for x in inputs], lambda M, L: formula(*L), fmt, desc)
    c = Case(tuple(ic.inputs), tuple(ic.expected), compare="bound", radius=dict(ic.radius), desc=desc)
    c.na_reasons = getattr(ic, "na_reasons", {})
    return c


LAST_ELEMENTS: dict = {}  # Operator name -> input elements of its last generated case (shape-range hint)


def _wrap_make(op: Operator):
    def make(p, rng):
        case = op.make(dict(p), rng)
        if not isinstance(case, Case):
            raise TypeError("make() must return aritheia.operators.Case")
        try:
            LAST_ELEMENTS[op.name] = int(sum(np.asarray(x).size for x in case.inputs))
        except Exception:
            pass
        return _internal_case(case)
    return make


# A hint (never a conclusion) when a user operator with a tensor-core path ran only small cases
TENSOR_CORE_DTYPES = ("bf16", "fp16", "tf32", "int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1")
SMALL_WORK = 2 ** 27       # size()/cost(): 512^3 multiply-adds
SMALL_ELEMENTS = 2 ** 20   # without either: input elements


def case_size(op, params):
    """(size, basis) of one case of a user operator."""
    pub = getattr(op, "public", None)
    for name in ("size", "cost"):
        fn = getattr(pub, name, None)
        if callable(fn):
            try:
                return int(fn(dict(params))), name
            except Exception:
                break
    n = LAST_ELEMENTS.get(op.name)
    return (n, "input elements") if n is not None else (None, None)


def shape_range_hint(op, max_size, basis, budget):
    pub = getattr(op, "public", None)
    names = [d if isinstance(d, str) else d.get("name") for d in (getattr(pub, "dtypes", ()) or ())]
    tc = [d for d in names if d in TENSOR_CORE_DTYPES]
    if not tc or max_size is None:
        return None
    limit = SMALL_ELEMENTS if basis == "input elements" else SMALL_WORK
    if max_size >= limit:
        return None
    return {"max_size": max_size, "basis": basis, "limit": limit, "paths": tc,
            "text": (f"the largest case of this run had size {max_size:,} ({basis}; hint below {limit:,}), with tensor-core "
                     f"path(s) {', '.join(tc)}: faults that depend on the size may need larger shapes to show. "
                     "The built-in matmul runs up to 4096 x 4096 x 4096 on CUDA. Cases above the budget "
                     f"({budget:,}) are skipped: raise --budget to run them. A hint, not a conclusion")}


def limitation_applies(op_or_list, params):
    lims = getattr(op_or_list, "known_reference_limitations", op_or_list) or ()
    for lim in lims:
        if callable(lim):
            try:
                if lim(dict(params)):
                    return True
            except Exception:
                continue
        elif isinstance(lim, dict) and all(params.get(k) == v for k, v in lim.items()):
            return True
    return False


def _bytes_of(case):
    out = []
    for group in (case.inputs, case.expected):
        for x in group:
            a = np.asarray(x)
            out.append((a.dtype.str, a.shape, a.tobytes()))
    return out


def _small_points(op: Operator, n=4):
    """A few small parameter points for the registration checks: each numeric axis at its lower values."""
    ax = op.shapes
    pts = []
    for v in SELF_CHECK_SHAPE_VALUES:
        p = {}
        for name, (lo, cap) in ax.numeric.items():
            p[name] = int(min(cap - 1 if cap > lo else lo, max(lo, v)))
        for name, vals in ax.categorical.items():
            p[name] = ax.base.get(name, vals[0])
        if op.dtypes:
            d = op.dtypes[0]
            p["dtype"] = d if isinstance(d, str) else d.get("name")
        if op.valid is None or op.valid(p):
            pts.append(p)
    return pts[:n]


def _determinism_check(op: Operator):
    for p in _small_points(op):
        try:
            c1 = op.make(dict(p), np.random.RandomState(12345))
            c2 = op.make(dict(p), np.random.RandomState(12345))
        except ValueError:
            continue  # the shape is not valid for the operator
        b1, b2 = _bytes_of(c1), _bytes_of(c2)
        if len(b1) != len(b2):
            raise OperatorRejected("NONDETERMINISTIC_MAKE", f"{p}: different numbers of inputs/answers between two calls")
        for i, (x, y) in enumerate(zip(b1, b2)):
            if x != y:
                which = "input" if i < len(c1.inputs) else "answer"
                j = i if i < len(c1.inputs) else i - len(c1.inputs)
                raise OperatorRejected("NONDETERMINISTIC_MAKE", f"{p}: {which} {j} differs between two calls with the same "
                                                                "seed (randomness must come from the rng argument only)")


def _self_check(op: Operator, internal):
    """(done: bool, reason) -- raises OperatorRejected on a mismatch."""
    if op.torch is None:
        return False, "no torch function: the reference could not be self-checked on the host CPU"
    try:
        from .backends import TorchBackend
        from .ops_runner import judge
        b = TorchBackend("cpu")
    except Exception as exc:
        return False, f"PyTorch CPU unavailable ({type(exc).__name__})"
    checked = 0
    for p in _small_points(op):
        q = dict(p)
        if q.get("dtype") in FLOAT_PATHS:
            q["dtype"] = "fp64"
        try:
            case = internal.make(q, np.random.RandomState(7))
        except ValueError:
            continue
        except Exception as exc:
            return False, f"make() cannot build a float64 case ({type(exc).__name__}: {str(exc)[:120]})"
        try:
            fn = op.torch(q, b)
            if fn is None or isinstance(fn, str):
                return False, f"the torch function is not applicable at {q}: {fn}"
            outs = b.run(fn, list(case.inputs), "eager")
        except Exception as exc:
            return False, f"the torch function cannot run on the CPU in float64 ({type(exc).__name__}: {str(exc)[:120]})"
        verdict, detail, _ = judge(case, outs)
        if verdict not in ("PASS", "SELF_CONSISTENCY_DIFFERENCE"):
            raise OperatorRejected("REFERENCE_SELF_CHECK_FAILED", f"at {q} on the host CPU in float64: {detail[:500]}")
        checked += 1
    if not checked:
        return False, "no small shape was valid for the self-check"
    return True, f"self-checked on {checked} small shape(s) on the host CPU in float64"


def to_internal(op: Operator):
    from .ops_catalog import Op
    if not re.fullmatch(r"[A-Za-z0-9_]+", op.name or ""):
        raise OperatorRejected("NAME_INVALID", repr(op.name))
    names = [d if isinstance(d, str) else d.get("name") for d in (op.dtypes or ())]
    axes = op.shapes
    if names:
        axes = Axes(numeric=dict(op.shapes.numeric), categorical={**op.shapes.categorical, "dtype": names},
                    values=dict(op.shapes.values), base={**op.shapes.base, "dtype": names[0]})
    internal = Op(op.name, "user", axes, _wrap_make(op), op.torch, op.jax, note=op.description or "user operator",
                  cost=op.cost, valid=op.valid, modes=tuple(op.modes), cross=({"dtype": tuple(names)} if names else {}))
    internal.user = True
    internal.mlx_impl = op.mlx
    internal.public = op
    return internal


def register_operator(op: Operator):
    """Check and register a user operator; returns the internal Op. Raises OperatorRejected."""
    from .ops_runner import suite_catalog
    if not isinstance(op, Operator):
        raise TypeError("register_operator() takes an aritheia.operators.Operator")
    builtin = {o.name for o in suite_catalog("all")}
    if op.name in builtin or op.name in REGISTRY:
        raise OperatorRejected("NAME_TAKEN", f"{op.name!r} is already an operator")
    internal = to_internal(op)
    internal.kernel_files = _hash_kernel_files(op)
    _determinism_check(op)
    done, why = _self_check(op, internal)
    internal.self_check = {"done": done, "detail": why}
    REGISTRY[op.name] = internal
    return internal


CURRENT_DIR: list = []   # Directory of the plugin being loaded (kernel_files are relative to it)


def _hash_kernel_files(op):
    out = []
    base = Path(CURRENT_DIR[-1]) if CURRENT_DIR else Path.cwd()
    for rel in op.kernel_files or ():
        f = (base / rel)
        if not f.is_file():
            raise OperatorRejected("KERNEL_FILE_MISSING", f"{Path(rel).name!r} declared in kernel_files of {op.name!r} "
                                                          "was not found next to the plugin file")
        out.append({"file": Path(rel).name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    return out


def registered():
    return list(REGISTRY.values())


def clear():
    REGISTRY.clear()
    SOURCES.clear()
    LOADED.clear()


def load_plugin(path):
    """Import a plugin file (it calls aritheia.register_operator). Records only the file name and its SHA-256. The
    plugin's directory goes first on sys.path, as for a script, and stays there: the plugin imports modules next to
    it, also from functions that run later."""
    p = Path(path)
    data = p.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    folder = str(p.resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(f"aritheia_plugin_{digest[:12]}", str(p))
    module = importlib.util.module_from_spec(spec)
    before = set(REGISTRY)
    CURRENT_DIR.append(str(p.resolve().parent))
    try:
        spec.loader.exec_module(module)
    finally:
        CURRENT_DIR.pop()
    added = sorted(set(REGISTRY) - before)
    kf = [dict(k, operator=n) for n in added for k in getattr(REGISTRY[n], "kernel_files", [])]
    # What the hashes cover: the declared files were all read, or only the plugin file (nothing declared). No
    # attempt is made to find undeclared dependencies.
    integrity = "plugin and declared kernel files" if kf else "plugin file only"
    SOURCES.append({"file": p.name, "sha256": digest, "operators": added, "kernel_files": kf, "integrity": integrity})
    for name in added:
        REGISTRY[name].source = {"file": p.name, "sha256": digest,
                                 "kernel_files": list(getattr(REGISTRY[name], "kernel_files", [])), "integrity": integrity}
    return added

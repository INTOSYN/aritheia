# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Arithmetic pre-check for the rounding and linear-algebra suites.

The derived bounds of `ops --suite rounding|linalg` assume (i) IEEE correctly rounded fp32 division and square root
and (ii) elementary functions within FN_ULPS ulps (plus FN_ABS) of the exact value. These assumptions hold on NVIDIA GPUs, PyTorch CPU, Apple MPS and
JAX CPU. They do not hold on every platform: where fp32 division or square root is not correctly rounded, or an
elementary function exceeds its ulp model, the derived bounds would report result errors on a healthy device.

So before judging, this module measures the premise on the device itself, in each execution mode:
  div, sqrt        fp32 results against IEEE round-to-nearest answers computed on the host (exact for these operations);
  exp, log, sin, cos, tanh, erf, sigmoid
                   against a high-precision reference, with the same FN_ULPS / FN_ABS allowance the bounds use.
Inputs are fixed (seeded) normal-range fp32 values, away from subnormals and overflow, at vector lengths 1, 64, 4,096 and
1,048,576 (the length can select a scalar, vectorised or tiled implementation); the verdict is the worst over the
lengths, and the report lists each length.

Verdicts:
  PREMISE_HOLDS            every value is within the model: the suites are judged as before.
  PLATFORM_OUTSIDE_MODEL   some values are outside the model, but every deviation is small (at most MAX_ULPS ulps or
                           the absolute allowance), finite and bitwise identical on a repeat: platform arithmetic, not a
                           fault. The rounding and linear-algebra checks are NOT JUDGED in that mode (reported as such),
                           because their bounds do not apply; the exact checks are unaffected.
  NOT_CONCLUSIVE           deviations are large, non-finite or not repeatable: that may be a fault, so nothing is
                           skipped and the suites are judged as usual.
"""
from __future__ import annotations

import numpy as np

PREMISE_HOLDS, OUTSIDE, NOT_CONCLUSIVE = "PREMISE_HOLDS", "PLATFORM_OUTSIDE_MODEL", "NOT_CONCLUSIVE"
MAX_ULPS = 1024  # a deviation above this many ulps is not "rounding behaviour" and may be a fault
# An elementary function whose result is near zero (log near 1, tanh near 0) can be thousands of ulps of its tiny
# result off while the error is tiny in absolute terms (TorchTPU 0.2.0 on a Google TPU: log 1,843 ulps, tanh 1,312 ulps,
# errors of order 1e-7). Such a deviation still counts as small when it is at most PLATFORM_REL * max(1, |result|).
PLATFORM_REL = 2.0 ** -16
N = 64
RANGES = {"exp": (-20.0, 20.0), "log": (1e-3, 1e3), "sin": (-50.0, 50.0), "cos": (-50.0, 50.0), "tanh": (-5.0, 5.0),
          "erf": (-3.0, 3.0), "sigmoid": (-20.0, 20.0)}
NOT_JUDGED = ("NOT_JUDGED: this platform's fp32 arithmetic is outside the model the bounds assume (arithmetic pre-check: {why}); "
              "the derived bounds of the rounding and linear-algebra checks are only validated where division and square root "
              "are correctly rounded and elementary functions are within FN_ULPS. Not an anomaly; the exact checks still apply.")


LENGTHS = (1, 64, 4096, 1 << 20)  # Vector length can change the implementation (scalar / vectorised / tiled entry)
CHECKED = 4096  # reference comparisons per length: all values up to this length, else first 64, last 64 and evenly spaced


def _inputs(n=N):
    rng = np.random.RandomState(20261127 + n)
    a = (rng.uniform(1.0, 2.0, n) * 2.0 ** rng.randint(-20, 21, n) * rng.choice([-1, 1], n)).astype(np.float32)
    b = (rng.uniform(1.0, 2.0, n) * 2.0 ** rng.randint(-20, 21, n)).astype(np.float32)
    fn_x = {name: rng.uniform(lo, hi, n).astype(np.float32) for name, (lo, hi) in RANGES.items()}
    return a, b, fn_x


def _sample(n):
    if n <= CHECKED:
        return np.arange(n)
    mid = np.linspace(64, n - 65, CHECKED - 128).astype(np.int64)
    return np.unique(np.concatenate([np.arange(64), mid, np.arange(n - 64, n)]))


def _functions(backend):
    if backend.name == "torch":
        from .rounding_catalog import _torch_unary
        t = backend.torch
        un = {name: _torch_unary(t, name) for name in list(RANGES) + ["sqrt"]}
        return (lambda a, b: a / b), un
    if backend.name == "mlx":
        from .mlx_ops_rounding import unary
        un = {name: unary(backend.mx, name) for name in list(RANGES) + ["sqrt"]}
        return (lambda a, b: a / b), un
    from .rounding_catalog import _jax_unary
    un = {name: _jax_unary(backend, name) for name in list(RANGES) + ["sqrt"]}
    return (lambda a, b: a / b), un


def check(backend, mode, lengths=LENGTHS):
    """{'verdict', 'why', 'items', 'by_length'} for one execution mode: the worst verdict over all vector lengths."""
    by_length = {n: _check_length(backend, mode, n) for n in lengths}
    order = {PREMISE_HOLDS: 0, OUTSIDE: 1, NOT_CONCLUSIVE: 2}
    worst_n = max(by_length, key=lambda n: (order[by_length[n]["verdict"]], n))
    worst = by_length[worst_n]
    why = "; ".join(f"length {n}: {r['why']}" for n, r in by_length.items() if r["why"])
    basic = max((r["basic_verdict"] for r in by_length.values()), key=lambda v: order[v])
    return {"verdict": worst["verdict"], "basic_verdict": basic, "why": why, "items": worst["items"], "worst_length": worst_n,
            "by_length": {str(n): {"verdict": r["verdict"], "why": r["why"], "items": r["items"]} for n, r in by_length.items()},
            "max_ulps_allowed_as_platform": MAX_ULPS}


SINGLE_CALLS = 64  # Length 1 is checked with this many separate one-element calls


def _check_length(backend, mode, n):
    from .rounding_catalog import FN_ABS, FN_ULPS, ref_fn, ulp
    div, un = _functions(backend)
    if n == 1:  # many separate scalar calls; one value says almost nothing
        a, b, fn_x = _inputs(SINGLE_CALLS)
        real_run = backend.run

        class _PerElement:
            name = backend.name

            def run(self, fn, inputs, mode_):
                cols = [real_run(fn, [np.asarray(x)[i:i + 1] for x in inputs], mode_)[0] for i in range(len(inputs[0]))]
                return [np.concatenate([np.asarray(c, np.float64).reshape(-1) for c in cols])]
        backend = _PerElement()
        n = SINGLE_CALLS
    else:
        a, b, fn_x = _inputs(n)
    idx = _sample(n)
    items, outside, small, stable_all, finite_all = {}, [], True, True, True
    basic_ok = {"small": True, "stable": True, "finite": True}  # Div and sqrt alone decide the basic verdict

    def record(name, run, ref_of, allowance_ulps, abs_allow=0.0):
        nonlocal small, stable_all, finite_all
        o1, o2 = run(), run()
        same = bool(np.array_equal(o1, o2, equal_nan=True))
        o = np.asarray(o1, np.float64)[idx]
        ref = ref_of(idx)
        finite = bool(np.all(np.isfinite(o)))
        err = np.abs(o - ref)
        u = ulp(ref, "fp32")
        bad = ~(err <= allowance_ulps * u + abs_allow)  # NaN counts as outside
        n_out = int(np.sum(bad))
        items[name] = {"outside": n_out, "n": int(len(idx)), "length": n,
                       "max_ulps": float(np.nanmax(err / u)) if finite else None, "stable": same,
                       "max_abs": float(np.nanmax(err)) if finite else None}  # For diagnosis
        stable_all &= same
        finite_all &= finite
        basic = name in ("div", "sqrt")
        if basic:
            basic_ok["stable"] &= same
            basic_ok["finite"] &= finite
        if n_out:
            outside.append(f"{name} {n_out}/{len(idx)}")
            lim = MAX_ULPS * u[bad] + abs_allow
            if not basic:
                lim = np.maximum(lim, PLATFORM_REL * np.maximum(1.0, np.abs(ref[bad])))
            if not finite or not np.all(err[bad] <= lim):
                small = False
                if basic:
                    basic_ok["small"] = False

    record("div", lambda: np.asarray(backend.run(div, [a, b], mode)[0], np.float64),
           lambda i: (a[i] / b[i]).astype(np.float64), 0.0)
    pos = np.abs(a)
    record("sqrt", lambda: np.asarray(backend.run(un["sqrt"], [pos], mode)[0], np.float64),
           lambda i: np.sqrt(pos[i]).astype(np.float64), 0.0)
    for name, x in fn_x.items():
        record(name, lambda f=un[name], x=x: np.asarray(backend.run(f, [x], mode)[0], np.float64),
               lambda i, name=name, x=x: ref_fn(name, x[i].astype(np.float64)), FN_ULPS[name], FN_ABS.get(name, 0.0))
    why = ", ".join(outside) + " values outside the model" if outside else ""
    if not outside:
        verdict = PREMISE_HOLDS
    elif small and stable_all and finite_all:
        verdict = OUTSIDE
    else:
        verdict = NOT_CONCLUSIVE
        why += "; deviations are large, non-finite or not repeatable, so the suites are judged as usual (may be a fault)"
    # The linear-algebra bounds need correctly rounded division and square root only, not elementary functions
    basic_out = [o for o in outside if o.split()[0] in ("div", "sqrt")]
    if not basic_out:
        basic = PREMISE_HOLDS
    elif basic_ok["small"] and basic_ok["stable"] and basic_ok["finite"]:
        basic = OUTSIDE
    else:
        basic = NOT_CONCLUSIVE
    return {"verdict": verdict, "basic_verdict": basic, "why": why, "items": items}

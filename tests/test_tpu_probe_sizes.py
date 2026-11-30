"""TPU behaviour reproduced with simulated backends.

1. Probes of realistic size: XLA:TPU runs a dot with a tiny contraction at full fp32 but multiplies bf16 operands in
   large products (default matmul precision). Tiny probes (contraction 1 or 3) would report 24 bits.
2. A fingerprint explained exactly by narrower operands is a precision setting, not "needs attention".
3. Soak zero-sum data generated for the measured operand width stays exact on bf16 operands.
4. The rounding/linalg bounds are not judged when the device's arithmetic is outside their model.
"""

import numpy as np
import pytest

from agrel_public import arith_precheck as AP
from agrel_public import platform_probe as pp
from agrel_public import random_probes as rp


def f32(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


class FakeTPU:
    """name 'jax' (JAX wording), numpy arithmetic: fn(*inputs)."""
    name, modes, x64, device = "jax", ("jit",), False, "jax:tpu"

    def run(self, fn, inputs, mode="jit"):
        return [fn(*inputs)]


def tpu_default_mm(a, b):  # matrix unit: bf16 operands, exact products, fp32 accumulation; tiny dots at full fp32
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape[1] >= 16:
        a, b = pp.round_bits(a, 8), pp.round_bits(b, 8)
    return f32(a @ b)


def full_mm(a, b):
    return f32(np.asarray(a, np.float64) @ np.asarray(b, np.float64))


def faulty_mm(a, b):  # a faulty device: a few large, irregular errors
    out = full_mm(a, b)
    if out.size > 1000:
        out = out.copy()
        out.flat[::997] += 3.0
    return out


def rows(monkeypatch, fn):
    monkeypatch.setattr(pp, "paths", lambda backend: [
        {"label": "matmul fp32 (default precision)", "key": "matmul:fp32", "kind": "matmul", "declared": "fp32", "fn": fn,
         "transform_possible": False},
        {"label": "matmul fp32 (precision=HIGHEST)", "key": "matmul:fp32:highest", "kind": "matmul", "declared": "fp32",
         "fn": full_mm, "transform_possible": False}])
    return {r["key"]: r for r in pp.measure(FakeTPU())}


def test_realistic_probe_measures_bf16_operands_as_a_precision_setting(monkeypatch):
    got = rows(monkeypatch, tpu_default_mm)
    d, h = got["matmul:fp32"], got["matmul:fp32:highest"]
    assert d["multiply_bits"] == 8 and "precision-setting difference" in d["conclusion"] and not d.get("attention")
    assert "jax_default_matmul_precision" in d["conclusion"]
    assert d["algorithm"]["verdict"] == pp.REDUCED and d["algorithm"]["detail"]["explained_by_operand_bits"] == 8
    assert h["multiply_bits"] == 24 and h["algorithm"]["verdict"] == pp.CONSISTENT and not h.get("attention")
    assert pp.effective_bits(list(got.values()), "matmul", "fp32") == 8


def test_a_fault_is_never_explained_as_a_precision_setting(monkeypatch):
    d = rows(monkeypatch, faulty_mm)["matmul:fp32"]
    assert d["algorithm"]["verdict"] == pp.ATTENTION and d.get("attention")


def test_round_bits_matches_bf16():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    x = np.random.RandomState(1).uniform(-1e4, 1e4, 1000)
    assert np.array_equal(pp.round_bits(x, 8), x.astype(np.float32).astype(ml_dtypes.bfloat16).astype(np.float64))


@pytest.mark.parametrize("path", ["fp16", "bf16"])
def test_zero_sum_with_the_measured_width_is_exact_on_bf16_operands(path):
    lim = {"s_in": 8, "s_in_bound": 8}
    for r in range(12):
        p = rp.plan(5, r, "zero_sum", path, "local", limits=lim)
        a, b, want = rp.operands(p)[:3]
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        assert np.array_equal(pp.round_bits(a, 8), a) and np.array_equal(pp.round_bits(b, 8), b)
        assert np.array_equal(np.rint(a @ b), np.asarray(want, np.float64))


# ------------------------------------------------------------------ arithmetic pre-check
class FakeBackend:
    name = "numpy"

    def run(self, fn, inputs, mode="eager"):
        return [fn(*[np.asarray(x, np.float32) for x in inputs])]


def fake_functions(monkeypatch, div=None, exp=None):
    import math
    from scipy import special  # noqa: F401  (erf reference only; the device side uses numpy/float32 below)
    erf = np.vectorize(math.erf)
    un = {"exp": lambda x: np.exp(x).astype(np.float32), "log": lambda x: np.log(x).astype(np.float32),
          "sin": lambda x: np.sin(x).astype(np.float32), "cos": lambda x: np.cos(x).astype(np.float32),
          "tanh": lambda x: np.tanh(x).astype(np.float32),
          "erf": lambda x: erf(x.astype(np.float64)).astype(np.float32),
          "sigmoid": lambda x: (1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32),
          "sqrt": lambda x: np.sqrt(x).astype(np.float32)}
    if exp:
        un["exp"] = exp
    monkeypatch.setattr(AP, "_functions", lambda backend: (div or (lambda a, b: a / b), un))


def test_precheck_holds_for_ieee_arithmetic(monkeypatch):
    pytest.importorskip("scipy")
    fake_functions(monkeypatch)
    assert AP.check(FakeBackend(), "eager")["verdict"] == AP.PREMISE_HOLDS


def test_reciprocal_division_and_loose_exp_are_platform_outside_the_model(monkeypatch):
    pytest.importorskip("scipy")

    def tpu_exp(x):  # about 6 ulps off: outside the 4-ulp model, still rounding-sized
        y = np.exp(x.astype(np.float64)).astype(np.float32)
        return np.nextafter(np.nextafter(np.nextafter(np.nextafter(np.nextafter(np.nextafter(y, np.inf), np.inf), np.inf),
                                                       np.inf), np.inf), np.inf)
    fake_functions(monkeypatch, div=lambda a, b: (a * (np.float32(1) / b)).astype(np.float32), exp=tpu_exp)
    r = AP.check(FakeBackend(), "eager")
    assert r["verdict"] == AP.OUTSIDE and "div" in r["why"] and "exp" in r["why"]


def test_large_or_unrepeatable_deviations_are_not_skipped(monkeypatch):
    pytest.importorskip("scipy")
    fake_functions(monkeypatch, div=lambda a, b: (a / b * np.float32(1.001)).astype(np.float32))
    assert AP.check(FakeBackend(), "eager")["verdict"] == AP.NOT_CONCLUSIVE
    state = {"n": 0}

    def flaky(a, b):
        state["n"] += 1
        q = (a * (np.float32(1) / b)).astype(np.float32)
        return q if state["n"] % 2 else (a / b).astype(np.float32)
    fake_functions(monkeypatch, div=flaky)
    assert AP.check(FakeBackend(), "eager")["verdict"] == AP.NOT_CONCLUSIVE


def test_precheck_holds_on_torch_cpu():
    from agrel_public.backends import TorchBackend
    assert AP.check(TorchBackend("cpu"), "eager")["verdict"] == AP.PREMISE_HOLDS


def test_precheck_holds_on_jax_cpu():
    pytest.importorskip("jax")
    from agrel_public.backends import JaxBackend
    b = JaxBackend("cpu")
    assert all(AP.check(b, m)["verdict"] == AP.PREMISE_HOLDS for m in b.modes)


def test_rounding_suite_is_not_judged_outside_the_model(tmp_path, monkeypatch):
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    monkeypatch.setattr(AP, "check", lambda backend, mode: {"verdict": AP.OUTSIDE, "why": "div 23/64 values outside the model",
                                                           "items": {}})
    job = {"suite": "rounding", "ops": ["ra_correctly_rounded", "rb_elementwise"], "level": "quick", "platform_probe": False,
           "max_cases_per_op": 4}
    s = R.run_ops(job, TorchBackend("cpu"), tmp_path, lambda e: None)
    assert s["arithmetic_precheck"]["eager"]["verdict"] == AP.OUTSIDE
    for e in s["ops"].values():
        assert R.NA in e["by_mode"]["eager"] and set(e["by_mode"]["eager"]) <= {R.NA, R.SKIPPED}  # cut by the case limit
        assert any("NOT_JUDGED: this platform's fp32 arithmetic" in k for k in e["na_reasons"])
    assert s["status"] == "NO_ANOMALY_OBSERVED" and not s["totals"]["all"].get(R.RESULT_ERROR)


def test_exact_suite_runs_no_precheck(tmp_path):
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    s = R.run_ops({"suite": "exact", "ops": ["matmul"], "level": "quick", "platform_probe": False, "max_cases_per_op": 2},
                  TorchBackend("cpu"), tmp_path, lambda e: None)
    assert "arithmetic_precheck" not in s

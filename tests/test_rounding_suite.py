"""Rounding operators in three layers. Nothing here runs on an NVIDIA GPU."""
import importlib.util
import math

import numpy as np
import pytest

from agrel_public import ops_runner as orun, rounding_catalog as rc, shapes
from agrel_public.backends import TorchBackend

HAS_JAX = importlib.util.find_spec("jax") is not None
HAS_ML = importlib.util.find_spec("ml_dtypes") is not None
ROUNDING = rc.catalog()


@pytest.fixture(scope="module")
def torch_cpu():
    return TorchBackend("cpu")


# ------------------------------------------------------------------ exact host arithmetic
def test_quantize_matches_ieee_casts():
    x = np.concatenate([np.random.RandomState(0).standard_normal(5000) * 10.0 ** np.random.RandomState(1).randint(-8, 8, 5000),
                        [1e-40, -3e-39, 7e-46, 65519.0, 65520.0, 1e39, -0.0]])
    assert np.array_equal(rc.quantize(x, "fp32"), x.astype(np.float32).astype(np.float64), equal_nan=True)
    with np.errstate(over="ignore"):
        assert np.array_equal(rc.quantize(x, "fp16"), x.astype(np.float16).astype(np.float64), equal_nan=True)
    if HAS_ML:
        import ml_dtypes
        assert np.array_equal(rc.quantize(x, "bf16"), x.astype(ml_dtypes.bfloat16).astype(np.float64), equal_nan=True)
    assert math.copysign(1, rc.quantize(np.array([-0.0]), "fp32")[0]) < 0


def test_exact_operations_are_correctly_rounded():
    rng = np.random.RandomState(2)
    a, b = rng.standard_normal(400) * 1e3, rng.standard_normal(400) * 1e-3
    for fmt, dt in (("fp32", np.float32), ("fp64", np.float64)):
        qa, qb = rc.quantize(a, fmt), rc.quantize(b, fmt)
        with np.errstate(all="ignore"):
            for op, f in (("add", np.add), ("sub", np.subtract), ("mul", np.multiply), ("div", np.divide)):
                assert np.array_equal(rc.exact_op(op, qa, qb, fmt), f(qa.astype(dt), qb.astype(dt)).astype(np.float64)), (fmt, op)
            assert np.array_equal(rc.exact_op("sqrt", np.abs(qa), qb, fmt), np.sqrt(np.abs(qa).astype(dt)).astype(np.float64))
    assert rc.round_fraction(rc.Fraction(1, 3), "fp16") == float(np.float16(1 / 3))
    assert math.copysign(1, rc.exact_op("mul", np.array([-1e-30]), np.array([1e-30]), "fp32")[0]) < 0  # underflow keeps the sign


# ------------------------------------------------------------------ derived bounds are valid and the derivatives are right
def _fp32_softmax(x):
    x = x.astype(np.float32)
    z = (x - x.max(-1, keepdims=True)).astype(np.float32)
    e = np.exp(z).astype(np.float32)
    return (e / e.sum(-1, keepdims=True, dtype=np.float32)).astype(np.float64)


def test_midpoint_radius_bounds_contain_float32_evaluations():
    rng = np.random.RandomState(4)
    for scale in (0.1, 3.0, 30.0):
        c = rc.make_softmax({"dtype": "fp32", "rows": 5, "n": 129, "scale": scale}, rng)
        err = np.abs(_fp32_softmax(c.inputs[0]) - c.expected[0])
        assert np.all(err <= c.radius["narrow"][0])


def test_reverse_mode_derivatives_match_torch_float64_autograd():
    import torch
    F = torch.nn.functional
    rng = np.random.RandomState(3)
    c = rc.make_mlp_backward({"dtype": "fp32", "rows": 4, "n": 8}, rng)
    x, w1, b1, w2, b2, g = [torch.from_numpy(v.astype(np.float64)).requires_grad_(True) for v in c.inputs]
    ((F.gelu(x @ w1 + b1, approximate="none") @ w2 + b2) * g).sum().backward()
    for got, exp in zip((x.grad, w1.grad, w2.grad), c.expected):
        assert np.allclose(got.numpy(), exp, rtol=0, atol=1e-12)


def test_onepass_variance_is_covered():
    """MPS computes var as E[x^2] - E[x]^2; the LayerNorm bound takes the larger of both analyses."""
    rng = np.random.RandomState(5)
    x = rc.quantize(0.11 + 0.005 * rng.standard_normal((1, 2)), "fp32").astype(np.float32)
    w, b = np.ones(2, np.float32), np.zeros(2, np.float32)
    mean = x.mean(-1, keepdims=True, dtype=np.float32)
    var1 = ((x * x).mean(-1, keepdims=True, dtype=np.float32) - mean * mean).astype(np.float32)
    y = ((x - mean) / np.sqrt(var1 + np.float32(1e-5))).astype(np.float64)
    c = rc._bound_case_any([x, w, b], [lambda M, L: rc.layernorm_et(L[0], L[1], L[2], 1e-5),
                                       lambda M, L: rc.layernorm_et(L[0], L[1], L[2], 1e-5, onepass=True)], "fp32", "t")
    assert np.all(np.abs(y - c.expected[0]) <= c.radius["narrow"][0])


def test_erf_bound_covers_abramowitz_stegun_absolute_error():
    assert rc.ERF_ABS >= 1.5e-7 and rc.FN_ABS["erf"] == rc.ERF_ABS


# ------------------------------------------------------------------ verdicts
def test_every_rounding_check_passes_or_is_marked_on_torch_cpu(torch_cpu, tmp_path):
    r = orun.run_ops({"suite": "rounding", "level": "quick", "max_cases_per_op": 6, "shrink": False, "platform_probe": False},
                     torch_cpu, tmp_path, lambda e: None)
    t = r["totals"]["rounding"]
    assert t.get("PASS") and not t.get("RESULT_ERROR") and not t.get("RUNTIME_ERROR"), r["failures"][:3]
    for name, e in r["ops"].items():
        for m in (e.get("max_ratio") or {}).values():
            assert m["ratio"] <= 1.0


@pytest.mark.parametrize("op", ROUNDING, ids=lambda o: o.name)
def test_a_gross_error_is_detected(torch_cpu, op):
    class Gross:
        def __init__(self, inner):
            self.inner, self.name, self.modes, self.x64, self.device = inner, inner.name, inner.modes, inner.x64, inner.device

        def __getattr__(self, item):
            return getattr(self.inner, item)

        def run(self, fn, inputs, mode):
            outs = list(self.inner.run(fn, inputs, mode))
            o = np.array(outs[0], dtype=np.float64, copy=True)
            # gross: the Transformer-block backward bound is loose (typical error/bound ~1e-3), so the test error is large
            o.reshape(-1)[0] = o.reshape(-1)[0] * 3 + 1 + 1e4 * float(np.abs(o).max()) if np.isfinite(o.reshape(-1)[0]) else 0.5
            outs[0] = o
            return tuple(outs)
    axes = orun._strip(op.axes, set(op.cross))
    checked = 0
    for p in shapes.sweep(axes, "quick")[:6]:
        params = dict(p, dtype="fp32")
        res, _ = orun.run_case(Gross(torch_cpu), op, params, orun.case_seed(op.name, params, "sweep"), "eager")
        if res["verdict"] in ("INVALID_SHAPE", "NOT_APPLICABLE"):
            continue
        checked += 1
        if op.name == "rc_self_consistency":
            assert res["verdict"] == "SELF_CONSISTENCY_DIFFERENCE"
        elif op.layer == "a":
            assert res["verdict"] == "RESULT_ERROR", (params, res)
        else:  # A bounded check reports BOUND_EXCEEDED; escalate_bounds decides whether it is a result error
            assert res["verdict"] == "BOUND_EXCEEDED", (params, res)
    assert checked


def test_flush_to_zero_is_a_precision_setting_difference():
    class FTZ:
        name, modes, x64, device = "torch", ("eager",), True, "mps"
        torch = __import__("torch")

        def run(self, fn, inputs, mode):
            a, b = (rc.flush(np.asarray(x, np.float64), "fp32") for x in inputs)
            return (rc.flush(rc.exact_op("add", a, b, "fp32"), "fp32"),)

        def exact_conv(self):
            import contextlib
            return contextlib.nullcontext()
    op = rc.by_name()["ra_correctly_rounded"]
    p = {"n": 64, "op": "add", "range": "subnormal", "dtype": "fp32"}
    res, _ = orun.run_case(FTZ(), op, p, 7, "eager")
    assert res["verdict"] == "PRECISION_SETTING_DIFFERENCE" and "flush-to-zero" in res["precision_setting"]


def test_self_consistency_differences_are_not_anomalies():
    assert orun.overall_status({"PASS": 5, "SELF_CONSISTENCY_DIFFERENCE": 2}, []) == "NO_ANOMALY_OBSERVED"


def test_infinite_bounds_are_not_judged():
    case = rc.Case((np.zeros(2, np.float32),), (np.array([1.0, 2.0]),), compare="bound")
    case.radius = {"narrow": (np.array([np.inf, 0.1]),), "opmath": (np.array([np.inf, 0.1]),)}
    v, detail, _ = orun.judge(case, (np.array([5.0, 2.0]),))
    assert v == "NOT_APPLICABLE" and detail.startswith("NOT_JUDGED")


def test_overflowing_half_intermediates_are_not_judged():
    M = rc.Model("fp16")
    x = rc.ET.leaf(np.array([300.0]), M)
    assert np.isinf((x * x).rad).all()  # 9e4 > 65504


def test_default_ops_suite_is_unchanged():
    names = {o.name for o in orun.suite_catalog()}
    assert not any(n.startswith(("ra_", "rb_", "rc_")) for n in names)
    assert {o.name for o in orun.suite_catalog("rounding")} == {o.name for o in ROUNDING}
    from agrel_public.linalg_catalog import catalog as linalg
    assert len(orun.suite_catalog("all")) == len(names) + len(ROUNDING) + len(linalg())


def test_every_rounding_check_states_its_layer():
    for op in ROUNDING:
        assert op.layer in ("a", "b", "c") and op.note.startswith("Layer (" + op.layer + ")")


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed")
def test_rounding_suite_on_jax_cpu(tmp_path):
    from agrel_public.backends import JaxBackend
    r = orun.run_ops({"suite": "rounding", "ops": ["ra_correctly_rounded", "rb_softmax", "rc_identities"], "level": "quick",
                      "max_cases_per_op": 3, "shrink": False, "platform_probe": False}, JaxBackend("cpu"), tmp_path, lambda e: None)
    t = r["totals"]["rounding"]
    assert t.get("PASS") and not t.get("RESULT_ERROR") and not t.get("RUNTIME_ERROR")


# ================================================================== CUDA branches
class _Strict:
    """Fake torch.backends with PyTorch's two TF32 APIs and its mixing rules."""

    def __init__(self, new_api=True):
        import types
        self.used = set()
        outer = self

        class Part:
            def __init__(self, name):
                object.__setattr__(self, "name", name)
                object.__setattr__(self, "_v", "none")

            def __getattr__(self, item):
                if item == "fp32_precision":
                    if not new_api:
                        raise AttributeError(item)
                    outer.touch("new")
                    return self._v
                raise AttributeError(item)

            def __setattr__(self, item, value):
                if item != "fp32_precision" or not new_api:
                    raise AttributeError(item)
                outer.touch("new")
                object.__setattr__(self, "_v", value)

        class Cudnn:
            conv, rnn = Part("conv"), Part("rnn")
            _legacy = True

            @property
            def allow_tf32(self):
                if new_api and self.conv._v != self.rnn._v:
                    raise RuntimeError("PyTorch is checking whether allow_tf32 is enabled for cuDNN without a specific operator "
                                       "name, but the current flag(s) indicate that cuDNN conv and cuDNN RNN have different TF32 flags")
                outer.touch("legacy")
                return self._legacy

            @allow_tf32.setter
            def allow_tf32(self, v):
                outer.touch("legacy")
                self._legacy = v

        class Matmul:
            _legacy, _new = False, "none"

            @property
            def allow_tf32(self):
                outer.touch("legacy")
                return self._legacy

            @allow_tf32.setter
            def allow_tf32(self, v):
                outer.touch("legacy")
                self._legacy = v

            if new_api:
                @property
                def fp32_precision(self):
                    outer.touch("new")
                    return self._new

                @fp32_precision.setter
                def fp32_precision(self, v):
                    outer.touch("new")
                    self._new = v
        self.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=Matmul()), cudnn=Cudnn())
        if not new_api:
            del Cudnn.conv, Cudnn.rnn

    def touch(self, api):
        self.used.add(api)
        if len(self.used) > 1:
            raise RuntimeError("mix of the legacy and new APIs to set the TF32 flags")


@pytest.mark.parametrize("new_api", [True, False])
def test_tf32_switching_uses_one_api_and_sets_conv_and_rnn_together(new_api):
    from agrel_public import exact
    t = _Strict(new_api)
    with exact.tf32_mode(t, matmul=True, cudnn=False) as flags:
        if new_api:
            assert t.backends.cudnn.conv._v == t.backends.cudnn.rnn._v == "ieee"
            assert t.backends.cuda.matmul._new == "tf32" and flags["cudnn_rnn_fp32_precision"] == "ieee"
        else:
            assert t.backends.cuda.matmul._legacy is True and t.backends.cudnn._legacy is False
    if new_api:  # restored
        assert t.backends.cudnn.conv._v == t.backends.cudnn.rnn._v == "none" and t.backends.cuda.matmul._new == "none"
    assert len(t.used) == 1
    with exact.matmul_mode(t, "fp32"):
        pass
    exact.tf32_flags(t)
    assert len(t.used) == 1


def test_backend_and_consistency_pin_tf32_through_the_single_writer(monkeypatch):
    from agrel_public import backends, consistency, exact
    calls = []
    real = exact.tf32_mode

    def spy(torch, matmul=None, cudnn=None):
        calls.append((matmul, cudnn))
        return real(torch, matmul, cudnn)
    monkeypatch.setattr(exact, "tf32_mode", spy)
    t = _Strict(True)
    with backends._cudnn_tf32(t, True):
        assert t.backends.cudnn.conv._v == t.backends.cudnn.rnn._v == "tf32"
    assert (None, True) in calls


class FakeCuda(TorchBackend):
    """A CPU backend that reports itself as cuda:0, so every CUDA-only branch runs on this machine."""

    def __init__(self):
        super().__init__("cpu")
        self.device = "cuda:0"

    def put(self, x):
        return self.torch.from_numpy(np.ascontiguousarray(x)) if isinstance(x, np.ndarray) else self.torch.as_tensor(x)

    def sync(self):
        pass

    def info(self):
        return {"backend": "torch", "device": self.device, "fake": True}


def test_cuda_only_branches_run_without_a_gpu(tmp_path, monkeypatch):
    """CUDA-only branches run without a GPU (a NameError there would be found by no other local test)."""
    from agrel_public import exact, lowp, platform_probe as pp
    import types
    monkeypatch.setattr(exact, "path_support", lambda torch, device, path: ("SUPPORTED", None))
    fake = FakeCuda()
    rows = pp.measure(fake)
    assert any(r.get("key") == "matmul:tf32" for r in rows) and any(r.get("key") == "conv:tf32:library_default" for r in rows)
    assert any("CUDA profiler" in r["path"] for r in rows)
    assert all("error" not in r or "NameError" not in r["error"] for r in rows)
    assert pp.torch_conv_algorithm(fake, (1, 1, 8, 8), (1, 1, 3, 3)).get("backend")  # never raises
    from agrel_public import ops_catalog
    monkeypatch.setattr(ops_catalog, "TENSOR_CORE_SCAN", tuple(dict(q, m=33, k=300, n=17) for q in ops_catalog.TENSOR_CORE_SCAN[:2]))
    real_kept = orun.kept_points
    monkeypatch.setattr(orun, "kept_points", lambda name, level: [] if level == "cuda" else real_kept(name, level))
    r = orun.run_ops({"ops": ["matmul", "conv2d"], "level": "quick", "max_cases_per_op": 2, "shrink": False, "platform_probe": False},
                     fake, tmp_path, lambda e: None)
    assert r["ops"]["matmul"]["paths"]["run"] == ["fp32", "tf32", "bf16", "fp16"]
    assert r["ops"]["matmul"]["cases"] == (2 + 2) * 4  # two sweep shapes plus the (shrunken) tensor-core scan, on four paths
    assert not r["totals"]["all"].get("RUNTIME_ERROR"), r["failures"][:2]
    props = types.SimpleNamespace(major=8, minor=6)
    monkeypatch.setattr(fake.torch.cuda, "get_device_properties", lambda i: props)
    assert lowp.torch_support(fake.torch, "cuda:0", "fp8_e4m3")[0] == "UNSUPPORTED"


def test_package_has_no_undefined_names():
    """Static check over the whole package (pyflakes, when installed)."""
    pyflakes = pytest.importorskip("pyflakes.api")
    import io
    from pathlib import Path
    from pyflakes import reporter
    out = io.StringIO()
    root = Path(__file__).resolve().parent.parent / "src" / "agrel_public"
    pyflakes.checkRecursive([str(root)], reporter.Reporter(out, out))
    bad = [line for line in out.getvalue().splitlines() if "undefined name" in line or "referenced before assignment" in line]
    assert not bad, bad


def test_tensor_core_scan_data_is_exact_and_soak_like():
    from agrel_public import ops_catalog as oc
    assert len(oc.TENSOR_CORE_SCAN) == 92 and max(q["batch"] * q["m"] * q["k"] * q["n"] for q in oc.TENSOR_CORE_SCAN) <= 2 ** 31
    for dt in oc.MULADD_PATHS:
        q = dict(oc.TENSOR_CORE_SCAN[3], m=40, n=9, dtype=dt)
        c = oc.make_matmul(q, np.random.RandomState(1))
        a, b = c.inputs
        assert set(np.unique(a)) <= {-1, 0, 1} and (a != 0).sum(axis=-1).max() <= 128
        assert np.array_equal(c.expected[0], np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64))


def test_every_failure_is_printed_with_parameters_path_and_detail(capsys):
    from agrel_public import ops_cli
    f = {"op": "matmul", "verdict": "RESULT_ERROR", "mode": "eager", "params": {"m": 4096, "dtype": "bf16"}, "path_key": "matmul:bf16",
         "detail": "3 of 16777216 values differ; first at [1, 2]: got 7.0, expected 5.0"}
    report = {"result": {"ops": {"matmul": {"category": "exact", "by_mode": {"eager": {"RESULT_ERROR": 1}}, "failures": [f]}},
                         "totals": {"systematic": {"RESULT_ERROR": 1}}},
              "statements": {"systematic": ""}, "label": ""}
    ops_cli.display(report)
    out = capsys.readouterr().out
    assert "matmul:bf16" in out and "'m': 4096" in out and "got 7.0, expected 5.0" in out


# ================================================================== bounds and platform arithmetic
def _summary(entries):
    return {"ops": {name: {"layer": layer, "category": "rounding", "by_mode": {"eager": dict(c)}, "failures": [{"verdict": v} for v in c]}
                    for name, (layer, c) in entries.items()}, "failures": []}


def test_bound_exceeded_alone_is_not_a_result_error():
    s = _summary({"rb_matmul": ("b", {"BOUND_EXCEEDED": 4, "PASS": 128}), "ra_correctly_rounded": ("a", {"PASS": 10})})
    orun.escalate_bounds(s)
    t = orun.totals(s)["all"]
    assert t.get("BOUND_EXCEEDED") == 4 and not t.get("RESULT_ERROR")
    assert orun.overall_status(t, []) == "BOUND_NOT_CONFIRMED"


def test_bound_exceeded_escalates_with_fault_evidence():
    for evidence in (("ra_correctly_rounded", ("a", {"RESULT_ERROR": 1})), ("rc_self_consistency", ("c", {"SELF_CONSISTENCY_DIFFERENCE": 1}))):
        s = _summary({"rb_matmul": ("b", {"BOUND_EXCEEDED": 4}), evidence[0]: evidence[1]})
        orun.escalate_bounds(s)
        t = orun.totals(s)["all"]
        assert t.get("RESULT_ERROR", 0) >= 4 and orun.overall_status(t, []) == "NUMERICAL_ANOMALY_DETECTED"


def test_rounding_checks_pin_half_precision_reductions_on_cuda(monkeypatch):
    from agrel_public import exact
    import types
    m = types.SimpleNamespace(allow_bf16_reduced_precision_reduction=True, allow_fp16_reduced_precision_reduction=True)
    t = types.SimpleNamespace(backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=m)))
    with exact.reduction_mode(t, False) as flags:
        assert flags == {"allow_bf16_reduced_precision_reduction": False, "allow_fp16_reduced_precision_reduction": False}
    assert m.allow_bf16_reduced_precision_reduction is True  # restored
    assert all(op.reduced_reduction is False for op in ROUNDING)
    seen = []
    real = exact.reduction_mode

    def spy(torch, allow):
        seen.append(allow)
        return real(torch, allow)
    monkeypatch.setattr(exact, "reduction_mode", spy)
    monkeypatch.setattr(exact, "path_support", lambda torch, device, path: ("SUPPORTED", None))
    fake = FakeCuda()
    op = rc.by_name()["rb_matmul"]
    p = {"rows": 2, "n": 8, "cols": 3, "dtype": "bf16"}
    res, _ = orun.run_case(fake, op, p, 3, "eager")
    assert seen and seen[0] is False and res["verdict"] == "PASS"


def test_not_judged_cases_state_their_reason():
    c = rc.make_layernorm({"dtype": "fp16", "rows": 7, "n": 128, "scale": 100.0}, np.random.RandomState(1))
    v, detail, _ = orun.judge(c, (c.expected[0],), "narrow")
    assert v == "NOT_APPLICABLE" and "RANGE" in detail and "every step rounded" in detail
    c = rc.make_softmax({"dtype": "bf16", "rows": 1, "n": 4096, "scale": 1.0}, np.random.RandomState(1))
    v, detail, _ = orun.judge(c, (c.expected[0],), "narrow")
    assert v == "NOT_APPLICABLE" and "SUM_OF_4096_TERMS" in detail


def test_soak_summarises_rejected_low_precision_shapes(tmp_path, monkeypatch):
    def reject(torch, p, device, A, B):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")
    monkeypatch.setattr(rp_module(), "execute", reject)
    monkeypatch.setattr(rp_module(), "measure_path", lambda *a: {"path": "int8"})
    r = rp_module().run_soak({"seed": 1, "kinds": ["signed_unit"], "precisions": ["int8"], "rounds": 4, "duration_s": None,
                              "start_round": 0, "measure_precision": False}, "cpu", tmp_path, lambda e: None)
    rej = r["lowp_rejected"]
    assert rej["count"] == 4 and set(rej["dims"]) == {"m", "k", "n"} and rej["dims"]["k"]["mod32"] == {"0": 4}


def rp_module():
    from agrel_public import random_probes
    return random_probes

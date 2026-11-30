"""Linear algebra and FFT in three layers. Nothing here runs on an NVIDIA GPU."""
import importlib.util
from fractions import Fraction

import numpy as np
import pytest

from agrel_public import linalg_catalog as la, ops_runner as orun, shapes
from agrel_public.backends import TorchBackend

HAS_JAX = importlib.util.find_spec("jax") is not None
LINALG = [o for o in la.catalog() if not o.name.endswith("_fp64")]


@pytest.fixture(scope="module")
def torch_cpu():
    return TorchBackend("cpu")


def test_dot2_is_twice_working_precision():
    rng = np.random.RandomState(0)
    A, B = rng.standard_normal((9, 40)), rng.standard_normal((40, 5))
    exact = np.array([[float(sum(Fraction(a) * Fraction(b) for a, b in zip(A[i], B[:, j]))) for j in range(5)] for i in range(9)])
    assert np.all(np.abs(la.dot2_matmul(A, B) - exact) <= 2 * 2.0 ** -53 * np.abs(exact) + 1e-300)


def test_condition_tiers_are_met():
    rng = np.random.RandomState(1)
    for kappa in la.KAPPAS[:3]:
        A = la.make_matrix(rng, 32, 32, kappa, "fp64")
        assert 0.5 * kappa < la.kappa_of(A) < 2 * kappa


def test_linalg_suite_passes_on_torch_cpu(torch_cpu, tmp_path):
    r = orun.run_ops({"suite": "linalg", "level": "quick", "max_cases_per_op": 6, "shrink": False, "platform_probe": False},
                     torch_cpu, tmp_path, lambda e: None)
    t = r["totals"]["linalg"]
    assert t.get("PASS") and not t.get("RESULT_ERROR") and not t.get("BOUND_EXCEEDED") and not t.get("RUNTIME_ERROR"), r["failures"][:3]
    assert not any(n.endswith("_fp64") for n in r["ops"])  # JAX-only x64 twins are not run on PyTorch


@pytest.mark.parametrize("op", LINALG, ids=lambda o: o.name)
def test_a_gross_error_is_detected(torch_cpu, op):
    class Gross:
        def __init__(self, inner):
            self.inner, self.name, self.modes, self.x64, self.device = inner, inner.name, inner.modes, inner.x64, inner.device

        def __getattr__(self, item):
            return getattr(self.inner, item)

        def run(self, fn, inputs, mode):
            outs = list(self.inner.run(fn, inputs, mode))
            o = np.array(outs[0], copy=True)
            o.flat[0] = o.flat[0] * 3 + 1 + 1e3 * float(np.abs(o).max())  # .flat: LAPACK outputs are column-major
            outs[0] = o
            return tuple(outs)
    axes = orun._strip(op.axes, set(op.cross))
    checked = 0
    for p in shapes.sweep(axes, "quick")[:8]:
        params = dict(p, dtype="fp64")
        res, _ = orun.run_case(Gross(torch_cpu), op, params, orun.case_seed(op.name, params, "sweep"), "eager")
        if res["verdict"] in ("INVALID_SHAPE", "NOT_APPLICABLE"):
            continue
        checked += 1
        want = {"a": "RESULT_ERROR", "b": "BOUND_EXCEEDED"}.get(op.layer)
        if op.name == "la_self_consistency":
            want = "SELF_CONSISTENCY_DIFFERENCE"
        elif op.layer == "c":
            want = "BOUND_EXCEEDED"
        assert res["verdict"] == want, (params, res)
    assert checked


def test_ill_conditioned_forward_checks_are_not_judged():
    with pytest.raises(ValueError, match="ILL_CONDITIONED"):
        la.make_det({"dtype": "fp32", "n": 64, "kappa": 1e7}, np.random.RandomState(2))


def test_fft_bound_grows_with_log_n_and_penalises_non_powers_of_two():
    y = np.ones(4)
    assert la.fft_bound(1024, 2.0 ** -24, y) > la.fft_bound(16, 2.0 ** -24, y)
    assert la.fft_bound(1000, 2.0 ** -24, y) > 3 * la.fft_bound(1024, 2.0 ** -24, y)


def test_every_linalg_check_states_its_layer_and_basis():
    for op in la.catalog():
        assert op.layer in ("a", "b", "c") and op.note.startswith("Layer (" + op.layer + ")")
    assert "diag_pow2_det" not in la.EXACT  # not exact when det is computed through logarithms (JAX)
    assert "fft_impulse" not in la.EXACT    # not exact under Bluestein-type FFTs (lengths that are not powers of two)


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed")
def test_linalg_on_jax_cpu_including_the_x64_twins(tmp_path):
    from agrel_public.backends import JaxBackend
    r = orun.run_ops({"suite": "linalg", "ops": ["la_solve", "la_fft", "la_exact"], "level": "quick", "max_cases_per_op": 3,
                      "shrink": False, "platform_probe": False}, JaxBackend("cpu"), tmp_path, lambda e: None)
    t = r["totals"]["linalg"]
    assert t.get("PASS") and not t.get("RESULT_ERROR") and not t.get("BOUND_EXCEEDED")


def test_linalg_cuda_branches_run_without_a_gpu(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_rounding_suite import FakeCuda
    from agrel_public import exact
    monkeypatch.setattr(exact, "path_support", lambda torch, device, path: ("SUPPORTED", None))
    r = orun.run_ops({"suite": "linalg", "level": "quick", "max_cases_per_op": 2, "shrink": False, "platform_probe": False},
                     FakeCuda(), tmp_path, lambda e: None)
    assert not r["totals"]["linalg"].get("RUNTIME_ERROR"), r["failures"][:2]

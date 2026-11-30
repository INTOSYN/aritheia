"""A hardware fault can never be reported as platform behaviour.

  1. Algorithm fingerprint: NEEDS_ATTENTION (exit code 1) for any deviation or varying output where exactness
     is provable (every matrix path; a convolution PyTorch runs as a direct sum). Where the library selects the
     convolution algorithm, deviations of any size are recorded and not judged, never an anomaly or a pass.
  2. Precision measurements below the declared precision are a setting only when stable and clean.
  3. INT8 shape rule v2, interface errors as not applicable with their text, exact float64 host answers.
  4. Multiply-add operators run on every precision path (and both convolution policies).
Nothing here runs on an NVIDIA GPU."""
import importlib.util

import numpy as np
import pytest

from agrel_public import cli, lowp, ops_catalog as oc, ops_runner as orun, platform_probe as pp, random_probes as rp
from agrel_public.backends import TorchBackend
from agrel_public.common import load_json

HAS_ML = importlib.util.find_spec("ml_dtypes") is not None


@pytest.fixture(scope="module")
def torch_cpu():
    return TorchBackend("cpu")


class NumpyMM:
    """Fake backend: exact float64 matmul / convolution, with an optional corruption hook."""
    name, modes, x64, device = "torch", ("eager",), True, "cpu"

    def __init__(self, corrupt=None):
        self.corrupt, self.calls = corrupt, 0

    def run(self, fn, inputs, mode):
        self.calls += 1
        a, b = (np.asarray(x, np.float64) for x in inputs)
        if a.ndim == 4:
            out = oc.conv_ref(np.rint(a).astype(np.int64), np.rint(b).astype(np.int64), 1, 1, 0).astype(np.float64)
        else:
            out = a @ b
        if self.corrupt:
            out = self.corrupt(out, self.calls)
        return (out,)


# ------------------------------------------------------------------ 1. fingerprint judgement
def test_exact_fingerprint_is_consistent():
    v = pp.classify_algorithm(NumpyMM(), None, "eager", "matmul")
    assert v["verdict"] == pp.CONSISTENT


DIRECT = {"backend": "Slow2d", "transform": False}
LIBRARY_SELECTED = ({"backend": "Winograd3x3Depthwise", "transform": True}, {"backend": "Cudnn", "transform": False, "kernels": []},
                    {"backend": "Mkldnn", "transform": False})


def test_intermittent_single_element_error_needs_attention_where_exactness_is_provable():
    def flaky(out, call):
        if call % 2 == 0 and np.abs(out).max() > 1e5:  # fingerprint data only; +/-1 data stays exact
            out = out.copy()
            out.reshape(-1)[7] += 0.5
        return out
    v = pp.classify_algorithm(NumpyMM(flaky), None, "eager", "matmul")
    assert v["verdict"] == pp.ATTENTION and "intermittent" in v["reason"]
    v = pp.classify_algorithm(NumpyMM(flaky), None, "eager", "conv", identify=lambda inputs: DIRECT)
    assert v["verdict"] == pp.ATTENTION and "intermittent" in v["reason"]


def test_deterministic_deviation_where_exactness_is_provable_needs_attention():
    """A stuck-at style fault on the fingerprint data (deterministic) where multiply-then-add is exact."""
    def stuck(out, call):
        if np.abs(out).max() > 1e5:
            out = out.copy()
            out.reshape(-1)[::97] += 0.25
        return out
    v = pp.classify_algorithm(NumpyMM(stuck), None, "eager", "matmul")  # matrix multiplication is always judged
    assert v["verdict"] == pp.ATTENTION and "multiply-then-add is exact" in v["reason"]
    v = pp.classify_algorithm(NumpyMM(stuck), None, "eager", "conv", identify=lambda inputs: DIRECT)
    assert v["verdict"] == pp.ATTENTION


def test_unit_data_errors_need_attention_where_exactness_is_provable():
    def everywhere(out, call):
        out = out.copy()
        out.reshape(-1)[0] += 1
        return out
    v = pp.classify_algorithm(NumpyMM(everywhere), None, "eager", "conv", identify=lambda inputs: DIRECT)
    assert v["verdict"] == pp.ATTENTION and "+/-1" in v["reason"]


@pytest.mark.parametrize("size", [0.25, 1.0, 10.0])
def test_deviations_where_the_library_selects_the_algorithm_are_recorded_not_judged(size):
    """Up to the outputs' absolute mass, intermittent or not, +/-1 data included: no attention and no pass, a record."""
    def anything(out, call):
        out = out.copy()
        out.reshape(-1)[::50] += size * (call % 2 + 1)
        return out
    for algo in LIBRARY_SELECTED + (None,):
        v = pp.classify_algorithm(NumpyMM(anything), None, "eager", "conv", identify=(lambda inputs, a=algo: a))
        assert v["verdict"] == pp.NON_NAIVE and "not judged" in v["reason"] and "+/-1 data" in v["reason"]
        assert v["detail"]["unit_data_exact"] is False


@pytest.mark.parametrize("bad", [1e9, np.nan, np.inf])
def test_an_output_no_algorithm_explains_needs_attention_on_any_convolution(bad):
    """Non-finite values, or a deviation above the largest absolute mass of the outputs: whatever the algorithm."""
    def gross(out, call):
        if np.abs(out).max() > 1e5:  # fingerprint data only; +/-1 data stays exact
            out = out.copy()
            out.reshape(-1)[3] += bad
        return out
    for algo in LIBRARY_SELECTED + (None, DIRECT):
        v = pp.classify_algorithm(NumpyMM(gross), None, "eager", "conv", identify=(lambda inputs, a=algo: a))
        assert v["verdict"] == pp.ATTENTION, (algo, v)
        assert "no algorithm explains" in v["reason"] or algo is DIRECT
    x, w = np.ones((1, 2, 3, 3)), np.ones((1, 2, 3, 3))  # one output of mass 18
    assert pp.no_information((x, w), np.full((1, 1, 1, 1), 18.0 + 19), np.full((1, 1, 1, 1), 18.0))
    assert not pp.no_information((x, w), np.full((1, 1, 1, 1), 18.0 + 18), np.full((1, 1, 1, 1), 18.0))


def test_only_a_named_direct_sum_on_cuda_or_cpu_makes_exactness_provable():
    class B:
        name, device = "torch", "cpu"
    for name in pp.DIRECT_BACKENDS:
        assert pp.direct_sum(B(), {"backend": name})
    for algo in LIBRARY_SELECTED + ({"backend": "unknown", "error": "x"}, {}, None):
        assert not pp.direct_sum(B(), algo)
    for device in ("mps", "tpu", "xla:0"):
        B.device = device
        assert not pp.direct_sum(B(), DIRECT)
    B.name, B.device = "jax", "cpu"
    assert not pp.direct_sum(B(), DIRECT)


def test_real_cpu_convolution_algorithm_is_named_by_the_library(torch_cpu):
    algo = pp.torch_conv_algorithm(torch_cpu, (2, 3, 32, 32), (4, 3, 3, 3), "fp32", "pinned")
    assert algo["backend"] != "unknown" and algo["transform"] is False  # three channels: Slow2d
    one = pp.torch_conv_algorithm(torch_cpu, (2, 1, 32, 32), (4, 1, 3, 3), "fp32", "pinned")
    assert one["backend"] in ("Winograd3x3Depthwise", "Slow2d")  # ARM vs x86
    assert one["transform"] == (one["backend"] == "Winograd3x3Depthwise")


def _flaky_conv_run(tmp_path, torch_cpu):
    class Flaky:
        def __init__(self, inner):
            self.inner, self.name, self.modes, self.x64, self.n = inner, inner.name, inner.modes, inner.x64, 0

        def __getattr__(self, item):
            return getattr(self.inner, item)

        def run(self, fn, inputs, mode):
            self.n += 1
            outs = list(self.inner.run(fn, inputs, mode))
            o = np.array(outs[0], dtype=np.float64, copy=True)
            o.reshape(-1)[0] += max(1.0, float(np.abs(o).max())) * 2.0 ** -12 * (self.n % 3)  # changes between repeats
            return (o,) + tuple(outs[1:])
    return orun.run_ops({"ops": ["conv2d"], "level": "quick", "max_cases_per_op": 2, "shrink": False, "platform_probe": False},
                        Flaky(torch_cpu), tmp_path, lambda e: None)


def test_intermittent_conv_fault_where_pytorch_runs_a_direct_sum_stays_a_result_error(tmp_path, torch_cpu):
    """The base shapes have three input channels: PyTorch names Slow2d on the CPU, so exactness is provable."""
    r = _flaky_conv_run(tmp_path, torch_cpu)
    counts = r["ops"]["conv2d"]["by_mode"]["eager"]
    assert counts.get("RESULT_ERROR") and r["status"] == "NUMERICAL_ANOMALY_DETECTED"


@pytest.mark.parametrize("algo", LIBRARY_SELECTED)
def test_conv_deviation_where_the_library_selects_the_algorithm_is_not_judged(tmp_path, torch_cpu, monkeypatch, algo):
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: dict(algo))
    r = _flaky_conv_run(tmp_path, torch_cpu)
    counts = r["ops"]["conv2d"]["by_mode"]["eager"]
    assert counts.get("PRECONDITION_NOT_MET") and not counts.get("RESULT_ERROR")
    assert r["status"] == "NO_ANOMALY_OBSERVED" and not r.get("attribution")
    rec = next(f for f in r["ops"]["conv2d"]["failures"] if f["verdict"] == "PRECONDITION_NOT_MET")
    assert rec["detail"].startswith("Not judged: ") and orun.DEVIATION_MARK in rec["detail"]


def test_matmul_errors_are_never_downgraded(tmp_path, torch_cpu, monkeypatch):
    monkeypatch.setattr(pp, "measure", lambda backend, modes=None, level="standard": [
        {"path": "matmul fp32", "key": "matmul:fp32", "kind": "matmul", "mode": "eager", "declared": "fp32",
         "algorithm": {"verdict": pp.NON_NAIVE, "consistent_with_naive": False, "detail": {"unit_data_exact": True}}}])

    class Stuck:
        def __init__(self, inner):
            self.inner, self.name, self.modes, self.x64 = inner, inner.name, inner.modes, inner.x64

        def __getattr__(self, item):
            return getattr(self.inner, item)

        def run(self, fn, inputs, mode):
            o = np.array(self.inner.run(fn, inputs, mode)[0], dtype=np.float64, copy=True)
            o.reshape(-1)[0] += 1
            return (o,)
    r = orun.run_ops({"ops": ["matmul"], "level": "quick", "max_cases_per_op": 2, "shrink": False}, Stuck(torch_cpu), tmp_path, lambda e: None)
    assert r["ops"]["matmul"]["by_mode"]["eager"].get("RESULT_ERROR") and r["status"] == "NUMERICAL_ANOMALY_DETECTED"


def test_attention_makes_ops_needs_attention_and_exit_one(tmp_path, torch_cpu, monkeypatch, capsys):
    """A TF32 fingerprint deviation (a fault) while every operator passes: NEEDS_ATTENTION, exit 1."""
    from agrel_public import ops_cli
    monkeypatch.setattr(pp, "measure", lambda backend, modes=None, level="standard": [
        {"path": "matmul fp32 (TF32 on)", "key": "matmul:tf32", "kind": "matmul", "mode": "eager", "declared": "tf32",
         "multiply_bits": 11, "multiply_format": "fp16 or tf32 (11 bits)", "accumulation": ">= 24 bits",
         "conclusion": "multiplies use the declared precision (fp16 or tf32 (11 bits))",
         "algorithm": {"verdict": pp.ATTENTION, "consistent_with_naive": False, "reason": "deviations not explained", "detail": {},
                       "note": pp.ATTENTION_TEXT},
         "attention": ["algorithm fingerprint: deviations not explained"]}])
    r = orun.run_ops({"ops": ["topk_sort"], "level": "quick", "max_cases_per_op": 2, "shrink": False}, torch_cpu, tmp_path, lambda e: None)
    assert r["status"] == "NEEDS_ATTENTION" and r["attention"] and not r["totals"]["all"].get("RESULT_ERROR")
    report = {"result": {**r, "attention": r["attention"]}, "statements": r["statements"], "label": "x"}
    ops_cli.display(report)
    text = capsys.readouterr().out
    assert "NEEDS ATTENTION" in text and "not reported as an anomaly" not in text
    # This run is on the CPU, a software-stack check: no hardware sentence and no `aritheia check`; on CUDA both
    assert "says nothing about hardware" in text and "aritheia check" not in text
    assert "aritheia check" in pp.attention_text({"backend": "torch", "device": "cuda:0"})
    assert "says nothing about hardware" in pp.attention_text({"backend": "torch", "device": "tpu"})
    assert "says nothing about hardware" in pp.attention_text({"backend": "jax", "device": "gpu"})
    assert orun.overall_status({"PASS": 3}, r["attention"]) == "NEEDS_ATTENTION"
    assert orun.overall_status({"PASS": 3, "RESULT_ERROR": 1}, r["attention"]) == "NUMERICAL_ANOMALY_DETECTED"


def test_tf32_fault_on_fingerprint_is_attention_not_precondition():
    """Simulated faulty TF32 tensor core: deterministic wrong values on large data, +/-1 data exact."""
    def faulty_tf32(out, call):
        if np.abs(out).max() > 1e5:
            out = out.copy()
            out.reshape(-1)[::13] += 8.0
        return out
    v = pp.classify_algorithm(NumpyMM(faulty_tf32), None, "eager", "matmul")
    assert v["verdict"] == pp.ATTENTION


# ------------------------------------------------------------------ 2. precision measurements
class Ops1D:
    name, modes = "torch", ("eager",)

    def __init__(self, bits=None, flaky=False):
        self.bits, self.flaky, self.n = bits, flaky, 0

    def run(self, fn, inputs, mode):
        self.n += 1
        a, b = (np.asarray(x, np.float64) for x in inputs)
        if self.bits:
            m, e = np.frexp(a)
            a = np.ldexp(np.trunc(m * 2 ** self.bits) / 2 ** self.bits, e)
        out = a @ b if a.ndim == 2 else (a * b.reshape(-1)[0]).reshape(-1, 1)
        if self.flaky and self.n % 4 == 0:
            out = out * (1 + 2.0 ** -20)
        return (out,)


def test_truncated_operands_are_a_stable_clean_precision_setting():
    ob = pp.operand_bits_checked(Ops1D(bits=8), None, "eager", "matmul", "fp32")
    assert ob["bits"] == 8 and ob["stable"] and ob["clean"] and ob["reason"] is None


def test_unstable_operand_measurement_needs_attention():
    ob = pp.operand_bits_checked(Ops1D(flaky=True), None, "eager", "matmul", "fp32")
    assert ob["reason"] and not ob["stable"]
    odd = pp.operand_bits_checked(Ops1D(bits=13), None, "eager", "matmul", "fp32")
    assert odd["reason"] and "not a known format" in odd["reason"]


def test_soak_keeps_declared_bounds_and_needs_attention_when_the_measurement_is_unclean(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "measure_path", lambda jb, torch, device, path, level="quick": {
        "path": path, "multiply_bits": 8, "multiply_format": "bf16 (8 bits)", "accumulation_bits": 24, "accumulation": ">= 24 bits",
        "attention": ["operand precision: operand-precision measurement differs between repeats or scalings (intermittent)"]})
    r = rp.run_soak({"seed": 9, "kinds": ["rich_mantissa"], "precisions": ["fp32"], "rounds": 3, "duration_s": None, "start_round": 0},
                    "cpu", tmp_path, lambda e: None)
    assert r["status"] == "NEEDS_ATTENTION" and r["attention"]
    assert all("limits" not in json_row for json_row in [rp.plan(9, i, "rich_mantissa", "fp32", "local") for i in range(3)])
    assert r["measured_precision"][0]["notice"].startswith("needs attention")


# ------------------------------------------------------------------ 3. INT8 / lowp
def test_int8_shape_rule_v2_and_v1_records_replay():
    assert lowp.shape_rule("int8", 97, 256, 64, version=2) == (104, 256, 64)
    assert lowp.shape_rule("int8", 97, 256, 64) == (128, 256, 64)  # v4: all multiples of 32
    assert lowp.shape_rule("int8", 97, 256, 64, version=1) == (97, 256, 64)
    p2 = rp.plan(5, 3, "rich_mantissa", "int8", "local")
    assert p2["lowp_shape_rule"] == 4 and all(p2[d] % 32 == 0 for d in ("m", "k", "n"))  # Rule v4
    assert lowp.shape_rule("int8", 97, 80, 64, version=2) == (104, 80, 64)
    assert lowp.shape_rule("int8", 97, 80, 64, version=3) == (104, 96, 64)
    p1 = rp.plan(5, 3, "rich_mantissa", "int8", "local", lowp_rule=1)
    p1.pop("lowp_shape_rule")  # a v1 record has no rule key
    regenerated = rp.plan(5, 3, "rich_mantissa", "int8", "local", p1.get("generator"), None, 1)
    regenerated.pop("lowp_shape_rule")
    assert regenerated == p1
    assert "lowp_shape_rule" not in rp.plan(5, 3, "rich_mantissa", "fp32", "local")


def test_interface_errors_are_not_applicable_with_the_original_text():
    exc = RuntimeError("self.size(0) needs to be greater than 16, but got 9")
    why = lowp.interface_error(exc)
    assert why.startswith("LOWP_INTERFACE_REJECTED_ARGUMENTS") and "needs to be greater than 16" in why
    assert lowp.interface_error(RuntimeError("CUDA error: an illegal memory access was encountered")) is None


def test_soak_counts_lowp_interface_errors_as_not_applicable_with_text(tmp_path, monkeypatch):
    def reject(torch, p, device, A, B):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")
    monkeypatch.setattr(rp, "execute", reject)
    monkeypatch.setattr(rp, "measure_path", lambda *a: {"path": "int8"})
    r = rp.run_soak({"seed": 1, "kinds": ["signed_unit"], "precisions": ["int8"], "rounds": 3, "duration_s": None, "start_round": 0,
                     "measure_precision": False}, "cpu", tmp_path, lambda e: None)
    assert r["rounds_error"] == 0 and r["rounds_not_applicable"] == 3 and r["status"] != "INCOMPLETE"
    assert "CUBLAS_STATUS_NOT_SUPPORTED" in r["error_samples"][0]["error"]


def test_ops_runtime_error_text_reaches_the_report(tmp_path, torch_cpu):
    class Broken:
        def __init__(self, inner):
            self.inner, self.name, self.modes, self.x64 = inner, inner.name, inner.modes, inner.x64

        def __getattr__(self, item):
            return getattr(self.inner, item)

        def run(self, fn, inputs, mode):
            raise RuntimeError("device kernel launch failed: code 719")
    r = orun.run_ops({"ops": ["topk_sort"], "level": "quick", "max_cases_per_op": 1, "shrink": False, "platform_probe": False},
                     Broken(torch_cpu), tmp_path, lambda e: None)
    assert r["status"] == "INCOMPLETE"
    assert any("code 719" in f["detail"] for f in r["failures"])


def test_host_answers_use_exact_float64_blas():
    a = np.random.RandomState(0).randint(-127, 128, (64, 4096))
    b = np.random.RandomState(1).randint(-127, 128, (4096, 32))
    assert np.array_equal(rp._exact_mm(a, b, 4096 * 127 * 127), a @ b)
    p = rp.plan(2, 7, "rich_mantissa", "fp64", "local")
    A, B, E = rp.operands(p)
    assert np.array_equal(E, A.astype(object).dot(B.astype(object)).astype(np.int64)) if A.ndim == 2 else True


# ------------------------------------------------------------------ 4. precision paths for multiply-add operators
def test_multiply_add_operators_run_on_every_supported_path(tmp_path, torch_cpu):
    r = orun.run_ops({"ops": ["matmul", "conv2d"], "level": "quick", "max_cases_per_op": 2, "shrink": False, "platform_probe": False},
                     torch_cpu, tmp_path, lambda e: None)
    mm, cv = r["ops"]["matmul"]["paths"], r["ops"]["conv2d"]["paths"]
    assert mm["run"] == ["fp32", "bf16", "fp16"] and mm["not_run"] == {"tf32": "TF32_IS_CUDA_ONLY"}
    assert "fp16 / library_default" in cv["run"] and "fp32 / pinned" in cv["run"] and "tf32 / pinned" in cv["not_run"]
    assert r["ops"]["matmul"]["cases"] == 2 * 3 and r["status"] == "NO_ANOMALY_OBSERVED"


def test_tensor_core_paths_use_exact_bounds():
    for dt in oc.MULADD_PATHS:
        for k in (1, 64, 300, 4096):
            case = oc.make_matmul({"batch": 1, "m": 3, "k": k, "n": 2, "dtype": dt, "op": "mm", "layout_a": "contiguous",
                                   "layout_b": "contiguous"}, np.random.RandomState(k))
            a, b = case.inputs
            assert (np.abs(a.astype(np.int64)) @ np.abs(b.astype(np.int64))).max() <= oc.OUT_LIMIT[dt]
            assert np.abs(a).max() <= 3 and np.abs(b).max() <= 3  # <= 2 significant bits: exact in TF32 and BF16


def test_path_context_pins_tf32_and_convolution_policy(torch_cpu):
    t = torch_cpu.torch
    with torch_cpu.path_context("fp32", "pinned"):
        assert not t.backends.mkldnn.enabled
    with torch_cpu.path_context("fp32", "library_default"):
        assert t.backends.mkldnn.enabled
    assert torch_cpu.op_path_support("tf32") == "TF32_IS_CUDA_ONLY"
    assert TorchBackend("mps").op_path_support("fp32", "pinned") == "MPS_CONVOLUTION_ALGORITHM_CANNOT_BE_PINNED"


def test_crashed_ops_worker_makes_the_run_incomplete(tmp_path, monkeypatch):
    """A worker that dies after writing ops.json (status RUNNING) must not be merged as a pass."""
    from agrel_public import ops_cli, processes
    from agrel_public.common import save_json

    def crash(job, on_event, timeout):
        out = __import__("pathlib").Path(job["out"])
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / "ops.json", {"ops": {}, "failures": [], "backend": {"backend": "torch"}, "status": "RUNNING", "platform": []})
        (out / "worker_stderr.log").write_text("TypeError: boom\n")
        return 1
    monkeypatch.setattr(processes, "run_worker", crash)
    code = cli.main(["ops", "--backend", "torch", "--device", "cpu", "--ops", "topk_sort", "--out", str(tmp_path / "o")])
    rep = load_json(tmp_path / "o" / "report.json")
    assert code == 2 and rep["result"]["status"] == "INCOMPLETE" and "boom" in rep["result"]["passes"][0]["worker_error"]


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="JAX not installed")
def test_multiply_add_paths_on_jax_run_ops(tmp_path):
    from agrel_public.backends import JaxBackend
    r = orun.run_ops({"ops": ["matmul", "conv2d", "topk_sort"], "level": "quick", "max_cases_per_op": 2, "shrink": False,
                      "platform_probe": False}, JaxBackend("cpu"), tmp_path, lambda e: None)
    assert r["status"] == "NO_ANOMALY_OBSERVED"
    assert r["ops"]["matmul"]["paths"]["not_run"] == {"tf32": "TF32_PATH_IS_DEFINED_FOR_PYTORCH_CUDA_ONLY"}
    assert r["ops"]["conv2d"]["paths"]["run"] == ["fp32 / library_default", "bf16 / library_default", "fp16 / library_default"]

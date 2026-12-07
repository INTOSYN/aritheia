"""Throughput as performance data only; operator interface additions (exact precondition, kernel_files, replay with
plugins, bound source, record isolation)."""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import aritheia  # noqa: E402
from aritheia.operators import Axes, Case, Operator, OperatorRejected, exact_matmul_case  # noqa: E402
from agrel_public import operators as U, ops_runner as R  # noqa: E402
from agrel_public.backends import TorchBackend  # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    U.clear()
    U.PLATFORM_ACC.clear()
    yield
    U.clear()
    U.PLATFORM_ACC.clear()


# ------------------------------------------------------------------ 1. exact precondition
class _Flags:
    def __init__(self, bf16=True, fp16=True, tf32=False):
        self.allow_bf16_reduced_precision_reduction = bf16
        self.allow_fp16_reduced_precision_reduction = fp16
        self.allow_tf32 = tf32


class _FakeTorch:
    def __init__(self, prec="highest", **flags):
        self._prec = prec
        self.backends = type("B", (), {"cuda": type("C", (), {"matmul": _Flags(**flags)})()})()

    def get_float32_matmul_precision(self):
        return self._prec


def _backend(device="cuda:0", **kw):
    return type("FB", (), {"name": "torch", "device": device, "torch": _FakeTorch(**kw)})()


def _icase(a, b):
    return U._internal_case(exact_matmul_case(a, b))


def test_exact_matmul_case_fills_in_its_requirements():
    a = np.full((2, 600), 1.0)
    b = np.full((600, 3), 1.0)
    c = exact_matmul_case(a, b)
    assert c.requires["operand_bits"] == 1 and c.requires["max_partial_sum"] == 600 and c.requires["accumulator_bits"] == 10
    assert c.expected[0].dtype == np.int64 and (c.expected[0] == 600).all()


def test_reduced_precision_reduction_setting_makes_a_wide_case_not_judged():
    case = _icase(np.ones((2, 200)), np.ones((200, 2)))          # sums up to 200: exact in bf16 output (<= 256)
    why, st = U.exact_precondition(_backend(bf16=True), {"dtype": "bf16"}, case)
    assert st == "verified"                                       # 8 bits are enough for 200
    case = _icase(np.ones((2, 257)), np.ones((257, 2)))           # 257 is not a bf16 value (300 = 75 x 4 would be)
    why, st = U.exact_precondition(_backend(bf16=False), {"dtype": "bf16"}, case)
    assert st == "not_met" and "not exactly representable" in why
    # a case whose answers are small but whose partial sums are large (cancellation): the setting decides
    a = np.concatenate([np.full((1, 300), 1.0), np.full((1, 300), -1.0)], axis=1)
    case = _icase(a, np.ones((600, 1)))
    why, st = U.exact_precondition(_backend(bf16=True), {"dtype": "bf16"}, case)
    assert st == "not_met" and "allow_bf16_reduced_precision_reduction" in why and "not judged" in why
    why, st = U.exact_precondition(_backend(bf16=False), {"dtype": "bf16"}, case)
    assert st == "verified"


def test_tf32_and_matmul_precision_settings_narrow_the_operands():
    case = _icase(np.full((2, 4), 4097.0), np.ones((4, 2)))      # 13-bit operands
    why, st = U.exact_precondition(_backend(), {"dtype": "tf32"}, case)
    assert st == "not_met" and "TF32" in why
    why, st = U.exact_precondition(_backend(prec="medium"), {"dtype": "fp32"}, case)
    assert st == "not_met" and "medium" in why
    why, st = U.exact_precondition(_backend(prec="highest"), {"dtype": "fp32"}, case)
    assert st == "verified"


def test_a_measured_width_only_tightens():
    case = _icase(np.ones((2, 5000)), np.ones((5000, 2)))        # 13-bit sums, fp32
    U.PLATFORM_ACC["fp32"] = 12
    assert U.exact_precondition(_backend(), {"dtype": "fp32"}, case)[1] == "not_met"
    U.PLATFORM_ACC["fp32"] = 40                                   # a wider measurement never widens past 24
    assert U._settings(_backend(), "fp32")[1] == 24


def test_undeclared_cases_run_as_before_and_say_so(tmp_path):
    def make(p, rng):
        a = rng.randint(-3, 4, (4, p["k"])).astype(np.float32)
        return Case((a,), (a.astype(np.int64).sum(axis=1),))
    aritheia.register_operator(Operator(name="u_rowsum", shapes=Axes(numeric={"k": (1, 65)}, base={"k": 8}), dtypes=("fp32",),
                                        make=make, torch=lambda p, ctx: (lambda a: a.sum(dim=1))))
    s = R.run_ops({"suite": "exact", "ops": ["u_rowsum"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    e = s["user_ops"]["u_rowsum"]
    assert e["exact_precondition"] == {"not_verified": sum(e["by_mode"]["eager"].values()) - e["by_mode"]["eager"].get("SKIPPED_BUDGET", 0)} or e["exact_precondition"].get("not_verified")
    assert s["user_status"] == "NO_ANOMALY_OBSERVED"


def test_a_user_case_beyond_the_output_range_is_never_a_result_error(tmp_path):
    def make(p, rng):
        return exact_matmul_case(np.full((2, 257), 1.0, np.float32), np.ones((257, 2), np.float32))  # 257 is not a bf16 value
    aritheia.register_operator(Operator(name="u_wide", shapes=Axes(numeric={"k": (1, 9)}, base={"k": 4}), dtypes=("bf16",),
                                        make=make, torch=lambda p, ctx: (lambda a, b: (
                                            a.to(ctx.torch.bfloat16 if p["dtype"] == "bf16" else ctx.torch.float64)
                                            @ b.to(ctx.torch.bfloat16 if p["dtype"] == "bf16" else ctx.torch.float64)))))
    s = R.run_ops({"suite": "exact", "ops": ["u_wide"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    t = s["user_totals"]
    assert not t.get("RESULT_ERROR") and t.get("NOT_APPLICABLE") and s["user_ops"]["u_wide"]["exact_precondition"].get("not_met")


# ------------------------------------------------------------------ 2. kernel_files
PLUGIN = '''
import numpy as np, aritheia
from aritheia.operators import Axes, Case, Operator
def make(p, rng):
    a = rng.randint(-5, 6, size=(p["n"],)).astype(np.float32)
    return Case((a,), (a.astype(np.int64) * 2,))
def impl(p, ctx):
    return lambda a: a * 2 + (1 if a.numel() > 16 else 0)
aritheia.register_operator(Operator(name="u_kf", make=make, torch=impl, kernel_files=KF,
                                    shapes=Axes(numeric={"n": (1, 80)}, values={"n": [20, 30]}, base={"n": 20})))
'''


def _plugin(tmp_path, kf=("kern.cu",), write_kernel=True, text="__global__ void k() {}"):
    d = tmp_path / "plug"
    d.mkdir(exist_ok=True)
    if write_kernel:
        (d / "kern.cu").write_text(text)
    (d / "p.py").write_text(PLUGIN.replace("KF", repr(tuple(kf))))
    return d / "p.py"


def test_kernel_files_are_hashed_and_recorded_by_name(tmp_path):
    import hashlib
    path = _plugin(tmp_path)
    U.load_plugin(path)
    src = U.SOURCES[0]
    assert src["integrity"] == "plugin and declared kernel files"
    assert src["kernel_files"][0]["file"] == "kern.cu"
    assert src["kernel_files"][0]["sha256"] == hashlib.sha256((path.parent / "kern.cu").read_bytes()).hexdigest()
    assert str(tmp_path) not in json.dumps(src)


def test_no_kernel_files_means_plugin_file_only_and_a_missing_one_is_refused(tmp_path):
    U.load_plugin(_plugin(tmp_path, kf=()))
    assert U.SOURCES[0]["integrity"] == "plugin file only"
    U.clear()
    with pytest.raises(OperatorRejected) as e:
        U.load_plugin(_plugin(tmp_path / "b", write_kernel=False) if (tmp_path / "b").mkdir() is None else None)
    assert e.value.code == "KERNEL_FILE_MISSING" and "kern.cu" in str(e.value)


# ------------------------------------------------------------------ 3. replay with plugins
def test_replay_of_a_user_failure_needs_its_plugin_and_warns_when_the_code_changed(tmp_path, monkeypatch):
    from agrel_public import attribution as AT
    from agrel_public import exact as X
    monkeypatch.setattr(AT, "other_device", lambda name, dev: None)
    path = _plugin(tmp_path)
    U.load_plugin(path)
    s = R.run_ops({"suite": "exact", "ops": ["u_kf"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path / "run", lambda e: None)
    f = [x for x in s["user_failures"] if x["verdict"] == "RESULT_ERROR"]
    assert f
    folder = sorted((tmp_path / "run" / "failures").iterdir())[0]
    meta = json.loads((folder / "first_failure.json").read_text())
    assert meta["plugin"]["file"] == "p.py" and meta["plugin"]["kernel_files"][0]["file"] == "kern.cu"
    r = X.replay_failure(folder)
    assert r["verdict"] == "RESULT_ERROR" and "code_changed_warning" not in r
    U.clear()
    with pytest.raises(ValueError, match="--plugin"):
        X.replay_failure(folder)
    (path.parent / "kern.cu").write_text("__global__ void k() { /* changed */ }")
    U.load_plugin(path)
    r = X.replay_failure(folder)
    assert "changed since the failure was recorded" in r["code_changed_warning"]


# ------------------------------------------------------------------ 4. bound source
def test_user_declared_bounds_are_labelled_as_the_users(tmp_path, monkeypatch):
    from agrel_public import attribution as AT
    monkeypatch.setattr(AT, "other_device", lambda name, dev: None)

    def make(p, rng):
        a = rng.randint(-8, 9, p["n"]).astype(np.float32)
        return Case((a,), (a.astype(np.float64) + 1.0,), compare="bound", radius=0.25)    # the user's own bound

    def impl(p, ctx):  # right in float64 (the self-check), off by 0.5 in fp32: violates the user's bound
        return lambda a: a + (1.0 if p["dtype"] == "fp64" else 1.5)
    aritheia.register_operator(Operator(name="u_userbound", shapes=Axes(numeric={"n": (1, 9)}, base={"n": 4}), dtypes=("fp32",),
                                        make=make, torch=impl))
    s = R.run_ops({"suite": "exact", "ops": ["u_userbound"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    e = s["user_ops"]["u_userbound"]
    assert e["bound_sources"].get("user") and not e["bound_sources"].get("derived")
    bad = [f for f in s["user_failures"]]
    assert bad and all("declared by the user" in f["detail"] for f in bad)
    assert U._internal_case(aritheia.operators.bound_case([np.ones(3, np.float32)], lambda x: x + x, "fp32")).bound_source == "derived"


@pytest.mark.parametrize("fault", ["nonfinite", "shape"])
def test_bound_cases_with_no_finite_ratio_are_reported(tmp_path, monkeypatch, fault):
    from agrel_public import attribution as AT
    monkeypatch.setattr(AT, "other_device", lambda name, dev: None)
    name = "u_noratio_" + fault

    def make(p, rng):
        a = rng.randint(1, 9, p["n"]).astype(np.float32)
        return Case((a,), (a.astype(np.float64) + 1.0,), compare="bound", radius=0.25)

    def impl(p, ctx):  # right in float64 (the self-check); in fp32 the output is infinite or has the wrong shape
        if p["dtype"] == "fp64":
            return lambda a: a + 1.0
        return (lambda a: a * float("inf")) if fault == "nonfinite" else (lambda a: (a + 1.0)[:0])
    aritheia.register_operator(Operator(name=name, shapes=Axes(numeric={"n": (1, 9)}, base={"n": 4}), dtypes=("fp32",),
                                        make=make, torch=impl))
    s = R.run_ops({"suite": "exact", "ops": [name], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    json.dumps(s, allow_nan=False)
    assert s["user_failures"] and all("declared by the user" in f["detail"] for f in s["user_failures"])


# ------------------------------------------------------------------ 5. record isolation
# ------------------------------------------------------------------ PyTorch device passthrough through the real worker
import subprocess  # noqa: E402


def _cli(args, tmp_path):
    return subprocess.run([sys.executable, "-m", "aritheia", *args], capture_output=True, text=True, cwd=ROOT / "src",
                          timeout=600)


def test_passthrough_soak_and_ops_run_in_the_real_worker(tmp_path):
    """A PyTorch device name accepted in the parent must also be accepted by the worker (no "Invalid worker device").
    'cpu:0' takes the passthrough path end to end, through the real worker process."""
    # fp64: the single-precision path on this Mac meets KNOWN-1 (Apple Accelerate, intermittent) now and then
    r = _cli(["soak", "--device", "cpu:0", "--duration", "6s", "--precisions", "fp64", "--offline", "--out", str(tmp_path / "s")], tmp_path)
    rep = json.loads((tmp_path / "s" / "report.json").read_text())["result"]
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert rep["status"] == "NO_ANOMALY_OBSERVED" and rep["rounds_completed"] > 0
    assert not list((tmp_path / "s").glob("**/worker_error.json"))
    r = _cli(["ops", "--device", "cpu:0", "--ops", "gather", "--offline", "--out", str(tmp_path / "o")], tmp_path)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    res = json.loads((tmp_path / "o" / "report.json").read_text())["result"]
    assert res["status"] == "NO_ANOMALY_OBSERVED" and res["ops"]["gather"]["cases"] > 0
    assert not list((tmp_path / "o").glob("**/worker_error.json"))


def test_a_worker_failure_is_reported_with_its_reason(tmp_path):
    # 'meta' parses (the parent only parses the name) but cannot be used: the worker's check fails, and the terminal says why
    r = _cli(["soak", "--device", "meta", "--duration", "5s", "--precisions", "fp32", "--offline", "--out", str(tmp_path / "s")], tmp_path)
    assert r.returncode == 2
    assert "Soak worker failed: ValueError: PyTorch device 'meta' is not usable here" in r.stdout and "worker_error.json" in r.stdout
    r = _cli(["ops", "--device", "meta", "--ops", "gather", "--offline", "--out", str(tmp_path / "o")], tmp_path)
    assert r.returncode == 2 and "ops worker (main pass) failed: ValueError" in r.stdout

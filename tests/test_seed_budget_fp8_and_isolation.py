"""Seed budget of the quick profile, FP8 paths, passthrough devices and process isolation."""
import numpy as np
import pytest
import torch

from agrel_public import random_probes as rp
from agrel_public import attribution as AT
from agrel_public import shapes


# ------------------------------------------------------------------ exact controls of CUDA-only paths on another device
def test_every_cuda_only_path_has_a_named_control():
    for path in ("tf32", "int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1"):
        assert rp.equivalent_path(path, "cpu") in ("fp32", "fp64")
    assert rp.equivalent_path("tf32", "cpu") == "fp32" and rp.equivalent_path("int8", "cpu") == "fp64"
    assert rp.equivalent_path("int8", "mps") is None and rp.equivalent_path("fp8_e4m3", "mps") == "fp32"
    assert rp.equivalent_path("bf16", "cpu") is None
    assert AT.neighbour_path("int8", "cuda:0") == "fp64" and AT.neighbour_path("tf32", "cuda:0") == "fp32"


@pytest.mark.parametrize("path", ["tf32", "int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1"])
@pytest.mark.parametrize("kind", ["signed_unit", "rich_mantissa", "zero_sum"])
def test_the_control_reproduces_the_exact_answer_on_the_cpu(path, kind):
    """The round's own operands (from the real generator) multiplied in the control path give the host answer."""
    ok = 0
    for r in range(6):
        p = rp.plan(11, r, kind, path, "cuda")
        A, B, E = rp.operands(p)
        eq = rp.equivalent_path(path, "cpu")
        outs, a_back, b_back, a_np, b_np = rp.execute_equivalent(torch, p, "cpu", A, B, eq)
        assert rp.check_round(outs[0], E, a_back, b_back, a_np, b_np)[1] == 0
        if eq == "fp64" or np.abs(E).max() < 2 ** 24:
            assert np.array_equal(outs[0], E.astype(np.float64)), (path, kind, r, p["m"], p["k"], p["n"])
            ok += 1
    assert ok == 6


# ------------------------------------------------------------------ quick profile: adaptive seed budget (all devices)
def test_merge_of_two_seed_passes():
    from agrel_public import exact as X
    r1 = {"status": "COMPLETED", "arithmetic_verdict": X.PASS, "iterations_completed": 1, "iterations_requested": 1,
          "checked_values": 10, "bad_values": 0, "mismatch_blocks": 0, "output_sha256": ["a"], "expected_sha256": ["a"],
          "failed": False, "first_anomaly_s": None, "frozen_reference_match": True}
    r2 = dict(r1, iterations_completed=3, iterations_requested=3, checked_values=30, bad_values=2, output_sha256=["b", "c", "d"],
              expected_sha256=["b", "c", "x"], failed=True, first_anomaly_s=1.5, arithmetic_verdict=X.FAIL)
    m = X.merge_seed_results(r1, r2)
    assert m["iterations_completed"] == m["iterations_requested"] == 4 and m["checked_values"] == 40 and m["bad_values"] == 2
    assert m["arithmetic_verdict"] == X.FAIL and m["failed"] and m["first_anomaly_s"] == 1.5 and len(m["output_sha256"]) == 4
    assert X.merge_seed_results(r1, dict(r1))["arithmetic_verdict"] == X.PASS
    spec = {"seeds": list(range(8)), "expected_sha256": list("abcdefgh"), "operand_sha256": list("ABCDEFGH"), "id": "p"}
    c = X.cut_seeds(spec, 1, 4)
    assert c["seeds"] == [1, 2, 3] and c["expected_sha256"] == ["b", "c", "d"] and c["operand_sha256"] == ["B", "C", "D"]


@pytest.mark.parametrize("budget, expect_all", [(1e6, True), (0.0, False)])
def test_stack_check_seed_budget_runs_first_seed_then_what_fits(tmp_path, budget, expect_all):
    import json, subprocess, sys, pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    out = tmp_path / "sc"
    cmd = [sys.executable, "-m", "aritheia", "stack-check", "--device", "cpu", "--probe-groups", "biomed_rag",
           "--precisions", "fp32", "--seed-budget", str(budget), "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root / "src")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    card = json.loads((out / "report.json").read_text())["cards"][0]
    sb = card["diagnosis"]["seed_budget"]
    assert sb["seeds_available"] == 8 and sb["seeds_run"] == (8 if expect_all else 1)
    probes = [p for p in card["diagnosis"]["probes"] if "iterations_requested" in p and p.get("config")]
    assert probes and all(p["iterations_completed"] == sb["seeds_run"] for p in probes)
    assert card["diagnosis"]["assessment"]["status"] == "NO_ANOMALY_OBSERVED"
    assert f"{sb['seeds_run']} of the 8 reference seeds" in r.stdout


def test_quick_profile_passes_the_seed_budget_on_every_device():
    from agrel_public import run_profiles as RP
    for dev in ("cpu", "mps", "cuda:0"):
        argv = RP.steps("quick", dev)[0][1]
        assert argv[argv.index("--seed-budget") + 1] == str(RP.quick_seed_budget())
        assert "--seed-budget" not in RP.steps("standard", dev)[0][1]
    assert "native probes always run" in RP.quick_scope("quick", "cuda:0")


# ------------------------------------------------------------------ PyTorch on any device name (TorchTPU-like fake)
from torch.utils._python_dispatch import TorchDispatchMode


class FakeTpuMatmul(TorchDispatchMode):
    """A device that multiplies fp32 with BF16 operands on large products unless the float32 matmul precision is
    'highest' (as with torch_tpu 0.2.0: 24 bits for N = 1, 8 bits from 128x256x128)."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default, torch.ops.aten.matmul.default) and torch.get_float32_matmul_precision() != "highest":
            a, b = args[0], args[1]
            if a.dtype == torch.float32 and a.shape[-1] >= 128 and b.shape[-1] >= 128:
                args = (a.to(torch.bfloat16).to(torch.float32), b.to(torch.bfloat16).to(torch.float32)) + tuple(args[2:])
        return func(*args, **kwargs)


@pytest.fixture
def passthrough_cpu(monkeypatch):
    """The CPU, classified as a passthrough device: every product code path that asks the device kind sees 'passthrough'."""
    from agrel_public import backends
    real = backends.torch_device_kind
    monkeypatch.setattr(backends, "torch_device_kind", lambda d: "passthrough" if str(d) == "cpu" else real(d))
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    with FakeTpuMatmul():
        yield
    torch.set_float32_matmul_precision(old)


def test_passthrough_platform_row_names_the_matmul_precision_setting(passthrough_cpu):
    from agrel_public import platform_probe as pp
    from agrel_public.backends import TorchBackend
    rows = {r["key"]: r for r in pp.measure(TorchBackend("cpu"), ["eager"]) if "error" not in r}
    fp32 = next(r for k, r in rows.items() if k.startswith("matmul") and r["declared"] == "fp32")
    assert fp32["float32_matmul_precision"] == "medium"
    assert fp32["multiply_bits"] == 8 and "set_float32_matmul_precision('highest')" in fp32["conclusion"]
    assert not fp32.get("precision_below_declared")          # a setting, not "below declared"
    small = [o for o in fp32["operand_bits_by_shape"] if o["bits"] == 24]
    assert small, "shape-dependent: N = 1 keeps 24 bits"


def test_passthrough_paths_and_cuda_only_entry_points(passthrough_cpu):
    from agrel_public import exact, lowp
    assert exact.path_support(torch, "cpu", "tf32")[0] == "UNSUPPORTED"
    for path in ("int8", "fp8_e4m3", "fp4_e2m1"):
        state, why = lowp.torch_support(torch, "cpu", path)
        assert state == "UNSUPPORTED" and why.startswith("CUDA_ONLY_ENTRY_POINT_ON_PASSTHROUGH_DEVICE")


def test_passthrough_soak_uses_the_measured_width_and_a_highest_pass(tmp_path, passthrough_cpu):
    r = rp.run_soak({"seed": 5, "kinds": list(rp.KINDS), "precisions": ["fp32"], "rounds": 24, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    m = r["measured_precision"][0]
    assert m["multiply_bits"] == 8 and m["shape_dependent"]
    assert r["exec_modes"] == ["highest"] and any(k.endswith("@highest") for k in r["cells"])
    assert r["rounds_failed"] == 0 and r["status"] == "NO_ANOMALY_OBSERVED", (r.get("failures"), r.get("attribution"))
    assert r["stack"]["float32_matmul_precision"] == "medium" and r["stack"]["device_kind"] == "passthrough"


def test_passthrough_soak_with_the_settings_effect_ignored_would_fail(tmp_path, passthrough_cpu, monkeypatch):
    """Control: if the measured width were not used, the default-setting rounds would fail on the fake device."""
    monkeypatch.setattr(rp, "measure_path", lambda jb, t, d, path, level="quick": {"path": path, "multiply_bits": 24, "accumulation_bits": 24})
    r = rp.run_soak({"seed": 5, "kinds": ["rich_mantissa"], "precisions": ["fp32"], "rounds": 12, "duration_s": None,
                     "start_round": 0, "attribution": False}, "cpu", tmp_path, lambda e: None)
    cells = r["cells"]
    assert cells["rich_mantissa@fp32"]["failed"] > 0 and cells["rich_mantissa@fp32@highest"]["failed"] == 0


# ------------------------------------------------------------------ exact cases exposing precision below the declared type
from agrel_public import known_issues as KI, ops_catalog as oc
MAC = {"system": "Darwin", "machine": "arm64", "macos": "26.0", "torch": "2.12.1", "blas": "accelerate", "mlx": "0.31.2"}


def test_cancellation_case_is_exact_with_fp32_accumulation_and_zero_with_half_accumulation():
    op = oc.by_name()["matmul_cancellation"]
    for dt in ("bf16", "fp16"):
        p = {"m": 5, "k": 1500, "n": 3, "layout_a": "contiguous", "layout_b": "contiguous", "dtype": dt}
        case = op.make(p, np.random.RandomState(1))
        a, b = case.inputs
        assert np.array_equal(a.astype(np.float64) @ b.astype(np.float64), case.expected[0])   # FP32/FP64 accumulation
        half = np.float16 if dt == "fp16" else None
        acc = np.zeros((5, 3), np.float64)
        for j in range(1500):   # a running sum kept in the half format (bf16 emulated by rounding to 8 bits)
            acc = acc + np.outer(a[:, j], b[j])
            acc = acc.astype(half).astype(np.float64) if half else np.vectorize(lambda v: float(np.float32(v)) if v == 0 else
                                                                                round(v / 2.0 ** (np.floor(np.log2(abs(v))) - 7)) * 2.0 ** (np.floor(np.log2(abs(v))) - 7))(acc)
        assert not np.array_equal(acc, case.expected[0])
    with pytest.raises(ValueError):
        op.make(dict(p, k=600), np.random.RandomState(1))


def test_cancellation_and_wide_fp64_pass_on_torch_cpu():
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    b = TorchBackend("cpu")
    for name, p in (("matmul_cancellation", {"m": 4, "k": 1100, "n": 2, "layout_a": "transposed", "layout_b": "contiguous", "dtype": "bf16"}),
                    ("conv2d_wide_fp64", {"n": 1, "c": 3, "o": 2, "h": 8, "w": 8, "k": 3, "s": 1, "d": 1, "pad": 1, "dtype": "fp64",
                                          "conv_alg": "pinned"})):
        res, _ = R.run_case(b, oc.by_name()[name], p, 3, "eager")
        assert res["verdict"] == R.PASS, (name, res)


def test_wide_fp64_case_is_wrong_when_computed_in_float32():
    op = oc.by_name()["conv2d_wide_fp64"]
    p = {"n": 1, "c": 2, "o": 2, "h": 6, "w": 6, "k": 3, "s": 1, "d": 1, "pad": 0, "dtype": "fp64"}
    case = op.make(p, np.random.RandomState(2))
    x, w = (t.astype(np.float32) for t in case.inputs)
    y32 = torch.nn.functional.conv2d(torch.from_numpy(x), torch.from_numpy(w)).numpy().astype(np.float64)
    assert not np.array_equal(y32, case.expected[0])
    hit = KI.match_ops("conv2d_wide_fp64", p, "mlx", case.inputs, (y32,), case.expected, env=MAC, device="cpu")
    assert hit and hit[0] == "KNOWN-7d"
    for change in ({"mlx": "0.33.0"}, {"system": "Linux"}):
        assert KI.match_ops("conv2d_wide_fp64", p, "mlx", case.inputs, (y32,), case.expected, env={**MAC, **change}, device="cpu") is None
    assert KI.match_ops("conv2d_wide_fp64", p, "mlx", case.inputs, (y32,), case.expected, env=MAC, device="gpu") is None
    off = y32.copy(); off.flat[0] += 0.5      # not a float32 computation
    assert KI.match_ops("conv2d_wide_fp64", p, "mlx", case.inputs, (off,), case.expected, env=MAC, device="cpu") is None


def test_known7c_case_matching_needs_zeros_where_the_answer_is_one():
    want = np.array([[1, -1], [1, 1]])
    p = {"dtype": "bf16", "k": 1500}
    got = np.array([[0, 0], [1, 1]], np.float64)
    assert KI.match_ops("matmul_cancellation", p, "mlx", (), (got,), (want,), env=MAC, device="cpu")[0] == "KNOWN-7c"
    assert KI.match_ops("matmul_cancellation", p, "mlx", (), (np.array([[2, 0], [1, 1.0]]),), (want,), env=MAC, device="cpu") is None
    assert KI.match_ops("matmul_cancellation", {**p, "dtype": "fp32"}, "mlx", (), (got,), (want,), env=MAC, device="cpu") is None
    assert KI.match_ops("matmul_cancellation", p, "torch", (), (got,), (want,), env=MAC, device="cpu") is None


def test_an_entry_without_a_second_device_by_design_needs_its_stated_reason():
    from agrel_public import attribution as AT
    e = KI.entry("KNOWN-7d")
    det = {"runs": 3, "failed": 3, "bitwise_identical": True}
    assert AT.classify("cpu", det, {"device": None, "why": "gpu: NOT_APPLICABLE (MLX_FLOAT64_IS_CPU_ONLY)"}, entry=e)[0] == AT.KNOWN
    assert AT.classify("cpu", {"runs": 3, "failed": 1, "bitwise_identical": False},
                       {"device": None, "why": "x"}, entry=e)[0] != AT.KNOWN           # not reproducible
    assert AT.classify("cpu", det, {"device": "gpu", "runs": 2, "failed": 2, "bitwise_identical": True}, entry=e)[0] != AT.KNOWN


def test_separate_process_trial_scope_and_skip(monkeypatch):  # No built-in trigger, the case itself is tried
    from agrel_public import isolated as I
    assert I.applies("mlx") and not I.applies("torch") and not I.applies("jax")  # every MLX case, nothing else
    assert I.consistent_with_known("cpu", "bf16", True) and I.consistent_with_known("mlx:cpu", "bf16", True)
    for args in (("gpu", "bf16", True), ("cpu", "fp32", True), ("cpu", "fp16", True), ("cpu", "bf16", False)):
        assert not I.consistent_with_known(*args), args
    import subprocess
    import sys

    def child(script):  # a stand-in for the trial process: reads one case, then behaves as scripted
        def start(self):
            self.proc = subprocess.Popen([sys.executable, "-c", "import os, signal, sys\nfor line in sys.stdin:\n" + script],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        return start
    t = I._Trials()
    monkeypatch.setattr(I._Trials, "_start", child("    os.kill(os.getpid(), signal.SIGSEGV)"))
    assert t.run("x") is True                                     # killed by a signal: skipped
    monkeypatch.setattr(I._Trials, "_start", child("    print('error', flush=True)"))
    assert t.run("x") is False                                    # an ordinary error: the case runs here as usual
    t.close()
    monkeypatch.setattr(I._Trials, "_start", child("    print('ok', flush=True)"))
    assert t.run("x") is False
    first = t.proc
    assert t.run("y") is False and t.proc is first                # one process serves several cases
    t.close()


def test_a_case_that_ends_its_trial_abnormally_is_skipped(monkeypatch):
    mx = pytest.importorskip("mlx.core")  # noqa: F841
    from agrel_public import isolated as I, ops_runner as R
    from agrel_public.backends import make_backend
    monkeypatch.setattr(I, "ended_abnormally", lambda *a, **k: True)
    p = {"m": 8, "k": 64, "n": 8, "batch": 1, "op": "mm", "layout_a": "contiguous", "layout_b": "contiguous", "dtype": "bf16"}
    res, _ = R.run_case(make_backend("mlx", "cpu"), oc.by_name()["matmul"], p, 1, "eager")
    assert res["verdict"] == R.KNOWN and res["detail"] == "process terminated abnormally; case skipped (consistent with KNOWN-7e)"
    res, _ = R.run_case(make_backend("mlx", "cpu"), oc.by_name()["matmul"], dict(p, dtype="fp32"), 1, "eager")
    assert res["verdict"] == R.ERROR and res["detail"] == "process terminated abnormally; case skipped"  # incomplete
    monkeypatch.setattr(I, "ended_abnormally", lambda *a, **k: False)
    res, _ = R.run_case(make_backend("mlx", "cpu"), oc.by_name()["matmul"], dict(p, dtype="fp32"), 1, "eager")
    assert res["verdict"] == R.PASS


def test_torch_cases_are_never_tried_apart(monkeypatch):
    from agrel_public import isolated as I, ops_runner as R
    from agrel_public.backends import make_backend
    monkeypatch.setattr(I, "ended_abnormally", lambda *a, **k: pytest.fail("torch is not isolated"))
    p = {"m": 8, "k": 64, "n": 8, "batch": 1, "op": "mm", "layout_a": "contiguous", "layout_b": "contiguous", "dtype": "bf16"}
    assert R.run_case(make_backend("torch", "cpu"), oc.by_name()["matmul"], p, 1, "eager")[0]["verdict"] == R.PASS


def test_real_trial_runs_a_normal_bf16_case():
    pytest.importorskip("mlx.core")
    from agrel_public import ops_runner as R
    from agrel_public.backends import make_backend
    p = {"m": 8, "k": 64, "n": 8, "batch": 1, "op": "mm", "layout_a": "contiguous", "layout_b": "contiguous", "dtype": "bf16"}
    res, _ = R.run_case(make_backend("mlx", "cpu"), oc.by_name()["matmul"], p, 1, "eager")
    assert res["verdict"] == R.PASS, res

# ------------------------------------------------------------------ FP8 completion: fake device with a 14-bit fast accumulator
from agrel_public import fp8 as F8

FAST_BITS = 14
CALLS = []


def fake_scaled_mm(a, b, scale_a=None, scale_b=None, out_dtype=None, use_fast_accum=False, **kw):
    """Checks the argument contract, then computes with the simulator (14-bit accumulator when fast)."""
    f8 = torch.float8_e4m3fn
    assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == f8 and b.dtype == f8
    assert a.is_contiguous() and b.t().is_contiguous(), "A row-major, B column-major"
    m, k = a.shape
    assert b.shape[0] == k and k % 16 == 0 and b.shape[1] % 16 == 0
    assert scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32
    if scale_a.dim() == 0:
        assert scale_b.dim() == 0
        mode = "tensor"
    else:
        assert tuple(scale_a.shape) == (m, 1) and tuple(scale_b.shape) == (1, b.shape[1]) and scale_a.is_contiguous()
        mode = "rowwise"
    assert out_dtype in (torch.float32, torch.bfloat16)
    CALLS.append((mode, out_dtype, bool(use_fast_accum)))
    av = a.to(torch.float32).numpy()
    btv = b.t().to(torch.float32).numpy()
    y = F8.simulate(av, btv, scale_a.numpy().reshape(-1), scale_b.numpy().reshape(-1), mode,
                    "bf16" if out_dtype == torch.bfloat16 else "fp32", acc_bits=FAST_BITS if use_fast_accum else None)
    return torch.from_numpy(y).to(out_dtype)


@pytest.fixture
def fake_fp8(monkeypatch):
    from agrel_public import ops_catalog as oc_
    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)
    oc_._LOWP_SUPPORT.clear()
    oc_.FP8_ACC.clear()
    CALLS.clear()
    yield
    oc_._LOWP_SUPPORT.clear()
    oc_.FP8_ACC.clear()


def test_fp8_accumulator_is_measured_per_mode(fake_fp8):
    assert rp.measure_fp8(torch, "cpu", "fp8_e4m3")["accumulation_bits"] >= 24   # the fake's exact path: 25 (2^24 + 1 in float64)
    assert rp.measure_fp8(torch, "cpu", "fp8_e4m3_fast")["accumulation_bits"] == FAST_BITS


def test_fp8_soak_generates_rich_and_zero_sum_data_for_the_measured_width(tmp_path, fake_fp8):
    r = rp.run_soak({"seed": 13, "kinds": list(rp.KINDS), "precisions": ["fp8_e4m3", "fp8_e4m3_fast"], "rounds": 90,
                     "duration_s": None, "start_round": 0, "attribution": False}, "cpu", tmp_path, lambda e: None)
    assert r["rounds_failed"] == 0 and r["rounds_error"] == 0 and r["status"] == "NO_ANOMALY_OBSERVED", r.get("error_samples")
    widths = {m["path"]: m["accumulation_bits"] for m in r["measured_precision"]}
    assert widths["fp8_e4m3"] >= 24 and widths["fp8_e4m3_fast"] == FAST_BITS
    assert all(c["passed"] > 0 for c in r["cells"].values()) and len(r["cells"]) == 6
    assert {c[0] for c in CALLS} == {"tensor", "rowwise"} and torch.bfloat16 in {c[1] for c in CALLS}


def test_fp8_fast_data_generated_for_24_bits_would_fail_on_the_fake(tmp_path, fake_fp8, monkeypatch):
    """Control: the measured width matters. Data for 24 bits on the 14-bit fast accumulator give wrong results."""
    real = rp.measure_fp8
    monkeypatch.setattr(rp, "measure_fp8", lambda t, d, path: {**real(t, d, path), "accumulation_bits": 24})
    r = rp.run_soak({"seed": 13, "kinds": ["rich_mantissa", "zero_sum"], "precisions": ["fp8_e4m3_fast"], "rounds": 30,
                     "duration_s": None, "start_round": 0, "attribution": False}, "cpu", tmp_path, lambda e: None)
    assert r["cells"]["zero_sum@fp8_e4m3_fast"]["failed"] > 0   # zero-sum partial sums reach 2^15 > 2^14


def test_fp8_without_a_measurement_runs_plus_minus_one_only(tmp_path, fake_fp8, monkeypatch):
    monkeypatch.setattr(rp, "measure_fp8", lambda t, d, path: {"path": path, "error": "simulated: not measurable"})
    r = rp.run_soak({"seed": 13, "kinds": list(rp.KINDS), "precisions": ["fp8_e4m3"], "rounds": 9, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    assert set(c["kind"] for c in r["cells"].values()) == {"signed_unit"}
    assert all(u["reason"].startswith("FP8_ACCUMULATOR_WIDTH_NOT_MEASURED") for u in r["unsupported_pairs"])


def test_fp8_ops_cases_cover_kinds_scales_and_outputs_and_pass(tmp_path, fake_fp8):
    from agrel_public import ops_runner as R, ops_catalog as oc_
    from agrel_public.backends import TorchBackend
    s = R.run_ops({"suite": "exact", "ops": ["matmul_lowp"], "level": "standard", "max_cases_per_op": 400}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    assert oc_.FP8_ACC["fp8_e4m3"] >= 24 and oc_.FP8_ACC["fp8_e4m3_fast"] == FAST_BITS
    assert not s["totals"]["all"].get(R.RESULT_ERROR) and not s["totals"]["all"].get(R.ERROR), s["failures"][:3]
    seen = {oc_.fp8_case({"m": p["m"], "k": p["k"], "n": p["n"], "path": "fp8_e4m3"}) for p in shapes.sweep(oc_.LOWP_AXES, "standard")}
    assert {k for k, _, _ in seen} == {"signed_unit", "rich_mantissa", "zero_sum"} and {m for _, m, _ in seen} == {"tensor", "rowwise"}


def test_fp8_library_rejection_and_our_errors_are_told_apart(tmp_path, fake_fp8, monkeypatch):
    from agrel_public import ops_runner as R, ops_catalog as oc_
    from agrel_public.backends import TorchBackend
    oc_.FP8_ACC.update({"fp8_e4m3": 24})
    op = oc_.by_name()["matmul_lowp"]
    p = {"m": 16, "k": 64, "n": 32, "path": "fp8_e4m3"}
    monkeypatch.setattr(torch, "_scaled_mm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Only bf16 high precision output types are supported for row-wise scaling.")))
    res, _ = R.run_case(TorchBackend("cpu"), op, p, 1, "eager")
    assert res["verdict"] in (R.NA, R.ERROR) and "FP8" in res["detail"] or res["verdict"] == R.NA
    from agrel_public.fp4 import StageError
    monkeypatch.setattr(F8, "torch_call", lambda *a, **k: (_ for _ in ()).throw(StageError("prepare", TypeError("our own bug"))))
    oc_._LOWP_SUPPORT[("cpu", "fp8_e4m3")] = ("SUPPORTED", None)
    res, _ = R.run_case(TorchBackend("cpu"), op, p, 1, "eager")
    assert res["verdict"] == R.ERROR and res["detail"].startswith("FP8_INTERNAL_ERROR") and "[stage prepare]" in res["detail"]


def test_fp8_and_fp4_shape_grids_reach_the_interface_edges_and_large_sizes():
    from agrel_public import ops_catalog as oc_
    op = oc_.by_name()["matmul_lowp"]
    fp8_pts = [q for q in op.cuda_points if q["path"].startswith("fp8")]
    assert {q["path"] for q in fp8_pts} == {"fp8_e4m3", "fp8_e4m3_fast"}
    assert min(q["m"] * q["k"] * q["n"] for q in fp8_pts) <= 256 and max(q["m"] * q["k"] * q["n"] for q in fp8_pts) >= 2 ** 33
    assert max(q["m"] * q["k"] * q["n"] for q in op.cuda_points if q["path"] == "fp4_e2m1") >= 2 ** 33
    assert all(q["m"] * q["k"] * q["n"] <= op.cuda_budget for q in op.cuda_points)
    for edge in (112, 144, 496, 528, 1008, 1040):
        assert edge in oc_.LOWP_AXES.values["k"] and edge in oc_.LOWP_AXES.values["n"]
    from agrel_public.lowp import shape_rule
    assert all(shape_rule(q["path"], q["m"], q["k"], q["n"]) == (q["m"], q["k"], q["n"]) for q in fp8_pts)


def test_fp8_blockwise_is_only_probed():
    r = F8.blockwise_probe(torch, "cpu")
    assert r["state"] in ("SUPPORTED", "REJECTED", "UNAVAILABLE") and r["text"]


# ------------------------------------------------------------------ FP8 completion
def test_shape_dependent_only_when_a_shape_is_below_what_the_judgement_needs():
    from agrel_public.platform_probe import meaningful_spread as M, needed_bits as N
    assert not M([{"bits": 36}, {"bits": 24}], N("fp4_e2m1", "accumulation"))   # probe limits, both enough
    assert M([{"bits": 24}, {"bits": 8}], N("bf16", "accumulation"))            # a split-K case
    assert M([{"bits": 11}, {"bits": 8}], N("fp16", "accumulation"))
    assert not M([{"bits": 53}, {"bits": 60}], N("fp64", "accumulation")) and M([{"bits": 53}, {"bits": 24}], N("fp64", "accumulation"))
    assert not M([{"bits": 24}, {"bits": 30}], N("fp32", "multiply")) and M([{"bits": 24}, {"bits": 8}], N("fp32", "multiply"))
    from agrel_public import ops_cli
    row = {"declared": "fp4_e2m1", "accumulation_by_shape": [{"bits": 36, "shape": "tiny", "dims": "1x64x16"},
                                                            {"bits": 24, "shape": "K608 N16", "dims": "128x608x16"}]}
    assert ops_cli.narrow_shapes(row) == ""


def test_fp4_measurement_on_the_simulator_is_not_shape_dependent():
    from agrel_public import fp4
    row = fp4.measure(fp4.simulate)   # the simulator accumulates in fp32 and float64, so its lower bounds differ (>= 24 / >= 36)
    assert all(r["bits"] >= 24 for r in row["accumulation_by_shape"]) and not row.get("shape_dependent")
    assert "SHAPE-DEPENDENT" not in row["conclusion"]


def test_ops_report_counts_low_precision_cases_per_path(tmp_path):
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    s = R.run_ops({"suite": "exact", "ops": ["matmul_lowp"], "level": "quick", "platform_probe": False, "max_cases_per_op": 60},
                  TorchBackend("cpu"), tmp_path, lambda e: None)
    bp = s["ops"]["matmul_lowp"]["by_path"]
    assert set(bp) <= {"int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1"} and len(bp) >= 2
    assert sum(sum(c.values()) for c in bp.values()) == sum(sum(c.values()) for c in s["ops"]["matmul_lowp"]["by_mode"].values())

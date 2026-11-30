"""FP4 input preparation with real PyTorch tensors and NumPy 2.x arrays, and the separation of library rejections from
our own errors; run profiles. Only F.scaled_mm is replaced (by the simulator); everything that prepares its arguments
is the real code, because torch_call is the only code that turns NumPy bytes into torch tensors: on NumPy 2.x an
ndarray has a .device attribute, so hasattr(x, "device") would take a NumPy array for a tensor."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from agrel_public import fp4, lowp, ops_catalog as oc, random_probes as rp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CALLS = []


def fake_scaled_mm(a, b, scale_a, recipe_a, scale_b, recipe_b, swizzle_a=None, swizzle_b=None, output_dtype=None):
    """Checks what the real library would be handed, then computes with the simulator."""
    F = torch.nn.functional
    assert isinstance(a, torch.Tensor) and a.dtype == torch.float4_e2m1fn_x2
    assert isinstance(b, torch.Tensor) and b.dtype == torch.float4_e2m1fn_x2 and b.stride()[0] == 1  # column-major B
    glob = None
    if isinstance(scale_a, list):
        assert recipe_a == [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
        assert swizzle_a == [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
        (sa, ga), (sb, gb) = scale_a, scale_b
        assert ga.dtype == torch.float32 and ga.dim() == 0
        glob = np.array([float(ga), float(gb)], np.float32)
    else:
        assert recipe_a == F.ScalingType.BlockWise1x16 and swizzle_a == F.SwizzleType.SWIZZLE_32_4_4
        sa, sb = scale_a, scale_b
    assert sa.dtype == torch.float8_e4m3fn and sb.dtype == torch.float8_e4m3fn
    CALLS.append(tuple(a.shape))
    a_bytes = a.view(torch.uint8).cpu().numpy()
    bt_bytes = b.t().contiguous().view(torch.uint8).cpu().numpy()
    out = fp4.simulate(a_bytes, bt_bytes, sa.to(torch.float32).cpu().numpy(), sb.to(torch.float32).cpu().numpy(), glob,
                       "bf16" if output_dtype == torch.bfloat16 else "fp32")
    return torch.from_numpy(out.astype(np.float32)).to(output_dtype)


@pytest.fixture
def on_cpu(monkeypatch):
    """Pass the compute-capability gate on the CPU, replace only F.scaled_mm."""
    monkeypatch.setattr(fp4, "torch_static_support", lambda torch_, device: ("SUPPORTED", None))
    monkeypatch.setattr(torch.nn.functional, "scaled_mm", fake_scaled_mm)
    oc._LOWP_SUPPORT.clear()
    CALLS.clear()
    yield
    oc._LOWP_SUPPORT.clear()


def test_numpy_is_2x_and_its_arrays_have_a_device_attribute():
    assert int(np.__version__.split(".")[0]) >= 2 and hasattr(np.zeros(1), "device")  # the trap of a NumPy array taken for a tensor


def test_support_probe_runs_the_real_input_preparation(on_cpu):
    assert lowp.fp4_support(torch, "cpu") == ("SUPPORTED", None) and CALLS


@pytest.mark.parametrize("mode", fp4.SCALE_MODES)
def test_torch_call_with_numpy_inputs_matches_the_host_answer(on_cpu, mode):
    for kind in rp.KINDS:
        p = {"m": 129, "k": 160 if kind != "zero_sum" else 224, "n": 32, "kind": kind, "seed32": 9, "scale_mode": mode}
        g = fp4.generate(p)
        assert np.array_equal(fp4.torch_execute(torch, "cpu", g)[0], g["expected"]), (kind, mode)
        a_back, b_back = fp4.torch_readback(torch, "cpu", g)
        assert np.array_equal(a_back, g["a_values"]) and np.array_equal(b_back, g["b_values"])


def test_soak_fp4_end_to_end_through_real_tensors(tmp_path, on_cpu):
    r = rp.run_soak({"seed": 11, "kinds": list(rp.KINDS), "precisions": ["fp4_e2m1"], "rounds": 24, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    assert r["status"] == "NO_ANOMALY_OBSERVED" and r["rounds_failed"] == 0 and r["rounds_error"] == 0, r.get("error_samples")
    assert {c["kind"] for c in r["cells"].values() if c["passed"]} == set(rp.KINDS)


def test_ops_fp4_cases_through_the_real_backend(on_cpu):
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    b = TorchBackend("cpu")
    op = oc.by_name()["matmul_lowp"]
    for q in op.cuda_points[:6]:
        res, _ = R.run_case(b, op, dict(q), 5, "eager")
        assert res["verdict"] == R.PASS, (q, res)


def test_library_rejection_and_internal_error_are_told_apart(monkeypatch, on_cpu):
    def rejecting(*a, **k):
        raise RuntimeError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmulAlgoGetHeuristic")
    monkeypatch.setattr(torch.nn.functional, "scaled_mm", rejecting)
    state, why = lowp.fp4_support(torch, "cpu")  # A library rejection of the probe call is reported as not supported
    assert state == "UNSUPPORTED" and why.startswith("FP4_PROBE_CALL_REJECTED_BY_LIBRARY") and "CUBLAS_STATUS_NOT_SUPPORTED" in why
    monkeypatch.setattr(torch.nn.functional, "scaled_mm", fake_scaled_mm)
    monkeypatch.setattr(fp4, "pack", lambda codes: (_ for _ in ()).throw(TypeError("our own bug")))
    state, why = lowp.fp4_support(torch, "cpu")
    assert why.startswith("SMOKE_PROBE_FAILED: FP4_INTERNAL_ERROR") and "TypeError at fp4.py:" in why and "REJECTED" not in why
    assert "[stage prepare]" in why


def test_soak_reports_our_own_error_as_a_runtime_error_not_not_applicable(tmp_path, monkeypatch, on_cpu):
    real = fp4.torch_call
    monkeypatch.setattr(lowp, "fp4_support", lambda t, d: ("SUPPORTED", None))
    monkeypatch.setattr(fp4, "torch_call", lambda *a, **k: (_ for _ in ()).throw(ValueError("must be divisible by 16 (our bug)")))
    r = rp.run_soak({"seed": 3, "kinds": ["rich_mantissa"], "precisions": ["fp4_e2m1"], "rounds": 2, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    assert r["rounds_error"] == 2 and r["rounds_not_applicable"] == 0  # the text looks like a library rejection, it is not
    assert r["error_samples"][0]["error"].startswith("FP4_INTERNAL_ERROR")
    monkeypatch.setattr(fp4, "torch_call", real)


def test_no_duck_typed_tensor_checks_remain():
    """Array types share attributes (NumPy 2.x and JAX arrays have .device): tensors are recognised with isinstance."""
    import re
    pat = re.compile(r'hasattr\(\w+, *"(device|detach|permute|numpy|cpu)"\)')
    for f in (ROOT / "src" / "agrel_public").glob("*.py"):
        code = [line for line in f.read_text().splitlines() if not line.lstrip().startswith("#")]
        hits = [line for line in code if pat.search(line)]
        assert not hits, (f.name, hits)


# ------------------------------------------------------------------ aritheia run --profile
from types import SimpleNamespace  # noqa: E402

from agrel_public import report_schema as RS, run_profiles as RPF  # noqa: E402


def test_profile_steps():
    q = [n for n, _ in RPF.steps("quick", "cuda:0")]
    s = [n for n, _ in RPF.steps("standard", "cuda:0")]
    f = [n for n, _ in RPF.steps("full", "cuda:0")]
    assert q == ["check", "soak", "coverage"] and s == ["check", "soak", "ops"] and f == ["check", "soak", "ops", "ops-rounding", "ops-linalg"]
    assert [n for n, _ in RPF.steps("quick", "mps")][0] == "stack-check"
    soak = dict(RPF.steps("quick", "cuda:0"))["soak"]
    paths = soak[soak.index("--precisions") + 1].split(",")
    assert soak[soak.index("--duration") + 1] == "60s" and {"fp4_e2m1", "int8", "fp8_e4m3", "tf32", "fp64"} <= set(paths)
    assert dict(RPF.steps("full", "cuda:0", "90m"))["soak"][4] == "90m"


def _fake_main(codes, tmp, calls):
    def main(argv):
        calls.append(argv)
        name = Path(argv[argv.index("--out") + 1]).name
        code = codes.get(name, 0)
        if code == "interrupt":
            raise KeyboardInterrupt
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True)
        status = {0: "NO_ANOMALY_OBSERVED", 1: "NUMERICAL_ANOMALY_DETECTED"}.get(code, "INCOMPLETE")
        (out / "report.json").write_text(__import__("json").dumps({"result": {"status": status}}))
        return code
    return main


def test_run_continues_after_failures_and_combines(tmp_path):
    calls, lines = [], []
    args = SimpleNamespace(profile="standard", device="cuda:0", soak_duration=None, out=tmp_path / "r", offline=True,
                           telemetry=None, config=None)
    code = RPF.run(args, _fake_main({"check": 2, "soak": 1}, tmp_path, calls), lines.append)
    assert code == 1 and [Path(c[c.index("--out") + 1]).name for c in calls] == ["check", "soak", "ops"]
    rep = __import__("json").loads((tmp_path / "r" / "run.json").read_text())
    assert rep["status"] == "NUMERICAL_ANOMALY_DETECTED" and [s["status"] for s in rep["steps"]] == \
        ["INCOMPLETE", "NUMERICAL_ANOMALY_DETECTED", "NO_ANOMALY_OBSERVED"]
    assert set(rep) <= set(RS.TOP["aritheia.run.v1"]) and all(set(s) <= set(RS.RUN_STEP) for s in rep["steps"])
    # --offline is accepted by run but not passed on (no network connection either way)
    assert not any("--offline" in c for c in calls) and (tmp_path / "r" / "run.html").is_file()
    text = "\n".join(lines)
    assert "Expected time" in text and "not a statement that the device is fault-free" in text


def test_run_exit_codes_and_interrupt(tmp_path):
    a = lambda o: SimpleNamespace(profile="quick", device="cpu", soak_duration="5s", out=tmp_path / o, offline=False,  # noqa: E731
                                  telemetry=None, config=None)
    assert RPF.run(a("ok"), _fake_main({}, tmp_path, []), lambda s: None) == 0
    assert RPF.run(a("inc"), _fake_main({"soak": 2}, tmp_path, []), lambda s: None) == 2
    calls = []
    assert RPF.run(a("int"), _fake_main({"stack-check": "interrupt"}, tmp_path, calls), lambda s: None) == 2 and len(calls) == 1


def test_run_plans_a_passthrough_device_and_measured_times_are_not_invented():
    # A PyTorch passthrough device (e.g. TorchTPU's 'tpu') runs the software-stack steps
    assert RPF.steps("quick", "tpu")[0][0] == "stack-check"
    assert not hasattr(RPF, "MEASURED")  # every time in the plan is an estimate
    for dev in ("cuda:0", "tpu"):  # No record here: estimates, marked as such, never "unknown"
        text = RPF.plan_text("quick", dev, RPF.steps("quick", dev))
        assert "(estimate: " in text and "unknown" not in text and "Expected time: about" in text


def test_ml_dtypes_is_a_required_dependency():
    import tomllib
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert any(d.replace(" ", "").startswith("ml_dtypes>=0.5") for d in deps)
    src = (ROOT / "src" / "agrel_public" / "ops_runner.py").read_text()
    assert "MISSING_ML_DTYPES" in src and "required dependency" in src


# ------------------------------------------------------------------ staged errors, keep running after one fails
def test_each_stage_is_named(on_cpu, monkeypatch):
    g = fp4.generate({"m": 16, "k": 64, "n": 16, "kind": "rich_mantissa", "seed32": 1, "scale_mode": "block"})
    monkeypatch.setattr(torch.nn.functional, "scaled_mm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("lib says no")))
    with pytest.raises(fp4.LibraryError) as e:
        fp4.torch_execute(torch, "cpu", g)
    d = fp4.describe(e.value)
    assert d["stage"] == "call" and d["type"] == "RuntimeError" and d["frames"]
    monkeypatch.setattr(torch.nn.functional, "scaled_mm", lambda *a, **k: object())  # returns something not a tensor
    with pytest.raises(fp4.StageError) as e:
        fp4.torch_execute(torch, "cpu", g)
    assert e.value.stage == "readback" and not isinstance(e.value, fp4.LibraryError)
    monkeypatch.setattr(fp4, "device_inputs", lambda gen: (_ for _ in ()).throw(KeyError("codes_a")))
    with pytest.raises(fp4.StageError) as e:
        fp4.torch_execute(torch, "cpu", g)
    assert e.value.stage == "prepare"


def test_soak_keeps_running_every_combination_and_groups_the_errors(tmp_path, monkeypatch, on_cpu):
    def bf16_only_fails(*a, **k):  # the library rejects bf16 output only: every other combination must still run and pass
        if k.get("output_dtype") == torch.bfloat16:
            raise RuntimeError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED (bf16 output)")
        return fake_scaled_mm(*a, **k)
    monkeypatch.setattr(torch.nn.functional, "scaled_mm", bf16_only_fails)
    r = rp.run_soak({"seed": 21, "kinds": list(rp.KINDS), "precisions": ["fp4_e2m1"], "rounds": 60, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    keys = list(r.get("fp4_errors", {}))
    assert keys and all(k.startswith("rich_mantissa/") and "/bf16/call/RuntimeError" in k for k in keys)
    assert r["rounds_failed"] == 0 and sum(c["passed"] for c in r["cells"].values()) > 30
    first = r["fp4_errors"][keys[0]]["first"]
    assert first["stage"] == "call" and "CUBLAS_STATUS_NOT_SUPPORTED" in first["message"] and first["frames"]
    assert any("error_detail" in e for e in r["error_samples"])


def test_ops_runtime_error_saves_its_first_failure(tmp_path, monkeypatch, on_cpu):
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    monkeypatch.setattr(fp4, "torch_call", lambda *a, **k: (_ for _ in ()).throw(ValueError("prep bug")))
    s = R.run_ops({"suite": "exact", "ops": ["matmul_lowp"], "level": "quick", "platform_probe": False, "max_cases_per_op": 60},
                  TorchBackend("cpu"), tmp_path, lambda e: None)
    errs = [f for f in s["ops"]["matmul_lowp"]["failures"] if f["verdict"] == R.ERROR]
    assert errs and all("FP4_INTERNAL_ERROR" in f["detail"] and f.get("evidence") for f in errs)
    meta = __import__("json").loads((tmp_path / errs[0]["evidence"] / "first_failure.json").read_text())
    assert meta["error_detail"]["type"] == "ValueError"


# ------------------------------------------------------------------ banner, verification scope


# ------------------------------------------------------------------ known software-stack issues, conservative matching
from agrel_public import known_issues as KI

MAC = {"system": "Darwin", "machine": "arm64", "macos": "26.0", "torch": "2.12.1", "blas": "accelerate", "mlx": None}


def _k1_case(m=1, k=384, n=1552, path="fp8_e4m3", layout_a="contiguous", layout_b="transposed", batch=1, cols=(1542, 1543),
             value=np.nan):
    plan = {"m": m, "k": k, "n": n, "batch": batch, "layout_a": layout_a, "layout_b": layout_b}
    E = np.arange(m * n, dtype=np.float64).reshape(m, n) % 7
    out = E.astype(np.float32).copy()
    for c in cols:
        if m == 1:
            out[0, c] = value
        else:
            out[c, 0] = value
    return plan, path, [out], E


def test_known1_matches_only_when_every_condition_holds():
    ok = lambda *a, env=MAC, device="cpu", in_bad=0, **kw: KI.match_soak(*(_k1_case(**kw)[:2]), device, _k1_case(**kw)[2],
                                                                          _k1_case(**kw)[3], in_bad, env=env)
    assert ok()[0] == "KNOWN-1"                                                       # the measured FP8 failure
    assert ok(path="fp32", layout_b="contiguous", n=544, k=1953, cols=(540,))[0] == "KNOWN-1"   # quick-profile sgemv NaN
    assert ok(path="fp32", m=1025, n=1, k=2392, layout_a="transposed", cols=(1024,))[0] == "KNOWN-1"
    # each condition, broken alone, keeps it a result error
    assert ok(value=5.0) is None                                     # a finite wrong value
    assert ok(cols=(1000,)) is None                                  # before the trailing L mod 512 positions
    assert ok(cols=(1542, 10)) is None                               # one wrong value outside the tail is enough
    assert ok(n=1600, cols=(1550,)) is None                          # 1600 mod 512 = 64: outside 1..63
    assert ok(n=1536, cols=(1535,)) is None                          # a multiple of 512
    assert ok(n=300, cols=(299,)) is None                            # L <= 512
    assert ok(k=255) is None                                         # k < 256
    assert ok(batch=2) is None                                       # batched products follow another, uncharacterised rule
    assert ok(layout_b="contiguous") is None                         # FP8 with B contiguous was never measured
    assert ok(path="fp32", layout_b="transposed") is None            # fp32 m = 1 fails with B contiguous only
    assert ok(path="fp8_e4m3", m=1552, n=1, layout_a="transposed", cols=(1542,)) is None  # FP8 n = 1 never seen
    assert ok(path="bf16") is None and ok(path="fp16") is None and ok(path="fp4_e2m1") is None
    assert ok(in_bad=1) is None                                      # the inputs did not read back correctly
    assert ok(device="mps") is None and ok(device="cuda:0") is None  # never on a GPU: a hardware fault cannot hide here
    for change in ({"macos": "27.2.1"}, {"system": "Linux"}, {"machine": "x86_64"}, {"blas": "openblas"}, {"torch": "2.13.0"}):
        assert ok(env={**MAC, **change}) is None, change
    plan, path, outs, E = _k1_case()
    assert KI.match_soak(plan, path, "cpu", outs, E, 0, backend_name="jax", env=MAC) is None


def test_known7a_matches_only_truncated_quotients_on_mlx_0_31_2():
    env = {**MAC, "mlx": "0.31.2"}
    a = np.array([-7, 7, 9, -8, 5], np.int32)
    d = np.array([2, -2, 3, 3, 1], np.int32)
    want = a // d                                                    # floor: -4, -4, 3, -3, 5
    trunc = np.array([-3, -3, 3, -2, 5], np.int32)                  # what MLX 0.31.2 returns
    hit = KI.match_ops("int32_arith", {"which": "floor_divide"}, "mlx", (a, d), (trunc,), (want,), env=env)
    assert hit and hit[0] == "KNOWN-7a"
    assert KI.match_ops("int64_arith", {"which": "div"}, "mlx", (a, d), (trunc.astype(np.int64),), (want,), env=env)
    m = lambda **kw: KI.match_ops(kw.get("op", "int32_arith"), {"which": kw.get("which", "floor_divide")}, kw.get("backend", "mlx"),
                                  (a, d), (kw.get("got", trunc),), (want,), env={**env, **kw.get("env", {})})
    assert m(env={"mlx": "0.32.5"}) is None                          # fixed version
    assert m(env={"mlx": "0.31.0"}) is None                          # not measured
    assert m(backend="torch") is None and m(backend="jax") is None
    assert m(which="remainder") is None and m(op="int8_arith") is None
    off_by_two = trunc.copy(); off_by_two[0] = -2
    assert m(got=off_by_two) is None                                 # not the truncated quotient
    wrong_even = trunc.copy(); wrong_even[2] = 2                     # same-sign operands must be right
    assert m(got=wrong_even) is None
    assert m(got=want) is None                                       # nothing wrong: nothing to classify


def _nan_tail_execute(real, only_device="cpu", chance=1.0, seed=0):
    """Inject NaN into the trailing position of matching matrix-vector rounds on one device; chance < 1 is intermittent."""
    rng = np.random.default_rng(seed)

    def execute(torch_, p, device, A, B):
        outputs, a_back, b_back, a_np, b_np = real(torch_, p, device, A, B)
        L = p["n"] if p["m"] == 1 else p["m"]
        hit = (str(device) == only_device and p["batch"] == 1 and L > 512 and 1 <= L % 512 <= 63 and p["k"] >= 256
               and (p["m"] == 1 or p["n"] == 1) and rng.random() < chance)
        if hit:
            o = outputs[0].copy()
            if p["m"] == 1:
                o[..., 0, L - 1] = np.nan
            else:
                o[..., L - 1, 0] = np.nan
            outputs = [o] + list(outputs[1:])
        return outputs, a_back, b_back, a_np, b_np
    return execute


def _force_mv(real, layout_b="contiguous"):
    def plan_(*a, **k):
        p = real(*a, **k)
        p.update(m=1, n=544, k=600, batch=1, op="mm", layout_b=layout_b)
        return p
    return plan_


def _soak(tmp_path, monkeypatch, env, **inject):
    KI.set_environment(env)
    try:
        monkeypatch.setattr(rp, "execute", _nan_tail_execute(rp.execute, **inject))
        monkeypatch.setattr(rp, "plan", _force_mv(rp.plan))
        return rp.run_soak({"seed": 3, "kinds": ["signed_unit"], "precisions": ["fp32"], "rounds": 4, "duration_s": None,
                            "start_round": 0}, "cpu", tmp_path, lambda e: None)
    finally:
        KI.set_environment(None)


needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs the Apple GPU as the second device")


@needs_mps
def test_soak_known1_needs_its_deterministic_reproduction_and_the_other_device_right(tmp_path, monkeypatch):
    # real Accelerate reproduction on this Mac; the injected NaN appears on the CPU only, the MPS run is right
    r = _soak(tmp_path, monkeypatch, MAC)
    assert r["rounds_known_issue"] == 4 and r["rounds_failed"] == 0 and r["status"] == "KNOWN_SOFTWARE_STACK_ISSUE", r.get("attribution")
    case = r["attribution"]["cases"][0]
    assert case["class"] == "KNOWN_SOFTWARE_STACK_ISSUE" and "deterministic reproduction" in case["basis"]
    roles = {t["role"]: t for t in case["table"]}
    assert roles["other device"]["device"] == "mps" and roles["other device"]["failed"] == 0
    assert roles["repeat"]["runs"] == 3 and "wider path" in roles
    assert r["headline"].startswith("No hardware-type anomaly observed. Hardware-type anomalies: 0. Known software-stack issues: 4.")
    from agrel_public.cli import status_exit_code
    assert status_exit_code(r["status"]) == 3 and status_exit_code("NUMERICAL_ANOMALY_DETECTED") == 1


@needs_mps
def test_soak_known1_without_its_reproduction_is_not_classified(tmp_path, monkeypatch):
    monkeypatch.setattr(KI, "reproduce_known1", lambda plan, pos: {"ok": False, "detail": "simulated: no defect here"})
    r = _soak(tmp_path, monkeypatch, MAC)
    assert r["rounds_known_issue"] == 0 and r["rounds_failed"] == 4 and r["status"] == "NUMERICAL_ANOMALY_DETECTED"
    case = r["attribution"]["cases"][0]
    assert case["class"] == "HOST_SIDE_ONLY" and "not its evidence rule" in case["basis"]


@needs_mps
def test_soak_known1_wrong_on_both_devices_is_not_classified(tmp_path, monkeypatch):
    def both(real):
        inner = _nan_tail_execute(real, only_device="cpu")
        def ex(t, p, device, A, B):
            return inner(t, p, "cpu", A, B)  # the same NaN on cpu and on mps
        return ex
    KI.set_environment(MAC)
    try:
        monkeypatch.setattr(rp, "execute", both(rp.execute))
        # B transposed: this layout does not meet the real Accelerate defect, whose own NaNs would make the runs differ
        monkeypatch.setattr(rp, "plan", _force_mv(rp.plan, layout_b="transposed"))
        r = rp.run_soak({"seed": 3, "kinds": ["signed_unit"], "precisions": ["fp32"], "rounds": 3, "duration_s": None,
                         "start_round": 0}, "cpu", tmp_path / "b", lambda e: None)
    finally:
        KI.set_environment(None)
    assert r["rounds_known_issue"] == 0 and r["rounds_failed"] == 3
    assert r["attribution"]["cases"][0]["class"] == "BOTH_SIDES_SAME", r["attribution"]["cases"][0]


def test_soak_outside_the_environment_stays_a_result_error(tmp_path, monkeypatch):
    r = _soak(tmp_path, monkeypatch, {**MAC, "macos": "27.2.1"})
    assert r["rounds_failed"] > 0 and r["rounds_known_issue"] == 0 and r["status"] == "NUMERICAL_ANOMALY_DETECTED"


# ---- the hard rule: an intermittent failure is never classified by looks alone
from agrel_public import attribution as AT

REP_DET = {"runs": 3, "failed": 3, "bitwise_identical": True}
REP_VARY = {"runs": 3, "failed": 1, "bitwise_identical": False}
CROSS_RIGHT = {"device": "cpu", "runs": 2, "failed": 0, "bitwise_identical": False}
CROSS_SAME = {"device": "cpu", "runs": 2, "failed": 2, "bitwise_identical": True}


def test_simulated_intermittent_faults_never_match_a_registered_entry():
    for entry_id in KI.ENTRIES:
        e = KI.entry(entry_id)
        cross = CROSS_SAME if e["cross"] == "both_devices_identical" else {**CROSS_RIGHT, "device": "mps"}
        # intermittent: fails 1 of 3 repeats; for an intermittent entry the deterministic reproduction does not reproduce it
        evidence = {"ok": False, "detail": "simulated fault: the deterministic reproduction gives no wrong rows"}
        for rep in (REP_VARY, {"runs": 3, "failed": 3, "bitwise_identical": False}, {"runs": 3, "failed": 0, "bitwise_identical": False}):
            cls, basis = AT.classify("gpu" if entry_id == "KNOWN-7a" else "cpu", rep, cross, entry=e, entry_evidence=evidence)
            assert cls != AT.KNOWN, (entry_id, rep, basis)
            assert "not its evidence rule" in basis
        # deterministic, but the other device behaves unlike the entry
        wrong_cross = CROSS_RIGHT if e["cross"] == "both_devices_identical" else CROSS_SAME
        cls, _ = AT.classify("cpu", REP_DET, wrong_cross, entry=e, entry_evidence={"ok": True, "detail": "x"})
        assert cls != AT.KNOWN
        # no second device: never classified, unless the entry itself states that no second device can run it
        # (KNOWN-7d, float64 on the MLX CPU only) and the reason is given
        cls, basis = AT.classify("cpu", REP_DET, {"device": None, "why": "none"}, entry=e, entry_evidence={"ok": True, "detail": "x"})
        if e["cross"] == "unavailable_on_other_device":
            assert cls == AT.KNOWN and "as the entry states" in basis
        else:
            assert cls == AT.NONE and ("no run on a second device" in basis or "not classified through attribution" in basis)


def test_attribution_grades_the_evidence():
    assert AT.classify("cuda:0", REP_VARY, CROSS_RIGHT)[0] == AT.HW              # a hardware fault: varies, CPU right
    for soft in ("mps", "gpu", "tpu"):                                          # software-stack checks: never the hardware
        cls, basis = AT.classify(soft, REP_VARY, CROSS_RIGHT)
        assert cls == AT.NONE and "software-stack check" in basis and "points to a hardware fault" not in basis
    assert AT.classify("cuda:0", REP_DET, CROSS_RIGHT)[0] == AT.ACC_DET           # TPU-paper type: same every time
    assert AT.classify("gpu", REP_DET, CROSS_SAME)[0] == AT.BOTH                  # framework level or wrong host answer
    assert AT.classify("cpu", REP_VARY, {**CROSS_RIGHT, "device": "mps"})[0] == AT.HOST   # intermittent CPU-side software
    assert AT.classify("cpu", REP_VARY, {**CROSS_RIGHT, "device": "mps"})[0] != AT.HW     # never called hardware
    assert AT.classify("cuda:0", REP_VARY, {"device": None, "why": "no second device"})[0] == AT.NONE
    assert AT.classify("cuda:0", REP_DET, {**CROSS_SAME, "bitwise_identical": False})[0] == AT.NONE
    hw, kn, other = AT.headline_counts([AT.HW, AT.KNOWN, AT.KNOWN, AT.NONE, AT.ACC_DET])
    assert (hw, kn, other) == (1, 2, 2)
    assert AT.headline([AT.HW]).startswith("Hardware-type anomalies: 1.")


def test_group_inheritance_is_conservative():
    g = [(AT.KNOWN, "b", "KNOWN-1")] * 3
    assert AT.inherited(g, "KNOWN-1")[0] == AT.KNOWN
    assert AT.inherited(g, None)[0] == AT.NONE                                   # it does not meet the entry itself
    assert AT.inherited(g + [(AT.HOST, "b", None)], "KNOWN-1")[0] == AT.NONE     # the attributed cases differ
    assert AT.inherited([(AT.HW, "b", None)] * 2, None)[0] == AT.HW
    assert AT.inherited([], None)[0] == AT.NONE
    groups = AT.Groups(cap_group=2, cap_total=3)
    assert [groups.take("a"), groups.take("a"), groups.take("a"), groups.take("b"), groups.take("c")] == [True, True, False, True, False]


def test_run_profile_combines_exit_code_3():
    from agrel_public import run_profiles as RP
    assert RP.combine(0, 3) == 3 and RP.combine(3, 0) == 3 and RP.combine(3, 2) == 2 and RP.combine(3, 1) == 1
    assert RP.combine(2, 3) == 2 and RP.combine(1, 3) == 1 and RP.combine(0, 130) == 2 and RP.STATUS[3] == "KNOWN_SOFTWARE_STACK_ISSUE"


def test_mlx_0_31_2_floor_division_is_classified_on_the_real_library(tmp_path):
    mx = pytest.importorskip("mlx.core")
    if mx.__version__ != "0.31.2":
        pytest.skip("needs MLX 0.31.2, the measured affected version")
    from agrel_public import ops_runner as R
    from agrel_public.backends import make_backend
    KI.set_environment(None)
    s = R.run_ops({"suite": "exact", "ops": ["int32_arith"], "level": "quick", "platform_probe": False},
                  make_backend("mlx", "gpu"), tmp_path, lambda e: None)
    counts = s["totals"]["all"]
    assert counts.get(R.KNOWN) and not counts.get(R.RESULT_ERROR) and s["status"] == R.KNOWN, s.get("attribution")
    assert s["known_issues"]["KNOWN-7a"]["count"] == counts[R.KNOWN]
    case = s["attribution"]["cases"][0]
    roles = {t["role"]: t for t in case["table"]}
    assert roles["repeat"]["failed"] == 3 and roles["repeat"]["bitwise_identical"]
    assert roles["other device"]["device"] == "cpu" and roles["other device"]["bitwise_identical"]  # both MLX devices alike


def test_mlx_floor_division_made_intermittent_is_not_classified(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if mx.__version__ != "0.31.2":
        pytest.skip("needs MLX 0.31.2")
    from agrel_public import ops_runner as R
    from agrel_public.backends import make_backend
    real = R.run_case
    calls = {"n": 0}
    def flaky(backend, op, params, seed, mode, repeats=1):  # every other run passes: simulated intermittent fault
        calls["n"] += 1
        res, out = real(backend, op, params, seed, mode, repeats)
        if calls["n"] % 2 == 0 and res["verdict"] == R.RESULT_ERROR:
            return {"verdict": R.PASS, "detail": ""}, None
        return res, out
    monkeypatch.setattr(R, "run_case", flaky)
    s = R.run_ops({"suite": "exact", "ops": ["int32_arith"], "level": "quick", "platform_probe": False},
                  make_backend("mlx", "gpu"), tmp_path, lambda e: None)
    assert not s["totals"]["all"].get(R.KNOWN), s["attribution"]["classes"]


@needs_mps
def test_soak_known1_fp8_uses_the_entrys_equivalent_path_on_mps(tmp_path, monkeypatch):
    KI.set_environment(MAC)
    try:
        monkeypatch.setattr(rp, "execute", _nan_tail_execute(rp.execute))
        def plan_(real):
            def f(*a, **k):
                p = real(*a, **k)
                p.update(m=1, n=544, k=600, batch=1, op="mm", layout_b="transposed")
                return p
            return f
        monkeypatch.setattr(rp, "plan", plan_(rp.plan))
        r = rp.run_soak({"seed": 3, "kinds": ["signed_unit"], "precisions": ["fp8_e4m3"], "rounds": 3, "duration_s": None,
                         "start_round": 0}, "cpu", tmp_path, lambda e: None)
    finally:
        KI.set_environment(None)
    case = r["attribution"]["cases"][0]
    other = [t for t in case["table"] if t["role"] == "other device"][0]
    assert other["device"] == "mps" and other["path"].startswith("fp32") and other["failed"] == 0
    assert case["class"] == "KNOWN_SOFTWARE_STACK_ISSUE" and r["rounds_known_issue"] == 3


# ------------------------------------------------------------------ precision below the declared type (platform rows)
def _row(kind="conv", declared="fp64", mul=24, acc=None, off=None, stable=True, attention=None):
    r = {"path": f"{kind} {declared}", "kind": kind, "declared": declared, "multiply_bits": mul, "accumulation_bits": acc,
         "operand_check": {"stable": stable}, "accumulation_by_shape": [{"shape": "K600 N4", "bits": acc}] if acc else []}
    if off is not None:
        r["accumulation_bits_reduced_reduction_off"] = off
    if attention:
        r["attention"] = attention
    return r


def test_precision_below_declared_is_flagged_only_where_no_setting_explains_it():
    B = KI.below_declared
    assert B(_row(), "mlx", "cpu")                                           # fp64 conv multiplying at fp32
    assert B(_row("matmul", "bf16", 8, acc=8), "mlx", "cpu")                 # BNNS half accumulation
    assert not B(_row("matmul", "bf16", 8, acc=24), "mlx", "gpu")
    assert not B(_row("matmul", "fp32", 11), "torch", "cuda:0")              # TF32: a setting
    assert not B(_row("matmul", "fp32", 8), "jax", "tpu")                    # JAX default matmul precision: a setting
    assert not B(_row("matmul", "bf16", 8, acc=8, off=24), "torch", "cuda:0")  # split-K with the reduction setting on
    assert B(_row("matmul", "bf16", 8, acc=8, off=8), "torch", "cuda:0")     # still narrow with the setting off
    assert B(_row("conv", "fp64", 24), "torch", "cpu")                       # would be flagged on any backend


def test_platform_rows_match_registered_entries_only_inside_their_conditions():
    env = {**MAC, "mlx": "0.32.5"}
    M = lambda row, backend="mlx", dev="cpu", **e: KI.match_platform_row(row, backend, dev, env={**env, **e})
    assert M(_row()) == "KNOWN-7d" and M(_row("matmul", "fp16", 11, acc=11)) == "KNOWN-7c"
    assert M(_row(), dev="gpu") is None and M(_row(), backend="torch") is None
    assert M(_row(), mlx="0.33.0") is None and M(_row(), system="Linux") is None and M(_row(), machine="x86_64") is None
    assert M(_row(stable=False)) is None
    assert M(_row("conv", "fp64", 11)) is None                                # not the measured 24 bits
    rows = [_row(), _row("conv", "fp64", 24)]
    KI.set_environment(env)
    try:
        assert KI.classify_platform([dict(rows[0])], "mlx", "cpu") == (1, 0)
        r = dict(rows[1])
        assert KI.classify_platform([r], "torch", "cuda:0") == (0, 1) and r["attention"]   # unregistered: needs attention
        assert "PRECISION BELOW DECLARED (not registered" in r["conclusion"]
    finally:
        KI.set_environment(None)


def test_known_issues_with_an_unexplained_error_exit_1_not_3():
    from agrel_public import ops_runner as R, run_profiles as RP
    from agrel_public.cli import status_exit_code
    assert R.overall_status({R.KNOWN: 5, R.RESULT_ERROR: 1}, []) == "NUMERICAL_ANOMALY_DETECTED"
    assert R.overall_status({R.PASS: 3}, [], known_rows=2) == R.KNOWN
    assert R.overall_status({R.PASS: 3}, [{"path": "x"}], known_rows=2) == "NEEDS_ATTENTION"
    assert status_exit_code(R.overall_status({R.KNOWN: 5, R.RESULT_ERROR: 1}, [])) == 1
    assert RP.combine(RP.combine(0, 3), 1) == 1 and RP.combine(RP.combine(1, 3), 0) == 1
    assert AT.headline([AT.KNOWN, AT.NONE]).startswith("Hardware-type anomalies: 0. Known software-stack issues: 1. Unexplained")



"""User-call-layer multi-precision probes, optional native probes, coverage table,
and the cpu/mps software-stack check. CUDA-specific behaviour is exercised with fakes;
nothing here runs on an NVIDIA GPU."""
import ctypes
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agrel_public import cli, coverage, exact, native_smid, reference, worker
from agrel_public.common import load_json, save_json
from agrel_public.devices import Device
from agrel_public.frozen import block_hashes

ALL = ["bf16", "fp16", "fp32", "tf32", "fp64"]
MPS = torch.backends.mps.is_available()


# ---------------------------------------------------------------- 1. precision paths
def test_precision_selection_parsing():
    assert exact.parse_precisions(None) == ALL
    assert exact.parse_precisions("all") == ALL
    assert exact.parse_precisions("fp64, BF16") == ["bf16", "fp64"]  # canonical order
    for bad in ("fp8", "", "bf16,fp4"):  # Int8, fp8_e4m3 and fp8_e4m3_fast are valid opt-in paths
        with pytest.raises(ValueError, match="Unknown precisions"):
            exact.parse_precisions(bad)


def test_reference_itself_is_unchanged():
    from agrel_public.common import sha256_file
    assert sha256_file(reference.REFERENCE_PATH) == "26116f65a19cbd94fa7e8783bcd58a1120eca3ffce8d3a663ef710a5e0fcbc39"
    doc = reference.load()
    assert len(doc["probes"]) == 68 and {s["precision"] for s in doc["probes"]} == {"bf16"}


def test_tf32_mode_is_pinned_and_restored_without_mixing_apis():
    before = exact.matmul_flags(torch)
    with exact.matmul_mode(torch, "tf32") as on:
        assert on["allow_tf32"] is True
    with exact.matmul_mode(torch, "fp32") as off:
        assert off["allow_tf32"] is False
    assert exact.matmul_flags(torch) == before
    with exact.matmul_mode(torch, "bf16") as untouched:
        assert untouched == before


def test_tf32_operands_and_partial_sums_are_exact():
    """The argument in exact.py, checked numerically: every operand has one significant bit
    (exact under any FP32->TF32 conversion, which keeps 10 explicit mantissa bits) and every
    partial sum is an integer of magnitude <= 128 (exact with an 11-bit significand)."""
    for e in exact.EXPONENTS:
        for v in (2.0 ** e, -(2.0 ** e), 2.0 ** -e):
            bits = np.float32(v).view(np.uint32)
            assert bits & 0x1FFF == 0  # the 13 mantissa bits TF32 drops are zero
    sums = np.arange(-exact.ACTIVE, exact.ACTIVE + 1, dtype=np.float32)
    assert all(int(np.float32(s).view(np.uint32)) & 0x1FFF == 0 for s in sums)


def fake_cuda_torch(major, bf16=True):
    props = SimpleNamespace(major=major, minor=0)
    return SimpleNamespace(
        device=torch.device,
        cuda=SimpleNamespace(get_device_properties=lambda i: props, is_available=lambda: True,
                             is_bf16_supported=lambda including_emulation=False: bf16, current_device=lambda: 0),
        version=SimpleNamespace(cuda="12.4"))


def test_cuda_support_rules_use_declared_capabilities_only():
    assert exact.path_support(fake_cuda_torch(7, bf16=False), "cuda:0", "tf32") == ("UNSUPPORTED", "TF32_REQUIRES_COMPUTE_CAPABILITY_8_0")
    assert exact.path_support(fake_cuda_torch(7, bf16=False), "cuda:0", "bf16") == ("UNSUPPORTED", "NATIVE_BF16_UNSUPPORTED")
    for path in ("fp16", "fp32", "fp64"):
        assert exact.path_support(fake_cuda_torch(7, bf16=False), "cuda:0", path) == ("SUPPORTED", None)
    for path in ALL:
        assert exact.path_support(fake_cuda_torch(9), "cuda:0", path) == ("SUPPORTED", None)


def test_backend_support_on_this_machine():
    assert exact.path_support(torch, "cpu", "tf32") == ("UNSUPPORTED", "TF32_IS_CUDA_ONLY")
    for path in ("bf16", "fp16", "fp32", "fp64"):
        assert exact.path_support(torch, "cpu", path) == ("SUPPORTED", None)
    if MPS:
        assert exact.path_support(torch, "mps", "fp64") == ("UNSUPPORTED", "MPS_HAS_NO_FLOAT64")
        assert exact.path_support(torch, "mps", "fp32") == ("SUPPORTED", None)


def small_spec(group="cytology", index=0, seeds=1):
    return reference.select(reference.load(), [group], seeds)[index]


@pytest.mark.parametrize("path", ALL)
def test_every_precision_path_matches_the_same_reference_on_cpu(tmp_path, path):
    torch.set_num_threads(2)
    spec = small_spec(index=1)
    r = exact.run_probe(spec, "cpu", tmp_path / path, lambda e: None, frozen=spec, path=path)
    assert r["arithmetic_verdict"] == "PASS_OBSERVED" and r["bad_values"] == 0
    assert r["precision_path"] == path and r["reference_precision"] == "bf16"
    if path == "tf32":
        assert r["matmul_flags"]["allow_tf32"] is True
    if path == "fp32":
        assert r["matmul_flags"]["allow_tf32"] is False


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if MPS else []))
@pytest.mark.parametrize("path", ALL)
def test_injected_wrong_element_is_detected_on_every_path(tmp_path, monkeypatch, device, path):
    """Synthetic corruption of one output element per seed; a checker test, not a fault observation."""
    if device == "mps" and path in ("fp64",):
        pytest.skip("MPS has no float64 (reported as UNSUPPORTED by path_support)")
    torch.set_num_threads(2)
    orig = torch.mm

    def corrupt(a, b):
        c = orig(a, b)
        c[3, 5] = c[3, 5] + 1
        return c

    monkeypatch.setattr(torch, "mm", corrupt)
    spec = small_spec(index=4, seeds=2)  # cytology b512 g1: 512x512x256
    r = exact.run_probe(spec, device, tmp_path / path, lambda e: None, frozen=spec, path=path)
    assert r["arithmetic_verdict"] == "FAIL_NUMERICAL" and r["mismatch_blocks"] == 2
    meta = load_json(tmp_path / path / "first_failure.json")
    assert meta["precision_path"] == path
    replay = exact.replay_failure(tmp_path / path)
    assert replay["arithmetic_verdict"] == "FAIL_NUMERICAL"


def test_injected_bmm_error_is_detected(tmp_path, monkeypatch):
    spec = next(s for s in reference.select(reference.load(), ["agent_tools"], 1) if s["op"] == "bmm")
    orig = torch.bmm

    def corrupt(a, b):
        c = orig(a, b)
        c[2, 7, 1] = -c[2, 7, 1] if c[2, 7, 1] != 0 else 1
        return c

    monkeypatch.setattr(torch, "bmm", corrupt)
    r = exact.run_probe(spec, "cpu", tmp_path / "p", lambda e: None, frozen=spec, path="fp32")
    assert r["arithmetic_verdict"] == "FAIL_NUMERICAL"


def test_assess_labels_keep_paths_apart():
    rows = [{"probe_id": "x", "precision_path": "bf16", "status": "COMPLETED", "arithmetic_verdict": "PASS_OBSERVED"},
            {"probe_id": "x", "precision_path": "fp64", "status": "COMPLETED", "arithmetic_verdict": "FAIL_NUMERICAL"}]
    assert exact.assess(rows)["failed_probes"] == ["x@fp64"]


def test_worker_records_unsupported_path_without_failing(tmp_path, monkeypatch, capsys):
    real = exact.path_support
    monkeypatch.setattr(exact, "path_support", lambda t, d, p: ("UNSUPPORTED", "FIXTURE_NO_FP16") if p == "fp16" else real(t, d, p))
    worker.probes_mode({"software_stack": True, "scenarios": ["cytology"], "iterations": 1,
                        "precisions": ["bf16", "fp16", "tf32"]}, "cpu", tmp_path)
    d = load_json(tmp_path / "diagnosis.json")
    support = {s["path"]: (s["support"], s["reason"]) for s in d["precision_paths"]}
    assert support == {"bf16": ("SUPPORTED", None), "fp16": ("UNSUPPORTED", "FIXTURE_NO_FP16"),
                       "tf32": ("UNSUPPORTED", "TF32_IS_CUDA_ONLY")}
    assert d["status"] == "NO_ANOMALY_OBSERVED" and d["assessment"]["probes_total"] == 6
    assert {p["precision_path"] for p in d["probes"]} == {"bf16"}
    assert not (tmp_path / "memory_roundtrip").exists()


def test_worker_with_no_runnable_path_is_incomplete(tmp_path):
    worker.probes_mode({"software_stack": True, "scenarios": ["cytology"], "iterations": 1, "precisions": ["tf32"]}, "cpu", tmp_path)
    d = load_json(tmp_path / "diagnosis.json")
    assert d["status"] == "INCOMPLETE" and d["reason"] == "NO_SUPPORTED_PRECISION_PATH"


# ---------------------------------------------------------------- CLI with fake GPU workers
def gpu_worker(precision_support=None, native=None, fail=None, events=()):
    """Fake per-card workers; `precision_support` maps path -> unsupported reason."""
    precision_support = precision_support or {}

    def run(job, callback, timeout):
        out = Path(job["out"])
        for e in events:
            callback(e)
        if job["mode"] == "probes":
            specs = reference.select(reference.load(), job["scenarios"], job["iterations"])
            support = [{"path": p, "support": "UNSUPPORTED" if p in precision_support else "SUPPORTED",
                        "reason": precision_support.get(p)} for p in job["precisions"]]
            rows = [{"probe_id": s["id"], "precision_path": p, "status": "COMPLETED",
                     "arithmetic_verdict": "FAIL_NUMERICAL" if fail == (p, s["id"]) else "PASS_OBSERVED",
                     "iterations_completed": job["iterations"], "iterations_requested": job["iterations"],
                     "checked_values": 10, "bad_values": 1 if fail == (p, s["id"]) else 0}
                    for p in job["precisions"] if p not in precision_support for s in specs]
            rows.append({"probe_id": "memory_roundtrip", "status": "COMPLETED", "arithmetic_verdict": "PASS_OBSERVED",
                         "checked_values": 4, "bad_values": 0})
            save_json(out / "diagnosis.json", {"status": "NO_ANOMALY_OBSERVED", "probes": rows, "precision_paths": support,
                                               "stack": {"torch": "2.x", "cuda_runtime": "12.8", "cublas": "12.8.4.1",
                                                         "device_backend": "cuda"}})
        elif job["mode"] == "native":
            save_json(out / "native.json", native or {"status": "NO_ANOMALY_OBSERVED", "availability": "RAN", "kernels": [
                {"kernel": k, "status": "COMPLETED", "arithmetic_verdict": "PASS_OBSERVED", "coverage_verdict": "COMPLETE_OBSERVED",
                 "observed_logical_sms": [0], "sm_count": 1, "checked_values": 5, "bad_values": 0} for k in coverage.NATIVE_KERNELS]})
        return 0
    return run


def run_check(tmp_path, monkeypatch, *extra, name="run", **kw):
    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "Fixture GPU", 24000, 1500, "8.0")])
    monkeypatch.setattr(cli, "run_worker", gpu_worker(**kw))
    out = tmp_path / name
    code = cli.main(["check", "--offline", "--no-share-prompt", "--probe-groups", "cytology", "--iterations", "1",
                     "--out", str(out), *extra])
    return code, load_json(out / "report.json"), out


def rows_by_path(card):
    return {r["path"]: (r["status"], r["reason"]) for r in card["coverage"]["rows"]}


def test_unsupported_precision_is_recorded_and_card_stays_complete(tmp_path, monkeypatch):
    code, report, out = run_check(tmp_path, monkeypatch, precision_support={"fp64": "FIXTURE_NO_FP64"})
    card = report["cards"][0]
    assert code == 0 and card["overall_status"] == "NO_ANOMALY_OBSERVED" and card["workflow_complete"]
    paths = rows_by_path(card)
    assert paths["matrix_fp64"] == ("UNSUPPORTED", "FIXTURE_NO_FP64")
    assert all(paths[f"matrix_{p}"] == ("PASS", None) for p in ("bf16", "fp16", "fp32", "tf32"))
    assert paths["memory_roundtrip"] == ("PASS", None)
    assert card["diagnosis"]["assessment"]["probes_total"] == 6 * 4 + 1
    assert card["coverage"]["software"]["cublas"] == "12.8.4.1"
    assert not (out / "self-check.json").exists()  # no receipt in this release
    html = (out / "report.html").read_text()
    assert "Coverage by path" in html and "Not supported" in html and "not a statement that the whole GPU is fault-free" in html


def test_precision_subset_is_reported(tmp_path, monkeypatch):
    code, report, _ = run_check(tmp_path, monkeypatch, "--precisions", "fp32,tf32")
    card = report["cards"][0]
    assert code == 0 and report["matrix_precisions"]["requested"] == ["fp32", "tf32"]
    assert report["matrix_precisions"]["selection"] == "fp32,tf32"
    paths = rows_by_path(card)
    assert paths["matrix_bf16"] == ("NOT_RUN", "NOT_SELECTED") and paths["matrix_tf32"] == ("PASS", None)
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["check", "--precisions"])
    assert cli.main(["check", "--offline", "--precisions", "fp8", "--out", str(tmp_path / "x")]) == 2


def test_anomaly_in_one_precision_drives_card(tmp_path, monkeypatch):
    spec = reference.select(reference.load(), ["cytology"], 1)[2]
    code, report, _ = run_check(tmp_path, monkeypatch, fail=("tf32", spec["id"]))
    card = report["cards"][0]
    assert code == 1 and card["overall_status"] == "NUMERICAL_ANOMALY_DETECTED"
    assert rows_by_path(card)["matrix_tf32"][0] == "ANOMALY" and rows_by_path(card)["matrix_fp32"][0] == "PASS"
    assert card["diagnosis"]["assessment"]["failed_probes"] == [spec["id"] + "@tf32"]


def test_failure_event_without_rows_is_attributed_to_its_precision(tmp_path, monkeypatch):
    events = [{"event": "probe_iteration", "qualified": True, "matched": False, "precision": "fp16", "bad_values": 1}]
    code, report, _ = run_check(tmp_path, monkeypatch, events=events, name="ev", native={"status": "INCOMPLETE",
                                "reason": "SKIPPED_BY_USER", "kernels": []})
    assert code == 1 and rows_by_path(report["cards"][0])["matrix_fp16"][0] == "ANOMALY"


# ---------------------------------------------------------------- 2. optional native probes
def test_native_three_states_in_cli(tmp_path, monkeypatch):
    # (a) disabled by the user
    code, report, _ = run_check(tmp_path, monkeypatch, "--no-native", name="a")
    assert code == 0 and rows_by_path(report["cards"][0])["native_smid_mma_bf16"] == ("NOT_RUN", "DISABLED_BY_USER")
    # (b) environment cannot load the binary: skipped, matrix/memory verdict stands
    skipped = {"status": "INCOMPLETE", "reason": "UNSUPPORTED_BINARY", "availability": "SKIPPED_ENVIRONMENT",
               "driver_error": "CUDA_ERROR_UNSUPPORTED_PTX_VERSION", "execution_complete": False, "kernels": []}
    code, report, out = run_check(tmp_path, monkeypatch, native=skipped, name="b")
    card = report["cards"][0]
    assert code == 0 and card["overall_status"] == "NO_ANOMALY_OBSERVED" and card["workflow_complete"]
    assert rows_by_path(card)["native_smid_ffma_fp32"] == ("SKIPPED", "UNSUPPORTED_BINARY")
    assert rows_by_path(card)["native_smid_mma_bf16"] == ("SKIPPED", "UNSUPPORTED_BINARY")
    # (c) ran and found an anomaly: whole card is anomalous
    bad = {"status": "NUMERICAL_ANOMALY_DETECTED", "availability": "RAN", "kernels": [
        {"kernel": "smid_ffma_fp32", "status": "COMPLETED", "arithmetic_verdict": "FAIL_NUMERICAL", "coverage_verdict": "COMPLETE_OBSERVED",
         "observed_logical_sms": [0], "sm_count": 1, "checked_values": 5, "bad_values": 2, "bad_sms": [0], "per_sm": {}}]}
    code, report, _ = run_check(tmp_path, monkeypatch, native=bad, name="c")
    assert code == 1 and report["cards"][0]["overall_status"] == "NUMERICAL_ANOMALY_DETECTED"
    assert rows_by_path(report["cards"][0])["native_smid_ffma_fp32"][0] == "ANOMALY"
    # (d) a mid-run native crash is not "skipped": it still blocks a green verdict
    crash = {"status": "INCOMPLETE", "reason": "NATIVE_RUNTIME_ERROR", "availability": "RAN", "kernels": []}
    code, report, _ = run_check(tmp_path, monkeypatch, native=crash, name="d")
    assert code == 2 and rows_by_path(report["cards"][0])["native_smid_mma_bf16"] == ("INCOMPLETE", "NATIVE_RUNTIME_ERROR")


def test_skip_marker_never_hides_a_native_anomaly():
    card = {"diagnosis": {"status": "NO_ANOMALY_OBSERVED"}, "native": {"status": "NUMERICAL_ANOMALY_DETECTED",
            "availability": "SKIPPED_ENVIRONMENT", "kernels": [{"arithmetic_verdict": "FAIL_NUMERICAL"}]}}
    assert cli.overall_status(card) == "NUMERICAL_ANOMALY_DETECTED"


@pytest.fixture
def fake_native_gpu(monkeypatch):
    props = SimpleNamespace(major=8, minor=0, multi_processor_count=1, uuid=None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: None)
    orig_full, orig_zeros = torch.full, torch.zeros
    monkeypatch.setattr(torch, "full", lambda *a, **k: orig_full(*a, **{**k, "device": "cpu"}))
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: orig_zeros(*a, **{**k, "device": "cpu"}))
    doc = {"blocks": 1, "chains": 8, "depth": 8, "base_seed": 20260912, "seeds": [20260912],
           "kernels": {k: [{"expected_blocks_sha256": block_hashes(np.zeros(1024, dtype="f4"), 1024)}] for k in ("mma_bf16", "ffma_fp32")}}
    monkeypatch.setattr(native_smid, "frozen_reference", lambda: doc)
    return props


def fake_driver(load_code=None, launch_code=None, init_error=None):
    class Driver:
        def __init__(self):
            if init_error:
                raise init_error
            self.launches = 0

        def open(self, i): return b"a" * 16

        def load(self, image):
            if load_code:
                raise native_smid.DriverError(load_code, "cuModuleLoadData failed")

        def function(self, name): return name

        def launch(self, fn, grid, block, args):
            self.launches += 1
            if launch_code and self.launches == 2:
                raise native_smid.DriverError(launch_code, "cuLaunchKernel failed")
            out = np.ctypeslib.as_array((ctypes.c_float * 1024).from_address(args[0].value)); out[:] = 0
            for a in args[1:3]:
                ctypes.c_int.from_address(a.value).value = 0

        def close(self): pass
    return Driver


@pytest.mark.parametrize("code,reason", [(222, "UNSUPPORTED_BINARY"), (209, "UNSUPPORTED_BINARY"),
                                         (200, "UNSUPPORTED_BINARY"), (803, "NATIVE_DRIVER_INCOMPATIBLE")])
def test_native_load_failure_is_an_environment_skip(tmp_path, monkeypatch, fake_native_gpu, code, reason):
    monkeypatch.setattr(native_smid, "Driver", fake_driver(load_code=code))
    r = native_smid.run_native("cuda:0", tmp_path, lambda e: None, blocks=1, iterations=1)
    assert r["availability"] == "SKIPPED_ENVIRONMENT" and r["reason"] == reason and r["status"] == "INCOMPLETE"
    assert r["driver_error"] == native_smid.CUDA_ERRORS[code] and r["kernels"] == []
    assert cli.overall_status({"diagnosis": {"status": "NO_ANOMALY_OBSERVED"}, "native": r}) == "NO_ANOMALY_OBSERVED"


def test_missing_driver_library_is_an_environment_skip(tmp_path, monkeypatch, fake_native_gpu):
    monkeypatch.setattr(native_smid, "Driver", fake_driver(init_error=RuntimeError("NVIDIA driver library not found")))
    r = native_smid.run_native("cuda:0", tmp_path, lambda e: None, blocks=1, iterations=1)
    assert r["availability"] == "SKIPPED_ENVIRONMENT" and r["reason"] == "NATIVE_DRIVER_LIBRARY_UNAVAILABLE"


def test_old_architecture_is_an_environment_skip(tmp_path, monkeypatch, fake_native_gpu):
    fake_native_gpu.major = 7
    r = native_smid.run_native("cuda:0", tmp_path, lambda e: None, blocks=1, iterations=1)
    assert r["availability"] == "SKIPPED_ENVIRONMENT" and r["reason"] == "UNSUPPORTED_COMPUTE_CAPABILITY_BELOW_80"


def test_native_error_after_kernels_ran_stays_blocking(tmp_path, monkeypatch, fake_native_gpu):
    monkeypatch.setattr(native_smid, "Driver", fake_driver(launch_code=209))  # second kernel's launch
    r = native_smid.run_native("cuda:0", tmp_path, lambda e: None, blocks=1, iterations=1)
    assert r["availability"] == "RAN" and r["reason"] == "NATIVE_RUNTIME_ERROR"
    assert r["kernels"][0]["arithmetic_verdict"] == "PASS_OBSERVED"
    assert cli.overall_status({"diagnosis": {"status": "NO_ANOMALY_OBSERVED"}, "native": r}) == "INCOMPLETE"


def test_native_success_with_fake_driver_is_marked_ran(tmp_path, monkeypatch, fake_native_gpu):
    monkeypatch.setattr(native_smid, "Driver", fake_driver())
    r = native_smid.run_native("cuda:0", tmp_path, lambda e: None, blocks=1, iterations=1)
    assert r["status"] == "NO_ANOMALY_OBSERVED" and r["availability"] == "RAN" and r["driver_error"] is None


# ---------------------------------------------------------------- 3. coverage / receipts
def test_coverage_statement_never_claims_whole_gpu():
    table = coverage.build({"diagnosis": {}, "native": None}, environment={}, precisions=ALL, n_specs=1)
    assert "not a statement that the whole GPU is fault-free" in table["statement"]
    assert [r["path"] for r in table["rows"]] == ["matrix_bf16", "matrix_fp16", "matrix_fp32", "matrix_tf32", "matrix_fp64",
                                                  "matrix_int8", "matrix_fp8_e4m3", "matrix_fp8_e4m3_fast", "matrix_fp4_e2m1",
                                                  "memory_roundtrip", "native_smid_mma_bf16", "native_smid_ffma_fp32",
                                                  "random_long_run", "group_consistency"]  # Separate commands listed as NOT_RUN
    assert set(table["software"]) >= {"driver", "cuda", "cublas", "torch"}
    hints = {r["path"]: r["unit_hint"] for r in table["rows"]}
    assert hints["matrix_tf32"].startswith("usually Tensor Cores") and hints["matrix_fp32"].startswith("usually CUDA-core")
    assert all(h.startswith("usually") for p, h in hints.items() if p.startswith("matrix_"))
    stack = coverage.build({"diagnosis": {}, "native": None}, environment={}, precisions=ALL, n_specs=1, software_stack=True)
    assert all(r["unit_hint"] is None for r in stack["rows"])
    assert all(r["status"] in coverage.STATUSES for r in table["rows"])


# ---------------------------------------------------------------- 4. cpu / mps software-stack check
@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if MPS else []))
def test_stack_check_runs_matrix_only_and_makes_no_receipt(tmp_path, device):
    out = tmp_path / "stack"
    code = cli.main(["stack-check", "--device", device, "--probe-groups", "cytology", "--iterations", "1", "--out", str(out)])
    assert code == 0
    report = load_json(out / "report.json")
    assert report["schema"] == "aritheia.stack-check.v1" and report["kind"] == "software_stack"
    card = report["cards"][0]
    paths = rows_by_path(card)
    assert paths["matrix_tf32"] == ("UNSUPPORTED", "TF32_IS_CUDA_ONLY")
    assert paths["matrix_fp64"] == (("UNSUPPORTED", "MPS_HAS_NO_FLOAT64") if device == "mps" else ("PASS", None))
    assert paths["matrix_bf16"] == ("PASS", None) and paths["matrix_fp32"] == ("PASS", None)
    for path in ("memory_roundtrip", "native_smid_mma_bf16", "native_smid_ffma_fp32"):
        assert paths[path] == ("NOT_RUN", "SOFTWARE_STACK_CHECK")
    assert card["coverage"]["kind"] == "software_stack" and "not an NVIDIA hardware result" in card["coverage"]["statement"]
    assert not (out / "self-check.json").exists() and not (out / "research.private.json").exists()
    assert not (out / "card-1" / "probes" / "memory_roundtrip").exists()
    assert "Software-stack check, not an NVIDIA hardware result" in (out / "report.html").read_text()


def test_check_refuses_cpu_and_mps_and_points_to_stack_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "inventory", lambda: pytest.fail("no GPU inventory for cpu/mps"))
    for device in ("cpu", "mps"):
        assert cli.main(["check", "--offline", "--device", device, "--out", str(tmp_path / device)]) == 2
        assert f"aritheia stack-check --device {device}" in capsys.readouterr().out
        assert not (tmp_path / device).exists()


def test_stack_check_has_no_network_or_consent_options():
    p = cli.parser()
    with pytest.raises(SystemExit):
        p.parse_args(["stack-check", "--device", "cpu", "--telemetry", "on"])
    with pytest.raises(SystemExit):
        p.parse_args(["stack-check", "--device", "cuda:0"])


def test_environment_skip_is_worded_as_skipped_everywhere(tmp_path, monkeypatch, capsys):
    """No 'INCOMPLETE' wording for an environment skip."""
    skipped = {"status": "INCOMPLETE", "reason": "UNSUPPORTED_COMPUTE_CAPABILITY_BELOW_80", "availability": "SKIPPED_ENVIRONMENT",
               "driver_error": None, "kernels": []}
    code, report, out = run_check(tmp_path, monkeypatch, native=skipped)
    text = capsys.readouterr().out
    assert code == 0
    assert "Native SM probe: skipped" in text and "Native SM probe: INCOMPLETE" not in text
    html = (out / "report.html").read_text()
    assert "<strong>skipped: this driver/GPU cannot run the precompiled kernels (UNSUPPORTED_COMPUTE_CAPABILITY_BELOW_80)</strong>" in html

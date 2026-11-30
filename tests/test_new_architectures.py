"""Newer NVIDIA architectures (a compute capability and model name the product does not know) run the user-level
checks; native probes skip with a reason; no KNOWN-8 hint off its table; FP4 probe rejections are 'not supported'; a fact
line for architectures this release does not know. Also: no data collection in this release; doctor without PyTorch;
native source headers (comments only)."""
import ctypes  # noqa: F401  (fake driver from test_precision_paths)
import hashlib
import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from agrel_public import capabilities as CAP, cli, exact, lowp, native_smid, run_profiles as RPF  # noqa: E402

NEW = [(12, 1), (13, 0), (13, 2), (14, 0)]


# ------------------------------------------------------------------ B: newer architectures
@pytest.mark.parametrize("cc", NEW)
def test_precision_paths_run_on_a_newer_architecture(monkeypatch, cc):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(major=cc[0], minor=cc[1]))
    monkeypatch.setattr(CAP, "native_bf16_supported", lambda t: True)
    for path in ("tf32", "bf16", "fp16", "fp32", "fp64"):
        assert exact.path_support(torch, "cuda:0", path)[0] == "SUPPORTED", path


@pytest.mark.parametrize("cc", NEW)
def test_no_known_issue_hint_off_its_table(cc):
    for v in ("13.4.1", "13.7.0", "12.8.0", "13.10.0", "14.0.0"):
        assert not CAP.cub6580689_affected(v, cc) and CAP.cublas_hint(v, cc) is None


def test_hint_still_given_inside_its_table():
    assert CAP.cublas_hint("13.4.1", (9, 0)) and CAP.cublas_hint("13.4.1", (10, 3)) and CAP.cublas_hint("13.7.0", (11, 0))
    assert CAP.cublas_hint("13.4.1", (12, 0)) is None and CAP.cublas_hint("13.4.3", (10, 0)) is None


@pytest.mark.parametrize("cc", NEW)
def test_native_probe_on_a_newer_architecture(tmp_path, monkeypatch, cc):
    import test_precision_paths as native_helpers
    props = SimpleNamespace(major=cc[0], minor=cc[1], multi_processor_count=1, uuid=None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: None)
    orig_full, orig_zeros = torch.full, torch.zeros
    monkeypatch.setattr(torch, "full", lambda *a, **k: orig_full(*a, **{**k, "device": "cpu"}))
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: orig_zeros(*a, **{**k, "device": "cpu"}))
    doc = {"blocks": 1, "chains": 8, "depth": 8, "base_seed": 20260912, "seeds": [20260912],
           "kernels": {k: [{"expected_blocks_sha256": native_helpers.block_hashes(np.zeros(1024, dtype="f4"), 1024)}]
                       for k in ("mma_bf16", "ffma_fp32")}}
    monkeypatch.setattr(native_smid, "frozen_reference", lambda: doc)
    # the driver cannot load the fatbinary (no SASS for this GPU and the PTX does not apply): an environment skip
    monkeypatch.setattr(native_smid, "Driver", native_helpers.fake_driver(load_code=209))
    r = native_smid.run_native("cuda:0", tmp_path / "a", lambda e: None, blocks=1, iterations=1)
    assert r["availability"] == "SKIPPED_ENVIRONMENT" and r["reason"] == "UNSUPPORTED_BINARY" and r["status"] == "INCOMPLETE"
    assert cli.overall_status({"diagnosis": {"status": "NO_ANOMALY_OBSERVED"}, "native": r}) == "NO_ANOMALY_OBSERVED"
    # the driver loads it (PTX for compute_80 compiled for this GPU): the probes run; the SASS gate is not declared
    monkeypatch.setattr(native_smid, "Driver", native_helpers.fake_driver())
    r = native_smid.run_native("cuda:0", tmp_path / "b", lambda e: None, blocks=1, iterations=1)
    assert r["status"] == "NO_ANOMALY_OBSERVED" and all(k["sass_gate_declared"] is None for k in r["kernels"])


def test_fp8_and_fp4_report_not_supported_when_the_probe_call_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(major=13, minor=0))
    monkeypatch.setattr(lowp, "torch_execute", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no kernel image")))
    state, why = lowp.torch_support(torch, "cuda:0", "fp8_e4m3")
    assert state == "UNSUPPORTED" and why.startswith("PROBE_CALL_FAILED_RUNTIMEERROR")
    from agrel_public import fp4
    monkeypatch.setattr(fp4, "torch_static_support", lambda t, d: ("SUPPORTED", None))
    monkeypatch.setattr(fp4, "torch_execute", lambda *a, **k: (_ for _ in ()).throw(fp4.LibraryError(RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED"))))
    state, why = lowp.fp4_support(torch, "cuda:0")
    assert state == "UNSUPPORTED" and why.startswith("FP4_PROBE_CALL_REJECTED_BY_LIBRARY") and "compute capability 13.0" in why


def test_unknown_model_shows_an_estimate_and_runs(monkeypatch, tmp_path):  # Estimates instead of "unknown"
    import test_fp4_inputs_and_run_profiles as profile_helpers
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (13, 0))
    text = RPF.plan_text("quick", "cuda:0", RPF.steps("quick", "cuda:0"))
    assert "unknown" not in text and "(estimate: " in text
    assert "Expected time: about" in text and "min (estimate)" in text
    lines = []
    args = SimpleNamespace(profile="quick", device="cuda:0", out=tmp_path / "run", offline=True, config=None, telemetry=None,
                           soak_duration=None)
    assert RPF.run(args, profile_helpers._fake_main({}, tmp_path, []), lines.append) == 0


@pytest.mark.parametrize("cc,expect", [("13.0", True), ("6.1", True), ("10.0", False), ("14.0", True), ("8.6", False),
                                       ("7.5", False), ("9.0", False), ("10.3", False), ("12.0", False), (None, False)])
def test_architecture_note(cc, expect):
    n = CAP.architecture_note(cc)
    assert bool(n) is expect
    if n:
        assert f"compute capability {cc}" in n and "verdicts stand" in n and "architectures this release knows" in n


def test_check_on_an_unknown_architecture_runs_and_carries_the_note(tmp_path, monkeypatch, capsys):
    from agrel_public.common import save_json
    from agrel_public.devices import Device
    from test_workflow import healthy_probes
    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "NVIDIA Vera Rubin (fixture)", 8000, None, "13.0")])

    def worker(job, event, timeout):
        save_json(pathlib.Path(job["out"]) / "diagnosis.json", {"status": "NO_ANOMALY_OBSERVED", "probes": healthy_probes(job)})
    monkeypatch.setattr(cli, "run_worker", worker)
    code = cli.main(["check", "--scenarios", "cytology", "--probes-only", "--no-native", "--offline", "--out", str(tmp_path / "r")])
    rep = json.loads((tmp_path / "r" / "report.json").read_text())
    assert code == 0 and rep["cards"][0]["compute_capability"] == "13.0"
    assert "not among the architectures" in rep["cards"][0]["architecture_note"]
    assert "Note: Device architecture (compute capability 13.0)" in capsys.readouterr().out


def test_no_note_on_a_known_architecture(tmp_path, monkeypatch, capsys):
    from agrel_public.common import save_json
    from agrel_public.devices import Device
    from test_workflow import healthy_probes
    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "NVIDIA GPU (fixture)", 8000, None, "8.6")])

    def worker(job, event, timeout):
        save_json(pathlib.Path(job["out"]) / "diagnosis.json", {"status": "NO_ANOMALY_OBSERVED", "probes": healthy_probes(job)})
    monkeypatch.setattr(cli, "run_worker", worker)
    assert cli.main(["check", "--scenarios", "cytology", "--probes-only", "--no-native", "--offline", "--out", str(tmp_path / "r")]) == 0
    rep = json.loads((tmp_path / "r" / "report.json").read_text())
    assert "architecture_note" not in rep["cards"][0] and "Device architecture" not in capsys.readouterr().out


# ------------------------------------------------------------------ A2: no data collection in this release
@pytest.mark.parametrize("argv", [["research", "retry"], ["research", "upload-detail"], ["research", "withdraw"],
                                  ["research", "retry-contribution"], ["research", "withdraw-contribution"],
                                  ["deep", "fetch"], ["deep", "download"], ["deep", "upload-result"],
                                  ["upload", "--confirm", "x"], ["withdraw", "--yes"]])
def test_networked_commands_are_not_open(argv, tmp_path, monkeypatch, capsys):
    from agrel_public.network import Transport
    monkeypatch.setattr(Transport, "json", lambda *a, **k: pytest.fail("network used"))
    full = argv[:2] + [str(tmp_path)] + argv[2:] if argv[0] in ("research", "deep") else argv[:1] + [str(tmp_path)] + argv[1:]
    assert cli.main(full) == 2
    out = capsys.readouterr().out
    assert "Not open in this release" in out and "uploads nothing" in out


def test_signed_pack_request_is_not_made():
    args = SimpleNamespace(offline=False, allow_hardware_metadata=True)
    assert cli.consent_bootstrap(args, SimpleNamespace(api_url="https://example.org"), []) is False


# ------------------------------------------------------------------ A4: doctor without PyTorch
def test_doctor_without_torch(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert cli.main(["doctor"]) == 2
    out = capsys.readouterr().out
    assert "SHA-256 verified" in out and "PyTorch is not installed" in out and "pip install torch" in out
    assert out.index("SHA-256 verified") < out.index("PyTorch is not installed")


# ------------------------------------------------------------------ A1: native source headers, comments only
def test_native_headers_and_manifest():
    nat = ROOT / "src" / "agrel_public" / "assets" / "native"
    m = json.loads((nat / "NATIVE_MANIFEST.json").read_text())
    for f in ("smid_probe.cu", "build_native.py"):
        assert "Copyright 2026 INTOSYN" in (nat / "source" / f).read_text()[:300]
    assert m["source_sha256"] == hashlib.sha256((nat / "source" / "smid_probe.cu").read_bytes()).hexdigest()
    assert m["relicensed_source_sha256"] == "5dbaaba31ccf09b7573775a9fbf0dc3e905180b480f8fb441fdb6e3762644694"
    assert "comments only" in m["copyright_change"] and "fatbinary unchanged" in m["copyright_change"]
    assert "comments only" in m["product_name_change"] and "fatbinary unchanged" in m["product_name_change"]
    assert hashlib.sha256((nat / "smid_probe.fatbin").read_bytes()).hexdigest() == m["fatbin_sha256"] == \
        "03247d8a00ca131248e0c3c36bf3c2f1285b9345162478fef8a0df05a6944408"

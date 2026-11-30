"""Explicit JAX device, CPU-platform warning, JAX CPU zero-sum FP16 support, local-only `research prepare`."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agrel_public import cli, contribution as C, random_probes as rp
from agrel_public.common import load_json, save_json

ROOT = Path(__file__).resolve().parent.parent
CARD = SimpleNamespace(name="cuda:0", model="NVIDIA GPU (fixture)", memory_mib=10240, compute_capability="8.6",
                       _identity="GPU-12345678-1234-1234-1234-123456789abc")


# ------------------------------------------------------------------ JAX device
@pytest.mark.parametrize("argv", [["ops", "--backend", "jax"], ["soak", "--backend", "jax", "--rounds", "1"]])
def test_jax_requires_an_explicit_device(argv, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "require_jax", lambda: None)
    assert cli.main(argv + ["--out", str(tmp_path / "x")]) == 2
    assert "give --device" in capsys.readouterr().out
    assert not (tmp_path / "x" / "report.json").exists()


def test_help_text_states_each_default():
    p = cli.parser()
    text = {name: sub.format_help() for name, sub in p._subparsers._group_actions[0].choices.items()}
    for cmd in ("ops", "soak"):
        assert "required" in text[cmd] and "jax" in text[cmd].lower()
    # Both now default to the `aritheia run` rule
    norm = {k: " ".join(v.split()) for k, v in text.items()}
    assert "default: chosen like `aritheia run`" in norm["ops"] and "default: chosen like `aritheia run`" in norm["soak"]


def test_cpu_warning_only_when_an_accelerator_exists(monkeypatch):
    # Accelerators are detected without initialising JAX (tests/test_fp4_simulator.py checks that jax is never imported)
    monkeypatch.setattr(cli, "accelerators_present", lambda: ["tpu"])
    w = cli.jax_platform_warning("cpu")
    assert w.startswith("WARNING") and "TPU" in w and "--device tpu" in w
    assert cli.jax_platform_warning("tpu") is None
    monkeypatch.setattr(cli, "accelerators_present", lambda: [])
    assert cli.jax_platform_warning("cpu") is None


def test_warning_reaches_the_report_banner(tmp_path):
    from agrel_public.html_report import render_ops, render_soak
    msg = "WARNING: running on the JAX CPU platform although TPU is available on this machine."
    render_soak({"kind": "software_stack", "platform_warning": msg, "device": {}, "result": {}}, tmp_path / "s.html")
    assert msg in (tmp_path / "s.html").read_text()
    render_ops({"kind": "software_stack", "platform_warning": msg, "statements": {}, "result": {"ops": {}, "totals": {}}},
               tmp_path / "o.html")
    assert msg in (tmp_path / "o.html").read_text()


# ------------------------------------------------------------------ JAX CPU zero-sum FP16
def test_jax_cpu_zero_sum_fp16_is_unsupported_with_a_reason():
    assert rp.kind_support("jax:cpu", "zero_sum", "fp16") == ("UNSUPPORTED", "XLA_CPU_FP16_ACCUMULATOR_WIDTH_NOT_GUARANTEED")
    assert rp.kind_support("jax:cpu", "zero_sum", "bf16")[0] == "SUPPORTED"
    assert rp.kind_support("jax:tpu", "zero_sum", "fp16")[0] == "SUPPORTED"
    assert rp.kind_support("mps", "zero_sum", "fp16")[0] == "UNSUPPORTED"


# ------------------------------------------------------------------ research prepare / preview
def soak_run(tmp_path, kind="gpu", local="cuda:0"):
    run = tmp_path / "run"
    run.mkdir()
    save_json(run / "report.json", {
        "schema": "aritheia.soak.v1", "kind": kind, "client_version": "0.5.0rc21", "duration_s": 60.0,
        "environment": {"torch": "2.13.0", "cuda": "13.0", "driver": "595.91.07"},
        "device": {"local_device": local, "model": CARD.model, "memory_mib": CARD.memory_mib, "compute_capability": "8.6"},
        "result": {"generator": "aritheia-random-probe-v2", "profile": "cuda", "rounds_completed": 10, "status": "NO_ANOMALY_OBSERVED",
                   "stop_reason": "ROUNDS_REACHED", "cells": {}, "measured_precision": []}})
    return run


def test_preview_without_records_is_readable(tmp_path):
    run = soak_run(tmp_path)
    with pytest.raises(C.NoRecords) as e:
        C.preview(run)
    assert "research prepare" in str(e.value)
    assert cli.main(["research", "preview", str(run)]) == 2  # no traceback, exit 2


def test_prepare_is_local_only_and_never_uploadable(tmp_path, monkeypatch):
    run = soak_run(tmp_path)
    import agrel_public.network as N
    monkeypatch.setattr(N, "Transport", lambda *a, **k: pytest.fail("prepare must not open a connection"))
    rows, notes = C.prepare(run, inventory=lambda: [CARD], device_hash=lambda ident: "cd" * 32)
    assert len(rows) == 1 and not notes
    rec = load_json(run / C.PREVIEW_DIR / rows[0]["file"])
    assert rec["device_hash"] == "cd" * 32 and rec["schema"] == "aritheia.contribution.soak.v1"
    manifest = json.dumps(load_json(run / C.PREVIEW_DIR / C.PREVIEW_MANIFEST))
    assert "token" not in manifest.replace("no upload token", "") and "not consent" in manifest
    assert not (run / "contribution.private.json").exists() and not (run / "contribution").exists()
    shown = C.preview(run)
    assert [r["local_only"] for r in shown] == [True] and not shown[0]["uploaded"]
    with pytest.raises(FileNotFoundError):  # submit only ever reads contribution.private.json
        C.submit(run, SimpleNamespace(telemetry_url="https://example.invalid", network_timeout=1, allow_local_http=False))


def test_prepare_without_the_gpu_here_has_no_pseudonym(tmp_path):
    run = soak_run(tmp_path)
    rows, notes = C.prepare(run, inventory=lambda: [], device_hash=lambda ident: pytest.fail("no identity"))
    assert load_json(run / C.PREVIEW_DIR / rows[0]["file"])["device_hash"] is None and "not found" in notes[0]


def test_prepare_refuses_software_stack_runs(tmp_path):
    run = soak_run(tmp_path, kind="software_stack", local="jax:tpu")
    with pytest.raises(C.NoRecords) as e:
        C.prepare(run, inventory=lambda: [], device_hash=lambda i: None)
    assert "never uploaded" in str(e.value)
    assert cli.main(["research", "prepare", str(run)]) == 2


def test_broken_pipe_exits_quietly(monkeypatch, tmp_path):
    run = soak_run(tmp_path)
    C.prepare(run, inventory=lambda: [CARD], device_hash=lambda i: "cd" * 32)
    monkeypatch.setattr(cli, "say", lambda text: (_ for _ in ()).throw(BrokenPipeError(32, "Broken pipe")))
    monkeypatch.setattr(cli.os if hasattr(cli, "os") else __import__("os"), "dup2", lambda a, b: None)
    assert cli.main(["research", "preview", str(run)]) == 1


def test_broken_pipe_in_a_real_pipe_prints_no_traceback():
    import subprocess
    import sys
    p = subprocess.run(f"{sys.executable} -m aritheia ops --list | head -1", shell=True, capture_output=True, text=True,
                       cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert "Traceback" not in p.stderr and "BrokenPipeError" not in p.stderr

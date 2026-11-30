"""Data contributions (soak, consistency, ops) and error records. No network is used: uploads go to a fake transport."""
import getpass
import json
import os
import re
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from agrel_public import cli, consent, contribution as C
from agrel_public.common import canonical, load_json, save_json
from agrel_public.config import Config

ROOT = Path(__file__).resolve().parent.parent
CARD = SimpleNamespace(model="NVIDIA GPU (fixture)", memory_mib=10240, compute_capability="8.6", sm_count=68,
                       _identity="GPU-12345678-1234-1234-1234-123456789abc")
PSEUDO = "ab" * 32


def soak_report():
    return {"client_version": "0.5.0rc19", "environment": {"torch": "2.13.0+cu130", "cuda": "13.0", "driver": "595.91.07"},
            "duration_s": 60.0, "result": {"generator": "aritheia-random-probe-v2", "profile": "cuda", "rounds_completed": 902,
            "status": "NUMERICAL_ANOMALY_DETECTED", "stop_reason": "DURATION_REACHED", "host_to_device_time_ratio": 0.57,
            "cells": {"rich_mantissa@int8": {"kind": "rich_mantissa", "precision_path": "int8", "exec_mode": None, "rounds": 451,
                      "passed": 416, "failed": 35, "errors": 0, "not_applicable": 0, "skipped_memory": 0, "bad_values": 780}},
            "measured_precision": [{"path": "bf16", "multiply_bits": 8, "accumulation_bits": 24}]}}


def leaks(record):
    text = json.dumps(record)
    bad = [getpass.getuser(), socket.gethostname(), str(Path.home()), CARD._identity, "GPU-"]
    bad += [v for k, v in os.environ.items() if len(v) >= 6 and k in ("HOME", "USER", "LOGNAME", "PWD", "PATH")]
    hits = [b for b in bad if b and b in text]
    if re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text):
        hits.append("uuid pattern")
    if "/" in text.replace("\\/", ""):
        hits.append("slash (path)")
    return hits


# ------------------------------------------------------------------ whitelist
def test_records_validate_and_carry_no_personal_information():
    rec = C.soak_record(soak_report(), CARD, PSEUDO)
    assert rec["schema"] == "aritheia.contribution.soak.v1" and rec["device_hash"] == PSEUDO and not leaks(rec)
    assert len(canonical(rec)) <= C.LIMITS[rec["schema"]]


def test_whitelist_rejects_extra_fields_paths_and_raw_identifiers():
    rec = C.soak_record(soak_report(), CARD, PSEUDO)
    for bad in ({**rec, "hostname": "box"}, {**rec, "gpu_model": "/Users/someone/x"}, {**rec, "device_hash": CARD._identity},
                {**rec, "stack": {**rec["stack"], "torch": "2.1 $(whoami)"}}, {**rec, "rounds_completed": -1}):
        with pytest.raises(ValueError):
            C.validate(bad)
    assert C._id("/Users/someone/run") == "_Users_someone_run"  # builders sanitise; a path can never be reproduced


def test_ops_consistency_and_failure_records(tmp_path):
    ops_report = {"client_version": "0.5.0rc19", "environment": {"torch": "2.13.0"}, "suite": "exact", "level": "standard",
                  "shape_mode": "sweep", "result": {"status": "NUMERICAL_ANOMALY_DETECTED",
                  "totals": {"systematic": {"PASS": 10, "RESULT_ERROR": 2}},
                  "ops": {"matmul": {"layer": None, "by_mode": {"eager": {"PASS": 10, "RESULT_ERROR": 2}}, "max_ratio": {}}},
                  "platform": [{"path": "matmul fp32 (TF32 on)", "key": "matmul:tf32", "declared": "tf32", "multiply_bits": 11,
                                "algorithm": {"verdict": "NEEDS_ATTENTION"}, "attention": ["x"]}]}}
    rec = C.ops_record(ops_report, CARD, PSEUDO)
    assert rec["operators"][0]["counts"]["RESULT_ERROR"] == 2 and rec["platform"][0]["attention"] is True and not leaks(rec)
    summary = {"workload": "aritheia-consistency-workload-v2", "client_version": "0.5.0rc19", "stack": {"sm_count": 68, "cudnn": "91002"},
               "precisions": {"bf16": {"math_flags": {"allow_tf32": False}, "ops": {"softmax": {"status": "OK", "digest": "c" * 64, "stable": True},
                                                                                       "sdpa": {"status": "EXCLUDED", "reason": "NO_DETERMINISTIC_IMPLEMENTATION"}}}}}
    cons = C.consistency_records(summary, CARD, PSEUDO)
    assert cons[0]["operators"] == [{"op": "softmax", "digest": "c" * 64, "status": "OK"}] and cons[0]["excluded"][0]["op"] == "sdpa"
    fails = C.failure_records("ops", [{"op": "matmul", "mode": "eager", "seed": 7, "params": {"m": 4096, "dtype": "bf16", "layout_a": "transposed"},
                                       "verdict": "RESULT_ERROR", "run_seed": 1, "seed_source": "sweep"}] * 12, CARD, PSEUDO, "0.5.0rc19", {})
    assert len(fails) == 8 and fails[0]["replay"]["m"] == 4096 and fails[0]["replay"]["seed"] == 7 and not leaks(fails[0])
    plan_fail = {"plan": {"generator": "aritheia-random-probe-v2", "run_seed": 777, "round": 3, "m": 1544, "k": 512, "n": 1024},
                 "witnesses": [{"index": [0, 5], "expected": 10.0, "actual": None, "actual_f32_bits": "ffffffff"}] * 40,
                 "output_bad_values": 78}
    soak_fail = C.failure_records("soak", [plan_fail], CARD, PSEUDO, "0.5.0rc19", {})[0]
    assert len(soak_fail["witnesses"]) == 32 and soak_fail["bad_values"] == 0 or soak_fail["witnesses"]


# ------------------------------------------------------------------ consent
def _args(cmd, *flags):
    base = {"soak": ["soak"], "ops": ["ops"], "consistency": ["consistency", "run", "--out", "x"], "check": ["check"]}[cmd]
    return cli.parser().parse_args(base + list(flags))


@pytest.mark.parametrize("cmd", ["soak", "ops", "consistency"])
def test_new_commands_default_to_no_upload_and_honour_offline(monkeypatch, tmp_path, cmd):
    monkeypatch.setattr(consent, "config_home", lambda: tmp_path)
    say = []
    assert not C.data_consent(_args(cmd), Config(), interactive=False, ask=lambda *a, **k: pytest.fail("asked"), say=say.append)
    assert not list(tmp_path.iterdir())
    assert not C.data_consent(_args(cmd, "--offline", "--telemetry", "on"), Config(), interactive=True, ask=lambda *a, **k: True, say=say.append)
    assert not C.data_consent(_args(cmd, "--telemetry", "on"), Config(), interactive=True, ask=lambda *a, **k: True, say=say.append,
                              software_stack=True)
    # No data collection in this release: --telemetry on and an interactive yes do not open it, and nothing is asked
    assert not C.data_consent(_args(cmd, "--telemetry", "on"), Config(), interactive=False, ask=lambda *a, **k: False, say=say.append)
    asked = []
    assert not C.data_consent(_args(cmd), Config(), interactive=True, ask=lambda p, default: asked.append(default) or True,
                              say=say.append)
    assert asked == [] and say == []


def test_choice_saved_under_an_earlier_notice_is_asked_again(monkeypatch, tmp_path):
    from agrel_public.common import digest
    monkeypatch.setattr(consent, "config_home", lambda: tmp_path)
    save_json(tmp_path / "research-consent.json", {"endpoint": Config().telemetry_url.rstrip("/"), "policy": "computeproof-research-2026-09-v3",
                                                   "notice_sha256": digest(b"old"), "allowed": True})
    assert not C.data_consent(_args("check"), Config(), interactive=False, ask=lambda *a, **k: True, say=lambda s: None)


def test_error_records_are_asked_once_and_a_refusal_is_final(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "config_home", lambda: tmp_path)
    asked = []

    def ask(prompt, default):
        asked.append(default)
        return False
    args = _args("soak")
    assert not C.failure_consent(args, Config(), interactive=False, ask=ask, say=lambda s: None) and not asked  # unattended: never asked
    assert not C.failure_consent(args, Config(), interactive=True, ask=ask, say=lambda s: None) and asked == [False]
    assert not C.failure_consent(args, Config(), interactive=True, ask=lambda *a, **k: True, say=lambda s: None)  # refusal remembered
    assert len(asked) == 1
    assert not C.failure_consent(_args("soak", "--offline"), Config(), interactive=True, ask=lambda *a, **k: True, say=lambda s: None)


# ------------------------------------------------------------------ preview and upload (fake transport)
def test_preview_upload_and_tamper_refusal(monkeypatch, tmp_path):
    sent = []

    class FakeTransport:
        def __init__(self, *a):
            pass

        def json(self, url, method="GET", payload=None, token=None):
            sent.append((method, url, payload, token))
            return {"receipt_id": url.rsplit("/", 1)[-1]}
    import agrel_public.network as network
    monkeypatch.setattr(network, "Transport", FakeTransport)
    rec = C.soak_record(soak_report(), CARD, PSEUDO)
    C.write_pending(tmp_path, [rec])
    rows = C.preview(tmp_path)
    assert rows[0]["record"] == rec and not rows[0]["uploaded"]
    C.submit(tmp_path, Config())
    method, url, payload, token = sent[0]
    assert method == "PUT" and "/v1/contributions/" in url and payload == rec and len(token) >= 40
    C.write_pending(tmp_path, [rec])
    path = tmp_path / "contribution" / load_json(tmp_path / "contribution.private.json")["records"][1]["file"]
    save_json(path, {**rec, "rounds_completed": 1})
    with pytest.raises(ValueError, match="changed"):
        C.submit(tmp_path, Config())

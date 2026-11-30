"""Pinned math modes for group consistency, GPU-memory precheck for long runs,
User-Agent version. Nothing here runs on an NVIDIA GPU."""
import json

import pytest
import torch

from agrel_public import __version__, cli, consistency as cons, random_probes as rp
from agrel_public.common import load_json, save_json


# ---------------------------------------------------------------- 1. consistency math modes
def snapshot():
    from agrel_public.exact import matmul_flags
    c, b = torch.backends.cudnn, torch.backends.cuda
    return (matmul_flags(torch), c.conv.fp32_precision, c.rnn.fp32_precision,
            b.flash_sdp_enabled(), b.mem_efficient_sdp_enabled(), b.math_sdp_enabled(), b.cudnn_sdp_enabled(),
            b.fp16_bf16_reduction_math_sdp_allowed())


@pytest.mark.parametrize("group", cons.PRECISIONS)
def test_every_group_pins_explicit_values_and_restores(group):
    before = snapshot()
    with cons.math_mode(torch, group) as applied:
        g = cons.GROUPS[group]
        assert applied["matmul_allow_tf32"] is g["matmul_tf32"]
        assert applied["cudnn_conv_fp32_precision"] == ("tf32" if g["cudnn_tf32"] else "ieee")
        assert applied["cudnn_rnn_fp32_precision"] == ("tf32" if g["cudnn_tf32"] else "ieee")
        for name, value in g["sdp"].items():
            assert applied[f"sdp_{name}"] is value
        assert applied["sdp_math_fp16_bf16_reduction"] is False
        assert applied["sdp_other_switches_not_pinned"] == []  # every SDPA switch of this PyTorch is pinned
    assert snapshot() == before


def test_strict_fp32_turns_off_every_exposed_tensor_core_switch():
    with cons.math_mode(torch, "fp32") as a:
        assert a["matmul_fp32_precision"] == "ieee" and a["cudnn_conv_fp32_precision"] == "ieee"
        assert (a["sdp_flash"], a["sdp_mem_efficient"], a["sdp_cudnn"], a["sdp_math"]) == (False, False, False, True)
    with cons.math_mode(torch, "fp32_default") as d:
        assert d["matmul_fp32_precision"] == "ieee" and d["cudnn_conv_fp32_precision"] == "tf32"  # PyTorch defaults
    assert "not been confirmed on NVIDIA hardware" in cons.CAVEAT_FP32


def summary(label, precision="fp32", flags=None, digest="a" * 64, workload=cons.WORKLOAD):
    ops = {n: {"status": "OK", "digest": digest, "stable": True, "shape": [1], "nonfinite": 0} for n in cons.OPERATORS}
    return {"schema": cons.SUMMARY_SCHEMA, "workload": workload, "seed": cons.SEED, "summary_id": label * 4, "kind": "gpu",
            "status": "COMPLETED", "card": {"label": label, "model": "NVIDIA GPU (fixture)", "compute_capability": "8.6",
            "memory_mib": 10240}, "environment": {"driver": "595.91.07"},
            "stack": {"device_backend": "cuda", "cuda_runtime": "13.0", "cublas": "13.0.0", "cudnn": "91000", "torch": "2.13.0", "sm_count": 68},
            "precisions": {precision: {"ops": ops, "math_flags": flags if flags is not None else {"cudnn_conv_fp32_precision": "ieee"}}}}


def test_math_mode_is_part_of_the_group_key():
    a, b = summary("a"), summary("b")
    c = summary("c", flags={"cudnn_conv_fp32_precision": "tf32"}, digest="b" * 64)
    r = cons.compare([a, b, c])
    assert len(r["groups"]) == 2 and {x["verdict"] for x in r["cards"]} == {"INDETERMINATE"}
    r = cons.compare([a, b, summary("c", digest="b" * 64)])
    assert {x["label"]: x["verdict"] for x in r["cards"]}["c"] == "OUTLIER"
    assert r["groups"][0]["math_mode"] == {"cudnn_conv_fp32_precision": "ieee"}


def test_fp32_group_carries_the_tensor_core_caveat_everywhere(tmp_path):
    r = cons.compare([summary(x) for x in "abc"] + [summary(x + "x", precision="fp32_default") for x in "abc"])
    caveats = {g["key"]["precision"]: g["caveat"] for g in r["groups"]}
    assert caveats["fp32"] == cons.CAVEAT_FP32 and caveats["fp32_default"] is None
    lines = []
    cons.write_report(r, tmp_path, lines.append)
    assert any(cons.CAVEAT_FP32 in line for line in lines)
    assert "not been confirmed on NVIDIA hardware" in (tmp_path / "consistency-report.html").read_text()


def test_summaries_of_different_formats_are_not_mixed(tmp_path):
    save_json(tmp_path / "summary-old.json", summary("o", workload="aritheia-consistency-workload-v1"))
    with pytest.raises(ValueError, match="Not an Aritheia"):
        cons.load_summaries([tmp_path / "summary-old.json"])


def test_workload_records_pinned_modes_per_group(tmp_path):
    try:
        r = cons.run_workload({"precisions": ["fp32", "fp32_default", "tf32"]}, "cpu", tmp_path, lambda e: None)
    finally:
        torch.use_deterministic_algorithms(False)
    assert r["status"] == "COMPLETED" and r["workload"] == "aritheia-consistency-workload-v2"
    assert r["precisions"]["fp32"]["math_flags"]["sdp_mem_efficient"] is False
    assert r["precisions"]["fp32"]["caveat"] == cons.CAVEAT_FP32
    assert r["precisions"]["tf32"]["math_flags"]["matmul_fp32_precision"] == "tf32"
    assert "caveat" not in r["precisions"]["tf32"]


def test_consistency_cli_accepts_the_new_groups_and_rejects_unknown(tmp_path):
    assert cli.main(["consistency", "run", "--device", "cpu", "--precisions", "fp32_default", "--labels", "x",
                     "--out", str(tmp_path / "a")]) == 0
    doc = load_json(tmp_path / "a" / "summary-x.json")
    assert set(doc["precisions"]) == {"fp32_default"}
    assert cli.main(["consistency", "run", "--device", "cpu", "--precisions", "fp8", "--out", str(tmp_path / "b")]) == 2


# ---------------------------------------------------------------- 2. GPU memory precheck
def test_memory_estimate_grows_with_shape_and_dtype():
    small = rp.plan(1, 0, "signed_unit", "fp32", "cuda")
    p64 = {**small, "precision_path": "fp64"}
    assert rp.device_bytes(p64) > rp.device_bytes(small) > 64 * 1024 ** 2
    big = {**small, "m": 4096, "k": 4096, "n": 4096, "batch": 1}
    assert rp.device_bytes(big) > 4096 * 4096 * 3 * 4


def test_memory_gate_uses_a_share_of_free_memory_and_the_cap():
    p = {**rp.plan(1, 0, "signed_unit", "fp32", "cuda"), "m": 4096, "k": 4096, "n": 4096, "batch": 1}
    need = rp.device_bytes(p)
    assert rp.memory_gate(p, None)[0] is True  # cpu/mps: no CUDA memory to protect
    assert rp.memory_gate(p, (need * 3, need * 10))[0] is True
    assert rp.memory_gate(p, (need * 3 // 2, need * 10))[0] is False  # needs more than half of what is free
    ok, info = rp.memory_gate(p, (need * 10, need * 10), max_bytes=need - 1)
    assert ok is False and info["allowed_bytes"] == need - 1
    assert rp.memory_gate(p, (need * 10, need * 10), fraction=0.05)[0] is False


def test_parse_bytes():
    assert rp.parse_bytes("2GiB") == 2 * 1024 ** 3 and rp.parse_bytes("512MiB") == 512 * 1024 ** 2
    for bad in ("", "1MiB", "abc", "-5GiB"):
        with pytest.raises(ValueError):
            rp.parse_bytes(bad)


def job(**kw):
    j = {"seed": 5, "kinds": list(rp.KINDS), "precisions": ["fp32"], "rounds": 12, "duration_s": None, "start_round": 0}
    j.update(kw)
    return j


def test_rounds_over_the_limit_are_skipped_not_failed_or_passed(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "_free_memory", lambda t, d: (calls.append(1), (8 * 1024 ** 3, 16 * 1024 ** 3))[1])
    limit = sorted(rp.device_bytes(rp.plan(5, r, *rp.schedule(r, list(rp.KINDS), ["fp32"]), "local")) for r in range(12))[5]
    r = rp.run_soak(job(max_gpu_mem=limit), "cpu", tmp_path, lambda e: None)
    rows = [json.loads(x) for x in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    skipped = [x for x in rows if x["status"] == "SKIPPED_MEMORY"]
    assert len(calls) == 12 and len(rows) == 12 and skipped
    assert r["rounds_skipped_memory"] == len(skipped) and r["rounds_completed"] == 12 - len(skipped)
    assert r["rounds_failed"] == 0 and r["rounds_error"] == 0 and r["status"] == "NO_ANOMALY_OBSERVED"
    assert all(x["estimate_bytes"] > x["allowed_bytes"] for x in skipped)
    assert sum(c["skipped_memory"] for c in r["cells"].values()) == len(skipped)
    assert sum(c["passed"] for c in r["cells"].values()) == 12 - len(skipped)


def test_no_memory_at_all_is_incomplete_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "_free_memory", lambda t, d: (1024 ** 2, 16 * 1024 ** 3))
    r = rp.run_soak(job(rounds=None, duration_s=60), "cpu", tmp_path, lambda e: None)
    assert r["status"] == "INCOMPLETE" and r["stop_reason"] == "MEMORY_UNAVAILABLE"
    assert r["rounds_completed"] == 0 and r["rounds_skipped_memory"] == rp.MAX_CONSECUTIVE_MEMORY_SKIPS


def test_free_memory_is_read_only_on_cuda():
    assert rp._free_memory(torch, "cpu") is None and rp._free_memory(torch, "mps") is None


def test_soak_cli_memory_options(tmp_path):
    assert cli.main(["soak", "--device", "cpu", "--rounds", "3", "--max-gpu-mem", "1GiB", "--gpu-mem-fraction", "0.3",
                     "--out", str(tmp_path / "a")]) == 0
    req = load_json(tmp_path / "a" / "report.json")["requested"]
    assert req["max_gpu_mem_bytes"] == 1024 ** 3 and req["gpu_mem_fraction"] == 0.3
    assert load_json(tmp_path / "a" / "report.json")["result"]["memory_policy"]["applies"] is False
    assert cli.main(["soak", "--device", "cpu", "--rounds", "1", "--gpu-mem-fraction", "0.99", "--out", str(tmp_path / "b")]) == 2
    assert cli.main(["soak", "--device", "cpu", "--rounds", "1", "--max-gpu-mem", "10MiB", "--out", str(tmp_path / "c")]) == 2


# ---------------------------------------------------------------- 7. User-Agent
def test_user_agent_follows_the_client_version():
    from agrel_public import network
    assert network.USER_AGENT == f"Aritheia/{__version__}"
    assert network.USER_AGENT != "Aritheia/0.4"


# ---------------------------------------------------------------- 3. release file list


# ---------------------------------------------------------------- names, license


def test_legacy_distribution_warning(monkeypatch):
    import importlib.metadata as md
    versions = {"computeproof": "0.5.0rc12", "aritheia": "0.5.0rc13"}

    def fake(name):
        if name in versions:
            return versions[name]
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, "version", fake)
    assert "pip uninstall computeproof aritheia" in cli.legacy_distribution_warning()
    del versions["computeproof"]
    assert cli.legacy_distribution_warning() is None

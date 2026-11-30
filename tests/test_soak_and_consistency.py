"""Long-run random exact probes, rich-mantissa and zero-sum data, and same-model
group consistency. Nothing here runs on an NVIDIA GPU."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from agrel_public import cli, consistency as cons, exact, random_probes as rp
from agrel_public.common import load_json, save_json

ALL = list(exact.DEFAULT_PRECISIONS)  # FP8/INT8 paths are tested in test_backends_and_operators.py
MPS = torch.backends.mps.is_available()
SIG = {"bf16": 8, "fp16": 11, "tf32": 11, "fp32": 24, "fp64": 53}


# ---------------------------------------------------------------- generator and exactness
def test_plan_is_deterministic_and_seed_dependent():
    a = rp.plan(11, 5, "zero_sum", "fp16", "local")
    assert a == rp.plan(11, 5, "zero_sum", "fp16", "local")
    assert a["seed32"] != rp.plan(12, 5, "zero_sum", "fp16", "local")["seed32"]
    assert a["seed32"] != rp.plan(11, 6, "zero_sum", "fp16", "local")["seed32"]
    A1, B1, E1 = rp.operands(a)
    A2, B2, E2 = rp.operands(rp.plan(11, 5, "zero_sum", "fp16", "local"))
    assert np.array_equal(A1, A2) and np.array_equal(B1, B2) and np.array_equal(E1, E2)


def test_schedule_covers_every_pair():
    kinds, paths = list(rp.KINDS), ["bf16", "fp32", "fp64"]
    seen = {rp.schedule(r, kinds, paths) for r in range(len(kinds) * len(paths))}
    assert seen == {(k, p) for k in kinds for p in paths}


def test_shapes_go_beyond_the_bundled_probes():
    plans = [rp.plan(3, r, k, "fp32", "cuda") for r in range(200) for k in rp.KINDS]
    ms = {p["m"] for p in plans} | {p["n"] for p in plans}
    assert {1, 2, 3}.issubset(ms) and any(x in ms for x in (127, 129, 255, 257, 1023, 1025))
    assert any(p["op"] == "bmm" and p["batch"] > 1 for p in plans)
    assert any(p["layout_a"] != p["layout_b"] for p in plans)
    for p in plans:
        b = rp.PROFILES["cuda"]
        assert p["batch"] * p["m"] * p["k"] * p["n"] <= b["device_macs"]
        assert p["batch"] * p["m"] * p["active_columns"] * p["n"] <= b["host_macs"]


@pytest.mark.parametrize("path", ALL)
@pytest.mark.parametrize("kind", rp.KINDS)
def test_constructions_are_exact_and_within_their_bounds(kind, path):
    for r in range(25):
        p = rp.plan(99, r, kind, path, "local")
        A, B, E = rp.operands(p)
        if p["batch"] * p["m"] * p["k"] * p["n"] > 2 ** 23:
            continue
        assert np.array_equal(A @ B, E)  # dense int64 check of the host answer
        S = (np.abs(A) @ np.abs(B)).max()
        assert S <= rp.bounds(kind, path)["S_max"]
        assert np.abs(E).max() <= 2 ** SIG[path if path != "tf32" else "fp32"]  # output representable
        a, b = rp.float_operands(p, A, B)
        for x in (a, b):
            v = np.abs(x[x != 0])
            if v.size:
                mant, _ = np.frexp(v)
                assert (np.ldexp(mant, SIG[path]) % 1 == 0).all()  # inputs exact in the input format
                if path == "fp16":
                    assert v.max() <= 65504
        if kind == "zero_sum":
            assert np.abs(E).max() <= rp.ZERO_SUM_TARGET


def test_zero_sum_really_needs_a_wide_accumulator():
    """The data is not trivially exact: summing in a half-precision accumulator gets it wrong,
    an FP32-width accumulator gets it right (sequential order, the worst case for half)."""
    p = next(rp.plan(5, r, "zero_sum", "fp16", "local") for r in range(100)
             if rp.plan(5, r, "zero_sum", "fp16", "local")["op"] == "mm")
    A, B, E = rp.operands(p)
    i, j = 0, 0
    products = (A[i, :] * B[:, j]).astype(np.float64)
    acc16, acc32 = np.float16(0), np.float32(0)
    for x in products:
        acc16 = np.float16(acc16 + np.float16(x)) if abs(x) <= 65504 else np.float16(np.inf)
        acc32 = np.float32(acc32 + np.float32(x))
    assert float(acc32) == E[i, j]
    assert float(acc16) != E[i, j]
    assert np.abs(np.cumsum(products)).max() > 2 ** 11  # intermediates exceed FP16's exact-integer range


def test_zero_sum_avoids_the_fp16_overflowing_scale():
    for r in range(20):
        p = rp.plan(5, r, "zero_sum", "fp16", "local")
        A, B, _ = rp.operands(p)
        assert np.abs(A).max() <= 65280 and np.abs(B).max() <= 65504  # FP16 max
        assert not (np.abs(B) == 65536).any() and not (np.abs(A) == 65536).any()  # never 2^16


def test_duration_parsing():
    assert rp.parse_duration("90s") == 90 and rp.parse_duration("30m") == 1800 and rp.parse_duration("2h") == 7200
    for bad in ("", "5d", "0s", "-3m", "abc"):
        with pytest.raises(ValueError):
            rp.parse_duration(bad)


# ---------------------------------------------------------------- long-run execution, injection and replay
def soak_job(**kw):
    job = {"seed": 424242, "kinds": list(rp.KINDS), "precisions": ALL, "rounds": 30, "duration_s": None, "start_round": 0}
    job.update(kw)
    return job


def test_soak_passes_on_cpu_and_records_every_round(tmp_path):
    r = rp.run_soak(soak_job(), "cpu", tmp_path, lambda e: None)
    assert r["status"] == "NO_ANOMALY_OBSERVED" and r["rounds_completed"] == 30 and r["rounds_failed"] == 0
    assert {c["kind"] for c in r["cells"].values()} == set(rp.KINDS)
    assert "tf32" not in {c["precision_path"] for c in r["cells"].values()}
    assert {s["path"]: s["support"] for s in r["precision_paths"]}["tf32"] == "UNSUPPORTED"
    rows = [json.loads(x) for x in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    assert len(rows) == 30 and all(x["status"] == "PASS_OBSERVED" for x in rows)
    assert r["host_to_device_time_ratio"] is not None


def test_soak_duration_mode_stops_on_time(tmp_path):
    r = rp.run_soak(soak_job(rounds=None, duration_s=1.5, kinds=["signed_unit"], precisions=["fp32"]), "cpu", tmp_path, lambda e: None)
    assert r["stop_reason"] == "DURATION_REACHED" and r["rounds_completed"] >= 1 and r["status"] == "NO_ANOMALY_OBSERVED"


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if MPS else []))
def test_injected_error_is_caught_for_every_kind_and_path_and_replays(tmp_path, monkeypatch, device):
    orig_mm, orig_bmm = torch.mm, torch.bmm

    def bad_mm(a, b):
        c = orig_mm(a, b); c[0, 0] = c[0, 0] + 1; return c

    def bad_bmm(a, b):
        c = orig_bmm(a, b); c[-1, -1, -1] = c[-1, -1, -1] + 1; return c

    monkeypatch.setattr(torch, "mm", bad_mm)
    monkeypatch.setattr(torch, "bmm", bad_bmm)
    paths = [p for p in ALL if exact.path_support(torch, device, p)[0] == "SUPPORTED"]
    pairs = [(k, p) for p in paths for k in rp.KINDS if rp.kind_support(device, k, p)[0] == "SUPPORTED"]
    n = len(pairs) * 2
    r = rp.run_soak(soak_job(rounds=n, precisions=paths), device, tmp_path, lambda e: None)
    assert r["status"] == "NUMERICAL_ANOMALY_DETECTED" and r["rounds_failed"] == n
    assert all(c["failed"] == c["rounds"] == 2 for c in r["cells"].values())
    folder = tmp_path / r["failures"][0]["evidence"]
    monkeypatch.setattr(torch, "mm", orig_mm)
    monkeypatch.setattr(torch, "bmm", orig_bmm)
    replay = exact.replay_failure(folder)
    assert replay["arithmetic_verdict"] == "FAIL_NUMERICAL" and replay["output_bad_values"] == 1
    assert replay["verification"].startswith("regenerated from seed")
    # the saved output with the error removed replays clean; a tampered plan is refused
    meta = load_json(folder / "first_failure.json")
    _, _, E = rp.operands(meta["plan"])
    with np.load(folder / "first_failure.npz") as z:
        arrays = {k: z[k] for k in z.files}
    assert rp.replay_random(meta, {**arrays, "actual": E.astype(np.float64)})["arithmetic_verdict"] == "PASS_OBSERVED"
    tampered = copy.deepcopy(meta); tampered["plan"]["m"] += 1
    with pytest.raises(ValueError, match="do not match"):
        rp.replay_random(tampered, arrays)


def test_recorded_round_can_be_re_executed_exactly(tmp_path):
    first = rp.run_soak(soak_job(rounds=12), "cpu", tmp_path / "a", lambda e: None)
    rows = [json.loads(x) for x in (tmp_path / "a" / "rounds.jsonl").read_text().splitlines()]
    target = rows[7]
    again = rp.run_soak(soak_job(rounds=1, start_round=target["round"], kinds=[target["kind"]],
                                 precisions=[target["precision_path"]]), "cpu", tmp_path / "b", lambda e: None)
    row = json.loads((tmp_path / "b" / "rounds.jsonl").read_text())
    assert first["status"] == again["status"] == "NO_ANOMALY_OBSERVED"
    for key in ("seed32", "op", "batch", "m", "k", "n", "active_columns", "value_bound", "layout_a", "layout_b"):
        assert row[key] == target[key]


def test_soak_cli_is_explicit_offline_and_receipt_free(tmp_path, capsys):
    out = tmp_path / "run"
    assert cli.main(["soak", "--device", "cpu", "--rounds", "6", "--seed", "1", "--data", "rich_mantissa,zero_sum",
                     "--precisions", "fp32,fp64", "--out", str(out)]) == 0
    report = load_json(out / "report.json")
    assert report["schema"] == "aritheia.soak.v1" and report["kind"] == "software_stack" and report["seed"] == 1
    assert report["result"]["rounds_completed"] == 6 and not (out / "self-check.json").exists()
    assert "Software-stack check, not an NVIDIA hardware result" in (out / "report.html").read_text()
    assert cli.main(["soak", "--device", "cpu", "--rounds", "2", "--duration", "5s", "--out", str(tmp_path / "x")]) == 2
    assert cli.main(["soak", "--device", "cpu", "--data", "fp8_noise", "--out", str(tmp_path / "y")]) == 2
    # Soak has --telemetry/--offline for GPU data contributions, but a CPU/MPS/JAX run never
    # prepares or uploads anything, even with --telemetry on
    assert cli.main(["soak", "--device", "cpu", "--rounds", "2", "--seed", "2", "--telemetry", "on", "--out", str(tmp_path / "z")]) == 0
    assert not (tmp_path / "z" / "contribution").exists() and not (tmp_path / "z" / "contribution.private.json").exists()


def test_default_check_does_not_run_long_run_mode(tmp_path, monkeypatch):
    from agrel_public.devices import Device
    from test_workflow import healthy_probes
    modes = []
    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "gpu", 8000)])

    def worker(job, callback, timeout):
        modes.append(job["mode"])
        save_json(Path(job["out"]) / "diagnosis.json", {"status": "NO_ANOMALY_OBSERVED", "probes": healthy_probes(job)})
        return 0
    monkeypatch.setattr(cli, "run_worker", worker)
    assert cli.main(["check", "--offline", "--no-share-prompt", "--no-native", "--probe-groups", "cytology", "--out", str(tmp_path / "r")]) == 0
    assert modes == ["probes"]
    rows = {r["path"]: (r["status"], r["reason"]) for r in load_json(tmp_path / "r" / "report.json")["cards"][0]["coverage"]["rows"]}
    assert rows["random_long_run"] == ("NOT_RUN", "SEPARATE_COMMAND_SOAK")
    assert rows["group_consistency"] == ("NOT_RUN", "SEPARATE_COMMAND_CONSISTENCY")


# ---------------------------------------------------------------- group consistency
def fake_summary(label, digests=None, driver="595.91.07", stable=True, status="OK"):
    ops = {name: {"status": status, "digest": (digests or {}).get(name, "a" * 64), "stable": stable, "shape": [1], "nonfinite": 0}
           for name in cons.OPERATORS}
    if status != "OK":
        for o in ops.values():
            o["reason"] = "NO_DETERMINISTIC_IMPLEMENTATION"
    return {"schema": cons.SUMMARY_SCHEMA, "workload": cons.WORKLOAD, "seed": cons.SEED, "summary_id": label * 4,
            "kind": "gpu", "status": "COMPLETED", "card": {"label": label, "model": "NVIDIA GPU (fixture)", "compute_capability": "8.6"},
            "environment": {"driver": driver}, "stack": {"device_backend": "cuda", "cuda_runtime": "13.0", "cublas": "13.0.0",
            "cudnn": "91000", "torch": "2.13.0"}, "precisions": {"fp32": {"ops": ops}}}


def verdicts(report):
    return {c["label"]: c["verdict"] for c in report["cards"]}


def test_group_of_three_agreeing_is_consistent_not_correct():
    r = cons.compare([fake_summary(x) for x in "abc"])
    assert set(verdicts(r).values()) == {"CONSISTENT_WITH_GROUP"}
    assert "not evidence that the results are correct" in r["statement"]


def test_one_changed_summary_out_of_three_is_the_outlier():
    r = cons.compare([fake_summary("a"), fake_summary("b"), fake_summary("c", {"softmax": "b" * 64})])
    assert verdicts(r) == {"a": "CONSISTENT_WITH_GROUP", "b": "CONSISTENT_WITH_GROUP", "c": "OUTLIER"}
    op = r["groups"][0]["operators"]["softmax"]
    assert op["verdict"] == "MAJORITY_WITH_OUTLIERS" and op["cards"]["cccc"] == "OUTLIER"


def test_two_cards_or_no_majority_are_never_judged():
    r = cons.compare([fake_summary("a"), fake_summary("b", {"gelu": "c" * 64})])
    assert set(verdicts(r).values()) == {"INDETERMINATE"} and not r["groups"][0]["judged"]
    r = cons.compare([fake_summary("a"), fake_summary("b"), fake_summary("c", {"gelu": "c" * 64}), fake_summary("d", {"gelu": "c" * 64})])
    assert r["groups"][0]["operators"]["gelu"]["verdict"] == "NO_MAJORITY" and "OUTLIER" not in verdicts(r).values()


def test_groups_never_mix_software_stacks():
    r = cons.compare([fake_summary("a"), fake_summary("b"), fake_summary("c", {"exp": "d" * 64}, driver="580.1")])
    assert len(r["groups"]) == 2 and set(verdicts(r).values()) == {"INDETERMINATE"}
    other_sku = fake_summary("c", {"exp": "d" * 64}); other_sku["stack"]["sm_count"] = 70
    r = cons.compare([fake_summary("a"), fake_summary("b"), other_sku])
    assert len(r["groups"]) == 2 and set(verdicts(r).values()) == {"INDETERMINATE"}


def test_unstable_and_excluded_operators():
    r = cons.compare([fake_summary("a"), fake_summary("b"), fake_summary("c", stable=False)])
    assert verdicts(r)["c"] == "OUTLIER"  # run-to-run differences on one card while the group agrees
    r = cons.compare([fake_summary(x, status="EXCLUDED") for x in "abc"])
    assert r["groups"][0]["operators"]["softmax"]["verdict"] == "EXCLUDED_NO_DETERMINISTIC_IMPLEMENTATION"
    assert set(verdicts(r).values()) == {"INDETERMINATE"}


def test_determinism_is_enforced(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert cons.determinism_settings(torch, "cuda:0")["ok"] is False
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    s = cons.determinism_settings(torch, "cuda:0")
    assert s["ok"] and s["use_deterministic_algorithms"] and s["cudnn_deterministic"] and not s["cudnn_benchmark"]
    torch.use_deterministic_algorithms(False)


def test_operator_without_deterministic_implementation_is_excluded(tmp_path, monkeypatch):
    real = cons.operators

    def patched(torch_, device, dtype):
        table = real(torch_, device, dtype)
        table["conv2d"] = lambda: (_ for _ in ()).throw(RuntimeError("conv2d does not have a deterministic implementation"))
        return table
    monkeypatch.setattr(cons, "operators", patched)
    try:
        r = cons.run_workload({"precisions": ["fp32"]}, "cpu", tmp_path, lambda e: None)
    finally:
        torch.use_deterministic_algorithms(False)
    ops = r["precisions"]["fp32"]["ops"]
    assert ops["conv2d"] == {"status": "EXCLUDED", "reason": "NO_DETERMINISTIC_IMPLEMENTATION"}
    assert all(ops[n]["status"] == "OK" and ops[n]["stable"] for n in cons.OPERATORS if n != "conv2d")
    assert r["status"] == "COMPLETED"


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if MPS else []))
def test_same_device_three_runs_then_one_summary_altered(tmp_path, device):
    """Flow check on ONE device run three times (this machine has no second GPU); not a multi-card result."""
    for i in range(3):
        assert cli.main(["consistency", "run", "--device", device, "--labels", f"run{i}", "--precisions", "fp32",
                         "--out", str(tmp_path / f"m{i}")]) == 0
    files = [tmp_path / f"m{i}" / f"summary-run{i}.json" for i in range(3)]
    assert cli.main(["consistency", "compare", *map(str, files), "--out", str(tmp_path / "ok")]) == 0
    report = load_json(tmp_path / "ok" / "consistency-report.json")
    assert set(verdicts(report).values()) == {"CONSISTENT_WITH_GROUP"} and report["groups"][0]["software_stack_only"]
    doc = load_json(files[2])
    doc["precisions"]["fp32"]["ops"]["transformer_block_backward"]["digest"] = "0" * 64
    save_json(files[2], doc)
    assert cli.main(["consistency", "compare", str(tmp_path), "--out", str(tmp_path / "bad")]) == 1
    report = load_json(tmp_path / "bad" / "consistency-report.json")
    assert verdicts(report) == {"run0": "CONSISTENT_WITH_GROUP", "run1": "CONSISTENT_WITH_GROUP", "run2": "OUTLIER"}
    assert "Fewer than 3" not in (tmp_path / "bad" / "consistency-report.html").read_text()


def test_compare_refuses_duplicates_and_foreign_files(tmp_path):
    save_json(tmp_path / "summary-a.json", fake_summary("a"))
    with pytest.raises(ValueError, match="more than once"):
        cons.load_summaries([tmp_path / "summary-a.json", tmp_path / "summary-a.json"])
    save_json(tmp_path / "other.json", {"schema": "aritheia.local.v2"})
    with pytest.raises(ValueError, match="Not an Aritheia"):
        cons.load_summaries([tmp_path / "other.json"])


def test_intermittent_error_on_one_repeat_is_caught(tmp_path, monkeypatch):
    """CUDA profile: each round multiplies the same operands 4 times; a fault in only the
    third product must still fail the round and be saved for replay."""
    orig = torch.mm
    calls = {"n": 0}

    def flaky(a, b):
        c = orig(a, b)
        if a.shape == (2, 2):  # path_support's smoke matmul, not a probe
            return c
        calls["n"] += 1
        if calls["n"] == 3:
            c[0, 0] = c[0, 0] - 2
        return c
    monkeypatch.setattr(torch, "mm", flaky)
    plan_mm = next(r for r in range(50) if rp.plan(8, r, "signed_unit", "fp32", "cuda")["op"] == "mm")
    r = rp.run_soak(soak_job(seed=8, rounds=1, start_round=plan_mm, kinds=["signed_unit"], precisions=["fp32"], profile="cuda"),
                    "cpu", tmp_path, lambda e: None)
    row = json.loads((tmp_path / "rounds.jsonl").read_text())
    assert r["status"] == "NUMERICAL_ANOMALY_DETECTED" and row["repeat_bad_values"] == [0, 0, 1, 0]
    assert row["first_failing_repeat"] == 2
    monkeypatch.setattr(torch, "mm", orig)
    assert exact.replay_failure(tmp_path / r["failures"][0]["evidence"])["arithmetic_verdict"] == "FAIL_NUMERICAL"


def test_mps_fp16_zero_sum_is_declared_unsupported_not_failed():
    assert rp.kind_support("mps", "zero_sum", "fp16") == ("UNSUPPORTED", "MPS_FP16_ACCUMULATOR_WIDTH_NOT_GUARANTEED")
    assert rp.kind_support("mps", "zero_sum", "bf16")[0] == "SUPPORTED"
    assert rp.kind_support("cuda:0", "zero_sum", "fp16")[0] == "SUPPORTED"
    assert rp.kind_support("cpu", "zero_sum", "fp16")[0] == "SUPPORTED"
    kinds, paths = list(rp.KINDS), ["bf16", "fp16", "fp32"]
    pairs = {rp.schedule(r, kinds, paths, [("zero_sum", "fp16")]) for r in range(30)}
    assert ("zero_sum", "fp16") not in pairs and len(pairs) == 8
    assert [rp.schedule(r, kinds, paths) for r in range(9)] == [(k, p) for p in paths for k in kinds]


@pytest.mark.skipif(not MPS, reason="needs MPS")
def test_mps_soak_lists_the_unsupported_pair(tmp_path):
    r = rp.run_soak(soak_job(rounds=8, precisions=["fp16"]), "mps", tmp_path, lambda e: None)
    assert r["status"] == "NO_ANOMALY_OBSERVED"
    assert r["unsupported_pairs"] == [{"kind": "zero_sum", "precision_path": "fp16", "support": "UNSUPPORTED",
                                       "reason": "MPS_FP16_ACCUMULATOR_WIDTH_NOT_GUARANTEED"}]
    assert set(r["cells"]) == {"signed_unit@fp16", "rich_mantissa@fp16"}

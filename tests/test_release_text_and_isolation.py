"""Release text (date, PyPI wording, no placeholders, roadmap), process isolation, doctor on older cards, estimates."""
import re
import sys
from types import SimpleNamespace

import pytest
from pathlib import Path

from agrel_public import run_profiles as RPF

ROOT = Path(__file__).resolve().parents[1]
REPAIR = ("A hardware-level repair that masks the faulty execution unit is in private beta and is not part of this "
          "release.")
PLACEHOLDERS = ("TO BE PROVIDED", "YYYY-MM-DD", "TBD")  # and "<<" followed by a word, see below


def _report(counts):
    return {"profile": "quick", "status": "NUMERICAL_ANOMALY_DETECTED" if counts else "NO_ANOMALY_OBSERVED",
            "attribution_counts": counts, "steps": []}


def test_repair_sentence_only_with_hardware_attribution():
    hw = RPF.next_steps(_report({"hardware_type": 3}), "o")
    line = [l for l in hw if "point to the hardware" in l][0]
    assert line.endswith("Replace it, or return it to the seller with the steps' reports as evidence. " + REPAIR)
    assert sum(REPAIR in l for l in hw) == 1
    assert any(REPAIR in l for l in RPF.next_steps(_report({"consistent_with_confirmed_hardware": 1}), "o"))
    for counts in ({}, {"known_software_stack_issue": 2}, {"hardware_type": 0}):
        assert not any(REPAIR in l for l in RPF.next_steps(_report(counts), "o")), counts


def test_repair_sentence_in_the_html_page_too(tmp_path):
    report = dict(_report({"hardware_type": 1}), device="cuda:0", statement="s")
    report["_next_steps"] = RPF.next_steps(report, tmp_path)
    RPF._html(report, tmp_path / "run.html")
    assert REPAIR in (tmp_path / "run.html").read_text(encoding="utf-8")


UNPUBLISHED = ("not been " + "published", "no PyPI " + "release", "尚未" + "发布", "首次发布" + "之后")  # split so this file has none


# --------------------------------------------------------------- no network, no --offline
import os
import subprocess

from agrel_public import cli

NO_EN = "This release makes no network connection at all. Connecting to the Aritheia Reliability Database is in private beta."
NO_ZH = "当前版本完全不联网。接入 Aritheia 可靠性数据库的功能还在内测中。"


def _all_parsers():
    top = cli.parser()
    yield "aritheia", top
    for name, sub in top._subparsers._group_actions[0].choices.items():
        yield name, sub
        for action in sub._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict):
                for inner, p in action.choices.items():
                    yield f"{name} {inner}", p


def test_help_never_shows_the_two_options_and_main_help_states_no_network():
    for name, p in _all_parsers():
        text = p.format_help()
        assert "--offline" not in text and "--telemetry" not in text, name
    assert NO_EN in cli.parser().format_help()


def test_both_options_are_still_accepted():
    for argv in (["check"], ["guided"], ["soak"], ["ops"], ["run"], ["consistency", "run", "--out", "x"]):
        args = cli.parser().parse_args(argv + ["--offline", "--telemetry", "off"])
        assert args.offline is True and args.telemetry == "off", argv
    assert cli.parser().parse_args(["fetch", "--offline"]).offline is True  # fetch never had --telemetry


def _run_cli(argv, out):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-m", "agrel_public"] + argv + ["--out", str(out)], capture_output=True,
                       text=True, env=env, cwd=out.parent, timeout=600)
    text = (r.stdout + r.stderr).replace(str(out), "OUT").replace(out.name, "OUT")
    return r.returncode, [re.sub(r"\d+(\.\d+)?", "N", line) for line in text.splitlines()]


def test_output_with_offline_is_line_for_line_the_same(tmp_path):
    for argv in (["ops", "--device", "cpu", "--ops", "gather", "--level", "quick"],
                 ["soak", "--device", "cpu", "--rounds", "2", "--seed", "7", "--precisions", "fp32"]):
        a = _run_cli(argv, tmp_path / ("a-" + argv[0]))
        b = _run_cli(argv + ["--offline"], tmp_path / ("b-" + argv[0]))
        c = _run_cli(argv + ["--telemetry", "off"], tmp_path / ("c-" + argv[0]))
        assert a == b == c, argv
        assert a[0] == 0 and len(a[1]) > 3


def test_run_passes_neither_option_to_its_steps(tmp_path):
    def fake_main(calls):
        def main(argv):
            calls.append(argv)
            out = Path(argv[argv.index("--out") + 1]); out.mkdir(parents=True)
            (out / "report.json").write_text('{"result": {"status": "NO_ANOMALY_OBSERVED"}}')
            return 0
        return main
    runs = []
    for i, (offline, telemetry) in enumerate(((False, None), (True, "on"))):
        calls, lines = [], []
        args = SimpleNamespace(profile="quick", device="cuda:0", soak_duration=None, out=tmp_path / f"r{i}",
                               offline=offline, telemetry=telemetry, config=None)
        RPF.run(args, fake_main(calls), lines.append)
        runs.append(([[x.replace(f"r{i}", "R") for x in c] for c in calls],
                     [l.replace(f"r{i}", "R") for l in lines if l.startswith("── step")]))
    assert runs[0] == runs[1]
    assert not any("--offline" in c or "--telemetry" in c for c in runs[1][0])


# --------------------------------------------------------------- links, release files, wording, names


def test_public_chip_names():
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    for p in files:
        t = p.read_text(encoding="utf-8")
        assert not re.search(r"TPU v\d|Apple M\d|\bM\d (?:Max|Pro|Ultra)\b", t), p.name
    assert "min on other devices" in RPF.run_description()


def test_doctor_on_a_compute_capability_7_5_card(monkeypatch, capsys):  # Exit 0, and it says what the card lacks
    from agrel_public.devices import Device
    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "NVIDIA GPU (fixture)", 15360, None, "7.5")])
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "SHA-256 verified" in out and "cuda:0 · NVIDIA GPU (fixture)" in out
    assert ("cuda:0 (compute capability 7.5) has no native BF16 or TF32 and cannot run the native SM-coverage probes "
            "(they need 8.0 or newer): those paths are reported as not supported; the other checks run.") in out
    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "NVIDIA GPU (fixture)", 143000, None, "9.0")])
    assert cli.main(["doctor"]) == 0 and "has no native BF16" not in capsys.readouterr().out
    monkeypatch.setattr(cli, "inventory", lambda: [])
    assert cli.main(["doctor"]) == 2 and "No CUDA GPU available" in capsys.readouterr().out


# --------------------------------------------------------------- a busy card
def test_slow_precision_measurements_do_not_use_up_the_soak_duration(tmp_path, monkeypatch):
    import time
    from agrel_public import random_probes as rp
    real = rp.measure_path

    def slow(jb, torch, device, path, level="quick"):  # a card busy with other work: the measurements take longer
        time.sleep(2.5)
        return real(jb, torch, device, path, level)
    monkeypatch.setattr(rp, "measure_path", slow)
    t0 = time.monotonic()
    r = rp.run_soak({"seed": 5, "kinds": ["signed_unit"], "precisions": ["fp32"], "rounds": None, "duration_s": 1.5,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    assert time.monotonic() - t0 >= 2.5 + 1.5 - 0.2       # measurements, then the full duration of rounds
    assert r["rounds_completed"] > 0 and r["stop_reason"] == "DURATION_REACHED", r["status"]
    assert r["status"] == "NO_ANOMALY_OBSERVED"


def test_throughput_sweep_has_a_total_limit(monkeypatch):
    import torch
    from agrel_public import throughput as TP
    rows = TP.peak_torch(torch, "cpu", profile="quick", paths=("fp32", "bf16", "fp16"), budget_s=5, total_s=0.0)
    measured = [r for r in rows if r.get("peak_per_s")]
    cut = [r for r in rows if r.get("sweep_incomplete")]
    assert len(measured) <= 1 and cut, rows               # the first path started; the rest are marked not measured
    assert all(r["error"].startswith("time limit: the whole sweep is limited to 0 s") for r in cut)
    assert TP.TOTAL_BUDGET_S == {"quick": 40.0, "standard": 240.0, "full": 240.0}


def test_plan_says_what_the_soak_time_covers():
    text = RPF.plan_text("quick", "cpu", RPF.steps("quick", "cpu"))
    assert ("(estimate: 60 s of random probes, plus about 25 s of precision measurements before them, longer on a busy "
            "card, and about 15 s of throughput sweep after them, at most 40 s)") in text


# --------------------------------------------------------------- a time for every device
@pytest.mark.parametrize("cc", [(8, 6), (8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1), (13, 0), (7, 5)])
@pytest.mark.parametrize("profile", ["quick", "standard", "full"])
def test_every_cuda_card_and_profile_gets_a_time(monkeypatch, cc, profile):
    import types
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_capability=lambda i=0: cc))
    monkeypatch.setitem(sys.modules, "torch", fake)
    text = RPF.plan_text(profile, "cuda:0", RPF.steps(profile, "cuda:0"))
    assert "unknown" not in text and "not shown" not in text and "measured on" not in text
    assert re.search(r"Expected time: about \d+\.\d min \(estimate\)", text)
    for line in text.splitlines()[1:len(RPF.steps(profile, "cuda:0")) + 1]:
        assert re.match(r"  \S+\s+~\d+ s  \(estimate: .+\): aritheia ", line), line


@pytest.mark.parametrize("device", ["cpu", "mps", "tpu", "xla:0"])
@pytest.mark.parametrize("profile", ["quick", "standard", "full"])
def test_every_other_device_gets_a_time(device, profile):
    text = RPF.plan_text(profile, device, RPF.steps(profile, device))
    assert "unknown" not in text and re.search(r"Expected time: about \d+\.\d min", text)


def test_estimates_are_not_shorter_than_the_steps_own_budgets():  # on the long side
    for device in ("cuda:0", "cpu"):
        quick = dict((n, RPF._estimate("quick", device, n)[0]) for n, _ in RPF.steps("quick", device) if n != "soak")
        assert quick["check" if device.startswith("cuda") else "stack-check"] > RPF.quick_seed_budget()
        assert quick["coverage"] > RPF.COVERAGE_SHARE_S
        soak = RPF.soak_seconds("quick", device, 60)[0]
        assert soak > 60 + RPF.SOAK_MEASUREMENTS_S["quick"] and sum(quick.values()) + soak > RPF.QUICK_BUDGET_S


def test_a_broken_estimate_never_stops_the_run(monkeypatch, tmp_path):
    import test_fp4_inputs_and_run_profiles as profile_helpers
    def boom(*a, **k):
        raise RuntimeError("estimate failed")
    monkeypatch.setattr(RPF, "_estimate", boom)
    monkeypatch.setattr(RPF, "soak_seconds", boom)
    text = RPF.plan_text("quick", "cpu", RPF.steps("quick", "cpu"))
    assert "Expected time: not shown (the estimate could not be computed); the run continues." in text
    lines = []
    args = SimpleNamespace(profile="quick", device="cpu", out=tmp_path / "run", offline=False, config=None, telemetry=None,
                           soak_duration=None)
    assert RPF.run(args, profile_helpers._fake_main({}, tmp_path, []), lines.append) == 0


def test_program_text_is_english():
    """No CJK character in the text files under src/."""
    import re
    cjk = re.compile("[　-〿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")
    found = []
    for p in sorted((ROOT / "src").rglob("*")):
        if p.is_file() and p.suffix in (".py", ".json", ".txt", ".cu", ".md", ".toml", ".cfg", ".pyi"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if cjk.search(line):
                    found.append((p.relative_to(ROOT).as_posix(), line.strip()))
    assert found == [], found

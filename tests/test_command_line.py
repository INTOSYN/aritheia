"""The command line for a new user: a start guide with no arguments, a short grouped main help, `run` defaults
(quick, automatic device) and a short `run --help`, help texts without release numbers, and 'what to do next' at the end
of a run. Detection, verdicts, exit codes and report fields are unchanged; every command and option still works."""
import json
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from agrel_public import cli, run_profiles as RPF  # noqa: E402

HIDDEN = ("research", "deep", "fetch", "upload", "withdraw", "guided")
LISTED = ("run", "doctor", "check", "soak", "ops", "consistency", "stack-check", "report", "replay", "export", "reference")


def test_no_arguments_prints_the_start_guide(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "aritheia doctor" in out and "aritheia run" in out and "aritheia --help" in out and "runs/run-quick-" in out
    assert len(out.strip().splitlines()) <= 5 and "error" not in out.lower()


def test_main_help_is_grouped_and_short():
    text = cli.parser().format_help()
    for head in ("Start here:", "Single checks:", "Results:"):
        assert head in text
    for name in LISTED:
        assert re.search(rf"^  {re.escape(name)}\s", text, re.M), name
    for name in HIDDEN:
        assert not re.search(rf"^\s+{re.escape(name)}\s", text, re.M), name
    # The release wording
    assert "This release makes no network connection at all." in text and "--telemetry" not in text
    assert not re.search(r"\brc\d+\b", text) and len(text.splitlines()) <= 30


@pytest.mark.parametrize("argv", [["research", "preview", "x"], ["deep", "preview", "x"], ["fetch"], ["upload", "x", "--confirm", "y"],
                                  ["withdraw", "x"], ["guided"]])
def test_hidden_commands_still_parse(argv):
    assert cli.parser().parse_args(argv).command == argv[0]


def _subparsers():
    p = cli.parser()
    act = next(a for a in p._actions if a.dest == "command")
    return act.choices


def test_no_release_numbers_or_outdated_tpu_text_in_any_help():
    for name, sp in _subparsers().items():
        text = sp.format_help()
        assert not re.search(r"\brc\d+\b", text), (name, re.findall(r".{30}\brc\d+\b.{10}", text))
        assert "use the JAX commands directly" not in text, name


def test_run_help_is_short():
    raw = _subparsers()["run"].format_help()
    text = " ".join(raw.split())
    for word in ("quick ", "standard ", "full ", "Exit code: 0 no anomaly observed", "https://www.aritheia.com/", "--backend jax --device tpu",
                 "tpu with the native TorchTPU backend"):
        assert word in text, word
    assert "budget about 4 minutes" in text and "estimated about" in text and "min on an NVIDIA GPU" in text and "min on other devices" in text
    assert raw.split("options:")[0].count("\n") <= 20


def test_run_defaults():
    a = cli.parser().parse_args(["run"])
    assert a.profile == "quick" and a.device is None
    a = cli.parser().parse_args(["run", "--profile", "full", "--device", "cuda:1"])
    assert a.profile == "full" and a.device == "cuda:1"


def _torch(n=0, mps=False, name="NVIDIA GPU (fixture)"):
    cuda = SimpleNamespace(is_available=lambda: n > 0, device_count=lambda: n, get_device_name=lambda i: name)
    return SimpleNamespace(cuda=cuda, backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))


@pytest.mark.parametrize("n,mps,device,words", [(1, False, "cuda:0", ["NVIDIA GPU (fixture)", "--device cuda:N"]),
                                                (3, True, "cuda:0", ["3 NVIDIA GPUs", "--device cuda:N"]),
                                                (0, True, "mps", ["Apple GPU", "software-stack"]),
                                                (0, False, "cpu", ["no NVIDIA or Apple GPU", "software-stack"])])
def test_automatic_device(monkeypatch, n, mps, device, words):
    monkeypatch.setitem(sys.modules, "torch", _torch(n, mps))
    d, why = RPF.auto_device()
    assert d == device and why.startswith(f"Device: {device}") and all(w in why for w in words)


def test_automatic_device_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    d, why = RPF.auto_device()
    assert d == "cpu" and "aritheia doctor" in why


def _run(tmp_path, monkeypatch, codes=None, device="cuda:0", profile="quick", reports=None):
    import test_fp4_inputs_and_run_profiles as profile_helpers
    lines = []
    args = SimpleNamespace(profile=profile, device=device, out=tmp_path / "run", offline=True, config=None, telemetry=None,
                           soak_duration=None)
    code = RPF.run(args, profile_helpers._fake_main(codes or {}, tmp_path, []), lines.append)
    return code, "\n".join(lines), args


def test_run_without_device_says_which_one(tmp_path, monkeypatch):
    monkeypatch.setattr(RPF, "auto_device", lambda: ("cpu", "Device: cpu, chosen automatically (fixture)."))
    code, text, args = _run(tmp_path, monkeypatch, device=None)
    assert code == 0 and args.device == "cpu" and text.startswith("Device: cpu, chosen automatically")


def test_next_steps_after_a_clean_run(tmp_path, monkeypatch):
    code, text, _ = _run(tmp_path, monkeypatch)
    block = text.split("── What to do next")[1]
    assert code == 0 and "No anomaly was observed" in block and "run.html" in block
    html = (tmp_path / "run" / "run.html").read_text()
    assert "<h2>What to do next</h2>" in html and "No anomaly was observed" in html
    assert "_next_steps" not in json.loads((tmp_path / "run" / "run.json").read_text())


@pytest.mark.parametrize("counts,phrase", [({"hardware_type": 3}, "point to the hardware"),
                                           ({"consistent_with_confirmed_hardware": 2}, "point to the hardware"),
                                           ({"known_software_stack_issue": 1}, "upgrade to the fixed version"),
                                           ({"unexplained_or_not_attributed": 4}, "aritheia consistency")])
def test_next_steps_by_count(tmp_path, counts, phrase):
    report = {"status": "NUMERICAL_ANOMALY_DETECTED", "steps": [{"name": "soak", "status": "NUMERICAL_ANOMALY_DETECTED"}],
              "attribution_counts": {"hardware_type": 0, "consistent_with_confirmed_hardware": 0,
                                     "known_software_stack_issue": 0, "unexplained_or_not_attributed": 0, **counts}}
    lines = RPF.next_steps(report, tmp_path)
    assert any(phrase in x for x in lines) and not any("No anomaly was observed" in x for x in lines)


def test_next_steps_precision_setting_and_incomplete(tmp_path):
    (tmp_path / "ops").mkdir()
    (tmp_path / "ops" / "report.json").write_text(json.dumps({"result": {"totals": {"all": {"PRECISION_SETTING_DIFFERENCE": 5}}}}))
    lines = RPF.next_steps({"status": "INCOMPLETE", "steps": [{"name": "ops", "status": "NO_ANOMALY_OBSERVED"},
                                                              {"name": "soak", "status": "INCOMPLETE"}]}, tmp_path)
    assert any("5 precision-setting difference(s)" in x and "change the setting" in x for x in lines)
    assert any(x.startswith("Not complete: soak") for x in lines)


_SCRIPT = r"""
import sys, json
from pathlib import Path
from types import SimpleNamespace
root, out, helpers = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(root / "src"), str(helpers)]
from agrel_public import run_profiles as RPF
import test_fp4_inputs_and_run_profiles as profile_helpers
lines = []
args = SimpleNamespace(profile="quick", device="cuda:0", out=out / "run", offline=True, config=None, telemetry=None, soak_duration=None)
code = RPF.run(args, profile_helpers._fake_main({"soak": 1}, out, []), lines.append)
print(json.dumps({"code": code, "lines": lines}))
"""


def _earlier_build():
    """A checkout of an earlier build to compare with, from ARITHEIA_PREVIOUS_RELEASE; the comparisons skip without it."""
    import os
    p = os.environ.get("ARITHEIA_PREVIOUS_RELEASE")
    return pathlib.Path(p) if p and pathlib.Path(p).is_dir() else None


def test_explicit_run_output_matches_the_earlier_build_except_next_steps(tmp_path):
    old = _earlier_build()
    if old is None:
        pytest.skip("ARITHEIA_PREVIOUS_RELEASE is not set")
    res = {}
    for tag, root in (("old", old), ("new", ROOT)):
        (tmp_path / tag).mkdir()
        p = subprocess.run([sys.executable, "-c", _SCRIPT, str(root), str(tmp_path / tag), str(ROOT / "tests")], capture_output=True, text=True,
                           timeout=120)
        assert p.returncode == 0, p.stderr[-2000:]
        r = json.loads(p.stdout.strip().splitlines()[-1])
        res[tag] = (r["code"], [x.replace(str(tmp_path / tag), "<tmp>") for x in r["lines"]])
    assert res["old"][0] == res["new"][0]
    new = res["new"][1]
    i = new.index("── What to do next")
    j = i + 1
    while j < len(new) and new[j].startswith("  "):
        j += 1
    assert new[i - 1] == ""
    from agrel_public.run_profiles import MEANING
    oldl = list(res["old"][1])
    k = len(oldl) - 1 - oldl[::-1].index(MEANING)  # The closing pass sentence of the run summary was dropped
    del oldl[k]
    oldl = [x.replace(" --offline", "") for x in oldl]  # Run no longer passes --offline to its steps
    oldl = [x.replace("time budget 180 s", "time budget 225 s") for x in oldl]  # The quick budget includes the 60 s coverage share
    oldl = [x.replace(" --throughput large --out", " --throughput large --level quick --out") for x in oldl]  # Quick calibration set
    import re as _re  # The plan's time lines (measured or estimated per step, and the total) changed on purpose

    def no_times(ls):
        flat = [y for x in ls for y in x.split("\n")]
        return [x for x in flat if not x.startswith("Expected time:") and not _re.match(r"  \S+\s+(~\d+ s|unknown)\s+\(", x)]
    assert no_times(new[:i - 1] + new[j:]) == no_times(oldl)


# ------------------------------------------------------------------ A (corrected): JAX CPU details stay out; Apple/MLX stay in


def test_rtx_cards_are_named_by_architecture_in_our_own_text():
    for p in (ROOT / "src" / "agrel_public").glob("*.py"):  # the code names no card class and no card it ran on
        t = p.read_text(encoding="utf-8")
        assert "RTX series" not in t and "measured on an" not in t, p.name
    from agrel_public import capabilities as CAP
    assert CAP.KNOWN_ARCHITECTURES["8.6"] == "Ampere" and CAP.KNOWN_ARCHITECTURES["12.0"] == "Blackwell"


# ------------------------------------------------------------------ B and C: README tone and evidence
EDITION_NAMES = ("Aritheia " + "Pro", "Comm" + "unity")  # split so this file has none



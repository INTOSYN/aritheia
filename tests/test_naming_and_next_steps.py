import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

# a card model: an RTX/GTX number, an RTX series range, or a data-centre letter with two or three digits (or A and four)
RTX_MODEL = re.compile(r"\b(?:RTX|GTX)\s?(?:PRO\s)?A?\d{3,4}\b|RTX\s*\d0[/-]")
DC_MODEL = re.compile(r"\b[ABHLTV]\d{2,3}\b|\bA\d{4}\b")


def _code_and_tests():
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    return {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in files}


def test_rtx_is_never_followed_by_a_model_in_own_text():
    """The code and the tests name no card model at all: no RTX/GTX number and no data-centre model."""
    for name, t in _code_and_tests().items():
        for line in t.splitlines():
            assert not RTX_MODEL.search(line) and not DC_MODEL.search(line), (name, line.strip()[:140])


def test_display_names_and_measured_list():
    from agrel_public import capabilities as CAP, run_profiles as RPF
    for gone in ("DISPLAY_NAMES", "MEASURED_CUDA", "MEASURED"):
        assert not hasattr(RPF, gone), gone  # no measured tables: every time is an estimate
    assert not hasattr(CAP, "MEASURED_ARCHITECTURES")
    assert CAP.KNOWN_ARCHITECTURES["8.6"] == "Ampere" and CAP.KNOWN_ARCHITECTURES["12.0"] == "Blackwell"
    assert CAP.KNOWN_ARCHITECTURES["10.0"] == "Blackwell" and CAP.KNOWN_ARCHITECTURES["7.5"] == "Turing"


# ------------------------------------------------------------------ "what to do next": check line by the evidence
def _report(**kw):
    steps = [{"name": "check", "status": "NUMERICAL_ANOMALY_DETECTED", "check_failed_probes": kw.get("chk", 0),
              "check_native_anomaly": kw.get("native", False)},
             {"name": "soak", "status": "NUMERICAL_ANOMALY_DETECTED" if kw.get("hw") else "NO_ANOMALY_OBSERVED"}]
    return {"status": "NUMERICAL_ANOMALY_DETECTED", "steps": steps,
            "attribution_counts": {"hardware_type": kw.get("hw", 0), "consistent_with_confirmed_hardware": 0,
                                   "known_software_stack_issue": 0, "unexplained_or_not_attributed": 0}}


def test_check_line_agrees_with_hardware_attribution(tmp_path):
    from agrel_public.run_profiles import next_steps
    lines = next_steps(_report(chk=56, native=True, hw=161), tmp_path)
    assert any("The exact probes of check and the native probes also found anomalies on this card, consistent with the "
               "hardware conclusion above." == x for x in lines)
    assert not any("aritheia consistency" in x for x in lines)


def test_check_line_with_native_anomaly_only(tmp_path):
    from agrel_public.run_profiles import next_steps
    lines = next_steps(_report(chk=3, native=True), tmp_path)
    assert "The exact probes of check and the native probes found anomalies on this card." in lines
    assert not any("aritheia consistency" in x for x in lines)


def test_check_line_when_check_is_the_only_evidence(tmp_path):
    from agrel_public.run_profiles import next_steps
    lines = next_steps(_report(chk=5), tmp_path)
    assert any("the only evidence in this run" in x and "aritheia consistency" in x for x in lines)


def test_pass_sentence_once_at_the_end_of_a_clean_run(tmp_path):
    import test_fp4_inputs_and_run_profiles as profile_helpers
    from types import SimpleNamespace
    from agrel_public import run_profiles as RPF
    lines = []
    args = SimpleNamespace(profile="quick", device="cuda:0", out=tmp_path / "run", offline=True, config=None, telemetry=None,
                           soak_duration=None)
    assert RPF.run(args, profile_helpers._fake_main({}, tmp_path, []), lines.append) == 0
    text = "\n".join(lines)
    tail = text.split("── What to do next")[1]
    assert "No anomaly was observed" in tail and RPF.MEANING not in tail

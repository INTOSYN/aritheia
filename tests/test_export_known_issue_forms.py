"""`export` reads a failure's known issue in every form the reports use: the entry id the soak writes after attribution,
the {"entry", "detail"} record of the operator checks, a candidate, or the attribution alone."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import cli, sharing  # noqa: E402

FORMS = [("KNOWN-8", "KNOWN-8"), ({"entry": "KNOWN-8", "detail": "split-K"}, "KNOWN-8"), (None, None), ("", None),
         ({}, None), (7, None), (["KNOWN-8"], None)]


@pytest.mark.parametrize("known, expected", FORMS)
def test_soak_failures_accept_every_form(tmp_path, known, expected):
    doc = {"result": {"failures": [{"round": 3, "kind": "signed_unit", "precision_path": "bf16", "bad_values": 2,
                                    "known_issue": known}]}}
    rows = sharing._failures("soak", doc, tmp_path, False)
    assert len(rows) == 1 and rows[0]["known_issue"] == expected
    assert rows[0]["round"] == 3 and rows[0]["precision_path"] == "bf16" and rows[0]["bad_values"] == 2


@pytest.mark.parametrize("known, expected", FORMS)
def test_operator_failures_accept_every_form(tmp_path, known, expected):
    doc = {"result": {"ops": {"matmul": {"failures": [{"op": "matmul", "mode": "eager", "seed": 5, "known_issue": known,
                                                       "params": {"dtype": "bf16", "m": 2, "k": 3, "n": 4}}]}}}}
    rows = sharing._failures("ops", doc, tmp_path, False)
    assert len(rows) == 1 and rows[0]["known_issue"] == expected and rows[0]["shape"] == {"m": 2, "k": 3, "n": 4}


def test_candidate_and_attribution_are_fallbacks(tmp_path):
    rows = sharing._failures("soak", {"result": {"failures": [
        {"round": 1, "known_candidate": {"entry": "KNOWN-1", "detail": "d"}},
        {"round": 2, "attribution": {"class": "KNOWN_SOFTWARE_STACK_ISSUE", "entry": "KNOWN-8"}},
        {"round": 3, "known_issue": "KNOWN-8", "attribution": {"class": "KNOWN_SOFTWARE_STACK_ISSUE", "entry": "KNOWN-8"}},
        {"round": 4}]}}, tmp_path, False)
    assert [r["known_issue"] for r in rows] == ["KNOWN-1", "KNOWN-8", "KNOWN-8", None]
    assert rows[1]["class"] == "KNOWN_SOFTWARE_STACK_ISSUE" and rows[3]["class"] is None


def test_export_of_a_soak_folder_with_a_known_issue_failure(tmp_path, capsys):
    """A real soak folder whose report carries a failure attributed to a registered entry, alone and as a step of a run."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-m", "agrel_public", "soak", "--device", "cpu", "--rounds", "3", "--precisions", "fp32",
                        "--seed", "1", "--out", "sk"], cwd=tmp_path, capture_output=True, text=True, env=env, timeout=900)
    soak = tmp_path / "sk"
    assert (soak / "report.json").is_file(), r.stdout[-800:]
    doc = json.loads((soak / "report.json").read_text(encoding="utf-8"))
    doc["result"]["failures"] = [
        {"round": 2, "kind": "signed_unit", "precision_path": "fp32", "exec_mode": "eager", "bad_values": 1,
         "known_issue": "KNOWN-8", "attribution": {"class": "KNOWN_SOFTWARE_STACK_ISSUE", "entry": "KNOWN-8", "basis": "b"}},
        {"round": 3, "kind": "zero_sum", "precision_path": "fp32", "exec_mode": "eager", "bad_values": 4,
         "attribution": {"class": "POINTS_TO_HARDWARE", "basis": "b"}}]
    (soak / "report.json").write_text(json.dumps(doc), encoding="utf-8")
    assert cli.main(["export", str(soak)]) == 0
    text = capsys.readouterr().out
    assert "Traceback" not in text and "Incomplete:" not in text, text
    preview = json.loads((soak / "upload_preview.json").read_text(encoding="utf-8"))
    rows = preview["steps"][0]["failures"]
    assert [x["known_issue"] for x in rows] == ["KNOWN-8", None] and rows[1]["class"] == "POINTS_TO_HARDWARE"
    assert cli.main(["report", str(soak)]) == 0 and "Traceback" not in capsys.readouterr().out
    run = tmp_path / "run"
    (run / "soak").parent.mkdir()
    (soak / "upload_preview.json").unlink()
    soak.rename(run / "soak")
    (run / "run.json").write_text(json.dumps({"schema": "aritheia.run.v1", "status": "KNOWN_SOFTWARE_STACK_ISSUE",
                                              "client_version": doc.get("client_version"), "build_id": doc.get("build_id"),
                                              "steps": [{"name": "soak", "status": "KNOWN_SOFTWARE_STACK_ISSUE", "exit_code": 3}]}),
                                  encoding="utf-8")
    assert cli.main(["export", str(run)]) == 0
    assert "Incomplete:" not in capsys.readouterr().out
    step = json.loads((run / "upload_preview.json").read_text(encoding="utf-8"))["steps"][0]
    assert step["name"] == "soak" and "missing" not in step and step["failures"][0]["known_issue"] == "KNOWN-8"

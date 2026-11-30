"""`replay` on a failure record that saved no output (a runtime error: the library raised before any result existed)
says so in one line; it does not report a missing file."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import cli, exact  # noqa: E402


def _record(folder, **extra):
    folder.mkdir()
    (folder / "first_failure.json").write_text(json.dumps({"schema": "aritheia.failure.ops.v1", "generator": "aritheia-ops-v2",
                                                           "op": "narrow_roundtrip", "mode": "eager", "seed": 1, "seed_source": "sweep",
                                                           "params": {"r": 4, "c": 1, "dtype": "fp16"}, **extra}), encoding="utf-8")
    return folder


def test_a_runtime_error_record_has_nothing_to_recheck(tmp_path, capsys):
    d = _record(tmp_path / "0006-narrow_roundtrip-eager", verdict="RUNTIME_ERROR", detail="RuntimeError: Undefined type")
    with pytest.raises(ValueError, match="no saved output"):
        exact.replay_failure(d)
    assert cli.main(["replay", str(d)]) == 2
    text = capsys.readouterr().out.strip()
    assert len(text.splitlines()) == 1, text
    assert "no saved output (RuntimeError: Undefined type), so there is nothing to recheck offline" in text
    assert "0006-narrow_roundtrip-eager" in text and "FileNotFoundError" not in text and "Traceback" not in text


def test_any_record_without_its_output_file_says_so(tmp_path, capsys):
    d = _record(tmp_path / "0001-case", verdict="RESULT_ERROR", detail="at (0, 0) got 1 want 2")
    assert cli.main(["replay", str(d)]) == 2
    text = capsys.readouterr().out
    assert "this record has no saved output, so there is nothing to recheck offline" in text and "FileNotFoundError" not in text

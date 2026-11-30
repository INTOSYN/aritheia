"""TorchTPU follow-ups: the pre-check stops the rounding suite when division and square root are outside the
model; width probes on M = 1 and small shapes; software-stack wording of the fingerprint line."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from agrel_public import arith_precheck as AP, ops_runner as R  # noqa: E402
from agrel_public.backends import TorchBackend  # noqa: E402


def _one_ulp(x):
    return np.nextafter(x.astype(np.float32), np.float32(np.inf))


def test_division_and_square_root_one_ulp_off_is_platform_outside_the_model(monkeypatch):
    pytest.importorskip("scipy")
    import test_tpu_probe_sizes as tpu_helpers
    tpu_helpers.fake_functions(monkeypatch, div=lambda a, b: _one_ulp((a / b).astype(np.float32)))
    r = AP.check(tpu_helpers.FakeBackend(), "eager")
    assert r["basic_verdict"] == AP.OUTSIDE and "div" in r["why"]
    assert all("max_abs" in v for v in r["items"].values())


def test_rounding_suite_is_not_judged_when_division_and_square_root_are_outside(tmp_path, monkeypatch, capsys):
    """The TorchTPU case: the overall verdict NOT_CONCLUSIVE (an elementary function far off), division and square root
    outside the model: the rounding suite is not judged, and the terminal says so in one line."""
    monkeypatch.setattr(AP, "check", lambda backend, mode: {"verdict": AP.NOT_CONCLUSIVE, "basic_verdict": AP.OUTSIDE,
                                                            "why": "div 22/64, sqrt 23/64, log 57/64 values outside the model",
                                                            "items": {}})
    s = R.run_ops({"suite": "rounding", "ops": ["ra_correctly_rounded"], "level": "quick", "platform_probe": False},
                  TorchBackend("cpu"), tmp_path, lambda e: None)
    counts = s["ops"]["ra_correctly_rounded"]["by_mode"]["eager"]
    assert counts.get("NOT_APPLICABLE") and not counts.get("RESULT_ERROR") and not counts.get("PASS")
    from agrel_public import ops_cli
    lines = ops_cli.precheck_lines(s["arithmetic_precheck"])
    assert lines[0].startswith("Arithmetic pre-check [eager]: NOT_CONCLUSIVE (division and square root: PLATFORM_OUTSIDE_MODEL)")
    assert any("ROUNDING AND LINEAR-ALGEBRA CHECKS NOT JUDGED" in x for x in lines)
    ok = ops_cli.precheck_lines({"eager": {"verdict": AP.PREMISE_HOLDS, "basic_verdict": AP.PREMISE_HOLDS, "why": ""}})
    assert ok == ["Arithmetic pre-check [eager]: PREMISE_HOLDS (division and square root: PREMISE_HOLDS)"]


def test_width_probes_include_vector_matrix_and_small_shapes():
    import torch
    from agrel_public import random_probes as rp
    dims = {(m, k, n) for _, m, k, n in rp.SMALL_ACC_SHAPES}
    assert (1, 655, 5) in dims and any(m == 1 and n == 1 for m, _, n in dims) and any(m <= 3 and n <= 3 for m, _, n in dims)
    r = rp.measure_path(None, torch, "cpu", "bf16")
    names = {x["shape"] for x in r["accumulation_by_shape"]}
    assert "M1 K655 N5" in names and r["accumulation_bits"] >= 24

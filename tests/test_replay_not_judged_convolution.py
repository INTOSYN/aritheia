"""`replay` keeps a convolution record not judged when the run did not judge it (the library selects the algorithm):
it repeats the two tests that hold for every algorithm on the saved output, and only a non-finite output or a deviation
above the largest absolute mass makes it a result error. Records the run called result errors stay result errors."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import cli, ops_catalog as oc, ops_runner as orun  # noqa: E402

PARAMS = {"c": 32, "conv_alg": "library_default", "d": 1, "dtype": "fp32", "h": 17, "k": 3, "lhs_d": 1, "n": 2, "o": 4,
          "pad": 0, "s": 1, "w": 17}
OP = next(o for o in oc.catalog() if o.name == "conv2d")
SEED = orun.case_seed(OP.name, PARAMS, "sweep")
CASE = OP.make(PARAMS, np.random.RandomState(SEED))
EXACT = np.asarray(CASE.expected[0], np.float64)
NOT_JUDGED = "Not judged: the library selects the convolution algorithm on this path (PyTorch backend Cudnn)."


def _meta(verdict, op="conv2d", detail=NOT_JUDGED):
    return {"schema": "aritheia.failure.ops.v1", "generator": orun.GENERATOR, "op": op, "mode": "eager", "params": PARAMS,
            "seed": SEED, "seed_source": "sweep", "verdict": verdict, "detail": detail,
            "backend": {"backend": "torch", "device": "cuda:0"}}


def _rounded(scale=3e-5):
    rng = np.random.RandomState(7)
    return (EXACT + scale * rng.uniform(-1, 1, EXACT.shape)).astype(np.float32)


def test_a_record_the_run_did_not_judge_stays_not_judged():
    r = orun.replay_ops(_meta(orun.PRECONDITION), {"out0": _rounded()})
    assert r["verdict"] == orun.PRECONDITION == "PRECONDITION_NOT_MET" and r["arithmetic_verdict"] == "NOT_ASSESSED"
    assert r["detail"].startswith(NOT_JUDGED) and "Rechecked offline" in r["detail"] and "absolute mass" in r["detail"]


def test_the_zero_information_and_non_finite_tests_still_make_a_result_error():
    mass = orun._absolute_mass(PARAMS, CASE)
    assert mass > 1
    far = EXACT.astype(np.float32).copy()
    far.flat[0] += 2.0 * mass                                    # larger than the largest absolute mass: no information
    r = orun.replay_ops(_meta(orun.PRECONDITION), {"out0": far})
    assert r["verdict"] == orun.RESULT_ERROR and r["arithmetic_verdict"] == "FAIL_NUMERICAL"
    nan = EXACT.astype(np.float32).copy()
    nan.flat[3] = np.nan
    r = orun.replay_ops(_meta(orun.PRECONDITION), {"out0": nan})
    assert r["verdict"] == orun.RESULT_ERROR and r["arithmetic_verdict"] == "FAIL_NUMERICAL"
    inside = EXACT.astype(np.float32).copy()
    inside.flat[0] += 0.5 * mass                                 # inside the mass: the run's classification is kept
    assert orun.replay_ops(_meta(orun.PRECONDITION), {"out0": inside})["verdict"] == orun.PRECONDITION


def test_a_record_the_run_called_a_result_error_stays_one():
    r = orun.replay_ops(_meta(orun.RESULT_ERROR, detail="at (0, 0, 0, 0) got 1 want 2"), {"out0": _rounded()})
    assert r["verdict"] == orun.RESULT_ERROR and r["arithmetic_verdict"] == "FAIL_NUMERICAL"
    exact = orun.replay_ops(_meta(orun.PRECONDITION), {"out0": EXACT.astype(np.float32)})
    assert exact["verdict"] == orun.PASS and exact["arithmetic_verdict"] == "PASS_OBSERVED"


def test_only_convolutions_are_kept_not_judged():
    params = {"batch": 1, "m": 3, "k": 5, "n": 4, "layout_a": "contiguous", "layout_b": "contiguous", "op": "mm", "dtype": "fp32"}
    op = next(o for o in oc.catalog() if o.name == "matmul")
    seed = orun.case_seed(op.name, params, "sweep")
    case = op.make(params, np.random.RandomState(seed))
    out = np.asarray(case.expected[0], np.float32) + np.float32(0.25)
    meta = dict(_meta(orun.PRECONDITION, op="matmul"), params=params, seed=seed)
    r = orun.replay_ops(meta, {"out0": out})
    assert r["verdict"] == orun.RESULT_ERROR and r["arithmetic_verdict"] == "FAIL_NUMERICAL"   # a matrix product is always judged


@pytest.mark.parametrize("verdict, code", [("PRECONDITION_NOT_MET", 0), ("RESULT_ERROR", 1)])
def test_the_command_exits_by_the_kept_classification(tmp_path, capsys, verdict, code):
    d = tmp_path / "0002-conv2d-eager"
    d.mkdir()
    (d / "first_failure.json").write_text(json.dumps(_meta(verdict)), encoding="utf-8")
    np.savez_compressed(d / "first_failure.npz", out0=_rounded())
    assert cli.main(["replay", str(d)]) == code
    shown = json.loads(capsys.readouterr().out)
    assert shown["verdict"] == verdict and shown["arithmetic_verdict"] == ("NOT_ASSESSED" if code == 0 else "FAIL_NUMERICAL")

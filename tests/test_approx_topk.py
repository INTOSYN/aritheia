"""Approximate top-k: the criterion (no unique answer), stand-ins that break it, and the JAX operator end to end."""
import dataclasses
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import ops_catalog as oc  # noqa: E402


def _case(**over):
    p = {"rows": 16, "cols": 1024, "k": 16, "op": "max", "axis": 1, "recall": 0.95, "aggregate": True, "dtype": "fp32", **over}
    return p, oc.make_approx_topk(p, np.random.RandomState(3))


def _right(p, case):
    """Values and indices an exact implementation returns, in the operator's layout."""
    x = case.inputs[0] if p["axis"] == 1 else case.inputs[0].T
    idx = case.expected[0]
    vals = np.take_along_axis(x, idx, axis=1)
    return (vals, idx) if p["axis"] == 1 else (vals.T, idx.T)


def _verdict(case, vals, idx):
    return case.checker([vals, idx], "narrow")[0]


def test_values_are_distinct_and_exact_in_bfloat16():
    ml = pytest.importorskip("ml_dtypes")
    v = oc.distinct_bf16(4097)
    assert len(set(v.tolist())) == 4097 and np.array_equal(v.astype(ml.bfloat16).astype(np.float64), v)


@pytest.mark.parametrize("over", [{}, {"op": "min"}, {"axis": 0, "rows": 1024, "cols": 16}, {"aggregate": False}])
def test_the_exact_answer_passes(over):
    p, c = _case(**over)
    assert _verdict(c, *_right(p, c)) == "PASS"


def test_a_wrong_index_a_wrong_value_a_repeat_disorder_and_nan_are_result_errors():
    p, c = _case()
    vals, idx = _right(p, c)
    bad = idx.copy(); bad[0, 0] = (bad[0, 0] + 1) % 1024                     # the value no longer matches its index
    assert _verdict(c, vals, bad) == "RESULT_ERROR"
    v2 = vals.copy(); v2[3, 2] += 1                                         # a value the input does not hold there
    assert _verdict(c, v2, idx) == "RESULT_ERROR"
    rep_i, rep_v = idx.copy(), vals.copy(); rep_i[1, 1], rep_v[1, 1] = rep_i[1, 0], rep_v[1, 0]   # one element twice
    assert _verdict(c, rep_v, rep_i) == "RESULT_ERROR"
    assert _verdict(c, vals[:, ::-1], idx[:, ::-1]) == "RESULT_ERROR"         # aggregated results out of order
    v3 = vals.copy(); v3[0, 0] = np.nan
    assert _verdict(c, v3, idx) == "RESULT_ERROR"
    assert _verdict(c, vals[:, :8], idx[:, :8]) == "RESULT_ERROR"             # fewer than k results
    assert _verdict(c, vals, idx + 2048) == "RESULT_ERROR"                     # indices outside the searched range


def test_recall_is_judged_on_enough_results_only():
    def wrong_half(p, c):
        """Half of every vector's results are other elements, with their own correct values: consistent, low recall."""
        x = c.inputs[0]
        vals, idx = _right(p, c)
        order = np.argsort(-x, axis=1)
        idx = idx.copy()
        idx[:, p["k"] // 2:] = order[:, -(p["k"] - p["k"] // 2):]            # the smallest elements instead
        vals = np.take_along_axis(x, idx, axis=1)
        o = np.argsort(-vals, axis=1)
        return np.take_along_axis(vals, o, axis=1), np.take_along_axis(idx, o, axis=1)
    p, c = _case()                                                            # 16 x 16 = 256 results: judged
    assert _verdict(c, *wrong_half(p, c)) == "RESULT_ERROR"
    p, c = _case(rows=1, k=8)                                                 # 8 results: recall not judged
    assert _verdict(c, *wrong_half(p, c)) == "PASS"
    p, c = _case(recall=0.5)                                                  # recall 0.5 against a target of 0.5
    assert _verdict(c, *wrong_half(p, c)) == "PASS"


def test_unused_slots_only_without_aggregation():
    p, c = _case(aggregate=False)
    vals, idx = _right(p, c)
    pad_v = np.concatenate([vals, np.full((16, 4), -np.inf)], axis=1)
    pad_i = np.concatenate([idx, np.full((16, 4), -1)], axis=1)
    assert _verdict(c, pad_v.astype(np.float32), pad_i) == "PASS"
    p2, c2 = _case(aggregate=True)
    v2, i2 = _right(p2, c2)
    v2, i2 = v2.copy(), i2.copy()
    v2[:, -1], i2[:, -1] = -np.inf, -1
    assert _verdict(c2, v2, i2) == "RESULT_ERROR"


def test_jax_runs_it_and_a_stand_in_with_wrong_indices_is_a_result_error(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    from agrel_public import ops_runner as R
    from agrel_public.backends import JaxBackend
    job = {"ops": ["approx_topk"], "shape_mode": "sweep", "level": "quick", "platform_probe": False, "shrink": False,
           "attribution": False}
    s = R.run_ops(job, JaxBackend("cpu"), tmp_path / "ok", lambda e: None)
    counts = {k: v for c in s["ops"]["approx_topk"]["by_mode"].values() for k, v in c.items()}
    assert counts.get("PASS") and not counts.get("RESULT_ERROR") and not counts.get("RUNTIME_ERROR"), counts

    def shifted(p, ctx):  # returns the right values with every index moved by one
        f = oc.jax_approx_topk(p, ctx)
        n = p["cols"] if p["axis"] == 1 else p["rows"]
        return lambda x: (lambda v, i: (v, (i + 1) % n))(*f(x))
    real = oc.catalog
    monkeypatch.setattr(oc, "catalog", lambda: [dataclasses.replace(o, jax=shifted) if o.name == "approx_topk" else o
                                                for o in real()])
    s = R.run_ops(job, JaxBackend("cpu"), tmp_path / "bad", lambda e: None)
    counts = {k: v for c in s["ops"]["approx_topk"]["by_mode"].values() for k, v in c.items()}
    assert counts.get("RESULT_ERROR") and s["status"] == "NUMERICAL_ANOMALY_DETECTED", counts


def test_pytorch_and_mlx_say_why_it_does_not_apply(tmp_path):
    from agrel_public import mlx_ops, ops_runner as R
    from agrel_public.backends import TorchBackend
    s = R.run_ops({"ops": ["approx_topk"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"), tmp_path, lambda e: None)
    e = s["ops"]["approx_topk"]
    assert "approximate top-k" in str(e["not_applicable"]) and not any(c.get("RESULT_ERROR") for c in e["by_mode"].values())
    assert "approximate top-k" in mlx_ops.mlx_approx_topk({}, None)

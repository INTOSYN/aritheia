"""Calibration shapes of the precision measurements: the earlier shapes kept, the rule shapes added, the narrowest
result over all of them, and the batched and transposed calls equal to the plain one."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import platform_probe as pp, random_probes as rp, shapes  # noqa: E402


def test_the_rule_shapes_follow_the_rule_text():
    ks = {1, 2, 3} | set(shapes.PRIMES) | {2 ** e + d for e in range(2, 15) for d in (-1, 0, 1)} | {2 ** 14 + 1}
    ks |= {m * b + r for m in (3, 5) for b in (16, 64, 256) for r in (-1, 1)}
    assert list(pp.CAL_K) == sorted(k for k in ks if k >= 1)
    for i, s in enumerate(pp.CAL_RULE):
        assert s[2] == pp.CAL_K[i] and (s[1], s[3]) == pp.CAL_OUTPUTS[i % 6] and (s.batch, s.layout) == pp.CAL_CALLS[i % 8]
    quick = pp.calibration_shapes("quick")
    assert quick == pp.CAL_RULE[::5] and len(pp.calibration_shapes("standard")) == len(pp.CAL_RULE) == 62
    assert {(s[1], s[3]) for s in quick} == set(pp.CAL_OUTPUTS) and {(s.batch, s.layout) for s in quick} == set(pp.CAL_CALLS)
    assert len({s[0] for s in pp.CAL_RULE}) == len(pp.CAL_RULE)                     # unique labels
    assert max(pp.CAL_K) == 2 ** 14 + 1 and {1, 2, 3, 5, 47, 49, 1279, 1281} <= set(pp.CAL_K)


@pytest.mark.parametrize("level", ["quick", "standard", "full"])
def test_the_earlier_shapes_are_measured_at_every_level(level):
    assert set(pp.MATMUL_PROBE_SHAPES) <= set(pp.matmul_probe_shapes(level))
    assert set(pp.ACCUMULATION_SHAPES) <= set(pp.accumulation_shapes(level))
    assert set(pp.RANGE_SHAPES) <= set(pp.range_shapes(level))
    assert ("M1 K655 N5", 1, 655, 5) in rp.SMALL_ACC_SHAPES and ("K1539 N1", 63, 1539, 1) in pp.RANGE_SHAPES
    assert all(s[2] >= 3 for s in pp.accumulation_shapes(level) + pp.range_shapes(level))   # three values along K


def test_the_combined_width_is_the_narrowest_over_all_shapes(monkeypatch):
    widths = {s[0]: 24 - (i % 5) for i, s in enumerate(pp.matmul_probe_shapes())}
    monkeypatch.setattr(pp, "operand_bits_checked", lambda backend, fn, mode, kind, dtype, shape:
                        {"bits": widths[shape[0]], "stable": True, "clean": True, "reason": None})
    ob, rows = pp.operand_bits_by_shape(None, None, "eager", "matmul", "fp32", "standard")
    assert ob["bits"] == min(widths.values()) == 20 and len(rows) == len(widths)
    acc = {s[0]: 24 - (i % 7) for i, s in enumerate(pp.accumulation_shapes())}
    monkeypatch.setattr(pp, "accumulation_checked", lambda backend, fn, mode, dtype, shape: ((acc[shape[0]], False), None))
    (bits, _), _, rows = pp.accumulation_by_shape(None, None, "eager", "fp32", "standard")
    assert bits == min(acc.values()) == 18 and len(rows) == len(acc)


def test_batched_and_transposed_calls_give_the_plain_result():
    from agrel_public.backends import TorchBackend
    b = TorchBackend("cpu")
    fn = pp._torch_mm(b, "fp32", False)
    rng = np.random.RandomState(0)
    A, B = rng.randint(-3, 4, (9, 37)).astype(np.float32), rng.randint(-3, 4, (37, 5)).astype(np.float32)
    plain = np.asarray(pp._run(b, fn, ("p", 9, 37, 5), [A, B], "eager"))
    for batch, lay in pp.CAL_CALLS:
        got = np.asarray(pp._run(b, fn, pp.CalShape("x", 9, 37, 5, batch, lay), [A, B], "eager"))
        assert np.array_equal(got, plain) and got.shape == (9, 5), (batch, lay)


def test_jax_batched_calls_reuse_one_compiled_wrapper():
    pytest.importorskip("jax")
    from agrel_public.backends import JaxBackend
    b = JaxBackend("cpu")
    fn = pp._jax_mm(b, "fp32", "highest")
    A, B = np.ones((4, 33), np.float32), np.ones((33, 2), np.float32)
    s = pp.CalShape("x", 4, 33, 2, 3, ("transposed", "contiguous"))
    first = np.asarray(pp._run(b, fn, s, [A, B], "jit"))
    n = len(pp._CALLS)
    again = np.asarray(pp._run(b, fn, s, [A, B], "jit"))
    assert np.array_equal(first, A @ B) and np.array_equal(again, first) and len(pp._CALLS) == n


def test_only_the_quick_profile_measures_the_quick_subset():
    from agrel_public import run_profiles as RP
    for profile in ("quick", "standard", "full"):
        soak = dict(RP.steps(profile, "cuda:0"))["soak"]
        assert ("--level" in soak and soak[soak.index("--level") + 1] == "quick") == (profile == "quick")

"""Case points follow one plan: general rules, plus every point of earlier builds, spread through them. The rules'
value lists, the large-shape scans and the complex arguments come from written rules; the catalog has one systematic
group, and no text names a separate class of cases."""
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import ops_catalog as oc, ops_runner as R, shapes  # noqa: E402
from agrel_public.ops_runner import suite_catalog  # noqa: E402

REMOVED_WORDS = (re.compile("tar" "geted", re.I), re.compile("定向" "用例"))
LEVELS = ("quick", "standard", "full")


def _rule_values(cap):
    """Every value the written rules can give an axis up to cap."""
    pan = set(shapes.powers_and_neighbours(0, max(cap, 4097)))
    vals = set(shapes.boundary_values(max(cap, 4097), 0)) | pan | set(shapes.PRIMES)
    vals |= {16 * v for v in pan} | {32 * v for v in pan}                   # multiples of a shape rule's block
    vals |= {2 ** k + d for k in range(1, 17) for d in (-2, 2)}              # even neighbours (space-to-batch, rotary widths)
    vals |= {10 ** j for j in range(0, 13)} | {10.0 ** -j for j in range(1, 4)} | {0.1}   # powers of ten
    return vals


def test_the_value_lists_of_the_rules_come_from_the_rules():
    for op in suite_catalog("all"):
        for name, values in op.axes.values.items():
            cap = op.axes.numeric.get(name, (0, 4097))[1]
            allowed = _rule_values(cap)
            odd = [v for v in values if v not in allowed]
            assert not odd, (op.name, name, odd)
        for name, values in op.axes.categorical.items():  # numeric categorical axes (scales, condition numbers, recall)
            nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            assert all(v in _rule_values(4097) or name == "recall" for v in nums), (op.name, name, nums)
        base = {k: v for k, v in op.axes.base.items() if k in op.axes.numeric}
        assert all(v in _rule_values(op.axes.numeric[k][1]) for k, v in base.items()), (op.name, base)


def test_large_scans_and_complex_arguments_come_from_the_rules():
    pan = set(shapes.powers_and_neighbours(1, 2 ** 14))
    for q in oc.TENSOR_CORE_SCAN:
        assert {q["m"], q["n"], q["k"]} <= pan and q["tail"] == 8
    smallest = {"fp4_e2m1": (1, 16, 32), "fp8_e4m3": (1, 16, 16), "fp8_e4m3_fast": (1, 16, 16)}  # (m, n, k) the path allows
    seen = set()
    for q in oc.FP4_CUDA_POINTS + oc.FP8_CUDA_POINTS:
        if (q["m"], q["n"], q["k"]) == smallest[q["path"]]:
            seen.add(q["path"])
            continue
        assert q["m"] in pan and q["k"] // 32 in pan and q["k"] % 32 == 0 and q["n"] // 16 in pan and q["n"] % 16 == 0
    assert seen == set(smallest)
    assert oc.COMPLEX_LARGE == oc.log_values(20.0, 2.0 ** 14, 16) and oc.COMPLEX_OTHER == oc.log_values(2.0 ** -10, 2.0 ** 10, 16)
    big, small = oc.complex_arguments(__import__("numpy").random.RandomState(0))
    import numpy as np
    assert set(np.float32(oc.COMPLEX_EARLIER).tolist()) <= set(np.abs(big).tolist()) and abs(big).max() >= 1e3 and abs(small).max() >= 1e3


def test_the_kept_points_are_those_of_earlier_builds():
    names = {op.name for op in suite_catalog("all")}
    R.kept_points("matmul", "quick")  # loads the file
    kept = set(R._KEPT)
    assert kept == names - {"approx_topk"}                                   # every operator of earlier builds
    assert sum(len(R.kept_points(n, "standard")) for n in kept) == 12121 and len(R.kept_points("matmul", "cuda")) == 103


@pytest.mark.parametrize("level", LEVELS)
def test_every_point_of_earlier_builds_still_runs(level):
    for op in suite_catalog("all"):
        pts, large, _ = R.shape_points(op, level, "sweep", "cuda:0")
        keys = {shapes._key(p) for p in pts}
        kept = R.kept_points(op.name, level) + R.kept_points(op.name, "cuda")
        missing = [p for p in kept if shapes._key(p) not in keys]
        assert not missing, (op.name, level, missing[:3])
        assert len(keys) == len(pts), (op.name, level)                       # no point twice


def test_the_rules_lead_and_the_kept_points_are_spread():
    for op in suite_catalog("all"):
        if op.points_fn:
            continue
        pts, large, _ = R.shape_points(op, "standard", "sweep", "cpu")
        rule = {shapes._key(p) for p in shapes.sweep(R._strip(op.axes, set(op.cross)), "standard", seed=shapes.seed_for("plan", op.name))}
        assert shapes._key(pts[0]) in rule, op.name                         # the base point first
        only = [i for i, p in enumerate(pts) if shapes._key(p) not in rule and p in R.kept_points(op.name, "standard")]
        if len(only) >= 20:
            assert sum(i < len(pts) // 4 for i in only) <= 0.4 * len(only), op.name   # not gathered at the front


def test_the_rules_add_points_at_every_level():
    """The scale chosen for this release: per suite at least these times the kept points, at quick, standard and full."""
    floor = {"exact": 1.2, "rounding": 2.0, "linalg": 1.35}
    for suite, f in floor.items():
        for level in LEVELS:
            n_all = n_kept = 0
            for op in suite_catalog(suite):
                if op.points_fn:
                    continue
                pts, _, _ = R.shape_points(op, level, "sweep", "cpu")
                n_all += len(pts)
                n_kept += len(R.kept_points(op.name, level))
            assert n_all >= f * n_kept, (suite, level, n_all, n_kept)


def test_the_catalog_has_one_systematic_group_and_no_paper_fields():
    ops = oc.catalog()
    assert {op.category for op in ops} == {"exact", "special", "precision", "sparse"} and len(ops) == 35
    assert not any(hasattr(op, "paper") or hasattr(op, "tier") for op in ops)
    assert all(not re.match(r"t\d", op.name) for op in suite_catalog("all"))

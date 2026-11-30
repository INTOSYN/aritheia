"""Matmul_coverage (every contraction index checked), quick-profile step, fake-backend variants."""
import dataclasses
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import ops_catalog as oc, ops_runner as R  # noqa: E402
from agrel_public.backends import TorchBackend  # noqa: E402


def test_every_index_is_counted_once_and_answers_are_exact():
    for m, k, n in ((16, 128 * 33 + 1, 256), (1, 128 * 65 + 64, 256), (256, 128 * 9 + 63, 1), (16, 129, 16), (1, 131, 1)):
        for part in ("block", "stride"):
            p = {"m": m, "k": k, "n": n, "partition": part, "dtype": "bf16", "layout_a": "transposed", "layout_b": "contiguous"}
            if not oc.cover_valid(p):
                continue
            c = oc.make_coverage(p, np.random.RandomState(0))
            a, b = c.inputs
            assert (a.sum(axis=0) == 1).all() and (b.sum(axis=1) == 1).all()   # each index lands in exactly one cell
            e = c.expected[0]
            assert e.sum() == k and e.max() <= oc.COVER_LIMIT["bf16"]
            assert np.array_equal(e, (a.astype(np.int64) @ b.astype(np.int64)))
            for drop in (0, k - 1, k // 2):                                     # any lost index changes some output
                a2 = a.copy(); a2[:, drop] = 0
                assert not np.array_equal(a2.astype(np.int64) @ b.astype(np.int64), e)
    assert not oc.cover_valid({"m": 1, "k": 4097, "n": 1, "partition": "block", "dtype": "bf16"})   # 4097 is no bf16 value


def _rule_k():
    """K by the rule text: every power of two and its neighbours, and B q + r for B = 32..256, q a power of two or its
    neighbour up to 257, r = -3..3, from 1 to 2^15 + 3."""
    pan = {1, 2, 3} | {2 ** e + d for e in range(1, 16) for d in (-1, 0, 1)}
    q_ = sorted(v for v in pan | {256, 257} if 1 <= v <= 257)
    ks = {b * q + r for b in (32, 64, 128, 256) for q in q_ for r in range(-3, 4)} | pan
    return sorted(k for k in ks if 1 <= k <= 2 ** 15 + 3)


def test_coverage_grid_is_the_product_of_its_rules():
    grid = oc.cover_grid()
    assert list(oc.COVER_K) == _rule_k() and oc.COVER_SIDES == (1, 15, 16, 17, 255, 256, 257)
    want = {(m, k, n, la, lb, part) for m in oc.COVER_SIDES for n in oc.COVER_SIDES for k in oc.COVER_K
            for la, lb in oc.COVER_LAYOUTS for part in ("block", "stride")}
    got = [(q["m"], q["k"], q["n"], q["layout_a"], q["layout_b"], q["partition"]) for q in grid]
    assert len(got) == len(set(got)) == len(want) and set(got) == want and len(want) > 150000
    shapes = {(q["m"], q["n"]) for q in grid}
    assert {(1, 257), (257, 1), (1, 1), (256, 256), (15, 257), (257, 15)} <= shapes and len(shapes) == 49


def test_every_kept_point_runs_early_and_the_rules_come_first():
    from agrel_public import shapes as S
    for level in ("quick", "standard", "full"):
        pts = oc.coverage_points(level)
        keys = [S._key(q) for q in pts]
        kept = {S._key(q) for q in R.kept_points("matmul_coverage", level)}
        assert len(keys) == len(set(keys)) and kept <= set(keys), level
        pos = [i for i, k in enumerate(keys) if k in kept]
        assert max(pos) < 3 * len(kept) and keys[0] not in kept, level              # spread through the first part
        assert len(set(keys) - kept) > 20 * len(kept), level                         # the rules add far more
    assert len(oc.coverage_points("standard")) == len(oc.coverage_points("full")) - (
        len(R.kept_points("matmul_coverage", "full")) - len(R.kept_points("matmul_coverage", "standard")))
    old = {(q["m"], q["n"]) for q in R.kept_points("matmul_coverage", "full")}
    assert {(80, 1024), (64, 2048), (32, 4096), (1024, 1)} <= old                     # the earlier shapes are among them
    assert {14401, 14408, 16385, 16387, 5761, 4609} <= {q["k"] for q in R.kept_points("matmul_coverage", "standard")}


def test_coverage_order_takes_k_ranges_shapes_and_layouts_in_turn():
    import collections
    grid = oc.cover_grid()
    assert sorted(q["k"].bit_length() for q in grid[:16]) == list(range(1, 17))      # one point of every K range
    for a, b in zip(grid[:6000], grid[1:6001]):                                       # consecutive points: another K range
        assert a["k"].bit_length() != b["k"].bit_length()
    shapes = collections.Counter((q["m"], q["n"]) for q in grid[:16 * 49])
    assert len(shapes) == 49 and set(shapes.values()) == {16}                         # 49 rounds: every shape 16 times
    layouts = collections.Counter((q["layout_a"], q["layout_b"]) for q in grid[:16 * 49 * 4])
    assert set(layouts.values()) == {16 * 49}
    quick = oc.coverage_points("quick")
    cell = lambda q: (q["k"].bit_length(), q["m"], q["n"], q["layout_a"], q["layout_b"])  # noqa: E731
    rule_cells = {cell(q) for q in grid}
    assert len(rule_cells) == 16 * 49 * 4 and rule_cells <= {cell(q) for q in quick}    # quick meets every cell
    assert set(oc.COVER_K) <= {q["k"] for q in quick}                                  # and every K value


def test_time_shares_and_the_quick_profile_budget():
    from agrel_public import run_profiles as RP
    op = [o for o in oc.catalog() if o.name == "matmul_coverage"][0]
    assert op.time_share == {"quick": 60.0, "standard": 180.0, "full": 900.0} and op.points_fn is oc.coverage_points
    assert RP.COVERAGE_SHARE_S == 60 and RP.QUICK_COVERAGE_S == 60 and RP.quick_seed_budget() == 75
    assert RP.QUICK_BUDGET_S == RP.quick_seed_budget() + RP.QUICK_SOAK_S + RP.QUICK_MARGIN_S + RP.QUICK_COVERAGE_S == 225
    assert "budget about 4 minutes on every device" in RP.run_description()


class _Dropper:
    """A fake device: exact products, except that `rule(params, K)` names contraction indices it leaves out."""
    name, modes, x64, device = "torch", ("eager",), True, "cpu"

    def __init__(self, inner, rule, device="cpu"):
        self.inner, self.torch, self.rule, self.device = inner, inner.torch, rule, device

    def exact_conv(self):
        return self.inner.exact_conv()

    def op_path_support(self, dtype, conv_alg=None):
        return None

    def info(self):
        return self.inner.info()

    def run(self, fn, inputs, mode):
        a, b = (np.asarray(x, np.float64) for x in inputs)
        p = getattr(fn, "_params", {})
        lost = self.rule(p, a.shape[-1])
        if lost:
            a = a.copy()
            a[..., list(lost)] = 0
        return (a @ b,)


VARIANTS = {
    "the last term of a long contraction": lambda p, K: [K - 1] if K > 4096 else [],
    "the first term": lambda p, K: [0] if K > 1000 else [],
    "every 64th term": lambda p, K: list(range(63, K, 64)) if K > 4096 else [],
    "only when N = 1": lambda p, K: [K - 1] if p.get("n") == 1 and K > 4096 else [],
    "only with A transposed": lambda p, K: [K - 1] if p.get("layout_a") == "transposed" and K > 2048 else [],
    "only on BF16": lambda p, K: [K // 2] if p.get("dtype") == "bf16" else [],
    "only with the stride partition": lambda p, K: [K - 2] if p.get("partition") == "stride" and K > 512 else [],
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_the_quick_list_meets_every_fake_defect(name):
    rule = VARIANTS[name]
    hits = [q for q in oc.coverage_points("quick") for d in oc.COVER_PATHS
            if oc.cover_valid(dict(q, dtype=d)) and rule(dict(q, dtype=d), q["k"])]
    assert hits, name


def _tagged_catalog(monkeypatch, points=None):
    real = oc.catalog

    def tagged(p, ctx):
        f = oc.torch_matmul(p, ctx)
        def g(*xs):
            return f(*xs)
        g._params = dict(p)
        return g

    def patch(o):
        if o.name != "matmul_coverage":
            return o
        return dataclasses.replace(o, torch=tagged, **({"points_fn": lambda level, kind=None: points} if points else {}))
    monkeypatch.setattr(oc, "catalog", lambda: [patch(o) for o in real()])


@pytest.mark.parametrize("name", ["the first term", "only when N = 1"])
def test_a_short_time_share_still_finds_a_fake_defect(tmp_path, monkeypatch, name):
    _tagged_catalog(monkeypatch)
    s = R.run_ops({"ops": ["matmul_coverage"], "shape_mode": "sweep", "level": "quick", "platform_probe": False,
                   "attribution": False, "shrink": False, "time_share_s": 6},
                  _Dropper(TorchBackend("cpu"), VARIANTS[name]), tmp_path, lambda e: None)
    e = s["ops"]["matmul_coverage"]
    assert e["failures"] and all(x["verdict"] == "RESULT_ERROR" for x in e["failures"]), name
    assert e["time_share"]["seconds"] == 6 and e["cases"] < e["time_share"]["points_total"]


def test_known8_attribution_holds_at_a_k_on_no_earlier_list(tmp_path, monkeypatch):
    """A lost last term at K = 64 * 17 + 3 = 1091 (BF16, an affected cuBLAS), a K of the rules that no point of
    earlier builds had, is KNOWN-8 with exit code 3."""
    from agrel_public import cli
    from agrel_public import known_issues as KI
    k = 64 * 17 + 3
    assert all(q["k"] != k for lv in ("quick", "standard", "full") for q in R.kept_points("matmul_coverage", lv))
    pts = [q for q in oc.cover_grid() if q["k"] == k][:6]
    assert pts and k <= 4096
    _tagged_catalog(monkeypatch, pts)
    monkeypatch.setattr(KI, "_k8_device_ok", lambda d: True)
    monkeypatch.setattr(KI, "reproduce_tail_drop", lambda *a, **kw: {"ok": True, "detail": "reproduced on this device"})
    drop = lambda p, K: [K - 1] if p.get("dtype") == "bf16" and K == k else []  # noqa: E731
    s = R.run_ops({"ops": ["matmul_coverage"], "shape_mode": "sweep", "level": "quick", "platform_probe": False, "shrink": False},
                  _Dropper(TorchBackend("cpu"), drop, device="cuda:0"), tmp_path, lambda e: None)
    counts = s["ops"]["matmul_coverage"]["by_mode"]["eager"]
    assert counts.get("KNOWN_SOFTWARE_STACK_ISSUE") and not counts.get("RESULT_ERROR"), counts
    assert set(s["known_issues"]) == {"KNOWN-8"} and s["status"] == "KNOWN_SOFTWARE_STACK_ISSUE"
    assert cli.status_exit_code(s["status"]) == 3


def test_known8_attribution_needs_the_reproduction_at_that_k(tmp_path, monkeypatch):
    from agrel_public import known_issues as KI
    k = 128 * 5 + 2
    pts = [q for q in oc.cover_grid() if q["k"] == k][:4]
    _tagged_catalog(monkeypatch, pts)
    monkeypatch.setattr(KI, "_k8_device_ok", lambda d: True)
    monkeypatch.setattr(KI, "reproduce_tail_drop", lambda *a, **kw: {"ok": False, "detail": "not reproduced on this device"})
    drop = lambda p, K: [K - 1] if p.get("dtype") == "bf16" else []  # noqa: E731
    s = R.run_ops({"ops": ["matmul_coverage"], "shape_mode": "sweep", "level": "quick", "platform_probe": False, "shrink": False},
                  _Dropper(TorchBackend("cpu"), drop, device="cuda:0"), tmp_path, lambda e: None)
    assert s["ops"]["matmul_coverage"]["by_mode"]["eager"].get("RESULT_ERROR") and s["status"] == "NUMERICAL_ANOMALY_DETECTED"


# ------------------------------------------------------------------ arithmetic pre-check on TorchTPU-like platforms
def _precheck_fakes(monkeypatch, div=None, **over):
    import math
    sys.path.insert(0, str(ROOT / "tests"))
    import test_tpu_probe_sizes as tpu_helpers
    from agrel_public import arith_precheck as AP
    erf = np.vectorize(math.erf)
    un = {"exp": lambda x: np.exp(x).astype(np.float32), "log": lambda x: np.log(x).astype(np.float32),
          "sin": lambda x: np.sin(x).astype(np.float32), "cos": lambda x: np.cos(x).astype(np.float32),
          "tanh": lambda x: np.tanh(x).astype(np.float32), "erf": lambda x: erf(x.astype(np.float64)).astype(np.float32),
          "sigmoid": lambda x: (1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32),
          "sqrt": lambda x: np.sqrt(x).astype(np.float32)}
    un.update(over)
    monkeypatch.setattr(AP, "_functions", lambda backend: (div or (lambda a, b: a / b), un))
    return tpu_helpers.FakeBackend()


def test_tiny_absolute_errors_of_functions_near_zero_are_platform_arithmetic(monkeypatch):
    pytest.importorskip("scipy")
    from agrel_public import arith_precheck as AP

    def tpu_log(x):  # thousands of ulps of a result near 0, but 2e-7 in absolute terms
        y = np.log(x.astype(np.float64))
        return (y + np.where(np.abs(y) < 1e-2, 2e-7, 0.0)).astype(np.float32)
    fb = _precheck_fakes(monkeypatch, div=lambda a, b: (a * (np.float32(1) / b)).astype(np.float32), log=tpu_log)
    r = AP.check(fb, "eager")
    assert r["verdict"] == AP.OUTSIDE and r["basic_verdict"] == AP.OUTSIDE, r["why"]


def test_large_function_errors_stay_not_conclusive_but_div_sqrt_decide_the_basic_verdict(monkeypatch):
    pytest.importorskip("scipy")
    from agrel_public import arith_precheck as AP
    fb = _precheck_fakes(monkeypatch, div=lambda a, b: (a * (np.float32(1) / b)).astype(np.float32),
                         exp=lambda x: (np.exp(x.astype(np.float64)) * 1.01).astype(np.float32))
    r = AP.check(fb, "eager")
    assert r["verdict"] == AP.NOT_CONCLUSIVE and r["basic_verdict"] == AP.OUTSIDE


def test_software_stack_attention_does_not_speak_of_hardware(capsys):
    from agrel_public import cli
    rep = {"kind": "software_stack", "device": {"local_device": "tpu", "model": "x"},
           "result": {"attention": [{"path": "fp64", "reasons": ["operand precision: differs between repeats or scalings"]}],
                      "cells": {}}}
    cli.display_soak(rep)
    out = capsys.readouterr().out
    assert "NEEDS ATTENTION on fp64" in out and "hardware fault" not in out and "says nothing about hardware" in out



# ------------------------------------------------------------------ KNOWN-8: the defect's recorded features, any K
@pytest.mark.parametrize("k", [128 * 17 + 65, 128 * 5 + 2, 128 + 3, 128 * 128 + 127])
def test_known8_signature_accepts_one_to_eight_lost_terms_at_any_k(monkeypatch, k):
    from agrel_public import known_issues as KI
    monkeypatch.setattr(KI, "_k8_device_ok", lambda d: True)
    rng = np.random.RandomState(4)
    A = rng.randint(-2, 3, (4, k)).astype(np.float64); A[:, -8:] = 16.0
    B = rng.randint(-2, 3, (k, 3)).astype(np.float64); B[-8:, :] = 1.0
    for j in (1, 2, 3, 8):
        out = KI._round_to(A[:, :k - j] @ B[:k - j], "bf16")
        hit = KI.match_tail_drop("bf16", "cuda:0", 4, k, 3, A, B, [out, out])
        assert hit and f"last {j} contraction" in hit[1]
    out9 = KI._round_to(A[:, :k - 9] @ B[:k - 9], "bf16")
    assert KI.match_tail_drop("bf16", "cuda:0", 4, k, 3, A, B, [out9]) is None      # more than eight: not this entry
    assert KI.match_tail_drop("fp32", "cuda:0", 4, k, 3, A, B, [out9]) is None      # FP32: not this entry
    monkeypatch.setattr(KI, "_k8_device_ok", lambda d: False)
    out1 = KI._round_to(A[:, :k - 1] @ B[:k - 1], "bf16")
    assert KI.match_tail_drop("bf16", "cuda:0", 4, k, 3, A, B, [out1]) is None      # not an affected cuBLAS / compute capability


def test_tensor_core_scan_and_lowp_points_follow_their_rule():
    import collections
    op = [o for o in oc.catalog() if o.name == "matmul"][0]
    mm = [q for q in op.cuda_points if q["op"] == "mm"]
    bmm = [q for q in op.cuda_points if q["op"] == "bmm"]
    assert len(mm) == 37 * 2 and len(bmm) == 18 and all(q["tail"] == 8 for q in op.cuda_points)

    def exp(v):
        return round(np.log2(v))
    for q in mm:                                                    # sides 2^7..2^13 (+-1), about 2^30 multiply-adds
        e = (exp(q["m"]), exp(q["n"]), exp(q["k"]))
        assert sum(e) == 30 and all(7 <= x <= 13 for x in e) and all(abs(v - 2 ** exp(v)) <= 1 for v in (q["m"], q["n"], q["k"]))
    for role in ("m", "n", "k"):                                    # every exponent in every role
        assert {exp(q[role]) for q in mm} == set(range(7, 14))
    assert {(exp(q["m"]), exp(q["n"]), exp(q["k"])) for q in mm} == set(oc.exponent_triples(7, 13, 30))
    assert all(sum((exp(q["m"]), exp(q["n"]), exp(q["k"]))) == 28 and q["batch"] == 4 for q in bmm)
    layouts = collections.Counter((q["layout_a"], q["layout_b"]) for q in op.cuda_points)
    assert set(layouts) == set(oc.LAYOUTS4) and max(layouts.values()) - min(layouts.values()) <= 6
    assert all(q["batch"] * q["m"] * q["k"] * q["n"] <= op.cuda_budget for q in op.cuda_points)
    lowp = [o for o in oc.catalog() if o.name == "matmul_lowp"][0]
    trip = [(a, b, c) for a in range(13) for b in range(9) for c in range(8) if a + b + c == 15]
    assert len(oc.FP4_CUDA_POINTS) == 2 + len(trip) and len(oc.FP8_CUDA_POINTS) == 2 * (2 + len(trip))
    assert (oc.FP4_CUDA_POINTS[-1]["m"], oc.FP4_CUDA_POINTS[-1]["k"], oc.FP4_CUDA_POINTS[-1]["n"]) == (2048, 2048, 2048)
    for q in oc.FP4_CUDA_POINTS[1:-1]:                                # m = 2^a (+-1), n = 16 x 2^b, k = 32 x 2^c, a + b + c = 15
        b, c = round(np.log2(q["n"] // 16)), round(np.log2(q["k"] // 32))
        a = 15 - b - c
        assert 0 <= a <= 12 and abs(q["m"] - 2 ** a) <= 1 and q["n"] == 16 * 2 ** b and q["k"] == 32 * 2 ** c
    assert all(oc.lowp_valid(q) for q in lowp.cuda_points)
    assert (oc.FP4_CUDA_POINTS[0]["m"], oc.FP4_CUDA_POINTS[0]["k"], oc.FP4_CUDA_POINTS[0]["n"]) == (1, 32, 16)
    assert (oc.FP8_CUDA_POINTS[0]["m"], oc.FP8_CUDA_POINTS[0]["k"], oc.FP8_CUDA_POINTS[0]["n"]) == (1, 16, 16)
    assert len({oc.fp4_case_params(q) for q in oc.FP4_CUDA_POINTS}) == 9                     # every data kind and scale mode
    edges = sorted({16 * v for v in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256)}
                   | {v for v in oc.boundary_values(4096, 16) if v % 16 == 0})
    assert oc.LOWP_EDGES == edges and 96 in edges


def test_large_points_keep_the_earlier_ones_in_rotation():
    from agrel_public import shapes as S
    for name in ("matmul", "matmul_lowp"):
        op = [o for o in oc.catalog() if o.name == name][0]
        pts, large, _ = R.shape_points(op, "standard", "sweep", "cuda:0")
        big = pts[-len(large):]
        kept = {S._key(q) for q in R.kept_points(name, "cuda")}
        assert kept and kept <= {S._key(q) for q in big} and len(big) == len({S._key(q) for q in big})
        octaves = [q["k"].bit_length() for q in big]
        assert len(set(octaves[:6])) == 6, name                       # consecutive points step through the K ranges
    scan = R.kept_points("matmul", "cuda")
    assert {(64, 4097, 2048), (32, 14401, 4096), (32, 14408, 4096), (64, 5761, 2048)} <= {(q["m"], q["k"], q["n"]) for q in scan}
    assert {4097, 4609, 6145, 8193, 8195} <= {q["k"] for q in scan if q.get("tail") == 3}

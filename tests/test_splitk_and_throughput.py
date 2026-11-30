"""Split-K scan, host-side speed-ups (FP8 generator 3, prefetch), shrink limit, second-seed budget, by_variant."""
import numpy as np
import pytest
import torch

from agrel_public import fp8 as F8
from agrel_public import platform_probe as pp
from agrel_public import random_probes as rp


# ------------------------------------------------------------------ split-K scan
class _SplitBackend:
    """Fake backend: float32 partial sums over chunks of `chunk`, reduced at BF16 width when the shape is listed."""
    name, device = "fake", "cpu"

    def __init__(self, narrow=(), chunk=64):
        self.narrow, self.chunk = set(narrow), chunk

    def run(self, fn, inputs, mode):
        a, b = (np.asarray(x, np.float64) for x in inputs)
        M, K = a.shape
        N = b.shape[1]
        if (M, K, N) not in self.narrow:
            return [a @ b]
        parts = [a[:, i:i + self.chunk] @ b[i:i + self.chunk] for i in range(0, K, self.chunk)]
        acc = np.zeros((M, N))
        for p in parts:
            acc = F8._round_bf16(acc + F8._round_bf16(p))
        return [acc]


def test_split_k_scan_covers_the_requested_grid():
    assert len(pp.SPLITK_SCAN) == 45
    assert {s[0] for s in pp.SPLITK_SCAN} == {4, 128, 1024} and {s[2] for s in pp.SPLITK_SCAN} == {4, 128, 1024}
    assert {s[1] for s in pp.SPLITK_SCAN} == {256, 600, 1500, 4096, 16384}


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_split_k_scan_reports_exactly_the_narrow_shapes(dtype):
    shapes = ((4, 256, 4), (4, 600, 4), (128, 1500, 128))
    r = pp.split_k_scan(_SplitBackend(narrow=[(4, 600, 4)]), None, "eager", dtype, shapes=shapes)
    assert r["tested"] == 3 and r["narrow"] == ["4x600x4"] and r["narrow_count"] == 1
    assert pp.split_k_scan(_SplitBackend(), None, "eager", dtype, shapes=shapes)["narrow_count"] == 0


def test_split_k_test_values_stay_inside_the_fp16_range():
    # the accumulation probe never scales by 2^w: its values 1, 2^-w, -1 are exact FP16 values for every w it uses
    for w in range(1, pp.WIDTH_LIMIT["fp16"] + 1):
        v = np.float16(2.0 ** -w)
        assert float(v) == 2.0 ** -w and np.isfinite(v)
    assert pp.SPLITK_TEST_W["fp16"] <= pp.WIDTH_LIMIT["fp16"]


# ------------------------------------------------------------------ FP8 generator 3
@pytest.mark.parametrize("kind", ["signed_unit", "rich_mantissa", "zero_sum"])
@pytest.mark.parametrize("gen", [2, 3])
def test_fp8_generators_are_exact_and_deterministic(kind, gen):
    p = {"m": 32, "k": 512, "n": 16, "kind": kind, "seed32": 99, "scale_mode": "rowwise", "out_dtype": "fp32",
         "acc_bits": 24, "fp8_gen": gen}
    g1, g2 = F8.generate(p), F8.generate(p)
    for key in ("a", "bt", "sa", "sb", "expected"):
        assert np.array_equal(g1[key], g2[key])
    exact = g1["a_values"] @ g1["b_values"].astype(np.float64)
    assert np.array_equal(exact, g1["expected"])
    assert np.abs(g1["a"]).max() <= 448 and np.abs(g1["bt"]).max() <= 448
    if kind == "signed_unit":
        assert (np.count_nonzero(g1["a"], axis=1) <= F8.SIGNED_UNIT_ACTIVE).all()


def test_fp8_generator_2_still_replays_its_own_cases():
    p = {"m": 8, "k": 300, "n": 16, "kind": "signed_unit", "seed32": 7, "fp8_gen": 2}
    g2, g3 = F8.generate(p), F8.generate(dict(p, fp8_gen=3))
    assert not np.array_equal(g2["a"], g3["a"])          # a different generator ...
    assert np.array_equal(F8.generate(p)["a"], g2["a"])  # ... and generator 2 unchanged for replay


def test_soak_fp8_plans_use_generator_3():
    import inspect
    assert '"fp8_gen": 3' in inspect.getsource(rp)


# ------------------------------------------------------------------ prefetch gives the same rounds
def test_prefetch_does_not_change_the_rounds(tmp_path):
    job = {"seed": 21, "kinds": list(rp.KINDS), "precisions": ["fp32", "bf16"], "rounds": 30, "duration_s": None,
           "start_round": 0, "attribution": False}
    a = rp.run_soak(dict(job, prefetch=True), "cpu", tmp_path / "a", lambda e: None)
    b = rp.run_soak(dict(job, prefetch=False), "cpu", tmp_path / "b", lambda e: None)
    assert a["rounds_failed"] == b["rounds_failed"] == 0
    assert a["cells"] == b["cells"] and a["rounds_completed"] == b["rounds_completed"] == 30
    assert "host_to_device_time_ratio" in a


def test_host_bound_warning_above_the_ratio(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "HOST_BOUND_RATIO", -1.0)
    r = rp.run_soak({"seed": 3, "kinds": ["signed_unit"], "precisions": ["fp32"], "rounds": 3, "duration_s": None,
                     "start_round": 0, "attribution": False}, "cpu", tmp_path, lambda e: None)
    assert "limited by the host" in r["host_bound_warning"]


# ------------------------------------------------------------------ ops: shrink limit and by_variant
def test_shrink_limit_and_by_variant(tmp_path, monkeypatch):
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    s = R.run_ops({"suite": "exact", "ops": ["matmul_lowp"], "level": "quick", "platform_probe": False, "max_cases_per_op": 60},
                  TorchBackend("cpu"), tmp_path, lambda e: None)
    e = s["ops"]["matmul_lowp"]
    assert e.get("by_variant") and sum(sum(c.values()) for c in e["by_variant"].values()) == sum(
        sum(c.values()) for c in e["by_path"].values())


def test_every_operator_has_by_path(tmp_path):
    from agrel_public import ops_runner as R
    from agrel_public.backends import TorchBackend
    s = R.run_ops({"suite": "exact", "ops": ["gather", "reduce"], "level": "quick", "platform_probe": False,
                   "max_cases_per_op": 20}, TorchBackend("cpu"), tmp_path, lambda e: None)
    for name in ("gather", "reduce"):
        assert s["ops"][name].get("by_path"), name


def test_only_the_first_failures_per_operator_and_path_are_shrunk(tmp_path, monkeypatch):
    import aritheia
    from aritheia.operators import Axes, Case, Operator
    from agrel_public import attribution as AT, operators as U, ops_runner as R
    from agrel_public.backends import TorchBackend
    monkeypatch.setattr(AT, "other_device", lambda name, dev: None)

    def make(p, rng):
        a = rng.randint(-5, 6, size=(p["n"],)).astype(np.float32)
        return Case((a,), (a.astype(np.int64) * 2,))

    def impl(p, ctx):  # wrong only on larger shapes, so the self-check on small shapes passes
        return lambda a: a * 2 + (1 if a.numel() > 16 else 0)
    U.clear()
    try:
        aritheia.register_operator(Operator(name="u_wrong_big", make=make, torch=impl,
                                            shapes=Axes(numeric={"n": (1, 80)}, values={"n": list(range(20, 30))}, base={"n": 20})))
        s = R.run_ops({"suite": "exact", "ops": ["u_wrong_big"], "level": "quick", "platform_probe": False,
                       "shrink_per_group": 2}, TorchBackend("cpu"), tmp_path, lambda e: None)
    finally:
        U.clear()
    f = [x for x in s["user_failures"] if x["verdict"] == R.RESULT_ERROR]
    assert len(f) >= 4
    noted = [x for x in f if x.get("shrink_note")]
    assert len(f) - len(noted) == 2 and all("limit" in x["shrink_note"] for x in noted)


def test_seed_budget_records_the_second_seed_time(tmp_path):
    import json, subprocess, sys, pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    out = tmp_path / "sc"
    cmd = [sys.executable, "-m", "aritheia", "stack-check", "--device", "cpu", "--probe-groups", "biomed_rag",
           "--precisions", "fp32", "--seed-budget", "1e6", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root / "src")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    sb = json.loads((out / "report.json").read_text())["cards"][0]["diagnosis"]["seed_budget"]
    assert sb["seeds_run"] == 8 and sb.get("second_seed_s") is not None and sb["second_seed_s"] >= 0


# ------------------------------------------------------------------ throughput (a product output)
from agrel_public import throughput as TP  # noqa: E402


def test_rates_are_stored_in_base_units_and_shown_in_t_and_p():
    assert TP.format_rate(21.5e12) == "21.5 TFLOP/s"
    assert TP.format_rate(0.45e12) == "0.45 TFLOP/s"
    assert TP.format_rate(2.25e15) == "2,250.0 TFLOP/s (2.25 PFLOP/s)"
    assert TP.format_rate(50e12, "OP/s") == "50.0 TOP/s"
    assert TP.format_per_watt(83e9) == "83 GFLOP/s/W"


def test_kernel_classes_from_names():
    assert TP.kernel_class(["cutlass_80_simt_sgemm_256x128_8x4_nn_align1"]) == "simt"
    assert TP.kernel_class(["ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn"]) == "tensor-core"
    assert TP.kernel_class(["cutlass_80_tensorop_s1688gemm_128x256_16x3_nn_align4"]) == "tensor-core"
    assert TP.kernel_class(["volta_sgemm_128x64_nn"]) == "simt"
    assert TP.kernel_class(["void cutlass1x::gemm::gemm_kernel_nolb<cutlass1x::gemm::Gemm<cutlass1x::gemm::IgemmTraits<"]) == "simt"
    assert pp.classify_kernels(["cutlass_80_simt_sgemm_256x128_8x4_nn_align1"]) == "fp32 SIMT (no tensor cores)"
    assert TP.kernel_class(["void cutlass::Kernel2<cutlass_80_tensorop_d884gemm_64x64_16x4_nn_align1>"]) == "fp64-mma"
    assert TP.kernel_class(["volta_dgemm_128x64_nn"]) == "simt"


def test_peak_sweep_on_the_cpu_doubles_until_a_limit_and_keeps_every_level(monkeypatch):
    monkeypatch.setattr(TP, "MAX_N", {"cuda": 32768, "other": 512})
    monkeypatch.setattr(TP, "MIN_LEVEL_S", 0.01)
    rows = TP.peak_torch(torch, "cpu", paths=("fp32", "bf16", "int8", "fp8_e4m3"), budget_s=5)
    by = {r["path"]: r for r in rows}
    assert by["int8"]["not_supported"] and by["fp8_e4m3"]["not_supported"]
    for p in ("fp32", "bf16"):
        r = by[p]
        assert r["unit"] == "FLOP/s" and r["peak_per_s"] == max(l["max_per_s"] for l in r["levels"])
        assert [l["n"] for l in r["levels"]][0] == TP.BASE_N["other"] and r["stopped"]
        assert all(l["min_per_s"] <= l["median_per_s"] <= l["max_per_s"] for l in r["levels"])


def test_profile_lifts_throughput_into_its_own_section(tmp_path):
    import json
    from agrel_public import run_profiles as RP
    (tmp_path / "soak").mkdir()
    rec = {"schema": "aritheia.throughput.v2", "peak": [{"path": "bf16", "unit": "FLOP/s", "peak_per_s": 1.2e15, "peak_shape": [8192] * 3,
                                                         "spread": 0.01, "kernel_class": "tensor-core", "power_w": 300.0,
                                                         "per_watt": 4e12}],
           "rows": [], "statement": TP.STATEMENT}
    (tmp_path / "soak" / "report.json").write_text(json.dumps({"result": {"throughput": rec}}))
    sec = RP._throughput_section(tmp_path, [{"name": "check"}, {"name": "soak"}])
    assert sec["step"] == "soak" and sec["peak"][0]["peak_per_s"] == 1.2e15
    html = RP._html_throughput(sec)
    assert "1.20 PFLOP/s" in html and "4,000 GFLOP/s/W" in html


def test_candidate_fields_are_fixed_and_in_base_units():
    rec = {"model": "NVIDIA GPU (fixture)", "peak": [{"op": "matmul", "path": "bf16", "unit": "FLOP/s", "peak_per_s": 1e14,
                                                         "peak_shape": [8192] * 3, "spread": 0.02, "kernel_class": "tensor-core"}]}
    c = TP.contribution_candidate(rec, memory_mib=20480, software={"torch": "2.13.0"})
    assert c["schema"].endswith(".v1") and c["status"] == "CANDIDATE_FIELDS_NOT_UPLOADED"
    assert set(TP.CANDIDATE_FIELDS) <= set(c["rows"][0]) and c["rows"][0]["peak_per_s"] == 1e14


def test_throughput_is_performance_data_only():
    """No hints, ratios or reference values."""
    import inspect
    from agrel_public import consistency as K
    rec = TP.measure("jax-none", "cpu")
    assert "hints" not in rec
    for name in ("REFERENCE_RATIOS", "reference_for", "ratio_hints", "hints", "PATH_CLASS"):
        assert not hasattr(TP, name), name
    assert not hasattr(K, "throughput_hints")
    cards = [{"card": {"label": x, "model": "M"}, "throughput": {"peak": [{"path": "bf16", "unit": "FLOP/s", "peak_per_s": v}]}}
             for x, v in (("a", 100e12), ("b", 50e12))]
    listed = K.throughput_by_card(cards)
    assert [c["card"] for c in listed] == ["a", "b"] and set(listed[0]) == {"card", "model", "rows"}
    assert "slow" not in inspect.getsource(K.throughput_by_card).lower().replace("slowest", "")


# ------------------------------------------------------------------ user operators: mixed-type axes, the strengthened example
def test_sweep_accepts_categorical_axes_of_mixed_types():
    from agrel_public import shapes
    ax = shapes.Axes(numeric={"n": (1, 65)}, categorical={"tile": [32, "full"]}, base={"n": 8, "tile": "full"})
    pts = shapes.sweep(ax, "standard")
    assert {p["tile"] for p in pts} == {32, "full"} and pts == shapes.sweep(ax, "standard")


def test_blocked_gemm_example_reaches_large_untiled_shapes():
    import pathlib
    from agrel_public import operators as U
    U.clear()
    try:
        U.load_plugin(pathlib.Path(__file__).resolve().parents[1] / "examples" / "blocked_gemm.py")
        op = U.REGISTRY["my_blocked_gemm"]
        ax = op.axes
        assert 0 in ax.categorical["tile"] and ax.base["tile"] == 0
        assert max(ax.values["m"]) >= 4096 and max(ax.values["k"]) >= 4096 and max(ax.values["n"]) >= 4096
        c = op.make({"m": 64, "k": 4096, "n": 8, "tile": 0, "dtype": "bf16"}, np.random.RandomState(1))
        a, b = c.inputs
        assert (np.count_nonzero(a, axis=1) <= 128).all()
        assert np.array_equal(c.expected[0], (a.astype(np.int64) @ b.astype(np.int64)))
    finally:
        U.clear()


# ------------------------------------------------------------------ built-in grid: a fault "256 wrong, 512 right, 1024 wrong"
class _BandFault:
    """Fake CUDA backend: exact integer products, except BF16 products whose m lies in the 256 band or is >= 1024 (and
    n >= 250), deterministically wrong (a fault pattern: n x 128 x n wrong at 256 and 1024, right at 512)."""
    name, modes, x64, device = "torch", ("eager",), True, "cuda:0"

    def __init__(self, inner):
        self.inner, self.torch = inner, inner.torch

    def exact_conv(self):
        return self.inner.exact_conv()

    def op_path_support(self, dtype, conv_alg=None):
        return None

    def info(self):
        return dict(self.inner.info(), device="cuda:0 (simulated)")

    def run(self, fn, inputs, mode):
        a, b = inputs[0], inputs[1]
        out = np.asarray(a, np.float64) @ np.asarray(b, np.float64)   # exact: the integer data stay far below 2^53
        m, n = a.shape[-2], b.shape[-1]
        if getattr(fn, "_dtype", None) == "bf16" and (250 <= m <= 300 or m >= 1000) and n >= 250:
            out = np.array(out, copy=True)
            out.reshape(-1)[0] += 2
        return (out,)


def test_builtin_matmul_grid_meets_a_band_fault(tmp_path, monkeypatch):
    from agrel_public import ops_catalog as oc, ops_runner as R
    from agrel_public.backends import TorchBackend
    op = [o for o in oc.catalog() if o.name == "matmul"][0]
    # the large-shape scan reaches every power-of-two scale from 2^7 to 2^13 as m, and with it the 2^8 band and 2^10 up
    ms = {q["m"] for q in op.cuda_points}
    assert all(any(abs(m - 2 ** a) <= 1 for m in ms) for a in range(7, 14))
    orig = op.torch

    def tagged(p, ctx):
        fn = orig(p, ctx)
        if callable(fn):
            def g(*xs):
                return fn(*xs)
            g._dtype = p.get("dtype")
            return g
        return fn
    # the scan's products, with the contraction cut to 128 so that a CPU computes them in a test's time
    sub = tuple(dict(q, k=128) for q in op.cuda_points if q["op"] == "mm" and q["m"] * q["n"] <= 2 ** 21)
    assert {round(np.log2(q["m"])) for q in sub} >= {8, 10}
    monkeypatch.setattr(oc, "catalog", lambda real=oc.catalog: [
        __import__("dataclasses").replace(o, torch=tagged, cuda_points=sub) if o.name == "matmul" else o for o in real()])
    r = R.run_ops({"ops": ["matmul"], "shape_mode": "sweep", "level": "quick", "budget": 2 ** 20, "platform_probe": False,
                   "attribution": False, "shrink": False}, _BandFault(TorchBackend("cpu")), tmp_path, lambda e: None)
    fails = r["ops"]["matmul"]["failures"]
    assert fails and all(f["params"]["dtype"] == "bf16" for f in fails)
    ms = {f["params"]["m"] for f in fails}
    assert any(250 <= m <= 300 for m in ms) and any(m >= 1000 for m in ms)


# ------------------------------------------------------------------ device-level attribution
from agrel_public import attribution as AT  # noqa: E402


def test_deterministic_failures_count_as_consistent_only_with_independent_evidence():
    classes = [AT.HW] * 10 + [AT.ACC_DET] * 41 + [AT.NONE] * 2
    paths = ["bf16"] * 10 + ["bf16"] * 41 + ["fp16"] * 2
    native = AT.native_evidence({"kernels": [{"kernel": "smid_mma_bf16", "arithmetic_verdict": "FAIL_NUMERICAL", "bad_sms": [45],
                                              "sm_count": 68}]})
    assert native and native[0]["path"] is None and "45" in native[0]["text"]
    d = AT.device_counts(classes, paths, native + AT.run_evidence(classes, paths))
    assert (d["hardware_type"], d["consistent_with_confirmed_hardware"], d["unexplained_or_not_attributed"]) == (10, 41, 2)
    h = AT.headline(classes, paths=paths, evidence=native)
    assert "Consistent with this device's confirmed hardware anomaly: 41" in h and "logical SM(s) 45 of 68" in h
    # stable whichever deterministic shapes a run happened to draw
    for n_det in (0, 5, 41):
        c = [AT.HW] * 10 + [AT.ACC_DET] * n_det
        d = AT.device_counts(c, ["bf16"] * len(c), native)
        assert d["unexplained_or_not_attributed"] == 0


def test_only_deterministic_failures_without_evidence_are_never_raised_to_hardware():
    classes = [AT.ACC_DET] * 12
    paths = ["bf16"] * 12
    d = AT.device_counts(classes, paths, AT.run_evidence(classes, paths))
    assert d["consistent_with_confirmed_hardware"] == 0 and d["unexplained_or_not_attributed"] == 12 and d["hardware_type"] == 0
    assert "Consistent with" not in AT.headline(classes, paths=paths)
    # intermittent hardware-type failures on another path are no evidence for this path
    c2, p2 = [AT.HW, AT.ACC_DET], ["fp16", "bf16"]
    assert AT.device_counts(c2, p2, AT.run_evidence(c2, p2))["consistent_with_confirmed_hardware"] == 0
    # a native anomaly on many SMs is not localised
    wide = AT.native_evidence({"kernels": [{"kernel": "k", "arithmetic_verdict": "FAIL_NUMERICAL", "bad_sms": list(range(40)),
                                            "sm_count": 68}]})
    assert wide == []


def test_user_operator_shape_range_hint():
    from agrel_public import operators as U
    from aritheia.operators import Axes, Case, Operator
    op_pub = Operator(name="u_small", shapes=Axes(numeric={"n": (1, 65)}, base={"n": 8}), dtypes=("fp32", "bf16"),
                      make=lambda p, r: Case((np.ones(p["n"], np.float32),), (np.ones(p["n"], np.int64),)),
                      size=lambda p: p["n"] ** 3)
    internal = U.to_internal(op_pub)
    assert U.case_size(internal, {"n": 64}) == (64 ** 3, "size")
    h = U.shape_range_hint(internal, 64 ** 3, "size", 2 ** 24)
    assert h and "bf16" in h["paths"] and "not a conclusion" in h["text"] and "--budget" in h["text"]
    assert U.shape_range_hint(internal, 2 ** 28, "size", 2 ** 31) is None
    fp32_only = U.to_internal(Operator(name="u_fp32", shapes=op_pub.shapes, dtypes=("fp32",), make=op_pub.make))
    assert U.shape_range_hint(fp32_only, 10, "size", 2 ** 24) is None


# ------------------------------------------------------------------ ops: memory-short cases are skipped fast; time per case
def test_memory_short_case_is_skipped_with_its_reason():
    from agrel_public import ops_runner as R
    from agrel_public.ops_catalog import Case

    class _Cuda:
        def mem_get_info(self, d):
            return (100 * 2**20, 20 * 2**30)

        def memory_reserved(self, d):
            return 0

        def memory_allocated(self, d):
            return 0

    class _T:
        cuda = _Cuda()

        @staticmethod
        def device(d):
            return d

    class _B:
        name, device, torch = "torch", "cuda:0", _T()
    big = Case((np.zeros((4096, 4096), np.float32), np.zeros((4096, 4096), np.float32)), (np.zeros((4096, 4096)),))
    small = Case((np.zeros((16, 16), np.float32),), (np.zeros(16),))
    short = R.memory_short(_B(), big)
    assert short["need_mib"] > short["free_mib"] == 100 and R.memory_short(_B(), small) is None
    assert R.MEMORY_TEXT.startswith("SKIPPED_FOR_MEMORY")
    cpu = type("C", (), {"name": "torch", "device": "cpu"})()
    assert R.memory_short(cpu, big) is None


def test_not_applicable_paths_do_not_build_their_cases(tmp_path, monkeypatch):
    from agrel_public import ops_runner as R, ops_catalog as oc
    from agrel_public.backends import TorchBackend
    built = []
    real = oc.catalog

    def cat():
        out = []
        for o in real():
            if o.name == "matmul_lowp":
                mk = o.make
                o = __import__("dataclasses").replace(o, make=lambda p, rng, mk=mk: (built.append(p.get("path")), mk(p, rng))[1])
            out.append(o)
        return out
    monkeypatch.setattr(oc, "catalog", cat)
    s = R.run_ops({"suite": "exact", "ops": ["matmul_lowp"], "level": "quick", "platform_probe": False, "max_cases_per_op": 60},
                  TorchBackend("cpu"), tmp_path, lambda e: None)
    na_paths = {p for p, c in s["ops"]["matmul_lowp"]["by_path"].items() if set(c) == {"NOT_APPLICABLE"}}
    assert na_paths and not (na_paths & set(built))
    assert s["ops"]["matmul_lowp"]["slowest_cases"] and len(s["ops"]["matmul_lowp"]["slowest_cases"]) <= 5

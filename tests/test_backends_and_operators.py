"""Backend layer (PyTorch / JAX), operator checks with unique host answers, the general-rule grids,
shapes as first-class inputs (sweep, random, shrinking, attribution), and the
separation of result errors from precision-setting differences. Nothing here runs on an NVIDIA
GPU or a TPU. JAX tests are skipped when JAX is not installed."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agrel_public import cli, exact, ops_catalog as oc, ops_runner as orun, random_probes as rp, shapes
from agrel_public.backends import BackendUnavailable, TorchBackend, make_backend
from agrel_public.common import load_json

HAS_JAX = importlib.util.find_spec("jax") is not None
HAS_ML = importlib.util.find_spec("ml_dtypes") is not None
needs_jax = pytest.mark.skipif(not HAS_JAX, reason="JAX not installed (optional extra)")
ROOT = Path(__file__).resolve().parent.parent
CATALOG = oc.catalog()


@pytest.fixture(scope="module")
def torch_cpu():
    return TorchBackend("cpu")


@pytest.fixture(scope="module")
def jax_cpu():
    if not HAS_JAX:
        pytest.skip("JAX not installed")
    from agrel_public.backends import JaxBackend
    return JaxBackend("cpu")


# ------------------------------------------------------------------ backend layer
def test_backend_layer_reports_versions_and_modes(torch_cpu):
    info = torch_cpu.info()
    assert info["backend"] == "torch" and info["modes"] == ["eager"] and "oneDNN" in info["conv_policy"]
    with pytest.raises(ValueError):
        make_backend("tensorflow")


@needs_jax
def test_jax_backend_reports_required_fields(jax_cpu):
    info = jax_cpu.info()
    for key in ("jax", "jaxlib", "libtpu", "devices", "xla_flags", "x64_enabled", "default_matmul_precision", "device_kind"):
        assert key in info
    assert jax_cpu.modes == ("jit", "eager") and jax_cpu.software_stack
    assert jax_cpu.path_support("tf32")[0] == "UNSUPPORTED" and jax_cpu.path_support("fp64") == ("UNSUPPORTED", "JAX_X64_DISABLED")


def test_missing_jax_gives_a_clear_message(monkeypatch, tmp_path, capsys):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "jax" else real(name, *a))
    for argv in (["ops", "--backend", "jax", "--device", "cpu", "--out", str(tmp_path / "a")],
                 ["stack-check", "--backend", "jax", "--device", "cpu", "--out", str(tmp_path / "b")],
                 ["soak", "--backend", "jax", "--device", "cpu", "--rounds", "1", "--out", str(tmp_path / "c")]):
        assert cli.main(argv) == 2
        assert "aritheia[jax]" in capsys.readouterr().out
    real_import = __import__("importlib").import_module
    monkeypatch.setattr("importlib.import_module", lambda n, *a: (_ for _ in ()).throw(ImportError(n)) if n == "jax" else real_import(n, *a))
    from agrel_public.backends import JaxBackend
    with pytest.raises(BackendUnavailable, match="optional extra"):
        JaxBackend("cpu")


def test_neither_framework_is_a_hard_dependency():
    project = (ROOT / "pyproject.toml").read_text()
    deps = project.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert '"torch"' in deps and "torch>" not in deps and "torch=" not in deps and "jax" not in deps  # torch unpinned
    assert 'jax = ["jax>=' in project
    code = ("import sys; sys.modules['torch'] = None; sys.modules['jax'] = None\n"
            "import agrel_public.shapes, agrel_public.ops_catalog, agrel_public.ops_runner, agrel_public.backends\n"
            "from agrel_public.backends import make_backend, BackendUnavailable\n"
            "try:\n    make_backend('torch')\nexcept BackendUnavailable as e:\n    print('torch-unavailable-ok')\n"
            "try:\n    make_backend('jax')\nexcept BackendUnavailable as e:\n    print('jax-unavailable-ok')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": ""})
    assert "torch-unavailable-ok" in r.stdout and "jax-unavailable-ok" in r.stdout, r.stderr


# ------------------------------------------------------------------ host answers and every operator class
def _first_cases(op, n=3):
    pts = shapes.sweep(op.axes, "quick")
    return pts[:n]


def _run(backend, op, params, mode):
    return orun.run_case(backend, op, params, orun.case_seed(op.name, params, "sweep"), mode)[0]


@pytest.mark.parametrize("op", CATALOG, ids=lambda o: o.name)
def test_every_operator_passes_or_is_marked_not_applicable_on_torch_cpu(torch_cpu, op):
    if "ml_dtypes" in op.requires and not HAS_ML:
        pytest.skip("host answer needs ml_dtypes")
    for params in _first_cases(op):
        res = _run(torch_cpu, op, params, "eager")
        assert res["verdict"] in ("PASS", "NOT_APPLICABLE", "INVALID_SHAPE"), (op.name, params, res)
        if res["verdict"] == "NOT_APPLICABLE":
            assert res["detail"]  # every not-applicable case states why


@needs_jax
@pytest.mark.parametrize("op", CATALOG, ids=lambda o: o.name)
def test_every_operator_passes_or_is_known_on_jax_cpu(jax_cpu, op):
    for params in _first_cases(op):
        for mode in ("jit", "eager"):
            res = _run(jax_cpu, op, params, mode)
            assert res["verdict"] in {"PASS", "NOT_APPLICABLE", "INVALID_SHAPE"}, (op.name, params, mode, res)


def test_every_operator_documents_why_its_answer_is_unique():
    import dataclasses
    for op in CATALOG:
        assert len(op.note) > 40, op.name
        if op.torch is None:
            assert op.torch_na, op.name
    names = [op.name for op in CATALOG]
    assert names == ["matmul", "matmul_coverage", "matmul_lowp", "matmul_cancellation", "conv2d_wide_fp64", "conv2d", "conv2d_reduce",
                     "window_reduce", "reduce", "cumsum_cast", "scatter", "gather", "dynamic_slice", "topk_sort", "casts", "bitcast",
                     "int32_arith", "int64_arith", "unsigned_compare", "data_movement", "transpose", "one_hot_select", "loops",
                     "constant_folding", "space_to_batch", "narrow_int_unpack", "embedding_lookup", "sparse_accumulate", "segment_sum",
                     "float_to_index", "complex_tan_tanh", "approx_topk", "narrow_roundtrip", "excess_precision", "operand_bits"]
    assert {op.category for op in CATALOG} == {"exact", "special", "precision", "sparse"}   # one systematic group
    fields = {f.name for f in dataclasses.fields(oc.Op)}
    assert "paper" not in fields and "tier" not in fields


def test_host_answers_are_independent_of_the_dtype_bound():
    """The data bounds keep every partial sum below the output format's exact-integer limit."""
    rng = np.random.RandomState(0)
    for dt, limit in oc.OUT_LIMIT.items():
        for k in (1, 7, 128, 257, 4096):
            case = oc.make_matmul({"batch": 1, "m": 5, "k": k, "n": 3, "dtype": dt, "op": "mm", "layout_a": "contiguous", "layout_b": "contiguous"}, rng)
            a, b = case.inputs
            assert (np.abs(a.astype(np.int64)) @ np.abs(b.astype(np.int64))).max() <= limit


def test_window_sum_never_uses_average_pooling():
    import inspect
    src = inspect.getsource(oc.torch_window) + inspect.getsource(oc.jax_window)
    assert "avg_pool" not in src.replace("NOT avg_pool", "")


# ------------------------------------------------------------------ injected errors are detected in every class, both backends
def _injected(backend):
    class Faulty:
        def __init__(self, inner):
            self.inner = inner
            self.name, self.modes, self.x64 = inner.name, inner.modes, inner.x64

        def __getattr__(self, item):
            return getattr(self.inner, item)

        def run(self, fn, inputs, mode):
            outs = list(self.inner.run(fn, inputs, mode))
            o = np.array(outs[0], copy=True)
            if o.size:
                flat = o.reshape(-1)
                if o.dtype == bool:
                    flat[0] = ~flat[0]
                elif o.dtype.kind in "iu":
                    flat[0] = flat[0] + 1 if flat[0] < np.iinfo(o.dtype).max else flat[0] - 1
                else:
                    flat[0] = flat[0] + (1 + (1j if o.dtype.kind == "c" else 0))
            outs[0] = o
            return tuple(outs)
    return Faulty(backend)


@pytest.mark.parametrize("op", CATALOG, ids=lambda o: o.name)
def test_single_wrong_element_is_detected_on_torch(torch_cpu, op):
    if "ml_dtypes" in op.requires and not HAS_ML:
        pytest.skip("host answer needs ml_dtypes")
    faulty = _injected(torch_cpu)
    checked = 0
    for params in _first_cases(op, 6):
        res = _run(faulty, op, params, "eager")
        if res["verdict"] in ("NOT_APPLICABLE", "INVALID_SHAPE"):
            continue
        assert res["verdict"] == "RESULT_ERROR", (op.name, params, res)
        checked += 1
        break
    if op.torch is not None and not checked:
        pytest.skip("no applicable torch case among the first sweep points")


@needs_jax
@pytest.mark.parametrize("op", CATALOG, ids=lambda o: o.name)
def test_single_wrong_element_is_detected_on_jax(jax_cpu, op):
    faulty = _injected(jax_cpu)
    for params in _first_cases(op, 6):
        res = _run(faulty, op, params, "jit")
        if res["verdict"] in ("NOT_APPLICABLE", "INVALID_SHAPE"):
            continue
        assert res["verdict"] == "RESULT_ERROR", (op.name, params, res)
        return
    if "x64" not in op.requires:
        pytest.fail(f"no applicable JAX case for {op.name}")


# ------------------------------------------------------------------ three conclusions are kept apart
def test_result_error_precision_difference_and_pass_are_distinct():
    case = oc.Case((), (np.array([0.5, 0.0]),), alternates={"excess_precision": ("xla_allow_excess_precision", (np.array([0.0, 0.0]),))})
    assert orun.judge(case, (np.array([0.5, 0.0]),))[0] == "PASS"
    v, detail, setting = orun.judge(case, (np.array([0.0, 0.0]),))
    assert v == "PRECISION_SETTING_DIFFERENCE" and setting == "xla_allow_excess_precision"
    assert orun.judge(case, (np.array([7.0, 0.0]),))[0] == "RESULT_ERROR"


@pytest.mark.skipif(not HAS_ML, reason="needs ml_dtypes")
def test_excess_precision_is_reported_as_a_setting_not_an_error(torch_cpu):
    op = oc.by_name()["excess_precision"]
    params = {"n": 129, "dtype": "bf16"}
    seed = orun.case_seed(op.name, params, "sweep")
    case = op.make(params, np.random.RandomState(seed))

    class Loose:
        name, modes, x64 = "torch", ("eager",), True
        torch = torch_cpu.torch

        def exact_conv(self):
            import contextlib
            return contextlib.nullcontext()

        def run(self, fn, inputs, mode):
            x = inputs[0].astype(np.float32)
            return ((x + 1) - x,)  # 32-bit arithmetic, no intermediate bf16 rounding
    res, _ = orun.run_case(Loose(), op, params, seed, "eager")
    assert res["verdict"] == "PRECISION_SETTING_DIFFERENCE" and "excess_precision" in res["precision_setting"]


def test_complex_criterion_flags_zero_and_nan_anywhere():
    case = oc.make_complex({"fn": "tanh"}, np.random.RandomState(0))
    want = case.expected[0]
    assert orun.judge(case, (want.astype(np.complex64),))[0] == "PASS"
    for i in (0, want.size // 2, want.size - 1):
        broken = want.copy(); broken[i] = 0
        assert orun.judge(case, (broken,))[0] == "RESULT_ERROR"
        nan = want.copy(); nan[i] = complex(np.nan, np.nan)
        assert orun.judge(case, (nan,))[0] == "RESULT_ERROR"


@pytest.mark.parametrize("fn", ["tanh", "tan"])
def test_complex_arguments_are_log_spaced_over_a_wide_range(fn):
    case = oc.make_complex({"fn": fn}, np.random.RandomState(0))
    z = case.inputs[0].astype(np.complex128)
    big, small = (z.real, z.imag) if fn == "tanh" else (z.imag, z.real)
    mags = set(np.unique(np.abs(big)).tolist())
    grid = set(np.float32(oc.COMPLEX_LARGE).tolist())
    kept = set(np.float32(oc.COMPLEX_EARLIER).tolist())
    assert mags == grid | kept and min(mags) >= 20 and max(mags) == 2 ** 14     # the grid and the earlier magnitudes
    g = np.array(sorted(grid))
    assert np.allclose(g[1:] / g[:-1], 2 ** (1 / 16), rtol=1e-5)                # 16 per octave, no gap
    others = np.unique(np.abs(small))
    assert others.min() == 0 and others.max() == 2 ** 10 and np.isclose(others[others > 0][0], 2 ** -10)
    assert (big < 0).any() and (big > 0).any() and (small < 0).any() and (small > 0).any()
    ref = np.tanh(z) if fn == "tanh" else np.tan(z)                               # the criterion holds on the whole grid
    assert np.abs(ref - case.expected[0]).max() <= orun.COMPLEX_TOL


# ------------------------------------------------------------------ shapes: table, sweep, random, shrink, attribution
def test_boundary_table_covers_the_required_values():
    vals = shapes.boundary_values(4097)
    for v in (1, 2, 3, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 383, 385, 1280, 1281, 7, 61, 509, 4093):
        assert v in vals, v


def test_sweep_is_deterministic_and_covers_pairs(monkeypatch):
    a = shapes.sweep(oc.MATMUL_AXES, "standard")
    assert a == shapes.sweep(oc.MATMUL_AXES, "standard")
    for name in oc.MATMUL_AXES.numeric:                                         # every value of every axis
        assert {p[name] for p in a} >= set(oc.MATMUL_AXES.full(name)), name
    monkeypatch.setitem(shapes.PLAN_COVERING, "standard", 10 ** 6)              # the covering design run to its end
    whole = shapes.sweep(oc.MATMUL_AXES, "standard")
    assert any(p["layout_a"] == "transposed" and p["n"] == 1 for p in whole) and whole[:len(a) - 16] == a[:len(a) - 16]


def test_random_mode_is_replayable():
    a = shapes.random_points(oc.CONV_AXES, 99, 10)
    assert a == shapes.random_points(oc.CONV_AXES, 99, 10)
    assert a[3] == shapes.random_points(oc.CONV_AXES, 99, 1, start=3)[0]
    assert a != shapes.random_points(oc.CONV_AXES, 100, 10)


def accelerate_like(p):
    """The measured Accelerate trigger: > 512 rows with remainder 1..63, >= 256 columns, n = 1."""
    return p["m"] > 512 and 1 <= p["m"] % 512 <= 63 and p["k"] >= 256 and p["n"] == 1


def test_shrink_finds_the_minimal_failing_shape():
    start = {"m": 1537, "k": 3000, "n": 1, "batch": 3, "layout_a": "transposed", "layout_b": "contiguous", "dtype": "fp32", "op": "mm"}
    minimal, trace = shapes.shrink(start, oc.MATMUL_AXES, accelerate_like)
    assert minimal["m"] == 513 and minimal["k"] == 256 and minimal["n"] == 1 and minimal["batch"] == 1
    assert trace and all(isinstance(t["fails"], bool) for t in trace)


def test_attribution_recovers_the_trigger_condition():
    pts = shapes.sweep(oc.MATMUL_AXES, "full")
    pts += [dict(p, m=m, k=k, n=1) for p in pts[:1] for m in (513, 520, 575, 576, 600, 641, 1025, 1100, 512, 1024, 300) for k in (128, 255, 256, 1000)]
    results = [(p, accelerate_like(p)) for p in pts]
    a = shapes.attribute(oc.MATMUL_AXES, results)
    assert a["failures"] > 0 and a["exact_separation"]
    cond = a["condition"]
    assert "m" in cond and "k" in cond and "n" in cond
    assert "1 <= m % 512 <= 63" in cond and "k >= 256" in cond and "n == 1" in cond


def test_end_to_end_injected_shape_fault_is_shrunk_attributed_and_replayable(tmp_path, torch_cpu, monkeypatch):
    import dataclasses
    small = shapes.Axes(numeric={"m": (1, 1100), "k": (1, 1000), "n": (1, 3), "batch": (1, 1)},
                        categorical={"layout_a": ["transposed", "contiguous"], "layout_b": ["contiguous"], "dtype": ["fp32"], "op": ["mm"]},
                        values={"m": [1, 2, 255, 512, 513, 520, 575, 576, 641, 1025, 1100], "k": [1, 255, 256, 1000], "n": [1, 2, 3], "batch": [1]},
                        base={"m": 2, "k": 1, "n": 2, "batch": 1})
    real = oc.catalog
    monkeypatch.setattr(oc, "catalog", lambda: [dataclasses.replace(o, axes=small) if o.name == "matmul" else o for o in real()])
    class ShapeFault:
        name, modes, x64 = "torch", ("eager",), True

        def __init__(self, inner):
            self.inner, self.torch = inner, inner.torch

        def exact_conv(self):
            return self.inner.exact_conv()

        def info(self):
            return self.inner.info()

        def run(self, fn, inputs, mode):
            # exact NumPy integer product instead of the real stack (on this Mac the real Accelerate
            # defect would add failures of its own); the injected fault is the only error source
            a, b = inputs[0], inputs[1]
            outs = [(a.astype(np.int64) @ b.astype(np.int64)).astype(np.float64)]
            if a.shape[-2] > 512 and 1 <= a.shape[-2] % 512 <= 63 and a.shape[-1] >= 256 and b.shape[-1] == 1:
                o = np.array(outs[0], copy=True); o.reshape(-1)[-1] = np.nan; outs[0] = o
            return tuple(outs)
    job = {"ops": ["matmul"], "shape_mode": "sweep", "level": "full", "max_cases_per_op": 5000, "budget": 2 ** 26, "shrink": True,
           "categories": None, "platform_probe": False}  # the fake backend cannot answer the platform probe meaningfully
    r = orun.run_ops(job, ShapeFault(torch_cpu), tmp_path, lambda e: None)
    fails = r["ops"]["matmul"]["failures"]
    assert fails and all(f["verdict"] == "RESULT_ERROR" for f in fails)
    shrunk = [f for f in fails if f.get("minimal_params")]  # The first 3 per operator, path and mode are shrunk
    import collections
    per = collections.Counter((f["params"].get("dtype") or f["params"].get("path"), f["mode"]) for f in shrunk)
    assert shrunk and max(per.values()) <= 3 and all(f.get("shrink_note") for f in fails if not f.get("minimal_params"))
    assert {(f["minimal_params"]["m"], f["minimal_params"]["k"], f["minimal_params"]["n"]) for f in shrunk} == {(513, 256, 1)}
    assert "1 <= m % 512 <= 63" in r["ops"]["matmul"]["attribution"]["eager"]["condition"]
    att = r["ops"]["matmul"]["attribution"]["eager"]
    assert "m" in att["condition"] and "n" in att["condition"]
    folder = tmp_path / fails[0]["evidence"]
    replay = exact.replay_failure(folder)
    assert replay["verdict"] == "RESULT_ERROR" and replay["arithmetic_verdict"] == "FAIL_NUMERICAL"
    meta = load_json(folder / "first_failure.json")
    meta["seed"] += 1
    with pytest.raises(ValueError, match="seed"):
        orun.replay_ops(meta, dict(np.load(folder / "first_failure.npz")))


# ------------------------------------------------------------------ soak generators and JAX paths
def test_soak_v1_generator_is_preserved_and_v2_uses_the_shared_table():
    p1 = rp.plan(7, 3, "rich_mantissa", "fp32", "local", rp.GENERATOR_V1)
    assert p1["generator"] == rp.GENERATOR_V1 and p1 == rp.plan(7, 3, "rich_mantissa", "fp32", "local", rp.GENERATOR_V1)
    assert p1["seed32"] == rp.round_seed(7, 3, "rich_mantissa", "fp32")  # the earlier seed derivation is unchanged
    A, B, E = rp.operands(p1)
    assert rp.replay_random({"plan": p1}, {"actual": E.astype(np.float64), "input_a_actual": rp.float_operands(p1, A, B)[0],
                                           "input_b_actual": rp.float_operands(p1, A, B)[1]})["arithmetic_verdict"] == "PASS_OBSERVED"
    v2 = [rp.plan(7, r, "signed_unit", "fp32", "cuda") for r in range(300)]
    assert all(p["generator"] == rp.GENERATOR_V2 for p in v2)
    old = set(rp.BOUNDARY)
    assert any(p[d] not in old and p[d] in shapes.boundary_values(8193) for p in v2 for d in ("m", "n"))


@needs_jax
def test_stack_check_and_soak_on_the_jax_backend(tmp_path):
    out = tmp_path / "s"
    assert cli.main(["stack-check", "--backend", "jax", "--device", "cpu", "--probe-groups", "cytology", "--iterations", "1", "--out", str(out)]) == 0
    rep = load_json(out / "report.json")
    rows = {r["path"]: r["status"] for r in rep["cards"][0]["coverage"]["rows"]}
    assert rows["matrix_bf16_jit"] == rows["matrix_bf16_eager"] == "PASS" and rows["matrix_tf32_jit"] == "UNSUPPORTED"
    assert rows["memory_roundtrip"] == "NOT_RUN" and not (out / "self-check.json").exists()
    assert rep["jax"]["jax"] and "x64_enabled" in rep["jax"]
    out2 = tmp_path / "k"
    assert cli.main(["soak", "--backend", "jax", "--device", "cpu", "--rounds", "6", "--seed", "3", "--precisions", "fp32,bf16", "--out", str(out2)]) == 0
    res = load_json(out2 / "report.json")["result"]
    assert {c["exec_mode"] for c in res["cells"].values()} == {"jit", "eager"} and res["stack"]["device_backend"] == "jax"


def test_ops_cli_reports_one_systematic_group(tmp_path, capsys):
    assert cli.main(["ops", "--list"]) == 0
    listed = capsys.readouterr().out
    assert "topk_sort" in listed and "matmul_coverage" in listed and "[" not in listed
    out = tmp_path / "o"
    assert cli.main(["ops", "--backend", "torch", "--device", "cpu", "--ops", "matmul,topk_sort,loops",
                     "--level", "quick", "--max-cases", "6", "--out", str(out)]) == 0
    rep = load_json(out / "report.json")
    assert rep["schema"] == "aritheia.ops.v1" and rep["kind"] == "software_stack" and rep["schema_version"] == "1.6"
    t = rep["result"]["totals"]
    assert set(t) == {"systematic", "all"} and t["systematic"].get("PASS")
    assert set(rep["statements"]) == {"systematic", "rounding"} and "general rules" in rep["statements"]["systematic"]
    assert rep["result"]["generator"] == "aritheia-ops-v2"
    assert rep["result"]["ops"]["loops"]["not_applicable"]
    assert all("paper" not in e and "tier" not in e for e in rep["result"]["ops"].values())
    html = (out / "report.html").read_text()
    assert "Systematic shape sweep" in html and "argeted" not in html and "http://" not in html
    assert cli.main(["ops", "--backend", "torch", "--device", "cpu", "--ops", "nope", "--out", str(tmp_path / "x")]) == 2


# ------------------------------------------------------------------ FP8 / INT8 paths (lowp)
def test_lowp_shape_rule_and_generation():
    from agrel_public import lowp
    assert lowp.shape_rule("int8", 5, 30, 9, version=2) == (24, 32, 16)  # rule v2: m a multiple of 8, >= 24
    assert lowp.shape_rule("int8", 5, 30, 9) == (32, 32, 32)             # rule v4
    assert lowp.shape_rule("int8", 5, 30, 9, version=1) == (17, 32, 16)  # rule v1 kept for replay
    assert lowp.shape_rule("fp8_e4m3", 5, 30, 9) == (5, 32, 16)
    op = oc.by_name()["matmul_lowp"]
    pts = [p for p in shapes.sweep(op.axes, "standard") if op.valid(p)]
    assert pts and all(p["k"] % 16 == 0 and p["n"] % 16 == 0 for p in pts)
    assert all(p["m"] % 32 == 0 and p["k"] % 32 == 0 and p["n"] % 32 == 0 for p in pts if p["path"] == "int8")
    for p in [q for q in pts if q["path"] != "fp4_e2m1"][:20]:  # fp4 cases have five inputs: tests/test_fp4_simulator.py
        case = op.make(p, np.random.RandomState(1))
        a, b = case.inputs[0], case.inputs[1]   # FP8 cases carry (a, b^T, scale_a, scale_b)
        if p["path"] == "int8":
            assert np.abs(a).max() <= 127 and (np.abs(a.astype(np.int64)) @ np.abs(b.astype(np.int64))).max() <= 2 ** 31 - 1
        else:
            assert set(np.unique(a)) <= {-1, 0, 1} and (a != 0).sum(axis=1).max() <= 128


def test_lowp_paths_pass_on_cpu_or_are_not_supported_with_a_reason(torch_cpu):
    import torch
    from agrel_public import lowp
    for path in lowp.LOWP_PATHS:
        state, why = lowp.torch_support(torch, "cpu", path)
        assert state in ("SUPPORTED", "UNSUPPORTED") and (state == "SUPPORTED" or why)
    op = oc.by_name()["matmul_lowp"]
    for p in [p for p in shapes.sweep(op.axes, "quick") if op.valid(p)][:6]:
        res = _run(torch_cpu, op, p, "eager")
        assert res["verdict"] in ("PASS", "NOT_APPLICABLE"), res


def test_lowp_missing_api_or_old_gpu_is_unsupported_not_an_error(monkeypatch):
    import types
    from agrel_public import lowp
    fake = types.SimpleNamespace()  # no _int_mm, no _scaled_mm
    assert lowp.torch_support(fake, "cpu", "int8") == ("UNSUPPORTED", "TORCH_HAS_NO__INT_MM")
    assert lowp.torch_support(fake, "cpu", "fp8_e4m3")[0] == "UNSUPPORTED"
    props = types.SimpleNamespace(major=8, minor=6)  # compute capability 8.6
    cuda = types.SimpleNamespace(get_device_properties=lambda i: props)
    fake = types.SimpleNamespace(_scaled_mm=object(), float8_e4m3fn=object(), cuda=cuda, device=lambda d: types.SimpleNamespace(index=0))
    assert lowp.torch_support(fake, "cuda:0", "fp8_e4m3") == ("UNSUPPORTED", "FP8_MATMUL_REQUIRES_COMPUTE_CAPABILITY_8_9")
    props.major, props.minor = 7, 5
    assert lowp.torch_support(fake, "cuda:0", "fp8_e4m3_fast") == ("UNSUPPORTED", "FP8_MATMUL_REQUIRES_COMPUTE_CAPABILITY_8_9")


def test_lowp_paths_are_soak_only_and_not_part_of_the_default_check(tmp_path):
    assert "int8" not in exact.DEFAULT_PRECISIONS and exact.parse_precisions("all") == ["bf16", "fp16", "fp32", "tf32", "fp64"]
    assert exact.parse_precisions("int8,fp8_e4m3") == ["int8", "fp8_e4m3"]
    for kind in rp.KINDS:
        p = rp.plan(5, 2, kind, "int8", "local")
        assert p["op"] == "mm" and p["m"] > 16 and p["k"] % 8 == 0 and p["n"] % 8 == 0
    assert rp.kind_support("cpu", "rich_mantissa", "fp8_e4m3")[0] == "UNSUPPORTED"
    r = rp.run_soak({"seed": 4, "kinds": list(rp.KINDS), "precisions": ["int8", "fp8_e4m3"], "rounds": 6, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    assert r["status"] in ("NO_ANOMALY_OBSERVED",) and r["rounds_failed"] == 0
    table = __import__("agrel_public.coverage", fromlist=["build"]).build({"diagnosis": {}, "native": None}, environment={},
                                                                         precisions=list(exact.DEFAULT_PRECISIONS), n_specs=1)
    rows = {row["path"]: (row["status"], row["reason"]) for row in table["rows"]}
    assert rows["matrix_int8"] == ("NOT_RUN", "AVAILABLE_IN_SOAK_AND_OPS")
    assert rows["matrix_fp4_e2m1"] == ("NOT_RUN", "AVAILABLE_IN_SOAK_AND_OPS")  # Implemented; no compute capability given


# ------------------------------------------------------------------ measured platform behaviour
def test_format_names_never_call_8_bits_fp8():
    from agrel_public import platform_probe as pp
    assert pp.format_name(8) == "bf16 (8 bits)" and pp.format_name(4) == "fp8 e4m3 (4 bits)"
    assert pp.format_name(24) == "fp32 (24 bits)" and pp.format_name(13) == "13 bits"


def test_platform_measurement_on_torch_cpu(torch_cpu):
    from agrel_public import platform_probe as pp
    rows = pp.measure(torch_cpu)
    mm32 = next(r for r in rows if r["path"].startswith("matmul fp32"))
    assert mm32["multiply_bits"] == 24 and mm32["accumulation"].startswith(">= 24") and mm32["algorithm"]["consistent_with_naive"]
    bf = next(r for r in rows if r["path"] == "matmul bf16")
    assert bf["multiply_bits"] == 8 and "declared precision" in bf["conclusion"]
    conv = next(r for r in rows if r["path"] == "conv2d fp32 [pinned]")
    # x86 CPUs run Slow2d (naive); ARM CPUs run Winograd3x3Depthwise for the one-channel 3x3 sets, a transform PyTorch
    # names, so exactness is not provable there and those deviations are recorded, not judged: never "needs attention"
    assert conv["algorithm"]["verdict"] in (pp.CONSISTENT, pp.NON_NAIVE) and not conv.get("attention")
    for k, d in conv["algorithm"]["detail"].items():
        if isinstance(d, dict) and d.get("mismatch_fraction"):
            assert d["library_algorithm"]["backend"] == "Winograd3x3Depthwise"


@pytest.mark.skipif(not HAS_ML, reason="needs ml_dtypes")
def test_lower_measured_precision_is_a_setting_difference_with_the_reason():
    from agrel_public import platform_probe as pp

    class Truncating:  # behaves like JAX's default fp32 matmul on TPU: operands rounded to bf16
        name, modes = "jax", ("jit",)

        def run(self, fn, inputs, mode):
            import ml_dtypes
            a, b = (np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float64) for x in inputs)
            return (a @ b,)
    bits = pp.operand_bits(Truncating(), None, "jit", "matmul", "fp32")
    assert bits == 8 and pp.format_name(bits) == "bf16 (8 bits)"


def test_a_named_transform_makes_a_conv_deviation_precondition_not_met(tmp_path, torch_cpu, monkeypatch):
    """Where PyTorch names a transform algorithm exactness is not provable: the deviation is not judged."""
    from agrel_public import platform_probe as pp

    def rows(backend, modes=None, level="standard"):
        return [{"path": f"conv2d {dt} [{alg}]", "key": pp.path_key("conv", dt, alg), "kind": "conv", "mode": "eager", "declared": dt,
                 "multiply_bits": 24, "multiply_format": "fp32 (24 bits)", "conclusion": "x",
                 "algorithm": {"verdict": pp.NON_NAIVE, "consistent_with_naive": False, "detail": {"unit_data_exact": True}}}
                for dt in oc.MULADD_PATHS for alg in oc.CONV_POLICIES]
    monkeypatch.setattr(pp, "measure", rows)
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Winograd3x3Depthwise", "transform": True, "kernels": []})

    class Rounding:  # deterministic quarter-unit deviation on one element, as Winograd produces on large data
        def __init__(self, inner):
            self.inner, self.name, self.modes, self.x64 = inner, inner.name, inner.modes, inner.x64

        def __getattr__(self, item):
            return getattr(self.inner, item)

        def run(self, fn, inputs, mode):
            outs = list(self.inner.run(fn, inputs, mode))
            o = np.array(outs[0], dtype=np.float64, copy=True)
            o.reshape(-1)[0] += max(1.0, float(np.abs(o).max())) * 2.0 ** -12  # small; the size never decides
            return (o,) + tuple(outs[1:])
    r = orun.run_ops({"ops": ["conv2d"], "level": "quick", "max_cases_per_op": 3, "shrink": False}, Rounding(torch_cpu), tmp_path, lambda e: None)
    counts = r["ops"]["conv2d"]["by_mode"]["eager"]
    assert counts.get("PRECONDITION_NOT_MET") and not counts.get("RESULT_ERROR")
    assert r["status"] != "NUMERICAL_ANOMALY_DETECTED"


def test_soak_bounds_follow_lower_measured_precision_and_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "measure_path", lambda jb, torch, device, path, level="standard": {"path": path, "multiply_bits": 8, "multiply_format": "bf16 (8 bits)",
                                                                             "accumulation_bits": 24, "accumulation": ">= 24 bits"})  # clean, stable
    r = rp.run_soak({"seed": 9, "kinds": ["rich_mantissa"], "precisions": ["fp32"], "rounds": 4, "duration_s": None, "start_round": 0},
                    "cpu", tmp_path, lambda e: None)
    assert r["status"] == "NO_ANOMALY_OBSERVED" and r["measured_precision"][0]["notice"].startswith("measured precision is lower")
    p = rp.plan(9, 0, "rich_mantissa", "fp32", "local", rp.GENERATOR, {"s_in": 8, "s_in_bound": 8})
    assert p["limits"] == {"s_in": 8, "s_in_bound": 8} and p["value_bound"] <= 2 ** 8
    A, B, E = rp.operands(p)
    assert (np.abs(A) @ np.abs(B)).max() <= 255
    assert rp.replay_random({"plan": p}, {"actual": E.astype(np.float64), "input_a_actual": rp.float_operands(p, A, B)[0],
                                          "input_b_actual": rp.float_operands(p, A, B)[1]})["arithmetic_verdict"] == "PASS_OBSERVED"


# ------------------------------------------------------------------ dense scans and per-level point counts
def _points(name, level, device="cpu"):
    op = oc.by_name()[name]
    return orun.shape_points(op, level, "sweep", device)[0]


def test_dense_scans_follow_their_rules():
    ops = oc.by_name()
    g = ops["conv2d_reduce"].grid
    assert g["reduce"] == oc.REDUCE_SUBSETS and len(oc.REDUCE_SUBSETS) == 15 and g["bitcast"] == [False, True]
    assert g["h"] == g["w"] == g["k"] == [1, 2, 3] and g["o"] == [1, 2]
    w = ops["window_reduce"].grid
    assert w["dtype"] == ["fp32", "bf16", "fp16", "int8", "int16"] and w["w"] == shapes.thin_values(513) and w["sw"] == [1, 2, 3, 4]
    s = ops["scatter"].grid
    assert tuple(s["n"]) == oc.INDEX_LENGTHS == (1, 2, 127, 128, 129, 255, 256, 257, 32767, 32768, 32769)
    assert s["lowlevel"] == [False, True] and s["q"] == [1] and s["at"] == list(range(8))
    d = ops["dynamic_slice"].grid
    assert d["h"] == d["w"] == [2] and set(d["H"]) == {1, 2, 127, 128, 129, 255, 256, 257} and d["edge"] == ["low", "high", "random"]
    k = ops["topk_sort"].grid
    assert k["op"] == ["topk", "topk_axis0", "sort", "sort_axis0"] and k["cols"] == [1, 2, 3, 4, 5, 7, 8, 9]
    assert ops["loops"].grid["T"] == [0, 1, 2, 3] and 0 in shapes.Axes(numeric={"T": (0, 9)}).full("T")
    assert ops["loops"].grid["kind"] == ["scan", "fori", "while", "while_constant"]
    assert "cumsum(int32(1.75))" in oc.CONST_KINDS and "cumsum(int32(broadcast constant))" in oc.CONST_KINDS
    assert ops["int64_arith"].grid["which"] == oc.INT64_KINDS and ops["constant_folding"].grid["kind"] == oc.CONST_KINDS


@pytest.mark.parametrize("name", ["conv2d_reduce", "window_reduce", "scatter", "dynamic_slice", "topk_sort", "loops",
                                  "constant_folding", "int64_arith", "matmul", "reduce", "complex_tan_tanh", "approx_topk"])
def test_points_per_level(name):
    q, s, f = (_points(name, lv) for lv in ("quick", "standard", "full"))
    assert len(q) <= len(s) <= len(f) and _points(name, "standard") == s       # more at each level; deterministic
    op = oc.by_name()[name]
    if op.grid:                                                                 # the dense grid in standard and full
        dense = {shapes._key(p) for p in shapes.grid(orun._strip(op.axes, set(op.cross)), {k: v for k, v in op.grid.items() if k not in op.cross})}
        assert dense <= {shapes._key(p) for p in s} and dense <= {shapes._key(p) for p in f}, name


def test_cuda_adds_the_large_scans():
    for name, n_large in (("matmul", 92 + 103), ("matmul_lowp", 68 + 136 + 36 - 2)):  # the rules' and the earlier large points
        assert len(_points(name, "standard", "cuda:0")) - len(_points(name, "standard")) == n_large, name


def test_the_sweep_reaches_every_axis_within_the_case_limit():
    for name in ("matmul", "reduce", "gather", "topk_sort", "conv2d", "embedding_lookup"):
        op = oc.by_name()[name]
        pts = _points(name, "standard")[:64]
        axes = orun._strip(op.axes, set(op.cross))
        for ax in axes.numeric:
            vals = {p[ax] for p in pts}
            assert len(vals) > 1 and max(vals) == max(axes.full(ax)), (name, ax)   # both ends of every axis


def test_type_limit_rules():
    assert oc.int_limits(0, 255) == [0, 1, 2, 127, 128, 129, 253, 254, 255]
    assert oc.int_limits(-128, 127) == [-128, -127, -126, -2, -1, 0, 1, 2, 125, 126, 127]
    c = oc.make_unsigned({"n": 400, "dtype": "uint32"}, np.random.RandomState(0))
    a, b = (x.astype(np.int64) for x in c.inputs)
    lim = set(oc.int_limits(0, 2 ** 32 - 1))
    assert (np.abs(a[:200] - 2 ** 31) <= 2 ** 20).all() and (a[:66] == b[:66]).all()          # the band, a third equal
    assert set(a[200:281].tolist()) == lim and set(b[200:281].tolist()) == lim and (a[200:209] == b[200:209]).all()
    u = oc.make_unpack({"n": 64, "dtype": "int4"}, np.random.RandomState(0)).inputs[0]
    assert set(oc.int_limits(-8, 7)) <= set(u.tolist())
    i = oc.make_int64({"n": 600, "which": "compare"}, np.random.RandomState(0)).inputs[0]
    assert {2 ** 63 - 1, -2 ** 63, 2 ** 31, -2 ** 32 - 1, 2 ** 62 + 1} <= set(i.tolist())
    assert np.array_equal(i[:12], oc.INT64_EARLIER)                               # the earlier values first
    assert oc.broadcast_constant({"n": 4}) % 1 in (0.25, 0.5, 0.75)


def test_scatter_indices_stay_within_the_index_type():
    for n, idx in ((32769, "int16"), (300, "int8"), (257, "uint8")):
        c = oc.make_scatter({"n": n, "q": 17, "op": "set", "idx": idx, "lowlevel": True}, np.random.RandomState(1))
        assert c.inputs[0].size == n and c.inputs[1].max() <= oc.IDX_MAX[idx] and c.expected[0].sum() > 0

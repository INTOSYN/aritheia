"""Apple MLX backend, report.json schema versions and field reference, CUDA TF32 probe-kernel explanation."""
import re
from pathlib import Path

import numpy as np
import pytest

from agrel_public import cli, platform_probe as pp, report_schema as RS
from agrel_public.common import load_json

ROOT = Path(__file__).resolve().parent.parent
try:
    import mlx.core  # noqa: F401
    HAS_MLX = True
except Exception:
    HAS_MLX = False
needs_mlx = pytest.mark.skipif(not HAS_MLX, reason="MLX not installed (optional extra)")


# ------------------------------------------------------------------ report.json schema


def test_check_report_literal_has_the_documented_fields():
    src = (ROOT / "src" / "agrel_public" / "cli.py").read_text()
    i = src.index('"schema": "aritheia.local.v2"')
    block = src[i:src.index('"cards": [],', i)]
    keys = set(re.findall(r'"([a-z_]+)":', block)) - {"requested", "selected", "excluded", "downloaded", "applications_skipped",
                                                        "version", "sha256", "contract", "iterations", "selection_", "layer",
                                                        "steps", "native_blocks", "native_iterations", "probes_only", "no_native",
                                                        "parallel_gpus", "precisions"}
    assert keys <= set(RS.TOP["aritheia.local.v2"]), keys - set(RS.TOP["aritheia.local.v2"])


def test_reports_written_by_the_commands_match_the_schema(tmp_path):
    runs = {
        "stack": ["stack-check", "--device", "cpu", "--probe-groups", "cytology", "--iterations", "1"],
        "soak": ["soak", "--device", "cpu", "--rounds", "2", "--seed", "1", "--precisions", "fp32"],
        "ops": ["ops", "--device", "cpu", "--ops", "matmul", "--level", "quick", "--max-cases", "2"],
    }
    for name, argv in runs.items():
        out = tmp_path / name
        assert cli.main(argv + ["--out", str(out)]) in (0, 1, 2)
        r = load_json(out / "report.json")
        assert r["schema_version"] == RS.VERSIONS[r["schema"]]
        assert set(r) <= set(RS.TOP[r["schema"]]), set(r) - set(RS.TOP[r["schema"]])
        if "cards" in r:
            c = r["cards"][0]
            assert set(c) <= set(RS.CARD) and set(c["coverage"]) <= set(RS.COVERAGE)
            assert all(set(row) <= set(RS.COVERAGE_ROW) for row in c["coverage"]["rows"])
        if r["schema"] == "aritheia.soak.v1":
            assert set(r["result"]) <= set(RS.SOAK_RESULT), set(r["result"]) - set(RS.SOAK_RESULT)
        if r["schema"] == "aritheia.ops.v1":
            assert set(r["result"]) <= set(RS.OPS_RESULT), set(r["result"]) - set(RS.OPS_RESULT)


# ------------------------------------------------------------------ CUDA TF32 probe kernels
def test_kernel_names_are_classified():
    assert pp.classify_kernels(["sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nhwc"]) == "tensor-core"
    assert pp.classify_kernels(["implicit_convolve_sgemm<float, float, 128, 5, 5, 3, 3, 3, 1, false, false, true>"]) \
        == "fp32 SIMT (no tensor cores)"
    assert pp.classify_kernels(["void at::native::vectorized_elementwise_kernel"]) == "unknown"
    assert pp.PROBE_COUT == 64 and pp.PROBE_W == 32


# ------------------------------------------------------------------ MLX
def test_missing_mlx_gives_a_readable_message(monkeypatch, tmp_path, capsys):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "mlx" else real(name, *a))
    for argv in (["ops", "--backend", "mlx", "--device", "gpu"], ["soak", "--backend", "mlx", "--device", "gpu", "--rounds", "1"],
                 ["stack-check", "--backend", "mlx", "--device", "gpu"]):
        assert cli.main(argv + ["--out", str(tmp_path / argv[0])]) == 2
        assert "aritheia[mlx]" in capsys.readouterr().out


def test_mlx_requires_an_explicit_device(tmp_path, capsys):
    pytest.importorskip("mlx.core")
    assert cli.main(["ops", "--backend", "mlx", "--out", str(tmp_path / "x")]) == 2
    assert "--device" in capsys.readouterr().out


@needs_mlx
def test_mlx_backend_facts():
    from agrel_public.backends import MlxBackend
    b = MlxBackend("cpu")
    assert b.name == "mlx" and b.modes == ("compiled", "eager") and b.x64
    assert b.path_support("int8")[1] == "MLX_MATMUL_HAS_NO_INTEGER_TYPES" and b.path_support("tf32")[0] == "UNSUPPORTED"
    x = np.array([1 + 2 ** -40], np.float64)
    assert b.run(lambda a: a * 1, [x], "eager")[0][0] == x[0]  # float64 kept (mx.array alone would make it float32)
    for mode in b.modes:  # lazy evaluation is forced: values are real after run()
        out = b.run(lambda a: (a + 1, a * 2), [np.arange(4, dtype=np.float32)], mode)
        assert np.array_equal(out[0], np.arange(4) + 1) and np.array_equal(out[1], np.arange(4) * 2)
    import mlx.core as mx
    bf = b.run(lambda a: a.astype(mx.bfloat16), [np.array([1.5], np.float32)], "eager")[0]
    assert bf.dtype == np.float32 and bf[0] == 1.5
    info = b.info()
    assert info["mlx"] and info["platform"] == "cpu" and "gpu" in info["available_platforms"] or not mx.metal.is_available()


@needs_mlx
def test_every_operator_resolves_to_an_mlx_builder():
    from agrel_public import mlx_ops
    from agrel_public.ops_runner import suite_catalog
    missing = [op.name for op in suite_catalog("all") if mlx_ops.resolve(op)[0] is None]
    assert not missing, missing


@needs_mlx
def test_mlx_linalg_is_not_applicable_on_the_gpu_device():
    import mlx.core as mx
    if not mx.metal.is_available():
        pytest.skip("no Metal")
    from agrel_public.backends import MlxBackend
    from agrel_public import ops_runner as R
    from agrel_public.ops_runner import suite_catalog
    b = MlxBackend("gpu")
    op = next(o for o in suite_catalog("linalg") if o.name == "la_solve")
    res, _ = R.run_case(b, op, {"n": 8, "kappa": 10.0, "nrhs": 1, "dtype": "fp32"}, 1, "eager")
    assert res["verdict"] == R.NA and "CPU_DEVICE_ONLY" in res["detail"]


@needs_mlx
@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_mlx_exact_operators_pass_or_are_explained(device, tmp_path):
    import mlx.core as mx
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("no Metal")
    from agrel_public.backends import MlxBackend
    from agrel_public import ops_runner as R
    ops = ["matmul", "conv2d", "window_reduce", "reduce", "scatter", "gather", "dynamic_slice", "topk_sort", "casts", "bitcast",
           "data_movement", "embedding_lookup", "segment_sum", "unsigned_compare", "constant_folding"]
    s = R.run_ops({"suite": "exact", "ops": ops, "level": "quick", "platform_probe": False, "max_cases_per_op": 6},
                  MlxBackend(device), tmp_path, lambda e: None)
    assert not s["totals"]["all"].get(R.RESULT_ERROR), [f for f in s["failures"] if f["verdict"] == R.RESULT_ERROR][:3]


@needs_mlx
def test_mlx_integer_floor_divide_is_reported():
    """MLX 0.31.2 integer floor_divide rounds toward zero (both devices); the check reports it."""
    from agrel_public.backends import MlxBackend
    from agrel_public import ops_runner as R
    from agrel_public.ops_runner import suite_catalog
    op = next(o for o in suite_catalog("exact") if o.name == "int32_arith")
    res, _ = R.run_case(MlxBackend("cpu"), op, {"n": 129, "which": "floor_divide"}, R.case_seed("int32_arith", {"n": 129, "which": "floor_divide"}, "sweep"), "eager")
    import mlx.core as mx
    # PASS once MLX floors (0.32.5); on 0.31.2 the truncated quotients match KNOWN-7a, every condition met
    # a single case is still a result error; the registered entry is a candidate until the run's attribution
    assert res["verdict"] == (R.RESULT_ERROR if mx.__version__ == "0.31.2" else R.PASS), res
    assert res["verdict"] != R.RESULT_ERROR or res["known_candidate"]["entry"] == "KNOWN-7a"


@needs_mlx
def test_mlx_platform_measurement_and_precheck():
    import mlx.core as mx
    from agrel_public.backends import MlxBackend
    from agrel_public import arith_precheck as AP
    dev = "gpu" if mx.metal.is_available() else "cpu"
    b = MlxBackend(dev)
    rows = {r["key"]: r for r in pp.measure(b, ["eager"])}
    assert rows["matmul:fp32"]["multiply_bits"] == 24 and rows["matmul:bf16"]["multiply_bits"] == 8
    assert rows["matmul:fp32"]["algorithm"]["verdict"] == pp.CONSISTENT and not rows["matmul:fp32"].get("attention")
    assert AP.check(b, "eager")["verdict"] in (AP.PREMISE_HOLDS, AP.OUTSIDE)


def test_mlx_cpu_warning(monkeypatch):
    import sys
    from types import SimpleNamespace
    fake = SimpleNamespace(metal=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake))
    monkeypatch.setitem(sys.modules, "mlx.core", fake)
    assert "Apple GPU is available" in cli.mlx_platform_warning("cpu") and cli.mlx_platform_warning("gpu") is None


# ------------------------------------------------------------------ shape audit: simulated shape-dependent backends
class FakeJax:
    name, modes, x64, device = "jax", ("jit",), False, "jax:sim"

    def run(self, fn, inputs, mode="jit"):
        return [fn(*inputs)]


def _f32(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def seq_acc_mm(a, b, bits):
    """a @ b with the running sum rounded to `bits` significant bits after every addition (a narrow accumulator)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    acc = np.zeros((a.shape[0], b.shape[1]))
    for k in range(a.shape[1]):
        acc = pp.round_bits(acc + np.outer(a[:, k], b[k]), bits)
    return acc


def narrow_n_mm(a, b):  # like MLX CPU BF16: narrow accumulation only for 2 <= N <= 31 and K > 512 (K != 1024)
    k, n = a.shape[1], b.shape[1]
    if 2 <= n <= 31 and k > 512 and k != 1024:
        return seq_acc_mm(pp.round_bits(a, 8), pp.round_bits(b, 8), 8)
    return _f32(pp.round_bits(a, 8) @ pp.round_bits(b, 8))


def tiny_full_mm(a, b):  # like XLA:TPU default precision: tiny contraction at full fp32, larger products bf16 operands
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape[1] >= 16:
        a, b = pp.round_bits(a, 8), pp.round_bits(b, 8)
    return _f32(a @ b)


def _rows(monkeypatch, fn, declared):
    monkeypatch.setattr(pp, "paths", lambda backend: [
        {"label": f"matmul {declared}", "key": f"matmul:{declared}", "kind": "matmul", "declared": declared, "fn": fn,
         "transform_possible": False}])
    return pp.measure(FakeJax())[0]


def test_audit_narrow_output_accumulation_is_found_and_reported_per_shape(monkeypatch):
    r = _rows(monkeypatch, narrow_n_mm, "bf16")
    assert r["accumulation_bits"] == 8 and r["shape_dependent"] and "SHAPE-DEPENDENT" in r["conclusion"]
    by = {x["shape"]: x["bits"] for x in r["accumulation_by_shape"]}
    assert by["K600 N4"] == 8 and by["K1500 N4"] == 8
    assert min(by["K256 N4"], by["K600 N1"], by["K600 N128"], by["tiny"]) >= 24  # the other shapes are not narrow
    assert pp.accumulation_bits(FakeJax(), narrow_n_mm, "jit", "bf16", shape=("old", 128, 256, 128))[0] >= 24  # a fixed small grid can miss it


def test_audit_tiny_dot_operand_width_is_shape_dependent(monkeypatch):
    r = _rows(monkeypatch, tiny_full_mm, "fp32")
    by = {x["shape"]: x["bits"] for x in r["operand_bits_by_shape"]}
    k_of = {s[0]: s[2] for s in pp.matmul_probe_shapes()}
    assert by["tiny"] == 24 and all(v == (24 if k_of[k] < 16 else 8) for k, v in by.items())   # full fp32 below K = 16
    assert r["multiply_bits"] == 8 and r["shape_dependent"] and "precision-setting difference" in r["conclusion"]
    assert "tiny" in r["measured_on"] and "K1500 N128" in r["measured_on"]


def test_audit_fingerprint_covers_a_narrow_output_with_long_contraction(monkeypatch):
    def narrow_only(a, b):  # deviates only on narrow outputs with K > 512: bf16 operands there
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if 2 <= b.shape[1] <= 31 and a.shape[1] > 512:
            a, b = pp.round_bits(a, 8), pp.round_bits(b, 8)
        return _f32(a @ b)
    alg = pp.classify_algorithm(FakeJax(), narrow_only, "jit", "matmul", reduced_bits=(8, 11))
    assert alg["verdict"] == pp.REDUCED
    dims = [d.get("dims") for d in alg["detail"].values() if isinstance(d, dict) and d.get("mismatch_fraction")]
    assert dims and all(d.startswith("256x600") for d in dims)


def test_audit_precheck_takes_the_worst_vector_length(monkeypatch):
    from agrel_public import arith_precheck as AP
    import math
    erf = np.vectorize(math.erf)

    def exp_sim(x):  # scalar path correctly rounded, vectorised path 6 ulps off
        y = np.exp(x.astype(np.float64)).astype(np.float32)
        if x.size > 1:
            for _ in range(6):
                y = np.nextafter(y, np.float32(np.inf))
        return y
    un = {"exp": exp_sim, "log": lambda x: np.log(x).astype(np.float32), "sin": lambda x: np.sin(x).astype(np.float32),
          "cos": lambda x: np.cos(x).astype(np.float32), "tanh": lambda x: np.tanh(x).astype(np.float32),
          "erf": lambda x: erf(x.astype(np.float64)).astype(np.float32),
          "sigmoid": lambda x: (1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32),
          "sqrt": lambda x: np.sqrt(x).astype(np.float32)}
    monkeypatch.setattr(AP, "_functions", lambda backend: ((lambda a, b: (a / b).astype(np.float32)), un))

    class B:
        name = "numpy"

        def run(self, fn, inputs, mode="eager"):
            return [fn(*[np.asarray(x, np.float32) for x in inputs])]
    r = AP.check(B(), "eager", lengths=(1, 64, 4096))
    assert r["by_length"]["1"]["verdict"] == AP.PREMISE_HOLDS and r["by_length"]["64"]["verdict"] == AP.OUTSIDE
    assert r["verdict"] == AP.OUTSIDE and r["basic_verdict"] == AP.PREMISE_HOLDS  # linalg stays judged


def test_audit_zero_sum_data_for_the_narrowest_width_stays_exact_on_a_narrow_accumulator():
    from agrel_public import random_probes as rp
    for r in range(8):
        p = rp.plan(9, r, "zero_sum", "bf16", "local", limits={"s_acc": 8})
        a, b, want = rp.operands(p)[:3]
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.ndim == 3:
            got = np.stack([seq_acc_mm(a[i], b[i], 8) for i in range(a.shape[0])])
        else:
            got = seq_acc_mm(a, b, 8)
        assert np.array_equal(got, np.asarray(want, np.float64)), r


@needs_mlx
def test_mlx_backends_do_not_share_a_device():
    import mlx.core as mx
    if not mx.metal.is_available():
        pytest.skip("no Metal")
    from agrel_public.backends import MlxBackend
    g = MlxBackend("gpu")
    MlxBackend("cpu")  # sets the process-wide default to cpu; g must still run on the gpu
    seen = []
    g.run(lambda a: seen.append(mx.default_stream(mx.default_device())) or a * 1, [np.ones(4, np.float32)], "eager")
    assert "gpu" in str(seen[0]).lower()

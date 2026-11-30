"""Block-scaled FP4 (E2M1) path, tested against a NumPy simulator of the interface (compute capability 10.0 and
newer). No such GPU is used."""
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agrel_public import coverage, exact, fp4, lowp, ops_catalog as oc, random_probes as rp

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ encoding and layout
def test_code_table_pack_and_scale_count():
    assert list(fp4.CODE2 / 2.0) == [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]
    codes = np.random.RandomState(1).randint(0, 16, size=(5, 64)).astype(np.uint8)
    assert np.array_equal(fp4.unpack(fp4.pack(codes)), codes) and fp4.pack(codes).shape == (5, 32)
    assert fp4.n_scales(300, 160) == 4608 and fp4.n_scales(1, 32) == 128 * 4 and fp4.n_scales(129, 96) == 256 * 8


def test_scale_layout_hits_exactly_one_row_block():  # the measured check: set one position, exactly one (row, block) changes
    M, K = 300, 160
    idx = fp4.scale_index(M, K)
    assert len(set(idx.ravel())) == idx.size and idx.max() < fp4.n_scales(M, K)
    rng = np.random.RandomState(11)
    for r, b in zip(rng.randint(0, M, 6), rng.randint(0, K // 16, 6)):
        cA = np.zeros((M, K), np.uint8)
        cBt = np.zeros((16, K), np.uint8)
        cA[:, b * 16], cBt[:, b * 16] = 2, 2
        sa = np.ones(fp4.n_scales(M, K), np.float32)
        sa[idx[r, b]] = 2.0
        o = fp4.simulate(fp4.pack(cA), fp4.pack(cBt), sa, np.ones(fp4.n_scales(16, K), np.float32))[:, 0]
        assert o[r] == 2.0 and (o != 1.0).sum() == 1


SHAPES = [(1, 32, 16), (3, 64, 16), (127, 96, 32), (128, 160, 48), (129, 288, 144), (300, 608, 16), (200, 320, 144)]


@pytest.mark.parametrize("kind,mode,out", [(k, m, o) for k, m, o in itertools.product(rp.KINDS, fp4.SCALE_MODES, ("fp32", "bf16"))
                                           if o == "fp32" or k == "rich_mantissa"])
def test_generator_matches_the_simulated_device(kind, mode, out):
    rng = np.random.RandomState(hash((kind, mode, out)) % 2 ** 31)
    for m, k, n in SHAPES:
        if kind == "zero_sum":
            k = max(k, -(-((n // 16 + (n // 16) % 2 + 2) * 16) // 32) * 32)
        g = fp4.generate({"m": m, "k": k, "n": n, "kind": kind, "seed32": int(rng.randint(2 ** 31)), "scale_mode": mode, "out_dtype": out})
        assert g["sum_abs_max"] <= fp4.BOUND
        assert np.array_equal(fp4.sim_execute(g)[0], g["expected"]), (m, k, n)
        if kind == "zero_sum":  # the answer is the small target although the partial sums are large
            assert np.abs(g["expected"]).max() <= 6 * 2.0 ** sum(g["global"]) and g["sum_abs_max"] > np.abs(g["units"]).max()


def test_rich_data_use_every_code_and_scales_vary():
    g = fp4.generate({"m": 200, "k": 320, "n": 144, "kind": "rich_mantissa", "seed32": 21, "scale_mode": "block_global"})
    assert set(np.unique(g["codes_a"])) == set(range(16)) and len(np.unique(g["exp_a"])) == 5 and g["global"] != (0, 0)


def test_the_bound_is_what_makes_it_exact():
    """Over the bound the simulated fp32 accumulator loses the smallest unit, as measured (4,718,556.25 -> .0)."""
    k = 131072
    cA = np.full((1, k), 7, np.uint8)
    cBt = np.full((16, k), 7, np.uint8)
    cA[:, 0] = cBt[:, 0] = 1
    want = (fp4.CODE2[cA] / 2.0) @ (fp4.CODE2[cBt] / 2.0).T
    got = fp4.simulate(fp4.pack(cA), fp4.pack(cBt), np.ones(fp4.n_scales(1, k), np.float32), np.ones(fp4.n_scales(16, k), np.float32))
    assert want[0, 0] == 4718556.25 and got[0, 0] == 4718556.0


def test_simulator_errors_carry_the_measured_texts():
    a = fp4.pack(np.zeros((16, 48), np.uint8))
    with pytest.raises(fp4.SimError, match="CUBLAS_STATUS_NOT_SUPPORTED"):
        fp4.simulate(a, a, np.ones(fp4.n_scales(16, 48), np.float32), np.ones(fp4.n_scales(16, 48), np.float32))
    b = fp4.pack(np.zeros((8, 32), np.uint8))
    with pytest.raises(fp4.SimError, match="must be divisible by 16"):
        fp4.simulate(fp4.pack(np.zeros((16, 32), np.uint8)), b, np.ones(512, np.float32), np.ones(512, np.float32))
    assert lowp.interface_error(fp4.SimError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling x")).startswith(
        "LOWP_INTERFACE_REJECTED_ARGUMENTS")


# ------------------------------------------------------------------ soak
def test_soak_plans_follow_the_rule_and_cross_the_padding_boundaries():
    plans = [rp.plan(7, r, kind, "fp4_e2m1", "cuda") for r in range(400) for kind in rp.KINDS]
    assert all(p["k"] % 32 == 0 and p["n"] % 16 == 0 and p["batch"] == 1 and p["op"] == "mm" for p in plans)
    ms, nbs = [p["m"] for p in plans], [p["k"] // 16 for p in plans]
    assert 1 in ms and any(m < 128 for m in ms) and any(m > 128 for m in ms) and any(m & (m - 1) for m in ms)
    assert any(b < 4 for b in nbs) and any(b > 4 and b % 4 for b in nbs)
    rich = [p for p in plans if p["kind"] == "rich_mantissa"]
    assert {p["scale_mode"] for p in rich} == set(fp4.SCALE_MODES) and {p["out_dtype"] for p in rich} == {"fp32", "bf16"}
    assert all(p["out_dtype"] == "fp32" for p in plans if p["kind"] != "rich_mantissa")
    assert all(p["scale_mode"] == "ones" for p in plans if p["kind"] == "signed_unit")


def _sim_soak(monkeypatch, fault=None):
    monkeypatch.setattr(lowp, "fp4_support", lambda torch, device: ("SUPPORTED", None))

    def execute(torch, device, gen, repeats=1):
        outs = fp4.sim_execute(gen, repeats)
        if fault:
            outs = [fault(o) for o in outs]
        return outs
    monkeypatch.setattr(fp4, "torch_execute", execute)
    monkeypatch.setattr(fp4, "torch_readback", lambda torch, device, gen: (gen["a_values"], gen["b_values"]))


def test_soak_fp4_all_three_kinds_pass_on_the_simulator(tmp_path, monkeypatch):
    _sim_soak(monkeypatch)
    r = rp.run_soak({"seed": 5, "kinds": list(rp.KINDS), "precisions": ["fp4_e2m1"], "rounds": 30, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    assert r["status"] == "NO_ANOMALY_OBSERVED" and r["rounds_failed"] == 0 and r["rounds_error"] == 0
    cells = {c["kind"]: c for c in r["cells"].values()}
    assert set(cells) == set(rp.KINDS) and all(c["passed"] > 0 for c in cells.values())


def test_soak_fp4_detects_one_wrong_value_and_replays(tmp_path, monkeypatch):
    def flip(o):
        o = o.copy()
        o.flat[0] += 0.25
        return o
    _sim_soak(monkeypatch, fault=flip)
    r = rp.run_soak({"seed": 5, "kinds": ["rich_mantissa"], "precisions": ["fp4_e2m1"], "rounds": 4, "duration_s": None,
                     "start_round": 0}, "cpu", tmp_path, lambda e: None)
    assert r["status"] == "NUMERICAL_ANOMALY_DETECTED" and r["rounds_failed"] == 4
    from agrel_public.exact import replay_failure
    rep = replay_failure(tmp_path / r["failures"][0]["evidence"])
    assert rep["arithmetic_verdict"] == "FAIL_NUMERICAL"


def test_fp4_is_not_a_default_or_check_path():
    assert "fp4_e2m1" not in exact.DEFAULT_PRECISIONS and "fp4_e2m1" in exact.LOWP_PATHS
    assert exact.parse_precisions("fp4_e2m1") == ["fp4_e2m1"]


# ------------------------------------------------------------------ ops
def test_ops_fp4_cases_pass_on_the_simulator():
    op = next(o for o in oc.catalog() if o.name == "matmul_lowp")
    n_cases = 0
    for m, k, n in SHAPES:
        p = {"m": m, "k": k, "n": n, "path": "fp4_e2m1"}
        if not op.valid(p):
            continue
        case = op.make(p, np.random.RandomState(m + k + n))
        a, bt, sa, sb, gl = case.inputs
        _, mode = oc.fp4_case_params(p)
        got = fp4.simulate(a, bt, sa, sb, gl if mode == "block_global" else None)
        assert np.array_equal(got, case.expected[0]), case.desc
        n_cases += 1
    assert n_cases >= 5 and not op.valid({"m": 8, "k": 48, "n": 16, "path": "fp4_e2m1"})


# ------------------------------------------------------------------ unsupported everywhere else, with the reason
def _torch(cc=(8, 6), has=True):
    F = SimpleNamespace(scaled_mm=lambda *a, **k: None, ScalingType=SimpleNamespace(BlockWise1x16=2),
                        SwizzleType=SimpleNamespace(SWIZZLE_32_4_4=1))
    t = SimpleNamespace(nn=SimpleNamespace(functional=F), float8_e4m3fn=1, __version__="2.13.0+cu130",
                        device=lambda d: SimpleNamespace(index=0),
                        cuda=SimpleNamespace(get_device_properties=lambda i: SimpleNamespace(major=cc[0], minor=cc[1])))
    if has:
        t.float4_e2m1fn_x2 = 1
    return t


def test_static_support_reasons():
    assert fp4.torch_static_support(_torch(), "cpu") == ("UNSUPPORTED", fp4.REASON_DEVICE)
    state, why = fp4.torch_static_support(_torch((8, 6)), "cuda:0")
    assert state == "UNSUPPORTED" and why == "FP4_REQUIRES_COMPUTE_CAPABILITY_10_0 (this GPU: 8.6)"
    assert fp4.torch_static_support(_torch((8, 9)), "cuda:0")[1].endswith("(this GPU: 8.9)")
    assert fp4.torch_static_support(_torch((12, 0), has=False), "cuda:0")[1].startswith(fp4.REASON_TORCH)
    assert fp4.torch_static_support(_torch((12, 0)), "cuda:0") == ("SUPPORTED", None)


def test_coverage_row_states_why_fp4_cannot_run():
    rows = lambda card, ss=False: {r["path"]: r for r in coverage.build(card, environment={}, precisions=["bf16"],  # noqa: E731
                                                                         n_specs=1, software_stack=ss)["rows"]}
    r = rows({"diagnosis": {}, "native": None, "compute_capability": "8.6"})["matrix_fp4_e2m1"]
    assert r["status"] == "UNSUPPORTED" and "8.6" in r["reason"] and r["label"].startswith("Matrix FP4 E2M1")
    assert rows({"diagnosis": {}, "native": None}, ss=True)["matrix_fp4_e2m1"]["reason"] == fp4.REASON_DEVICE
    assert "matrix_fp4" not in rows({"diagnosis": {}, "native": None, "compute_capability": "8.9"})


def test_jax_and_mlx_say_fp4_is_not_theirs():
    assert lowp.jax_support(None, "fp4_e2m1") == ("UNSUPPORTED", fp4.REASON_DEVICE)
    from agrel_public import mlx_ops
    assert mlx_ops.mlx_lowp({"path": "fp4_e2m1"}, None).startswith("MLX_HAS_NO_BLOCK_SCALED_FP4")


# ------------------------------------------------------------------ platform measurement row
def test_platform_row_on_the_simulator_and_a_faulty_decoder():
    row = fp4.measure(fp4.simulate)
    assert row["multiply_format"] == "fp4 e2m1 (2 bits)" and row["accumulation_bits"] == 24 and not row.get("attention")
    assert len(row["accumulation_by_shape"]) == len(fp4.MEASURE_SHAPES) and "K1504 N128" in row["measured_on"]

    def bad(a, bt, sa, sb, glob=None, out_dtype="fp32"):
        o = fp4.simulate(a, bt, sa, sb, glob, out_dtype)
        if o.shape[0] > 7:
            o[7, 0] = 5.0  # code 7 should be 6 (decode check: row i holds code i)
        return o
    assert any("operand decoding" in x for x in fp4.measure(bad)["attention"])


def test_ops_fp4_cuda_points_cover_every_kind_and_scale_mode_and_pass_on_the_simulator():
    op = next(o for o in oc.catalog() if o.name == "matmul_lowp")
    seen = set()
    for q in [q for q in op.cuda_points if q["path"] == "fp4_e2m1"]:  # FP8 points follow (tests/test_seed_budget_fp8_and_isolation.py)
        case = op.make(dict(q), np.random.RandomState(q["m"]))
        kind, mode = oc.fp4_case_params(q)
        seen.add((kind, mode))
        a, bt, sa, sb, gl = case.inputs
        assert np.array_equal(fp4.simulate(a, bt, sa, sb, gl if mode == "block_global" else None), case.expected[0]), q
    assert len(seen) == 9 and op.cuda_budget >= max(q["m"] * q["k"] * q["n"] for q in op.cuda_points)


# ------------------------------------------------------------------ split-K reduction, soak limits, passthrough devices
def test_split_k_reduction_is_measured_both_ways_and_named(monkeypatch):
    """Simulated cuBLAS: with allow_bf16_reduced_precision_reduction (PyTorch default True) split-K halves are reduced
    at BF16 width; with it off, in FP32. Both settings are measured, so soak does not weaken its zero-sum data."""
    from agrel_public import platform_probe as pp
    flags = SimpleNamespace(allow_bf16_reduced_precision_reduction=True, allow_fp16_reduced_precision_reduction=True)
    fake_torch = SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=flags)), __version__="sim")

    def mm(a, b):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        k = a.shape[1]
        if k >= 256 and flags.allow_bf16_reduced_precision_reduction:  # two split-K halves, reduced at bf16 width
            h = k // 2
            return pp.round_bits(pp.round_bits(a[:, :h] @ b[:h], 8) + pp.round_bits(a[:, h:] @ b[h:], 8), 8)
        return (a @ b).astype(np.float32).astype(np.float64)

    class B:
        name, device, torch, modes = "torch", "cuda:0", fake_torch, ("eager",)

        def run(self, fn, inputs, mode="eager"):
            return [fn(*inputs)]
    monkeypatch.setattr(pp, "paths", lambda backend: [{"label": "matmul bf16", "key": "matmul:bf16", "kind": "matmul",
                                                       "declared": "bf16", "fn": mm, "transform_possible": False}])
    monkeypatch.setattr(pp, "cuda_conv_kernels", lambda backend: {"kernels": [], "classification": "unknown"})
    row = next(r for r in pp.measure(B()) if r.get("key") == "matmul:bf16")
    assert row["accumulation_bits"] in (8, 9) and row["accumulation_bits_reduced_reduction_off"] >= 24  # pair placements: 8
    assert "accumulation_kernels_by_shape" in row  # narrow shapes get their kernels recorded (unknown here: no profiler)
    assert "allow_bf16_reduced_precision_reduction" in row["conclusion"] and not row.get("attention")
    assert flags.allow_bf16_reduced_precision_reduction is True  # restored


def test_zero_sum_keeps_the_24_bit_strength_when_only_the_default_mode_is_narrow():
    lim = {"s_acc_default": 9}  # soak limits: default mode narrow, pinned-off mode 24 bits (no s_acc)
    assert rp.bounds("zero_sum", "bf16", lim)["S1_max"] == 8388575  # the default mode would give 223
    assert rp.bounds("rich_mantissa", "bf16", lim)["S_max"] == 255 and rp.bounds("rich_mantissa", "fp16", {"s_acc_default": 12})["S_max"] == 2047
    assert rp.bounds("zero_sum", "bf16", {"s_acc": 9})["S1_max"] == 223  # the default-mode measurement


def test_accelerator_detection_never_imports_jax(monkeypatch):
    import builtins
    import sys
    from agrel_public import cli
    real = builtins.__import__

    def guard(name, *a, **k):
        if name == "jax" or name.startswith("jax."):
            raise AssertionError("jax imported: that would initialise (and occupy) a TPU")
        return real(name, *a, **k)
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.setattr(builtins, "__import__", guard)
    import glob
    import importlib.util
    monkeypatch.setattr(glob, "glob", lambda pat: ["/dev/accel0"] if "accel" in pat else [])
    real_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "libtpu" else real_spec(n, *a))
    assert cli.accelerators_present()[:1] == ["tpu"]
    assert "TPU" in cli.jax_platform_warning("cpu")


def test_worker_pins_the_jax_cpu_platform_before_jax_loads():
    src = (ROOT / "src" / "agrel_public" / "worker.py").read_text()
    i = src.index('os.environ["JAX_PLATFORMS"] = "cpu"')
    assert i < src.index("jax_probes_mode(job, out)", i) and 'job.get("platform") == "cpu"' in src[i - 200:i]


@pytest.mark.parametrize("argv", [["soak", "--device", "tpu", "--rounds", "1"], ["ops", "--device", "tpu"],
                                  ["stack-check", "--device", "tpu"]])
def test_torch_tpu_device_without_a_tpu_backend_gives_pytorchs_reason(argv, tmp_path, capsys):
    """PyTorch device names pass through (TorchTPU); where the device is not usable, the library's reason is shown
    (there is no TPU_IS_JAX_ONLY refusal)."""
    from agrel_public import cli
    assert cli.main(argv + ["--out", str(tmp_path / "x")]) == 2
    out = capsys.readouterr().out
    assert "TPU_IS_JAX_ONLY" not in out and "PyTorch" in out and "'tpu'" in out


def test_precheck_length_one_uses_many_separate_calls(monkeypatch):
    from agrel_public import arith_precheck as AP
    import math
    erf = np.vectorize(math.erf)
    seen = []

    def exp_bad_scalar(x):  # wrong by 6 ulps for any single value
        seen.append(x.size)
        y = np.exp(x.astype(np.float64)).astype(np.float32)
        for _ in range(6):
            y = np.nextafter(y, np.float32(np.inf))
        return y
    un = {"exp": exp_bad_scalar, "log": lambda x: np.log(x).astype(np.float32), "sin": lambda x: np.sin(x).astype(np.float32),
          "cos": lambda x: np.cos(x).astype(np.float32), "tanh": lambda x: np.tanh(x).astype(np.float32),
          "erf": lambda x: erf(x.astype(np.float64)).astype(np.float32),
          "sigmoid": lambda x: (1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32),
          "sqrt": lambda x: np.sqrt(x).astype(np.float32)}
    monkeypatch.setattr(AP, "_functions", lambda backend: ((lambda a, b: (a / b).astype(np.float32)), un))

    class B:
        name = "numpy"

        def run(self, fn, inputs, mode="eager"):
            return [fn(*[np.asarray(x, np.float32) for x in inputs])]
    r = AP.check(B(), "eager", lengths=(1,))
    assert r["by_length"]["1"]["verdict"] == AP.OUTSIDE and r["by_length"]["1"]["items"]["exp"]["n"] == AP.SINGLE_CALLS
    assert set(seen) == {1}


def test_environment_records_backend_versions():
    from agrel_public.capabilities import execution_stack
    env = execution_stack()
    assert {"mlx", "mlx-metal", "jax", "jaxlib"} <= set(env)


def test_terminal_line_names_the_setting_both_values_and_the_narrow_shape():
    from agrel_public import ops_cli
    row = {"accumulation_by_shape": [{"shape": "K256 N4", "dims": "128x256x4", "bits": 12}, {"shape": "K600 N4", "dims": "128x600x4", "bits": 24}],
           "operand_bits_by_shape": [{"shape": "tiny", "dims": "10x1x1", "bits": 11}]}
    assert ops_cli.narrow_shapes(row) == "accumulation 12 bits on K256 N4 (128x256x4), 24 elsewhere"
    lines = []
    import agrel_public.ops_cli as oc_
    real = oc_._say
    oc_._say = lines.append
    try:
        oc_.display({"result": {"backend": {}, "totals": {}, "ops": {}, "platform": [dict(row, path="matmul fp16", mode="eager",
                     declared="fp16", multiply_format="fp16 or tf32 (11 bits)", accumulation=">= 12 bits", accumulation_bits=12,
                     accumulation_bits_reduced_reduction_off=24, conclusion="multiplies use the declared precision", shape_dependent=True)]},
                     "statements": {"systematic": ""}, "label": ""})
    finally:
        oc_._say = real
    line = next(x for x in lines if "matmul fp16" in x)
    assert "allow_fp16_reduced_precision_reduction=True" in line and ">= 24 bits with it off" in line and "K256 N4" in line

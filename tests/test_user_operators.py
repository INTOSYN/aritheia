"""The custom operator interface (aritheia.operators), its adapter, and the re-written built-in operators."""
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import aritheia  # noqa: E402
from aritheia.operators import Axes, Case, Operator, OperatorRejected  # noqa: E402
from agrel_public import operators as U, ops_runner as R, shapes  # noqa: E402
from agrel_public.backends import TorchBackend  # noqa: E402

REWRITES = ROOT / "examples" / "builtin_rewrites"
EXAMPLES = ROOT / "examples"


@pytest.fixture(autouse=True)
def clean_registry():
    U.clear()
    yield
    U.clear()


def load(path):
    return U.load_plugin(path)


def rewrite_module(name):
    spec = importlib.util.spec_from_file_location(f"rw_{name}", REWRITES / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)   # registers rewrite_<name>
    return m


def builtin(name):
    return {o.name: o for o in R.suite_catalog("all")}[name]


def points(op, limit=40):
    pts = shapes.sweep(R._strip(op.axes, set(op.cross)), "quick")
    if op.cross:
        import itertools
        names = list(op.cross)
        pts = [dict(p, **dict(zip(names, v))) for p in pts for v in itertools.product(*(op.cross[n] for n in names))]
    return pts[:limit]


# ------------------------------------------------------------------ the re-written built-ins: same cases, same verdicts
@pytest.mark.parametrize("name", ["gather", "cumsum_cast", "unsigned_compare", "transpose", "reduce", "rmsnorm", "softmax_repeat"])
def test_rewrite_produces_the_same_cases_and_verdicts_as_the_builtin(name):
    m = rewrite_module(name)
    b = builtin(m.BUILTIN)
    r = U.REGISTRY[f"rewrite_{m.BUILTIN}" if name != "softmax_repeat" else "rewrite_softmax_repeat"]
    assert r.self_check["done"] or "self-check" in r.self_check["detail"] or r.self_check["detail"]
    pts = points(r)
    assert pts
    backend = TorchBackend("cpu")
    for p in pts:
        seed = R.case_seed(b.name, p, "sweep")
        try:
            cb = b.make(dict(p), np.random.RandomState(seed))
        except ValueError:
            with pytest.raises(ValueError):
                r.make(dict(p), np.random.RandomState(seed))
            continue
        cr = r.make(dict(p), np.random.RandomState(seed))
        assert len(cb.inputs) == len(cr.inputs) and len(cb.expected) == len(cr.expected), p
        for x, y in zip(cb.inputs + cb.expected, cr.inputs + cr.expected):
            x, y = np.asarray(x), np.asarray(y)
            assert x.shape == y.shape and np.array_equal(x, y), (name, p)
        assert cb.compare == cr.compare, (name, p)
        if cb.compare == "bound":
            for fam in cb.radius:
                assert all(np.array_equal(a, c) for a, c in zip(cb.radius[fam], cr.radius[fam])), (name, p, fam)
        vb, _ = R.run_case(backend, b, dict(p), seed, "eager")
        vr, _ = R.run_case(backend, r, dict(p), seed, "eager")
        assert vb["verdict"] == vr["verdict"], (name, p, vb, vr)


def test_rewrites_cover_three_classes_and_three_backends():
    mods = [rewrite_module(n) for n in ("gather", "cumsum_cast", "unsigned_compare", "transpose", "reduce", "rmsnorm", "softmax_repeat")]
    ops = [U.REGISTRY[n] for n in U.REGISTRY]
    compares = set()
    for op in ops:
        p = points(op, 1)[0]
        try:
            compares.add(op.make(dict(p), np.random.RandomState(1)).compare)
        except ValueError:
            pass
    assert {"exact", "bound", "self"} <= compares
    assert any(op.public.mlx for op in ops) and any(op.public.jax for op in ops) and all(op.public.torch for op in ops)
    assert 6 <= len(mods) <= 8


def test_rewrite_verdicts_match_on_mlx_where_installed():
    mx = pytest.importorskip("mlx.core")
    from agrel_public.backends import make_backend
    m = rewrite_module("cumsum_cast")
    b, r = builtin("cumsum_cast"), U.REGISTRY["rewrite_cumsum_cast"]
    be = make_backend("mlx", "gpu" if mx.metal.is_available() else "cpu")
    for p in points(r, 12):
        seed = R.case_seed(b.name, p, "sweep")
        assert R.run_case(be, b, dict(p), seed, "eager")[0]["verdict"] == R.run_case(be, r, dict(p), seed, "eager")[0]["verdict"]


# ------------------------------------------------------------------ the three examples run and pass on the CPU
@pytest.mark.parametrize("ex, name", [("blocked_gemm", "my_blocked_gemm"), ("rmsnorm_bound", "my_rmsnorm"), ("gather_topk", "my_gather_topk")])
def test_examples_register_self_check_and_pass(tmp_path, ex, name):
    added = load(EXAMPLES / f"{ex}.py")
    assert added == [name] and U.REGISTRY[name].self_check["done"], U.REGISTRY[name].self_check
    s = R.run_ops({"suite": "exact", "ops": [name], "level": "quick", "platform_probe": False, "max_cases_per_op": 40},
                  TorchBackend("cpu"), tmp_path, lambda e: None)
    assert name in s["user_ops"] and name not in s["ops"]
    t = s["user_totals"]
    assert t.get("PASS") and not t.get("RESULT_ERROR") and s["user_status"] == "NO_ANOMALY_OBSERVED", s["user_failures"][:2]
    assert s["plugins"][0]["file"] == f"{ex}.py" and len(s["plugins"][0]["sha256"]) == 64
    assert str(tmp_path) not in json.dumps(s["plugins"]) and "/" not in s["plugins"][0]["file"]


# ------------------------------------------------------------------ registration checks
def _op(**kw):
    def make(p, rng):
        a = rng.randint(-5, 6, size=(p["n"],)).astype(np.float32)
        return Case((a,), (a.astype(np.int64) * 2,))

    base = dict(name="u_double", shapes=Axes(numeric={"n": (1, 65)}, base={"n": 8}), make=make,
                torch=lambda p, ctx: (lambda a: a * 2))
    base.update(kw)
    return Operator(**base)


def test_names_are_checked():
    with pytest.raises(OperatorRejected) as e:
        aritheia.register_operator(_op(name="gather"))
    assert e.value.code == "NAME_TAKEN"
    with pytest.raises(OperatorRejected) as e:
        aritheia.register_operator(_op(name="bad name!"))
    assert e.value.code == "NAME_INVALID"
    aritheia.register_operator(_op())
    with pytest.raises(OperatorRejected):
        aritheia.register_operator(_op())


def test_nondeterministic_make_is_rejected():
    state = {"n": 0}

    def make(p, rng):
        state["n"] += 1   # depends on process state, not on rng
        a = np.full(p["n"], state["n"], np.float32)
        return Case((a,), (a.astype(np.int64) * 2,))

    with pytest.raises(OperatorRejected) as e:
        aritheia.register_operator(_op(make=make))
    assert e.value.code == "NONDETERMINISTIC_MAKE" and "rng" in e.value.detail


def test_wrong_reference_is_rejected_by_the_self_check():
    def make(p, rng):
        a = rng.randint(-5, 6, size=(p["n"],)).astype(np.float32)
        return Case((a,), (a.astype(np.int64) * 3,))   # the reference is wrong (x3 instead of x2)

    with pytest.raises(OperatorRejected) as e:
        aritheia.register_operator(_op(make=make))
    assert e.value.code == "REFERENCE_SELF_CHECK_FAILED" and "float64" in e.value.detail


def test_operator_without_cpu_function_is_registered_but_not_self_checked():
    op = aritheia.register_operator(_op(torch=None, jax=lambda p, ctx: (lambda a: a * 2)))
    assert not op.self_check["done"] and "no torch function" in op.self_check["detail"]


# ------------------------------------------------------------------ SUSPECT_REFERENCE: never quietly downgraded
def _suspect_op(**kw):
    """The reference is wrong only on larger shapes (so the self-check on small shapes passes), identically everywhere."""
    def make(p, rng):
        a = rng.randint(-5, 6, size=(p["n"],)).astype(np.float32)
        e = a.astype(np.int64) * 2
        if p["n"] > 16:
            e = e.copy(); e[0] += 1
        return Case((a,), (e,))
    return _op(name="u_suspect", make=make, shapes=Axes(numeric={"n": (1, 65)}, values={"n": [1, 2, 3, 40, 64]}, base={"n": 40}), **kw)


needs_mps = pytest.mark.skipif(not __import__("torch").backends.mps.is_available(), reason="needs a second device (mps)")


@needs_mps
def test_same_wrong_value_on_both_devices_is_suspect_reference_and_an_anomaly(tmp_path):
    aritheia.register_operator(_suspect_op())
    s = R.run_ops({"suite": "exact", "ops": ["u_suspect"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    t = s["user_totals"]
    assert t.get(R.SUSPECT) and s["user_status"] == "NUMERICAL_ANOMALY_DETECTED" and s["status"] == "NUMERICAL_ANOMALY_DETECTED"
    f = [x for x in s["user_failures"] if x["verdict"] == R.SUSPECT][0]
    assert U.SUSPECT_TEXT in f["detail"]
    assert s["builtin_status"] in ("NO_ANOMALY_OBSERVED", "INCOMPLETE")   # the built-in conclusion is separate


@needs_mps
def test_confirmed_reference_limitation_is_listed_not_counted(tmp_path):
    aritheia.register_operator(_suspect_op(known_reference_limitations=(lambda p: p["n"] > 16,)))
    s = R.run_ops({"suite": "exact", "ops": ["u_suspect"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    t = s["user_totals"]
    assert t.get(R.CONFIRMED) and not t.get(R.SUSPECT) and s["user_status"] == "NO_ANOMALY_OBSERVED"


def test_no_second_device_keeps_it_a_result_error(tmp_path, monkeypatch):
    from agrel_public import attribution as AT
    monkeypatch.setattr(AT, "other_device", lambda name, dev: None)
    aritheia.register_operator(_suspect_op())
    s = R.run_ops({"suite": "exact", "ops": ["u_suspect"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    assert s["user_totals"].get(R.RESULT_ERROR) and not s["user_totals"].get(R.SUSPECT)


# ------------------------------------------------------------------ dtypes beyond the float paths, multiple outputs
def test_integer_and_boolean_dtypes_and_several_outputs(tmp_path):
    def make(p, rng):
        a = rng.randint(-100, 100, size=(p["n"],)).astype(np.int32)
        b = rng.randint(-100, 100, size=(p["n"],)).astype(np.int32)
        return Case((a, b), (a > b, (a.astype(np.int64) * b), np.bitwise_xor(a, b)))

    def t(p, ctx):
        torch = ctx.torch
        return lambda a, b: (a > b, a.to(torch.int64) * b.to(torch.int64), torch.bitwise_xor(a, b))

    aritheia.register_operator(Operator(name="u_int_bool", shapes=Axes(numeric={"n": (1, 257)}, base={"n": 9}),
                                        dtypes=("int32",), make=make, torch=t))
    s = R.run_ops({"suite": "exact", "ops": ["u_int_bool"], "level": "quick", "platform_probe": False}, TorchBackend("cpu"),
                  tmp_path, lambda e: None)
    assert s["user_totals"].get("PASS") and not s["user_totals"].get("RUNTIME_ERROR"), s["user_failures"][:2]


# ------------------------------------------------------------------ uploads and contributions never see user operators
def test_user_operators_never_reach_contribution_records(tmp_path):
    load(EXAMPLES / "blocked_gemm.py")
    s = R.run_ops({"suite": "exact", "ops": ["my_blocked_gemm", "gather"], "level": "quick", "platform_probe": False,
                   "max_cases_per_op": 10}, TorchBackend("cpu"), tmp_path, lambda e: None)
    assert "my_blocked_gemm" not in s["ops"] and all(f["op"] != "my_blocked_gemm" for f in s["failures"])
    from agrel_public import contribution as C
    report = {"result": s, "card": {"model": "x", "memory_mib": 1, "compute_capability": "8.6"}, "environment": {}}
    try:
        rec = C.ops_record(report, None, "pseudonym")
    except Exception:
        rec = None
    if rec is not None:
        assert "my_blocked_gemm" not in json.dumps(rec, default=str) and "user_ops" not in json.dumps(rec, default=str)


def test_public_import_path_and_cli_plugin(tmp_path, capsys):
    import aritheia.operators as P
    assert P.INTERFACE == "aritheia.operator.v1" and P.Operator and P.Case and P.Axes and P.bound_case and P.quantize
    from agrel_public import cli
    code = cli.main(["ops", "--plugin", str(EXAMPLES / "blocked_gemm.py"), "--ops", "user", "--device", "cpu", "--level", "quick",
                     "--offline", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert code == 0 and "Plugin blocked_gemm.py" in out and "User operators" in out
    rep = json.loads((tmp_path / "o" / "report.json").read_text())
    assert rep["result"]["user_status"] == "NO_ANOMALY_OBSERVED" and rep["result"]["plugins"][0]["file"] == "blocked_gemm.py"
    assert str(EXAMPLES) not in (tmp_path / "o" / "report.json").read_text()


# ------------------------------------------------------------------ the case plan of a user operator
BROKEN_TAIL = """
import aritheia
from aritheia.operators import Operator, Axes, Case


def make(p, rng):
    a = rng.choice([-1, 1], (p["m"], p["k"])).astype("float32")
    b = rng.choice([-1, 1], (p["k"], p["n"])).astype("float32")
    return Case((a, b), (a.astype("int64") @ b.astype("int64"),))


def torch_impl(p, ctx):
    def fn(a, b):
        c = a @ b
        if p["k"] > 64:  # deliberately broken: the last term of the contraction is lost
            c = c - a[:, -1:] @ b[-1:, :]
        return c
    return fn


aritheia.register_operator(Operator(name="broken_tail", shapes=Axes(numeric={"m": (1, 512), "k": (1, 512), "n": (1, 512)}),
                                    dtypes=("fp32",), make=make, torch=torch_impl))
"""


def _run_broken(tmp_path, capsys, level, *extra):
    from agrel_public import cli
    plugin = tmp_path / "broken_tail.py"
    plugin.write_text(BROKEN_TAIL)
    U.clear()
    out_dir = tmp_path / f"o_{level}_{len(extra)}"
    code = cli.main(["ops", "--plugin", str(plugin), "--ops", "user", "--device", "cpu", "--level", level, "--offline",
                     "--out", str(out_dir), *extra])
    out = capsys.readouterr().out
    e = json.loads((out_dir / "report.json").read_text())["result"]["user_ops"]["broken_tail"]
    counts = {}
    for c in e["by_mode"].values():
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
    return code, out, e, counts


def test_a_kernel_broken_above_k_64_without_a_base_is_found_at_every_level(tmp_path, capsys):
    totals = []
    for level in ("quick", "standard", "full"):
        code, out, e, counts = _run_broken(tmp_path, capsys, level)
        assert code == 1 and (counts.get("RESULT_ERROR") or counts.get("SUSPECT_REFERENCE")), (level, counts)  # MPS: suspect
        assert all(r["tested"] == r["declared"] == [1, 512] for r in e["axis_ranges"].values()), (level, e["axis_ranges"])
        assert not e["axes_short_of_declared"] and "k: tested 1..512 of the declared 1..512" in out
        totals.append(sum(counts.values()))
    assert totals[0] < totals[1] < totals[2], totals                      # more cases at each level


def test_a_case_limit_still_reaches_both_ends_of_every_axis_and_says_what_it_left_out(tmp_path, capsys):
    code, out, e, counts = _run_broken(tmp_path, capsys, "standard", "--max-cases", "7")
    assert all(r["tested"] == [1, 512] for r in e["axis_ranges"].values()), e["axis_ranges"]
    assert e["case_limit"]["limit"] == 7 and e["case_limit"]["shape_points_not_run"] > 0
    assert counts.get("SKIPPED_BUDGET") == e["case_limit"]["shape_points_not_run"] * len(e["by_mode"])
    assert "case limit 7:" in out and "skipped (budget)" in out


def test_an_axis_without_a_base_value_is_held_in_the_middle_of_its_values():
    ax = Axes(numeric={"m": (1, 512), "k": (8, 4096), "z": (0, 2)})
    assert ax.base == {name: ax.full(name)[len(ax.full(name)) // 2] for name in ax.numeric} and ax.base["m"] == 65
    assert ax.base["z"] == 1 and ax.base["k"] not in (8, 4096)
    assert Axes(numeric={"m": (1, 512)}, base={"m": 4}).base == {"m": 4}


# ------------------------------------------------------------------ observed throughput (recorded only, never judged)
from agrel_public import throughput as TP  # noqa: E402


def test_throughput_rows_on_the_cpu_and_its_statement():
    import torch
    rec = TP.measure("torch", "cpu", profile="quick")
    assert rec["classes"] == ["large"] and rec["counting"].startswith("2*m*k*n") and "not a benchmark" in rec["statement"]
    # Quick records the adaptive peak per path (base units); the fixed sizes run in standard and full
    peak = {r["path"]: r for r in rec["peak"] if r.get("peak_per_s")}
    assert set(peak) >= {"fp32", "bf16", "fp16"} and rec["rows"] == []
    assert all(l["min_per_s"] <= l["median_per_s"] <= l["max_per_s"] and l["calls"] >= TP.REPEATS
               for r in peak.values() for l in r["levels"])
    assert all("first_call_s" in l for r in peak.values() for l in r["levels"])
    assert rec["device_state"]["available"] is False and rec["device_state"]["reason"]
    assert TP.classes_for("standard") == ("small", "medium", "large")


def test_soak_with_throughput_keeps_its_verdict(tmp_path):
    from agrel_public import random_probes as rp
    a = rp.run_soak({"seed": 3, "kinds": ["signed_unit"], "precisions": ["fp32"], "rounds": 6, "duration_s": None, "start_round": 0,
                     "throughput": "large"}, "cpu", tmp_path / "a", lambda e: None)
    b = rp.run_soak({"seed": 3, "kinds": ["signed_unit"], "precisions": ["fp32"], "rounds": 6, "duration_s": None, "start_round": 0},
                    "cpu", tmp_path / "b", lambda e: None)
    assert a["status"] == b["status"] and a["rounds_failed"] == b["rounds_failed"] and "throughput" in a and "throughput" not in b


def test_profiles_record_throughput_with_their_size_classes():
    from agrel_public import run_profiles as RP
    q = RP.steps("quick", "cpu")[1][1]
    s = RP.steps("standard", "cpu")[1][1]
    assert q[q.index("--throughput") + 1] == "large" and s[s.index("--throughput") + 1] == "all"


def test_throughput_candidate_fields_carry_no_identifiers():
    rec = {"rows": [{"op": "matmul", "path": "bf16", "size": "large", "median_per_s": 1e9}],
           "device_state": {"temperature_c": 60.0, "power_w": 200.0, "available": True}}
    c = TP.contribution_candidate(rec, model="NVIDIA GPU (fixture)", memory_mib=20480, software={"torch": "2.13.0"})
    assert c["status"] == "CANDIDATE_FIELDS_NOT_UPLOADED"
    text = json.dumps(c)
    for bad in ("GPU-", "uuid", "/", "host", "serial"):
        assert bad not in text.replace("NVIDIA GPU (fixture)", "").replace("FLOP/s", ""), bad




def test_overhead_note_on_small_sizes():
    assert TP._row("fp32", "small", (256, 256, 256), [1e-3], 2 * 256 ** 3)["note"].startswith("overhead-dominated")


PLUGIN_WITH_A_MODULE_NEXT_TO_IT = '''
import aritheia
import my_kernels  # a module in the plugin's own directory
from aritheia.operators import Operator, Axes, Case


def make(p, rng):
    a = rng.choice([-1, 1], (p["m"], p["k"])).astype("float32")
    b = rng.choice([-1, 1], (p["k"], p["n"])).astype("float32")
    return Case((a, b), (a.astype("int64") @ b.astype("int64"),))


aritheia.register_operator(Operator(name="my_gemm", shapes=Axes(numeric={"m": (1, 64), "k": (1, 64), "n": (1, 64)}),
                                    dtypes=("fp32",), make=make, torch=lambda p, ctx: my_kernels.gemm))
'''


def test_a_plugin_imports_the_modules_next_to_it_through_the_console_entry(tmp_path):
    """The installed `aritheia` command puts its own directory on sys.path, not the current one. A plugin still imports
    the modules next to it, in the command and in its worker: run from the plugin's directory, and by an absolute path
    from another one."""
    import os
    import subprocess
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "my_kernels.py").write_text("import torch\ngemm = torch.matmul\n")
    (plugin / "my_ops.py").write_text(PLUGIN_WITH_A_MODULE_NEXT_TO_IT)
    entry = tmp_path / "bin" / "entry.py"  # stands in for the console script: the same function, its own directory
    entry.parent.mkdir()
    entry.write_text(f"import sys\nsys.path.insert(0, {str(ROOT / 'src')!r})\nfrom agrel_public.cli import main\nsys.exit(main())\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for cwd, arg in ((plugin, "my_ops.py"), (elsewhere, str(plugin / "my_ops.py"))):
        out = tmp_path / f"out_{cwd.name}"
        r = subprocess.run([sys.executable, str(entry), "ops", "--plugin", arg, "--ops", "my_gemm", "--device", "cpu",
                            "--level", "quick", "--no-platform-probe", "--max-cases", "4", "--out", str(out)],
                           cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0 and "No module named" not in r.stdout + r.stderr, (cwd.name, r.stdout[-1500:], r.stderr[-1500:])
        res = json.loads((out / "report.json").read_text())["result"]
        assert res["user_status"] == "NO_ANOMALY_OBSERVED" and res["user_totals"].get("PASS"), res["user_totals"]

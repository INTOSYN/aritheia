"""Convolutions are judged exactly only where exactness is provable: PyTorch's own selection function names a direct
sum of products on a CUDA or CPU device. Where the library selects the algorithm, a deviation is not judged (precondition
not met, with its reason), whatever the profiler saw, unless no algorithm can explain it: non-finite outputs, or a
deviation above the largest absolute mass of the case's outputs, stay result errors. One warning sums up what was not
judged, once per run, and changes no verdict, conclusion or exit code. A registered known issue whose conditions and
signature hold is still confirmed by the attribution; if the attribution does not confirm it, the case is not judged
either. Nothing here runs on a GPU."""
import numpy as np
import pytest

import json
from types import SimpleNamespace

from agrel_public import attribution as AT, known_issues as KI, ops_catalog as oc, ops_runner as orun, platform_probe as pp
from agrel_public.backends import TorchBackend
from agrel_public.cli import status_exit_code

CONV = next(o for o in oc.catalog() if o.name == "conv2d")
PARAMS = {"c": 5, "conv_alg": "library_default", "d": 1, "dtype": "fp32", "h": 9, "k": 3, "lhs_d": 1, "n": 1, "o": 2,
          "pad": 0, "s": 1, "w": 9}
FFT_KERNELS = ["void cutlass::Kernel2<simt_cgemm_64x64_nt>(simt_cgemm_64x64_nt::Params)",
               "void fft2d_c2r_32x32<float, false, false, 1u, false, false>(float*, float2 const*, int, int)"]


@pytest.fixture(scope="module")
def torch_cpu():
    return TorchBackend("cpu")


class Fake:
    def __init__(self, name, device):
        self.name, self.device = name, device


def deviating(params, size, seed=11):
    case = CONV.make(params, np.random.RandomState(seed))
    out = np.asarray(case.expected[0], np.float64).copy()
    out.reshape(-1)[::7] += size
    return [out]


@pytest.mark.parametrize("size", [0.3, 1.0, 1000.0])
def test_a_direct_sum_named_by_pytorch_keeps_every_deviation_a_result_error(torch_cpu, size):
    p = dict(PARAMS, conv_alg="pinned")
    assert pp.direct_sum(torch_cpu, pp.torch_conv_algorithm(torch_cpu, (1, 5, 9, 9), (2, 5, 3, 3), "fp32", "pinned"))
    assert orun.downgrade_reason(torch_cpu, CONV, p, 11, deviating(p, size)) == (None, None)


@pytest.mark.parametrize("kernels", [FFT_KERNELS, []])
def test_cudnn_deviation_is_not_judged_whatever_the_profiler_saw(monkeypatch, kernels):
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Cudnn", "transform": bool(kernels), "kernels": kernels})
    for size in (0.3, 1.0, 100.0):
        why, error = orun.downgrade_reason(Fake("torch", "cuda:0"), CONV, PARAMS, 11, deviating(PARAMS, size))
        assert error is None
        assert why.startswith("Not judged: the library selects the convolution algorithm on this path (PyTorch backend Cudnn)")
        assert f"{orun.DEVIATION_MARK}{size:.3g}." in why
        if kernels:
            assert orun.KERNELS_MARK + "cutlass::Kernel2<simt_cgemm_64x64_nt>; fft2d_c2r_32x32<float" in why
        else:
            assert why.endswith(orun.NO_KERNELS)


def test_transforms_mps_jax_and_mlx_are_not_judged(monkeypatch):
    out = deviating(PARAMS, 0.5)
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Winograd3x3Depthwise", "transform": True, "kernels": []})
    assert "PyTorch names the transform algorithm Winograd3x3Depthwise" in orun.downgrade_reason(Fake("torch", "cpu"), CONV, PARAMS, 11, out)[0]
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Mps", "transform": False, "kernels": []})
    assert "PyTorch backend Mps on mps, which cannot be pinned" in orun.downgrade_reason(Fake("torch", "mps"), CONV, PARAMS, 11, out)[0]
    assert "(XLA, which cannot be pinned)" in orun.downgrade_reason(Fake("jax", "gpu"), CONV, PARAMS, 11, out)[0]
    assert "(MLX, which cannot be pinned)" in orun.downgrade_reason(Fake("mlx", "gpu"), CONV, PARAMS, 11, out)[0]
    wide = next(o for o in oc.catalog() if o.name == "conv2d_wide_fp64")
    wp = {"n": 1, "c": 3, "o": 4, "h": 8, "w": 8, "k": 3, "s": 1, "d": 1, "pad": 0, "dtype": "fp64", "conv_alg": "pinned"}
    bad = [np.asarray(wide.make(wp, np.random.RandomState(3)).expected[0], np.float64) + 64.0]
    assert orun.downgrade_reason(Fake("mlx", "cpu"), wide, wp, 3, bad)[0].startswith("Not judged: ")
    assert orun.downgrade_reason(Fake("torch", "cpu"), next(o for o in oc.catalog() if o.name == "matmul"), {}, 1, out) == (None, None)


def test_no_algorithm_explains_non_finite_values_or_a_deviation_above_the_absolute_mass(monkeypatch):
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Cudnn", "transform": False, "kernels": []})
    case = CONV.make(PARAMS, np.random.RandomState(11))
    mass = orun._absolute_mass(PARAMS, case)
    x, w = (np.abs(np.asarray(a, np.int64)) for a in case.inputs)
    assert mass == int(oc.conv_ref(x, w, 1, 1, 0).max()) > 0
    gpu = Fake("torch", "cuda:0")
    why, error = orun.downgrade_reason(gpu, CONV, PARAMS, 11, deviating(PARAMS, mass))  # at the mass: not judged
    assert why and error is None
    why, error = orun.downgrade_reason(gpu, CONV, PARAMS, 11, deviating(PARAMS, mass + 1))
    assert why is None and error.startswith("Result error whatever algorithm the library selected") and f"{mass:,}" in error
    nan = deviating(PARAMS, 0.5)
    nan[0].reshape(-1)[3] = np.nan
    assert orun.downgrade_reason(gpu, CONV, PARAMS, 11, nan) == (None, orun.NON_FINITE_TEXT)
    zeros = SimpleNamespace(inputs=(np.zeros((1, 2, 4, 4)), np.zeros((1, 2, 3, 3))))
    assert orun._absolute_mass({"s": 1, "d": 1, "pad": 0}, zeros) == 0  # no positive mass: the test does not apply
    reduced = dict(PARAMS, reduce=[2, 3])
    rcase = CONV.make(reduced, np.random.RandomState(5))
    rx, rw = (np.abs(np.asarray(a, np.int64)) for a in rcase.inputs)
    assert orun._absolute_mass(reduced, rcase) == int(oc.conv_ref(rx, rw, 1, 1, 0).sum(axis=(2, 3)).max())


HEADING = "Warning: some convolution results were not judged"


def _result(backend, details, platform=()):
    fails = [{"verdict": orun.PRECONDITION, "detail": d, "mode": "eager", "params": {"c": 5}} for d in details]
    return {"backend": backend, "platform": [{"path": p, "algorithm": {"verdict": pp.NON_NAIVE}} for p in platform],
            "ops": {"conv2d": {"by_mode": {"eager": {"PASS": 9, orun.PRECONDITION: len(details)}}, "failures": fails},
                    "matmul": {"by_mode": {"eager": {"PASS": 4}}, "failures": []}}}


def _details(monkeypatch):
    texts = []
    for kernels, size in ((FFT_KERNELS, 3.05e-5), ([], 0.25)):
        monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, k_=kernels, **kw: {"backend": "Cudnn", "kernels": k_})
        texts.append(orun.downgrade_reason(Fake("torch", "cuda:0"), CONV, PARAMS, 11, deviating(PARAMS, size))[0]
                     + " at (0, 0) got 1 want 2")
    return texts


def test_one_warning_in_plain_english_with_the_count_the_largest_difference_and_the_kernels(monkeypatch):
    texts = _details(monkeypatch)
    cuda = {"backend": "torch", "device": "cuda:0"}
    lines = orun.not_judged_warning([_result(cuda, texts, ["conv2d fp32 [library_default]"])])
    assert lines[0] == HEADING and sum(line == HEADING for line in lines) == 1
    text = "\n".join(lines)
    assert "differ slightly from the exact integer answer on paths where the library chooses the algorithm" in text
    assert "no derived error bound" in text and "do not necessarily indicate a problem" in text
    assert "still reported as a result error" in text and "neither the conclusion nor the exit code" in text
    assert "2 case(s), largest difference 0.25; kernels the profiler saw: cutlass::Kernel2<" in text and "fft2d_c2r_32x32<" in text
    assert "recorded differences it does not judge on conv2d fp32 (library default)" in text and "checked exactly" in text
    assert "RESULT_ERROR" not in text and "PRECONDITION" not in text and "[library_default]" not in text
    assert "no kernel names were captured" in "\n".join(orun.not_judged_warning([_result(cuda, texts[1:])]))
    mps = "\n".join(orun.not_judged_warning([_result({"backend": "torch", "device": "mps"}, texts[1:])]))
    assert "kernel" not in mps and "cannot pin its convolution algorithm" in mps
    assert orun.not_judged_warning([_result(cuda, [])]) == []
    only_rows = orun.not_judged_warning([_result(cuda, [], ["conv2d fp32 [library_default]"])])
    assert only_rows[0] == HEADING and not any("case(s)" in line for line in only_rows)


def test_the_steps_of_a_run_share_one_warning(tmp_path, monkeypatch):
    from agrel_public import ops_cli, run_profiles as RPF
    texts = _details(monkeypatch)
    cuda = {"backend": "torch", "device": "cuda:0"}
    steps = []
    for name, result in (("ops", _result(cuda, texts, ["conv2d fp32 [library_default]"])),
                         ("ops-rounding", _result(cuda, [], ["conv2d fp32 [library_default]"])), ("check", {})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps({"result": result}), encoding="utf-8")
        steps.append({"name": name, "command": ["aritheia", name.split("-")[0]], "status": "NO_ANOMALY_OBSERVED",
                      "exit_code": 0, "seconds": 1.0, "report": f"{name}/report.json"})
    lines = RPF.run_warning({"steps": steps}, tmp_path)
    assert lines[0] == HEADING and "2 case(s)" in lines[2] and sum("conv2d fp32" in line for line in lines) == 1
    said = []
    RPF.display_run({"profile": "standard", "device": "cuda:0", "status": "NO_ANOMALY_OBSERVED", "seconds": 60.0,
                     "steps": steps, "statement": "x"}, tmp_path, said.append)
    assert said.count(HEADING) == 1
    ops_cli.DEFER_WARNING = True  # what `aritheia run` sets while its steps run
    try:
        printed = []
        monkeypatch.setattr(ops_cli, "_say", printed.append)
        ops_cli.display({"result": {**_result(cuda, texts), "totals": {"all": {}}}, "statements": {"systematic": "s"}, "label": "x"})
        assert HEADING not in printed
    finally:
        ops_cli.DEFER_WARNING = False


class Corrupt:
    """Wraps a backend: every convolution output is off by a quarter, deterministically."""

    def __init__(self, inner):
        self.inner, self.name, self.modes, self.x64 = inner, inner.name, inner.modes, inner.x64

    def __getattr__(self, item):
        return getattr(self.inner, item)

    def run(self, fn, inputs, mode):
        outs = list(self.inner.run(fn, inputs, mode))
        o = np.array(outs[0], dtype=np.float64, copy=True)
        o.reshape(-1)[0] += 0.25
        return (o,) + tuple(outs[1:])


def _run(tmp_path, torch_cpu, **job):
    return orun.run_ops({"ops": ["conv2d"], "level": "quick", "max_cases_per_op": 2, "shrink": False, "platform_probe": False,
                         **job}, Corrupt(torch_cpu), tmp_path, lambda e: None)


def test_only_not_judged_cases_leave_the_conclusion_and_exit_code_unchanged(tmp_path, torch_cpu, monkeypatch, capsys):
    from agrel_public import ops_cli
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Mkldnn", "transform": False, "kernels": []})
    r = _run(tmp_path, torch_cpu)
    assert r["status"] == "NO_ANOMALY_OBSERVED" and status_exit_code(r["status"]) == 0
    assert r["totals"]["all"].get(orun.PRECONDITION) and not r["totals"]["all"].get("RESULT_ERROR")
    ops_cli.display({"result": r, "statements": r["statements"], "label": "x"})
    text = capsys.readouterr().out
    assert text.count(HEADING) == 1 and "differ slightly from the exact integer answer" in text
    assert "NEEDS ATTENTION" not in text and "precondition not met [" not in text  # one warning, no line per case


def test_a_deviation_no_algorithm_explains_stays_a_result_error(tmp_path, torch_cpu, monkeypatch):
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Mkldnn", "transform": False, "kernels": []})
    monkeypatch.setattr(Corrupt, "run", lambda self, fn, inputs, mode: tuple(
        np.asarray(o, np.float64) + 1e9 for o in self.inner.run(fn, inputs, mode)))
    r = _run(tmp_path, torch_cpu)
    assert r["totals"]["all"].get("RESULT_ERROR") and not r["totals"]["all"].get(orun.PRECONDITION)
    assert r["status"] == "NUMERICAL_ANOMALY_DETECTED"
    assert all(f["detail"].startswith("Result error whatever algorithm the library selected") for f in r["failures"])


def _candidate(monkeypatch):
    monkeypatch.setattr(pp, "torch_conv_algorithm", lambda *a, **k: {"backend": "Mkldnn", "transform": False, "kernels": []})
    monkeypatch.setattr(KI, "match_ops", lambda op, *a, **k: ("KNOWN-7d", "every output is a float32 value") if op == "conv2d" else None)


def test_a_registered_entry_the_attribution_does_not_confirm_is_not_judged(tmp_path, torch_cpu, monkeypatch):
    _candidate(monkeypatch)
    monkeypatch.setattr(AT, "classify", lambda *a, **k: (AT.CLASSES[0] if AT.CLASSES[0] != AT.KNOWN else AT.CLASSES[1], "basis"))
    r = _run(tmp_path, torch_cpu)
    counts = r["ops"]["conv2d"]["by_mode"]["eager"]
    assert counts.get(orun.PRECONDITION) and not counts.get("RESULT_ERROR") and not counts.get(orun.KNOWN)
    assert r["attribution"]["all_classes"] == [] and r["attribution"]["cases"] == [] and not r["ops"]["conv2d"]["attribution"]
    assert all(f["detail"].startswith("Not judged: ") for f in r["failures"])
    assert r["status"] == "NO_ANOMALY_OBSERVED"
    r = _run(tmp_path / "no-attribution", torch_cpu, attribution=False)  # no attribution at all: not judged either
    assert r["ops"]["conv2d"]["by_mode"]["eager"].get(orun.PRECONDITION) and r["status"] == "NO_ANOMALY_OBSERVED"


def test_a_registered_entry_the_attribution_confirms_stays_a_known_issue(tmp_path, torch_cpu, monkeypatch):
    _candidate(monkeypatch)
    monkeypatch.setattr(AT, "classify", lambda *a, **k: (AT.KNOWN, "the entry's evidence rule holds"))
    r = _run(tmp_path, torch_cpu)
    counts = r["ops"]["conv2d"]["by_mode"]["eager"]
    assert counts.get(orun.KNOWN) and not counts.get(orun.PRECONDITION) and not counts.get("RESULT_ERROR")
    assert r["known_issues"]["KNOWN-7d"]["count"] == counts[orun.KNOWN] and r["status"] == orun.KNOWN


def test_operand_probe_rows_are_judged_only_where_pytorch_runs_a_direct_sum(torch_cpu):
    shapes = [((1, c, 23, w), (co, c, 1, 1)) for _, c, co, w in pp.CONV_PROBE_SHAPES]
    assert pp.conv_exactness_provable(torch_cpu, shapes, "fp32", "pinned")
    assert not pp.conv_exactness_provable(Fake("jax", "cpu"), shapes)
    assert not pp.conv_exactness_provable(Fake("mlx", "cpu"), shapes)


def test_a_narrow_reading_on_a_library_selected_conv_row_is_recorded_but_known_7d_stays(monkeypatch):
    """KNOWN-7d (MLX CPU float64 convolution in float32) is a registered entry on such a row: still a known issue,
    exit code 3. An unregistered narrow reading there is recorded and not judged; on a judged row it needs attention."""
    recorded = pp.NOT_JUDGED_ROW + ": the multiplies measured 24 bits"
    known = {"path": "conv2d fp64 (library default)", "kind": "conv", "declared": "fp64", "multiply_bits": 24,
             "operand_check": {"stable": True}, "conclusion": recorded}
    other = dict(known, path="conv2d bf16 (library default)", declared="bf16", multiply_bits=4, conclusion=recorded)
    judged = dict(other, path="conv2d bf16 [pinned]", conclusion="multiplies use 4 bits")
    monkeypatch.setattr(KI, "environment", lambda: {"system": "Darwin", "machine": "arm64", "mlx": "0.32.5"})
    rows = [known, other, judged]
    KI.classify_platform(rows, "mlx", "cpu", {id(known), id(other)})
    assert known["known_issue"]["entry"] == "KNOWN-7d" and known["precision_below_declared"] and not known.get("attention")
    assert "precision_below_declared" not in other and not other.get("attention")
    assert judged.get("attention") and judged["precision_below_declared"]
    summary = {"platform": rows}
    n_known = orun.platform_known_issues(summary)
    assert n_known == 1 and summary["known_issues"]["KNOWN-7d"]["count"] == 1
    assert orun.overall_status({"PASS": 3}, [], known_rows=n_known) == orun.KNOWN
    assert status_exit_code(orun.KNOWN) == 3
    text = "\n".join(orun.not_judged_warning([{"backend": {"backend": "mlx", "device": "cpu"}, "platform": rows, "ops": {}}]))
    assert "conv2d bf16 (library default)" in text and "fp64" not in text and "[pinned]" not in text

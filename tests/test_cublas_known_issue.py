"""KNOWN-8 (half-precision products on the affected compute capabilities, matched conservatively), large-K scan points, JAX on NVIDIA."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import attribution as AT  # noqa: E402
from agrel_public import known_issues as KI  # noqa: E402


def _case(k=128 * 9 + 64, m=6, n=5, seed=3):
    rng = np.random.RandomState(seed)
    A = rng.randint(-3, 4, (m, k)).astype(np.float64)
    B = rng.randint(-3, 4, (k, n)).astype(np.float64)
    A[:, -1] = 64.0
    B[-1, :] = 64.0
    return A, B


def test_tail_drop_signature_only_on_the_entrys_device_and_paths(monkeypatch):
    k = 128 * 9 + 64
    A, B = _case()
    dropped = KI._round_to(A[:, :-1] @ B[:-1], "bf16")
    monkeypatch.setattr(KI, "_k8_device_ok", lambda d: True)
    hit = KI.match_tail_drop("bf16", "cuda:0", 6, k, 5, A, B, [dropped, dropped])
    assert hit and hit[0] == "KNOWN-8"
    right = KI._round_to(A @ B, "bf16")
    assert KI.match_tail_drop("bf16", "cuda:0", 6, k, 5, A, B, [right]) is None          # not wrong: no match
    other = dropped.copy(); other[0, 0] += 1
    assert KI.match_tail_drop("bf16", "cuda:0", 6, k, 5, A, B, [dropped, other]) is None  # another wrong value
    assert KI.match_tail_drop("fp32", "cuda:0", 6, k, 5, A, B, [dropped]) is None
    for k2 in (128 * 65 + 1, 4096, 129):                                                   # K is not a condition
        A2, B2 = _case(k=k2)
        d2 = KI._round_to(A2[:, :-1] @ B2[:-1], "bf16")
        assert KI.match_tail_drop("bf16", "cuda:0", 6, k2, 5, A2, B2, [d2]), k2
    monkeypatch.setattr(KI, "_k8_device_ok", lambda d: False)
    assert KI.match_tail_drop("bf16", "cuda:0", 6, k, 5, A, B, [dropped]) is None          # not an affected version or cc


def test_known8_needs_its_reproduction_and_bitwise_repeats():
    ent = dict(KI.entry("KNOWN-8"), id="KNOWN-8")
    rep = {"runs": 3, "failed": 3, "bitwise_identical": True}
    cross = {"device": "cpu", "runs": 2, "failed": 0, "bitwise_identical": None}
    cls, basis = AT.classify("cuda:0", rep, cross, entry=ent, entry_evidence={"ok": True, "detail": "reproduced"})
    assert cls == AT.KNOWN and "reproduced" in basis
    cls, basis = AT.classify("cuda:0", rep, cross, entry=ent, entry_evidence={"ok": False, "detail": "not reproduced"})
    assert cls == AT.ACC_DET and "KNOWN-8" in basis                      # stays a result error, with the reason
    cls, _ = AT.classify("cuda:0", {"runs": 3, "failed": 2, "bitwise_identical": False}, cross, entry=ent,
                         entry_evidence={"ok": True, "detail": "reproduced"})
    assert cls == AT.HW                                                   # not deterministic: never this entry
    cls, _ = AT.classify("cuda:0", rep, dict(cross, failed=2, runs=2), entry=ent, entry_evidence={"ok": True, "detail": "x"})
    assert cls != AT.KNOWN                                                # the CPU must be right


def test_cub6580689_range_and_the_static_hint():
    from agrel_public import capabilities as C
    assert C.cub6580689_affected("13.4.1", (10, 3)) and C.cub6580689_affected("13.1.1", (9, 0))
    assert C.cub6580689_affected("12.8.5", (10, 0)) and C.cub6580689_affected("13.5.0", (11, 0))
    assert C.cub6580689_affected("13.4.3", (10, 3)) is False and C.cub6580689_affected("13.1.2", (9, 0)) is False
    assert C.cub6580689_affected("12.6.2", (9, 0)) is False and C.cub6580689_affected("12.9.3", (10, 0)) is False
    assert C.cub6580689_affected("13.4.1", (8, 6)) is False and C.cub6580689_affected("13.4.1", (12, 0)) is False
    assert C.cub6580689_affected("13.4.1", (8, 9)) is False and C.cub6580689_affected("13.4.1", (9, 0)) is True
    assert C.cub6580689_affected("13.7.0", (10, 0)) is True and C.cub6580689_affected("13.8.0", (10, 0)) is False
    assert C.cub6580689_affected("13.10.1", (10, 3)) is False and C.cub6580689_affected("13.9.0", (10, 0)) is None
    assert C.cub6580689_affected("13.11.0", (10, 0)) is None and C.cub6580689_affected(None, (10, 0)) is None
    assert "CUB-6580689" in C.cublas_hint("13.4.1", (10, 3)) and C.cublas_hint("13.4.3", (10, 3)) is None

# ------------------------------------------------------------------ large-shape scan: the end of every contraction carries data
def test_scan_points_keep_the_end_of_the_contraction_active():
    from agrel_public import ops_catalog as oc
    op = [o for o in oc.catalog() if o.name == "matmul"][0]
    assert op.cuda_points and all(q.get("tail") == 8 for q in op.cuda_points)
    for q in op.cuda_points[::12][:6]:
        c = op.make(dict(q, dtype="bf16"), np.random.RandomState(5))
        a, b = c.inputs
        a2 = a.reshape(-1, q["m"], q["k"])
        assert (a2[:, :, -8:] != 0).all() and (np.count_nonzero(a2, 2) <= 128).all() and (b != 0).all()


# ------------------------------------------------------------------ FP16 accumulator range (measured, not by name)
class _Fake:
    name = "fake"

    def __init__(self, fp16_range):
        self.narrow = fp16_range

    def run(self, fn, inputs, mode):
        a, b = (np.asarray(x, np.float64) for x in inputs)
        if self.narrow:  # partial sums kept in the FP16 range
            acc = np.zeros((a.shape[0], b.shape[1]))
            for k in range(a.shape[1]):
                acc = (acc + np.outer(a[:, k], b[k])).astype(np.float16).astype(np.float64)
            return [acc]
        return [a @ b]


def test_range_probe_finds_an_fp16_range_accumulator_and_zero_sum_is_then_not_run():
    from agrel_public import platform_probe as pp, random_probes as rp
    shapes = (("tiny", 1, 3, 1), ("K40 N1", 4, 40, 1))
    assert pp.accumulation_range(_Fake(False), None, "jit", "fp16", shapes)["ok"]
    r = pp.accumulation_range(_Fake(True), None, "jit", "fp16", shapes)
    assert not r["ok"] and len(r["failed"]) == 2
    st, why = rp.kind_support("jax:gpu", "zero_sum", "fp16", (), ("fp16",))
    assert st == "UNSUPPORTED" and why.startswith("FP16_ACCUMULATOR_RANGE_MEASURED_NARROW")
    assert rp.kind_support("jax:gpu", "zero_sum", "fp16", (), ())[0] == "SUPPORTED"   # no platform name decides it


# ------------------------------------------------------------------ JAX default matmul precision on NVIDIA GPUs
def _rows(hi_bits=24, narrow_bits=11):
    shapes = [{"shape": f"s{i}", "bits": (narrow_bits if i % 2 else 24), "clean": not i % 2, "stable": True} for i in range(6)]
    d = {"path": "matmul fp32 (default precision)", "kind": "matmul", "mode": "jit", "declared": "fp32", "multiply_bits": narrow_bits,
         "operand_check": {"stable": True, "clean": False}, "operand_bits_by_shape": shapes,
         "attention": ["operand precision: bit positions past the measured width do not round cleanly (not a format truncation)"],
         "conclusion": "needs attention: ..."}
    h = {"path": "matmul fp32 (precision=HIGHEST)", "kind": "matmul", "mode": "jit", "declared": "fp32", "multiply_bits": hi_bits,
         "operand_check": {"stable": True}, "operand_bits_by_shape": [dict(x, bits=hi_bits) for x in shapes]}
    return [d, h]


def test_jax_default_precision_on_gpus_is_a_setting_only_when_highest_is_full():
    from agrel_public import platform_probe as pp
    rows = _rows()
    pp.jax_default_precision_setting(rows)
    assert "attention" not in rows[0] and rows[0]["conclusion"].startswith("precision-setting difference")
    assert "precision=HIGHEST" in rows[0]["conclusion"]
    rows = _rows(hi_bits=11)                      # HIGHEST narrow too: not explained by the setting
    pp.jax_default_precision_setting(rows)
    assert rows[0].get("attention")
    rows = _rows(narrow_bits=8)                   # not the TF32-class width: not this rule
    pp.jax_default_precision_setting(rows)
    assert rows[0].get("attention")


def test_jax_gpu_worker_allocates_memory_on_demand():
    import inspect
    from agrel_public import worker, backends
    src = inspect.getsource(worker)
    assert 'os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")' in src
    assert "xla_python_client_preallocate" in inspect.getsource(backends.JaxBackend.info)

"""narrow_roundtrip on a backend that lacks one of the narrow types: the library rejects the cast itself, so the
path is not applicable there (with the library's text), never a runtime error. CUDA devices are not probed."""
import importlib.util
import types

import pytest

from agrel_public import ops_catalog as oc, ops_runner as orun
from agrel_public.backends import TorchBackend

HAS_ML = importlib.util.find_spec("ml_dtypes") is not None
OP = next(o for o in oc.catalog() if o.name == "narrow_roundtrip")
DTYPES = ("fp16", "bf16", "fp8_e4m3fn", "fp8_e5m2")


class _Tensor:
    def __init__(self, rejected):
        self.rejected = rejected

    def to(self, dt):
        if dt in self.rejected:
            raise RuntimeError(f"Undefined type {dt}")
        return self


def _fake_torch(rejected, calls):
    def zeros(*a, **k):
        calls.append(k.get("device"))
        return _Tensor(rejected)
    return types.SimpleNamespace(float16="Float16", bfloat16="BFloat16", float8_e4m3fn="Float8_e4m3fn",
                                 float8_e5m2="Float8_e5m2", float32="Float32", zeros=zeros)


@pytest.fixture(autouse=True)
def _fresh_cache():
    oc._ROUNDTRIP_SUPPORT.clear()
    yield
    oc._ROUNDTRIP_SUPPORT.clear()


def test_rejected_type_is_stated_and_other_types_still_run():
    calls = []
    ctx = types.SimpleNamespace(torch=_fake_torch({"Float8_e5m2"}, calls), device="mps")
    why = oc.torch_roundtrip({"dtype": "fp8_e5m2", "r": 3, "c": 5}, ctx)
    assert isinstance(why, str) and why.startswith("NARROW_TYPE_NOT_SUPPORTED_ON_DEVICE")
    assert "fp8_e5m2" in why and "mps" in why and "Undefined type Float8_e5m2" in why
    for dtype in ("fp16", "bf16", "fp8_e4m3fn"):
        assert callable(oc.torch_roundtrip({"dtype": dtype, "r": 3, "c": 5}, ctx))
    n = len(calls)
    oc.torch_roundtrip({"dtype": "fp8_e5m2", "r": 9, "c": 9}, ctx)  # asked once per device and type
    assert len(calls) == n


def test_cuda_devices_are_never_probed():
    calls = []
    ctx = types.SimpleNamespace(torch=_fake_torch({"Float8_e5m2"}, calls), device="cuda:0")
    for dtype in DTYPES:
        assert callable(oc.torch_roundtrip({"dtype": dtype, "r": 3, "c": 5}, ctx))
    assert calls == []


def test_other_exceptions_are_not_turned_into_not_applicable():
    def zeros(*a, **k):
        raise MemoryError("out of memory")
    torch = _fake_torch(set(), [])
    torch.zeros = zeros
    with pytest.raises(MemoryError):
        oc.torch_roundtrip({"dtype": "fp16", "r": 3, "c": 5}, types.SimpleNamespace(torch=torch, device="mps"))


@pytest.mark.skipif(not HAS_ML, reason="ml_dtypes not installed")
def test_cpu_runs_every_type_and_passes():
    backend = TorchBackend("cpu")
    for dtype in DTYPES:
        params = {"dtype": dtype, "r": 17, "c": 129}
        res, _ = orun.run_case(backend, OP, params, orun.case_seed(OP.name, params, "sweep"), "eager")
        assert res["verdict"] == orun.PASS, (dtype, res)


@pytest.mark.skipif(not HAS_ML, reason="ml_dtypes not installed")
def test_run_case_reports_not_applicable_with_the_reason(monkeypatch):
    backend = TorchBackend("cpu")
    reason = "NARROW_TYPE_NOT_SUPPORTED_ON_DEVICE: the library rejects the fp8_e5m2 cast on mps (RuntimeError: Undefined type)"
    monkeypatch.setattr(orun, "implementation", lambda b, op: ((lambda p, ctx: reason), None))
    params = {"dtype": "fp8_e5m2", "r": 17, "c": 129}
    res, out = orun.run_case(backend, OP, params, 1, "eager")
    assert res["verdict"] == orun.NA and res["detail"] == reason and out is None

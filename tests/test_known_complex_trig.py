import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import known_issues as KI, ops_catalog as C, ops_runner as R  # noqa: E402
from agrel_public.backends import TorchBackend  # noqa: E402

OPS = {o.name: o for o in C.catalog()}


def _case(fn, op="complex_tan_tanh", seed=3):
    return OPS[op].make({"fn": fn}, np.random.RandomState(seed))


def _tpu_form(z, fn, tan_value=np.nan):
    """The published form: tanh 0 for |Re z| in [43.67, 44.36], tan NaN (or `tan_value`) for |Im z| > 44.36."""
    z = np.asarray(z).astype(np.complex128)
    if fn == "tanh":
        out = np.tanh(z)
        out[(np.abs(z.real) >= 43.67) & (np.abs(z.real) <= 44.36)] = 0
        return out
    out = np.tan(z)
    out[np.abs(z.imag) > 44.36] = complex(0, tan_value) if not np.isnan(tan_value) else complex(0, np.nan)
    return out


@pytest.mark.parametrize("op", ["complex_tan_tanh"])
@pytest.mark.parametrize("backend,device", [("torch", "tpu"), ("torch", "tpu:0"), ("jax", "tpu")])
def test_published_form_matches_on_a_tpu(op, backend, device):
    for fn in ("tanh", "tan"):
        c = _case(fn, op)
        hit = KI.match_ops(op, {"fn": fn}, backend, c.inputs, [_tpu_form(c.inputs[0], fn)], c.expected, device=device)
        assert hit and hit[0] == "KNOWN-9", (fn, hit)


@pytest.mark.parametrize("backend,device", [("torch", "cpu"), ("torch", "cuda:0"), ("torch", "mps"), ("mlx", "gpu"),
                                            ("mlx", "mlx:cpu"), ("jax", "cpu"), ("jax", "gpu"), ("torch", "xla:0")])
def test_not_matched_off_a_tpu(backend, device):
    c = _case("tanh")
    assert KI.match_ops("complex_tan_tanh", {"fn": "tanh"}, backend, c.inputs, [_tpu_form(c.inputs[0], "tanh")], c.expected,
                        device=device) is None


def test_other_failure_forms_are_not_matched():
    c = _case("tanh")
    z = c.inputs[0].astype(np.complex128)
    out = _tpu_form(z, "tanh")
    out[np.abs(z.real) == np.abs(z.real).min()] = 0  # a zero outside the published range (|a| just above 20)
    assert KI.match_ops("complex_tan_tanh", {"fn": "tanh"}, "torch", c.inputs, [out], c.expected, device="tpu") is None
    out = _tpu_form(z, "tanh")
    out[(np.abs(z.real) >= 43.67) & (np.abs(z.real) <= 44.36)] = 0.5  # wrong, but not 0
    assert KI.match_ops("complex_tan_tanh", {"fn": "tanh"}, "torch", c.inputs, [out], c.expected, device="tpu") is None
    c = _case("tan")
    # 0 is part of the form (libtpu 0.0.50); another finite wrong value (0.5i) is not
    measured = _tpu_form(c.inputs[0], "tan", tan_value=0.5)
    assert KI.match_ops("complex_tan_tanh", {"fn": "tan"}, "torch", c.inputs, [measured], c.expected, device="tpu") is None
    right = np.asarray(c.expected[0])
    assert KI.match_ops("complex_tan_tanh", {"fn": "tan"}, "torch", c.inputs, [right], c.expected, device="tpu") is None
    assert KI.match_ops("complex_tan_tanh", {"fn": "sinh"}, "torch", c.inputs, [measured], c.expected, device="tpu") is None


class _FakeTPU(TorchBackend):
    """CPU tensors that behave like the published TPU defect, under the platform name 'tpu'."""
    platform = "tpu"

    def __init__(self, tan_value=np.nan, broken=True):
        super().__init__("cpu")
        self.tan_value, self.broken = tan_value, broken

    def run(self, fn, inputs, mode):
        out = super().run(fn, inputs, mode)
        z = np.asarray(inputs[0])
        if not (self.broken and np.iscomplexobj(z)):
            return out
        probe = fn(self.torch.from_numpy(np.array([44.0 + 0j], np.complex64))).numpy()
        which = "tanh" if abs(probe[0] - 1) < 1e-3 else "tan"
        return [_tpu_form(z, which, self.tan_value).astype(np.complex64)]


def _run(backend, tmp_path):
    return R.run_ops({"ops": ["complex_tan_tanh"], "level": "quick", "platform_probe": False},
                     backend, tmp_path, lambda e: None)


def _results(s):
    return [r for r in s["attribution"]["cases"]] if "cases" in s.get("attribution", {}) else s["attribution"]["results"]


def test_end_to_end_known_on_a_fake_tpu(tmp_path):
    s = _run(_FakeTPU(), tmp_path)
    rows = _results(s)
    assert rows and all(r["class"] == "KNOWN_SOFTWARE_STACK_ISSUE" and r["entry"] == "KNOWN-9" for r in rows), rows
    assert all("cannot tell" not in r["basis"] and "consistency" not in r["basis"] for r in rows)
    e = KI.describe("KNOWN-9")
    assert "arXiv:2611.00624" in e["summary"] and "not yet fixed in the version you run" in e["summary"]


def test_end_to_end_other_tan_form_keeps_its_attribution(tmp_path):
    s = _run(_FakeTPU(tan_value=0.5), tmp_path)  # Finite, not 0: not the entry's form
    rows = _results(s)
    tan = [r for r in rows if r["params"]["fn"] == "tan"]
    tanh = [r for r in rows if r["params"]["fn"] == "tanh"]
    assert tan and all(r["class"] != "KNOWN_SOFTWARE_STACK_ISSUE" for r in tan)
    assert tanh and all(r["class"] == "KNOWN_SOFTWARE_STACK_ISSUE" for r in tanh)


def test_reproduction_must_hold(monkeypatch, tmp_path):
    monkeypatch.setattr(KI, "reproduce_complex_trig", lambda *a: {"ok": False, "detail": "tanh(43.7) gave 1"})
    rows = _results(_run(_FakeTPU(), tmp_path))
    assert rows and all(r["class"] != "KNOWN_SOFTWARE_STACK_ISSUE" for r in rows)


def test_reproduction_function():
    import torch
    good = TorchBackend("cpu")
    f = lambda z: torch.tanh(z)  # noqa: E731
    assert KI.reproduce_complex_trig(good, f, "tanh", "eager")["ok"] is False
    assert KI.reproduce_complex_trig(_FakeTPU(), f, "tanh", "eager")["ok"] is True
    g = lambda z: torch.tan(z)  # noqa: E731
    assert KI.reproduce_complex_trig(_FakeTPU(), g, "tan", "eager")["ok"] is True
    assert KI.reproduce_complex_trig(good, g, "tan", "eager")["ok"] is False


def test_quick_check_time_is_estimated_for_every_compute_capability(monkeypatch):
    import torch
    from agrel_public import run_profiles as RPF
    for cc in ((8, 6), (7, 5)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0, c=cc: c)
        text = RPF.plan_text("quick", "cuda:0", RPF.steps("quick", "cuda:0"))
        assert f"~{RPF.quick_seed_budget() + 10} s" in text and "unknown" not in text and "Expected time: about" in text


STATUS = ("withheld", "reported upstream", "not reported", "reported to apple", "reported separately;", "we have reported",
          "have not reported", "submitted")



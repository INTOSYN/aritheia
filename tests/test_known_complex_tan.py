"""KNOWN-9 tan form (libtpu 0.0.50, TorchTPU and JAX identical): tan(i y) is 0 at |y| = 44.4 and 45 and NaN from 46;
the paper says NaN."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from agrel_public import known_issues as KI, ops_catalog as C  # noqa: E402
from agrel_public.backends import TorchBackend  # noqa: E402

OPS = {o.name: o for o in C.catalog()}


def _below(z):
    """The arguments whose |Im z| is the largest one at or below the published threshold 44.36."""
    y = np.abs(np.asarray(z).imag)
    return y == y[y <= 44.36].max()


def _above(z):
    """The arguments whose |Im z| is the smallest one above the threshold."""
    y = np.abs(np.asarray(z).imag)
    return y == y[y > 44.36].min()


def _measured_tan(z, exact_below=False):
    """The libtpu 0.0.50 form (probe-tan.log): 0 for 44.36 < |y| < 46, NaN from 46. Just below the threshold the value
    is off by 1.05e-5, as measured at |y| = 44, unless `exact_below`; elsewhere right."""
    z = np.asarray(z).astype(np.complex128)
    y = np.abs(z.imag)
    out = np.tan(z)
    out[(y > 44.36) & (y < 46)] = 0
    out[y >= 46] = complex(0, np.nan)
    if not exact_below:
        b = _below(z)
        out[b] = 1j * np.sign(z.imag[b]) * 0.9999895095825195
    return out


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_zero_then_nan_above_the_threshold_matches(backend):
    c = OPS["complex_tan_tanh"].make({"fn": "tan"}, np.random.RandomState(5))
    z = c.inputs[0]
    hit = KI.match_ops("complex_tan_tanh", {"fn": "tan"}, backend, c.inputs, [_measured_tan(z, exact_below=True)], c.expected,
                       device="tpu")
    assert hit and hit[0] == "KNOWN-9" and "zero" in hit[1] and "non-finite" in hit[1]


def test_a_wrong_value_below_the_threshold_is_not_matched():
    """The case holds arguments just below 44.36 (log-spaced, 64 per octave). An error there of the size measured at
    |y| = 44 (1.05e-5, above the case's 1e-5) is outside the published range: the tan case stays a result error
    (tolerance not widened)."""
    c = OPS["complex_tan_tanh"].make({"fn": "tan"}, np.random.RandomState(5))
    z = np.asarray(c.inputs[0])
    assert 43 < np.abs(z.imag)[_below(z)].max() <= 44.36
    assert KI.match_ops("complex_tan_tanh", {"fn": "tan"}, "torch", c.inputs, [_measured_tan(z)], c.expected,
                        device="tpu") is None
    assert KI.K9_TOL == 1e-5


def test_finite_nonzero_wrong_values_above_the_threshold_are_not_matched():
    c = OPS["complex_tan_tanh"].make({"fn": "tan"}, np.random.RandomState(5))
    z = c.inputs[0]
    out = _measured_tan(z, exact_below=True)
    out[_above(z)] = 0.5j
    assert KI.match_ops("complex_tan_tanh", {"fn": "tan"}, "torch", c.inputs, [out], c.expected, device="tpu") is None


class _B(TorchBackend):
    def __init__(self, values):
        super().__init__("cpu")
        self.values = values

    def run(self, fn, inputs, mode):
        return [np.asarray(self.values, np.complex64)]


@pytest.mark.parametrize("v45,v50,ok", [(0, np.nan * 1j, True), (np.nan * 1j, np.nan * 1j, True), (0, 0, False),
                                        (1j, np.nan * 1j, False), (0.5j, np.nan * 1j, False)])
def test_tan_reproduction(v45, v50, ok):
    assert KI.reproduce_complex_trig(_B([v45, v50]), None, "tan", "eager")["ok"] is ok



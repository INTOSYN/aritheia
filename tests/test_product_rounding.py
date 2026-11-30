"""TorchTPU zero-sum BF16 on 1 x 655 x 5. The round replays bitwise under "every product rounded to BF16, then an
exact sum"; the accumulator itself read >= 24 bits. Product exactness is measured now and the data keep every product
exact. Also: the round seed does not depend on an escape inside an f-string (earlier compiled builds hashed a backslash
and a 0 there), and replay accepts those records."""
import inspect
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import platform_probe as pp, random_probes as rp  # noqa: E402

V2 = "aritheia-random-probe-v2"


def _bf16(x):
    x = np.asarray(x, np.float32).copy()
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).astype(np.float64)


def _rounded_products(a, b):
    """The model the TPU record fits: operands in BF16, each product rounded to BF16, exact sum, BF16 output."""
    A, B = _bf16(a), _bf16(b)
    return _bf16((_bf16(A[..., :, :, None] * B[..., None, :, :])).sum(axis=-2))


class _Backend:
    def __init__(self, fn):
        self.fn = fn

    def run(self, fn, inputs, mode):
        return [fn(*inputs)]


def test_round_seed_values_and_separator():
    assert rp.round_seed(31, 277, "zero_sum", "bf16", V2) == 2449552771
    assert rp.round_seed(31, 277, "zero_sum", "bf16", V2, rp.COMPILED_LEGACY_SEP) == 2382308273  # the TPU record
    src = inspect.getsource(rp.round_seed)
    assert "chr(0)" in src and 'f"{generator}' not in src


def test_tpu_round_277_is_explained_by_rounded_products():
    p = rp.plan(31, 277, "zero_sum", "bf16", "local", V2, seed_sep=rp.COMPILED_LEGACY_SEP)
    assert (p["seed32"], p["m"], p["k"], p["n"], p["value_bound"]) == (2382308273, 1, 655, 5, 255)
    A, B, E = rp.operands(p)
    a, b = rp.float_operands(p, A, B)
    assert np.array_equal(_rounded_products(a, b)[0], [-9.0, 101.0, 40.0, -5.0, 0.0])  # the recorded output
    assert np.array_equal(E[0], [6, 6, 26, 58, 28])


def test_replay_accepts_a_compiled_legacy_record():
    p = rp.plan(31, 277, "zero_sum", "bf16", "local", V2, seed_sep=rp.COMPILED_LEGACY_SEP)
    A, B, E = rp.operands(p)
    a, b = rp.float_operands(p, A, B)
    r = rp.replay_random({"plan": p}, {"actual": _rounded_products(a, b), "input_a_actual": a, "input_b_actual": b})
    assert r["arithmetic_verdict"] == "FAIL_NUMERICAL" and r["output_bad_values"] == 5
    ok = rp.replay_random({"plan": p}, {"actual": E.astype(np.float64), "input_a_actual": a, "input_b_actual": b})
    assert ok["arithmetic_verdict"] == "PASS_OBSERVED"
    with pytest.raises(ValueError):
        rp.replay_random({"plan": dict(p, seed32=p["seed32"] + 1)}, {"actual": E, "input_a_actual": a, "input_b_actual": b})


def test_product_bits_sees_rounded_products_only_where_they_happen():
    def fn(a, b):
        return _rounded_products(a, b) if a.shape[0] == 1 else _bf16(_bf16(a) @ _bf16(b))
    be = _Backend(fn)
    assert pp.product_bits(be, fn, "eager", "bf16", ("v", 1, 655, 5), 8) == (8, False)
    assert pp.product_bits(be, fn, "eager", "bf16", ("m", 128, 600, 4), 8) == (16, True)


def test_measured_product_rounding_narrows_values_and_keeps_round_277_exact():
    p = rp.plan(31, 277, "zero_sum", "bf16", "local", V2, {"s_prod": 8}, seed_sep=rp.COMPILED_LEGACY_SEP)
    assert p["value_bound"] == 15 and p["limits"] == {"s_prod": 8}
    A, B, E = rp.operands(p)
    a, b = rp.float_operands(p, A, B)
    assert np.array_equal(_rounded_products(a, b), E.astype(np.float64))
    for r in range(60):  # every rich and zero-sum BF16 round is exact under the model
        for kind in ("rich_mantissa", "zero_sum"):
            q = rp.plan(31, r, kind, "bf16", "local", V2, {"s_prod": 8})
            if q["batch"] * q["m"] * q["k"] * q["n"] > 2 ** 22:
                continue
            A, B, E = rp.operands(q)
            a, b = rp.float_operands(q, A, B)
            assert np.array_equal(_rounded_products(a, b), E.astype(np.float64)), (kind, r)


def _fake_measure(bits):
    def measure_path(jb, torch, device, path, level="quick"):
        return {"path": path, "declared": path, "kind": "matmul", "multiply_bits": rp.SIG_IN[path],
                "accumulation_bits": rp.SIG_ACC[path], "accumulation": ">= 24 bits",
                "product_bits": bits if path == "bf16" else 16, "product_bits_tested": 16,
                "product_by_shape": [{"shape": "M1 K655 N5", "dims": "1x655x5", "bits": bits if path == "bf16" else 16,
                                      "saturated": False}]}
    return measure_path


def test_soak_uses_measured_product_bits(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "measure_path", _fake_measure(8))
    s = rp.run_soak({"seed": 5, "kinds": ["zero_sum"], "precisions": ["bf16"], "rounds": 4, "duration_s": None,
                     "start_round": 0, "attribution": False}, "cpu", tmp_path, lambda e: None)
    assert s["rounds_failed"] == 0 and s["rounds_completed"] == 4
    row = next(r for r in s["measured_precision"] if r["path"] == "bf16")
    assert "products are kept to 8 bits" in row["notice"] and "1x655x5" in row["notice"]
    rounds = [json.loads(x) for x in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    assert rounds and all(x["value_bound"] <= 15 for x in rounds)


def test_soak_skips_zero_sum_when_products_hold_fewer_than_8_bits(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "measure_path", _fake_measure(6))
    s = rp.run_soak({"seed": 5, "kinds": ["signed_unit", "zero_sum"], "precisions": ["bf16"], "rounds": 3, "duration_s": None,
                     "start_round": 0, "attribution": False}, "cpu", tmp_path, lambda e: None)
    pair = next(r for r in s["unsupported_pairs"] if r["kind"] == "zero_sum")
    assert pair["reason"].startswith("PRODUCTS_MEASURED_NARROW")
    assert "zero_sum@bf16" not in s["cells"] and s["rounds_failed"] == 0


def test_cpu_products_are_exact():
    import torch
    r = rp.measure_path(None, torch, "cpu", "bf16")
    assert r["product_bits"] == r["product_bits_tested"] == 16
    assert any(x["dims"] == "1x655x5" for x in r["product_by_shape"])

from types import SimpleNamespace

import numpy as np
import torch

from aritheia.operators import quantize

SIGNIFICAND_BITS = {"bf16": 8, "fp16": 11, "fp32": 24, "fp64": 53}


class NotApplicable(ValueError):
    """The data type cannot hold this case exactly; `aritheia ops` reports such a case as not applicable."""


def exactness_limit(case, dtype):
    """Why `dtype` cannot hold this case exactly, or None: the exact precondition that `aritheia ops` applies."""
    bits = SIGNIFICAND_BITS.get(dtype)
    if bits is None:
        return None
    expected = np.asarray(case.expected[0], dtype=np.float64)
    if not np.array_equal(quantize(expected, dtype), expected):
        return f"a reference value is not exactly representable in {dtype}"
    requires = getattr(case, "requires", None) or {}
    operand = requires.get("operand_bits")
    if operand is not None and int(operand) > bits:
        return f"the inputs need {int(operand)} significand bits and {dtype} has {bits}"
    accumulator = requires.get("accumulator_bits")
    if accumulator is None and requires.get("max_partial_sum") is not None:
        accumulator = max(1, int(float(requires["max_partial_sum"])).bit_length())
    available = 53 if dtype == "fp64" else 24
    if accumulator is not None and int(accumulator) > available:
        return f"the partial sums need {int(accumulator)} bits and {dtype} accumulates at {available}"
    return None


def assert_probe_exact(operator, params, *, seed=7, device="cpu", candidate=None):
    case = operator.make(dict(params), np.random.RandomState(seed))
    if case.compare != "exact" or len(case.expected) != 1:
        raise ValueError("This helper accepts only single-output exact probes")
    detail = f"{operator.name}: {params}, seed={seed}, device={device}"
    limit = exactness_limit(case, params.get("dtype"))
    if limit:
        raise NotApplicable(f"{detail}: {limit}")
    context = SimpleNamespace(torch=torch, device=device)
    implementation = operator.torch(params, context) if candidate is None else candidate
    with torch.no_grad():
        inputs = [torch.as_tensor(array, device=device) for array in case.inputs]
        output = implementation(*inputs).detach()
    if output.dtype == torch.bfloat16:  # NumPy has no BF16 type; FP32 holds every BF16 value exactly
        output = output.to(torch.float32)
    actual = output.cpu().numpy()
    expected = case.expected[0]
    if actual.shape != expected.shape:
        raise AssertionError(f"{detail}: shape {actual.shape} != {expected.shape}")
    np.testing.assert_array_equal(actual, expected, err_msg=detail)

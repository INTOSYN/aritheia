from types import SimpleNamespace

import numpy as np
import pytest
import torch

from llm_probes import PROBES
from verify_llm import NotApplicable, assert_probe_exact


OPERATORS = {operator.name: operator for operator in PROBES}
BOUNDARIES = (
    ("llm_window_sdpa", "length", {}, (1, 2, 3, 31, 32, 33)),
    ("llm_paged_kv_tail", "length", {"page": 8}, (1, 7, 8, 9, 17)),
    ("llm_moe_grouped_gemm", "inner", {"tokens": 9}, (1, 31, 32, 33, 65)),
    ("llm_int4_dequant", "width", {"group": 8}, (1, 7, 8, 9, 15, 16, 17)),
)


@pytest.mark.parametrize("name,axis,fixed,sizes", BOUNDARIES)
@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
def test_exact_boundaries(name, axis, fixed, sizes, dtype):
    for size in sizes:
        for seed in (7, 17):
            assert_probe_exact(OPERATORS[name], {**fixed, axis: size, "dtype": dtype}, seed=seed)


@pytest.mark.parametrize("name,axis,fixed,sizes", BOUNDARIES)
def test_bf16_in_process(name, axis, fixed, sizes):
    for size in sizes:
        params = {**fixed, axis: size, "dtype": "bf16"}
        if name == "llm_paged_kv_tail":  # its values need 10 significand bits and BF16 has 8
            with pytest.raises(NotApplicable, match="10 significand bits"):
                assert_probe_exact(OPERATORS[name], params, seed=17)
        else:
            assert_probe_exact(OPERATORS[name], params, seed=17)


@pytest.mark.parametrize("name,axis,fixed,sizes", BOUNDARIES)
def test_wide_values(name, axis, fixed, sizes):
    for size in sizes:
        params = {**fixed, axis: size, "values": "wide"}
        for seed in (7, 17):
            assert_probe_exact(OPERATORS[name], {**params, "dtype": "fp32"}, seed=seed)
        with pytest.raises(NotApplicable):
            assert_probe_exact(OPERATORS[name], {**params, "dtype": "fp16"}, seed=17)


@pytest.mark.parametrize("name,axis,fixed,sizes", BOUNDARIES)
@pytest.mark.parametrize("narrow", [torch.float16, torch.bfloat16])
def test_wide_values_reject_a_narrower_type_inside(name, axis, fixed, sizes, narrow):
    operator = OPERATORS[name]
    params = {**fixed, axis: sizes[-1], "values": "wide", "dtype": "fp32"}
    inside = operator.torch(params, SimpleNamespace(torch=torch, device="cpu"))

    def narrowed(*inputs):
        inputs = [x.to(narrow) if x.is_floating_point() else x for x in inputs]
        return inside(*inputs).to(narrow).to(torch.float32)

    with pytest.raises(AssertionError, match=name):
        assert_probe_exact(operator, params, seed=17, candidate=narrowed)


@pytest.mark.parametrize("weights", ["previous", "current"])
@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16", "fp64"])
def test_window_one_sided_weights(weights, dtype):
    for length in (1, 2, 3, 31, 32, 33):
        for seed in (7, 17):
            assert_probe_exact(OPERATORS["llm_window_sdpa"], {"length": length, "weights": weights, "dtype": dtype}, seed=seed)
        assert_probe_exact(OPERATORS["llm_window_sdpa"], {"length": length, "weights": weights, "values": "wide", "dtype": "fp32"}, seed=17)


@pytest.mark.parametrize("weights", ["previous", "current"])
def test_window_rejects_swapped_weights(weights):
    def swapped(query, key, value):
        gap = (query[..., 1:, :] * (key[..., :-1, :] - key[..., 1:, :])).sum(-1, keepdim=True) / query.shape[-1] ** 0.5
        rest = value[..., 1:, :] + torch.sigmoid(-gap) * (value[..., :-1, :] - value[..., 1:, :])
        return torch.cat((value[..., :1, :], rest), dim=-2)

    params = {"length": 33, "dtype": "fp32"}
    assert_probe_exact(OPERATORS["llm_window_sdpa"], {**params, "weights": "equal"}, candidate=swapped)
    with pytest.raises(AssertionError, match="llm_window_sdpa"):
        assert_probe_exact(OPERATORS["llm_window_sdpa"], {**params, "weights": weights}, candidate=swapped)


def test_rejects_wrong_bf16_candidate():
    def unsigned_decode(packed, scales):
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)[:, :9]
        return codes.to(torch.bfloat16) * scales.to(torch.bfloat16)[:, torch.arange(9) // 8]

    with pytest.raises(AssertionError, match="llm_int4_dequant"):
        assert_probe_exact(OPERATORS["llm_int4_dequant"], {"width": 9, "group": 8, "dtype": "bf16"},
                           candidate=unsigned_decode)


def test_rejects_unsigned_int4_candidate():
    def unsigned_decode(packed, scales):
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)[:, :9]
        return codes * scales[:, torch.arange(9) // 8]

    with pytest.raises(AssertionError, match="llm_int4_dequant"):
        assert_probe_exact(OPERATORS["llm_int4_dequant"], {"width": 9, "group": 8, "dtype": "fp32"},
                           candidate=unsigned_decode)


def test_known_int4_byte_order():
    from llm_kernels import int4_dequant

    result = int4_dequant(torch, torch.tensor([[0x78, 0xAF]], dtype=torch.uint8), torch.tensor([[0.5, 2.0]]), 3, 2)
    np.testing.assert_array_equal(result.numpy(), [[-4.0, 3.5, -2.0]])

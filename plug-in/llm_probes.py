import numpy as np

from aritheia.operators import Axes, Case, Operator

import llm_kernels


def wide(params):
    """True for the cases whose values need more significand bits than FP16 has, so that an FP32 path
    that computes in a narrower type inside gives a different answer."""
    return params.get("values", "small") == "wide"


def path_dtype(torch, params):
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}[params["dtype"]]


def window_case(params, rng):
    length = params["length"]
    weights = params.get("weights", "equal")
    shape = (1, 1, length, 8)
    query = np.zeros(shape, dtype=np.float32)
    key = rng.choice([-1, 1], size=shape).astype(np.float32)
    limit = 2**21 if wide(params) else 16
    value = rng.randint(-limit, limit + 1, size=shape)
    expected = value.astype(np.float64)
    if weights == "equal":
        expected[:, :, 1:] = (value[:, :, :-1] + value[:, :, 1:]) / 2
    else:
        # The two scores of a row differ by more than 2,800, so in every floating-point type the
        # weights are exactly 1 and 0 and the row equals one value vector. Each score has a single
        # non-zero term, a power of two, so it needs one significand bit.
        sign = np.where(np.arange(length) % 2 == 0, 1, -1).astype(np.float32)
        key[0, 0, :, 0] = sign
        query[0, 0, :, 0] = (-sign if weights == "previous" else sign) * 4096
        if weights == "previous":
            expected[:, :, 1:] = value[:, :, :-1]
    requires = {"operand_bits": 22, "accumulator_bits": 23} if wide(params) else {"operand_bits": 6, "max_partial_sum": 32}
    return Case((query, key, value.astype(np.float32)), (expected,), requires=requires)


def window_impl(params, ctx):
    dtype = path_dtype(ctx.torch, params)
    return lambda query, key, value: llm_kernels.window_sdpa(ctx.torch, query.to(dtype), key.to(dtype), value.to(dtype))


def page_case(params, rng):
    length, page = params["length"], params["page"]
    count = (length + page - 1) // page
    logical = np.arange(length, dtype=np.int64)[:, None] * 4 + rng.permutation(4)
    logical = (logical * 4097 + 1 if wide(params) else logical).astype(np.float32)
    table = np.roll(rng.permutation(count), 1).astype(np.int64) + 1
    cache = np.full((count + 1, page, 4), -127, dtype=np.float32)
    for position, row in enumerate(logical):
        cache[table[position // page], position % page] = row
    return Case((cache, table), (logical[-2:].copy(),), requires={"operand_bits": 21 if wide(params) else 10})


def page_impl(params, ctx):
    dtype = path_dtype(ctx.torch, params)
    return lambda cache, table: llm_kernels.paged_tail(ctx.torch, cache.to(dtype), table, params["length"])


def moe_case(params, rng):
    count, inner = params["tokens"], params["inner"]
    tokens = rng.choice([-1, 1], size=(count, inner))
    weights = rng.choice([-1, 1], size=(4, inner, 7))
    if wide(params):
        weights = weights * rng.randint(1, 2**17 + 1, size=weights.shape)
    routes = rng.permutation(np.resize([2, 0, 2, 1], count)).astype(np.int64)
    expected = np.stack([row @ weights[expert] for row, expert in zip(tokens, routes)])
    return Case((tokens.astype(np.float32), weights.astype(np.float32), routes), (expected,),
                requires={"operand_bits": 18 if wide(params) else 1, "max_partial_sum": inner * (2**17 if wide(params) else 1)})


def moe_impl(params, ctx):
    dtype = path_dtype(ctx.torch, params)
    return lambda tokens, weights, routes: llm_kernels.grouped_gemm(ctx.torch, tokens.to(dtype), weights.to(dtype), routes)


def int4_case(params, rng):
    width, group = params["width"], params["group"]
    rows = params.get("rows", 3)
    codes = rng.randint(-8, 8, size=(rows, width))
    codes[:, 0] = np.resize([-8, 0, 7], rows)
    groups = (rows, (width + group - 1) // group)
    if wide(params):
        scales = ((rng.randint(2**11, 2**14, size=groups) * 2 + 1) / 2**14).astype(np.float32)
    else:
        scales = rng.choice([0.25, 0.5, 1, 2], size=groups).astype(np.float32)
    packed = np.full((rows, (width + 1) // 2), 0xA0, dtype=np.uint8)
    expected = np.empty((rows, width), dtype=np.float64)
    for column in range(width):
        shift = 4 * (column % 2)
        packed[:, column // 2] &= 255 ^ (15 << shift)
        packed[:, column // 2] |= ((codes[:, column] & 15) << shift).astype(np.uint8)
        expected[:, column] = codes[:, column] * scales[:, column // group]
    return Case((packed, scales), (expected,), requires={"operand_bits": 15 if wide(params) else 4})


def int4_impl(params, ctx):
    dtype = path_dtype(ctx.torch, params)
    return lambda packed, scales: llm_kernels.int4_dequant(ctx.torch, packed, scales.to(dtype), params["width"], params["group"])


def probe(name, axes, make, impl, description):
    return Operator(name=name, shapes=axes, make=make, torch=impl, description=description,
                    dtypes=("fp32", "fp16"), modes=("eager",), kernel_files=("llm_kernels.py", "llm_probes.py"))


PROBES = (
    probe("llm_window_sdpa", Axes(numeric={"length": (1, 65)}, categorical={"values": ["small", "wide"], "weights": ["equal", "previous", "current"]}), window_case, window_impl, "Two-position causal window with equal and one-sided weights"),
    probe("llm_paged_kv_tail", Axes(numeric={"length": (1, 65)}, categorical={"page": [4, 8, 16], "values": ["small", "wide"]}), page_case, page_impl, "Last two logical KV rows through a physical page table"),
    probe("llm_moe_grouped_gemm", Axes(numeric={"tokens": (1, 33), "inner": (1, 65)}, categorical={"values": ["small", "wide"]}), moe_case, moe_impl, "Token-routed expert GEMMs with an empty expert"),
    probe("llm_int4_dequant", Axes(numeric={"width": (1, 65)}, categorical={"group": [4, 8, 16], "values": ["small", "wide"]}), int4_case, int4_impl, "Packed signed INT4 with per-row group scales"),
)

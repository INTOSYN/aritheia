"""Example 3 (integers and indices, several outputs, input and output dtypes differ): gather rows by an int32 index,
then the top-k of each gathered row: outputs are the values (in the input's dtype) and their int64 positions.
Every row has distinct values, so the top-k is unique; the values are compared exactly.

    aritheia ops --plugin examples/gather_topk.py --ops my_gather_topk --device cpu
"""
import numpy as np

import aritheia
from aritheia.operators import Axes, Case, Operator


def make(p, rng):
    n, c, q, k = p["n"], p["c"], p["q"], p["k"]
    if k > c:
        raise ValueError("SHAPE_NOT_VALID: k > c")
    # distinct integers in [-256, 256] per row: exact in bf16 (8 significant bits), fp16 and fp32, and no ties in the top-k
    x = np.stack([rng.permutation(513)[:c] - 256 for _ in range(n)]).astype(np.float32)
    idx = rng.randint(0, n, size=q).astype(np.int32)
    g = x[idx]
    pos = np.argsort(-g, axis=1, kind="stable")[:, :k]
    vals = np.take_along_axis(g, pos, axis=1)
    return Case((x, idx), (vals, pos.astype(np.int64)), desc=f"gather {q} of {n} rows, top-{k} of {c}")


def torch_impl(p, ctx):
    torch = ctx.torch
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "fp64": torch.float64}[p["dtype"]]

    def fn(x, idx):
        g = torch.index_select(x.to(dt), 0, idx.to(torch.int64))
        v, i = torch.topk(g, p["k"], dim=1, largest=True, sorted=True)
        return v, i
    return fn


def jax_impl(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax
    dt = {"fp32": jnp.float32, "bf16": jnp.bfloat16, "fp16": jnp.float16, "fp64": jnp.float64}[p["dtype"]]

    def fn(x, idx):
        g = jnp.take(x.astype(dt), idx, axis=0)
        v, i = lax.top_k(g, p["k"])
        return v, i.astype(jnp.int64) if ctx.x64 else i
    return fn


aritheia.register_operator(Operator(
    name="my_gather_topk", description="gather by int32 index, then top-k values and int64 positions",
    shapes=Axes(numeric={"n": (1, 513), "c": (1, 257), "q": (1, 129), "k": (1, 17)},
                values={"n": [1, 2, 127, 128, 129, 512], "c": [1, 2, 16, 17, 128, 256], "q": [1, 7, 128], "k": [1, 2, 8, 16]},
                base={"n": 17, "c": 16, "q": 7, "k": 2}),
    dtypes=("fp32", "bf16", "fp16"), make=make, torch=torch_impl, jax=jax_impl,
    valid=lambda p: p["k"] <= p["c"], cost=lambda p: p["q"] * p["c"]))

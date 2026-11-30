"""Re-write of the built-in `gather` (exact; integer indices of several widths; PyTorch, JAX, MLX)."""
import numpy as np

import aritheia
from aritheia.operators import Axes, Case, Operator

BUILTIN = "gather"
IDX = {"int32": (np.int32, 2 ** 31 - 1), "int16": (np.int16, 2 ** 15 - 1), "int8": (np.int8, 127), "uint8": (np.uint8, 255)}


def make(p, rng):
    n, c, q = p["n"], p["c"], p["q"]
    dt, top = IDX[p["idx"]]
    if n - 1 > top:
        raise ValueError(f"INDEX_TYPE_{p['idx']}_CANNOT_ADDRESS_{n}")
    x = rng.randint(-99, 99 + 1, size=(n, c)).astype(np.int64)
    if p["op"] == "take":
        idx = rng.randint(0, n, size=q)
        return Case((x.astype(np.float32), idx.astype(dt)), (x[idx],), desc=" ".join(f"{k}={v}" for k, v in p.items()))
    idx2 = rng.randint(0, c, size=(n, 2))
    return Case((x.astype(np.float32), idx2.astype(np.int32)), (np.take_along_axis(x, idx2, axis=1),),
                desc=" ".join(f"{k}={v}" for k, v in p.items()))


def torch_impl(p, ctx):
    torch = ctx.torch
    if p["op"] == "take" and p["idx"] in ("int8", "int16", "uint8"):
        return None
    if p["op"] == "take":
        return lambda x, i: torch.index_select(x, 0, i.to(torch.int64))
    return lambda x, i: torch.gather(x, 1, i.to(torch.int64))


def jax_impl(p, ctx):
    jnp = ctx.jnp
    if p["op"] == "take":
        return lambda x, i: jnp.take(x, i, axis=0)
    return lambda x, i: jnp.take_along_axis(x, i, axis=1)


def mlx_impl(p, ctx):
    mx = ctx.mx
    if p["op"] == "take":
        return lambda x, i: mx.take(x, i, axis=0)
    return lambda x, i: mx.take_along_axis(x, i, axis=1)


def build():
    return Operator(name="rewrite_gather", description="gather re-written through aritheia.operators",
                    shapes=Axes(numeric={"n": (1, 4097), "c": (1, 9), "q": (1, 1025)},
                                categorical={"op": ["take", "along"], "idx": ["int32", "int16", "int8", "uint8"]},
                                base={"n": 129, "c": 3, "q": 5, "op": "take", "idx": "int32"}),
                    make=make, torch=torch_impl, jax=jax_impl, mlx=mlx_impl, cost=lambda p: p["q"] * p["c"])


if __name__ != "__main__":
    aritheia.register_operator(build())

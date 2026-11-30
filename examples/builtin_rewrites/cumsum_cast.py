"""Re-write of the built-in `cumsum_cast` (exact; float -> int32 truncation then cumulative sum; PyTorch, JAX, MLX)."""
import numpy as np

import aritheia
from aritheia.operators import Axes, Case, Operator

BUILTIN = "cumsum_cast"


def make(p, rng):
    x = rng.randint(-40, 41, size=(p["r"], p["c"])) / 4.0
    t = np.trunc(x).astype(np.int64)
    ax = p["axis"]
    e = np.flip(np.cumsum(np.flip(t, ax), ax), ax) if p["reverse"] else np.cumsum(t, ax)
    return Case((x.astype(np.float32),), (e,), desc=" ".join(f"{k}={v}" for k, v in p.items()))


def torch_impl(p, ctx):
    torch = ctx.torch

    def fn(x):
        t = x.to(torch.int32)
        if p["reverse"]:
            return torch.flip(torch.cumsum(torch.flip(t, (p["axis"],)), p["axis"]), (p["axis"],))
        return torch.cumsum(t, p["axis"])
    return fn


def jax_impl(p, ctx):
    jnp, lax = ctx.jnp, ctx.lax
    return lambda x: lax.cumsum(x.astype(jnp.int32), axis=p["axis"], reverse=p["reverse"])


def mlx_impl(p, ctx):
    mx = ctx.mx
    return lambda x: mx.cumsum(x.astype(mx.int32), axis=p["axis"], reverse=p["reverse"])


def build():
    return Operator(name="rewrite_cumsum_cast", description="cumsum after an int32 cast, re-written through aritheia.operators",
                    shapes=Axes(numeric={"r": (1, 1025), "c": (1, 4097)}, categorical={"axis": [0, 1], "reverse": [False, True]},
                                base={"r": 17, "c": 33, "axis": 0, "reverse": False}),
                    make=make, torch=torch_impl, jax=jax_impl, mlx=mlx_impl, cost=lambda p: p["r"] * p["c"])


if __name__ != "__main__":
    aritheia.register_operator(build())

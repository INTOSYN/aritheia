"""Re-write of the built-in `reduce` (exact; sums, max/min, and integer argmax/argmin outputs)."""
import numpy as np

import aritheia
from aritheia.operators import Axes, Case, Operator

BUILTIN = "reduce"


def make(p, rng):
    a, b, c = p["a"], p["b"], p["c"]
    desc = " ".join(f"{k}={v}" for k, v in p.items())
    if p["op"] == "arg":
        x = np.stack([rng.permutation(a * 2)[:a] for _ in range(b * c)], axis=1).reshape(a, b, c)  # distinct values per column
        return Case((x.astype(np.float32),), (np.argmax(x, axis=0), np.argmin(x, axis=0)), desc=desc)
    x = rng.randint(-50, 50 + 1, size=(a, b, c)).astype(np.int64)
    ax = (0, 2)
    return Case((x.astype(np.float32),), (x.sum(axis=ax), x.max(axis=ax), x.min(axis=ax), np.abs(x).sum(axis=ax)), desc=desc)


def torch_impl(p, ctx):
    torch = ctx.torch

    def fn(x):
        if p["op"] == "arg":
            return torch.argmax(x, dim=0), torch.argmin(x, dim=0)
        return x.sum(dim=(0, 2)), x.amax(dim=(0, 2)), x.amin(dim=(0, 2)), x.abs().sum(dim=(0, 2))
    return fn


def jax_impl(p, ctx):
    jnp = ctx.jnp

    def fn(x):
        if p["op"] == "arg":
            return jnp.argmax(x, axis=0), jnp.argmin(x, axis=0)
        return x.sum(axis=(0, 2)), x.max(axis=(0, 2)), x.min(axis=(0, 2)), jnp.abs(x).sum(axis=(0, 2))
    return fn


def mlx_impl(p, ctx):
    mx = ctx.mx

    def fn(x):
        if p["op"] == "arg":
            return mx.argmax(x, axis=0), mx.argmin(x, axis=0)
        return x.sum(axis=(0, 2)), x.max(axis=(0, 2)), x.min(axis=(0, 2)), mx.abs(x).sum(axis=(0, 2))
    return fn


def build():
    return Operator(name="rewrite_reduce", description="reductions re-written through aritheia.operators",
                    shapes=Axes(numeric={"a": (1, 4097), "b": (1, 1025), "c": (1, 9)}, categorical={"op": ["values", "arg"]},
                                base={"a": 33, "b": 17, "c": 2, "op": "values"}),
                    make=make, torch=torch_impl, jax=jax_impl, mlx=mlx_impl, cost=lambda p: p["a"] * p["b"] * p["c"])


if __name__ != "__main__":
    aritheia.register_operator(build())

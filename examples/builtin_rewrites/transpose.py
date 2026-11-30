"""Re-write of the built-in `transpose` (exact; two outputs)."""
import aritheia
from aritheia.operators import Axes, Case, Operator

BUILTIN = "transpose"


def make(p, rng):
    import numpy as np
    x = rng.randint(-99, 99 + 1, size=(p["b"], p["r"], p["c"])).astype(np.int64)
    return Case((x.astype(np.float32),), (x.transpose(0, 2, 1), x.transpose(2, 1, 0)),
                desc=" ".join(f"{k}={v}" for k, v in p.items()))


def torch_impl(p, ctx):
    return lambda x: (x.transpose(1, 2).contiguous(), x.permute(2, 1, 0).contiguous())


def jax_impl(p, ctx):
    j = ctx.jnp
    return lambda x: (j.transpose(x, (0, 2, 1)), j.transpose(x, (2, 1, 0)))


def mlx_impl(p, ctx):
    mx = ctx.mx
    return lambda x: (mx.transpose(x, (0, 2, 1)), mx.transpose(x, (2, 1, 0)))


def build():
    return Operator(name="rewrite_transpose", description="transposes re-written through aritheia.operators",
                    shapes=Axes(numeric={"b": (1, 9), "r": (1, 1025), "c": (1, 1025)},
                                base={"b": 1, "r": 8, "c": 128}),
                    make=make, torch=torch_impl, jax=jax_impl, mlx=mlx_impl, cost=lambda p: p["b"] * p["r"] * p["c"])


if __name__ != "__main__":
    aritheia.register_operator(build())

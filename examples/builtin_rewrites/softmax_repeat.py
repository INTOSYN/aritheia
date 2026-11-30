"""Re-write of the `softmax_repeat` cases of the built-in `rc_self_consistency` (self-consistency: two identical runs
must agree bitwise; this says the results are consistent, not that they are correct)."""
import aritheia
from aritheia.operators import Axes, Case, Operator, quantize

BUILTIN = "rc_self_consistency"
FMT_EMIN = {"fp32": -126, "bf16": -126, "fp16": -14, "fp64": -1022}


def make(p, rng):
    import numpy as np
    fmt, rows, n = p["dtype"], p["rows"], p["n"]
    x = quantize(rng.standard_normal((rows, n)) * 3.0, fmt)
    return Case((np.asarray(x, np.float32),), (), compare="self", desc=f"softmax_repeat {fmt} {rows}x{n}",
                self_floor=2.0 ** FMT_EMIN[fmt] * 16)


def torch_impl(p, ctx):
    t = ctx.torch
    dt = {"fp32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[p["dtype"]]
    return lambda x: (t.nn.functional.softmax(x.to(dt), -1), t.nn.functional.softmax(x.to(dt), -1))


def jax_impl(p, ctx):
    j, jax = ctx.jnp, ctx.jax
    dt = {"fp32": j.float32, "bf16": j.bfloat16, "fp16": j.float16, "fp64": j.float64}[p["dtype"]]
    return lambda x: (jax.nn.softmax(x.astype(dt), axis=-1), jax.nn.softmax(x.astype(dt), axis=-1))


def build():
    return Operator(name="rewrite_softmax_repeat", description="softmax run twice, self-consistency, re-written",
                    shapes=Axes(numeric={"rows": (1, 8), "n": (1, 17)}, categorical={"which": ["softmax_repeat"]},
                                values={"rows": [2, 8], "n": [16, 17]}, base={"rows": 2, "n": 16, "which": "softmax_repeat"}),
                    dtypes=("fp32", "bf16", "fp16"), make=make, torch=torch_impl, jax=jax_impl, cost=lambda p: p["rows"] * p["n"])


if __name__ != "__main__":
    aritheia.register_operator(build())

"""Example 2 (with rounding): a user's RMSNorm variant, the error bound derived by aritheia.operators.bound_case.

    aritheia ops --plugin examples/rmsnorm_bound.py --ops my_rmsnorm --device cpu
"""

import aritheia
from aritheia.operators import Axes, Operator, bound_case, quantize

EPS = 1e-6


def make(p, rng):
    fmt = p["dtype"]
    x = quantize(rng.standard_normal((p["rows"], p["n"])) * p["scale"], fmt)
    w = quantize(rng.standard_normal(p["n"]), fmt)
    # the formula in the bound model's arithmetic: expected values and a guaranteed radius for this format
    return bound_case([x, w], lambda x, w: x * ((x * x).mean() + EPS).rsqrt() * w, fmt, f"my_rmsnorm {p['rows']}x{p['n']} {fmt}")


def torch_impl(p, ctx):
    torch = ctx.torch
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "fp64": torch.float64}[p["dtype"]]

    def fn(x, w):
        x, w = x.to(dt), w.to(dt)
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * w
    return fn


aritheia.register_operator(Operator(
    name="my_rmsnorm", description="RMSNorm written by the user (x * rsqrt(mean(x^2) + eps) * w)",
    shapes=Axes(numeric={"rows": (1, 9), "n": (1, 2049)}, categorical={"scale": [0.1, 3.0]},
                values={"rows": [1, 2, 8], "n": [1, 2, 16, 17, 128, 1025, 2048]}, base={"rows": 2, "n": 16}),
    dtypes=("fp32", "bf16", "fp16"), make=make, torch=torch_impl, cost=lambda p: p["rows"] * p["n"]))

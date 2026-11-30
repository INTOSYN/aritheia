"""Re-write of the built-in `rb_rmsnorm` (with rounding: a derived bound from aritheia.operators.bound_case)."""
import aritheia
from aritheia.operators import Axes, Operator, bound_case, quantize

BUILTIN = "rb_rmsnorm"


def make(p, rng):
    fmt, n = p["dtype"], p["n"]
    x = quantize(rng.standard_normal((p["rows"], n)) * p["scale"], fmt)
    w = quantize(rng.standard_normal((n,)) * 1.0, fmt)
    return bound_case([x, w], lambda x, w: x * ((x * x).mean() + 1e-6).rsqrt() * w, fmt, f"RMSNorm {p['rows']}x{n} {fmt}")


def _tdt(t, fmt):
    return {"fp32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[fmt]


def torch_impl(p, ctx):
    t = ctx.torch
    dt = _tdt(t, p["dtype"])

    def fn(*xs):
        xs = [x.to(dt) for x in xs]
        return t.nn.functional.rms_norm(xs[0], (xs[0].shape[-1],), xs[1], eps=1e-6)
    return fn


def build():
    return Operator(name="rewrite_rb_rmsnorm", description="RMSNorm with a derived bound, re-written through aritheia.operators",
                    shapes=Axes(numeric={"rows": (1, 32), "n": (1, 4096)}, categorical={"scale": [0.1, 3.0, 100.0]},
                                values={"rows": [1, 2, 7, 32], "n": [1, 2, 16, 17, 128, 1025, 4096]},
                                base={"rows": 2, "n": 16, "scale": 0.1}),
                    dtypes=("fp32", "bf16", "fp16"), make=make, torch=torch_impl, cost=lambda p: p["rows"] * p["n"])


if __name__ != "__main__":
    aritheia.register_operator(build())

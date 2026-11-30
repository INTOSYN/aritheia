"""Re-write of the built-in `unsigned_compare` (exact; unsigned integers, boolean and integer outputs: four outputs)."""
import numpy as np

import aritheia
from aritheia.operators import Axes, Case, Operator

BUILTIN = "unsigned_compare"


def limits(hi):
    """0, 1, 2, the signed boundary of the same width and the maximum, each with its neighbours."""
    half = (hi + 1) // 2
    return sorted({0, 1, 2, half - 1, half, half + 1, hi - 2, hi - 1, hi})


def make(p, rng):
    """Half of the pairs in a band around the signed boundary (the first third of them equal), then every pair of the
    type's limit values, then random pairs over the whole range, every third of them equal."""
    n, dt = p["n"], p["dtype"]
    hi = 2 ** {"uint8": 8, "uint16": 16, "uint32": 32}[dt] - 1
    w, nb = {"uint8": 20, "uint16": 300, "uint32": 2 ** 20}[dt], (n + 1) // 2
    ba = rng.randint(-w, w, size=nb, dtype=np.int64) + (hi + 1) // 2
    bb = rng.randint(-w, w, size=nb, dtype=np.int64) + (hi + 1) // 2
    bb[: nb // 3] = ba[: nb // 3]
    lim = limits(hi)
    L = len(lim)
    pairs = [(lim[i], lim[(i + s) % L]) for s in range(L) for i in range(L)][:n]
    la = np.array([x for x, _ in pairs], np.int64)
    lb = np.array([y for _, y in pairs], np.int64)
    ra, rb = rng.randint(0, hi + 1, size=n, dtype=np.int64), rng.randint(0, hi + 1, size=n, dtype=np.int64)
    rb[::3] = ra[::3]
    a = np.concatenate([ba, la, ra])[:n]
    b = np.concatenate([bb, lb, rb])[:n]
    a, b = a.astype(dt), b.astype(dt)
    return Case((a, b), ((a < b), (a >= b), np.maximum(a, b), np.minimum(a, b)), desc=dt)


def torch_impl(p, ctx):
    t = ctx.torch
    return lambda a, b: (a < b, a >= b, t.maximum(a, b), t.minimum(a, b))


def jax_impl(p, ctx):
    j = ctx.jnp
    return lambda a, b: (a < b, a >= b, j.maximum(a, b), j.minimum(a, b))


def mlx_impl(p, ctx):
    mx = ctx.mx
    return lambda a, b: (a < b, a >= b, mx.maximum(a, b), mx.minimum(a, b))


def build():
    return Operator(name="rewrite_unsigned_compare", description="unsigned comparisons re-written through aritheia.operators",
                    shapes=Axes(numeric={"n": (1, 4097)}, categorical={"dtype": ["uint8", "uint16", "uint32"]},
                                base={"n": 129, "dtype": "uint8"}),
                    make=make, torch=torch_impl, jax=jax_impl, mlx=mlx_impl, cost=lambda p: p["n"])


if __name__ != "__main__":
    aritheia.register_operator(build())

"""Example 1 (exact): a user's blocked matrix multiply, +/-1 data, a unique integer answer.

    aritheia ops --plugin examples/blocked_gemm.py --ops my_blocked_gemm --device cpu

The shape range reaches the built-in matmul's (m, k, n up to 4096) and the tile can be 0 (no blocking, one product);
the small tiles stay (the tile splits only k). A size-dependent hardware fault can stay unseen on small products, so the
range includes large ones. See docs/OPERATORS.md, "Which shape range can find a fault".
"""
import numpy as np

import aritheia
from aritheia.operators import Axes, Case, Operator


ACTIVE = 128  # +/-1 on at most 128 columns per row of A: every partial sum is an integer of magnitude <= 128,
# exact in fp32, bf16 and fp16 whatever the blocking or summation order


def make(p, rng):
    m, k, n = p["m"], p["k"], p["n"]
    a = np.zeros((m, k), np.float32)
    if k <= ACTIVE:
        a[:] = rng.choice([-1, 1], (m, k))
    else:  # random positions (a repeated position only lowers the count, so the bound still holds)
        cols = rng.randint(0, k, (m, ACTIVE))
        a[np.arange(m)[:, None], cols] = rng.choice([-1, 1], (m, ACTIVE))
    b = rng.choice([-1, 1], (k, n)).astype(np.float32)
    exact = np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)
    return Case((a, b), (exact,), desc=f"blocked {m}x{k}x{n} tile {p['tile'] or 'none'}")


def torch_impl(p, ctx):
    torch = ctx.torch
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "fp64": torch.float64}[p["dtype"]]
    tile = p["tile"]

    def fn(a, b):
        a, b = a.to(dt), b.to(dt)
        if tile == 0:                                 # no blocking: one product, the library chooses the kernel
            return a @ b
        out = torch.zeros(a.shape[0], b.shape[1], dtype=dt, device=a.device)
        for s in range(0, a.shape[1], tile):          # the user's own blocking over the contraction
            out = out + a[:, s:s + tile] @ b[s:s + tile]
        return out
    return fn


def jax_impl(p, ctx):
    jnp = ctx.jnp
    dt = {"fp32": jnp.float32, "bf16": jnp.bfloat16, "fp16": jnp.float16, "fp64": jnp.float64}[p["dtype"]]
    tile = p["tile"]

    def fn(a, b):
        a, b = a.astype(dt), b.astype(dt)
        if tile == 0:
            return a @ b
        out = jnp.zeros((a.shape[0], b.shape[1]), dt)
        for s in range(0, a.shape[1], tile):
            out = out + a[:, s:s + tile] @ b[s:s + tile]
        return out
    return fn


# The base point (1024 x 16 x 1024, no blocking) lies within the default case budget of 2^24 multiply-adds; larger points
# of the sweep run with a larger budget: aritheia ops --plugin examples/blocked_gemm.py --budget 4294967296 ...
aritheia.register_operator(Operator(
    name="my_blocked_gemm", description="blocked GEMM over the contraction, user code",
    shapes=Axes(numeric={"m": (1, 4097), "k": (1, 4097), "n": (1, 4097)}, categorical={"tile": [0, 32, 64, 128]},
                values={"m": [1, 17, 255, 256, 512, 1024, 2049, 4096], "k": [1, 16, 127, 128, 1023, 4096],
                        "n": [1, 31, 256, 257, 512, 1024, 4096]},
                base={"m": 1024, "k": 16, "n": 1024, "tile": 0}),
    dtypes=("fp32", "bf16", "fp16"), make=make, torch=torch_impl, jax=jax_impl,
    cost=lambda p: p["m"] * p["k"] * p["n"]))

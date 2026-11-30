# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Apple MLX implementations of the rounding and linear-algebra checks.

Library functions are MLX's own (mx.softmax, mx.fast.scaled_dot_product_attention, mlx.nn.gelu, mx.linalg.*), because
they are what is being checked. mx.linalg runs only on MLX's CPU device; on the GPU device those checks are not
applicable. MLX has no determinant and no least-squares solver: those checks are not applicable on MLX.
"""
from __future__ import annotations

import math

from .mlx_ops import _mdt
from .rounding_catalog import BLOCK_NAMES


def unary(mx, name):
    import mlx.nn as nn
    return {"exp": mx.exp, "log": mx.log, "sin": mx.sin, "cos": mx.cos, "tanh": mx.tanh, "erf": mx.erf, "sigmoid": mx.sigmoid,
            "sqrt": mx.sqrt, "recip": mx.reciprocal, "gelu": nn.gelu, "silu": nn.silu}[name]


def _ln(mx, x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    return xc * mx.rsqrt((xc * xc).mean(-1, keepdims=True) + eps) * w + b


def _attn(mx, q, k, v):  # [B, T, D] -> MLX's fused attention with the default 1/sqrt(D) scale
    d = q.shape[-1]
    return mx.fast.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], scale=1.0 / math.sqrt(d))[:, 0]


def adamw_step(mx, par, g, m, v, step, lr, b1, b2, eps, wd):
    """The PyTorch single-tensor AdamW update written with MLX operations (same formula as the JAX version)."""
    par = par * (1 - lr * wd)
    m = m + (g - m) * (1 - b1)
    v = v * b2 + g * g * (1 - b2)
    bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
    denom = mx.sqrt(v) / math.sqrt(bc2) + eps
    return par - (lr / bc1) * (m / denom)


def mlx_cr(p, ctx):
    mx = ctx.mx

    def fn(a, b):
        dt = _mdt(mx, p["dtype"])
        a, b = a.astype(dt), b.astype(dt)
        return {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "div": lambda: a / b,
                "recip": lambda: mx.reciprocal(a), "sqrt": lambda: mx.sqrt(a)}[p["op"]]()
    return fn


def mlx_unary(p, ctx):
    mx = ctx.mx
    f = unary(mx, p["fn"])
    return lambda x: f(x.astype(_mdt(mx, p["dtype"])))


def mlx_identity(p, ctx):
    mx = ctx.mx

    def fn(x):
        x = x.astype(_mdt(mx, p["dtype"]))
        return {"x_times_1": lambda: x * 1, "x_plus_minus_zero": lambda: x + mx.full(x.shape, -0.0, x.dtype),
                "x_minus_x": lambda: x - x, "x_div_1": lambda: x / 1, "x_div_x": lambda: x / x,
                "sqrt_of_square": lambda: mx.sqrt(x * x), "times_pow2": lambda: x * 16}[p["which"]]()
    return fn


def mlx_composite_exact(p, ctx):
    mx = ctx.mx
    import mlx.nn as nn
    dt = _mdt(mx, p["dtype"])
    which = p["which"]

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        if which == "softmax_equal":
            return mx.softmax(xs[0], axis=-1)
        if which == "layernorm_constant":
            return _ln(mx, *xs, 1e-5)
        if which.startswith("sdpa"):
            return _attn(mx, *xs)
        if which == "tanimoto":
            q, d = xs
            s = q @ d.T
            den = q.sum(1, keepdims=True) + d.sum(1)[None, :] - s
            return s / mx.maximum(den, 1e-12)
        if which == "mlp_relu_integer":
            x, w1, w2, g = xs

            def loss(x, w1, w2):
                return (nn.relu(x @ w1) @ w2 * g).sum()
            y = nn.relu(x @ w1) @ w2
            gx, gw1, gw2 = mx.grad(loss, argnums=(0, 1, 2))(x, w1, w2)
            return y, gw2, gw1, gx
        par, g = xs
        return adamw_step(mx, par, g, mx.zeros_like(par), mx.zeros_like(par), 1, 2.0 ** -4, 0.0, 0.0, 0.0, 2.0 ** -2)
    return fn


def mlx_composite(p, ctx, which):
    mx = ctx.mx
    import mlx.nn as nn
    dt = _mdt(mx, p["dtype"])

    def block(x, P, eps=1e-5):
        h = _ln(mx, x, P["g1"], P["b1"], eps)
        a = _attn(mx, (h @ P["wq"])[None], (h @ P["wk"])[None], (h @ P["wv"])[None])[0] @ P["wo"]
        x1 = x + a
        h2 = _ln(mx, x1, P["g2"], P["b2"], eps)
        return x1 + nn.gelu(h2 @ P["w1"] + P["c1"]) @ P["w2"] + P["c2"]

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        if which == "softmax":
            return mx.softmax(xs[0], axis=-1)
        if which == "layernorm":
            return _ln(mx, xs[0], xs[1], xs[2], 1e-5)
        if which == "rmsnorm":
            x, w = xs
            return x * mx.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
        if which == "sdpa":
            return _attn(mx, *xs)
        if which == "mlp":
            x, w1, b1, w2, b2, g = xs

            def loss(x, w1, w2):
                return ((nn.gelu(x @ w1 + b1) @ w2 + b2) * g).sum()
            return tuple(mx.grad(loss, argnums=(0, 1, 2))(x, w1, w2))
        if which == "block":
            x, g = xs[0], xs[13]
            P = dict(zip(BLOCK_NAMES, xs[1:13]))
            names = ("wq", "wk", "wv", "wo", "w1", "w2")

            def loss(x, *ws):
                return (block(x, {**P, **dict(zip(names, ws))}) * g).sum()
            return tuple(mx.grad(loss, argnums=tuple(range(7)))(x, *[P[n] for n in names]))
        par, g, m, v = xs
        return adamw_step(mx, par, g, m, v, p["step"], 1e-3, 0.9, 0.999, 1e-8, 0.01)
    return fn


def mlx_matmul_real(p, ctx):
    mx = ctx.mx
    return lambda a, b: mx.matmul(a.astype(_mdt(mx, p["dtype"])), b.astype(_mdt(mx, p["dtype"])))


def mlx_rope(p, ctx):
    mx = ctx.mx

    def fn(x, ang):
        x, ang = x.astype(_mdt(mx, p["dtype"])), ang.astype(_mdt(mx, p["dtype"]))
        h = x.shape[-1] // 2
        rot = mx.concatenate([-x[..., h:], x[..., :h]], -1)
        return x * mx.cos(ang) + rot * mx.sin(ang)
    return fn


def mlx_training(p, ctx):
    mx = ctx.mx
    dt = _mdt(mx, p["dtype"])

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        if p["which"] == "mse_loss":
            return ((xs[0] - xs[1]) ** 2).mean().reshape(1)
        norm = mx.sqrt((xs[0] * xs[0]).sum())
        return norm.reshape(1) if p["which"] == "grad_norm" else xs[0] * (1.0 / (norm + 1e-6))
    return fn


def mlx_consistency(p, ctx):
    mx = ctx.mx
    dt = _mdt(mx, p["dtype"])

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        w = p["which"]
        if w == "softmax_sum":
            return mx.softmax(xs[0], axis=-1).sum(-1, keepdims=True)
        if w == "layernorm_mean":
            return _ln(mx, xs[0], xs[1], xs[2], 1e-5).mean(-1, keepdims=True)
        if w == "sin2_cos2":
            s, c = mx.sin(xs[0]), mx.cos(xs[0])
            return s * s + c * c
        return mx.exp(mx.log(xs[0]))
    return fn


def mlx_self(p, ctx):
    mx, w = ctx.mx, p["which"]
    if w in ("mlp_backward_scaled", "block_backward_scaled"):
        base = mlx_composite(p, ctx, "mlp" if w.startswith("mlp") else "block")

        def fn(*xs):
            a = base(*xs)
            b = base(*xs[:-1], xs[-1] * 16)
            return tuple(a) + tuple(v / 16 for v in b)
        return fn
    dt = _mdt(mx, p["dtype"])
    if w == "elementwise_repeat":
        return lambda x: (mx.tanh(mx.exp(x.astype(dt) / 4) - 1), mx.tanh(mx.exp(x.astype(dt) / 4) - 1))
    return lambda x: (mx.softmax(x.astype(dt), axis=-1), mx.softmax(x.astype(dt), axis=-1))


# ----------------------------------------------------------------------- linear algebra
LINALG_GPU = "MLX_LINALG_RUNS_ON_THE_CPU_DEVICE_ONLY: mx.linalg is not available on the GPU device; run with --device cpu"
COMPLEX128 = ("MLX_HAS_NO_COMPLEX128: complex results (FFT, general eigenvalues) are complex64 even for float64 input, so "
              "the fp64 bound does not apply")


def _lu(mx, A):
    """MLX returns pivot indices p with A = L[p] @ U (MLX docstring); as (P, L, U) with A = P @ L @ U, like SciPy and JAX,
    P is the identity's rows taken in the order p (P[i, p[i]] = 1), since (P @ L)[i] = L[p[i]]."""
    pv, L, U = mx.linalg.lu(A)
    n = A.shape[0]
    P = mx.zeros((n, n), A.dtype).at[mx.arange(n), pv].add(mx.ones((n,), A.dtype))
    return P, L, U


def mlx_la(p, ctx, which):
    mx = ctx.mx
    if ctx.platform == "gpu" and which != "fft":
        return LINALG_GPU
    if which in ("det", "lstsq"):
        return f"MLX_HAS_NO_{which.upper()}: mx.linalg provides no {'determinant' if which == 'det' else 'least-squares solver'}"
    if which in ("fft", "eig") and p["dtype"] == "fp64":
        return COMPLEX128
    dt = _mdt(mx, p["dtype"])

    def fn(*xs):
        xs = [x.astype(dt) if not mx.issubdtype(x.dtype, mx.complexfloating) else x for x in xs]
        A = xs[0]
        if which == "lu":
            return _lu(mx, A)
        if which == "solve":
            return (mx.linalg.solve(A, xs[1]),) + _lu(mx, A)
        if which == "cholesky":
            return (mx.linalg.cholesky(A),)
        if which == "qr":
            return tuple(mx.linalg.qr(A))
        if which == "eigh":
            return tuple(mx.linalg.eigh(A))
        if which == "eig":
            return tuple(mx.linalg.eig(A))
        if which == "svd":
            U, S, Vt = mx.linalg.svd(A)
            k = min(A.shape)
            return U[:, :k], S, Vt[:k]
        if which == "inv":
            return (mx.linalg.inv(A),) + _lu(mx, A)
        return ({"fft": mx.fft.fft, "ifft": mx.fft.ifft, "rfft": mx.fft.rfft}[p["kind"]](A),)
    return fn


def mlx_exact(p, ctx):
    mx = ctx.mx
    w = p["which"]
    if ctx.platform == "gpu" and w != "fft_impulse":
        return LINALG_GPU
    if w in ("diag_pow2_det", "perm_det"):
        return "MLX_HAS_NO_DET: mx.linalg provides no determinant"
    if w == "fft_impulse" and p["dtype"] == "fp64":
        return COMPLEX128
    dt = _mdt(mx, p["dtype"])

    def fn(*xs):
        xs = [x if mx.issubdtype(x.dtype, mx.complexfloating) else x.astype(dt) for x in xs]
        if w == "triangular_integer_solve":
            n = xs[0].shape[0]
            Lu = xs[0] * (1 - mx.eye(n, dtype=xs[0].dtype)) + mx.eye(n, dtype=xs[0].dtype)  # unit diagonal, as JAX's flag
            return mx.linalg.solve_triangular(Lu, xs[1], upper=False)
        if w in ("diag_pow2_solve", "perm_solve"):
            return mx.linalg.solve(xs[0], xs[1])
        if w == "diag_pow2_inv":
            return mx.linalg.inv(xs[0])
        if w == "cholesky_diag_squares":
            return mx.linalg.cholesky(xs[0])
        if w == "fft_impulse":
            return mx.fft.fft(xs[0])
        return mx.linalg.eigvalsh(xs[0])
    return fn


BY_NAME = {"jax_cr": mlx_cr, "jax_unary": mlx_unary, "jax_identity": mlx_identity, "jax_composite_exact": mlx_composite_exact,
           "jax_matmul_real": mlx_matmul_real, "jax_rope": mlx_rope, "jax_training": mlx_training,
           "jax_consistency": mlx_consistency, "jax_self": mlx_self, "jax_exact": mlx_exact}
COMPOSITE = {"rb_softmax": "softmax", "rb_layernorm": "layernorm", "rb_rmsnorm": "rmsnorm", "rb_sdpa": "sdpa",
             "rb_mlp_backward": "mlp", "rb_block_backward": "block", "rb_adamw": "adamw"}
LA = {"la_lu": "lu", "la_solve": "solve", "la_cholesky": "cholesky", "la_qr": "qr", "la_eigh": "eigh", "la_eig": "eig",
      "la_svd": "svd", "la_det": "det", "la_inv": "inv", "la_lstsq": "lstsq", "la_fft": "fft"}


def resolve(op, jax_name):
    if op.category == "linalg" and jax_name == "jax_consistency":
        return _linalg_consistency
    if op.category == "linalg" and jax_name == "jax_self":
        return _linalg_self
    if jax_name in BY_NAME:
        return BY_NAME[jax_name]
    base = op.name[:-5] if op.name.endswith("_fp64") else op.name
    if base in COMPOSITE:
        return lambda p, c, w=COMPOSITE[base]: mlx_composite(p, c, w)
    if base in LA:
        return lambda p, c, w=LA[base]: mlx_la(p, c, w)
    return None


def _linalg_consistency(p, ctx):
    mx = ctx.mx
    w = p["which"]
    if ctx.platform == "gpu" and w != "fft_roundtrip":
        return LINALG_GPU
    if w not in ("fft_roundtrip", "trace_equals_sum_of_eigenvalues", "frobenius_equals_singular_values"):
        return "MLX_HAS_NO_DET: mx.linalg provides no determinant"
    if w == "fft_roundtrip" and p["dtype"] == "fp64":
        return COMPLEX128
    dt = _mdt(mx, p["dtype"])

    def fn(x):
        if w == "fft_roundtrip":
            return (mx.fft.ifft(mx.fft.fft(x)),)
        x = x.astype(dt)
        if w == "trace_equals_sum_of_eigenvalues":
            return (mx.linalg.eigvalsh(x),)
        return (mx.linalg.svd(x, compute_uv=False),)
    return fn


def _linalg_self(p, ctx):
    mx = ctx.mx
    if ctx.platform == "gpu":
        return LINALG_GPU
    dt = _mdt(mx, p["dtype"])
    if p["which"] == "solve_scaled_by_16":
        return lambda A, b: (mx.linalg.solve(A.astype(dt), b.astype(dt)), mx.linalg.solve(A.astype(dt) * 16, b.astype(dt)) * 16)
    return lambda A, b: (mx.linalg.solve(A.astype(dt), b.astype(dt)), mx.linalg.solve(A.astype(dt), b.astype(dt)))

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Apple MLX implementations of the operator checks.

One builder per JAX implementation, keyed by the JAX builder's name (`jax_matmul` -> `mlx_matmul`), so every operator of
the exact, rounding and linear-algebra suites resolves the same way. A builder takes (params, backend) and returns the
function to run, None ("this parameter combination has no equivalent"), or a string (why it cannot run). Host answers,
shapes and data are shared with the other backends; only the device call differs.

MLX facts this module relies on (MLX 0.31.2): inputs are NHWC for convolution and (O, H, W, I) for
weights; mx.topk returns the top values in ascending order, so they are sorted here; there is no loop primitive (loops
are unrolled in Python, so the graph contains the unrolled additions); there are no int4/uint4/FP8 dtypes; float64 and
mx.linalg run on the CPU device only.
"""
from __future__ import annotations

import numpy as np

from . import ops_catalog as oc


def _mdt(mx, name):
    return {"fp32": mx.float32, "tf32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16, "fp64": mx.float64}[name]


def _wdt(mx, name):
    return {"int8": mx.int8, "int16": mx.int16, "int32": mx.int32}.get(name) or _mdt(mx, name)


def _int_dt(mx, name):
    return {"int8": mx.int8, "uint8": mx.uint8, "int16": mx.int16, "int32": mx.int32, "int64": mx.int64}[name]


def _transposed_layout(mx, a):
    """The same values in column-major storage: materialise the transpose, then view it transposed back."""
    return mx.swapaxes(mx.contiguous(mx.swapaxes(a, -1, -2)), -1, -2)


# =========================================================================== exact suite
def mlx_matmul(p, ctx):
    mx = ctx.mx

    def fn(a, b):
        dt = _mdt(mx, p["dtype"])
        a, b = a.astype(dt), b.astype(dt)
        if p["layout_a"] == "transposed":
            a = _transposed_layout(mx, a)
        if p["layout_b"] == "transposed":
            b = _transposed_layout(mx, b)
        return mx.matmul(a, b)
    return fn


def mlx_lowp(p, ctx):
    if p["path"] == "fp4_e2m1":
        return "MLX_HAS_NO_BLOCK_SCALED_FP4: block-scaled FP4 matmul is a PyTorch CUDA (Blackwell) path"
    return ("MLX_MATMUL_HAS_NO_INTEGER_TYPES: MLX matmul accepts floating types only" if p["path"] == "int8"
            else "MLX_HAS_NO_FP8_DTYPE")


def _conv_nchw(mx, x, wt, s, pad, d, lhs_d=1):
    y = mx.conv_general(mx.transpose(x, (0, 2, 3, 1)), mx.transpose(wt, (0, 2, 3, 1)), stride=s, padding=pad,
                        kernel_dilation=d, input_dilation=lhs_d)
    return mx.transpose(y, (0, 3, 1, 2))


def mlx_conv(p, ctx):
    mx = ctx.mx

    def fn(x, wt):
        dt = _mdt(mx, p["dtype"])
        y = _conv_nchw(mx, x.astype(dt), wt.astype(dt), p["s"], p["pad"], p["d"], p.get("lhs_d", 1))
        if p.get("bitcast"):  # a bit-preserving round trip (float32 -> int32 -> float32) between the convolution and the reduction
            y = mx.view(mx.view(y.astype(mx.float32), mx.int32), mx.float32)
        if p.get("reduce"):
            y = y.astype(mx.float32).sum(axis=tuple(p["reduce"]))
        return y
    return fn


def mlx_window(p, ctx):
    mx = ctx.mx
    kh, kw, sh, sw = p["kh"], p["kw"], p["sh"], p["sw"]

    def fn(x):  # every window position as a strided slice; max or exact sum over the window (no average pooling)
        x = x.astype(_wdt(mx, p.get("dtype", "fp32")))
        H, W = x.shape[2], x.shape[3]
        ho, wo = (H - kh) // sh + 1, (W - kw) // sw + 1
        acc = None
        for i in range(kh):
            for j in range(kw):
                part = x[:, :, i:i + sh * (ho - 1) + 1:sh, j:j + sw * (wo - 1) + 1:sw]
                acc = part if acc is None else (mx.maximum(acc, part) if p["op"] == "max" else acc + part)
        return acc
    return fn


def mlx_reduce(p, ctx):
    mx = ctx.mx

    def fn(x):
        if p["op"] == "arg":
            return mx.argmax(x, axis=0), mx.argmin(x, axis=0)
        return x.sum(axis=(0, 2)), x.max(axis=(0, 2)), x.min(axis=(0, 2)), mx.abs(x).sum(axis=(0, 2))
    return fn


def mlx_cumsum(p, ctx):
    mx = ctx.mx
    return lambda x: mx.cumsum(x.astype(mx.int32), axis=p["axis"], reverse=p["reverse"])


def mlx_scatter(p, ctx):
    def fn(z, i, v):
        if p["op"] == "set":
            z = z * 1
            z[i] = v
            return z
        return z.at[i].add(v)
    return fn


def mlx_gather(p, ctx):
    mx = ctx.mx
    if p["op"] == "take":
        return lambda x, i: mx.take(x, i, axis=0)
    return lambda x, i: mx.take_along_axis(x, i, axis=1)


def mlx_dslice(p, ctx):
    mx = ctx.mx
    h, w, h2, w2 = oc._dsizes(p)

    def fn(x, i, j, i2, j2):  # dynamic starts stay device arrays
        y = mx.slice(x, mx.stack([i, j]).astype(mx.int32), (0, 1), (h, w))
        return mx.slice(y, mx.stack([i2, j2]).astype(mx.int32), (0, 1), (h2, w2))
    return fn


def mlx_topk(p, ctx):
    mx = ctx.mx
    if p["op"] == "topk":
        k = min(p["cols"], p["k"])
        return lambda x: (mx.sort(mx.topk(x, k, axis=1), axis=1)[:, ::-1], mx.argsort(-x, axis=1)[:, :k])
    if p["op"] == "topk_axis0":
        k = min(p["rows"], p["k"])
        return lambda x: (mx.sort(mx.topk(x, k, axis=0), axis=0)[::-1], mx.argsort(-x, axis=0)[:k])
    ax = 0 if p["op"] == "sort_axis0" else 1
    return lambda x: (mx.sort(x, axis=ax), mx.argsort(x, axis=ax))


def mlx_approx_topk(p, ctx):
    return "MLX has no approximate top-k (the exact mx.topk is checked by topk_sort)"


def mlx_cast(p, ctx):
    mx, w = ctx.mx, p["which"]
    return {"int8->int32": lambda x: x.astype(mx.int32) * 3, "uint8->int32": lambda x: x.astype(mx.int32) + 1,
            "int16->int32": lambda x: x.astype(mx.int32) - 7, "int32->int8 (wrap)": lambda x: x.astype(mx.int8),
            "int32->uint8 (wrap)": lambda x: x.astype(mx.uint8), "float32->int32 (trunc)": lambda x: x.astype(mx.int32),
            "int32->float32 (exact range)": lambda x: x.astype(mx.float32),
            "int32->int16->int32": lambda x: x.astype(mx.int16).astype(mx.int32)}[w]


def mlx_bitcast(p, ctx):
    mx = ctx.mx
    return (lambda x: mx.view(x, mx.int32)) if p["dir"] == "f32->i32" else (lambda b: mx.view(b, mx.float32))


def mlx_int32(p, ctx):
    mx, w = ctx.mx, p["which"]
    if w == "a*b+c (wrap)":
        return lambda a, b, c: a * b + c
    if w == "floor_divide":
        return lambda a, d: mx.floor_divide(a, d)
    if w == "remainder":
        return lambda a, d: mx.remainder(a, d)
    if w == "shifts":
        return lambda a, s: (mx.left_shift(a, s), mx.right_shift(a, s))
    return lambda a, b: (a & b, a | b, a ^ b)


def mlx_int64(p, ctx):
    mx, w = ctx.mx, p["which"]
    if w == "sign-extend":
        return lambda a, b, c: (a.astype(mx.int64), b.astype(mx.int64), c.astype(mx.int64))
    if w == "div":
        return lambda a, d: mx.floor_divide(a, d)
    if w == "rem":
        return lambda a, d: mx.remainder(a, d)
    if w == "mul (wrap)":
        return lambda a, b: a * b
    return lambda a, b: (a < b, a == b, mx.maximum(a, b))


def mlx_unsigned(p, ctx):
    mx = ctx.mx
    return lambda a, b: (a < b, a >= b, mx.maximum(a, b), mx.minimum(a, b))


def mlx_moves(p, ctx):
    mx = ctx.mx

    def fn(x):
        y = mx.pad(mx.roll(mx.transpose(x, (1, 0, 2)), p["roll"], 0), ((1, 2), (0, 0), (0, 1)))[::-1][:, ::2]
        return mx.tile(mx.concatenate([y, y[::-1]], axis=1), (1, 1, 2))
    return fn


def mlx_transpose(p, ctx):
    mx = ctx.mx
    return lambda x: (mx.transpose(x, (0, 2, 1)), mx.transpose(x, (2, 1, 0)))


def mlx_onehot(p, ctx):
    mx = ctx.mx
    return lambda i, a, b: mx.where(i[..., None] == mx.arange(p["depth"]), a, b)


def mlx_loop(p, ctx):
    mx = ctx.mx
    T, d = p["T"], p["d"]
    if p["kind"] == "scan":
        def fn(x):
            c, rows = mx.zeros((d,), mx.float32), []
            for t in range(x.shape[0]):
                c = c + x[t]
                rows.append(c)
            return mx.stack(rows) if rows else mx.zeros((0, d), mx.float32)
        return fn
    if p["kind"] == "fori":
        def fn(x):
            acc = mx.zeros((d,), mx.float32)
            for i in range(T):
                acc = acc + x[i] * float(i + 1)
            return acc
        return fn
    if p["kind"] == "while_constant":
        def fn(x):  # a constant bound: unrolled on the host (MLX has no loop primitive)
            acc = mx.zeros((d,), mx.float32)
            for i in range(T):
                acc = acc + x[i]
            return acc
        return fn
    return "MLX_HAS_NO_LOOP_PRIMITIVE: a while loop with a trip count held on the device cannot be expressed"


def mlx_const(p, ctx):
    mx = ctx.mx
    n, w = p["n"], p["kind"]
    c, big = oc._consts(p)
    if w in ("cumsum(int32(1.75))", "cumsum(int32(broadcast constant))"):
        c0 = 1.75 if w == "cumsum(int32(1.75))" else oc.broadcast_constant(p)
        return lambda x: x + mx.cumsum(mx.broadcast_to(mx.array(c0), (n,)).astype(mx.int32).astype(mx.float32))
    if w == "cumsum(trunc consts)":
        return lambda x: x + mx.cumsum(mx.array(c).astype(mx.int32)).astype(mx.float32)
    if w == "int16 wrap chain":
        return lambda x: x + mx.array(big.astype(np.int32)).astype(mx.int16).astype(mx.float32)
    if w == "int8 wrap chain":
        return lambda x: x + mx.array(big.astype(np.int32)).astype(mx.int8).astype(mx.float32)
    return lambda x: x + mx.pad(mx.array(c).astype(mx.int32).astype(mx.float32), (2, 3))[::-1][1:n + 1]


def mlx_s2b(p, ctx):
    mx, pad = ctx.mx, p["pad"]
    return oc._s2b_impl(mx, p, lambda x: mx.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))))


def mlx_unpack(p, ctx):
    mx = ctx.mx
    if p["dtype"] in ("int4", "uint4"):
        return "MLX_HAS_NO_4_BIT_INTEGER_DTYPE"
    narrow = {"int8": mx.int8, "uint8": mx.uint8}[p["dtype"]]
    return lambda x: x.astype(narrow).astype(mx.int32) * 3 - 1


def mlx_embedding(p, ctx):
    mx = ctx.mx
    return lambda table, i: mx.take(table, i, axis=0)


def mlx_sparse_add(p, ctx):
    return lambda z, i, v: z.at[i].add(v)


def mlx_segment(p, ctx):
    mx, s = ctx.mx, p["segments"]
    return lambda v, seg: mx.zeros((s,) + tuple(v.shape[1:]), v.dtype).at[seg].add(v)


def mlx_f2idx(p, ctx):
    mx = ctx.mx
    return lambda table, f: table[mx.floor(f).astype(mx.int32)]


def mlx_complex(p, ctx):
    mx = ctx.mx
    return (lambda z: mx.tanh(z)) if p["fn"] == "tanh" else (lambda z: mx.tan(z))


def mlx_roundtrip(p, ctx):
    mx = ctx.mx
    if p["dtype"].startswith("fp8"):
        return "MLX_HAS_NO_FP8_DTYPE"
    dt = {"fp16": mx.float16, "bf16": mx.bfloat16}[p["dtype"]]
    return lambda x: x - x.astype(dt).astype(mx.float32)


def mlx_excess(p, ctx):
    mx = ctx.mx
    dt = mx.float16 if p["dtype"] == "fp16" else mx.bfloat16
    return lambda x: (lambda y: (y + mx.array(1, dt)) - y)(x.astype(dt))


def mlx_opbits(p, ctx):
    mx = ctx.mx
    dt = _mdt(mx, p["dtype"])
    if p["op"] == "matmul":
        return lambda a, b: (a.astype(dt)[:, None] @ b.astype(dt)[None, :1]).reshape(-1).astype(mx.float32)
    return lambda a, b: mx.conv1d(a.astype(dt).reshape(1, -1, 1), b.astype(dt)[:1].reshape(1, 1, 1)).reshape(-1).astype(mx.float32)


def resolve(op):
    """(builder or None, reason): the MLX builder for an operator, found through its JAX builder's name."""
    jb = op.jax
    if jb is None:
        return None, op.jax_na or "no implementation for this backend"
    name = getattr(jb, "__name__", "")
    from . import mlx_ops_rounding
    if name.startswith("jax_") and name[4:] and ("mlx_" + name[4:]) in globals():
        return globals()["mlx_" + name[4:]], None
    b = mlx_ops_rounding.resolve(op, name)
    if b is not None:
        return b, None
    return None, f"no MLX implementation yet for {op.name}"


# The cases that expose precision below the declared type use the ordinary MLX builders
def mlx_matmul_cancel(p, ctx):
    return mlx_matmul(p, ctx)


def mlx_conv_wide(p, ctx):
    return mlx_conv(p, ctx)

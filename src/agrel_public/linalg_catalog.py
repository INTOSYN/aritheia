# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Linear algebra checks: solve, LU, Cholesky, QR, eigh, eig, SVD, det, inverse, least squares, FFT.

Three layers, as for the rounding checks (rounding_catalog.py), reported separately:

  (a) exact       inputs whose answer is exact in any IEEE implementation: integer unit-triangular solves,
                  power-of-two diagonal matrices (solve, inverse, Cholesky of squares; not det, which may be
                  computed through logarithms), permutation
                  matrices (solve, det), eigenvalues of a diagonal matrix. (The FFT of an impulse is not exact
                  under Bluestein-type algorithms and is checked in the residual layer.)
  (b) residual    backward-error bounds from the standard error analyses (Higham, "Accuracy and Stability
                  of Numerical Algorithms", 2nd ed.), evaluated with quantities MEASURED from the
                  backend's own outputs wherever the theorem allows it (an assumption must be
                  covered by a measurement):
                    LU          |P L U - A| <= gamma_n |L||U|                       (Thm 9.3, the backend's L, U)
                    solve       |A x - b| <= gamma_3n P|L||U| |x|                   (Thm 9.4, the SAME backend's L, U)
                    Cholesky    |L L^T - A| <= gamma_{n+1} |L||L^T|                 (Thm 10.3)
                    QR          ||a_j - (QR)_j|| <= c m n u ||a_j||, ||Q^T Q - I||_F (Thm 19.4/19.10)
                    eigh, SVD   ||A V - V W||_F, ||A - U S V^T||_F <= c n^2 u ||A||_F; Weyl for the values
                    eig         ||A v - lambda v|| <= c n^2 u ||A||_F ||v||        (backward stable QR algorithm)
                    det         |d - det A| <= n ||A^-1||_2 gamma_3n || |L||U| ||_2 |det A| (first order, Jacobi)
                    inverse     min(||A X - I||, ||X A - I||) <= n gamma_3n || |L||U| || ||X||      (Ch. 14)
                    lstsq       ||A^T (b - A x)|| <= c m n u ||A||_F (||r|| + ||A||_F ||x|| + ||b||) (Thm 20.3)
                    FFT         ||y - fft(x)||_2 <= log2(n) eta / (1 - log2(n) eta) ||y||_2,
                                eta = mu + gamma_4 (sqrt 2 + mu), mu = 2u (twiddles)  (Thm 24.2; x4 otherwise)
                  c = 8 where the theorems give "a modest constant" (stated assumption); every bound is
                  multiplied by SAFETY = 2. The residual is computed on the host in float64 for FP32 data and
                  with compensated (Dot2) arithmetic for FP64 data, and its own error is added to the bound.
                  A bound exceeded is BOUND_EXCEEDED, never a fault on its own.
  (c) consistency det(A) det(A^-1) = 1, ifft(fft(x)) = x, trace = sum of eigenvalues, ||A||_F^2 = sum of
                  squared singular values, each within a derived bound; and bitwise properties expected of a
                  deterministic implementation (solve(2^4 A, b) = solve(A, b) / 2^4; two identical runs agree),
                  reported as a self-consistency difference, never as an anomaly.

Condition tiers kappa in {1e1, 1e4, 1e7, 1e12} (matrices U diag(sigma) V^T, quantized to the format; the reported
kappa is that of the quantized matrix). Residual (backward-error) checks hold for any kappa; checks of forward
errors (det, det x det(A^-1)) are not judged when n u kappa >= 0.01 ("ill-conditioned: not judged").

On CUDA (cuSOLVER, MAGMA, cuFFT) these bounds assume the
working precision of the requested dtype (TF32 is pinned off for FP32 by the precision-path context).
"""
from __future__ import annotations

import math

import numpy as np

from .ops_catalog import Case, Op
from .shapes import PRIMES, Axes, powers_and_neighbours

SAFETY = 2.0
C_MODEST = 8.0
U = {"fp32": 2.0 ** -24, "fp64": 2.0 ** -53}
KAPPAS = (1e1, 1e4, 1e7, 1e12)
N_VALUES = powers_and_neighbours(1, 256)
# FFT lengths: powers of two and their neighbours, primes, and powers of ten (products of small primes)
FFT_N = sorted(set(powers_and_neighbours(1, 4097)) | set(PRIMES) | {10, 100, 1000})
NP = {"fp32": np.float32, "fp64": np.float64}


def gamma(n, u):
    nu = n * u
    return nu / (1 - nu) if nu < 1 else np.inf


# ======================================================================= host arithmetic
def _split(a):
    c = 134217729.0 * a  # 2^27 + 1 (Dekker)
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def dot2_matmul(A, B):
    """A @ B in float64 as if computed in twice the working precision (Ogita, Rump, Oishi 2005, Dot2)."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    vec = B.ndim == 1
    if vec:
        B = B[:, None]
    s = np.zeros((A.shape[0], B.shape[1]))
    c = np.zeros_like(s)
    for k in range(A.shape[1]):
        p, q = _two_prod(A[:, k:k + 1], B[k:k + 1, :])
        s, e = _two_sum(s, p)
        c = c + (q + e)
    out = s + c
    return out[:, 0] if vec else out


def host_matmul(A, B, fmt):
    """Product of backend outputs on the host and an upper bound of its own error."""
    A, B = np.asarray(A, np.complex128 if np.iscomplexobj(A) or np.iscomplexobj(B) else np.float64), np.asarray(B)
    n = A.shape[-1]
    mag = np.abs(A) @ np.abs(B)
    if fmt == "fp64" and not np.iscomplexobj(A) and not np.iscomplexobj(B):
        return dot2_matmul(A, B), (n * 2.0 ** -104 + 2.0 ** -53) * 4 * mag + 1e-300  # Dot2: ~u^2 n plus final rounding
    return A @ B, gamma(n + 2, 2.0 ** -53) * 2 * mag  # fp64 evaluation of fp32 data


# ======================================================================= inputs
def orth(rng, n):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def make_matrix(rng, m, n, kappa, fmt, kind="general"):
    k = min(m, n)
    sig = np.logspace(0, -math.log10(kappa), k) if k > 1 else np.ones(1)
    if kind == "spd":
        Q = orth(rng, n)
        A = (Q * sig) @ Q.T
        A = (A + A.T) / 2
    elif kind == "symmetric":
        Q = orth(rng, n)
        A = (Q * (sig * rng.choice([-1, 1], n))) @ Q.T
        A = (A + A.T) / 2
    else:
        A = orth(rng, m)[:, :k] * sig @ orth(rng, n)[:k, :]
    A = A.astype(NP[fmt]).astype(np.float64)
    if kind in ("spd", "symmetric"):
        A = np.triu(A) + np.triu(A, 1).T  # exactly symmetric after rounding
    return A


def kappa_of(A):
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else np.inf


def _io(xs, fmt):
    return tuple(np.asarray(x, NP[fmt]) for x in xs)


def _tdt(t, fmt):
    return {"fp32": t.float32, "fp64": t.float64}[fmt]


def _jdt(j, fmt):
    return {"fp32": j.float32, "fp64": j.float64}[fmt]


# ======================================================================= verdict helpers
def _ratio_verdict(pairs, desc):
    """pairs: (name, error array, bound array). Returns (verdict, detail, ratio)."""
    worst, details = 0.0, []
    for name, err, bound in pairs:
        err, bound = np.asarray(err, np.float64), np.asarray(bound, np.float64)
        if not np.all(np.isfinite(err)):
            return "BOUND_EXCEEDED", f"{name}: non-finite result", float("inf")
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(bound > 0, err / bound, np.where(err > 0, np.inf, 0.0))
        rmax = float(np.max(r, initial=0.0))
        worst = max(worst, rmax)
        if rmax > 1:
            i = np.unravel_index(int(np.argmax(r)), r.shape) if r.ndim else ()
            details.append(f"{name}: error {float(err[i] if r.ndim else err):.3e} > bound {float(bound[i] if r.ndim else bound):.3e} "
                           f"(ratio {rmax:.3g})")
    return ("BOUND_EXCEEDED", "; ".join(details), worst) if details else ("PASS", "", worst)


def _custom(inputs, checker, desc, kappa=None):
    c = Case(inputs, (), compare="custom", desc=desc)
    c.checker = checker
    c.kappa = kappa
    return c


# ======================================================================= (b) residual checks
def make_lu(p, rng):
    fmt, n = p["dtype"], p["n"]
    A = make_matrix(rng, n, n, p["kappa"], fmt)
    u = U[fmt]

    def check(out, family):
        P, L, Uf = (np.asarray(o, np.float64) for o in out[:3])
        LU, e1 = host_matmul(L, Uf, fmt)
        PLU, e2 = host_matmul(P, LU, fmt)
        bound = SAFETY * gamma(n, u) * (P @ (np.abs(L) @ np.abs(Uf))) + e1.max() + e2 + 1e-300
        return _ratio_verdict([("P L U - A", np.abs(PLU - A), bound)], "lu")
    return _custom(_io([A], fmt), check, f"LU n={n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_solve(p, rng):
    fmt, n, nrhs = p["dtype"], p["n"], p["nrhs"]
    A = make_matrix(rng, n, n, p["kappa"], fmt)
    b = rng.standard_normal((n, nrhs)).astype(NP[fmt]).astype(np.float64)
    u = U[fmt]

    def check(out, family):
        x, P, L, Uf = (np.asarray(o, np.float64) for o in out[:4])
        Ax, e = host_matmul(A, x, fmt)
        LU = P @ (np.abs(L) @ np.abs(Uf))
        bound = SAFETY * gamma(3 * n, u) * (LU @ np.abs(x)) + e + np.abs(b) * u * 0  # b exact
        return _ratio_verdict([("A x - b (componentwise, measured LU factors)", np.abs(Ax - b), bound)], "solve")
    return _custom(_io([A, b], fmt), check, f"solve n={n} nrhs={nrhs} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_cholesky(p, rng):
    fmt, n = p["dtype"], p["n"]
    A = make_matrix(rng, n, n, p["kappa"], fmt, "spd")
    if p["kappa"] * n * U[fmt] > 0.1:  # Cholesky may legitimately fail (not positive definite in floating point)
        raise ValueError("CHOLESKY_ILL_CONDITIONED_FOR_THIS_FORMAT")
    u = U[fmt]

    def check(out, family):
        L = np.asarray(out[0], np.float64)
        LLt, e = host_matmul(L, L.T, fmt)
        bound = SAFETY * gamma(n + 1, u) * (np.abs(L) @ np.abs(L.T)) + e
        return _ratio_verdict([("L L^T - A", np.abs(LLt - A), bound)], "cholesky")
    return _custom(_io([A], fmt), check, f"Cholesky n={n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_qr(p, rng):
    fmt, m, n = p["dtype"], p["n"] + p["extra_rows"], p["n"]
    A = make_matrix(rng, m, n, p["kappa"], fmt)
    u = U[fmt]

    def check(out, family):
        Q, R = (np.asarray(o, np.float64) for o in out[:2])
        QR, e = host_matmul(Q, R, fmt)
        col = np.linalg.norm(QR - A, axis=0)
        c = C_MODEST * m * n * u
        b1 = SAFETY * c / max(1e-300, 1 - c) * np.linalg.norm(A, axis=0) + np.linalg.norm(e, axis=0)
        QtQ, e2 = host_matmul(Q.T, Q, fmt)
        orth_err = np.linalg.norm(QtQ - np.eye(Q.shape[1]))
        b2 = SAFETY * c * math.sqrt(n) + np.linalg.norm(e2)
        return _ratio_verdict([("columns of A - Q R", col, b1), ("Q^T Q - I", orth_err, b2)], "qr")
    return _custom(_io([A], fmt), check, f"QR {m}x{n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_eigh(p, rng):
    fmt, n = p["dtype"], p["n"]
    A = make_matrix(rng, n, n, p["kappa"], fmt, "symmetric")
    u = U[fmt]
    w_ref = np.linalg.eigvalsh(A)
    nA = np.linalg.norm(A)

    def check(out, family):
        w, V = (np.asarray(o, np.float64) for o in out[:2])
        AV, e = host_matmul(A, V, fmt)
        res = np.linalg.norm(AV - V * w, axis=0)
        c = C_MODEST * n * n * u
        b = SAFETY * c * nA + np.linalg.norm(e, axis=0)
        VtV, e2 = host_matmul(V.T, V, fmt)
        orth_err = np.linalg.norm(VtV - np.eye(n))
        # Weyl: each computed eigenvalue is within ||Delta A||_2 of the exact one (host fp64 reference, its own error added)
        werr = np.abs(np.sort(w) - w_ref)
        bw = SAFETY * c * nA + 4 * n * 2.0 ** -53 * nA
        return _ratio_verdict([("A v - w v", res, b), ("V^T V - I", orth_err, SAFETY * c * math.sqrt(n) + np.linalg.norm(e2)),
                               ("eigenvalues (Weyl)", werr, bw)], "eigh")
    return _custom(_io([A], fmt), check, f"eigh n={n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_eig(p, rng):
    fmt, n = p["dtype"], p["n"]
    A = rng.standard_normal((n, n)).astype(NP[fmt]).astype(np.float64)
    u = U[fmt]
    nA = np.linalg.norm(A)

    def check(out, family):
        w, V = (np.asarray(o, np.complex128) for o in out[:2])
        AV = A @ V
        res = np.linalg.norm(AV - V * w, axis=0) / np.maximum(np.linalg.norm(V, axis=0), 1e-300)
        b = SAFETY * C_MODEST * n * n * u * nA + gamma(n + 2, 2.0 ** -53) * 4 * nA
        return _ratio_verdict([("A v - lambda v (normalised)", res, np.full(res.shape, b))], "eig")
    return _custom(_io([A], fmt), check, f"eig n={n} {fmt}", kappa_of(A))


def make_svd(p, rng):
    fmt, m, n = p["dtype"], p["n"] + p["extra_rows"], p["n"]
    A = make_matrix(rng, m, n, p["kappa"], fmt)
    u = U[fmt]
    s_ref = np.linalg.svd(A, compute_uv=False)
    nA = np.linalg.norm(A)

    def check(out, family):
        Uu, S, Vh = (np.asarray(o, np.float64) for o in out[:3])
        k = S.shape[0]
        US = Uu[:, :k] * S
        USV, e = host_matmul(US, Vh[:k], fmt)
        c = C_MODEST * m * n * u
        res = np.linalg.norm(USV - A)
        b = SAFETY * c * nA + np.linalg.norm(e)
        serr = np.abs(S - s_ref)
        bs = SAFETY * c * nA + 4 * n * 2.0 ** -53 * nA
        UtU = Uu[:, :k].T @ Uu[:, :k]
        VVt = Vh[:k] @ Vh[:k].T
        orth = max(np.linalg.norm(UtU - np.eye(k)), np.linalg.norm(VVt - np.eye(k)))
        return _ratio_verdict([("A - U S V^T", res, b), ("singular values (Weyl)", serr, bs),
                               ("orthogonality of U, V", orth, SAFETY * c * math.sqrt(k) + 8 * k * 2.0 ** -53)], "svd")
    return _custom(_io([A], fmt), check, f"SVD {m}x{n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_det(p, rng):
    fmt, n = p["dtype"], p["n"]
    A = make_matrix(rng, n, n, p["kappa"], fmt)
    sign, logdet = np.linalg.slogdet(A)
    u = U[fmt]
    inv_norm = 1 / np.linalg.svd(A, compute_uv=False)[-1]
    if n * u * kappa_of(A) >= 0.01:
        raise ValueError("ILL_CONDITIONED_FOR_A_FORWARD_ERROR_CHECK")
    if abs(logdet) > 600:
        raise ValueError("DETERMINANT_OUT_OF_RANGE")
    d_ref = sign * math.exp(logdet)

    def check(out, family):
        d = float(np.asarray(out[0], np.float64).reshape(-1)[0])
        P, L, Uf = (np.asarray(o, np.float64) for o in out[1:4])
        lu_norm = np.linalg.norm(P @ (np.abs(L) @ np.abs(Uf)), 2)
        rel = n * inv_norm * gamma(3 * n, u) * lu_norm + gamma(n, u) + 8 * n * 2.0 ** -53 * kappa_of(A)
        if rel >= 0.1:
            return "NOT_APPLICABLE", "NOT_JUDGED: ill-conditioned for a forward-error check (first-order bound >= 10%)", 0.0
        return _ratio_verdict([("det", abs(d - d_ref), SAFETY * rel * abs(d_ref))], "det")
    return _custom(_io([A], fmt), check, f"det n={n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_inv(p, rng):
    fmt, n = p["dtype"], p["n"]
    A = make_matrix(rng, n, n, p["kappa"], fmt)
    u = U[fmt]

    def check(out, family):
        X, P, L, Uf = (np.asarray(o, np.float64) for o in out[:4])
        AX, e1 = host_matmul(A, X, fmt)
        XA, e2 = host_matmul(X, A, fmt)
        I = np.eye(n)
        lu = np.linalg.norm(P @ (np.abs(L) @ np.abs(Uf)), np.inf)
        bound = SAFETY * n * gamma(3 * n, u) * lu * np.linalg.norm(X, np.inf)
        right = np.linalg.norm(AX - I, np.inf) - np.linalg.norm(e1, np.inf)
        left = np.linalg.norm(XA - I, np.inf) - np.linalg.norm(e2, np.inf)
        return _ratio_verdict([("min(||A X - I||, ||X A - I||)", max(0.0, min(right, left)), bound)], "inv")
    return _custom(_io([A], fmt), check, f"inverse n={n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def make_lstsq(p, rng):
    fmt, n = p["dtype"], p["n"]
    m = n + p["extra_rows"]
    A = make_matrix(rng, m, n, p["kappa"], fmt)
    b = rng.standard_normal(m).astype(NP[fmt]).astype(np.float64)
    u = U[fmt]
    nA = np.linalg.norm(A)

    def check(out, family):
        x = np.asarray(out[0], np.float64).reshape(-1)
        Ax, e = host_matmul(A, x, fmt)
        r = b - Ax
        Atr, e2 = host_matmul(A.T, r, fmt)
        c = C_MODEST * m * n * u
        bound = SAFETY * c * nA * (np.linalg.norm(r) + nA * np.linalg.norm(x) + np.linalg.norm(b)) * 2 + \
            np.linalg.norm(A.T @ np.abs(e)) + np.linalg.norm(e2)
        return _ratio_verdict([("A^T (b - A x)", np.linalg.norm(Atr), bound)], "lstsq")
    return _custom(_io([A, b], fmt), check, f"lstsq {m}x{n} kappa={kappa_of(A):.2g} {fmt}", kappa_of(A))


def fft_bound(n, u, y):
    if n <= 1:
        return 2 * u * np.linalg.norm(y)
    L = math.log2(n)
    mu = 2 * u
    eta = mu + gamma(4, u) * (math.sqrt(2) + mu)
    factor = 1.0 if (n & (n - 1)) == 0 else 4.0  # non-power-of-two (mixed radix / Bluestein): stated assumption
    L = math.ceil(L) * factor
    return L * eta / max(1e-300, 1 - L * eta) * np.linalg.norm(y)


def make_fft(p, rng):
    fmt, n, kind = p["dtype"], p["n"], p["kind"]
    u = U[fmt]
    if kind == "rfft":
        x = rng.standard_normal(n).astype(NP[fmt]).astype(np.float64)
        y = np.fft.rfft(x)
    else:
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64 if fmt == "fp32" else np.complex128).astype(np.complex128)
        y = np.fft.fft(x) if kind == "fft" else np.fft.ifft(x)
    ref_err = fft_bound(max(n, 2), 2.0 ** -53, y) * 2

    def check(out, family):
        yy = np.asarray(out[0], np.complex128).reshape(-1)
        if yy.shape != y.shape:
            return "BOUND_EXCEEDED", f"shape {yy.shape} != {y.shape}", float("inf")
        b = SAFETY * fft_bound(n, u, y) + ref_err
        return _ratio_verdict([(f"{kind} (2-norm)", np.linalg.norm(yy - y), b)], "fft")
    xin = x.astype(np.float32 if fmt == "fp32" else np.float64) if kind == "rfft" else x.astype(np.complex64 if fmt == "fp32" else np.complex128)
    return _custom((xin,), check, f"{kind} n={n} {fmt}")


# ----------------------------------------------------------------------- backend implementations
def _torch_lu(t, A):
    P, L, Uf = t.linalg.lu(A)
    return P, L, Uf


def torch_la(p, ctx, which):
    t = ctx.torch
    dt = _tdt(t, p["dtype"])

    def fn(*xs):
        xs = [x.to(dt) if not x.is_complex() else x for x in xs]
        A = xs[0]
        if which == "lu":
            return _torch_lu(t, A)
        if which == "solve":
            return (t.linalg.solve(A, xs[1]),) + _torch_lu(t, A)
        if which == "cholesky":
            return (t.linalg.cholesky(A),)
        if which == "qr":
            return t.linalg.qr(A, mode="reduced")
        if which == "eigh":
            return t.linalg.eigh(A)
        if which == "eig":
            return t.linalg.eig(A)
        if which == "svd":
            return t.linalg.svd(A, full_matrices=False)
        if which == "det":
            return (t.linalg.det(A).reshape(1),) + _torch_lu(t, A)
        if which == "inv":
            return (t.linalg.inv(A),) + _torch_lu(t, A)
        if which == "lstsq":
            return (t.linalg.lstsq(A, xs[1].reshape(-1, 1)).solution,)
        kind = p["kind"]
        return ({"fft": t.fft.fft, "ifft": t.fft.ifft, "rfft": t.fft.rfft}[kind](A),)
    return fn


def jax_la(p, ctx, which):
    j, jax = ctx.jnp, ctx.jax
    dt = _jdt(j, p["dtype"])
    sl = __import__("jax.scipy.linalg", fromlist=["lu"])

    def lu(A):
        P, L, Uf = sl.lu(A)
        return P, L, Uf

    def fn(*xs):
        xs = [x.astype(dt) if not j.iscomplexobj(x) else x for x in xs]
        A = xs[0]
        if which == "lu":
            return lu(A)
        if which == "solve":
            return (j.linalg.solve(A, xs[1]),) + lu(A)
        if which == "cholesky":
            return (j.linalg.cholesky(A),)
        if which == "qr":
            return j.linalg.qr(A, mode="reduced")
        if which == "eigh":
            return j.linalg.eigh(A)
        if which == "eig":
            return j.linalg.eig(A)
        if which == "svd":
            return j.linalg.svd(A, full_matrices=False)
        if which == "det":
            return (j.linalg.det(A).reshape(1),) + lu(A)
        if which == "inv":
            return (j.linalg.inv(A),) + lu(A)
        if which == "lstsq":
            return (j.linalg.lstsq(A, xs[1])[0],)
        return ({"fft": j.fft.fft, "ifft": j.fft.ifft, "rfft": j.fft.rfft}[p["kind"]](A),)
    return fn


# ======================================================================= (a) exact
# diag_pow2_det is not exact in every implementation: JAX computes det through logarithms (measured: 262143.77 for 2^18),
# a legitimate implementation, so it is checked in the residual layer (la_det) instead. perm_det stays: log 1 = 0, exp 0 = 1.
# fft_impulse is not exact in every implementation either: Bluestein / chirp-z algorithms (used for lengths that are not
# powers of two, as in PyTorch CPU, MPS and JAX for n = 17, 127, 255) multiply by a chirp and convolve. The FFT is
# checked in the residual layer (la_fft).
EXACT = ("triangular_integer_solve", "diag_pow2_solve", "diag_pow2_inv", "perm_solve", "perm_det",
         "cholesky_diag_squares", "eigvalsh_diagonal")


def make_exact(p, rng):
    fmt, n, which = p["dtype"], p["n"], p["which"]
    d = np.ldexp(rng.choice([-1.0, 1.0], n), rng.randint(-6, 7, n))
    if which == "triangular_integer_solve":  # unit lower triangular, small integers: forward substitution is exact
        L = np.tril(rng.randint(-1, 2, (n, n)), -1) + np.eye(n)
        x = rng.randint(-2, 3, n).astype(np.float64)
        b = L @ x
        bound = np.abs(np.tril(np.abs(L), -1)).sum(1).max() * 2 + 2
        if np.abs(b).max() > 2 ** 20 or n > 64:
            raise ValueError("INTEGER_SUMS_TOO_LARGE")
        return Case(_io([L, b], fmt), (x,), compare="exact", desc=f"unit triangular integer solve n={n}")
    if which in ("diag_pow2_solve", "diag_pow2_inv", "diag_pow2_det"):
        D = np.diag(d)
        if which == "diag_pow2_solve":
            b = np.ldexp(rng.randint(-8, 9, n).astype(np.float64), 0)
            return Case(_io([D, b], fmt), (b / d,), compare="exact", desc=f"diagonal power-of-two solve n={n}")
        if which == "diag_pow2_inv":
            return Case(_io([D], fmt), (np.diag(1 / d),), compare="exact", desc=f"diagonal power-of-two inverse n={n}")
        det = float(np.prod(d))
        if not (2.0 ** -120 < abs(det) < 2.0 ** 120):
            raise ValueError("DETERMINANT_OUT_OF_RANGE")
        return Case(_io([D], fmt), (np.array([det]),), compare="exact", desc=f"diagonal power-of-two det n={n}")
    if which in ("perm_solve", "perm_det"):
        perm = rng.permutation(n)
        P = np.eye(n)[perm]
        if which == "perm_solve":
            b = rng.randint(-50, 51, n).astype(np.float64)
            return Case(_io([P, b], fmt), (P.T @ b,), compare="exact", desc=f"permutation solve n={n}")
        sign = round(np.linalg.det(P))
        return Case(_io([P], fmt), (np.array([float(sign)]),), compare="exact", desc=f"permutation det n={n}")
    if which == "cholesky_diag_squares":
        return Case(_io([np.diag(d * d)], fmt), (np.diag(np.abs(d)),), compare="exact", desc=f"Cholesky of diag(2^2k) n={n}")
    if which == "fft_impulse":
        x = np.zeros(n, np.complex128)
        x[0] = 1
        return Case((x.astype(np.complex64 if fmt == "fp32" else np.complex128),), (np.ones(n, np.complex128),), compare="exact",
                    desc=f"FFT of an impulse n={n}")
    return Case(_io([np.diag(d)], fmt), (np.sort(d),), compare="exact", desc=f"eigvalsh of a diagonal matrix n={n}")


def torch_exact(p, ctx):
    t = ctx.torch
    dt = _tdt(t, p["dtype"])
    w = p["which"]

    def fn(*xs):
        xs = [x if x.is_complex() else x.to(dt) for x in xs]
        if w == "triangular_integer_solve":
            return t.linalg.solve_triangular(xs[0], xs[1].reshape(-1, 1), upper=False, unitriangular=True).reshape(-1)
        if w in ("diag_pow2_solve", "perm_solve"):
            return t.linalg.solve(xs[0], xs[1])
        if w == "diag_pow2_inv":
            return t.linalg.inv(xs[0])
        if w in ("diag_pow2_det", "perm_det"):
            return t.linalg.det(xs[0]).reshape(1)
        if w == "cholesky_diag_squares":
            return t.linalg.cholesky(xs[0])
        if w == "fft_impulse":
            return t.fft.fft(xs[0])
        return t.linalg.eigvalsh(xs[0])
    return fn


def jax_exact(p, ctx):
    j = ctx.jnp
    dt = _jdt(j, p["dtype"])
    w = p["which"]
    sl = __import__("jax.scipy.linalg", fromlist=["solve_triangular"])

    def fn(*xs):
        xs = [x if j.iscomplexobj(x) else x.astype(dt) for x in xs]
        if w == "triangular_integer_solve":
            return sl.solve_triangular(xs[0], xs[1], lower=True, unit_diagonal=True)
        if w in ("diag_pow2_solve", "perm_solve"):
            return j.linalg.solve(xs[0], xs[1])
        if w == "diag_pow2_inv":
            return j.linalg.inv(xs[0])
        if w in ("diag_pow2_det", "perm_det"):
            return j.linalg.det(xs[0]).reshape(1)
        if w == "cholesky_diag_squares":
            return j.linalg.cholesky(xs[0])
        if w == "fft_impulse":
            return j.fft.fft(xs[0])
        return j.linalg.eigvalsh(xs[0])
    return fn


# ======================================================================= (c) consistency
CONSIST = ("det_times_det_inverse", "fft_roundtrip", "trace_equals_sum_of_eigenvalues", "frobenius_equals_singular_values")
SELF = ("solve_scaled_by_16", "solve_repeat")


def make_consistency(p, rng):
    fmt, n, which = p["dtype"], p["n"], p["which"]
    u = U[fmt]
    if which == "fft_roundtrip":
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64 if fmt == "fp32" else np.complex128)

        def check(out, family):
            y = np.asarray(out[0], np.complex128)
            b = SAFETY * 2 * fft_bound(n, u, x.astype(np.complex128)) + 4 * u * np.linalg.norm(x)
            return _ratio_verdict([("ifft(fft(x)) - x", np.linalg.norm(y - x), b)], "roundtrip")
        return _custom((x,), check, f"ifft(fft(x)) = x n={n} {fmt}")
    if which == "trace_equals_sum_of_eigenvalues":
        A = make_matrix(rng, n, n, p["kappa"], fmt, "symmetric")

        def check(out, family):
            s = float(np.sum(np.asarray(out[0], np.float64)))
            b = SAFETY * (C_MODEST * n * n * u * np.linalg.norm(A) * n + gamma(n, u) * np.abs(np.diag(A)).sum() + n * u * np.abs(out[0]).sum())
            return _ratio_verdict([("sum(eigvalsh) - trace", abs(s - np.trace(A)), b)], "trace")
        return _custom(_io([A], fmt), check, f"trace = sum of eigenvalues n={n} {fmt}", kappa_of(A))
    if which == "frobenius_equals_singular_values":
        A = make_matrix(rng, n + 3, n, p["kappa"], fmt)
        fro2 = float(np.sum(A * A))

        def check(out, family):
            s = np.asarray(out[0], np.float64)
            b = SAFETY * (2 * C_MODEST * (n + 3) * n * u * fro2 + gamma(n, u) * fro2 * 2)
            return _ratio_verdict([("sum(s^2) - ||A||_F^2", abs(float(np.sum(s * s)) - fro2), b)], "fro")
        return _custom(_io([A], fmt), check, f"||A||_F^2 = sum s_i^2 n={n} {fmt}", kappa_of(A))
    A = make_matrix(rng, n, n, p["kappa"], fmt)
    k = kappa_of(A)
    if n * u * k >= 0.01:
        raise ValueError("ILL_CONDITIONED_FOR_A_FORWARD_ERROR_CHECK")
    if abs(np.linalg.slogdet(A)[1]) > 300:
        raise ValueError("DETERMINANT_OUT_OF_RANGE")

    def check(out, family):
        prod = float(np.asarray(out[0], np.float64).reshape(-1)[0]) * float(np.asarray(out[1], np.float64).reshape(-1)[0])
        rel = 2 * n * k * gamma(3 * n, u) * n + 2 * gamma(n, u)
        if rel >= 0.1:
            return "NOT_APPLICABLE", "NOT_JUDGED: ill-conditioned for a forward-error check", 0.0
        return _ratio_verdict([("det(A) det(inv A) - 1", abs(prod - 1), SAFETY * rel)], "detprod")
    return _custom(_io([A], fmt), check, f"det(A) det(A^-1) = 1 n={n} {fmt}", k)


def torch_consistency(p, ctx):
    t = ctx.torch
    dt = _tdt(t, p["dtype"])
    w = p["which"]

    def fn(x):
        if w == "fft_roundtrip":
            return (t.fft.ifft(t.fft.fft(x)),)
        x = x.to(dt)
        if w == "trace_equals_sum_of_eigenvalues":
            return (t.linalg.eigvalsh(x),)
        if w == "frobenius_equals_singular_values":
            return (t.linalg.svdvals(x),)
        return t.linalg.det(x).reshape(1), t.linalg.det(t.linalg.inv(x)).reshape(1)
    return fn


def jax_consistency(p, ctx):
    j = ctx.jnp
    dt = _jdt(j, p["dtype"])
    w = p["which"]

    def fn(x):
        if w == "fft_roundtrip":
            return (j.fft.ifft(j.fft.fft(x)),)
        x = x.astype(dt)
        if w == "trace_equals_sum_of_eigenvalues":
            return (j.linalg.eigvalsh(x),)
        if w == "frobenius_equals_singular_values":
            return (j.linalg.svd(x, compute_uv=False),)
        return j.linalg.det(x).reshape(1), j.linalg.det(j.linalg.inv(x)).reshape(1)
    return fn


def make_self(p, rng):
    fmt, n = p["dtype"], p["n"]
    A = make_matrix(rng, n, n, 10.0, fmt)
    b = rng.standard_normal(n).astype(NP[fmt]).astype(np.float64)
    c = Case(_io([A, b], fmt), (), compare="self", desc=f"{p['which']} n={n} {fmt}")
    c.self_floor = 2.0 ** -1000 if fmt == "fp64" else 2.0 ** -120
    return c


def torch_self(p, ctx):
    t = ctx.torch
    dt = _tdt(t, p["dtype"])
    if p["which"] == "solve_scaled_by_16":
        return lambda A, b: (t.linalg.solve(A.to(dt), b.to(dt)), t.linalg.solve(A.to(dt) * 16, b.to(dt)) * 16)
    return lambda A, b: (t.linalg.solve(A.to(dt), b.to(dt)), t.linalg.solve(A.to(dt), b.to(dt)))


def jax_self(p, ctx):
    j = ctx.jnp
    dt = _jdt(j, p["dtype"])
    if p["which"] == "solve_scaled_by_16":
        return lambda A, b: (j.linalg.solve(A.astype(dt), b.astype(dt)), j.linalg.solve(A.astype(dt) * 16, b.astype(dt)) * 16)
    return lambda A, b: (j.linalg.solve(A.astype(dt), b.astype(dt)), j.linalg.solve(A.astype(dt), b.astype(dt)))


# ======================================================================= catalog
LAYER = {"a": "Layer (a), exact: zero tolerance.",
         "b": "Layer (b), residual: backward-error bound with measured quantities (BOUND_EXCEEDED if exceeded).",
         "c": "Layer (c), self-consistency: relations within derived bounds; bitwise properties are self-consistency differences."}


def catalog():
    LA = "linalg"
    sq = lambda extra=None: Axes(numeric={"n": (1, 257)}, categorical={"kappa": list(KAPPAS), **(extra or {})},  # noqa: E731
                                 values={"n": N_VALUES}, base={"n": 16, "kappa": 10.0})
    rect = lambda: Axes(numeric={"n": (1, 257), "extra_rows": (0, 64)}, categorical={"kappa": list(KAPPAS)},  # noqa: E731
                        values={"n": N_VALUES, "extra_rows": powers_and_neighbours(0, 64)}, base={"n": 16, "extra_rows": 1, "kappa": 10.0})

    def op(name, layer, axes, make, t, j, note, cost, dtypes=("fp32", "fp64"), requires=()):
        o = Op(name, LA, axes, make, t, j, note=LAYER[layer] + " " + note, cost=cost, cross={"dtype": dtypes}, requires=requires)
        o.layer = layer
        return o
    cube = lambda p: p["n"] ** 3 * 8  # noqa: E731
    defs = [
        ("la_exact", "a", Axes(numeric={"n": (1, 257)}, categorical={"which": list(EXACT)}, values={"n": N_VALUES}, base={"n": 16}),
         make_exact, torch_exact, jax_exact, "Integer unit-triangular solve, power-of-two diagonals, permutations, FFT of an impulse, "
         "eigenvalues of a diagonal matrix.", lambda p: p["n"] ** 2),
        ("la_lu", "b", sq(), make_lu, lambda p, c: torch_la(p, c, "lu"), lambda p, c: jax_la(p, c, "lu"), "Higham Thm 9.3.", cube),
        ("la_solve", "b", sq({"nrhs": [1, 3]}), make_solve, lambda p, c: torch_la(p, c, "solve"), lambda p, c: jax_la(p, c, "solve"),
         "Higham Thm 9.4 with the backend's own LU factors.", cube),
        ("la_cholesky", "b", sq(), make_cholesky, lambda p, c: torch_la(p, c, "cholesky"), lambda p, c: jax_la(p, c, "cholesky"),
         "Higham Thm 10.3.", cube),
        ("la_qr", "b", rect(), make_qr, lambda p, c: torch_la(p, c, "qr"), lambda p, c: jax_la(p, c, "qr"), "Higham Thm 19.4, 19.10.", cube),
        ("la_eigh", "b", sq(), make_eigh, lambda p, c: torch_la(p, c, "eigh"), lambda p, c: jax_la(p, c, "eigh"),
         "Residual, orthogonality and Weyl's bound for the eigenvalues.", cube),
        ("la_eig", "b", Axes(numeric={"n": (1, 129)}, values={"n": powers_and_neighbours(1, 129)}, base={"n": 16}),
         make_eig, lambda p, c: torch_la(p, c, "eig"), lambda p, c: jax_la(p, c, "eig"), "Normalised eigenpair residual.", cube),
        ("la_svd", "b", rect(), make_svd, lambda p, c: torch_la(p, c, "svd"), lambda p, c: jax_la(p, c, "svd"),
         "Reconstruction, orthogonality and Weyl's bound for the singular values.", cube),
        ("la_det", "b", sq(), make_det, lambda p, c: torch_la(p, c, "det"), lambda p, c: jax_la(p, c, "det"),
         "First-order forward bound via Jacobi's formula with the backend's LU; ill-conditioned: not judged.", cube),
        ("la_inv", "b", sq(), make_inv, lambda p, c: torch_la(p, c, "inv"), lambda p, c: jax_la(p, c, "inv"),
         "Residual of the inverse (Higham Ch. 14).", cube),
        ("la_lstsq", "b", rect(), make_lstsq, lambda p, c: torch_la(p, c, "lstsq"), lambda p, c: jax_la(p, c, "lstsq"),
         "Normal-equation residual of a backward-stable least-squares solver (Higham Thm 20.3).", cube),
        ("la_fft", "b", Axes(numeric={"n": (1, 4097)}, categorical={"kind": ["fft", "ifft", "rfft"]}, values={"n": FFT_N}, base={"n": 64}),
         make_fft, lambda p, c: torch_la(p, c, "fft"), lambda p, c: jax_la(p, c, "fft"),
         "Higham Thm 24.2 (power-of-two lengths); four times that bound for other lengths (stated assumption).",
         lambda p: p["n"] * max(1, int(math.log2(max(p["n"], 2))))),
        ("la_consistency", "c", sq({"which": list(CONSIST)}), make_consistency, torch_consistency, jax_consistency,
         "det(A) det(A^-1) = 1, ifft(fft(x)) = x, trace = sum of eigenvalues, ||A||_F^2 = sum of squared singular values.", cube),
        ("la_self_consistency", "c", Axes(numeric={"n": (1, 257)}, categorical={"which": list(SELF)}, values={"n": N_VALUES}, base={"n": 16}),
         make_self, torch_self, jax_self, "solve(16 A, b) * 16 = solve(A, b) bitwise; two identical runs agree bitwise.", cube),
    ]
    ops = [op(*d) for d in defs]
    # JAX evaluates FP64 only with x64 enabled: FP64 twins run in the second (x64) pass
    ops += [op(d[0] + "_fp64", d[1], d[2], d[3], None, d[5], d[6] + " (FP64, JAX x64 pass)", d[7], ("fp64",), ("x64",)) for d in defs]
    for o in ops[len(defs):]:
        o.torch_na = "the FP64 case runs in the main operator (PyTorch has FP64 without a separate pass)"
    return ops


def by_name():
    return {o.name: o for o in catalog()}

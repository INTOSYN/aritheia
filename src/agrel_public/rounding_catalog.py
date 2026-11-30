# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Rounding operators: checks for operations whose results are rounded.

Three layers, reported separately:

  (a) exact            zero tolerance. IEEE 754 requires +, -, *, /, sqrt (and reciprocal = 1/x) to be
                       correctly rounded; C99 Annex F / IEEE 754 section 9 fix the special values
                       (exp(+-0) = 1, log(1) = +0, tanh(+-inf) = +-1, ...); algebraic identities that
                       hold exactly in IEEE arithmetic (x*1, x-x = +0, x/x = 1, sqrt(x*x) = |x| when x*x
                       is exact, scaling by 2^k); and composite cases whose every intermediate is exact
                       (softmax of 2^k equal values = 2^-k, LayerNorm of a constant row = beta,
                       single-key attention = v, an integer ReLU MLP forward and backward, one AdamW
                       step with beta1 = beta2 = eps = 0). Flushing subnormals to zero (FTZ/DAZ, used
                       by Apple MPS and XLA on CPU) is reported as a precision-setting difference.
  (b) bounded          results within a derived, conservative bound of a high-precision host
                       reference. Elementwise functions: mpmath at 96 bits (float64 if mpmath is
                       absent, with an extra 4-ulp(fp64) margin), bound = B ulps of the output format
                       (FN_ULPS) plus a documented absolute term (FN_ABS). Composite operations
                       (softmax, LayerNorm, RMSNorm, GELU, attention, MLP and Transformer-block
                       backward, one AdamW step): a midpoint-radius running error analysis (class
                       ET) of the textbook formula with every operation rounded to the tensor's
                       format (u = 2^-p), sums bounded independently of the summation order
                       (gamma_n = n u / (1 - n u)), library functions charged their FN_ULPS bound,
                       derivatives propagated by a small reverse-mode autodiff over the same
                       arithmetic; the check passes if |result - midpoint| <= SAFETY * radius.
                       SAFETY = 2 covers algebraically equivalent formulas (Welford variance,
                       online softmax, scaling q and k separately); this is a stated assumption.
                       The ratio max |error| / bound is recorded for every case.
  (c) self-consistent  relations that hold mathematically (softmax rows sum to 1, sin^2 + cos^2 = 1,
                       exp(log x) = x, LayerNorm output has mean 0), checked within bounds derived in
                       the same way (a violation is a result error), plus properties expected of a
                       deterministic implementation but not required by IEEE 754: a backward pass
                       scaled by 2^4 equals 2^4 times the unscaled one bitwise, and two identical runs
                       agree bitwise. A violation of these is reported as a self-consistency
                       difference, never as an anomaly.

Half formats: for PyTorch on CPU and CUDA, reductions and library functions on bf16/fp16 tensors are
computed in fp32 ("opmath") and rounded; elsewhere (MPS, JAX) every step is assumed to be rounded
to the half format. Both models use the same formula; the second is never smaller.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .ops_catalog import Case, Op
from .shapes import powers_and_neighbours as pn
from .shapes import Axes

FMT = {"fp64": (53, -1022, 1023), "fp32": (24, -126, 127), "fp16": (11, -14, 15), "bf16": (8, -126, 127)}
HALF = ("bf16", "fp16")
SAFETY = 2.0
# Library-function error bounds in ulps of the format the function is computed in. Basis: the largest
# of the documented bounds of the libraries in scope (CUDA libdevice: expf/sinf/cosf 2, logf 1, tanhf 2,
# erff 2 ulp; SLEEF u10 1.0 / u35 3.5 ulp; Metal precise: exp/log/sin/cos 4 ulp), doubled for functions
# whose XLA CPU implementation is undocumented (tanh, erf, sigmoid, gelu: 8 ulp).
FN_ULPS = {"exp": 4, "log": 4, "sin": 4, "cos": 4, "tanh": 8, "erf": 8, "sigmoid": 8, "gelu": 8, "silu": 8, "sqrt": 0.5,
           "rsqrt": 4}  # rsqrt: CUDA rsqrtf 2 ulp, Metal rsqrt (fast) 2 ulp; LayerNorm/RMSNorm use 1/sqrt or rsqrt: bounded as rsqrt
# Absolute terms: PyTorch's vectorized CPU erf is Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7, see
# ATen/cpu/vec), evaluated in fp32 as 1 - t*poly(t)*exp(-x^2): at most 8 roundings of quantities of
# magnitude <= 1, each <= 2^-24, so |error| <= 1.5e-7 + 8 * 2^-24 = 6.27e-7. Not a relative bound: near 0
# its relative error is large (measured 0.5% at x = -3.3e-5).
ERF_ABS = 1.5e-7 + 8 * 2.0 ** -24
FN_ABS = {"erf": ERF_ABS, "gelu_x": 0.5 * ERF_ABS}  # gelu = 0.5 x (1 + erf(x / sqrt 2)): 0.5 |x| times the erf error


# ======================================================================= formats
def quantize(x, fmt, ftz=False):
    """Round float64 values to `fmt` (round to nearest even, subnormals, overflow to inf); exact."""
    x = np.asarray(x, np.float64)
    if fmt == "fp64":
        y = x.copy()
    else:
        p, emin, emax = FMT[fmt]
        with np.errstate(all="ignore"):
            _, e = np.frexp(x)
            q = np.ldexp(1.0, np.maximum(e - 1, emin) - (p - 1))
            y = np.where(np.isfinite(x), np.rint(x / q) * q, x)
            big = math.ldexp(2 - 2.0 ** (1 - p), emax)
            y = np.where(np.isfinite(y) & (np.abs(y) > big), np.copysign(np.inf, x), y)
    if ftz:
        y = flush(y, fmt)
    return y


def flush(x, fmt):
    emin = FMT[fmt][1]
    x = np.asarray(x, np.float64)
    return np.where(np.isfinite(x) & (np.abs(x) < 2.0 ** emin), np.copysign(0.0, x), x)


def ulp(r, fmt):
    p, emin, _ = FMT[fmt]
    a = np.abs(np.asarray(r, np.float64))
    with np.errstate(divide="ignore"):
        e = np.where(a > 0, np.floor(np.log2(np.where(a > 0, a, 1.0))), emin)
    return np.ldexp(1.0, (np.maximum(e, emin) - (p - 1)).astype(int))


def round_fraction(v: Fraction, fmt):
    """Correctly rounded value of an exact rational in `fmt` (round half to even), as float64."""
    if v == 0:
        return 0.0
    p, emin, emax = FMT[fmt]
    sign = -1 if v < 0 else 1
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    q = Fraction(2) ** (max(e, emin) - (p - 1))
    n = a / q
    r = n.numerator // n.denominator
    rem = n - r
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and r % 2 == 1):
        r += 1
    out = r * q
    if out > Fraction(2) ** emax * (2 - Fraction(2) ** (1 - p)):
        return sign * math.inf
    return math.copysign(float(out), sign)  # an underflow to zero keeps its sign


def exact_op(op, a, b, fmt):
    """Correctly rounded +, -, *, /, 1/x, sqrt of float64 arrays of `fmt` values (exact rationals)."""
    out = np.empty(a.shape)
    for i, (x, y) in enumerate(zip(a.reshape(-1), b.reshape(-1))):
        out.reshape(-1)[i] = _exact_scalar(op, float(x), float(y), fmt)
    return out


def _exact_scalar(op, x, y, fmt):
    if op == "sqrt":
        if x < 0:
            return math.nan
        if x == 0 or math.isinf(x):
            return x
        if fmt != "fp64":  # sqrt in float64 is correctly rounded to 53 bits and 53 >= 2p + 2 (p <= 24): innocuous double rounding
            return float(quantize(math.sqrt(x), fmt))
        return _sqrt_fp64(x)
    if op == "recip":
        op, x, y = "div", 1.0, x
    if any(math.isinf(v) or math.isnan(v) for v in (x, y)) or (op == "div" and y == 0):
        with np.errstate(all="ignore"):
            r = {"add": np.float64(x) + y, "sub": np.float64(x) - y, "mul": np.float64(x) * y, "div": np.float64(x) / y}[op]
        return float(quantize(r, fmt))
    fx, fy = Fraction(x), Fraction(y)
    v = {"add": fx + fy, "sub": fx - fy, "mul": fx * fy, "div": fx / fy if fy else None}[op]
    if v == 0:  # IEEE signed zeros: x + (-x) = +0; products and quotients carry the sign
        if op in ("mul", "div"):
            return math.copysign(0.0, math.copysign(1, x) * math.copysign(1, y))
        if op == "add" and math.copysign(1, x) < 0 and math.copysign(1, y) < 0:
            return -0.0
        if op == "sub" and math.copysign(1, x) < 0 and math.copysign(1, y) > 0:
            return -0.0
        return 0.0
    return round_fraction(v, fmt)


def _sqrt_fp64(x):
    """Correctly rounded sqrt of a double: an integer square root with 1100 fractional bits decides the
    53-bit rounding (the square root of a double is never exactly halfway between two doubles)."""
    K = 1100
    f = Fraction(x)
    s = math.isqrt((f.numerator << (2 * K)) // f.denominator)
    return round_fraction(Fraction(s, 1 << K), "fp64")


# ======================================================================= high-precision references
try:
    import mpmath as _mp
    _mp.mp.prec = 96
except ImportError:  # pragma: no cover - mpmath ships with most Python installations
    _mp = None

REF_SOURCE = "mpmath (96 bits)" if _mp else "float64 with a 4-ulp(fp64) margin (mpmath not installed)"


def ref_fn(name, x):
    x = np.asarray(x, np.float64)
    out = np.empty(x.shape)
    flat = out.reshape(-1)
    for i, v in enumerate(x.reshape(-1)):
        flat[i] = _ref_scalar(name, float(v))
    return out


def _ref_scalar(name, v):
    if math.isnan(v):
        return math.nan
    if _mp is None:
        f = {"exp": math.exp, "log": math.log, "sin": math.sin, "cos": math.cos, "tanh": math.tanh, "erf": math.erf,
             "sigmoid": lambda t: 1 / (1 + math.exp(-t)) if t > -700 else 0.0,
             "gelu": lambda t: 0.5 * t * (1 + math.erf(t / math.sqrt(2))),
             "silu": lambda t: t / (1 + math.exp(-t)) if t > -700 else 0.0}[name]
        try:
            return f(v)
        except (OverflowError, ValueError):
            return math.inf if name == "exp" else math.nan
    m = _mp.mpf(v)
    if name == "exp":
        r = _mp.exp(m)
    elif name == "log":
        r = _mp.log(m) if v > 0 else (-_mp.inf if v == 0 else _mp.nan)
    elif name == "sigmoid":
        r = 1 / (1 + _mp.exp(-m))
    elif name == "gelu":
        r = m * (1 + _mp.erf(m / _mp.sqrt(2))) / 2
    elif name == "silu":
        r = m / (1 + _mp.exp(-m))
    else:
        r = getattr(_mp, name)(m)
    return float(r)


REF_MARGIN = 0.0 if _mp else 4 * 2.0 ** -52


# ======================================================================= midpoint-radius arithmetic
class Model:
    """Rounding model of one case: storage format of every tensor and the precision of library
    functions, reductions and matrix-multiply accumulation (see module docstring)."""

    def __init__(self, fmt, family="narrow"):
        p, emin, _ = FMT[fmt]
        self.fmt, self.family = fmt, family
        self.u = 2.0 ** -p                      # rounding of every stored result
        inner = 2.0 ** -24 if (family == "opmath" and fmt in HALF) else self.u
        self.u_fn = inner                       # library functions computed in this precision
        self.u_red = inner                      # sums
        self.u_acc = 2.0 ** -24 if fmt in HALF else self.u  # matmul accumulators (>= 24 bits, measured by platform_probe)
        if family == "narrow" and fmt in HALF:
            self.u_acc = self.u
        self.tiny = 2.0 ** emin                 # covers subnormal rounding and flush-to-zero
        self.max = math.ldexp(2 - 2.0 ** (1 - p), FMT[fmt][2])
        self.reasons = set()  # Why a bound became infinite (shown for cases that are not judged)

    def small(self, v, r=0.0):
        """Absolute term for results that may lie below the smallest normal (subnormal rounding or flush-to-zero)."""
        return np.where(np.abs(v) - r < self.tiny, self.tiny, 0.0)

    def rnd(self, v, r=0.0):
        return self.u * (np.abs(v) + r) + self.small(v, r)

    def gamma(self, n, u):
        nu = n * u
        if nu >= 1:
            self.reasons.add(f"SUM_OF_{n}_TERMS_TOO_LONG_FOR_{'FP32' if u == 2.0 ** -24 else self.fmt.upper()}_ROUNDING (n*u >= 1)")
            return np.inf
        return nu / (1 - nu)


class ET:
    """A value known to lie within [mid - rad, mid + rad], with a tape for reverse-mode derivatives."""
    __array_priority__ = 1000

    def __init__(self, mid, rad, M, parents=(), back=None):
        self.mid = np.asarray(mid, np.float64)
        self.rad = np.broadcast_to(np.asarray(rad, np.float64), self.mid.shape).copy()
        self.rad[np.isnan(self.rad)] = np.inf  # an undefined radius (0 * inf) is unbounded
        # an intermediate that may exceed the format's range may overflow to inf: not modelled, so unbounded (not judged)
        over = np.abs(self.mid) + self.rad > M.max
        if (over & np.isfinite(self.rad)).any():  # a first cause, not the consequence of an already infinite radius
            M.reasons.add(f"INTERMEDIATE_MAY_EXCEED_THE_{M.fmt.upper()}_RANGE")
        self.rad[over] = np.inf
        self.M, self.parents, self.back = M, parents, back

    shape = property(lambda s: s.mid.shape)
    ndim = property(lambda s: s.mid.ndim)

    # -- construction
    @staticmethod
    def leaf(x, M):
        return ET(x, 0.0, M)

    @staticmethod
    def const(c, M, exact=False):
        c = np.asarray(c, np.float64)
        return ET(c, 0.0 if exact else M.u_fn * np.abs(c), M)

    def _c(self, other):
        return other if isinstance(other, ET) else ET.const(other, self.M, exact=_is_exact(other, self.M.fmt))

    # -- arithmetic
    def __add__(a, b):
        b = a._c(b)
        mid = a.mid + b.mid
        rad = a.rad + b.rad
        return ET(mid, rad + a.M.rnd(mid, rad), a.M, (a, b), lambda g: (_unb(g, a.shape), _unb(g, b.shape)))

    __radd__ = __add__

    def __neg__(a):
        return ET(-a.mid, a.rad, a.M, (a,), lambda g: (-g,))

    def __sub__(a, b):
        return a + (-a._c(b))

    def __rsub__(a, b):
        return a._c(b) + (-a)

    def __mul__(a, b):
        b = a._c(b)
        mid = a.mid * b.mid
        rad = np.abs(a.mid) * b.rad + a.rad * np.abs(b.mid) + a.rad * b.rad
        exact = b.rad.max(initial=0) == 0 and b.parents == () and _is_pow2(b.mid)
        return ET(mid, rad + (0 if exact else a.M.rnd(mid, rad)), a.M, (a, b),
                  lambda g: (_unb(g * b, a.shape), _unb(g * a, b.shape)))

    __rmul__ = __mul__

    def __truediv__(a, b):
        b = a._c(b)
        mid = a.mid / b.mid
        den = np.abs(b.mid) - b.rad
        if np.any(den <= 0):
            a.M.reasons.add("DIVISOR_NOT_SEPARATED_FROM_ZERO_BY_ITS_ERROR_BOUND")
        with np.errstate(divide="ignore", invalid="ignore"):
            rad = np.where(den > 0, (a.rad + np.abs(mid) * b.rad) / np.where(den > 0, den, 1), np.inf)
        out = ET(mid, rad + a.M.rnd(mid, rad), a.M, (a, b), None)
        out.back = lambda g: (_unb(g / b, a.shape), _unb(-(g * out) / b, b.shape))
        return out

    def __rtruediv__(a, b):
        return a._c(b) / a

    def __matmul__(a, b):
        M = a.M
        mid = a.mid @ b.mid
        k = a.shape[-1]
        mag = (np.abs(a.mid) + a.rad) @ (np.abs(b.mid) + b.rad)
        rad = np.abs(a.mid) @ b.rad + a.rad @ np.abs(b.mid) + a.rad @ b.rad + M.gamma(k, M.u_acc) * mag
        return ET(mid, rad + M.rnd(mid, rad), M, (a, b), lambda g: (_unb(g @ b.T, a.shape), _unb(a.T @ g, b.shape)))

    @property
    def T(a):
        return ET(np.swapaxes(a.mid, -1, -2), np.swapaxes(a.rad, -1, -2), a.M, (a,), lambda g: (g.T,))

    def sum(a, axis=-1, keepdims=True):
        M = a.M
        n = a.shape[axis]
        mid = a.mid.sum(axis=axis, keepdims=keepdims)
        rad = a.rad.sum(axis=axis, keepdims=keepdims) + M.gamma(n, M.u_red) * (np.abs(a.mid) + a.rad).sum(axis=axis, keepdims=keepdims)
        shape = a.shape

        def back(g):
            gm = g.mid if keepdims else np.expand_dims(g.mid, axis)
            gr = g.rad if keepdims else np.expand_dims(g.rad, axis)
            return (ET(np.broadcast_to(gm, shape), np.broadcast_to(gr, shape), M),)
        return ET(mid, rad + M.rnd(mid, rad), M, (a,), back)

    def mean(a, axis=-1):
        return a.sum(axis) * (1.0 / a.shape[axis])

    def stop(a):
        return ET(a.mid, a.rad, a.M)

    # -- library functions: monotone (or Lipschitz) propagation plus the function's own error
    def _fn(a, name, f, lipschitz=None, back=None):
        M = a.M
        mid = f(a.mid)
        with np.errstate(all="ignore"):
            if lipschitz is not None:
                prop = lipschitz * a.rad
            else:
                prop = np.maximum(np.abs(f(a.mid + a.rad) - mid), np.abs(f(a.mid - a.rad) - mid))
        if not np.all(np.isfinite(prop)) and np.all(np.isfinite(a.rad)):
            M.reasons.add(f"{name.upper()}_ARGUMENT_NOT_SEPARATED_FROM_ITS_DOMAIN_LIMIT")
        prop = np.where(np.isfinite(prop), prop, np.inf)
        own = FN_ULPS[name] * 2 * M.u_fn * (np.abs(mid) + prop) + FN_ABS.get(name, 0.0) + M.small(mid, prop)
        out = ET(mid, prop + own + M.u * (np.abs(mid) + prop), M, (a,), None)
        if back:
            out.back = lambda g: (back(g, out),)
        return out

    def exp(a):
        return a._fn("exp", np.exp, back=lambda g, o: g * o)

    def log(a):
        return a._fn("log", lambda v: np.log(np.where(v > 0, v, np.nan)), back=lambda g, o: g / a)

    def tanh(a):
        return a._fn("tanh", np.tanh, back=lambda g, o: g * (1.0 - o * o))

    def sin(a):
        return a._fn("sin", np.sin, lipschitz=1.0, back=lambda g, o: g * a.cos())

    def cos(a):
        return a._fn("cos", np.cos, lipschitz=1.0, back=lambda g, o: -(g * a.sin()))

    def erf(a):
        from math import erf as _erf
        verf = np.vectorize(_erf)
        return a._fn("erf", lambda v: verf(v) if np.size(v) else v,
                     back=lambda g, o: g * (2.0 / math.sqrt(math.pi)) * (-(a * a)).exp())

    def sqrt(a):
        return a._fn("sqrt", lambda v: np.sqrt(np.where(v >= 0, v, np.nan)), back=lambda g, o: g * 0.5 / o)

    def rsqrt(a):
        """1/sqrt as one library function (GPU rsqrt instructions are not correctly rounded: FN_ULPS['rsqrt'])."""
        return a._fn("rsqrt", lambda v: 1.0 / np.sqrt(np.where(v > 0, v, np.nan)), back=lambda g, o: g * (-0.5) * o * o * o)

    def relu(a):
        M = a.M
        mid = np.maximum(a.mid, 0)
        sure_pos, sure_neg = a.mid - a.rad > 0, a.mid + a.rad < 0
        amb = ~(sure_pos | sure_neg)

        def back(g):
            mask = (a.mid > 0).astype(float)
            extra = np.where(amb, np.abs(g.mid) + g.rad, 0.0)
            return (ET(g.mid * mask, g.rad * (mask + amb) + extra, M),)
        return ET(mid, a.rad, M, (a,), back)

    def max_stop(a, axis=-1):
        """max over an axis as a constant (no derivative); max is 1-Lipschitz."""
        return ET(a.mid.max(axis=axis, keepdims=True), a.rad.max(axis=axis, keepdims=True), a.M)


def _is_pow2(c):
    c = np.abs(np.asarray(c, np.float64))
    with np.errstate(divide="ignore"):
        return bool(np.all((c == 0) | (np.log2(np.where(c > 0, c, 1)) % 1 == 0)))


def _is_exact(c, fmt):
    c = np.asarray(c, np.float64)
    return bool(np.all(quantize(c, fmt) == c))


def _unb(g, shape):
    """Sum a derivative over broadcast dimensions."""
    if not isinstance(g, ET) or g.shape == tuple(shape):
        return g
    while g.ndim > len(shape):
        g = g.sum(axis=0, keepdims=False)
    for i, (gs, s) in enumerate(zip(g.shape, shape)):
        if s == 1 and gs != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def backward(out: ET, seed: ET):
    """Reverse-mode derivatives of `out` (seeded with `seed`) for every node on the tape: {id: ET}."""
    order, seen = [], set()

    def visit(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        for p in n.parents:
            visit(p)
        order.append(n)
    visit(out)
    grads = {id(out): seed}
    for node in reversed(order):
        g = grads.get(id(node))
        if g is None or node.back is None:
            continue
        for parent, gp in zip(node.parents, node.back(g)):
            if gp is None:
                continue
            grads[id(parent)] = grads[id(parent)] + gp if id(parent) in grads else gp
    return grads


# ======================================================================= composite formulas (host side)
def softmax_et(x):
    z = x - x.max_stop()
    e = z.exp()
    return e / e.sum()


def layernorm_et(x, w, b, eps, onepass=False):
    """Two-pass variance by default; onepass=True models var = E[x^2] - E[x]^2 (used by some GPU kernels,
    e.g. observed on Apple MPS), whose error grows with (mean^2 / var) instead of (|mean| / sqrt(var))."""
    mu = x.mean()
    xc = x - mu
    var = ((x * x).mean() - mu * mu) if onepass else (xc * xc).mean()
    rstd = (var + eps).rsqrt()
    return xc * rstd * w + b


def rmsnorm_et(x, w, eps):
    ms = (x * x).mean()
    return x * (ms + eps).rsqrt() * w


def gelu_et(x):
    return 0.5 * x * (1.0 + (x * (1 / math.sqrt(2))).erf())


def sdpa_et(q, k, v):
    s = (q @ k.T) * (1 / math.sqrt(q.shape[-1]))
    return softmax_et(s) @ v


def mlp_et(x, w1, b1, w2, b2):
    return gelu_et(x @ w1 + b1) @ w2 + b2


def block_et(x, P, eps=1e-5, onepass=False):
    h = layernorm_et(x, P["g1"], P["b1"], eps, onepass)
    a = sdpa_et(h @ P["wq"], h @ P["wk"], h @ P["wv"]) @ P["wo"]
    x1 = x + a
    h2 = layernorm_et(x1, P["g2"], P["b2"], eps, onepass)
    return x1 + mlp_et(h2, P["w1"], P["c1"], P["w2"], P["c2"])


# ======================================================================= case helpers
FAMILIES = ("opmath", "narrow")


def _bound_case(inputs, build, fmt, desc, grads_of=None, extra=None):
    """Run the ET model for both rounding families; expected = midpoints, radius by family."""
    expected, radius, reasons = None, {}, {}
    for fam in FAMILIES:
        M = Model(fmt, fam)
        leaves = [ET.leaf(x, M) for x in inputs]
        outs = build(M, leaves)
        if grads_of is not None:  # outs = (loss_tensor, seed); derivatives w.r.t. the named leaves
            y, seed_arr = outs
            grads = backward(y, ET.leaf(seed_arr, M))
            outs = [grads.get(id(leaves[i]), ET(np.zeros(leaves[i].shape), 0.0, M)) for i in grads_of]
        outs = outs if isinstance(outs, (list, tuple)) else [outs]
        mids = tuple(o.mid for o in outs)
        if expected is None:
            expected = mids
        radius[fam] = tuple(SAFETY * o.rad + np.abs(o.mid) * 2.0 ** -50 for o in outs)
        reasons[fam] = sorted(M.reasons) if any(not np.all(np.isfinite(o.rad)) for o in outs) else []
    c = Case(_fmt_inputs(inputs, fmt), expected, compare="bound", desc=desc)
    c.radius = radius
    c.na_reasons = reasons
    if extra:
        c.__dict__.update(extra)
    return c


def _bound_case_any(inputs, builds, fmt, desc, **kw):
    """Several algebraically equivalent formulas: the bound is the largest radius of any of them."""
    cases = [_bound_case(inputs, b, fmt, desc, **kw) for b in builds]
    c = cases[0]
    c.radius = {fam: tuple(np.maximum.reduce([x.radius[fam][i] for x in cases]) for i in range(len(c.expected))) for fam in FAMILIES}
    c.na_reasons = {fam: sorted(set().union(*[set(x.na_reasons.get(fam, [])) for x in cases])) for fam in FAMILIES}
    return c


def _q(rng, shape, fmt, scale=1.0, kind="normal"):
    x = rng.standard_normal(shape) * scale if kind == "normal" else rng.uniform(-scale, scale, shape)
    return quantize(x, fmt)


def _tdt(t, fmt):
    return {"fp32": t.float32, "bf16": t.bfloat16, "fp16": t.float16, "fp64": t.float64}[fmt]


def _jdt(j, fmt):
    return {"fp32": j.float32, "bf16": j.bfloat16, "fp16": j.float16, "fp64": j.float64}[fmt]


# Argument regions per function: tiny (|x| <= 1e-3), unit, moderate, and the function's saturation, overflow or
# underflow region in float32 (exp overflows above ln(FLT_MAX) ~ 88.7)
ELEMENTWISE_RANGES = {
    "exp": {"tiny": (-1e-3, 1e-3), "unit": (-1, 1), "moderate": (-30, 30), "large": (60, 88), "underflow": (-100, -80)},
    "log": {"near_one": (0.99, 1.01), "unit": (0.01, 10), "wide": (1e-30, 1e30), "large": (1e30, 3e38)},
    "sin": {"tiny": (-1e-3, 1e-3), "unit": (-3.2, 3.2), "moderate": (-100, 100), "large": (-1e4, 1e4), "huge": (-1e5, 1e5)},
    "cos": {"tiny": (-1e-3, 1e-3), "unit": (-3.2, 3.2), "moderate": (-100, 100), "large": (-1e4, 1e4), "huge": (-1e5, 1e5)},
    "tanh": {"tiny": (-1e-3, 1e-3), "unit": (-1, 1), "moderate": (-10, 10), "saturated": (9, 20)},
    "sigmoid": {"tiny": (-1e-3, 1e-3), "unit": (-1, 1), "moderate": (-20, 20), "saturated": (-90, -20)},
    "erf": {"tiny": (-1e-3, 1e-3), "unit": (-1, 1), "moderate": (-4, 4), "saturated": (4, 10)},
    "gelu": {"tiny": (-1e-3, 1e-3), "unit": (-1, 1), "moderate": (-6, 6), "negative": (-12, -4), "large": (4, 50)},
    "silu": {"tiny": (-1e-3, 1e-3), "unit": (-1, 1), "moderate": (-20, 20), "negative": (-80, -20), "large": (20, 1e4)},
}
FUNCS = tuple(ELEMENTWISE_RANGES)
RANGE_NAMES = sorted({r for v in ELEMENTWISE_RANGES.values() for r in v})
HALF_SAFE = {"fp16": 6.0e4, "bf16": 3e38, "fp32": 3e38, "fp64": 1e300}
DTYPES = ("fp32", "bf16", "fp16")
DTYPES64 = ("fp32", "bf16", "fp16", "fp64")
N_VALUES = pn(1, 1025)
SCALES = [0.1, 1.0, 10.0, 100.0]  # data scales: powers of ten


def _fmt_inputs(xs, fmt):
    """Inputs travel as float32 (exactly representable; MPS has no float64) except for fp64 cases."""
    return tuple(np.asarray(x, np.float64 if fmt == "fp64" else np.float32) for x in xs)


def _inputs_in_range(rng, n, lo, hi, fmt):
    if lo > 0 and hi / lo > 100:  # log-uniform for wide positive ranges
        x = np.exp(rng.uniform(math.log(lo), math.log(hi), n))
    else:
        x = rng.uniform(lo, hi, n)
    x = np.clip(x, -HALF_SAFE[fmt], HALF_SAFE[fmt])
    return quantize(x, fmt)


# ----------------------------------------------------------------------- (a) correctly rounded
CR_RANGES = {"unit": (0.5, 2.0), "wide": None, "near_one": (1 - 1e-3, 1 + 1e-3), "subnormal": None}


def make_cr(p, rng):
    fmt, op, n = p["dtype"], p["op"], p["n"]
    pbits, emin, emax = FMT[fmt]
    if p["range"] == "wide":
        e = rng.randint(max(emin, -60), min(emax, 60), size=(2, n))
        a, b = (np.ldexp(rng.uniform(1, 2, n) * rng.choice([-1, 1], n), e[i]) for i in range(2))
    elif p["range"] == "subnormal":
        sub = 2.0 ** emin
        a = rng.uniform(-sub, sub, n)
        b = rng.choice([1.0, 0.5, 2.0 ** -3, 3.0], n) if op in ("mul", "div") else rng.uniform(-sub, sub, n)
    else:
        lo, hi = CR_RANGES[p["range"]]
        a, b = rng.uniform(lo, hi, n) * rng.choice([-1, 1], n), rng.uniform(lo, hi, n)
    if op == "sqrt":
        a = np.abs(a)
    a, b = quantize(a, fmt), quantize(b, fmt)
    if op in ("div", "recip"):
        b = np.where(b == 0, 1.0, b)
        a = np.where(a == 0, 1.0, a) if op == "recip" else a
    exp = exact_op(op, a, b, fmt)
    alt = exact_op(op, flush(a, fmt), flush(b, fmt), fmt)
    alt = flush(alt, fmt)
    case = Case(_fmt_inputs((a, b), fmt), (exp,), compare="ieee", desc=f"{op} {fmt} n={n} {p['range']}")
    if not np.array_equal(alt, exp, equal_nan=True):
        case.alternates["flush_to_zero"] = ("flush-to-zero: subnormal inputs and results treated as zero (FTZ/DAZ)", (alt,))
    return case


def torch_cr(p, ctx):
    t = ctx.torch

    def fn(a, b):
        dt = _tdt(t, p["dtype"])
        a, b = a.to(dt), b.to(dt)
        return {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "div": lambda: a / b,
                "recip": lambda: t.reciprocal(a), "sqrt": lambda: t.sqrt(a)}[p["op"]]()
    return fn


def jax_cr(p, ctx):
    j = ctx.jnp

    def fn(a, b):
        dt = _jdt(j, p["dtype"])
        a, b = a.astype(dt), b.astype(dt)
        return {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "div": lambda: a / b,
                "recip": lambda: j.reciprocal(a), "sqrt": lambda: j.sqrt(a)}[p["op"]]()
    return fn


# ----------------------------------------------------------------------- (a) special values and identities
SPECIALS = {
    "exp": [(0.0, 1.0), (-0.0, 1.0), (-math.inf, 0.0), (math.inf, math.inf), (math.nan, math.nan)],
    "log": [(1.0, 0.0), (0.0, -math.inf), (-0.0, -math.inf), (-1.0, math.nan), (math.inf, math.inf), (math.nan, math.nan)],
    "sin": [(0.0, 0.0), (-0.0, -0.0), (math.inf, math.nan), (math.nan, math.nan)],
    "cos": [(0.0, 1.0), (-0.0, 1.0), (math.inf, math.nan)],
    "tanh": [(0.0, 0.0), (-0.0, -0.0), (math.inf, 1.0), (-math.inf, -1.0), (math.nan, math.nan)],
    "erf": [(0.0, 0.0), (-0.0, -0.0), (math.inf, 1.0), (-math.inf, -1.0)],
    "sigmoid": [(0.0, 0.5), (math.inf, 1.0), (-math.inf, 0.0)],
    "sqrt": [(-0.0, -0.0), (0.0, 0.0), (math.inf, math.inf), (-1.0, math.nan), (4.0, 2.0)],
    "recip": [(0.0, math.inf), (-0.0, -math.inf), (math.inf, 0.0), (-math.inf, -0.0)],
}


def make_special(p, rng):
    xs, ys = zip(*SPECIALS[p["fn"]])
    return Case(_fmt_inputs((np.array(xs),), p["dtype"]), (np.array(ys, np.float64),), compare="ieee",
                desc=f"special values {p['fn']} {p['dtype']}")


def _torch_unary(t, name):
    F = t.nn.functional
    return {"exp": t.exp, "log": t.log, "sin": t.sin, "cos": t.cos, "tanh": t.tanh, "erf": t.erf, "sigmoid": t.sigmoid,
            "sqrt": t.sqrt, "recip": t.reciprocal, "gelu": lambda v: F.gelu(v, approximate="none"), "silu": F.silu}[name]


def _jax_unary(ctx, name):
    j, jax = ctx.jnp, ctx.jax
    return {"exp": j.exp, "log": j.log, "sin": j.sin, "cos": j.cos, "tanh": j.tanh, "erf": jax.scipy.special.erf,
            "sigmoid": jax.nn.sigmoid, "sqrt": j.sqrt, "recip": j.reciprocal,
            "gelu": lambda v: jax.nn.gelu(v, approximate=False), "silu": jax.nn.silu}[name]


def torch_unary(p, ctx):
    t = ctx.torch
    f = _torch_unary(t, p["fn"])
    return lambda x: f(x.to(_tdt(t, p["dtype"])))


def jax_unary(p, ctx):
    f = _jax_unary(ctx, p["fn"])
    return lambda x: f(x.astype(_jdt(ctx.jnp, p["dtype"])))


IDENTITIES = ("x_times_1", "x_plus_minus_zero", "x_minus_x", "x_div_1", "x_div_x", "sqrt_of_square", "times_pow2")


def make_identity(p, rng):
    fmt, n, which = p["dtype"], p["n"], p["which"]
    pbits, emin, emax = FMT[fmt]
    e = rng.randint(max(emin + 8, -40), min(emax - 8, 40), n)
    x = quantize(np.ldexp(rng.uniform(1, 2, n) * rng.choice([-1, 1], n), e), fmt)
    if which == "sqrt_of_square":  # x with at most floor(p/2) significant bits, so x*x is exact
        half = pbits // 2
        shift = 1 if fmt == "fp16" else 10  # keep x*x below the fp16 maximum
        x = np.ldexp(np.rint(rng.uniform(2 ** (half - 1), 2 ** half, n)) * rng.choice([-1, 1], n), rng.randint(-shift, shift + 1, n))
        exp = np.abs(x)
    elif which == "x_minus_x":
        exp = np.zeros(n)
    elif which == "x_div_x":
        exp = np.ones(n)
    elif which == "times_pow2":
        exp = x * 2.0 ** 4
    else:
        exp = x.copy()
    return Case(_fmt_inputs((x,), fmt), (exp,), compare="ieee", desc=f"identity {which} {fmt} n={n}")


def torch_identity(p, ctx):
    t = ctx.torch

    def fn(x):
        x = x.to(_tdt(t, p["dtype"]))
        return {"x_times_1": lambda: x * 1, "x_plus_minus_zero": lambda: x + t.full_like(x, -0.0), "x_minus_x": lambda: x - x,
                "x_div_1": lambda: x / 1, "x_div_x": lambda: x / x, "sqrt_of_square": lambda: t.sqrt(x * x),
                "times_pow2": lambda: x * 16}[p["which"]]()
    return fn


def jax_identity(p, ctx):
    j = ctx.jnp

    def fn(x):
        x = x.astype(_jdt(j, p["dtype"]))
        return {"x_times_1": lambda: x * 1, "x_plus_minus_zero": lambda: x + j.full_like(x, -0.0), "x_minus_x": lambda: x - x,
                "x_div_1": lambda: x / 1, "x_div_x": lambda: x / x, "sqrt_of_square": lambda: j.sqrt(x * x),
                "times_pow2": lambda: x * 16}[p["which"]]()
    return fn


# ----------------------------------------------------------------------- (a) exact composite cases
COMPOSITE_EXACT = ("softmax_equal", "layernorm_constant", "sdpa_single_key", "sdpa_identical", "mlp_relu_integer", "adamw_zero_beta",
                   "tanimoto")
INT_LIMIT = {"fp32": 2 ** 24 - 1, "fp16": 2047, "bf16": 255}


def make_composite_exact(p, rng):
    fmt, which, rows = p["dtype"], p["which"], p["rows"]
    k = p["log2n"]
    n = 2 ** k
    if which in ("softmax_equal", "layernorm_constant", "sdpa_identical") and n > 2 ** FMT[fmt][0]:
        raise ValueError("MORE_EQUAL_TERMS_THAN_THE_FORMAT_COUNTS_EXACTLY")  # partial sums j <= n need log2(n) bits
    if which == "softmax_equal":
        x = np.repeat(quantize(rng.uniform(-5, 5, (rows, 1)), fmt), n, axis=1)
        return Case(_fmt_inputs((x,), fmt), (np.full((rows, n), 2.0 ** -k),), compare="exact", desc=f"softmax of {n} equal values")
    if which == "layernorm_constant":  # c = +-2^e: every partial sum j*c is exact for j <= 2^p
        c = np.ldexp(rng.choice([-1, 1], (rows, 1)), rng.randint(-3, 4, (rows, 1)))
        x = np.repeat(c, n, axis=1)
        w, b = quantize(rng.uniform(0.5, 2, n), fmt), quantize(rng.uniform(-1, 1, n), fmt)
        return Case(_fmt_inputs((x, w, b), fmt), (np.broadcast_to(b, (rows, n)).copy(),), compare="exact",
                    desc=f"LayerNorm of a constant row, n={n}")
    if which in ("sdpa_single_key", "sdpa_identical"):
        d = 8
        q = quantize(rng.uniform(-2, 2, (1, rows, d)), fmt)
        keys = 1 if which == "sdpa_single_key" else n
        kk = np.repeat(quantize(rng.uniform(-2, 2, (1, 1, d)), fmt), keys, axis=1)
        v1 = quantize(np.ldexp(rng.choice([-1, 1], (1, 1, d)) * rng.randint(1, 4, (1, 1, d)), 0), fmt)
        vv = np.repeat(v1, keys, axis=1)
        return Case(_fmt_inputs((q, kk, vv), fmt), (np.repeat(v1, rows, axis=1),), compare="exact", desc=f"attention, {keys} identical key(s)")
    if which == "mlp_relu_integer":
        b, din, dh, dout = rows, min(n, 8), min(n, 8), min(n, 4)
        x, w1 = rng.randint(-1, 2, (b, din)), rng.randint(-1, 2, (din, dh))
        w2, g = rng.randint(-1, 2, (dh, dout)), rng.randint(-1, 2, (b, dout))
        pre = x @ w1
        h = np.maximum(pre, 0)
        y = h @ w2
        dh_ = (g @ w2.T) * (pre > 0)
        outs = (y, h.T @ g, x.T @ dh_, dh_ @ w1.T)  # y, dW2, dW1, dx
        if max(np.abs(o).max() for o in outs) > INT_LIMIT[fmt]:
            raise ValueError("INTEGER_SUMS_EXCEED_THE_FORMAT_LIMIT")
        return Case(_fmt_inputs((x, w1, w2, g), fmt), tuple(o.astype(np.float64) for o in outs),
                    compare="exact", desc="integer ReLU MLP forward and backward")  # -0 sums are valid IEEE zeros
    if which == "tanimoto":  # binary fingerprints: integer dot products and counts, then one correctly rounded division
        D = min(8 * n, 2 ** (FMT[fmt][0] - 1))  # the denominator reaches 2D: it must stay an exact integer
        q, d = rng.randint(0, 2, (rows, D)), rng.randint(0, 2, (2 * rows + 1, D))
        s = q @ d.T
        den = q.sum(1, keepdims=True) + d.sum(1)[None, :] - s
        exp = exact_op("div", s.astype(np.float64), np.maximum(den, 1).astype(np.float64), fmt)
        exp = np.where(den == 0, 0.0, exp)
        return Case(_fmt_inputs((q, d), fmt), (exp,), compare="exact", desc=f"Tanimoto similarity D={D}")
    # adamw_zero_beta: beta1 = beta2 = eps = 0, lr = 2^-4, weight decay 2^-2, step 1: p' = p (1 - 2^-6) - 2^-4 sign(g)
    m = rows * n
    pvals = np.ldexp(rng.choice([-1, 1], m), rng.randint(-2, 3, m))
    g = np.ldexp(rng.choice([-1, 1], m), rng.randint(-3, 3, m))
    exp = pvals * (1 - 2.0 ** -6) - 2.0 ** -4 * np.sign(g)
    if not np.array_equal(quantize(exp, fmt), exp):
        raise ValueError("ADAMW_RESULT_NOT_REPRESENTABLE")
    return Case(_fmt_inputs((pvals, g), fmt), (exp,), compare="exact", desc="one AdamW step with beta1 = beta2 = eps = 0")


def torch_composite_exact(p, ctx):
    t = ctx.torch
    F = t.nn.functional
    dt = _tdt(t, p["dtype"])
    which = p["which"]

    def fn(*xs):
        xs = [x.to(dt) for x in xs]
        if which == "softmax_equal":
            return F.softmax(xs[0], dim=-1)
        if which == "layernorm_constant":
            return F.layer_norm(xs[0], (xs[0].shape[-1],), xs[1], xs[2], eps=1e-5)
        if which.startswith("sdpa"):
            return F.scaled_dot_product_attention(xs[0], xs[1], xs[2])
        if which == "tanimoto":  # as in the archived molecule-neighbour scenario
            q, d = xs
            s = q @ d.T
            den = q.sum(dim=1, keepdim=True) + d.sum(dim=1).unsqueeze(0) - s
            return s / den.clamp_min(1e-12)
        if which == "mlp_relu_integer":
            x, w1, w2, g = (v.detach().clone().requires_grad_(True) for v in xs)  # fn.needs_grad (below)
            y = t.relu(x @ w1) @ w2
            (y * g).sum().backward()
            return y.detach(), w2.grad, w1.grad, x.grad
        par = t.nn.Parameter(xs[0].clone())
        par.grad = xs[1].clone()
        opt = t.optim.AdamW([par], lr=2.0 ** -4, betas=(0.0, 0.0), eps=0.0, weight_decay=2.0 ** -2, foreach=False)
        opt.step()
        return par.detach()
    fn.needs_grad = which in ("mlp_relu_integer", "adamw_zero_beta")
    return fn


def jax_composite_exact(p, ctx):
    j, jax = ctx.jnp, ctx.jax
    dt = _jdt(j, p["dtype"])
    which = p["which"]

    def ln(x, w, b, eps=1e-5):
        mu = x.mean(-1, keepdims=True)
        xc = x - mu
        return xc * jax.lax.rsqrt((xc * xc).mean(-1, keepdims=True) + eps) * w + b

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        if which == "softmax_equal":
            return jax.nn.softmax(xs[0], axis=-1)
        if which == "layernorm_constant":
            return ln(*xs)
        if which.startswith("sdpa"):
            return jax.nn.dot_product_attention(xs[0][:, :, None, :], xs[1][:, :, None, :], xs[2][:, :, None, :])[:, :, 0, :]
        if which == "tanimoto":
            q, d = xs
            s = q @ d.T
            den = q.sum(1, keepdims=True) + d.sum(1)[None, :] - s
            return s / j.maximum(den, 1e-12)
        if which == "mlp_relu_integer":
            x, w1, w2, g = xs

            def loss(x, w1, w2):
                return (jax.nn.relu(x @ w1) @ w2 * g).sum()
            y = jax.nn.relu(x @ w1) @ w2
            gx, gw1, gw2 = jax.grad(loss, argnums=(0, 1, 2))(x, w1, w2)
            return y, gw2, gw1, gx
        par, g = xs
        return adamw_step_jax(j, par, g, j.zeros_like(par), j.zeros_like(par), 1, 2.0 ** -4, 0.0, 0.0, 0.0, 2.0 ** -2)
    return fn


def adamw_step_jax(j, par, g, m, v, step, lr, b1, b2, eps, wd):
    """The PyTorch single-tensor AdamW update, written in jax.numpy (JAX has no optimizer in its core)."""
    par = par * (1 - lr * wd)
    m = m + (g - m) * (1 - b1)
    v = v * b2 + g * g * (1 - b2)
    bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
    denom = j.sqrt(v) / math.sqrt(bc2) + eps
    return par - (lr / bc1) * (m / denom)


# ----------------------------------------------------------------------- (b) elementwise functions
def make_elementwise(p, rng):
    fn, fmt, n = p["fn"], p["dtype"], p["n"]
    if p["range"] not in ELEMENTWISE_RANGES[fn]:
        raise ValueError("RANGE_NOT_DEFINED_FOR_THIS_FUNCTION")
    lo, hi = ELEMENTWISE_RANGES[fn][p["range"]]
    if fmt == "fp16" and max(abs(lo), abs(hi)) > 6e4:
        raise ValueError("RANGE_EXCEEDS_FP16")
    x = _inputs_in_range(rng, n, lo, hi, fmt)
    ref = ref_fn(fn, x)
    ref = np.where(np.isinf(quantize(ref, fmt)), quantize(ref, fmt), ref)  # beyond the format's range the answer is +-inf
    radius = {}
    for fam in FAMILIES:
        M = Model(fmt, fam)
        inner = "fp32" if M.u_fn == 2.0 ** -24 and fmt in HALF else fmt
        # final rounding of an fp32 result to the half format: up to 1 ulp of the reference (0.5 ulp of the next binade)
        r = FN_ULPS[fn] * ulp(ref, inner) + 1.0 * ulp(ref, fmt) * (inner != fmt) + np.abs(ref) * REF_MARGIN
        if fn == "erf":
            r = r + FN_ABS["erf"]
        if fn == "gelu":
            r = r + FN_ABS["gelu_x"] * np.abs(x)
        if fn in ("gelu", "silu"):  # x * (an intermediate that may be flushed to zero): |x| * smallest normal
            r = r + np.abs(x) * 2.0 ** FMT[fmt][1]
        r = r + np.where(np.abs(ref) < 2.0 ** FMT[fmt][1] * (1 + 2.0 ** -FMT[fmt][0]), 2.0 ** FMT[fmt][1], 0.0)  # subnormal / FTZ
        radius[fam] = (np.where(np.isfinite(ref), r, 0.0),)
    case = Case(_fmt_inputs((x,), fmt), (ref,), compare="bound", desc=f"{fn} {fmt} n={n} range={p['range']}")
    case.radius = radius
    return case


# ----------------------------------------------------------------------- (b) composites
def make_softmax(p, rng):
    fmt = p["dtype"]
    x = _q(rng, (p["rows"], p["n"]), fmt, p["scale"])
    return _bound_case([x], lambda M, L: softmax_et(L[0]), fmt, f"softmax {p['rows']}x{p['n']} scale {p['scale']} {fmt}")


def make_layernorm(p, rng):
    fmt, n = p["dtype"], p["n"]
    x = _q(rng, (p["rows"], n), fmt, p["scale"])
    w, b = _q(rng, (n,), fmt, 1.0) + 0, _q(rng, (n,), fmt, 0.5)
    return _bound_case_any([x, w, b], [lambda M, L: layernorm_et(L[0], L[1], L[2], 1e-5),
                                       lambda M, L: layernorm_et(L[0], L[1], L[2], 1e-5, onepass=True)], fmt, f"LayerNorm {p['rows']}x{n} {fmt}")


def make_rmsnorm(p, rng):
    fmt, n = p["dtype"], p["n"]
    x = _q(rng, (p["rows"], n), fmt, p["scale"])
    w = _q(rng, (n,), fmt, 1.0)
    return _bound_case([x, w], lambda M, L: rmsnorm_et(L[0], L[1], 1e-6), fmt, f"RMSNorm {p['rows']}x{n} {fmt}")


def make_sdpa(p, rng):
    fmt, L, S, d = p["dtype"], p["rows"], p["n"], p["d"]
    q, k, v = (_q(rng, (1, x, d), fmt, 1.0) for x in (L, S, S))
    return _bound_case([q, k, v], lambda M, T: sdpa_et(T[0], T[1], T[2]), fmt, f"attention L={L} S={S} d={d} {fmt}")


def make_mlp_backward(p, rng):
    fmt, b, din = p["dtype"], p["rows"], p["n"]
    dh = 2 * din
    x = _q(rng, (b, din), fmt)
    w1, b1 = _q(rng, (din, dh), fmt, 1 / math.sqrt(din)), _q(rng, (dh,), fmt, 0.1)
    w2, b2 = _q(rng, (dh, din), fmt, 1 / math.sqrt(dh)), _q(rng, (din,), fmt, 0.1)
    g = _q(rng, (b, din), fmt)

    def build(M, T):
        return mlp_et(*T[:5]), T[5].mid
    return _bound_case([x, w1, b1, w2, b2, g], build, fmt, f"MLP (GELU) backward {b}x{din}x{dh} {fmt}", grads_of=(0, 1, 3))


def make_matmul_real(p, rng):
    fmt, m, k, n = p["dtype"], p["rows"], p["n"], p["cols"]
    a, b = _q(rng, (m, k), fmt), _q(rng, (k, n), fmt, 1 / math.sqrt(k))
    return _bound_case([a, b], lambda M, L: L[0] @ L[1], fmt, f"matmul on real-valued data {m}x{k}x{n} {fmt}")


def rot_half(x):
    """rotate_half (HF Llama/Qwen): [-x2, x1]; a permutation with negation, exact; no derivative needed."""
    h = x.shape[-1] // 2
    return ET(np.concatenate([-x.mid[..., h:], x.mid[..., :h]], -1), np.concatenate([x.rad[..., h:], x.rad[..., :h]], -1), x.M)


def make_rope(p, rng):
    fmt, T, d = p["dtype"], p["rows"], p["n"]
    if d % 2:
        raise ValueError("ROPE_NEEDS_EVEN_HEAD_DIM")
    x = _q(rng, (T, d), fmt)
    inv = 10000.0 ** (-np.arange(0, d, 2) / d)
    ang = quantize(np.concatenate([np.outer(np.arange(T) + p["offset"], inv)] * 2, -1), fmt)  # angles as given to the kernel

    def build(M, L):
        return L[0] * L[1].cos() + rot_half(L[0]) * L[1].sin()
    return _bound_case([x, ang], build, fmt, f"rotary position embedding T={T} d={d} offset={p['offset']} {fmt}")


TRAINING = ("mse_loss", "grad_norm", "clip_scaled")


def make_training(p, rng):
    fmt, n, which = p["dtype"], p["n"], p["which"]
    if which == "mse_loss":
        pr, y = _q(rng, (n,), fmt), _q(rng, (n,), fmt)
        return _bound_case([pr, y], lambda M, L: ((L[0] - L[1]) * (L[0] - L[1])).mean(axis=0), fmt, f"MSE loss n={n} {fmt}")
    g = _q(rng, (n,), fmt, 4.0)
    if which == "grad_norm":
        return _bound_case([g], lambda M, L: (L[0] * L[0]).sum(axis=0).sqrt(), fmt, f"gradient 2-norm n={n} {fmt}")
    if float(np.sqrt((g * g).sum())) < 2.0:  # clip_grad_norm_(max_norm=1): keep the clip decision unambiguous
        raise ValueError("NORM_TOO_CLOSE_TO_THE_CLIP_THRESHOLD")

    def build(M, L):
        norm = (L[0] * L[0]).sum(axis=0).sqrt()
        return L[0] * (1.0 / (norm + 1e-6))
    return _bound_case([g], build, fmt, f"gradient clipped to norm 1, n={n} {fmt}")


def torch_matmul_real(p, ctx):
    t = ctx.torch
    return lambda a, b: a.to(_tdt(t, p["dtype"])) @ b.to(_tdt(t, p["dtype"]))


def jax_matmul_real(p, ctx):
    j = ctx.jnp
    return lambda a, b: j.matmul(a.astype(_jdt(j, p["dtype"])), b.astype(_jdt(j, p["dtype"])), precision=ctx.lax.Precision.HIGHEST)


def torch_rope(p, ctx):
    t = ctx.torch

    def fn(x, ang):
        x, ang = x.to(_tdt(t, p["dtype"])), ang.to(_tdt(t, p["dtype"]))
        h = x.shape[-1] // 2
        rot = t.cat((-x[..., h:], x[..., :h]), dim=-1)
        return x * ang.cos() + rot * ang.sin()
    return fn


def jax_rope(p, ctx):
    j = ctx.jnp

    def fn(x, ang):
        x, ang = x.astype(_jdt(j, p["dtype"])), ang.astype(_jdt(j, p["dtype"]))
        h = x.shape[-1] // 2
        rot = j.concatenate([-x[..., h:], x[..., :h]], -1)
        return x * j.cos(ang) + rot * j.sin(ang)
    return fn


def torch_training(p, ctx):
    t = ctx.torch
    dt = _tdt(t, p["dtype"])

    def fn(*xs):
        xs = [x.to(dt) for x in xs]
        if p["which"] == "mse_loss":
            return t.nn.functional.mse_loss(xs[0], xs[1]).reshape(1)
        if p["which"] == "grad_norm":
            return t.linalg.vector_norm(xs[0]).reshape(1)
        prm = t.nn.Parameter(t.zeros_like(xs[0]))
        prm.grad = xs[0].clone()
        t.nn.utils.clip_grad_norm_([prm], max_norm=1.0)
        return prm.grad
    fn.needs_grad = p["which"] == "clip_scaled"
    return fn


def jax_training(p, ctx):
    j = ctx.jnp
    dt = _jdt(j, p["dtype"])

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        if p["which"] == "mse_loss":
            return ((xs[0] - xs[1]) ** 2).mean().reshape(1)
        norm = j.sqrt((xs[0] * xs[0]).sum())
        return norm.reshape(1) if p["which"] == "grad_norm" else xs[0] * (1.0 / (norm + 1e-6))
    return fn


BLOCK_NAMES = ("g1", "b1", "wq", "wk", "wv", "wo", "g2", "b2", "w1", "c1", "w2", "c2")


def block_params(rng, d, fmt):
    s = 1 / math.sqrt(d)
    return {"g1": _q(rng, (d,), fmt, 0.1) + 1, "b1": _q(rng, (d,), fmt, 0.1), "wq": _q(rng, (d, d), fmt, s), "wk": _q(rng, (d, d), fmt, s),
            "wv": _q(rng, (d, d), fmt, s), "wo": _q(rng, (d, d), fmt, s), "g2": _q(rng, (d,), fmt, 0.1) + 1, "b2": _q(rng, (d,), fmt, 0.1),
            "w1": _q(rng, (d, 2 * d), fmt, s), "c1": _q(rng, (2 * d,), fmt, 0.1), "w2": _q(rng, (2 * d, d), fmt, s / 1.4),
            "c2": _q(rng, (d,), fmt, 0.1)}


def make_block_backward(p, rng):
    fmt, T, d = p["dtype"], p["rows"], p["n"]
    x = _q(rng, (T, d), fmt)
    P = {k: quantize(v, fmt) for k, v in block_params(rng, d, fmt).items()}
    g = _q(rng, (T, d), fmt)
    arrays = [x] + [P[k] for k in BLOCK_NAMES] + [g]

    def build(onepass):
        def f(M, L):
            PP = dict(zip(BLOCK_NAMES, L[1:13]))
            return block_et(L[0], PP, onepass=onepass), L[13].mid
        return f
    # derivatives with respect to the input and to every weight matrix
    return _bound_case_any(arrays, [build(False), build(True)], fmt, f"Transformer block backward T={T} d={d} {fmt}",
                           grads_of=(0, 3, 4, 5, 6, 9, 11))


def make_adamw(p, rng):
    fmt, n, step = p["dtype"], p["n"], p["step"]
    par, g = _q(rng, (n,), fmt), _q(rng, (n,), fmt, 0.1)
    m = _q(rng, (n,), fmt, 0.05)
    v = quantize(np.abs(rng.standard_normal(n)) * 0.01 + 1e-4, fmt)
    lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 0.01

    def build(M, L):
        P, G, Mm, V = L
        P1 = P * (1 - lr * wd)
        M1 = Mm + (G - Mm) * (1 - b1)
        V1 = V * b2 + G * G * (1 - b2)
        bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
        denom = V1.sqrt() / math.sqrt(bc2) + eps
        return P1 - (M1 / denom) * (lr / bc1)
    return _bound_case([par, g, m, v], build, fmt, f"one AdamW step n={n} step={step} {fmt}")


def torch_composite(p, ctx, which):
    t = ctx.torch
    F = t.nn.functional
    dt = _tdt(t, p["dtype"])

    def block(x, P, eps=1e-5):
        d = x.shape[-1]
        h = F.layer_norm(x, (d,), P["g1"], P["b1"], eps)
        a = F.scaled_dot_product_attention((h @ P["wq"])[None], (h @ P["wk"])[None], (h @ P["wv"])[None])[0] @ P["wo"]
        x1 = x + a
        h2 = F.layer_norm(x1, (d,), P["g2"], P["b2"], eps)
        return x1 + F.gelu(h2 @ P["w1"] + P["c1"], approximate="none") @ P["w2"] + P["c2"]

    def fn(*xs):
        xs = [x.to(dt) for x in xs]
        if which == "softmax":
            return F.softmax(xs[0], dim=-1)
        if which == "layernorm":
            return F.layer_norm(xs[0], (xs[0].shape[-1],), xs[1], xs[2], eps=1e-5)
        if which == "rmsnorm":
            return F.rms_norm(xs[0], (xs[0].shape[-1],), xs[1], eps=1e-6)
        if which == "sdpa":
            return F.scaled_dot_product_attention(xs[0], xs[1], xs[2])
        if which == "mlp":
            x, w1, b1, w2, b2, g = (v.detach().clone().requires_grad_(True) for v in xs)
            y = F.gelu(x @ w1 + b1, approximate="none") @ w2 + b2
            (y * g).sum().backward()
            return x.grad, w1.grad, w2.grad
        if which == "block":
            leaves = [v.detach().clone().requires_grad_(True) for v in xs]
            P = dict(zip(BLOCK_NAMES, leaves[1:13]))
            (block(leaves[0], P) * leaves[13]).sum().backward()
            return tuple(leaves[i].grad for i in (0, 3, 4, 5, 6, 9, 11))
        par, g, m, v = xs
        prm = t.nn.Parameter(par.clone())
        prm.grad = g.clone()
        opt = t.optim.AdamW([prm], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False)
        opt.state[prm] = {"step": t.tensor(float(p["step"] - 1)), "exp_avg": m.clone(), "exp_avg_sq": v.clone()}
        opt.step()
        return prm.detach()
    fn.needs_grad = which in ("mlp", "block", "adamw")
    return fn


def jax_composite(p, ctx, which):
    j, jax = ctx.jnp, ctx.jax
    dt = _jdt(j, p["dtype"])

    def ln(x, w, b, eps):
        mu = x.mean(-1, keepdims=True)
        xc = x - mu
        return xc * jax.lax.rsqrt((xc * xc).mean(-1, keepdims=True) + eps) * w + b

    def attn(q, k, v):
        return jax.nn.dot_product_attention(q[:, :, None, :], k[:, :, None, :], v[:, :, None, :])[:, :, 0, :]

    def block(x, P, eps=1e-5):
        h = ln(x, P["g1"], P["b1"], eps)
        a = attn((h @ P["wq"])[None], (h @ P["wk"])[None], (h @ P["wv"])[None])[0] @ P["wo"]
        x1 = x + a
        h2 = ln(x1, P["g2"], P["b2"], eps)
        return x1 + jax.nn.gelu(h2 @ P["w1"] + P["c1"], approximate=False) @ P["w2"] + P["c2"]

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        if which == "softmax":
            return jax.nn.softmax(xs[0], axis=-1)
        if which == "layernorm":
            return ln(xs[0], xs[1], xs[2], 1e-5)
        if which == "rmsnorm":
            x, w = xs
            return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
        if which == "sdpa":
            return attn(*xs)
        if which == "mlp":
            x, w1, b1, w2, b2, g = xs

            def loss(x, w1, w2):
                return ((jax.nn.gelu(x @ w1 + b1, approximate=False) @ w2 + b2) * g).sum()
            return jax.grad(loss, argnums=(0, 1, 2))(x, w1, w2)
        if which == "block":
            x, g = xs[0], xs[13]
            P = dict(zip(BLOCK_NAMES, xs[1:13]))
            names = ("wq", "wk", "wv", "wo", "w1", "w2")

            def loss(x, *ws):
                return (block(x, {**P, **dict(zip(names, ws))}) * g).sum()
            return jax.grad(loss, argnums=tuple(range(7)))(x, *[P[n] for n in names])
        par, g, m, v = xs
        return adamw_step_jax(j, par, g, m, v, p["step"], 1e-3, 0.9, 0.999, 1e-8, 0.01)
    return fn


# ----------------------------------------------------------------------- (c) self-consistency
CONSISTENCY = ("softmax_sum", "sin2_cos2", "exp_log", "layernorm_mean")


def make_consistency(p, rng):
    fmt, which, rows, n = p["dtype"], p["which"], p["rows"], p["n"]
    if which == "softmax_sum":
        x = _q(rng, (rows, n), fmt, 3.0)
        return _bound_case([x], lambda M, L: softmax_et(L[0]).sum(), fmt, f"softmax rows sum to 1, {rows}x{n}")
    if which == "layernorm_mean":
        x = _q(rng, (rows, n), fmt, 2.0)
        ones, zeros = np.ones(n), np.zeros(n)
        return _bound_case_any([x, ones, zeros], [lambda M, L: layernorm_et(L[0], L[1], L[2], 1e-5).mean(),
                                                  lambda M, L: layernorm_et(L[0], L[1], L[2], 1e-5, onepass=True).mean()], fmt,
                               f"LayerNorm output has mean 0, {rows}x{n}")
    if which == "sin2_cos2":
        x = _inputs_in_range(rng, rows * n, -100, 100, fmt)

        def build(M, L):
            s, c = L[0].sin(), L[0].cos()
            return s * s + c * c
        return _bound_case([x], build, fmt, f"sin^2 + cos^2 = 1, n={rows * n}")
    x = _inputs_in_range(rng, rows * n, 0.01, 50, fmt)
    return _bound_case([x], lambda M, L: L[0].log().exp(), fmt, f"exp(log x) = x, n={rows * n}")


def torch_consistency(p, ctx):
    t = ctx.torch
    F = t.nn.functional
    dt = _tdt(t, p["dtype"])

    def fn(*xs):
        xs = [x.to(dt) for x in xs]
        w = p["which"]
        if w == "softmax_sum":
            return F.softmax(xs[0], dim=-1).sum(-1, keepdim=True)
        if w == "layernorm_mean":
            return F.layer_norm(xs[0], (xs[0].shape[-1],), xs[1], xs[2], eps=1e-5).mean(-1, keepdim=True)
        if w == "sin2_cos2":
            s, c = t.sin(xs[0]), t.cos(xs[0])
            return s * s + c * c
        return t.exp(t.log(xs[0]))
    return fn


def jax_consistency(p, ctx):
    j, jax = ctx.jnp, ctx.jax
    dt = _jdt(j, p["dtype"])

    def fn(*xs):
        xs = [x.astype(dt) for x in xs]
        w = p["which"]
        if w == "softmax_sum":
            return jax.nn.softmax(xs[0], axis=-1).sum(-1, keepdims=True)
        if w == "layernorm_mean":
            x = xs[0]
            xc = x - x.mean(-1, keepdims=True)
            return (xc * jax.lax.rsqrt((xc * xc).mean(-1, keepdims=True) + 1e-5) * xs[1] + xs[2]).mean(-1, keepdims=True)
        if w == "sin2_cos2":
            s, c = j.sin(xs[0]), j.cos(xs[0])
            return s * s + c * c
        return j.exp(j.log(xs[0]))
    return fn


SELF = ("mlp_backward_scaled", "block_backward_scaled", "elementwise_repeat", "softmax_repeat")


def make_self(p, rng):
    fmt, which, rows, n = p["dtype"], p["which"], p["rows"], p["n"]
    if which == "mlp_backward_scaled":
        c = make_mlp_backward({"dtype": fmt, "rows": rows, "n": n}, rng)
        inputs = c.inputs
    elif which == "block_backward_scaled":
        c = make_block_backward({"dtype": fmt, "rows": rows, "n": n}, rng)
        inputs = c.inputs
    elif which == "elementwise_repeat":
        inputs = (_inputs_in_range(rng, rows * n, -10, 10, fmt),)
    else:
        inputs = (_q(rng, (rows, n), fmt, 3.0),)
    c = Case(tuple(np.asarray(x, np.float32) for x in inputs), (), compare="self", desc=f"{which} {fmt} {rows}x{n}")
    c.self_floor = 2.0 ** FMT[fmt][1] * 16  # subnormals (and flush-to-zero) break exact 2^k scaling: compared only above this
    return c


def torch_self(p, ctx):
    w = p["which"]
    if w in ("mlp_backward_scaled", "block_backward_scaled"):
        base = torch_composite(p, ctx, "mlp" if w.startswith("mlp") else "block")

        def fn(*xs):
            a = base(*xs)
            b = base(*xs[:-1], xs[-1] * 16)
            return tuple(a) + tuple(v / 16 for v in b)
        fn.needs_grad = True
        return fn
    t = ctx.torch
    dt = _tdt(t, p["dtype"])
    if w == "elementwise_repeat":
        return lambda x: (t.tanh(t.exp(x.to(dt) / 4) - 1), t.tanh(t.exp(x.to(dt) / 4) - 1))
    return lambda x: (t.nn.functional.softmax(x.to(dt), -1), t.nn.functional.softmax(x.to(dt), -1))


def jax_self(p, ctx):
    w = p["which"]
    if w in ("mlp_backward_scaled", "block_backward_scaled"):
        base = jax_composite(p, ctx, "mlp" if w.startswith("mlp") else "block")

        def fn(*xs):
            a = base(*xs)
            b = base(*xs[:-1], xs[-1] * 16)
            return tuple(a) + tuple(v / 16 for v in b)
        return fn
    j, jax = ctx.jnp, ctx.jax
    dt = _jdt(j, p["dtype"])
    if w == "elementwise_repeat":
        return lambda x: (j.tanh(j.exp(x.astype(dt) / 4) - 1), j.tanh(j.exp(x.astype(dt) / 4) - 1))
    return lambda x: (jax.nn.softmax(x.astype(dt), axis=-1), jax.nn.softmax(x.astype(dt), axis=-1))


# ======================================================================= catalog
LAYER_NOTES = {
    "a": "Layer (a), exact: IEEE 754 correctly rounded operations, required special values, exact identities and exact composite "
         "cases; zero tolerance. Flush-to-zero is reported as a precision-setting difference.",
    "b": "Layer (b), bounded: within a derived conservative bound of a high-precision host reference (" + REF_SOURCE + "); the "
         "ratio of the largest error to the bound is recorded.",
    "c": "Layer (c), self-consistency: mathematical relations within derived bounds (a violation is a result error); bitwise "
         "scale equivariance and run-to-run repeatability are expected of deterministic implementations but not required by IEEE "
         "754 (a difference is reported as a self-consistency difference, not as an anomaly).",
}


# Rotary widths: even, at powers of two and 2 away from them
ROPE_N = sorted({2 ** a for a in range(1, 9)} | {2 ** a + 2 for a in range(1, 8)} | {2 ** a - 2 for a in range(2, 9)})


def catalog():
    R = "rounding"
    nv = {"n": N_VALUES}
    X = {"dtype": DTYPES}
    X64 = {"dtype": DTYPES64}

    def op(name, layer, axes, make, t, j, note, cost, cross=X, modes=("jit", "eager")):
        o = Op(name, R, axes, make, t, j, note=LAYER_NOTES[layer] + " " + note, cost=cost, cross=cross, modes=modes,
               reduced_reduction=False)  # the bound model assumes FP32 reduction of half GEMMs
        o.layer = layer
        return o
    comp_axes = lambda rows, n, extra=None, base=None: Axes(  # noqa: E731
        numeric={"rows": (1, rows[-1]), "n": (1, n[-1])}, categorical=extra or {}, values={"rows": rows, "n": n}, base=base or {})
    ops = [
        op("ra_correctly_rounded", "a", Axes(numeric={"n": (1, 1025)}, categorical={"op": ["add", "sub", "mul", "div", "recip", "sqrt"],
                                                                                  "range": ["unit", "wide", "near_one", "subnormal"]},
                                             values=nv, base={"n": 64}),
           make_cr, torch_cr, jax_cr, "Reference: exact rational arithmetic (fractions), rounded to nearest even.", lambda p: p["n"], X64),
        op("ra_special_values", "a", Axes(categorical={"fn": list(SPECIALS)}), make_special, torch_unary, jax_unary,
           "C99 Annex F / IEEE 754 special values (zeros, infinities, NaN).", lambda p: 8),
        op("ra_identities", "a", Axes(numeric={"n": (1, 1025)}, categorical={"which": list(IDENTITIES)}, values=nv, base={"n": 64}),
           make_identity, torch_identity, jax_identity, "Identities exact in IEEE arithmetic.", lambda p: p["n"], X64),
        op("ra_composite_exact", "a", Axes(numeric={"rows": (1, 9), "log2n": (0, 10)}, categorical={"which": list(COMPOSITE_EXACT)},
                                           values={"rows": pn(1, 9), "log2n": list(range(11))}, base={"rows": 2, "log2n": 3}),
           make_composite_exact, torch_composite_exact, jax_composite_exact,
           "Every intermediate is exactly representable: softmax of 2^k equal values is 2^-k (exp(0) = 1, exact sum, exact "
           "division); a constant row has x - mean = 0, so LayerNorm returns beta; one key (or identical keys and values) makes the "
           "attention weights 1 (or 2^-k); small-integer ReLU MLP sums stay below the format's integer limit; AdamW with "
           "beta = eps = 0 at step 1 reduces to p (1 - lr wd) - lr sign(g) with power-of-two lr and wd.",
           lambda p: p["rows"] * 2 ** p["log2n"]),
        op("rb_elementwise", "b", Axes(numeric={"n": (1, 1025)}, categorical={"fn": list(FUNCS), "range": RANGE_NAMES}, values=nv,
                                       base={"n": 64, "range": "unit"}),
           make_elementwise, torch_unary, jax_unary,
           "Bound: FN_ULPS ulps of the computing format (+ 0.5 ulp final rounding for half formats computed in fp32) + FN_ABS "
           "absolute terms + the smallest normal (flush-to-zero).", lambda p: p["n"]),
        op("rb_softmax", "b", comp_axes(pn(1, 32), pn(1, 4096), {"scale": SCALES}, {"rows": 2, "n": 16}),
           make_softmax, lambda p, c: torch_composite(p, c, "softmax"), lambda p, c: jax_composite(p, c, "softmax"),
           "Midpoint-radius bound of exp(x - max) / sum.", lambda p: p["rows"] * p["n"]),
        op("rb_layernorm", "b", comp_axes(pn(1, 32), pn(2, 4096), {"scale": SCALES}, {"rows": 2, "n": 16}),
           make_layernorm, lambda p, c: torch_composite(p, c, "layernorm"), lambda p, c: jax_composite(p, c, "layernorm"),
           "Midpoint-radius bound of the two-pass LayerNorm formula (eps 1e-5).", lambda p: p["rows"] * p["n"]),
        op("rb_rmsnorm", "b", comp_axes(pn(1, 32), pn(1, 4096), {"scale": SCALES}, {"rows": 2, "n": 16}),
           make_rmsnorm, lambda p, c: torch_composite(p, c, "rmsnorm"), lambda p, c: jax_composite(p, c, "rmsnorm"),
           "Midpoint-radius bound of x / sqrt(mean(x^2) + eps) * w (eps 1e-6).", lambda p: p["rows"] * p["n"]),
        op("rb_sdpa", "b", Axes(numeric={"rows": (1, 65), "n": (1, 257), "d": (1, 65)}, values={"rows": pn(1, 64), "n": pn(1, 257),
                                                                                           "d": pn(8, 64)}, base={"rows": 4, "n": 16, "d": 16}),
           make_sdpa, lambda p, c: torch_composite(p, c, "sdpa"), lambda p, c: jax_composite(p, c, "sdpa"),
           "Midpoint-radius bound of softmax(q k^T / sqrt(d)) v.", lambda p: p["rows"] * p["n"] * p["d"]),
        op("rb_mlp_backward", "b", comp_axes(pn(1, 33), pn(1, 64), None, {"rows": 4, "n": 16}),
           make_mlp_backward, lambda p, c: torch_composite(p, c, "mlp"), lambda p, c: jax_composite(p, c, "mlp"),
           "Derivatives of sum(MLP(x) * g) with respect to x, W1, W2: midpoint-radius reverse-mode bound.",
           lambda p: p["rows"] * p["n"] * p["n"] * 2),
        op("rb_block_backward", "b", comp_axes(pn(1, 17), pn(8, 32), None, {"rows": 4, "n": 16}),
           make_block_backward, lambda p, c: torch_composite(p, c, "block"), lambda p, c: jax_composite(p, c, "block"),
           "Pre-LN single-head Transformer block; derivatives of sum(block(x) * g) with respect to x and the six weight matrices.",
           lambda p: p["rows"] * p["n"] * p["n"] * 8),
        op("rb_adamw", "b", Axes(numeric={"n": (1, 4097), "step": (1, 1001)}, values={"n": N_VALUES, "step": pn(1, 1001)},
                                 base={"n": 64, "step": 2}),
           make_adamw, lambda p, c: torch_composite(p, c, "adamw"), lambda p, c: jax_composite(p, c, "adamw"),
           "One AdamW step (lr 1e-3, betas 0.9/0.999, eps 1e-8, weight decay 0.01) from a given state; PyTorch's optimizer, "
           "and the same update written in jax.numpy for JAX.", lambda p: p["n"]),
        op("rb_matmul", "b", Axes(numeric={"rows": (1, 257), "n": (1, 4097), "cols": (1, 257)},
                                  values={"rows": pn(1, 257), "n": pn(1, 4096), "cols": pn(1, 257)},
                                  base={"rows": 8, "n": 256, "cols": 8}),
           make_matmul_real, torch_matmul_real, jax_matmul_real,
           "Real-valued data (retrieval scores, dense layers): |error| <= gamma_k |A||B| plus output rounding, order independent.",
           lambda p: p["rows"] * p["n"] * p["cols"]),
        op("rb_rope", "b", Axes(numeric={"rows": (1, 4097), "n": (2, 257), "offset": (0, 32769)},
                                values={"rows": pn(1, 4097), "n": ROPE_N, "offset": [0] + [2 ** a for a in range(16)]},
                                base={"rows": 16, "n": 64, "offset": 0}),
           make_rope, torch_rope, jax_rope,
           "Rotary position embedding x cos(theta) + rotate_half(x) sin(theta), with the angles given to the kernel.",
           lambda p: p["rows"] * p["n"]),
        op("rb_training", "b", Axes(numeric={"n": (1, 65537)}, categorical={"which": list(TRAINING)},
                                    values={"n": pn(1, 65537)}, base={"n": 256}),
           make_training, torch_training, jax_training,
           "MSE loss, the gradient 2-norm and the gradient scaled by clip_grad_norm_(max_norm=1); norms far from the threshold.",
           lambda p: p["n"]),
        op("rc_identities", "c", comp_axes(pn(1, 32), pn(2, 1025), {"which": list(CONSISTENCY)}, {"rows": 2, "n": 16}),
           make_consistency, torch_consistency, jax_consistency,
           "softmax rows sum to 1, sin^2 + cos^2 = 1, exp(log x) = x, LayerNorm output has mean 0, each within a derived bound.",
           lambda p: p["rows"] * p["n"]),
        op("rc_self_consistency", "c", comp_axes(pn(2, 8), pn(16, 17), {"which": list(SELF)}, {"rows": 2, "n": 16}),
           make_self, torch_self, jax_self,
           "Backward pass with the upstream gradient scaled by 2^4 equals 2^4 times the unscaled one bitwise; two identical runs agree "
           "bitwise.", lambda p: p["rows"] * p["n"] * p["n"] * 8),
    ]
    return ops


def by_name():
    return {o.name: o for o in catalog()}

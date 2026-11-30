# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""FP4 (E2M1) block-scaled matrix multiply, for `soak` and `ops` only (not the bundled-probe check).

Interface (torch 2.14.1+cu130, compute capability 12.0):

  out = torch.nn.functional.scaled_mm(a, b, scale_a, BlockWise1x16, scale_b, BlockWise1x16,
                                      swizzle_a=SWIZZLE_32_4_4, swizzle_b=SWIZZLE_32_4_4, output_dtype=float32)
  optional global scale: scale=[block, float32 scalar], recipe=[BlockWise1x16, TensorWise], swizzle=[SWIZZLE_32_4_4, NO_SWIZZLE]

  operands   uint8 bytes viewed as torch.float4_e2m1fn_x2, two 4-bit codes per byte; A: (M, K/2) bytes; B: built as the
             rows of B^T, (N, K/2) bytes, passed transposed (column-major). Both sides use the same nibble order.
  codes      bit 3 = sign, bits 0..2 -> 0, 0.5, 1, 1.5, 2, 3, 4, 6 (all 16 codes measured)
  scales     float8_e4m3fn, one per 16 columns of a row; count roundup(rows, 128) * roundup(K/16, 4), the rest padding;
             row r, block b at ((r // 128) * ceil(nb / 4) + b // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + b % 4
  shapes     K a multiple of 32 (else CUBLAS_STATUS_NOT_SUPPORTED), N a multiple of 16 (else "mat2 shape ... must be
             divisible by 16"), M any
  exactness  float32 output accumulates like fp32 (24 bits): exact while every partial sum is a representable multiple of
             the smallest product; bfloat16 / float16 outputs are rounded to 8 / 11 significant bits

Integer host answer: a code c (twice the value: 0, 1, 2, 3, 4, 6, 8, 12 with sign) with block-scale exponent s in
[-2, 2] has the value c * 2^(s-1). Aint = c_A * 2^(s_A + 2) and Bint = c_B * 2^(s_B + 2) are integers and a * b =
Aint * Bint * 2^-6, so E = (Aint @ Bint) * 2^-6 * 2^(g_A + g_B) with int64 arithmetic throughout (g: global-scale
exponents). The generator keeps sum |Aint| * |Bint| <= 2^24 - 1 on every output, so every partial sum, in any order and
any blocking, is an integer multiple of 2^-6 below 2^18 in magnitude: exact in fp32.

Data kinds:
  signed_unit    codes +/-1 (value +/-1) on the active columns, unit scales
  rich_mantissa  all 16 codes; scales: all ones, random powers of two per block, or block powers of two plus global scales
  zero_sum       a large rich product, its exact negation (same codes with the sign flipped, same block scales, in other
                 blocks) and a small target block; FP4 cannot hold the base-256 digits of the other zero-sum data, so the
                 cancellation is built from whole blocks. The answer is the target; partial sums reach the large product.
Output dtype: float32 (exact comparison) or, in a quarter of rich rounds, bfloat16 compared with the declared output
rounding: round-to-nearest-even of the exact result to 8 significant bits.
"""
from __future__ import annotations

import numpy as np

PATH = "fp4_e2m1"
C2 = np.array([0, 1, 2, 3, 4, 6, 8, 12], np.int64)            # twice the magnitude of codes 0..7
CODE2 = np.concatenate([C2, -C2])                             # twice the value of codes 0..15 (code 8 is -0)
SCALE_EXP = (-2, 2)
BOUND = 2 ** 24 - 1
SCALE_MODES = ("ones", "block", "block_global")
REQ_CC = (10, 0)
REASON_CC = "FP4_REQUIRES_COMPUTE_CAPABILITY_10_0"
REASON_DEVICE = "FP4_IS_PYTORCH_CUDA_ONLY: block-scaled FP4 matmul exists only through torch.nn.functional.scaled_mm on CUDA"
REASON_TORCH = "TORCH_HAS_NO_FLOAT4_E2M1FN_X2_OR_F_SCALED_MM_BLOCKWISE1X16"


# ------------------------------------------------------------------ encoding and scale layout (shared by device and host)
def pack(codes):
    """(rows, K) codes 0..15 -> (rows, K/2) bytes, low nibble first (the order only has to match on both sides)."""
    c = np.asarray(codes, np.uint8).reshape(codes.shape[0], -1, 2)
    return np.ascontiguousarray((c[..., 0] | (c[..., 1] << 4)).astype(np.uint8))


def unpack(raw):
    raw = np.asarray(raw, np.uint8)
    out = np.empty((raw.shape[0], raw.shape[1] * 2), np.uint8)
    out[:, 0::2], out[:, 1::2] = raw & 15, raw >> 4
    return out


def n_scales(rows, k):
    return (-(-rows // 128) * 128) * (-(-(k // 16) // 4) * 4)


def scale_index(rows, k):
    """Flat index of every (row, block) scale, shape (rows, K/16)."""
    nb = k // 16
    nbt = -(-nb // 4)
    r = np.arange(rows)[:, None]
    b = np.arange(nb)[None, :]
    return ((r // 128) * nbt + b // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + b % 4


def layout_scales(exps, k):
    """Per-(row, block) exponents -> the flat float32 scale array the hardware reads (padding = 1)."""
    rows = exps.shape[0]
    flat = np.ones(n_scales(rows, k), np.float32)
    flat[scale_index(rows, k)] = np.exp2(exps.astype(np.float64)).astype(np.float32)
    return flat


def shape_rule(m, k, n):
    return max(1, m), max(32, -(-k // 32) * 32), max(16, -(-n // 16) * 16)


# ------------------------------------------------------------------ generation
def _round_bf16(x):
    from .platform_probe import round_bits
    return round_bits(x, 8)


def generate(p):
    """Deterministic FP4 operands for a soak or ops plan `p` (m, k, n, kind, seed32, scale_mode, out_dtype)."""
    rng = np.random.RandomState((int(p["seed32"]) ^ 0xF4F4) & 0xFFFFFFFF)
    m, k, n, kind = int(p["m"]), int(p["k"]), int(p["n"]), p["kind"]
    if k % 32 or n % 16:
        raise ValueError("FP4 shape outside the rule: K must be a multiple of 32 and N of 16")
    nb = k // 16
    mode = p.get("scale_mode", "ones")
    cA = np.zeros((m, k), np.uint8)
    cBt = np.zeros((n, k), np.uint8)
    eA = np.zeros((m, nb), np.int64)
    eB = np.zeros((n, nb), np.int64)
    if mode in ("block", "block_global"):
        eA = rng.randint(SCALE_EXP[0], SCALE_EXP[1] + 1, size=(m, nb)).astype(np.int64)
        eB = rng.randint(SCALE_EXP[0], SCALE_EXP[1] + 1, size=(n, nb)).astype(np.int64)
    g = (int(rng.randint(-2, 3)), int(rng.randint(-2, 3))) if mode == "block_global" else (0, 0)
    peak = 12 * 2 ** (2 + (SCALE_EXP[1] if mode != "ones" else 0))  # largest |Aint| or |Bint|
    cap = max(1, BOUND // (peak * peak))                            # contributing columns per output
    if kind in ("signed_unit", "rich_mantissa"):
        L = min(k, int(p.get("active_columns") or k), cap)
        act = np.sort(rng.choice(k, L, replace=False))
        if kind == "signed_unit":
            cA[:, act] = rng.choice([2, 10], size=(m, L))
            cBt[:, act] = rng.choice([2, 10], size=(n, L))
            eA[:] = 0
            eB[:] = 0
            g = (0, 0)
        else:
            cA[:, act] = rng.randint(0, 16, size=(m, L))
            cBt[:, act] = rng.randint(0, 16, size=(n, L))
    elif kind == "zero_sum":
        nt = n // 16                                        # target blocks: one column per output column
        nt_pad = nt + (nt % 2)                              # keep K a multiple of 32
        free = nb - nt_pad
        q = max(0, free // 2)                               # blocks of the large product, mirrored by q negated blocks
        q = min(q, max(0, (cap - 1) // (2 * 16)))           # both halves count towards the bound; the target adds < peak^2
        order = rng.permutation(nb)
        src, neg, tgt = order[:q], order[q:2 * q], order[2 * q:2 * q + nt]
        for s_blk, n_blk in zip(src, neg):
            cs, cn = slice(s_blk * 16, s_blk * 16 + 16), slice(n_blk * 16, n_blk * 16 + 16)
            ca = rng.randint(0, 16, size=(m, 16)).astype(np.uint8)
            cb = rng.randint(0, 16, size=(n, 16)).astype(np.uint8)
            cA[:, cs], cBt[:, cs] = ca, cb
            cA[:, cn], cBt[:, cn] = ca ^ 8, cb                 # flip A's sign bit: exactly the negated products
            eA[:, n_blk], eB[:, n_blk] = eA[:, s_blk], eB[:, s_blk]
        for t, blk in enumerate(tgt):                        # target: A holds small values, B picks one output column each
            eA[:, blk] = 0
            eB[:, blk] = 0
            cols = np.arange(blk * 16, blk * 16 + 16)
            cA[:, cols] = rng.randint(0, 16, size=(m, 16))
            cBt[:, cols] = 0
            j = t * 16 + np.arange(16)
            cBt[j, cols] = 2                                 # value 1
    else:
        raise ValueError(f"Unknown data kind for FP4: {kind}")
    Aint = CODE2[cA] * np.exp2(np.repeat(eA, 16, axis=1) + 2).astype(np.int64)      # (m, k)
    Bint = (CODE2[cBt] * np.exp2(np.repeat(eB, 16, axis=1) + 2).astype(np.int64)).T  # (k, n)
    mag = np.abs(Aint).astype(np.float64) @ np.abs(Bint).astype(np.float64)
    if mag.size and mag.max() > BOUND:
        raise AssertionError(f"FP4 generator exceeded its exactness bound ({mag.max():.0f} > {BOUND})")
    units = np.rint(Aint.astype(np.float64) @ Bint.astype(np.float64)).astype(np.int64)  # exact: below 2^53
    E = np.ldexp(units.astype(np.float64), -6 + g[0] + g[1])
    out = p.get("out_dtype", "fp32")
    if out == "bf16":
        E = _round_bf16(E)
    return {"codes_a": cA, "codes_bt": cBt, "exp_a": eA, "exp_b": eB, "global": g, "out_dtype": out,
            "a_values": Aint / 8.0, "b_values": Bint / 8.0, "expected": E, "units": units, "sum_abs_max": float(mag.max() if mag.size else 0)}


def device_inputs(gen):
    """The arrays a device call needs: A bytes, B^T bytes, flat scale arrays, global scales."""
    k = gen["codes_a"].shape[1]
    return (pack(gen["codes_a"]), pack(gen["codes_bt"]), layout_scales(gen["exp_a"], k), layout_scales(gen["exp_b"], k),
            np.array([2.0 ** gen["global"][0], 2.0 ** gen["global"][1]], np.float32))


# ------------------------------------------------------------------ PyTorch
def torch_static_support(torch, device):
    """(state, reason) without running anything: device, compute capability, PyTorch entry points."""
    if not str(device).startswith("cuda"):
        return "UNSUPPORTED", REASON_DEVICE
    F = getattr(torch.nn, "functional", None)
    if not (hasattr(torch, "float4_e2m1fn_x2") and hasattr(torch, "float8_e4m3fn") and F is not None
            and hasattr(F, "scaled_mm") and hasattr(F, "ScalingType") and hasattr(F, "SwizzleType")
            and hasattr(F.ScalingType, "BlockWise1x16") and hasattr(F.SwizzleType, "SWIZZLE_32_4_4")):
        return "UNSUPPORTED", REASON_TORCH + f" (torch {getattr(torch, '__version__', '?')})"
    try:
        props = torch.cuda.get_device_properties(torch.device(device).index or 0)
    except Exception as exc:
        return "UNSUPPORTED", "FP4_DEVICE_PROPERTIES_UNAVAILABLE: " + " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
    if (props.major, props.minor) < REQ_CC:
        return "UNSUPPORTED", f"{REASON_CC} (this GPU: {props.major}.{props.minor})"
    return "SUPPORTED", None


STAGES = ("prepare", "call", "readback", "compare")


def describe(exc, stage=None):
    """{'stage', 'type', 'message', 'frames'} for any exception: the stage of the FP4 path it happened in, and the last
    frames of its call stack ('file:line in function'), so one run on a Blackwell GPU locates as much as possible."""
    import traceback
    inner = getattr(exc, "original", exc)
    frames = traceback.extract_tb(inner.__traceback__ or exc.__traceback__)
    return {"stage": stage or getattr(exc, "stage", "unknown"), "type": type(inner).__name__,
            "message": " ".join(str(inner).split())[:1500],
            "frames": [f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} in {f.name}" for f in frames[-6:]]}


def describe_text(exc, stage=None):
    d = describe(exc, stage)
    return f"[stage {d['stage']}] {d['type']}: {d['message']} (at " + " <- ".join(reversed(d["frames"][-3:])) + ")"


class StageError(RuntimeError):
    """An exception of Aritheia's own code in one stage of the FP4 path (prepare, readback, compare)."""

    def __init__(self, stage, exc):
        super().__init__(describe_text(exc, stage))
        self.stage, self.original = stage, exc


class LibraryError(StageError):
    """An exception raised by the library call itself (F.scaled_mm), with the library's text. Only these may be
    reported as "the library rejected the call"; anything raised before or after the call is our own error."""

    def __init__(self, exc):
        super().__init__("call", exc)


def internal_error_text(exc):
    """'<type> at <file>:<line>: <text> [stage ...]' for an exception raised by Aritheia's own code."""
    import traceback
    inner = getattr(exc, "original", exc)
    tb = traceback.extract_tb(inner.__traceback__ or exc.__traceback__)
    frames = [f for f in tb if "agrel_public" in f.filename] or tb
    where = f"{frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno}" if frames else "?"
    stage = getattr(exc, "stage", None)
    return f"{type(inner).__name__} at {where}: " + " ".join(str(inner).split()) + (f" [stage {stage}]" if stage else "")


def torch_call(torch, device, a_bytes, bt_bytes, sa, sb, glob=None, out_dtype="fp32"):
    """One F.scaled_mm call on device tensors or NumPy arrays. Errors of F.scaled_mm itself are raised as LibraryError
    (full text); errors while preparing the arguments propagate unchanged (they are ours, not the library's).

    Inputs are recognised with isinstance(x, torch.Tensor), not by a device attribute: NumPy 2.x arrays also have
    one, and their bytes must be converted before ndarray.view(torch.float4_e2m1fn_x2)."""
    F = torch.nn.functional
    ST, SW = F.ScalingType, F.SwizzleType
    Tensor = torch.Tensor

    def t(x):
        return x if isinstance(x, Tensor) else torch.from_numpy(np.ascontiguousarray(x)).to(device)
    try:  # stage "prepare": our own code
        a = t(a_bytes).view(torch.float4_e2m1fn_x2)
        b = t(bt_bytes).view(torch.float4_e2m1fn_x2).t()
        sa_, sb_ = t(sa).to(torch.float8_e4m3fn), t(sb).to(torch.float8_e4m3fn)
        out = {"fp32": torch.float32, "bf16": torch.bfloat16}[out_dtype]
        if glob is not None:
            if isinstance(glob, Tensor):  # a device tensor of the two global scales (ops)
                ga, gb = glob[0].reshape(()).to(torch.float32), glob[1].reshape(()).to(torch.float32)
            else:  # NumPy (soak)
                g = np.asarray(glob, np.float32)
                ga, gb = t(g[0:1]).reshape(()), t(g[1:2]).reshape(())
    except Exception as exc:
        raise StageError("prepare", exc) from exc
    try:
        if glob is None:
            return F.scaled_mm(a, b, sa_, ST.BlockWise1x16, sb_, ST.BlockWise1x16,
                               swizzle_a=SW.SWIZZLE_32_4_4, swizzle_b=SW.SWIZZLE_32_4_4, output_dtype=out)
        return F.scaled_mm(a, b, [sa_, ga], [ST.BlockWise1x16, ST.TensorWise], [sb_, gb], [ST.BlockWise1x16, ST.TensorWise],
                           swizzle_a=[SW.SWIZZLE_32_4_4, SW.NO_SWIZZLE], swizzle_b=[SW.SWIZZLE_32_4_4, SW.NO_SWIZZLE],
                           output_dtype=out)
    except Exception as exc:
        raise LibraryError(exc) from exc


def torch_execute(torch, device, gen, repeats=1):
    try:
        a, bt, sa, sb, gl = device_inputs(gen)
    except Exception as exc:
        raise StageError("prepare", exc) from exc
    glob = None if gen["global"] == (0, 0) else gl
    outs = []
    for _ in range(max(1, repeats)):
        c = torch_call(torch, device, a, bt, sa, sb, glob, gen["out_dtype"])
        try:  # stage "call" also covers the asynchronous kernel: synchronise inside it
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
        except Exception as exc:
            raise LibraryError(exc) from exc
        try:
            outs.append(c.to("cpu").to(torch.float64).numpy())
        except Exception as exc:
            raise StageError("readback", exc) from exc
    return outs


def torch_readback(torch, device, gen):
    """Operands as the device holds them: bytes and scales read back, decoded on the host (FP4 has no .to(float))."""
    try:
        return _readback(torch, device, gen)
    except Exception as exc:
        raise StageError("readback", exc) from exc


def _readback(torch, device, gen):
    a, bt, sa, sb, _ = device_inputs(gen)
    k = gen["codes_a"].shape[1]

    def back(raw, flat, rows):
        dev_raw = torch.from_numpy(raw).to(device).view(torch.float4_e2m1fn_x2).view(torch.uint8).cpu().numpy()
        dev_sc = torch.from_numpy(flat).to(device).to(torch.float8_e4m3fn).to(torch.float32).cpu().numpy().astype(np.float64)
        vals = CODE2[unpack(dev_raw)] / 2.0
        return vals * np.repeat(dev_sc[scale_index(rows, k)], 16, axis=1)
    return back(a, sa, gen["codes_a"].shape[0]), back(bt, sb, gen["codes_bt"].shape[0]).T


# ------------------------------------------------------------------ NumPy simulator (tests; same interface semantics)
class SimError(RuntimeError):
    pass


def simulate(a_bytes, bt_bytes, sa, sb, glob=None, out_dtype="fp32"):
    """A model of the measured hardware rules, written independently of the generator: shape checks with the measured
    error texts, scale count and the measured layout (inverted cell by cell), nibble decoding, fp32 accumulation."""
    a_bytes, bt_bytes = np.asarray(a_bytes, np.uint8), np.asarray(bt_bytes, np.uint8)
    M, K = a_bytes.shape[0], a_bytes.shape[1] * 2
    N = bt_bytes.shape[0]
    if bt_bytes.shape[1] * 2 != K:
        raise SimError(f"mat1 and mat2 shapes cannot be multiplied ({M}x{K} and {bt_bytes.shape[1] * 2}x{N})")
    if N % 16:
        raise SimError(f"mat2 shape ({K}x{N}) must be divisible by 16")
    if K % 32:
        raise SimError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling `cublasLtMatmulAlgoGetHeuristic( ltHandle, "
                       "computeDesc.descriptor(), Adesc.descriptor(), Bdesc.descriptor(), Cdesc.descriptor(), Ddesc.descriptor()")
    nb = K // 16
    for rows, flat, name in ((M, sa, "scale_a"), (N, sb, "scale_b")):
        want = ((rows + 127) // 128 * 128) * ((nb + 3) // 4 * 4)
        if np.asarray(flat).size != want:
            raise SimError(f"{name} must have {want} elements for BlockWise1x16 with SWIZZLE_32_4_4, got {np.asarray(flat).size}")
    mag = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

    def decode(raw):
        lo, hi = raw & 15, raw >> 4
        codes = np.stack([lo, hi], axis=-1).reshape(raw.shape[0], -1)
        return np.where(codes & 8, -1.0, 1.0) * mag[codes & 7]

    def scales(flat, rows):
        flat = np.asarray(flat, np.float32).astype(np.float64)
        s = np.empty((rows, nb))
        for r in range(rows):
            tile_row, inner_row = r // 128, (r % 32) * 16 + ((r % 128) // 32) * 4
            for b in range(nb):
                s[r, b] = flat[(tile_row * ((nb + 3) // 4) + b // 4) * 512 + inner_row + b % 4]
        return np.repeat(s, 16, axis=1)
    A = decode(a_bytes) * scales(sa, M)
    B = decode(bt_bytes) * scales(sb, N)
    acc = np.zeros((M, N), np.float32)
    for b in range(nb):  # block partial sums, accumulated in fp32
        part = A[:, b * 16:(b + 1) * 16] @ B[:, b * 16:(b + 1) * 16].T
        acc = (acc.astype(np.float64) + part).astype(np.float32)
    out = acc.astype(np.float64)
    if glob is not None:
        out = (out * float(glob[0]) * float(glob[1])).astype(np.float32).astype(np.float64)
    if out_dtype == "bf16":
        from .platform_probe import round_bits
        out = round_bits(out, 8)
    return out


def sim_execute(gen, repeats=1):
    a, bt, sa, sb, gl = device_inputs(gen)
    glob = None if gen["global"] == (0, 0) else gl
    return [simulate(a, bt, sa, sb, glob, gen["out_dtype"]) for _ in range(max(1, repeats))]


# ------------------------------------------------------------------ platform measurement
# FP4 shapes obey K % 32 == 0 and N % 16 == 0: a tiny case, then K {64, 608, 1504} (4, 38, 94 blocks; 608 and 1504 are not
# powers of two) x N {16, 128}
MEASURE_SHAPES = (("tiny", 1, 64, 16),) + tuple((f"K{k} N{n}", 128, k, n) for k in (64, 608, 1504) for n in (16, 128))
_SCALE_EXPS = tuple(range(-9, 9))  # every power of two float8_e4m3fn holds (2^-9 subnormal .. 2^8)


def _decode_check(call):
    """All 16 codes times 1, and every power-of-two block scale times 1: are they returned exactly?"""
    M, K, N = 128, 64, 16
    cA = np.zeros((M, K), np.uint8)
    cBt = np.zeros((N, K), np.uint8)
    cA[:16, 0] = np.arange(16)
    cBt[:, 0] = 2  # value 1
    eA = np.zeros((M, K // 16), np.int64)
    rows = 16 + np.arange(len(_SCALE_EXPS))
    cA[rows, 16] = 2
    cBt[:, 16] = 2
    eA[rows, 1] = _SCALE_EXPS
    out = call(pack(cA), pack(cBt), layout_scales(eA, K), layout_scales(np.zeros((N, K // 16), np.int64), K), None, "fp32")
    out = np.asarray(out, np.float64)
    codes_ok = bool(np.array_equal(out[:16, 0], CODE2 / 2.0))
    scales_ok = bool(np.array_equal(out[rows, 0], np.exp2(np.array(_SCALE_EXPS, np.float64))))
    return codes_ok, scales_ok


def _acc_ok(call, shape, w, place):
    """[2^16, 2^(16-w), -2^16] in three different 16-column blocks of row 0 (adjacent or spread), each block scaled."""
    _, M, K, N = shape
    nb = K // 16
    blocks = (0, 1, 2) if place == "adjacent" else (0, nb // 2, nb - 1)
    small = 16 - w  # exponent of the small term: code values 1 or 0.5, block scales in [-9, 8]
    for order in ((0, 1, 2), (1, 0, 2), (0, 2, 1)):
        cA = np.zeros((M, K), np.uint8)
        cBt = np.zeros((N, K), np.uint8)
        eA = np.zeros((M, nb), np.int64)
        eB = np.zeros((N, nb), np.int64)
        terms = [(2, 8, 2, 8), None, (10, 8, 2, 8)]  # (code A, scale A, code B, scale B): +2^16, small, -2^16
        sa = max(-9, min(8, small // 2))
        sb = small - sa
        code = 2
        if sb < -9:  # use code value 0.5 on both sides for the last two binades
            code, sb = 1, sb + 2
            if sb < -9:
                sa, sb = sa + 1, sb + 1
        terms[1] = (code, sa, code if code == 1 else 2, sb)
        for slot, blk in zip(order, blocks):
            ca, ea, cb, eb = terms[slot]
            cA[0, blk * 16], cBt[:, blk * 16] = ca, cb
            eA[0, blk], eB[:, blk] = ea, eb
        out = np.asarray(call(pack(cA), pack(cBt), layout_scales(eA, K), layout_scales(eB, K), None, "fp32"), np.float64)
        if out[0, 0] != 2.0 ** small:
            return False
    return True


def accumulation_width(call, shape, limit=36):
    places = ("adjacent", "spread") if shape[2] // 16 >= 4 else ("adjacent",)

    def ok(w):
        return all(_acc_ok(call, shape, w, pl) for pl in places)
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo + 1 if lo else 0


def measure(call):
    """Platform row for fp4_e2m1: operand decoding, scale application, accumulation width per shape (measured twice)."""
    codes_ok, scales_ok = _decode_check(call)
    by_shape = []
    for shape in MEASURE_SHAPES:
        a1, a2 = accumulation_width(call, shape), accumulation_width(call, shape)
        by_shape.append({"shape": shape[0], "dims": f"{shape[1]}x{shape[2]}x{shape[3]}", "bits": a1, "saturated": a1 >= 37,
                         "reason": None if a1 == a2 else "accumulation-width measurement differs between repeats (intermittent)"})
    acc = min(r["bits"] for r in by_shape)
    attention = []
    if not codes_ok:
        attention.append("operand decoding: the 16 FP4 codes do not come back as the E2M1 values")
    if not scales_ok:
        attention.append("block scales: a power-of-two float8_e4m3fn scale is not applied exactly")
    attention += [f"accumulation ({r['shape']}): {r['reason']}" for r in by_shape if r["reason"]]
    from .platform_probe import meaningful_spread
    dep = meaningful_spread(by_shape, 24)  # >= 36 and >= 24 bits are probe limits, not different behaviour
    row = {"path": "matmul fp4_e2m1 (block-scaled, F.scaled_mm)", "key": "matmul:fp4_e2m1", "kind": "matmul", "mode": "eager",
           "declared": "fp4_e2m1", "multiply_bits": 2, "multiply_format": "fp4 e2m1 (2 bits)",
           "operand_check": {"bits": 2, "codes_exact": codes_ok, "scales_exact": scales_ok, "stable": True, "clean": codes_ok,
                             "reason": None if codes_ok and scales_ok else "; ".join(attention[:2])},
           "accumulation_bits": acc, "accumulation": f">= {acc} bits", "accumulation_by_shape": by_shape,
           "measured_on": ", ".join(f"{r['shape']} {r['dims']}" for r in by_shape),
           "conclusion": ("operands decode exactly as E2M1 with power-of-two block scales; accumulation >= "
                          f"{acc} bits" + ("; SHAPE-DEPENDENT: " + ", ".join(f"{r['shape']} >= {r['bits']} bits" for r in by_shape)
                                           if dep else "")
                          + f". Measured on {len(by_shape)} shape(s): a narrower width not observed on these shapes may still "
                          "occur on others")}
    row["shapes_measured"] = {"accumulation": len(by_shape)}
    if dep:
        row["shape_dependent"] = True
    if attention:
        row["attention"] = attention
    return row

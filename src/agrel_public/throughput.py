# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Observed throughput per precision path. Recorded only: it never changes a verdict or the exit code.

Counting: a matrix product of (m x k) by (k x n) is counted as 2*m*k*n floating-point operations (one multiply and one
add per term), everywhere in Aritheia; a 2-D convolution as 2 * output elements * input channels * kernel height * width.
Timing:
- operands are created on the device once; host-device transfers are not timed;
- WARMUP calls first (and, for compiled paths, the first call is timed separately as compile time, never counted);
- each timed call stops the clock only after the device has finished: torch.cuda.synchronize / torch.mps.synchronize,
  block_until_ready for JAX, mx.eval for MLX; the CPU is synchronous;
- REPEATS timed calls; the median and the spread (min, max) are reported in GFLOP/s.
Small sizes are dominated by call overhead and are labelled so: they do not show the device's arithmetic rate.
Device state (NVIDIA, read-only through nvidia-smi): temperature, power draw and limit, SM and memory clocks, memory
used, and whether other processes use the card; elsewhere "unknown". Nothing is changed.

STATEMENT: this is the throughput observed under this check's load, not a benchmark; it cannot be compared directly with
vendor figures or with dedicated benchmark tools.
"""
from __future__ import annotations

import os
import statistics
import subprocess
import time

STATEMENT = ("Throughput observed under this check's load, not a benchmark: it cannot be compared directly with vendor figures "
             "or with dedicated benchmark tools. It never changes a verdict or the exit code.")
COUNTING = "2*m*k*n floating-point operations per matrix product (multiply and add counted separately)"
WARMUP, REPEATS = 2, 5
SIZES = {  # name -> (m, k, n) per device kind; large stays within a few hundred MiB
    "cuda": {"small": (256, 256, 256), "medium": (1024, 1024, 1024), "large": (4096, 4096, 4096)},
    "other": {"small": (128, 128, 128), "medium": (512, 512, 512), "large": (1024, 1024, 1024)},
}
OVERHEAD_FLOPS = 2 * 256 ** 3  # at or below this size the time is mostly call overhead


def classes_for(profile):
    """Size classes per profile: quick measures one large size (time), standard and full all three."""
    return ("large",) if profile == "quick" else ("small", "medium", "large")


def _stats(rates):
    """Base units (FLOP/s); the display converts."""
    s = sorted(rates)
    return {"median_per_s": statistics.median(s), "min_per_s": s[0], "max_per_s": s[-1], "runs": len(s)}


def _row(path, size, shape, times, flops, compile_s=None, note=None):
    g = [flops / t for t in times if t > 0]
    row = {"path": path, "size": size, "shape": list(shape), "flops_per_call": flops, **_stats(g)}
    if compile_s is not None:
        row["first_call_s"] = round(compile_s, 4)  # compile (jit / torch.compile) or first-call setup: not counted
    if flops <= OVERHEAD_FLOPS:
        row["note"] = "overhead-dominated: the time is mostly call overhead, not the device's arithmetic rate"
    if note:
        row["note"] = (row.get("note", "") + "; " if row.get("note") else "") + note
    return row


# ------------------------------------------------------------------ PyTorch
def torch_paths(torch, device):
    from .backends import torch_device_kind
    kind = torch_device_kind(device)
    paths = ["fp32", "bf16", "fp16"]
    if kind == "cuda":
        paths.insert(1, "tf32")
        paths.append("fp64")
    elif kind == "cpu":
        paths.append("fp64")
    return paths


def _sync(torch, device):
    d = str(device)
    if d.startswith("cuda"):
        torch.cuda.synchronize(d)
    elif d == "mps":
        torch.mps.synchronize()


def measure_torch(torch, device, classes=("large",), conv=True):
    from .exact import tf32_mode
    from .backends import torch_device_kind
    kind = "cuda" if torch_device_kind(device) == "cuda" else "other"
    dt = {"fp32": torch.float32, "tf32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "fp64": torch.float64}
    rows = []
    for path in torch_paths(torch, device):
        for size in classes:
            m, k, n = SIZES[kind][size]
            try:
                with tf32_mode(torch, matmul=(path == "tf32"), cudnn=(path == "tf32")):
                    a = torch.randn(m, k, device=device).to(dt[path])
                    b = torch.randn(k, n, device=device).to(dt[path])
                    t0 = time.perf_counter()
                    c = a @ b
                    _sync(torch, device)
                    first = time.perf_counter() - t0
                    for _ in range(WARMUP):
                        c = a @ b
                    _sync(torch, device)
                    times = []
                    for _ in range(REPEATS):
                        t0 = time.perf_counter()
                        c = a @ b
                        _sync(torch, device)
                        times.append(time.perf_counter() - t0)
                    del a, b, c
                rows.append({"op": "matmul", **_row(path, size, (m, k, n), times, 2 * m * k * n, first)})
            except Exception as exc:
                rows.append({"op": "matmul", "path": path, "size": size, "shape": [m, k, n],
                             "error": f"{type(exc).__name__}: {' '.join(str(exc).split())[:160]}"})
    if conv:
        F = torch.nn.functional
        N, C, H, W, O, K = (8, 64, 56, 56, 64, 3) if kind == "cuda" else (4, 64, 56, 56, 64, 3)
        flops = 2 * N * O * H * W * C * K * K
        for path in [p for p in torch_paths(torch, device) if p in ("fp32", "tf32", "bf16", "fp16")]:
            try:
                with tf32_mode(torch, matmul=(path == "tf32"), cudnn=(path == "tf32")):
                    x = torch.randn(N, C, H, W, device=device).to(dt[path])
                    w = torch.randn(O, C, K, K, device=device).to(dt[path])
                    y = F.conv2d(x, w, padding=1)
                    _sync(torch, device)
                    for _ in range(WARMUP):
                        y = F.conv2d(x, w, padding=1)
                    _sync(torch, device)
                    times = []
                    for _ in range(REPEATS):
                        t0 = time.perf_counter()
                        y = F.conv2d(x, w, padding=1)
                        _sync(torch, device)
                        times.append(time.perf_counter() - t0)
                    del x, w, y
                rows.append({"op": "conv2d", **_row(path, "medium", (N, C, H, W, O, K), times, flops)})
            except Exception as exc:
                rows.append({"op": "conv2d", "path": path, "size": "medium", "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
    return rows


# ------------------------------------------------------------------ adaptive peak sweep (all precision paths)
# The throughput record is a product output in its own right, not a by-product. The size starts at a base
# and doubles up to MAX_N, unless a memory or time limit comes first. Every size is measured: two neighbouring sizes
# that read alike do not show that the rate has stopped rising. The peak is the fastest timed call over all sizes;
# the size that reached it and every level are kept. Rates are stored in base units (FLOP/s, or OP/s for int8).
PEAK_PATHS = ("fp32", "tf32", "bf16", "fp16", "fp64", "int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1")
PLATEAU = 0.03              # a last size this much faster than the one before it is noted as still rising
BASE_N = {"cuda": 1024, "other": 256}
MAX_N = {"cuda": 32768, "other": 4096}
MEM_FRACTION = 0.4          # of the free device memory, for A, B and C together
MIN_LEVEL_S = 0.3           # timed calls per level last at least this long (and at least REPEATS calls)
MAX_CALLS = 200
PATH_BUDGET_S = {"quick": 4.0, "standard": 20.0, "full": 20.0}
TOTAL_BUDGET_S = {"quick": 40.0, "standard": 240.0, "full": 240.0}  # The whole sweep; later paths are not measured
QUICK_BASE_N = 2048         # quick (180 s for the whole profile): start one size higher, shorter levels
QUICK_MIN_LEVEL_S = 0.15
ELEMENT_BYTES = {"fp32": (4, 4), "tf32": (4, 4), "bf16": (2, 2), "fp16": (2, 2), "fp64": (8, 8), "int8": (1, 4),
                 "fp8_e4m3": (1, 2), "fp8_e4m3_fast": (1, 2), "fp4_e2m1": (0.5, 2)}  # (operand, output) bytes per element
_TC = ("tensorop", "hmma", "imma", "xmma", "gmma", "wgmma", "16816", "1688", "16832", "8816", "tcgen", "_tc_", "mma_")


def kernel_class(names):
    """'tensor-core', 'simt' or 'unknown' from CUDA kernel names (a name with 'simt' is never tensor-core)."""
    low = [n.lower() for n in names if "gemm" in n.lower() or "mm" in n.lower()] or [n.lower() for n in names]
    if any("d884" in n or "dmma" in n for n in low):
        # FP64 MMA instruction (DMMA): FP64 tensor cores on GPUs that have them; elsewhere the same kernel runs at the
        # FP64 unit rate
        return "fp64-mma"
    if any("cutlass1x" in n and "igemm" in n for n in low):
        return "simt"  # CUTLASS 1.x IgemmTraits: the dp4a integer GEMM of CUTLASS 1.x, not an IMMA tensor-core kernel
    if any(m in n for n in low if "simt" not in n for m in _TC):
        return "tensor-core"
    if any("simt" in n or "sgemm" in n or "dgemm" in n for n in low):
        return "simt"
    return "unknown"


def format_per_watt(per_w, unit="FLOP/s"):
    return "-" if not per_w else f"{per_w / 1e9:,.0f} G{unit.replace('/s', '')}/s/W"


def format_rate(per_s, unit="FLOP/s"):
    """Display: below 1,000 T as T<unit>; at or above, T and P together. Stored values stay in base units."""
    if per_s is None:
        return "-"
    t = per_s / 1e12
    u = unit.replace("/s", "")
    text = f"{t:,.1f} T{u}/s" if t >= 10 else f"{t:,.2f} T{u}/s"
    if t >= 1000:
        text += f" ({per_s / 1e15:,.2f} P{u}/s)"
    return text


def _peak_support(torch, device, path):
    """None if `path` can be timed on `device`, else the reason."""
    d = str(device)
    if path in ("int8", "fp8_e4m3", "fp8_e4m3_fast", "fp4_e2m1", "tf32") and not d.startswith("cuda"):
        return "CUDA only in this measurement"
    if path == "int8":
        return None if hasattr(torch, "_int_mm") else "torch._int_mm missing in this PyTorch"
    if path.startswith("fp8"):
        if not (hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e4m3fn")):
            return "torch._scaled_mm / float8_e4m3fn missing in this PyTorch"
        props = torch.cuda.get_device_properties(torch.device(d).index or 0)
        return None if (props.major, props.minor) >= (8, 9) else f"FP8 needs compute capability 8.9 (this GPU: {props.major}.{props.minor})"
    if path == "fp4_e2m1":
        from . import fp4
        state, why = fp4.torch_static_support(torch, d)
        return None if state == "SUPPORTED" else why
    return None


def _peak_operands(torch, device, path, n):
    """(call, element bytes in, element bytes out) for an n x n x n product on `device`."""
    from .exact import tf32_mode
    if path == "int8":
        a = torch.randint(-8, 8, (n, n), dtype=torch.int8, device=device)
        b = torch.randint(-8, 8, (n, n), dtype=torch.int8, device=device)
        try:
            torch._int_mm(a, b)
        except Exception:
            b = b.t().contiguous().t()             # column-major B, as some cuBLASLt int8 kernels require
        return (lambda: torch._int_mm(a, b)), 1, 4
    if path.startswith("fp8"):
        f8 = torch.float8_e4m3fn
        a = torch.randn(n, n, device=device).to(f8)
        b = torch.randn(n, n, device=device).to(f8).t()   # column-major
        one = torch.ones((), device=device)
        fast = path.endswith("fast")
        return (lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16, use_fast_accum=fast)), 1, 2
    if path == "fp4_e2m1":
        from . import fp4
        F = torch.nn.functional
        a = torch.randint(0, 256, (n, n // 2), dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
        b = torch.randint(0, 256, (n, n // 2), dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2).t()
        sa = torch.ones(fp4.n_scales(n, n), device=device).to(torch.float8_e4m3fn)
        ST, SW = F.ScalingType, F.SwizzleType
        return (lambda: F.scaled_mm(a, b, sa, ST.BlockWise1x16, sa, ST.BlockWise1x16, swizzle_a=SW.SWIZZLE_32_4_4,
                                    swizzle_b=SW.SWIZZLE_32_4_4, output_dtype=torch.bfloat16)), 0.5, 2
    dt = {"fp32": torch.float32, "tf32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "fp64": torch.float64}[path]
    a = torch.randn(n, n, device=device).to(dt)
    b = torch.randn(n, n, device=device).to(dt)
    size = torch.tensor([], dtype=dt).element_size()
    if path == "tf32":
        def call():
            with tf32_mode(torch, matmul=True, cudnn=True):
                return a @ b
        return call, size, size
    if path == "fp32":
        def call():
            with tf32_mode(torch, matmul=False, cudnn=False):
                return a @ b
        return call, size, size
    return (lambda: a @ b), size, size


def _kernels_of(torch, device, call):
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call()
            torch.cuda.synchronize(device)
        names = sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})
        return names[:6], kernel_class(names)
    except Exception as exc:
        return [f"profiler unavailable ({type(exc).__name__})"], "unknown"


def _sampled_state(torch, device, holder):
    holder["state"] = nvidia_state(torch, device)


def _level(torch, device, path, n, sample_state, min_s=None):
    """One size: first call (not counted), WARMUP calls, then timed calls for >= MIN_LEVEL_S. The device state is read
    from a second thread while the timed calls run (CUDA)."""
    import threading
    min_s = MIN_LEVEL_S if min_s is None else min_s
    call, _, _ = _peak_operands(torch, device, path, n)
    t0 = time.perf_counter()
    call()
    _sync(torch, device)
    first = time.perf_counter() - t0
    for _ in range(WARMUP):
        call()
    _sync(torch, device)
    times, holder, th = [], {}, None
    if sample_state:
        th = threading.Timer(min(0.1, min_s / 2), _sampled_state, (torch, device, holder))
        th.start()
    start = time.perf_counter()
    while len(times) < MAX_CALLS and (len(times) < REPEATS or time.perf_counter() - start < min_s):
        t1 = time.perf_counter()
        call()
        _sync(torch, device)
        times.append(time.perf_counter() - t1)
    if th is not None:
        th.join()
    flops = 2 * n ** 3
    rates = sorted(flops / t for t in times if t > 0)
    med = statistics.median(rates)
    lv = {"n": n, "shape": [n, n, n], "calls": len(rates), "first_call_s": round(first, 4),
          "median_per_s": med, "min_per_s": rates[0], "max_per_s": rates[-1],
          "spread": round((rates[-1] - rates[0]) / med, 4) if med else None, "call_s": statistics.median(times)}
    st = holder.get("state") or {}
    if st.get("available"):
        lv["power_w"], lv["temperature_c"], lv["sm_clock_mhz"] = st.get("power_w"), st.get("temperature_c"), st.get("sm_clock_mhz")
    del call
    return lv


def peak_torch(torch, device, profile="standard", paths=None, budget_s=None, total_s=None):
    """The adaptive peak sweep. One row per path: the peak (the fastest timed call over all sizes), the size that
    reached it, spread, kernel class, power and temperature during the timed calls, rate per watt, every level, and
    why the sweep stopped."""
    from .backends import torch_device_kind
    kind = "cuda" if torch_device_kind(device) == "cuda" else "other"
    cuda = kind == "cuda"
    per_path = budget_s or PATH_BUDGET_S.get(profile, 20.0)
    total = total_s if total_s is not None else TOTAL_BUDGET_S.get(profile, 240.0)
    total_text = f"time limit: the whole sweep is limited to {total:.0f} s, so this path was not measured"
    rows, t_all = [], time.perf_counter()
    for path in (paths or PEAK_PATHS):
        why = _peak_support(torch, device, path)
        row = {"op": "matmul", "path": path, "unit": "OP/s" if path == "int8" else "FLOP/s"}
        if why:
            rows.append(dict(row, not_supported=why))
            continue
        if time.perf_counter() - t_all > total:  # E.g. a card busy with other work; recorded only, as always
            rows.append(dict(row, error=total_text, sweep_incomplete=True))
            continue
        quick = profile == "quick" and cuda
        levels, n, stop, t_path = [], (QUICK_BASE_N if quick else BASE_N[kind]), None, time.perf_counter()
        try:
            while True:
                if n > MAX_N[kind]:
                    stop = f"size limit n = {MAX_N[kind]}"
                    break
                ein, eout = ELEMENT_BYTES[path]
                need = (2 * ein + eout) * n * n
                if cuda:
                    free = torch.cuda.mem_get_info(torch.device(device))[0]
                    if need > MEM_FRACTION * free:
                        stop = f"memory: {need / 2**20:.0f} MiB for n = {n} exceeds {MEM_FRACTION:.0%} of the free memory"
                        break
                # A path's first call can include one-time setup (kernel selection or compilation, seconds on some cards):
                # it counts towards the whole sweep's limit, not towards the path's time budget
                spent = time.perf_counter() - t_path - (levels[0]["first_call_s"] if levels else 0.0)
                if levels and time.perf_counter() - t_all > total:  # The whole sweep's limit
                    stop = f"time limit: the whole sweep is limited to {total:.0f} s"
                    break
                if levels:  # the next level costs ~8x the last one's calls
                    est = levels[-1]["call_s"] * 8 * (WARMUP + 1 + max(REPEATS, MIN_LEVEL_S / max(levels[-1]["call_s"] * 8, 1e-9)))
                    if spent + est > per_path:
                        stop = f"time limit: {per_path:.0f} s per path"
                        break
                lv = _level(torch, device, path, n, sample_state=cuda, min_s=QUICK_MIN_LEVEL_S if quick else None)
                levels.append(lv)
                if cuda:
                    torch.cuda.empty_cache()
                n *= 2
        except Exception as exc:
            stop = "error at n = %d: %s" % (n, " ".join(f"{type(exc).__name__}: {exc}".split())[:200])
            if cuda:
                torch.cuda.empty_cache()
        if not levels:
            rows.append(dict(row, error=stop))
            continue
        best = max(levels, key=lambda l: l["max_per_s"])
        row.update(peak_per_s=best["max_per_s"], peak_shape=best["shape"], spread=best["spread"], stopped=stop,
                   levels=[{k: v for k, v in l.items() if k != "call_s"} for l in levels],
                   seconds=round(time.perf_counter() - t_path, 2))
        for k in ("power_w", "temperature_c", "sm_clock_mhz"):
            if best.get(k) is not None:
                row[k] = best[k]
        if row.get("power_w"):
            row["per_watt"] = best["max_per_s"] / row["power_w"]
        if cuda:
            try:
                call, _, _ = _peak_operands(torch, device, path, min(best["n"], 4096))
                names, row["kernel_class"] = _kernels_of(torch, device, call)
                row["kernels"] = [k[:160] for k in names]
                if row["kernel_class"] == "fp64-mma":
                    row["kernel_note"] = ("FP64 MMA (DMMA) kernel: FP64 tensor cores on GPUs that have them "
                                          "(compute capability 8.0 and 9.0); on others it runs at the FP64 unit rate")
                del call
                torch.cuda.empty_cache()
            except Exception as exc:
                row["kernels"], row["kernel_class"] = [f"{type(exc).__name__}"], "unknown"
        rising = len(levels) < 2 or levels[-1]["max_per_s"] >= levels[-2]["max_per_s"] * (1 + PLATEAU)
        if levels[-1] is best and stop and rising:
            row["note"] = "the rate was still rising at the largest size measured; the peak may be higher"
        rows.append(row)
    return rows


def candidate_row(row, model, software):
    """Schema aritheia.throughput.v2 candidate: model, path, peak, size, software."""
    return {"model": model, "op": row.get("op"), "path": row["path"], "unit": row.get("unit"), "peak_per_s": row.get("peak_per_s"),
            "peak_shape": row.get("peak_shape"), "spread": row.get("spread"), "kernel_class": row.get("kernel_class"),
            "power_w": row.get("power_w"), "temperature_c": row.get("temperature_c"), "software": software}


# ------------------------------------------------------------------ JAX and MLX
def measure_jax(jb, classes=("large",)):
    j, jax = jb.jnp, jb.jax
    kind = "cuda" if jb.platform in ("gpu", "tpu") else "other"
    dt = {"fp32": j.float32, "bf16": j.bfloat16, "fp16": j.float16}
    rows = []
    for path in dt:
        for size in classes:
            m, k, n = SIZES[kind][size]
            try:
                dev = jax.devices(jb.platform)[0] if jb.platform not in (None, "default") else jax.devices()[0]
                a = jax.device_put(j.ones((m, k), dt[path]), dev)
                b = jax.device_put(j.ones((k, n), dt[path]), dev)
                f = jax.jit(lambda x, y: x @ y)
                t0 = time.perf_counter()
                f(a, b).block_until_ready()
                first = time.perf_counter() - t0      # compile + first call: not counted
                for _ in range(WARMUP):
                    f(a, b).block_until_ready()
                times = []
                for _ in range(REPEATS):
                    t0 = time.perf_counter()
                    f(a, b).block_until_ready()
                    times.append(time.perf_counter() - t0)
                rows.append({"op": "matmul", **_row(path, size, (m, k, n), times, 2 * m * k * n, first)})
            except Exception as exc:
                rows.append({"op": "matmul", "path": path, "size": size, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
    return rows


def measure_mlx(mb, classes=("large",)):
    mx = mb.mx
    dt = {"fp32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}
    rows = []
    for path in dt:
        for size in classes:
            m, k, n = SIZES["other"][size]
            try:
                with mx.stream(mb.dev):
                    a = mx.ones((m, k), dtype=dt[path])
                    b = mx.ones((k, n), dtype=dt[path])
                    mx.eval(a, b)
                    t0 = time.perf_counter()
                    mx.eval(a @ b)
                    first = time.perf_counter() - t0
                    for _ in range(WARMUP):
                        mx.eval(a @ b)
                    times = []
                    for _ in range(REPEATS):
                        t0 = time.perf_counter()
                        mx.eval(a @ b)
                        times.append(time.perf_counter() - t0)
                rows.append({"op": "matmul", **_row(path, size, (m, k, n), times, 2 * m * k * n, first)})
            except Exception as exc:
                rows.append({"op": "matmul", "path": path, "size": size, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
    return rows


# ------------------------------------------------------------------ device state (read-only)
def nvidia_state(torch, device):
    """Read-only nvidia-smi fields for this CUDA device, or {"available": False, "reason": ...}. The GPU UUID is used
    only to select the card and is never returned."""
    if not str(device).startswith("cuda"):
        return {"available": False, "reason": "not an NVIDIA GPU"}
    try:
        idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
        uuid = str(torch.cuda.get_device_properties(idx).uuid)
        uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    except Exception:
        return {"available": False, "reason": "the GPU could not be identified for nvidia-smi"}
    q = "temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,clocks.max.sm,memory.used,memory.total,utilization.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", uuid],
                             capture_output=True, text=True, timeout=10)
        vals = [v.strip() for v in out.stdout.strip().split(",")]
        keys = ["temperature_c", "power_w", "power_limit_w", "sm_clock_mhz", "mem_clock_mhz", "max_sm_clock_mhz",
                "memory_used_mib", "memory_total_mib", "utilization_percent"]
        state = {k: (float(v) if v not in ("", "[N/A]", "N/A") else None) for k, v in zip(keys, vals)} if out.returncode == 0 and len(vals) == len(keys) else {}
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=10)
        others = [ln for ln in apps.stdout.splitlines() if ln.strip().startswith(uuid) and ln.split(",")[-1].strip() != str(os.getpid())]
        state["other_processes"] = len(others)
        state["available"] = bool(state)
        return state
    except Exception as exc:
        return {"available": False, "reason": f"nvidia-smi not usable ({type(exc).__name__})"}


def measure(backend_name, device, backend=None, profile="standard", torch=None):
    """The throughput record for a run: rows, device state, the counting convention and the statement. faults are judged from silent
    numerical errors only, so this is performance data only; no hints, ratios, reference values or anything that suggests a fault."""
    classes = classes_for(profile)
    peak, model = None, None
    if backend_name == "torch":
        import torch as _t
        torch = torch or _t
        state = nvidia_state(torch, device)       # before the load: the idle state
        peak = peak_torch(torch, device, profile)  # The adaptive sweep, all paths
        rows = measure_torch(torch, device, classes) if profile != "quick" else []
        try:
            if str(device).startswith("cuda"):
                model = torch.cuda.get_device_name(torch.device(device).index or 0)
        except Exception:
            model = None
    elif backend_name == "jax":
        rows, state = measure_jax(backend, classes), {"available": False, "reason": "JAX: device state not read"}
    elif backend_name == "mlx":
        rows, state = measure_mlx(backend, classes), {"available": False, "reason": "MLX: device state not read"}
    else:
        rows, state = [], {"available": False, "reason": "unknown backend"}
    rec = {"schema": "aritheia.throughput.v2", "counting": COUNTING, "statement": STATEMENT, "classes": list(classes),
           "warmup": WARMUP, "repeats": REPEATS, "rows": rows, "device_state": state}
    if peak is not None:
        rec.update(model=model, peak=peak, units="rates in base units: FLOP/s (int8: OP/s)",
                   sweep={"peak": "fastest timed call over all sizes", "rising_note": PLATEAU, "base_n": BASE_N, "max_n": MAX_N,
                          "memory_fraction": MEM_FRACTION, "min_level_s": MIN_LEVEL_S,
                          "path_budget_s": PATH_BUDGET_S.get(profile, 20.0), "total_budget_s": TOTAL_BUDGET_S.get(profile, 240.0),
                          **({"quick_base_n": QUICK_BASE_N, "quick_min_level_s": QUICK_MIN_LEVEL_S} if profile == "quick" else {})})
    return rec


CANDIDATE_SCHEMA = "aritheia.contribution.candidate.throughput.v1"
CANDIDATE_FIELDS = ("model", "memory_mib", "op", "path", "unit", "peak_per_s", "peak_shape", "spread", "kernel_class",
                    "power_w", "temperature_c", "software")


def contribution_candidate(record, model=None, memory_mib=None, software=None):
    """The fields that MAY later join the contribution whitelist (pending a decision); built only
    for the local `research prepare` preview, never uploaded. Fields: CANDIDATE_FIELDS. No identifiers, paths or host
    names."""
    model = model or record.get("model")
    rows = [dict(candidate_row(r, model, software or {}), memory_mib=memory_mib)
            for r in record.get("peak") or [] if r.get("peak_per_s")]
    rows += [{"model": model, "memory_mib": memory_mib, "op": r.get("op"), "path": r["path"], "size": r["size"],
              "unit": "FLOP/s", "median_per_s": r["median_per_s"], "software": software or {}}
             for r in record.get("rows", []) if "median_per_s" in r]
    return {"status": "CANDIDATE_FIELDS_NOT_UPLOADED", "schema": CANDIDATE_SCHEMA, "fields": list(CANDIDATE_FIELDS),
            "model": model, "memory_mib": memory_mib, "software": software or {},
            "temperature_c": (record.get("device_state") or {}).get("temperature_c"), "rows": rows}

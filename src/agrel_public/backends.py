# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Thin execution backends: PyTorch and JAX.

Probe generation, host answers, comparison and reports are shared; a backend only moves NumPy
inputs to its device, runs a function in one of its execution modes, and returns NumPy outputs.
Neither framework is a hard dependency: each is imported only when its backend is created.

  torch  devices cpu, mps, cuda:N; mode "eager".
  jax    platforms cpu, gpu, tpu (default: JAX's default backend); modes "jit" and "eager"
         (jax.disable_jit), reported separately because they can disagree (excess precision).
         Always a software-stack check: no memory round trip, no native probes.
"""
from __future__ import annotations

import contextlib
import importlib
import os

import numpy as np

NOT_APPLICABLE_PATTERNS = ("not implemented", "not supported", "unsupported", "does not support", "only supports",
                           "is not available", "cannot be cast", "no kernel image", "not currently implemented",
                           "failed to create function state object",  # MPS: no kernel for this dtype
                           "does not have support for that dtype")    # MPS: no FP8 tensors


class BackendUnavailable(RuntimeError):
    pass


def _version(dist):
    import importlib.metadata as md
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


@contextlib.contextmanager
def _cudnn_tf32(torch, on: bool):
    """cuDNN TF32 (conv and rnn together) through exact.tf32_mode, the single TF32 writer."""
    from .exact import tf32_mode
    with tf32_mode(torch, cudnn=on):
        yield


def not_applicable_reason(exc) -> str | None:
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if isinstance(exc, NotImplementedError) or any(p in low for p in NOT_APPLICABLE_PATTERNS):
        return "BACKEND_LACKS_OPERATION: " + " ".join(text.split())[:160]
    return None


def to_numpy_tree(out, convert):
    if isinstance(out, (tuple, list)):
        return tuple(convert(o) for o in out)
    if hasattr(out, "_fields"):  # namedtuple (torch.topk, torch.sort)
        return tuple(convert(o) for o in out)
    return (convert(out),)


# Multiply-add operators run on every precision path, and convolutions under two policies.
TENSOR_PATHS = ("fp32", "tf32", "bf16", "fp16")
CONV_ALGS = ("pinned", "library_default")
PATH_LABELS = {"fp32": "FP32 (TF32 off)", "tf32": "FP32 with TF32 on", "bf16": "BF16", "fp16": "FP16"}
ALG_LABELS = {"pinned": "direct/GEMM algorithm pinned", "library_default": "library default (cuDNN/oneDNN/XLA choose)"}


PASSTHROUGH_NOTE = ("device passthrough: a PyTorch device this project has not validated; conclusions apply only to the "
                    "listed operators, shapes and versions, and CUDA-only parts are not applicable")


def torch_device_kind(device) -> str:
    """'cuda' (NVIDIA hardware path), 'cpu', 'mps', or 'passthrough' (any other PyTorch device name, e.g. the
    native TorchTPU backend's 'tpu', 'xpu', 'npu:0'). Passthrough devices are software-stack checks like cpu/mps."""
    d = str(device).strip().lower()
    if d.startswith("cuda"):
        return "cuda"
    if d in ("cpu", "mps"):
        return d
    return "passthrough"


def check_torch_device(device: str, use: bool = False) -> str:
    """The PyTorch device string, validated: it must parse; else ValueError with the library's reason. Nothing
    device-specific is assumed. only the worker process uses the device (`use=True`: a small tensor); the parent
    only parses the name, so it never initialises (and so occupies) a device that allows one process at a time, such
    as a TPU (TorchTPU)."""
    import torch
    d = str(device).strip()
    try:
        dev = torch.device(d)
    except Exception as exc:
        raise ValueError(f"PyTorch does not know the device {d!r}: {type(exc).__name__}: {exc}") from None
    if not use:
        return d
    try:
        x = torch.ones(2, device=dev)
        float((x + x).sum().cpu())
    except Exception as exc:
        raise ValueError(f"PyTorch device {d!r} is not usable here: {type(exc).__name__}: {' '.join(str(exc).split())[:200]}") from None
    return d


def torch_device_info(torch, device) -> dict:
    """What a passthrough device reports, read-only: the backend module and its version when importable."""
    info = {"device_kind": torch_device_kind(device)}
    try:
        info["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    except Exception:
        pass
    if info["device_kind"] == "passthrough":
        base = str(device).split(":")[0]
        for mod in (f"torch_{base}", base):
            try:
                m = __import__(mod)
                info["device_backend_module"], info["device_backend_version"] = mod, getattr(m, "__version__", None)
                break
            except Exception:
                continue
        info["note"] = PASSTHROUGH_NOTE
    return info


class TorchBackend:
    name = "torch"
    modes = ("eager",)

    def __init__(self, device: str = "cpu"):
        try:
            self.torch = importlib.import_module("torch")
        except ImportError as exc:
            raise BackendUnavailable("PyTorch is not installed in this environment") from exc
        self.device = device
        self.software_stack = not device.startswith("cuda")
        self.x64 = True

    # ---- ops
    @contextlib.contextmanager
    def exact_conv(self):
        """Direct/GEMM convolution only: Winograd and FFT algorithms are not exact even on integers."""
        # Only the `enabled` switches are touched. torch.backends.cudnn.flags() and mkldnn.flags() also write the
        # legacy allow_tf32 flag with a default value, which PyTorch >= 2.9 rejects when the per-operator TF32 API is in use.
        # nnpack.flags() takes only `enabled` and is safe.
        b = self.torch.backends
        targets = [b.mkldnn] if self.device == "cpu" else [b.cudnn] if self.device.startswith("cuda") else []
        old = [(mod, mod.enabled) for mod in targets]
        with contextlib.ExitStack() as stack:
            if self.device == "cpu":
                stack.enter_context(b.nnpack.flags(enabled=False))
            try:
                for mod in targets:
                    mod.enabled = False
                yield
            finally:
                for mod, value in reversed(old):
                    mod.enabled = value

    def op_path_support(self, dtype, conv_alg=None):
        """None if (precision path, convolution policy) can run here, else the reason it is not run."""
        if conv_alg == "pinned" and self.device == "mps":
            return "MPS_CONVOLUTION_ALGORITHM_CANNOT_BE_PINNED"
        if conv_alg == "pinned" and torch_device_kind(self.device) == "passthrough":  # CuDNN/oneDNN switches only
            return "PASSTHROUGH_DEVICE_CONVOLUTION_ALGORITHM_CANNOT_BE_PINNED: only the library default is run"
        if dtype is None:
            return None
        from .exact import path_support
        state, why = path_support(self.torch, self.device, dtype)
        return None if state == "SUPPORTED" else (why or state)

    @contextlib.contextmanager
    def path_context(self, dtype=None, conv_alg="pinned", reduced_reduction=None):
        """Pin the precision path (TF32 off for fp32, on for tf32, for cuBLAS matmul and cuDNN
        convolution) and the convolution policy: `pinned` = direct/GEMM only (exact_conv),
        `library_default` = cuDNN/oneDNN enabled with PyTorch's other defaults."""
        from .exact import matmul_mode
        t = self.torch
        with contextlib.ExitStack() as stack:
            if dtype in ("fp32", "tf32"):
                stack.enter_context(matmul_mode(t, dtype))
                if self.device.startswith("cuda"):
                    stack.enter_context(_cudnn_tf32(t, dtype == "tf32"))
            if conv_alg == "pinned":
                stack.enter_context(self.exact_conv())
            if reduced_reduction is not None and self.device.startswith("cuda"):  # Rounding checks pin it off
                from .exact import reduction_mode
                stack.enter_context(reduction_mode(t, reduced_reduction))
            yield

    def conv_policy(self):
        if self.device.startswith("cuda"):
            return ("pinned policy: cuDNN disabled (native GEMM convolution, judged exactly); library default: cuDNN with "
                    "PyTorch defaults, TF32 pinned per path (cuDNN selects the algorithm; a deviation is not judged)")
        return {"cpu": "pinned policy: oneDNN and NNPACK disabled (PyTorch still selects Winograd3x3Depthwise for 3x3 kernels with "
                       "one input channel per group on ARM; the selected algorithm is named per case); library default: enabled. "
                       "A shape is judged exactly only where PyTorch selects a direct sum; elsewhere a deviation is not judged",
                "mps": "MPS selects the convolution algorithm and it cannot be pinned through PyTorch; a deviation from the exact "
                       "answer is not judged"}.get(
            self.device, f"the {self.device} backend selects the convolution algorithm and it cannot be pinned through PyTorch; "
                         "a deviation from the exact answer is not judged")

    def put(self, x):
        t = self.torch.from_numpy(np.ascontiguousarray(x)) if isinstance(x, np.ndarray) else self.torch.as_tensor(x)
        return t.to(self.device)

    def get(self, t):
        if not isinstance(t, self.torch.Tensor):  # Explicit type check (NumPy 2.x / JAX arrays share many attributes)
            return np.asarray(t)
        t = t.detach().to("cpu")
        if t.dtype in (self.torch.bfloat16, self.torch.float16) or "float8" in str(t.dtype):
            t = t.to(self.torch.float32)
        return t.numpy()

    def sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        elif self.device == "mps":
            self.torch.mps.synchronize()

    def run(self, fn, inputs, mode="eager"):
        # Functions that differentiate (backward-pass checks) set fn.needs_grad and run with autograd enabled
        with (self.torch.enable_grad() if getattr(fn, "needs_grad", False) else self.torch.inference_mode()):
            out = fn(*[self.put(x) for x in inputs])
            self.sync()
            return to_numpy_tree(out, self.get)

    def info(self):
        t = self.torch
        info = {"backend": "torch", "device": self.device, "torch": str(t.__version__), "cuda": getattr(t.version, "cuda", None),
                "modes": list(self.modes), "conv_policy": self.conv_policy()}
        if self.device.startswith("cuda"):
            info["device_name"] = t.cuda.get_device_name(t.device(self.device))
            try:  # CuBLAS versions and the static known-issue hint (version and compute capability only)
                from .capabilities import cublas_version, cublas_package_version, cublas_hint
                info["cublas"], info["cublas_package"] = cublas_version(t), cublas_package_version()
                cc = tuple(t.cuda.get_device_capability(t.device(self.device)))
                info["compute_capability"] = ".".join(str(x) for x in cc)
                hint = cublas_hint(info["cublas"] or info["cublas_package"], cc)
                if hint:
                    info["known_issue_hint"] = {"entry": "KNOWN-8", "text": hint}
            except Exception:
                pass
        info.update(torch_device_info(t, self.device))  # Matmul-precision setting; passthrough backend module
        return info


def _jax_platforms(jax):
    """Every platform JAX can reach, so a CPU run on an accelerator machine is visible in the report."""
    found = []
    for p in ("cpu", "gpu", "tpu"):
        try:
            if jax.devices(p):
                found.append(p)
        except RuntimeError:
            pass
    return found


class JaxBackend:
    name = "jax"
    modes = ("jit", "eager")

    def __init__(self, platform: str | None = None, x64: bool = False):
        if x64:
            os.environ["JAX_ENABLE_X64"] = "1"
        try:
            self.jax = importlib.import_module("jax")
        except ImportError as exc:
            raise BackendUnavailable("JAX is not installed. Install the optional extra: python -m pip install 'aritheia[jax]' "
                                     "(for TPU follow the JAX installation guide for libtpu)") from exc
        self.jax.config.update("jax_enable_x64", bool(x64))
        self.jnp = importlib.import_module("jax.numpy")
        self.lax = importlib.import_module("jax.lax")
        self.platform = platform if platform not in (None, "", "default") else self.jax.default_backend()
        try:
            self.dev = self.jax.devices(self.platform)[0]
        except RuntimeError as exc:
            raise BackendUnavailable(f"JAX platform {self.platform!r} is not available: {exc}") from exc
        self.device = f"jax:{self.platform}"
        self.software_stack = True
        self.x64 = bool(self.jax.config.jax_enable_x64)

    @contextlib.contextmanager
    def exact_conv(self):
        yield

    def op_path_support(self, dtype, conv_alg=None):
        if dtype == "tf32":
            return "TF32_PATH_IS_DEFINED_FOR_PYTORCH_CUDA_ONLY"
        if conv_alg == "pinned":
            return "XLA_CHOOSES_THE_CONVOLUTION_ALGORITHM: only the library default is run"
        if dtype == "fp64" and not self.x64:
            return "JAX_X64_DISABLED"
        return None

    @contextlib.contextmanager
    def path_context(self, dtype=None, conv_alg="library_default", reduced_reduction=None):
        yield

    def conv_policy(self):
        return "XLA selects the convolution algorithm and it cannot be pinned; a deviation from the exact answer is not judged"

    def put(self, x):
        return self.jax.device_put(np.asarray(x), self.dev)

    def get(self, y):
        return np.asarray(self.jax.device_get(y))

    def run(self, fn, inputs, mode="jit"):
        import warnings
        args = [self.put(x) for x in inputs]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if mode == "jit":
                out = self.jax.jit(fn)(*args)
            else:
                with self.jax.disable_jit():
                    out = fn(*args)
            out = self.jax.block_until_ready(out)
        return to_numpy_tree(out, self.get)

    def info(self):
        jax = self.jax
        libtpu = _version("libtpu") or _version("libtpu-nightly")
        d = self.dev
        return {"backend": "jax", "platform": self.platform, "device": str(d), "device_kind": getattr(d, "device_kind", None),
                "devices": [str(x) for x in jax.devices(self.platform)], "available_platforms": _jax_platforms(jax), "jax": jax.__version__, "jaxlib": _version("jaxlib"),
                "libtpu": libtpu, "xla_flags": os.environ.get("XLA_FLAGS"), "x64_enabled": self.x64,
                "default_matmul_precision": jax.config.jax_default_matmul_precision,
                "tpu_accelerator_type": os.environ.get("TPU_ACCELERATOR_TYPE"), "modes": list(self.modes),
                "xla_python_client_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
                "matmul_precision_in_probes": "fp32 probes use lax.Precision.HIGHEST; bf16/fp16 use the default"}

    # ---- matrix probes for stack-check / soak
    def path_support(self, path: str):
        from .exact import PRECISION_PATHS, SUPPORTED, UNSUPPORTED
        if path not in PRECISION_PATHS:
            raise ValueError("Unknown precision path")
        if path == "tf32":
            return UNSUPPORTED, "TF32_PATH_IS_DEFINED_FOR_PYTORCH_CUDA_ONLY"
        from .lowp import LOWP_PATHS, jax_support
        if path in LOWP_PATHS:
            return jax_support(self, path)
        if path == "fp64" and not self.x64:
            return UNSUPPORTED, "JAX_X64_DISABLED"
        try:
            dt = self._dtype(path)
            self.run(lambda a: a.astype(dt) @ a.astype(dt), [np.ones((2, 2), np.float32)], "jit")
        except Exception as exc:
            return UNSUPPORTED, "BACKEND_DTYPE_UNAVAILABLE_" + type(exc).__name__.upper()[:40]
        return SUPPORTED, None

    def _dtype(self, path):
        j = self.jnp
        return {"bf16": j.bfloat16, "fp16": j.float16, "fp32": j.float32, "fp64": j.float64}[path]

    def matmul(self, a_np, b_np, path, op, layout_a, layout_b, mode, repeats=1):
        """a_np, b_np: exact float64/float32 host operands. Returns (outputs, a_back, b_back)."""
        from .lowp import LOWP_PATHS, jax_execute
        if path in LOWP_PATHS:  # 2-D, fixed layout; inputs are exact small integers
            outs = [jax_execute(self, path, a_np, b_np, mode) for _ in range(max(1, repeats))]
            return outs, np.asarray(a_np, np.float64), np.asarray(b_np, np.float64)
        j, lax = self.jnp, self.lax
        dt = self._dtype(path)
        precision = lax.Precision.HIGHEST if path in ("fp32", "fp64") else None

        def fn(a, b):
            a, b = a.astype(dt), b.astype(dt)
            nd = a.ndim
            batch = (tuple(range(nd - 2)), tuple(range(nd - 2)))
            ca, cb = nd - 1, nd - 2
            if layout_a == "transposed":
                a, ca = j.swapaxes(a, -1, -2), nd - 2
            if layout_b == "transposed":
                b, cb = j.swapaxes(b, -1, -2), nd - 1
            out = lax.dot_general(a, b, (((ca,), (cb,)), batch), precision=precision)
            return out, a, b

        src = np.float64 if self.x64 else np.float32
        outs = []
        for _ in range(max(1, repeats)):
            c, a_dev, b_dev = self.run(fn, [a_np.astype(src), b_np.astype(src)], mode)
            outs.append(np.asarray(c, dtype=np.float64))
        a_back = np.asarray(a_dev, np.float64)
        b_back = np.asarray(b_dev, np.float64)
        if layout_a == "transposed":
            a_back = np.swapaxes(a_back, -1, -2)
        if layout_b == "transposed":
            b_back = np.swapaxes(b_back, -1, -2)
        return outs, a_back, b_back


class MlxBackend:
    """Apple MLX: software-stack checks on the Apple GPU (Metal) or MLX's CPU device.

    MLX evaluates lazily: run() always calls mx.eval on every output before reading it. Two execution modes, like jit/eager
    for JAX: "compiled" (mx.compile) and "eager". With MLX 0.31.2: matmul supports float32, float16 and
    bfloat16 on both devices and float64 on the CPU device only; integer matmul is not supported (no INT8 path); there is
    no FP8 dtype; mx.linalg runs only on the CPU device; convolution uses NHWC layout."""
    name = "mlx"
    modes = ("compiled", "eager")

    def __init__(self, platform: str | None = None, x64: bool = False):
        try:
            self.mx = importlib.import_module("mlx.core")
        except ImportError as exc:
            raise BackendUnavailable("MLX is not installed. Install the optional extra on Apple silicon: "
                                     "python -m pip install 'aritheia[mlx]'") from exc
        mx = self.mx
        self.platform = platform if platform not in (None, "", "default") else ("gpu" if mx.metal.is_available() else "cpu")
        if self.platform not in ("gpu", "cpu"):
            raise BackendUnavailable(f"MLX device {self.platform!r} is not available: choose gpu or cpu")
        if self.platform == "gpu" and not mx.metal.is_available():
            raise BackendUnavailable("MLX device 'gpu' is not available: Metal is not available on this machine")
        self.dev = mx.gpu if self.platform == "gpu" else mx.cpu
        mx.set_default_device(self.dev)  # for code that creates arrays outside run(); run() also scopes its own stream
        self.device = f"mlx:{self.platform}"
        self.software_stack = True
        self.x64 = self.platform == "cpu"  # float64 exists on the MLX CPU device only
        self._compiled = {}

    @contextlib.contextmanager
    def exact_conv(self):
        yield

    def op_path_support(self, dtype, conv_alg=None):
        if dtype == "tf32":
            return "TF32_PATH_IS_DEFINED_FOR_PYTORCH_CUDA_ONLY"
        if conv_alg == "pinned":
            return "MLX_CHOOSES_THE_CONVOLUTION_ALGORITHM: only the library default is run"
        if dtype == "fp64" and not self.x64:
            return "MLX_FLOAT64_IS_CPU_ONLY"
        return None

    @contextlib.contextmanager
    def path_context(self, dtype=None, conv_alg="library_default", reduced_reduction=None):
        yield

    def conv_policy(self):
        return "MLX selects the convolution algorithm and it cannot be pinned; a deviation from the exact answer is not judged"

    def put(self, x):
        x = np.asarray(x)
        if x.dtype == np.float64:  # mx.array() turns float64 into float32 unless told otherwise (measured, MLX 0.31.2)
            return self.mx.array(x, dtype=self.mx.float64) if self.x64 else self.mx.array(x.astype(np.float32))
        return self.mx.array(x)

    def get(self, y):
        if getattr(y, "dtype", None) == self.mx.bfloat16:  # NumPy has no bfloat16: widen (exact) before reading
            y = y.astype(self.mx.float32)
        return np.array(y, copy=True)

    def run(self, fn, inputs, mode="compiled"):
        mx = self.mx
        args = [self.put(x) for x in inputs]
        f = fn
        if mode == "compiled":
            f = self._compiled.get(id(fn))
            if f is None or f[0] is not fn:
                f = (fn, mx.compile(fn))
                self._compiled[id(fn)] = f
            f = f[1]
        with mx.stream(self.dev):  # this backend's device, whatever the process-wide default is
            out = f(*args)
            leaves = list(out) if isinstance(out, (tuple, list)) else [out]
            mx.eval(*leaves)  # lazy evaluation: force every output before reading it
            return to_numpy_tree(out, self.get)

    def info(self):
        mx = self.mx
        try:
            dinfo = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        except Exception:
            dinfo = {}
        import platform as _pf
        return {"backend": "mlx", "platform": self.platform, "device": str(self.dev), "device_kind": dinfo.get("device_name"),
                "architecture": dinfo.get("architecture"), "mlx": getattr(mx, "__version__", None),
                "mlx_metal": _version("mlx-metal"), "macos": _pf.mac_ver()[0] or None, "metal_available": bool(mx.metal.is_available()),
                "x64_enabled": self.x64, "modes": list(self.modes),
                "available_platforms": ["cpu"] + (["gpu"] if mx.metal.is_available() else [])}

    # ---- matrix probes for stack-check / soak
    def _dtype(self, path):
        mx = self.mx
        return {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32, "fp64": mx.float64}[path]

    def path_support(self, path: str):
        from .exact import PRECISION_PATHS, SUPPORTED, UNSUPPORTED
        if path not in PRECISION_PATHS:
            raise ValueError("Unknown precision path")
        if path == "tf32":
            return UNSUPPORTED, "TF32_PATH_IS_DEFINED_FOR_PYTORCH_CUDA_ONLY"
        from .lowp import LOWP_PATHS
        if path in LOWP_PATHS:
            return UNSUPPORTED, ("MLX_MATMUL_HAS_NO_INTEGER_TYPES" if path == "int8" else
                                 "MLX_HAS_NO_BLOCK_SCALED_FP4" if path == "fp4_e2m1" else "MLX_HAS_NO_FP8_DTYPE")
        if path == "fp64" and not self.x64:
            return UNSUPPORTED, "MLX_FLOAT64_IS_CPU_ONLY"
        try:
            dt = self._dtype(path)
            self.run(lambda a: a.astype(dt) @ a.astype(dt), [np.ones((2, 2), np.float32)], "eager")
        except Exception as exc:
            return UNSUPPORTED, "BACKEND_DTYPE_UNAVAILABLE_" + type(exc).__name__.upper()[:40]
        return SUPPORTED, None

    def matmul(self, a_np, b_np, path, op, layout_a, layout_b, mode, repeats=1):
        """a_np, b_np: exact host operands. Returns (outputs, a_back, b_back). The transposed layout passes the transposed
        array and swaps it back inside the function, as for JAX."""
        mx = self.mx
        dt = self._dtype(path)

        def fn(a, b):
            if layout_a == "transposed":
                a = mx.swapaxes(mx.swapaxes(a, -1, -2) * 1, -1, -2)
            if layout_b == "transposed":
                b = mx.swapaxes(mx.swapaxes(b, -1, -2) * 1, -1, -2)
            a, b = a.astype(dt), b.astype(dt)
            return mx.matmul(a, b), a, b

        src = np.float64 if self.x64 and path == "fp64" else np.float32
        outs = []
        for _ in range(max(1, repeats)):
            c, a_dev, b_dev = self.run(fn, [a_np.astype(src), b_np.astype(src)], mode)
            outs.append(np.asarray(c, dtype=np.float64))
        return outs, np.asarray(a_dev, np.float64), np.asarray(b_dev, np.float64)


def make_backend(name: str, device: str | None = None, x64: bool = False):
    if name == "mlx":
        return MlxBackend(device)
    if name == "torch":
        return TorchBackend(device or "cpu")
    if name == "jax":
        return JaxBackend(device, x64=x64)
    raise ValueError("Unknown backend; choose torch, jax or mlx")

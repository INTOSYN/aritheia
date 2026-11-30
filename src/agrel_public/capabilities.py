# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Capability checks that do not require replacing an existing Torch stack."""
from __future__ import annotations
import importlib.metadata
import platform
import time


def native_bf16_supported(torch):
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        cuda = getattr(torch.version, "cuda", None)
        return bool(cuda and int(cuda.split(".")[0]) >= 11 and
                    torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 8)


def execution_stack():
    try:
        import torch
    except ImportError:  # A JAX-only environment has no torch
        torch = None
    versions = {}
    for name in ("numpy", "cryptography", "mlx", "mlx-metal", "jax", "jaxlib"):  # Backend versions, read without importing
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    import subprocess
    driver=None
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=3,check=True)
        versions_seen=set(result.stdout.strip().splitlines())
        if len(versions_seen)==1:
            value=next(iter(versions_seen)).strip()
            if all(c.isdigit() or c=='.' for c in value):driver=value
    except (OSError,subprocess.SubprocessError):pass
    return {"driver":driver,"python": platform.python_version(), "os": platform.system(),
            "torch": str(torch.__version__) if torch else None, "cuda": torch.version.cuda if torch else None, **versions}


def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def build_id():
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parent
    h=hashlib.sha256()
    for p in sorted(root.rglob('*.py')):
        h.update(str(p.relative_to(root)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def cublas_version(torch):
    """cuBLAS major.minor.patch via cublasGetProperty, or None when it cannot be read.

    Runs inside the CUDA worker after a matmul, so the cuBLAS that PyTorch loaded is
    already mapped and dlopen by soname returns that same library. Best effort only:
    this has not been exercised on a real NVIDIA GPU."""
    try:
        import ctypes
        import os
        import sys
        if not torch.cuda.is_available():
            return None
        major = str(torch.version.cuda or "").split(".")[0]
        if not major.isdigit():
            return None
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if sys.platform.startswith("win"):
            names = [f"cublas64_{major}.dll", os.path.join(torch_lib, f"cublas64_{major}.dll")]
        else:
            names = [f"libcublas.so.{major}", os.path.join(torch_lib, f"libcublas.so.{major}")]
            try:
                import nvidia.cublas  # PyPI CUDA wheels ship cuBLAS here
                names.append(os.path.join(list(nvidia.cublas.__path__)[0], "lib", f"libcublas.so.{major}"))
            except Exception:
                pass
        for name in names:
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            values = []
            for prop in (0, 1, 2):  # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
                value = ctypes.c_int()
                if lib.cublasGetProperty(prop, ctypes.byref(value)) != 0:
                    break
                values.append(value.value)
            if len(values) == 3:
                return ".".join(str(v) for v in values)
    except Exception:
        return None
    return None


def cublas_package_version():
    """The four-part version of the pip-installed cuBLAS (nvidia-cublas*), or None."""
    from importlib import metadata
    for name in ("nvidia-cublas", "nvidia-cublas-cu13", "nvidia-cublas-cu12"):
        try:
            return metadata.version(name)
        except Exception:
            continue
    return None


# A published cuBLAS defect (NVIDIA cuBLAS release notes, CUB-6580689): cublasLtMatmul may return wrong results
# with split-K for some K; algorithm configuration 66; compute capability 9.0, 10.x and 11.x; introduced in 12.6.3,
# resolved in 12.9.3, 13.1.2, 13.4.3 and 13.6.3. The static hint depends on these two facts only (version, capability).
# Per version line, from the release notes and checked against the versions that exist on PyPI (nvidia-cublas:
# 13.0.0.19 ... 13.4.3.11, 13.5.1.27 ... 13.6.3.23, 13.7.0.27, 13.8.0.4 ... 13.8.2.12, 13.10.0.20, 13.10.1.6;
# no 13.9). PyTorch issue #203481: 13.7.0.27 still affected, 13.8.0.4 and 13.10.0.20 fixed. A value is the first fixed
# version of the line; "all" = every version of the line affected; "none" = none affected. Lines not listed: no hint.
CUB_6580689 = {"id": "CUB-6580689", "introduced": (12, 6, 3),
               "fixed": {(12,): (12, 9, 3), (13, 0): (13, 1, 2), (13, 1): (13, 1, 2), (13, 2): (13, 4, 3), (13, 3): (13, 4, 3),
                         (13, 4): (13, 4, 3), (13, 5): (13, 6, 3), (13, 6): (13, 6, 3), (13, 7): "all", (13, 8): "none",
                         (13, 10): "none"}}


def _vtuple(text):
    try:
        return tuple(int(x) for x in str(text).split(".")[:3])
    except (TypeError, ValueError):
        return None


def cub6580689_affected(cublas, capability):
    """True when this cuBLAS version and compute capability fall in the range NVIDIA lists for CUB-6580689; False when
    outside it; None when a fact is missing or the version line is not covered by the release notes."""
    v = _vtuple(cublas)
    if v is None or capability is None:
        return None
    cc = tuple(capability)
    if not (cc == (9, 0) or cc[0] in (10, 11)):
        return False
    if v < CUB_6580689["introduced"]:
        return False
    fix = CUB_6580689["fixed"].get((v[0],)) or CUB_6580689["fixed"].get(v[:2])
    if fix is None:
        return None
    if fix == "all":
        return True
    if fix == "none":
        return False
    return v < fix


def cublas_hint(cublas, capability):
    """The static known-issue hint, or None."""
    if cub6580689_affected(cublas, capability):
        return ("this cuBLAS version has a published split-K defect (NVIDIA CUB-6580689; PyTorch issue #203481: "
                "cublasLtMatmul may leave out terms at the end of the contraction; compute capability 9.0, 10.x and 11.x; "
                "introduced in 12.6.3, resolved in 12.9.3, 13.1.2, 13.4.3, 13.6.3 and 13.8.0) that can affect BF16/FP16 "
                "matrix products. A known software-stack issue of the library, not a statement about this card")
    return None


# NVIDIA architectures (compute capability) this release knows. A device of another or newer architecture runs the
# same user-level checks; the note is a fact line only and changes no verdict or exit code.
KNOWN_ARCHITECTURES = {"7.0": "Volta", "7.2": "Volta", "7.5": "Turing", "8.0": "Ampere", "8.6": "Ampere", "8.7": "Ampere",
                       "8.9": "Ada", "9.0": "Hopper", "10.0": "Blackwell", "10.3": "Blackwell", "11.0": "Blackwell",
                       "12.0": "Blackwell", "12.1": "Blackwell"}


def architecture_note(compute_capability):
    """A fact line when this compute capability is not among KNOWN_ARCHITECTURES, else None."""
    cc = str(compute_capability or "").strip()
    if not cc or cc in KNOWN_ARCHITECTURES:
        return None
    return (f"Device architecture (compute capability {cc}) is not among the architectures this release knows; the "
            "checks ran as usual and their verdicts stand.")


def worker_stack(torch, device: str) -> dict:
    """Software versions seen inside the probe worker; no identifiers."""
    stack = {"torch": str(torch.__version__), "device_backend": device.split(":")[0],
             "cuda_runtime": getattr(torch.version, "cuda", None), "cublas": None, "blas_backend": None}
    if device.startswith("cuda"):
        stack["cublas"] = cublas_version(torch)
        stack["cublas_package"] = cublas_package_version()  # Four-part version, e.g. 13.4.1.3
        try:
            cc = tuple(torch.cuda.get_device_capability(torch.device(device)))
            stack["compute_capability"] = ".".join(str(x) for x in cc)
            hint = cublas_hint(stack["cublas"] or stack["cublas_package"], cc)
            if hint:
                stack["known_issue_hint"] = {"entry": "KNOWN-8", "text": hint}
        except Exception:
            pass
        try:
            stack["blas_backend"] = str(torch.backends.cuda.preferred_blas_library()).split(".")[-1]
        except Exception:
            pass
    elif device == "mps":
        stack["macos"] = platform.mac_ver()[0] or None
        stack["machine"] = platform.machine()
    else:
        stack["machine"] = platform.machine()
    try:  # The matmul-precision setting and, on a passthrough device, its backend module (read-only)
        from .backends import torch_device_info
        stack.update({k: v for k, v in torch_device_info(torch, device).items() if k != "note"})
    except Exception:
        pass
    return stack

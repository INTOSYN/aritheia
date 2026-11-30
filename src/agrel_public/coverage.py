# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Per-path coverage table: which checked paths passed, found an anomaly, were
unsupported, skipped, or not run, and under which software versions.

One table feeds report.json, report.html and the terminal summary, so the three can
never disagree. A PASS row means bit-exact agreement on that
path with the recorded software versions. It says nothing about untested paths, and
it is not a statement that the whole GPU is free of faults."""
from __future__ import annotations

from .exact import FAIL, PASS, PRECISION_PATHS

SCHEMA = "aritheia.coverage.v1"
PASSED, ANOMALY, UNSUPPORTED, SKIPPED, NOT_RUN, INCOMPLETE = (
    "PASS", "ANOMALY", "UNSUPPORTED", "SKIPPED", "NOT_RUN", "INCOMPLETE")
STATUSES = (PASSED, ANOMALY, UNSUPPORTED, SKIPPED, NOT_RUN, INCOMPLETE)
NATIVE_KERNELS = ("smid_mma_bf16", "smid_ffma_fp32")
# Which hardware unit a path *usually* reaches through PyTorch/cuBLAS on NVIDIA GPUs. This is
# typical library behaviour, not something the matrix probes observe; the native rows come
# from the SASS instruction gate in NATIVE_MANIFEST.json for the shipped binary.
UNIT_HINT = {
    "matrix_bf16": "usually Tensor Cores (cuBLAS BF16 GEMM)",
    "matrix_fp16": "usually Tensor Cores (cuBLAS FP16 GEMM)",
    "matrix_fp32": "usually CUDA-core FP32 FMA (SGEMM, TF32 off)",
    "matrix_tf32": "usually Tensor Cores (TF32)",
    "matrix_fp64": "usually FP64 units; FP64 Tensor Cores on GPUs that have them (compute capability 8.0 and 9.0)",
    "matrix_int8": "usually Tensor Cores (INT8 IMMA)",
    "matrix_fp8_e4m3": "usually Tensor Cores (FP8, compute capability >= 8.9)",
    "matrix_fp8_e4m3_fast": "usually Tensor Cores (FP8, fast accumulation)",
    "matrix_fp4_e2m1": "usually Tensor Cores (block-scaled FP4, Blackwell, compute capability >= 10.0)",
    "memory_roundtrip": "device memory and copy engines",
    "native_smid_mma_bf16": "Tensor Cores: HMMA BF16 (SASS gate)",
    "native_smid_ffma_fp32": "CUDA-core FFMA (SASS gate)",
    "random_long_run": "as the matrix rows, per precision",
    "group_consistency": "operator-dependent (attention, normalisation, convolution, ...)",
}
STATEMENT_GPU = ("PASS means bit-exact results on that path, for the listed shapes, seeds and budgets, with the "
                 "recorded driver, CUDA, cuBLAS and PyTorch versions. It is not a statement that the whole GPU is "
                 "fault-free: paths marked UNSUPPORTED, SKIPPED or NOT_RUN, and anything outside this table "
                 "(other dtypes such as INT8/FP8, other shapes, kernels and libraries), were not tested.")
STATEMENT_STACK = ("Software-stack check, not an NVIDIA hardware result. PASS means the PyTorch build and backend "
                   "listed here returned bit-exact results on that path for the listed shapes and seeds.")


def _matrix_row(path, diagnosis, requested, n_specs, anomalous_paths, exec_mode=None):
    row = {"path": f"matrix_{path}" + (f"_{exec_mode}" if exec_mode else ""), "layer": "user_call", "kind": "matrix", "precision": path,
           "exec_mode": exec_mode,
           "label": "Matrix " + PRECISION_PATHS[path]["label"] + (f" ({exec_mode})" if exec_mode else ""), "status": NOT_RUN, "reason": None,
           "probes_completed": 0, "probes_total": 0, "checked_values": 0, "bad_values": 0}
    if path not in requested:
        from .exact import LOWP_PATHS
        return {**row, "reason": "AVAILABLE_IN_SOAK_AND_OPS" if path in LOWP_PATHS else "NOT_SELECTED"}
    if n_specs == 0:
        return {**row, "reason": "NO_PROBE_GROUPS_SELECTED"}
    support = {s.get("path"): s for s in diagnosis.get("precision_paths", [])}
    entry = support.get(path)
    if entry and entry.get("support") == "UNSUPPORTED":
        return {**row, "status": UNSUPPORTED, "reason": entry.get("reason")}
    probes = [p for p in diagnosis.get("probes", []) if p.get("precision_path") == path and p.get("exec_mode") == exec_mode]
    done = sum(p.get("status") == "COMPLETED" and p.get("arithmetic_verdict") == PASS for p in probes)
    row.update(probes_total=n_specs, probes_completed=done,
               checked_values=sum(int(p.get("checked_values", 0)) for p in probes),
               bad_values=sum(int(p.get("bad_values", 0)) for p in probes))
    if any(p.get("arithmetic_verdict") == FAIL for p in probes) or path in anomalous_paths:
        return {**row, "status": ANOMALY, "reason": "EXACT_MISMATCH"}
    if done == n_specs and len(probes) == n_specs:
        return {**row, "status": PASSED}
    if entry is None and not probes:
        return {**row, "status": INCOMPLETE, "reason": diagnosis.get("reason") or "NOT_EXECUTED"}
    errors = sorted({p.get("reason") or p.get("status") for p in probes if p.get("status") != "COMPLETED"} - {None})
    return {**row, "status": INCOMPLETE, "reason": ",".join(errors) or "NOT_EXECUTED"}


def _memory_row(diagnosis, software_stack):
    row = {"path": "memory_roundtrip", "layer": "user_call", "kind": "memory", "precision": None,
           "label": "Device-memory round trip", "status": NOT_RUN, "reason": None,
           "checked_values": 0, "bad_values": 0}
    if software_stack:
        return {**row, "reason": "SOFTWARE_STACK_CHECK"}
    m = next((p for p in diagnosis.get("probes", []) if p.get("probe_id") == "memory_roundtrip"), None)
    if m is None:
        return {**row, "status": INCOMPLETE, "reason": "NOT_EXECUTED"}
    row.update(checked_values=int(m.get("checked_values", 0)), bad_values=int(m.get("bad_values", 0)))
    if m.get("arithmetic_verdict") == FAIL:
        return {**row, "status": ANOMALY, "reason": "BYTE_MISMATCH"}
    if m.get("status") == "COMPLETED" and m.get("arithmetic_verdict") == PASS:
        return {**row, "status": PASSED}
    return {**row, "status": INCOMPLETE, "reason": m.get("reason") or m.get("status")}


def _native_rows(native, software_stack):
    rows = []
    kernels = {k.get("kernel"): k for k in (native or {}).get("kernels", [])}
    for name in NATIVE_KERNELS:
        row = {"path": f"native_{name}", "layer": "native", "kind": "native", "precision": name.split("_")[-1],
               "label": "Native " + name, "status": NOT_RUN, "reason": None,
               "checked_values": 0, "bad_values": 0, "observed_logical_sms": None, "sm_count": None}
        k = kernels.get(name)
        if software_stack:
            row["reason"] = "SOFTWARE_STACK_CHECK"
        elif native is None:
            row["reason"] = "NOT_STARTED"
        elif native.get("availability") == "DISABLED_BY_USER" or native.get("reason") == "SKIPPED_BY_USER":
            row["reason"] = "DISABLED_BY_USER"
        elif k is not None and k.get("arithmetic_verdict") == FAIL:
            row.update(status=ANOMALY, reason="EXACT_MISMATCH")
        elif native.get("availability") == "SKIPPED_ENVIRONMENT":
            row.update(status=SKIPPED, reason=native.get("reason"), driver_error=native.get("driver_error"))
        elif k is not None and k.get("arithmetic_verdict") == PASS and k.get("status") == "COMPLETED" \
                and k.get("coverage_verdict") == "COMPLETE_OBSERVED":
            row["status"] = PASSED
        elif native.get("status") == "NUMERICAL_ANOMALY_DETECTED" and not any(
                x.get("arithmetic_verdict") == FAIL for x in kernels.values()):
            row.update(status=ANOMALY, reason="QUALIFIED_FAILURE_EVENT")
        else:
            row.update(status=INCOMPLETE, reason=(k or {}).get("coverage_verdict") if k and k.get("arithmetic_verdict") == PASS
                       else native.get("reason") or "NOT_EXECUTED")
        if k is not None:
            row.update(checked_values=int(k.get("checked_values", 0)), bad_values=int(k.get("bad_values", 0)),
                       observed_logical_sms=len(k.get("observed_logical_sms", [])), sm_count=k.get("sm_count"))
        rows.append(row)
    return rows


def software_versions(environment: dict, diagnosis: dict) -> dict:
    stack = diagnosis.get("stack") or {}
    return {"driver": environment.get("driver"),
            "cuda": stack.get("cuda_runtime", environment.get("cuda")),
            "cublas": stack.get("cublas"),
            "torch": stack.get("torch", environment.get("torch")),
            "blas_backend": stack.get("blas_backend"),
            "device_backend": stack.get("device_backend"),
            **({"macos": stack["macos"]} if stack.get("macos") else {})}


def _fp4_unsupported(card, software_stack):
    """The static FP4 rule for the coverage table (compute capability >= 10.0 and PyTorch entry points), or None."""
    from .fp4 import REASON_CC, REASON_DEVICE, REASON_TORCH
    if software_stack:
        return REASON_DEVICE
    cc = card.get("compute_capability")
    try:
        major, minor = (int(x) for x in str(cc).split(".")[:2])
    except (TypeError, ValueError):
        return None
    if (major, minor) < (10, 0):
        return f"{REASON_CC} (this GPU: {cc})"
    try:
        import torch
        F = torch.nn.functional
        if not (hasattr(torch, "float4_e2m1fn_x2") and hasattr(F, "scaled_mm") and hasattr(F, "ScalingType")
                and hasattr(F.ScalingType, "BlockWise1x16")):
            return REASON_TORCH + f" (torch {torch.__version__})"
    except Exception:
        return None
    return None


def build(card: dict, *, environment: dict, precisions: list[str], n_specs: int,
          software_stack: bool = False, anomalous_paths=(), exec_modes=None) -> dict:
    diagnosis = card.get("diagnosis") or {}
    if exec_modes:  # JAX: one row per precision path and execution mode
        rows = [_matrix_row(p, diagnosis, precisions, n_specs, set(anomalous_paths), m) for p in PRECISION_PATHS for m in exec_modes]
    else:
        rows = [_matrix_row(p, diagnosis, precisions, n_specs, set(anomalous_paths)) for p in PRECISION_PATHS]
    fp4_reason = _fp4_unsupported(card, software_stack)  # The FP4 row says why it cannot run here, if it cannot
    if fp4_reason:
        for row in rows:
            if row["precision"] == "fp4_e2m1" and row["status"] == NOT_RUN:
                row.update(status=UNSUPPORTED, reason=fp4_reason)
    rows.append(_memory_row(diagnosis, software_stack))
    rows += _native_rows(card.get("native"), software_stack)
    # Two further kinds of evidence are separate, explicit commands. Listing them
    # here keeps the table honest about what a `check` run did not cover.
    rows.append({"path": "random_long_run", "layer": "user_call", "kind": "random", "precision": None,
                 "label": "Long-run random exact probes", "status": NOT_RUN, "reason": "SEPARATE_COMMAND_SOAK",
                 "checked_values": 0, "bad_values": 0})
    rows.append({"path": "group_consistency", "layer": "user_call", "kind": "consistency", "precision": None,
                 "label": "Same-model group consistency (agreement, not correctness)", "status": NOT_RUN,
                 "reason": "SEPARATE_COMMAND_CONSISTENCY", "checked_values": 0, "bad_values": 0})
    for row in rows:
        row["unit_hint"] = None if software_stack else UNIT_HINT.get(row["path"])
    return {"schema": SCHEMA, "kind": "software_stack" if software_stack else "gpu",
            "statement": STATEMENT_STACK if software_stack else STATEMENT_GPU,
            "precisions_requested": list(precisions), "software": software_versions(environment, diagnosis),
            "rows": rows}


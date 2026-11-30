# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Same-model group consistency.

Operators without an exact host answer (attention, normalisation, softmax, exp,
GELU, convolution, a Transformer block forward and backward) are run as a fixed,
deterministic workload with a fixed seed. Each card exports one bit-exact digest
per operator. Cards are compared only inside a group that shares GPU model,
compute capability, driver, CUDA, cuBLAS, cuDNN, PyTorch, device backend, workload,
seed and precision. Agreement is evidence of consistency within the group, never
of correctness: a whole group can agree and all be wrong (a software problem).
With fewer than three cards nothing is judged; when two cards differ this cannot
tell which one is wrong.

Determinism is enforced, not assumed: torch.use_deterministic_algorithms(True),
cudnn.deterministic=True, cudnn.benchmark=False and a deterministic
CUBLAS_WORKSPACE_CONFIG (checked before CUDA starts). An operator that has no
deterministic implementation on the device raises under this setting; it is
excluded from the workload and reported, never compared with a tolerance. Every
operator also runs twice on the same card; a card whose two runs differ is
reported UNSTABLE for that operator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from .common import canonical, load_json, save_json

WORKLOAD = "aritheia-consistency-workload-v2"  # v2: math modes pinned per group and part of the group key
SUMMARY_SCHEMA = "aritheia.consistency-summary.v1"
REPORT_SCHEMA = "aritheia.consistency-report.v1"
SEED = 20261126
PRECISIONS = ("fp32", "fp32_default", "tf32", "bf16", "fp16")
DEFAULT_PRECISIONS = ("fp32", "bf16")

# Every group pins each math-mode switch to an explicit value; the applied values
# are read back, stored in the summary and become part of the group key.
#   fp32          strict: TF32 off for cuBLAS matmul and for cuDNN convolution/RNN, and
#                 scaled-dot-product attention restricted to the math backend (which runs
#                 on the pinned matmul). Every tensor-core path PyTorch exposes a switch for
#                 is off. Whether some library kernel still uses tensor cores cannot be
#                 confirmed without an NVIDIA GPU (see CAVEAT_FP32).
#   fp32_default  PyTorch's own FP32 defaults, as users run them: matmul TF32 off,
#                 cuDNN TF32 on, all fused attention backends allowed.
#   tf32          TF32 on for both matmul and cuDNN.
#   bf16 / fp16   half inputs; PyTorch's default reduced-precision reductions pinned on.
# In every group the cuDNN attention backend is pinned off (its backward is not covered
# by PyTorch's determinism guarantees) and the math backend's FP16/BF16 reduction is
# pinned off (PyTorch's default).
GROUPS = {
    "fp32": {"dtype": "float32", "matmul_tf32": False, "cudnn_tf32": False, "half_reduction": None,
             "sdp": {"flash": False, "mem_efficient": False, "math": True, "cudnn": False}},
    "fp32_default": {"dtype": "float32", "matmul_tf32": False, "cudnn_tf32": True, "half_reduction": None,
                     "sdp": {"flash": True, "mem_efficient": True, "math": True, "cudnn": False}},
    "tf32": {"dtype": "float32", "matmul_tf32": True, "cudnn_tf32": True, "half_reduction": None,
             "sdp": {"flash": True, "mem_efficient": True, "math": True, "cudnn": False}},
    "bf16": {"dtype": "bfloat16", "matmul_tf32": False, "cudnn_tf32": False, "half_reduction": True,
             "sdp": {"flash": True, "mem_efficient": True, "math": True, "cudnn": False}},
    "fp16": {"dtype": "float16", "matmul_tf32": False, "cudnn_tf32": False, "half_reduction": True,
             "sdp": {"flash": True, "mem_efficient": True, "math": True, "cudnn": False}},
}
CAVEAT_FP32 = ("fp32 group: every tensor-core switch PyTorch exposes is off (cuBLAS matmul TF32, cuDNN convolution/RNN "
               "TF32, fused attention backends). Individual kernels inside cuDNN, cuBLAS or other libraries may still use "
               "tensor cores; this has not been confirmed on NVIDIA hardware.")
DETERMINISTIC_WORKSPACES = (":4096:8", ":16:8")
OPERATORS = ("scaled_dot_product_attention", "layer_norm", "rms_norm", "softmax", "gelu", "exp",
             "conv2d", "transformer_block_forward", "transformer_block_backward")
MIN_GROUP = 3
STATEMENT = ("Group consistency is evidence that same-model cards with the same software stack produced bit-identical "
             "results for this fixed workload. It is not evidence that the results are correct: a whole group can agree "
             "and still be wrong (that would be a software problem). Groups with fewer than 3 cards are not judged, and "
             "when two cards differ this cannot tell which one is wrong.")


# ------------------------------------------------------------------ workload
def _rng_array(rng, shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _digest(tensor) -> dict:
    import torch
    t = tensor.detach().to("cpu").contiguous()
    raw = t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t
    data = raw.numpy().tobytes()
    h = hashlib.sha256(f"{tuple(t.shape)}|{t.dtype}".encode())
    h.update(data)
    nonfinite = int((~torch.isfinite(t.float())).sum())
    return {"sha256": h.hexdigest(), "shape": list(t.shape), "nonfinite": nonfinite}


def _combined(tensors) -> dict:
    h = hashlib.sha256()
    nonfinite = 0
    for t in tensors:
        d = _digest(t)
        h.update(d["sha256"].encode())
        nonfinite += d["nonfinite"]
    return {"sha256": h.hexdigest(), "shape": [len(tensors)], "nonfinite": nonfinite}


def operators(torch, device, dtype):
    """name -> zero-argument callable returning a digest; inputs come from host NumPy
    with a fixed seed, so every card starts from identical bytes."""
    F = torch.nn.functional
    rng = np.random.RandomState(SEED)

    def t(shape, scale=1.0):
        return torch.from_numpy(_rng_array(rng, shape, scale)).to(device=device, dtype=dtype)

    q, k, v = t((2, 8, 128, 64)), t((2, 8, 128, 64)), t((2, 8, 128, 64))
    x_norm, w_norm, b_norm = t((64, 1024)), t((1024,), 0.1) + 1, t((1024,), 0.1)
    x_soft, x_gelu, x_exp = t((64, 4096), 4.0), t((64, 4096), 3.0), t((64, 4096), 2.0)
    x_conv, w_conv, b_conv = t((8, 32, 56, 56)), t((64, 32, 3, 3), 0.1), t((64,), 0.1)
    block = torch.nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=1024, dropout=0.0,
                                             batch_first=True, device=device, dtype=dtype)
    with torch.no_grad():
        for p in block.parameters():
            p.copy_(torch.from_numpy(_rng_array(rng, tuple(p.shape), 0.05)).to(device=device, dtype=dtype))
    block.train()
    x_block = t((4, 128, 256))
    g_block = t((4, 128, 256))

    def forward():
        with torch.no_grad():
            return _digest(block(x_block))

    def backward():
        block.zero_grad(set_to_none=True)
        x = x_block.clone().requires_grad_(True)
        (block(x) * g_block).sum().backward()
        return _combined([x.grad] + [p.grad for p in block.parameters()])

    with_grad_off = lambda f: (lambda: _with_no_grad(torch, f))
    return {
        "scaled_dot_product_attention": with_grad_off(lambda: _digest(F.scaled_dot_product_attention(q, k, v))),
        "layer_norm": with_grad_off(lambda: _digest(F.layer_norm(x_norm, (1024,), w_norm, b_norm))),
        "rms_norm": with_grad_off(lambda: _digest(F.rms_norm(x_norm, (1024,), w_norm))),
        "softmax": with_grad_off(lambda: _digest(torch.softmax(x_soft, dim=-1))),
        "gelu": with_grad_off(lambda: _digest(F.gelu(x_gelu))),
        "exp": with_grad_off(lambda: _digest(torch.exp(x_exp))),
        "conv2d": with_grad_off(lambda: _digest(F.conv2d(x_conv, w_conv, b_conv, padding=1))),
        "transformer_block_forward": forward,
        "transformer_block_backward": backward,
    }


def _with_no_grad(torch, f):
    with torch.no_grad():
        return f()


@contextmanager
def math_mode(torch, group: str):
    """Apply GROUPS[group]; yields the values read back. Uses PyTorch's newer
    per-backend fp32_precision API when present and never mixes it with the legacy
    allow_tf32 flags (PyTorch >= 2.9 raises on mixing)."""
    from .exact import matmul_mode
    g = GROUPS[group]
    applied = {}
    with ExitStack() as stack:
        applied.update({"matmul_" + k: v for k, v in stack.enter_context(
            matmul_mode(torch, "tf32" if g["matmul_tf32"] else "fp32")).items()})
        from .exact import tf32_mode
        flags = stack.enter_context(tf32_mode(torch, cudnn=bool(g["cudnn_tf32"])))  # The single TF32 writer
        for part in ("conv", "rnn"):  # recorded names unchanged (part of the group key)
            if flags.get(f"cudnn_{part}_fp32_precision") is not None:
                applied[f"cudnn_{part}_fp32_precision"] = flags[f"cudnn_{part}_fp32_precision"]
        if "cudnn_allow_tf32" in flags:
            applied["cudnn_allow_tf32"] = flags["cudnn_allow_tf32"]
        m = torch.backends.cuda.matmul
        if g["half_reduction"] is not None:
            for attr in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction"):
                if hasattr(m, attr):
                    old = getattr(m, attr)
                    setattr(m, attr, bool(g["half_reduction"]))
                    stack.callback(setattr, m, attr, old)
                    applied[attr] = bool(getattr(m, attr))
        cuda = torch.backends.cuda
        for name, value in g["sdp"].items():
            enable, query = getattr(cuda, f"enable_{name}_sdp", None), getattr(cuda, f"{name}_sdp_enabled", None)
            if enable is None or query is None:
                applied[f"sdp_{name}"] = "unavailable"
                continue
            old = bool(query())
            enable(bool(value))
            stack.callback(enable, old)
            applied[f"sdp_{name}"] = bool(query())
        if hasattr(cuda, "allow_fp16_bf16_reduction_math_sdp") and hasattr(cuda, "fp16_bf16_reduction_math_sdp_allowed"):
            old = bool(cuda.fp16_bf16_reduction_math_sdp_allowed())
            cuda.allow_fp16_bf16_reduction_math_sdp(False)
            stack.callback(cuda.allow_fp16_bf16_reduction_math_sdp, old)
            applied["sdp_math_fp16_bf16_reduction"] = bool(cuda.fp16_bf16_reduction_math_sdp_allowed())
        known = {"flash", "mem_efficient", "math", "cudnn"}
        others = sorted(n[len("enable_"):-len("_sdp")] for n in dir(cuda)
                        if n.startswith("enable_") and n.endswith("_sdp") and n[len("enable_"):-len("_sdp")] not in known)
        applied["sdp_other_switches_not_pinned"] = others
        yield applied


def _no_deterministic_impl(exc) -> bool:
    text = str(exc)
    return isinstance(exc, RuntimeError) and ("deterministic implementation" in text or "deterministic algorithm" in text
                                              or "use_deterministic_algorithms" in text)


def determinism_settings(torch, device: str) -> dict:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    state = {"use_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
             "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
             "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
             "cublas_workspace_config": workspace,
             "cublas_workspace_deterministic": workspace in DETERMINISTIC_WORKSPACES}
    state["ok"] = (state["use_deterministic_algorithms"] and state["cudnn_deterministic"] and not state["cudnn_benchmark"]
                   and (state["cublas_workspace_deterministic"] or not device.startswith("cuda")))
    return state


def run_workload(job: dict, device: str, out: Path, emit) -> dict:
    import platform
    import torch
    from .capabilities import worker_stack
    from .exact import matmul_flags
    out.mkdir(parents=True, exist_ok=True)
    settings = determinism_settings(torch, device)
    stack = worker_stack(torch, device)
    try:
        stack["cudnn"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
    except Exception:
        stack["cudnn"] = None
    if device.startswith("cuda"):
        # Same marketing name can hide different SKUs (e.g. 68 vs 70 SMs); library kernel
        # choice depends on SM count, so it is part of the group key.
        props = torch.cuda.get_device_properties(torch.device(device).index or 0)
        stack["sm_count"] = int(props.multi_processor_count)
    precisions = [p for p in PRECISIONS if p in job["precisions"]]
    result = {"schema": SUMMARY_SCHEMA, "workload": WORKLOAD, "seed": SEED, "determinism": settings,
              "stack": stack, "precisions": {}, "status": "RUNNING"}
    if not settings["ok"]:
        result.update(status="INCOMPLETE", reason="DETERMINISTIC_SETTINGS_NOT_ACTIVE")
        save_json(out / "workload.json", result)
        return result
    for precision in precisions:
        dtype = getattr(torch, GROUPS[precision]["dtype"])
        ops = {}
        result["precisions"][precision] = {"ops": ops}
        try:
            with math_mode(torch, precision) as flags:
                result["precisions"][precision]["math_flags"] = flags
                if precision == "fp32":
                    result["precisions"][precision]["caveat"] = CAVEAT_FP32
                table = operators(torch, device, dtype)
                for name in OPERATORS:
                    emit({"event": "consistency_op", "precision": precision, "op": name})
                    try:
                        first, second = table[name](), table[name]()
                        if device.startswith("cuda"):
                            torch.cuda.synchronize(device)
                        ops[name] = {"status": "OK", "digest": first["sha256"], "shape": first["shape"],
                                     "nonfinite": first["nonfinite"], "stable": first["sha256"] == second["sha256"]}
                    except Exception as exc:
                        ops[name] = ({"status": "EXCLUDED", "reason": "NO_DETERMINISTIC_IMPLEMENTATION"}
                                     if _no_deterministic_impl(exc) else
                                     {"status": "ERROR", "reason": type(exc).__name__})
        except Exception as exc:
            result["precisions"][precision] = {"ops": ops, "error": type(exc).__name__}
        save_json(out / "workload.json", result)
    problems = [1 for p in result["precisions"].values() for o in p["ops"].values() if o["status"] == "ERROR"]
    missing = [1 for p in result["precisions"].values() if p.get("error")]
    result["status"] = "INCOMPLETE" if problems or missing else "COMPLETED"
    result["math_flags_default"] = matmul_flags(torch)
    result["platform"] = platform.machine()
    if job.get("throughput", True):  # Observed throughput, large size, fp32 and bf16 matmul; recorded only
        try:
            from . import throughput as TP
            # The adaptive peak per path, SIMT and tensor-core paths apart (a short budget per path)
            state = TP.nvidia_state(torch, device)
            peak = TP.peak_torch(torch, device, paths=("fp32", "tf32", "bf16", "fp16", "int8"), budget_s=6.0)
            result["throughput"] = {"schema": "aritheia.throughput.v2", "peak": peak, "rows": [], "device_state": state,
                                    "statement": TP.STATEMENT}
        except Exception as exc:
            result["throughput"] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    save_json(out / "workload.json", result)
    return result


# ------------------------------------------------------------------ summaries and comparison
def group_key(summary: dict, precision: str) -> dict:
    stack, card, env = summary.get("stack", {}), summary.get("card", {}), summary.get("environment", {})
    return {"model": card.get("model"), "compute_capability": card.get("compute_capability"),
            "sm_count": stack.get("sm_count"), "memory_mib": card.get("memory_mib"),
            "device_backend": stack.get("device_backend"), "driver": env.get("driver"),
            "cuda": stack.get("cuda_runtime"), "cublas": stack.get("cublas"), "cudnn": stack.get("cudnn"),
            "torch": stack.get("torch"), "workload": summary.get("workload"), "seed": summary.get("seed"),
            "precision": precision,
            "math_mode": canonical((summary.get("precisions", {}).get(precision) or {}).get("math_flags") or {}).decode()}


def load_summaries(paths) -> list[dict]:
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("summary-*.json")) if p.is_dir() else [p]
    summaries = []
    for f in files:
        doc = load_json(f)
        if doc.get("schema") != SUMMARY_SCHEMA or doc.get("workload") != WORKLOAD:
            raise ValueError(f"Not an Aritheia {WORKLOAD} summary: {f}")
        doc["_file"] = str(f)
        summaries.append(doc)
    ids = [s.get("summary_id") for s in summaries]
    if len(set(ids)) != len(ids):
        raise ValueError("The same summary was given more than once")
    return summaries


def compare(summaries: list[dict]) -> dict:
    groups = {}
    for s in summaries:
        for precision in s.get("precisions", {}):
            key = canonical(group_key(s, precision)).decode()
            groups.setdefault(key, []).append(s)
    out_groups = []
    card_verdicts = {s["summary_id"]: {"label": s["card"]["label"], "file": s.get("_file"), "groups": []} for s in summaries}
    for key, members in sorted(groups.items()):
        gk = json.loads(key)
        precision = gk["precision"]
        n = len(members)
        ops_out = {}
        names = sorted({name for s in members for name in s["precisions"][precision]["ops"]})
        for name in names:
            values = {}
            for s in members:
                o = s["precisions"][precision]["ops"].get(name, {"status": "MISSING"})
                if o["status"] == "OK":
                    v = o["digest"] if o.get("stable") else "UNSTABLE:" + s["summary_id"]
                else:
                    v = o["status"] + ":" + str(o.get("reason"))
                values[s["summary_id"]] = v
            counts = {}
            for v in values.values():
                counts[v] = counts.get(v, 0) + 1
            top, top_n = max(counts.items(), key=lambda kv: kv[1])
            per_card = {}
            if n < MIN_GROUP:
                verdict = "INDETERMINATE_GROUP_TOO_SMALL"
                per_card = {sid: "INDETERMINATE" for sid in values}
            elif not top.startswith(("UNSTABLE:", "EXCLUDED:", "ERROR:", "MISSING:")) and top_n * 2 > n:
                verdict = "CONSISTENT" if top_n == n else "MAJORITY_WITH_OUTLIERS"
                per_card = {sid: ("CONSISTENT" if v == top else "OUTLIER") for sid, v in values.items()}
            elif top.startswith("EXCLUDED") and top_n == n:
                verdict = "EXCLUDED_NO_DETERMINISTIC_IMPLEMENTATION"
                per_card = {sid: "NOT_COMPARED" for sid in values}
            else:
                verdict = "NO_MAJORITY"
                per_card = {sid: "INDETERMINATE" for sid in values}
            ops_out[name] = {"verdict": verdict, "distinct_results": len(counts), "cards": per_card,
                             "majority_size": top_n if verdict in ("CONSISTENT", "MAJORITY_WITH_OUTLIERS") else None}
        for s in members:
            states = [o["cards"][s["summary_id"]] for o in ops_out.values()]
            v = ("OUTLIER" if "OUTLIER" in states else
                 "CONSISTENT_WITH_GROUP" if states and all(x in ("CONSISTENT", "NOT_COMPARED") for x in states) and "CONSISTENT" in states
                 else "INDETERMINATE")
            card_verdicts[s["summary_id"]]["groups"].append({"precision": precision, "verdict": v,
                                                             "outlier_ops": [k for k, o in ops_out.items() if o["cards"][s["summary_id"]] == "OUTLIER"]})
        out_groups.append({"key": gk, "cards": n, "members": [s["card"]["label"] for s in members],
                           "judged": n >= MIN_GROUP, "software_stack_only": gk["device_backend"] in ("cpu", "mps"),
                           "math_mode": json.loads(gk["math_mode"]) if gk.get("math_mode") else {},
                           "caveat": CAVEAT_FP32 if precision == "fp32" else None,
                           "operators": ops_out})
    for c in card_verdicts.values():
        states = [g["verdict"] for g in c["groups"]]
        c["verdict"] = ("OUTLIER" if "OUTLIER" in states else
                        "CONSISTENT_WITH_GROUP" if states and all(x == "CONSISTENT_WITH_GROUP" for x in states) else "INDETERMINATE")
    return {"schema": REPORT_SCHEMA, "workload": WORKLOAD, "statement": STATEMENT, "min_group_size": MIN_GROUP,
            "summaries": len(summaries), "groups": out_groups, "cards": list(card_verdicts.values()),
            "throughput_by_card": throughput_by_card(summaries)}


def throughput_by_card(summaries):
    """The throughput each card's summary recorded, listed per card. Performance data only: no comparison, no
    threshold, no hint (faults are judged from silent numerical errors only)."""
    out = []
    for s in summaries:
        tp = s.get("throughput") or {}
        rows = [{"path": r["path"], "unit": r.get("unit", "FLOP/s"), "peak_per_s": r["peak_per_s"], "kernel_class": r.get("kernel_class")}
                for r in tp.get("peak") or [] if r.get("peak_per_s")]
        if rows:
            out.append({"card": (s.get("card") or {}).get("label"), "model": (s.get("card") or {}).get("model"), "rows": rows})
    return out


# ------------------------------------------------------------------ CLI
def add_command(sub, add_config):
    s = sub.add_parser("consistency", help="Same-model group consistency: run a deterministic operator workload, or compare summaries",
                       description=STATEMENT)
    a = s.add_subparsers(dest="consistency_command", required=True)
    r = a.add_parser("run", help="Run the workload on one or more devices and write one summary per device")
    r.add_argument("--devices", "--device", dest="devices", default=None,
                   help="cuda:0,cuda:1,... or all; cpu / mps run a software-stack check. Default: chosen like `aritheia "
                        "run` (cuda:0, else mps, else cpu)")
    r.add_argument("--labels", default=None, help="Comma-separated card labels in device order (e.g. your stock numbers)")
    r.add_argument("--precisions", default=",".join(DEFAULT_PRECISIONS),
                   help="Subset of fp32,fp32_default,tf32,bf16,fp16 (default fp32,bf16). fp32 = every tensor-core switch off; "
                        "fp32_default = PyTorch's FP32 defaults (cuDNN TF32 on); tf32 = TF32 on for matmul and cuDNN")
    r.add_argument("--out", type=Path, required=True, help="Directory for summary files (created if missing; files never overwritten)")
    r.add_argument("--offline", action="store_true", help=argparse.SUPPRESS)  # Still accepted
    r.add_argument("--telemetry", choices=["auto", "on", "off"], default=None, help=argparse.SUPPRESS)  # Still accepted
    add_config(r)
    c = a.add_parser("compare", help="Offline: compare summary files from any number of runs and machines")
    c.add_argument("inputs", nargs="+", type=Path, help="summary-*.json files or directories containing them")
    c.add_argument("--out", type=Path, required=True, help="New directory for consistency-report.json/html")


def _labels(args, n):
    import re
    if args.labels is None:
        return [None] * n
    labels = [x.strip() for x in args.labels.split(",")]
    if len(labels) != n or any(not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", x) for x in labels):
        raise ValueError("--labels needs one label per device: letters, digits, _ . - (max 64)")
    return labels


def command(args) -> int:
    from . import __version__
    from .capabilities import execution_stack, timestamp, build_id
    from .cli import say, one_target
    from .config import Config
    from .devices import inventory, select_devices
    from .processes import run_worker
    if args.consistency_command == "compare":
        if args.out.exists():
            raise FileExistsError("Output directory already exists; refusing overwrite: " + str(args.out))
        report = compare(load_summaries(args.inputs))
        args.out.mkdir(mode=0o700, parents=True)
        return write_report(report, args.out, say)
    config = Config.read(args.config)
    precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    if not precisions or any(p not in PRECISIONS for p in precisions):
        raise ValueError("--precisions must be a subset of " + ",".join(PRECISIONS))
    spec = args.devices.strip().lower()
    targets = ([one_target(spec)] if spec in ("cpu", "mps") else
               [(d.name, d.model, False, d) for d in select_devices(inventory(), spec)])
    labels = _labels(args, len(targets))
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = execution_stack()
    written = []
    import sys
    from .cli import yes
    from .contribution import contribute, consistency_records, data_consent
    contribute_ok = data_consent(args, config, interactive=sys.stdin.isatty(), ask=yes, say=say,
                                 software_stack=all(t[2] for t in targets))
    for (device, model, software_stack, card), label in zip(targets, labels):
        run_id = uuid.uuid4().hex
        label = label or f"{device.replace(':', '')}-{run_id[:6]}"
        target = args.out / f"summary-{label}.json"
        if target.exists():
            raise FileExistsError(target)
        say(f"Group-consistency workload on {device} ({model}) as {label}"
            + (" · software-stack check, not an NVIDIA hardware result" if software_stack else ""))
        work = args.out / f"work-{label}"
        run_worker({"mode": "consistency", "device": device, "out": str(work.resolve()), "precisions": precisions,
                    "threads": 4}, lambda e: None, timeout=config.worker_timeout * max(1, len(precisions)))
        result = load_json(work / "workload.json") if (work / "workload.json").is_file() else {
            "schema": SUMMARY_SCHEMA, "workload": WORKLOAD, "seed": SEED, "status": "INCOMPLETE",
            "reason": "CONSISTENCY_WORKER_FAILED", "precisions": {}, "stack": {}}
        summary = {**result, "summary_id": run_id, "client_version": __version__, "build_id": build_id(),
                   "created_at": timestamp(), "kind": "software_stack" if software_stack else "gpu",
                   "environment": {k: env.get(k) for k in ("driver", "torch", "cuda", "os")},
                   "card": {"label": label, "local_device": device, "model": model,
                            "memory_mib": card.memory_mib if card else 0,
                            "compute_capability": card.compute_capability if card else None}}
        save_json(target, summary)
        written.append(target)
        if contribute_ok and not software_stack and card is not None:  # Data contribution (CUDA only)
            from .telemetry import device_hash
            try:
                contribute(args.out / f"work-{label}", config, consistency_records(summary, card, device_hash(card._identity)), [],
                           args=args, interactive=sys.stdin.isatty(), ask=yes, say=say)
            except ValueError as exc:
                say(f"  Data contribution not prepared: {exc}")
        for precision, block in summary.get("precisions", {}).items():
            excluded = [k for k, o in block["ops"].items() if o["status"] != "OK"]
            unstable = [k for k, o in block["ops"].items() if o["status"] == "OK" and not o["stable"]]
            say(f"  {precision}: {sum(o['status'] == 'OK' for o in block['ops'].values())} operators digested"
                + (f"; excluded/error {excluded}" if excluded else "") + (f"; UNSTABLE on this card {unstable}" if unstable else ""))
        say(f"  Summary written to {target} (status {summary['status']})")
    report = compare(load_summaries(written))
    path = args.out / f"consistency-report-{uuid.uuid4().hex[:8]}"
    path.mkdir()
    code = write_report(report, path, say)
    statuses = {load_json(p).get("status") for p in written}
    return code if statuses == {"COMPLETED"} else 2


def write_report(report: dict, out: Path, say) -> int:
    from .html_report import render_consistency
    save_json(out / "consistency-report.json", report)
    render_consistency(report, out / "consistency-report.html")
    display_report(report, say)
    say(f"Report saved to {out}")
    return 1 if any(c["verdict"] == "OUTLIER" for c in report["cards"]) else 0


def display_report(report: dict, say):
    """The group-consistency summary printed by `consistency`; `aritheia report` shows it again."""
    say("\n── Group consistency (same model, same software stack) ──")
    for g in report["groups"]:
        k = g["key"]
        say(f"Group {k['model']} · {k['precision']} · driver {k['driver']} · CUDA {k['cuda']} · cuBLAS {k['cublas']} · "
            f"cuDNN {k['cudnn']} · torch {k['torch']}: {g['cards']} card(s)"
            + ("" if g["judged"] else " — fewer than 3 cards: not judged")
            + (" · software-stack only" if g["software_stack_only"] else ""))
        if g.get("caveat"):
            say("  Note: " + g["caveat"])
        for name, o in g["operators"].items():
            say(f"  {name:<30} {o['verdict']} ({o['distinct_results']} distinct)")
    for c in report["cards"]:
        say(f"Card {c['label']}: {c['verdict']}")
    if report.get("throughput_by_card"):  # Listed only; never compared, never part of a verdict
        from .throughput import format_rate
        say("Observed throughput per card (performance data only, not part of any verdict):")
        for c in report["throughput_by_card"]:
            say(f"  {c['card']}: " + ", ".join(f"{r['path']} {format_rate(r['peak_per_s'], r['unit'])}" for r in c["rows"]))
    say(report["statement"])

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""One-shot workers for exact matrix and memory probes, native probes, and signed diagnostic packs.
Each CUDA stage runs in a fresh process.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from .common import load_json, save_json


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def probes_mode(job, device, out):
    import torch
    from . import exact, reference
    if not device.startswith("cuda") and not job.get("software_stack"):
        # --cpu-demo workflow check: unchanged, BF16 only, at most three probes.
        result = {"status": "INCOMPLETE", "reason": "CPU_SOFTWARE_RUN_NOT_GPU_VALIDATION", "probes": [], "contract": exact.CONTRACT}
        if job.get("cpu_software_run"):
            # Software validation only: the same code path, explicitly labelled.
            doc = reference.load()
            specs = reference.select(doc, job["scenarios"], job["iterations"])
            results = []
            subset = specs[: job.get("cpu_probe_limit", 3)]
            for i, spec in enumerate(subset):
                emit({"event": "probe_start", "index": i + 1, "total": len(subset), "probe": spec["id"],
                          "shape": [spec[k] for k in ("batch", "m", "k", "n")], "layout": spec["layout"]})
                r = exact.run_probe(spec, device, out / f"probe-{i + 1:03d}", emit, frozen=spec)
                results.append(r)
                emit({"event": "probe_done", "index": i + 1, "total": len(subset), "probe": spec["id"], "verdict": r["arithmetic_verdict"],
                      "bad_values": r["bad_values"], "checked_values": r["checked_values"]})
            result["probes"] = results
            result["software_assessment"] = exact.assess(results, expected_total=len(subset))
        save_json(out / "diagnosis.json", result)
        emit({"event": "diagnosis", "status": result["status"]})
        return
    from .capabilities import worker_stack
    software_stack = bool(job.get("software_stack"))
    if software_stack and device.startswith("cuda"):
        raise ValueError("Software-stack checks run on cpu or mps only")
    # A job without "precisions" (the earlier format) runs BF16 only.
    paths = exact.parse_precisions(",".join(job["precisions"])) if job.get("precisions") else ["bf16"]
    doc = reference.load()
    specs = reference.select(doc, job["scenarios"], job["iterations"])
    support = []
    for path in paths:
        state, why = (exact.UNSUPPORTED, exact.LOWP_CHECK_REASON) if path in exact.LOWP_PATHS else exact.path_support(torch, device, path)
        support.append({"path": path, "label": exact.PRECISION_PATHS[path]["label"], "support": state, "reason": why})
    runnable = [row["path"] for row in support if row["support"] == exact.SUPPORTED]
    with_memory = not software_stack
    total = len(runnable) * len(specs) + (1 if with_memory else 0)
    base = {"contract": exact.CONTRACT, "reference_version": doc["version"], "reference_sha256": reference.REFERENCE_SHA256,
            "provenance": "exact_integer_contract", "iterations": job["iterations"], "precisions_requested": paths,
            "precision_paths": support, "software_stack": software_stack, "layer": "user_call_pytorch",
            "stack": worker_stack(torch, device), "math_flags": exact.matmul_flags(torch)}
    results = []

    def checkpoint(final=False, reason=None):
        a = exact.assess(results, expected_total=total) if total else exact.assess(results)
        status = a["status"]
        if specs and not runnable and status != "NUMERICAL_ANOMALY_DETECTED":
            status, reason = "INCOMPLETE", "NO_SUPPORTED_PRECISION_PATH"
        record = {**base, "status": status, "assessment": a, "execution_complete": final and a["execution_complete"],
                  "probes": results, "reason": reason or ("EXACT_CONTRACT_OBSERVED" if final else "RUNNING")}
        if software_stack:
            record["software_assessment"] = a
        save_json(out / "diagnosis.json", record)
        return record

    checkpoint()  # support table is on disk before any probe runs
    index = 0
    # A time budget for the exact probes (quick profile). First every probe on every path with 1 seed, timed;
    # then as many further seeds as the measured time per seed allows, merged into each probe's result. Without a
    # budget, every requested seed in one pass, as before.
    import time as _time
    budget = job.get("seed_budget_s")
    n_avail = len(specs[0]["seeds"]) if specs else 0
    first = 1 if (budget is not None and n_avail > 1) else n_avail
    slots = []  # (path, probe index, index in results) of every probe that ran in the first pass
    t_pass = _time.monotonic()
    for path in runnable:
        for i, spec in enumerate(specs):
            index += 1
            emit({"event": "probe_start", "index": index, "total": total, "probe": spec["id"], "precision": path,
                  "shape": [spec[k] for k in ("batch", "m", "k", "n")], "layout": spec["layout"]})
            spec1 = exact.cut_seeds(spec, 0, first)
            keep = budget is None or sum(1 for x in results if x.get("failed")) < 8
            r = exact.run_probe(spec1, device, out / path / f"probe-{i + 1:03d}", emit, frozen=spec1, path=path,
                                evidence_arrays=keep)
            results.append(r)
            slots.append((path, i, len(results) - 1))
            emit({"event": "probe_done", "index": index, "total": total, "probe": spec["id"], "precision": path,
                  "verdict": r["arithmetic_verdict"], "bad_values": r["bad_values"], "checked_values": r["checked_values"]})
            checkpoint()
            if r.get("status") == "REFERENCE_MISMATCH":
                # Host-side reference problem: nothing further can be qualified.
                record = checkpoint(reason="REFERENCE_MISMATCH")
                emit({"event": "diagnosis", "status": record["status"]})
                return
            if r.get("status") == "RUNTIME_ERROR":
                index += len(specs) - i - 1
                break  # stop this path; other paths and the memory check still run
    if budget is not None and n_avail > 1 and results:
        t1 = _time.monotonic() - t_pass

        def extra_pass(lo, hi):
            """Seeds lo..hi-1 of every probe that completed so far, merged into its result."""
            for path, i, k in slots:
                if results[k].get("status") != "COMPLETED":
                    continue  # a probe that did not complete its earlier seeds is reported as it is
                spec = specs[i]
                spec2 = exact.cut_seeds(spec, lo, hi)
                folder = out / path / f"probe-{i + 1:03d}"
                sub = folder / f"seeds-{lo + 1}-{hi}"
                r2 = exact.run_probe(spec2, device, sub, emit, frozen=spec2, path=path,
                                     evidence_arrays=sum(1 for x in results if x.get("failed")) < 8)
                results[k] = exact.merge_seed_results(results[k], r2)
                # the probe folder's result.json is the merged result (reports recover probe results from these files);
                # each further pass keeps its own record under another name
                part = sub / "result.json"
                if part.is_file():
                    part.rename(part.with_name("pass-result.json"))
                save_json(folder / "result.json", results[k])
                emit({"event": "probe_done", "index": k + 1, "total": total, "probe": spec["id"], "precision": path,
                      "verdict": results[k]["arithmetic_verdict"], "bad_values": results[k]["bad_values"],
                      "checked_values": results[k]["checked_values"]})
            checkpoint()

        # the first seed includes warm-up and first allocations, so it overestimates the cost of a seed. If a second seed
        # fits by that estimate, it is run and timed, and the remaining seeds are estimated from the second seed's time.
        n_run, t2 = 1, None
        if float(budget) - t1 >= t1:
            t_s = _time.monotonic()
            extra_pass(1, 2)
            t2 = _time.monotonic() - t_s
            n_run = 2
            more = int((float(budget) - t1 - t2) // max(t2, 1e-3))
            n3 = max(0, min(n_avail - 2, more))
            if n3:
                extra_pass(2, 2 + n3)
                n_run = 2 + n3
        base["seed_budget"] = {"budget_s": float(budget), "first_pass_s": round(t1, 1),
                               "second_seed_s": (round(t2, 1) if t2 is not None else None), "seeds_run": n_run,
                               "seeds_available": n_avail,
                               "text": (f"{n_run} of the {n_avail} reference seeds per probe (all probes and paths; the first "
                                        f"seed took {t1:.0f} s" + (f", the second {t2:.0f} s" if t2 is not None else "")
                                        + f"; the budget for the matrix probes was {float(budget):.0f} s)")}
    if with_memory:
        emit({"event": "probe_start", "index": total, "total": total, "probe": "memory_roundtrip"})
        m = exact.run_memory(job["memory_roundtrip_mib"], min(job["iterations"], 4), job.get("seed", 20260910), device,
                             out / "memory_roundtrip", emit)
        results.append(m)
        emit({"event": "probe_done", "index": total, "total": total, "probe": "memory_roundtrip", "verdict": m["arithmetic_verdict"],
              "bad_values": m["bad_values"], "checked_values": m["checked_values"]})
    record = checkpoint(final=True)
    record["coverage"] = ("Selected matrix shapes on the listed precision paths with this software stack (not hardware evidence)"
                          if software_stack else "Selected matrix shapes, precision paths and memory budget on this GPU and software stack")
    save_json(out / "diagnosis.json", record)
    emit({"event": "diagnosis", "status": record["status"]})


def jax_probes_mode(job, out):
    """Bundled matrix probes through JAX or MLX: software-stack check only, every precision path in
    both execution modes (jit/compiled and eager), reported separately. No memory round trip, no native probes."""
    from . import exact, reference
    from .backends import make_backend
    b = make_backend(job.get("backend", "jax"), job.get("platform"), x64=bool(job.get("x64")))
    paths = exact.parse_precisions(",".join(job["precisions"])) if job.get("precisions") else list(exact.DEFAULT_PRECISIONS)
    doc = reference.load()
    specs = reference.select(doc, job["scenarios"], job["iterations"])
    support = []
    for path in paths:
        state, why = (exact.UNSUPPORTED, exact.LOWP_CHECK_REASON) if path in exact.LOWP_PATHS else b.path_support(path)
        support.append({"path": path, "label": exact.PRECISION_PATHS[path]["label"], "support": state, "reason": why})
    runnable = [row["path"] for row in support if row["support"] == exact.SUPPORTED]
    modes = list(b.modes)
    total = len(runnable) * len(specs) * len(modes)
    info = b.info()
    base = {"contract": exact.CONTRACT, "reference_version": doc["version"], "reference_sha256": reference.REFERENCE_SHA256,
            "provenance": "exact_integer_contract", "iterations": job["iterations"], "precisions_requested": paths,
            "precision_paths": support, "software_stack": True, "layer": f"user_call_{b.name}", "exec_modes": modes,
            "stack": {"device_backend": b.name, "torch": None, **{k: info[k] for k in ("jax", "jaxlib", "libtpu", "platform", "device",
                      "xla_flags", "x64_enabled", "default_matmul_precision", "mlx", "mlx_metal", "macos") if k in info}}, b.name: info}
    results = []

    def checkpoint(final=False, reason=None):
        a = exact.assess(results, expected_total=total) if total else exact.assess(results)
        status = a["status"]
        if specs and not runnable and status != "NUMERICAL_ANOMALY_DETECTED":
            status, reason = "INCOMPLETE", "NO_SUPPORTED_PRECISION_PATH"
        record = {**base, "status": status, "assessment": a, "software_assessment": a, "execution_complete": final and a["execution_complete"],
                  "probes": results, "reason": reason or ("EXACT_CONTRACT_OBSERVED" if final else "RUNNING")}
        save_json(out / "diagnosis.json", record)
        return record

    checkpoint()
    index = 0
    for mode in modes:
        for path in runnable:
            for i, spec in enumerate(specs):
                index += 1
                emit({"event": "probe_start", "index": index, "total": total, "probe": spec["id"], "precision": path, "exec_mode": mode,
                      "shape": [spec[k] for k in ("batch", "m", "k", "n")], "layout": spec["layout"]})
                r = exact.run_probe(spec, b.device, out / mode / path / f"probe-{i + 1:03d}", emit, frozen=spec, path=path,
                                    backend=b, exec_mode=mode)
                results.append(r)
                emit({"event": "probe_done", "index": index, "total": total, "probe": spec["id"], "precision": path,
                      "verdict": r["arithmetic_verdict"], "bad_values": r["bad_values"], "checked_values": r["checked_values"]})
                checkpoint()
                if r.get("status") == "REFERENCE_MISMATCH":
                    emit({"event": "diagnosis", "status": checkpoint(reason="REFERENCE_MISMATCH")["status"]})
                    return
                if r.get("status") == "RUNTIME_ERROR":
                    index += len(specs) - i - 1
                    break
    record = checkpoint(final=True)
    emit({"event": "diagnosis", "status": record["status"]})


def ops_mode(job, out):
    from .backends import make_backend
    from .ops_runner import run_ops
    b = make_backend(job.get("backend", "torch"), job["device"] if job.get("backend", "torch") == "torch" else job.get("platform"),
                     x64=bool(job.get("x64")))
    result = run_ops(job, b, out, emit)
    emit({"event": "ops_done", "status": result["status"]})


def native_mode(job, device, out):
    from . import native_smid
    try:
        record = native_smid.run_native(device, out, emit, blocks=job['blocks'], chains=8, depth=8,
                                        iterations=job['iterations'], seed=job.get('seed',20260912))
    except Exception:
        record = load_json(out/'native.json') if (out/'native.json').exists() else {'kernels':[]}
        failed = any(k.get('arithmetic_verdict') == 'FAIL_NUMERICAL' for k in record['kernels'])
        record.update(status='NUMERICAL_ANOMALY_DETECTED' if failed else 'INCOMPLETE', reason='NATIVE_INITIALIZATION_ERROR', execution_complete=False)
    save_json(out/'native.json', record)
    emit(dict(event='native_done', status=record['status'], reason=record.get('reason'), availability=record.get('availability'),
              kernels=[{k:r.get(k) for k in ('kernel','arithmetic_verdict','coverage_verdict','bad_values','checked_values','sm_count','bad_sms')} for r in record['kernels']],
              observed=[len(r.get('observed_logical_sms',[])) for r in record['kernels']]))


def check_mode(job, device, out):
    from .packs import load_pack
    from .probes import run_pack
    payload, sha = load_pack(job["pack"], job["public_keys"], job["max_pack_bytes"])
    result = run_pack(payload, device, out, emit, memory_mib=job["max_probe_memory_mib"], max_repeats=job["max_probe_repeats"])
    result["pack_sha256"] = sha
    save_json(out / "diagnosis.json", result)
    emit({"event": "diagnosis", "status": result["status"]})


def main():
    job = load_json(sys.argv[1])
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    device = job["device"]
    try:
        mode = job["mode"]
        if job.get("backend") in ("jax", "mlx"):
            # The JAX backend never imports PyTorch; JAX picks its own platform.
            import os
            if job.get("x64"):
                os.environ["JAX_ENABLE_X64"] = "1"
            if job.get("backend") == "jax" and job.get("platform") == "cpu":
                os.environ["JAX_PLATFORMS"] = "cpu"  # Never initialise (and so occupy) a TPU or GPU for a CPU run
            if job.get("backend") == "jax" and job.get("platform") in ("gpu", "default"):
                # JAX preallocates 75% of GPU memory by default; allocate on demand
                # instead, so the memory record means what the checks use and other work on the card is not displaced.
                # A value the user set is kept; the report records the value in force.
                os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            if mode == "probes":
                jax_probes_mode(job, out)
            elif mode == "ops":
                ops_mode(job, out)
            elif mode == "soak":
                from .random_probes import run_soak
                result = run_soak(job, device, out, emit)
                emit({"event": "soak_done", "status": result["status"]})
            else:
                raise ValueError("The JAX and MLX backends support probes, ops and soak only")
            return 0
        import torch
        if device.startswith("cuda"):
            torch.cuda.set_device(device)  # Process-visible ordinal; never SMI physical ordinal.
        elif device not in ("cpu", "mps"):
            # A passthrough PyTorch device (TorchTPU's 'tpu', 'npu:0', ...): the parent only parsed the name; the
            # worker is the one process that uses it
            from .backends import check_torch_device, torch_device_kind
            if torch_device_kind(device) != "passthrough":
                raise ValueError(f"Invalid worker device {device!r}")
            check_torch_device(device, use=True)
        torch.set_num_threads(job.get("threads", 4))
        if mode == "ops":
            ops_mode(job, out)
        elif mode == "probes":
            probes_mode(job, device, out)
        elif mode == "native":
            native_mode(job, device, out)
        elif mode == "check":
            check_mode(job, device, out)
        elif mode == "soak":
            from .random_probes import run_soak
            result = run_soak(job, device, out, emit)
            emit({"event": "soak_done", "status": result["status"]})
        elif mode == "consistency":
            from .consistency import run_workload
            result = run_workload(job, device, out, emit)
            emit({"event": "consistency_done", "status": result["status"]})
        elif mode == 'deep':
            from .deep_cases import run_compiled_worker
            result = run_compiled_worker(job, device, out, emit)
            save_json(out / 'diagnosis.json', result)
            emit({'event':'diagnosis', 'status':result['status']})
        else:
            raise ValueError("Unknown worker mode")
        return 0
    except Exception as e:
        import os as _os, traceback as _tb  # Where it failed (file names only, no paths), for diagnosis
        where = [f"{_os.path.basename(f.filename)}:{f.lineno} in {f.name}" for f in _tb.extract_tb(e.__traceback__)[-4:]]
        save_json(out / "worker_error.json", {"error_type": type(e).__name__, "status": "INCOMPLETE", "message": str(e)[:300],
                                              "where": where})
        emit({"event": "fatal", "error_type": type(e).__name__})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

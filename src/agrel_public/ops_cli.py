# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""`aritheia ops`: operator checks on the PyTorch or JAX backend. No upload, no network."""
from __future__ import annotations

import os
import secrets
import uuid
from pathlib import Path

from .common import load_json, save_json

# `aritheia run` runs its ops steps in this process and shows the warning for what was observed but not judged once,
# for all steps together (run_profiles.display_run); each step then leaves it out of its own output
DEFER_WARNING = False

VERDICT_WORDS = {"SUSPECT_REFERENCE": "SUSPECT REFERENCE", "USER_CONFIRMED_REFERENCE_LIMITATION": "user-confirmed reference limitation", "KNOWN_SOFTWARE_STACK_ISSUE": "known software-stack issue", "BOUND_EXCEEDED": "outside the derived bound", "SELF_CONSISTENCY_DIFFERENCE": "self-consistency difference", "PASS": "pass", "RESULT_ERROR": "RESULT ERROR", "PRECISION_SETTING_DIFFERENCE": "precision-setting difference",
                 "NOT_APPLICABLE": "not applicable", "RUNTIME_ERROR": "runtime error", "SKIPPED_BUDGET": "skipped (budget)",
                 "INVALID_SHAPE": "invalid shape", "PRECONDITION_NOT_MET": "precondition not met"}


def _say(text):
    print(text, flush=True)


def list_ops():
    from .ops_runner import suite_catalog
    for op in suite_catalog("all"):
        torch = "yes" if op.torch else "n/a"
        jax = "yes" if op.jax else "n/a"
        layer = f" layer ({op.layer})" if getattr(op, "layer", None) else ""
        _say(f"{op.name:32s} {op.category:10s}{layer} torch:{torch:4s} jax:{jax:4s}")
    return 0


def command(args) -> int:
    from . import __version__
    from .edition import banner as edition_banner
    from .capabilities import build_id, execution_stack, timestamp
    from .config import Config
    from .ops_runner import STATEMENT_ROUNDING, STATEMENT_SWEEP, suite_catalog, totals
    from .processes import run_worker
    if args.list:
        return list_ops()
    config = Config.read(args.config)
    from . import operators as U  # User operators, checked here first (a rejected operator stops the command)
    plugins = []
    for path in getattr(args, "plugin", None) or []:
        p_ = Path(path).expanduser().resolve()
        if not p_.is_file():
            raise ValueError(f"--plugin: no such file: {Path(path).name}")
        try:
            added = U.load_plugin(p_)
        except U.OperatorRejected as exc:
            raise ValueError(f"--plugin {p_.name}: operator rejected: {exc}") from None
        U.LOADED.add(str(p_))
        plugins.append(str(p_))
        _say(f"Plugin {p_.name} (sha256 {U.SOURCES[-1]['sha256'][:16]}…): " + (", ".join(added) or "no operator registered")
             + ". Plugins are your own code and run with your permissions; their results stay on this machine.")
        for name in added:
            sc = U.REGISTRY[name].self_check
            _say(f"  {name}: " + (sc["detail"] if sc["done"] else "reference not self-checked: " + sc["detail"]))
    names = {op.name for op in suite_catalog(args.suite)} | set(U.REGISTRY)
    selected = None if args.ops == "all" else (["user"] if args.ops == "user" else [x.strip() for x in args.ops.split(",") if x.strip()])
    if selected == ["user"]:
        selected = sorted(U.REGISTRY) or None
        if selected is None:
            raise ValueError("--ops user needs --plugin with at least one registered operator")
    if selected and not set(selected) <= names:
        raise ValueError("Unknown operators: " + ", ".join(sorted(set(selected) - names)) + ". Use --list.")
    cats = None if not args.category else [x.strip() for x in args.category.split(",")]
    if cats and not set(cats) <= {"exact", "special", "precision", "sparse", "rounding", "linalg"}:
        raise ValueError("--category must be a subset of exact,special,precision,sparse,rounding,linalg")
    jax = args.backend in ("jax", "mlx")  # Accelerator backends (JAX, MLX) share this path
    if args.device is None:
        if args.backend == "jax":
            raise ValueError("With --backend jax, give --device: cpu, gpu, tpu or default (there is no implicit JAX platform)")
        if args.backend == "mlx":
            raise ValueError("With --backend mlx, give --device: gpu (the Apple GPU) or cpu (MLX's CPU device)")
        args.device = "cpu"
    platform_warning = None
    if args.backend == "mlx":
        from .cli import mlx_platform_warning, require_mlx
        require_mlx()
        if args.device not in ("gpu", "cpu"):
            raise ValueError("With --backend mlx, --device is the MLX device: gpu or cpu")
        platform_warning = mlx_platform_warning(args.device)
        if platform_warning:
            _say(platform_warning)
    elif jax:
        from .cli import jax_platform_warning, require_jax
        require_jax()
        platform_warning = jax_platform_warning(args.device)
        if platform_warning:
            _say(platform_warning)
        if args.device not in ("cpu", "gpu", "tpu", "default"):
            raise ValueError("With --backend jax, --device is the JAX platform: cpu, gpu, tpu or default")
        if args.device in ("gpu", "default") and getattr(args, "ops", "all") == "all":
            # every case compiles (XLA); say so before the run instead of leaving the user to wonder
            _say("Expected time: the default JAX operator suite compiles every case with XLA, which can take more than "
                 "half an hour on a GPU. --ops or --max-cases shortens it.")
    elif not (args.device in ("cpu", "mps") or args.device.startswith("cuda")):  # Any other PyTorch device name
        from .backends import check_torch_device, PASSTHROUGH_NOTE
        args.device = check_torch_device(args.device)
        platform_warning = "Note: " + PASSTHROUGH_NOTE + "."
        _say(platform_warning)
    if not 1 <= args.repeats <= 32 or not (args.max_cases is None or 1 <= args.max_cases <= 100000) or args.budget < 1:
        raise ValueError("Invalid --repeats, --max-cases or --budget")
    seed = args.seed if args.seed is not None else secrets.randbelow(2 ** 31)
    card = None
    if not jax and args.device.startswith("cuda"):  # The GPU's public card and pseudonym source for a data contribution
        from .cli import one_target
        card = one_target(args.device)[3]
    import sys
    from .cli import yes
    from .contribution import data_consent
    contribute_ok = data_consent(args, config, interactive=sys.stdin.isatty(), ask=yes, say=_say, software_stack=card is None)
    out = args.out or Path("runs") / ("ops-" + uuid.uuid4().hex[:10])
    if out.exists():
        raise FileExistsError("Output directory already exists; refusing overwrite: " + str(out))
    out.mkdir(mode=0o700, parents=True)
    software_stack = jax or not args.device.startswith("cuda")
    from .report_schema import VERSIONS
    report = {"schema": "aritheia.ops.v1", "schema_version": VERSIONS["aritheia.ops.v1"],
              "kind": "software_stack" if software_stack else "gpu", "client_version": __version__,
              "run_id": uuid.uuid4().hex, "started_at": timestamp(), "environment": execution_stack(), "build_id": build_id(),
              "backend": args.backend, "device": args.device, "shape_mode": args.mode, "level": args.level, "seed": seed,
              "budget": args.budget, "repeats": args.repeats, "statements": {"systematic": STATEMENT_SWEEP, "rounding": STATEMENT_ROUNDING},
              "suite": args.suite,
              "platform_warning": platform_warning,
              "card": ({"model": card.model, "memory_mib": card.memory_mib, "compute_capability": card.compute_capability}
                       if card is not None else None),  # Public card fields, for `research prepare`
              "label": ("Software-stack check, not an NVIDIA hardware result. " if software_stack else "") +
                       "Operator checks apply to the listed operators, shapes, dtypes and software versions only."}
    from .capabilities import architecture_note
    arch = architecture_note(card.compute_capability) if card is not None else None
    if arch:  # A fact line, no change to verdicts
        report["architecture_note"] = arch
    _say(f"{edition_banner(__version__)} · operator checks on {args.backend} {args.device} · {args.mode}"
         + (f" (level {args.level})" if args.mode == "sweep" else f" (seed {seed}, {args.count} cases per operator)")
         + (" · software-stack check, not an NVIDIA hardware result" if software_stack else ""))
    if arch:
        _say("Note: " + arch)
    base = {"mode": "ops", "backend": args.backend, "device": "cpu" if jax else args.device, "platform": args.device if jax else None,
            "ops": selected or "all", "categories": cats, "suite": args.suite, "shape_mode": args.mode, "level": args.level, "seed": seed,
            "random_count": args.count, "budget": args.budget, "max_cases_per_op": args.max_cases, "repeats": args.repeats,
            "shrink": not args.no_shrink, "threads": max(1, min(8, os.cpu_count() or 4)), "plugins": plugins,
            "throughput": getattr(args, "throughput", "off"),
            **({"platform_probe": False} if getattr(args, "no_platform_probe", False) else {})}
    passes = ([("main", {"x64": False, "skip_requires": ["x64"]}), ("x64", {"x64": True, "only_requires": ["x64"]})]
              if args.backend == "jax" else [("main", {})])
    counts = {"n": 0}

    def event(e):
        if e.get("event") == "ops_case":
            counts["n"] += 1
            if e["verdict"] in ("RESULT_ERROR", "RUNTIME_ERROR", "PRECISION_SETTING_DIFFERENCE", "KNOWN_SOFTWARE_STACK_ISSUE"):
                # Cases that are not judged (precondition not met) are summed up in one note at the end
                _say(f"  {e['op']} [{e['mode']}] {VERDICT_WORDS[e['verdict']]}"
                     + (f" on {e['path']}" if e.get("path") else "") + f": {e['params']}"
                     + (f" -- {e['detail'][:200]}" if e.get("detail") else ""))
            elif counts["n"] % 400 == 0:
                _say(f"  {counts['n']} checks done (latest: {e['op']})")

    merged = {"ops": {}, "failures": [], "backend": {}, "passes": []}
    for name, extra in passes:
        directory = out / f"pass-{name}"
        code = None
        try:
            code = run_worker({**base, **extra, "out": str(directory.resolve())}, event, timeout=config.worker_timeout * 40)
        finally:
            from .cli import worker_error_text
            werr = worker_error_text(directory)  # The worker's reason, always shown
            if werr:
                _say(f"  ops worker ({name} pass) failed: {werr}")
            path = directory / "ops.json"
            if path.is_file():
                part = load_json(path)
                merged["ops"].update(part["ops"])
                merged["generator"] = merged.get("generator") or part.get("generator")
                if part.get("throughput") and name == "main":
                    merged["throughput"] = part["throughput"]
                if part.get("user_ops"):
                    merged.setdefault("user_ops", {}).update(part["user_ops"])
                    merged.setdefault("user_failures", []).extend(part.get("user_failures") or [])
                    merged["plugins"] = part.get("plugins") or merged.get("plugins") or []
                    merged["user_statement"] = part.get("user_statement")
                merged.setdefault("platform", [])
                merged["platform"] += [dict(r, x64_pass=name == "x64") for r in part.get("platform", []) if name == "main"]
                if name == "main" and part.get("arithmetic_precheck"):
                    merged["arithmetic_precheck"] = part["arithmetic_precheck"]
                merged["failures"] += [dict(f, evidence_pass=name) for f in part["failures"]]
                pa = part.get("attribution") or {}
                if pa.get("all_classes") is not None:
                    ma = merged.setdefault("attribution", {"cases": [], "all_classes": [], "all_paths": [], "attributed": 0,
                                                           "inherited": 0})
                    ma["cases"] += pa.get("cases", [])
                    ma["all_classes"] += pa["all_classes"]
                    ma["all_paths"] += pa.get("all_paths") or [None] * len(pa["all_classes"])
                    ma["attributed"] += pa.get("attributed", 0)
                    ma["inherited"] += pa.get("inherited", 0)
                    ma["limits"], ma["other_device"] = pa.get("limits"), pa.get("other_device")
                for k_id, g in (part.get("known_issues") or {}).items():
                    have = merged.setdefault("known_issues", {}).get(k_id)
                    if have:
                        have["count"] += g["count"]
                    else:
                        merged["known_issues"][k_id] = dict(g)
                entry = {"name": name, "x64": extra.get("x64"), "backend": part["backend"], "status": part["status"],
                         "seconds": part.get("seconds")}
                if werr:
                    entry["worker_error"] = werr
                if code not in (None, 0):
                    log = directory / "worker_stderr.log"
                    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:] if log.is_file() else []
                    entry.update(status="INCOMPLETE", reason=f"OPS_WORKER_EXIT_{code}", worker_error=werr or " | ".join(tail)[:400])
                    if not werr:
                        _say(f"  ops worker ({name} pass) stopped with exit code {code}: {entry['worker_error']}")
                merged["passes"].append(entry)
                merged["backend"] = merged["backend"] or part["backend"]
            else:
                merged["passes"].append({"name": name, "status": "INCOMPLETE", "reason": "OPS_WORKER_FAILED",
                                         **({"worker_error": werr} if werr else {})})
    t = totals({"ops": merged["ops"]})
    from .ops_runner import overall_status
    from . import platform_probe
    merged["attention"] = [{"path": r["path"], "mode": r.get("mode"), "reasons": r["attention"]}
                           for r in platform_probe.attention_rows(merged.get("platform") or [])]
    final = ("NO_ANOMALY_OBSERVED", "NUMERICAL_ANOMALY_DETECTED", "NEEDS_ATTENTION", "KNOWN_SOFTWARE_STACK_ISSUE")
    for p in merged["passes"]:  # A pass that never finished (worker crashed: ops.json still RUNNING) is incomplete
        if p.get("status") not in final:
            p.setdefault("reason", "OPS_WORKER_DID_NOT_FINISH")
            p["status"] = "INCOMPLETE"
    # Platform rows below the declared precision (the main pass measures the platform; its ops.json already counted
    # the registered ones in known_issues)
    known_rows = sum(1 for r in merged.get("platform") or [] if r.get("known_issue"))
    merged["precision_below_declared"] = [{"path": r["path"], "mode": r.get("mode"), "texts": r["precision_below_declared"],
                                           "entry": (r.get("known_issue") or {}).get("entry")}
                                          for r in merged.get("platform") or [] if r.get("precision_below_declared")]
    status = overall_status(t["all"], merged["attention"], any(p.get("status") == "INCOMPLETE" for p in merged["passes"]),
                            known_rows=known_rows)
    if merged.get("user_ops"):  # The user operators' own totals and conclusion; one combined status
        from .ops_runner import worst_status
        ut = {}
        for e in merged["user_ops"].values():
            for counts_ in e["by_mode"].values():
                for v, c in counts_.items():
                    ut[v] = ut.get(v, 0) + c
        merged["user_totals"] = ut
        merged["builtin_status"] = status
        merged["user_status"] = overall_status(ut, [])
        status = worst_status(status, merged["user_status"])
    report.update(result={**merged, "totals": t, "status": status}, finished_at=timestamp())
    if (merged.get("attribution") or {}).get("all_classes"):  # Three counts kept apart on the first line
        from .attribution import headline, CLASSES, run_evidence, device_counts
        ma = merged["attribution"]
        ma["classes"] = {c: ma["all_classes"].count(c) for c in CLASSES if c in ma["all_classes"]}
        ev = run_evidence(ma["all_classes"], ma.get("all_paths"))  # Device-level conclusion
        ma["device_level"] = {**device_counts(ma["all_classes"], ma.get("all_paths"), ev), "run_evidence": ev}
        report["result"]["headline"] = headline(ma["all_classes"], incomplete=status == "INCOMPLETE", paths=ma.get("all_paths"),
                                                evidence=ev)
    if merged["precision_below_declared"]:
        from .known_issues import precision_headline
        report["result"]["headline"] = precision_headline(merged["precision_below_declared"]) + (
            " " + report["result"]["headline"] if report["result"].get("headline") else "")
    save_json(out / "report.json", report)
    from .html_report import render_ops
    render_ops(report, out / "report.html")
    display(report)
    _say(f"Local results saved to {out}. Replay a saved failure offline with: aritheia replay <failure folder>")
    if contribute_ok and card is not None:  # Data contribution (CUDA only)
        from .contribution import contribute, failure_records, ops_record
        from .telemetry import device_hash
        try:
            pseudonym = device_hash(card._identity)
            failures = [dict(f, run_seed=seed, seed_source="random" if args.mode == "random" else "sweep",
                             generator=report["result"].get("generator"))
                        for e in report["result"]["ops"].values() for f in e.get("failures", [])
                        if f.get("verdict") == "RESULT_ERROR"][:8]
            fails = failure_records("ops", failures, card, pseudonym, __version__, report.get("environment"))
            contribute(out, config, [ops_record(report, card, pseudonym)], fails, args=args,
                       interactive=sys.stdin.isatty(), ask=yes, say=_say)
        except ValueError as exc:
            _say(f"Data contribution not prepared: {exc}")
    from .cli import status_exit_code
    return status_exit_code(status)


def narrow_shapes(row):
    """The shapes whose measured width is below the widest one, e.g. 'accumulation 12 bits on K256 N4 (128x256x4),
    24 elsewhere'; '' when every shape agrees."""
    from .platform_probe import meaningful_spread, needed_bits
    parts = []
    for name, key, what in (("multiplies", "operand_bits_by_shape", "multiply"), ("accumulation", "accumulation_by_shape", "accumulation")):
        rows = [r for r in row.get(key) or [] if r.get("bits") is not None]
        if meaningful_spread(rows, needed_bits(row.get("declared"), what)):  # Only spreads that cross the need
            top = max(r["bits"] for r in rows)
            low = [r for r in rows if r["bits"] < top]
            parts.append(f"{name} " + ", ".join(f"{r['bits']} bits on {r['shape']} ({r['dims']})" for r in low) + f", {top} elsewhere")
    return "; ".join(parts)


def precheck_lines(prechecks):
    """The terminal lines of the arithmetic pre-check, one verdict line per mode in every case."""
    out = []
    for m, pc in (prechecks or {}).items():
        v, basic = pc.get("verdict"), pc.get("basic_verdict", pc.get("verdict"))
        out.append(f"Arithmetic pre-check [{m}]: {v} (division and square root: {basic})")
        if v == "PLATFORM_OUTSIDE_MODEL" or basic == "PLATFORM_OUTSIDE_MODEL":
            which = ("ROUNDING AND LINEAR-ALGEBRA CHECKS" if basic == "PLATFORM_OUTSIDE_MODEL"
                     else "ROUNDING CHECKS (linear algebra is judged: division and square root are within the model)")
            out.append(f"{which} NOT JUDGED [{m}]: this platform's fp32 arithmetic is outside the model the "
                       f"bounds assume ({pc.get('why')}). Not an anomaly; the exact checks still apply.")
            if v == "NOT_CONCLUSIVE":
                out.append("  Some elementary functions deviate by more than platform rounding here; they are not judged "
                           "either, because the bounds also assume correctly rounded division and square root.")
        elif v == "NOT_CONCLUSIVE":
            out.append(f"  {pc.get('why')}")
    return out


def display(report):
    r = report["result"]
    _say("\n── Operator checks ──")
    if r.get("headline"):
        _say(r["headline"])
    if r.get("known_issues"):
        from .cli import display_known_issues
        display_known_issues(r["known_issues"], _say)
    if r.get("attribution"):
        from .cli import display_attribution
        display_attribution(r["attribution"], _say)
    if r.get("throughput"):
        from .cli import display_throughput
        display_throughput(r["throughput"], _say)
    b = r.get("backend") or {}
    _say("Backend: " + ", ".join(f"{k} {v}" for k, v in b.items() if k in ("backend", "device", "torch", "jax", "jaxlib", "libtpu",
                                                                           "xla_flags", "x64_enabled", "default_matmul_precision", "conv_policy")))
    if b.get("cublas") or b.get("cublas_package"):
        _say(f"Platform: compute capability {b.get('compute_capability')} · cuBLAS {b.get('cublas')}"
             + (f" (package {b['cublas_package']})" if b.get("cublas_package") else ""))
    if b.get("known_issue_hint"):
        _say(f"KNOWN ISSUE ({b['known_issue_hint']['entry']}): {b['known_issue_hint']['text']}")
    plat = r.get("platform") or []
    if plat:
        _say("Measured platform behaviour (reported apart from result errors):")
        for row in plat:
            if "error" in row:
                _say(f"  {row.get('path')}: could not measure ({row['error']})")
                continue
            if "classification" in row:
                _say(f"  {row['path']}: {row['classification']} {row.get('kernels', [])[:3]}")
                continue
            alg = row.get("algorithm")
            alg_text = "" if not alg else (" · algorithm consistent with multiply-then-add" if alg["consistent_with_naive"]
                                           else " · differences recorded, not judged" if alg.get("verdict") == "NON_NAIVE_ALGORITHM"
                                           else " · " + alg.get("note", "") if alg.get("verdict") == "REDUCED_OPERAND_PRECISION"
                                           else " · NEEDS ATTENTION: " + (alg.get("reason") or ""))
            acc_text = row.get('accumulation') or 'n/a'
            off = row.get("accumulation_bits_reduced_reduction_off")
            if off is not None and row.get("accumulation_bits") is not None and off > row["accumulation_bits"]:
                acc_text += (f" with PyTorch's default allow_{row['declared']}_reduced_precision_reduction=True, >= {off} bits with it "
                             "off (precision setting)")
            narrow = narrow_shapes(row)
            if narrow:  # The main line says which shapes differ, not only the narrowest value
                acc_text += f" · SHAPE-DEPENDENT: {narrow}"
            _say(f"  {row['path']:36s} [{row['mode']}] declared {row['declared']} · multiplies {row['multiply_format']} · "
                 f"accumulation {acc_text}{alg_text}")
            if "declared precision" not in row["conclusion"] or row.get("shape_dependent"):
                _say(f"      {row['conclusion']}")
            for reason in row.get("attention") or []:
                _say(f"      needs attention: {reason}")
    if r.get("attention"):
        from .platform_probe import attention_text
        _say("NEEDS ATTENTION (counted as an anomaly, exit code 1): " + attention_text(r.get("backend") or {}))
    for line in precheck_lines(r.get("arithmetic_precheck")):  # one line in every case
        _say(line)
    for group in ("systematic", "rounding", "linalg"):
        counts = r["totals"].get(group)
        if counts or group not in ("rounding", "linalg"):
            _say(f"{group.capitalize():11s} " + " · ".join(f"{VERDICT_WORDS.get(k, k)} {v:,}" for k, v in sorted((counts or {}).items())))
    if not DEFER_WARNING:  # One warning for what was observed but not judged; `aritheia run` shows it once for all steps
        from .ops_runner import not_judged_warning
        for line in not_judged_warning([r]):
            _say(line)
    if r.get("user_ops"):  # User operators, apart from the built-in ones
        _say(f"User operators ({len(r['user_ops'])}; plugins: " + ", ".join(f"{p['file']} sha256 {p['sha256'][:12]}…" for p in r.get("plugins") or [])
             + f"): {r.get('user_status')} (built-in operators: {r.get('builtin_status')})")
        for n, e in r["user_ops"].items():
            counts_ = {}
            for c in e["by_mode"].values():
                for v, k in c.items():
                    counts_[v] = counts_.get(v, 0) + k
            sc = e.get("self_check") or {}
            _say(f"  {n}: " + " · ".join(f"{VERDICT_WORDS.get(k, k)} {v:,}" for k, v in sorted(counts_.items()))
                 + ("" if sc.get("done") else " · reference not self-checked"))
            ep = e.get("exact_precondition") or {}
            if ep:
                _say("    exact precondition: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(ep.items()))
                     + (" (not verified: the case declares no requirements; run as before)" if ep.get("not_verified") else ""))
            bs = e.get("bound_sources") or {}
            if bs.get("user"):
                _say(f"    bounds: {bs['user']} case(s) against bounds declared by the user (satisfied or violated the "
                     "user's bound; not a bound derived by this tool)" + (f", {bs['derived']} derived by bound_case" if bs.get("derived") else ""))
            for ax, rg in (e.get("axis_ranges") or {}).items():  # What each dimension really covered
                lo, hi = rg["declared"]
                got = rg.get("tested")
                _say(f"    {ax}: tested {got[0]}..{got[1]} of the declared {lo}..{hi}" if got else
                     f"    {ax}: no case ran (declared {lo}..{hi})")
            for ax in e.get("axes_short_of_declared") or []:
                rg = e["axis_ranges"][ax]
                _say(f"    {ax} did not reach its declared range {rg['declared'][0]}..{rg['declared'][1]}"
                     + (f" (tested {rg['tested'][0]}..{rg['tested'][1]})" if rg.get("tested") else "")
                     + ": a case limit, the work budget, the shape rule or not-applicable cases left the rest out")
            if (e.get("case_limit") or {}).get("shape_points_not_run"):
                cl = e["case_limit"]
                _say(f"    case limit {cl['limit']}: {cl['shape_points_not_run']} more shape point(s) of the plan were not run "
                     "(skipped (budget)); --max-cases raises the limit")
            if e.get("shape_range_hint"):  # A hint only
                _say(f"    hint: {e['shape_range_hint']['text']}")
        for f in (r.get("user_failures") or [])[:5]:
            _say(f"    {f['op']} [{f['mode']}] {f['verdict']}: {f['params']} -- {str(f.get('detail'))[:200]}")
        _say(r.get("user_statement") or "")
    lowp = (r["ops"].get("matmul_lowp") or {})  # Low-precision cases per path and per variant
    for path, counts in sorted((lowp.get("by_path") or {}).items()):
        _say(f"  matmul_lowp {path:14s} " + " · ".join(f"{VERDICT_WORDS.get(k, k)} {v:,}" for k, v in sorted(counts.items())))
    for var, counts in sorted((lowp.get("by_variant") or {}).items()):
        if "/" in var:
            _say(f"    {var:44s} " + " · ".join(f"{VERDICT_WORDS.get(k, k)} {v:,}" for k, v in sorted(counts.items())))
    rounding = {n: e for n, e in r["ops"].items() if e.get("category") in ("rounding", "linalg")}
    if rounding:
        _say("Rounding and linear-algebra checks by layer (largest error / bound ratio over all cases; must be <= 1):")
        for n, e in rounding.items():
            res = {}
            for c in e["by_mode"].values():
                for k, v in c.items():
                    res[k] = res.get(k, 0) + v
            ratio = max((x["ratio"] for x in (e.get("max_ratio") or {}).values()), default=None)
            _say(f"  ({e.get('layer')}) {n:24s} " + " · ".join(f"{VERDICT_WORDS.get(k, k)} {v}" for k, v in sorted(res.items())) +
                 (f" · max error/bound {ratio:.3g}" if ratio is not None else ""))
            for why, cnt in sorted((e.get("na_reasons") or {}).items(), key=lambda kv: -kv[1])[:4]:
                _say(f"        not judged/applicable {cnt}x: {why}")
    for name, e in r["ops"].items():
        bad = {m: {k: v for k, v in c.items() if k in ("RESULT_ERROR", "PRECISION_SETTING_DIFFERENCE", "RUNTIME_ERROR", "SELF_CONSISTENCY_DIFFERENCE", "BOUND_EXCEEDED")} for m, c in e["by_mode"].items()}
        bad = {m: c for m, c in bad.items() if c}
        if bad:
            _say(f"  {name} ({e['category']}): " + "; ".join(f"{m}: " + ", ".join(f"{VERDICT_WORDS[k]} {v}" for k, v in c.items()) for m, c in bad.items()))
            for f in e["failures"][:5]:  # Every listed failure with its parameters, path and deviation summary
                _say(f"      {VERDICT_WORDS.get(f.get('verdict'), f.get('verdict'))} [{f['mode']}]"
                     + (f" path {f['path_key']}" if f.get("path_key") else "") + f" {f.get('params')}: {str(f.get('detail'))[:240]}")
            if len(e["failures"]) > 5:
                _say(f"      ... {len(e['failures']) - 5} more in report.json")
                if f.get("minimal_params"):
                    _say(f"      minimal failing shape [{f['mode']}]: {f['minimal_params']}")
                if f.get("precision_setting"):
                    _say(f"      precision setting: {f['precision_setting']} ({f['detail']})")
            for m, a in (e.get("attribution") or {}).items():
                _say(f"      [{m}] fails when: {a['condition']}" + ("" if a.get("exact_separation") else
                                                                    f" (also matches {a['passing_cases_also_matching']} passing cases)"))
    crossed = {n: e["paths"] for n, e in r["ops"].items() if e.get("paths")}
    if crossed:
        _say("Precision paths per multiply-add operator (every shape case runs on each listed path; a path that is not "
             "listed as run, such as a tensor-core path on a backend without it, was not checked):")
        for n, pth in crossed.items():
            _say(f"  {n}: ran on " + (", ".join(pth["run"]) or "no path") +
                 (("; not run: " + ", ".join(f"{k} ({v})" for k, v in pth["not_run"].items())) if pth["not_run"] else ""))
    na = {n: e["not_applicable"] for n, e in r["ops"].items() if e.get("not_applicable")}
    if na:
        _say(f"  Not applicable on this backend ({len(na)} operators or parameter sets): " + ", ".join(sorted(na)))
    if rounding:
        if r["totals"].get("rounding", {}).get("BOUND_EXCEEDED") or r["totals"]["all"].get("BOUND_EXCEEDED"):
            from .ops_runner import BOUND_TEXT
            _say("BOUND NOT CONFIRMED (exit code 2): " + BOUND_TEXT + ". Look at the error/bound ratios above before drawing a "
                 "conclusion; this is the first-run check of the bound model on this platform.")
        _say(report["statements"].get("rounding", ""))
    _say(report["statements"]["systematic"])
    _say(report["label"])
    if report.get("platform_warning"):
        _say(report["platform_warning"])

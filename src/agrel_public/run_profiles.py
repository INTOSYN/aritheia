# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""`aritheia run --profile quick|standard|full`: one entry point that runs the existing commands in sequence.

No new checking logic: each step is an existing command (check or stack-check, soak, ops) with its own folder and report.
A failing step does not stop the following ones. The combined result is the most severe one: an anomaly (exit code 1)
over incomplete (2) over only known software-stack issues (3) over no anomaly observed (0). consistency (same-model comparison) stays
separate commands.

  quick     check (or stack-check without an NVIDIA GPU), then a 1-minute soak over every precision path the device
            supports, INT8, FP8 and FP4 included. For checking cards one by one on receipt.
  standard  check, a 5-minute soak (it contains the quick soak) and the default ops suite.
  full      standard plus the rounding and linear-algebra suites, and a longer soak (default 40 minutes, --soak-duration).

What a pass means, for every profile: no anomaly was observed on these paths and shapes in this time. A fault that shows
up in a small fraction of rounds needs a longer run to be met (docs/PROFILES.md gives the probabilities).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

SCHEMA = "aritheia.run.v1"
ALL_PATHS = "bf16,fp16,fp32,tf32,fp64,int8,fp8_e4m3,fp8_e4m3_fast,fp4_e2m1"
SOAK = {"quick": "60s", "standard": "5m", "full": "40m"}
STATUS = {0: "NO_ANOMALY_OBSERVED", 1: "NUMERICAL_ANOMALY_DETECTED", 2: "INCOMPLETE", 3: "KNOWN_SOFTWARE_STACK_ISSUE"}
SEVERITY = {0: 0, 3: 1, 2: 2, 1: 3}  # 1 > 2 > 3 > 0
# The quick profile's time budget, on every device type: check or stack-check runs every probe and every
# precision path with the first reference seed, then as many further seeds as fit (--seed-budget).
COVERAGE_SHARE_S = 60  # the contraction-coverage operator's time share at the quick level (ops_catalog uses it)
QUICK_BUDGET_S = 225
QUICK_SOAK_S = 60
QUICK_MARGIN_S = 30  # process start-up, memory round trip and native probes (CUDA), report writing
QUICK_COVERAGE_S = COVERAGE_SHARE_S  # the contraction-coverage step
REFERENCE_ITERATIONS = 8


def quick_seed_budget():
    """Seconds for the matrix probes in quick: the profile budget minus the soak and a fixed margin. The worker runs
    every probe and path with the first seed, then as many further seeds as the measured time allows (adaptive to the
    device's speed, not a table by model); the native probes always run."""
    return QUICK_BUDGET_S - QUICK_SOAK_S - QUICK_MARGIN_S - QUICK_COVERAGE_S


def combine(worst, code):
    """The more severe of two exit codes; any code other than 0, 1, 3 counts as incomplete (2)."""
    code = code if code in SEVERITY else 2
    return code if SEVERITY[code] > SEVERITY[worst] else worst
# Expected times in the plan: estimates from each step's own budget and fixed durations, the same on every device, on
# the long side. They are shown only and never change what runs, a verdict or the exit code.
# precision measurements before a soak's random probes on an idle device (quick measures a subset of the calibration
# shapes); longer on a busy one
SOAK_MEASUREMENTS_S = {"quick": 25, "standard": 150, "full": 150}
SOAK_SWEEP_S = {"quick": 15, "standard": 60, "full": 60}  # a typical throughput sweep after them
SOAK_SWEEP_LIMIT_S = {"quick": 40, "standard": 240, "full": 240}  # the sweep's own time limit


def _estimate(profile, device, name):
    """(seconds, what the estimate rests on) for one step other than soak."""
    gpu = device.startswith("cuda")
    if name in ("check", "stack-check"):
        if profile == "quick":
            return quick_seed_budget() + 10, (f"estimate: further seeds stop after {quick_seed_budget()} s"
                                              + ("; the memory round trip and native probes add a few seconds" if gpu else ""))
        return (300, "estimate: all 8 seeds of every probe, typically 1 to 5 minutes") if gpu else \
            (480, "estimate: all 8 seeds of every probe, typically 1 to 8 minutes")
    if name == "coverage":
        return COVERAGE_SHARE_S + 2, f"estimate: a {COVERAGE_SHARE_S} s time share, which the last case can exceed a little"
    if name == "ops":
        return 360, "estimate: the default operator suite, typically 3 to 6 minutes, of which the contraction coverage takes a 3-minute share"
    if name in ("ops-rounding", "ops-linalg"):
        return 60, "estimate: typically under a minute"
    raise ValueError(name)


def soak_seconds(profile, device, duration_s):
    """(seconds, what the estimate rests on) for a soak step: the random probes run for exactly the duration; the
    precision measurements before them and the throughput sweep after them come on top."""
    sweep, limit = SOAK_SWEEP_S.get(profile, 60), SOAK_SWEEP_LIMIT_S.get(profile, 240)
    meas = SOAK_MEASUREMENTS_S.get(profile, SOAK_MEASUREMENTS_S["standard"])
    return (duration_s + meas + sweep,
            f"estimate: {duration_s:.0f} s of random probes, plus about {meas} s of precision measurements "
            f"before them, longer on a busy card, and about {sweep} s of throughput sweep after them, at most {limit} s")


def _typical_minutes(profile, device):
    """Estimated minutes for a profile."""
    total = 0.0
    for name, argv in steps(profile, device):
        total += (soak_seconds(profile, device, _duration_s(SOAK[profile]))[0] if name == "soak"
                  else _estimate(profile, device, name)[0])
    return total / 60


def run_description():
    """The short `aritheia run --help` text, with estimated times."""
    def times(profile):
        parts = []
        for label, device in (("an NVIDIA GPU", "cuda:0"), ("other devices", "cpu")):
            parts.append(f"about {_typical_minutes(profile, device):.0f} min on {label}")
        return "estimated " + "; ".join(parts)
    return (f"Runs the checks in turn and combines their results; each step keeps its own report.\n\n"
            f"  quick      the exact probes, a 1-minute soak and the contraction-coverage probe;\n"
            f"             budget about {-(-QUICK_BUDGET_S // 60)} minutes on every device\n"
            f"  standard   the exact probes, a 5-minute soak and the default operator checks;\n"
            f"             {times('standard')}\n"
            f"  full       standard, plus the rounding and linear-algebra suites and a 40-minute soak;\n"
            f"             {times('full')}\n\n"
            "On an NVIDIA GPU the exact probes are `check`; on other devices `stack-check`.\n"
            "Exit code: 0 no anomaly observed, 1 anomaly or needs attention, 2 incomplete, 3 only known software-stack "
            "issues.\n"
            "A pass holds only for the paths, shapes and time covered. Details: docs/PROFILES.md")


MEANING = ("A pass means that no anomaly was observed on the listed paths and shapes during this run. It is not a statement "
           "that the device is fault-free: a fault that appears in a small fraction of rounds needs a longer run to be met "
           "(see docs/PROFILES.md for the chance of meeting a fault of a given rate in N rounds).")


def steps(profile, device, soak_duration=None):
    """[(name, argv)] for this profile and device (argv without --out and network flags)."""
    gpu = device.startswith("cuda")
    first = ("check", ["check", "--device", device]) if gpu else ("stack-check", ["stack-check", "--device", device])
    if profile == "quick":  # On every device, an adaptive number of seeds within the budget
        first = (first[0], first[1] + ["--seed-budget", str(quick_seed_budget())])
    soak = ("soak", ["soak", "--device", device, "--duration", soak_duration or SOAK[profile], "--precisions", ALL_PATHS,
                     "--throughput", "large" if profile == "quick" else "all"]  # Observed throughput, recorded only
            + (["--level", "quick"] if profile == "quick" else []))
    # The contraction-coverage probe (every contraction index on every matrix path, for its time share); standard and full
    # run it inside their default ops suite
    coverage = ("coverage", ["ops", "--device", device, "--ops", "matmul_coverage", "--level", "quick", "--no-platform-probe"])
    out = [first, soak] + ([coverage] if profile == "quick" else [])
    if profile in ("standard", "full"):
        out.append(("ops", ["ops", "--device", device]))
    if profile == "full":
        out.append(("ops-rounding", ["ops", "--device", device, "--suite", "rounding"]))
        out.append(("ops-linalg", ["ops", "--device", device, "--suite", "linalg"]))
    return out


def _kind(device):
    return "cuda" if device.startswith("cuda") else device


def _duration_s(text):
    from .random_probes import parse_duration
    return parse_duration(text)


def plan_text(profile, device, plan):
    """The plan printed at the start of a run: every step with an estimated time. Display only."""
    lines = [f"Profile {profile} on {device}: {len(plan)} steps"]
    try:
        total = 0.0
        for name, argv in plan:
            if name == "soak":
                sec, src = soak_seconds(profile, device, _duration_s(argv[argv.index("--duration") + 1]))
            else:
                sec, src = _estimate(profile, device, name)
            total += sec
            lines.append(f"  {name:14s} {('~%d s' % sec):>8}  ({src}): aritheia {' '.join(argv)}")
        lines.append(f"Expected time: about {total / 60:.1f} min (estimate)")
    except Exception:  # a display problem never stops the run
        lines = [f"Profile {profile} on {device}: {len(plan)} steps"]
        lines += [f"  {name:14s} aritheia {' '.join(argv)}" for name, argv in plan]
        lines.append("Expected time: not shown (the estimate could not be computed); the run continues.")
    scope = quick_scope(profile, device)
    if scope:
        lines.append(scope)
    return "\n".join(lines)


def quick_scope(profile, device):
    """What quick runs, on every device type, and its time budget."""
    if profile != "quick":
        return None
    return (f"Quick on {device}: the matrix probes run all 68 probes on every supported precision path with the first "
            f"reference seed, then as many further seeds as fit in {quick_seed_budget()} s (the number is reported; all "
            f"{REFERENCE_ITERATIONS} seeds run in standard and full)"
            + ("; the two native probes always run" if device.startswith("cuda") else "")
            + f"; time budget {QUICK_BUDGET_S} s for the whole profile.")


def _report_result(folder):
    path = Path(folder) / "report.json"
    try:
        r = json.loads(path.read_text()) if path.is_file() else {}
    except ValueError:
        return {}
    return r.get("result") if isinstance(r.get("result"), dict) else {}


def _report_status(folder):
    path = Path(folder) / "report.json"
    if not path.is_file():
        return None
    try:
        r = json.loads(path.read_text())
    except ValueError:
        return None
    res = r.get("result")
    if isinstance(res, dict) and res.get("status"):
        return res["status"]
    cards = r.get("cards") or []
    return cards[0].get("overall_status") if cards else None


HELP_LINE = ("Need help? Zip this output folder and open an issue at https://github.com/INTOSYN/aritheia/issues, or email "
             "it to contact@intosyn.com if it should stay private. The folder records the device model, software versions and "
             "the failing cases.")


def next_steps(report, out):
    """'what to do next' lines for the end of a run, from the counts already in run.json and the steps' reports
    (README "What to do next"; definitions in docs/REPORT_FORMAT.md). Text only: no new verdict."""
    lines = []
    c = report.get("attribution_counts") or {}
    hw = (c.get("hardware_type") or 0) + (c.get("consistent_with_confirmed_hardware") or 0)
    if hw:
        lines.append(f"{hw} result error(s) point to the hardware: the card computes wrong. Replace it, or return it to "
                     "the seller with the steps' reports as evidence. A hardware-level repair that masks the faulty execution "
                     "unit is in private beta and is not part of this release.")  # Only with hardware attribution
    chk = sum(st.get("check_failed_probes", 0) for st in report["steps"])
    native = any(st.get("check_native_anomaly") for st in report["steps"])
    if chk or native:
        # By the evidence. With a native-probe anomaly or hardware-type attribution in the same run, check agrees
        # with it; only when check's exact probes are the sole evidence is a same-model comparison suggested
        what = " and ".join(x for x, on in (("the exact probes of check", chk), ("the native probes", native)) if on)
        what = what[0].upper() + what[1:]
        if hw:
            lines.append(f"{what} also found anomalies on this card, consistent with the hardware conclusion above.")
        elif native:
            lines.append(f"{what} found anomalies on this card.")
        else:
            lines.append("The exact probes of check found an anomaly on this device, the only evidence in this run (check "
                         "results are not attributed). Re-check on another device of the same model (`aritheia "
                         "consistency`); if this card alone differs, treat it as faulty.")
    if c.get("known_software_stack_issue"):
        lines.append(f"{c['known_software_stack_issue']} failure(s) match a known software-stack issue (listed above): "
                     "upgrade to the fixed version the entry names, or follow its remedy if there is none.")
    if c.get("unexplained_or_not_attributed"):
        lines.append(f"{c['unexplained_or_not_attributed']} result error(s) are not attributed, so their source is not "
                     "settled: re-check on another device of the same model (`aritheia consistency`). Each failure's "
                     "basis in its step's report says what the evidence was.")
    ps = 0
    for st in report["steps"]:
        try:
            r = json.loads((Path(out) / st["name"] / "report.json").read_text())
            ps += ((r.get("result") or {}).get("totals") or {}).get("all", {}).get("PRECISION_SETTING_DIFFERENCE", 0)
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    if ps:
        lines.append(f"{ps} precision-setting difference(s): nothing was computed wrong, but at a different precision "
                     "than requested; change the setting the report names (for example TF32 or the matmul precision).")
    status = report.get("status")
    if status == "NUMERICAL_ANOMALY_DETECTED" and not (hw or chk or c.get("unexplained_or_not_attributed")):
        lines.append("A platform measurement needs attention (see the steps' reports): it is not a result error, and "
                     "the report says what was measured.")
    incomplete = [st["name"] for st in report["steps"] if st.get("status") == "INCOMPLETE"]
    if incomplete:
        lines.append("Not complete: " + ", ".join(incomplete) + "; nothing is concluded for what did not run (see "
                     "those reports).")
    if status == "NO_ANOMALY_OBSERVED" and not lines:
        longer = {"quick": "a longer run (--profile standard or full; docs/PROFILES.md)",  # By the profile run
                  "standard": "a longer run (--profile full; docs/PROFILES.md)"}.get(report.get("profile"))
        lines.append("No anomaly was observed. This holds only for the paths, shapes and time this run covered; a rare "
                     + (f"fault needs {longer}." if longer else
                        "fault needs a longer soak (--soak-duration, e.g. 2h; docs/PROFILES.md)."))
    if report.get("status") in ("NUMERICAL_ANOMALY_DETECTED", "NEEDS_ATTENTION", "INCOMPLETE"):  # exit code 1 or 2
        lines.append(HELP_LINE)
    lines.append(f"Full report for a browser: {Path(out) / 'run.html'}")
    return lines


def auto_device():
    """(device, one line saying why): cuda:0 when PyTorch sees an NVIDIA GPU, else mps when the Apple GPU is
    available, else cpu."""
    try:
        import torch
    except ImportError:
        return "cpu", ("Device: cpu (PyTorch is not installed, so no GPU can be used; `aritheia doctor` says how to install "
                       "it).")
    try:
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        n = 0
    if n:
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "NVIDIA GPU"
        more = (f" This machine has {n} NVIDIA GPUs; use --device cuda:N for another one (indices follow "
                "CUDA_VISIBLE_DEVICES).") if n > 1 else " Use --device cuda:N to choose another GPU."
        return "cuda:0", f"Device: cuda:0 ({name}), chosen automatically." + more
    try:
        mps = bool(torch.backends.mps.is_available())
    except Exception:
        mps = False
    if mps:
        return "mps", ("Device: mps (Apple GPU), chosen automatically because no NVIDIA GPU is available; this is a "
                       "software-stack run. Use --device cpu for the CPU.")
    return "cpu", ("Device: cpu, chosen automatically because no NVIDIA or Apple GPU is available; this is a software-stack "
                   "run. Use --device to choose another device.")


def run(args, main, say):
    """Run the profile; `main(argv) -> exit code` is cli.main. Returns the combined exit code."""
    from . import __version__
    from .capabilities import build_id, execution_stack, timestamp
    from .common import save_json
    import uuid
    if args.device is None:  # Chosen automatically; an explicit --device behaves exactly as before
        args.device, why = auto_device()
        say(why)
    device = args.device
    plan = steps(args.profile, device, getattr(args, "soak_duration", None))
    out = args.out or Path("runs") / (f"run-{args.profile}-" + uuid.uuid4().hex[:8])
    if out.exists():
        raise FileExistsError("Output directory already exists; refusing overwrite: " + str(out))
    out.mkdir(mode=0o700, parents=True)
    say(plan_text(args.profile, device, plan))
    say(MEANING)
    # --offline and --telemetry are accepted but not passed on: this release makes no network connection either
    # way, and the steps (their printed commands, run.json) are then the same with or without them
    extra = ["--config", str(args.config)] if getattr(args, "config", None) else []
    tele = []
    report = {"schema": SCHEMA, "schema_version": "1.0", "run_id": uuid.uuid4().hex, "client_version": __version__,
              "started_at": timestamp(), "environment": execution_stack(), "build_id": build_id(), "profile": args.profile,
              "device": device, "statement": MEANING, "steps": []}
    worst = 0
    for name, argv in plan:
        folder = out / name
        cmd = argv + ["--out", str(folder)] + extra + (tele if argv[0] in ("check", "soak", "ops") else [])
        if argv[0] == "stack-check":
            cmd = argv + ["--out", str(folder)] + (["--config", str(args.config)] if getattr(args, "config", None) else [])
        say(f"\n── step {name}: aritheia {' '.join(cmd)}")
        t0 = time.monotonic()
        from . import ops_cli
        ops_cli.DEFER_WARNING = True  # The warning for what was not judged is shown once, in the combined summary
        try:
            code = main(cmd)
        except KeyboardInterrupt:
            code = 130
        finally:
            ops_cli.DEFER_WARNING = False
        seconds = round(time.monotonic() - t0, 1)
        status = _report_status(folder) or STATUS.get(code, "INCOMPLETE")
        res = _report_result(folder)
        if argv[0] in ("check", "stack-check"):  # Exact probes that mismatched (no attribution for check)
            try:
                rj = json.loads((folder / "report.json").read_text())
                failed = sum(len(((c.get("diagnosis") or {}).get("assessment") or {}).get("failed_probes") or [])
                             for c in rj.get("cards") or [])
                native_bad = any((c.get("native") or {}).get("status") == "NUMERICAL_ANOMALY_DETECTED" for c in rj.get("cards") or [])
                from .attribution import native_evidence  # Independent hardware evidence for the device-level count
                native_ev = [e for c in rj.get("cards") or [] for e in native_evidence(c.get("native"))]
            except (OSError, ValueError):
                failed, native_bad, native_ev = 0, False, []
            if failed or native_bad:
                res = dict(res, check_failed_probes=failed, check_native_anomaly=native_bad)
            if native_ev:
                res = dict(res, hardware_evidence=native_ev)
        report["steps"].append({"name": name, "command": ["aritheia"] + cmd, "exit_code": code, "status": status,
                                "seconds": seconds, "report": str(Path(name) / "report.json"),
                                **({"known_issues": res["known_issues"]} if res.get("known_issues") else {}),
                                **({"attribution_classes": (res.get("attribution") or {}).get("all_classes"),
                                    "attribution_paths": (res.get("attribution") or {}).get("all_paths")}
                                   if (res.get("attribution") or {}).get("all_classes") else {}),
                                **({"hardware_evidence": res["hardware_evidence"]} if res.get("hardware_evidence") else {}),
                                **({"check_failed_probes": res["check_failed_probes"],
                                    "check_native_anomaly": res["check_native_anomaly"]} if "check_failed_probes" in res else {})})
        save_json(out / "run.json", report)
        if code == 130:
            say("Stopped by the user; the remaining steps were not run.")
            worst = max(worst, 2)
            break
        worst = combine(worst, code)
    report["status"] = STATUS[worst]
    known = {}
    for st in report["steps"]:
        for k_id, g in (st.get("known_issues") or {}).items():
            known.setdefault(k_id, {**{x: g.get(x) for x in ("section", "title", "summary", "versions")}, "count": 0, "steps": []})
            known[k_id]["count"] += g.get("count", 0)
            known[k_id]["steps"].append(st["name"])
    classes = [c for st in report["steps"] for c in (st.get("attribution_classes") or [])]
    cpaths = [p for st in report["steps"] if st.get("attribution_classes")
              for p in (st.get("attribution_paths") or [None] * len(st["attribution_classes"]))]
    if known:
        report["known_issues"] = known
    if classes:
        from .attribution import headline, device_counts, run_evidence
        # The device-level conclusion: native localisation from check, intermittent hardware-type failures on a
        # path in any step; without such evidence deterministic accelerator-only failures stay unexplained
        evidence = [e for st in report["steps"] for e in st.get("hardware_evidence") or []] + run_evidence(classes, cpaths)
        d = device_counts(classes, cpaths, evidence)
        report["attribution_counts"] = {k: d[k] for k in ("hardware_type", "consistent_with_confirmed_hardware",
                                                          "known_software_stack_issue", "unexplained_or_not_attributed")}
        if d["evidence"]:
            report["attribution_counts"]["evidence"] = d["evidence"]
        report["headline"] = headline(classes, incomplete=worst == 2, paths=cpaths, evidence=evidence)
    chk = [st for st in report["steps"] if st.get("check_failed_probes") or st.get("check_native_anomaly")]
    if chk:  # Check failures are not attributed; say so on the first line instead of leaving them out of the counts
        n = sum(st.get("check_failed_probes", 0) for st in chk)
        txt = (f"{chk[0]['name']}: {n} exact probe(s) mismatched" + (", native probe anomaly" if any(st.get("check_native_anomaly") for st in chk) else "")
               + " (an anomaly; attribution covers soak and ops only).")
        report["headline"] = txt + (" " + report["headline"] if report.get("headline") else "")
    tp = _throughput_section(out, report["steps"])
    if tp:
        report["throughput"] = tp
    report["finished_at"] = timestamp()
    report["seconds"] = round(sum(s["seconds"] for s in report["steps"]), 1)
    save_json(out / "run.json", report)
    report["_next_steps"] = next_steps(report, out)  # For the HTML page only, never written to run.json
    _html(report, out / "run.html")
    report.pop("_next_steps")
    scope = quick_scope(args.profile, device)
    if scope:
        sb = None
        try:
            first = json.loads((out / plan[0][0] / "report.json").read_text())
            sb = ((first.get("cards") or [{}])[0].get("diagnosis") or {}).get("seed_budget")
        except (OSError, ValueError, IndexError, AttributeError):
            pass
        report["quick_scope"] = {"seeds_run": (sb or {}).get("seeds_run"), "reference_iterations": REFERENCE_ITERATIONS,
                                 "seed_budget_s": quick_seed_budget(), "first_seed_s": (sb or {}).get("first_pass_s"),
                                 "budget_s": QUICK_BUDGET_S, "within_budget": report["seconds"] <= QUICK_BUDGET_S,
                                 "text": scope}
        if sb:
            scope += f" This run: {sb['seeds_run']} of {REFERENCE_ITERATIONS} seeds (the first seed took {sb['first_pass_s']:.0f} s)."
        save_json(out / "run.json", report)
    display_run(report, out, say)
    return worst


def display_run(report, out, say):
    """The summary printed at the end of `aritheia run`; `aritheia report` shows it again from run.json."""
    out = Path(out)
    say(f"\n── Profile {report['profile']} on {report['device']}: {report['status']} ({report['seconds'] / 60:.1f} min)")
    qs = report.get("quick_scope")
    if qs:
        scope = qs["text"]
        if qs.get("seeds_run") is not None and qs.get("first_seed_s") is not None:
            scope += (f" This run: {qs['seeds_run']} of {qs.get('reference_iterations', REFERENCE_ITERATIONS)} seeds (the first "
                      f"seed took {qs['first_seed_s']:.0f} s).")
        say(scope + (" Within budget." if qs["within_budget"] else f" OVER BUDGET: {report['seconds']:.0f} s."))
    if report.get("headline"):
        say(report["headline"])
        for k_id, g in (report.get("known_issues") or {}).items():
            say(f"  {k_id} ({g['section']}): {g['count']} case(s) in {', '.join(g['steps'])}. {g['title']}. Versions: {g['versions']}")
    for s in report["steps"]:
        say(f"  {s['name']:14s} {s['status']:28s} exit {s['exit_code']}  {s['seconds']:.0f} s  {s['report']}")
    for line in run_warning(report, out):  # Once for all steps; no verdict, conclusion or exit code depends on it
        say(line)
    if report.get("throughput"):  # its own section in the combined result
        from .cli import display_throughput
        say("")
        say(f"── Throughput (from step {report['throughput']['step']}; recorded only, never part of the verdict)")
        display_throughput(report["throughput"], say)
    say("")
    say("── What to do next")
    for line in next_steps(report, out):
        say("  " + line)
    say(f"Combined report: {out / 'run.json'}; every step keeps its own report in its folder.")


def _html_throughput(tp):
    from html import escape
    from .throughput import format_per_watt, format_rate
    if not tp or not tp.get("peak"):
        return ""
    cells = []
    for r in tp["peak"]:
        if r.get("peak_per_s"):
            cells.append(f"<tr><td>{escape(r['path'])}</td><td>{escape(format_rate(r['peak_per_s'], r['unit']))}</td>"
                         f"<td>{r['peak_shape'][0]}</td><td>{(r.get('spread') or 0):.1%}</td><td>{escape(str(r.get('kernel_class', '-')))}</td>"
                         f"<td>{'' if r.get('power_w') is None else '%.0f W' % r['power_w']}</td>"
                         f"<td>{'' if r.get('temperature_c') is None else '%.0f C' % r['temperature_c']}</td>"
                         f"<td>{escape(format_per_watt(r.get('per_watt'), r['unit']))}</td></tr>")
        else:
            cells.append(f"<tr><td>{escape(r['path'])}</td><td colspan='7'>{escape(str(r.get('not_supported') or r.get('error')))}</td></tr>")
    return (f"<h2>Throughput{(' on ' + escape(tp['model'])) if tp.get('model') else ''}</h2><p>{escape(tp.get('statement', ''))}</p>"
            "<table><thead><tr><th>Path</th><th>Peak</th><th>At size</th><th>Spread</th><th>Kernels</th><th>Power</th><th>Temp</th>"
            f"<th>Per watt</th></tr></thead><tbody>{''.join(cells)}</tbody></table>")


def _throughput_section(out, steps):
    """The throughput record of the step that measured it (soak), lifted into run.json."""
    for st in steps:
        tp = _report_result(out / st["name"]).get("throughput")
        if tp and not tp.get("error") and (tp.get("peak") or tp.get("rows")):
            return {"step": st["name"], **tp}
    return None


def run_warning(report, out):
    """The one warning for what the ops steps observed but did not judge, read from the steps' own reports."""
    from .ops_runner import not_judged_warning
    results = []
    for s in report.get("steps") or []:
        if (s.get("command") or [None, None])[1:2] != ["ops"]:
            continue
        try:
            results.append(json.loads((Path(out) / s["report"]).read_text(encoding="utf-8")).get("result") or {})
        except (OSError, ValueError, KeyError):
            continue
    return not_judged_warning(results)


def _html(report, path):
    from html import escape
    warning = run_warning(report, Path(path).parent)
    rows = "".join(f"<tr><td>{escape(s['name'])}</td><td>{escape(s['status'])}</td><td>{s['exit_code']}</td><td>{s['seconds']:.0f} s</td>"
                   f"<td><a href='{escape(s['report'].replace('report.json', 'report.html'))}'>{escape(s['report'])}</a></td></tr>"
                   for s in report["steps"])
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src \'none\'">'
            f"<title>Aritheia {escape(report['profile'])} run</title></head><body>"
            f"<h1>Profile {escape(report['profile'])} on {escape(report['device'])}: {escape(report['status'])}</h1>"
            f"<p>{escape(report['statement'])}</p><table><thead><tr><th>Step</th><th>Status</th><th>Exit</th><th>Time</th>"
            f"<th>Report</th></tr></thead><tbody>{rows}</tbody></table>"
            + (("<p><strong>" + escape(warning[0]) + "</strong><br>" + "<br>".join(escape(x.strip()) for x in warning[1:])
                + "</p>") if warning else "")
            + ("<h2>What to do next</h2><ul>" + "".join(f"<li>{escape(x)}</li>" for x in report.get("_next_steps") or [])
               + "</ul>" if report.get("_next_steps") else "")
            + f"{_html_throughput(report.get('throughput'))}</body></html>")
    Path(path).write_text(page, encoding="utf-8")

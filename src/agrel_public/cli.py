# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
from __future__ import annotations
import argparse
import json
import sys
import uuid
import threading
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import __version__, reference
from .edition import banner as edition_banner
from .common import canonical, load_json, save_json
from .config import Config
from .devices import inventory, select_devices, bootstrap_payload
from .network import PackJob
from .packs import cached_pack, load_pack
from .processes import run_worker
from .sharing import prepare, upload_preview, withdraw

def say(text):
    print(text, flush=True)


def yes(prompt, default=False):
    if not sys.stdin.isatty():
        return default if default else False
    ans = input(prompt + (" [Y/n] " if default else " [y/N] ")).strip().lower()
    return (ans in ("y", "yes")) or (not ans and default)


def add_config(parser):
    parser.add_argument("--config", type=Path)


def _stack_check_device(text):
    """stack-check never takes an NVIDIA GPU (that is `aritheia check`); any other name is checked later per backend."""
    if str(text).strip().lower().startswith("cuda"):
        raise argparse.ArgumentTypeError("NVIDIA GPUs use `aritheia check`; stack-check takes cpu, mps, another PyTorch "
                                         "device name, or a JAX/MLX platform")
    return text


# The first screen a new user sees (`aritheia` with no arguments) and the grouped main help. Commands that are not
# open in this release (research, deep, fetch, upload, withdraw) and the
# older guided entry stay callable, unchanged, but are not listed.
START_GUIDE = (
    "Aritheia checks whether a GPU and its software stack return exactly the right numbers.\n"
    "  1. aritheia doctor   check the installation: PyTorch, GPUs and the bundled references\n"
    "  2. aritheia run      the quick test (about 4 minutes) on the first NVIDIA GPU, or else the Apple GPU or the CPU\n"
    "The report is written to runs/run-quick-<id>/ (run.html for a browser); its path is printed at the end.\n"
    "All commands: aritheia --help")

MAIN_HELP = """Checks whether a GPU and its software stack return exactly the right numbers.

Start here:
  run           quick test (about 4 minutes); --profile standard or full for longer ones
  doctor        check the installation: PyTorch, GPUs and the bundled references

Single checks:
  check         exact matrix, memory and native probes on NVIDIA GPUs
  soak          freshly generated random exact probes for a set time
  ops           operator checks (convolution, reductions, scatter/gather, sort, casts and more)
  consistency   compare cards of the same model with each other
  stack-check   matrix probes on the CPU, an Apple GPU, a TPU or another device (software stack only)

Results:
  report        show a saved report in the terminal
  replay        recheck a saved mismatch offline, without a GPU
  export        write a run's results to a local JSON file (nothing is sent)
  reference     list or verify the bundled exact references"""

NO_NETWORK = "This release makes no network connection at all. Connecting to the Aritheia Reliability Database is in private beta."
MAIN_EPILOG = (NO_NETWORK + "\n"  # --offline and --telemetry are still accepted, but no longer shown
               "Options of one command: aritheia <command> --help")


def parser():
    p = argparse.ArgumentParser(prog="aritheia", usage="aritheia <command> [options]", description=MAIN_HELP,
                                epilog=MAIN_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=edition_banner(__version__))
    sub = p.add_subparsers(dest="command", required=True, metavar="<command>", help=argparse.SUPPRESS, prog="aritheia")
    commands = {
        "check": "Run exact numerical checks on one or more GPUs",
        "guided": "Run the numerical suite with progress and optional research consent",
        "doctor": "Check CUDA availability and bundled numerical references",
        "fetch": "Request an optional signed numerical probe pack",
    }
    for name, help_text in commands.items():
        s = sub.add_parser(name, help=help_text, description=help_text)
        add_config(s)
        # Check and guided choose the device like `run` when none is given; doctor and fetch keep cuda:0
        s.add_argument("--devices", "--device", dest="devices", default=None if name in ("check", "guided") else "cuda:0",
                       help=(DEFAULT_DEVICE_HELP if name in ("check", "guided") else None))
        s.add_argument("--all-devices", action="store_true")
        if name != "doctor":
            s.add_argument("--offline", action="store_true", help=argparse.SUPPRESS)  # Still accepted
            s.add_argument("--allow-hardware-metadata", action="store_true",
                           help="Allow GPU model, VRAM and current clock to be sent to request a signed test pack")
        if name in ("check", "guided"):
            s.add_argument("--telemetry", choices=["auto", "on", "off"], default=None, help=argparse.SUPPRESS)  # Still accepted
            s.add_argument("--parallel-gpus", type=int, default=None, help="Concurrent GPUs (default 2); separate process per GPU")
            s.add_argument("--out", type=Path, default=None)
            s.add_argument("--pack", type=Path, help="Local signed experimental pack (additional evidence); no network required")
            s.add_argument("--cpu-demo", "--cpu-software-run", dest="cpu_demo", action="store_true",
                           help="CPU software workflow check only; not a GPU test")
            s.add_argument("--no-share-prompt", action="store_true", help="Skip the optional prompt for detailed research contributions")
            s.add_argument("--probe-groups",
                           help="Comma-separated matrix probe groups (see reference list); defaults to all")
            # Compatibility for scripts that explicitly requested only numerical probes.
            s.add_argument("--scenarios", help=argparse.SUPPRESS)
            s.add_argument("--probes-only", action="store_true", help=argparse.SUPPRESS)
            s.add_argument("--iterations", type=int, default=None, help="Reference seeds per probe, 1..8 (default 8)")
            s.add_argument("--seed-budget", type=float, default=None, help="Time budget in seconds for the matrix probes: every probe and path runs with the first reference seed, then as many further seeds as the measured time allows (used by the quick profile); default: all seeds")
            s.add_argument("--no-native", action="store_true", help="Skip native SM-coverage probes")
            s.add_argument("--precisions", default=None,
                           help="Matrix precision paths: all (default) or a comma-separated subset of "
                                "bf16,fp16,fp32,tf32,fp64 (fp32 = TF32 off, tf32 = FP32 with TF32 on, CUDA only)")
    s = sub.add_parser("stack-check", help="Software-stack check on cpu or mps: matrix probes only, not an NVIDIA hardware result",
                       description="Run the exact matrix probes through PyTorch on a CPU or Apple MPS backend. "
                                   "This checks the software stack only: no memory round trip, no native probes, "
                                   "no research upload and no network activity.")
    s.add_argument("--backend", choices=["torch", "jax", "mlx"], default="torch",
                   help="torch (default), jax or mlx. JAX runs every probe compiled (jit) and eagerly; MLX compiled "
                        "(mx.compile) and eagerly")
    s.add_argument("--device", required=True, type=_stack_check_device,
                   help="torch: cpu, mps or any other PyTorch device name (passed through, e.g. tpu for the native "
                        "TorchTPU backend); NVIDIA GPUs use `aritheia check`. jax: the JAX platform (cpu, gpu, tpu, or "
                        "default). mlx: gpu (Apple GPU) or cpu")
    s.add_argument("--x64", action="store_true", help="jax: enable 64-bit types (adds the fp64 path)")
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--probe-groups", help="Comma-separated matrix probe groups (see reference list); defaults to all")
    s.add_argument("--iterations", type=int, default=None, help="Reference seeds per probe, 1..8 (default 8)")
    s.add_argument("--seed-budget", type=float, default=None, help="Time budget in seconds for the matrix probes: every probe and path runs with the first reference seed, then as many further seeds as the measured time allows (used by the quick profile); default: all seeds")
    s.add_argument("--precisions", default=None, help="all (default) or a subset of bf16,fp16,fp32,tf32,fp64")
    add_config(s)
    s = sub.add_parser("soak", help="Long-run random exact probes (explicit option; default check is unchanged)",
                       description="Run freshly generated random exact matrix probes for a time budget or a number of rounds. "
                                   "Shapes, layouts and data (signed-unit, rich-mantissa, zero-sum) are drawn from a recorded seed and the "
                                   "exact answer is computed on the host with int64 arithmetic; the bundled reference is not used. "
                                   "No research upload and no network activity. cpu/mps runs are software-stack checks only. "
                                   "Exit codes: 1 anomaly, 2 incomplete, 3 only failures matching a known software-stack issue "
                                   "(docs/KNOWN_SOFTWARE_STACK_ISSUES.md, every registered condition and its evidence rule met; "
                                   "with any unexplained error the code is 1), 0 no anomaly observed.")
    s.add_argument("--device", default=None, help="torch default: chosen like `aritheia run` (cuda:0, else mps, else cpu); required with --backend jax or mlx. One device: cuda:N, or cpu / mps / any other PyTorch device name "
                                                     "(passed through, e.g. tpu) for a software-stack check; with --backend jax "
                                                     "the JAX platform (cpu, gpu, tpu, default); with --backend mlx gpu or cpu")
    s.add_argument("--backend", choices=["torch", "jax", "mlx"], default="torch",
                   help="torch (default), jax (software-stack check, jit and eager) or mlx (software-stack check, compiled and eager)")
    s.add_argument("--x64", action="store_true", help="jax: enable 64-bit types (adds the fp64 path)")
    s.add_argument("--duration", default=None, help="How long the random probes run, e.g. 90s, 30m, 2h (the precision measurements before them and a throughput sweep after them come on top)")
    s.add_argument("--rounds", type=int, default=None, help="Number of rounds (default 100 when --duration is not given)")
    s.add_argument("--data", default="all", help="all (default) or a subset of signed_unit,rich_mantissa,zero_sum")
    s.add_argument("--precisions", default=None, help="all (default) or a subset of bf16,fp16,fp32,tf32,fp64")
    s.add_argument("--seed", type=int, default=None, help="Run seed (default: random, recorded in the report)")
    s.add_argument("--start-round", type=int, default=0, help="First round index (to re-execute a recorded round)")
    s.add_argument("--level", choices=["quick", "standard", "full"], default="standard",
                   help="Shapes of the precision measurements before the rounds: quick measures the shapes of the previous "
                        "release and a fifth of the rule shapes, standard and full all of them (platform_probe.CAL_RULE)")
    s.add_argument("--throughput", choices=["off", "large", "all"], default="off",
                   help="Also record the observed throughput per precision path (2*m*k*n; stored in FLOP/s): large = the peak of an adaptive size sweep on every path (CUDA: fp32, tf32, bf16, fp16, fp64, int8, fp8, fp4), all = that plus small/medium/large fixed sizes; recorded only, never a verdict; not a benchmark")
    s.add_argument("--max-gpu-mem", default=None,
                   help="CUDA: upper limit for one round's estimated device memory, e.g. 2GiB. Rounds that would exceed it, "
                        "or exceed --gpu-mem-fraction of the memory free at that moment, are skipped and counted as skipped")
    s.add_argument("--gpu-mem-fraction", type=float, default=None,
                   help="CUDA: fraction of currently free device memory one round may use (default 0.5)")
    s.add_argument("--out", type=Path, default=None)
    add_config(s)
    s.add_argument("--offline", action="store_true", help=argparse.SUPPRESS)  # Still accepted
    s.add_argument("--telemetry", choices=["auto", "on", "off"], default=None, help=argparse.SUPPRESS)  # Still accepted
    s = sub.add_parser("ops", help="Operator checks with unique host answers (PyTorch or JAX); shapes swept systematically",
                       description="Check operators beyond matrix multiplication against host answers that are uniquely defined: "
                                   "convolution, window reductions, scatter/gather, sort/top-k, casts, integer arithmetic, loops, "
                                   "sparse and embedding operations, complex tan/tanh, and precision-setting effects. Shapes and "
                                   "values come from general rules (boundary sizes, type limits, log-spaced magnitudes; sweep) or a "
                                   "recorded seed (random); failures are shrunk to a minimal shape and attributed. "
                                   "No research upload, no network. Exit codes: 1 anomaly or needs attention, 2 "
                                   "incomplete, 3 only failures or platform rows matching a known software-stack issue "
                                   "(docs/KNOWN_SOFTWARE_STACK_ISSUES.md, every registered condition and its evidence rule "
                                   "met; with any unexplained error the code is 1), 0 no anomaly observed.")
    s.add_argument("--backend", choices=["torch", "jax", "mlx"], default="torch",
                   help="torch (default), jax or mlx (Apple MLX; optional extra 'aritheia[mlx]')")
    s.add_argument("--device", default=None, help="torch: cpu, mps or cuda:N (default: chosen like `aritheia run`: cuda:0, else mps, else cpu). jax: cpu, gpu, tpu or default (required: "
                                                  "there is no implicit JAX platform). mlx: gpu or cpu (required). Any other PyTorch device name "
                                                  "(passed through, e.g. tpu for TorchTPU) runs as a software-stack check")
    s.add_argument("--mode", choices=["sweep", "random"], default="sweep", help="sweep: deterministic boundary scan (default); random: seeded draws")
    s.add_argument("--level", choices=["quick", "standard", "full"], default="standard", help="sweep size (default standard)")
    s.add_argument("--seed", type=int, default=None, help="random mode seed (default: random, recorded)")
    s.add_argument("--count", type=int, default=24, help="random mode: cases per operator (default 24)")
    s.add_argument("--ops", default="all", help="all (default) or a comma-separated list of operator names (see --list); "
                                                "'user' runs only the user operators of --plugin")
    s.add_argument("--throughput", choices=["off", "large", "all"], default="off",
                   help="Also record the observed throughput per precision path (2*m*k*n; stored in FLOP/s): large = the peak of an adaptive size sweep on every path (CUDA: fp32, tf32, bf16, fp16, fp64, int8, fp8, fp4), all = that plus small/medium/large fixed sizes; recorded only, never a verdict; not a benchmark")
    s.add_argument("--plugin", action="append", default=[], metavar="FILE",
                   help="A Python file that registers user operators (aritheia.register_operator); may be given more "
                        "than once. The plugin is your own code and runs with your permissions (not sandboxed). Results go to "
                        "result.user_ops, never into any upload; reports record the file name and its SHA-256, not its path")
    s.add_argument("--suite", choices=["exact", "rounding", "linalg", "all"], default="exact",
                   help="exact: operators with unique host answers (default); rounding: rounded operations checked in three layers "
                        "(exact / derived bound / self-consistency); linalg: linear algebra and FFT in the same three layers; all: every suite. "
                        "The rounding/linalg bounds are validated on NVIDIA Ampere and Ada, PyTorch CPU, MPS and JAX CPU; an "
                        "arithmetic pre-check declines to judge them on a device whose fp32 division, sqrt or functions are outside "
                        "their model (for example Google TPU)")
    s.add_argument("--category", default=None, help="Subset of exact,special,precision,sparse,rounding,linalg")
    s.add_argument("--budget", type=int, default=2 ** 24, help="Largest work estimate per case (elements or MACs); bigger cases are skipped")
    s.add_argument("--max-cases", type=int, default=None,
                   help="Sweep: at most this many shape cases per operator; the rest are reported as skipped (budget). Default: "
                        "every case of a built-in operator's plan; 64, 256 or 1,024 for a user operator at level quick, "
                        "standard or full")
    s.add_argument("--repeats", type=int, default=1, help="Run every case this many times (intermittent faults)")
    s.add_argument("--no-shrink", action="store_true", help="Do not shrink failing shapes")
    s.add_argument("--no-platform-probe", action="store_true",
                   help="Skip the platform measurement (the quick profile's contraction-coverage step uses this)")
    s.add_argument("--list", action="store_true", help="List operators and exit")
    s.add_argument("--out", type=Path, default=None)
    add_config(s)
    s.add_argument("--offline", action="store_true", help=argparse.SUPPRESS)  # Still accepted
    s.add_argument("--telemetry", choices=["auto", "on", "off"], default=None, help=argparse.SUPPRESS)  # Still accepted
    from .consistency import add_command as add_consistency
    add_consistency(sub, add_config)
    s = sub.add_parser("reference", help="List or verify the bundled matrix reference")
    r = s.add_subparsers(dest="reference_command", required=True)
    v = r.add_parser("verify", help="Verify reference integrity and probe definitions; no CPU/GPU reference recomputation")
    v.add_argument("--limit", type=int, default=None)
    v.add_argument("--device", default=None)
    r.add_parser("list")
    s = sub.add_parser("run", help="Quick, standard or full test in one command",
                       description=__import__("agrel_public.run_profiles", fromlist=["run_description"]).run_description(), formatter_class=argparse.RawDescriptionHelpFormatter)
    s.add_argument("--profile", choices=["quick", "standard", "full"], default="quick", help="quick (default), standard or full")
    s.add_argument("--device", default=None,
                   help="cuda:N for an NVIDIA GPU; cpu or mps for a software-stack run; other PyTorch device names "
                        "(e.g. tpu with the native TorchTPU backend) are passed through. Default: cuda:0 when an NVIDIA "
                        "GPU is available, else mps on an Apple GPU, else cpu. For JAX on a TPU, use stack-check, soak "
                        "and ops with --backend jax --device tpu")
    s.add_argument("--soak-duration", default=None, help="Override the soak duration of the profile, e.g. 90s, 20m, 2h")
    s.add_argument("--out", type=Path, default=None, help="Folder for the reports (default: runs/run-<profile>-<id>)")
    s.add_argument("--offline", action="store_true", help=argparse.SUPPRESS)  # Still accepted
    s.add_argument("--telemetry", choices=["auto", "on", "off"], default=None, help=argparse.SUPPRESS)  # Still accepted
    add_config(s)
    s = sub.add_parser("research", help="Research contributions: retry summary, preview/upload detail, or withdraw")
    s.add_argument("action", choices=["retry", "preview-detail", "upload-detail", "withdraw", "preview", "prepare", "retry-contribution",
                                      "withdraw-contribution"],
                   help="preview: show every pending data contribution and error record exactly as it would be sent. "
                        "prepare: build those records for a soak/ops/consistency run folder locally, into contribution-preview/; "
                        "never sent, no token, not consent. The networked actions are not open in this release")
    s.add_argument("run_dir", type=Path); add_config(s)
    s.add_argument("--confirm", help="SHA-256 of the detailed preview manifest")
    s = sub.add_parser("deep", help="Optional diagnostic follow-up; download, execution and upload require separate confirmations",
                       description="A client channel for compiled packages: a package is fetched only when one is signed by the "
                                   "publisher and bound to this attention report, device, platform and Python ABI. Download, "
                                   "execution and upload of results each need their own explicit confirmation. Without a "
                                   "matching package only the open-source checks run; declining or lacking a package says "
                                   "nothing about the card. See docs/OPEN_SOURCE_BOUNDARY.md.")
    s.add_argument("action", choices=["fetch","preview-download","download","preview","run","preview-result","upload-result"])
    s.add_argument("run_dir", type=Path); add_config(s)
    s.add_argument("--case", dest="case_file", type=Path)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--out", type=Path)
    s.add_argument("--confirm", help="Preview SHA-256: each confirmation authorizes only its named action")
    s = sub.add_parser("report", help="Show a saved report in the terminal"); s.add_argument("run_dir", type=Path)
    s = sub.add_parser("replay", help="Check saved counterexamples without a GPU: pinned digests for fixed probes; "
                                      "random long-run rounds are regenerated from their seed and rechecked with int64 host arithmetic")
    s.add_argument("probe_dir", type=Path)
    s.add_argument("--plugin", action="append", default=[], type=Path,
                   help="Load this operator plugin first, to replay a user operator's failure")
    s = sub.add_parser("export", help="Write a run's results to a local JSON file (nothing is sent)",
                       description="Write a run's results to a local JSON file for review or sharing by hand; nothing is sent.")
    s.add_argument("run_dir", type=Path)
    s.add_argument("--share-values", action="store_true")
    s.add_argument("--name", default=""); s.add_argument("--email", default="")
    s.add_argument("--allow-contact", action="store_true"); s.add_argument("--acknowledge", action="store_true")
    s = sub.add_parser("upload"); s.add_argument("run_dir", type=Path); s.add_argument("--confirm", required=True); add_config(s)
    s = sub.add_parser("withdraw"); s.add_argument("run_dir", type=Path); s.add_argument("--yes", action="store_true"); add_config(s)
    return p


NOT_APPLICABLE = ("SKIPPED_BY_USER",)
# Native probes are optional. A native channel the environment cannot load (old
# driver, unsupported architecture) is marked explicitly by run_native and does not
# hold back matrix/memory verdicts. Saved reports without the marker keep their earlier meaning.
NATIVE_ENVIRONMENT_SKIP = "SKIPPED_ENVIRONMENT"


def overall_status(card: dict) -> str:
    """Combine the exact-probe channel and the native SM channel. Anomaly in either wins;
    requested channels which fail to run remain INCOMPLETE, even if other channels pass."""
    exact = card["diagnosis"]["status"]
    native = card.get("native") or {}
    if exact == "NUMERICAL_ANOMALY_DETECTED" or native.get("status") == "NUMERICAL_ANOMALY_DETECTED" or (card.get("pack_diagnosis") or {}).get("status") == "NUMERICAL_ANOMALY_DETECTED":
        return "NUMERICAL_ANOMALY_DETECTED"
    if exact != "NO_ANOMALY_OBSERVED":
        return exact
    if card.get("workflow_complete") is False:
        return "INCOMPLETE"
    if native.get("status") == "NO_ANOMALY_OBSERVED":
        return "NO_ANOMALY_OBSERVED"
    if native.get("reason") in NOT_APPLICABLE:
        return "NO_ANOMALY_OBSERVED"
    if native.get("availability") == NATIVE_ENVIRONMENT_SKIP and not any(
            k.get("arithmetic_verdict") == "FAIL_NUMERICAL" for k in native.get("kernels", [])):
        return "NO_ANOMALY_OBSERVED"
    return "INCOMPLETE"


def native_status_text(native: dict) -> str:
    """One wording for the native channel everywhere: an environment skip is "skipped",
    never "INCOMPLETE", so it does not read as an unfinished check."""
    failed = any(k.get("arithmetic_verdict") == "FAIL_NUMERICAL" for k in native.get("kernels", []))
    if native.get("availability") == NATIVE_ENVIRONMENT_SKIP and not failed:
        extra = f", {native['driver_error']}" if native.get("driver_error") else ""
        return f"skipped: this driver/GPU cannot run the precompiled kernels ({native.get('reason')}{extra})"
    if native.get("availability") == "DISABLED_BY_USER" or native.get("reason") == "SKIPPED_BY_USER":
        return "not run (disabled with --no-native)"
    if native.get("status") == "NO_ANOMALY_OBSERVED":
        return "NO_ANOMALY_OBSERVED"
    return f"{native.get('status')} ({native.get('reason')})"


STATUS_WORDS = {"PASS": "pass", "ANOMALY": "ANOMALY", "UNSUPPORTED": "not supported", "SKIPPED": "skipped",
                "NOT_RUN": "not run", "INCOMPLETE": "incomplete"}


def display_seed_budget(card):
    """Under a seed budget (quick profile), how many of the reference seeds ran."""
    sb = ((card or {}).get("diagnosis") or {}).get("seed_budget")
    if sb:
        say(f"  Seeds: {sb['text']}. All {sb['seeds_available']} seeds run in the standard profile (or without --seed-budget).")


def display_coverage(coverage):
    if not coverage:
        return
    say("  Coverage by path:")
    for row in coverage["rows"]:
        detail = f" ({row['reason']})" if row.get("reason") else ""
        counts = (f" · {row['probes_completed']}/{row['probes_total']} probes" if row.get("probes_total") else "")
        say(f"    {row['label']:<34} {STATUS_WORDS.get(row['status'], row['status'])}{detail}{counts}")
    sw = coverage.get("software", {})
    say("  Software: " + ", ".join(f"{k} {v if v is not None else 'unavailable'}" for k, v in sw.items()))


def display_report(report):
    say("\n── Local numerical check results ──")
    for c in report["cards"]:
        d = c["diagnosis"]
        a = d.get("assessment") or d.get("software_assessment") or {}
        say(f"{c.get('local_device', 'Device')} · {c['model']} | probes "
            f"{a.get('probes_completed', 0)}/{a.get('probes_total', 0)} | checked {a.get('checked_values', 0):,} values | {c.get('overall_status', d['status'])}")
        if d.get("reason") and d["status"] != "NO_ANOMALY_OBSERVED":
            say("  Exact probe: " + str(d["reason"]))
        st = d.get("stack") or {}
        if st.get("cublas") or st.get("cublas_package"):  # The full cuBLAS version and the static known-issue hint
            say(f"  Platform: compute capability {st.get('compute_capability')} · cuBLAS {st.get('cublas')}"
                + (f" (package {st['cublas_package']})" if st.get("cublas_package") else ""))
        if st.get("known_issue_hint"):
            say(f"  KNOWN ISSUE ({st['known_issue_hint']['entry']}): {st['known_issue_hint']['text']}")
        n = c.get("native")
        if n:
            say("  Native SM probe: " + native_status_text(n))
            for k in n.get("kernels", []):
                say(f"    {k['kernel']}: {k['arithmetic_verdict']}, {len(k.get('observed_logical_sms', []))}/{k.get('sm_count')} logical SMs, "
                    f"checked {k.get('checked_values', 0):,} values, mismatch lower bound {k.get('bad_values', 0):,}" + (f", mismatches on logical SMs {k['bad_sms']}" if k.get("bad_sms") else ""))
        for f in a.get("failed_probes", []):
            say("  ✗ Exact probe mismatch: " + f)
        if c.get("pack_diagnosis"):
            say(f"  Signed experimental pack: {c['pack_diagnosis'].get('status')} ({c['pack_diagnosis'].get('provenance')})")
        display_seed_budget(c)
        display_coverage(c.get("coverage"))
    if report.get("kind") == "software_stack":
        say("Software-stack check only: this is not an NVIDIA GPU hardware result.")
    say("The numerical verdict applies to the tested paths, shapes, seeds and budgets with the recorded software versions; "
        "it is not a statement that the whole device is fault-free. Incomplete means further testing is needed.")


def selected_cards(args):
    if not args.all_devices and args.devices.strip().lower() in ("cpu", "mps"):
        raise ValueError("check/guided test NVIDIA GPUs. For a software-stack check on this backend run: "
                         f"aritheia stack-check --device {args.devices.strip().lower()}")
    cards = inventory()
    if getattr(args, "device_chosen", False):  # No --device given; the same GPU list check itself uses
        if cards:
            more = (f" This machine has {len(cards)} NVIDIA GPUs; use --device cuda:N for another one (indices follow "
                    "CUDA_VISIBLE_DEVICES).") if len(cards) > 1 else " Use --device cuda:N to choose another GPU."
            say(f"Device: cuda:0 ({cards[0].model}), chosen automatically." + more)
        else:
            say("Device: no NVIDIA GPU is available. check tests NVIDIA GPUs; for a software-stack check on this "
                "machine use `aritheia stack-check --device cpu` (or mps on an Apple GPU), or `aritheia run`, which "
                "chooses the device itself.")
    if not cards:
        raise RuntimeError("No CUDA GPU available. A CPU software run cannot qualify GPU hardware.")
    return select_devices(cards, "all" if args.all_devices else args.devices)


def consent_bootstrap(args, config, cards):
    # This release sends nothing, not even the hardware metadata of a signed-pack request
    return False


def _consent_bootstrap_when_open(args, config, cards):
    if args.offline or not config.api_url:
        return False
    preview = bootstrap_payload(cards)
    say("Signed-pack request sends only: " + canonical(preview).decode())
    say("No UUID, username, numerical results, name or email is sent. The server can see the connection source IP.")
    return args.allow_hardware_metadata or yes("Allow this hardware metadata request and signed-pack download during testing?")


def check(args):
    from .capabilities import execution_stack, timestamp, build_id
    from .consent import research_consent
    from .exact import assess, parse_precisions, check_label
    from . import coverage as coverage_table

    config = Config.read(args.config)
    iterations = config.iterations if args.iterations is None else args.iterations
    if not 1 <= iterations <= reference.ITERATIONS:
        raise ValueError(f"--iterations must be in 1..{reference.ITERATIONS}")
    parallel = config.max_parallel_gpus if args.parallel_gpus is None else args.parallel_gpus
    if not 1 <= parallel <= 32:
        raise ValueError("--parallel-gpus must be 1..32")
    doc = reference.load()
    scope = "all" if args.probe_groups is None else args.probe_groups
    if args.scenarios is not None:
        if not args.probes_only or args.probe_groups is not None:
            raise ValueError("Use --probe-groups for numerical checks. Workload runs require an archived client.")
        scope = args.scenarios
        if scope == "builtin":
            scope = "molecule_neighbors,cytology,ocr_cache,genomics_splice,medical_ultrasound,materials_screen"
    groups = reference.parse_groups(doc, scope)
    precisions = parse_precisions(args.precisions)
    if args.cpu_demo and not groups:
        raise ValueError("--cpu-demo requires at least one matrix probe group")
    n_specs = len(reference.select(doc, groups, iterations))
    expected = n_specs * len(precisions) + 1  # includes memory; narrowed to supported paths after the worker reports
    # Keep the previous time allowance for every selected set of matrix shapes, per precision path.
    configurations = reference.configurations(doc)
    probe_timeout = (config.worker_timeout * max(1, sum(group in groups for group in configurations.values()))
                     * (1 if args.cpu_demo else len(precisions)))
    cards = [] if args.cpu_demo else selected_cards(args)
    if args.pack:
        if args.cpu_demo:
            raise ValueError("--pack requires a CUDA GPU")
        load_pack(args.pack, config.public_keys, config.max_pack_bytes)
    out = args.out or Path("runs") / ("ag-" + uuid.uuid4().hex[:10])
    if out.exists():
        raise FileExistsError("Output directory already exists; refusing overwrite: " + str(out))
    research_enabled = research_consent(args, config, interactive=sys.stdin.isatty(), ask=yes, say=say)
    out.mkdir(mode=0o700, parents=True)
    say(f"{edition_banner(__version__)} · Silent numerical error check")
    if not args.cpu_demo:
        seeds_txt = (f"the first of {iterations} seeds, then as many as fit in {args.seed_budget:.0f} s,"
                     if getattr(args, "seed_budget", None) is not None else f"{iterations} seeds")
        say(f"Per GPU: {n_specs} matrix probes × {seeds_txt} on {len(precisions)} precision paths "
            f"({', '.join(precisions)}), one memory probe"
            + (", two native kernels (optional)." if not args.no_native else "; native probes disabled (--no-native)."))
    for device in cards:
        clock = device.core_clock_mhz if device.core_clock_mhz is not None else "unavailable"
        clock_label = f"{clock} MHz" if clock != "unavailable" else clock
        say(f"Selected {device.name}: {device.model} / {device.memory_mib} MiB / preflight clock {clock_label}")
        from .capabilities import architecture_note
        if architecture_note(device.compute_capability):  # A fact line, no change to verdicts
            say("Note: " + architecture_note(device.compute_capability))

    download = None
    if not args.pack and cards and args.allow_hardware_metadata and consent_bootstrap(args, config, cards):
        download = PackJob(config, bootstrap_payload(cards))
    names = [d.name for d in cards] if cards else ["cpu"]
    # Preserve local report and research-protocol compatibility with earlier clients.
    selection = dict(requested=groups, selected=groups, excluded=[], downloaded=[], applications_skipped=True)
    report = {
        "schema": "aritheia.local.v2", "schema_version": __import__("agrel_public.report_schema", fromlist=["VERSIONS"]).VERSIONS["aritheia.local.v2"],
        "run_id": uuid.uuid4().hex, "client_version": __version__,
        "cpu_demo": args.cpu_demo, "selection": selection, "started_at": timestamp(),
        "environment": execution_stack(), "build_id": build_id(),
        "reference": {"version": doc["version"], "sha256": reference.REFERENCE_SHA256,
                      "contract": doc["contract"], "iterations": iterations},
        "matrix_precisions": {"requested": precisions, "selection": args.precisions or "all", "layer": "user_call_pytorch"},
        "protocol": "fresh-probe-processes; no physical GPU reset; no clock/power changes",
        "budget": {"steps": None, "native_blocks": config.native_blocks,
                   "native_iterations": config.native_iterations, "probes_only": True,
                   "no_native": args.no_native, "parallel_gpus": parallel, "precisions": precisions},
        "cards": [],
    }
    checkpoint_lock = threading.RLock()
    cancelled = threading.Event()
    from .capabilities import architecture_note
    for i, device in enumerate(names):
        hardware = cards[i].public_card() if cards else {"model": "CPU software run", "memory_mib": 0, "core_clock_mhz": None}
        report["cards"].append({
            **hardware, "local_device": device, "scenarios": [], "selection": selection,
            "compute_capability": cards[i].compute_capability if cards else None,
            **({"architecture_note": architecture_note(cards[i].compute_capability)}
               if cards and architecture_note(cards[i].compute_capability) else {}),
            "clock_scope": "preflight_snapshot_not_load_frequency",
            "diagnosis": {"status": "INCOMPLETE", "reason": "NOT_STARTED"},
            "native": None, "pack_diagnosis": None, "overall_status": "INCOMPLETE", "workflow_complete": False,
        })
    save_json(out / "report.json", report)

    def run_card(i, device):
        card = copy.deepcopy(report["cards"][i])
        active_phase = "diagnosis"
        qualified_failure = set()
        anomalous_paths = set()

        def checkpoint():
            card["overall_status"] = overall_status(card)
            if not args.cpu_demo:
                card["coverage"] = coverage_table.build(card, environment=report["environment"], precisions=precisions,
                                                        n_specs=n_specs, anomalous_paths=anomalous_paths)
            with checkpoint_lock:
                report["cards"][i] = copy.deepcopy(card)
                save_json(out / "report.json", report)

        def event(e):
            if e.get("qualified") is True and e.get("matched") is False:
                qualified_failure.add(active_phase)
                if active_phase == "diagnosis" and e.get("precision"):
                    anomalous_paths.add(e["precision"])
            if cancelled.is_set():
                raise InterruptedError("GPU run cancelled")
            kind = e.get("event")
            if kind == "probe_start":
                label = "Memory round trip" if e["probe"] == "memory_roundtrip" else (
                    f"Matrix {e.get('precision', 'bf16')} {' × '.join(map(str, e['shape']))} ({e['layout']})" if "shape" in e else e["probe"]
                )
                say(f"[{device}] Exact probe [{e['index']}/{e['total']}] {label}")
                if download:
                    with checkpoint_lock:
                        download.start()
            elif kind == "probe_done":
                mark = "match" if e["verdict"] == "PASS_OBSERVED" else e["verdict"]
                say(f"[{device}]   {mark} · checked {e['checked_values']:,} values · mismatch lower bound {e['bad_values']:,}")
            elif kind == "native_iteration" and e["iteration"] == 0:
                finding = "" if e["matched"] else " · numerical mismatch"
                say(f"[{device}] Native {e['kernel']}: observed {e['observed_sms']}/{e['sm_count']} logical SMs{finding}")
            elif kind == "native_done" and e.get("availability") != NATIVE_ENVIRONMENT_SKIP:
                say(f"[{device}] Native probes: {e['status']}")
            elif kind in {"fatal", "timeout"}:
                say(f"[{device}] Stage incomplete. Other selected GPUs can continue.")

        event.cancel_event = cancelled
        try:
            if args.cpu_demo:
                say("[cpu] Running up to three matrix probes as a software-only check.")
            else:
                say(f"[{device}] Running exact matrix and memory probes.")
            directory = out / f"card-{i + 1}" / "probes"
            run_worker({"mode": "probes", "device": device, "out": str(directory.resolve()),
                        "scenarios": groups, "iterations": iterations, "memory_roundtrip_mib": config.memory_roundtrip_mib,
                        "cpu_software_run": args.cpu_demo, "precisions": precisions,
                        "seed_budget_s": getattr(args, "seed_budget", None)}, event, timeout=probe_timeout)
            diagnosis_path = directory / "diagnosis.json"
            diagnosis = load_json(diagnosis_path) if diagnosis_path.is_file() else {
                "status": "INCOMPLETE", "reason": "PROBE_WORKER_FAILED", "probes": [],
            }
            card["diagnosis"] = diagnosis
            if args.cpu_demo:
                card["workflow_complete"] = (diagnosis.get("software_assessment") or {}).get("execution_complete", False)
            else:
                recovered = {check_label(r): r for r in diagnosis.get("probes", [])}
                for path in sorted(directory.rglob("result.json")):
                    row = load_json(path)
                    recovered[check_label(row)] = row
                rows = list(recovered.values())
                support = diagnosis.get("precision_paths")
                card_expected = expected
                if support is not None:  # unsupported paths are recorded, not counted as missing work
                    runnable = sum(s.get("support") == "SUPPORTED" for s in support if s.get("path") in precisions)
                    card_expected = n_specs * runnable + 1
                assessment = assess(rows, expected_total=card_expected)
                anomaly = diagnosis["status"] == "NUMERICAL_ANOMALY_DETECTED" or "diagnosis" in qualified_failure
                diagnosis.update(status="NUMERICAL_ANOMALY_DETECTED" if anomaly else assessment["status"],
                                 assessment=assessment, probes=rows, reference_sha256=reference.REFERENCE_SHA256,
                                 provenance="exact_integer_contract")
                if anomaly and not assessment["failed_probes"]:
                    diagnosis.update(reason="QUALIFIED_FAILURE_EVENT_EVIDENCE_INCOMPLETE", evidence_complete=False)
                card["workflow_complete"] = assessment["execution_complete"]
                if n_specs and support is not None and runnable == 0:
                    card["workflow_complete"] = False  # matrix probes requested but none could run
                    if diagnosis["status"] == "NO_ANOMALY_OBSERVED":
                        diagnosis.update(status="INCOMPLETE", reason="NO_SUPPORTED_PRECISION_PATH")
            checkpoint()

            if args.no_native:
                card["native"] = {"status": "INCOMPLETE", "reason": "SKIPPED_BY_USER", "availability": "DISABLED_BY_USER", "kernels": []}
            elif not args.cpu_demo:
                active_phase = "native"
                say(f"[{device}] Running native logical-SM probes.")
                directory = out / f"card-{i + 1}" / "native"
                run_worker({"mode": "native", "device": device, "out": str(directory.resolve()), "blocks": config.native_blocks,
                            "iterations": config.native_iterations}, event, timeout=config.worker_timeout)
                native_path = directory / "native.json"
                native = load_json(native_path) if native_path.is_file() else {
                    "status": "INCOMPLETE", "reason": "NATIVE_WORKER_FAILED", "kernels": [],
                }
                card["native"] = native
                native_failed = any(k.get("arithmetic_verdict") == "FAIL_NUMERICAL" for k in native.get("kernels", []))
                if native_failed:
                    native["status"] = "NUMERICAL_ANOMALY_DETECTED"
                if native.get("availability") == NATIVE_ENVIRONMENT_SKIP and not native_failed:
                    # Optional channel unavailable here: say so, keep matrix/memory conclusions.
                    say(f"[{device}] Native probes {native_status_text(native)}. Matrix and memory results stand.")
                else:
                    card["workflow_complete"] &= native.get("execution_complete", native["status"] == "NO_ANOMALY_OBSERVED")
        except Exception as exc:
            card["workflow_complete"] = False
            card["worker_error_type"] = type(exc).__name__
        finally:
            for phase in qualified_failure:
                card[phase] = {**(card.get(phase) or {}), "status": "NUMERICAL_ANOMALY_DETECTED"}
            checkpoint()

    try:
        pool = ThreadPoolExecutor(max_workers=min(parallel, len(names)))
        futures = [pool.submit(run_card, i, device) for i, device in enumerate(names)]
        try:
            for future in futures:
                future.result()
        except BaseException:
            cancelled.set()
            for future in futures:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        chosen = args.pack
        if download:
            chosen = download.state.path or cached_pack(config.pack_cache, config.public_keys, config.max_pack_bytes)
        if chosen:
            say("\nRunning the signed numerical pack as additional evidence.")
            for i, card in enumerate(report["cards"]):
                directory = out / f"card-{i + 1}" / "pack"
                qualified_failure = False

                def pack_event(e):
                    nonlocal qualified_failure
                    qualified_failure |= e.get("qualified") is True and e.get("matched") is False

                job = {"mode": "check", "device": card["local_device"], "out": str(directory.resolve()),
                       "pack": str(Path(chosen).resolve()), "public_keys": config.public_keys,
                       "max_pack_bytes": config.max_pack_bytes, "max_probe_memory_mib": config.max_probe_memory_mib,
                       "max_probe_repeats": config.max_probe_repeats}
                result = {"status": "INCOMPLETE", "reason": "DETECTOR_WORKER_FAILED"}
                try:
                    run_worker(job, pack_event, timeout=config.worker_timeout)
                    if (directory / "diagnosis.json").is_file():
                        result = load_json(directory / "diagnosis.json")
                except Exception as exc:
                    result["reason"] = type(exc).__name__
                finally:
                    if qualified_failure:
                        result["status"] = "NUMERICAL_ANOMALY_DETECTED"
                    card["pack_diagnosis"] = result
                    if result["status"] == "INCOMPLETE":
                        card["workflow_complete"] = False
                    card["overall_status"] = overall_status(card)
                    save_json(out / "report.json", report)
        if download and download.state.session:
            save_json(out / "session.private.json", {**download.state.session, "api_url": config.api_url.rstrip("/")})
    finally:
        if download:
            download.stop()
        report["finished_at"] = timestamp()
        save_json(out / "report.json", report)
    from .html_report import render_report
    render_report(report, out / "report.html")
    display_report(report)
    say(f"Local results saved to {out}. Open report.html to view.")
    if research_enabled:
        from . import telemetry
        try:
            state = telemetry.prepare_auto(out, report, cards)
            state["endpoint"] = config.telemetry_url.rstrip("/")
            save_json(out / "research.private.json", state)
            telemetry.transmit(out, config)
            say("Minimal research summary received. Receipt and withdrawal credentials are saved locally in research.private.json.")
        except Exception as exc:
            say(f"Research summary not uploaded ({type(exc).__name__}). Use research retry to retry explicitly.")
        if not args.no_share_prompt and sys.stdin.isatty():
            research_dialog(out, config)

    if args.cpu_demo:
        return 0 if all(c["workflow_complete"] and c["diagnosis"]["software_assessment"]["status"] == "NO_ANOMALY_OBSERVED"
                        for c in report["cards"]) else 2
    codes = [c["overall_status"] for c in report["cards"]]
    return 1 if "NUMERICAL_ANOMALY_DETECTED" in codes else (2 if any(c != "NO_ANOMALY_OBSERVED" for c in codes) else 0)


def accelerators_present():
    """Accelerator platforms JAX could use, found WITHOUT initialising JAX. A TPU accepts one process at a time:
    calling jax.devices('tpu') in the parent would take the TPU, and the worker would then fail with
    'The TPU is already in use by process ...'. Evidence used here: TPU device nodes or TPU VM
    environment variables with libtpu installed; nvidia-smi with a JAX CUDA plugin installed."""
    import glob
    import importlib.util
    import os
    import shutil
    found = []
    has = lambda name: importlib.util.find_spec(name) is not None  # noqa: E731
    tpu_nodes = glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*")
    tpu_env = any(os.environ.get(v) for v in ("TPU_ACCELERATOR_TYPE", "TPU_NAME", "TPU_WORKER_ID"))
    if (tpu_nodes or tpu_env) and (has("libtpu") or has("libtpu_nightly")):
        found.append("tpu")
    if shutil.which("nvidia-smi") and any(has(p) for p in ("jax_cuda12_plugin", "jax_cuda13_plugin", "jax_cuda_plugin")):
        found.append("gpu")
    return found


def jax_platform_warning(device):
    """A prominent notice when JAX runs on CPU although an accelerator platform is available (detected
    without initialising JAX, so the worker can still use the device)."""
    if device != "cpu":
        return None
    found = accelerators_present()
    if not found:
        return None
    return (f"WARNING: running on the JAX CPU platform although {' and '.join(found).upper()} appears to be available on this "
            f"machine. These results describe XLA on CPU, not the accelerator. Use --device {found[0]} to check the accelerator.")


def require_mlx():
    import importlib.util
    if importlib.util.find_spec("mlx") is None:
        raise RuntimeError("The MLX backend needs Apple MLX, which is an optional extra for Apple silicon: "
                           "python -m pip install 'aritheia[mlx]'")


def mlx_platform_warning(device):
    """The same notice as for JAX when MLX runs on its CPU device although the Apple GPU is available."""
    if device != "cpu":
        return None
    try:
        import mlx.core as mx
        available = bool(mx.metal.is_available())
    except Exception:
        return None
    if not available:
        return None
    return ("WARNING: running on MLX's CPU device although the Apple GPU is available on this machine. These results describe "
            "MLX on CPU, not the GPU. Use --device gpu to check the GPU.")


def require_jax():
    import importlib.util
    if importlib.util.find_spec("jax") is None:
        raise RuntimeError("The JAX backend needs JAX, which is an optional extra: python -m pip install 'aritheia[jax]'. "
                           "For TPU, install JAX with libtpu as described in the JAX installation guide.")


def stack_check(args):
    """Matrix probes through PyTorch on cpu/mps. Separate from `check` on purpose: no GPU
    selection, no consent prompt, no research upload, no network."""
    from .capabilities import execution_stack, timestamp, build_id
    from .exact import assess, parse_precisions, check_label
    from . import coverage as coverage_table
    import os
    import platform
    config = Config.read(args.config)
    iterations = config.iterations if args.iterations is None else args.iterations
    if not 1 <= iterations <= reference.ITERATIONS:
        raise ValueError(f"--iterations must be in 1..{reference.ITERATIONS}")
    doc = reference.load()
    groups = reference.parse_groups(doc, "all" if args.probe_groups is None else args.probe_groups)
    if not groups:
        raise ValueError("stack-check requires at least one matrix probe group")
    precisions = parse_precisions(args.precisions)
    n_specs = len(reference.select(doc, groups, iterations))
    jax = args.backend in ("jax", "mlx")  # Accelerator backends
    if args.backend == "mlx":
        require_mlx()
        if args.device not in ("gpu", "cpu"):
            raise ValueError("With --backend mlx, --device must be gpu or cpu")
        notice = mlx_platform_warning(args.device)
        if notice:
            say(notice)
    elif jax:
        require_jax()
    elif args.device.strip().lower().startswith("cuda"):
        raise ValueError("With --backend torch, NVIDIA GPUs use `aritheia check`; stack-check takes cpu, mps or another "
                         "PyTorch device name")
    elif args.device not in ("cpu", "mps"):  # Any other PyTorch device name, validated, as a software-stack check
        from .backends import check_torch_device, PASSTHROUGH_NOTE
        args.device = check_torch_device(args.device)
        say("Note: " + PASSTHROUGH_NOTE + ".")
    if jax and args.backend == "jax" and args.device not in ("cpu", "gpu", "tpu", "default"):
        raise ValueError("With --backend jax, --device is the JAX platform: cpu, gpu, tpu or default")
    if not jax and args.device == "mps":
        import torch
        if not torch.backends.mps.is_available():
            raise RuntimeError("The MPS backend is not available in this PyTorch environment")
    modes = (["compiled", "eager"] if args.backend == "mlx" else ["jit", "eager"]) if jax else None
    out = args.out or Path("runs") / ("stack-" + uuid.uuid4().hex[:10])
    if out.exists():
        raise FileExistsError("Output directory already exists; refusing overwrite: " + str(out))
    out.mkdir(mode=0o700, parents=True)
    if args.backend == "mlx":
        label = f"Software-stack check (MLX {args.device} device, compiled and eager); not an NVIDIA hardware result"
        model = f"MLX {args.device} device"
    elif jax:
        label = f"Software-stack check (JAX {args.device} platform, jit and eager); not an NVIDIA hardware result"
        model = f"JAX {args.device} platform"
    else:
        label = "Software-stack check (PyTorch " + args.device.upper() + " backend); not an NVIDIA hardware result"
        model = {"cpu": f"CPU ({platform.machine()}) via PyTorch", "mps": "Apple GPU via PyTorch MPS"}.get(
            args.device, f"PyTorch device {args.device} (passthrough)")
    report = {"schema": "aritheia.stack-check.v1", "schema_version": __import__("agrel_public.report_schema", fromlist=["VERSIONS"]).VERSIONS["aritheia.stack-check.v1"],
              "kind": "software_stack", "label": label,
              "run_id": uuid.uuid4().hex, "client_version": __version__, "cpu_demo": False,
              "started_at": timestamp(), "environment": execution_stack(), "build_id": build_id(),
              "selection": dict(requested=groups, selected=groups, excluded=[]),
              "reference": {"version": doc["version"], "sha256": reference.REFERENCE_SHA256,
                            "contract": doc["contract"], "iterations": iterations},
              "matrix_precisions": {"requested": precisions, "selection": args.precisions or "all",
                                    "layer": f"user_call_{args.backend}" if jax else "user_call_pytorch", "exec_modes": modes},
              "backend": args.backend,
              "cards": [{"model": model, "memory_mib": 0, "core_clock_mhz": None, "local_device": (args.backend + ":" if jax else "") + args.device,
                         "scenarios": [], "diagnosis": {"status": "INCOMPLETE", "reason": "NOT_STARTED"}, "native": None,
                         "overall_status": "INCOMPLETE", "workflow_complete": False}]}
    card = report["cards"][0]
    anomalous = set()
    say(f"{edition_banner(__version__)} · {label}")
    seeds_txt = (f"the first of {iterations} seeds, then as many as fit in {args.seed_budget:.0f} s,"
                 if getattr(args, "seed_budget", None) is not None else f"{iterations} seeds")
    say(f"{n_specs} matrix probes × {seeds_txt} on {', '.join(precisions)}. No memory or native probes; no network.")

    def event(e):
        if e.get("qualified") is True and e.get("matched") is False and e.get("precision"):
            anomalous.add(e["precision"])
        if e.get("event") == "probe_start" and e.get("index", 1) % 17 == 1:
            say(f"[{args.device}] [{e['index']}/{e['total']}] {e.get('precision')} {e['probe']}")
        elif e.get("event") == "probe_done" and e.get("verdict") != "PASS_OBSERVED":
            say(f"[{args.device}]   {e.get('precision')} {e['probe']}: {e['verdict']} · mismatch lower bound {e['bad_values']:,}")
        elif e.get("event") in ("fatal", "timeout"):
            say(f"[{args.device}] Stage incomplete ({e.get('event')}).")

    directory = out / "card-1" / "probes"
    try:
        run_worker({"mode": "probes", "software_stack": True, "device": "cpu" if jax else args.device, "out": str(directory.resolve()),
                    "scenarios": groups, "iterations": iterations, "precisions": precisions,
                    "seed_budget_s": getattr(args, "seed_budget", None), "backend": args.backend, "platform": args.device, "x64": bool(args.x64),
                    "threads": max(1, min(8, os.cpu_count() or 4))},
                   event, timeout=config.worker_timeout * max(1, len(groups)) * len(precisions) * (2 if jax else 1))
    finally:
        path = directory / "diagnosis.json"
        diagnosis = load_json(path) if path.is_file() else {"status": "INCOMPLETE", "reason": "PROBE_WORKER_FAILED", "probes": []}
        rows = {check_label(r): r for r in diagnosis.get("probes", [])}
        for p in sorted(directory.rglob("result.json")):
            row = load_json(p)
            rows[check_label(row)] = row
        support = diagnosis.get("precision_paths") or []
        runnable = sum(s.get("support") == "SUPPORTED" for s in support)
        a = assess(list(rows.values()), expected_total=n_specs * (runnable if support else len(precisions)) * (len(modes) if modes else 1))
        if jax and diagnosis.get(args.backend):
            report[args.backend] = diagnosis[args.backend]
        status = "NUMERICAL_ANOMALY_DETECTED" if (a["status"] == "NUMERICAL_ANOMALY_DETECTED" or anomalous) else a["status"]
        if runnable == 0 and status != "NUMERICAL_ANOMALY_DETECTED":
            status = "INCOMPLETE"
        diagnosis.update(probes=list(rows.values()), assessment=a, software_assessment=a, status=status)
        card.update(diagnosis=diagnosis, overall_status=status,
                    workflow_complete=a["execution_complete"] and runnable > 0)
        card["coverage"] = coverage_table.build(card, environment=report["environment"], precisions=precisions,
                                                n_specs=n_specs, software_stack=True, anomalous_paths=anomalous, exec_modes=modes)
        if jax and diagnosis.get("stack"):
            card["coverage"]["software"].update({k: diagnosis["stack"].get(k) for k in ("jax", "jaxlib", "libtpu", "platform", "xla_flags",
                                                                                         "x64_enabled", "default_matmul_precision", "mlx",
                                                                                         "mlx_metal", "macos") if k in diagnosis["stack"]})
        report["finished_at"] = timestamp()
        save_json(out / "report.json", report)
    from .html_report import render_report
    render_report(report, out / "report.html")
    display_report(report)
    say(f"Local results saved to {out}. This is a software-stack check, not a GPU hardware check.")
    return 1 if card["overall_status"] == "NUMERICAL_ANOMALY_DETECTED" else (0 if card["overall_status"] == "NO_ANOMALY_OBSERVED" else 2)


def one_target(spec: str):
    """(device name, model, software_stack, Device|None) for long-run and consistency runs."""
    import platform
    spec = spec.strip().lower()
    from .backends import torch_device_kind, check_torch_device, PASSTHROUGH_NOTE
    if torch_device_kind(spec) == "passthrough":  # Any other PyTorch device name, as a software-stack check
        spec = check_torch_device(spec)
        say("Note: " + PASSTHROUGH_NOTE + ".")
        return spec, f"PyTorch device {spec} (passthrough, not validated by this project)", True, None
    if spec in ("cpu", "mps"):
        if spec == "mps":
            import torch
            if not torch.backends.mps.is_available():
                raise RuntimeError("The MPS backend is not available in this PyTorch environment")
        model = f"CPU ({platform.machine()}) via PyTorch" if spec == "cpu" else "Apple GPU via PyTorch MPS"
        return spec, model, True, None
    devices = select_devices(inventory(), spec)
    if len(devices) != 1:
        raise ValueError("Select exactly one device")
    return devices[0].name, devices[0].model, False, devices[0]


def soak(args):
    import secrets
    import time as _time
    from .capabilities import execution_stack, timestamp, build_id
    from .exact import parse_precisions
    from . import random_probes as rp
    config = Config.read(args.config)
    precisions = parse_precisions(args.precisions)
    kinds = list(rp.KINDS) if args.data.strip() == "all" else [k.strip() for k in args.data.split(",") if k.strip()]
    unknown = [k for k in kinds if k not in rp.KINDS]
    if unknown or not kinds:
        raise ValueError("Unknown data kinds: " + ", ".join(unknown or ["none"]) + ". Choose from all, " + ", ".join(rp.KINDS))
    kinds = [k for k in rp.KINDS if k in kinds]
    if args.duration is not None and args.rounds is not None:
        raise ValueError("Use either --duration or --rounds")
    duration = rp.parse_duration(args.duration) if args.duration is not None else None
    rounds = None if duration else (100 if args.rounds is None else args.rounds)
    if rounds is not None and not 1 <= rounds <= 10_000_000:
        raise ValueError("--rounds must be 1..10000000")
    if args.start_round < 0:
        raise ValueError("--start-round must be >= 0")
    seed = args.seed if args.seed is not None else secrets.randbelow(2 ** 63)
    if not 0 <= seed < 2 ** 63:
        raise ValueError("--seed must be in 0..2^63-1")
    max_gpu_mem = rp.parse_bytes(args.max_gpu_mem) if args.max_gpu_mem is not None else None
    fraction = rp.DEFAULT_GPU_MEM_FRACTION if args.gpu_mem_fraction is None else args.gpu_mem_fraction
    if not 0.05 <= fraction <= 0.9:
        raise ValueError("--gpu-mem-fraction must be 0.05..0.9")
    notice = None
    if args.backend == "mlx":
        require_mlx()
        if args.device not in ("gpu", "cpu"):
            raise ValueError("With --backend mlx, give --device: gpu or cpu")
        device, model, software_stack, card = f"mlx:{args.device}", "MLX device", True, None
        notice = mlx_platform_warning(args.device)
        if notice:
            say(notice)
    elif args.backend == "jax":
        require_jax()
        if args.device is None:
            raise ValueError("With --backend jax, give --device: cpu, gpu, tpu or default")
        device, model, software_stack, card = f"jax:{args.device}", "JAX platform", True, None
        notice = jax_platform_warning(args.device)
        if notice:
            say(notice)
    else:
        device, model, software_stack, card = one_target(args.device or "cuda:0")
    contribute_ok = __import__("agrel_public.contribution", fromlist=["data_consent"]).data_consent(
        args, config, interactive=sys.stdin.isatty(), ask=yes, say=say, software_stack=software_stack)
    out = args.out or Path("runs") / ("soak-" + uuid.uuid4().hex[:10])
    if out.exists():
        raise FileExistsError("Output directory already exists; refusing overwrite: " + str(out))
    out.mkdir(mode=0o700, parents=True)
    report = {"schema": "aritheia.soak.v1", "schema_version": __import__("agrel_public.report_schema", fromlist=["VERSIONS"]).VERSIONS["aritheia.soak.v1"],
              "kind": "software_stack" if software_stack else "gpu",
              "run_id": uuid.uuid4().hex, "client_version": __version__, "started_at": timestamp(),
              "environment": execution_stack(), "build_id": build_id(), "generator": rp.GENERATOR,
              "seed": seed, "start_round": args.start_round, "requested": {"duration_s": duration, "rounds": rounds,
              "data": kinds, "precisions": precisions, "max_gpu_mem_bytes": max_gpu_mem, "gpu_mem_fraction": fraction},
              "device": {"local_device": device, "model": model, "memory_mib": card.memory_mib if card else 0,
                         "compute_capability": card.compute_capability if card else None},
              "statement": ("Software-stack check, not an NVIDIA hardware result. " if software_stack else "") +
                           "PASS means every listed round on that data kind and precision path matched its exact int64 host "
                           "answer with the recorded software versions. It is not a statement that the device is fault-free.",
              "result": None}
    from .capabilities import architecture_note
    arch = architecture_note(card.compute_capability) if card is not None else None
    if arch:
        report["architecture_note"] = arch
    save_json(out / "report.json", report)
    say(f"{edition_banner(__version__)} · long-run random exact probes on {device} ({model})"
        + (" · software-stack check, not an NVIDIA hardware result" if software_stack else ""))
    if arch:
        say("Note: " + arch)
    say(f"Seed {seed}; data {', '.join(kinds)}; precisions {', '.join(precisions)}; "
        + (f"duration {args.duration}" if duration else f"{rounds} rounds") + ". No network.")
    last = {"t": _time.monotonic()}
    skipped = {"n": 0}

    def event(e):
        if e.get("event") != "soak_round":
            return
        if e["status"] == "SKIPPED_MEMORY":
            skipped["n"] += 1
            if skipped["n"] in (1, 10) or skipped["n"] % 100 == 0:
                say(f"[{device}] round {e['round']} skipped: estimated memory exceeds the allowed share of free GPU memory "
                    f"({skipped['n']} skipped so far)")
        elif e["status"] != "PASS_OBSERVED":
            say(f"[{device}] round {e['round']} {e['kind']} {e['precision']} {'×'.join(map(str, e['shape']))}: "
                f"{e['status']} · bad values {e['bad_values']:,}")
        if _time.monotonic() - last["t"] >= 60 or e["done"] in (1, 10, 100) or e["done"] % 500 == 0:
            last["t"] = _time.monotonic()
            say(f"[{device}] {e['done']} rounds done (latest: {e['kind']} {e['precision']})")

    directory = out / "soak"
    measure_allow = 300 if getattr(args, "level", "standard") == "quick" else 1200  # the precision measurements first
    timeout = ((duration + 600) if duration else (300 + 30 * rounds)) + measure_allow
    try:
        run_worker({"mode": "soak", "device": device, "out": str(directory.resolve()), "seed": seed, "kinds": kinds,
                    "precisions": precisions, "rounds": rounds, "duration_s": duration, "start_round": args.start_round,
                    "backend": args.backend, "platform": device.split(":", 1)[1] if args.backend in ("jax", "mlx") else None, "x64": bool(args.x64),
                    "max_gpu_mem": max_gpu_mem, "gpu_mem_fraction": fraction,
                    "threads": max(1, min(8, __import__("os").cpu_count() or 4)),
                    "throughput": getattr(args, "throughput", "off"), "level": getattr(args, "level", "standard")}, event,
                   timeout=timeout)
    finally:
        path = directory / "soak.json"
        result = load_json(path) if path.is_file() else {"status": "INCOMPLETE", "stop_reason": "SOAK_WORKER_FAILED", "cells": {}}
        werr = worker_error_text(directory)  # Say why the worker stopped, never leave empty headings
        if werr:
            result["worker_error"] = werr
            say("Soak worker failed: " + werr)
        if result.get("status") == "RUNNING":
            result.update(status="NUMERICAL_ANOMALY_DETECTED" if result.get("rounds_failed") else "INCOMPLETE",
                          stop_reason=result.get("stop_reason") or "INTERRUPTED_OR_TIMEOUT")
        report.update(result=result, finished_at=timestamp(), platform_warning=notice)
        save_json(out / "report.json", report)
    from .html_report import render_soak
    render_soak(report, out / "report.html")
    display_soak(report)
    say(f"Local results saved to {out}. Replay any failure offline with: aritheia replay <failure folder>")
    status = result["status"]
    if contribute_ok and not software_stack and card is not None:  # Data contribution (CUDA only)
        from .contribution import contribute, failure_records, soak_record
        from .telemetry import device_hash
        try:
            pseudonym = device_hash(card._identity)
            failures = []
            for f in sorted((directory / "failures").glob("*/first_failure.json"))[:8]:
                meta = load_json(f)
                failures.append({**meta, "bad_values": meta.get("output_bad_values")})
            fails = failure_records("soak", failures, card, pseudonym, __version__, report.get("environment"))
            contribute(out, config, [soak_record(report, card, pseudonym)], fails, args=args,
                       interactive=sys.stdin.isatty(), ask=yes, say=say)
        except ValueError as exc:
            say(f"Data contribution not prepared: {exc}")
    return status_exit_code(status)


def status_exit_code(status):
    """1 anomaly (or needs attention), 2 incomplete, 3 only known software-stack issues, 0 no anomaly observed."""
    if status in ("NUMERICAL_ANOMALY_DETECTED", "NEEDS_ATTENTION"):
        return 1
    if status == "KNOWN_SOFTWARE_STACK_ISSUE":
        from .known_issues import EXIT_KNOWN
        return EXIT_KNOWN
    return 0 if status == "NO_ANOMALY_OBSERVED" else 2


def display_known_issues(groups, say=None):
    """Each matched entry of docs/KNOWN_SOFTWARE_STACK_ISSUES.md, with its count, versions and first example."""
    say = say or globals()["say"]
    for entry, g in (groups or {}).items():
        f = g.get("first", {})
        say(f"  KNOWN SOFTWARE-STACK ISSUE {entry} ({g.get('section')}): {g.get('count')} case(s). {g.get('title')}. "
            f"{g.get('summary')} Versions: {g.get('versions')}. First: {f.get('detail')}")


def display_attribution(attr, say=None):
    """One small table per attributed failure: device / path / runs / failed / bitwise identical, then the
    conclusion and its basis."""
    say = say or globals()["say"]
    if not attr or not attr.get("cases"):
        if attr and attr.get("error"):
            say(f"  Attribution could not run: {attr['error']}")
        return
    lim = attr.get("limits") or {}
    say(f"  Attribution of failures ({attr.get('attributed')} attributed, {attr.get('inherited')} by their group; limits "
        f"{lim.get('per_group')} per group, {lim.get('total')} in all; other device: {attr.get('other_device') or 'none'}):")
    for c in attr["cases"]:
        where = (f"round {c['round']} {c['precision_path']} shape {c.get('shape')}" if "round" in c
                 else f"{c.get('op')} [{c.get('mode')}] {c.get('params')}")
        say(f"    {where}: {c['class']}")
        w = max([14] + [len(str(t["path"])) for t in c.get("table", [])])
        say(f"      {'role':<13} {'device':<8} {'path':<{w}} {'runs':>4} {'failed':>6}  bitwise identical")
        for t in c.get("table", []):
            ident = "-" if t["bitwise_identical"] is None else ("yes" if t["bitwise_identical"] else "no")
            say(f"      {t['role']:<13} {str(t['device']):<8} {str(t['path']):<{w}} {t['runs']:>4} {t['failed']:>6}  {ident}")
        say(f"      basis: {c['basis']}")


def worker_error_text(directory):
    """'Type: message (see .../worker_error.json)' when a worker wrote worker_error.json, else None."""
    from pathlib import Path as _P
    p = _P(directory) / "worker_error.json"
    if not p.is_file():
        return None
    try:
        e = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"see {p}"
    where = (" at " + " < ".join(reversed(e.get("where") or []))) if e.get("where") else ""
    return f"{e.get('error_type', 'Error')}: {e.get('message', '')}{where} (see {p})"


def display_throughput(tp, say=None):
    """Observed throughput per precision path; recorded only. Stored in base units, shown in TFLOP/s
    (and PFLOP/s from 1,000 TFLOP/s on)."""
    from .throughput import format_per_watt, format_rate
    say = say or globals()["say"]
    if not tp:
        return
    if tp.get("error"):
        say(f"  Throughput not recorded: {tp['error']}")
        return
    peak = tp.get("peak") or []
    if peak:
        say(f"  Throughput{(' on ' + tp['model']) if tp.get('model') else ''} (peak of an adaptive size sweep; {tp.get('counting')}):")
        say(f"    {'path':<14} {'peak':>26} {'at size':>9} {'spread':>7} {'kernels':<12} {'power':>7} {'temp':>5} {'per watt':>16}")
        for r in peak:
            if r.get("not_supported"):
                say(f"    {r['path']:<14} not supported: {r['not_supported']}")
            elif r.get("error"):
                say(f"    {r['path']:<14} not measured: {r['error']}")
            else:
                n = r["peak_shape"][0]
                pw = f"{r['power_w']:.0f} W" if r.get("power_w") else "-"
                tc = f"{r['temperature_c']:.0f} C" if r.get("temperature_c") is not None else "-"
                per_w = format_per_watt(r.get("per_watt"), r["unit"])
                say(f"    {r['path']:<14} {format_rate(r['peak_per_s'], r['unit']):>26} {n:>9} "
                    f"{(r.get('spread') or 0):>7.1%} {r.get('kernel_class', '-'):<12} {pw:>7} {tc:>5} {per_w:>16}"
                    + (f"  ({r['note']})" if r.get("note") else ""))
    rows = tp.get("rows", [])
    if rows:
        say(f"  Throughput at fixed sizes (median of >= {tp.get('repeats')} after {tp.get('warmup')} warm-up calls):")
    for r in rows:
        if "error" in r:
            say(f"    {r.get('op'):7s} {r['path']:5s} {r['size']:6s} not measured: {r['error']}")
            continue
        say(f"    {r.get('op'):7s} {r['path']:5s} {r['size']:6s} {format_rate(r['median_per_s']):>22} "
            f"(min {format_rate(r['min_per_s'])}, max {format_rate(r['max_per_s'])})" + (f" · {r['note']}" if r.get("note") else ""))
    st = tp.get("device_state") or {}
    if st.get("available"):
        say("    device state before the sweep: " + ", ".join(f"{k} {v}" for k, v in st.items() if k != "available" and v is not None))
        if st.get("other_processes"):
            say(f"    note: {st['other_processes']} other process(es) were using this card")
    else:
        say(f"    device state: unknown ({st.get('reason')})")
    say("    " + tp.get("statement", ""))


def display_soak(report):
    r = report.get("result") or {}
    say("\n── Long-run random probe results ──")
    if r.get("headline"):  # So that a reader of the first line cannot take a known stack issue for a fault
        say(r["headline"])
    say(f"{report['device']['local_device']} · {report['device']['model']} | {r.get('rounds_completed', 0)} rounds | "
        f"failed {r.get('rounds_failed', 0)} | known stack issue {r.get('rounds_known_issue', 0)} | errors {r.get('rounds_error', 0)} | skipped for memory {r.get('rounds_skipped_memory', 0)} | "
        f"{r.get('status')} ({r.get('stop_reason')})")
    st = r.get("stack") or {}
    if st.get("cublas") or st.get("cublas_package"):  # Platform line with the full cuBLAS version
        say(f"  platform: compute capability {st.get('compute_capability')} · cuBLAS {st.get('cublas')}"
            + (f" (package {st['cublas_package']})" if st.get("cublas_package") else ""))
    if st.get("known_issue_hint"):
        say(f"  KNOWN ISSUE ({st['known_issue_hint']['entry']}): {st['known_issue_hint']['text']}")
    for s in r.get("precision_paths", []):
        if s.get("support") != "SUPPORTED":
            say(f"  {s['path']:<5} not supported ({s.get('reason')})")
        elif s.get("reason"):  # Supported, but its smoke probe failed; the rounds ran and report their own outcome
            say(f"  {s['path']:<5} supported, but {s['reason']}")
    display_known_issues(r.get("known_issues"))
    display_attribution(r.get("attribution"))
    display_throughput(r.get("throughput"))
    for key, g in (r.get("fp4_errors") or {}).items():  # Every distinct FP4 problem of this run, with its count
        f = g.get("first", {})
        say(f"  FP4 error {key}: {g['count']} round(s), first round {f.get('round')} shape {f.get('shape')}: "
            f"{f.get('type')}: {f.get('message', '')[:300]} (at {' <- '.join(reversed(f.get('frames', [])[-3:]))})")
    for s in r.get("unsupported_pairs", []):
        say(f"  {s['kind']} on {s['precision_path']}: not supported on this backend ({s.get('reason')})")
    for key, c in sorted((r.get("cells") or {}).items()):
        mode = f" [{c['exec_mode']}]" if c.get("exec_mode") else ""
        say(f"  {c['kind']:<14} {c['precision_path'] + mode:<13} {c['rounds']:>7} rounds · passed {c['passed']} · failed {c['failed']} · errors {c['errors']}"
            + (f" · known stack issue {c['known_issue']}" if c.get("known_issue") else "")
            + (f" · not applicable {c['not_applicable']}" if c.get("not_applicable") else "")
            + (f" · skipped for memory {c['skipped_memory']}" if c.get("skipped_memory") else ""))
    software = report.get("kind") == "software_stack"
    for a in r.get("attention") or []:  # No hardware wording on a software-stack check (TorchTPU, MPS, CPU)
        say(f"  NEEDS ATTENTION on {a['path']}: " + "; ".join(a["reasons"]) +
            (". The platform's arithmetic on this path does not behave like one fixed format; this is a software-stack check, so it says nothing about hardware; the path's bounds were kept as declared" if software else ". This cannot be told apart from a hardware fault; re-check with `aritheia check`."))
    rej = r.get("lowp_rejected")
    if rej:
        nonzero = {dim: {k: v for k, v in d["mod32"].items() if k != "0"} for dim, d in rej["dims"].items()}
        say(f"  rejected low-precision shapes: {rej['count']} rounds; residues mod 32 other than 0 per dimension (m, k, n): {nonzero}; "
            f"examples (m, k, n): {rej['examples'][:6]}")
    for e in (r.get("error_samples") or [])[:3]:
        say(f"  {e['status'].lower().replace('_', ' ')} (round {e['round']}, {e['precision_path']}, shape {e['shape']}): {e['error']}")
    if r.get("host_to_device_time_ratio") is not None:
        say(f"  Host answer time {r['host_seconds']} s vs device time {r['device_seconds']} s (ratio {r['host_to_device_time_ratio']})")
    if r.get("host_bound_warning"):
        say("  NOTE: " + r["host_bound_warning"])
    say(report.get("statement", ""))
    if report.get("platform_warning"):
        say(report["platform_warning"])


def detail_manifest(out):
    from .telemetry import detailed
    report = load_json(out / 'report.json')
    contribution=out/'contribution'
    contribution.mkdir(mode=0o700,exist_ok=True)
    rows=[]
    import hashlib
    for i,card in enumerate(report['cards']):
        payload=detailed(card)
        path=contribution/f'research-detail-{i+1}.json'
        save_json(path,payload)
        rows.append({'file':path.name,'sha256':hashlib.sha256(canonical(payload)).hexdigest(),'bytes':len(canonical(payload))})
    manifest={'files':rows}
    save_json(contribution/'manifest.json',manifest)
    (contribution/'README.txt').write_text(
        'Aritheia contribution preview. These files stay local until you explicitly confirm upload.\n'
        'They contain whitelisted numerical probe and logical-SM summaries, not arbitrary logs or raw GPU UUIDs.\n',
        encoding='utf-8')
    return hashlib.sha256(canonical(manifest)).hexdigest()


def research_dialog(out, config):
    from .telemetry import transmit
    try:
        sha=detail_manifest(out)
        say("Contribution preview saved to: "+str(out/'contribution'))
        say("Review the JSON, manifest and README in this directory. They contain probe summaries, selected numerical values and logical-SM counts, not arbitrary raw logs or tensors.")
        contact=None
        if yes("Would you like to optionally provide an email for research contact or a name for acknowledgment?"):
            email=input("Research contact email (optional): ").strip()
            name=input("Acknowledgment name (optional): ").strip()
            contact={'name':name or None,'email':email or None,
                     'allow_contact':bool(email) and yes("Allow research contact about this contribution at this email?"),
                     'acknowledge':bool(name) and yes("Allow public acknowledgment under this name after review?")}
            if not contact['allow_contact']: contact['email']=None
            if not contact['acknowledge']: contact['name']=None
            if not (contact['email'] or contact['name']): contact=None
        say("Contribution manifest SHA-256: "+sha)
        if yes("After reviewing contribution/, upload the detailed research JSON? Declining does not affect use"):
            transmit(out,config,detail=True,confirmed_detail_sha=sha,contact=contact)
    except Exception as exc:
        say(f"Optional contribution incomplete ({type(exc).__name__}); Local test results are unaffected.")


def legacy_distribution_warning():
    """Both the old `computeproof` and the new `aritheia` distribution ship the same import
    packages; uninstalling either one would remove files the other needs."""
    import importlib.metadata as md
    try:
        old = md.version("computeproof")
    except md.PackageNotFoundError:
        return None
    try:
        md.version("aritheia")
    except md.PackageNotFoundError:
        return None
    return (f"Both the old 'computeproof' ({old}) and the new 'aritheia' distribution are installed in this environment. "
            "They contain the same modules: run 'python -m pip uninstall computeproof aritheia', then reinstall aritheia.")


def doctor(args):
    Config.read(args.config)
    warning = legacy_distribution_warning()
    if warning:
        say("Warning: " + warning)
    # The checks that do not need PyTorch come first, so an environment without it still gets them
    from . import reference
    reference_ok = True
    try:
        doc = reference.load()
        from .native_smid import frozen_reference
        frozen_reference()
        say(f"Exact reference {doc['version']}: {len(doc['probes'])} probes x {doc['iterations']} seeds; SHA-256 verified.")
    except Exception as e:
        reference_ok = False
        say(f"Exact reference unavailable: {type(e).__name__}: {e}")
    try:
        import torch  # noqa: F401
    except Exception:
        say(TORCH_MISSING)
        import shutil
        if shutil.which("nvidia-smi"):
            say("For an NVIDIA GPU with an older driver, install the PyTorch build that matches the driver from pytorch.org.")
        return 2
    cards = inventory()
    for d in cards:
        say(f"{d.name} · {d.model} · {d.memory_mib} MiB · {d.core_clock_mhz or 'unavailable'} MHz")
    if not cards:
        say("No CUDA GPU available; a CPU software run is not a GPU hardware test.")
    say("Indices follow CUDA_VISIBLE_DEVICES. Doctor does not change clocks, upload data or install drivers.")
    for d in cards:  # Say what a card lacks; it is not a reason for exit code 2 (check and run still run there)
        line = doctor_capability_line(d)
        if line:
            say(line)
    return 0 if cards and reference_ok else 2


def doctor_capability_line(device):
    """One line for a card below compute capability 8.0: what it lacks and what that means for the checks."""
    try:
        major = int(str(device.compute_capability).split(".")[0])
    except (TypeError, ValueError):
        return None
    if major >= 8:
        return None
    return (f"{device.name} (compute capability {device.compute_capability}) has no native BF16 or TF32 and cannot run "
            "the native SM-coverage probes (they need 8.0 or newer): those paths are reported as not supported; the "
            "other checks run.")


def report_command(folder):
    """Show the summary of a saved output folder (run, check, stack-check, soak, ops, consistency) as the command printed
    it. 0 when shown, 2 when the folder cannot be read."""
    from .sharing import UnknownFolder, folder_kind
    folder = Path(folder)
    try:
        kind, doc = folder_kind(folder)
    except UnknownFolder as exc:
        say(str(exc))
        return 2
    except (OSError, ValueError):
        say(f"{folder}: the report could not be read (not valid JSON, or not readable).")
        return 2
    try:
        if kind == "run":
            from .run_profiles import display_run
            display_run(doc, folder, say)
        elif kind in ("check", "stack-check"):
            display_report(doc)
        elif kind == "soak":
            display_soak(doc)
        elif kind == "ops":
            from .ops_cli import display as display_ops
            display_ops(doc)
        else:
            from .consistency import display_report as display_consistency
            display_consistency(doc, say)
    except (KeyError, TypeError, AttributeError, IndexError):
        say(f"{folder}: the {kind} report is incomplete or from a version this client cannot show.")
        return 2
    return 0


def reference_command(args):
    from . import reference
    if args.reference_command == "list":
        doc = reference.load()
        for s in doc["probes"]:
            say(f"{s['id']:<70} {s['layout']:<11} e={s['exponent']:+d} {s['precision']}")
        say("Matrix probe groups: " + ", ".join(reference.group_names(doc)))
        say(f"{len(doc['probes'])} probes × {doc['iterations']} seeds · {doc['version']} · sha256 {reference.REFERENCE_SHA256}")
        return 0
    if args.reference_command == "verify":
        def progress(i, n, pid):
            if i % 10 == 0:
                say(f"  [{i + 1}/{n}] {pid}")
        r = reference.verify(limit=args.limit, progress=progress, device=args.device)
        say(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if r["ok"] and r["pinned_match"] else 2
    return 2


TORCH_MISSING = ("PyTorch is not installed in this Python environment. Install it with: pip install torch (or activate the "
                 "environment that has your PyTorch), then run `aritheia doctor`.")


def needs_torch(args):
    """Commands (and backends) that run checks through PyTorch."""
    if args.command in ("run", "check", "guided"):
        return True
    if args.command in ("soak", "stack-check") or (args.command == "ops" and not getattr(args, "list", False)):
        return getattr(args, "backend", "torch") == "torch"
    return args.command == "consistency" and getattr(args, "consistency_command", None) == "run"


def torch_problem():
    """None when PyTorch can be imported, else the one line to print."""
    try:
        import torch  # noqa: F401
    except Exception:
        return TORCH_MISSING
    return None


DEFAULT_DEVICE_HELP = ("cuda:N, several as cuda:0,cuda:1, or all. Default: cuda:0, chosen like `aritheia run` and named "
                       "in the first line; without an NVIDIA GPU this command points to stack-check")


def choose_default_device(args):
    """A single-step command given no --device chooses it with the same rule as `aritheia run` (cuda:0, else
    mps, else cpu) and says so in its first line. An explicit --device is left exactly as given. Not covered, with
    the reason: stack-check (--device required: it exists for non-NVIDIA backends, and the user names which one),
    --backend jax / mlx (no implicit platform), doctor / fetch / deep / reference (not a numerical check of a device:
    doctor and fetch keep cuda:0, deep is bound to the device of its attention report, reference needs no device)."""
    c = args.command
    if c in ("check", "guided"):
        if args.devices is not None:
            return
        args.devices = "cuda:0"  # check/guided test NVIDIA GPUs only: the run rule's first choice
        args.device_chosen = not (args.all_devices or args.cpu_demo)  # said in selected_cards, after validation
        return
    elif c in ("ops", "soak"):
        if args.device is not None or args.backend != "torch" or (c == "ops" and args.list):
            return
        attr = "device"
    elif c == "consistency" and getattr(args, "consistency_command", None) == "run":
        if args.devices is not None:
            return
        attr = "devices"
    else:
        return
    from .run_profiles import auto_device
    device, why = auto_device()
    setattr(args, attr, device)
    say(why)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:  # A short start guide instead of an argparse error
        say(START_GUIDE)
        return 0
    args = parser().parse_args(argv)
    if needs_torch(args):  # one check before any plan or worker: without PyTorch nothing can run
        problem = torch_problem()
        if problem:
            say(problem)
            return 2
    try:
        if args.command == "deep":
            from . import deep_cases
            config=Config.read(args.config)
            if args.action in ("fetch", "download", "upload-result"):  # No data collection in this release
                from .consent import NOT_OPEN
                say("Not open in this release: `aritheia deep " + args.action + "` needs the data-contribution service. " + NOT_OPEN)
                return 2
            if args.action == "fetch":
                files=deep_cases.fetch(args.run_dir,config)
                say(f"Fetched {len(files)} signed test descriptions; no binaries downloaded or tests executed.")
                for path in files: say(str(path))
                return 0
            if not args.case_file:
                raise ValueError("Use --case to select a signed case file")
            if args.action in ("preview-download", "download"):
                if args.action == "preview-download":
                    review, sha = deep_cases.download_preview(args.run_dir, args.case_file, config)
                    say(json.dumps(review, ensure_ascii=False, indent=2))
                    say("Download-only confirmation SHA-256: " + sha)
                else:
                    path = deep_cases.download(args.run_dir, args.case_file, config, args.confirm)
                    say("Verified compiled pack saved at " + str(path) + "; neither executed nor uploaded.")
                return 0
            if args.action in ("preview-result","upload-result"):
                if not args.out: raise ValueError("Use --out to select the diagnostic result directory")
                if args.action=="preview-result":
                    path,sha,_=deep_cases.preview_result(args.run_dir,args.case_file,args.out,config)
                    say("Review "+str(path)); say("Confirmation SHA-256: "+sha)
                else:
                    deep_cases.upload_result(args.run_dir,args.case_file,args.out,config,args.confirm)
                    say("Diagnostic result received; no raw tensors or arbitrary logs included.")
                return 0
            review,sha,_,_=deep_cases.preview(args.run_dir,args.case_file,config)
            say(json.dumps(review,ensure_ascii=False,indent=2)); say("Confirmation SHA-256: "+sha)
            if args.action == "preview": return 0
            if not args.out: raise ValueError("Use --out to select a new output directory")
            selected=select_devices(inventory(),args.device)
            if len(selected)!=1: raise ValueError("Diagnostic follow-up must bind to exactly one GPU from the original report")
            device=selected[0]
            result=deep_cases.run(args.run_dir,args.case_file,config,device,args.out,args.confirm)
            say("Diagnostic results remain local; execution consent does not authorize upload.")
            return 1 if result.get('status')=='NUMERICAL_ANOMALY_DETECTED' else 0 if result.get('status')=='NO_ANOMALY_OBSERVED' else 2
        if args.command == "run":
            from .run_profiles import run as run_profile
            return run_profile(args, main, say)
        if args.command == "research":
            from . import telemetry
            config=Config.read(args.config)
            if args.action in ("retry", "upload-detail", "withdraw", "retry-contribution", "withdraw-contribution"):
                from .consent import NOT_OPEN  # No data collection in this release; local previews still work
                say("Not open in this release: `aritheia research " + args.action + "` needs the data-contribution service. "
                    + NOT_OPEN)
                return 2
            if args.action=='preview-detail':
                say(detail_manifest(args.run_dir)); return 0
            if args.action in ('preview','prepare','retry-contribution','withdraw-contribution'):
                from . import contribution
                if args.action=='prepare':  # Local only; no network, no token, not consent
                    try:
                        rows, notes = contribution.prepare(args.run_dir)
                    except contribution.NoRecords as exc:
                        say(str(exc)); return 2
                    for n in notes:
                        say("  " + n)
                    say(f"{len(rows)} record(s) written to {args.run_dir / contribution.PREVIEW_DIR}. " + contribution.PREVIEW_NOTE)
                    say(f"Show them with: aritheia research preview {args.run_dir}")
                    return 0
                if args.action=='preview':
                    try:
                        rows = contribution.preview(args.run_dir)
                    except contribution.NoRecords as exc:
                        say(str(exc)); return 2
                    for row in rows:
                        state = ("local preview only, never sent" if row['local_only'] else
                                 "uploaded" if row['uploaded'] else "pending, not uploaded")
                        say(f"{row['file']}  {row['schema']}  {row['bytes']} bytes  sha256 {row['sha256']}  {state}")
                        say(json.dumps(row['record'], ensure_ascii=False, indent=2))
                    return 0
                if getattr(args, 'offline', False):
                    raise ValueError('--offline: no network activity')
                (contribution.submit if args.action=='retry-contribution' else contribution.withdraw)(args.run_dir, config)
                say('Done.'); return 0
            if args.action=='upload-detail':
                if not args.confirm or args.confirm != detail_manifest(args.run_dir):
                    raise ValueError('Run research preview-detail, inspect the files, then pass --confirm SHA256')
                telemetry.transmit(args.run_dir,config,detail=True,confirmed_detail_sha=args.confirm)
            elif args.action=='withdraw':
                telemetry.erase(args.run_dir,config)
            else:
                telemetry.transmit(args.run_dir,config)
            return 0
        choose_default_device(args)
        if args.command in ("check", "guided"):
            return check(args)
        if args.command == "stack-check":
            return stack_check(args)
        if args.command == "ops":
            from .ops_cli import command as ops_command
            return ops_command(args)
        if args.command == "soak":
            return soak(args)
        if args.command == "consistency":
            from .consistency import command
            return command(args)
        if args.command == "doctor":
            return doctor(args)
        if args.command == "reference":
            return reference_command(args)
        if args.command == "fetch":
            config = Config.read(args.config); cards = selected_cards(args)
            if not consent_bootstrap(args, config, cards):
                say("No network request made; existing cache is unchanged."); return 2
            job = PackJob(config, bootstrap_payload(cards)); job.start()
            try:
                job.thread.join(timeout=185)
                if job.state.path:
                    say(str(job.state.path)); return 0
                say(job.state.message or "Incomplete; partial files saved. Use fetch to retry."); return 2
            finally:
                job.stop()
        if args.command == "report":
            return report_command(args.run_dir)
        if args.command == "replay":
            from .exact import replay_failure
            if getattr(args, "plugin", None):
                from . import operators as _U
                for p_ in args.plugin:
                    _U.load_plugin(p_)
            r = replay_failure(args.probe_dir)
            if r.get("code_changed_warning"):
                say("NOTE: " + r["code_changed_warning"] + ".")
            say(json.dumps(r, ensure_ascii=False, indent=2))
            return 1 if r["arithmetic_verdict"] == "FAIL_NUMERICAL" else 0
        if args.command == "export":
            from .sharing import UnknownFolder
            try:
                path, sha = prepare(args.run_dir, share_values=args.share_values, name=args.name, email=args.email,
                                    allow_contact=args.allow_contact, acknowledge=args.acknowledge)
            except UnknownFolder as exc:
                say(str(exc)); return 2
            say(path.read_text(encoding="utf-8")); say("Confirmation digest: " + sha); return 0
        if args.command in ("upload", "withdraw"):  # No data collection in this release
            from .consent import NOT_OPEN
            say("Not open in this release: `aritheia " + args.command + "` needs a submission service. " + NOT_OPEN)
            return 2
        if args.command == "upload":
            say(json.dumps(upload_preview(args.run_dir, Config.read(args.config), args.confirm), ensure_ascii=False)); return 0
        if args.command == "withdraw":
            if args.yes or yes("Delete this submission and its contact information from the server?"):
                say(json.dumps(withdraw(args.run_dir, Config.read(args.config)), ensure_ascii=False)); return 0
            return 2
    except BrokenPipeError:  # Output piped into `head` or similar; leave quietly, without a traceback
        import os
        try:  # later writes and the interpreter's final flush go to /dev/null instead of raising again
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        return 1
    except KeyboardInterrupt:
        say("Stopped. Completed results remain local; nothing was automatically uploaded."); return 130
    except Exception as e:
        say(f"Incomplete: {type(e).__name__}: {e}"); return 2
    return 2

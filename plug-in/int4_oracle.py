"""INT4 oracle: verify a candidate against independent references, then time it on CUDA."""
import argparse
import json
import sys

import numpy as np
import torch

from llm_kernels import int4_dequant
from llm_probes import int4_case


def eager(packed, scales, width, group):
    return int4_dequant(torch, packed, scales, width, group)


def drop_tail(packed, scales, width, group):
    output = eager(packed, scales, width, group)
    if width % 2:
        output[:, -1] = 0
    return output


def prepare(rows, width, group, seed, device):
    case = int4_case({"rows": rows, "width": width, "group": group}, np.random.RandomState(seed))
    packed, scales = case.inputs
    return (torch.as_tensor(packed, device=device), torch.as_tensor(scales, device=device),
            width, group), case.expected[0]


def check(function, inputs, expected):
    packed, scales, _, _ = inputs
    actual = function(packed.clone(), scales.clone(), *inputs[2:])
    if actual.device != scales.device or actual.dtype != scales.dtype:
        raise AssertionError("wrong output device or dtype")
    np.testing.assert_array_equal(actual.detach().cpu().numpy(), expected)


def measure_pair(candidate, inputs, repeats):
    functions = {"baseline": eager, "candidate": candidate}
    samples = {name: [] for name in functions}
    for _ in range(5):
        for function in functions.values():
            function(*inputs)
    torch.cuda.synchronize()
    for iteration in range(repeats):
        names = list(functions) if iteration % 2 == 0 else list(reversed(functions))
        for name in names:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            functions[name](*inputs)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000)
    return {name: {"median_us": float(np.median(times)), "p95_us": float(np.percentile(times, 95))}
            for name, times in samples.items()}


def run(candidate, device, rows, seed, repeats, verify_only, measure=measure_pair):
    workloads = [(rows, width, 128) for width in (4095, 4096, 4097)]
    edges = [(3, width, group) for width in (1, 2, 31, 32, 33) for group in (8, 32)]
    checked = 0
    for shape in edges + workloads:
        for case_seed in (seed, 7):
            inputs, expected = prepare(*shape, case_seed, device)
            try:
                check(eager, inputs, expected)
            except AssertionError as exc:
                raise RuntimeError(f"Invalid baseline at {shape}, seed={case_seed}") from exc
            try:
                check(candidate, inputs, expected)
            except AssertionError as exc:
                return {"status": "rejected", "reward": None, "shape": shape, "seed": case_seed,
                        "passed_cases": checked, "detail": str(exc)[:800]}
            checked += 1
    report = {"status": "verified", "passed_cases": checked, "reward": None}
    if verify_only:
        return report
    results = []
    for shape in workloads:
        inputs, _ = prepare(*shape, seed, device)
        times = measure(candidate, inputs, repeats)
        speedup = times["baseline"]["median_us"] / times["candidate"]["median_us"]
        results.append(dict(shape=shape, speedup=speedup, **times))
    report.update(status="benchmarked", results=results, gpu=torch.cuda.get_device_name(),
                  reward=sum(row["baseline"]["median_us"] for row in results)
                  / sum(row["candidate"]["median_us"] for row in results),
                  worst_speedup=min(row["speedup"] for row in results))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("compiled", "eager", "drop-tail"), default="compiled")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.rows < 1 or args.repeats < 2 or not 0 <= args.seed < 2**32 or args.seed == 7:
        parser.error("require rows >= 1, repeats >= 2 and a uint32 seed distinct from 7")
    if args.device == "cpu" and not args.verify_only:
        parser.error("CPU supports --verify-only; no synthetic CUDA timing")
    try:
        function = {"compiled": lambda: torch.compile(eager, dynamic=True, fullgraph=True),
                    "eager": lambda: eager, "drop-tail": lambda: drop_tail}[args.candidate]()
        with torch.inference_mode():
            report = run(function, args.device, args.rows, args.seed, args.repeats, args.verify_only)
    except Exception as exc:
        report = {"status": "error", "reward": None, "detail": f"{type(exc).__name__}: {exc}"}
    report.setdefault("seed", args.seed)  # a rejection keeps the seed of the failing case
    report.update(candidate=args.candidate, device=args.device, torch=str(torch.__version__),
                  cuda=torch.version.cuda, repeats=args.repeats)
    print(json.dumps(report, indent=2))
    return {"rejected": 1, "error": 2}.get(report["status"], 0)


if __name__ == "__main__":
    sys.exit(main())

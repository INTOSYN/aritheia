# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Pinned whole-output and block references. Runtime verification hashes bytes only.
Reference construction and independent FP64 GPU qualification are publisher tasks.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
from .common import load_json, sha256_file
from .exact import CONTRACT, validate_spec

REFERENCE_VERSION = "exact-signed-unit-v050-20260912"
REFERENCE_PATH = Path(__file__).resolve().parent / "assets" / "fixed_reference_v1.json"
# Pinned by `reference build`; verified before any probe runs.
REFERENCE_SHA256 = "26116f65a19cbd94fa7e8783bcd58a1120eca3ffce8d3a663ef710a5e0fcbc39"
BASE_SEED = 20260912
ITERATIONS = 8
PRECISION = "bf16"


def probe_seed(probe_id: str, iteration: int) -> int:
    base = int(hashlib.sha256(probe_id.encode()).hexdigest()[:8], 16)
    return (BASE_SEED + base + iteration * 104729) % 2 ** 32


def load(path: Path = REFERENCE_PATH, *, pinned: str | None = REFERENCE_SHA256) -> dict:
    if not path.exists():
        raise FileNotFoundError("Frozen exact reference missing from this installation")
    if pinned and sha256_file(path) != pinned:
        raise ValueError("Frozen reference SHA-256 differs from the pinned value; refusing to run probes against a modified reference")
    doc = load_json(path)
    if doc.get("schema") != "aritheia.exact-reference.v1" or doc.get("contract") != CONTRACT:
        raise ValueError("Unsupported reference schema/contract")
    if (doc["version"], doc["base_seed"], doc["iterations"], doc["precision"]) != (
        REFERENCE_VERSION, BASE_SEED, ITERATIONS, PRECISION
    ):
        raise ValueError("Unexpected fixed reference metadata")
    probes = doc["probes"]
    if len(probes) != 68 or len({spec["id"] for spec in probes}) != 68 or len(configurations(doc)) != 24:
        raise ValueError("Unexpected fixed reference coverage")
    for spec in probes:
        validate_spec(spec)
        if (spec["precision"] != PRECISION or any(key not in spec for key in
                ("expected_sha256", "operand_sha256", "expected_blocks_sha256"))
                or spec["seeds"] != [probe_seed(spec["id"], i) for i in range(ITERATIONS)]):
            raise ValueError(f"Incomplete fixed reference for {spec['id']}")
    return doc


def configurations(doc: dict) -> dict[str, str]:
    """Map stable configuration IDs to probe groups for saved reports."""
    return {spec["config"]: spec["scenario"] for spec in doc["probes"]}


def group_names(doc: dict) -> list[str]:
    return list(dict.fromkeys(configurations(doc).values()))


def config_id(config: dict) -> str:
    """Read the configuration ID from an earlier local report."""
    return f"{config['scenario']}/b{config['batch_size']}/{config['context']}"


def parse_groups(doc: dict, scope: str) -> list[str]:
    groups = group_names(doc)
    if scope == "all":
        return groups
    if scope == "none":
        return []
    requested = list(dict.fromkeys(name.strip() for name in scope.split(",")))
    unknown = [name for name in requested if name not in groups]
    if unknown:
        raise ValueError(f"Unknown probe groups: {', '.join(repr(name) for name in unknown)}. Use reference list.")
    return requested


def probe_specs(scenarios=None, iterations: int = ITERATIONS, precision: str = PRECISION) -> list[dict]:
    """Return definitions from the same fixed catalog used by the runner."""
    doc = load()
    specs = select(doc, scenarios or group_names(doc), iterations)
    for spec in specs:
        for key in ("expected_sha256", "operand_sha256", "expected_blocks_sha256"):
            del spec[key]
        spec["precision"] = precision
        validate_spec(spec)
    return specs


def select(doc: dict, groups: list[str], iterations: int) -> list[dict]:
    """Probes for the selected groups, truncated to the first `iterations` seeds."""
    if not 1 <= iterations <= doc["iterations"]:
        raise ValueError("iterations exceed the frozen reference")
    wanted = set(groups)
    out = []
    for spec in doc["probes"]:
        if spec["scenario"] in wanted:
            s = dict(spec)
            for key in ("seeds", "expected_sha256", "operand_sha256", "expected_blocks_sha256"):
                s[key] = spec[key][:iterations]
            out.append(s)
    return out


def verify(path: Path = REFERENCE_PATH, *, limit: int | None = None, progress=lambda i,n,p:None, device=None) -> dict:
    """Verify the pinned manifest and probe metadata without recomputing outputs."""
    if device is not None:
        raise ValueError("Public reference verification needs no device; GPU regeneration is a publisher task")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    probes = load(path)["probes"]
    for i, spec in enumerate(probes):
        progress(i, len(probes), spec["id"])
    return dict(ok=True, pinned_match=True, file_sha256=sha256_file(path),
                probes_checked=len(probes), probes_total=len(probes), mismatches=[],
                verification="pinned_file_and_probe_metadata; no host GEMM; no GPU")

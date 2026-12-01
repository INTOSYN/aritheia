# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Data contributions: run summaries of soak, consistency and ops, and optional error records.

Defaults are unchanged: nothing is uploaded by default, --offline wins, an unattended run without a
saved choice uploads nothing, and software-stack runs (CPU, MPS, JAX) are never uploaded. Every record
is built from whitelisted fields only (FIELDS below, the single definition the documentation in
the uploads guide and the receiving server mirror), checked here before it is written or sent, and
written to <run>/contribution/ for preview before any upload. The device identifier is the existing
installation-scoped HMAC pseudonym (telemetry.device_hash, domain computeproof-device-v1).
"""
from __future__ import annotations

import hashlib
import math
import re
import secrets
from pathlib import Path

from .common import canonical, config_home, digest, load_json, save_json

CONSENT_POLICY = "aritheia-research-2026-11-v4"
FAILURE_POLICY = "aritheia-error-records-2026-11-v1"
NOTICE = (
    "Optional Aritheia data contribution: after a GPU run, send a small summary per GPU of what was checked and "
    "the result: check summaries (as before), and summaries of soak, consistency run and ops. Each contains an "
    "installation-scoped device pseudonym (an irreversible identifier that links results of the same card on this "
    "installation), GPU model, VRAM, software and client versions, the checks run and their counts. It contains no "
    "personal information: no serial number, GPU UUID, hostname, user name, path, environment variable or free-text "
    "log. The server sees your source IP during the connection and uses it only to limit abuse; it is stored apart "
    "from the results and deleted after 7 days. Error records of anomalous runs need a separate question. CPU, MPS "
    "and JAX runs are never uploaded. Use --telemetry off to disable uploads, or --offline to disable all networking."
)
FAILURE_NOTICE = (
    "This run found a numerical anomaly. You can also contribute its error records: the generator, seed and shape "
    "parameters needed to replay each failure offline and at most 32 mismatching values per record, with the same "
    "device pseudonym. No other tensor data and no personal information. This question is asked only once; a "
    "refusal is remembered and not asked again."
)

ID = re.compile(r"^[A-Za-z0-9_.:+ -]{1,80}$")  # no "/" or "\\": a path can never pass
HEX64 = re.compile(r"^[a-f0-9]{64}$")
VERSION = re.compile(r"^[A-Za-z0-9.+_-]{1,80}$")
MAX_COUNT = 10 ** 13
LIMITS = {"aritheia.contribution.soak.v1": 16384, "aritheia.contribution.consistency.v1": 16384,
          "aritheia.contribution.ops.v1": 32768, "aritheia.contribution.failure.v1": 65536}
STATUSES = {"NO_ANOMALY_OBSERVED", "NUMERICAL_ANOMALY_DETECTED", "INCOMPLETE", "NEEDS_ATTENTION", "BOUND_NOT_CONFIRMED"}
VERDICTS = {"PASS", "RESULT_ERROR", "PRECISION_SETTING_DIFFERENCE", "NOT_APPLICABLE", "RUNTIME_ERROR", "SKIPPED_BUDGET",
            "INVALID_SHAPE", "PRECONDITION_NOT_MET", "SELF_CONSISTENCY_DIFFERENCE", "BOUND_EXCEEDED"}

# ------------------------------------------------------------------ the whitelist (single definition)
COMMON = {"schema": "id", "policy": "id", "device_hash": "hex64?", "gpu_model": "id", "memory_mib": "count",
          "client_version": "version?", "stack": {"torch": "version?", "cuda": "version?", "driver": "version?",
                                                  "cublas": "version?", "cudnn": "version?"}}
FIELDS = {
    "aritheia.contribution.soak.v1": {
        **COMMON, "compute_capability": "id?", "generator": "id", "profile": "id", "seconds_requested": "number?",
        "rounds_completed": "count", "status": "status", "stop_reason": "id?",
        "cells": [64, {"kind": "id", "precision_path": "id", "exec_mode": "id?", "rounds": "count", "passed": "count",
                       "failed": "count", "errors": "count", "not_applicable": "count", "skipped_memory": "count",
                       "bad_values": "count"}],
        "measured_precision": [16, {"path": "id", "multiply_bits": "count?", "accumulation_bits": "count?", "attention": "bool"}],
        "host_to_device_time_ratio": "number?"},
    "aritheia.contribution.consistency.v1": {
        **COMMON, "sm_count": "count?", "workload": "id", "group": "id", "math_mode": {"*": "scalar"},
        "operators": [32, {"op": "id", "digest": "hex64?", "status": "id"}],
        "excluded": [32, {"op": "id", "reason": "id"}]},
    "aritheia.contribution.ops.v1": {
        **COMMON, "compute_capability": "id?", "suite": "id", "level": "id", "shape_mode": "id", "generator": "id",
        "status": "status", "totals": {"*": {"*": "count"}},
        "operators": [128, {"op": "id", "layer": "id?", "counts": {"*": "count"}, "max_ratio": "number?"}],
        "platform": [32, {"path": "id", "declared": "id?", "multiply_bits": "count?", "accumulation_bits": "count?",
                          "algorithm": "id?", "attention": "bool"}]},
    "aritheia.contribution.failure.v1": {
        **COMMON, "source": "id", "replay": {"*": "scalar"}, "verdict": "id", "bad_values": "count",
        "witnesses": [32, {"index": [4, "count"], "expected": "number?", "actual": "number?", "actual_bits": "id?"}]},
}


def _check(value, spec, where):
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{where}: object expected")
        if "*" in spec:
            if len(value) > 64:
                raise ValueError(f"{where}: too many keys")
            for k, v in value.items():
                if not ID.fullmatch(str(k)):
                    raise ValueError(f"{where}: key {k!r} not allowed")
                _check(v, spec["*"], f"{where}.{k}")
            return
        extra = set(value) - set(spec)
        if extra:
            raise ValueError(f"{where}: fields not in the whitelist: {sorted(extra)}")
        for k, s in spec.items():
            if k not in value:
                if isinstance(s, str) and s.endswith("?"):
                    continue
                raise ValueError(f"{where}: missing {k}")
            _check(value[k], s, f"{where}.{k}")
        return
    if isinstance(spec, list):
        limit, item = spec
        if not isinstance(value, list) or len(value) > limit:
            raise ValueError(f"{where}: list of at most {limit} expected")
        for i, v in enumerate(value):
            _check(v, item, f"{where}[{i}]")
        return
    optional = spec.endswith("?")
    kind = spec.rstrip("?")
    if value is None:
        if optional:
            return
        raise ValueError(f"{where}: null not allowed")
    ok = {"id": lambda v: isinstance(v, str) and bool(ID.fullmatch(v)),
          "version": lambda v: isinstance(v, str) and bool(VERSION.fullmatch(v)),
          "hex64": lambda v: isinstance(v, str) and bool(HEX64.fullmatch(v)),
          "count": lambda v: type(v) is int and 0 <= v <= MAX_COUNT,
          "number": lambda v: type(v) in (int, float) and math.isfinite(v),
          "bool": lambda v: type(v) is bool,
          "status": lambda v: v in STATUSES,
          "scalar": lambda v: type(v) in (bool, int) or (type(v) is float and math.isfinite(v)) or (isinstance(v, str) and bool(ID.fullmatch(v)))}[kind]
    if not ok(value):
        raise ValueError(f"{where}: value not allowed ({kind})")


def validate(record):
    schema = record.get("schema")
    if schema not in FIELDS:
        raise ValueError("Unknown contribution type")
    _check(record, FIELDS[schema], schema)
    if len(canonical(record)) > LIMITS[schema]:
        raise ValueError(f"{schema} exceeds {LIMITS[schema]} bytes")
    return record


# ------------------------------------------------------------------ builders
def _id(v, default="unknown"):
    s = re.sub(r"[^A-Za-z0-9_.:+ -]", "_", str(v if v is not None else default))[:80]
    return s or default


def _ver(v):
    return v if isinstance(v, str) and VERSION.fullmatch(v) else None


def _count(v):
    try:
        return max(0, min(int(v or 0), MAX_COUNT))
    except (TypeError, ValueError):
        return 0


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _common(schema, card, pseudonym, client_version, stack):
    return {"schema": schema, "policy": CONSENT_POLICY, "device_hash": pseudonym, "gpu_model": _id(getattr(card, "model", None)),
            "memory_mib": _count(getattr(card, "memory_mib", 0)), "client_version": _ver(client_version),
            "stack": {k: _ver((stack or {}).get(k)) for k in ("torch", "cuda", "driver", "cublas", "cudnn")}}


def soak_record(report, card, pseudonym):
    r = report.get("result") or {}
    rec = {**_common("aritheia.contribution.soak.v1", card, pseudonym, report.get("client_version"), report.get("environment")),
           "compute_capability": _id(getattr(card, "compute_capability", None)) if getattr(card, "compute_capability", None) else None,
           "generator": _id(r.get("generator") or report.get("generator")), "profile": _id(r.get("profile")),
           "seconds_requested": _num(report.get("duration_s")), "rounds_completed": _count(r.get("rounds_completed")),
           "status": r.get("status") if r.get("status") in STATUSES else "INCOMPLETE", "stop_reason": _id(r.get("stop_reason"), "none"),
           "cells": [{"kind": _id(c.get("kind")), "precision_path": _id(c.get("precision_path")), "exec_mode": _id(c["exec_mode"]) if c.get("exec_mode") else None,
                      **{k: _count(c.get(k)) for k in ("rounds", "passed", "failed", "errors", "not_applicable", "skipped_memory", "bad_values")}}
                     for c in list((r.get("cells") or {}).values())[:64]],
           "measured_precision": [{"path": _id(m.get("path")), "multiply_bits": _count(m["multiply_bits"]) if m.get("multiply_bits") is not None else None,
                                   "accumulation_bits": _count(m["accumulation_bits"]) if m.get("accumulation_bits") is not None else None,
                                   "attention": bool(m.get("attention"))} for m in (r.get("measured_precision") or [])[:16]],
           "host_to_device_time_ratio": _num(r.get("host_to_device_time_ratio"))}
    return validate(rec)


def consistency_records(summary, card, pseudonym):
    """One record per precision group of a consistency summary (consistency.run_workload)."""
    stack = {**(summary.get("environment") or {}), **(summary.get("stack") or {})}
    out = []
    for group, block in list((summary.get("precisions") or {}).items())[:8]:
        ops = block.get("ops") or {}
        rec = {**_common("aritheia.contribution.consistency.v1", card, pseudonym, summary.get("client_version"), stack),
               "sm_count": _count(stack.get("sm_count")) if stack.get("sm_count") else None,
               "workload": _id(summary.get("workload")), "group": _id(group),
               "math_mode": {_id(k): (v if type(v) in (bool, int) else _id(v)) for k, v in list((block.get("math_flags") or {}).items())[:64]},
               "operators": [{"op": _id(name), "digest": o.get("digest") if isinstance(o.get("digest"), str) and HEX64.fullmatch(o["digest"]) else None,
                              "status": "OK" if o.get("status") == "OK" and o.get("stable", True) else ("UNSTABLE" if o.get("status") == "OK" else _id(o.get("status")))}
                             for name, o in list(ops.items())[:32] if o.get("status") == "OK"],
               "excluded": [{"op": _id(name), "reason": _id(o.get("reason") or o.get("status"))}
                            for name, o in list(ops.items())[:32] if o.get("status") != "OK"]}
        out.append(validate(rec))
    return out


def ops_record(report, card, pseudonym):
    r = report.get("result") or {}
    ops = []
    for name, e in list((r.get("ops") or {}).items())[:128]:
        counts = {}
        for c in (e.get("by_mode") or {}).values():
            for k, v in c.items():
                if k in VERDICTS:
                    counts[k] = counts.get(k, 0) + _count(v)
        ratio = max((x.get("ratio") for x in (e.get("max_ratio") or {}).values() if isinstance(x.get("ratio"), (int, float))), default=None)
        ops.append({"op": _id(name), "layer": _id(e["layer"]) if e.get("layer") else None, "counts": counts, "max_ratio": _num(ratio)})
    platform = [{"path": _id(p.get("key") or p.get("path")), "declared": _id(p["declared"]) if p.get("declared") else None,
                 "multiply_bits": _count(p["multiply_bits"]) if p.get("multiply_bits") is not None else None,
                 "accumulation_bits": _count(p["accumulation_bits"]) if p.get("accumulation_bits") is not None else None,
                 "algorithm": _id((p.get("algorithm") or {}).get("verdict")) if p.get("algorithm") else None,
                 "attention": bool(p.get("attention"))} for p in (r.get("platform") or []) if "path" in p][:32]
    totals = {g: {k: _count(v) for k, v in c.items() if k in VERDICTS} for g, c in (r.get("totals") or {}).items() if ID.fullmatch(str(g))}
    rec = {**_common("aritheia.contribution.ops.v1", card, pseudonym, report.get("client_version"), report.get("environment")),
           "compute_capability": _id(getattr(card, "compute_capability", None)) if getattr(card, "compute_capability", None) else None,
           "suite": _id(report.get("suite", "exact")), "level": _id(report.get("level")), "shape_mode": _id(report.get("shape_mode")),
           "generator": _id(r.get("generator") or "aritheia-ops-v1"),  # Reports before the field are all v1
           "status": r.get("status") if r.get("status") in STATUSES else "INCOMPLETE",
           "totals": totals, "operators": ops, "platform": platform}
    return validate(rec)


def _scalar(v):
    if type(v) in (bool, int):
        return v
    if isinstance(v, float) and math.isfinite(v):
        return v
    if isinstance(v, (list, tuple)):
        return _id("x".join(str(x) for x in v))
    return _id(v)


def failure_records(source, failures, card, pseudonym, client_version, stack, limit=8):
    """Error records from saved failure metadata (soak first_failure.json plans, ops failure entries)."""
    out = []
    for f in failures[:limit]:
        replay = f.get("plan") or {**{"op": f.get("op"), "mode": f.get("mode"), "seed": f.get("seed"),
                                      "generator": f.get("generator") or "aritheia-ops-v1",
                                      "seed_source": f.get("seed_source"), "run_seed": f.get("run_seed")}, **(f.get("params") or {})}
        wit = []
        for w in (f.get("witnesses") or [])[:32]:
            idx = w.get("index") if isinstance(w.get("index"), list) else [w.get("index", 0)]
            wit.append({"index": [_count(i) for i in idx[:4]], "expected": _num(w.get("expected")), "actual": _num(w.get("actual")),
                        "actual_bits": _id(w["actual_f32_bits"]) if w.get("actual_f32_bits") else None})
        rec = {**_common("aritheia.contribution.failure.v1", card, pseudonym, client_version, stack), "source": _id(source),
               "replay": {_id(k): _scalar(v) for k, v in list(replay.items())[:64] if v is not None and not isinstance(v, dict)},
               "verdict": _id(f.get("verdict", "FAIL_NUMERICAL")), "bad_values": _count(f.get("bad_values") or f.get("output_bad_values")),
               "witnesses": wit}
        out.append(validate(rec))
    return out


# ------------------------------------------------------------------ consent
def _binding(config, policy, notice):
    return {"endpoint": config.telemetry_url.rstrip("/"), "policy": policy, "notice_sha256": digest(notice.encode("utf-8"))}


def _saved(name, binding):
    try:
        saved = load_json(config_home() / name, 4096)
    except (OSError, ValueError):
        return None
    if isinstance(saved, dict) and all(saved.get(k) == v for k, v in binding.items()) and type(saved.get("allowed")) is bool:
        return saved["allowed"]
    return None


def data_consent(args, config, *, interactive, ask, say, software_stack=False):
    """The shared data-contribution choice (consent.research_consent; also used by check). Default No."""
    from .consent import research_consent
    return research_consent(args, config, interactive=interactive, ask=ask, say=say, software_stack=software_stack)


def failure_consent(args, config, *, interactive, ask, say):
    """Error records: asked at most once per installation (Yes or No remembered), default No, never unattended."""
    if getattr(args, "offline", False) or (getattr(args, "telemetry", None) or config.telemetry) == "off":
        return False
    binding = _binding(config, FAILURE_POLICY, FAILURE_NOTICE)
    saved = _saved("failure-records-consent.json", binding)
    if saved is not None:
        return saved
    if not interactive:
        return False
    say(FAILURE_NOTICE)
    allowed = bool(ask("Contribute the error records of this run?", default=False))
    try:
        save_json(config_home() / "failure-records-consent.json", {**binding, "allowed": allowed})
    except OSError:
        pass
    return allowed


# ------------------------------------------------------------------ local preview and upload
def write_pending(out: Path, records):
    folder = out / "contribution"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    state_path = out / "contribution.private.json"
    state = load_json(state_path) if state_path.is_file() else {"records": []}
    for rec in records:
        validate(rec)
        name = f"{rec['schema'].split('.')[-2]}-{len(state['records']) + 1:03d}.json"
        save_json(folder / name, rec)
        state["records"].append({"id": secrets.token_hex(16), "token": secrets.token_urlsafe(32), "file": name,
                                 "sha256": hashlib.sha256(canonical(rec)).hexdigest()})
    save_json(state_path, state)
    return state


PREVIEW_DIR = "contribution-preview"
PREVIEW_MANIFEST = "preview.json"
PREVIEW_NOTE = ("Local preview only: built by `aritheia research prepare`. These files are never sent, carry no upload "
                "token, and building them is not consent. A real contribution is prepared only after a run with a saved Yes.")
NO_RECORDS = ("No contribution records in {run}. Records exist only after an NVIDIA GPU run (soak, ops or consistency run) with a "
              "saved Yes to data contributions. To see what such a run would send without sending anything or giving consent, "
              "run: aritheia research prepare {run}")


class NoRecords(ValueError):
    pass


def preview(out: Path):
    """Every pending record (contribution/) and every local-only preview record (contribution-preview/)."""
    rows = []
    state_path = out / "contribution.private.json"
    if state_path.is_file():
        for row in load_json(state_path)["records"]:
            rec = load_json(out / "contribution" / row["file"], 65536)
            rows.append({"file": "contribution/" + row["file"], "schema": rec["schema"], "bytes": len(canonical(rec)),
                         "sha256": row["sha256"], "uploaded": bool(row.get("receipt")), "local_only": False, "record": rec})
    manifest = out / PREVIEW_DIR / PREVIEW_MANIFEST
    if manifest.is_file():
        for row in load_json(manifest)["records"]:
            rec = load_json(out / PREVIEW_DIR / row["file"], 65536)
            rows.append({"file": PREVIEW_DIR + "/" + row["file"], "schema": rec["schema"], "bytes": len(canonical(rec)),
                         "sha256": row["sha256"], "uploaded": False, "local_only": True, "record": rec})
    if not rows:
        raise NoRecords(NO_RECORDS.format(run=out))
    return rows


class _Card:
    """The public card fields a record needs, read back from a saved report (no identity: no pseudonym)."""

    def __init__(self, d):
        self.model = d.get("model")
        self.memory_mib = d.get("memory_mib") or 0
        self.compute_capability = d.get("compute_capability")


def _local_card(d, inventory):
    """Find the same GPU on this machine (same index, model and memory) for the installation pseudonym."""
    local = str(d.get("local_device") or "")
    try:
        for card in inventory():
            if card.name == local and card.model == d.get("model") and card.memory_mib == d.get("memory_mib"):
                return card
    except Exception:  # no driver or no NVIDIA GPU here: the preview carries no pseudonym
        return None
    return None


def _software_stack(kind, local):
    return kind == "software_stack" or not str(local or "").startswith("cuda")


def prepare(out: Path, inventory=None, device_hash=None):
    """Build the records a run would contribute, locally only. No network, no token, no consent.

    Writes <run>/contribution-preview/ (records plus preview.json). submit() reads only contribution.private.json,
    so nothing written here can ever be uploaded. The pseudonym is filled only when the same GPU is found on this
    machine; otherwise device_hash is null and the preview says so. Software-stack runs are refused: they are never
    uploaded, so there is nothing to preview."""
    from . import __version__
    if inventory is None:
        from .devices import inventory
    if device_hash is None:
        from .telemetry import device_hash
    out = Path(out)
    jobs = []  # (records builder, card dict, kind)
    report_path = out / "report.json"
    summaries = sorted(out.glob("summary-*.json"))
    if report_path.is_file():
        report = load_json(report_path)
        schema = report.get("schema")
        if schema == "aritheia.soak.v1":
            dev = report.get("device") or {}
            jobs.append(("soak", report, dev, report.get("kind")))
        elif schema == "aritheia.ops.v1":
            local = report.get("device")
            dev = {"local_device": local, **(report.get("card") or {})}
            jobs.append(("ops", report, dev, report.get("kind")))
        else:
            raise NoRecords(f"{report_path} is a {schema or 'unknown'} report; research prepare covers soak, ops and "
                            "consistency run folders (check reports have their own research preview-detail)")
    for path in summaries:
        summary = load_json(path)
        dev = summary.get("card") or {}
        jobs.append(("consistency", summary, dev, summary.get("kind")))
    if not jobs:
        raise NoRecords(f"No soak/ops report.json or consistency summary-*.json in {out}; nothing to prepare")
    if all(_software_stack(kind, dev.get("local_device")) for _, _, dev, kind in jobs):
        raise NoRecords("This run is a software-stack check (CPU, Apple MPS or JAX). Such runs are never uploaded, so there "
                        "are no contribution records to prepare or preview.")
    records, notes = [], []
    for source, doc, dev, kind in jobs:
        if _software_stack(kind, dev.get("local_device")):
            notes.append(f"{source}: software-stack run skipped (never uploaded)")
            continue
        card = _local_card(dev, inventory)
        pseudonym = device_hash(card._identity) if card is not None and getattr(card, "_identity", None) else None
        if pseudonym is None:
            notes.append(f"{source}: the GPU of this run was not found on this machine; device_hash is null in the preview "
                         "(a real contribution from the original machine carries the installation pseudonym)")
        c = card if card is not None else _Card(dev)
        if source == "soak":
            records.append(soak_record(doc, c, pseudonym))
            failures = []
            for f in sorted((out / "soak" / "failures").glob("*/first_failure.json"))[:8]:
                meta = load_json(f)
                failures.append({**meta, "bad_values": meta.get("output_bad_values")})
            records += failure_records("soak", failures, c, pseudonym, doc.get("client_version") or __version__, doc.get("environment"))
        elif source == "ops":
            records.append(ops_record(doc, c, pseudonym))
            gen = (doc.get("result") or {}).get("generator") or "aritheia-ops-v1"
            failures = [dict(f, run_seed=doc.get("seed"), seed_source="random" if doc.get("shape_mode") == "random" else "sweep",
                             generator=gen)
                        for e in ((doc.get("result") or {}).get("ops") or {}).values() for f in e.get("failures", [])
                        if f.get("verdict") == "RESULT_ERROR"][:8]
            records += failure_records("ops", failures, c, pseudonym, doc.get("client_version") or __version__, doc.get("environment"))
        else:
            records += consistency_records(doc, c, pseudonym)
    folder = out / PREVIEW_DIR
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for old in folder.glob("*.json"):
        old.unlink()
    rows = []
    for i, rec in enumerate(records, 1):
        validate(rec)
        name = f"{rec['schema'].split('.')[-2]}-{i:03d}.json"
        save_json(folder / name, rec)
        rows.append({"file": name, "sha256": hashlib.sha256(canonical(rec)).hexdigest()})
    # Throughput fields proposed for the whitelist, pending a decision: written here for review only;
    # they are not a record, are not validated as one, and submit() never reads this folder
    candidates = []
    for source, doc, dev, kind in jobs:
        tp = (doc.get("result") or {}).get("throughput") if isinstance(doc, dict) else None
        if tp and (tp.get("rows") or tp.get("peak")) and not _software_stack(kind, dev.get("local_device")):
            from .throughput import contribution_candidate
            env = doc.get("environment") or {}
            candidates.append({"source": source, **contribution_candidate(
                tp, model=dev.get("model"), memory_mib=dev.get("memory_mib"),
                software={k: env.get(k) for k in ("torch", "cuda_runtime", "driver", "cublas") if env.get(k) is not None})})
    if candidates:
        save_json(folder / "throughput-candidate.json", {"schema": "aritheia.contribution.candidate.throughput.v1",
                                                         "note": "Candidate fields only (pending a decision); not uploaded.",
                                                         "candidates": candidates})
        notes.append("throughput: candidate fields written to throughput-candidate.json for review; not part of any upload")
    save_json(folder / PREVIEW_MANIFEST, {"schema": "aritheia.contribution.preview.v1", "note": PREVIEW_NOTE,
                                          "notes": notes, "records": rows})
    return rows, notes


def submit(out: Path, config):
    """Upload pending records: PUT {endpoint}/v1/contributions/{id} with the record's own bearer token."""
    from .network import Transport
    state = load_json(out / "contribution.private.json")
    endpoint = config.telemetry_url.rstrip("/")
    transport = Transport(config.network_timeout, config.allow_local_http)
    for row in state["records"]:
        if row.get("receipt") or row.get("deleted"):
            continue
        rec = load_json(out / "contribution" / row["file"], 65536)
        if hashlib.sha256(canonical(rec)).hexdigest() != row["sha256"]:
            raise ValueError("A contribution file changed after it was prepared; refusing to upload")
        validate(rec)
        row["receipt"] = transport.json(endpoint + "/v1/contributions/" + row["id"], method="PUT", payload=rec, token=row["token"])
        save_json(out / "contribution.private.json", state)
    return state


def withdraw(out: Path, config):
    from .network import Transport
    state = load_json(out / "contribution.private.json")
    t = Transport(config.network_timeout, config.allow_local_http)
    for row in state["records"]:
        if row.get("receipt") and not row.get("deleted"):
            t.json(config.telemetry_url.rstrip("/") + "/v1/contributions/" + row["id"], method="DELETE", token=row["token"])
            row["deleted"] = True
            save_json(out / "contribution.private.json", state)
    return state


def contribute(out, config, records, failures, *, args, interactive, ask, say):
    """After a GPU run: write and upload the summaries (consent already given), then offer error records once."""
    if not records:
        return
    write_pending(out, records)
    if failures and failure_consent(args, config, interactive=interactive, ask=ask, say=say):
        write_pending(out, failures)
    try:
        submit(out, config)
        say("Data contribution received; withdrawal credentials are saved in contribution.private.json.")
    except Exception as exc:
        say(f"Data contribution not uploaded ({type(exc).__name__}); retry with: aritheia research retry-contribution <run folder>")

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Opt-in sharing. Everything leaves the host through an explicit whitelist built
from report.json, previewed as JSON, and bound to a SHA-256 the user confirms.
No directory walk, no UUID, hostname, path, token, tensor or prompt text."""
from __future__ import annotations
import re
import time
from pathlib import Path
from .common import canonical, digest, load_json, save_json
from .network import Transport

CONSENT_VERSION = "2026-09-v3"
METRIC_KEYS = ("accuracy", "rmse", "recall_at_5", "ndcg_at_10", "cluster_agreement")


REASONS = {'NATIVE_EXACT_CONTRACT_OBSERVED', 'SM_COVERAGE_INCOMPLETE', 'NATIVE_RUNTIME_ERROR',
    'NATIVE_INITIALIZATION_ERROR', 'NATIVE_CONTEXT_CLEANUP_ERROR', 'NATIVE_WORKER_FAILED',
    'DRIVER_TORCH_DEVICE_MISMATCH', 'UNSUPPORTED_COMPUTE_CAPABILITY_BELOW_80', 'UNSUPPORTED_BINARY',
    'SKIPPED_BY_USER', 'CPU_SOFTWARE_RUN_NOT_GPU_VALIDATION'}

def public_reason(value):
    return value if value in REASONS else ('UNSPECIFIED_ERROR' if value else '')


def short_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", ".", text)[:80]


def scenario_rows(card: dict) -> list[dict]:
    rows = []
    for r in card.get("scenarios", [])[:32]:
        m = r.get("metric") or {}
        metric = next(((k, m[k]) for k in METRIC_KEYS if m.get(k) is not None), (None, None))
        cfg = r.get("config", {})
        rows.append({"scenario": r["scenario"], "batch_size": int(cfg.get("batch_size", 0)), "context": str(cfg.get("context", "short")),
                     "status": r["status"], "finite_output": bool(m.get("finite_output", False)),
                     "metric_name": metric[0], "metric_value": float(metric[1]) if metric[1] is not None else None,
                     "task_wall_s": float(r.get("task_wall_s", 0.0))})
    return rows


def _check_cards(report, share_values):
    """The cards (and, with share_values, the numeric samples) of a check or stack-check report."""
    cards, samples = [], []
    ref = report.get("reference", {})
    for slot, c in enumerate(report["cards"]):
        d = c["diagnosis"]
        pack = c.get("pack_diagnosis") or {}
        card = {k: c[k] for k in ("model", "memory_mib", "core_clock_mhz")}
        completed = {r["scenario"] for r in c.get("scenarios", []) if r.get("status") in ("COMPLETED", "MONITOR_ALERT")}
        native = c.get("native") or {}
        card.update({"diagnosis": c.get("overall_status", d["status"]),
                     "exact_probe_status": d["status"],
                     "native": {"status": native.get("status", "NOT_RUN"), "reason": public_reason(native.get("reason")),
                                "kernels": [{"kernel": k["kernel"], "arithmetic_verdict": k["arithmetic_verdict"], "coverage_verdict": k["coverage_verdict"],
                                             "sm_count": int(k["sm_count"]), "observed_sms": len(k.get("observed_logical_sms", [])),
                                             "migrated_blocks": int(k.get("migrated_or_invalid_blocks", 0)),
                                             "checked_values": int(k["checked_values"]), "bad_values": int(k["bad_values"]), "bad_value_count_kind": k.get("bad_value_count_kind", "exact"),
                                             "unattributed_bad_values": int(k.get("unattributed_bad_values",0)),
                                             "bad_sms": [int(x) for x in k.get("bad_sms", [])][:256],
                                             "bad_values_by_sm": {str(sm): int(v["bad_values"]) for sm, v in k.get("per_sm", {}).items() if v.get("bad_values")}}
                                            for k in native.get("kernels", []) if "kernel" in k]} if native else None,
                     "pack_id": pack.get("pack_id") or (ref.get("version") if d.get("probes") else None),
                     "pack_sha256": pack.get("pack_sha256") or (ref.get("sha256") if d.get("probes") else None),
                     "provenance": pack.get("provenance") or d.get("provenance", "NOT_TESTED"),
                     "experience_completed": min(len(completed), 12),
                     "scenarios": scenario_rows(c),
                     "probes_completed": int((d.get("assessment") or {}).get("probes_completed", 0)),
                     "checked_values": int((d.get("assessment") or {}).get("checked_values", 0)),
                     "bad_values": int((d.get("assessment") or {}).get("bad_values", 0)),
                     "bad_value_count_kind": (d.get("assessment") or {}).get("bad_value_count_kind", "exact"),
                     "workflow_complete": bool(c.get("workflow_complete", False)),
                     "clock_scope": "preflight_snapshot_not_load_frequency"})
        cards.append(card)
        if share_values:
            for r in c.get("scenarios", []):
                if "values" in r:
                    samples.append({"card_slot": slot, "kind": "experience", "source_id": short_id(r["scenario"]),
                                    "shape": r["output_shape"], "values": r["values"][:16]})
            for r in d.get("probes", []) + pack.get("probes", []):
                if "values" in r and r.get("values"):
                    row = {"card_slot": slot, "kind": "probe", "source_id": short_id(r["probe_id"]),
                           "iteration": max(int(r.get("iterations_completed", 1)) - 1, 0) if "iterations_completed" in r else r.get("iteration"),
                           "shape": r.get("output_shape") or [max(1, int(x)) for x in r.get("shape", [1])],
                           "values": r["values"][:32], "failed": bool(r.get("failed"))}
                    if isinstance(r.get("output_sha256"), list) and r["output_sha256"]:
                        row["actual_sha256"] = r["output_sha256"][-1]
                        row["expected_sha256"] = r["expected_sha256"][-1]
                    elif isinstance(r.get("actual_sha256"), str):
                        row["actual_sha256"] = r["actual_sha256"]
                        row["expected_sha256"] = r["expected_sha256"]
                    samples.append(row)
    return cards, samples


def make_submission(run_dir: Path, *, share_values=False, name="", email="",
                    allow_contact=False, acknowledge=False) -> dict:
    report = load_json(run_dir / "report.json")
    name, email = name.strip(), email.strip()
    if len(name) > 80 or any(ord(c) < 32 for c in name):
        raise ValueError("Name is too long or contains control characters")
    if email and (len(email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email)):
        raise ValueError("Email format invalid")
    if email and not allow_contact:
        raise ValueError("Email requires separate contact consent")
    if name and not acknowledge:
        raise ValueError("Name requires separate acknowledgement consent")
    if acknowledge and not name:
        raise ValueError("Acknowledgement consent requires a chosen display name")
    if allow_contact and not email:
        raise ValueError("Contact consent requires an email")
    cards, samples = _check_cards(report, share_values)
    payload = {"schema": "aritheia.submission.v1", "run_id": report["run_id"],
               "client_version": report.get("client_version"), "build_id": report.get("build_id"),
               "started_at": report.get("started_at"), "finished_at": report.get("finished_at"),
               "environment": {k:report.get("environment",{}).get(k) for k in ("python","os","torch","cuda","driver","numpy","transformers","cryptography")}, "cards": cards, "numeric_samples": samples,
               "consent": {"summary": True, "numeric_values": bool(share_values), "version": CONSENT_VERSION},
               "contact": {"name": name or None, "email": email or None, "allow_contact": bool(allow_contact), "acknowledge": bool(acknowledge)}}
    if len(canonical(payload)) > 2 * 1024 * 1024:
        raise ValueError("Upload preview exceeds 2 MiB; export fewer cards or samples")
    return payload


EXPORT_SCHEMA = "aritheia.export.v1"
CHECK_SCHEMAS = ("aritheia.local.v2", "aritheia.stack-check.v1")
MAX_FAILURES = 8
_DIFFER = re.compile(r"\((\d+) of (\d+) differ\)")


class UnknownFolder(ValueError):
    """A folder that is not an Aritheia output folder."""


def folder_kind(run_dir: Path):
    """(kind, document) of an output folder: run, check, stack-check, soak, ops or consistency."""
    run_dir = Path(run_dir)

    def read(name):
        try:
            return load_json(run_dir / name)
        except (OSError, ValueError):
            raise UnknownFolder(f"{run_dir}: {name} could not be read (not valid JSON, or not readable).") from None
    if (run_dir / "run.json").is_file():
        return "run", read("run.json")
    if (run_dir / "report.json").is_file():
        doc = read("report.json")
        kind = {"aritheia.local.v2": "check", "aritheia.stack-check.v1": "stack-check", "aritheia.soak.v1": "soak",
                "aritheia.ops.v1": "ops"}.get(doc.get("schema"))
        if kind is None and doc.get("schema") is None and isinstance(doc.get("cards"), list):
            kind = "check"  # a check report written before reports carried a schema
        if kind:
            return kind, doc
        raise UnknownFolder(f"{run_dir}: report.json has an unknown schema ({doc.get('schema')!r})")
    reports = sorted(run_dir.glob("consistency-report.json")) or sorted(run_dir.glob("consistency-report-*/consistency-report.json"),
                                                                         key=lambda q: q.stat().st_mtime)
    if reports:
        return "consistency", read(str(reports[-1].relative_to(run_dir)))
    found = ", ".join(sorted(q.name for q in run_dir.iterdir())[:6]) if run_dir.is_dir() else "no such folder"
    raise UnknownFolder(f"{run_dir}: not an Aritheia output folder (found: {found or 'nothing'}). Use a folder with run.json "
                        "(aritheia run), report.json (check, stack-check, soak, ops) or a consistency report.")


def _text(v):
    return None if v is None else re.sub(r"[^A-Za-z0-9_.:+ x/-]", "_", str(v))[:80]


def _int(v):
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        return None


def _device(d):
    d = d or {}
    return {"model": _text(d.get("model")), "compute_capability": _text(d.get("compute_capability")),
            "memory_mib": _int(d.get("memory_mib"))}


def _evidence(step_dir: Path, rel):
    if not rel or ".." in str(rel):
        return {}
    for q in [step_dir / rel / "first_failure.json", *step_dir.glob(f"pass-*/{rel}/first_failure.json"),
              *step_dir.glob(f"*/{rel}/first_failure.json")]:
        if q.is_file():
            try:
                return load_json(q)
            except (OSError, ValueError):
                return {}
    return {}


def _failures(kind, doc, step_dir, share_values):
    """At most MAX_FAILURES failing cases: path, data type, shape, seed or round, wrong values, class, known issue."""
    r = doc.get("result") or {}
    if kind == "soak":
        rows = list(r.get("failures") or [])
    else:
        rows = [f for e in (r.get("ops") or {}).values() for f in e.get("failures", [])]
    out = []
    for f in rows[:MAX_FAILURES]:
        attr = f.get("attribution") or {}
        ki = f.get("known_issue") or f.get("known_candidate")  # an entry id (soak) or {"entry": ..., "detail": ...} (ops)
        known = (ki.get("entry") if isinstance(ki, dict) else ki if isinstance(ki, str) else None) or attr.get("entry")
        ev = _evidence(step_dir, f.get("evidence"))
        row = {"verdict": _text(f.get("verdict") or "FAIL_NUMERICAL"), "class": _text(attr.get("class")),
               "known_issue": _text(known)}
        if kind == "soak":
            plan = ev.get("plan") or {}
            row.update(precision_path=_text(f.get("precision_path")), data=_text(f.get("kind")), exec_mode=_text(f.get("exec_mode")),
                       round=_int(f.get("round")), bad_values=_int(f.get("bad_values")),
                       shape={k: _int(plan[k]) for k in ("batch", "m", "k", "n") if k in plan} or None)
            if share_values:
                row["witnesses"] = [{"index": [_int(i) for i in (w.get("index") if isinstance(w.get("index"), list) else [w.get("index")])][:4],
                                     "expected": w.get("expected"), "actual": w.get("actual")}
                                    for w in (ev.get("witnesses") or [])[:16]]
        else:
            p = f.get("params") or {}
            m = _DIFFER.search(str(f.get("detail") or ""))
            row.update(op=_text(f.get("op")), mode=_text(f.get("mode")), precision_path=_text(p.get("path") or p.get("dtype")),
                       dtype=_text(p.get("dtype")), seed=_int(f.get("seed")), bad_values=_int(m.group(1)) if m else None,
                       shape={k: _int(p[k]) for k in ("batch", "m", "k", "n") if k in p} or None)
            if share_values:
                row["detail"] = str(f.get("detail") or "")[:300]
        out.append(row)
    return out


def _step(kind, doc, step_dir, share_values):
    """One step of an export, from the contribution record builders where they exist (no pseudonym)."""
    from types import SimpleNamespace
    from .contribution import ops_record, soak_record
    if kind in ("check", "stack-check"):
        cards, samples = _check_cards(doc, share_values)
        return {"command": kind, "cards": cards, **({"numeric_samples": samples} if share_values else {})}
    if kind == "soak":
        dev = _device(doc.get("device"))
        card = SimpleNamespace(**dev)
        return {"command": "soak", "device": dev, "record": soak_record(doc, card, None),
                "failures": _failures("soak", doc, step_dir, share_values)}
    if kind == "ops":
        dev = _device(doc.get("card") or {"model": doc.get("device")})
        card = SimpleNamespace(**dev)
        rec = ops_record(doc, card, None)
        return {"command": "ops", "device": dev, "record": rec, "attribution_counts": _counts(doc),
                "failures": _failures("ops", doc, step_dir, share_values)}
    if kind == "consistency":
        return {"command": "consistency", "cards": [{"label": _text(c.get("label")), "verdict": _text(c.get("verdict"))}
                                                    for c in (doc.get("cards") or [])[:64]],
                "groups": [{"model": _text((g.get("key") or {}).get("model")), "precision": _text((g.get("key") or {}).get("precision")),
                            "cards": _int(g.get("cards")), "judged": bool(g.get("judged"))} for g in (doc.get("groups") or [])[:32]]}
    raise UnknownFolder(kind)


def _counts(doc):
    a = (doc.get("result") or {}).get("attribution") or {}
    classes = a.get("all_classes") or []
    return {c: classes.count(c) for c in sorted(set(classes))} if classes else None


def make_export(run_dir: Path, *, share_values=False, name="", email="", allow_contact=False, acknowledge=False) -> dict:
    """The local export of any output folder. A check or stack-check folder keeps the submission format; the others
    and run folders use aritheia.export.v1. Whitelisted fields only: no host name, path, UUID or token."""
    run_dir = Path(run_dir)
    kind, doc = folder_kind(run_dir)
    if kind in ("check", "stack-check"):
        return make_submission(run_dir, share_values=share_values, name=name, email=email, allow_contact=allow_contact,
                               acknowledge=acknowledge)
    if name or email or allow_contact or acknowledge:
        raise ValueError("A name or email can only be attached to the export of a check folder")
    steps = []
    if kind == "run":
        for st in doc.get("steps") or []:
            entry = {"name": _text(st.get("name")), "status": _text(st.get("status")), "exit_code": _int(st.get("exit_code"))}
            try:
                sk, sd = folder_kind(run_dir / str(st.get("name")))
                entry.update(_step(sk, sd, run_dir / str(st.get("name")), share_values))
            except (UnknownFolder, OSError, ValueError):
                entry["missing"] = True
            steps.append(entry)
    else:
        status = (doc.get("result") or {}).get("status") or doc.get("status")
        steps.append({"name": kind, "status": _text(status), **_step(kind, doc, run_dir, share_values)})
    meta = doc
    if kind == "consistency":  # the versions are in the card summaries next to the report
        sums = sorted(run_dir.glob("summary-*.json")) or sorted(run_dir.parent.glob("summary-*.json"))
        meta = load_json(sums[0]) if sums else {}
    env = meta.get("environment") or {}
    payload = {"schema": EXPORT_SCHEMA, "kind": kind, "client_version": meta.get("client_version"), "build_id": meta.get("build_id"),
               "environment": {k: env.get(k) for k in ("python", "os", "torch", "cuda", "driver", "numpy", "cryptography")},
               "status": _text(doc.get("status") or (doc.get("result") or {}).get("status")),
               "attribution_counts": doc.get("attribution_counts") if kind == "run" else None,
               "steps": steps, "consent": {"summary": True, "numeric_values": bool(share_values), "version": CONSENT_VERSION}}
    if len(canonical(payload)) > 2 * 1024 * 1024:
        raise ValueError("Export exceeds 2 MiB")
    return payload


def prepare(run_dir: Path, **kwargs) -> tuple[Path, str]:
    payload = make_export(run_dir, **kwargs)
    p = Path(run_dir) / "upload_preview.json"
    save_json(p, payload)
    return p, digest(canonical(payload))


def _vault(run_dir):
    p=run_dir/'sessions.private.json'
    vault=load_json(p) if p.exists() else {'schema':'computeproof.sessions.v1','sessions':[]}
    legacy=run_dir/'session.private.json'
    if legacy.exists():
        session=load_json(legacy)
        if session.get('api_url') and not any(v['id']==session['id'] and v['api_url']==session['api_url'] for v in vault['sessions']):
            vault['sessions'].append(session)
            save_json(p,vault)
    return p,vault


def _validate_session(session):
    if not re.fullmatch(r'[a-f0-9]{32}',session['id']) or not isinstance(session['token'],str) or not session['token']:
        raise ValueError('Invalid collector session')


def upload_preview(run_dir: Path, config, confirmed_sha: str) -> dict:
    if load_json(run_dir/'report.json').get('cpu_demo'):
        raise ValueError('CPU software demonstration results are not entered into the GPU collection database')
    payload=load_json(run_dir/'upload_preview.json',2*1024*1024)
    if digest(canonical(payload)) != confirmed_sha:
        raise ValueError('The preview has changed; confirm the summary again. Nothing was uploaded.')
    if not config.api_url:
        raise ValueError('No public receiving address is configured; the preview is saved locally.')
    origin=config.api_url.rstrip('/')
    t=Transport(config.network_timeout,config.allow_local_http)
    path,vault=_vault(run_dir)
    # An immutable prior receipt is sufficient for an identical explicit retry, even after TTL.
    for v in vault['sessions']:
        if v['api_url']==origin and not v.get('withdrawn') and v.get('payload_sha256')==confirmed_sha and v.get('receipt'):
            return {**v['receipt'],'idempotent_replay':True}
    session=next((v for v in reversed(vault['sessions']) if v['api_url']==origin and not v.get('withdrawn')
                  and v.get('expires_unix',0)>=int(time.time()) and v.get('payload_sha256') in (None,confirmed_sha)),None)
    if session is None:
        cards={'cards':[{k:c[k] for k in ('model','memory_mib','core_clock_mhz')} for c in payload['cards']]}
        session={**t.json(origin+'/v1/bootstrap',payload=cards)['session'],'api_url':origin}
        _validate_session(session)
        vault['sessions'].append(session)
    _validate_session(session)
    # Persist credentials BEFORE submission; uncertain network outcomes remain withdrawable/retryable.
    session['payload_sha256']=confirmed_sha
    save_json(path,vault)
    reply=t.json(origin+f"/v1/sessions/{session['id']}/submissions",payload=payload,token=session['token'])
    session['receipt']=reply
    save_json(path,vault)
    save_json(run_dir/'upload_receipt.json',reply)
    return reply


def withdraw(run_dir: Path, config) -> dict:
    origin=config.api_url.rstrip('/')
    path,vault=_vault(run_dir)
    sessions=[s for s in vault['sessions'] if s['api_url']==origin and not s.get('withdrawn')]
    if not sessions:
        if any(s['api_url']==origin and s.get('withdrawn') for s in vault['sessions']):
            return {'withdrawn':True,'already_withdrawn':True}
        raise ValueError('No withdrawal credential is saved for this receiving address; use the configuration of the original '
                         'submission. A credential of an earlier version that is not bound to an address needs its origin checked first.')
    t=Transport(config.network_timeout,config.allow_local_http)
    receipts=[]
    for session in sessions:
        _validate_session(session)
        reply=t.json(origin+f"/v1/sessions/{session['id']}",method='DELETE',token=session['token'])
        session['withdrawn']=True; session['withdrawal_receipt']=reply
        save_json(path,vault); receipts.append(reply)
    result={'withdrawn':True,'deleted':True,'sessions_withdrawn':len(receipts),'receipts':receipts}
    save_json(run_dir/'withdrawal_receipt.json',result)
    return result

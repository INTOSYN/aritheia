# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Local static report: no scripts, remote assets, cookies, or telemetry.
Two layers per card: ordinary scenario outcomes (descriptive) and exact probes
(arithmetic verdicts). They are shown side by side, never merged."""
from html import escape
from pathlib import Path
from .common import atomic_bytes

COVERAGE_TEXT = {"PASS": "Pass", "ANOMALY": "Anomaly", "UNSUPPORTED": "Not supported",
                 "SKIPPED": "Skipped", "NOT_RUN": "Not run", "INCOMPLETE": "Incomplete"}


def native_status(native) -> str:
    from .cli import native_status_text
    return native_status_text(native) if native else "Not run"


def coverage_html(coverage) -> str:
    if not coverage:
        return ""
    rows = "".join(
        "<tr><td>" + escape(str(r.get("label"))) + "</td><td>" + escape(str(r.get("layer"))) + "</td><td>" +
        escape(str(r.get("unit_hint") or "—")) + "</td><td class='" +
        ("bad" if r["status"] == "ANOMALY" else "ok" if r["status"] == "PASS" else "warn") + "'>" +
        escape(COVERAGE_TEXT.get(r["status"], r["status"])) + "</td><td>" + escape(str(r.get("reason") or "—")) + "</td><td>" +
        escape(f"{r['probes_completed']}/{r['probes_total']}" if r.get("probes_total") else "—") + "</td><td>" +
        escape(f"{r.get('checked_values', 0):,}") + "</td><td>" + escape(f"{r.get('bad_values', 0):,}") + "</td></tr>"
        for r in coverage.get("rows", []))
    sw = coverage.get("software", {})
    software = " · ".join(escape(f"{k}: {v if v is not None else 'unavailable'}") for k, v in sw.items())
    return ("<h3>Coverage by path</h3><div class='wrap'><table><thead><tr><th>Path</th><th>Layer</th><th>Typical hardware path (not observed)</th><th>Status</th>"
            "<th>Reason</th><th>Probes</th><th>Checked values</th><th>Mismatch lower bound</th></tr></thead><tbody>" + rows +
            "</tbody></table></div><p><small>Software versions: " + software + "</small></p><p class='notice'>" +
            escape(str(coverage.get("statement", ""))) + "</p>")


STATUS_TEXT = {
    "NO_ANOMALY_OBSERVED": "No anomaly observed in this run",
    "NUMERICAL_ANOMALY_DETECTED": "Numerical anomaly observed",
    "INCOMPLETE": "Test incomplete (not a pass)",
}


def render_report(report: dict, path: Path) -> None:
    pieces = []
    for i, card in enumerate(report["cards"]):
        d = card["diagnosis"]
        status = card.get("overall_status", d["status"])
        a = d.get("assessment") or d.get("software_assessment") or {}
        software_note = ("<p class='INCOMPLETE'>CPU software run: these checks validate the software workflow and reference consistency, not GPU hardware.</p>"
                         if report.get("cpu_demo") else
                         "<p class='INCOMPLETE'><strong>Software-stack check, not an NVIDIA hardware result.</strong> Matrix probes ran through PyTorch on "
                         + escape(str(card.get("local_device"))) + "; no memory round trip and no native probes.</p>"
                         if report.get("kind") == "software_stack" else "")
        probes = "".join(
            "<tr><td>" + escape(str(p.get("probe_id"))) + "</td><td>" + escape(str(p.get("precision_path") or p.get("precision") or "—")) +
            "</td><td>" + escape("×".join(str(x) for x in p.get("shape", []))) +
            "</td><td>" + escape(str(p.get("layout", ""))) + "</td><td>" + escape(str(p.get("iterations_completed", 0))) +
            "</td><td>" + escape(f"{p.get('checked_values', 0):,}") + "</td><td>" + escape(f"{p.get('bad_values', 0):,}") +
            "</td><td class='" + ("bad" if p.get("arithmetic_verdict") == "FAIL_NUMERICAL" else "ok") + "'>" +
            escape(str(p.get("arithmetic_verdict", "NOT_ASSESSED"))) + "</td></tr>"
            for p in d.get("probes", []))
        native = card.get("native") or {}
        native_rows = "".join(
            "<tr><td>" + escape(str(k.get("kernel"))) + "</td><td>" + escape(str(k.get("iterations_completed", 0))) + " × " +
            escape(str(k.get("blocks_per_iteration", 0))) + " blocks</td><td>" + escape(f"{len(k.get('observed_logical_sms', []))}/{k.get('sm_count', '?')}") +
            "</td><td>" + escape(str(k.get("migrated_or_invalid_blocks", 0))) + "</td><td>" + escape(f"{k.get('checked_values', 0):,}") +
            "</td><td>" + escape(f"{k.get('bad_values', 0):,}") + "</td><td>" + escape(", ".join(str(x) for x in k.get("bad_sms", [])) or "—") +
            "</td><td class='" + ("bad" if k.get("arithmetic_verdict") == "FAIL_NUMERICAL" else "ok") + "'>" +
            escape(str(k.get("arithmetic_verdict", "NOT_ASSESSED"))) + " / " + escape(str(k.get("coverage_verdict", ""))) + "</td></tr>"
            for k in native.get("kernels", []))
        per_sm_rows = ""
        for k in native.get("kernels", []):
            if k.get("bad_sms"):
                per_sm_rows += "<p>" + escape(str(k["kernel"])) + " Mismatch lower bounds by logical SM: " + escape(", ".join(
                    f"SM{sm}: {v['bad_values']:,}/{v['blocks']} blocks" for sm, v in k.get("per_sm", {}).items() if v.get("bad_values"))) + "</p>"
        native_html = ("<h3>Native SM-coverage probes (native-signed-unit-smid-v1; precompiled kernels loaded through the driver API)</h3><p>Status: <strong>" +
                       escape(native_status(native)) + "</strong>" +
                       "</p><div class='wrap'><table><thead><tr><th>Kernel</th><th>Iterations x blocks</th><th>Observed logical SMs</th><th>Migrated/invalid blocks</th><th>Checked values</th><th>Mismatch lower bound</th><th>Logical SMs with mismatches</th><th>Verdict / coverage</th></tr></thead><tbody>" +
                       (native_rows or "<tr><td colspan='8'>Not run</td></tr>") + "</tbody></table></div>" + per_sm_rows +
                       "<p><small>SMIDs are logical identifiers. Coverage counts only blocks whose start and end SMIDs match; they do not identify physical cores or Tensor Core units.</small></p>") if native else ""
        pack = card.get("pack_diagnosis")
        pack_html = ("<p>Signed experimental pack: <strong>" + escape(str(pack.get("status"))) + "</strong> · " +
                     escape(str(pack.get("provenance", ""))) + " · " + escape(str(pack.get("pack_id", ""))) + "</p>") if pack else ""
        pieces.append(
            "<section><h2>GPU " + str(i + 1) + " · " + escape(str(card["model"])) + "</h2><p>" + str(int(card["memory_mib"])) +
            " MiB · Preflight clock snapshot " + escape(str(card.get("core_clock_mhz") if card.get("core_clock_mhz") is not None else "unavailable")) +
            " MHz · Test: <strong class='" + escape(status) + "'>" + escape(status) + "</strong> — " + escape(STATUS_TEXT.get(status, "")) +
            "</p><p>" + escape(str(d.get("reason", ""))) + "</p>" + software_note +
            "<p>Probes " + str(a.get("probes_completed", 0)) + "/" + str(a.get("probes_total", 0)) + " completed; checked " +
            f"{a.get('checked_values', 0):,}" + " values, mismatch lower bound " + f"{a.get('bad_values', 0):,}" + ".</p>" + pack_html +
            coverage_html(card.get("coverage")) +
            "<h3>Exact probes (torch-signed-unit-exact-v1)</h3><div class='wrap'><table><thead><tr><th>Probe</th><th>Precision</th><th>Shape b x m x k x n</th><th>Layout</th><th>Iterations</th><th>Checked values</th><th>Mismatch lower bound</th><th>Verdict</th></tr></thead><tbody>" +
            (probes or "<tr><td colspan='8'>No exact probes run on this device</td></tr>") + "</tbody></table></div>" + native_html + "</section>")
    sel = report.get("selection", {})
    ref = report.get("reference", {})
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'none'">
<title>Aritheia · GPU numerical check report</title><style>
body{margin:0;background:#f5f7fa;color:#172330;font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:36px 24px}h1{font-size:30px;margin:6px 0}h3{margin:22px 0 8px}
section{margin:32px 0;background:white;border:1px solid #dce3eb;border-radius:12px;padding:20px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid #e5eaf0;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f0f4f8}.wrap{overflow-x:auto}.bad{color:#a11;font-weight:600}.ok{color:#176}
.notice{background:#e8eef5;padding:14px 18px;border-radius:10px}small{color:#526474}
.warn{color:#8a5a00}.NO_ANOMALY_OBSERVED{color:#176}.NUMERICAL_ANOMALY_DETECTED{color:#a11}.INCOMPLETE{color:#8a5a00}
</style></head><body><main><small>ARITHEIA / LOCAL REPORT</small><h1>GPU numerical check results</h1>
<div class="notice">An exact-probe mismatch records a discrepancy in a tested computation or transfer. The verdict applies to the listed paths, shapes, seeds and budgets under the recorded software versions; a pass is not a statement that the whole GPU is fault-free. Native probe results describe logical SM coverage.</div>'''
    import json
    page += "<p><small>Started: " + escape(str(report.get('started_at',''))) + "; finished: " + escape(str(report.get('finished_at',''))) + "; environment: " + escape(json.dumps(report.get('environment',{}),ensure_ascii=False)) + "; Source build digest: " + escape(str(report.get('build_id',''))) + "</small></p>"
    page += "<p>Scope: numerical checks only" + (" · <strong>software-stack check, not an NVIDIA hardware result</strong>" if report.get("kind") == "software_stack" else "") + "</p>"
    mp = report.get("matrix_precisions") or {}
    if mp:
        page += "<p>Matrix precision paths requested: " + escape(", ".join(mp.get("requested", []))) + " (selection: " + escape(str(mp.get("selection"))) + "; user-call layer via PyTorch)</p>"
    page += "".join(pieces)
    page += ("<section><h3>Selection and reference</h3><p>Matrix probe groups: " +
             escape(", ".join(sel.get("selected", [])) or "none") + "</p>" +
             "<p>Fixed reference " + escape(str(ref.get("version", ""))) + " · SHA-256 " + escape(str(ref.get("sha256", ""))) +
             " · Contract " + escape(str(ref.get("contract", ""))) + " · Seeds " + escape(str(ref.get("iterations", ""))) + "</p>" +
             "<p>Run ID: " + escape(report["run_id"]) + " · Client " + escape(str(report.get("client_version", ""))) + "</p></section></main></body></html>")
    atomic_bytes(path, page.encode("utf-8"))


def render_soak(report: dict, path: Path) -> None:
    """Static long-run report; same no-script, no-remote-asset policy as render_report."""
    r = report.get("result") or {}
    dev = report.get("device", {})
    rows = "".join(
        "<tr><td>" + escape(str(c["kind"])) + "</td><td>" + escape(str(c["precision_path"]) + (f" [{c['exec_mode']}]" if c.get("exec_mode") else "")) + "</td><td>" +
        escape(f"{c['rounds']:,}") + "</td><td>" + escape(f"{c['passed']:,}") + "</td><td class='" +
        ("bad" if c["failed"] else "ok") + "'>" + escape(f"{c['failed']:,}") + "</td><td>" + escape(f"{c['errors']:,}") +
        "</td><td>" + escape(f"{c.get('skipped_memory', 0):,}") +
        "</td><td>" + escape(f"{c['checked_values']:,}") + "</td><td>" + escape(f"{c['bad_values']:,}") + "</td></tr>"
        for _, c in sorted((r.get("cells") or {}).items()))
    unsupported = "".join("<li>" + escape(f"{x['path']}: not supported ({x.get('reason')})") + "</li>"
                          for x in r.get("precision_paths", []) if x.get("support") != "SUPPORTED") + "".join(
        "<li>" + escape(f"{x['kind']} on {x['precision_path']}: not supported on this backend ({x.get('reason')})") + "</li>"
        for x in r.get("unsupported_pairs", []))
    failures = "".join("<li>" + escape(f"round {f['round']} · {f['kind']} · {f['precision_path']} · bad values {f['bad_values']:,} · evidence {f['evidence']}") + "</li>"
                       for f in r.get("failures", []))
    banner = ("<p class='INCOMPLETE'><strong>Software-stack check, not an NVIDIA hardware result.</strong></p>"
              if report.get("kind") == "software_stack" else "")
    if report.get("platform_warning"):  # JAX ran on CPU although an accelerator was available
        banner += "<p class='NUMERICAL_ANOMALY_DETECTED'><strong>" + escape(report["platform_warning"]) + "</strong></p>"
    for a in r.get("attention") or []:  # soak: an unclean precision measurement needs attention
        banner += ("<p class='NUMERICAL_ANOMALY_DETECTED'><strong>Needs attention on " + escape(str(a.get("path"))) + ":</strong> " +
                   escape("; ".join(a.get("reasons", []))) +
                   (escape(". The platform's arithmetic on this path does not behave like one fixed format; this is a software-stack check, so it says nothing about hardware; the path's bounds were kept as declared") + ".</p>" if report.get("kind") == "software_stack"
                    else ". This cannot be told apart from a hardware fault; re-check with aritheia check.</p>"))
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src \'none\'">'
            '<title>Aritheia · long-run random probes</title><style>body{font:15px/1.6 system-ui,sans-serif;margin:24px;color:#172330}'
            'table{border-collapse:collapse}th,td{border-bottom:1px solid #e5eaf0;padding:4px 8px;text-align:left}'
            '.bad{color:#a11;font-weight:600}.ok{color:#176}.INCOMPLETE{color:#8a5a00}.notice{background:#e8eef5;padding:12px}</style></head><body>'
            "<h1>Long-run random exact probes</h1>" + banner +
            "<p>" + escape(f"{dev.get('local_device')} · {dev.get('model')} · status {r.get('status')} ({r.get('stop_reason')}) · "
                           f"{r.get('rounds_completed', 0):,} rounds · seed {report.get('seed')} · generator {report.get('generator')}") + "</p>"
            "<table><thead><tr><th>Data</th><th>Precision</th><th>Rounds</th><th>Passed</th><th>Failed</th><th>Errors</th><th>Skipped (memory)</th>"
            "<th>Checked values</th><th>Bad values</th></tr></thead><tbody>" + (rows or "<tr><td colspan='9'>No rounds</td></tr>") +
            "</tbody></table>" + ("<ul>" + unsupported + "</ul>" if unsupported else "") +
            ("<h3>Failures (replay offline with aritheia replay)</h3><ul>" + failures + "</ul>" if failures else "") +
            "<p><small>Software: " + escape(str(r.get("stack"))) + " · host/device time ratio " +
            escape(str(r.get("host_to_device_time_ratio"))) + "</small></p><p class='notice'>" +
            escape(str(report.get("statement", ""))) + "</p></body></html>")
    atomic_bytes(path, page.encode("utf-8"))


def render_consistency(report: dict, path: Path) -> None:
    groups = ""
    for g in report.get("groups", []):
        k = g["key"]
        head = escape(f"{k.get('model')} · {k.get('precision')} · driver {k.get('driver')} · CUDA {k.get('cuda')} · cuBLAS {k.get('cublas')} · "
                      f"cuDNN {k.get('cudnn')} · torch {k.get('torch')} · {g['cards']} card(s)")
        note = "" if g["judged"] else "<p class='INCOMPLETE'>Fewer than 3 cards: nothing is judged in this group.</p>"
        if g.get("software_stack_only"):
            note += "<p class='INCOMPLETE'>Software-stack check, not an NVIDIA hardware result.</p>"
        if g.get("caveat"):
            note += "<p class='warn'>" + escape(g["caveat"]) + "</p>"
        if g.get("math_mode"):
            note += "<p><small>Pinned math modes: " + escape(", ".join(f"{k}={v}" for k, v in sorted(g["math_mode"].items()))) + "</small></p>"
        rows = "".join("<tr><td>" + escape(name) + "</td><td class='" + ("bad" if o["verdict"] == "MAJORITY_WITH_OUTLIERS" else "ok" if o["verdict"] == "CONSISTENT" else "warn") +
                       "'>" + escape(o["verdict"]) + "</td><td>" + escape(str(o["distinct_results"])) + "</td><td>" +
                       escape(", ".join(f"{m}" for m, v in zip(g["members"], o["cards"].values()) if v == "OUTLIER") or "—") + "</td></tr>"
                       for name, o in g["operators"].items())
        groups += ("<section><h3>" + head + "</h3>" + note + "<table><thead><tr><th>Operator</th><th>Verdict</th><th>Distinct results</th>"
                   "<th>Outlier cards</th></tr></thead><tbody>" + rows + "</tbody></table></section>")
    cards = "".join("<tr><td>" + escape(str(c["label"])) + "</td><td class='" + ("bad" if c["verdict"] == "OUTLIER" else "ok" if c["verdict"] == "CONSISTENT_WITH_GROUP" else "warn") +
                    "'>" + escape(c["verdict"]) + "</td></tr>" for c in report.get("cards", []))
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src \'none\'">'
            '<title>Aritheia · group consistency</title><style>body{font:15px/1.6 system-ui,sans-serif;margin:24px;color:#172330}'
            'table{border-collapse:collapse}th,td{border-bottom:1px solid #e5eaf0;padding:4px 8px;text-align:left}'
            '.bad{color:#a11;font-weight:600}.ok{color:#176}.warn,.INCOMPLETE{color:#8a5a00}.notice{background:#e8eef5;padding:12px}</style></head><body>'
            "<h1>Group consistency (same model, same software stack)</h1><p class='notice'>" + escape(report.get("statement", "")) + "</p>"
            "<h3>Cards</h3><table><thead><tr><th>Card</th><th>Verdict</th></tr></thead><tbody>" + cards + "</tbody></table>" + groups +
            "</body></html>")
    atomic_bytes(path, page.encode("utf-8"))


def render_ops(report: dict, path: Path) -> None:
    """Operator-check report: systematic and rounding results in separate tables; no scripts, no remote assets."""
    r = report.get("result") or {}
    words = {"PASS": "Pass", "RESULT_ERROR": "Result error", "PRECISION_SETTING_DIFFERENCE": "Precision-setting difference",
             "NOT_APPLICABLE": "Not applicable", "RUNTIME_ERROR": "Runtime error", "SKIPPED_BUDGET": "Skipped (budget)",
             "INVALID_SHAPE": "Invalid shape", "PRECONDITION_NOT_MET": "Precondition not met",
             "BOUND_EXCEEDED": "Outside the derived bound (platform model?)", "SELF_CONSISTENCY_DIFFERENCE": "Self-consistency difference"}

    def table(group):
        rows = ""
        for name, e in r.get("ops", {}).items():
            cat = "rounding" if e["category"] == "rounding" else "systematic"
            if cat != group:
                continue
            for mode, counts in e["by_mode"].items():
                cls = "bad" if counts.get("RESULT_ERROR") else "warn" if counts.get("PRECISION_SETTING_DIFFERENCE") or counts.get("RUNTIME_ERROR") else "ok"
                fails = [f for f in e["failures"] if f["mode"] == mode]
                minimal = "; ".join(escape(str(f.get("minimal_params") or f["params"])) for f in fails[:2])
                attr = (e.get("attribution") or {}).get(mode, {}).get("condition", "")
                if group == "rounding":
                    ratio = (e.get("max_ratio") or {}).get(mode, {}).get("ratio")
                    attr = f"layer ({e.get('layer')})" + (f"; max error/bound {ratio:.3g}" if ratio is not None else "")
                    if e.get("na_reasons"):
                        attr += "; not judged: " + "; ".join(f"{c}x {w}" for w, c in sorted(e["na_reasons"].items(), key=lambda kv: -kv[1])[:4])
                rows += ("<tr><td>" + escape(name) + "</td><td>" + escape(mode) + "</td><td class='" + cls + "'>" +
                         escape(", ".join(f"{words.get(k, k)} {v}" for k, v in sorted(counts.items()))) + "</td><td>" + (minimal or "—") +
                         "</td><td>" + escape(attr or "—") + "</td><td>" + escape(str(e.get("not_applicable") or "")) + "</td><td><small>" +
                         escape(str(e.get("note") or "")) + "</small></td></tr>")
        return ("<table><thead><tr><th>Operator</th><th>Mode</th><th>Results</th><th>Minimal failing shape</th><th>Fails when</th>"
                "<th>Not applicable</th><th>Why the answer is unique</th></tr></thead><tbody>" + (rows or "<tr><td colspan='7'>None</td></tr>") + "</tbody></table>")
    b = r.get("backend") or {}
    banner = ("<p class='INCOMPLETE'><strong>Software-stack check, not an NVIDIA hardware result.</strong></p>"
              if report.get("kind") == "software_stack" else "")
    if report.get("platform_warning"):  # JAX ran on CPU although an accelerator was available
        banner += "<p class='NUMERICAL_ANOMALY_DETECTED'><strong>" + escape(report["platform_warning"]) + "</strong></p>"
    st = report.get("statements", {})
    from .ops_runner import not_judged_cases, not_judged_warning
    warning = not_judged_warning([r])  # Information only: no verdict, conclusion or exit code depends on it
    not_judged = ""
    if warning:
        cases = not_judged_cases(r)
        not_judged = ("<p class='warn'><strong>" + escape(warning[0]) + "</strong><br>"
                      + "<br>".join(escape(x.strip()) for x in warning[1:]) + "</p>"
                      + (f"<details><summary>Cases not judged ({len(cases)})</summary><table><thead><tr><th>Operator</th>"
                         "<th>Mode</th><th>Parameters</th><th>Detail</th></tr></thead><tbody>"
                         + "".join(f"<tr><td>{escape(str(f.get('op')))}</td><td>{escape(str(f.get('mode')))}</td>"
                                   f"<td><small>{escape(str(f.get('params')))}</small></td>"
                                   f"<td><small>{escape(str(f.get('detail'))[:600])}</small></td></tr>" for f in cases)
                         + "</tbody></table></details>" if cases else ""))
    prow = ""
    for row in r.get("platform") or []:
        if "multiply_format" not in row:
            prow += "<tr><td>" + escape(str(row.get("path"))) + "</td><td colspan='6'>" + escape(str(row.get("error") or row.get("classification"))) + "</td></tr>"
            continue
        alg = row.get("algorithm")
        alg_text = "—" if not alg else ("consistent with multiply-then-add" if alg["consistent_with_naive"] else
                                         "differences recorded, not judged (library-selected algorithm)" if alg.get("verdict") == "NON_NAIVE_ALGORITHM"
                                         else str(alg.get("note")) if alg.get("verdict") == "REDUCED_OPERAND_PRECISION"
                                         else "NEEDS ATTENTION: " + str(alg.get("reason") or ""))
        if row.get("attention"):
            alg_text += " · needs attention: " + "; ".join(row["attention"])
        prow += ("<tr><td>" + escape(row["path"]) + "</td><td>" + escape(row["mode"]) + "</td><td>" + escape(row["declared"]) + "</td><td>" +
                 escape(row["multiply_format"]) + "</td><td>" + escape(str(row.get("accumulation") or "n/a")) + "</td><td>" + escape(alg_text) +
                 "</td><td>" + escape(row["conclusion"]) + "</td></tr>")
    platform_html = ("<h2>Measured platform behaviour</h2><p class='notice'>What the platform actually does, measured; reported apart "
                     "from result errors. Accumulation is a lower bound in the tested summation orders.</p><table><thead><tr><th>Path</th>"
                     "<th>Mode</th><th>Declared</th><th>Multiplies use</th><th>Accumulation</th><th>Algorithm</th><th>Conclusion</th></tr>"
                     "</thead><tbody>" + prow + "</tbody></table>") if prow else ""
    for m, pc in (r.get("arithmetic_precheck") or {}).items():
        if pc.get("verdict") == "PLATFORM_OUTSIDE_MODEL":
            platform_html = ("<p class='INCOMPLETE'><strong>Rounding and linear-algebra checks not judged [" + escape(m) + "]:</strong> "
                             "this platform's fp32 arithmetic is outside the model the bounds assume (" + escape(pc.get("why", "")) +
                             "). Not an anomaly; the exact checks still apply.</p>") + platform_html
    if r.get("attention"):
        from .platform_probe import attention_text
        platform_html = ("<p class='NUMERICAL_ANOMALY_DETECTED'><strong>Needs attention (counted as an anomaly):</strong> " +
                         escape(attention_text(r.get("backend") or {})) + "</p>") + platform_html
    paths_rows = "".join("<tr><td>" + escape(n) + "</td><td>" + escape(", ".join(e["paths"]["run"]) or "none") + "</td><td>" +
                         escape(", ".join(f"{k} ({v})" for k, v in e["paths"]["not_run"].items()) or "—") + "</td></tr>"
                         for n, e in (r.get("ops") or {}).items() if e.get("paths"))
    if paths_rows:
        platform_html += ("<h2>Precision paths per multiply-add operator</h2><p class='notice'>Every shape case runs on each path "
                          "listed as run. A path listed as not run (for example a tensor-core path on a backend without it) was not "
                          "checked.</p><table><thead><tr><th>Operator</th><th>Ran on</th><th>Not run</th></tr></thead><tbody>" +
                          paths_rows + "</tbody></table>")
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src \'none\'">'
            '<title>Aritheia · operator checks</title><style>body{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#172330}'
            'table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #e5eaf0;padding:4px 6px;text-align:left;vertical-align:top}'
            '.bad{color:#a11;font-weight:600}.ok{color:#176}.warn,.INCOMPLETE{color:#8a5a00}.notice{background:#e8eef5;padding:10px}</style></head><body>'
            "<h1>Operator checks</h1>" + banner + "<p>" + escape(
                f"{report.get('backend')} {report.get('device')} · {report.get('shape_mode')} · status {r.get('status')} · seed {report.get('seed')}") +
            "</p><p><small>" + escape(", ".join(f"{k}: {v}" for k, v in b.items() if k not in ("devices",))) + "</small></p>"
            + platform_html +
            "<h2>Systematic shape sweep</h2><p class='notice'>" + escape(st.get("systematic", "")) + "</p>" + table("systematic") +
            not_judged +
            (("<h2>Rounding checks (three layers)</h2><p class='notice'>" + escape(st.get("rounding", "")) + "</p>" + table("rounding"))
             if any(e.get("category") == "rounding" for e in r.get("ops", {}).values()) else "") +
            "<p class='notice'>" + escape(report.get("label", "")) + "</p></body></html>")
    atomic_bytes(path, page.encode("utf-8"))

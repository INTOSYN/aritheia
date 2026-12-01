# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""report.json schema versions and documented fields. The report-format documentation describes every field listed here;
a test checks that the documentation and the reports written by the commands agree with these lists.

Versioning: the schema id (`aritheia.ops.v1`) carries the major version. `schema_version` is "<major>.<minor>": the minor
number increases when fields are added; readers must ignore fields they do not know. Removing a field or changing its
meaning creates a new schema id.
"""
from __future__ import annotations

VERSIONS = {"aritheia.local.v2": "2.1", "aritheia.stack-check.v1": "1.0", "aritheia.soak.v1": "1.4", "aritheia.ops.v1": "1.6",
            "aritheia.run.v1": "1.0"}

COMMON = ("schema", "schema_version", "run_id", "client_version", "started_at", "finished_at", "environment", "build_id")
TOP = {
    "aritheia.local.v2": COMMON + ("cpu_demo", "selection", "reference", "matrix_precisions", "protocol", "budget", "cards"),
    "aritheia.stack-check.v1": COMMON + ("kind", "label", "cpu_demo", "selection", "reference", "matrix_precisions", "backend",
                                         "cards", "jax", "mlx"),
    "aritheia.soak.v1": COMMON + ("kind", "generator", "seed", "start_round", "requested", "device", "statement", "result",
                                  "platform_warning", "architecture_note"),
    "aritheia.ops.v1": COMMON + ("kind", "backend", "device", "shape_mode", "level", "seed", "budget", "repeats", "statements",
                                 "suite", "platform_warning", "card", "label", "result", "architecture_note"),
    "aritheia.run.v1": COMMON + ("profile", "device", "statement", "steps", "status", "seconds", "known_issues", "headline",
                                 "attribution_counts", "quick_scope"),  # Run.json
}
RUN_STEP = ("name", "command", "exit_code", "status", "seconds", "report", "known_issues", "attribution_classes",
            "check_failed_probes", "check_native_anomaly")
CARD = ("model", "memory_mib", "core_clock_mhz", "local_device", "scenarios", "selection", "compute_capability", "clock_scope",
        "diagnosis", "native", "pack_diagnosis", "overall_status", "workflow_complete", "coverage", "worker_error_type",
        "architecture_note")
COVERAGE = ("schema", "kind", "precisions_requested", "rows", "software", "statement")
COVERAGE_ROW = ("path", "label", "kind", "layer", "precision", "exec_mode", "status", "reason", "probes_completed",
                "probes_total", "checked_values", "bad_values", "unit_hint", "sm_count", "observed_logical_sms")
SOAK_RESULT = ("schema", "generator", "run_seed", "start_round", "profile", "budget", "kinds", "precisions_requested",
               "precision_paths", "unsupported_pairs", "exec_modes", "stack", "math_flags", "memory_policy", "measured_precision",
               "precision_measurement",
               "cells", "rounds_completed", "rounds_failed", "rounds_error", "rounds_not_applicable", "rounds_skipped_memory",
               "failures", "error_samples", "attention", "lowp_rejected", "host_seconds", "device_seconds",
               "host_to_device_time_ratio", "status", "stop_reason", "fp4_errors", "fp8_errors", "rounds_known_issue",
               "known_issues", "headline", "attribution", "precision_below_declared", "throughput")
OPS_RESULT = ("backend", "platform", "arithmetic_precheck", "ops", "failures", "passes", "totals", "attention", "status",
              "known_issues", "headline", "attribution", "precision_below_declared", "user_ops", "user_failures",
              "user_totals", "user_status", "builtin_status", "plugins", "user_statement", "throughput", "generator")


def stamp(report):
    """Add schema_version for the report's schema id (in place); returns the report."""
    v = VERSIONS.get(report.get("schema"))
    if v:
        report["schema_version"] = v
    return report

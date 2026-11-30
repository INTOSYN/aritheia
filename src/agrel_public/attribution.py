# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Automatic attribution of result errors: where does a wrong result come from?

After a run, a bounded number of failed cases (CAP_PER_GROUP per operator or precision path, CAP_TOTAL in all) is run
again in three ways:
  1. repeat: REPEATS more times on the same device and execution mode. Does it fail every time, with bitwise the same
     output?
  2. cross:  on another device of the same machine (CUDA -> CPU; MPS or the MLX GPU -> CPU; CPU -> an available GPU),
     and on a neighbouring, wider precision path on the same device (bf16 -> fp32, fp32 -> fp64).
  3. the registered known software-stack issues (known_issues.py).
Right and wrong are always decided by the host answer (exact integers or the derived bound). The other device only
locates the error; it is never a reference: on a Mac CPU the CPU is the side that is wrong.

The conclusions are graded by the strength of the evidence; none is forced:
  KNOWN_SOFTWARE_STACK_ISSUE   every condition of a registered entry holds AND its evidence rule holds: the failure
                               reproduces bitwise on every repeat (or, for an entry known to be intermittent, the
                               entry's deterministic reproduction reproduces it on this machine), and the other device
                               behaves as the entry says. An intermittent failure is never classified by looks alone.
  POINTS_TO_HARDWARE           only on the accelerator, the other device is right, and the result changes between runs
                               (or the run fails only sometimes), on an NVIDIA GPU under PyTorch (cuda:N). Re-check with
                               `aritheia check` and `soak`. On a software-stack check (MPS, the MLX GPU, JAX, a PyTorch
                               passthrough device) the same evidence is NOT_ATTRIBUTED, with that reason: a library,
                               driver or framework problem of the platform gives the same picture.
  ACCELERATOR_DETERMINISTIC    only on the accelerator, every repeat fails bitwise the same, not registered: possibly a
                               library or compiler problem of that platform; this tool cannot tell it from a
                               deterministic hardware defect. Re-check on another card of the same model (consistency).
  HOST_SIDE_ONLY               only on the CPU, the accelerator is right: most likely the CPU math library or framework
                               (a CPU hardware fault cannot be excluded). Not a statement about the GPU.
  BOTH_SIDES_SAME              both devices give bitwise the same wrong result: a framework-level problem or a wrong
                               host answer; this tool cannot tell which.
  NOT_ATTRIBUTED               the evidence is incomplete (no second device, the case is too large for it, both sides
                               wrong in different ways, ...); the reason is stated.
Only KNOWN_SOFTWARE_STACK_ISSUE changes the verdict (and the exit code, 3). Every other conclusion leaves a result error a
result error (exit code 1); it adds where the error is.
"""
from __future__ import annotations

import numpy as np

KNOWN = "KNOWN_SOFTWARE_STACK_ISSUE"
HW = "POINTS_TO_HARDWARE"
ACC_DET = "ACCELERATOR_DETERMINISTIC"
HOST = "HOST_SIDE_ONLY"
BOTH = "BOTH_SIDES_SAME"
NONE = "NOT_ATTRIBUTED"
CLASSES = (KNOWN, HW, ACC_DET, HOST, BOTH, NONE)

REPEATS = 3
CROSS_RUNS = 2
CAP_PER_GROUP = 3
CAP_TOTAL = 24
MAX_CROSS_WORK = 2 ** 33  # multiply-adds; larger cases are not re-run on the other device

TEXT = {
    KNOWN: "a registered software-stack issue: every condition of the entry and its evidence rule hold",
    HW: ("only on the accelerator, the other device is right, and the result changes between runs: this points to a "
         "hardware fault; re-check with `aritheia check` and `aritheia soak`"),
    ACC_DET: ("only on the accelerator, and every repeat fails with bitwise the same output; not registered. This may be a "
              "library or compiler problem of this platform; this tool cannot tell it from a deterministic hardware defect. "
              "Re-check on another device of the same model (`aritheia consistency`)"),
    HOST: ("only on the CPU, while the accelerator is right: most likely a problem of the CPU math library or framework "
           "(a CPU hardware fault cannot be excluded); it says nothing about the GPU"),
    BOTH: ("both devices give bitwise the same wrong result: a framework-level problem or a wrong host answer; this tool "
           "cannot tell which"),
    NONE: "not attributed",
}
SOFTWARE_STACK_INTERMITTENT = ("not attributed: only on the accelerator, the other device is right, and the result "
                               "changes between runs; on a software-stack check the tool does not point to the hardware, "
                               "because a library, driver or framework problem of the platform gives the same picture")


def other_device(backend_name, device):
    """The second device of this machine for the cross run, or None."""
    d = str(device)
    if backend_name == "torch":
        from .backends import torch_device_kind
        if d.startswith("cuda") or d == "mps" or torch_device_kind(d) == "passthrough":  # Passthrough -> CPU
            return "cpu"
        try:
            import torch
            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            return None
        return None
    if backend_name == "mlx":
        if d == "gpu":
            return "cpu"
        try:
            import mlx.core as mx
            return "gpu" if mx.metal.is_available() else None
        except Exception:
            return None
    if backend_name == "jax":
        if d != "cpu":
            return "cpu"
        try:
            import jax
            for plat in ("gpu", "tpu"):
                try:
                    if jax.devices(plat):
                        return plat
                except RuntimeError:
                    pass
        except Exception:
            return None
    return None


def is_accelerator(device):
    return str(device) not in ("cpu",)


def hardware_checked(device):
    """Whether a failure on this device can point to the hardware: PyTorch on an NVIDIA GPU (cuda:N). Every other device
    (MPS, the MLX GPU, JAX platforms, PyTorch passthrough devices) is a software-stack check."""
    return str(device).startswith("cuda")


NEIGHBOUR = {"bf16": "fp32", "fp16": "fp32", "tf32": "fp32", "fp8_e4m3": "fp32", "fp8_e4m3_fast": "fp32", "fp32": "fp64",
             "int8": "fp64", "fp4_e2m1": "fp32"}  # INT8 (sums to 2^31) in fp64; FP4 dequantized values in fp32


def neighbour_path(path, device):
    """A wider path on the same device as a control, or None (MPS has no fp64)."""
    n = NEIGHBOUR.get(path)
    if n == "fp64" and str(device) == "mps":
        return None
    return n


def same_bits(a, b):
    if a is None or b is None:
        return False
    a, b = [np.asarray(x) for x in a], [np.asarray(x) for x in b]
    return len(a) == len(b) and all(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
                                    for x, y in zip(a, b))


def same_values(a, b):
    """Across devices: the same values (NaN equal to NaN, -0 equal to +0), whatever the dtype or the NaN payload."""
    if a is None or b is None:
        return False
    a, b = [np.asarray(x) for x in a], [np.asarray(x) for x in b]
    try:
        return len(a) == len(b) and all(x.shape == y.shape and np.array_equal(x.astype(np.float64), y.astype(np.float64), equal_nan=True)
                                        for x, y in zip(a, b))
    except (TypeError, ValueError):
        return same_bits(a, b)


def runs_summary(original, results, across_devices=False):
    """results: list of (failed: bool, outputs). -> {runs, failed, bitwise_identical} (identical to the original output)."""
    failed = sum(1 for f, _ in results if f)
    # None when no run failed: there is no wrong output to compare (shown as "-")
    return {"runs": len(results), "failed": failed,
            "bitwise_identical": (bool(results) and all((same_values if across_devices else same_bits)(o, original)
                                                        for _, o in results)) if failed else None}


def classify(device, repeat, cross, neighbour=None, entry=None, entry_evidence=None):
    """(class, basis text) from the evidence.

    repeat   {runs, failed, bitwise_identical} on the same device (the original failure not counted)
    cross    {device, runs, failed, bitwise_identical (to the primary's output)} or {"device": None, "why": ...}
    entry    None, or the registered entry whose static conditions hold (known_issues.ENTRIES[...] plus "id")
    entry_evidence  for an intermittent entry: {"ok": bool, "detail": str} from its deterministic reproduction
    """
    det = repeat["runs"] > 0 and repeat["failed"] == repeat["runs"] and bool(repeat["bitwise_identical"])
    varies = repeat["runs"] > 0 and not det
    cross_ok = cross.get("device") is not None and cross.get("runs", 0) > 0
    note = ""
    if entry is not None:
        why_not = []
        if entry.get("intermittent") or entry.get("requires_reproduction"):  # KNOWN-8 needs both
            if not (entry_evidence and entry_evidence.get("ok")):
                why_not.append("its deterministic reproduction did not reproduce this failure on this machine"
                               + (f" ({entry_evidence.get('detail')})" if entry_evidence else ""))
        if not entry.get("intermittent") and not det:
            why_not.append(f"it did not fail bitwise the same on every repeat ({repeat['failed']} of {repeat['runs']} failed)")
        expect = entry.get("cross")
        if expect not in ("other_device_right", "both_devices_identical", "unavailable_on_other_device"):
            why_not.append("this entry is not classified through attribution")  # e.g. KNOWN-7e: decided before the run
        elif not cross_ok and expect == "unavailable_on_other_device" and cross.get("why"):
            pass  # The entry states that no second device can run it (e.g. no float64 on the MLX GPU)
        elif not cross_ok:
            why_not.append("no run on a second device: " + str(cross.get("why") or "none available"))
        elif expect == "other_device_right" and cross["failed"]:
            why_not.append(f"the other device ({cross['device']}) is wrong too, unlike the entry")
        elif expect == "both_devices_identical" and not (cross["failed"] == cross["runs"] and cross["bitwise_identical"]):
            why_not.append(f"the other device ({cross['device']}) does not give the same wrong result, unlike the entry")
        elif expect == "unavailable_on_other_device" and cross_ok and cross["failed"]:
            why_not.append(f"the other device ({cross['device']}) is wrong too, unlike the entry")
        if not why_not:
            basis = (f"{entry['id']} ({entry['section']}): all conditions hold; "
                     + ("deterministic reproduction: " + entry_evidence["detail"] if entry.get("intermittent")
                        else f"{repeat['failed']} of {repeat['runs']} repeats failed bitwise the same"
                        + ("; deterministic reproduction: " + entry_evidence["detail"] if entry.get("requires_reproduction") else ""))
                     + (f"; on {cross['device']}: " + ("right" if not cross["failed"] else "the same wrong result") if cross_ok
                        else f"; no second device can run it ({cross.get('why')}), as the entry states"))
            return KNOWN, basis
        note = f" Matches the conditions of {entry['id']}, but not its evidence rule: " + "; ".join(why_not) + "."
    if not cross_ok:
        return NONE, "not attributed: no run on a second device (" + str(cross.get("why") or "none available") + ")." + note
    rep = f"{repeat['failed']} of {repeat['runs']} repeats failed" + (", bitwise the same" if det else "")
    if cross["failed"] == 0:
        if is_accelerator(device):
            if varies and not hardware_checked(device):
                return NONE, f"{SOFTWARE_STACK_INTERMITTENT} ({rep}; {cross['device']} right in {cross['runs']} runs)." + note
            if varies:
                return HW, f"{TEXT[HW]} ({rep}; {cross['device']} right in {cross['runs']} runs)." + note
            return ACC_DET, f"{TEXT[ACC_DET]} ({rep}; {cross['device']} right in {cross['runs']} runs)." + note
        return HOST, (f"{TEXT[HOST]} ({rep}; {cross['device']} right in {cross['runs']} runs)"
                      + ("; the failure is intermittent" if varies else "") + "." + note)
    if det and cross["failed"] == cross["runs"] and cross["bitwise_identical"]:
        return BOTH, f"{TEXT[BOTH]} ({rep}; {cross['device']}: the same output in {cross['runs']} runs)." + note
    return NONE, (f"not attributed: wrong on both devices, but not bitwise the same ({rep}; {cross['device']}: "
                  f"{cross['failed']} of {cross['runs']} failed)." + note)


def table_row(role, device, path, runs, failed, identical):
    return {"role": role, "device": device, "path": path, "runs": runs, "failed": failed, "bitwise_identical": identical}


def headline_counts(classes):
    """Three counts for the first line: hardware-type anomalies, known software-stack issues, unexplained or not
    attributed result errors."""
    hw = sum(1 for c in classes if c == HW)
    known = sum(1 for c in classes if c == KNOWN)
    return hw, known, len(classes) - hw - known


# A device-level conclusion on top of the per-failure classes (which stay as they are). A deterministic failure seen
# only on the accelerator (ACCELERATOR_DETERMINISTIC) cannot by itself be told from a library problem. When the same run
# holds independent hardware evidence for this device, it is counted as consistent with that confirmed anomaly, with the
# evidence named; without such evidence it is never raised to hardware (the published XLA:TPU defects stay as they are).
CONSISTENT = "CONSISTENT_WITH_CONFIRMED_HARDWARE"
CONSISTENT_TEXT = ("only on the accelerator and deterministic, on a device for which this run holds independent hardware "
                   "evidence: consistent with that confirmed anomaly (on its own the failure could not be told from a library "
                   "problem)")
NATIVE_LOCAL_FRACTION = 0.25  # native anomalies on at most this fraction of the logical SMs count as localised


def native_evidence(native):
    """Evidence from a native probe record (check's card["native"]): an anomaly localised to a few logical SMs."""
    out = []
    for k in (native or {}).get("kernels") or []:
        bad, n = k.get("bad_sms") or [], k.get("sm_count") or 0
        if k.get("arithmetic_verdict") in ("FAIL_NUMERICAL", "NUMERICAL_ANOMALY_DETECTED") or bad:
            if bad and n and len(bad) <= max(1, NATIVE_LOCAL_FRACTION * n):
                out.append({"kind": "native_localised", "path": None,
                            "text": f"native probe {k.get('kernel')}: mismatches localised to logical SM(s) "
                                    f"{', '.join(str(x) for x in bad[:6])} of {n}"})
    return out


def run_evidence(classes, paths):
    """Evidence inside one soak/ops run: intermittent accelerator-only failures (POINTS_TO_HARDWARE) on a path."""
    seen = {}
    for c, p in zip(classes, paths or [None] * len(classes)):
        if c == HW and p is not None:
            seen[p] = seen.get(p, 0) + 1
    return [{"kind": "intermittent_same_path", "path": p,
             "text": f"{n} intermittent accelerator-only failure(s) on {p} in this run (POINTS_TO_HARDWARE)"}
            for p, n in sorted(seen.items())]


def device_counts(classes, paths=None, evidence=()):
    """Four counts for the first line: hardware-type (direct evidence), consistent with the device's confirmed hardware
    anomaly, known software-stack issues, unexplained or not attributed; plus the evidence used. Device-wide evidence
    (path None) covers every path; path evidence covers that path only."""
    ev = list(evidence)
    wide = [e for e in ev if e.get("path") is None]
    by_path = {}
    for e in ev:
        if e.get("path") is not None:
            by_path.setdefault(e["path"], []).append(e)
    hw = known = cons = 0
    used = []
    for c, p in zip(classes, paths or [None] * len(classes)):
        if c == HW:
            hw += 1
        elif c == KNOWN:
            known += 1
        elif c == ACC_DET and (wide or by_path.get(p)):
            cons += 1
            for e in wide + by_path.get(p, []):
                if e["text"] not in used:
                    used.append(e["text"])
    return {"hardware_type": hw, "consistent_with_confirmed_hardware": cons, "known_software_stack_issue": known,
            "unexplained_or_not_attributed": len(classes) - hw - known - cons, "evidence": used}


def headline(classes, incomplete=False, paths=None, evidence=()):
    if not classes:
        return None
    d = device_counts(classes, paths, evidence)
    hw, known, other, cons = (d["hardware_type"], d["known_software_stack_issue"], d["unexplained_or_not_attributed"],
                              d["consistent_with_confirmed_hardware"])
    if cons:
        s = (f"Hardware-type anomalies: {hw} (direct evidence). Consistent with this device's confirmed hardware anomaly: "
             f"{cons} (deterministic, accelerator-only; evidence: {'; '.join(d['evidence'][:3])}). "
             f"Known software-stack issues: {known}. Unexplained or not attributed result errors: {other}.")
        return s + (" The run is incomplete." if incomplete else "")
    s = (f"Hardware-type anomalies: {hw}. Known software-stack issues: {known}. "
         f"Unexplained or not attributed result errors: {other}.")
    if not hw and not other:
        s = "No hardware-type anomaly observed. " + s + " The values are wrong on this software stack (listed below)."
    return s + (" The run is incomplete." if incomplete else "")


class Groups:
    """Selection of the cases to attribute and propagation of a group's conclusion to the rest of the group.

    A group is one operator or precision path (with its mode). The first CAP_PER_GROUP failures of each group are
    attributed (CAP_TOTAL in all). When every attributed case of a group reached the same conclusion, the group's other
    failures take it over, marked as inherited; KNOWN is inherited only by failures that meet the entry's static
    conditions themselves. Otherwise they stay NOT_ATTRIBUTED ("over the attribution limit")."""

    def __init__(self, cap_group=CAP_PER_GROUP, cap_total=CAP_TOTAL):
        self.cap_group, self.cap_total, self.count, self.total = cap_group, cap_total, {}, 0

    def take(self, group):
        if self.total >= self.cap_total or self.count.get(group, 0) >= self.cap_group:
            return False
        self.count[group] = self.count.get(group, 0) + 1
        self.total += 1
        return True


def inherited(group_results, static_entry_id):
    """(class, basis) for a failure that was not attributed itself, from the attributed members of its group."""
    if not group_results:
        return NONE, "not attributed: over the attribution limit and no case of its group was attributed"
    classes = {c for c, _, e in group_results}
    if len(classes) != 1:
        return NONE, "not attributed: over the attribution limit, and the attributed cases of its group differ"
    c = classes.pop()
    if c == KNOWN:
        entries = {e for _, _, e in group_results}
        if static_entry_id is None or entries != {static_entry_id}:
            return NONE, "not attributed: over the attribution limit, and it does not meet the conditions of the group's entry"
    return c, f"inherited from the {len(group_results)} attributed case(s) of its group (same operator/path and mode)"

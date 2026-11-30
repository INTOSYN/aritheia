# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Local research-upload choice, bound to the disclosure and collection endpoint.

one choice is shared by check, soak, consistency run and ops. Its binding (endpoint, policy
aritheia-research-2026-11-v4, notice digest) differs from the earlier binding, so a choice saved under the
earlier notice is asked once more, with No as the default; an unattended run meanwhile uploads nothing."""
from .common import config_home, digest, load_json, save_json
from .contribution import CONSENT_POLICY as POLICY, NOTICE


NOT_OPEN = ("Data contribution is not open in this release: Aritheia asks nothing, collects nothing and uploads nothing. "
            "Local results are unaffected.")


def research_consent(args, config, *, interactive, ask, say, software_stack=False):
    """This release collects no data. No question is asked and nothing is uploaded, whatever --telemetry or a saved
    choice says. The code below is kept for when a new collector is deployed."""
    return False


def _research_consent_when_open(args, config, *, interactive, ask, say, software_stack=False):
    mode = getattr(args, "telemetry", None) or config.telemetry
    if getattr(args, "offline", False) or getattr(args, "cpu_demo", False) or software_stack or mode == "off":
        return False
    if mode == "on":
        say(NOTICE)
        say("Data contribution enabled by explicit --telemetry on (or config setting).")
        return True
    binding = dict(endpoint=config.telemetry_url.rstrip("/"), policy=POLICY,
                   notice_sha256=digest(NOTICE.encode("utf-8")))
    path = config_home() / "research-consent.json"
    try:
        saved = load_json(path, 4096)
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, dict) and all(saved.get(k) == v for k, v in binding.items()):
        if type(saved.get("allowed")) is bool:
            if saved["allowed"]:
                say("Data contribution enabled by your saved choice. Use --telemetry off to disable it.")
            return saved["allowed"]
    if not interactive:
        say("No saved choice for data contribution: nothing will be uploaded. Use --telemetry on to opt in explicitly.")
        return False
    say(NOTICE)
    allowed = bool(ask("Contribute these summaries? Remember this choice on this installation", default=False))
    try:
        save_json(path, {**binding, "allowed": allowed})
    except OSError:
        say("Could not save your choice; it applies to this run only.")
    return allowed

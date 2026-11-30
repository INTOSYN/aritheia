# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
__version__ = "0.1.0"  # the one place the version is defined


def _reject_legacy_core(package_dir=None):
    """Do not silently import earlier binary modules instead of the open-source client."""
    from pathlib import Path
    root = Path(package_dir) if package_dir is not None else Path(__file__).parent
    modules = {"exact", "reference", "frozen", "native_smid", "probes"}
    collisions = sorted(
        path.name for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in {".so", ".pyd"}
        and path.name.split(".", 1)[0] in modules
    )
    if collisions:
        raise ImportError(
            "Legacy computeproof-core binary modules would shadow the open-source "
            "Aritheia client: " + ", ".join(collisions) + ". "
            "Use a clean virtual environment, or uninstall computeproof-core and "
            "reinstall the open Aritheia client in this environment. "
            "No packages were changed automatically."
        )


_reject_legacy_core()

# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""Append the selected Python's package directories to a separate client venv.
Run with the user's existing CUDA Python; argv[1] is the new client Python.
No packages are installed into, removed from, or upgraded in the source environment.
"""
from pathlib import Path
import site
import subprocess
import sys

paths = list(site.getsitepackages())
if site.ENABLE_USER_SITE:
    paths.append(site.getusersitepackages())
paths = [str(Path(p).resolve()) for p in paths if Path(p).is_dir()]
if any("\n" in p or "\r" in p for p in paths):
    raise SystemExit("Package paths with newlines are unsupported")
target = subprocess.check_output([sys.argv[1], "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
Path(target, "aritheia-existing-environment.pth").write_text("\n".join(paths) + "\n", encoding="utf-8")

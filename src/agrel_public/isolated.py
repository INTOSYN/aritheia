# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
"""General process isolation for the MLX backend.

Every case run through the MLX backend (ops and soak, both devices, every operator and precision) is first run in a
supervised separate Python process, with the very inputs it is about to use. A case that ends that process abnormally
(killed by a signal, or a fatal Python error) is not run in this process: it is skipped ("process terminated
abnormally; case skipped") and the next case starts a new separate process, so the run itself completes. A case whose
trial fails in another way (an exception, a time-out) runs here as usual, and that run reports what happens.

How a skipped case is counted: on the MLX CPU device, a skipped BF16 matrix product is reported as consistent with the
known software-stack issue KNOWN-7e (the category docs/KNOWN_SOFTWARE_STACK_ISSUES.md §7e names); any other skipped
case is a runtime error, so the run is incomplete."""
from __future__ import annotations

import atexit
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SKIP_TEXT = "process terminated abnormally; case skipped"
KNOWN_TEXT = SKIP_TEXT + " (consistent with KNOWN-7e)"
TIMEOUT_S = 300
_PKG_PARENT = str(Path(__file__).resolve().parents[1])


def applies(backend_name) -> bool:
    """Every case of the MLX backend is run in a separate process first."""
    return backend_name == "mlx"


def consistent_with_known(platform, dtype, matrix_product) -> bool:
    """The category of KNOWN-7e as its public description names it: MLX, CPU device, BF16 matrix product."""
    return str(platform) in ("cpu", "mlx:cpu") and "bf16" in str(dtype or "") and bool(matrix_product)


def _plain(o):
    return o.item() if hasattr(o, "item") else (list(o) if isinstance(o, (tuple, set)) else str(o))


class _Trials:
    """One separate Python process that runs the cases one after another (MLX is imported once). If a case ends it
    abnormally, the next case starts a new one."""

    def __init__(self):
        self.proc = None

    def _start(self):
        code = (f"import sys; sys.path.insert(0, {_PKG_PARENT!r}); from agrel_public.isolated import _serve; _serve()")
        self.proc = subprocess.Popen([sys.executable, "-I", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, bufsize=1,
                                     close_fds=False)  # posix_spawn, no fork: forking a process whose BLAS threads run can hang

    def run(self, folder: str) -> bool:
        import select
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        try:
            self.proc.stdin.write(folder + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        ready, _, _ = select.select([self.proc.stdout], [], [], TIMEOUT_S)
        line = self.proc.stdout.readline() if ready else None
        if line is None:  # time-out: not judged as abnormal; the case runs here as usual
            self.close()
            return False
        if line.strip() in ("ok", "error"):
            return False
        code = self.proc.wait(timeout=30)
        err = self.proc.stderr.read() or ""
        self.proc = None
        return code < 0 or (code != 0 and "Fatal Python error" in err)

    def close(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=30)
            except Exception:
                pass
            self.proc = None


_TRIALS = _Trials()
atexit.register(_TRIALS.close)


_SPENT = [0.0]


def seconds_spent() -> float:
    """Seconds spent in separate-process trials so far; a time share does not count them (always 0 without MLX)."""
    return _SPENT[0]


def ended_abnormally(kind: str, spec: dict, arrays: list) -> bool:
    """Run the case in a separate process; True when that process ended abnormally."""
    import time
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="aritheia-trial-") as tmp:
            np.savez(Path(tmp) / "inputs.npz", *[np.asarray(a) for a in arrays])
            (Path(tmp) / "spec.json").write_text(json.dumps({"kind": kind, **spec}, default=_plain), encoding="utf-8")
            return _TRIALS.run(tmp)
    finally:
        _SPENT[0] += time.monotonic() - t0


def _serve():
    import contextlib
    out = sys.stdout
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):  # only the reply goes to the parent's pipe
                _child(line.strip())
            reply = "ok"
        except Exception:
            reply = "error"
        out.write(reply + "\n")
        out.flush()


def _child(tmp):
    spec = json.loads((Path(tmp) / "spec.json").read_text(encoding="utf-8"))
    with np.load(Path(tmp) / "inputs.npz", allow_pickle=False) as z:
        arrays = [z[f"arr_{i}"] for i in range(len(z.files))]
    from .backends import make_backend
    backend = make_backend("mlx", spec["platform"], x64=bool(spec.get("x64")))
    if spec["kind"] == "soak":
        backend.matmul(arrays[0], arrays[1], spec["path"], spec["op"], spec["layout_a"], spec["layout_b"], spec["mode"],
                       repeats=int(spec.get("repeats", 1)))
    else:
        from .ops_catalog import by_name
        from .ops_runner import _path_ctx, implementation
        op = by_name()[spec["op"]]
        params = spec["params"]
        impl, _ = implementation(backend, op)
        fn = impl(params, backend)
        with _path_ctx(backend, spec["ctx_dtype"], spec["ctx_alg"], getattr(op, "reduced_reduction", None)):
            backend.run(fn, arrays, spec["mode"])

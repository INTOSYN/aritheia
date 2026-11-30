"""`report` and `export` on every kind of output folder, the help line of "What to do next", what the reports record
about the machine, a missing PyTorch, the version and the PyPI install line."""
import getpass
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from agrel_public import __version__, cli, run_profiles as RPF  # noqa: E402

HEADS = {"run": "── Profile quick on", "check": "── Local numerical check results ──",
         "stack-check": "── Local numerical check results ──", "soak": "── Long-run random probe results ──",
         "ops": "── Operator checks ──", "consistency": "── Group consistency"}
KINDS = list(HEADS)


def _cli(argv, cwd):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-m", "agrel_public"] + argv, cwd=cwd, capture_output=True, text=True, env=env,
                       timeout=900)
    return r.returncode, r.stdout


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """Real CPU output folders of stack-check, soak, ops and consistency; a check folder (fake worker); a run folder whose
    steps are real reports."""
    base = tmp_path_factory.mktemp("folders")
    from agrel_public import reference
    group = reference.group_names(reference.load())[0]
    cmds = {"stack-check": ["stack-check", "--device", "cpu", "--probe-groups", group, "--iterations", "1", "--out", "sc"],
            "soak": ["soak", "--device", "cpu", "--rounds", "3", "--precisions", "fp32", "--seed", "1", "--out", "sk"],
            "ops": ["ops", "--device", "cpu", "--ops", "gather", "--level", "quick", "--out", "op"],
            "consistency": ["consistency", "run", "--devices", "cpu", "--precisions", "fp32", "--out", "cs"]}
    out, printed = {}, {}
    for kind, argv in cmds.items():
        code, text = _cli(argv, base)
        assert (base / argv[-1]).is_dir(), (kind, code, text[-800:])
        out[kind], printed[kind] = base / argv[-1], text
    from agrel_public.common import save_json
    from agrel_public.devices import Device
    from test_workflow import healthy_probes
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cli, "inventory", lambda: [Device(0, "NVIDIA GPU (fixture)", 8000, None, "8.6")])
        mp.setattr(cli, "run_worker", lambda job, event, timeout: save_json(
            Path(job["out"]) / "diagnosis.json", {"status": "NO_ANOMALY_OBSERVED", "probes": healthy_probes(job)}))
        assert cli.main(["check", "--scenarios", "cytology", "--probes-only", "--no-native", "--out", str(base / "ck")]) == 0
    out["check"] = base / "ck"
    import test_fp4_inputs_and_run_profiles as profile_helpers
    args = SimpleNamespace(profile="quick", device="cpu", out=Path("run"), offline=False, config=None, telemetry=None,
                           soak_duration=None)
    with pytest.MonkeyPatch.context() as mp:  # the default kind of output folder: relative to the working directory
        mp.chdir(base)
        RPF.run(args, profile_helpers._fake_main({}, base, []), lambda line: None)
    for step, src in (("stack-check", "stack-check"), ("soak", "soak"), ("coverage", "ops")):
        shutil.rmtree(base / "run" / step)
        shutil.copytree(out[src], base / "run" / step)
    out["run"] = base / "run"
    return {"base": base, "dirs": out, "printed": printed}


@pytest.mark.parametrize("kind", KINDS)
def test_report_shows_every_kind_of_folder(folders, kind, capsys):
    assert cli.main(["report", str(folders["dirs"][kind])]) == 0
    text = capsys.readouterr().out
    assert HEADS[kind] in text and "Traceback" not in text and "Incomplete:" not in text
    if kind in folders["printed"]:  # the same summary the command printed
        printed = folders["printed"][kind].splitlines()
        shown = [line for line in text.splitlines() if line.strip()]
        start = printed.index(next(line for line in printed if line.startswith(HEADS[kind])))
        assert shown[:3] == [line for line in printed[start:] if line.strip()][:3]


@pytest.mark.parametrize("setup", ["empty", "unknown_schema", "not_json", "missing"])
def test_report_and_export_say_what_they_need(tmp_path, capsys, setup):
    d = tmp_path / "f"
    if setup != "missing":
        d.mkdir()
    if setup == "unknown_schema":
        (d / "report.json").write_text(json.dumps({"schema": "something.else"}))
    if setup == "not_json":
        (d / "report.json").write_text("{not json")
    for command in ("report", "export"):
        assert cli.main([command, str(d)]) == 2
        text = capsys.readouterr().out.strip()
        assert len(text.splitlines()) == 1 and str(d) in text, text
        assert not re.search(r"\b\w+(Error|Exception)\b", text), text


@pytest.mark.parametrize("kind", KINDS)
def test_export_every_kind_of_folder(folders, kind, capsys):
    d = folders["dirs"][kind]
    assert cli.main(["export", str(d)]) == 0
    capsys.readouterr()
    doc = json.loads((d / "upload_preview.json").read_text(encoding="utf-8"))
    if kind in ("check", "stack-check"):
        assert doc["schema"] == "aritheia.submission.v1" and doc["cards"]
    else:
        assert doc["schema"] == "aritheia.export.v1" and doc["kind"] == kind and doc["client_version"] == __version__
        assert doc["build_id"] and doc["steps"]
    if kind == "run":
        assert [s["name"] for s in doc["steps"]] == ["stack-check", "soak", "coverage"]
        assert all("missing" not in s for s in doc["steps"]) and doc["steps"][1]["record"]["schema"].endswith("soak.v1")
    text = json.dumps(doc)
    assert str(folders["base"]) not in text and "GPU-" not in text
    for gone in ("witnesses", "numeric_samples\": [{", "\"detail\""):
        assert gone not in text, gone  # values only with --share-values


def _machine_needles(base):
    user = getpass.getuser()
    host = socket.gethostname().split(".")[0]
    return [("home folder", re.compile(re.escape(str(Path.home())))), ("output path", re.compile(re.escape(str(base)))),
            ("user name", re.compile(rf"(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])")),
            ("host name", re.compile(rf"(?<![A-Za-z0-9]){re.escape(host)}(?![A-Za-z0-9])", re.I)),
            ("GPU UUID", re.compile(r"GPU-[0-9a-fA-F]{8}-")),
            ("PCI bus id", re.compile(r"\b[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]\b")),
            ("serial number", re.compile(r"\bserial\b", re.I))]


def test_reports_record_no_host_user_or_device_identifiers(folders):
    """With output folders given relative to the working directory (the default), the reports of run, check,
    stack-check, soak, ops and consistency (JSON, JSONL and HTML, the export included) record no host name, user name,
    home or output path, GPU UUID, serial number or PCI bus id. Two things are recorded as they are, which is why the
    help line does not promise that the whole folder is free of paths: run.json keeps each step's command with --out as
    given (an absolute --out is absolute there), and a worker log keeps a Python warning with the path of the file that
    raised it."""
    base = folders["base"]
    hits = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.suffix not in (".json", ".jsonl", ".html"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for what, rx in _machine_needles(base):
            if rx.search(text):
                hits.append((what, str(p.relative_to(base))))
    assert not hits, hits


@pytest.mark.parametrize("status,shown", [("NUMERICAL_ANOMALY_DETECTED", True), ("INCOMPLETE", True),
                                          ("NO_ANOMALY_OBSERVED", False), ("KNOWN_SOFTWARE_STACK_ISSUE", False)])
def test_help_line_follows_the_exit_code(tmp_path, status, shown):
    lines = RPF.next_steps({"status": status, "steps": []}, tmp_path)
    assert (RPF.HELP_LINE in lines) is shown
    report = {"status": status, "steps": [], "profile": "quick", "device": "cpu", "statement": "s", "_next_steps": lines}
    RPF._html(report, tmp_path / "run.html")
    assert (RPF.HELP_LINE in (tmp_path / "run.html").read_text(encoding="utf-8")) is shown
    assert "github.com/INTOSYN/aritheia/issues" in RPF.HELP_LINE and "contact@intosyn.com" in RPF.HELP_LINE


@pytest.mark.parametrize("codes,shown", [({"soak": 1}, True), ({"soak": 2}, True), ({}, False), ({"soak": 3}, False)])
def test_help_line_in_the_terminal_summary(tmp_path, codes, shown):
    import test_fp4_inputs_and_run_profiles as profile_helpers
    lines = []
    args = SimpleNamespace(profile="quick", device="cpu", out=tmp_path / "run", offline=False, config=None, telemetry=None,
                           soak_duration=None)
    RPF.run(args, profile_helpers._fake_main(codes, tmp_path, []), lines.append)
    assert (("  " + RPF.HELP_LINE) in lines) is shown


@pytest.mark.parametrize("argv", [["run"], ["check"], ["guided"], ["soak"], ["ops"], ["stack-check", "--device", "cpu"],
                                  ["consistency", "run", "--out", "x"]])
def test_missing_torch_is_one_line_and_exit_code_2(monkeypatch, capsys, argv):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert cli.main(argv) == 2
    assert capsys.readouterr().out.strip() == cli.TORCH_MISSING  # before any plan or worker, no exception name


def test_doctor_without_torch_gives_the_install_command(monkeypatch, capsys):
    import shutil as sh
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sh, "which", lambda name: None)  # no NVIDIA tools on this machine: no driver advice
    assert cli.main(["doctor"]) == 2
    out = capsys.readouterr().out
    assert cli.TORCH_MISSING in out and "pip install torch" in out and "driver" not in out
    monkeypatch.setattr(sh, "which", lambda name: "/usr/bin/" + name)
    assert cli.main(["doctor"]) == 2 and "driver" in capsys.readouterr().out


def test_torch_is_a_dependency_without_a_version_range():
    import tomllib
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert "torch" in deps and not [d for d in deps if d.startswith("torch") and d != "torch"]


def _env_without_torch(tmp_path):
    """A Python path on which `import torch` fails in every process (the worker included); nothing is uninstalled."""
    fake = tmp_path / "no-torch" / "torch"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise ModuleNotFoundError(\"No module named 'torch'\", name='torch')\n")
    return dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "no-torch"), str(ROOT / "src")]))


@pytest.mark.parametrize("backend,module", [("jax", "jax"), ("mlx", "mlx.core")])
def test_jax_and_mlx_run_without_torch(tmp_path, backend, module):
    pytest.importorskip(module)
    from agrel_public import reference
    group = reference.group_names(reference.load())[0]
    env = _env_without_torch(tmp_path)
    for argv in (["ops", "--backend", backend, "--device", "cpu", "--ops", "gather", "--level", "quick", "--out", "o"],
                 ["soak", "--backend", backend, "--device", "cpu", "--rounds", "3", "--precisions", "fp32", "--out", "s"],
                 ["stack-check", "--backend", backend, "--device", "cpu", "--probe-groups", group, "--iterations", "1",
                  "--out", "c"]):
        r = subprocess.run([sys.executable, "-m", "agrel_public"] + argv, cwd=tmp_path, env=env, capture_output=True,
                           text=True, timeout=900)
        assert r.returncode in (0, 3), (argv, r.stdout[-600:], r.stderr[-600:])  # 3: known issues of the stack
        assert cli.TORCH_MISSING not in r.stdout and "ModuleNotFoundError" not in r.stdout + r.stderr, argv
        shutil.rmtree(tmp_path / argv[-1])
    r = subprocess.run([sys.executable, "-m", "agrel_public", "ops", "--device", "cpu", "--ops", "gather", "--out", "t"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and r.stdout.strip() == cli.TORCH_MISSING  # the default torch backend

"""Test package-path reuse across nested venvs without a GPU or network."""
from pathlib import Path
import os
import subprocess
import sys


def test_nested_environment_can_reuse_selected_packages_without_editing_parent(tmp_path):
    import torch
    outer_torch = str(Path(torch.__file__).resolve())
    target = tmp_path / 'nested-venv'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(target)], check=True)
    py = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    helper = Path(__file__).resolve().parents[1] / 'scripts/reuse_environment.py'
    subprocess.run([sys.executable, str(helper), str(py)], check=True)
    actual = subprocess.check_output([str(py), '-c', 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve())'], text=True).strip()
    assert actual == outer_torch
    assert Path(outer_torch).exists()

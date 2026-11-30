"""Check that the client ships only the sources and assets needed for numerical testing."""
from pathlib import Path

import pytest
from agrel_public import reference


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "agrel_public"


def test_fixed_suite_keeps_original_coverage():
    doc = reference.load()
    assert reference.REFERENCE_SHA256 == "26116f65a19cbd94fa7e8783bcd58a1120eca3ffce8d3a663ef710a5e0fcbc39"
    assert len(doc["probes"]) == 68 and doc["iterations"] == 8
    assert len(reference.configurations(doc)) == 24


def test_maintainer_material_does_not_ship_in_user_repository():
    if (ROOT.parent / "publisher/protected/stage.py").is_file():
        pytest.skip("Publisher tests inspect the staged public tree; canonical tree retains maintainer test records")
    forbidden_names = {"TESTED.md", "DO_NOT_PUBLISH.md", "RELEASE_GATE.json"}
    forbidden_parts = {"validation", "maintainer-only", "private_server", "publisher", "internal-dist", "private_extensions"}
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        assert path.name not in forbidden_names
        assert not forbidden_parts.intersection(relative.parts)
        assert not any(part.startswith("agrel_detector_core") for part in relative.parts)
        assert path.suffix.lower() not in {".so", ".pyd", ".dll", ".dylib"}
        assert not path.is_symlink()


def test_routine_numerical_sources_ship_in_user_repository():
    for name in ("exact.py", "reference.py", "frozen.py", "native_smid.py", "probes.py"):
        assert (PACKAGE / name).is_file()
    for name in ("smid_probe.cu", "build_native.py"):
        assert (PACKAGE / "assets/native/source" / name).is_file()
    assert (PACKAGE / "assets/native/smid_probe.fatbin").is_file()


def test_open_client_has_no_compulsory_private_core_dependency():
    project = (ROOT / "pyproject.toml").read_text()
    assert "computeproof-core" not in project
    assert "computeproof_core" not in project

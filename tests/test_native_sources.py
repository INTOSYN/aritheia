"""Open-core boundary; Apache-2.0 headers on the native probe sources (comments only, executable source and
fatbinary unchanged)."""
import hashlib
import json
import re
from pathlib import Path

from agrel_public import cli, reference

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "src" / "agrel_public" / "assets" / "native"
# digests of the comment-stripped earlier sources, and of the pinned binaries
CU_COMMENT_STRIPPED = "b76159c5ed3171c19ea17011a19727e0d091c743e2797698b25f9cb2600cb714"
PY_COMMENT_STRIPPED = "ff8383b79e8e54b691f9f3a9288b42455bfa64ffe625cf9beacb5d89f0a37136"
FATBIN = "03247d8a00ca131248e0c3c36bf3c2f1285b9345162478fef8a0df05a6944408"


def strip_cu(t):
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    t = re.sub(r"//[^\n]*", "", t)
    return "\n".join(line for line in t.split("\n") if line.strip())


def strip_py(t):
    return "\n".join(line for line in t.split("\n") if not line.lstrip().startswith("#") and line.strip())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def test_native_sources_differ_only_in_comments():
    assert sha(strip_cu((NATIVE / "source" / "smid_probe.cu").read_text()).encode()) == CU_COMMENT_STRIPPED
    assert sha(strip_py((NATIVE / "source" / "build_native.py").read_text()).encode()) == PY_COMMENT_STRIPPED


def test_fatbin_reference_and_manifest():
    m = json.loads((NATIVE / "NATIVE_MANIFEST.json").read_text())
    assert sha((NATIVE / "smid_probe.fatbin").read_bytes()) == FATBIN == m["fatbin_sha256"]
    assert m["source_sha256"] == sha((NATIVE / "source" / "smid_probe.cu").read_bytes())
    assert m["previous_source_sha256"] == "f5484d959b309e28007d8a93da8b6740e580ab7a86ca1ce2e18d0a320c60bd55"
    assert m["relicensed_source_sha256"] == "5dbaaba31ccf09b7573775a9fbf0dc3e905180b480f8fb441fdb6e3762644694"
    assert m["copyright_holder_source_sha256"] == "e682fd83699e41312f91db28bf7b1c13d305983f1115699d1b8c89e3e4f46afb"
    assert not [k for k in m if __import__("re").match(r"rc\d", k)]  # no key carries a release number
    assert m["original_build_source_sha256"] == "1d6c37b405b913c60242fbdb418efc67b636d8aa63740c47e1eb1c70bf0893d9"
    assert "comments only" in m["license_change"] and "fatbinary unchanged" in m["license_change"]
    assert "no new GPU qualification" in m["license_change"]
    assert reference.REFERENCE_SHA256.startswith("26116f65") and reference.REFERENCE_SHA256.endswith("bc39")
    assert sha((ROOT / "src" / "agrel_public" / "assets" / "fixed_reference_v1.json").read_bytes()) == reference.REFERENCE_SHA256


def test_native_headers_are_apache():
    for f in ("smid_probe.cu", "build_native.py"):
        head = (NATIVE / "source" / f).read_text()[:400]
        assert "SPDX-License-Identifier: Apache-2.0" in head and "GPL" not in head, f


def test_native_probe_still_loads_with_its_manifest():
    from agrel_public import native_smid
    m = native_smid.manifest()
    assert m["contract"] == "native-signed-unit-smid-v1" and m["fatbin_sha256"] == FATBIN



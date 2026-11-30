"""Deep delivery CLI fixtures: no external network, GPU or real binary loading."""
from pathlib import Path

from agrel_public import cli, deep_cases


def test_download_preview_does_not_download_or_enumerate_gpu(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(deep_cases, "download_preview", lambda *a: ({"execute": False}, "1" * 64), raising=False)
    monkeypatch.setattr(deep_cases, "download", lambda *a: calls.append("download"), raising=False)
    monkeypatch.setattr(cli, "inventory", lambda: calls.append("inventory"))
    rc = cli.main(["deep", "preview-download", "run", "--case", "case.json"])
    assert rc == 0 and calls == []
    assert "1" * 64 in capsys.readouterr().out


def test_download_passes_its_own_consent_without_running(monkeypatch):
    calls = []
    def download(run, case, config, confirmed):
        calls.append((run, case, confirmed))
        return Path("verified-cache")
    monkeypatch.setattr(deep_cases, "download", download, raising=False)
    monkeypatch.setattr(deep_cases, "run", lambda *a: calls.append("execute"))
    monkeypatch.setattr(cli, "inventory", lambda: calls.append("inventory"))
    # No data collection in this release: the networked deep subcommands are not open and touch nothing
    assert cli.main(["deep", "download", "run", "--case", "case.json", "--confirm", "2" * 64]) == 2
    assert calls == []


def test_fetch_does_not_download_binary(monkeypatch):
    calls = []
    monkeypatch.setattr(deep_cases, "fetch", lambda *a: calls.append("fetch") or [])
    monkeypatch.setattr(deep_cases, "download", lambda *a: calls.append("download"), raising=False)
    assert cli.main(["deep", "fetch", "run"]) == 2  # Not open in this release
    assert calls == []

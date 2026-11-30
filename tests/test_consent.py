
import pytest

from agrel_public import cli, consent
from agrel_public.config import Config


def run_choice(monkeypatch, tmp_path, *, answer=False, interactive=True, flags=(), config=None):
    monkeypatch.setattr(consent, "config_home", lambda: tmp_path)
    asked, notices = [], []
    def ask(prompt, default):
        assert default is False
        asked.append(prompt)
        return answer
    args = cli.parser().parse_args(["check", *flags])
    enabled = consent.research_consent(args, config or Config(), interactive=interactive, ask=ask, say=notices.append)
    return enabled, asked, notices


@pytest.mark.parametrize("answer", [False, True])
def test_no_question_and_no_upload_in_this_release(monkeypatch, tmp_path, answer):
    """This release collects no data: nothing is asked, saved or uploaded, whatever the answer would be."""
    for _ in range(2):
        allowed, asked, notices = run_choice(monkeypatch, tmp_path, answer=answer)
        assert allowed is False and not asked and not notices and not list(tmp_path.iterdir())


def test_telemetry_on_and_saved_yes_do_not_open_it(monkeypatch, tmp_path):
    allowed, asked, _ = run_choice(monkeypatch, tmp_path, interactive=False)
    assert not allowed and not asked and not list(tmp_path.iterdir())
    assert not run_choice(monkeypatch, tmp_path, interactive=True, flags=("--telemetry", "on"))[0]
    from agrel_public.common import digest, save_json
    save_json(tmp_path / "research-consent.json", {"endpoint": Config().telemetry_url.rstrip("/"), "policy": consent.POLICY,
                                                   "notice_sha256": digest(consent.NOTICE.encode("utf-8")), "allowed": True})
    assert not run_choice(monkeypatch, tmp_path, interactive=True)[0]  # a choice saved by an earlier release is not used


@pytest.mark.parametrize("flags", [("--offline",), ("--telemetry", "off"), ("--offline", "--telemetry", "on"), ("--cpu-demo", "--telemetry", "on")])
def test_offline_off_and_cpu_override_saved_consent(monkeypatch, tmp_path, flags):
    run_choice(monkeypatch, tmp_path, answer=True)
    allowed, asked, notices = run_choice(monkeypatch, tmp_path, flags=flags)
    assert not allowed and not asked and not notices


def test_endpoint_and_disclosure_changes_require_new_consent(monkeypatch, tmp_path):
    run_choice(monkeypatch, tmp_path, answer=True)
    assert not run_choice(monkeypatch, tmp_path, interactive=False, config=Config(telemetry_url="https://example.org"))[0]
    monkeypatch.setattr(consent, "NOTICE", consent.NOTICE + " Changed collection.")
    assert not run_choice(monkeypatch, tmp_path, interactive=False)[0]


@pytest.mark.parametrize("content", ["not json", "[]", '{"allowed": "yes"}'])
def test_malformed_saved_choice_never_authorizes_upload(monkeypatch, tmp_path, content):
    (tmp_path / "research-consent.json").write_text(content)
    assert not run_choice(monkeypatch, tmp_path, interactive=False)[0]


def test_cli_decline_never_prepares_payload_or_prompts_for_details(tmp_path, monkeypatch):
    """Exercise the actual check dispatcher with software-only GPU/worker fixtures."""
    from agrel_public import telemetry
    from agrel_public.common import save_json
    from agrel_public.devices import Device
    monkeypatch.setattr(consent, 'config_home', lambda: tmp_path / 'home')
    monkeypatch.setattr(cli.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(cli, 'inventory', lambda: [Device(0, 'fixture GPU', 8000)])
    prompts = []
    monkeypatch.setattr(cli, 'yes', lambda prompt, **kw: prompts.append(prompt) or False)
    monkeypatch.setattr(telemetry, 'prepare_auto', lambda *a: pytest.fail('Payload prepared after refusal'))
    monkeypatch.setattr(cli, 'research_dialog', lambda *a: pytest.fail('Second contribution prompt after refusal'))
    from pathlib import Path
    from test_workflow import healthy_probes
    called = []
    def worker(job, event, timeout):
        called.append(job)
        save_json(Path(job['out']) / 'diagnosis.json', {'status': 'NO_ANOMALY_OBSERVED', 'probes': healthy_probes(job)})
    monkeypatch.setattr(cli, 'run_worker', worker)
    assert cli.main(['check', '--scenarios', 'cytology', '--probes-only', '--no-native', '--out', str(tmp_path / 'run')]) == 0
    assert called
    assert prompts == []  # No contribution question at all
    assert not (tmp_path / 'run/research.private.json').exists()

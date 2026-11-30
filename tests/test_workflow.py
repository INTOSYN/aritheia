import pytest

from pathlib import Path
from agrel_public.cli import main
from agrel_public.common import save_json, load_json
from agrel_public.devices import Device
from agrel_public.network import DownloadState
from agrel_public.html_report import render_report


def healthy_probes(job):
    # One row per (precision path, probe); jobs without "precisions" run BF16 only.
    from agrel_public import reference
    specs=reference.select(reference.load(),job['scenarios'],job['iterations'])
    return [{'probe_id':x['id'],'precision_path':path,'status':'COMPLETED','arithmetic_verdict':'PASS_OBSERVED',
             'iterations_completed':job['iterations'],'iterations_requested':job['iterations'],
             'checked_values':1,'bad_values':0} for path in job.get('precisions',['bf16']) for x in specs]+[{'probe_id':'memory_roundtrip','status':'COMPLETED',
             'arithmetic_verdict':'PASS_OBSERVED','checked_values':1,'bad_values':0}]


def test_multi_gpu_keeps_independent_results_and_starts_only_one_pack_request(tmp_path, monkeypatch):
    from agrel_public import cli, reference

    timeline = []
    cards = [Device(1, "Fixture GPU", 24000, 1600), Device(0, "Fixture GPU", 24000)]
    monkeypatch.setattr(cli, "inventory", lambda: cards)
    seen = []

    class FakeDownload:
        def __init__(self, config, body):
            seen.append(body)
            self.state = DownloadState(status="UNAVAILABLE")
            self.started = False

        def start(self):
            if not self.started:
                self.started = True
                timeline.append("download_start")

        def stop(self):
            timeline.append("download_stop")

    def worker(job, callback, timeout):
        mode, device = job["mode"], job["device"]
        timeline.append((device, mode))
        out = Path(job["out"])
        if mode == "probes":
            assert job["iterations"] == 8
            assert job["scenarios"] == reference.group_names(reference.load())
            callback({"event": "probe_start", "index": 1, "total": 69, "probe": "fixture"})
            rows = healthy_probes(job)
            if device == "cuda:0":
                rows[0].update(arithmetic_verdict="FAIL_NUMERICAL", bad_values=1)
            save_json(out / "diagnosis.json", {"status": "NO_ANOMALY_OBSERVED", "probes": rows})
        elif mode == "native":
            save_json(out / "native.json", {"status": "NO_ANOMALY_OBSERVED", "kernels": []})
        else:
            pytest.fail(f"Unexpected stage: {mode}")
        return 0

    monkeypatch.setattr(cli, "PackJob", FakeDownload)
    monkeypatch.setattr(cli, "run_worker", worker)
    cfg = tmp_path / "cfg.json"
    save_json(cfg, {"telemetry": "off", "api_url": "https://example.org", "pack_cache": str(tmp_path / "packs")})
    out = tmp_path / "run"
    assert main(["check", "--config", str(cfg), "--devices", "1,0", "--allow-hardware-metadata", "--out", str(out)]) == 1
    # This release sends nothing, so even with --allow-hardware-metadata and an api_url no pack request starts
    assert "download_start" not in timeline and seen == []
    for device in ("cuda:1", "cuda:0"):
        assert timeline.index((device, "probes")) < timeline.index((device, "native"))
    report = load_json(out / "report.json")
    assert report["schema"] == "aritheia.local.v2"
    assert [card["local_device"] for card in report["cards"]] == ["cuda:1", "cuda:0"]
    assert [card["overall_status"] for card in report["cards"]] == ["NO_ANOMALY_OBSERVED", "NUMERICAL_ANOMALY_DETECTED"]
    # 69 (BF16 only); the default runs 5 precision paths.
    assert all(card["diagnosis"]["assessment"]["probes_completed"] == 68 * 5 + 1 for card in report["cards"])
    assert all(card["scenarios"] == [] for card in report["cards"])
    assert not (out / "research.private.json").exists()
    assert (out / "report.html").exists()
    assert not (out / "self-check.json").exists()  # no receipt in this release
    assert main(["report", str(out)]) == 0


@pytest.mark.parametrize("command", ["check", "guided"])
def test_default_runs_all_numerical_probes_without_application_assets(tmp_path, monkeypatch, command):
    from agrel_public import cli
    from agrel_public import reference

    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "GPU fixture", 24000)])
    stages = []

    def worker(job, callback, timeout):
        out = Path(job["out"])
        stages.append(job["mode"])
        if job["mode"] == "probes":
            assert job["scenarios"] == reference.group_names(reference.load()) and job["iterations"] == 8
            assert timeout == 24 * 240 * 5  # 24 * 240 (one precision path)
            save_json(out / "diagnosis.json", {
                "status": "NO_ANOMALY_OBSERVED", "probes": healthy_probes(job),
            })
        elif job["mode"] == "native":
            save_json(out / "native.json", {"status": "NO_ANOMALY_OBSERVED", "kernels": []})
        else:
            pytest.fail("Default checks must not launch an application worker")

    monkeypatch.setattr(cli, "run_worker", worker)
    out = tmp_path / "run"
    assert main([command, "--telemetry", "off", "--out", str(out)]) == 0
    assert stages == ["probes", "native"]
    report = load_json(out / "report.json")
    card = report["cards"][0]
    assert report["budget"]["probes_only"] and report["selection"]["applications_skipped"]
    assert card["scenarios"] == []
    assert card["diagnosis"]["assessment"]["probes_completed"] == 68 * 5 + 1  # 69 (BF16 only)
    assert not (out / "self-check.json").exists()  # no receipt in this release
    assert "numerical checks only" in (out / "report.html").read_text()
    assert "Application workloads" not in (out / "report.html").read_text()


def test_anomaly_and_incomplete_exit_codes(tmp_path, monkeypatch):
    import agrel_public.cli as cli
    monkeypatch.setattr(cli, 'inventory', lambda: [Device(0, 'gpu', 8000, 1500)])
    status = {'value': 'NUMERICAL_ANOMALY_DETECTED'}
    def worker(job, callback, timeout):
        out = Path(job['out'])
        if job['mode'] == 'native':
            save_json(out / 'native.json', {'status': 'NO_ANOMALY_OBSERVED', 'kernels': []})
        else:
            save_json(out / 'diagnosis.json', {'status': status['value'], 'probes': [], 'assessment': {}})
        return 0
    monkeypatch.setattr(cli, 'run_worker', worker)
    assert main(['check', '--offline', '--no-share-prompt', '--probe-groups', 'cytology', '--out', str(tmp_path / 'a')]) == 1
    status['value'] = 'INCOMPLETE'
    assert main(['check', '--offline', '--no-share-prompt', '--probe-groups', 'cytology', '--out', str(tmp_path / 'b')]) == 2
    assert main(['check', '--offline', '--no-share-prompt', '--probe-groups', 'cytology', '--out', str(tmp_path / 'b')]) == 2  # refuses overwrite


def test_legacy_probe_selection_can_skip_native(tmp_path, monkeypatch):
    import agrel_public.cli as cli
    monkeypatch.setattr(cli, 'inventory', lambda: [Device(0, 'gpu', 8000, 1500)])
    modes = []
    def worker(job, callback, timeout):
        modes.append(job['mode'])
        save_json(Path(job['out']) / 'diagnosis.json', {'status': 'NO_ANOMALY_OBSERVED', 'probes': healthy_probes(job), 'assessment': {}})
        return 0
    monkeypatch.setattr(cli, 'run_worker', worker)
    assert main(['check', '--offline', '--no-share-prompt', '--scenarios', 'builtin', '--probes-only', '--no-native', '--out', str(tmp_path / 'a')]) == 0
    assert modes == ['probes']
    r = load_json(tmp_path / 'a' / 'report.json')
    assert r['cards'][0]['native']['reason'] == 'SKIPPED_BY_USER' and r['cards'][0]['overall_status'] == 'NO_ANOMALY_OBSERVED'


def test_native_anomaly_drives_overall_status_and_exit_code(tmp_path, monkeypatch):
    import agrel_public.cli as cli
    monkeypatch.setattr(cli, 'inventory', lambda: [Device(0, 'gpu', 8000, 1500)])
    def worker(job, callback, timeout):
        out = Path(job['out'])
        if job['mode'] == 'probes':
            save_json(out / 'diagnosis.json', {'status': 'NO_ANOMALY_OBSERVED', 'probes': [], 'assessment': {}})
        elif job['mode'] == 'native':
            save_json(out / 'native.json', {'status': 'NUMERICAL_ANOMALY_DETECTED', 'reason': 'NATIVE_EXACT_CONTRACT_OBSERVED', 'kernels': [
                {'kernel': 'smid_mma_bf16', 'arithmetic_verdict': 'FAIL_NUMERICAL', 'coverage_verdict': 'COMPLETE_OBSERVED', 'sm_count': 68,
                 'observed_logical_sms': list(range(68)), 'migrated_or_invalid_blocks': 0, 'checked_values': 10, 'bad_values': 3, 'bad_sms': [45], 'per_sm': {}}]})
        return 0
    monkeypatch.setattr(cli, 'run_worker', worker)
    assert main(['check', '--offline', '--no-share-prompt', '--scenarios', 'none', '--probes-only', '--out', str(tmp_path / 'a')]) == 1
    r = load_json(tmp_path / 'a' / 'report.json')
    assert r['cards'][0]['overall_status'] == 'NUMERICAL_ANOMALY_DETECTED' and r['cards'][0]['diagnosis']['status'] == 'INCOMPLETE'
    assert (tmp_path / 'a' / 'report.html').read_text().count('45') >= 1


def test_static_report_escapes_text_and_has_no_remote_assets(tmp_path):
    report = {'run_id': 'a' * 32, 'cards': [{'model': '<script>alert(1)</script>', 'memory_mib': 10, 'core_clock_mhz': None,
              'diagnosis': {'status': 'INCOMPLETE', 'reason': '<b>', 'probes': [{'probe_id': '<x>', 'shape': [1], 'arithmetic_verdict': 'FAIL_NUMERICAL'}]},
              'scenarios': [{'scenario': 's', 'title': '<i>', 'config': {'batch_size': 8, 'context': 'short'}, 'status': 'COMPLETED', 'metric': {'finite_output': True, 'rmse': 0.5}}]}],
              'selection': {'selected': ['s'], 'excluded': [{'scenario': '<e>', 'reason': 'X'}]}, 'reference': {'version': 'v', 'sha256': 'f' * 64}}
    p = tmp_path / 'report.html'; render_report(report, p); text = p.read_text()
    assert '<script>' not in text and '<b>' not in text and '<i>' not in text and '<x>' not in text and '<e>' not in text
    assert '&lt;script&gt;' in text
    assert 'http://' not in text and 'https://' not in text


def test_cpu_software_run_is_not_gpu_verdict(tmp_path):
    out = tmp_path / 'run'
    assert main(['check', '--cpu-demo', '--offline', '--no-share-prompt', '--probe-groups', 'cytology', '--iterations', '1', '--out', str(out)]) == 0
    r = load_json(out / 'report.json')
    assert r['cpu_demo'] and r['cards'][0]['scenarios'] == []
    assert not (out / 'self-check.json').exists()
    assert r['cards'][0]['diagnosis']['status'] == 'INCOMPLETE'
    assert r['cards'][0]['diagnosis']['reason'] == 'CPU_SOFTWARE_RUN_NOT_GPU_VALIDATION'
    assert r['cards'][0]['diagnosis']['software_assessment']['status'] == 'NO_ANOMALY_OBSERVED'
    assert not (out / 'session.private.json').exists()
    assert not (out / 'upload_receipt.json').exists()
    assert main(['check', '--cpu-demo', '--offline', '--out', str(out)]) == 2

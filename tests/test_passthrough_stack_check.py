"""A PyTorch device name the project does not know (TorchTPU's 'tpu', ...) runs stack-check as a passthrough software-stack
check: no lookup keyed by cpu or mps stops it after the device is accepted. The device itself is simulated here: the
name is accepted and the probe worker runs on the CPU in this process. Nothing here runs on an accelerator."""
from pathlib import Path

from agrel_public import backends, cli, worker
from agrel_public.backends import TorchBackend
from agrel_public.common import load_json


def test_stack_check_on_a_passthrough_device_name_runs_to_its_report(tmp_path, monkeypatch, capsys):
    jobs = []

    def probes_on_the_cpu(job, event, timeout=None):  # The worker on the simulated device: the same probes, on the CPU
        jobs.append(job)
        out = Path(job["out"])
        out.mkdir(parents=True, exist_ok=True)
        worker.probes_mode(dict(job, device="cpu"), "cpu", out)
        return 0

    monkeypatch.setattr(backends, "check_torch_device", lambda name, use=False: name)
    monkeypatch.setattr(cli, "run_worker", probes_on_the_cpu)
    out = tmp_path / "stack"
    code = cli.main(["stack-check", "--device", "tpu", "--probe-groups", "cytology", "--iterations", "1", "--precisions", "fp32",
                     "--out", str(out)])
    text = capsys.readouterr().out
    assert "KeyError" not in text and code in (0, 1), text[-2000:]
    assert jobs and jobs[0]["device"] == "tpu" and jobs[0]["software_stack"] is True
    report = load_json(out / "report.json")
    card = report["cards"][0]
    assert card["model"] == "PyTorch device tpu (passthrough)" and card["local_device"] == "tpu"
    assert card["overall_status"] in ("NO_ANOMALY_OBSERVED", "NUMERICAL_ANOMALY_DETECTED") and card["coverage"]
    assert "PyTorch TPU backend" in report["label"] and (out / "report.html").is_file()


def test_a_passthrough_device_has_its_own_convolution_policy_text():
    text = TorchBackend("tpu").conv_policy()
    assert "cuDNN" not in text and "tpu backend selects the convolution algorithm" in text and "not judged" in text
    assert "cuDNN" in TorchBackend("cuda:0").conv_policy() and "MPS" in TorchBackend("mps").conv_policy()

"""Single-step commands choose the device like `run`; the longer-run suggestion follows the profile; the plan's
estimated times do not depend on the card."""
import sys
import types

import pytest

from agrel_public import cli
from agrel_public import run_profiles as RPF


@pytest.fixture
def chosen(monkeypatch):
    said = []
    monkeypatch.setattr(RPF, "auto_device", lambda: ("cuda:0", "Device: cuda:0 (X), chosen automatically. Use --device cuda:N to choose another GPU."))
    monkeypatch.setattr(cli, "say", lambda t: said.append(t))
    from agrel_public.devices import Device
    monkeypatch.setattr(cli, "inventory", lambda: [Device(0, "X", 8000, None, "12.0")])
    return said


def _choose(argv):
    args = cli.parser().parse_args(argv)
    cli.choose_default_device(args)
    if args.command in ("check", "guided") and args.devices != "all":
        try:  # check says its line where it selects the GPU, after its own argument checks
            cli.selected_cards(args)
        except (RuntimeError, ValueError):
            pass
    return args


@pytest.mark.parametrize("argv,attr", [(["ops"], "device"), (["soak"], "device"), (["check"], "devices"),
                                       (["guided"], "devices"), (["consistency", "run", "--out", "x"], "devices")])
def test_no_device_uses_the_run_rule_and_says_so(chosen, argv, attr):
    args = _choose(argv)
    assert getattr(args, attr) == "cuda:0"
    assert chosen == ["Device: cuda:0 (X), chosen automatically. Use --device cuda:N to choose another GPU."]


@pytest.mark.parametrize("argv,attr,value", [(["ops", "--device", "cpu"], "device", "cpu"),
                                             (["soak", "--device", "cuda:1"], "device", "cuda:1"),
                                             (["check", "--device", "cuda:2"], "devices", "cuda:2"),
                                             (["consistency", "run", "--devices", "all", "--out", "x"], "devices", "all"),
                                             (["ops", "--backend", "jax", "--device", "cpu"], "device", "cpu")])
def test_explicit_device_is_unchanged_and_silent(chosen, argv, attr, value):
    assert getattr(_choose(argv), attr) == value
    assert chosen == []


def test_check_without_an_nvidia_gpu_points_to_stack_check(chosen, monkeypatch):
    monkeypatch.setattr(cli, "inventory", lambda: [])
    assert _choose(["check"]).devices == "cuda:0"  # check's own "No CUDA GPU available" error follows
    assert "stack-check" in chosen[0] and "no NVIDIA GPU" in chosen[0]


def test_cases_that_keep_their_old_default(chosen):
    assert _choose(["check", "--all-devices"]).devices == "cuda:0"
    assert _choose(["check", "--cpu-demo"]).devices == "cuda:0"
    assert _choose(["ops", "--list"]).device is None
    assert _choose(["ops", "--backend", "jax"]).device is None  # the jax error stays
    assert _choose(["soak", "--backend", "mlx"]).device is None
    assert _choose(["doctor"]).devices == "cuda:0"
    assert _choose(["fetch"]).devices == "cuda:0"
    assert chosen == []
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["stack-check"])  # still required


def test_run_steps_always_pass_the_device():
    for profile in ("quick", "standard", "full"):
        for name, argv in RPF.steps(profile, "cuda:0"):
            assert "--device" in argv, (profile, name)


def _clean(profile):
    return {"profile": profile, "status": "NO_ANOMALY_OBSERVED", "steps": []}


def _pass_line(report):
    return [l for l in RPF.next_steps(report, "o") if l.startswith("No anomaly")][0]


def test_longer_run_suggestion_follows_the_profile():
    assert "--profile standard or full" in _pass_line(_clean("quick"))
    std = _pass_line(_clean("standard"))
    assert "--profile full" in std and "standard or" not in std
    full = _pass_line(_clean("full"))
    assert "--profile" not in full and "--soak-duration" in full


def _fake_torch(monkeypatch, cc):  # Records are matched by compute capability
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_capability=lambda i=0: cc))
    monkeypatch.setitem(sys.modules, "torch", fake)


def test_quick_and_standard_show_estimates_on_any_cuda_card(monkeypatch):
    _fake_torch(monkeypatch, (12, 0))
    for profile in ("quick", "standard"):
        text = RPF.plan_text(profile, "cuda:0", RPF.steps(profile, "cuda:0"))
        assert "unknown" not in text and "measured on" not in text, text
        assert "(estimate: " in text and "Expected time: about" in text
    assert RPF._estimate("quick", "cuda:0", "check")[0] == RPF.quick_seed_budget() + 10
    assert RPF._estimate("quick", "cuda:0", "coverage")[0] == RPF.COVERAGE_SHARE_S + 2
    assert RPF._estimate("standard", "cuda:0", "check")[0] == 300
    assert RPF._estimate("standard", "cuda:0", "ops")[0] == 360


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3)])
def test_estimates_do_not_depend_on_the_card(monkeypatch, cc):
    plans = []
    for c in (cc, (8, 6)):
        _fake_torch(monkeypatch, c)
        plans.append(RPF.plan_text("quick", "cuda:0", RPF.steps("quick", "cuda:0")))
    assert plans[0] == plans[1] and "measured on" not in plans[0]

"""The peak sweep measures every size up to its limits and reports the fastest timed call over all of them. Two
neighbouring sizes that read alike do not end it, and the quick profile has no smaller size limit. The readings
here are synthetic; nothing runs on a GPU."""
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agrel_public import throughput as TP  # noqa: E402

T = 1e12
# (fastest, median, slowest) in T per second by size: the median at 8192 reads like 4096, the peak is at 16384
READINGS = {1024: (138, 119, 33), 2048: (701, 697, 552), 4096: (1504, 1497, 482), 8192: (1788, 1477, 989),
            16384: (1850, 1845, 1590), 32768: (1457, 1400, 1300)}


class _Cuda:
    def __init__(self, free):
        self.free, self.emptied = free, 0

    def mem_get_info(self, device):
        return (self.free, self.free)

    def empty_cache(self):
        self.emptied += 1


def _torch(free=200 * 2 ** 30):
    return types.SimpleNamespace(cuda=_Cuda(free), device=lambda d: d)


@pytest.fixture
def sweep(monkeypatch):
    """peak_torch on a fake CUDA device: _level returns the synthetic reading of each size and records the calls."""
    asked = []

    def run(readings=READINGS, call_s=0.001, delay=0.0, **kw):
        asked.clear()

        def level(torch, device, path, n, sample_state, min_s=None):
            asked.append((path, n, min_s))
            time.sleep(delay)
            hi, med, lo = readings[n]
            return {"n": n, "shape": [n, n, n], "calls": 7, "first_call_s": 0.001, "median_per_s": med * T, "min_per_s": lo * T,
                    "max_per_s": hi * T, "spread": round((hi - lo) / med, 4), "call_s": call_s(n) if callable(call_s) else call_s,
                    "power_w": 500.0, "temperature_c": 40.0, "sm_clock_mhz": 2000.0}
        monkeypatch.setattr(TP, "_level", level)
        monkeypatch.setattr(TP, "_peak_support", lambda torch, device, path: None)
        monkeypatch.setattr(TP, "_peak_operands", lambda torch, device, path, n: ((lambda: None), 2, 2))
        monkeypatch.setattr(TP, "_kernels_of", lambda torch, device, call: (["tensorop_gemm"], "tensor-core"))
        rows = TP.peak_torch(kw.pop("torch", _torch()), "cuda:0", paths=("bf16",), **kw)
        assert len(rows) == 1
        return rows[0], list(asked)
    return run


def test_every_size_is_measured_and_the_peak_is_the_fastest_call(sweep):
    row, asked = sweep(profile="standard")
    assert [n for _, n, _ in asked] == [1024, 2048, 4096, 8192, 16384, 32768]       # 8192 reading like 4096 ends nothing
    assert [l["n"] for l in row["levels"]] == [1024, 2048, 4096, 8192, 16384, 32768]
    assert row["peak_per_s"] == 1850 * T and row["peak_shape"] == [16384] * 3
    assert row["peak_per_s"] == max(l["max_per_s"] for l in row["levels"])
    assert row["stopped"] == "size limit n = 32768" and "note" not in row              # the last size is below the peak
    assert row["per_watt"] == 1850 * T / 500.0 and row["kernel_class"] == "tensor-core"
    assert all("call_s" not in l for l in row["levels"])


def test_quick_goes_to_the_same_size_limit(sweep):
    row, asked = sweep(profile="quick")
    assert [n for _, n, _ in asked] == [2048, 4096, 8192, 16384, 32768]               # one size higher at the start, no lower cap
    assert all(min_s == TP.QUICK_MIN_LEVEL_S for _, _, min_s in asked)
    assert row["peak_per_s"] == 1850 * T and row["peak_shape"] == [16384] * 3 and row["stopped"] == "size limit n = 32768"
    assert not hasattr(TP, "QUICK_MAX_N")


def test_a_falling_rate_does_not_end_the_sweep(sweep):
    falling = {n: (1000 - i * 100, 900 - i * 100, 800 - i * 100) for i, n in enumerate(READINGS)}
    row, asked = sweep(readings=falling, profile="standard")
    assert len(asked) == 6 and row["peak_shape"] == [1024] * 3 and row["peak_per_s"] == 1000 * T and "note" not in row


def test_note_when_the_rate_still_rises_at_the_last_size(sweep):
    rising = {n: (100 * 2 ** i, 90 * 2 ** i, 80 * 2 ** i) for i, n in enumerate(READINGS)}
    row, _ = sweep(readings=rising, profile="standard")
    assert row["peak_shape"] == [32768] * 3 and row["stopped"] == "size limit n = 32768"
    assert row["note"] == "the rate was still rising at the largest size measured; the peak may be higher"
    level = {**READINGS, 32768: (1860, 1850, 1800)}                                    # 0.5% above the size before it
    row, _ = sweep(readings=level, profile="standard")
    assert row["peak_shape"] == [32768] * 3 and "note" not in row


def test_memory_and_time_limits_still_end_the_sweep(sweep):
    # bf16: 6 bytes per element of n x n; 40% of 2 GiB admits 8192 (384 MiB) and not 16384 (1536 MiB)
    row, asked = sweep(profile="standard", torch=_torch(free=2 * 2 ** 30))
    assert [n for _, n, _ in asked] == [1024, 2048, 4096, 8192] and row["stopped"].startswith("memory: 1536 MiB for n = 16384")
    assert row["peak_per_s"] == 1788 * T and row["peak_shape"] == [8192] * 3
    assert row["note"].startswith("the rate was still rising")                         # stopped by a limit while rising
    row, asked = sweep(profile="quick", call_s=lambda n: 0.05 * (n / 2048) ** 3)          # 8x per size; 4 s per path
    assert [n for _, n, _ in asked] == [2048, 4096] and row["stopped"] == "time limit: 4 s per path"
    row, asked = sweep(profile="standard", total_s=0.01, delay=0.03)                     # the whole sweep's limit, met mid-path
    assert len(asked) == 1 and row["stopped"] == "time limit: the whole sweep is limited to 0 s"
    assert row["peak_per_s"] == 138 * T and row["peak_shape"] == [1024] * 3


def test_one_time_setup_in_the_first_call_does_not_use_up_the_path_budget(sweep, monkeypatch):
    row, asked = sweep(profile="quick")                               # installs the synthetic levels: five sizes
    assert len(asked) == 5
    level, clock, skew = TP._level, time.perf_counter, [0.0]

    def slow_first(torch, device, path, n, sample_state, min_s=None):
        lv = level(torch, device, path, n, sample_state, min_s)
        if n == 2048:                                                 # 7 s of kernel setup in the path's first call
            skew[0] += 7.0
            lv["first_call_s"] = 7.0
        return lv
    monkeypatch.setattr(TP, "_level", slow_first)
    monkeypatch.setattr(TP, "time", types.SimpleNamespace(perf_counter=lambda: clock() + skew[0]))
    row = TP.peak_torch(_torch(), "cuda:0", profile="quick", paths=("bf16",))[0]
    assert [l["n"] for l in row["levels"]] == [2048, 4096, 8192, 16384, 32768]    # 4 s a path, and 7 s were setup
    assert row["stopped"] == "size limit n = 32768" and row["peak_per_s"] == 1850 * T
    assert row["seconds"] >= 7.0                                      # the path's recorded time includes the setup
    skew[0] = 0.0
    row = TP.peak_torch(_torch(), "cuda:0", profile="quick", paths=("bf16",), total_s=5.0)[0]
    assert [l["n"] for l in row["levels"]] == [2048]                  # the whole sweep's limit counts the setup
    assert row["stopped"] == "time limit: the whole sweep is limited to 5 s"


def test_the_record_states_how_the_peak_is_taken(monkeypatch):
    monkeypatch.setattr(TP, "peak_torch", lambda torch, device, profile: [])
    monkeypatch.setattr(TP, "measure_torch", lambda torch, device, classes: [])
    for profile in ("quick", "standard"):
        rec = TP.measure("torch", "cpu", profile=profile)
        assert rec["sweep"]["peak"] == "fastest timed call over all sizes" and rec["sweep"]["max_n"] == TP.MAX_N
        assert "plateau" not in rec["sweep"] and "quick_max_n" not in rec["sweep"]
        assert rec["sweep"]["path_budget_s"] == TP.PATH_BUDGET_S[profile] and rec["sweep"]["total_budget_s"] == TP.TOTAL_BUDGET_S[profile]

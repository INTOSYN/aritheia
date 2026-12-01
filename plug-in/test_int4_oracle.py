import pytest

from int4_oracle import drop_tail, eager, run


@pytest.mark.parametrize("candidate,verify_only,status", [(drop_tail, False, "rejected"), (eager, True, "verified")])
def test_oracle_verifies_without_timing(candidate, verify_only, status):
    def no_timing(*args):
        pytest.fail("timing must not run")

    report = run(candidate, "cpu", 3, 19, 2, verify_only, measure=no_timing)
    assert report["status"] == status and report["reward"] is None
    if status == "verified":
        assert report["passed_cases"] == 26
    else:
        assert report["shape"][1] % 2 == 1

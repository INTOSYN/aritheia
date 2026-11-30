"""A precision-setting difference is run once more, and that output is judged by the same exact rule: it must be the exact
answer of the declared precision or of another precision. Two exact answers need not agree bitwise. An output that is
neither, on any run, is a result error: wrong products stay result errors. Nothing here runs on a GPU."""
import contextlib

import numpy as np
import pytest

from agrel_public import ops_catalog as oc, ops_runner as orun

OP = oc.by_name()["operand_bits"]
PARAMS = {"op": "matmul", "dtype": "fp32"}


@pytest.fixture(scope="module")
def answers():
    case = OP.make(PARAMS, np.random.RandomState(orun.case_seed(OP.name, PARAMS, "sweep")))
    exact = np.asarray(case.expected[0], np.float32)
    tf32 = np.asarray(case.alternates["tf32_operands"][1][0], np.float32)
    bf16 = np.asarray(case.alternates["bf16_operands"][1][0], np.float32)
    return {"exact": exact, "tf32": tf32, "bf16": bf16, "wrong": exact + np.float32(0.5)}


class Scripted:
    """A backend that returns the given outputs, one per run, on the matrix path."""
    name, modes, x64 = "torch", ("eager",), True

    def __init__(self, outputs):
        import torch
        self.torch, self.outputs, self.runs = torch, list(outputs), 0

    def exact_conv(self):
        return contextlib.nullcontext()

    def run(self, fn, inputs, mode):
        out = self.outputs[min(self.runs, len(self.outputs) - 1)]
        self.runs += 1
        return (np.asarray(out, np.float32),)


def run(outputs):
    b = Scripted(outputs)
    res, bad = orun.run_case(b, OP, PARAMS, orun.case_seed(OP.name, PARAMS, "sweep"), "eager")
    return res, bad, b.runs


@pytest.mark.parametrize("repeat", ["tf32", "bf16", "exact"])
def test_a_repeat_with_an_exact_answer_of_some_precision_keeps_the_precision_setting(answers, repeat):
    res, _, runs = run([answers["tf32"], answers[repeat]])
    assert res["verdict"] == orun.PRECISION and runs == 2 and "tf32_operands" in res["detail"]


def test_a_repeat_with_no_exact_answer_is_a_result_error(answers):
    res, bad, runs = run([answers["tf32"], answers["wrong"]])
    assert res["verdict"] == orun.RESULT_ERROR and runs == 2 and "precision_setting" not in res
    assert res["detail"].startswith("the repeat equals neither the exact answer nor the exact answer of another precision")
    assert np.array_equal(np.asarray(bad[0], np.float32), answers["wrong"])  # the saved evidence is the wrong output


def test_outputs_that_equal_no_exact_answer_stay_a_result_error(answers):
    """Every run returns a value that is no precision's exact answer (wrong products). Judged on the first run."""
    res, bad, runs = run([answers["wrong"]])
    assert res["verdict"] == orun.RESULT_ERROR and runs == 1
    assert np.array_equal(np.asarray(bad[0], np.float32), answers["wrong"])
    res, _, _ = run([answers["wrong"], answers["tf32"]])  # a later exact answer does not change it
    assert res["verdict"] == orun.RESULT_ERROR


def test_the_exact_answer_passes_with_one_run(answers):
    res, bad, runs = run([answers["exact"]])
    assert res["verdict"] == orun.PASS and bad is None and runs == 1

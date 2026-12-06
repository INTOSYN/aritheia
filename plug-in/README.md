**English** | [简体中文](README.zh-CN.md)

# Aritheia operator verification templates

Exact verification and performance evaluation for your own operators: operators for training and inference, scientific-computing kernels, implementations being optimised for performance, and candidates in automated operator optimisation. Each is verified against independently computed exact references. Four LLM operator templates (attention, KV cache, MoE, INT4 dequantisation) are included as a starting point. Implementations connect through the public plugin API of [Aritheia](https://github.com/INTOSYN/aritheia), `aritheia.operator.v1`; Aritheia itself is not modified, and registration takes a single Python file. A failing case is shrunk to a minimal failing shape and saved for offline replay, and candidates can be benchmarked once they pass verification.

[Open the template library](https://www.aritheia.com/plug-in/).

## Quick start

```bash
pip install aritheia
git clone --depth 1 --filter=blob:none --sparse https://github.com/INTOSYN/aritheia
cd aritheia && git sparse-checkout set plug-in && cd plug-in
python -m aritheia ops --device cuda:0 --plugin ./llm_plugin.py --ops user --level quick --seed 7
```

`--device` accepts `cuda:N`, `mps` or `cpu`. To run one template, replace `--ops user` with its operator name.

The report gives the results per operator under `result.user_ops`: case counts, results per data type and every failure with its minimal failing shape. Failures are saved in the run folder under `pass-main/failures/`, and a saved failure replays offline with the plugin loaded:

```bash
python -m aritheia replay --plugin ./llm_plugin.py <failure folder>
```

## Use cases

| Scenario | Templates | Purpose |
| --- | --- | --- |
| [Cluster training](https://www.aritheia.com/plug-in/#uses) | sliding-window attention, MoE grouped GEMM | verify the forward operators on the allocated GPU before the job starts |
| [Inference serving](https://www.aritheia.com/plug-in/#uses) | sliding-window attention, paged KV read, MoE grouped GEMM, INT4 dequantisation | verify the operator implementations of a serving stack such as vLLM, and use the same checks as regression tests after upgrades |
| [Scientific computing](https://www.aritheia.com/plug-in/#uses) | your own templates (see the repository's `examples` folder) | verify numerical kernels at the precision you compute in; data types extend to FP64, and operations that round are judged against a derived error bound |
| [Performance optimisation](https://www.aritheia.com/plug-in/#uses) | the INT4 oracle (`int4_oracle.py`) | benchmark a candidate against the baseline on the same GPU after it passes correctness verification |
| [Automated operator optimisation](https://www.aritheia.com/plug-in/#rsi) | the INT4 oracle (`int4_oracle.py`) | automated evaluation for operator generators: the failing shape when verification fails, a performance reward when it passes |

Gradient norm, gradient clipping and a backward scaling self-consistency check are built into Aritheia as `rb_training` and `rc_self_consistency`:

```bash
python -m aritheia ops --device cuda:0 --suite rounding --ops rb_training,rc_self_consistency --level quick
```

Scheduler integration (Slurm, Kubernetes) and collective-communication checks are in development.

## Four built-in templates for LLM operators

Each template constructs inputs whose reference output is exactly representable, so the result does not depend on the order of the additions. The reference is computed on the host, independently of the implementation under test.

The default data types are FP32 and FP16, and they are configurable: add BF16, FP64 or another supported type to `dtypes` in `llm_probes.py` and the same shapes run on each of them. A type that cannot represent the reference exactly is marked not applicable automatically.

Every template runs with two value ranges. The small values are exact in FP16 as well, so the same cases verify the FP16 path. The wide values need 15 to 23 significand bits, so an FP32 implementation that computes in FP16 or BF16 inside fails verification.

| Operator | Path under test | Exact reference |
| --- | --- | --- |
| `llm_window_sdpa` | scaled dot-product attention with a causal window of two, sequence lengths 1 to 65 | With a zero query, the positions the mask allows have equal attention scores: the first output row matches the first value vector, and every other row is the exact mean of two neighbouring integer vectors. With one-sided weights, the two scores of a row differ by more than 2,800, so the weights are exactly 1 and 0 and each row equals the previous or the current value vector. Covers the mask direction, which position receives the weight, and both ends of the sequence. |
| `llm_paged_kv_tail` | reading the last KV rows through a physical page table, page sizes 4, 8 and 16 | A logical sequence is scattered over shuffled physical pages, with a sentinel in the empty slots. The reference is taken directly from the logical sequence; full pages, page crossings and a partly filled last page are covered. |
| `llm_moe_grouped_gemm` | matrix products grouped by expert, written back in token order | An integer dot product per token computed on the host, with repeated routes and an expert that receives no tokens. Inputs are ±1 and the reduction length is at most 65, so every partial sum is exact in any order. |
| `llm_int4_dequant` | two signed INT4 values per byte, scaled per row and per group | Computed from the signed integers **before packing**. Covers the sign bit, low nibble first, odd widths, group boundaries and tail padding; the scales are powers of two. |

## Evaluating candidates: the INT4 oracle

The INT4 oracle (`int4_oracle.py`) is the evaluator in an automated operator optimisation loop. After a generator proposes a candidate, it runs correctness verification first and returns the failure for a candidate that does not pass; a candidate that passes is benchmarked, and the result and the reward go back to the generator.

```bash
python int4_oracle.py --device cpu --verify-only --candidate eager
python int4_oracle.py --device cpu --verify-only --candidate drop-tail
python int4_oracle.py --device cuda --candidate compiled --rows 16384 --repeats 30
```

- The first candidate passes verification (exit code 0); `--verify-only` verifies without benchmarking.
- The second does not compute the last column for an odd width and fails verification: exit code 1, the failing shape and seed, and `reward: null`.
- The third passes verification and is then benchmarked against the eager baseline on the same GPU. It needs a PyTorch with CUDA Inductor and Triton.

**Correctness verification.** Two seeds, each with 10 small boundary shapes and the 3 shapes that are benchmarked, 26 cases in all, compared element by element. A failing case or a runtime error means no reward.

**Timing.** Inputs stay on the GPU, each shape is warmed up, and the baseline and the candidate are benchmarked alternately with CUDA events over the whole dequantisation call. The report gives the median and P95 in microseconds for each shape, the speed-up per shape and the lowest of them.

**Reward.** The aggregate speed-up: the sum of the baseline medians over the sum of the candidate medians at widths 4095, 4096 and 4097, with the same number of calls for each shape. Above 1 means faster than the baseline.

**Exit codes.** 0 finished, 1 failed correctness verification, 2 runtime or configuration error.

Measured on an RTX series GPU (compute capability 8.6) with PyTorch 2.13.0: the four templates pass all 115 applicable cases (the 11 wide-value cases do not apply to FP16), the bundled counter-example fails verification at shape `[3, 1, 8]` with seed 17, and the `torch.compile` candidate passes the 26 cases on large inputs. Across five independent runs at each size, the highest and the lowest reward (the aggregate speed-up) differ by less than 1%; the table gives the range of the per-call latency.

| Weights (rows × width) | Baseline, median per call | Candidate, median per call | Reward over five runs |
| --- | --- | --- | --- |
| 16,384 × 4,096 | 3.05 to 3.12 ms | 0.84 to 0.91 ms | 3.46 to 3.48 |
| 65,536 × 4,096 | 12.26 to 12.55 ms | 2.95 to 3.24 ms | 3.97 to 3.98 |

To evaluate your own candidates, replace the factory function that builds the candidate and keep the integer reference. The signature is `(packed_uint8, scales_fp32, width, group) -> output_fp32`. Candidates run with your user's permissions, so load code you trust.

## Integrating your implementation

`llm_probes.py` defines the test inputs and the independent references; `llm_kernels.py` contains the implementations under test. Replace the implementation and keep the reference. If your operator has Triton or CUDA sources, add them to the plugin's `kernel_files`, so that a replay can confirm which version ran.

A candidate function can also be verified inside pytest or your own process:

```python
from llm_probes import PROBES
from verify_llm import assert_probe_exact

int4 = next(op for op in PROBES if op.name == "llm_int4_dequant")
assert_probe_exact(int4, {"width": 33, "group": 8, "dtype": "fp32"},
                   candidate=lambda packed, scales: my_int4_kernel(packed, scales, 33, 8),
                   seed=17, device="cuda:0")
```

`assert_probe_exact` moves the NumPy inputs to the device and raises `AssertionError` with the operator, shape, seed and device when the output shape or any element differs. The candidate converts the floating-point inputs to the data type under test and keeps page tables, routes and packed bytes as integers. A BF16 output is compared after a lossless conversion to FP32, and a data type that cannot represent a case exactly raises `NotApplicable`, as `aritheia ops` marks such a case not applicable.

```bash
python -m pytest -q test_llm_probes.py test_int4_oracle.py
```

## Files

| File | Role |
| --- | --- |
| `llm_plugin.py` | the entry that registers the four operators with Aritheia |
| `llm_probes.py` | test inputs, shape ranges and independent references |
| `llm_kernels.py` | the implementations under test; replace these with the ones to verify |
| `verify_llm.py` | `assert_probe_exact` for pytest and in-process use |
| `int4_oracle.py` | correctness verification, timing and reward for INT4 candidates |

## Contributing templates

The library expands to cover operators used in production. Titles carry three tags in a fixed order, so that topics are easy to find and filter: the area, your platform (for example `[NVIDIA]`, `[Apple]` or `[TPU]`) and the type. Write the platform tag yourself; leave it out when a topic applies to all platforms.

| Where | For | Title format |
| --- | --- | --- |
| [Pull request](https://github.com/INTOSYN/aritheia/pulls) | a new template in the `plug-in` folder | `[plug-in] [NVIDIA] Add <operator>` |
| [Discussions](https://github.com/INTOSYN/aritheia/discussions) | proposing an operator for a new template | `[plug-in] [TPU] [Proposal] …` |
| [Discussions](https://github.com/INTOSYN/aritheia/discussions) | sharing verification results | `[plug-in] [Apple] [Result] …` |
| [Issue](https://github.com/INTOSYN/aritheia/issues/new?template=plugin-bug.yml) | actual problems: a wrong result that a template reports, a defect in a template, or a performance problem such as a regression after an upgrade | `[plug-in] [NVIDIA] [Bug] …` or `[plug-in] [NVIDIA] [Perf] …` |

A template has three parts:

- A case generator with exactly representable reference outputs, computed independently of the implementation under test.
- The implementation under test, as a function that can be replaced with another implementation.
- A unit test with at least one implementation that is expected to fail verification.

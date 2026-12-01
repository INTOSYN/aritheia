# Aritheia

**A computational integrity framework for AI infrastructure.** Open source, Apache-2.0.

[Website](https://www.aritheia.com/) · [Research project page](https://intosyn.github.io/BioAgent-DF/) · [Operator templates](https://github.com/INTOSYN/aritheia/tree/main/plug-in) · **English** | [简体中文](https://github.com/INTOSYN/aritheia/blob/main/README.zh-CN.md)

Aritheia detects and diagnoses silent numerical errors on accelerators and tells you how to fix them. It checks accelerator results against exact answers with zero tolerance, determines whether an error comes from the hardware, a library or compiler, or a precision setting, and gives the fix: an upgrade command for a software defect, the setting for a precision issue, and hardware-level repair in private beta. Your own operators plug in with `--plugin` and go through the same checks and attribution. A run takes a few minutes.

```bash
pip install aritheia && aritheia run
```

Release status: **0.1.0, the first official release, released 2026-11-30.** Runs on NVIDIA GPUs, Google TPU and Apple silicon, through PyTorch, JAX and MLX. It keeps your existing PyTorch and drivers untouched and makes no network connection.

## What a run tells you

Every exact probe has a single answer computed on the host, so right and wrong are never a matter of tolerance; operations whose exact result is not representable in the format, or whose valid outputs are not unique, such as elementary functions and factorizations, are checked against error bounds derived from the arithmetic, not against tuned tolerances. When a result disagrees, Aritheia re-runs failing cases (up to 24 per run, at most 3 per precision path or operator) 3 more times on the same accelerator, twice on another device of the machine (usually the CPU, for localisation only, never as the reference) and once at wider precision. From that evidence each finding lands in one of four classes, sorted by what to do next.

### What to do next

| Class | First line of the report | What it means | Next step | Exit code |
|---|---|---|---|---|
| 1 · The hardware computed wrong | Hardware-type anomalies, and failures consistent with this device's confirmed hardware anomaly | Wrong only on this accelerator and changing across repeats; or wrong the same way every time while the same run holds independent hardware evidence, such as a native probe localising the anomaly to a few execution units (SMs) | Keep the run folder as evidence for the vendor or data-centre operator and replace the card. Hardware-level repair is in private beta | 1 |
| 2 · Software-stack defect | Known software-stack issues | Every condition of a registered defect holds (versions, operator, shape, the bitwise form of the wrong values) and it reproduces on your machine while the CPU is right. Aritheia attributes every failure to that defect and names the fix | Upgrade to the fixed version the report names, or follow the listed remedy | 3 |
| 3 · Source not determined | Unexplained or not attributed result errors | Wrong only on the accelerator and identical on every repeat, with no registered defect and no hardware evidence in the run | Re-check on another device of the same model (`aritheia consistency`). Instruction-level probes that settle such cases are in private beta | 1 |
| 4 · Less precise than you think | `precision-setting difference` | Nothing was computed wrong, but at fewer significant bits than the declared type | Change the precision setting the report names | 0 when a setting explains it, 1 when nothing does |

Exit code 2 means the run was incomplete. When steps are combined, the most severe code wins: 1, then 2, then 3, then 0. Scripts and CI can act on the exit code directly. A software-stack check (Apple silicon, TPU, CPU) never points to the hardware.

Two more outcomes appear in a report. **Not judged**: when a check's assumptions do not hold on a platform, it gives no verdict and states why; the exit code comes from the other results. **Not supported**: a precision path the device lacks is reported as such, not as a failure (FP8 needs compute capability 8.9 or newer, FP4 10.0 or newer).

Every failure is saved in the run folder and replays offline, without the accelerator, with `aritheia replay`. Checks run in a supervised child process: a case that terminates it abnormally is skipped and noted in the report, and the rest of the run finishes.

## Where it applies

- **Acceptance of new accelerators.** Confirm in a few minutes that each accelerator computes correctly at the precisions training and inference use: BF16, FP16, TF32 and INT8, plus a device-memory round trip. An accelerator can pass ordinary FP32 and FP64 tests and still compute wrong in the tensor-core modes.
- **Before and after every upgrade.** Run it across driver, PyTorch or math-library updates. Exit code 3 separates a library defect from a hardware fault, and the report names the defect and the version that fixes it.
- **Verifying that a fix is in your environment.** A fix released in a library takes time to arrive in the framework builds that bundle it. Aritheia shows in under 3 minutes whether your environment already has it; if not, it names the defect and gives the one-line upgrade.
- **Before porting to a new accelerator.** Measure the bits each path really keeps and check each operator at production sizes. On Google TPU, an FP32 matrix product on large shapes multiplies BF16 operands by default, which keeps 8 significant bits; `precision="highest"` restores all 24.
- **Designing and optimising operators.** Plug the kernel you are writing or tuning in with `--plugin`: every version is swept across shapes and precision paths against exact answers. A rewrite that is faster but wrong at one block size or contraction length is caught and shrunk to a minimal failing shape.
- **Scientific computing.** Double precision, elementary functions, linear solves, factorizations and the FFT are checked against exact answers or derived error bounds. A result typed float64 is not necessarily computed in float64.
- **Under load.** The checks are light on resources: on H200 and B300, `check` and `ops` averaged 1 to 16% GPU utilisation at near-idle power and used under 4 GB of device memory. Keep your own training job running and let Aritheia verify results bit for bit on the same accelerator.

## Install and run

Requirements: 64-bit Python 3.10+ and, for an NVIDIA GPU, an NVIDIA driver. Aritheia uses the PyTorch already in the environment and never replaces it; on a machine without PyTorch, `pip` installs the standard build with it. It installs no drivers and changes no clocks, voltages or power limits. All references are bundled in a package of about 5 MB; there are no datasets or models to download.

### From PyPI (recommended)

```bash
pip install aritheia             # uses the PyTorch already installed, or installs it
aritheia doctor                  # checks PyTorch, the accelerators and the bundled references
aritheia run                     # the quick profile; the report path is printed at the end
```

`aritheia run` picks `cuda:0` when PyTorch sees an NVIDIA GPU, else the Apple GPU (`mps`), else the CPU, and says which; `--device cuda:N` chooses another GPU. If your NVIDIA driver is older than the standard PyTorch build requires, or on Windows, install the matching PyTorch build from pytorch.org first.

### Linux (from source)

```bash
git clone https://github.com/INTOSYN/aritheia.git
cd aritheia
python -m pip install .
aritheia doctor && aritheia run
```

### Windows PowerShell (from source)

```powershell
git clone https://github.com/INTOSYN/aritheia.git
cd aritheia
python -m pip install .
python -m aritheia doctor
python -m aritheia run
```

### Apple silicon and Google TPU

On these platforms every run is a software-stack check. On Apple silicon `aritheia run` works as it is: without an NVIDIA GPU it picks the Apple GPU (`mps`). MLX and JAX are optional backends.

```bash
# Apple silicon
aritheia run                                      # quick profile on the Apple GPU through PyTorch
aritheia stack-check --device mps                 # the exact matrix probes only
pip install "aritheia[mlx]"
aritheia ops --backend mlx --device gpu           # operator checks through MLX

# Google TPU
pip install "aritheia[jax]"
aritheia ops --backend jax --device tpu           # operator checks through JAX
aritheia soak --backend jax --device tpu          # random exact products through JAX
aritheia ops --device tpu                         # the same operator checks through PyTorch's TPU backend
```

### Three profiles

```bash
aritheia run                                      # quick, the default
aritheia run --profile standard --device cuda:0
aritheia run --profile full --device cuda:0
```

| Profile | What it runs | Time on an NVIDIA GPU |
|---|---|---|
| quick | exact probes, a 1-minute random soak and the matrix-multiply coverage check | measured 143 to 173 s; time budget 225 s |
| standard | exact probes, a 5-minute soak and the default operator checks | measured 8 to 14 minutes |
| full | standard, plus the rounding and linear-algebra suites and a 40-minute soak | measured about 50 minutes |

Each profile writes a combined `run.json` and `run.html`; every step keeps its own report. A pass means no anomaly was observed on these paths and shapes in this time. Faults that appear rarely need a longer run: for a fault that shows up once in 1,000 soak rounds, the chance of meeting it at least once is 0.54 with quick, 0.98 with standard and above 0.9999 with full, at the roughly 777 rounds a minute measured on an RTX series GPU.

One run also returns performance data: peak throughput on every precision path, with power, temperature and throughput per watt on NVIDIA GPUs. This sweep is the only step that loads the accelerator fully, within a fixed time budget (40 seconds in the quick profile) and 40% of the device memory that is free at that moment.

### Several GPUs and longer runs

```bash
aritheia check --all-devices                      # every NVIDIA GPU in the machine, each in its own process
aritheia check --devices cuda:0,cuda:1 --out runs/two-cards
aritheia soak --duration 30m --device cuda:0      # a longer soak for faults that appear rarely
aritheia consistency run --devices all --out runs/group            # same-model GPUs on one fixed workload
aritheia consistency compare runs/group --out runs/group-report    # compared bit for bit; needs at least 3 cards
```

## What it checks

| Command | What it does |
|---|---|
| `aritheia check` | 68 exact matrix probes × 8 seeds on five precision paths (BF16, FP16, FP32, TF32, FP64), a 128 MiB device-memory round trip, and two native probes that execute BF16 tensor-core and FP32 multiply-add instructions directly and record coverage by execution unit |
| `aritheia soak` | freshly generated random exact products for a time budget: boundary shapes, three kinds of data, INT8, FP8 and FP4 paths, peak throughput |
| `aritheia ops` | operator checks with a unique exact answer (matrix products, convolution, reductions, scatter and gather, slicing, top-k, casts, integer arithmetic and more) over a systematic shape sweep, on PyTorch, JAX or MLX; `matmul_coverage` checks that every index of the contraction takes part in the sum |
| `aritheia ops --suite rounding` | division, square root, exp, log, sin, cos, tanh, erf, softmax and composite operations against exact answers or derived error bounds |
| `aritheia ops --suite linalg` | linear solves, LU, Cholesky, QR, eigenvalues, SVD and the FFT in FP32 and FP64 |
| `aritheia consistency` | same-model accelerators compared with each other on operators that have no exact answer; evidence of agreement, not of correctness |
| `aritheia stack-check` | the exact matrix probes on a CPU, the Apple GPU or a TPU, as a software-stack report |
| `aritheia replay`, `report`, `export` | re-check a saved failure offline, show a saved report in the terminal, write a whitelisted summary |
| `aritheia doctor`, `reference verify` | check the installation (PyTorch, the accelerators, the bundled references); verify the integrity of the bundled exact references |

**Three layers of verification.** Every check belongs to one of three layers, and each layer has its own standard of proof:

| Layer | What it covers | How a result is judged |
|---|---|---|
| Exact | matrix products, convolution, reductions, data movement, casts and integer arithmetic, on inputs built so that every product and partial sum is exactly representable | bit for bit against the single exact answer; zero tolerance, whatever order the device sums in |
| Bounded | division, square root, elementary functions, normalisation, linear solves, factorizations, the FFT | against an error bound derived from the arithmetic of the format; no tuned tolerance |
| Consistency | mathematical identities, repeat runs, same-model accelerators compared with each other | relations that must hold, and agreement between devices |

Before the exact layer runs, Aritheia measures how many significant bits each precision path really keeps in its multiplies and its accumulator, and builds the test data for that width. That is how the same zero-tolerance comparison works on a tensor-core path, an 8-bit path and a TPU alike.

Platforms: NVIDIA GPUs get hardware checks and fault location by execution unit. Apple silicon (PyTorch and MLX) and Google TPU (JAX, and PyTorch's TPU backend) get software-stack reports. Other accelerators with a working PyTorch backend can run the general checks; AMD GPUs and Intel Gaudi have not been tested. Optional backends install with `pip install "aritheia[jax]"` or `pip install "aritheia[mlx]"`.

## Your own operators

One Python file gets the same sweep, attribution, shrinking and offline replay as the built-in operators, on any device PyTorch can name.

```python
# my_ops.py
import aritheia
from aritheia.operators import Operator, Axes, Case
import my_kernels                      # the kernel under test, for example a GEMM you ported or optimised

def make(p, rng):                      # ±1 inputs: one exact integer answer
    a = rng.choice([-1, 1], (p["m"], p["k"]))
    b = rng.choice([-1, 1], (p["k"], p["n"]))
    return Case((a.astype("float32"), b.astype("float32")), (a @ b,))

aritheia.register_operator(Operator(
    name="my_gemm", make=make, torch=lambda p, ctx: my_kernels.gemm,
    shapes=Axes(numeric={"m": (1, 4096), "k": (1, 128), "n": (1, 4096)}),   # at most 128 terms: exact in fp32, bf16 and fp16
    dtypes=("fp32", "bf16", "fp16")))
```

```bash
aritheia ops --plugin my_ops.py --device cuda:0
```

A failure is shrunk to a minimal failing shape and its trigger is written out as a rule; replay it offline with `aritheia replay --plugin my_ops.py <failure folder>`. Runnable examples are in `examples/`.

### Operator templates

Ready-made templates live in the repository's [`plug-in`](https://github.com/INTOSYN/aritheia/tree/main/plug-in) folder: sliding-window attention, paged KV-cache read, MoE grouped GEMM and INT4 dequantisation, plus a script that verifies a candidate implementation and then benchmarks it. Fetch only that folder from GitHub and run:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/INTOSYN/aritheia
cd aritheia && git sparse-checkout set plug-in && cd plug-in
aritheia ops --plugin ./llm_plugin.py --ops user --device cuda:0
```

Replace the functions in `llm_kernels.py` with your own implementations and keep the references. Details: [plug-in/README.md](https://github.com/INTOSYN/aritheia/blob/main/plug-in/README.md) and https://www.aritheia.com/plug-in/.

## Measured results

All numbers in this section come from our own runs and from our BioAgent-DF paper.

**A hardware fault.** On a known-faulty RTX series GPU (compute capability 8.6) the quick profile exits 1: 190 of 801 soak rounds failed, 57 exact probes mismatched and the native BF16 probe reported an anomaly, all attributed to the hardware. FP32 and FP64 stay correct while BF16, FP16, TF32 and INT8 go wrong. The error is in the compute unit, not in memory, so ECC does not report it, and the native probe localises it to a specific execution unit. A healthy GPU in the same server with the same software ran 1,047 rounds with no failure.

Appendix A of the BioAgent-DF paper (arXiv:2611.01527) documents two classes of such faults: in Case 1 (size-dependent) 5 of 8 large-integer calls go wrong while small calls stay correct; in Case 2 (expanded trigger) all 8 calls go wrong in each of the three shapes tested. Standard metrics do not show it, yet downstream results change: in a drug-screening task, the shortlist and the testing decisions changed in 6 of the 8 Case 2 fault sources.

**A library defect, not a faulty GPU.** On 2026-11-28 a plain `pip3 install torch` installed PyTorch 2.15.0 with cuBLAS 13.4.1.3, which carries a published defect: half-precision matrix products drop the last terms of the contraction for certain lengths (NVIDIA CUB-6580689). The quick profile reported it on every card and attributed every wrong product to that defect:

| GPU | Time to the report | Wrong matrix products, all attributed | Exit code |
|---|---|---|---|
| B300 | 173 s | 10 of 10 | 3 |
| B200 | 143 s | 8 of 8 | 3 |
| H200 | 154 s | 18 of 18 | 3 |

With only cuBLAS upgraded (`pip install --no-deps nvidia-cublas==13.4.3.11`), the same profile exits 0 on the same H200.

**Peak throughput**, measured by the same run (TFLOP/s):

| Path | H200 141 GB (700 W) | B300 288 GB (1,100 W) | RTX series 96 GB, compute capability 12.0 (600 W) | A100 80 GB (400 W) |
|---|---|---|---|---|
| FP32 | 53.5 | 69.5 | 78.5 | 19.1 |
| TF32 | 404 | 899 | 196 | 142 |
| BF16 | 778 | 1,780 | 439 | 288 |
| FP16 | 749 | 1,700 | 429 | 285 |
| FP64 | 62.4 | 1.1 | 1.6 | 19.3 |
| FP8 E4M3 | 1,430 | 3,420 | 839 | not supported |
| FP8 E4M3, fast accumulate | 1,540 | 3,430 | 836 | not supported |
| FP4 E2M1 | not supported | 8,040 | 1,490 | not supported |

Rates are for an n×n×n matrix product through PyTorch 2.15.0, counting each multiply and each add as one operation. On H200, FP64 runs on Tensor Cores.

Tested on: NVIDIA B300, B200, H200, A100, L4, Tesla T10 and RTX series; Google TPU; Apple silicon.

## Findings in AI infrastructure

From hardware to math libraries, compilers and frameworks, all of these were detected by the same set of checks. Software issues the vendor already knows we have not reported again; issues the vendor did not know we report upstream before publishing details; security findings go only through the vendor's security channel.

| Finding | Platform | Status |
|---|---|---|
| Hardware-level silent numerical errors in two classes, Case 1 (size-dependent) and Case 2 (expanded trigger): BF16, FP16, TF32 and INT8 paths go wrong while FP32 and FP64 stay correct. The error is in the compute unit, not in memory, so ECC does not report it; it localises to a specific execution unit | NVIDIA RTX series | Hardware fault, repairable by masking the faulty execution unit (private beta); both cases are in Appendix A of the BioAgent-DF paper ([arXiv:2611.01527](https://arxiv.org/abs/2611.01527)) |
| Half-precision matrix products drop the last terms of the contraction | NVIDIA cuBLAS | Vendor-known (CUB-6580689); fixed in cuBLAS 13.1.2, 13.4.3 and 13.6.3 |
| `exp` and `sigmoid` lose accuracy, up to 63.52 units in the last place | Apple MLX | Our fix was merged ([ml-explore/mlx#4987](https://github.com/ml-explore/mlx/pull/4987)) |
| float64 convolution computes in float32 and still returns a float64 array | Apple MLX | Reported and labelled a bug ([ml-explore/mlx#4988](https://github.com/ml-explore/mlx/issues/4988)) |
| Complex `tan` and `tanh` return 0 or NaN for large arguments | Google TPU | Vendor-known ([arXiv:2611.00624](https://arxiv.org/abs/2611.00624)) |
| float64 matrix products drop small terms of the dot product; convolution, complex128 products and linear solves are affected too | Google TPU | Reported with a verified fix ([openxla/xla#54232](https://github.com/openxla/xla/issues/54232)) |
| Arrays typed float64 behave as a pair of float32 values: about 49 significand bits and the float32 exponent range (up to 3.4×10³⁸) | Google TPU | Reported with a fix proposal ([jax-ml/jax#43000](https://github.com/jax-ml/jax/issues/43000)) |
| Large matrix products run at lower precision by default: FP32 products multiply BF16 operands (8 significant bits) and 16-bit products also keep only 8. Small products are unaffected, so small tests look fine | Google TPU | Platform default, not a defect; `precision="highest"` restores full precision in JAX, and PyTorch exposes the switch for FP32 |
| A matrix product counts one extra term after a longer product | PyTorch on Apple GPU | Vendor-known ([PyTorch #195163](https://github.com/pytorch/pytorch/issues/195163)) |

### Roadmap and collaboration

In private beta: hardware-level repair, which masks the faulty execution unit (SM) once it has been located so that the card returns correct results again; and instruction-level probes for the newest instruction sets. Continuously updated: the Aritheia Reliability Database, an open record of what was detected on which accelerator and software stack. In research and development: AI infrastructure integrity certification, where a server sends random challenges and verifies remotely that an accelerator and its software stack compute correctly; and checks during runs, in the line of BioAgent-DF, with unattended continuous probing, automatic repair and integrity assurance for cluster training, high-precision scientific computing and automated wet labs. None of these is part of this release. For collaboration on accepting whole batches of machines or monitoring clusters, please [open an issue](https://github.com/INTOSYN/aritheia/issues) or write to levi@aritheia.com.

### Contributing

Aritheia looks at the whole stack an AI workload runs on: the accelerator, its driver and runtime, the vendor libraries, the compiler, the framework and the precision settings. Results from any of these layers are useful to everyone running the same combination.

- **Report a result.** After a run, `aritheia export <folder>` writes a whitelisted summary: accelerator model, software versions, and the counts in each class. Attach it to a [new issue](https://github.com/INTOSYN/aritheia/issues/new/choose). A clean run on a combination nobody has reported is as useful as a failure.
- **Report a defect in a library, compiler or framework.** Include the minimal failing shape and the rule that Aritheia prints for it; the run folder replays offline.
- **Add a check.** Operators you write with `--plugin` can be contributed as examples.
- **Questions and discussion.** Questions about reading a report or about a particular stack, and suggestions for new checks or features, go to [Discussions](https://github.com/INTOSYN/aritheia/discussions).

### Getting help

If a run ends with exit code 1 or 2 and you need help, zip the output folder and open an issue at https://github.com/INTOSYN/aritheia/issues, or email it to levi@aritheia.com if it should stay private. `aritheia report <folder>` shows a saved report in the terminal and `aritheia export <folder>` writes a whitelisted summary to a local JSON file.

## Network and data

**This release collects no data.** It makes no network connection at all and uploads nothing. To report a security problem in Aritheia itself, use GitHub's private vulnerability reporting.

## Open source and license

Every check described above, all three backends and the two native probes with their CUDA source are open source under [Apache-2.0](https://github.com/INTOSYN/aritheia/blob/main/LICENSE). The parts in private beta and the server side are not published, and the open-source checks do not depend on them.

The distribution, the command and the module are all `aritheia`. Install from PyPI (`pip install aritheia`) or from this repository.

## Citation

Aritheia grew out of the research behind BioAgent-DF. If you use it in research, please cite:

```text
Xingyu Yi, Xinya Zhang, Yunshen Zhou, Haoyu Bao.
From Tool State to Scientific Action: Auditing Decision Provenance in Biomedical Research Agents.
arXiv:2611.01527, 2026.
```

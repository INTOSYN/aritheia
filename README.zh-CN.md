# Aritheia

**面向 AI Infra 的计算完整性框架。** 开源，Apache-2.0。

[官网](https://www.aritheia.com/) · [研究项目页](https://intosyn.github.io/BioAgent-DF/) · [算子模板](https://github.com/INTOSYN/aritheia/blob/main/plug-in/README.zh-CN.md) · [English](https://github.com/INTOSYN/aritheia/blob/main/README.md) | **简体中文**

Aritheia 检测、诊断加速器上的静默数值错误，并告诉你如何修复。它用零容差的精确探针检查加速器的计算结果，判断错误来自硬件、软件库或编译器，还是精度设置，并给出修复办法：软件缺陷给出升级命令，精度问题给出对应设置，硬件级修复正在内测。自己的算子可以通过 `--plugin` 接入，走同样的检测和归因。一次检查只需几分钟。

```bash
pip install aritheia && aritheia run
```

发布状态：**0.1.0，首个正式版本，2026-11-30 发布**。支持 NVIDIA GPU、Google TPU 和 Apple silicon，可通过 PyTorch、JAX 和 MLX 运行。不改动现有的 PyTorch 与驱动，运行时不联网。

## 一次运行告诉你什么

每个精确探针都有唯一确定的正确答案，由主机算出，对错不靠容差判断；初等函数、矩阵分解这类精确结果无法在该格式中表示、或合法输出不唯一的运算，对照由算术推导出的误差界检查，不使用经验容差。结果不一致时，Aritheia 会把出错用例（每次运行最多 24 个，每条精度路径或每个算子最多 3 个）在同一加速器上再跑 3 次，在本机另一设备上跑 2 次（通常是 CPU，只用于定位，从不当作参考答案），再用更高精度跑 1 次。依据这些证据，每项发现按“接下来该做什么”归入四个 class。

### 接下来该做什么

| Class | 报告第一行 | 含义 | 下一步 | exit code |
|---|---|---|---|---|
| 1 · 硬件算错 | 硬件类异常，以及与本设备已确认的硬件异常一致的失败 | 只在这个加速器上出错，且多次重跑结果不一致；或者每次错得一样，但同一次运行里有独立的硬件证据，例如原生探针把异常定位到少数执行单元（SM） | 保留运行目录，作为提供给供应商或机房的证据，并更换故障卡。硬件级修复正在内测 | 1 |
| 2 · 软件栈缺陷 | 已知软件栈问题 | 已登记缺陷的所有条件均成立（版本、算子、形状、错误值的逐位特征），在本机稳定复现，CPU 计算正确。Aritheia 把每一个错误都归因到这个缺陷，并给出修复办法 | 升级到报告写明的修复版本，或按所列办法处理 | 3 |
| 3 · 来源未定 | 未解释或未归因的结果错误 | 只在加速器上出错、每次重跑逐位相同，没有匹配的已登记缺陷，同次运行里也没有硬件证据 | 换同型号设备复查（`aritheia consistency`）。能直接确定这类错误来源的指令级探针正在内测 | 1 |
| 4 · 实际精度与声明不同 | 精度设置差异（`precision-setting difference`） | 没算错，但实际保留的有效位数低于声明类型 | 按报告写明的设置修改精度 | 能由设置解释时为 0，没有设置可解释时为 1 |

exit code 2 表示运行没有完成。多个步骤合并时取最严重的：先 1，再 2，再 3，最后 0。脚本和 CI 可以直接按 exit code 分流。软件栈检查（Apple silicon、TPU、CPU）不会把问题指向硬件。

报告里还会出现两种结果。**不判定（not judged）**：某项检查依赖的前提在该平台上不成立时，不下结论并写明原因，exit code 由其余检查决定。**不支持（not supported）**：设备没有的精度路径按不支持报告，不算失败（FP8 需要 compute capability 8.9 及以上，FP4 需要 10.0 及以上）。

每次失败都保存在运行目录里，可以用 `aritheia replay` 离线回放，不需要原加速器在场。用例在受监控的独立子进程中运行：某个用例导致子进程异常终止时，自动跳过并在报告中注明，其余检查照常完成。

## 适用场景

- **新加速器到货验收。** 几分钟内确认每个加速器在训练与推理实际使用的精度下计算正确：BF16、FP16、TF32、INT8，并核对显存往返。加速器可能通过常规的 FP32 和 FP64 测试，却在 Tensor Core 模式下静默算错。
- **升级前后各查一遍。** 升级驱动、PyTorch 或数学库前后各运行一次。exit code 3 把软件缺陷与硬件故障分开，报告直接写出缺陷编号和修复版本。
- **验证当前环境是否已包含修复。** 数学库发布修复之后，要过一段时间才会进入打包它的框架版本。Aritheia 3 分钟内告诉你当前环境是否已包含修复；如果还没有，报告会写明缺陷编号，并给出一行升级命令。
- **迁移到新加速器之前。** 实测每条路径实际保留的有效位数，按真实业务尺寸逐个核对算子。同样是 FP32 矩阵乘，Google TPU 上的大矩阵默认用 BF16 操作数相乘，有效位数只有 8 位；设为 `precision="highest"` 可恢复完整的 24 位。
- **算子设计与优化。** 把正在编写或优化的 kernel 用 `--plugin` 接入：每改一版，都按形状和精度路径对照精确答案扫描一遍。优化后的版本即使只在个别分块大小或 K 长度下算错，也会被查出，并自动收缩到最小失败形状。
- **科学计算。** 双精度、初等函数、线性方程组、矩阵分解和 FFT，对照精确答案或推导出的误差界检查。标着 float64 的结果不一定是按 float64 算的。
- **满载时检查。** 检查本身资源占用很低：在 H200 和 B300 上，`check` 和 `ops` 的 GPU 平均利用率为 1% 到 16%，功耗接近空闲，显存占用不到 4 GB。保持你自己的训练任务运行，同时让 Aritheia 在同一加速器上逐位核对结果。

## 安装和运行

要求：64 位 Python 3.10 及以上；NVIDIA GPU 需要 NVIDIA 驱动。Aritheia 使用环境里已有的 PyTorch，从不替换它；没有 PyTorch 的机器上，`pip` 会连同标准版 PyTorch 一起装上。它不安装驱动，不改动时钟、电压和功耗上限。参考值随包提供，安装包约 5 MB，不需要下载数据集或模型。

### 从 PyPI 安装（首选）

```bash
pip install aritheia             # 使用已安装的 PyTorch；没有则一并安装
aritheia doctor                  # 检查 PyTorch、加速器和随包参考值
aritheia run                     # quick profile；结束时打印报告路径
```

`aritheia run` 在 PyTorch 能看到 NVIDIA GPU 时选 `cuda:0`，否则选 Apple GPU（`mps`），再否则选 CPU，并在第一行说明；`--device cuda:N` 可以换一张 GPU。若 NVIDIA 驱动比标准版 PyTorch 要求的旧，或在 Windows 上，请先从 pytorch.org 安装对应的 PyTorch。

### Linux（从源码安装）

```bash
git clone https://github.com/INTOSYN/aritheia.git
cd aritheia
python -m pip install .
aritheia doctor && aritheia run
```

### Windows PowerShell（从源码安装）

```powershell
git clone https://github.com/INTOSYN/aritheia.git
cd aritheia
python -m pip install .
python -m aritheia doctor
python -m aritheia run
```

### Apple silicon 与 Google TPU

这两个平台上的每次运行都是软件栈检查。Apple silicon 上直接运行 `aritheia run` 即可：没有 NVIDIA GPU 时，它会选 Apple GPU（`mps`）。MLX 和 JAX 是可选后端。

```bash
# Apple silicon
aritheia run                                      # 经 PyTorch 在 Apple GPU 上运行 quick profile
aritheia stack-check --device mps                 # 只运行精确矩阵探针
pip install "aritheia[mlx]"
aritheia ops --backend mlx --device gpu           # 经 MLX 做算子检查

# Google TPU
pip install "aritheia[jax]"
aritheia ops --backend jax --device tpu           # 经 JAX 做算子检查
aritheia soak --backend jax --device tpu          # 经 JAX 运行随机精确矩阵乘
aritheia ops --device tpu                         # 经 PyTorch 的 TPU 后端做同样的算子检查
```

### 三个 profile

```bash
aritheia run                                      # quick，默认
aritheia run --profile standard --device cuda:0
aritheia run --profile full --device cuda:0
```

| Profile | 运行内容 | NVIDIA GPU 上的用时 |
|---|---|---|
| quick | 精确探针、1 分钟随机 soak、矩阵乘覆盖检查 | 实测 143 到 173 秒；时间预算 225 秒 |
| standard | 精确探针、5 分钟 soak、默认算子检查 | 实测 8 到 14 分钟 |
| full | standard 的全部内容，加上舍入和线性代数套件、40 分钟 soak | 实测约 50 分钟 |

每个 profile 写出合并的 `run.json` 和 `run.html`，每一步保留自己的报告。通过表示在这段时间内、在这些路径和形状上没有观察到异常。偶发故障需要更长的运行时间：以 RTX series GPU 上实测的每分钟约 777 轮计，对每 1,000 轮出现一次的故障，至少查出一次的概率是 quick 0.54、standard 0.98、full 高于 0.9999。

一次运行同时给出性能数据：每条精度路径的峰值吞吐，NVIDIA GPU 上附带功耗、温度和每瓦吞吐。只有这一步的扫描会让加速器满载，时间有固定预算（quick profile 中为 40 秒），显存用量不超过当时空闲显存的 40%。

### 多块 GPU 与更长的运行

```bash
aritheia check --all-devices                      # 本机每块 NVIDIA GPU，各用一个独立进程
aritheia check --devices cuda:0,cuda:1 --out runs/two-cards
aritheia soak --duration 30m --device cuda:0      # 更长的 soak，用来查偶发故障
aritheia consistency run --devices all --out runs/group            # 同型号 GPU 运行同一组固定计算
aritheia consistency compare runs/group --out runs/group-report    # 逐位比对；至少需要 3 块 GPU
```

## 检查什么

| 命令 | 功能 |
|---|---|
| `aritheia check` | 68 个精确矩阵探针 × 8 个 seed，覆盖五条精度路径（BF16、FP16、FP32、TF32、FP64）；128 MiB 显存往返；两个原生探针直接执行 BF16 Tensor Core 指令和 FP32 乘加指令，并按执行单元记录覆盖 |
| `aritheia soak` | 在给定时间内不断生成新的随机精确矩阵乘：边界形状、三类数据、INT8、FP8 和 FP4 路径、峰值吞吐 |
| `aritheia ops` | 答案唯一确定的算子检查（矩阵乘、卷积、归约、scatter 与 gather、切片、top-k、类型转换、整数运算等），按规则系统扫描形状，支持 PyTorch、JAX 和 MLX；`matmul_coverage` 检查 K 维的每一项是否都参与求和 |
| `aritheia ops --suite rounding` | 除法、开方、exp、log、sin、cos、tanh、erf、softmax 及复合运算，对照精确答案或推导出的误差界 |
| `aritheia ops --suite linalg` | 线性方程组、LU、Cholesky、QR、特征值、SVD 与 FFT，FP32 和 FP64 都查 |
| `aritheia consistency` | 同型号加速器在没有精确答案的算子上互相比对；这是一致性的证据，不是正确性的证据 |
| `aritheia stack-check` | 在 CPU、Apple GPU 或 TPU 上运行精确矩阵探针，给出软件栈报告 |
| `aritheia replay`、`report`、`export` | 离线复核已保存的失败，在终端显示已保存的报告，写出白名单摘要 |
| `aritheia doctor`、`reference verify` | 检查安装情况（PyTorch、加速器、随包参考值）；校验随包精确参考值的完整性 |

**三层验证。** 每一项检查属于三层之一，每一层有自己的判定标准：

| 层 | 覆盖范围 | 判定方式 |
|---|---|---|
| 精确 | 矩阵乘、卷积、归约、数据搬移、类型转换和整数运算；输入经过构造，每个乘积和每个部分和都能精确表示 | 与唯一的精确答案逐位比对；零容差，不管设备按什么顺序求和 |
| 有界 | 除法、开方、初等函数、归一化、线性方程组、矩阵分解、FFT | 对照由该格式的算术推导出的误差界；不使用经验容差 |
| 一致性 | 数学恒等式、重复运行、同型号加速器互相比对 | 必须成立的关系，以及设备之间是否一致 |

精确层运行之前，Aritheia 先实测每条精度路径的乘法和累加器实际保留多少有效位，再按这个位宽生成测试数据。同一套零容差比对因此能用在 Tensor Core 路径、8 位路径和 TPU 上。

平台：NVIDIA GPU 做硬件检查，并按执行单元定位故障。Apple silicon（PyTorch 与 MLX）和 Google TPU（JAX，以及 PyTorch 的 TPU 后端）给出软件栈报告。其他有可用 PyTorch 后端的加速器可以运行通用检查；AMD GPU 和 Intel Gaudi 没有测试过。可选后端用 `pip install "aritheia[jax]"` 或 `pip install "aritheia[mlx]"` 安装。

## 接入自己的算子

一个 Python 文件，即可走完与内置算子相同的扫描、归因、收缩与离线回放，PyTorch 能识别的设备均可运行。

```python
# my_ops.py
import aritheia
from aritheia.operators import Operator, Axes, Case
import my_kernels                      # 要检查的 kernel，例如你移植或优化过的矩阵乘

def make(p, rng):                      # 输入取 ±1，答案是唯一的精确整数
    a = rng.choice([-1, 1], (p["m"], p["k"]))
    b = rng.choice([-1, 1], (p["k"], p["n"]))
    return Case((a.astype("float32"), b.astype("float32")), (a @ b,))

aritheia.register_operator(Operator(
    name="my_gemm", make=make, torch=lambda p, ctx: my_kernels.gemm,
    shapes=Axes(numeric={"m": (1, 4096), "k": (1, 128), "n": (1, 4096)}),   # 最多 128 项：在 fp32、bf16、fp16 下都精确
    dtypes=("fp32", "bf16", "fp16")))
```

```bash
aritheia ops --plugin my_ops.py --device cuda:0
```

出错后自动收缩到最小失败形状，并把触发条件归纳成一条可读规则；离线回放时加载同一个插件：`aritheia replay --plugin my_ops.py <失败目录>`。`examples/` 里有可运行的示例。

### 算子模板

仓库的 [`plug-in`](https://github.com/INTOSYN/aritheia/tree/main/plug-in) 目录提供现成的模板：滑窗 Attention、分页 KV Cache 读取、MoE 分组 GEMM 和 INT4 反量化，另有一个脚本，先验证候选实现的正确性，再评估其性能。从 GitHub 只获取这个目录并运行：

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/INTOSYN/aritheia
cd aritheia && git sparse-checkout set plug-in && cd plug-in
aritheia ops --plugin ./llm_plugin.py --ops user --device cuda:0
```

把 `llm_kernels.py` 里的函数换成自己的实现，参考结果保持不变。详见 [plug-in/README.zh-CN.md](https://github.com/INTOSYN/aritheia/blob/main/plug-in/README.zh-CN.md) 和 https://www.aritheia.com/plug-in/。

## 实测结果

本节的数字都来自我们自己的实测和我们的 BioAgent-DF 论文。

**硬件故障。** 在一块已知有故障的 RTX series GPU（compute capability 8.6）上，quick profile 的 exit code 是 1：soak 801 轮中 190 轮出错，57 个精确探针不符，原生 BF16 探针报异常，全部归为硬件。FP32 和 FP64 一直正确，BF16、FP16、TF32 和 INT8 算错。错误发生在计算单元而非显存，所以 ECC 不会报错；原生探针把故障定位到具体的执行单元。同一台服务器、同一套软件上的正常 GPU 跑了 1,047 轮，没有失败。

BioAgent-DF 论文（arXiv:2611.01527）附录 A 记录了两类这样的故障：Case 1（尺寸依赖型）的大整数调用 8 次中 5 次出错，小尺寸调用全部正确；Case 2（触发范围扩展型）在受测的三种形状上各 8 次调用全部出错。常规指标看不出异常，下游结果却变了：在药物筛选任务里，Case 2 的 8 个故障来源中有 6 个改变了入围名单和检测安排。

**软件库的缺陷，不是 GPU 坏了。** 2026-11-28 直接运行 `pip3 install torch`，装到的是 PyTorch 2.15.0，它自带的 cuBLAS 13.4.1.3 有一个已公开的缺陷：半精度矩阵乘在特定长度下漏算 K 维末尾几项（NVIDIA CUB-6580689）。quick profile 在每块 GPU 上都报出了它，并把查出的算错矩阵乘全部归因到这一缺陷：

| GPU | 报出缺陷的用时 | 算错的矩阵乘，全部归因 | exit code |
|---|---|---|---|
| B300 | 173 秒 | 10/10 | 3 |
| B200 | 143 秒 | 8/8 | 3 |
| H200 | 154 秒 | 18/18 | 3 |

只把 cuBLAS 升级（`pip install --no-deps nvidia-cublas==13.4.3.11`）之后，同一块 H200 上同一 profile 的 exit code 变为 0。

**峰值吞吐**，由同一次运行测得（单位 TFLOP/s）：

| 路径 | H200 141 GB（700 W） | B300 288 GB（1,100 W） | RTX series 96 GB，compute capability 12.0（600 W） | A100 80 GB（400 W） |
|---|---|---|---|---|
| FP32 | 53.5 | 69.5 | 78.5 | 19.1 |
| TF32 | 404 | 899 | 196 | 142 |
| BF16 | 778 | 1,780 | 439 | 288 |
| FP16 | 749 | 1,700 | 429 | 285 |
| FP64 | 62.4 | 1.1 | 1.6 | 19.3 |
| FP8 E4M3 | 1,430 | 3,420 | 839 | 不支持 |
| FP8 E4M3，快速累加 | 1,540 | 3,430 | 836 | 不支持 |
| FP4 E2M1 | 不支持 | 8,040 | 1,490 | 不支持 |

吞吐按 n×n×n 矩阵乘计算，经 PyTorch 2.15.0，乘法和加法各计一次运算。H200 的 FP64 走 Tensor Core。

已测试的硬件：NVIDIA B300、B200、H200、A100、L4、Tesla T10 和 RTX series；Google TPU；Apple silicon。

## 在 AI Infra 中查出的问题

从硬件到数学库、编译器和框架，这些问题都由同一套检查检出。软件问题里，厂商已经知道的，我们没有重复提交；厂商还不知道的，先提交给上游，再公开细节；涉及安全的只走厂商的安全渠道。

| 问题 | 平台 | 状态 |
|---|---|---|
| 硬件层面的静默数值错误，分为 Case 1 尺寸依赖型和 Case 2 触发范围扩展型：BF16、FP16、TF32 和 INT8 路径算错，FP32 和 FP64 正确。错误发生在计算单元而非显存，ECC 不会报错；可定位到具体的执行单元 | NVIDIA RTX series | 硬件故障，屏蔽故障执行单元即可修复（内测）；两类故障见 BioAgent-DF 论文附录 A（[arXiv:2611.01527](https://arxiv.org/abs/2611.01527)） |
| 半精度矩阵乘漏算 K 维末尾几项 | NVIDIA cuBLAS | 厂商已知（CUB-6580689）；cuBLAS 13.1.2、13.4.3、13.6.3 已修复 |
| `exp` 和 `sigmoid` 精度下降，最大误差 63.52 个最小单位 | Apple MLX | 我们的修复已合并（[ml-explore/mlx#4987](https://github.com/ml-explore/mlx/pull/4987)） |
| float64 卷积实际按 float32 计算，返回的仍是 float64 数组 | Apple MLX | 已提交，已标记为 bug（[ml-explore/mlx#4988](https://github.com/ml-explore/mlx/issues/4988)） |
| 复数 `tan` 和 `tanh` 在参数较大时返回 0 或 NaN | Google TPU | 厂商已知（[arXiv:2611.00624](https://arxiv.org/abs/2611.00624)） |
| float64 矩阵乘丢掉点积里的小项；卷积、complex128 矩阵乘和线性求解同样受影响 | Google TPU | 已提交，并附经真机验证的修复方案（[openxla/xla#54232](https://github.com/openxla/xla/issues/54232)） |
| 标为 float64 的数组实际是一对 float32：有效位约 49 位，指数范围与 float32 相同（上限 3.4×10³⁸） | Google TPU | 已提交，并附修复方案（[jax-ml/jax#43000](https://github.com/jax-ml/jax/issues/43000)） |
| 大矩阵乘默认降低精度：FP32 按 BF16 操作数相乘（有效位数 8 位），16 位的有效位数也只有 8 位。小矩阵不受影响，因此小规模测试看不出来 | Google TPU | 平台默认设置，不是缺陷；JAX 中设为 `precision="highest"` 可恢复完整精度，PyTorch 只提供 FP32 的开关 |
| 一次较长的矩阵乘之后，下一次矩阵乘多算一项 | Apple GPU 上的 PyTorch | 厂商已知（[PyTorch #195163](https://github.com/pytorch/pytorch/issues/195163)） |

### 路线与合作

内测中：硬件级修复，定位到出故障的执行单元（SM）后把它屏蔽掉，让卡恢复给出正确结果；针对新一代指令集的指令级探针。持续更新中：Aritheia 可靠性数据库，公开记录在哪种加速器和软件栈组合上查出过什么。研究与开发中：AI Infra 计算完整性认证，服务端下发随机算题，远程验证加速器与软件栈的计算正确性；与 BioAgent-DF 一脉相承的运行中校验，以及面向集群训练、高精度科学计算与全自动湿实验室的无人值守持续探测、自动修复与保真。这些都不在本版本中。机房整批验收或集群持续监测方面的合作，请[开 issue](https://github.com/INTOSYN/aritheia/issues) 联系，或发邮件到 levi@aritheia.com。

### 参与贡献

Aritheia 看的是 AI 任务所依赖的整个栈：加速器、驱动与运行时、厂商数学库、编译器、框架和精度设置。任何一层的结果，对使用同样组合的人都有用。

- **报告一次结果。** 运行结束后，`aritheia export <文件夹>` 会写出一份白名单摘要：加速器型号、软件版本、各 class 的计数。把它附在[新 issue](https://github.com/INTOSYN/aritheia/issues/new/choose) 里即可。在一个还没人报告过的组合上跑出干净结果，和报出一个失败同样有用。
- **报告软件库、编译器或框架的缺陷。** 附上最小失败形状和 Aritheia 给出的触发规则；运行目录可以离线回放。
- **贡献一项检查。** 用 `--plugin` 写的算子检查可以作为示例提交。
- **提问和交流。** 报告怎么读、某个软件栈组合的情况，以及对新检查或新功能的建议，欢迎到 [Discussions](https://github.com/INTOSYN/aritheia/discussions) 讨论。

### 获取帮助

运行以 exit code 1 或 2 结束、需要帮助时，把输出文件夹打包，在 https://github.com/INTOSYN/aritheia/issues 开 issue；不方便公开的可以发到 levi@aritheia.com。`aritheia report <文件夹>` 在终端显示已保存的报告，`aritheia export <文件夹>` 把白名单摘要写到本地 JSON 文件。

## 网络与数据

**本版本不收集任何数据。** 运行时不建立任何网络连接，也不上传任何内容。Aritheia 自身的安全问题，请通过 GitHub 的私密漏洞报告提交。

## 开源与许可证

上面列出的每一项检查、三个后端、两个原生探针及其 CUDA 源码都以 [Apache-2.0](https://github.com/INTOSYN/aritheia/blob/main/LICENSE) 开源。内测中的部分和服务端没有公开，开源的检查不依赖它们。

发行包、命令和模块入口都叫 `aritheia`。可从 PyPI 安装（`pip install aritheia`），也可从本仓库安装。

## 引用

Aritheia 源自 BioAgent-DF 背后的研究。在研究中使用时，请引用：

```text
Xingyu Yi, Xinya Zhang, Yunshen Zhou, Haoyu Bao.
From Tool State to Scientific Action: Auditing Decision Provenance in Biomedical Research Agents.
arXiv:2611.01527, 2026.
```

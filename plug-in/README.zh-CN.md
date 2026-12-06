[English](README.md) | **简体中文**

# Aritheia 算子验证模板库

自定义算子的精确验证与性能评估。适用于训练与推理中的算子、科学计算 kernel、正在做性能优化的实现，以及自动化算子优化流程中的候选实现；验证基于独立计算的精确参考结果。库内附带四个 LLM 算子模板（Attention、KV Cache、MoE、INT4 反量化），可直接作为起点。算子实现通过 [Aritheia](https://github.com/INTOSYN/aritheia) 的开放插件 API（`aritheia.operator.v1`）接入，无需修改 Aritheia，注册入口只需一个 Python 文件。未通过验证的用例自动收缩到最小失败形状并保存，可离线回放；通过验证的候选实现可继续做性能评估。

[打开模板库网页](https://www.aritheia.com/plug-in/)。

## 快速开始

```bash
pip install aritheia
git clone --depth 1 --filter=blob:none --sparse https://github.com/INTOSYN/aritheia
cd aritheia && git sparse-checkout set plug-in && cd plug-in
python -m aritheia ops --device cuda:0 --plugin ./llm_plugin.py --ops user --level quick --seed 7
```

`--device` 可取 `cuda:N`、`mps` 或 `cpu`。只运行一个模板时，将 `--ops user` 换成对应的算子名。

报告的 `result.user_ops` 按算子列出验证结果、用例计数和失败信息（含最小失败形状）。失败用例保存在运行目录的 `pass-main/failures/` 下，回放时需加载插件：

```bash
python -m aritheia replay --plugin ./llm_plugin.py <失败目录>
```

## 适用场景

| 场景 | 模板 | 用途 |
| --- | --- | --- |
| [集群训练](https://www.aritheia.com/plug-in/#uses) | 滑窗 Attention、MoE 分组 GEMM | 作业启动前，在所分配的 GPU 上验证前向算子 |
| [推理服务](https://www.aritheia.com/plug-in/#uses) | 滑窗 Attention、分页 KV 读取、MoE 分组 GEMM、INT4 反量化 | 接入推理服务（如 vLLM）的算子实现做验证，升级后用于回归测试 |
| [科学计算](https://www.aritheia.com/plug-in/#uses) | 自定义模板（参见仓库 `examples` 目录） | 数值 kernel 按实际使用的精度验证，数据类型可扩展到 FP64；涉及舍入的运算按推导出的误差界判定 |
| [性能优化](https://www.aritheia.com/plug-in/#uses) | INT4 Oracle（`int4_oracle.py`） | 候选实现通过正确性验证后，在同一 GPU 上与基线对比性能 |
| [自动化算子优化](https://www.aritheia.com/plug-in/#rsi) | INT4 Oracle（`int4_oracle.py`） | 为算子生成器提供自动化评估：未通过时返回失败形状，通过后给出性能 reward |

梯度范数、梯度裁剪和反向传播缩放自洽检查已内置于 Aritheia（`rb_training`、`rc_self_consistency`）：

```bash
python -m aritheia ops --device cuda:0 --suite rounding --ops rb_training,rc_self_consistency --level quick
```

调度器（Slurm、Kubernetes）集成与集合通信检查正在开发中。

## 四个内置模板：LLM 算子

每个模板构造的输入都具有可精确表示的参考结果，结果不受加法顺序影响。参考结果在主机上独立计算，不依赖被测实现。

默认数据类型为 FP32 和 FP16，可配置：在 `llm_probes.py` 的 `dtypes` 中加入 BF16、FP64 等受支持的类型，同一批形状会在每种类型上各运行一次；无法精确表示参考结果的类型自动标记为不适用。

每个模板有两档数值。小数值在 FP16 下同样精确，同一批用例也验证 FP16 路径。宽数值需要 15 到 23 位有效位，FP32 实现内部若改用 FP16 或 BF16 计算，将无法通过验证。

| 算子名 | 被测路径 | 精确参考结果 |
| --- | --- | --- |
| `llm_window_sdpa` | 因果窗口宽度为 2 的 scaled dot-product attention，序列长度 1 到 65 | Query 置零后，掩码允许访问的位置注意力分数相等：首行输出与第一个 value 向量一致，其余各行精确等于相邻两个整数向量的均值。单侧权重用例中，同一行的两个分数相差超过 2,800，权重精确为 1 和 0，每行等于前一个或当前的 value 向量。覆盖掩码方向、权重落在哪个位置，以及序列首尾。 |
| `llm_paged_kv_tail` | 经物理页表读取末尾若干行 KV，页大小 4、8、16 | 逻辑序列分散写入乱序的物理页，空槽填入哨兵值。参考结果直接取自逻辑序列，覆盖整页、跨页和未填满的末页。 |
| `llm_moe_grouped_gemm` | 按专家分组执行矩阵乘，再按 token 顺序写回 | 主机上逐 token 计算整数点积，包含重复路由和未分配 token 的专家。输入取 ±1，归约长度不超过 65，任意累加顺序下部分和均精确。 |
| `llm_int4_dequant` | 每字节打包两个有符号 INT4，按行、按组缩放 | 由**打包前**的有符号整数直接计算。覆盖符号位、低半字节优先、奇数宽度、跨组边界和尾部填充；缩放系数为 2 的整数次幂。 |

## 候选实现的评估：INT4 Oracle

INT4 Oracle（`int4_oracle.py`）在自动化算子优化流程中负责评估：生成器提交候选实现后，先执行正确性验证，未通过的直接返回失败信息；通过的再进入性能评估，并将结果与 reward 反馈给生成器。

```bash
python int4_oracle.py --device cpu --verify-only --candidate eager
python int4_oracle.py --device cpu --verify-only --candidate drop-tail
python int4_oracle.py --device cuda --candidate compiled --rows 16384 --repeats 30
```

- 第一条：候选实现通过验证（exit code 0）；`--verify-only` 只做验证，不做性能评估。
- 第二条：候选实现在奇数宽度下未计算末列，未通过验证：exit code 1，返回失败形状和 seed，`reward` 为 `null`。
- 第三条：通过验证后，在同一 GPU 上与 eager 基线对比性能。需要带 CUDA Inductor 和 Triton 的 PyTorch。

**正确性验证。** 两个 seed，各验证 10 个小的边界形状和 3 个用于计时的形状，共 26 个用例，逐元素比对。任一用例失败或运行出错，均不计 reward。

**计时。** 输入预先驻留显存，每个形状先预热，再用 CUDA Event 对基线与候选交替计时，计时范围为整个反量化调用。报告给出各形状的中位数和 P95（微秒）、各形状的加速比及其中的最小值。

**reward。** 汇总加速比：宽度 4095、4096、4097 三个形状上，基线中位数之和除以候选中位数之和，各形状调用次数相同。大于 1 表示快于基线。

**exit code。** 0 表示完成，1 表示未通过正确性验证，2 表示运行或配置错误。

在 RTX series GPU（compute capability 8.6）、PyTorch 2.13.0 上的实测：四个模板的 115 个适用用例全部通过（11 个宽数值用例不适用于 FP16）；自带反例在形状 `[3, 1, 8]`、seed 17 处未通过验证；`torch.compile` 候选在大规模输入下 26 个用例全部通过。五次独立运行中，reward（汇总加速比）的最大值与最小值相差不到 1%；单次调用延迟的范围见下表：

| 权重规模（行 × 宽） | 基线单次调用（中位数） | 候选单次调用（中位数） | 5 次运行的 reward |
| --- | --- | --- | --- |
| 16,384 × 4,096 | 3.05 到 3.12 毫秒 | 0.84 到 0.91 毫秒 | 3.46 到 3.48 |
| 65,536 × 4,096 | 12.26 到 12.55 毫秒 | 2.95 到 3.24 毫秒 | 3.97 到 3.98 |

评估自己的候选实现时，替换构造候选的工厂函数，保留整数参考实现。函数签名为 `(packed_uint8, scales_fp32, width, group) -> output_fp32`。候选实现以当前用户权限执行，请只加载可信代码。

## 接入自定义实现

`llm_probes.py` 定义测试输入与独立参考实现，`llm_kernels.py` 包含被测算子实现。替换实现，保留参考。若算子另有 Triton 或 CUDA 源文件，将其加入插件的 `kernel_files`，回放时可核对所运行的版本。

也可在 pytest 或进程内直接验证候选函数：

```python
from llm_probes import PROBES
from verify_llm import assert_probe_exact

int4 = next(op for op in PROBES if op.name == "llm_int4_dequant")
assert_probe_exact(int4, {"width": 33, "group": 8, "dtype": "fp32"},
                   candidate=lambda packed, scales: my_int4_kernel(packed, scales, 33, 8),
                   seed=17, device="cuda:0")
```

`assert_probe_exact` 将 NumPy 输入移至目标设备；输出形状或任一元素不一致时抛出 `AssertionError`，并报告算子名、形状、seed 和设备。候选函数负责将浮点输入转换为被测数据类型，页表、路由和打包字节保持整数类型。BF16 输出先无损转换为 FP32 再比对；无法精确表示该用例的数据类型会抛出 `NotApplicable`，与 `aritheia ops` 将此类用例标记为不适用的处理一致。

```bash
python -m pytest -q test_llm_probes.py test_int4_oracle.py
```

## 文件

| 文件 | 说明 |
| --- | --- |
| `llm_plugin.py` | 向 Aritheia 注册四个算子的入口 |
| `llm_probes.py` | 测试输入、形状范围和独立参考实现 |
| `llm_kernels.py` | 被测算子实现，替换为待验证的实现 |
| `verify_llm.py` | `assert_probe_exact`，用于 pytest 和进程内调用 |
| `int4_oracle.py` | INT4 候选实现的正确性验证、计时与 reward |

## 贡献模板

模板库将持续扩展，覆盖实际生产环境中的算子。标题按固定顺序带三个标签，便于检索和筛选：模块、所用平台（如 `[NVIDIA]`、`[Apple]`、`[TPU]`，按实际填写）和类型。与平台无关的内容可省略平台标签。

| 位置 | 用途 | 标题格式 |
| --- | --- | --- |
| [Pull request](https://github.com/INTOSYN/aritheia/pulls) | 向 `plug-in` 目录添加新模板 | `[plug-in] [NVIDIA] Add <算子名>` |
| [Discussions](https://github.com/INTOSYN/aritheia/discussions) | 提议新增算子 | `[plug-in] [TPU] [Proposal] …` |
| [Discussions](https://github.com/INTOSYN/aritheia/discussions) | 分享验证结果 | `[plug-in] [Apple] [Result] …` |
| [Issue](https://github.com/INTOSYN/aritheia/issues/new?template=plugin-bug.yml) | 实际问题：模板查出的计算错误、模板自身的缺陷，以及性能问题（如升级后的性能回退） | `[plug-in] [NVIDIA] [Bug] …` 或 `[plug-in] [NVIDIA] [Perf] …` |

一个模板由三部分组成：

- 用例生成器：参考结果可精确表示，且独立于被测实现计算。
- 被测实现：以函数形式提供，便于替换为其他实现。
- 单元测试：包含至少一个预期无法通过验证的实现。

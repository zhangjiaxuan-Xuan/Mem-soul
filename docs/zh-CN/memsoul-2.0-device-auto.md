# Mem-soul 2.0 E58：CPU/GPU 时间估算与自动设备选择

2026 年 12 月 25 日 · 基础工作 · CPU/GPU 计时 · 非算法实验

## 1　目的

在每次训练/验证开始前：

1. 估算 CPU 与 GPU 的总计算时间；
2. GPU 先做结构优化，再估算优化后的时间；
3. 选择更短者；
4. 实验完成后用真实 wall time 校准估算器，供后续实验读取。

**本轮只做计时与设备选择，不改变 E44 的算法或结果。**

## 2　实现

新增：

- `src/device_auto.py`：`CandidateEstimate`、`choose_candidate`、校准 JSON 读写；
- `experiments/exp58_device_decision.py`：代表性计时实验；
- `experiments/results/exp58_device_decision.json`：完整记录；
- `experiments/results/device_calibration.json`：校准因子。

估算公式：

```text
predicted_total =
    data_prep
  + first_epoch              # 包含初始化、compile/warm-up
  + (epochs - 1) * steady_epoch
  + validation_runs * validation_pass
```

选择规则：

- 先使用已有校准因子；没有校准时因子为 1.0；
- 对每个候选计算 `calibrated_estimate = raw_estimate * factor`；
- 选择最短者；
- 实际运行后保存 `actual_total / predicted_total` 作为新的因子。

## 3　代表性任务

使用 E44 standard Tiny Transformer：

- hidden-context switching task；
- 80 train episodes、20 validation episodes、horizon=40；
- 500 train epochs、5 validation passes；
- batch = 全 80 episodes（已向量化，无逐 episode/time Python 循环）；
- seed=0，CPU 24 threads；
- 数据准备、训练、验证全部计入时间；未使用 test 数据。

## 4　GPU 优化与候选

模型本身已经是 full-batch；本轮重点比较：

| 候选 | 结构/优化 |
|---|---|
| `cpu_default_threads` | CPU，24 threads，full-batch |
| `cuda_eager_fullbatch` | CUDA，eager，full-batch，数据一次性搬到 GPU |
| `cuda_compile_reduce_overhead` | `torch.compile(mode="reduce-overhead")`，full-batch |
| `cuda_compile_reduce_overhead_amp` | 上面 + `torch.autocast(bf16)` |

观察：

- `torch.compile` 的第一次/首次验证会触发编译和 CUDA Graph 建图；
- `reduce-overhead` 在短任务上有明显固定开销；
- AMP 没有稳定收益，且编译形态依赖形状；
- 因此 estimator 必须把 compile/warm-up 和 validation 单独计时，并用实际 wall time 校准。

## 5　结果（最终运行，seed0，CPU 24 threads）

| 候选 | 原始估计 (s) | 校准后估计 (s) | 实际 (s) |
|---|---:|---:|---:|
| CPU 24 threads | 3.628 | 3.776 | **2.271** |
| CUDA eager full-batch | 1.254 | 1.086 | **0.853** |
| **CUDA compile reduce-overhead** | 1.907 | **0.556** | **0.573** |
| CUDA compile reduce-overhead + AMP | 1.525 | 0.596 | 0.552 |

最终选择：**CUDA compile reduce-overhead**。

- 选中候选的校准后估计：0.556 s；实际：0.573 s；误差约 **3%**。
- CPU 实际 2.271 s；GPU compile 实际 0.573 s；GPU 约快 4×。
- GPU eager 实际 0.853 s；compile 仍更快。
- AMP 实际 0.552 s，略快于 compile，但差异在噪声范围内，且原始估计更差；本轮未选。
- 原始未校准估计会选 **CUDA eager**；使用之前校准因子后会选 **CUDA compile**。这说明校准是必要的，也说明当前单次/单任务因子的稳定性有限。

## 6　校准

首次运行后的校准因子见
`experiments/results/device_calibration.json`。后续运行会自动读取它。

校准发现：

- CPU 和 GPU eager 的原始估计在这个短任务上存在 27–60% 误差；
- `torch.compile` 的 raw 估计高估明显，因为 probe 包含编译开销，而实际运行能复用部分编译结果；校准因子约 0.1–0.4；
- 因子在不同运行之间会波动（CPU 约 0.60–1.04；compile 约 0.12–0.30），说明：
  - 需要多次 probe 取中位数；
  - compile 缓存/CPU 频率/后台负载是重要误差源；
  - 当前校准只对同类任务有参考意义，不能直接外推到真实大模型。

## 7　结论与限制

1. **在这项小任务上 GPU 更快；CPU 不是自动最优。** 原假设“小模型 CPU 更快”没有在本设置成立。
2. **GPU 优化需要真实测量：** `torch.compile(reduce-overhead)` 在编译/验证形态上有固定开销；不能把“GPU 可跑”当作“GPU 更快”。
3. **自动选择流程可工作：** 未校准先选 GPU eager；读取校准后选 GPU compile；实际误差约 3%。
4. **限制：**
   - 只测了 E44 这一个任务、一个 seed；未测 activation-router 的逐 episode 循环（E43/E45/E48）；
   - compile 缓存与验证形状会显著影响时间；
   - CPU 线程/频率、后台负载未完全控制；
   - 不能把当前因子直接用于真实大模型；真实数据前需要重新测量。
5. **下一步：**
   - 对 activation router 的逐 episode 循环做真正的批量化/向量化并计时；
   - 多任务、多 seed 校准；
   - 将 `device_auto` 接入常用训练脚本；
   - 真实数据阶段再按 GPU 显存/吞吐重新选择。

## 8　文件

- 估算器：`src/device_auto.py`
- 实验：`experiments/exp58_device_decision.py`
- 结果：`experiments/results/exp58_device_decision.json`
- 校准：`experiments/results/device_calibration.json`
- 相关：[E44](memsoul-2.0-experiment-44-transformer-ladder.md)、[环境](memsoul-2.0-environment.md)

## 9　与 E59 的实际集成状态（2026-12-25 10:52）

用户指出训练很慢后做了实际检查：

- **E58 的自动设备选择没有在 E59 中生效。** E59 仍硬编码
  `device = torch.device("cpu")`；E58 只 benchmark 了 E44 full-batch Transformer，
  并没有改造成通用训练入口。
- E59 的 5-seed 并行运行阶段时间（每 seed，4 threads）：
  - base Transformer：约 **27 s**；
  - activation EM/router：约 **334 s**；
  - evaluation/probe：约 **5 s**。
  因此主要慢点是逐 episode 的 EM/router Python 循环，而不是 base Transformer。
  即使把 base T 移到 GPU，也无法解决主要瓶颈。
- 已新增 [`src/parallel_seeds.py`](../memsoul-2.0/src/parallel_seeds.py) 并行运行器：
  5 个 seed 各 4 threads 并行，总 wall time 约 13 min（串行估计约 28.5 min）。
- 下一步需要先批量/向量化 EM/router，再把 `device_auto` 接入实际训练入口；
  当前不能把 E58 当作“已生效的全流程自动选择”。

## 10　向量化与 GPU 快速路径（E61）

E61 已把 activation 的逐 episode 循环替换为批量实现（见
[E61](memsoul-2.0-experiment-61-fast.md)）：

- 5 seeds GPU 并行 wall time：**7.39 s**；
- 单 seed stage：base T 约 1.37 s（GPU，单任务）、EM 约 0.36 s、router 约 0.12 s；
- 单 seed CPU vs GPU 组件基准：base T 10.1 s vs 1.12 s；router 1.22 s vs 0.23 s；
  HMM-EM 0.21 s vs 0.31 s（EM 很小，CPU 也可）；
- 当前 E61 用 `--device auto` 在 CUDA 可用时选择 GPU；
  **还不是 E58 的 calibrated cost-model 全流程**。
- 下一步：把 `fast_activation` 和 `device_auto` 合并成默认入口；
  不再逐 seed 启动慢循环，不再对每个超参数重复手写循环。

# Mem-soul 2.0 E61：向量化 activation + GPU 快速归因

2026 年 12 月 25 日 · 5 seeds · GPU · 速度工具

## 1　目的

E59/E60 的 activation EM/router 是逐 episode/time 的 Python 循环，每 seed 约 328 s；
GPU 自动选择尚未接入，训练很慢。本轮先做工具优化：

- HMM-EM、causal filter、GRU router、eta residual evaluation 全部批量化；
- 使用 `torch.nn.GRU` 对整段序列计算 gates；
- 支持 GPU；
- 验证快速实现的结果与 E59/E60 一致，并测量速度。

## 2　实现

新增/修改：

- [`src/fast_activation.py`](../../memsoul-2.0/src/fast_activation.py)：
  - `fit_hmm_em_fast`：对全部 episodes/time 做前向-后向和加权 ridge；
  - `hmm_filter_targets_fast`：批量 causal filter targets；
  - `GRURouterFast` / `train_router_fast`：整段 `nn.GRU`；
  - `eval_residuals_fast`：向量化 T-only / T+shared / T+local / local-only。
- [`experiments/exp61_fast_attribution.py`](../../memsoul-2.0/experiments/exp61_fast_attribution.py)：
  用 E59/E60 的 phase 设定验证快速实现；
- 并行 seed：`src/parallel_seeds.py`。

## 3　速度

### 5 seeds 并行（GPU，4 threads/seed）

| 指标 | E60 慢路径（每 seed 阶段） | E61 快速路径（每 seed 平均） |
|---|---:|---:|
| base Transformer | 26.9 s | 4.27 s（5 个 GPU 任务并发） |
| activation EM+router | 328 s | 0.57 s（EM 0.43 + router 0.14） |
| eta 评估 | 345 s | 0.02 s |
| 5 seeds 总 wall | —（慢路径约 13 min 以上） | **7.39 s** |

单 seed GPU 快速路径的基准（同一数据、同一 base T）：
base 训练约 1.37 s，EM 约 0.36 s，router 约 0.12 s，eval 约 0.02 s。

单 seed CPU vs GPU（E61 组件基准）：

| 阶段 | CPU | GPU |
|---|---:|---:|
| base Transformer 500 epochs | 10.1 s | 1.12 s |
| HMM-EM | 0.21 s | 0.31 s |
| GRU router 100 epochs | 1.22 s | 0.23 s |
| residual eval | 0.02 s | 0.03 s |

结论：**base T 和 router 明显适合 GPU；EM 很小，CPU 也够快；整体 GPU 更快。**

## 4　准确性验证（5 seeds）

| 模型 | clean | drift_mode0 | drift_other | return_mode0 | return_other |
|---|---:|---:|---:|---:|---:|
| T_only | 0.02634 | 0.04128 | 0.02431 | 0.02581 | 0.02431 |
| T_shared | 0.02202 | 0.03139 | 0.01826 | 0.01845 | 0.01733 |
| T_local | 0.02239 | 0.03168 | 0.01696 | 0.01532 | 0.01408 |
| local_only | 0.03205 | 0.03106 | 0.03061 | 0.01726 | 0.03035 |

- base T clean test 0.03349；mode probe 0.9968；
- 与 E60 slow path 的 eta=0.1 结果接近（例如 T_shared clean phase 0.02207→0.02202；
  T_local clean phase 0.02251→0.02239）；
- 因此快速实现可以作为后续默认 entry，但最后的数值结论仍应以 validation 选择的 eta 为准。

## 5　当前结论

1. **速度瓶颈已定位并大幅消除：** activation 的逐 episode 循环被批量向量化；
   5 seeds GPU 并行 wall 从分钟级降到 **7.39 s**。
2. **GPU 现在确实被用于 base Transformer 和 router。** E61 `--device auto` 选择 CUDA。
3. **E58 的完整 calibrated 自动选择仍未整体接入**；当前是“向量化快速路径 + GPU 可用时使用 GPU”，
   不是通用的 cost-model 选择。下一步应把 `device_auto` 接入 fast pipeline。
4. **精度与 E60 接近**；快速路径可以用于后续实验，不应改变结论。
5. **仍需：** 用 validation 选 eta、更强 forgetting 任务、TTT 多 lr、把 fast pipeline 接入 E59/E60 脚本。

## 6　文件

- 向量化实现：`src/fast_activation.py`
- 实验：`experiments/exp61_fast_attribution.py`
- 结果：`experiments/results/exp61_fast_seed*.json`
- 相关：[E60](memsoul-2.0-experiment-60-attribution-ext.md)、[E59](memsoul-2.0-experiment-59-attribution.md)、[E58](memsoul-2.0-device-auto.md)

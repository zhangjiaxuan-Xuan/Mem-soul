# Mem-soul 2.0 E73：4 latent modes 的泛化测试

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E59–E72 主要使用 3 个 latent modes。为了防止结果只适用于 K=3，本轮在：

- 4 latent modes；
- 全部 mode 漂移；
- 30-episode stream；

上重复 hidden-state self-supervised gate + per-mode residual 测试。

## 2　设置

- K=4，hidden context，horizon=120；
- 训练 80 clean episodes；测试 10 clean → 10 所有 mode drift → 10 clean；
- base T 冻结；
- gate 用 base T hidden state，通过 EM experts 的 mixture MSE 自监督训练；
- per-mode residual eta=0.2；
- 对照 T_only 和 full TTT lr=1e-4 / 1e-3；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02514 | 0.03404 | 0.02483 |
| **T_local_selfsup** | **0.00725** | **0.00938** | **0.00884** |
| TTT lr=1e-4 | 0.01490 | 0.01542 | 0.01395 |
| TTT lr=1e-3 | 0.04536 | 0.02157 | 0.02475 |

Self-supervised gate accuracy：**0.9221**（5 seeds；范围约 0.742–1.000）。

## 4　发现

1. **4 modes 下 T_local 仍明显优于 T_only 和 TTT。**
   clean 0.00725、drift 0.00938、return 0.00884。
2. **TTT lr=1e-3 仍出现明显退化。** clean 0.04536、return 0.02475；高可塑性仍会遗忘。
3. **gate 精度在 K=4 下下降但仍可用。**
   平均 accuracy 0.9221，部分 seed 只有 0.742；4 类 mode 的可辨识性更难。
4. **“稳定 base T + local residual”在不同 mode 数下仍成立。**
   但 gate 质量随 K 增大下降，提示需要更强的无标签 gate/可辨识性机制。
5. **限制：** 只有 4 modes、一个 stream 任务；gate 仍靠 EM experts；eta 固定。

## 5　下一步

- K=4 的 gate 改进/多重启/EM warm-up；
- 更多 context 切换、非线性动力学；
- 继续做 validation 和预算匹配；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp73_four_modes.py`
- 结果：`experiments/results/exp73_four_modes_seed*.json`
- 相关：[E70](memsoul-2.0-experiment-70-selfsup-gate.md)、[E65](memsoul-2.0-experiment-65-continual.md)、[E63](memsoul-2.0-experiment-63-ttt-lr.md)

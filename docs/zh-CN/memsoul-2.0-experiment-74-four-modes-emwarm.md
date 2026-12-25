# Mem-soul 2.0 E74：K=4 的 EM warm-up + joint 微调

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E73 中，K=4 的 self-supervised hidden gate accuracy 只有 0.9221，部分 seed 0.742。
E72 在 K=3 下显示 EM warm-up + joint 微调有效。本轮在 K=4 下重复。

## 2　设置

- E73 的 K=4 hidden-context stream：10 clean → 10 所有 mode drift → 10 clean；
- base T 冻结；gate 输入 base T hidden；
- `T_local_selfsup`：EM experts + self-supervised gate（E73 baseline）；
- `T_local_EMwarm`：EM experts/gate warm-up 后，joint MSE 微调 100 epochs；
- eta=0.2；5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02514 | 0.03404 | 0.02483 |
| T_local_selfsup | 0.00725 | 0.00938 | 0.00884 |
| **T_local_EMwarm** | **0.00617** | **0.00805** | **0.00806** |

Gate accuracy：

- self-supervised：0.9221；
- EM warm-up + joint：**0.9829**。

## 4　发现

1. **K=4 下 EM warm-up 仍有效。**
   gate accuracy 从 0.9221 提升到 0.9829；
   residual 的 clean/drift/return 都改善。
2. **K=4 比 K=3 更难，但 warm-up 后接近高精度。**
   E72 K=3 EMwarm accuracy 0.998；K=4 为 0.9829。
3. **self-supervised gate 在 K=4 下不稳定（seed 范围约 0.742–1.0）；EM warm-up 稳定了它。**
4. **当前默认仍是：EM warm-up + joint 微调 gate/expert，再配 per-mode residual。**
5. **限制：** 只有一种 K=4 任务；warm-up length/lr 未调；eta=0.2。

## 5　下一步

- K=4 的 warm-up 超参数 validation；
- 尝试非线性动力学；
- 推广到更多任务/更少手工先验；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp74_four_modes_emwarm.py`
- 结果：`experiments/results/exp74_four_modes_emwarm_seed*.json`
- 相关：[E73](memsoul-2.0-experiment-73-four-modes.md)、[E72](memsoul-2.0-experiment-72-gate-stability.md)

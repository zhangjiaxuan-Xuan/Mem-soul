# Mem-soul 2.0 E42：无标签 EM 专家分化

2026 年 12 月 24 日 · 基础工作优先 · 5 seeds

## 1　目的

针对 E35–E37 的核心失败（随机初始化时 experts 不分化；普通 joint 训练依赖标签/warmup），尝试**无标签 EM/交替训练**：

- E-step：按各 expert 的预测误差给每个 transition 软分配；
- M-step：按分配权重拟合各 expert（weighted ridge）；
- 之后训练 raw-input recurrent router；
- 不适用 mode 标签；只在评估时用真实 mode 检查 context accuracy。

## 2　设置

- 连续切换线性动力学，3 modes，无 cue，真实 mode 每 5 步切换；train/test=80/40 episodes，horizon=40，noise=0.05；5 seeds。
- EM：20 iterations；责任 \(r=\text{softmax}(-\gamma e)\)；γ=200；
- Experts：2×5 线性矩阵，随机初始化，weighted ridge；
- Router：raw φ + hidden state，H=16，100 epochs；
- 指标：all MSE、context acc、oracle gate（用真实测试 mode + EM experts）。

## 3　结果（5 seeds）

| 模型 | all MSE | context acc |
|---|---:|---:|
| oracle gate（EM experts + 真实 mode） | 0.1562 | — |
| raw router（EM experts） | 0.0445 | 0.264 |
| no memory | 0.0673 | — |
| shared W | 0.0648 | — |

专家单独 MSE 平均约 0.1187。

seed0 的 γ 对比：

| γ | router MSE | router context acc |
|---:|---:|---:|
| 10 | 0.0648 | 0.004 |
| 50 | 0.0388 | 0.013 |
| 200 | 0.0376 | 0.008 |

## 4　发现

1. **EM 没有恢复真实 mode。** oracle gate（真实 mode）MSE 0.1562，远差于 supervised expert 的 ~0.0317；context accuracy 只有 0.264。
2. **但 EM 确实产生了某种潜在分工。** raw router 0.0445 明显优于 shared 0.0648、no-memory 0.0673；说明 experts 不是全部退化为同一个平均器，router 找到了一种潜在划分。
3. **潜在划分不等于真实 mode 划分。** 低 context acc + 较低 router MSE 表明：EM 可能把真实 mode 进一步拆成 state/phase 子簇，router 用这些子簇做混合预测；这能预测，但不能“识别真实 context”。
4. **γ 影响分化。** γ 越高，router MSE 越低（seed0 0.0648→0.0376），但 context acc 仍低；高 γ 更像 hard EM。
5. **结论：** EM 缓解了“所有 experts 平均化”的一部分问题，但没有解决真实 hidden context 的可辨识性；还需要结构/可辨识性机制或监督/课程。
6. **边界：** 线性 2D、单 seed 的 γ 对比、5 seeds γ=200；未测试其他 EM 变体、连续时间/多步、真实数据。

## 5　下一步

- 尝试 **hard EM / k-means 式**、多次重启、专家再初始化；
- 在 E-step 注入时间连续先验（HMM/segment），而不是逐 transition 独立分配；
- 用不同参数化（共享 base + 专家低秩、正交/稀疏约束）提升可辨识性；
- 与 E34/E37 的 supervised/curriculum 对比，区分“预测能力”和“mode 识别”；
- 真实数据继续暂缓，等基础工作完成后再恢复。

## 6　文件

- 实验：`experiments/exp42_em_experts.py`
- 结果：`experiments/results/exp42_em_g200_seed*.json`
- 相关：[E35](memsoul-2.0-experiment-35-joint-experts.md)、[E36](memsoul-2.0-experiment-36-joint-aux.md)、[E37](memsoul-2.0-experiment-37-curriculum.md)

# Mem-soul 2.0 E43：带时间先验的 HMM-EM

2026 年 12 月 24 日 · 基础工作优先 · 5 seeds

## 1　目的

E42 的 EM 对每个 transition 独立分配，导致专家形成“潜在子簇”而不是真实 mode。本轮在 E-step 加入时间连续先验（sticky HMM），看能否恢复真实 context：

- E-step：用 forward-backward 在每个 episode 上计算 mode posterior；
- emission：\(-\gamma\) × expert MSE；sticky transition \(stay=0.8\)；
- M-step：按 posterior 权重 weighted ridge 拟合 experts；
- 之后训练 raw-input recurrent router；训练不使用 mode 标签。

## 2　设置

- 与 E42 相同：3 modes、无 cue、每 5 步切换；80/40 episodes，horizon=40，5 seeds；
- HMM-EM 20 iterations；γ=200；stay=0.8；
- Router H=16，100 epochs；
- 指标：all MSE、context acc、oracle gate（真实 mode + learned experts）。

## 3　结果（5 seeds）

| 模型 | all MSE | context acc |
|---|---:|---:|
| oracle gate（真实 mode） | 0.1459 | — |
| raw router | 0.0545 | 0.294 |
| no memory | 0.0677 | — |
| shared W | 0.0648 | — |

对比 E42（无时间先验，γ=200）：router 0.0445 / context 0.264。

## 4　发现

1. **时间先验没有让 EM 恢复真实 mode。** context acc 仍只有 0.294，oracle gate 0.1459；专家仍不是真实 mode 的专家。
2. **HMM-EM 的 router 甚至比 E42 略差（0.0545 vs 0.0445）。** stay=0.8 的平滑可能把真实 mode 的变化抹平，或者把潜在子簇锁在较长的错误分段上。
3. **E42/E43 一起说明：** 通过预测误差/时间平滑做无标签 EM 可以得到一个能用的潜变量划分，但它和真实 mode 不必一致；“预测好”不等于“识别真实 hidden context”。
4. **可辨识性问题不是单纯缺少时间先验。** 需要更强结构（共享 base + 专家低秩/正交/稀疏）、hard EM/多重启、显式 mode 先验、或部分监督。
5. **边界：** 线性 2D、单 HMM 设置、单一 γ/stay；没有尝试硬分配、重启、分段模型、真实数据。

## 5　下一步

- 多重启 + 以训练目标/验证目标选择专家初始化；
- hard EM / Viterbi / 分段级分配；
- 共享 base + 专家低秩/正交/稀疏，提升可辨识性；
- 与 E37 的 supervised warmup 和 E34 的 raw router 做统一对照；
- 确认“真实 mode 可辨识性”是否是必要条件：如果 latent 划分已能预测，是否需要强求 mode 身份。

## 6　文件

- 实验：`experiments/exp43_hmm_em.py`
- 结果：`experiments/results/exp43_hmm_em_seed*.json`
- 相关：[E42](memsoul-2.0-experiment-42-em-experts.md)、[E37](memsoul-2.0-experiment-37-curriculum.md)

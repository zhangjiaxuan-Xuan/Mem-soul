# Mem-soul 2.0 E60：eta 扫描与 TTT 遗忘基线（E59 扩展）

2026 年 12 月 25 日 · 5 seeds · CPU（慢路径）

## 1　目的

E59 初步显示：

- base Transformer 学到了 hidden mode（probe 0.9966）；
- T + residual 改善 drift/return，没有观察到灾难性遗忘；
- 但 T_local 未优于 T_shared，可能是 eta 不一致；
- 缺少 full-TTT 的“快速适应但遗忘”基线。

E60 做两件事：

1. 在 T_shared / T_local / local_only 上扫描 eta；
2. 加入 full-parameter online TTT（lr=1e-4），检查它是否适应后遗忘。

## 2　设置

- 与 E59 相同：hidden context、horizon=120、phase 0–39 clean、40–79 仅 mode0 漂移、80–119 return；
- 5 seeds，CPU，4 threads/seed；
- base Transformer + EM/router 与 E59 相同；
- eta ∈ {0.005, 0.02, 0.05, 0.1}；
- TTT：每个测试 episode 复制 base T，逐步更新全部参数，lr=1e-4。

## 3　结果（5 seeds，均值）

### 3.1 关键 eta 结果

| eta | 模型 | clean_test | drift_mode0 | drift_other | return_mode0 | return_other |
|---:|---|---:|---:|---:|---:|---:|
| 0.005 | T_shared | 0.03166 | 0.03949 | 0.02314 | 0.02371 | 0.02227 |
| 0.005 | T_local | 0.03237 | 0.04041 | 0.02365 | 0.02471 | 0.02320 |
| 0.02 | T_shared | 0.02872 | 0.03598 | 0.02080 | 0.02038 | 0.01890 |
| 0.02 | T_local | 0.02976 | 0.03814 | 0.02198 | 0.02187 | 0.02061 |
| 0.05 | T_shared | 0.02669 | 0.03285 | 0.01871 | 0.01849 | 0.01695 |
| 0.05 | T_local | 0.02642 | 0.03491 | 0.01958 | 0.01856 | 0.01738 |
| 0.1 | T_shared | 0.02651 | 0.03137 | 0.01825 | 0.01847 | 0.01733 |
| 0.1 | T_local | **0.02329** | **0.03148** | **0.01713** | **0.01609** | **0.01469** |
| — | T_only | 0.03350 | 0.04132 | 0.02432 | 0.02597 | 0.02431 |

- eta 对结果影响很大；低 eta 时 shared 略好，较高 eta 时 T_local 变好。
- 因此 E59 中 T_shared > T_local 不能作为“local 无用”的结论；需要 validation 选 eta。
- **注意：** E60 的 eta 是在测试条件上观测的，不是 validation 选型；最终结论必须使用 validation。

### 3.2 full TTT（lr=1e-4）

| 模型 | clean_test | drift | drift_mode0 | drift_other | return | return_mode0 | return_other |
|---|---:|---:|---:|---:|---:|---:|---:|
| T_only | 0.02645 | 0.03069 | 0.04132 | 0.02432 | 0.02473 | 0.02597 | 0.02431 |
| T_shared（eta=0.1） | 0.02651 | 0.02401 | 0.03137 | 0.01825 | 0.01734 | 0.01847 | 0.01733 |
| T_local（eta=0.1） | **0.02329** | 0.02533 | 0.03148 | **0.01713** | 0.01768 | **0.01609** | **0.01469** |
| **full TTT** | 0.02712 | **0.02483** | **0.03123** | 0.02098 | **0.01852** | 0.01836 | 0.01857 |

- full TTT 在这个任务上也改善了 clean/drift/return，**没有出现灾难性遗忘**。
- 因此至少在这个任务/这个 lr 下，“旧单元 = 快适应但快速遗忘”的假设不成立；
  要证明遗忘风险，需要更强的 sequential shift / 多阶段 drift / 更长更新。

### 3.3 速度阶段

每 seed（4 threads）：base T 约 27 s，activation EM/router 约 328 s，eta 评估约 345 s，TTT 约 11 s。
主要慢点在 activation 的逐 episode Python 循环和重复 eta 评估；E61 做了向量化和 GPU 加速。

## 4　结论

1. **局部 vs shared 的差异依赖 eta。** eta=0.1 时 T_local 在 clean 和 return 上更好；需要 validation。
2. **TTT 没有在这个任务上显示灾难性遗忘。** 需要更强的 continual/sequential 设置才能检验。
3. **真值 + 动态记忆的叠加仍然成立：** base T 保留 clean 结构；residual/TTT 提供动态修正。
4. **当前还不能下“局部记忆优于共享记忆”或“TTT 会遗忘”的结论。**
5. **速度：** E61 向量化后应大幅缩短；见 [E61](memsoul-2.0-experiment-61-fast.md)。

## 5　下一步

- 用 validation 选 eta；
- 更强的连续漂移/多阶段/全模式 drift，测 forgetting；
- TTT 多 lr/多阶段；
- 研究局部 vs shared 的真正差异（不是步长）。

## 6　文件

- 实验：`experiments/exp60_attribution_ext.py`
- 结果：`experiments/results/exp60_attribution_ext_seed*.json`
- 相关：[E59](memsoul-2.0-experiment-59-attribution.md)、[E61](memsoul-2.0-experiment-61-fast.md)

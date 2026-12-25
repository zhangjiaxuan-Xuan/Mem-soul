# Mem-soul 2.0 E83：validation 选择 residual 是否开启

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E82 中，在两轮 DAgger 后，T_only 的 final 优于 T_local（0.0194 vs 0.0270），说明 residual 可能不再必要。
本轮用独立 validation episodes 选择是否开启 residual，再在 held-out test 上评估。

## 2　设置

- E82 的两轮 DAgger 训练流程（random → clean control → drift control）；
- validation：10 episodes，seed+3000；按 final state cost 比较 T_local vs T_only；
- test：10 episodes，seed+1000；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| T_local（两轮） | 0.08506 | 0.03839 | 0.02702 | 0.76657 |
| T_only（两轮） | 0.09775 | 0.03653 | **0.01940** | 0.77420 |
| validation-selected | 0.08506 | 0.03839 | 0.02702 | 0.76657 |

Validation 选择结果：5/5 seeds 都选择了 `use_residual=True`；
但 test 上 T_only 的 final 更好（0.0194 vs 0.0270）。

## 4　发现

1. **validation 选择没有预测到 test 的 residual 退化。**
   所有 seed 都选择了 residual，但 test 上 T_only final 更低。
2. **residual 是否必要是一个分布/任务相关的问题。**
   E81 中 T_local 更好，E82/E83 中 T_only final 更好。
3. **仅用少量 validation episodes 的 final cost 选择不够稳健。**
   可能需要更多 validation、跨任务验证、或显式的 residual 开关策略。
4. **这进一步说明：activation residual 不是无条件优势，而是有条件的动态补充。**
5. **限制：** 只有 10 validation/test episodes；只选择 final；没有其他选择准则。

## 5　下一步

- 更多 validation episodes、跨任务/跨 seed 选择；
- 用 pre/post/final/energy 多指标选择；
- 研究 residual 的开关条件（base 精度、误差、分布偏移程度）；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp83_residual_selection.py`
- 结果：`experiments/results/exp83_residual_selection_seed*.json`
- 相关：[E82](memsoul-2.0-experiment-82-dagger-two-round.md)、[E81](memsoul-2.0-experiment-81-dagger-drift.md)、[E77](memsoul-2.0-experiment-77-closed-loop.md)

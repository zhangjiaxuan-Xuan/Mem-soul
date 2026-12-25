# Mem-soul 2.0 E64：validation 选择 eta 与 TTT 学习率

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E60/E63 的 eta 和 TTT 学习率是在测试条件上观察的，存在“test 调参”风险。本轮使用独立 validation phase stream 选择 eta 和 TTT lr，再在 held-out test 上评估一次。

## 2　设计

- 训练：80 个 clean episodes，seed+11；
- validation：40 个 phase episodes，seed+66；
- test：40 个 phase episodes，seed+33；
- phase：30–59 mode0 drift、60–89 mode1 drift、90–119 return clean；
- 5 seeds，GPU，4 threads/seed，并行；
- 选择标准（预先定义）：四个 phase 的等权平均 MSE；
- eta ∈ {0.005, 0.02, 0.05, 0.1, 0.2}；
- TTT lr ∈ {1e-5, 1e-4, 5e-4, 1e-3}；
- T_shared、T_local、local_only 分别选择自己的 eta；TTT 选择自己的 lr。

## 3　验证选择的超参数

| 模型 | 5 seeds 选择的 eta |
|---|---|
| T_shared | 0.05, 0.05, 0.05, 0.1, 0.1 |
| T_local | **0.2, 0.2, 0.2, 0.2, 0.2** |
| local_only | 0.2, 0.2, 0.2, 0.2, 0.2 |

TTT 选择的 lr：

- 1e-5：3 seeds；
- 1e-4：2 seeds；
- 5e-4 / 1e-3：0 seeds。

## 4　held-out test 结果（5 seeds 均值）

| 模型 | clean0 | drift_mode0 | drift_mode1 | return | return_mode0 | return_mode1 | return_mode2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T_only | 0.02671 | 0.03033 | 0.02849 | 0.02514 | 0.02594 | 0.02330 | 0.02616 |
| T_shared（val eta） | 0.02349 | 0.02439 | 0.02457 | 0.01797 | 0.01768 | 0.01794 | 0.01829 |
| **T_local（val eta）** | **0.02192** | **0.02127** | **0.02250** | **0.01415** | **0.01314** | **0.01558** | **0.01374** |
| local_only（val eta） | 0.03144 | 0.03040 | 0.03658 | 0.02786 | 0.01633 | 0.03821 | 0.02903 |
| TTT（val lr） | 0.02698 | 0.02801 | 0.02601 | 0.02037 | 0.02004 | 0.02031 | 0.02075 |

## 5　发现

1. **validation 选择没有推翻前面的结论。**
   T_local 在 test 上仍最好：return 0.01415；T_shared 0.01797；TTT 0.02037；T_only 0.02514。
2. **T_local 的 validation 最优 eta 稳定为 0.2。** 之前 E60/E62 的 0.1 可能偏小；应继续检查 0.3/0.5。
3. **TTT 的 validation 选择落在低 lr。** 5e-4/1e-3 没有被选择；高 lr 的灾难性遗忘在 validation 上已可见。
4. **T_local 在 validation 选择的 eta 下仍显著优于 T_shared / TTT / T_only。**
   这支持“冻结稳定结构 + 局部动态 residual”的方向，但仍需更大规模/更多任务确认。
5. **local_only 在 mode1 drift/return 上仍失败。** 说明没有稳定 base 的纯局部核心不足。
6. **边界：**
   - 只有一个任务/一个 drift 顺序；
   - eta 上限只到 0.2；
   - TTT 只测 full TTT + Adam；
   - 仍需更严格的多任务 validation。

## 6　速度

E64 使用 fast pipeline + GPU；5 seeds 并行。base/EM/router 每 seed 约 4.3/0.4/0.2 s（5 个 GPU 任务并发）；TTT validation 网格和 selected test 是主要额外成本，仍为秒级。

## 7　下一步

- 扩大 eta 搜索（0.2–0.5），并做跨任务 validation；
- 更强/多阶段 drift、更多 mode；
- 参数/状态预算匹配 T_local vs T_shared vs TTT；
- 把 fast pipeline / device_auto 接入默认入口；
- 真实数据仍暂缓。

## 8　文件

- 实验：`experiments/exp64_validation.py`
- 结果：`experiments/results/exp64_validation_seed*.json`
- 相关：[E62](memsoul-2.0-experiment-62-forgetting.md)、[E63](memsoul-2.0-experiment-63-ttt-lr.md)、[E61](memsoul-2.0-experiment-61-fast.md)

# Mem-soul 2.0 E80：闭环数据聚合（一轮 DAgger）

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E77/E79 显示：在随机动作上训练的 base T 控制器仍有明显分布偏移。
本轮用一轮闭环数据聚合（DAgger）：

1. 在 clean random-action 数据上训练 base T/gate；
2. 用当前 T_local 控制器收集 40 个 clean 闭环 episodes；
3. 将 random + closed-loop 数据合并，重训 base T、EM、gate；
4. 在 E77 的 held-out 闭环测试上评估。

## 2　设置

- hidden context，3 modes，horizon=40；t=20 drift；
- 80 random training episodes + 40 controller episodes；
- 10 test episodes/seed；32 candidates；eta=0.2；
- 5 seeds，GPU；
- 对照：E77 原控制器、oracle（真实动力学）。

## 3　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| E77 T_local | 0.21735 | 0.15346 | 0.06189 | 1.68759 |
| **E80 T_local + DAGGER** | **0.09156** | **0.12473** | **0.06393** | **1.13488** |
| E80 T_only + DAGGER | 0.10433 | 0.38814 | 0.68566 | 1.36232 |
| oracle（E77） | 0.06532 | 0.01694 | 0.00720 | 0.10751 |

## 4　发现

1. **DAGGER 明显降低了闭环 pre/post 状态代价。**
   pre 0.217→0.0916；post 0.153→0.1247；action energy 1.69→1.13。
2. **final 状态代价没有随 DAGGER 改善。**
   0.0619→0.0639；说明控制器更早接近目标，但最终收敛仍受模型残差/漂移影响。
3. **T_local 的 residual 在闭环中仍然关键。**
   同样 DAGGER 数据下，T_only final 0.686 vs T_local 0.0639。
4. **oracle 仍明显更好。** final 0.0072 vs 0.0639。
5. **限制：**
   - 只有一轮 DAgger；
   - 闭环数据只用 clean dynamics，未使用 drift 数据；
   - 动作候选分布固定；
   - 没有 TTT 闭环对照；
   - 只有 10 episodes/seed。

## 5　下一步

- 多轮 DAgger / drift 数据聚合；
- 在线 residual 与 base T 的联合训练；
- TTT/安全约束/跟踪；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp80_dagger_control.py`
- 结果：`experiments/results/exp80_dagger_control_seed*.json`
- 相关：[E77](memsoul-2.0-experiment-77-closed-loop.md)、[E79](memsoul-2.0-experiment-79-action-coverage.md)、[E78](memsoul-2.0-experiment-78-closed-ttt.md)

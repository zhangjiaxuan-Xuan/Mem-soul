# Mem-soul 2.0 E86：base-T 覆盖度与 residual 开关条件

2026 年 12 月 25 日 · 5 seeds · GPU · Protocol P1

## 1　目的

E82/E83 曾经显示：更多闭环数据后，T_only 可能优于 T_local；validation 选择 residual 失败。
本轮在统一 P1 上检查：

1. base T 的训练覆盖度如何影响 residual 的收益；
2. validation 选择 residual 是否可靠；
3. residual 是否只在 drift 下有用。

## 2　设置

固定共同的 clean 80 episodes，训练 EM/gate；只改变 base T 的训练数据：

| 条件 | base T 训练数据 |
|---|---|
| clean80 | 80 clean |
| clean160 | 80 clean + 80 extra clean |
| clean80_drift80 | 80 clean + 80 all-drift |

- 所有条件都使用同一组 common clean 80 训练 EM/hidden gate；
- P1 test：30-episode stream；
- validation：独立 30-episode stream（seed+77）；
- T_only 与 T_local；
- 每个条件在 validation 上比较 T_only/T_local 的 clean/drift/return 均值，选择 residual 开关；
- test 只评估一次；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

### clean80（P1 基线）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| **T_local** | **0.00574** | **0.00692** | **0.00714** |
| selected | 0.00574 | 0.00692 | 0.00714 |

residual 5/5 seeds 被 validation 选中；gate acc 0.9963。

### clean160（更多 clean 数据）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02130 | 0.02854 | 0.02085 |
| **T_local** | **0.00572** | **0.00669** | **0.00725** |
| selected | 0.00572 | 0.00669 | 0.00725 |

residual 5/5 被选中；gate acc 0.9974。

### clean80_drift80（加入 all-drift 数据）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02567 | 0.02701 | 0.02479 |
| **T_local** | **0.00761** | **0.00698** | **0.00863** |
| selected | 0.00761 | 0.00698 | 0.00863 |

residual 5/5 被选中；gate acc 0.9971。

## 4　发现

1. **base T 覆盖度会改变 T_only 的表现。**
   - 更多 clean 数据：T_only clean 0.02577→0.02130，drift 0.03526→0.02854；
   - 加入 drift 数据：T_only drift 0.03526→0.02701；
   - 但 T_local 在 clean80_drift80 的 clean/return 反而变差（0.00574→0.00761，0.00714→0.00863）。
2. **residual 的收益仍然存在，但随 base T 覆盖度增加而收窄。**
   - T_only 被训练得更强时，T_local 的绝对下降幅度变小；
   - 在 clean80_drift80 中，T_local 对 T_only 的优势仍然很大，但不再像 clean80 那样稳定。
3. **validation selection 在这个设置下 5/5 都选了 residual，并且 test 上 residual 确实更好。**
   这与 E83（两轮 DAgger 后选择失败）不同，说明 validation 选择是否可靠与设置有关。
4. **“residual 只在 drift 下有用”不成立。**
   在 clean80/clean160 中，clean 阶段 T_local 也大幅优于 T_only；
   residual 学习的是 base T 的系统性误差，不只是 drift。
5. **加入 drift 训练数据会牺牲一部分 clean 表现。**
   base T 的容量/训练分布存在 trade-off；residual 可以部分补偿，但不能完全消除。
6. **gate 质量仍然很高。**
   在三种条件下 gate acc 0.996–0.997。

## 5　如何解释

E86 与 E82/E83 的区别是：

- E82/E83 使用的是 **closed-loop DAgger 数据**，且数据来自控制器策略；
- E86 是 **open-loop P1** 的 base T 覆盖度变化；
- 在这两种设置里，residual 的收益/开关行为不同。

因此不能用一个简单的“有 drift 就开 residual”规则；residual 的价值取决于：

- base T 的训练覆盖度；
- 测试分布偏移的类型；
- 数据是否来自闭环控制分布；
- gate 的质量。

## 6　下一步

- E87：EM/gate 归因；
- E88：noise/mask、K=4、非线性、闭环；
- E89：决定是否进入 integrated Activation Transformer；
- E86 的闭环保留项：在 E82/E83 的 closed-loop 设置中重做 validation selection，明确为什么失败。

## 7　文件

- 实验：`experiments/exp86_residual_switch.py`
- 结果：`experiments/results/exp86_residual_switch_seed*.json`
- 相关：[E84](memsoul-2.0-experiment-84-unified-benchmark.md)、[E82](memsoul-2.0-experiment-82-dagger-two-round.md)、[E83](memsoul-2.0-experiment-83-residual-selection.md)

# Mem-soul 2.0 E82：两轮 DAgger（clean → drift）

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E80（clean DAgger）和 E81（drift DAgger）都是一轮。E81 指出初始控制器较弱。
本轮做两轮：

1. random 数据训练 base；收集 40 clean 控制 episodes；
2. 用第一阶段模型收集 40 drift 控制 episodes；
3. 用 random + clean + drift 数据重训，评估 held-out 闭环。

## 2　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| E77 T_local | 0.21735 | 0.15346 | 0.06189 | 1.68759 |
| E80 T_local + clean DAGGER | 0.09156 | 0.12473 | 0.06393 | 1.13488 |
| E81 T_local + drift DAGGER | 0.10368 | 0.03362 | **0.01595** | 0.85562 |
| **E82 T_local + two-round** | **0.08506** | 0.03839 | 0.02702 | **0.76657** |
| E82 T_only + two-round | 0.09775 | 0.03653 | 0.01940 | 0.77420 |
| oracle（E77） | 0.06532 | 0.01694 | 0.00720 | 0.10751 |

## 3　发现

1. **两轮 DAgger 没有超过一轮 drift DAgger。**
   final 0.0270 vs E81 0.0160；post 0.0384 vs 0.0336。
   但 pre 更好（0.085 vs 0.104），动作能量更低（0.77 vs 0.86）。
2. **T_local residual 在 E82 中反而略差于 T_only。**
   T_local final 0.0270 vs T_only 0.0194。
   这提示当 base T 被更多闭环数据训练后，per-mode residual 可能不再必要，甚至引入方差。
3. **DAgger 数据顺序/组成会影响结果。**
   clean → drift 两轮不如直接 drift 数据；不能简单认为数据越多越好。
4. **oracle 仍明显更好。** final 0.0072 vs 0.0194–0.0270。
5. **限制：** 只有两轮；初始控制器弱；10 test episodes；没有 TTT/安全/约束。

## 4　下一步

- 比较“先 drift 再 clean”/多轮不同数据顺序；
- 对 residual 使用 validation 决定是否开启；
- TTT/安全/跟踪；
- 真实数据仍暂缓。

## 5　文件

- 实验：`experiments/exp82_dagger_two_round.py`
- 结果：`experiments/results/exp82_dagger_two_round_seed*.json`
- 相关：[E81](memsoul-2.0-experiment-81-dagger-drift.md)、[E80](memsoul-2.0-experiment-80-dagger.md)、[E77](memsoul-2.0-experiment-77-closed-loop.md)

# Mem-soul 2.0 E81：用 drift 闭环数据做 DAgger

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E80 用 clean 闭环数据做一轮 DAgger，pre/post 改善但 final 没变；
E77/E78 又显示 drift 下控制误差更大。本轮用 **带 drift 的控制器轨迹** 做 DAgger：

- 初始 base T 在 random clean 数据上训练；
- 当前 T_local 控制器在“前半 clean、后半 drift”上收集 40 episodes；
- random clean + drift-control 数据合并，重训 base T、EM、gate；
- 在 E77 held-out 闭环测试上评估。

## 2　设置

- hidden context，3 modes，horizon=40；t=20 drift；
- 80 random clean + 40 drift-control episodes；
- 10 test episodes/seed；32 candidates；eta=0.2；
- 5 seeds，GPU；
- 对照：E77 original、E80 clean DAGGER、oracle。

## 3　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| E77 T_local | 0.21735 | 0.15346 | 0.06189 | 1.68759 |
| E80 T_local + clean DAGGER | 0.09156 | 0.12473 | 0.06393 | 1.13488 |
| **E81 T_local + drift DAGGER** | 0.10368 | **0.03362** | **0.01595** | **0.85562** |
| E81 T_only + drift DAGGER | 0.14790 | 0.03746 | 0.02230 | 0.88427 |
| oracle（E77） | 0.06532 | 0.01694 | 0.00720 | 0.10751 |

## 4　发现

1. **drift 数据 DAgger 大幅改善 post/final。**
   post 0.153→0.0336；final 0.0619→0.0160；动作能量 1.69→0.86。
   比 E80 clean DAGGER 的 post 0.125、final 0.064 更好。
2. **pre 比 E80 clean DAGGER 差（0.104 vs 0.092）。**
   说明用 drift 数据训练可能牺牲一点 drift 前控制；但 drift 后收益更大。
3. **T_local residual 仍有贡献。**
   同样 drift DAgger 数据下，T_only final 0.0223 vs T_local 0.0160。
4. **oracle 仍明显更好。** final 0.0072 vs 0.0160。
5. **限制：**
   - 只有一轮 drift DAgger；
   - 初始控制器本身较弱；
   - 只测了 10 episodes/seed；
   - 没有 TTT 闭环对照；
   - 没有动作约束/安全。

## 5　下一步

- 多轮 drift DAgger；
- 初始控制器更强（E80 之后再做 E81）；
- TTT/安全/跟踪；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp81_dagger_drift.py`
- 结果：`experiments/results/exp81_dagger_drift_seed*.json`
- 相关：[E80](memsoul-2.0-experiment-80-dagger.md)、[E77](memsoul-2.0-experiment-77-closed-loop.md)、[E78](memsoul-2.0-experiment-78-closed-ttt.md)

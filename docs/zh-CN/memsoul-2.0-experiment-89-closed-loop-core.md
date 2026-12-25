# Mem-soul 2.0 E89：统一闭环核心对照

2026 年 12 月 25 日 · 5 seeds · GPU · E77 闭环设置

## 1　目的

E77/E78 已经比较过 T_local/T_only/TTT/oracle，但缺少 activation-only 对照，也未在一个脚本里统一比较。E89 补齐：

- T_only；
- T_local（hidden self-supervised gate + per-mode residual）；
- activation-only（无 base T，直接输入-输出矩阵 + GRU gate + 在线更新）；
- TTT（full parameter，lr=1e-4）；
- oracle（真实动力学 deadbeat controller）。

## 2　设置

- hidden-context，3 modes，horizon=40；
- 训练：80 random-action clean episodes；
- 测试：10 episodes/seed，t=20 drift；
- 32 candidate actions；
- eta=0.2；
- 5 seeds，GPU；
- 同一 base T、同一训练数据。

## 3　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| T_only | 0.68184 | 0.53605 | 0.32413 | 2.55131 |
| **T_local** | **0.21735** | **0.15346** | **0.06189** | 1.68759 |
| activation-only | 0.28567 | 0.17943 | 0.08666 | **1.47353** |
| TTT | 0.72419 | 0.87067 | 0.95679 | 3.95620 |
| oracle | **0.06532** | **0.01694** | **0.00720** | **0.10751** |

预算：

- base T：27,010 params；
- hidden gate：99；
- per-mode residual：30；
- activation-only：417；
- TTT：27,010；
- 闭环 base T 的 horizon=40。

## 4　发现

1. **T_local 仍然最好（除 oracle）。**
   pre/post/final 都优于 T_only、activation-only、TTT。
2. **activation-only 是强的直接矩阵基线。**
   无 base T，417 params；final 0.08666，明显优于 T_only 0.324、TTT 0.957；
   动作能量还低于 T_local（1.47 vs 1.69）。
3. **T_local 相对 activation-only 的优势主要在前半段和最终收敛。**
   pre 0.217 vs 0.286；post 0.153 vs 0.179；final 0.062 vs 0.087。
4. **TTT 在闭环中很不稳定。**
   final 0.957，动作能量 3.96。
5. **oracle 仍是明显上界。**
   final 0.0072 vs T_local 0.0619；学习模型仍有较大差距。
6. **闭环中 activation-only 的表现不能只用“没有 base T”低估。**
   直接矩阵 + gate + 在线更新在低维控制里已经相当强；T_local 的增益不是数量级优势。

## 5　解释

这和 E84 的 open-loop 不完全一样：

- open-loop 中 activation-only clean 0.02092，T_local 0.00573；
- closed-loop 中 activation-only final 0.08666，T_local 0.06189；
- 闭环的控制误差/候选动作分布会让直接矩阵基线的相对表现改变。

因此“activation-only 很差”不是统一结论；在闭环控制里它比 T_only/TTT 都强。

## 6　限制

- 只有 horizon=40、32 candidates、10 episodes；
- 没有 TTT lr validation；
- 没有安全/约束/跟踪；
- 没有真实数据；
- activation-only 的 W 每 episode 重置；T_local residual 也每 episode 重置。

## 7　下一步

- **E90**：综合决策是否进入 integrated Activation Transformer；
- 如果进入，需要先写 integrated block 规格；
- 真实高维数据继续暂停。

## 8　文件

- 实验：`experiments/exp89_closed_loop_core.py`
- 结果：`experiments/results/exp89_closed_loop_core_seed*.json`
- 相关：[E77](memsoul-2.0-experiment-77-closed-loop.md)、[E78](memsoul-2.0-experiment-78-closed-ttt.md)、[E84](memsoul-2.0-experiment-84-unified-benchmark.md)

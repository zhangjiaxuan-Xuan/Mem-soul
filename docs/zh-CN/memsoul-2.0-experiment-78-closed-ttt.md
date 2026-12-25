# Mem-soul 2.0 E78：闭环 full-TTT 基线

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E77 比较了 T_local 与 T_only/oracle，但缺少 TTT 闭环基线。本轮在同一个 E77 hidden-context 闭环任务上测试 full TTT：

- 每个 episode 从 clean base T 复制；
- 每个控制 step 用当前模型做候选动作选择；
- 观测真实下一状态后，用该 transition 更新全部参数；
- lr=1e-4 / 1e-3。

## 2　设置

- 与 E77 相同：hidden context，3 modes，horizon=40，t=20 drift；
- 训练 80 random-action clean episodes；
- 10 test episodes/seed；32 candidate actions；
- 5 seeds，GPU；
- 对照是 E77 的 T_local / T_only / oracle。

## 3　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| T_only（E77） | 0.68184 | 0.53605 | 0.32413 | 2.55131 |
| T_local（E77） | **0.21735** | **0.15346** | **0.06189** | **1.68759** |
| TTT lr=1e-4 | 0.72419 | 0.87067 | 0.95679 | 3.95620 |
| TTT lr=1e-3 | 0.66980 | 0.61420 | 0.38155 | 3.24115 |
| oracle（E77） | **0.06532** | **0.01694** | **0.00720** | **0.10751** |

## 4　发现

1. **full TTT 闭环不稳定，表现甚至差于 T_only。**
   - lr=1e-4：post 0.871、final 0.957；
   - lr=1e-3：post 0.614、final 0.382。
   T_local 的 final 只有 0.062。
2. **TTT 在闭环中会改变控制器使用的模型，导致控制分布/稳定性问题。**
   与 E31 的观察一致：闭环误差信号和控制误差会相互放大。
3. **“稳定 base T + hidden gate + local residual”在闭环中明显优于 full TTT。**
   这与开环/持续学习结论一致。
4. **oracle 仍是明显上界。**
   T_local 的 final 0.062 vs oracle 0.0072；学习模型仍不足。
5. **限制：**
   - 只测了两个 TTT lr；没有 validation；
   - 只有 10 test episodes、32 candidate actions；
   - 没有安全/约束控制；动作分布可能与训练不同。

## 5　下一步

- TTT 的学习率/更新频率 validation；
- 训练动作分布覆盖闭环控制分布（dagger）；
- 安全/约束/跟踪任务；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp78_closed_ttt.py`
- 结果：`experiments/results/exp78_closed_ttt_seed*.json`
- 相关：[E77](memsoul-2.0-experiment-77-closed-loop.md)、[E63](memsoul-2.0-experiment-63-ttt-lr.md)、[E31](memsoul-2.0-experiment-31-closed-loop.md)

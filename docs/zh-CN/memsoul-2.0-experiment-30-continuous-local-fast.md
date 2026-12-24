# Mem-soul 2.0 E30：连续世界中的 fast trace + 在线局部适应 + 漂移

2026 年 12 月 24 日 · 目标域验证第三轮 · 5 seeds

## 1　目的

把 E28（在线局部适应）和 E29（瞬态 cue + fast trace）合并到同一个连续世界 episode：

- 切换线性动力学 \(x_{t+1}=A_kx_t+B_ku_t+b_k+\epsilon\)；
- context 只在 segment 起点给 one-hot cue；之后靠 fast trace 记住；
- 测试轨迹中段发生 dynamics drift；模型必须在线局部更新 active expert；
- 比较 oracle / fast trace / no memory / shared，并分别测 frozen/local。

## 2　设置

- 状态/动作 dim=2，3 modes，horizon=40，segment=5；训练 80 episodes；测试 40 episodes。
- 训练无 drift；测试中段 t=20 切换到 \(A'_k,B'_k\)；noise=0.05。
- 每个 mode 的 ridge expert \(W_k\) 先用真实 context 拟合；fast trace gate 训练 \(\lambda,\beta\)。
- 在线 local：只更新当前 gate 权重下的 expert；shared online 更新一个共享 W。
- 5 seeds。

## 3　结果（5 seeds）

| 模型 | pre-drift MSE | post-drift MSE | no-cue MSE |
|---|---:|---:|---:|
| oracle frozen | 0.0338 | 0.0432 | 0.0379 |
| oracle local | 0.0156 | 0.0189 | 0.0167 |
| fast frozen | 0.0326 | 0.0427 | 0.0371 |
| **fast_local** | **0.0160** | **0.0205** | **0.0179** |
| no memory | 0.0553 | 0.0633 | 0.0639 |
| shared online | 0.0602 | 0.0505 | 0.0514 |

学到的参数：\(\lambda\approx0.835\)、\(\beta\approx5.36\)。

## 4　发现

1. **fast trace 可以在没有持续 context 的情况下匹配 oracle。** fast frozen pre/post 0.0326/0.0427，oracle frozen 0.0338/0.0432；no-cue 0.0371 vs 0.0379。
2. **在线局部适应显著降低漂移后的误差。** fast_local 0.0160/0.0205，接近 oracle local 0.0156/0.0189；relative frozen 约减半。
3. **缺少快速记忆会明显变差。** no memory pre/post 0.0553/0.0633，比 fast local 高约 3 倍。
4. **共享 online 仍然较差。** shared online post 0.0505，虽然比冻结好，但仍明显差于局部 expert；共享权重需要折中多个 dynamics。
5. **这版第一次在连续世界里同时展示四类功能：** 计算（linear experts）、记忆（专家权重/局部状态）、学习（online local）、路由（context cue + fast trace）；并且有漂移和部分可观测 context。
6. **边界：** 线性动力学、单次 cue、ridge expert、无闭环、无高维传感、无真实机器人。

## 5　下一步

- 闭环控制：预测→动作→观测；
- 无 cue/隐藏 context、噪声/漂移/传感器失效；
- 非线性/高维连续任务；
- 与 TTT、共享 fast-weight、离线 MLP、oracle 对照；
- 更多任务切换与长期运行稳定性。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp30_continuous_local_fast.py`
- 结果：`memsoul-2.0/experiments/results/exp30_cont_local_ft_seed*.json`
- 相关：[E28](memsoul-2.0-experiment-28-continuous-world.md)、[E29](memsoul-2.0-experiment-29-continuous-fast-trace.md)

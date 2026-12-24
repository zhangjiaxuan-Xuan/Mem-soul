# Mem-soul 2.0 E31：连续世界中的闭环控制

2026 年 12 月 24 日 · 目标域验证第四轮 · 5 seeds

## 1　目的

从开环预测推进到**闭环**：模型预测的 \(A_k,B_k,b_k\) 直接用于选择动作，动作又改变真实状态和后续观测。

- 连续状态 \(x_t\in R^2\)、动作 \(u_t\in R^2\)、3 modes；
- context 只在 segment 起点给 cue，之后由 fast trace 记住；
- 测试中段漂移；
- 控制器用模型预测做一步 deadbeat 控制，目标是让状态回到 0。

## 2　设置

- 训练 80 episodes，horizon=40，segment=5；noise=0.05。
- 每个 mode 的 expert \(W_k\) 用训练数据（随机动作）拟合；fast trace gate 训练 \(\lambda,\beta\)。
- 测试：20 episodes/seed；初始状态随机；真实 dynamics 在 t=20 漂移。
- 对照：
  - oracle：使用真实 \(A_k,B_k,b_k\) 和真实 context；
  - fast_frozen：fast trace gate，模型在线但不更新；
  - fast_local：fast trace gate + 在线更新 active expert；
  - no_memory：只有当前 cue，没有 fast trace；
  - shared_online：共享一个 W，在线更新。
- 指标：pre/post 状态代价 \(\|x_t\|^2\)、最终状态代价、动作能量。

## 3　结果（5 seeds）

| 模型 | pre 状态代价 | post 状态代价 | final 状态代价 | 动作能量 |
|---|---:|---:|---:|---:|
| oracle | 0.0263 | 0.0113 | 0.0070 | 0.1186 |
| fast_frozen | 0.0267 | 0.0259 | 0.0106 | 0.1269 |
| **fast_local** | **0.0292** | **0.0235** | **0.0105** | **0.1316** |
| no_memory | 0.0403 | 0.0293 | 0.0233 | 0.1169 |
| shared_online | 0.0458 | 0.0266 | 0.0160 | 0.1357 |

学到的参数：\(\lambda\approx0.835\)、\(\beta\approx5.40\)。

## 4　发现

1. **闭环可以工作。** 用模型预测做一步控制，状态代价能降到约 0.01–0.03；oracle 最低（pre/post 0.0263/0.0113）。
2. **fast trace 在闭环中重要。** no_memory pre 0.0403、final 0.0233，明显差于 fast_frozen 0.0267/0.0106；共享在线 pre 0.0458、final 0.0160。
3. **局部适应的收益在闭环里变小。** fast_local vs fast_frozen：pre 0.0292 vs 0.0267、post 0.0235 vs 0.0259、final 0.0105 vs 0.0106；post 略有改善，整体差距不大。原因可能是闭环把状态压小、误差信号弱，以及控制动作本身改变了可学习的转移分布。
4. **oracle 仍然是明显上界。** post 0.0113，而 fast 0.0235–0.0259；说明学习到的模型还有明显误差，闭环误差会累积。
5. **这是第一版闭环探针：** 线性动力学、单步 deadbeat 控制、无动作约束/安全约束、无高维/非线性、无真实机器人；不能当作机器人控制结论。

## 5　下一步

- 需要更丰富的闭环任务（跟踪、避障、非线性、高维）和更强基线；
- 分析闭环中 local 更新为何收益下降：误差信号、动作分布、控制稳定性；
- 无 cue/部分观测 context、传感器噪声/失效；
- 与 TTT/共享 fast-weight、离线 MLP、oracle 的对照；
- 多任务切换和长期运行稳定性。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp31_closed_loop.py`
- 结果：`memsoul-2.0/experiments/results/exp31_closed_loop_seed*.json`
- 相关：[E28](memsoul-2.0-experiment-28-continuous-world.md)、[E29](memsoul-2.0-experiment-29-continuous-fast-trace.md)、[E30](memsoul-2.0-experiment-30-continuous-local-fast.md)

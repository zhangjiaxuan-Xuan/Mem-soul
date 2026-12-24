# Mem-soul 2.0 E29：连续世界中的瞬态 context cue 与 fast trace

2026 年 12 月 24 日 · 目标域验证第二轮 · 5 seeds

## 1　目的

在连续世界任务里验证 fast trace 的作用：

- 连续状态/动作 + 切换线性动力学；
- 真实 context 只在每个 context segment 的起点给出**一个 one-hot cue**，之后 cue 为 0；
- 模型必须靠快痕迹记住当前 dynamics，而不是每一步都看到 context。

## 2　设置

- 状态/动作 dim=2，3 个 modes；segment 长度 5，horizon=40；train 80 episodes，test 40；noise=0.05。
- 每个 mode 的线性 expert \(W_k\) 用训练数据按真实 context 做 ridge 拟合（冻结）。
- Fast trace gate：
  - \(h_t=\lambda h_{t-1}\)，若当前有 cue 则 \(h_t=cue_t\)；
  - \(g_t=softmax(\beta h_t)\)；预测 \(\sum_k g_{t,k}W_k\phi_t\)。
  - 训练 \(\lambda,\beta\)（BPTT），100 epoch，5 seeds。
- 对照：
  - oracle：每步使用真实 context；
  - no_memory：只在 cue 步用 cue，其余步 uniform；
  - shared：所有 context 共用一个 \(W\)。

## 3　结果（5 seeds）

| 模型 | all MSE | no-cue MSE |
|---|---:|---:|
| oracle context | 0.0317 | 0.0315 |
| **fast trace（learned gate）** | **0.0312** | **0.0310** |
| no memory（仅 cue 步） | 0.0593 | 0.0660 |
| shared single W | 0.0648 | 0.0627 |

学到的参数：\(\lambda\approx0.835\)、\(\beta\approx5.36\)。

## 4　发现

1. **fast trace 可以承载连续世界里的隐藏 context。** 在 cue 消失后的 no-cue 步，fast trace 的 MSE 0.0310，和 oracle 0.0315 基本一致。
2. **没有快速记忆就会掉。** no-memory 的 no-cue MSE 0.0660，约为 fast trace 的 2.1 倍；shared W 0.0627 也明显差。
3. **训练得到合理的短时窗口。** \(\lambda\approx0.835\) 意味着 context cue 会持续数步并衰减，与 segment 长度 5 的任务匹配；\(\beta\) 学会放大 trace 以稳定路由。
4. **这比 E28 更进一步：** E28 是 context 已知的在线局部适应；E29 是 context 不再持续可见，必须由激活状态/快痕迹记住。
5. **边界：** 仍是线性动力学、单次 cue、无 local 在线更新、无闭环控制、无漂移/传感器失效；不是真实机器人。

## 5　下一步

- 合并 E28 + E29：fast trace 保持 context，同时 local 在线更新每个 expert；
- 无 cue/隐藏 context（需要从历史推断）或部分观测；
- 闭环控制、噪声、漂移、传感器失效；
- 与 TTT/共享 fast-weight、离线 MLP、oracle 对照。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp29_continuous_fast_trace.py`
- 结果：`memsoul-2.0/experiments/results/exp29_cont_ft_seed*.json`
- 目标域：[memsoul-2.0-target-domain.md](memsoul-2.0-target-domain.md)

# Mem-soul 2.0 E77：当前 hybrid 的闭环控制探针

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E31 的闭环控制使用 activation-only/known context。本轮把当前 hybrid：

- 冻结 base Transformer；
- base-hidden self-supervised gate；
- per-mode local residual；

放进 hidden-context 闭环控制；动作由候选射击（candidate shooting）选择。

## 2　设置

- hidden context，3 modes，horizon=40；
- 训练 80 random-action clean episodes；
- 测试 10 episodes/seed；中段（t=20）drift；
- 控制器：每个 step 采样 32 个候选动作（含 0），用模型预测下一状态，选择使状态代价最小的动作；
- 对照：
  - T_local：base T + hidden gate + online residual（eta=0.2）；
  - T_only：base T，不使用 residual；
  - oracle：真实动力学，one-step deadbeat controller；
- 指标：pre/post 状态代价、final 状态代价、动作能量；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| T_only | 0.68184 | 0.53605 | 0.32413 | 2.55131 |
| **T_local** | **0.21735** | **0.15346** | **0.06189** | **1.68759** |
| oracle | 0.06532 | 0.01694 | 0.00720 | 0.10751 |

## 4　发现

1. **闭环中 T_local 明显优于 T_only。**
   pre 0.217 vs 0.682；post 0.153 vs 0.536；final 0.062 vs 0.324；动作能量也更低。
2. **oracle 仍是明显上界。**
   oracle final 0.0072，T_local 0.0619；学习模型仍有较大误差。
3. **hidden-context 闭环可以运行。**
   gate 从 base T hidden 推断 context；不需要 cue；residual 在线更新。
4. **动作分布会改变误差信号。**
   这是 E31 也看到的闭环问题：控制把状态压小后，误差信号变弱，学习动力学更难。
5. **当前结果只是第一版：**
   - 没有 TTT 闭环基线；
   - 没有动作安全/约束/跟踪/避障；
   - 只有 3 modes、2D 系统；
   - 候选射击分辨率有限。

## 5　下一步

- 加 TTT 闭环基线；
- 训练动作分布覆盖控制分布（dagger/闭环数据）；
- 噪声/缺失条件下的闭环；
- 更多任务/约束；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp77_closed_loop.py`
- 结果：`experiments/results/exp77_closed_loop_seed*.json`
- 相关：[E31](memsoul-2.0-experiment-31-closed-loop.md)、[E65](memsoul-2.0-experiment-65-continual.md)、[E70](memsoul-2.0-experiment-70-selfsup-gate.md)

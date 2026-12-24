# Mem-soul 2.0 E28：连续世界探针（切换线性动力学与在线局部适应）

2026 年 12 月 24 日 · 目标域验证第一轮 · 5 seeds

## 1　目的

把验证从离散关系任务推进到**连续世界/机器人**的最小探针：

- 连续状态 \(x_t\in\mathbb R^2\)、动作 \(u_t\in\mathbb R^2\)、上下文/模式 \(k_t\)；
- 切换线性动力学 \(x_{t+1}=A_kx_t+B_ku_t+b_k+\epsilon\)；
- 在测试轨迹中段改变动力学参数（drift），比较“冻结/共享/局部在线更新”。

## 2　模型

- 固定特征 \(\phi=[x,u,1]\)；每个 mode 一个线性 expert \(W_k\)。
- Gate 使用已知上下文（one-hot 路由）：
  \(\hat x_{t+1}=\sum_k g_k W_k\phi_t\)。
- **local online**：只更新当前 active expert \(W_k\leftarrow W_k+\eta e\phi^\top\)；
- **shared online / frozen**：所有上下文共用一个 \(W\)，对同一误差更新。
- 不使用外部 store，不训练特征；线性 expert 由 ridge 回归离线初始化。

## 3　设置

- 状态/动作 dim=2，3 modes；训练 80 episodes，测试 40 episodes，horizon=20。
- 测试中段（t=10）切换为漂移后的 \(A'_k,B'_k\)；上下文已知。
- noise=0.05；η=0.05；5 seeds。
- 指标：漂移前/后 next-state MSE。

## 4　结果（5 seeds）

| 模型 | pre-drift MSE | post-drift MSE |
|---|---:|---:|
| frozen local（每 mode 一个 W，不更新） | 0.0230 | 0.0410 |
| **online local（只更新活跃 mode 的 W）** | **0.0119** | **0.0210** |
| frozen shared（一个 W，不更新） | 0.0681 | 0.0508 |
| online shared（一个 W，在线更新） | 0.0672 | 0.0455 |

## 5　发现

1. **连续世界任务里，局部 expert 明显优于共享 expert。** pre-drift 0.023 vs 0.068；post-drift 0.041 vs 0.051。
2. **在线局部适应有效。** online local 把 pre/post 都降到 ~0.012/0.021；相对 frozen local 明显改善。
3. **共享 W 的在线更新无法吸收多种 mode 的差异。** 它在 pre-drift 几乎没有改善（0.068→0.067），post-drift 也仅 0.051→0.046；共享权重被多个动力学折中。
4. **这与离散任务中“逐边局部 vs 共享 fast-weight”的结论在连续任务上方向一致。** 局部激活/激活路径的粒度是目标域的关键。
5. **这是第一版连续探针，仍非常简化：** 线性动力学、已知 context、无 fast trace、无闭环控制、无高维传感器；不是对真实机器人的结论。

## 6　下一步

- 加入 fast trace \(h\) 和隐藏/部分可观测 context；
- 连续闭环控制（预测→动作→新观测），测延迟/稳定性/适应；
- 多任务/多环境切换、漂移、噪声和传感器失效；
- 与离线 MLP / TTT / 共享 fast-weight、oracle 对照；
- 继续用连续世界任务替代 LLM/VLM 式上下文任务作为主要扩大验证。

## 7　文件

- 实验：`memsoul-2.0/experiments/exp28_continuous_world.py`
- 结果：`memsoul-2.0/experiments/results/exp28_continuous_seed*.json`
- 目标域：[memsoul-2.0-target-domain.md](memsoul-2.0-target-domain.md)

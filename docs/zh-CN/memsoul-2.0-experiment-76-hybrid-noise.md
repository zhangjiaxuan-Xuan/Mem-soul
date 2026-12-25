# Mem-soul 2.0 E76：hybrid 在噪声/缺失下的鲁棒性

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E56 测试过 activation-only 在 noise/mask 下的表现；本轮把 E65 的 hybrid：

- 冻结 base Transformer；
- hidden-state self-supervised gate；
- per-mode local residual；

放入同样的 noise/mask 条件，并与 frozen T、full TTT 对比。

## 2　设置

- E65 的 30-episode stream：10 clean → 10 所有 mode drift → 10 clean；
- hidden context，horizon=120；
- noise：状态 \((x_0,x_1)\) 加 σ=0.1 高斯噪声；
- mask：状态第二维 \(x_1\) 置 0；
- 目标仍是真实下一状态；
- gate 用 clean training 的 base T hidden state + EM experts 自监督训练；
- eta=0.2；
- TTT lr=1e-4 / 1e-3；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 条件 | 模型 | clean | drift | return |
|---|---|---:|---:|---:|
| clean | T_only | 0.02577 | 0.03526 | 0.02541 |
| clean | T_local | **0.00574** | **0.00692** | **0.00714** |
| clean | TTT lr=1e-4 | 0.01297 | 0.01424 | 0.01230 |
| noise | T_only | 0.03323 | 0.04305 | 0.03296 |
| noise | T_local | **0.01419** | **0.01378** | **0.01563** |
| noise | TTT lr=1e-4 | 0.02154 | 0.02128 | 0.02110 |
| mask | T_only | 0.07172 | 0.05508 | 0.07028 |
| mask | T_local | **0.04468** | **0.02882** | **0.04415** |
| mask | TTT lr=1e-4 | 0.05761 | 0.03884 | 0.05148 |

注意：表中 clean/drift/return 是 stream 三个 phase 的 MSE。

Gate accuracy：

- clean：0.9963；
- noise：0.9959；
- mask：0.9972。

TTT lr=1e-3 在三个条件下都更差（例如 clean 0.0466、noise 0.0503、mask 0.0780）。

## 4　发现

1. **hybrid 在 noise/mask 下仍优于 frozen T 和 TTT lr=1e-4。**
   - noise：T_local 0.01419/0.01378/0.01563，T_only 0.03323/0.04305/0.03296；
   - mask：T_local 0.04468/0.02882/0.04415，T_only 0.07172/0.05508/0.07028。
2. **base T hidden gate 在 noise/mask 下仍保持约 0.996 accuracy。**
   说明 hidden state 的 mode 信息对观测噪声/单维缺失较稳定。
3. **T_local 的优势不是仅在线性 clean 条件下成立。**
4. **高 lr TTT 依然退化。**
5. **mask 绝对误差仍高；** 缺失信息只能部分补偿。
6. **限制：** 只有 2D 状态、简单高斯噪声/三维缺失；没有真实传感器失效。

## 5　下一步

- 更强/多模态缺失；
- 噪声/缺失下的 validation 与在线更新率；
- 继续与 TTT、oracle、预算匹配；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp76_hybrid_noise.py`
- 结果：`experiments/results/exp76_hybrid_noise_seed*.json`
- 相关：[E56](memsoul-2.0-experiment-56-noise-partial.md)、[E65](memsoul-2.0-experiment-65-continual.md)、[E70](memsoul-2.0-experiment-70-selfsup-gate.md)

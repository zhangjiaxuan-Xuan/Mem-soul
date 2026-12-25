# Mem-soul 2.0 E55：hidden-TTT 学习率敏感性

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E52/E54 的 TTT baseline 只用了一个 Adam 学习率；本轮在 hidden context 下检查更低学习率，避免把“TTT 未调参”误读为 activation 优势。

## 2　结果（5 seeds CPU）

| TTT 设置 | clean MSE | drift MSE |
|---|---:|---:|
| Transformer frozen | 0.03289 | 0.03156 |
| full TTT lr=1e-5 | 0.03136 | 0.03052 |
| full TTT lr=1e-4 | **0.03068** | 0.03111 |
| activation online local | **0.01116** | **0.01850** |

## 3　发现

1. **TTT 对学习率敏感，但都远未达到 activation online。** drift 最好 0.03052 vs activation 0.01850；clean 最好 0.03068 vs activation 0.01116。
2. **lr=1e-5 在 drift 上略好于 lr=1e-4，但 clean 上更差。** 不同指标的最优 lr 不一致。
3. **activation online 的优势在 lr 变化下仍保持。** 这降低了“只是 TTT 没调参”的解释，但仍不能替代完整 TTT 超参搜索。
4. **边界：** 只测 full TTT + Adam；未测 last-layer、其他 optimizer、更新次数/批次；线性 2D、无噪声。

## 4　下一步

- 若继续推进 TTT 对照，用 validation 系统搜索 lr/scope/optimizer；
- 做噪声/部分观测/传感器缺失；
- 真实数据继续暂缓。

## 5　文件

- 实验：`experiments/exp54_hidden_ttt.py`（复用）
- 结果：`experiments/results/exp55_ttt_lr1e5_seed*.json`
- 相关：[E54](memsoul-2.0-experiment-54-hidden-ttt.md)、[E53](memsoul-2.0-experiment-53-hidden-online.md)

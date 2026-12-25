# Mem-soul 2.0 E57：噪声/缺失状态下的 TTT 基线

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E56 中 activation online local 在 noise/mask 下明显优于 frozen Transformer；本轮补上 noise/mask 的 TTT 基线。

## 2　设置

- 与 E56 相同：hidden context、3 modes、clean 训练、noise σ=0.1、mask 第二维状态；
- TTT full：每测试 episode 从 clean 训练 Transformer 复制一份，用 Adam lr=1e-4 在线更新全部参数；
- 5 seeds，CPU；激活 online 值来自 E56。

## 3　结果（5 seeds CPU）

| 模型 | noise MSE | mask MSE |
|---|---:|---:|
| Transformer frozen | 0.04054 | 0.08794 |
| **Transformer TTT full** | **0.03829** | 0.09062 |
| activation online local | **0.01869** | **0.05247** |

## 4　发现

1. **TTT 在 noise 上略有改善，但在 mask 上反而更差。** noise 0.04054→0.03829；mask 0.08794→0.09062。
2. **activation online 仍明显更好。** noise 0.01869 vs 0.03829；mask 0.05247 vs 0.09062。
3. **与 hidden/drift 的 TTT 结论一致：** 简单全参数 TTT 不足以解释或追上 activation 的局部在线适应；尤其缺失信息时，TTT 可能过拟合/不稳定。
4. **边界：** 单一 lr、full TTT；没有 validation 搜索、last-layer、其他 optimizer；线性 2D、简单噪声/掩码。

## 5　下一步

- 完整 TTT validation；
- 传感器失效/跨模态缺失；
- activation 的 η/teacher/路由 validation；
- 真实数据继续暂缓。

## 6　文件

- 实验：`experiments/exp57_noise_ttt.py`
- 结果：`experiments/results/exp57_noise_ttt_seed*.json`
- 相关：[E56](memsoul-2.0-experiment-56-noise-partial.md)、[E54](memsoul-2.0-experiment-54-hidden-ttt.md)

# Mem-soul 2.0 E39：DROID 真实机器人视觉未来预测

2026 年 12 月 24 日 · 真实世界模态第二轮 · 5 seeds

## 1　目的

E38 显示视觉特征对 next-proprio 没有帮助。本轮改成一个真正的**视觉世界模型**目标：

- 输入：当前 exterior/wrist 的冻结 ResNet18 特征 + 当前 proprio + 当前 action；
- 目标：未来 exterior 视觉特征（或未来视觉特征变化）；
- 比较：persistence（保持当前/零变化）、frozen ridge、per-episode online local adaptation；
- 数据：DROID droid_100；固定表征、5 seeds。

## 2　设置

- 目标两种：
  1. **next vision**：下一时刻 exterior ResNet18 特征（512-d）；
  2. **h5 delta**：未来 5 步的视觉特征变化 \(v_{t+5}-v_t\)（512-d）；
- 100 episodes，随机 80/20，5 seeds；
- 输入维 1046；目标维 512；ridge λ=1；online local η=1e-5；
- 指标：目标 MSE；persistence 对 next vision 是 \(v_t\)，对 delta 是 0。

## 3　结果（5 seeds）

| 目标 | persistence | frozen ridge | online local |
|---|---:|---:|---:|
| next vision | **0.01342** | 0.02180 | 0.01621 |
| h5 delta | **0.04550** | 0.11260 | 0.06515 |

## 4　发现

1. **线性激活核心没有超过 persistence。** next vision 0.01621 vs persistence 0.01342；h5 delta 0.06515 vs 0.04550。
2. **online local 仍然改善了 frozen ridge。** next vision 0.02180 → 0.01621；h5 delta 0.11260 → 0.06515；但在视觉预测上仍不足以超过“保持当前/零变化”。
3. **视觉未来不能用当前冻结特征 + 线性 W 直接建模。** 可能需要：
   - 更强的非线性/时序模型；
   - 动作序列和更长的历史；
   - 更好的视觉表征（例如行为/任务相关的特征，而不是只依赖 ImageNet ResNet）；
   - 或者先预测低维 state/event，再预测视觉。
4. **真实数据的两条结果一致：** E38 的 next-proprio 和 E39 的 next-vision 都没有显示当前线性激活核心的视觉优势。这不是“激活系统不行”的结论，而是“当前固定特征 + 线性模型”在真实视觉世界模型上太弱。
5. **边界：** DROID 100 episodes、单数据集、单检查点、没有 audio/tactile、没有 router/fast trace、没有闭环。

## 5　下一步

- 需要把视觉表征、时序上下文和非线性/多头引入激活核心，而不是继续假设冻结 ResNet + 线性足够；
- 加入 fast trace 和 hidden context/router，在真实数据上做消融；
- 补 ESC-50 音频、Touch and Go 触觉、RH20T 多模态；
- 用更强基线（TTT、共享 fast-weight、离线 MLP、oracle）区分“表征不足”与“激活机制不足”。

## 6　文件

- 实验：`experiments/exp39_droid_visual_world.py`
- 结果：`experiments/results/exp39_droid_visual_seed*.json`、
  `exp39_droid_visual_h5delta_seed*.json`
- 相关：[E38](memsoul-2.0-experiment-38-droid-proprio.md)

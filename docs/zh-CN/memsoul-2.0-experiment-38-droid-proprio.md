# Mem-soul 2.0 E38：DROID 真实机器人视觉数据上的在线局部适应

2026 年 12 月 24 日 · 真实世界模态第一轮 · 5 seeds

## 1　目的

在真实机器人数据上开始验证激活系统的**在线局部适应**，不再只用 2D 线性合成动力学：

- 数据：DROID `droid_100`（本地，真实机器人操作，100 episodes）；
- 固定表征：ImageNet 预训练 ResNet18 的 512-d 平均池化特征（冻结，不微调）；
- 输入：当前 exterior 相机特征 + wrist 相机特征 + 当前 proprio(14) + 当前 action(7)；
- 目标：下一时刻 proprio(14)；
- 比较：persistence、frozen ridge、per-episode online local adaptation；
- 同时比较去掉视觉特征（仅 proprio+action）的版本。

## 2　数据与设置

- 数据路径：`/home/x/Xcode/data/processed/droid_mini_64_resnet`；
- 100 episodes，共约 32k transitions；每个 episode 随机 80/20 划分，5 seeds；
- 特征维：512+512+14+7+1 = 1046；
- ridge λ=1；online local η=0.0001；
- 特征按训练集均值/方差标准化；目标为原始 proprio；
- 指标：next-proprio MSE（越低越好）；5 seeds。

## 3　结果（5 seeds）

| 输入 | persistence | frozen ridge | online local |
|---|---:|---:|---:|
| 视觉+本体+动作 | 0.03487 | 0.03295 | **0.03098** |
| 仅本体+动作（无视觉） | 0.03487 | 0.02852 | 0.02854 |

## 4　发现

1. **真实机器人数据上，per-episode online local adaptation 有效。** 视觉+本体+动作时，frozen ridge 0.03295 → online local 0.03098；优于 persistence 0.03487。
2. **但当前固定视觉特征对 next-proprio 没有帮助。** 无视觉的 ridge 0.02852，明显优于视觉版的 0.03295；视觉特征可能引入了与下一 proprio 无关的噪声/高维干扰。
3. **无视觉版本的 online local 基本没有增益。** 0.02852 → 0.02854；说明在当前线性模型下，局部更新主要是在修正视觉特征带来的误差，而不是学习真实动力学。
4. **这是一个重要的真实数据负结果：** “冻结 ResNet 特征 + 线性激活核心”不适合直接作为 next-proprio 世界模型；视觉信息与本体状态之间的关系需要更强的模型/任务设计。
5. **边界：** 只用 droid_100（100 episodes）、单一 checkpoint、单步 next-proprio；没有 audio/tactile，没有 hidden context/router/fast trace；不是完整激活系统验证。

## 5　下一步

- 用**视觉未来帧/未来视觉特征**作为目标，而不是 next-proprio；
- 或把动作序列/时序上下文加入模型，避免当前视觉噪声直接进线性回归；
- 引入 fast trace / router / 非线性/多头，再在 DROID 上测试；
- 补音频（ESC-50）和触觉（Touch and Go / RH20T）真实模态。

## 6　文件

- 原始数据与特征：`/home/x/Xcode/data/processed/droid_mini_64_resnet`
- 数据准备：`experiments/prep_droid_data.py`、`experiments/prep_droid_resnet.py`
- 实验：`experiments/exp38_droid_world.py`
- 结果：`experiments/results/exp38_droid_proprio_*_seed*.json`

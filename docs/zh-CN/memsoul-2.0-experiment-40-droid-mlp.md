# Mem-soul 2.0 E40：DROID 视觉未来的非线性 MLP 基线

2026 年 12 月 24 日 · 真实世界模态辅助对照 · 5 seeds

## 1　目的

E39 的线性模型/固定 ResNet 特征在 next-vision 上不如 persistence。为判断问题是否是“线性模型太弱”，加一个非线性 MLP 基线。

## 2　设置

- DROID droid_100；冻结 ResNet18 exterior+wrist、proprio、action → next exterior ResNet18 特征（512-d）；
- 输入维 1046；MLP：1046→256→256→512，ReLU；Adam lr=1e-3，20 epochs，batch=1024；
- 80/20 episode 随机划分，5 seeds；特征按训练集标准化；
- 对照：persistence。

## 3　结果（5 seeds）

| 模型 | MSE |
|---|---:|
| persistence | 0.01342 |
| MLP | 0.18394 |
| MLP（按 seed） | [0.19913, 0.16269, 0.18263, 0.19062, 0.18463] |

## 4　发现

1. **MLP 严重过拟合。** 训练 MSE 持续下降到约 0.04，但测试 MSE 0.184，远差于 persistence 0.0134。
2. **问题不只是“线性太弱”。** 直接在当前特征上预测高维视觉未来，在 80 episode 训练下很难泛化。
3. **需要改变任务/表征/模型结构：** 历史/动作序列、更强的时序模型、更好的视觉特征、或更低维/更结构化的预测目标。
4. 这是负结果；当前 DROID 视觉未来预测尚未形成可用的 real-world world model。

## 5　文件

- 实验：`experiments/exp40_droid_mlp.py`
- 结果：`experiments/results/exp40_droid_mlp_seed*.json`

# Mem-soul 2.0 E48：GRU router 隐藏维度对照

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E47 的 GRU H=16 为 0.03689，仍高于 standard Transformer 0.03289。E46 显示增大 tanh router 会退化；本轮检查 GRU router 的隐藏维度，寻找更简洁、更有效的容量点。

## 2　结果

### 5 seeds（H=8）

| 指标 | 值 |
|---|---:|
| router MSE | **0.03473** |
| matched context acc | 0.956 |
| 总参数 | 417 |

### seed0 探索（100 epochs）

| H | 参数 | router MSE | matched context acc |
|---:|---:|---:|---:|
| 4 | 177 | 0.04379 | 0.904 |
| 6 | 285 | 0.03723 | 0.986 |
| 8 | 417 | 0.03666 | 0.989 |
| 16 | 1,185 | 0.03855 | 0.972 |
| 32 | 3,873 | 0.04254 | 0.904 |
| 64 | 13,857 | 0.04435 | 0.889 |

H=8 的 500-epoch seed0：0.03799；没有优于 100-epoch 的 0.03666。

## 3　结论

1. **小 GRU 最优：H=8（417 params）5-seed 0.03473，matched context acc 0.956。** 比 H=16 的 0.03689 更好。
2. **容量继续增大反而退化。** H=32/64 在 seed0 上均差于 H=8，和 E46 的 tanh 结果一致；在这个任务上，参数预算不是主要限制。
3. **仍略高于 standard Transformer 0.03289（约 +5.6% MSE）。** activation-only 目前仍未达到强 Transformer baseline。
4. **500 epochs 未改善。** 训练预算不是主要瓶颈；需要继续检查 router 训练/teacher/表示，而不是简单加 epochs。
5. **边界：** 除 H=8 外其余为 seed0 探索；未做 validation 选择；没有真实数据。

## 4　下一步

- 固定 H=8，对照 teacher 类型（causal filter/full/hard/Viterbi/no-teacher）；
- 用 validation 选择 H、λ、epochs；
- 对照 GRU vs 更强结构（attention router）与标准 Transformer；
- 若 activation-only 仍不能接近 Transformer，则需重新审视计算单元本身，而不是继续加容量；
- 真实高维数据继续暂缓。

## 5　文件

- 实验：`experiments/exp47_gru_router.py`
- 结果：`experiments/results/exp47_gru_h8_seed*.json`、`exp47_gru_router_seed*.json`
- 相关：[E47](memsoul-2.0-experiment-47-gru-router.md)、[E46](memsoul-2.0-experiment-46-router-capacity.md)

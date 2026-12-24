# Mem-soul 2.0 E46：activation-only router 的参数预算对照

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E44 的标准 Transformer 与 E45 的 activation-only 参数预算不匹配：

- E44 standard Transformer：27,010 params；
- E45 activation-only router H=16：约 430 params。

本轮控制 router 容量，检查 activation-only 落后是否只是“参数太少”。

## 2　设置

- 与 E45 相同：HMM-EM experts、因果 filter teacher、λ=0.01、80/40 episodes、horizon=40、5 seeds、CPU；
- Router 隐藏维度 H=16 / 32 / 160；
- H=16 总参数约 430；H=32 约 1,342；H=160 约 27,070（与 standard Transformer 27,010 近似匹配）。

## 3　结果（5 seeds CPU）

| Router H | 总参数 | router MSE | matched context acc |
|---:|---:|---:|---:|
| 16 | 430 | **0.03794** | **0.874** |
| 32 | 1,342 | 0.04299 | 0.821 |
| 160 | 27,070 | 0.06548 | 0.502 |
| E44 standard Transformer | 27,010 | **0.03289** | — |

补充：H=64、H=160 在单 seed 上分别约 0.0748、0.0716；H=32/64/160 多 seed 方差较大。

## 4　发现

1. **增加参数预算没有缩小差距，反而变差。** H=160 约 27k params，与标准 Transformer 匹配，但 router MSE 0.06548，matched context acc 0.502，远差于 H=16 的 0.03794/0.874。
2. **当前 activation-only 的瓶颈不是简单容量。** 更可能是 router 的 recurrent optimization/架构、teacher 质量、或 EM experts 与 router 的配合；不能靠“堆参数”追上 Transformer。
3. **参数匹配后的公平对照结果：** standard Transformer 0.03289 仍是最佳；activation-only 最好目前是 H=16 的 0.03794。差距约 15% MSE，但 matched context acc 的差距更明显（0.874 vs Transformer 无法直接用该指标）。
4. **当前不能声称 activation-only 已证明优于或等价于 Transformer。**
5. **边界：** 仅调 H；没有系统调 teacher λ/epochs、GRU/attention router、或使用 validation 选模型；结果需后续验证。

## 5　下一步

- 固定参数预算下试 **GRU / gated recurrent router**，以及更大 batch/不同初始化；
- 用 validation 选择 H、λ、epochs，避免 test 调参；
- 研究 teacher（causal/filter vs full/hard）与 router 的配合；
- 标准 Transformer 作为强基线继续保留；
- 真实高维数据仍暂缓。

## 6　文件

- 实验：`experiments/exp45_router_filter.py`（新增 `--hidden`、`--target` 参数）
- 结果：`experiments/results/exp45_router_filter_seed*.json`（H=16）、
  `exp46_router_h32_seed*.json`、`exp46_router_h160_seed*.json`
- 相关：[E44](memsoul-2.0-experiment-44-transformer-ladder.md)、[E45](memsoul-2.0-experiment-45-router-filter.md)

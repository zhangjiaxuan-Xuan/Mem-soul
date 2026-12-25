# Mem-soul 2.0 E67：router gate 质量与 oracle gate 诊断

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E65/E66 显示 T_local 最好，但 T_local 依赖 GRU router 推断 hidden mode。
E62 中 base Transformer 的 hidden state 探针达到 0.9968；但 router 在漂移下是否会失效？

本轮比较：

- T_local 使用学到的 GRU gate；
- T_local 使用**真实 mode gate**（oracle，仅诊断，不能部署）；
- 同时记录 router 的 matched mode accuracy。

## 2　设置

- E65 的 30-episode stream：10 clean → 10 所有 mode drift → 10 clean；
- hidden context，horizon=120；
- base T、EM、router 与 E65 相同；
- eta=0.2；
- router gate 的 permutation 在 clean training 上匹配；oracle gate 使用该 permutation 后的真实 mode；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_shared | 0.02019 | 0.02564 | 0.01975 |
| **T_local_router** | **0.01088** | **0.01833** | **0.01196** |
| **T_local_oracle** | **0.00555** | **0.00654** | **0.00701** |

Router mode accuracy：

- train matched：0.9374；
- test stream matched：**0.7053**；
- 不同 seed 的 permutation 不同；匹配后仍有明显下降。

## 4　发现

1. **router 是当前 hybrid 的主要瓶颈。**
   使用真实 mode gate 后，T_local clean 从 0.01088 降到 0.00555，drift 从 0.01833 降到 0.00654，return 从 0.01196 降到 0.00701。
   在 drift 下尤其是 2.8× 改善。
2. **local residual 本身不是瓶颈。**
   同样 30 params 的 T_local 在 oracle gate 下非常强；问题在“怎么知道当前 mode”。
3. **base Transformer hidden state 已经含有 mode 信息（E62 probe 0.9968），但当前单独 GRU router 在 drift 下只有 0.7053。**
   这提示下一步应直接把 Transformer 的 hidden state 用于 gate，而不是继续用独立 GRU router。
4. **T_shared 没有 gate，因此不受 router 影响，但 clean/drift/return 仍不如 T_local oracle。**
5. **限制：** oracle 使用了不可部署的真实 mode；router accuracy 是 matched 后的；demo 只有一个 stream 任务。

## 5　下一步

- E68：用 base Transformer hidden state 训练 gate，做 co-design；
- 比较 T-hidden gate vs GRU router vs oracle；
- 继续保留 T_local local residual，观察是否能接近 oracle；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp67_oracle_gate.py`
- 结果：`experiments/results/exp67_oracle_gate_seed*.json`
- 相关：[E65](memsoul-2.0-experiment-65-continual.md)、[E66](memsoul-2.0-experiment-66-budget.md)、[E62](memsoul-2.0-experiment-62-forgetting.md)

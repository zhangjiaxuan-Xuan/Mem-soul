# Mem-soul 2.0 E68：Transformer hidden-state gate（co-design）

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E67 显示当前 GRU router 在 drift stream 上只有约 0.705 的 matched accuracy，而 oracle gate 下 T_local 大幅改善。
但 E62 显示 base Transformer hidden state 的 mode probe 约 0.9968。

本轮把 gate 直接建在 base Transformer hidden state 上：

- gate 是一个 3-class linear head，输入为 base T hidden state；
- 在 clean training 上训练；
- 测试时 base T 冻结，hidden gate 与 per-mode residual 一起用于在线局部适应。

## 2　设置

- E65/E67 的 30-episode stream：10 clean → 10 所有 mode drift → 10 clean；
- hidden context，horizon=120；
- base T、EM、GRU router 与 E65 相同；
- residual eta=0.2；
- 5 seeds，GPU；
- 对比 T_local_router、T_local_Thidden、T_local_oracle、T_shared、T_only。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_shared | 0.02019 | 0.02564 | 0.01975 |
| T_local_router | 0.01088 | 0.01833 | 0.01196 |
| **T_local_Thidden** | **0.00574** | **0.00692** | **0.00718** |
| T_local_oracle | 0.00555 | 0.00654 | 0.00701 |

Transformer hidden-state gate 的 stream accuracy：**0.9960**。

## 4　发现

1. **把 gate 建立在 base T hidden state 上，几乎消除了 router 瓶颈。**
   T_local_Thidden 接近 oracle：
   - clean 0.00574 vs oracle 0.00555；
   - drift 0.00692 vs oracle 0.00654；
   - return 0.00718 vs oracle 0.00701。
   相比 GRU router 的 0.01088/0.01833/0.01196，大幅改善。
2. **base T hidden state 已经编码了任务需要的 mode 信息。**
   hidden gate accuracy 0.9960；E67 中单独的 GRU router test accuracy 只有 0.7053。
3. **这说明 co-design 比“独立 GRU router”更合适：**
   Transformer 的稳定表示负责推断 mode；activation local residual 负责 dynamics 的在线修正。
4. **T_local 的 local residual 本身很强；关键在于上下文信息从哪里来。**
   E67 oracle 已经说明 local residual 上限很高；E68 找到了一个可部署的近似。
5. **限制：**
   - hidden gate 用 clean training 的真实 mode 标签训练；
   - 仍只有一个 stream 任务；
   - hidden gate 只是 linear head，需要检验更少标签/更少数据。

## 5　下一步

- 用 validation 选择 gate/eta；
- 检查 hidden gate 在跨任务/更多扰动下；
- 将 T_hidden gate 作为默认 co-design，进一步简化独立 GRU router；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp68_thidden_gate.py`
- 结果：`experiments/results/exp68_thidden_gate_seed*.json`
- 相关：[E67](memsoul-2.0-experiment-67-oracle-gate.md)、[E65](memsoul-2.0-experiment-65-continual.md)、[E62](memsoul-2.0-experiment-62-forgetting.md)

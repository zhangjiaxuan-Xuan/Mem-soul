# Mem-soul 2.0 E17：Level-1.5 S3 小型 Transformer/MoT-like 门控注意力

2026 年 12 月 24 日 · S3 · 5 seeds

## 1　目的

把 B 的思想放进一个小的 Transformer/MoT-like 块：

- 固定 token embedding（概念、类型、readout、位置），不训练表征；
- 只训练 attention/MLP/readout 连接参数；
- 对比 dense softmax、top-m sparse attention、MoE/MoT MLP 路由，以及二者组合；
- 在同一 N=128,K=16,d=32 任务上与 B 对照。

## 2　模型与设置

- 输入序列：`[source, type, readout]`（3 tokens）。
- token embedding：概念用固定 circular embeddings；类型、readout、正弦位置为固定向量。
- Transformer：2 层，4 头，d_model=32，MLP hidden=64；LayerNorm/attention/MLP/out_proj 可训练。
- 变体：
  - `dense`：标准 softmax attention + 标准 MLP；
  - `sparse`：attention 后每行 top-2（activation-gated sparse attention analog）；
  - `moe`：标准 attention + 4 个 expert 的 top-1 MoE/MoT-like MLP；
  - `sparse_moe`：top-2 attention + 4 expert top-1 MLP。
- 任务：one-hop 循环关系（shifts \(2k+1\)），N=128,K=16,d=32，test_frac=0.3；5 seeds。
- 训练：2000 epoch，lr=0.01，裁剪 grad norm=1.0；B 对照为 E15 fullM1（500 epoch，18432 参数）。

## 3　结果（5 seeds）

| 模型 | 参数量 | train acc | test acc | test target_p |
|---|---:|---:|---:|---:|
| B 单头共享（E15） | 18432 | — | 1.000（top1） | 0.414（top4 归一化） |
| Tiny Transformer dense | 18144 | 0.989 | 0.894 | 0.889 |
| Tiny Transformer sparse top-2 | 18144 | 0.985 | 0.784 | 0.779 |
| Tiny Transformer MoE top-1 | 43560 | 0.996 | 0.805 | 0.800 |
| Tiny Transformer sparse+MoE | 43560 | 0.998 | 0.800 | 0.794 |

注：B 的 target_p 是 top-4 归一化概率，Tiny Transformer 的 target_p 是 dense softmax 概率；两者不完全同指标，accuracy 为共同可比较指标。

## 4　发现

1. **小型固定 embedding Transformer 能学到一部分，但不如 B。** dense 2 层 test accuracy 0.894，B 为 1.000；在相同 ~18k 参数下，B 的强类型化双线性归纳偏置更有效。
2. **dense attention 是最好的 Transformer 变体。** 稀疏 top-2 attention 降到 0.784；MoE top-1 0.805；sparse+MoE 0.800。至少在这个 3-token 关系任务上，稀疏/MoT 路由没有带来收益。
3. **MoE 增加参数但没有提升。** 4 expert top-1 的参数量从 18k 增加到 43.5k，test 0.805 仍低于 dense 0.894；当前数据/任务不足以让专家分工。
4. **激活门控在 3-token 设置下可能丢信息。** 每行只保留 top-2 个 token，意味着至少丢掉 source/type/readout 之一；这可能解释 sparse 变体下降。
5. **B 的“共享完整算子 + 类型私有”仍然是当前最优的归纳偏置。** 固定 embedding 的通用 Transformer 需要学习更多东西，当前样本量不足以追平。

## 5　限制

- 这是单层/两层、单任务、固定 embedding 的小 Transformer；没有做 key-value recall/induction/长序列。
- attention 稀疏化是 top-2 的简化 analog，不是 B 原语的严格 typed gate；MoE 是 top-1 expert，不是完整 MoT。
- Tiny Transformer 没有加入本地推理学习/快痕迹；B 的优势部分可能来自局部修正未被 Transformer 使用。
- 训练预算不完全对齐（Tiny 2000 epoch，B 500 epoch）；未做超参搜索。

## 6　结论与下一步

S3 支持：固定 embedding 的通用 Transformer/MoT 可以工作，但在当前 Level-1.5 任务上，B 的类型化共享算子更省样本、更准确；稀疏 attention 和 MoE 路由没有带来收益。下一步 S4：做 10-seed 确认、补 B vs Transformer 的公平预算/本地学习对照，并形成 Level-1.5 报告与规格。

## 7　文件

- 模型：`memsoul-2.0/src/tiny_transformer.py`
- 实验：`memsoul-2.0/experiments/exp17_tiny_transformer.py`
- 结果：`memsoul-2.0/experiments/results/exp17_*_seed*.json`

# Mem-soul 2.0 E11：TTT / Titans-like fast-weight baseline

2026 年 12 月 24 日 · M4 关键 baseline · 5 seeds

## 1　目的

比较“共享 fast-weight 在线梯度更新”与构造 B 的“逐边局部修正”：

- **TTT**：训练好共享 \(A_k\) 后，推理时增加每个类型的 fast-weight 矩阵 \(F_k\)，对每个 test 关联做一次梯度下降；没有 local per-edge 修正；
- **Titans-like**：在 TTT 上加入 decay=0.99 与 surprise 权重（\(1-p(target)\)）；
- **B 局部修正**：E7 的 per-edge local delta；只更新当前源/类型的局部行。

## 2　设置

- 任务：E7 的 one-hop 循环关系 + 例外；\(N=32,K=4,d=8\)，test_frac=0.3，exception_frac=0.5。
- \(top_m=4, T=0.1, \theta=0.5\)，无 bias；共享 A 训练 500 epoch。
- TTT/Titans：每个 test 对做一次梯度更新，20 trial；TTT lr=0.05；Titans decay=0.99、surprise 开。
- B 局部修正：20 trial，本地 delta，逐边。
- 5 seeds。

## 3　结果（5 seeds）

| 方法 | base in-rule target_p | base exception acc | final in-rule acc / target_p | final exception acc / target_p |
|---|---:|---:|---:|---:|
| B 局部修正（E7） | 0.453 | 0.00 | 1.00 / 0.928 | 1.00 / 0.924 |
| TTT | 0.453 | 0.00 | 0.91 / 0.409 | 0.88 / 0.390 |
| Titans-like | 0.453 | 0.00 | 0.85 / 0.400 | 0.53 / 0.298 |

## 4　发现

1. **共享 fast-weight 会产生干扰。** TTT 的 \(F_k\) 是每个类型一个共享矩阵；同一类型的多个 test 关联更新会相互影响，final in-rule 从 1.00 降到 0.91，exception 到 0.88，target_p 仅 0.41/0.39。B 的逐边局部修正则 in-rule/exception 都 1.00，target_p 0.93/0.92。
2. **Titans-like 的 decay/surprise 没有解决干扰。** decay=0.99、surprise 后 final in-rule/exception 降到 0.85/0.53；当前简化版的 surprise 门控只保留最近误差大的更新，无法替代逐边记忆。
3. **差异来自记忆粒度。** fast-weight 共享矩阵把同一类型的关联压到一个 \(d\times d\) 矩阵；构造 B 的局部修正按 (source,type,target) 边存储。当前任务中，后者能选择性加入新关联，前者会覆盖/干扰。
4. **B 的局部性优势与 TTT 的共享更新形成对照。** 这不等于 TTT 在所有任务上都差；TTT/Titans 的强项通常是长上下文序列、需要在线适应整个模型/记忆模块的场景。这里只比较单任务、固定表征的 Level-1 关联设置。
5. **超参数限制。** TTT 的 lr/decay/surprise 没有做完整扫描；目前结果说明“共享 fast-weight”这个基线在相同 20 trial 预算下弱于逐边局部修正，而不是给出 TTT 的最佳性能。

## 5　文件

- 实验：`memsoul-2.0/experiments/exp11_ttt.py`
- 结果：`memsoul-2.0/experiments/results/exp11_ttt_seed*.json`、`exp11_titans_seed*.json`
- B 局部对照：`memsoul-2.0-experiment-07-scale.md`

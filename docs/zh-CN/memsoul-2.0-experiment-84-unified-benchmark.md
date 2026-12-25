# Mem-soul 2.0 E84：统一 P1 基准复原

2026 年 12 月 25 日 · 5 seeds · GPU · Protocol P1

## 1　目的

按照 [共识设计与 v1 复核计划](memsoul-2.0-consensus-design-and-v1-plan.md)，在统一协议下重新比较：

- activation-only：无 base T，直接 \(K\) 个输入-输出矩阵 + GRU gate；
- T_only：冻结 base Transformer；
- T_shared：base T + shared residual；
- T_local_selfsup：base T + self-supervised hidden gate + per-mode residual（v1 1+1）；
- T_local_oracle：true-mode gate 诊断上界；
- TTT-full：全参数在线更新（lr=1e-4 / 1e-3）。

## 2　统一协议 P1

- hidden-context，3 modes，horizon=120；
- 训练：80 clean episodes；
- 测试：30-episode stream：
  - 10 clean；
  - 10 所有 mode 漂移；
  - 10 return；
- noise=0.05；eta=0.2；
- 5 seeds；
- GPU，相同 base T、数据切分、训练预算；
- gate：T_local 用 self-supervised EM experts mixture MSE；activation-only 用 GRU + causal filter teacher；oracle gate 仅诊断；
- TTT 从 base T 开始，在整个 stream 中持续在线更新（不每 episode 重置）；lr 为 1e-4 / 1e-3。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_shared | 0.02019 | 0.02564 | 0.01975 |
| **T_local_selfsup** | **0.00573** | **0.00691** | **0.00714** |
| T_local_oracle | 0.00555 | 0.00654 | 0.00701 |
| activation_only | 0.02092 | 0.02241 | 0.02187 |
| TTT lr=1e-4 | 0.01297 | 0.01424 | 0.01230 |
| TTT lr=1e-3 | 0.04664 | 0.01823 | 0.02172 |

Gate accuracy：

| gate | matched mode accuracy |
|---|---:|
| T_local selfsup | **0.9965** |
| activation-only GRU | 0.7112 |

## 4　预算

| 模型 | 参数 | 持久状态 |
|---|---:|---:|
| T_only | 29,570 | 0 |
| T_shared | 29,580 | 10 |
| T_local | 29,699 | 30 |
| T_local 的 hidden gate | 99 | 0 |
| per-mode residual | 30 | 30 |
| activation-only | 417 | 30 |
| TTT | 29,570 | 全部参数在线更新 |

说明：

- activation-only 是**无 base T**的 417-param 直接输入-输出矩阵 + GRU gate；参数预算远小于 T_local；
- T_local 与 TTT 参数接近（29,699 vs 29,570），但 T_local 只更新 30-param residual；
- 本轮还没有严格 FLOPs/latency 匹配，E84 只记录了 params/state 和 stage time。

## 5　发现

1. **统一协议复现了旧结论。**
   T_only 0.02577 / 0.03526 / 0.02541，与 E70/E65 的结果一致；
   T_local_selfsup 0.00573 / 0.00691 / 0.00714，几乎完全复现。
2. **T_local 明显优于 T_only。**
   clean 0.02577→0.00573；drift 0.03526→0.00691；return 0.02541→0.00714。
3. **T_local selfsup 接近 oracle gate。**
   0.00573 / 0.00691 / 0.00714 vs 0.00555 / 0.00654 / 0.00701；
   gate accuracy 0.9965。
4. **activation-only 是一个不可忽略的直接矩阵基线。**
   没有 base T，只有 417 params + GRU gate；
   clean 0.02092 已经优于 T_only 的 0.02577，但明显差于 T_local 0.00573。
5. **activation-only 的 gate 是瓶颈。**
   其 gate accuracy 0.7112，而 T_local selfsup 0.9965。
6. **TTT 仍明显落后。**
   lr=1e-4: 0.01297 / 0.01424 / 0.01230；
   lr=1e-3: clean 0.04664，出现明显退化。
7. **T_shared 优于 T_only，但明显不如 T_local。**
   clean 0.02019 vs 0.00573，说明 per-mode residual 的局部性重要。
8. **activation-only 与 T_local 的预算不匹配。**
   activation-only 只有 417 params，而 T_local 有完整 29k base T；不能直接得出“T_local 结构更优”的预算结论。

## 6　与旧实验的对应

- E70：T_only/T_local selfsup/T_local oracle/TTT 数值基本一致；
- E65：T_only/T_shared/T_local/TTT 一致；E65 的 activation-only 用 GRU filter，对应本轮的 activation_only；
- E84 的价值不是发现新数字，而是把不同协议下的旧结果放回**同一个 P1 协议**，明确哪些结论真正可比。

## 7　下一步

- E85：TTT 强变体（last-layer/selective/LoRA/weight decay/optimizer）；
- E86：residual 开关条件与 validation 选型；
- E87：EM/gate 归因；
- E88：noise/mask、K=4、非线性、闭环；
- E89：决定是否进入 integrated Activation Transformer。

## 8　文件

- 实验：`experiments/exp84_unified_v1.py`
- 结果：`experiments/results/exp84_unified_v1_seed*.json`
- 相关：[共识设计与 v1 复核计划](memsoul-2.0-consensus-design-and-v1-plan.md)、[E70](memsoul-2.0-experiment-70-selfsup-gate.md)、[E65](memsoul-2.0-experiment-65-continual.md)

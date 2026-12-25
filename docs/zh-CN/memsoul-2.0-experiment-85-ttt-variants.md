# Mem-soul 2.0 E85：TTT 强变体与 validation 选型

2026 年 12 月 25 日 · 5 seeds · GPU · Protocol P1

## 1　目的

E84 只比较了 full-parameter Adam TTT 的两个学习率。本轮检查：

> T_local 的优势是否只是因为 TTT 太弱？

本轮加入：

- `full`：全部参数 Adam；
- `last`：只更新最后输出层（66 params）；
- `lastblock`：只更新最后一个 block + final LN + out（12,834 params）；
- `full_wd`：全部参数 AdamW + weight decay 0.01；
- 每个变体用独立 validation stream 选 lr；
- test 只评估一次。

## 2　协议

- P1 与 E84 相同：hidden context，3 modes，horizon=120，80 clean train episodes，30-episode test stream；
- validation：另一个 30-episode stream，seed+77；
- test：seed+33；
- 5 seeds；
- 选择标准：validation 的 clean/drift/return 平均 MSE；
- 参数/状态/时间记录。

## 3　结果（5 seeds 均值）

| TTT 变体 | 选中的 lr | 更新参数 | clean | drift | return |
|---|---:|---:|---:|---:|---:|
| full | 1e-4 | 29,570 | 0.01297 | 0.01424 | 0.01230 |
| last | 1e-3 | 66 | 0.01733 | 0.01845 | 0.01771 |
| lastblock | 3e-4 | 12,834 | 0.01625 | 0.01660 | 0.01349 |
| **full_wd** | 1e-4 | 29,570 | **0.01297** | **0.01423** | **0.01230** |

Validation 5/5 seeds 都选择了 `full_wd`；它的 test 与 full 几乎相同。
对照 T_local（E84）：clean 0.00573 / drift 0.00691 / return 0.00714。

## 4　发现

1. **在这组变体中，TTT 强变体没有超过 full TTT lr=1e-4。**
   - last：0.01733 / 0.01845 / 0.01771；
   - lastblock：0.01625 / 0.01660 / 0.01349；
   - full：0.01297 / 0.01424 / 0.01230；
   - full_wd：几乎与 full 相同。
2. **weight decay 0.01 没有明显改善。**
   说明当前的 TTT 退化不主要通过权重范数增长来解释。
3. **只更新最后层/最后 block 不够强。**
   虽然它们减少了更新参数，但性能明显落后于 full。
4. **T_local 仍然明显优于所有已测 TTT 变体。**
   0.00573 / 0.00691 / 0.00714 vs full TTT 0.01297 / 0.01424 / 0.01230。
5. **但还不能覆盖全部 TTT 强变体。**
   本轮还没有 LoRA、adapter、selective attention/FFN、其他 optimizer、不同 update budget 等。
6. **validation 选型没有选出更强的新变体。**
   5/5 选择 full_wd，但 test 与 full 相同；说明这批变体没有真正的额外收益。

## 5　与 goal 的关系

E85 部分回答了：

> T_local 的优势是否只是因为 full TTT 太弱？

目前答案是：

- 在这四个已测 TTT 变体中，full/last/lastblock/weight-decay 都不能追平 T_local；
- full TTT 的 lr 由 validation 选择，仍明显落后；
- 但 LoRA/其他 optimizer/更细的 selective 尚未覆盖，所以不能宣称“超越 TTT 类方法”。

## 6　下一步

- E86：residual 开关条件与 validation 选型；
- E87：EM/gate 归因；
- E88：noise/mask、K=4、非线性、闭环；
- E89：决定是否进入 integrated Activation Transformer；
- 如果后续时间允许，再补 LoRA/optimizer TTT。

## 7　文件

- 实验：`experiments/exp85_ttt_variants.py`
- 结果：`experiments/results/exp85_ttt_variants_seed*.json`
- 相关：[E84](memsoul-2.0-experiment-84-unified-benchmark.md)、[E64](memsoul-2.0-experiment-64-validation.md)、[共识计划](memsoul-2.0-consensus-design-and-v1-plan.md)

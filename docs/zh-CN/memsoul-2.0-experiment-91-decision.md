# Mem-soul 2.0 E91：v1 复核综合决策

2026 年 12 月 25 日 · 基于 E84–E90

## 1　决策问题

> 按共识设计逻辑，v1（1+1）已经完成重跑、归因、鲁棒性、闭环和成本对照；现在是否进入 integrated Activation Transformer 阶段？

## 2　结论

**决定：No-Go for immediate implementation；Conditional Go for integrated design spec.**

更直白地说：

> **v1（1+1）在合成任务上已经通过“值得继续研究”的门槛，但还没有通过“可以立即实现 integrated block”的门槛。**
>
> 下一步可以先写 integrated block 设计规格，但不应马上实现；先补齐 gate 稳健性、residual 选择、强 TTT 变体三项。

## 3　证据汇总

### 3.1 性能

E84 统一 P1（3 modes，horizon=120，5 seeds）：

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_shared | 0.02019 | 0.02564 | 0.01975 |
| **T_local** | **0.00573** | **0.00691** | **0.00714** |
| T_local oracle | 0.00555 | 0.00654 | 0.00701 |
| activation-only | 0.02092 | 0.02241 | 0.02187 |
| TTT lr=1e-4 | 0.01297 | 0.01424 | 0.01230 |

E88 鲁棒性中 T_local 在 noise/mask/K=4/nonlinear 都最好：

- noise：0.01419 / 0.01376 / 0.01565；
- mask：0.04459 / 0.02877 / 0.04411；
- K=4：0.00725 / 0.00938 / 0.00884；
- nonlinear：0.00643 / 0.00650 / 0.00695。

E89 闭环中：

- T_local final 0.06189；
- activation-only final 0.08666；
- T_only final 0.32413；
- TTT final 0.95679；
- oracle final 0.00720。

### 3.2 归因

E87 固定 head 初始化：

- selfsup EM gate acc 0.9289，true 0.9959，filter 0.9137；
- selfsup randomW gate 0.3775；
- selfsup EM performance 0.00603 / 0.00733 / 0.00736；
- randomW performance 0.01839 / 0.02248 / 0.01828；
- uniform 0.01758 / 0.02330 / 0.01767。

说明：

- **EM teacher 有实际作用**；
- selfsup EM gate 接近 true/oracle，但 gate 准确率不是完全稳定；
- filter teacher 明显弱于 selfsup EM。

E85 TTT 强变体：

- full lr=1e-4：0.01297 / 0.01424 / 0.01230；
- last：0.01733 / 0.01845 / 0.01771；
- lastblock：0.01625 / 0.01660 / 0.01349；
- full_wd：与 full 几乎相同；
- validation 5/5 选择 full_wd。

说明这批强变体没有追平 T_local，但仍缺 LoRA/optimizer。

E86 base 覆盖度：

- clean80 T_local 0.00574 / 0.00692 / 0.00714；
- clean160 T_only 有改善，但 T_local 仍好；
- clean80_drift80 中 T_local 部分变差，residual 收益收窄；
- validation 在本设置 5/5 选择 residual；这与 E82/E83 闭环选择失败不同。

E90 成本：

- params：T_only 29,570；T_local 29,699；activation-only 417；TTT 29,570；
- forward FLOPs：T_only 9,638,400；T_local 9,638,664；activation-only 5,832；
- latency：0.2109 / 0.2773 / 0.4863 / 1.5846 ms（activation-only / T_only / T_local / TTT）；
- T_local 约 1.75× T_only，TTT 约 5.71× T_only。

## 4　决策矩阵

| 维度 | 结论 | 依据 |
|---|---|---|
| 合成性能 | Pass | T_local 在 open-loop、noise、mask、K=4、nonlinear、closed-loop 都最好 |
| 因果/消融 | Pass | gate、residual、base T、EM teacher、TTT 对照均已做 |
| 预算/成本 | Pass with caveat | params/FLOPs 记录；latency 约 1.75× T_only；无 CPU/端侧 |
| gate 稳健性 | Partial | E87 2/5 选择 head init 下 1 个 seed gate 坍塌；EM 依赖仍在 |
| residual 选择 | Partial | open-loop validation 成功；closed-loop DAgger 选择失败（E83） |
| TTT 强度 | Partial | 已测 full/last/lastblock/wd；未测 LoRA/optimizer |
| 真实数据 | Not tested | DROID/ESC-50/Touch and Go/RH20T 仍暂停 |

## 5　为什么不是直接 Go

1. **EM 仍是 v1 的核心依赖。**
   E87 的 randomW teacher 控制显示：没有 EM，selfsup gate 退化。
   如果 integrated block 还要依赖 EM，那就只是把 1+1 藏进 block，不是全新的自然分工。
2. **gate 仍有初始化敏感性。**
   E87 一个 seed gate 坍塌；E70/E84/E87 的 gate accuracy 不完全一致。
3. **residual 选择还不是可靠机制。**
   open-loop validation 有时成功（E86），closed-loop DAgger 失败（E83）；
   E82 中 residual 甚至会变负。
4. **TTT 强变体还不完整。**
   没有 LoRA/adapter、selective attention/FFN、其他 optimizer、update budget 对照。
5. **真实数据仍未验证。**
   当前全部是合成 2D/3D 小系统；不能直接推出真实 world model 结论。
6. **latency 不是零。**
   T_local 约 1.75× T_only；实时场景需要明确预算。

## 6　为什么也不是 No-Go

- T_local 在 4 类鲁棒性 + 闭环 + 统一 P1 中都稳定优于 T_only；
- activation-only 在闭环里也很强，说明直接矩阵计算本身不是无意义基线；
- TTT 强变体没有追平，说明局部在线适应有实质优势；
- EM teacher 有明确作用，selfsup gate 接近 true/oracle；
- 参数/FLOPs 开销可控，T_local 仅多 0.003% forward FLOPs。

因此：

> **1+1 已通过“值得继续”验证，值得进入 integrated 设计讨论；但还不值得直接实现。**

## 7　进入 integrated 前的条件

至少补齐：

1. **gate 稳健性**：多初始化/多启动选择；或者明确接受 EM 依赖并写成设计前提；
2. **residual 开关条件**：在 open-loop/closed-loop 两种设置下都给出可复现的选择规则；
3. **TTT 强变体**：LoRA/adapter、selective、optimizer、update budget；
4. **真实数据**：需要用户明确解除暂停后做 smoke test；
5. **成本预算**：CPU/端侧、batch>1、真实 latency。

## 8　建议的后续路线

### 下一步（不实现 integrated block）

- E92：robust gate（多启动/初始化/去 EM）；
- E93：TTT LoRA/optimizer/update budget；
- E94：closed-loop validation selection；
- E95：真实数据 smoke（仅在用户解除暂停后）。

### 条件满足后

- 再写 integrated Activation Transformer 规格；
- 再做最小原型；
- 不对 v1 做“新架构”包装。

## 9　文件

- [E84 统一 P1](memsoul-2.0-experiment-84-unified-benchmark.md)
- [E85 TTT 变体](memsoul-2.0-experiment-85-ttt-variants.md)
- [E86 residual 开关](memsoul-2.0-experiment-86-residual-switch.md)
- [E87 EM/gate 归因](memsoul-2.0-experiment-87-gate-em-attribution.md)
- [E88 鲁棒性](memsoul-2.0-experiment-88-robustness.md)
- [E89 闭环核心](memsoul-2.0-experiment-89-closed-loop-core.md)
- [E90 成本](memsoul-2.0-experiment-90-cost-latency.md)
- [共识计划](memsoul-2.0-consensus-design-and-v1-plan.md)

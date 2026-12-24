# Mem-soul 2.0 E8：Hebbian/fast-weight baseline 与门控 baseline

2026 年 12 月 24 日 · M4 关键 baseline · 5 seeds

## 1　目的

在相同任务、相同固定表征、相同门控/局部修正机制下，比较共享算子的学习规则：

- **B-backprop**：\(A_k\) 由反向传播训练；
- **B-Hebbian**：\(A_k=\frac{1}{n_k}\sum_{(i,j)\in train} E_i E_j^\top\)（无梯度，Hebbian/fast-weight 线性联结）；
- **B-Hebbian raw**：不按样本数归一化的外层和，作为尺度控制；
- **B-dense / B-top1**：top-m 极端 baseline；
- **B-MH type router**（E3）：MoT/MoE-like 类型路由 baseline；
- **A**（E2）：表格型局部算子 baseline。

B-Hebbian 仍保留 B 的局部修正 \(\ell^{local}\) 与快痕迹（本实验聚焦共享算子的学习规则）。

## 2　结果（5 seeds，T=0.1, top4, 无 bias, delta 局部更新）

| 模型 | one-hop acc | one-hop target_p | static exception | local inrule acc | local exception acc | local target_p |
|---|---:|---:|---:|---:|---:|---:|
| B-backprop | 1.00 | 0.453 | 0.00 | 1.00 | 1.00 | 0.928 / 0.924 |
| B-Hebbian（归一化） | 0.89 | 0.290 | 0.01 | 1.00 | 1.00 | 0.968 / 0.968 |
| B-Hebbian（raw，scale=1） | 0.51 | 0.252 | 0.02 | 1.00 | 1.00 | 0.367 / 0.298 |
| B-dense（top_m=None） | 1.00 | 0.378 | 0.00 | 1.00 | 1.00 | — |
| B-top1 | 1.00 | 1.000 | 0.00 | 1.00 | 1.00 | — |
| B-MH type router（E3） | 0.85 | 0.301 | 0.00 | 1.00 | 1.00 | — |
| A（E2，表格） | 0.03 | 0.023 | 0.03 | 1.00 | 1.00 | — |

注：B-MH 的表中数字是静态 in-rule / target_p（E3 为 T=0.2、4 头共享 type router），其余 B 系列为 T=0.1 推荐设定；不同表之间的细节不完全同配置，已按各自最新报告标注。

## 3　发现

1. **归一化 Hebbian 是强 baseline。** 无梯度外层和就能达到 one-hop 0.89、局部学习后 in-rule/exception 1.00；局部 target_p 甚至略高于 B-backprop（0.968 vs 0.928）。说明在简单循环关系上，共享算子不必依赖反向传播；局部修正才是最终精度的主要来源。
2. **但 backprop B 的静态泛化更好**：one-hop 1.00 vs 0.89，target_p 0.453 vs 0.290。Hebbian 的优势是无需梯度，代价是静态泛化略弱。
3. **尺度/归一化是结构变量。** 未归一化的外层和 raw 在 gate 中过饱和，one-hop 只有 0.51；按样本数归一化后才恢复到 0.89。Hebbian baseline 必须同时报告归一化/尺度。
4. **top-1 是强 sparse baseline**：one-hop 1.00、target_p 1.00；top-4 的 target_p 0.453；dense 0.378。top-1 通过归一化制造高置信度，但在例外/多跳下需检查其稳健性（E6/E5 已显示 timer/top-1 的可组合性）。
5. **MoT/MoE-like 类型路由可以工作但不是最强**：B-MH type router 静态 0.85，低于单头 B；局部学习后 1.00。当前任务不需要多头/路由。
6. **A 表格型**仍然只能局部记忆，静态测试约 0.03；说明“只有局部修正、没有共享算子”不够。

## 4　结构修正与待办

- 原语的共享算子可以用 Hebbian 外层积学习，这为“输出贡献驱动的连接调整”提供了可行实现；但若追求静态泛化，反向传播 B 更好。
- 后续需要比较：Hebbian + 不同归一化/正则、Hebbian + local，以及更有干扰的多目标/序列任务，判断哪种共享学习规则更符合原语。
- M4 还缺：TTT/Titans-like、PathNet/HAT/RigL、独立外部查表 baseline；以及同一 \((source,type)\) 多目标干扰。这些留待下一轮。

## 5　文件

- 实验：`memsoul-2.0/experiments/exp08_hebbian.py`
- 结果：`memsoul-2.0/experiments/results/exp08_hebbian_*_seed*.json`
- 门控 baseline 结果：`memsoul-2.0/experiments/results/exp07_gate*_seed*.json`

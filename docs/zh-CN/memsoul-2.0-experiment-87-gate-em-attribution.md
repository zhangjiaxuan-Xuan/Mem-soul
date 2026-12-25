# Mem-soul 2.0 E87：EM / gate 归因

2026 年 12 月 25 日 · 5 seeds · GPU · Protocol P1

## 1　目的

在统一 P1 上比较不同 gate 监督来源，并检查 EM experts 作为 self-supervised teacher 的作用：

- true mode labels（诊断）；
- causal filter targets；
- self-supervised EM experts mixture MSE；
- self-supervised random experts（控制）；
- oracle；
- uniform gate；
- T_only。

所有模型使用同一 base T、同一 residual 更新规则、同一测试流。

## 2　设置

- P1：hidden context，3 modes，horizon=120，80 clean train，30-episode test stream；
- 5 seeds；
- 所有 learned heads 用相同初始化 seed，控制初始化差异；
- gate accuracy：permutation-matched；
- residual eta=0.2；
- random-expert teacher：\(W_{\text{rand}}\) 为同形状高斯矩阵，不使用 EM；
- uniform gate：\((1/3,1/3,1/3)\)。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_local_true | 0.00577 | 0.00698 | 0.00719 |
| **T_local_selfsup (EM)** | **0.00603** | **0.00733** | **0.00736** |
| T_local_filter | 0.00847 | 0.01044 | 0.01003 |
| T_local_selfsup_randomW | 0.01839 | 0.02248 | 0.01828 |
| T_local_oracle | 0.00555 | 0.00654 | 0.00701 |
| T_local_uniform | 0.01758 | 0.02330 | 0.01767 |

Gate accuracy：

| gate | matched accuracy |
|---|---:|
| true | 0.9959 |
| filter | 0.9137 |
| selfsup EM | 0.9289 |
| selfsup randomW | 0.3775 |
| oracle | 1.0000 |
| uniform | 0.3333 |

## 4　发现

1. **EM experts 作为 teacher 很关键。**
   - selfsup EM 0.00603 / 0.00733 / 0.00736；
   - selfsup randomW 0.01839 / 0.02248 / 0.01828；
   - 两者只差 teacher 是否经过 EM。
   - 没有 EM experts，gate 退化为接近 uniform/T_only 的水平。
2. **self-supervised EM gate 接近 true-label gate。**
   - selfsup 0.00603 / 0.00733 / 0.00736；
   - true 0.00577 / 0.00698 / 0.00719；
   - oracle 0.00555 / 0.00654 / 0.00701。
3. **filter teacher 较弱。**
   gate acc 0.9137，性能 0.00847 / 0.01044 / 0.01003，明显差于 selfsup EM。
4. **uniform gate 接近 T_only，说明 gate 本身有作用。**
   uniform 0.01758 / 0.02330 / 0.01767 vs T_only 0.02577 / 0.03526 / 0.02541。
5. **selfsup gate 仍有初始化敏感性。**
   本轮固定 head 初始化时 selfsup gate 平均 accuracy 0.9289；
   其中一个 seed 出现 gate 坍塌（0.6667），但性能仍接近 true。
   E70 在另一初始化下平均 accuracy 为 0.9963；E84 为 0.9965。
   因此 selfsup gate 的训练不是完全无初始化依赖的。
6. **filter 的 gate 准确率低于 selfsup 但性能也更差；**
   说明 gate 的因果/时间误差会转化为 residual 的分配误差。

## 5　结论

E87 支持：

> **EM experts 作为 self-supervised teacher 是有实际作用的；没有 EM 的随机 teacher 会明显退化。**
>
> **self-supervised EM gate 在性能上接近 true-label gate 和 oracle，但 gate 学习对初始化、K、teacher 仍有依赖。**

它不支持：

- 完全无监督/无 EM 的 claim；
- self-supervised gate 已经和 oracle 完全等价；
- gate 训练完全稳定。

## 6　下一步

- E88：noise/mask、K=4、非线性、闭环；
- E89：综合决策是否进入 integrated Activation Transformer；
- 补一个 robust gate 初始化/多启动选择实验，检查 E87 seed 的 gate 坍塌是否可通过训练预算/初始化解决。

## 7　文件

- 实验：`experiments/exp87_gate_em_attribution.py`
- 结果：`experiments/results/exp87_gate_em_attribution_seed*.json`
- 相关：[E70](memsoul-2.0-experiment-70-selfsup-gate.md)、[E69](memsoul-2.0-experiment-69-nolabel-gate.md)、[E72](memsoul-2.0-experiment-72-gate-stability.md)

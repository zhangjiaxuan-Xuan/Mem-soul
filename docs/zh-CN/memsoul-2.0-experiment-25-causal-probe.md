# Mem-soul 2.0 E25：同一激活条目的因果干预

2026 年 12 月 24 日 · 新 goal 第七轮 · 5 seeds

## 1　目的

对同一个局部激活条目 \((s,k,e)\) 做 clamp / ablate / perturb，观察它是否同时影响：

- **计算/路由**：第一跳是否选中 e；
- **记忆**：两跳后是否到达目标 \(e+shift_{k2}\)；
- **学习**：local 更新是否改变该条目与后续路径；
- **快痕迹**：h 是否改变结果。

## 2　设置

- B 单头，N=32,K=4,d=8，top4,T=0.1，无 bias；先在 one-hop 规则上训练。
- 对每个 (k1,k2) 组合各取 1 个 test 源；异常目标 e 与规则目标不同；两跳目标 \(e+shift_{k2}\)。
- baseline：对 e 做 20 trial local 学习；
- 干预：
  1. baseline；
  2. ablate local（e 条目置 0）；
  3. clamp high（e 条目置 +5）；
  4. clamp low（e 条目置 -5）；
  5. h activate / decay；
  6. perturb target（清空 local，改学另一个目标 e2）。
- 5 seeds，16 queries/seed。

## 3　结果（5 seeds）

| 干预 | final hard acc | first-hop gating acc | final target_p |
|---|---:|---:|---:|
| baseline（local 已学） | 0.988 | 1.000 | 0.415 |
| ablate local（0） | 0.150 | 0.150 | 0.042 |
| clamp high（+5） | 0.988 | 1.000 | 0.415 |
| clamp low（-5） | 0.000 | 0.000 | 0.017 |
| h activate | 0.988 | 1.000 | 0.415 |
| h decay | 0.988 | 1.000 | 0.415 |
| perturb learning target | 1.000 | 1.000 | 0.420 |

## 4　发现

1. **local activation 条目是因果耦合的。** 同一 \((s,k,e)\) 条目被前向 gate 读取、被 local 学习写入；ablate 它后，第一跳路由和两跳最终召回同时下降（1.000→0.150），clamp low 则降到 0。
2. **clamp high 与 baseline 相同**，说明当前 local 已经足够强，额外抬高没有更多收益。
3. **perturb learning target 改变路径。** 清空 local 后改学另一个目标 e2，第一跳和最终目标都随之改变；说明“学习改变激活状态，激活状态改变路由/记忆”的链条被因果触发。
4. **h 在 local 已学后不改变最终结果。** h activate/decay 的 score 与 baseline 相同；快痕迹的独立作用只在 local 不可用/短延迟时出现（E23）。
5. **这证明了“同一激活条目”能同时承载计算/路由与记忆**；但 fast trace 与 local 在强慢记忆下不是冗余的，而是依赖任务时间结构。

## 5　边界

- 只干预了局部条目；没有对跨类型/全局 A 做 clamp；没有做参数匹配的 split 对照，也没有多跳/序列/尺度。
- 由于 local 学习已经很强，h 的因果作用被掩盖；需要无 local 或短延迟探针（E23）。
- 这是因果干预的 first-pass，不是完整机制识别的全部。

## 6　下一步

- 参数/状态匹配的 unified vs split 对照；
- 对 A（共享）和 h 的单独因果干预，以及在 fast-only/短延迟条件下的 h 干预；
- 多因子/多头、多跳/序列/尺度；
- 继续缩小单元，保留真正有功能贡献的自由度。

## 7　文件

- 实验：`memsoul-2.0/experiments/exp25_causal_probe.py`
- 结果：`memsoul-2.0/experiments/results/exp25_causal_seed*.json`
- 相关：E19 联合能力、E22/E23 快慢、E24 拆分对照

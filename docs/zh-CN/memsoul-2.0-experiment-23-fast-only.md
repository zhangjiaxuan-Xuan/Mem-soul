# Mem-soul 2.0 E23：fast-only 能力探针（修正版）

2026 年 12 月 24 日 · 新 goal 第五轮 · 5 seeds

> 修正说明：初版 fast trace 重置把整行置 1，导致 fast-only 被误判为“完全无法覆盖共享先验”。修正为只重置目标边后，快痕迹可以在短延迟内独立承载新例外。

## 1　目的

E22 发现快慢在延迟 3 步时互补。这里测试**没有局部学习**时，纯 fast trace 能否独立承载新例外：

- 支持例外展示（给 target），但 local 更新关闭；
- 只靠 h 在延迟后召回；
- 训练 per-type gate \(\theta/T\)、shared/h 混合、h 衰减 \(\lambda\)；
- 共享 A 冻结。

## 2　设置

- one-hop cyclic，N=32,K=4,d=8；train/test 按源划分。
- 支持例外 16 条，base 查询 16 条；h 在支持边 \((s,t,y)\) 上重置为 1，随后衰减 D 步。
- 训练 delay=3；评估 delay=0,1,3,5,10；无 local。
- 5 seeds；20 个 test episode。
- 诊断：no-h 消融、手动高 h（mix_h=10, lambda=1.0）。

## 3　结果（5 seeds）

| delay | learned exception acc | initial exception acc | learned base acc |
|---:|---:|---:|---:|
| 0 | 0.989 | 1.000 | 1.000 |
| 1 | 0.972 | 1.000 | 1.000 |
| 3 | 0.958 | 0.807 | 1.000 |
| 5 | 0.777 | 0.623 | 1.000 |
| 10 | 0.059 | 0.064 | 1.000 |

- no-h ablation：exception 0.000；
- 手动高 h（mix_h=10, lambda=1.0）：exception 1.000；
- 训练得到：\(\lambda\)≈0.819、mix_h≈1.867、mix_shared≈1.099。

## 4　发现

1. **fast trace 可以在短延迟内独立承载新例外。** delay 0/1/3/5 的 exception accuracy 为 0.989/0.972/0.958/0.777；delay10 衰减到 0.059。
2. **训练改善了延迟 3 步的保留。** initial delay3 0.807 → learned 0.958；训练把 \(\lambda\) 学到约 0.819、mix_h 约 1.87。
3. **h 是目标边特异性的，不是整行广播。** 初版整行重置造成“无法覆盖”的假失败；修正后 additive h 足以在短时内覆盖共享先验。no-h 为 0，说明 h 是唯一来源。
4. **trade-off 明显：** 训练 delay=3 的 \(\lambda\) 导致 delay10 衰减到 0.06；要更长保留，需要更长训练延迟或更高 \(\lambda\)。这与“快痕迹是短时记忆”的定位一致。
5. **下一步**：在同一个训练目标里同时训练 local 与 h（E22 已显示互补），并做 fast/slow 时间尺度扫描；然后进入模块化拆分与因果干预。

## 5　文件

- 实验：`memsoul-2.0/experiments/exp23_fast_only.py`
- 结果：`memsoul-2.0/experiments/results/exp23_fast_only_seed*.json`
- 前一版：[E22](memsoul-2.0-experiment-22-fasttrace-training.md)

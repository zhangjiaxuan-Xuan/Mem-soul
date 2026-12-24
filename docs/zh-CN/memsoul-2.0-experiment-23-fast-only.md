# Mem-soul 2.0 E23：fast-only 能力探针（无局部学习）

2026 年 12 月 24 日 · 新 goal 第五轮 · 5 seeds

## 1　目的

E22 显示：在 one-hop 例外任务上 h 可训练但冗余。这里做一个**没有局部学习**的 fast-only 探针：

- 支持例外会展示（给入 target），但局部更新关闭（不训练、不使用 local）；
- 仅靠快痕迹 \(h\) 在延迟后召回例外；
- 训练 per-type gate \(\theta/T\)、shared/h 混合、h 衰减 \(\lambda\)；
- 共享 A 冻结。

## 2　设置

- 任务：one-hop cyclic，N=32,K=4,d=8；train/test 按源划分。
- 支持例外 16 条，base 查询 16 条；h 在支持边上重置为 1，随后衰减 D 步。
- 训练 delay=3；评估 delay=0,1,3,5,10。
- 无本地学习；只有 shared A + h + gate。
- 5 seeds；20 个 test episode。
- 额外诊断：把 mix_h 手动设到 10、lambda=1.0（高 h 诊断）。

## 3　结果（5 seeds）

| delay | learned exception acc | initial exception acc | learned base acc |
|---:|---:|---:|---:|
| 0 | 0.028 | 0.000 | 1.000 |
| 1 | 0.031 | 0.000 | 1.000 |
| 3 | 0.024 | 0.000 | 1.000 |
| 5 | 0.003 | 0.000 | 1.000 |
| 10 | 0.000 | 0.000 | 1.000 |

- no-h ablation（mix_h=0）：exception 0.000；
- 手动高 h（mix_h=10, lambda=1.0）：exception accuracy ≈0.038；
- 训练得到的参数：\(\theta\)≈0.899、T≈0.024、mix_shared≈1.543、mix_h≈1.647、\(\lambda\)≈0.781。

## 4　发现

1. **fast trace 不能独立覆盖强共享先验。** 即使把 mix_h 手动拉到 10、lambda=1，支持例外仍只有约 0.04 accuracy；shared A 的 base 目标仍然占据主导。
2. **根本原因：h 目前只是加到 logits 上。** 共享 A 已经对 base 目标给出高 gate，多个候选可能饱和；在归一化 gate 中，增加一个 h 项不足以让新目标胜出。h 需要**重置/竞争/抑制**机制，而不是只加一个正项。
3. **E22 的 h 冗余与 E23 的 h 不能独立工作一致。** h 只在 local/shared 已经支持目标时增强；它还没有成为独立快记忆。
4. **训练能学参数不等于能力成立。** 所有 h 参数都被训练到非零、lambda 学到约 0.78，但 fast-only 仍然失败；这是关键的反例，需要结构修正。
5. **这修正了原语的设计理解：** “快痕迹”不能只是 additive logit；它必须能改写激活分布（reset/override/winner-take-all），否则无法承担短时新关联。

## 5　下一步

- 计算逻辑设计 v1：让 fast trace 具备 reset/override 能力（例如归一化 fast 读出、行级抑制/竞争，或多路路由中的 fast 通道）；用 fast-only 探针重测；
- 再与 local/h 联合训练，看快慢是否自然分工；
- 模块化拆分对照与因果干预；
- 多因子/多头、多跳/序列/尺度。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp23_fast_only.py`
- 结果：`memsoul-2.0/experiments/results/exp23_fast_only_seed*.json`
- 前一版：[E22](memsoul-2.0-experiment-22-fasttrace-training.md)

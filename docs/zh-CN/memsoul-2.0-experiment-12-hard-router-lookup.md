# Mem-soul 2.0 E12：PathNet/HAT-like hard routing 与外部查表 baseline

2026 年 12 月 24 日 · M4 结构 baseline · 5 seeds

## 1　目的

补齐两类结构 baseline：

1. **PathNet/HAT-like hard routing**：共享多头 B-MH，用 type router 的 top-1 hard 头选择（straight-through），模拟硬路径/硬注意力选择；
2. **外部查表**：精确存储 train \((source,type)\to target\) 的 key-value 表，用作记忆上界对照，不作为模型能力。

说明：完整 PathNet/HAT 是多任务/模块级方法；RigL 是稀疏权重训练。这里只实现与“类型化局部激活”最接近的结构 analog；完整方法留作后续独立研究。

## 2　设置

- 任务：E2/E7 的 one-hop 循环 + 例外；\(N=32,K=4,d=8\)，test_frac=0.3，exception_frac=0.5。
- 硬路由：4 头、共享 A、type router、straight-through hard top-1；1000 epoch；top-4、T=0.1；无 bias。
- 外部查表：显式 table，不训练；test 行缺失时用 uniform；local 学习把 test 条目写入 table。
- 5 seeds。

## 3　结果（5 seeds）

### 3.1 硬路由 B-MH

| 模型 | static in-rule acc / target_p | static exception | local in-rule acc / target_p | local exception acc / target_p |
|---|---:|---:|---:|---:|
| B 单头（E7） | 1.00 / 0.453 | 0.00 | 1.00 / 0.928 | 1.00 / 0.924 |
| B-MH soft type router（E3） | 0.85 / 0.301 | 0.00 | 1.00 / 0.710 | 1.00 / 0.650 |
| B-MH hard type router（straight-through） | 0.56 / 0.287 | 0.01 | 1.00 / 0.682 | 1.00 / 0.620 |

### 3.2 外部查表

| 条件 | accuracy | target_p |
|---|---:|---:|
| train 精确查表 | 1.00 | 1.00 |
| static in-rule | 0.01 | 0.031 |
| static exception | 0.07 | 0.031 |
| local in-rule | 1.00 | 1.00 |
| local exception | 1.00 | 1.00 |

## 4　发现

1. **硬路由比 soft router 更脆。** 直接（straight-through）hard top-1 头选择静态 in-rule 只有 0.56，低于 soft type router 0.85，更低于单头 B 1.00；局部学习后可以恢复到 1.00，但 target_p 也低于 B。
2. **硬选择不是必需结构。** 当前类型关系只需要单头共享算子；硬路径/硬注意力在单关系任务上没有优势，反而降低静态泛化。
3. **外部查表只能记忆、不能泛化。** train 查表 1.00，但 held-out 源静态 0.01；局部学习后 1.00。它证实“只有局部存储、没有共享算子”不足以泛化，也说明 A 表格型/外部查表属于同一类下限。
4. **RigL/PathNet/HAT 的完整实现与当前原语的关系需要区分。** 当前原语的关键是激活路径的局部性；PathNet/HAT 更偏模块/任务路由，RigL 更偏权重稀疏。已有 B-MH soft/hard router、top-m/dense/hard 路径和 top-m 稀疏扫描覆盖了这些结构 analog，但没有做完整算法复现。
5. **结构修正**：默认仍用单头 B；多头/硬路由仅作为多关系、多目标、多跳等复杂任务的候选；外部表不能作为主模型。

## 5　文件

- 模型：`memsoul-2.0/src/tlan_multihead.py`（新增 hard_router，straight-through）
- 实验：`memsoul-2.0/experiments/exp03_bmh.py`（--hard_router）、`memsoul-2.0/experiments/exp12_lookup.py`
- 结果：`memsoul-2.0/experiments/results/exp13_hardrouter_*`、`exp12_lookup_*`

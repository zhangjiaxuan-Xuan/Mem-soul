# Mem-soul 2.0 E14：bias/正则扫描（weight decay）

2026 年 12 月 24 日 · M4 结构扫描 · 5 seeds

## 1　目的

补齐“bias/正则”结构变量：

- bias：E2 已比较（带 bias 的共享算子过拟合，in-rule 0.10 vs 无 bias 1.00）；
- 正则：这里扫描共享算子 A 的 weight decay。

## 2　设置

- 构造 B，推荐设定：top_m=4、T=0.1、theta=0.5、timer、无 bias、delta 局部更新。
- 任务：E2/E7 的 one-hop 循环 + 例外；N=32、K=4、d=8。
- weight decay：0、1e-4、1e-3、1e-2、0.1；5 seeds；训练 500 epoch。
- 指标：one-hop、static exception、局部学习、2-hop same soft/hard。

## 3　结果（5 seeds）

| weight_decay | one-hop acc | one-hop target_p | static exception | local in-rule/exception | 2-hop same soft | 2-hop hard |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.00 | 0.453 | 0.00 | 1.00 / 1.00 | 1.00 | 1.00 |
| 1e-4 | 1.00 | 0.453 | 0.00 | 1.00 / 1.00 | 1.00 | 1.00 |
| 1e-3 | 1.00 | 0.453 | 0.00 | 1.00 / 1.00 | 1.00 | 1.00 |
| 1e-2 | 1.00 | 0.450 | 0.00 | 1.00 / 1.00 | 1.00 | 1.00 |
| 0.1 | 0.99 | 0.416 | 0.00 | 1.00 / 1.00 | 0.935 | 0.985 |

## 4　发现

1. **轻/中 weight decay 对当前任务无影响**：0 到 1e-2 的 one-hop、局部学习、2-hop 都是 1.00；target_p 基本不变。
2. **强 weight decay（0.1）开始伤害共享算子**：one-hop 0.99、target_p 0.416、2-hop soft 0.935/hard 0.985；局部学习仍能修复到 1.00。
3. **bias/正则的联合结论**：bias 会过拟合（E2），weight decay 不是必需的默认项；在当前规模/任务下无正则（或很轻的正则）即可。更大的数据/任务可能需要另行扫描。
4. 当前推荐结构不需要额外 weight decay；保持无 bias、无强正则的共享算子 + 逐边局部修正。

## 5　文件

- 实验：`memsoul-2.0/experiments/exp05_scan.py`（新增 `--weight_decay`）
- 结果：`memsoul-2.0/experiments/results/exp14_wd*_seed*.json`

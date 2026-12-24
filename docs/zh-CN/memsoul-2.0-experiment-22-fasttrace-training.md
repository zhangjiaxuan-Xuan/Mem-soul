# Mem-soul 2.0 E22：可训练 fast trace 与快慢协同（修正版）

2026 年 12 月 24 日 · 新 goal 第四轮 · 5 seeds

> 修正说明：初版 E22/E23 的 `h` 重置用了“整行置 1”而不是“目标边置 1”，导致 fast trace 变成与目标无关的广播高亮；初版“h 冗余/无法覆盖”的结论不成立。这里记录修正后的结果。

## 1　目的

在 E21（共享 A + gate + eta + mix）基础上加入快痕迹 \(h\)：

- 可训练 per-type 衰减 \(\lambda\)、h 混合权重、h 在激活边上的重置；
- 训练支持例外后延迟 3 步再查询；
- 检查 h 与 local 如何协同，及快/慢消融后的行为。

## 2　设置

- 任务同 E21：one-hop，N=32,K=4,d=8；train/test 按源划分。
- 支持例外 16 条，base 查询 16 条；1 步 local 更新；随后 h 在激活边上衰减 3 步；查询。
- 可训练：A、gate \(\theta/T\)、局部更新率 \(\eta\)、shared/local/h 混合、h 衰减 \(\lambda\)。
- h 在支持边 \((s,t,y)\) 上重置为 1，而不是整行；之后按 \(\lambda\) 衰减。
- 5 seeds；20 个 test episode；初始参数 vs 训练后。

## 3　结果（5 seeds）

| 条件 | exception accuracy | base accuracy |
|---|---:|---:|
| initial | 1.000 | 1.000 |
| learned（local+h） | 1.000 | 1.000 |
| fast-only ablation（eta=0，只留 h） | 0.377 | 1.000 |
| slow-only ablation（mix_h=0，只留 local） | 0.598 | 1.000 |

训练得到的参数：

| 参数 | 均值 | 范围 |
|---|---:|---|
| \(\theta\) | 0.828 | 0.802–0.860 |
| \(T\) | 0.024 | 0.023–0.024 |
| \(\eta\) | 0.467 | 0.451–0.486 |
| mix_shared | 0.901 | 0.881–0.950 |
| mix_local | 1.363 | 1.334–1.399 |
| mix_h | 1.439 | 1.406–1.477 |
| \(\lambda\) | 0.732 | 0.724–0.740 |

## 4　发现

1. **在延迟 3 步时，h 与 local 都不是冗余的。** local+h 为 1.000；只留 h 为 0.377；只留 local 为 0.598；两者合起来才到 1.000。说明快慢是互补的，不是快可被慢完全替代，也不是慢可被快完全替代。
2. **训练学到了快慢分工参数。** \(\lambda\approx0.732\)、mix_h≈1.439、mix_local≈1.363、\(\eta\)≈0.467；共享权重约 0.90。
3. **初版“h 冗余”是 bug 导致的假结论。** 初版把 h 整行置 1，导致 fast trace 不指向具体目标；修正为只重置目标边后，h 的独立作用出现。
4. **当前仍是 one-hop、1 步 local、3 步延迟。** 没有多步 local、多目标冲突、模块化拆分、因果干预、多跳/序列表征。

## 5　下一步

- fast-only 探针（无 local）验证 h 独立承载短时记忆（E23）；
- 训练更长的延迟/多步 local，检查快慢曲线与自然分工；
- 模块化拆分对照与因果干预；
- 多因子/多头与多跳/序列/尺度。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp22_meta_fasttrace.py`
- 结果：`memsoul-2.0/experiments/results/exp22_meta_ft_seed*.json`
- 前一版：[E21](memsoul-2.0-experiment-21-joint-dynamics.md)
- fast-only 探针：[E23](memsoul-2.0-experiment-23-fast-only.md)

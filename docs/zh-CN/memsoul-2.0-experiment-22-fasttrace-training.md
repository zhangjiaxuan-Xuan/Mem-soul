# Mem-soul 2.0 E22：可训练 fast trace 与快慢角色消融

2026 年 12 月 24 日 · 新 goal 第四轮 · 5 seeds

## 1　目的

在 E21（共享 A + gate + eta + mix 联合训练）基础上加入快痕迹 \(h\)：

- 可训练 per-type 衰减 \(\lambda\)、h 混合权重、h 重置；
- 训练支持例外后延迟 3 步再查询；
- 检查训练是否让 h 承担快记忆角色，以及快/慢消融后的行为。

## 2　设置

- 任务同 E21：one-hop，N=32,K=4,d=8；train/test 按源划分。
- 支持例外 16 条，base 查询 16 条；1 步 local 更新；随后 h 衰减 3 步；查询。
- 可训练：A、gate \(\theta/T\)、局部更新率 \(\eta\)、shared/local/h 混合、h 衰减 \(\lambda\)。
- 5 seeds；20 个 test episode；初始参数 vs 训练后。

## 3　结果（5 seeds）

| 条件 | exception accuracy | base accuracy |
|---|---:|---:|
| initial | 0.058 | 1.000 |
| learned（local+h） | 1.000 | 1.000 |
| fast-only ablation（eta=0，只留 h） | 0.000 | 1.000 |
| slow-only ablation（mix_h=0，只留 local） | 1.000 | 1.000 |

学到的参数：

| 参数 | 均值 | 范围 |
|---|---:|---|
| \(\theta\) | 0.782 | 0.739–0.845 |
| \(T\) | 0.022 | 0.021–0.024 |
| \(\eta\) | 0.669 | 0.648–0.717 |
| mix_shared | 0.848 | 0.819–0.880 |
| mix_local | 1.730 | 1.695–1.807 |
| mix_h | 0.642 | 0.616–0.683 |
| \(\lambda\) | 0.447 | 0.434–0.468 |

## 4　发现

1. **h 的动力学可以被训练。** 训练得到 \(\lambda\approx0.45\)、mix_h≈0.64；所有内部参数都由训练学到，不是固定 0.9。
2. **但在当前任务上 h 是冗余的。** local+h 与 slow-only（mix_h=0）都 1.000；fast-only（eta=0，只留 h）在延迟 3 步后为 0.000。说明当前 one-hop 例外任务几乎完全由慢速局部记忆承担，h 没有独立必要性。
3. **这不是 h 无效，而是任务没有要求快记忆。** 支持例外有明确 target、local 更新 1 步即可学会，延迟后 local 仍在；h 衰减后自然不再需要。要验证 fast trace 的独立作用，需要**没有局部监督/局部学习不可用**的瞬态线索任务，或局部学习被限制的场景。
4. **训练把 h 混合权重保留在非零值**，但没有改变最终 accuracy；这说明元目标不能自动强制每个自由度都有功能，需要设计专门的能力探针。
5. **目前仍未做**：模块化拆分、因果干预、多尺度/多跳/序列。

## 5　下一步

- 设计 fast-only 能力探针：瞬态线索、延迟召回、无局部 target；看 h 是否能独立承担记忆；
- 模块化拆分对照与因果干预（同一激活条目的 clamp/ablate/perturb）；
- 多因子/多头、多跳/序列/尺度；
- 继续循环，直到各内部自由度有可验证角色或确认某些是冗余的、应简化。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp22_meta_fasttrace.py`
- 结果：`memsoul-2.0/experiments/results/exp22_meta_ft_seed*.json`
- 前一版：[E21](memsoul-2.0-experiment-21-joint-dynamics.md)

# Mem-soul 2.0 E36：用 load-balance / diversity 辅助损失打破 expert 对称性

2026 年 12 月 24 日 · 目标域验证第九轮 · 5 seeds

## 1　目的

E35 随机初始化 joint 训练时 experts 没有分化（oracle gate 的 MSE 仍 0.157）。本轮尝试用辅助损失解决：

- **load balance**：最小化平均 gate 的平方和，鼓励所有 expert 被使用；
- **diversity**：最小化 expert 权重之间的余弦相似度平方；
- 仍不使用 mode 标签，仍用预测 MSE。

## 2　设置

- 连续切换线性动力学；无 cue；隐藏 mode；3 experts；raw-input recurrent router。
- E35 模型；expert 随机初始化；joint 训练 100 epochs；5 seeds（λ_bal=0.01）。
- 另做 seed0 网格：λ_bal/λ_div 不同组合。
- 指标：MSE、context acc、oracle gate（用训练后的 experts）。

## 3　结果

### 5 seeds（λ_bal=0.01, λ_div=0）

| 模型 | all MSE | context acc |
|---|---:|---:|
| oracle gate（训练后 experts） | 0.1598 | — |
| learned_router | 0.0564 | 0.423 |
| no memory | 0.0838 | — |
| shared W | 0.0648 | — |

### seed0 网格

| λ_bal | λ_div | oracle MSE | learned MSE | ctx acc |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.1822 | 0.0669 | 0.417 |
| 0 | 0.001 | 0.2344 | 0.0666 | 0.409 |
| 0.01 | 0 | 0.1898 | 0.0690 | 0.367 |
| 0.1 | 0.01 | 0.2583 | 0.0639 | 0.205 |

## 4　发现

1. **load-balance/diversity 没有打破专家对称性。** 5 seeds 下 oracle gate 仍 0.1598，learned 0.0564/0.423；与 E35 随机（0.0554/0.431）基本相同。
2. **更强辅助损失反而更差。** seed0 中 λ_bal=0.1, λ_div=0.01 使 context acc 降到 0.205、oracle MSE 升到 0.258；gate 被压向均匀，expert 仍未获得 mode 专化。
3. **gate 均匀不等于 expert 分化。** load balance 只保证“都被使用”，不保证“分别学到不同 mode”；diversity 也只作用在权重相似度，不能替代真实上下文监督。
4. **因此仍需更强的机制：** EM 式交替（推断→重拟合 expert）、明确 curriculum（先 mode-label warmup 再隐藏测试）、结构先验/可辨识性、或直接接受部分监督。
5. **当前最有效的路径仍是 E34：** 有 mode 信息的 ridge expert 初始化 + 学出来的 raw router；单纯随机初始化 + 预测 loss 不成立。

## 5　下一步

- 试 **EM** 式：E-step 用 router/context 后验软分配，M-step 用软标签拟合 experts；
- 或明确 **curriculum**：mode-label expert warmup → hidden-context router → 小学习率 joint；
- 如果必须完全无标签，则需要额外的可辨识性/对比损失，且要重新检验；
- 之后再做非线性/高维、漂移、闭环、多任务。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp36_joint_aux.py`
- 结果：`memsoul-2.0/experiments/results/exp36_aux_bal_seed*.json`
- 相关：[E35](memsoul-2.0-experiment-35-joint-experts.md)

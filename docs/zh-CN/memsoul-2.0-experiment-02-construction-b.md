# Mem-soul 2.0 E2：构造 A 与构造 B 的 Level-1 对比

2026 年 12 月 24 日 · 探索性实验报告 · 5 seeds

## 1　目的

比较两种候选系统构造，看哪一个最适合验证“类型化局部激活算子”这一原语：

- **构造 A**：类型化局部激活图（每个 \((source,type)\) 一行独立的 \(r\)，没有共享算子）；
- **构造 B**：共享类型化门控注意力 + 局部记忆（共享双线性算子 \(A_k\) 由反向传播初始化；局部修正 \(\ell^{\mathrm{local}}\) 和快痕迹 \(h\) 在推理期更新）。

核心问题：能否在不新增神经元、不训练表征、不使用外部存储的条件下，让共享算子泛化已学关系，同时用局部修正和快痕迹学习新关联/例外。

## 2　设置

- 环境：`/home/x/anaconda3/envs/Emu3p5/bin/python`，PyTorch 2.8.0+cu128，CPU。
- 代码：`memsoul-2.0/src/tlan.py`、`tlan_shared.py`、`tasks.py`、`experiments/exp02_compare.py`。
- 任务：固定 \(N=32\) 个概念、\(M=4\) 个关联类型、\(d=8\) 固定 circular embeddings；每个类型的 in-rule 目标是循环平移 shift \(\in\{1,2,3,5\}\)。
- 划分：test_frac=0.3；test 再分成 in-rule（遵循循环关系）与 exception（随机目标，只能靠局部学习）；exception_frac=0.5。
- 门控：\(\theta=0.5, T=0.2\)，top-\(m=4\)，输出归一化；快痕迹 \(\lambda_h=0.9\)，局部 delta \(\eta_r=0.2\)。
- A：表格 \(r\) 的 train 行由反向传播训练（300 epoch），测试行局部学习 20 trial。
- B：共享 \(A_k\)（无 bias 主结果）在 train 上训练 500 epoch；测试时共享部分冻结，局部修正 20 trial。
- Seeds：0–4；报告均值。

命令示例：

```bash
cd memsoul-2.0
/home/x/anaconda3/envs/Emu3p5/bin/python experiments/exp02_compare.py \
  --mode B_local --seed 0 --no_bias --epochs 500 --lr 0.02 \
  --output experiments/results/exp02_B_local_seed0.json
```

## 3　结果（5 seeds）

### 3.1 主要对比

| 模型/条件 | in-rule acc | in-rule target_p | exception acc | exception target_p |
|---|---:|---:|---:|---:|
| A train 后静态 | 0.03 | 0.023 | 0.03 | 0.023 |
| A 局部学习后 | 1.00 | 0.830 | 1.00 | 0.830 |
| B 静态（无 bias） | 1.00 | 0.306 | 0.00 | 0.019 |
| B 共享 + 局部学习 | 1.00 | 0.718 | 1.00 | 0.657 |
| B 静态（dense softmax） | 1.00 | 0.189 | 0.00 | 0.024 |
| B 静态（带 bias） | 0.10 | 0.166 | 0.04 | 0.032 |
| B 静态（tie_types，无 bias） | 0.25 | 0.150 | 0.06 | 0.037 |

### 3.2 局部性、消融与快痕迹

- **局部性**：B 推理期局部学习只改变 test 源行；未激活源行的最大改变量为 0。
- **exception 路径消融**：真实局部路径消融后 exception accuracy ≈0.11、target_p ≈0.06；随机局部路径消融后 ≈1.00、target_p ≈0.63。
- **快痕迹（B_fast）**：base 时 exception acc 0.00；单次激活后 0.49；衰减 10 步后 0.05；再次激活后 0.49；in-rule 始终 1.00。

## 4　发现

1. **构造 A 证实了局部学习、快痕迹和路径消融，但不能泛化。** train 行反向传播后，未见 \((source,type)\) 行静态准确率约 0.03；必须逐行局部学习才能达到 1.00。A 适合作为机制诊断，不是“完整算子”。
2. **构造 B 的共享算子能泛化。** 无 bias 时，in-rule 测试准确率 1.00；exception 为 0（共享算子不知道例外）。这说明共享双线性算子是有效的完整算子候选。
3. **局部修正能学习例外/新连接。** B 在测试期做局部 delta 后，exception 准确率从 0 到 1.00，且 in-rule 仍为 1.00；真实局部路径消融使 exception 失效，随机消融不影响。这支持“推理期局部学习建立新连接”。
4. **bias 会过拟合。** 带 bias 的共享算子在小 train 上过拟合：in-rule 0.10，远低于无 bias 1.00。共享算子的参数化需要约束/正则化，bias 不是无条件有益。
5. **稀疏门控提升了目标概率，但不改变 accuracy。** 在同样共享算子的静态测试中，top-4 门控的 target_p 0.306，dense softmax 0.189；accuracy 都是 1.00。稀疏化让分布更集中，但当前任务中两者都能选对。
6. **快痕迹在 B 中也表现为短时偏好。** 单次激活能把共享算子不知道的 exception 从 0 提到 0.49，衰减后退回，再激活恢复；它不是长期连接，而是短时激活记忆。
7. **类型维度是必要的。** 若把 4 个类型的共享算子绑成一个（tie_types），in-rule 准确率从 1.00 降到 0.25；不同的循环平移需要不同的 \(A_k\)/类型化激活算子。

## 5　解读

- **B 比 A 更适合验证原语**：它同时展示了“共享完整算子（反向传播初始化）”“局部激活矩阵/修正（推理学习）”“快痕迹（短时偏好）”，而且不增加神经元/表征，不使用外部 store。
- **r/h/G 四重角色在 B 中都有对应**：共享 \(A_k\) 提供可泛化连接；局部 \(\ell^{local}\) 提供推理期局部学习；\(h\) 提供快痕迹/衰减/重置；门控 \(G\) 提供稀疏路由和 top-\(m\) 选择。
- **训练/推理双路径**：共享算子在训练期通过反向传播学习；推理期只更新局部修正/快痕迹。这对应作者所说的“初始化用反向传播，inference 可局部学习”。

## 6　限制

- 任务为合成循环关系，B 只使用了固定 circular embeddings 和单头双线性算子；还不是 Transformer 多头/MoT 结构。
- top-\(m\) 归一化导致 in-rule target_p 偏低（候选分数接近）；accuracy 不能完全反映置信度。
- 类型私有 vs tie_types 已经做了 5-seed 消融；结果支持类型维度，但更大的类型集合/更复杂的类型关系仍需验证。
- bias 的过拟合只在小 train 上观察到；更大数据/正则化下可能不同。
- 未做多跳路径、序列记忆、深度组合；这些是下一阶段。
- 只用了随机目标例外，尚未测试更结构化的“新关系类型”或“新概念组合”。

## 7　下一步

1. **构造 B 的多头/Transformer 版本**：把 \(A_k\) 嵌入多头门控注意力，比较 sparse gated attention 与 softmax/MoT；检查同一算子能否保留任务性能并减少活跃路径。
2. **多跳与序列**：把激活路径从单跳扩展到多跳，检验路径长度、衰减、再激活。
3. **更难的例外**：结构化新关系/多目标/部分线索，避免 exception 过易。
4. **快痕迹实验的完整 5-seed 对照**：B_fast 已经跑了 5 seeds；后续可加入 `no-H` 与 `H-only` 对照。

## 8　文件

- 代码：`memsoul-2.0/src/tlan_shared.py`、`memsoul-2.0/experiments/exp02_compare.py`
- 结果：`memsoul-2.0/experiments/results/exp02_*_seed*.json`
- 构造 A pilot：[E1 pilot](memsoul-2.0-experiment-01-pilot.md)
- 数学规格：[memsoul-2.0-math-spec.md](memsoul-2.0-math-spec.md)

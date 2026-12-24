# Mem-soul 2.0 E24：模块化拆分对照

2026 年 12 月 24 日 · 新 goal 第六轮 · 5 seeds

## 1　目的

对照“统一激活门”与“模块化拆分”：

- 统一版（E22）：计算/记忆/快痕迹先在同一个 logits 中相加，再过一个共享门控；
- 拆分版（本轮）：计算、记忆、快痕迹各有一个独立 gate/readout，再用一个 input-dependent router 混合；
- 局部学习更新 memory 模块自己的输出 \(p_M\)，而不是最终混合输出；
- 测试：拆分版是否也能完成 joint capability；如果也能，则“统一 gate 必需”这一强主张不成立，应把“统一性”收窄到激活系统层面。

## 2　模型

- 计算模块：shared A → \(p_C\)；
- 记忆模块：local L → \(p_M\)；
- 快痕迹模块：h → \(p_H\)；
- Router：输入为每个查询行的 `[max local, max h]`，per-type 线性层 + softmax，输出三模块权重；
- 最终 \(p=r_C p_C+r_M p_M+r_H p_H\)；
- 局部更新：\(L\leftarrow L+\eta(y-p_M)\)；
- 共享 A 冻结；meta 训练 per-module gate、router、eta、lambda。
- 5 seeds；N=32,K=4,d=8；train/test 按源划分；支持例外 16，base 16，1 步 local，delay 3，评估 delay 0/3/5/10。

## 3　结果（5 seeds）

| delay | initial exception acc | learned exception acc | learned base acc | learned router memory |
|---:|---:|---:|---:|---:|
| 0 | 0.000 | 1.000 | 1.000 | 0.524 |
| 3 | 0.000 | 1.000 | 1.000 | 0.528 |
| 5 | 0.000 | 1.000 | 1.000 | 0.527 |
| 10 | 0.000 | 1.000 | 1.000 | 0.516 |

- no-local 消融（eta=0）：exception 0.000；
- no-h 消融（lambda=0）：exception 1.000；
- 训练得到 \(\eta≈1.119\)、\(\lambda≈0.863\)；
- 可训练动态参数 68（shared A 冻结），unified E22 约 284（A 可训练）——参数预算未严格对齐。

## 4　发现

1. **模块化拆分也能完成 joint capability。** 独立 gate + router 的拆分版在 delay 0/3/5/10 都 exception 1.000、base 1.000。
2. **拆分版主要靠 local memory，h 没被 router 用起来。** no-local 0.000，no-h 1.000；router memory 约 0.52。h 在 split 里未成为必要因素。
3. **“统一 gate 必需”不成立。** 独立 gate + router 版本也能完成任务；因此不能把“激活系统核心”误写成“必须单一共享 gate”。
4. **统一版仍有差异：** E22 中 fast-only 0.377、slow-only 0.598，h/local 互补；split 中 local 单独 1.000，h 未被使用。这说明结构差异会改变快慢分工，需要在同一任务上继续比较。
5. **参数预算未严格匹配。** 本实验 split 动态参数 68，unified E22 训练 A 时约 284；下一步要做参数/状态/计算匹配的对照，避免把容量差异误读为结构差异。

## 5　下一步

- 参数/状态匹配的 split vs unified 对照；
- 因果干预：对同一激活条目 clamp/ablate/perturb，观察计算/记忆/学习/路由/快痕迹是否联动；
- 调整 split 的 router 特征或共享 gate，避免“h 未被使用”只是因为 router 设计；
- 多因子/多头与多跳/序列/尺度。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp24_split_control.py`
- 结果：`memsoul-2.0/experiments/results/exp24_split_seed*.json`
- 统一版对照：[E22](memsoul-2.0-experiment-22-fasttrace-training.md)

# Mem-soul 2.0 E21：联合训练共享算子与内部动力学

2026 年 12 月 24 日 · 新 goal 第三轮 · 5 seeds

## 1　目的

E20 冻结了共享 A，只训练内部动力学。本轮把共享 A 也放进元训练目标：共享算子、gate \(\theta/T\)、局部更新率 \(\eta\)、共享/局部混合权重全部由训练得到。

## 2　设置

- 任务同 E20：one-hop 循环关系，N=32,K=4,d=8，train/test 按源划分。
- 预训练 B 共享 A（500 epoch）；元训练时不冻结 A。
- 可训练：A、per-type gate \(\theta/T\)、\(\eta\)、共享/局部混合权重。
- 元训练 episode：16 条 train 支持例外 + 16 条 base 查询；1 步可微 local delta；300 iter；5 seeds。
- 评估：held-out test 源，1 步 local update；初始参数 vs 元训练后的参数。
- 仍无 fast trace \(h\)；无模块化拆分对照。

## 3　结果（5 seeds）

| 参数/指标 | initial | learned |
|---|---:|---:|
| exception accuracy（1 步） | 0.058 | **1.000** |
| base accuracy | 1.000 | 1.000 |
| \(\theta\) | 0.500 | 0.778 |
| \(T\) | 0.100 | 0.022 |
| \(\eta\) | 0.200 | 0.675 |
| mix_shared | 1.000 | 0.853 |
| mix_local | 1.000 | 1.739 |

5 seeds 范围：\(\theta\) 0.723–0.858，T 0.021–0.025，\(\eta\) 0.647–0.715，mix_shared 0.823–0.895，mix_local 1.691–1.802。

## 4　发现

1. **共享 A 与内部动力学可以联合训练。** initial exception 0.058 → learned 1.000，base 保持 1.000。
2. **训练继续把局部通道调得更重、门控更锐、更新率更高。** 与 E20（A 冻结）方向一致：T 更锐、\(\eta\) 更高、mix_local 更大；共享权重降到约 0.85。
3. **这不是最终单元。** 仍是共享/局部两因子；没有 fast trace、没有多因子、没有拆分对照、没有多跳/序列/尺度；元目标仍是 1-step one-hop。
4. **目前自动化和可训练自由度在增加：** A、gate、更新率、混合权都已由训练获得；下一步是把 fast trace 的时间常数/混合也交给训练。

## 5　下一步

- 加入 fast trace \(h\)：可训练衰减/混合/重置，测试带延迟的短时记忆；
- 模块化拆分对照：四角色拆成独立参数/模块，匹配预算；
- 因果干预：同一激活条目的 clamp/ablate/perturb 是否同时影响计算/记忆/学习/路由；
- 多因子/多头与多跳/序列/尺度检验。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp20_meta_core.py`（`--train_A`）
- 结果：`memsoul-2.0/experiments/results/exp21_joint_meta_seed*.json`
- 前一版本：[E20](memsoul-2.0-experiment-20-meta-dynamics.md)

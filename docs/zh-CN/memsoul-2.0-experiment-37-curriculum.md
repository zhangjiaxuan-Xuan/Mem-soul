# Mem-soul 2.0 E37：supervised expert warmup + hidden router 的 curriculum

2026 年 12 月 24 日 · 目标域验证第十轮 · 5 seeds

## 1　目的

E35/E36 显示：随机初始化、仅用预测 MSE 的 joint 训练不能分化 experts。本轮改用明确的 curriculum，检查“所有参数都训练”在**有 mode 标签 warmup** 时能否成立：

1. **Stage 1**：experts 用训练数据的 mode 标签做梯度监督训练（不再用 ridge）；
2. **Stage 2**：冻结 experts，训练 raw-input recurrent router（无 cue、无标签、隐藏 context）；
3. **Stage 3**：小学习率 joint fine-tune experts + router（仍只用预测 MSE）。

测试阶段始终无 cue、无 mode 标签。

## 2　设置

- 与 E34 相同：连续切换线性动力学，3 modes，horizon=40，segment=5，train/test=80/40，noise=0.05；5 seeds。
- Experts：2×5 线性矩阵；Supervised warmup 200 epochs。
- Router：\(h_t=\tanh(\phi_tW_\phi+h_{t-1}W_h+b)\)，\(g_t=softmax(Vh_t)\)；100 epochs。
- Joint：router lr=0.05，expert lr=0.001，100 epochs。
- 对照：E34 ridge experts 冻结 + raw router。

## 3　结果（5 seeds）

| 阶段/模型 | all MSE | context acc |
|---|---:|---:|
| E34：ridge experts 冻结 + raw router | 0.0444 | 0.900 |
| E37 Stage 2：梯度监督 experts + raw router | **0.0379** | **0.931** |
| E37 Stage 3：小学习率 joint | 0.0602 | 0.680 |
| Stage 2 oracle gate | 0.0317 | — |
| Stage 3 oracle gate | 0.0304 | — |
| Stage 2 no-memory | 0.0678 | — |
| Stage 3 no-memory | 0.0670 | — |

## 4　发现

1. **有 mode 标签 warmup 时，梯度训练 experts + 学习 router 可以成立。** Stage 2 的 MSE 0.0379、context acc 0.931，超过 E34 的 ridge 版本（0.0444/0.900），也接近 E33 的 error-input router（0.0370/0.930）。
2. **所有 expert/router 参数都可以训练，但 expert 需要监督 warmup。** 这不是“仅靠预测 MSE 的端到端训练”；专家的 mode 专化仍依赖训练阶段的标签。
3. **Stage 3 小学习率 joint fine-tune 仍然破坏 router。** expert lr=0.001 仍然把 MSE 从 0.0379 拉到 0.0602、context acc 0.931→0.680。说明在隐藏 context 下，experts 的无约束更新会改变 error/state 分布，router 会失配；冻结 experts 反而更稳。
4. **E35/E36/E37 一起收窄了结论：**
   - 仅预测 MSE + 随机 init：失败；
   - 仅预测 MSE + 辅助 loss：失败；
   - 监督 warmup 后冻结 experts + 学习 router：成功；
   - 监督 warmup 后继续 joint fine-tune：失败。
5. **当前最可靠路线：** supervised expert warmup → freeze experts → train router；或把 experts 当作慢记忆、router 当作快状态，避免其同时被隐藏 context 的误差信号更新。

## 5　下一步

- 更系统的 EM / 交替训练：专家更新与路由更新分开，避免互相破坏；
- 把 expert 更新限制在小步长/投影/正则，或只在明确检测到漂移时更新；
- 非线性/高维、漂移、噪声、传感器失效；
- 闭环、多任务、长期运行；
- 与 TTT/共享 fast-weight、离线 MLP、oracle 对照。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp37_curriculum.py`
- 结果：`memsoul-2.0/experiments/results/exp37_curriculum_seed*.json`
- 相关：[E34](memsoul-2.0-experiment-34-raw-router.md)、[E35](memsoul-2.0-experiment-35-joint-experts.md)、[E36](memsoul-2.0-experiment-36-joint-aux.md)

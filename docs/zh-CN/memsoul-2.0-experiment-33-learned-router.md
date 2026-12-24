# Mem-soul 2.0 E33：无 cue 隐藏 context 的可学习 recurrent router

2026 年 12 月 24 日 · 目标域验证第六轮 · 5 seeds

## 1　目的

E32 用**手工结构**的误差 Bayes filter 只达到 58.3% context accuracy。本轮改成**全可学习的 recurrent router**：

- 不手工设定 \(\gamma,\alpha\) 或 Bayes 更新；
- router 只读入上一步的 per-expert 预测误差向量 + 自己的 fast hidden state；
- 输出下一 mode gate；
- 所有 router 参数（\(W_e,W_h,b,V\)）用预测 MSE 做 BPTT 训练。

## 2　设置

- 连续切换线性动力学，无 cue，真实 mode 每 5 步切换；状态/动作 dim=2；3 modes。
- 训练 80 episodes，测试 40，horizon=40，noise=0.05；5 seeds。
- Experts \(W_k\) 仍用训练数据 + mode 标签 ridge 拟合（冻结）。
- Router：\(h_t=\tanh(W_e e_{t-1}+W_h h_{t-1}+b)\)，\(g_t=softmax(Vh_t)\)；\(H=16\)。
- \(e_{t-1}\) 是上一步 K 个 expert 的归一化 MSE 向量（减均值/除标准差）。
- 对照：oracle、learned_router、no_memory（uniform）、shared W。

## 3　结果（5 seeds）

| 模型 | all MSE | context acc |
|---|---:|---:|
| oracle | 0.0317 | — |
| **learned_router** | **0.0370** | **0.930** |
| no memory | 0.0678 | — |
| shared W | 0.0648 | — |

## 4　发现

1. **可学习 router 能几乎匹配 oracle 的隐藏 context 推断。** MSE 0.0370 vs oracle 0.0317；context accuracy 93.0%。
2. **相比 E32 的手工 filter，明显更好：** E32 filter 0.0527/0.583，本轮 0.0370/0.930。差异说明“如何更新快状态”应由训练决定，手工 Bayes 形式限制了推断。
3. **no-memory/shared 明显差。** 0.0678/0.0648，约为 learned router 的 1.8 倍。
4. **误差向量仍然是手工输入特征**（per-expert error 的逐 step 归一化）；但更新函数和 gate 已经完全由训练学得，去掉了手工的 γ/α/leak。
5. **边界：** experts 仍是冻结的 ridge；router 用 mode 标签拟合 expert，只训练 router；仍是线性动力学、无 drift/闭环、无高维/非线性。
6. **这支持一个更清晰的结论：** 在无 cue 连续世界里，**可学习快状态**（而非手工 filter）可以从误差历史中维持并切换隐藏 context；activation system 的 fast trace/routing 可以是训练出来的。

## 5　下一步

- End-to-end 训练 experts + router（不用 ridge/标签）；
- 去掉“per-expert error”手工输入，改用 raw state/action + 可学习 memory；
- 漂移、噪声、传感器失效、更长/非均匀 context；
- 非线性/高维、闭环、多任务；
- 与 TTT/共享 fast-weight、离线 MLP 等更强基线。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp33_learned_router.py`
- 结果：`memsoul-2.0/experiments/results/exp33_learned_router_seed*.json`
- 前一版：[E32](memsoul-2.0-experiment-32-hidden-context.md)

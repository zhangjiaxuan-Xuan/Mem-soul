# Mem-soul 2.0 E34：从 raw state/action 历史学习的 recurrent router

2026 年 12 月 24 日 · 目标域验证第七轮 · 5 seeds

## 1　目的

E33 的 router 仍然读入 per-expert error 向量。本轮去掉这个手工特征：

- router 只读当前 raw feature \(\phi_t=[x_t,u_t,1]\) + 自己的 fast hidden state；
- 不再使用 expert error、Bayes likelihood 或手工 leak；
- expert \(W_k\) 仍用训练数据 + mode 标签 ridge 拟合（冻结）；
- router 参数全部由预测 MSE 的 BPTT 训练。

## 2　设置

- 连续切换线性动力学；无 cue；真实 mode 每 5 步切换；3 modes；dim=2。
- 训练 80 episodes，测试 40，horizon=40，noise=0.05；5 seeds。
- Router：\(h_t=\tanh(\phi_tW_\phi+h_{t-1}W_h+b)\)，\(g_t=softmax(Vh_t)\)；\(H=16\)。
- 对照：oracle、learned_router、no_memory、shared W。

## 3　结果（5 seeds）

| 模型 | all MSE | context acc |
|---|---:|---:|
| oracle | 0.0317 | — |
| learned_router（raw input） | 0.0444 | 0.900 |
| no memory | 0.0678 | — |
| shared W | 0.0648 | — |

按 seed：

| seed | MSE | context acc |
|---:|---:|---:|
| 0 | 0.0377 | 0.994 |
| 1 | 0.0203 | 1.000 |
| 2 | 0.0796 | 0.676 |
| 3 | 0.0535 | 0.901 |
| 4 | 0.0308 | 0.929 |

## 4　发现

1. **raw state/action 历史足以学到隐藏 context 推断。** 无 expert error 输入时仍达到 MSE 0.0444、context acc 90.0%；明显好于 no-memory 0.0678、shared 0.0648。
2. **但比 E33 的 error-input router 更不稳定。** E33 平均 0.0370/0.930；E34 0.0444/0.900，且 seed2 退化到 0.0796/0.676。去掉 error 特征后，推断更依赖学习到的 recurrence，优化更容易落入差解。
3. **E34 更符合“连续输入 + 可学习快状态”的目标：** 不需要提前计算 expert error；router 直接从 raw observations 学习。
4. **仍然不是端到端：** expert 仍用 ridge + mode 标签；下一步需要 jointly train experts + router。
5. **边界：** 无 drift、无闭环、无高维/非线性、无真实机器人；raw router 的稳定性需要改进（更多训练/更好的 recurrent cell/正则）。

## 5　下一步

- End-to-end 训练 experts + router（去掉 ridge/labels）；
- 提高 raw router 稳定性：GRU/gating、更长训练、正则、辅助自监督；
- 漂移、噪声、传感器失效、更长/非均匀 context；
- 非线性/高维、闭环、多任务。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp34_raw_router.py`
- 结果：`memsoul-2.0/experiments/results/exp34_raw_router_seed*.json`
- 相关：[E33](memsoul-2.0-experiment-33-learned-router.md)、[E32](memsoul-2.0-experiment-32-hidden-context.md)

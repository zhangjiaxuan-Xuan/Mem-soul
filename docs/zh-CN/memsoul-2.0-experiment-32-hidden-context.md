# Mem-soul 2.0 E32：无 cue 的隐藏 context 推断

2026 年 12 月 24 日 · 目标域验证第五轮 · 5 seeds

## 1　目的

E29 的 context cue 只在 segment 起点出现；这里彻底去掉 cue：

- 连续切换线性动力学；
- 真实 mode 每 5 步切换一次，但**从不观测**；
- 模型要自己从历史的预测误差中推断 mode；
- 这直接检验“fast trace 是否能承载隐藏 context”，以及“无需手工 cue”是否可行。

## 2　模型

- 每个 mode 的线性 expert \(W_k\) 用训练数据 + 真实 mode 标签拟合（冻结）。
- Fast trace = mode posterior \(h\)：
  1. 预测：\(\hat x_{t+1}=\sum_k h_k W_k\phi_t\)；
  2. 观测 \(x_{t+1}\) 后计算每个 expert 的误差 \(e_k\)；
  3. 似然 \(lik=\text{softmax}(-\gamma e)\)；
  4. \(h\leftarrow normalize(h\odot lik)\)，再做 leak：\(h\leftarrow(1-\alpha)h+\alpha/K\)。
- 训练 \(\gamma,\alpha\)：BPTT，100 epochs；5 seeds。
- 对照：oracle（真实 mode）、no-memory（均匀 gate）、shared（一个 W）、filter_local（误差 filter + 在线更新 expert）。

## 3　结果（5 seeds）

| 模型 | all MSE | context acc |
|---|---:|---:|
| oracle | 0.0317 | — |
| filter（误差 fast trace） | 0.0527 | 0.583 |
| no memory | 0.0678 | — |
| shared W | 0.0568 | — |
| **filter_local** | **0.0405** | 0.461 |

学到的参数：\(\gamma\approx6.63\)、\(\alpha\approx0.37\)。

## 4　发现

1. **误差驱动的 fast trace 能部分推断隐藏 mode。** filter 的 MSE 0.0527，好于 no-memory 0.0678 和 shared 0.0568，但明显差于 oracle 0.0317；context 准确率只有 58.3%。
2. **只靠误差 filter 还不足以稳定识别 context。** 每 5 步切换、无 cue 时，filter 需要几步才能跟上；α≈0.37 的 leak 又限制了保持。
3. **在线局部更新把 MSE 拉到 0.0405，接近 oracle**，但 context 准确率反而降到 0.461。局部更新补偿了部分路由错误，但 expert 被更新后，误差不再忠实反映 mode；这说明“学习”和“路由”在隐藏 context 下会互相干扰。
4. **E29 的 cue 很重要。** 有 cue 时 fast trace 的 no-cue MSE 0.0310≈oracle；无 cue 时 filter 0.0527。去掉 cue 后，从误差推断 context 仍是未解问题。
5. **当前 filter 是手工结构**（误差似然 + leak），还不是“路由自由度完全由训练学习”。下一步需要可学习路由器，而不是固定 Bayes 形式。

## 5　下一步

- 把误差 filter 改成可学习的 gate（例如读入最近 error/state 的 recurrent router）；
- 更长 context segment、非均匀切换、漂移、噪声、传感器失效；
- 与 E29 cue 条件、oracle、更强基线对照；
- 继续向非线性/高维、闭环、多任务推进。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp32_hidden_context.py`
- 结果：`memsoul-2.0/experiments/results/exp32_hidden_ctx_seed*.json`
- 相关：[E29](memsoul-2.0-experiment-29-continuous-fast-trace.md)、[E30](memsoul-2.0-experiment-30-continuous-local-fast.md)

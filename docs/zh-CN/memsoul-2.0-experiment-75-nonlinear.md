# Mem-soul 2.0 E75：非线性动力学泛化

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E59–E74 的动力学都是线性切换系统。真实世界模型需要非线性动力学。
本轮引入 mode-specific nonlinear term：

\[
x_{t+1}=A_{k_t}x_t+B_{k_t}u_t+b_{k_t}+0.25\tanh(C_{k_t}x_t)+\epsilon
\]

并保持 hidden context、所有 mode drift、30-episode stream 的设定。

## 2　设置

- K=3，hidden context，horizon=120；
- 训练 80 clean episodes；
- 测试 10 clean → 10 所有 mode drift → 10 clean；
- base T 冻结；
- gate：base T hidden state + EM linear experts 的 self-supervised mixture MSE；
- per-mode residual eta=0.2；
- TTT lr=1e-4 / 1e-3；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.03513 | 0.04140 | 0.03530 |
| **T_local_selfsup** | **0.00643** | **0.00650** | **0.00695** |
| TTT lr=1e-4 | 0.01704 | 0.01674 | 0.01403 |
| TTT lr=1e-3 | 0.03916 | 0.02075 | 0.01979 |

Self-supervised gate accuracy：**0.9983**。

## 4　发现

1. **非线性动力学下 T_local 仍显著优于 T_only 和 TTT。**
   clean 0.00643、drift 0.00650、return 0.00695。
2. **gate 仍能准确推断 hidden mode。**
   base T hidden state + EM linear experts 的 gate accuracy 0.9983。
3. **TTT lr=1e-3 仍出现退化。**
   clean 0.03916（比 T_only 还差）、return 0.01979；高可塑性导致遗忘。
4. **T_local 的线性 per-mode residual 在非线性任务上仍有效。**
   这可能因为 base T 已处理非线性主体，residual 只需吸收 drifts/偏差。
5. **限制：** 只有一个非线性形式和幅度（0.25）；未测更强非线性/不同谱；eta 固定。

## 5　下一步

- 更强非线性/多任务；
- 验证 eta、gate 和 residual 的形式；
- 继续做参数/状态预算匹配；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp75_nonlinear.py`
- 结果：`experiments/results/exp75_nonlinear_seed*.json`
- 相关：[E73](memsoul-2.0-experiment-73-four-modes.md)、[E65](memsoul-2.0-experiment-65-continual.md)、[E63](memsoul-2.0-experiment-63-ttt-lr.md)

# Mem-soul 2.0 E56：噪声与缺失状态下的 hidden-context 在线适应

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

真实传感器有噪声与缺失；在 E53 的 hidden-context + drift 基础上，加入两种测试扰动：

- **noise**：当前状态 \((x_0,x_1)\) 加高斯噪声 σ=0.1；
- **mask**：第二维状态 \(x_1\) 置 0（缺失一个状态维度）。

比较 standard Transformer frozen、activation frozen、activation online local。

## 2　设置

- 与 E53 相同：3 modes、无 cue、80/40 episodes、horizon=40、5 seeds、CPU；
- 训练 clean；测试 clean / drift / noise / mask；
- Transformer 500 epochs；activation HMM-EM + GRU H=8；online \(\eta=0.05\)；
- 目标仍是真实下一状态，扰动只作用于输入观测。

## 3　结果（5 seeds CPU）

| 模型 | clean | drift | noise | mask |
|---|---:|---:|---:|---:|
| Transformer frozen | 0.03289 | 0.03156 | 0.04054 | 0.08794 |
| activation frozen | 0.03473 | 0.03159 | 0.04196 | 0.08762 |
| **activation online local** | **0.01116** | **0.01850** | **0.01869** | **0.05247** |

## 4　发现

1. **静态模型在噪声/缺失下明显变差。** Transformer mask 0.08794 vs clean 0.03289；activation frozen mask 0.08762。
2. **online local 在测试扰动下继续改善。** noise 0.04196→0.01869；mask 0.08762→0.05247；drift 0.03159→0.01850。
3. **在线适应优势在噪声/缺失下仍存在，但 mask 仍然困难。** mask 的绝对 MSE 仍高；online 只能部分补偿缺失状态。
4. **这支持目标域所需的在线适应，但还不够真实：** 当前是 2D 线性系统、已知简单噪声/掩码；没有真实传感器失效、跨模态缺失或 hidden-context TTT 在这些扰动下的对照。
5. **边界：** Transformer 是 frozen；TTT 在 noise/mask 下未测；没有 validation 调 η/teacher；不能外推到真实机器人。

## 5　下一步

- noise/mask 下加 TTT 对照；
- 传感器失效/多模态缺失；
- validation 选 η、teacher、router；
- 基础工作完成后恢复真实数据。

## 6　文件

- 实验：`experiments/exp56_noise_partial.py`
- 结果：`experiments/results/exp56_noise_partial_seed*.json`
- 相关：[E53](memsoul-2.0-experiment-53-hidden-online.md)、[E54](memsoul-2.0-experiment-54-hidden-ttt.md)

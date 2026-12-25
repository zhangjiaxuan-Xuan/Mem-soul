# Mem-soul 2.0 E88：统一 P1 下的鲁棒性核心对照

2026 年 12 月 25 日 · 5 seeds · GPU · Protocol P1

## 1　目的

E84/E87 只在 3-mode 线性 clean train 上比较。E88 检查同一 v1 结构在：

- test input noise（σ=0.1）；
- 单维 state mask；
- K=4 modes；
- 非线性 dynamics；

下是否仍优于 T_only、activation-only 和 TTT。

## 2　设置

- P1：horizon=120，80 clean train，30-episode stream（10/10/10），5 seeds；
- 对照：
  - T_only；
  - T_local（hidden self-supervised gate + per-mode residual）；
  - activation-only（无 base T，直接矩阵 + GRU gate）；
  - TTT（full parameter，lr=1e-4）；
- 所有条件使用同一 base T / EM / gate 结构；
- noise：只给 test input 的 state 两维加 σ=0.1；
- mask：test input 的第二维置 0；
- K=4 / nonlinear：训练与测试都使用对应任务；
- gate/EM 均在 clean 训练集上拟合。

## 3　结果（5 seeds 均值）

### noise

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.03323 | 0.04305 | 0.03296 |
| **T_local** | **0.01419** | **0.01376** | **0.01565** |
| activation-only | 0.03245 | 0.02786 | 0.03206 |
| TTT | 0.02154 | 0.02128 | 0.02110 |

gate_self 0.9971；gate_activation 0.6654。

### mask

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.07172 | 0.05508 | 0.07028 |
| **T_local** | **0.04459** | **0.02877** | **0.04411** |
| activation-only | 0.05925 | 0.03768 | 0.05779 |
| TTT | 0.05761 | 0.03884 | 0.05148 |

gate_self 0.9982；gate_activation 0.5953。

### K=4

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02514 | 0.03404 | 0.02483 |
| **T_local** | **0.00725** | **0.00938** | **0.00884** |
| activation-only | 0.01438 | 0.01905 | 0.01555 |
| TTT | 0.01490 | 0.01542 | 0.01395 |

gate_self 0.9221；gate_activation 0.8026。

### nonlinear

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.03513 | 0.04140 | 0.03530 |
| **T_local** | **0.00643** | **0.00650** | **0.00695** |
| activation-only | 0.02302 | 0.02476 | 0.02514 |
| TTT | 0.01704 | 0.01674 | 0.01403 |

gate_self 0.9983；gate_activation 0.6606。

## 4　发现

1. **四个条件下 T_local 都是最好的。**
   - noise：0.01419 / 0.01376 / 0.01565；
   - mask：0.04459 / 0.02877 / 0.04411；
   - K=4：0.00725 / 0.00938 / 0.00884；
   - nonlinear：0.00643 / 0.00650 / 0.00695。
2. **activation-only 在 noise/mask 下明显退化。**
   没有 base T hidden，gate 质量下降；
   gate_activation 在 noise/mask 降到 0.665 / 0.595；
   但仍比 T_only 好一些。
3. **TTT 第二，但明显落后于 T_local。**
   尤其 mask/noise 下。
4. **K=4 仍是较弱条件。**
   selfsup gate 0.9221，T_local 仍明显优于其他模型。
5. **非线性下 selfsup gate 仍接近 1。**
   base T hidden 对 nonlinear mode 也保持了很强的可辨识性。
6. **这些结果与 E73/E75/E76 基本一致。**
   说明统一 P1 没有改变旧 robustness 结论。

## 5　限制

- gate/EM 都在 clean training 上拟合；noise/mask 只加在 test；
- 没有训练 noise/mask 的 base T；
- 没有真实传感器失效；
- 没有闭环；
- TTT 只测了 full lr=1e-4。

## 6　下一步

- **E89**：统一 P1 的 closed-loop 核心对照；
- **E90**：综合决定是否进入 integrated Activation Transformer；
- 真实高维数据继续暂停。

## 7　文件

- 实验：`experiments/exp88_robustness.py`
- 结果：`experiments/results/exp88_robustness_seed*.json`
- 相关：[E84](memsoul-2.0-experiment-84-unified-benchmark.md)、[E73](memsoul-2.0-experiment-73-four-modes.md)、[E75](memsoul-2.0-experiment-75-nonlinear.md)、[E76](memsoul-2.0-experiment-76-hybrid-noise.md)

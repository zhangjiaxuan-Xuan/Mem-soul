# Mem-soul 2.0 E90：参数 / 状态 / FLOPs / 延迟

2026 年 12 月 25 日 · 5 seeds · GPU · P1 horizon=120

## 1　目的

补齐 v1 复核所需的计算预算：

- params；
- persistent state；
- forward FLOPs；
- online step latency。

## 2　设置

- GPU，batch=1；
- horizon=120；
- 5 seeds，顺序执行（避免并行 GPU 竞争）；
- 每个模型测每 step 的平均延迟；
- T_local 延迟包括：base prefix forward + gate + residual update；
- TTT 延迟包括：forward + backward + Adam；
- FLOPs 用 PyTorch `FlopCounterMode`；
- TTT update FLOPs 是一个 prefix-1 step，不是 120-step 平均；只作量级参考。

## 3　结果

### 参数/状态

| 模型 | 参数 | 持久状态 |
|---|---:|---:|
| T_only | 29,570 | 0 |
| T_local | 29,699 | 30 |
| hidden gate | 99 | 0 |
| per-mode residual | 30 | 30 |
| activation-only | 417 | 30 |
| TTT | 29,570 | 全部在线更新 |

### FLOPs（一次 120-step forward）

| 模型 | FLOPs |
|---|---:|
| T_only | 9,638,400 |
| T_local | 9,638,664 |
| activation-only | 5,832 |
| TTT update（prefix-1 step） | 149,376 |

T_local 的 forward FLOPs 相对 T_only 只增加约 0.003%；
activation-only 的 forward FLOPs 远小于 base T。

### 延迟（ms / online step，5 seeds 均值 ± SEM）

| 模型 | latency |
|---|---:|
| activation-only | **0.2109 ± 0.0012** |
| T_only | 0.2773 ± 0.0075 |
| T_local | 0.4863 ± 0.0037 |
| TTT | 1.5846 ± 0.0331 |

相对 T_only：

- activation-only：0.76×；
- T_local：1.75×；
- TTT：5.71×。

## 4　发现

1. **T_local 的额外计算很小，但延迟不是零。**
   forward FLOPs 与 T_only 几乎相同；
   但 online gate + residual update + prefix 流程带来约 1.75× 延迟。
2. **activation-only 最便宜。**
   0.21 ms/step，比 T_only 还低；
   但性能也不如 T_local（E84/E89）。
3. **TTT 最贵。**
   1.58 ms/step，约 T_local 的 3.3×、T_only 的 5.7×。
4. **T_local 的延迟开销主要来自 sequential prefix + gate/update，不是 FLOPs。**
   这对“实时”很关键：FLOPs 不是唯一指标。
5. **TTT 的 update FLOPs 只测了 prefix-1。**
   完整 stream 的平均 update 会更大；这里只用于量级参考。

## 5　限制

- 只有 GPU；
- 只有 batch=1；
- 没有 CPU/端侧；
- 没有真实延迟约束；
- TTT latency 是 5 seeds 顺序平均，重复次数有限。

## 6　下一步

- **E91**：综合决策是否进入 integrated Activation Transformer；
- 真实高维数据继续暂停。

## 7　文件

- 实验：`experiments/exp90_cost_latency.py`
- 结果：`experiments/results/exp90_cost_latency_seed*.json`
- 相关：[E84](memsoul-2.0-experiment-84-unified-benchmark.md)、[E89](memsoul-2.0-experiment-89-closed-loop-core.md)、[E88](memsoul-2.0-experiment-88-robustness.md)

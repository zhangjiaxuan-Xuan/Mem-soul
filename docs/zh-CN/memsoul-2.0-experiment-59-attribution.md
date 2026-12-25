# Mem-soul 2.0 E59：Transformer 真理 + activation 动态记忆的归因实验（初步）

2026 年 12 月 25 日 · 5 seeds · CPU · 并行 seed

## 1　问题

E51/E53/E56 显示 activation online local 在 drift/noise 下更好，但这不能回答：

- 非 activation 的 Transformer 部分是否真的学到了隐藏 context 的真理？
- 性能提升是否是“Transformer 学到稳定结构 + activation 学到快速适应”的双重叠加？
- activation 是否只是一个适应很快但会灾难性遗忘的旧单元？

E59 用“冻结的 Transformer 基线 + 可在线更新的 residual”直接分离这两个部分。

## 2　任务与设计

- hidden context（无 cue），3 modes，每 5 步切换；
- horizon=120；训练 80 clean episodes；
- 测试 phase 0–39：clean；phase 40–79：**仅 mode 0** 切换为 \(A_1,B_1\)，modes 1/2 保持 clean；phase 80–119：回到 clean；
- 5 seeds；CPU；4 threads/seed，5 seeds 并行；
- base Transformer：E44 standard，500 epochs，训练 clean，测试时冻结；
- 每个 episode 内、每个 phase 连续测试；online 更新只使用已观测的 \(y_t\)。

模型：

| 模型 | 说明 |
|---|---|
| T_only | 冻结的 clean Transformer，基线 |
| T_shared | T + 一个共享 residual \(R\)，在线更新 |
| T_local | T + 每个 mode 一个 residual \(R_k\)，按 router gate 更新 |
| local_only | 无 T；只用 EM 专家 + GRU router + online local |
| random_T | 随机初始化 Transformer，用于检验 T 是否真的学了东西 |

## 3　结果（5 seeds，均值）

### 3.1 Transformer 学到的“真理”

| 指标 | clean T | random T |
|---|---:|---:|
| clean test MSE | **0.03350** | 0.27020 |
| mode linear probe accuracy | **0.9966** | 0.4225 |

- clean T 的隐藏状态几乎完美编码真实 mode；
- 随机 T 明显做不到；
- 因此 base Transformer 确实学到了 hidden context 的任务结构，而不是一个无关特征器。

### 3.2 各 phase 的 MSE

| 模型 | clean phase | drift (all) | drift mode0 | drift other | return (all) | return mode0 | return other |
|---|---:|---:|---:|---:|---:|---:|---:|
| T_only | 0.02645 | 0.03069 | 0.04132 | 0.02432 | 0.02473 | 0.02597 | 0.02431 |
| T_shared | 0.02323 | 0.02401 | 0.03285 | 0.01871 | 0.01734 | 0.01849 | 0.01695 |
| T_local | 0.02402 | 0.02533 | 0.03491 | 0.01958 | 0.01768 | 0.01856 | 0.01738 |
| local_only | 0.03358 | 0.03496 | 0.03234 | 0.03653 | 0.03858 | 0.02396 | 0.04345 |
| random_T + local | 0.18610 | 0.10697 | 0.10550 | 0.10785 | 0.08851 | 0.07364 | 0.09347 |

注：`clean phase` 是 phase 0 的流；`clean_test` 是单独的 clean 测试，见上表。

### 3.3 归因与保留

- 加入 residual 后，T_shared/T_local 在 clean、drift、return 都优于 T_only；
  clean_test 从 0.0335 降到约 0.0264–0.0267。
- 冻结的 T 仍提供基础结构；residual 提供在线动态修正。
- **没有看到 T_shared 的灾难性遗忘**：drift/return 的非目标模式没有变差，反而一起改善。
- T_shared 在本设置略优于 T_local（drift mode0 0.03285 vs 0.03491；return mode0 0.01849 vs 0.01856），但差异很小，且 η 未调；
  因此目前不能把“局部 per-mode 记忆”当作已证明的优势。
- local_only 在 return-other 上明显退化（0.04345 vs clean 0.03358），说明没有 T 基础结构的纯局部核心仍会丢失一些信息；
  这与“Transformer 真值 + residual 动态记忆”的双层叠加一致，但需要 TTT/更强 baseline 进一步确认。
- random_T + local 明显差于 T + local，支持 T 的 clean 结构不是可随便替代的。

## 4　当前判断

1. **E59 支持**：base Transformer 学到了 hidden mode 的信息（probe 0.9966），随机 T 不行。
2. **E59 支持**：冻结 T + 在线 residual 确实能把 clean 结构保留下来，同时改善 drift/return；没有观察到共享 residual 的灾难性遗忘。
3. **E59 尚未证明**：per-mode/local residual 比 shared residual 更好。当前 T_shared 甚至略好；需要 η、router、gate 的 validation 对照。
4. **尚未完成**：TTT full/更强 baseline、所有 mode 都漂移、return/持续流、真实数据；因此还不能下最终“双重叠加”结论。
5. **速度**：5 seeds 并行总 wall time 约 13 min；串行估计约 28.5 min。
   每 seed 的阶段时间（并行、4 threads）：base T 训练约 27 s，activation EM/router 约 334 s，evaluation/probe 约 5 s。
   **瓶颈是 activation EM/router 的逐 episode Python 循环，不是 base Transformer。**
   E58 的 GPU 自动选择没有接入 E59；即使接入，base T 也只占约 7% 时间，不能解决主要慢点。

## 5　下一步

- 给 T_local 做 η/更新率 validation，确认 local vs shared 差异是否只是步长不一致；
- 加 TTT full / shared fast-weight 强 baseline，检验“快速适应但遗忘”的对照；
- 把 EM/router 向量化、批量化后再用 E58 的自动设备选择；
- 继续使用 `src/parallel_seeds.py` 并行 seeds；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp59_attribution.py`
- 并行运行器：`src/parallel_seeds.py`
- 结果：`experiments/results/exp59_attribution_seed*.json`
- 相关：[E53](memsoul-2.0-experiment-53-hidden-online.md)、[E56](memsoul-2.0-experiment-56-noise-partial.md)、[E58](memsoul-2.0-device-auto.md)

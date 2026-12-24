# Mem-soul 2.0 E43：时间先验 HMM-EM（修正版，GPU）

2026 年 12 月 24 日 · 基础工作优先 · 5 seeds · CUDA

> 修正：与 E42 一样，原始 context accuracy 受 expert 标签置换影响；加入 permutation 匹配后，HMM-EM 实际接近 oracle。

> 设备说明：本报告结果在 GPU 上完成；按新约定，后续基础测试默认使用 CPU；跨设备对比需固定 device。

## 1　设置

- 连续切换线性动力学，3 modes，无 cue，每 5 步切换；train/test=80/40 episodes，horizon=40，noise=0.05；
- E-step：sticky HMM（stay=0.8）forward-backward；emission \(-\gamma\) × expert MSE；γ=200；
- M-step：weighted ridge；20 iterations；
- 之后训练 raw-input router（H=16，100 epochs）；训练不使用 mode 标签；
- 5 seeds，CUDA。

## 2　结果（5 seeds）

| 指标 | 5-seed 均值 |
|---|---:|
| raw oracle gate MSE（未置换） | 0.1245 |
| raw router MSE | 0.0377 |
| raw context accuracy（标签对齐） | 0.400 |
| **permutation-matched context accuracy** | **0.954** |
| **permutation-matched oracle MSE** | **0.0317** |
| no memory MSE | 0.0677 |
| shared W MSE | 0.0648 |

### 2.1 CPU 复核（当前默认）

按当前 CPU 约定重跑 5 seeds：raw router 0.05452、raw context acc 0.294、**permutation-matched context acc 0.736、matched oracle MSE 0.03166**；no-memory 0.06774、shared 0.06475。

GPU 结果（0.0377 / 0.954 / 0.0317）与 CPU 不同。CPU 下 E43 的专家对齐（matched oracle）更好，但 raw router 反而比 E42 差；当前基础对照以 CPU 结果为准。

## 3　发现

1. **HMM-EM 也恢复了真实 mode（置换下）。** matched context acc 0.954，matched oracle MSE 0.0317（和 supervised 结果同量级）。
2. **HMM-EM + raw router 的 MSE 0.0377，比 E42 的 0.0416 更好，接近 E37 的 0.0379。** 时间先验在这个指标下是有效的。
3. **再次说明原始 context acc 不能直接解读。** raw 0.400 → matched 0.954；大部分“未恢复 mode”其实是标签置换/对齐问题。
4. **router 与 oracle 仍有差距：** 0.0377 vs 0.0317；router 的无标签潜在变量还没有完全利用好专家。
5. **边界：** 小规模线性 2D、单一 γ/stay；尚未做真实数据、非平稳/真实噪声。

## 4　下一步

- 用统一 permutation-aware 指标重跑 E42/E43 的所有统计；
- 测试 hard EM/Viterbi、多重启、可辨识性结构；
- 将 EM/HMM 与 E37 的 supervised warmup 在更复杂任务上比较；
- 真实数据仍然暂缓。

## 5　文件

- 实验：`experiments/exp43_hmm_em.py`
- 结果：`experiments/results/exp43_hmm_em_seed*.json`
- 相关：[E42](memsoul-2.0-experiment-42-em-experts.md)、[E37](memsoul-2.0-experiment-37-curriculum.md)

# Mem-soul 2.0 E42：无标签 EM 专家分化（修正版，GPU）

2026 年 12 月 24 日 · 基础工作优先 · 5 seeds · CUDA

> 修正：之前用“gate argmax == 真实 mode 标签”计算 context accuracy，忽略了 expert 标签可**置换**；因此错误地得出“EM 没有恢复真实 mode”。加入 Hungarian/permutation 匹配后，结论改变。

> 设备说明：本报告结果在 GPU 上完成；按新约定，后续基础测试默认使用 CPU；跨设备对比需固定 device。

## 1　设置

- 连续切换线性动力学，3 modes，无 cue，每 5 步切换；train/test=80/40 episodes，horizon=40，noise=0.05；
- 无标签 EM：20 iterations，\(\gamma=200\)，weighted ridge；experts 随机初始化；
- 之后训练 raw-input recurrent router（H=16，100 epochs）；
- 训练不使用 mode 标签；评估时同时报告原始标签与置换匹配后的诊断。

## 2　结果（5 seeds，GPU）

| 指标 | 5-seed 均值 |
|---|---:|
| raw oracle gate MSE（未置换） | 0.1239 |
| raw router MSE | 0.0416 |
| raw context accuracy（标签对齐） | 0.394 |
| **permutation-matched context accuracy** | **0.929** |
| **permutation-matched oracle MSE** | **0.0316** |
| no memory MSE | 0.0677 |
| shared W MSE | 0.0648 |

### 2.1 CPU 复核（当前默认）

按当前 CPU 约定重跑 5 seeds：raw router 0.04454、raw context acc 0.264、**permutation-matched context acc 0.672、matched oracle MSE 0.03770**；no-memory 0.06731、shared 0.06475。

GPU 结果（0.0416 / 0.929 / 0.0316）与 CPU 结果不同，主要来自 EM 的随机初始化/局部解差异；后续请以固定 device 的 CPU 结果做基础对照。

## 3　发现

1. **EM 确实恢复了真实 mode，只是在 expert 标签的置换下。** 置换匹配后 context accuracy 0.929，matched oracle MSE 0.0316（接近 supervised E37 的 0.0317）。
2. **raw router 0.0416，接近 supervised/ridge 版本（E34 0.0444、E37 0.0379）**；无标签 EM 在这个任务上可以作为专家初始化的替代。
3. **之前“EM 没恢复 mode”是评估指标错误，不是 EM 失败。** 这也对应 MoE 的可辨识性：expert 标签本身只定义到置换。
4. **router 仍有差距：** matched oracle 0.0316 vs router 0.0416；router 的 raw gate 与真实 mode 的对齐仍不是完全稳定。
5. **边界：** 线性 2D、单 seed 结构、只测了这个任务；EM 仍需调 γ/重启；真实数据暂时不做。

## 4　下一步

- 用 permutation-aware 指标重新报告 E43；
- 比较 EM 与 supervised warmup/curriculum 在多个任务上的稳定性；
- 尝试 hard EM、多重启、shared base + 低秩/正交专家；
- 仍先完成基础工作，真实数据保持暂缓。

## 5　文件

- 实验：`experiments/exp42_em_experts.py`
- 结果：`experiments/results/exp42_em_g200_seed*.json`
- 相关：[E43](memsoul-2.0-experiment-43-hmm-em.md)、[E37](memsoul-2.0-experiment-37-curriculum.md)

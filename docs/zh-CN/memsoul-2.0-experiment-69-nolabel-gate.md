# Mem-soul 2.0 E69：无真实 mode 标签的 hidden-state gate

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E68 的 hidden-state gate 用 clean training 的真实 mode 标签训练，效果接近 oracle；
但 hidden context 的真实 mode 标签在部署时不可得。需要验证：

- 不用真实 mode 标签；
- 只用因果 HMM filter teacher（E45/E53 路线）；
- gate 仍能利用 base Transformer hidden state。

## 2　设置

- E65/E68 的 30-episode stream：10 clean → 10 所有 mode drift → 10 clean；
- hidden context，horizon=120；
- base T 冻结；
- 两个 gate：
  - `head_true`：用 clean training 的真实 mode 标签训练（诊断）；
  - `head_filter`：用 EM experts 的 causal filter targets \(f_t=p(mode_t|y_{<t})\) 训练，
    不使用真实 mode 标签；
- 用 gate 选择 per-mode residual，eta=0.2；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_local_Thidden_true | **0.00576** | **0.00697** | **0.00719** |
| **T_local_Thidden_filter** | **0.00845** | **0.01043** | **0.01001** |
| T_local_oracle | 0.00555 | 0.00654 | 0.00701 |

Gate stream accuracy（matched）：

- true-label head：0.9961；
- filter head：**0.9160**。

## 4　发现

1. **不用真实 mode 标签也能训练 hidden-state gate。**
   filter 目标训练出的 gate accuracy 0.9160，clean/drift/return 均优于 GRU router：
   - filter gate clean 0.00845 vs router 0.01088；
   - drift 0.01043 vs 0.01833；
   - return 0.01001 vs 0.01196。
2. **真实标签 gate 仍更强。**
   true gate 0.00576/0.00697/0.00719，接近 oracle；
   filter gate 在 drift 上约为 true 的 1.5 倍。
3. **差距来自 gate 的目标质量，而不是 base T 表示或 local residual。**
   base T hidden 的 true probe 0.9961；filter 目标弱于真实标签，导致 gate 误差。
4. **这支持“base T 学到真值 + activation local memory”的双层结构，同时给出一个无标签可行版本。**
5. **限制：** filter gate 仍依赖 EM experts；只有一个任务；eta=0.2；没有 validation 选 gate 超参数。

## 5　下一步

- 用 base T hidden 训练更强的无标签 gate（full posterior/预测误差/自蒸馏）；
- 对照 oracle/true/filter；
- 用 validation 选择 eta/gate 训练轮数；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp69_thidden_nolabel.py`
- 结果：`experiments/results/exp69_thidden_nolabel_seed*.json`
- 相关：[E68](memsoul-2.0-experiment-68-thidden-gate.md)、[E67](memsoul-2.0-experiment-67-oracle-gate.md)、[E65](memsoul-2.0-experiment-65-continual.md)

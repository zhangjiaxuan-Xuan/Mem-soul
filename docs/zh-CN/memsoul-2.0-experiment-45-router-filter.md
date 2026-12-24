# Mem-soul 2.0 E45：因果 HMM filter 教师改善 activation-only router

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E44 显示标准 Transformer（0.03289）明显强于当前 activation-only（E43 CPU 0.05452）。E43 的 experts 本身 matched oracle 已达 0.0317，差距主要在 **raw router 没有用好 hidden context**。本轮只改 router 训练：

- 先同样用无标签 HMM-EM 拟合 experts；
- 在训练数据上计算**因果 HMM filter posterior**
  \(f_t=p(mode_t\mid y_{<t})\)（不使用 y_t、不使用真实 mode 标签）；
- 训练 raw router 时加入辅助损失：
  \[
  \mathcal L=\mathrm{MSE}+\lambda_{\text{aux}}\,\mathrm{CE}(g_t,f_t).
  \]
- 测试时只用 raw router，不用 filter 教师、不用 mode 标签。

## 2　设置

- 与 E43 相同：隐藏 context、3 modes、无 cue、80/40 episodes、horizon=40、5 seeds、CPU；
- HMM-EM experts：20 iterations，γ=200，stay=0.8；
- Router：raw φ + hidden state H=16，100 epochs；
- λ_aux=0.01（seed0 上 0/0.01/0.05/0.1 的比较支持 0.01）。

## 3　结果（5 seeds CPU）

| 模型 | router MSE | raw context acc | permutation-matched context acc |
|---|---:|---:|---:|
| E43 baseline（无 teacher） | 0.05452 | 0.294 | 0.736 |
| **E45（因果 filter teacher，λ=0.01）** | **0.03794** | 0.319 | **0.874** |
| E44 standard Transformer | 0.03289 | — | — |
| E44 oracle ridge | 0.03171 | — | — |

E45 的 no-teacher控制（同脚本、同 seeds、λ=0）复现 E43：0.05452 / 0.294 / 0.736。

## 4　发现

1. **因果 filter 教师显著改善 raw router。** MSE 0.05452→0.03794，matched context acc 0.736→0.874；而 no-teacher 控制保持不变。
2. **改善来自 router，不是 experts。** experts 与 E43 相同；matched oracle 仍约 0.0317。
3. **activation-only 仍然略低于标准 Transformer：** 0.03794 vs 0.03289（约 +15% MSE）；但已经从大幅落后追近。
4. **这是一个有意义的中间结果：** activation-only 可以通过“EM experts + 因果 filter 教师 + raw router”接近 Transformer；下一步要看是否能通过更强 teacher/多次重启/训练预算或结构改进超过 Transformer。
5. **边界：** 线性 2D 任务、单一 λ；teacher 是手工设计的因果 filter；还没有真实数据、在线/闭环、非平稳噪声。

## 5　下一步

- λ、epochs、router 容量/重启的预注册网格；用 validation 选模型；
- Viterbi/hard teacher、full posterior vs causal filter 对照；
- 把 activation-only 的差距拆成 experts、router、teacher 三部分；
- 只有当 activation-only 接近/超过 Transformer 后再恢复 addon/co-design/replacement 阶梯；
- 真实数据继续暂缓。

## 6　文件

- 实验：`experiments/exp45_router_filter.py`
- 结果：`experiments/results/exp45_router_filter_seed*.json`、
  `exp45_router_filter_noaux_seed*.json`
- 相关：[E43](memsoul-2.0-experiment-43-hmm-em.md)、[E44](memsoul-2.0-experiment-44-transformer-ladder.md)

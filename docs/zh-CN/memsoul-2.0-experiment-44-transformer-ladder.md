# Mem-soul 2.0 E44：Transformer 共同设计阶梯（CPU）

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

按 [与 Transformer 的共同设计原则](memsoul-2.0-transformer-co-design.md) 做第一轮 L0–L2 对照：

- 标准 Tiny Transformer（L0）；
- Transformer + activation FFN add-on（L1，外挂，额外参数）；
- activation FFN 替换标准 FFN（L2，共设计）；
- 参考：共享/真实 context ridge、persistence、activation-only E43。

任务：连续切换线性动力学，3 modes，**无 cue、隐藏 context**；输入 \(\phi_t=[x,u,1]\)，目标下一状态；80/40 episodes，horizon=40，5 seeds；CPU；500 epochs。

## 2　模型

- standard：D=32、4 heads、2 layers、FFN 128、causal mask、output linear→2；
- addon：标准 FFN + 并行 activation-FFN 分支，learned scale；
- coded：activation-FFN 替换标准 FFN；activation-FFN 为 K=8 的 gated nonlinear linear experts；
- 参数：standard 27,010；addon 43,924；coded 27,218。

## 3　结果（5 seeds，CPU）

| 模型 | MSE | 备注 |
|---|---:|---|
| persistence | 0.06926 | 当前状态基线 |
| shared ridge | 0.06475 | 无 context |
| oracle ridge（真实 mode） | 0.03171 | 上界 |
| **standard Transformer** | **0.03289** | 27,010 params |
| addon Transformer | 0.03239 | 43,924 params |
| coded（activation 替换 FFN） | 0.03293 | 27,218 params |
| activation-only E43（CPU） | 0.05452 | 当前 recurrent activation core |

addon 相对 standard 的 paired 差：均值 -0.00050，seed 间 SD 0.00141，SE 0.00063；不构成显著优势。coded 基本无差异。

## 4　发现

1. **标准 Transformer 是强基线。** 0.03289 已接近 oracle 0.03171，远好于 shared 0.06475 和 persistence 0.06926。
2. **activation FFN 替换 FFN 没有任何优势。** coded 0.03293 ≈ standard 0.03289；参数也接近。
3. **addon 的微小改善不稳健。** 0.03239 vs 0.03289，但差距小于 seed 方差，且多了约 1.6× 参数；不能据此说 activation 模块有用。
4. **当前 activation-only recurrent core 明显落后。** E43 CPU router 0.05452，而标准 Transformer 0.03289；虽然 E43 的 matched oracle 是 0.0317，说明 experts 可对齐 mode，但 raw router 没有把 hidden context 用好。
5. **结论（收窄）：** 在当前任务上，Transformer 不是“需要被替代的旧模块”，而是强基线；目前的 activation 机制还没有证明自己是新的计算单元。下一步必须把 activation-only 的隐藏 context 路由能力做到接近 Transformer，或找到 Transformer 不具备的连续/在线优势，再做替换测试。
6. 先前 E42/E43 的 GPU 结果（E42 matched 0.929/router 0.0416；E43 matched 0.954/router 0.0377）与 CPU 结果有明显差异，说明**设备/RNG/初始化会显著影响 EM 局部解**；后续比较必须固定 device。当前按约定统一 CPU。

## 5　下一步

- 用更强 baseline 重复：Transformer + layer norm/dropout/不同 depth、状态空间模型、TTT；
- 改进 activation-only：hard EM/Viterbi、多重启、router 训练、permutation-aware 损失；
- 只在 activation-only 能接近/超过 Transformer 后，再测 addon/co-design；
- 加入在线适应/真实数据前，先证明基础任务优势。

## 6　文件

- 实验：`experiments/exp44_transformer_ladder.py`
- 结果：`experiments/results/exp44_transformer_cpu_seed*.json`
- 对照：E42/E43 CPU 结果、[共同设计原则](memsoul-2.0-transformer-co-design.md)

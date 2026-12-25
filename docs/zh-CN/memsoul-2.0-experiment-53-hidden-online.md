# Mem-soul 2.0 E53：hidden context + 漂移下的在线局部适应

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E51 在已知 context + drift 下显示 activation online local 的优势；E48 在 hidden context 下显示 1-layer GRU H=8 是最好的 activation-only。本轮把两者合并：

- hidden context（无 cue）；
- 训练 clean dynamics，测试 clean 与中段漂移；
- activation core 使用 HMM-EM experts + causal-filter teacher + GRU H=8 router；
- 比较 frozen vs online local（按 router gate 加权更新 experts）；
- 对比 standard Tiny Transformer frozen。

## 2　设置

- 3 modes，无 cue，每 5 步切换；80/40 episodes，horizon=40，noise=0.05；
- 5 seeds CPU；Transformer 500 epochs；EM 20 iterations；router 100 epochs；\(\eta=0.05\)；
- 测试 drift：t=20 后换成 \(A_1,B_1\)；
- online 更新只使用已观测的 \(y_t\)，预测后更新，无未来信息。

## 3　结果（5 seeds CPU）

| 模型 | clean MSE | drift MSE |
|---|---:|---:|
| standard Transformer（frozen） | **0.03289** | **0.03156** |
| activation frozen | 0.03473 | 0.03159 |
| **activation online local** | **0.01116** | **0.01850** |

## 4　发现

1. **静态时 Transformer 与 activation frozen 接近。** clean 0.03289 vs 0.03473；drift 0.03156 vs 0.03159。
2. **在线局部适应在 hidden context 下也大幅改善。** clean 0.03473→0.01116；drift 0.03159→0.01850。
3. **drift 下 activation online 0.01850 明显优于 frozen Transformer 0.03156。** 优势在隐藏 context 下仍存在，不只是已知 context 的线性结构。
4. **激活系统的优势仍是 test-time local learning，而非静态拟合。** static 预测 Transformer 仍略好；online local 改变了比较结果。
5. **边界/基线：**
   - 仍没有 hidden-context 的 TTT baseline（E52 是 known-context TTT）；
   - 线性 2D、无噪声、单 drift；router/experts 仍是简化结构；
   - 结果不能直接外推到真实机器人。
6. **因果性：** online 更新使用已观测 transitions；drift 信息未泄漏。

## 5　下一步

- hidden-context TTT baseline；
- 噪声、部分观测、传感器缺失；
- validation 选择 \(\eta\)/teacher/路由；
- 真实高维数据继续暂缓。

## 6　文件

- 实验：`experiments/exp53_hidden_online.py`
- 结果：`experiments/results/exp53_hidden_online_seed*.json`
- 相关：[E48](memsoul-2.0-experiment-48-gru-hidden.md)、[E51](memsoul-2.0-experiment-51-online-drift.md)、[E52](memsoul-2.0-experiment-52-ttt-baseline.md)

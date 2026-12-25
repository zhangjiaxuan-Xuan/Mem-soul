# Mem-soul 2.0 E52：Transformer TTT 基线（online drift）

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E51 中 activation online local 在漂移下显著优于 frozen Transformer（drift 0.01145 vs 0.02955）。本轮补上 **test-time training (TTT)** 基线，检查 advantage 是否只是“Transformer 没适应”。

## 2　设置

- 与 E51 相同：已知 context、3 modes、clean 训练、clean/drift 测试、5 seeds、CPU；
- TTT：每个测试 episode 从 clean 训练的 Transformer 复制一份，逐步在线更新；
  - full：Adam 更新全部 Transformer 参数，lr=1e-4；
  - out：只更新最后 linear 输出层，lr=1e-3；
  - 每步使用当前 prefix 预测 \(y_t\)，观测后更新；因果、无未来信息；
- 与 frozen Transformer、activation online local 对比。

## 3　结果（5 seeds CPU）

| 模型 | clean MSE | drift MSE |
|---|---:|---:|
| Transformer frozen | **0.02805** | **0.02955** |
| Transformer TTT full（lr=1e-4） | 0.02889 | 0.02997 |
| activation online local | **0.00462** | **0.01145** |

last-layer TTT 的 seed0 探索：clean 0.03503、drift 0.02868，也没有改善。

## 4　发现

1. **简单 online TTT 没有改善冻结 Transformer。** 5 seeds full TTT 0.02889/0.02997，略差于 frozen 0.02805/0.02955；last-layer TTT 同样没有帮助。
2. **activation online local 的优势仍然明显。** drift 0.01145 vs TTT 0.02997；不是单纯“Transformer 没做 adaptation”造成的。
3. **但这还不是最后的 TTT 结论。** 当前 TTT 是单步 Adam、逐 episode、全参数；没有进行更系统的学习率/更新频率/预算/optimizer 选择；更强 TTT 可能会缩小差距。
4. **激活系统的优势来自按 mode 的局部在线更新。** 这里的任务动力学是已知 context 的线性切换，局部 expert 更新可以快速修正；这与目标世界模型的在线适应方向一致。
5. **边界：** 已知 context、线性 2D、无噪声、无 hidden context；不能外推到真实机器人。

## 5　下一步

- 对 TTT 做 validation 选型（lr、更新频率、last-layer/full、optimizer）；
- 在 hidden context 下加 online local；
- 噪声/部分观测/传感器缺失；
- 真实数据继续暂缓。

## 6　文件

- 实验：`experiments/exp52_ttt_baseline.py`
- 结果：`experiments/results/exp52_ttt_full_seed*.json`
- 相关：[E51](memsoul-2.0-experiment-51-online-drift.md)

# Mem-soul 2.0 E54：hidden-context TTT 基线

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E52 在 known-context drift 下做了 TTT baseline；E53 在 hidden context 下显示 activation online local 明显优于 frozen Transformer（drift 0.01850 vs 0.03156）。本轮补上 **hidden-context TTT**，检查优势是否仍成立。

## 2　设置

- 与 E53 相同：hidden context、3 modes、clean 训练、clean/drift 测试、5 seeds、CPU；
- TTT full：每测试 episode 复制 clean 训练 Transformer，逐步用 Adam lr=1e-4 更新全部参数；
- 每步用当前 prefix 预测 \(y_t\)，观测后更新；无未来信息；
- activation online values 来自 E53。

## 3　结果（5 seeds CPU）

| 模型 | clean MSE | drift MSE |
|---|---:|---:|
| Transformer frozen | 0.03289 | 0.03156 |
| **Transformer TTT full** | **0.03068** | **0.03111** |
| activation online local | **0.01116** | **0.01850** |

## 4　发现

1. **TTT 对 clean 有轻微改善，对 drift 几乎没有。** 0.03289→0.03068；drift 0.03156→0.03111。
2. **activation online local 仍明显更好。** drift 0.01850 vs TTT 0.03111；差距约 40%。
3. **已知 context 与 hidden context 的结论一致：** 简单全参数 TTT 不能解释 activation 的 online 优势；按 mode 的局部 expert 更新更有效。
4. **但这仍不是最终 TTT 对照。** 没有做 TTT 学习率/更新频率/optimizer/只更新部分层的 validation 搜索；更强 TTT 可能缩小差距。
5. **边界：** 线性 2D、无噪声、单 drift；activation 使用已知的 EM expert 结构；不能外推到真实机器人。

## 5　下一步

- 对 TTT 做 validation 选型；
- 噪声/部分观测/传感器缺失；
- hidden context 下的因果消融与参数匹配；
- 真实数据继续暂缓。

## 6　文件

- 实验：`experiments/exp54_hidden_ttt.py`
- 结果：`experiments/results/exp54_hidden_ttt_seed*.json`
- 相关：[E53](memsoul-2.0-experiment-53-hidden-online.md)、[E52](memsoul-2.0-experiment-52-ttt-baseline.md)

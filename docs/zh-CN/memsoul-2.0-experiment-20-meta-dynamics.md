# Mem-soul 2.0 E20：ActivationCore v0 — 用训练学习内部动力学

2026 年 12 月 24 日 · 新 goal 第二轮 · 5 seeds

## 1　目的

检验设计哲学中的“内部自由度交给训练”：不再手定 gate 阈值/温度、局部更新率、共享/局部混合权重，而是用元训练学出来。

这是 v0 原型：

- 共享 \(A_k\) 来自 B 的预训练并**冻结**；
- 可训练：per-type \(\theta\)、\(T\)、局部更新率 \(\eta\)、共享/局部混合权重；
- 没有快痕迹 \(h\)（下一轮）；
- 用 dense gate，便于对局部更新做可微展开。

## 2　实验

- 任务：one-hop 循环关系，N=32,K=4,d=8；train/test 按源划分。
- 预训练：B 共享 A（500 epoch）；之后 A 冻结。
- 元训练 episode：
  - 从 train 源采样 16 条支持例外（随机非规则目标）；
  - 从 train 源采样 16 条 base 查询（不重叠）；
  - 内循环对支持例外做 **1 步**可微 local delta；
  - outer loss = exception CE + base CE；
  - 元训练 300 iter，Adam lr=0.01。
- 评估：held-out test 源，20 个 episode，1 步 local update；比较初始参数（\(\theta=0.5,T=0.1,\eta=0.2\), mix=1）与学到的参数。
- 5 seeds。

## 3　结果（5 seeds）

| 参数 | initial | learned |
|---|---:|---:|
| exception accuracy（1 步） | 0.058 | **1.000** |
| base accuracy | 1.000 | 1.000 |
| \(\theta\) | 0.500 | 0.674 |
| \(T\) | 0.100 | 0.018 |
| \(\eta\) | 0.200 | 0.579 |
| mix_shared | 1.000 | 1.024 |
| mix_local | 1.000 | 1.574 |

学到的参数在 5 seeds 间较稳定（如 \(\theta\) 0.651–0.709，\(T\) 0.017–0.019，\(\eta\) 0.561–0.604，mix_local 1.544–1.614）。

## 4　发现

1. **训练能学会内部动力学。** 初始参数 1 步局部学习只有 0.058；元训练后 1 步达到 1.000，base 仍 1.000。
2. **训练出的方向符合直觉。** gate 更锐（T 0.1→0.018）、阈值上移（0.5→0.674）、局部更新率提高（0.2→0.579）、局部通道权重提高（1→1.574）；共享权重基本不变（1→1.024）。说明“局部学习要更积极、门控要更锐、局部状态要更重”是训练得到的，不是手工设定。
3. **这是内部自由度可训练的证据，不是最终单元。** 目前仍是手工的 shared/local 两因子，A 冻结，没有 fast trace、没有多因子、没有拆分对照；目标方程只针对 1-step one-hop，不代表多跳/序列。
4. **元目标仍不够“统一”。** 目前是共享 A + 局部状态，角色仍由结构给定；下一步要把 h、更多因子和混合/门控都放入同一训练目标，并引入模块化拆分对照。

## 5　下一步

- 加入 fast trace \(h\)：可训练衰减/混合/重置，在带延迟的 joint probe 中训练；
- 训练共享 A 与内部动力学联合（而不是冻结 A）；
- 多因子/多头版本：让训练自己学出共享/局部/快慢分工；
- 模块化拆分对照和因果干预；
- 尺度/多跳/长序列检验。

## 6　文件

- 实验：`memsoul-2.0/experiments/exp20_meta_core.py`
- 结果：`memsoul-2.0/experiments/results/exp20_meta_seed*.json`
- 设计哲学：[memsoul-2.0-design-philosophy.md](memsoul-2.0-design-philosophy.md)
- 能力验证与设计稿：[memsoul-2.0-activation-core-validation.md](memsoul-2.0-activation-core-validation.md)

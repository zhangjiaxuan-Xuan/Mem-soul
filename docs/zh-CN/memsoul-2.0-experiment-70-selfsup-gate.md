# Mem-soul 2.0 E70：自监督 hidden-state gate（无真实标签、无 filter teacher）

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E68 的 hidden-state gate 依赖真实 mode 标签；E69 的 filter gate 依赖 causal HMM filter targets。
两者都不是完全从预测能力中学习 gate。

本轮：

- 不使用真实 mode 标签；
- 不使用 filter teacher targets；
- 用 EM experts 的混合预测 MSE 训练 gate；
- gate 仍输入 base Transformer hidden state；
- 检查是否仍接近 oracle。

## 2　方法

1. 在 clean training 上用无标签 HMM-EM 得到 3 个 experts \(W_k\)；
2. 固定 \(W_k\)；
3. 训练 linear gate \(h_\theta\)：输入 base T hidden state，输出 3 类 softmax；
4. 最小化 mixed prediction：
   \[
   \hat y_t=\sum_k g_{\theta,k}\cdot W_k\phi_t,\quad
   \mathcal L=\mathrm{MSE}(\hat y_t,y_t)
   \]
5. 测试时用该 gate 选择 per-mode residual；不使用真实标签。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| **T_local_selfsup** | **0.00574** | **0.00692** | **0.00714** |
| T_local_Thidden_true | 0.00574 | 0.00698 | 0.00721 |
| T_local_Thidden_filter | 0.00847 | 0.01043 | 0.01005 |
| T_local_oracle | 0.00555 | 0.00654 | 0.00701 |

Gate stream accuracy（matched）：

- self-supervised gate：**0.9963**；
- true-label gate：0.9958；
- filter-target gate：0.9115。

## 4　发现

1. **完全不用真实 mode 标签，也能训练出接近 oracle 的 hidden-state gate。**
   self-supervised gate accuracy 0.9963；性能与 true-label gate 基本一致：
   - clean 0.00574 vs 0.00574；
   - drift 0.00692 vs 0.00698；
   - return 0.00714 vs 0.00721。
2. **EM experts 的 mixed-prediction MSE 足以给出强 gate 信号。**
   不需要 filter teacher，也不需要真实 mode 标签。
3. **self-supervised gate 明显优于 filter gate。**
   filter gate accuracy 0.9115；self-supervised gate 0.9963。
4. **base Transformer 学到稳定表示 + activation local residual 做动态记忆**的双层结构得到更强支持；
   gate 可以直接从 base T hidden state 中学习，而不需要独立 GRU router。
5. **限制：**
   - 仍依赖 EM experts；
   - 只有一个 stream 任务；
   - eta=0.2；
   - 没有 validation 选 gate 训练轮数；
   - oracle 仍略好，说明 gate 还未完美。

## 5　下一步

- 去掉 EM experts 的依赖，做纯 end-to-end gate/expert training；
- validation 选择 gate/eta；
- 更多任务与更强扰动；
- 把 fast pipeline + device_auto 接入默认入口；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp70_selfsup_gate.py`
- 结果：`experiments/results/exp70_selfsup_gate_seed*.json`
- 相关：[E69](memsoul-2.0-experiment-69-nolabel-gate.md)、[E68](memsoul-2.0-experiment-68-thidden-gate.md)、[E67](memsoul-2.0-experiment-67-oracle-gate.md)

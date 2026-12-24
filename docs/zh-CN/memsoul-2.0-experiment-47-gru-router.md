# Mem-soul 2.0 E47：GRU router 的 activation-only 对照

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E45 的 tanh router 为 0.03794，距 standard Transformer 的 0.03289 还有差距；E46 表明单纯增大参数会退化。本轮在保持同样 HMM-EM experts 和因果 filter teacher 的情况下，把 router 从 tanh recurrence 换成 GRU，检验架构是否是瓶颈。

- E45 tanh H=16：router MSE 0.03794，matched context acc 0.874；
- E47 GRU H=16：router 参数约 1,185，5 seeds，CPU。

## 2　设置

- 数据与 E45 相同：隐藏 context、3 modes、无 cue、80/40 episodes、horizon=40；
- HMM-EM experts 20 iterations；因果 filter teacher，λ=0.01；
- GRU cell（input 5、hidden 16）+ gate linear；100 epochs；
- 5 seeds，CPU；不使用真实 mode 标签。

## 3　结果（5 seeds CPU）

| 模型 | router MSE | matched context acc |
|---|---:|---:|
| E45 tanh H=16（430 params） | 0.03794 | 0.874 |
| **E47 GRU H=16（1,185 params）** | **0.03689** | **0.910** |
| E44 standard Transformer | **0.03289** | — |
| seed0 GRU 500 epochs | 0.03747 | 0.981 |

## 4　发现

1. **GRU 比 tanh router 略有改善。** 0.03794→0.03689，matched context acc 0.874→0.910；但提升有限。
2. **训练预算不是主要瓶颈。** seed0 从 100 增到 500 epochs 只有 0.03855→0.03747，仍明显高于 standard Transformer 0.03289。
3. **standard Transformer 仍是最强基线。** activation-only GRU 仍高约 12% MSE；目前还不能说 activation-only 与 Transformer 等价。
4. **结构有影响：** tanh→GRU 有收益，而单纯增加 tanh 参数（E46 H=160）反而退化；下一步应继续做架构/teacher/validation 的系统控制，而不是堆参数。
5. **边界：** 只测 H=16、单一 λ、CPU；没有验证集选型；没有真实数据/闭环。

## 5　下一步

- GRU H=8/16/32 与 tanh 的控制对照；
- 用 validation 选择 H、λ、epochs；
- teacher 类型（causal filter/full posterior/hard/Viterbi）对照；
- 继续与 standard Transformer 做匹配预算/训练预算对照；
- 真实数据继续暂缓。

## 6　文件

- 实验：`experiments/exp47_gru_router.py`
- 结果：`experiments/results/exp47_gru_router_seed*.json`
- 相关：[E45](memsoul-2.0-experiment-45-router-filter.md)、[E46](memsoul-2.0-experiment-46-router-capacity.md)、[E44](memsoul-2.0-experiment-44-transformer-ladder.md)

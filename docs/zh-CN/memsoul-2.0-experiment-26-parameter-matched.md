# Mem-soul 2.0 E26：unified vs split 的参数/状态对照

2026 年 12 月 24 日 · 新 goal 第八轮 · 5 seeds

## 1　目的

E24 的 split 版冻结 A、动态参数 68；unified E22 训练 A、动态参数约 284，预算未对齐。本轮让 split 也训练 A，做更接近的对照。

- Unified（E22）：A 可训练 + gate/eta/mix/h 参数 = **284**；
- Split（本轮）：A 可训练 + 三模块 gate + router/eta/lambda = **324**；
- 两者 state 形状相同（shared A、local、h）；split 多约 14% 可训练参数。
- 仍是同任务（one-hop，支持例外 16 + base 16，1 步 local，delay 3）。

## 2　结果（5 seeds）

| 模型 | 参数 | delay0 local+h | delay3 local+h | delay10 local+h | fast-only/no-local | slow-only/no-h |
|---|---:|---:|---:|---:|---:|---:|
| Unified E22 | 284 | — | 1.000 | — | 0.377 | 0.598 |
| Split E24/E26 | 324 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |

补充：

- Split 在 delay0/3/5/10 的 exception 都 1.000，base 1.000；router memory≈0.52；
- Unified E22 的 fast-only 0.377、slow-only 0.598，h 与 local 互补；
- Split 的 no-local 0、no-h 1.000，主要靠 local；h 未成为必要因素。

## 3　发现

1. **两边都能完成 joint capability。** 统一 gate 和模块化 split 都能让 local+h 的 exception 达到 1.000。
2. **统一版更省参数，且 h 有独立贡献。** 284 参数下 fast-only 0.377、slow-only 0.598；split 324 参数下 local 单独就 1.000，h 未被 router 用起来。
3. **“必须统一 gate”仍不成立。** split 用独立 gate + router 也做到；但 split 需要更多参数，且快慢分工不同。
4. **不能把容量差异当成结构优势。** split 参数多 14%，却 h 未被使用；需要进一步做严格参数匹配（例如减少 split 的 router/gate 或增加统一版的无关容量控制），才能判断统一 gate 是否在效率/快慢协同上更优。
5. **当前结论：** 激活系统作为整体可以实现四角色；统一 gate 不是必要条件；unified 在参数效率和 h/local 互补上目前更好，但优势还需要更严格的控制。

## 4　下一步

- 严格参数匹配控制（同时做统一版增加容量/ split 减参数）；
- 因果干预扩展到 A、h 以及 fast-only/短延迟条件；
- Router 设计：是否能不手工给 max local/h 特征，而让 router 自己学；
- 多因子/多头、多跳/序列/尺度。

## 5　文件

- 实验：`memsoul-2.0/experiments/exp24_split_control.py`（`--train_A`）
- 结果：`memsoul-2.0/experiments/results/exp26_splitA_seed*.json`
- 对照：[E22](memsoul-2.0-experiment-22-fasttrace-training.md)、[E24](memsoul-2.0-experiment-24-split-control.md)

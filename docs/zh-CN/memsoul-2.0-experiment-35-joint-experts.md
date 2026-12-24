# Mem-soul 2.0 E35：joint 训练 experts + raw router 的失败与收窄

2026 年 12 月 24 日 · 目标域验证第八轮 · 5 seeds

## 1　目的

E34 的 raw router 仍然依赖 ridge 初始化的 experts。本轮把 experts 也变成可训练参数，用同一个预测 MSE 同时训练 experts + router，测试“所有自由度由训练得到”能否成立。

- 模型：E34 的 raw-input recurrent router + 可训练 experts；
- 初始化两种：
  - **ridge**：experts 先用训练数据 + mode 标签 ridge 初始化；joint 训练不使用标签；
  - **random**：experts 随机初始化；完全不使用 mode 标签；
- 损失：仅预测 MSE；BPTT；5 seeds。

## 2　结果（5 seeds）

| 模型/初始化 | all MSE | context acc |
|---|---:|---:|
| E34 对照：ridge experts 冻结 + raw router | 0.0444 | 0.900 |
| E35 ridge-init joint | 0.0541 | 0.669 |
| E35 random-init joint | 0.0554 | 0.431 |
| E35 ridge-init：oracle gate（用训练后的 experts） | 0.0442 | — |
| E35 random-init：oracle gate（用训练后的 experts） | 0.1572 | — |

## 3　发现

1. **random-init joint 不能自动分化 experts。** 训练后即使给 oracle 真实 mode，MSE 仍高达 0.1572；说明 experts 没有分别学成不同 mode，而是退化/共享。learned router 的 context acc 只有 0.431。
2. **ridge-init joint 反而比 E34 冻结 experts 差。** 0.0541/0.669 vs E34 0.0444/0.900；对 experts 做无约束 fine-tune 破坏了原本的 mode 专化，router 也更难推断。
3. **“所有自由度端到端训练”在当前目标下没有成立。** 这不是优化步数问题，而是 expert 对称性/信用分配问题：没有标签、辅助损失或对称破缺时，无法保证 experts 分化。
4. **目前最有效的结构仍是“expert 有初始化/约束 + router 学习”。** 冻结 ridge + raw router 最好；joint 反而差。
5. **收窄结论：** 目前不能声称“所有内部自由度都由任务 loss 训练得到”；至少 experts 的专化需要标签初始化、辅助损失、EM/load-balancing 或课程学习。下一步必须专门解决对称破缺，而不是继续加容量。

## 4　下一步

- 对称破缺/专家分化：
  - load-balancing / diversity / entropy 辅助损失；
  - EM 式：专家训练和路由更新交替；
  - 先 supervised expert warmup，再 joint fine-tune（明确标注这是 curriculum）；
  - 随机 init + 多次重启/更好的优化器。
- 与 E34/E33 对照时区分“结构”与“初始化/课程”。
- 之后再做非线性/高维、漂移、噪声、闭环、多任务。

## 5　文件

- 实验：`memsoul-2.0/experiments/exp35_joint_experts.py`
- 结果：`memsoul-2.0/experiments/results/exp35_joint_ridge_seed*.json`、
  `exp35_joint_random_seed*.json`
- 相关：[E34](memsoul-2.0-experiment-34-raw-router.md)、[E33](memsoul-2.0-experiment-33-learned-router.md)

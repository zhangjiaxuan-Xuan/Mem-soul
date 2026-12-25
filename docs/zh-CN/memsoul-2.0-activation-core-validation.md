# Mem-soul 2.0 激活系统能力验证与计算逻辑设计

2026 年 12 月 24 日 · 新 goal 第一轮工作稿

> 目标域：本文件中的 one-hop/多跳/例外任务是机制探针，用于隔离计算/记忆/学习/路由；最终目标是实时世界模型与机器人（连续输入、闭环、低延迟），不是 LLM/VLM 的上下文任务。见 [目标域说明](memsoul-2.0-target-domain.md)。

## 1　目标

按 [设计哲学](memsoul-2.0-design-philosophy.md) 验证：计算、记忆、学习、路由能否由激活系统端到端实现，并在训练后自然分工；最终单元尽量简洁、可训练，而不是人工拼模块。

这里不强制单一 kernel；允许激活系统内部多个状态/因素/通路。

## 2　能力定义（四个角色）

- **计算**：给定源/类型，产生目标或下一状态；
- **记忆**：把关联保存在激活状态/静息态里，之后能召回；
- **学习**：推理期根据局部监督更新被激活的路径，未激活路径不写；
- **路由**：按类型/上下文选择路径、头或状态，控制信息流向；
- **快痕迹**：短时激活的衰减/重置（作为激活系统的动态部分）。

## 3　最小联合任务（capability probe）

先做一个小而完整的 joint probe：

1. 在一跳循环关系上训练共享激活系统；
2. test 时引入一批**例外**：把某些 \((source,type)\) 的目标改成非规则目标；
3. 用局部学习把这些例外写入激活状态；
4. 用两跳/混合类型序列测试：路径必须同时使用共享规则、局部例外和类型路由；
5. 快痕迹激活/衰减/再激活，测短时偏好。

这样同一个 episode 同时需要：计算（关系）、记忆（局部例外）、学习（局部更新）、路由（类型序列）和快痕迹。

## 4　对照与因果干预

- **B（当前手工结构）**：作为上界/参照；
- **逐项消融**：无共享、无局部学习、无快痕迹、无类型；
- **模块化拆分**：把计算/记忆/学习/路由拆成独立参数/模块，匹配参数/状态/计算；
- **baseline**：A 表格、dense、TTT/Titans、小型 Transformer；
- **因果干预**：
  - 对同一激活条目 clamp/ablate/perturb，观察计算、记忆、学习、路由是否联动；
  - 路径消融 vs 随机消融；
  - 未激活行审计（最大改变量应为 0）；
  - 反向干预：局部更新后，后续两跳路径是否改变。

## 5　指标

- 共享泛化（one-hop in-rule）；
- exception 局部学习前后；
- 两跳 hard/soft accuracy、target_p、路径消融；
- 未激活写入量、active fraction；
- 模块化拆分 vs 激活系统的差；
- 参数/状态/计算量、训练稳定性、seed 方差。

## 6　候选计算逻辑 v0

先不强制“单 kernel”，但保持最小：

- 状态：每个类型 \(k\) 有若干激活通道 \(m\)，包含共享慢矩阵、逐边慢修正、快痕迹；
- 读出：通道分数经可训练混合/门控得到输出；
- 学习：共享/通道参数用训练信号；推理期局部更新只用局部误差；
- 快痕迹：可训练/可选的衰减与重置；
- 简化：通道数尽量小；先不做任务特设模块；
- 训练：先在 joint probe 上端到端训练；之后尝试把局部更新也做成可训练更新规则。

## 7　循环

每轮：joint probe → 消融/干预 → 诊断 → 简化或改计算逻辑 → 重训 → 拆分对照 → 再探针。

停止条件：四类功能能在同一激活系统里端到端工作并自然分工；匹配预算下不弱于模块化拆分；结构足够简洁；或确认失败并收窄。

## 8　第一轮结果（E19）

已完成 joint probe（5 seeds）：见 [E19 报告](memsoul-2.0-experiment-19-joint-capability.md)。

- base 两跳 1.000；例外注入后 0.013；
- h 快痕迹激活 transient 1.000、衰减后 0.013、再激活 1.000；
- 隔离单例外 local 1.000；16 条例外联合 local 1.000；
- 未触及 base 两跳仍 1.000；未激活行最大改变量 0。

重要修正：例外目标必须按全局 exception map 沿路径定义；按“每个查询只算自己的例外”会得到假干扰（0.8），实际是地面真值不一致。

结论：B 能通过四角色联合能力探针；但 B 的角色仍是人工设置的，尚未证明训练后自然分工或拆分版做不到。下一轮进入计算逻辑设计 v0：可训练多 factor/混合/门控、模块化拆分对照和因果干预。

## 9　第二轮结果（E20，ActivationCore v0）

见 [E20 报告](memsoul-2.0-experiment-20-meta-dynamics.md)。

- 冻结共享 A，只训练 per-type gate \(\theta/T\)、局部更新率 \(\eta\)、共享/局部混合权重；
- 1 步局部学习的 exception accuracy 0.058 → 1.000，base 1.000；
- 训练得到：T 0.1→0.018、theta 0.5→0.674、eta 0.2→0.579、mix_local 1→1.574；
- 5 seeds 稳定；但仍是 shared/local 两因子、A 冻结、无 h、单步 one-hop。

下一步：加入可训练 fast trace/混合，联合训练 A，多因子/多头，模块化拆分对照与因果干预。

## 10　第三轮结果（E21，联合训练共享 A）

见 [E21 报告](memsoul-2.0-experiment-21-joint-dynamics.md)。

- A、gate、更新率、混合权全部联合元训练；1 步 exception 0.058→1.000，base 1.000；
- 学到 T≈0.022、theta≈0.778、eta≈0.675、mix_shared≈0.853、mix_local≈1.739；
- 仍无 fast trace、无模块化拆分、无因果干预、无多跳/序列。

下一步：fast trace 可训练化、模块化拆分对照与因果干预。

## 11　第四轮结果（E22，可训练 fast trace；修正版）

见 [E22 报告](memsoul-2.0-experiment-22-fasttrace-training.md)。

- A、gate、eta、shared/local/h 混合、h 衰减全部联合训练；
- 初始与训练后 local+h 都 1.000；
- 延迟 3 步消融：fast-only 0.377、slow-only 0.598、local+h 1.000；两者互补；
- 学到 \(\lambda\approx0.732\)、mix_h≈1.439、mix_local≈1.363；
- 初版“h 冗余”是整行置 1 的 bug；修正为只重置目标边后，h 有独立作用。

## 12　第五轮结果（E23，fast-only 探针；修正版）

见 [E23 报告](memsoul-2.0-experiment-23-fast-only.md)。

- 关闭 local，仅用 shared A + h + gate 训练/评估；
- learned exception accuracy 在 delay 0/1/3/5/10 为 0.989/0.972/0.958/0.777/0.059；base 1.000；
- no-h 0.000；手动高 h 1.000；
- 修正后 additive h 在短延迟可独立承载新例外；初版“无法覆盖”是整行重置 bug；
- 训练 delay3 后 delay10 衰减到 0.06，体现短时窗口 trade-off。

## 13　第六轮结果（E24，模块化拆分对照）

见 [E24 报告](memsoul-2.0-experiment-24-split-control.md)。

- 独立 compute/memory/fast gates + input-dependent router；local 更新 memory 模块自身输出 \(p_M\)；
- 拆分版在 delay 0/3/5/10 都 exception 1.000、base 1.000；no-local 0.000，no-h 1.000；
- router memory ≈0.52；h 未被 split router 使用；
- 结论：**统一 gate 不是必要条件**；激活系统能端到端实现四角色，但“必须共享同一 gate”的强主张不成立；
- 参数预算未严格对齐（split 动态参数 68，unified E22 训练 A 时约 284），需要下一轮匹配对照。

## 14　第七轮结果（E25，同一激活条目的因果干预）

见 [E25 报告](memsoul-2.0-experiment-25-causal-probe.md)。

- baseline final/first 0.988/1.000；ablate local 0.150/0.150；clamp low 0/0；clamp high 0.988/1.000；
- perturb learning target 改变第一跳与最终目标（1.000）；
- h 在 local 已学后不改变最终结果；h 的独立作用见 E23；
- 结论：同一 local 条目同时被前向 gate 读取、被学习写入，并因果影响第一跳路由与两跳记忆。

## 15　第八轮结果（E26，unified vs split 参数/状态对照）

见 [E26 报告](memsoul-2.0-experiment-26-parameter-matched.md)。

- Unified E22（A 可训练，284 参数）：delay3 local+h 1.000；fast-only 0.377、slow-only 0.598；
- Split（A 可训练，324 参数）：delay0/3/5/10 都 1.000；no-local 0.000、no-h 1.000；
- 两边都能完成 joint capability；统一 gate 不是必需；unified 参数更少且 h 有独立贡献；
- 仍需严格参数匹配的容量控制。

## 16　第九轮结果（E27，共享算子 A 的因果干预）

见 [E27 报告](memsoul-2.0-experiment-27-shared-causal.md)。

- 共享算子 raw argmax：baseline 第一跳/最终 1.000/1.000；
- ablate A：第一跳/最终 0.025/0.013；redirect A 第一跳 1.000、最终 0.875；
- clamp A ×5/×0.2：都保持 1.000；
- 说明 A 是第一跳的计算因果来源；gate 饱和下 top-1 会并列，raw argmax 更干净；
- 因果证据已覆盖 local、shared A、h 三个部分。

## 17　目标域：连续世界第一版（E28）

见 [E28 连续世界探针](memsoul-2.0-experiment-28-continuous-world.md)。

- 连续状态/动作 + 切换线性动力学 + 中段 drift；
- online local（只更新活跃专家）pre/post MSE 0.0119/0.0210；
- shared online 0.0672/0.0455；local 明显更好；
- 这是连续世界/机器人方向的第一版最小验证；尚未加入 fast trace、隐藏 context、闭环控制。

## 18　连续世界第二轮（E29，瞬态 cue + fast trace）

见 [E29 报告](memsoul-2.0-experiment-29-continuous-fast-trace.md)。

- 连续切换线性动力学；context 只在 segment 起点给 one-hot cue，之后消失；
- fast trace gate 训练 \(\lambda≈0.835,\beta≈5.36\)；
- fast trace 的 no-cue MSE 0.0310 ≈ oracle 0.0315；no-memory 0.0660、shared 0.0627；
- 说明 fast trace 可以在连续世界中承载隐藏 context；仍无 local 在线更新/闭环/漂移。

## 19　连续世界第三轮（E30，fast trace + online local + drift）

见 [E30 报告](memsoul-2.0-experiment-30-continuous-local-fast.md)。

- 连续切换线性动力学；cue 仅 segment 起点；中段 drift；在线 local；
- fast_local pre/post MSE 0.0160/0.0205；oracle_local 0.0156/0.0189；
- no-memory 0.0553/0.0633；shared online 0.0602/0.0505；
- 连续世界中同时展示计算/记忆/学习/路由/快痕迹；仍无闭环/真实机器人。

## 20　连续世界第四轮（E31，闭环控制）

见 [E31 报告](memsoul-2.0-experiment-31-closed-loop.md)。

- 用模型预测做一步控制；context cue + fast trace；中段 drift；
- oracle pre/post 0.0263/0.0113；fast_frozen 0.0267/0.0259；fast_local 0.0292/0.0235；
- no_memory 0.0403/0.0293；shared_online 0.0458/0.0266；
- 闭环可工作；fast trace 重要；local 在闭环中的收益较小（误差信号/状态被压小）；仍是简化线性探针。

## 21　连续世界第五轮（E32，无 cue 隐藏 context）

见 [E32 报告](memsoul-2.0-experiment-32-hidden-context.md)。

- 去掉 cue；fast trace 用 expert 预测误差更新 mode posterior；
- oracle 0.0317；filter 0.0527（context acc 0.583）；no-memory 0.0678；shared 0.0568；
- filter_local 0.0405，但 context acc 降至 0.461；
- 说明误差 filter 只能部分推断隐藏 mode；学习与路由会互相干扰；当前 filter 仍手工结构。

## 22　连续世界第六轮（E33，可学习 recurrent router）

见 [E33 报告](memsoul-2.0-experiment-33-learned-router.md)。

- 无 cue；router 读上一步 per-expert error + hidden state；所有 router 参数训练；
- learned_router MSE 0.0370、context acc 0.930；oracle 0.0317；no-memory/shared 约 0.065–0.068；
- 相比 E32 手工 filter（0.0527/0.583）显著改善；
- 说明可学习快状态可以推断/维持隐藏 context；但 experts 仍 ridge 冻结、error 仍手工特征。

## 23　连续世界第七轮（E34，raw state/action router）

见 [E34 报告](memsoul-2.0-experiment-34-raw-router.md)。

- 去掉 per-expert error 输入；router 只读 raw \(\phi_t\) + hidden state；
- learned_router MSE 0.0444、context acc 0.900；oracle 0.0317；
- no-memory 0.0678、shared 0.0648；E33 error-input router 更稳（0.0370/0.930）；
- 说明 raw 连续输入能学出隐藏 context，但 recurrence 稳定性仍需改进；expert 仍 ridge 冻结。

## 24　连续世界第八轮（E35，joint experts + router 失败）

见 [E35 报告](memsoul-2.0-experiment-35-joint-experts.md)。

- random-init joint：oracle MSE 0.1572，learned 0.0554、context acc 0.431；experts 未分化；
- ridge-init joint：0.0541/0.669，反而差于 E34 冻结 experts 0.0444/0.900；
- 结论：当前不能声称所有自由度由任务 loss 训练得到；expert 对称性/信用分配是未解问题；需要辅助损失/EM/课程。

## 25　连续世界第九轮（E36，辅助损失仍未打破对称性）

见 [E36 报告](memsoul-2.0-experiment-36-joint-aux.md)。

- load balance（λ_bal=0.01）5 seeds：learned 0.0564、context acc 0.423；oracle gate 0.1598；
- seed0 网格：更强 λ_bal/λ_div 使 oracle 升到 0.258、context acc 降到 0.205；
- 辅助损失没有让专家分化；gate 均匀不等于 expert 专化；
- 仍需 EM/curriculum/部分监督或可辨识性机制。

## 26　连续世界第十轮（E37，curriculum）

见 [E37 报告](memsoul-2.0-experiment-37-curriculum.md)。

- Stage 1 expert 用 mode 标签梯度 supervised warmup；Stage 2 冻结 expert、训练 raw router；
- Stage 2 0.0379/0.931；E34 ridge+router 0.0444/0.900；E33 error-input router 0.0370/0.930；
- Stage 3 小学习率 joint 仍退化到 0.0602/0.680；
- 收窄：有监督 warmup + 冻结 experts 的 curriculum 可行；仅预测 MSE 的 joint 训练不稳定。

## 27　真实机器人数据第一轮（E38，DROID next-proprio）

见 [E38 报告](memsoul-2.0-experiment-38-droid-proprio.md)。

- DROID droid_100（100 episodes）；冻结 ResNet18 vision+wrist 特征 + proprio + action → next proprio；
- 5 seeds：persistence 0.03487；frozen ridge 0.03295；online local 0.03098；
- 去掉视觉后 frozen 0.02852、online 0.02854：当前视觉特征对 next-proprio 没帮助；
- 结论：真实机器人数据上 online local 有效，但“冻结 ResNet + 线性”不是好的视觉本体世界模型。

## 28　真实机器人数据第二轮（E39，DROID next-vision）

见 [E39 报告](memsoul-2.0-experiment-39-droid-visual-world.md)。

- 目标：next exterior vision feature / 5-step visual delta；
- next vision：persistence 0.01342；frozen 0.02180；online local 0.01621；
- h5 delta：persistence 0.04550；frozen 0.11260；online local 0.06515；
- online local 改善 frozen，但都没有超过 persistence；
- 说明当前固定视觉特征 + 线性激活核心不足以建模真实视觉未来；需要更强表征/时序/非线性/多头或不同任务。

## 29　真实机器人数据补充（E40，DROID MLP 基线）

见 [E40 报告](memsoul-2.0-experiment-40-droid-mlp.md)。

- next-vision 上用 1046→256→256→512 MLP，20 epochs；5 seeds；
- MLP 测试 MSE 0.18394 vs persistence 0.01342（严重过拟合）；
- 说明并非“线性模型太弱”就能解释；高维视觉未来预测需要不同任务/结构/表征。

## 30　真实音频第一轮（E41，ESC-50）

见 [E41 报告](memsoul-2.0-experiment-41-audio-world.md)。

- ESC-50 log-mel（64-d，16kHz，hop=256）；输入当前帧；
- next frame 5 seeds：persistence 0.73466；frozen 0.71318；online local 0.70711；
- h5 delta：persistence 4.07628；frozen 3.79120；online local 3.58384；
- 真实音频上固定特征+局部在线更新超过 persistence；与 DROID 视觉的失败形成对照。

## 31　基础工作：无标签 EM（E42）

见 [E42 报告](memsoul-2.0-experiment-42-em-experts.md)。

- 5 seeds CPU（当前默认）；无标签 EM + raw router；
- raw router 0.0445；raw context acc 0.264；
- **permutation-matched context acc 0.672；matched oracle MSE 0.0377**；
- no-memory 0.0673；shared 0.0648；
- GPU 历史结果：raw router 0.0416、matched 0.929、matched oracle 0.0316；设备/RNG 差异明显，当前以 CPU 为准；
- 结论：EM 在置换下可恢复真实 mode；此前“未恢复”是标签对齐错误；但 CPU 下对齐/预测程度中等。

## 32　基础工作：时间先验 HMM-EM（E43）

见 [E43 报告](memsoul-2.0-experiment-43-hmm-em.md)。

- E-step 用 sticky HMM（stay=0.8）forward-backward；γ=200；5 seeds CPU（当前默认）；
- raw router 0.0545；raw context acc 0.294；
- **permutation-matched context acc 0.736；matched oracle MSE 0.0317**；
- no-memory 0.0677；shared 0.0648；
- GPU 历史结果：raw router 0.0377、matched 0.954、matched oracle 0.0317；
- 结论：HMM-EM 的专家对齐（matched oracle 0.0317）更好，但 CPU 下 raw router 仍未充分利用；设备差异需固定。

## 33　基础工作：Transformer 共同设计阶梯（E44，CPU）

见 [E44 报告](memsoul-2.0-experiment-44-transformer-ladder.md)。

- 隐藏 context 连续任务；5 seeds CPU；D=32、2 layers、4 heads、500 epochs；
- shared 0.06475；oracle 0.03171；persistence 0.06926；
- standard Transformer **0.03289**（27,010 params）；
- addon 0.03239（43,924 params，paired 差 SE 0.00063，不显著）；
- coded 0.03293（27,218 params）；activation-only E43 CPU 0.05452；
- 结论：标准 Transformer 接近 oracle；activation FFN 替换无优势，add-on 多参数且不稳健，activation-only 尚未超过标准 Transformer。

## 34　基础工作：因果 HMM filter 教师改善 router（E45，CPU）

见 [E45 报告](memsoul-2.0-experiment-45-router-filter.md)。

- 5 seeds CPU；E43 experts 固定，只用因果 HMM filter posterior 作为 router 辅助目标（λ=0.01）；
- router MSE 0.05452→**0.03794**；matched context acc 0.736→0.874；
- no-teacher 控制复现 E43（0.05452）；
- 对比 E44 standard Transformer 0.03289、oracle 0.03171：activation-only 仍略低，但差距缩小；
- 下一步需要验证教师/重启/训练预算，并继续拆分 experts、router、teacher 的贡献。

## 35　基础工作：router 参数预算对照（E46，CPU）

见 [E46 报告](memsoul-2.0-experiment-46-router-capacity.md)。

- 5 seeds CPU；E45 同一 HMM-EM + filter teacher，只改 router hidden H；
- H=16/430 params：0.03794、matched 0.874；
- H=32/1,342：0.04299、matched 0.821；
- H=160/27,070（约等于 Transformer 27,010）：0.06548、matched 0.502；
- 结论：参数匹配后 activation-only 反而更差；容量不是瓶颈；standard Transformer 0.03289 仍最佳。

## 36　基础工作：GRU router（E47，CPU）

见 [E47 报告](memsoul-2.0-experiment-47-gru-router.md)。

- 5 seeds CPU；HMM-EM experts + 因果 filter teacher；
- GRU H=16 1,185 params：router 0.03689、matched context acc 0.910；
- E45 tanh H=16：0.03794、0.874；E44 standard Transformer 0.03289；
- 结论：GRU 略优于 tanh，训练预算不是主要瓶颈；仍落后于标准 Transformer。

## 37　基础工作：GRU 隐藏维度对照（E48，CPU）

见 [E48 报告](memsoul-2.0-experiment-48-gru-hidden.md)。

- H=8（417 params）5 seeds：router 0.03473、matched context acc 0.956；
- H=16：0.03689；H=32/64 seed0 更差；
- standard Transformer 0.03289；activation-only 仍高约 5.6% MSE；
- 小 GRU 最优，继续加容量或 epochs 不是主要解法。

## 38　基础工作：直接 filter gate 与 teacher 诊断（E49，CPU）

见 [E49 报告](memsoul-2.0-experiment-49-filter-gate.md)。

- 5 seeds CPU；direct causal filter gate 0.05062、matched 0.639；
- learned router：E45 tanh H=16 0.03794、E48 GRU H=8 0.03473；
- standard Transformer 0.03289；
- 结论：filter gate 本身不够好；learned router 能超过 teacher；teacher 质量不是唯一瓶颈。

## 39　基础工作：两层 GRU（E50，CPU）

见 [E50 报告](memsoul-2.0-experiment-50-gru-layers.md)。

- 5 seeds CPU；2-layer GRU H=8 849 params：router 0.03868、matched 0.884；
- 1-layer GRU H=8（E48）：0.03473、0.956；
- standard Transformer 0.03289；
- 结论：增加深度未改善；1-layer 小 GRU 仍是当前最好 activation-only。

## 40　基础工作：漂移下的在线局部适应（E51，CPU）

见 [E51 报告](memsoul-2.0-experiment-51-online-drift.md)。

- 已知 context，3 modes，50/50 clean/drift；5 seeds；
- standard Transformer clean/drift：0.02805/0.02955；
- activation frozen：0.02771/0.02905；
- **activation online local：0.00462/0.01145**；
- 在线局部更新在 drift 下明显优于 frozen Transformer；但尚无 TTT baseline，且任务对 activation 结构有利。

## 41　基础工作：Transformer TTT 基线（E52，CPU）

见 [E52 报告](memsoul-2.0-experiment-52-ttt-baseline.md)。

- 5 seeds CPU；full TTT（Adam lr=1e-4）：clean/drift 0.02889/0.02997；
- frozen Transformer：0.02805/0.02955；
- activation online local：0.00462/0.01145；
- 结论：简单 online TTT 未改善 frozen Transformer；activation online 仍有优势；TTT 超参未系统调，后续需 validation。

## 42　基础工作：hidden context + online local（E53，CPU）

见 [E53 报告](memsoul-2.0-experiment-53-hidden-online.md)。

- 5 seeds CPU；hidden context，clean/drift；
- standard Transformer frozen：0.03289/0.03156；
- activation frozen：0.03473/0.03159；
- activation online local：0.01116/0.01850；
- 结论：hidden context 下 online local 仍显著优于 frozen Transformer；但尚无 hidden-context TTT baseline。

## 43　基础工作：hidden-context TTT（E54，CPU）

见 [E54 报告](memsoul-2.0-experiment-54-hidden-ttt.md)。

- 5 seeds CPU；full TTT lr=1e-4：clean/drift 0.03068/0.03111；
- Transformer frozen：0.03289/0.03156；
- activation online local：0.01116/0.01850；
- 结论：TTT 轻微改善 clean、几乎不改善 drift；activation online 仍明显更好；TTT 超参仍待 validation。

## 44　基础工作：hidden-TTT 学习率敏感性（E55，CPU）

见 [E55 报告](memsoul-2.0-experiment-55-ttt-lr.md)。

- full TTT lr=1e-5：clean/drift 0.03136/0.03052；
- full TTT lr=1e-4：0.03068/0.03111；
- activation online：0.01116/0.01850；
- 结论：TTT 对 lr 敏感，但都远未达到 activation online；仍需完整 validation/其他 TTT 变体。

## 45　基础工作：噪声与缺失状态（E56，CPU）

见 [E56 报告](memsoul-2.0-experiment-56-noise-partial.md)。

- 5 seeds CPU；Transformer frozen：clean/drift/noise/mask 0.03289/0.03156/0.04054/0.08794；
- activation frozen：0.03473/0.03159/0.04196/0.08762；
- activation online：0.01116/0.01850/0.01869/0.05247；
- online local 在噪声/缺失下仍改善，但 mask 绝对误差仍高；noise/mask 下暂无 TTT 对照。

## 46　基础工作：noise/mask TTT 基线（E57，CPU）

见 [E57 报告](memsoul-2.0-experiment-57-noise-ttt.md)。

- 5 seeds CPU；noise：frozen 0.04054、TTT 0.03829、activation online 0.01869；
- mask：frozen 0.08794、TTT 0.09062、activation online 0.05247；
- 结论：TTT 在 noise 略改善、mask 反而更差；activation online 仍明显更好。

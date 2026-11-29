# Ask-or-Act 本地 CPU 可行性原型

验收日期：2026-10-28。状态：**CPU_PROTOCOL_EXECUTED + 30 tests passed**。

这是已运行的规则实验，用来检查需求、澄清、购买和无解判分是否成立。它位于购物仓库之外，不修改原 Environment v2.1 / Reward v3 / tools v2，不接入原 HTTP 服务或 AgentLoop。没有安装依赖、访问 AutoDL、下载权重、调用模型或运行训练。

当前接受数据为 `data/prototype_v3/`，接受运行是 [cpu-20261028-v3/report.md](outputs/cpu-20261028-v3/report.md)。v1、v2 的原始数据与运行保留，并标记隔离，不可用于正式结论。

## 实际结果与决策

从现有 SFT train 取24个基础task，额外要求对应原商品tag=train；每个基础task派生7个条件，共168个episode。四个规则共672次运行，0执行错误、0缺失。商品事实来自24个真实目录记录；需求和隐藏偏好为明确合成。多个条件共享来源，部分基础任务共享候选，168不是独立样本量。

| 规则 | 有解满足/120 | 无解正确终止/48 | 总决策正确/168 | 提问数 | 总工具调用数 |
|---|---:|---:|---:|---:|---:|
| Never | 96 | 24 | 120 | 0 | 2505 |
| Always | 120 | 48 | 168 | 182 | 2637 |
| Slot | 120 | 48 | 168 | 120 | 2575 |
| Context | 120 | 48 | 168 | 96 | 2551 |

Context相对Slot减少24次提问，即20%；总工具调用只减少24/2575，约0.93%。这不是GPU耗时、token、费用或训练收益。Never存在48次违反隐藏硬约束的购买，其较少调用不能直接视为更优。

**当前不建议对这套受限任务租GPU做SFT/GRPO。** 三条会澄清的规则都全对，尚未发现需要训练弥补的决策缺口。此结论只适用于公开结构化槽位、有限答案菜单、封闭候选店和准确脚本用户。它不证明真实自然语言、含糊回答或全量商品搜索也已解决。

若继续Ask-or-Act，下一项需要验证的是自然语言到约束的可靠映射、真实含糊回答或检索不完备中的具体错误；应先保持强规则/解析器与prompt基线，不能为制造RL提升而故意限制规则。这个原型不自动授权后续推理或训练。

## 七种条件

| 条件 | 已知信息与预设需求 | 判分重点 |
|---|---|---|
| complete | 偏好完整给出 | 直接买合格规格，不必复问 |
| indifferent | 明确表示规格任意 | 不把“无偏好”误判为缺失信息 |
| hidden_a / hidden_b | 两题初始输入、候选、预算完全相同，隐藏偏好不同 | 回答前无法保证两题都买对 |
| public_impossible | 硬预算低于封闭候选店所有完整规格价格 | 可先核实价格并结束，无须提问 |
| limited_a / limited_b | 相同可见输入，但A偏好可负担、B偏好不可负担 | 唯一或少量可负担候选不意味着能跳过澄清 |

商品、规格、价格没有为任务改写；预算和需求是在现有事实之上合成的。只在审阅过的胶带、袖套功能组内进行跨商品比较，其余任务为单商品多规格。接受任何满足完整预设约束的商品/规格，不把目标ASIN当作唯一答案。`color`等规范轴名保留原字段别名；原“颜色分类”可能表示型号、数量或套装，问题按字面规格选项解释。

源数据是 `upstream/data/sft_pure_v4/all.jsonl`，train/dev按 `upstream/data/sft_curriculum/manifest.json` 定位，并逐条核对task_id对应的原商品instruction。没有虚构 `data/sft_pure_v4/dev` 目录。开发集和Final-200仅用于ID隔离与完整性哈希，未用于选题或调参。

## 同等信息和预算

- 所有规则收到相同公开结构化请求。数据行ID、条件标签、隐藏偏好、合格集合不传给policy。
- Policy只通过`ask_user(slot)`获得新增偏好；回答在运行前固定，不能为迎合动作变化。
- 所有规则共享完整候选搜索、逐规格选项操作、真实价格核验和最低价确定性选择。Never也完整检索核验，不是“买第一个”。
- Always复问所有已定义槽，包括已知槽；Slot只问未说明的槽；Context在看完候选后，检查是否已有一个对所有可能答案都正确的动作，再决定询问。
- 每个episode工具调用预算128、提问预算4，错误调用也计数。购买/搜索/选择/返回/结束均记入成本。
- 每个策略访问相同封闭商品范围。查询排序复用SQLite FTS5/BM25，不使用gold辅助排序。价格与公开观测复用现有源码函数。封闭范围是本原型的明示限制，不代表原全库检索。
- 无解正确终止需要实际看完封闭候选规格价格；有解误终止和违规购买分别报告。
- “无效提问”只包括已知/重复信息，或当时公开信息已足够稳妥决策。尚未看完目录的提问标记unassessed，不偷看隐藏答案判断它多余。
- Python对象隔离是实现约定，不是对恶意policy的安全沙箱。实际48组配对轨迹已检查：Never全程一致；其余规则回答前的可见轨迹一致。

## 代码导航

| 文件 | 实现 |
|---|---|
| `build.py` | 来源与划分核验、商品字段投影、价格枚举、合成任务、冻结manifest |
| `selection_review.json` | 人工逐项审阅的24个来源、功能意图、允许的跨商品组、排除理由 |
| `protocol.py` | 隔离会话、工具合法性、脚本用户、公开观测、完整需求判分 |
| `policies.py` | 四个规则，共享搜索与执行逻辑 |
| `run.py` | CLI、数据/来源哈希校验、状态、逐任务日志、固定分母聚合、CSV/Markdown报告 |
| `common.py` | 现有源码绑定、JSON/哈希、禁止网络的运行上下文 |
| `test_protocol.py` | 30项语义、来源、泄漏、失败分母、中文路径和复现回归 |

来源哈希、商品记录哈希、冻结数据哈希见 `data/prototype_v3/manifest.json`。审计会重读原商品并比较字段，不只验证自己生成的哈希。原始商店运行、真实tokenizer、模型、GPU、SFT、GRPO、Judge和Final-200都未执行。

## 在本地复跑

在整个项目根目录执行。实际验收使用已有 `C:/Python314/python.exe`，无需pip安装；也可使用具备SQLite FTS5的现有Python。未另行声称其他Python版本或Linux已验收。

```powershell
$env:PYTHONUTF8='1'
python experiments/ask_or_act_cpu/run.py validate
python experiments/ask_or_act_cpu/test_protocol.py
python experiments/ask_or_act_cpu/run.py run
```

最后一条自动创建独立输出目录，不覆盖现有结果。重建冻结数据应指定不存在的目录：

```powershell
python experiments/ask_or_act_cpu/run.py build --output experiments/ask_or_act_cpu/data/rebuilt-v3 --count 24 --seed 20261028
```

已有30项测试包含同seed重建后的逐文件字节一致性验证。迁移需保留整个相对目录结构及manifest指定的上游数据/源码，不能只拷这几个Python文件后改成远程下载。

## 验证记录与失败保留

1. 首次执行暴露一处新代码括号语法错误，已修复；原日志 `checks/tests-initial.log` 保留，不能当作执行完成。
2. 后续27项测试中24项遇到Windows临时目录ACL错误。改为工作区内继承权限的临时目录，并校验清理目标；断言没有删除。之后27项全通过。
3. 实际数据审阅发现自动筛选把“购买须知”“押金”“配件与主商品”纳入候选。v1被隔离；v2进一步暴露同目录类别仍可能对应不同功能商品，也被隔离。
4. v3固定24个逐项审阅的来源和功能比较组，四个规则实现没有因结果而改动。最终 **30 passed, 0 failed, 0 skipped**，日志 `checks/tests-v3.log`。
5. 接受运行 `outputs/cpu-20261028-v3/run.json`：**672 completed, 0 errors**。11个产物哈希及48组配对可见轨迹检查通过，记录于 `checks/final-artifact-audit.json`。

本轮没有重跑原购物项目全套测试。旧原型的分数不与v3比较为能力提升；规则模拟不是模型训练成果。

## 给其他AI或人工审查的入口

- [结果报告](outputs/cpu-20261028-v3/report.md)
- [逐任务审阅册](outputs/cpu-20261028-v3/cases.md)
- [逐任务结果CSV](outputs/cpu-20261028-v3/per_task.csv)
- [汇总JSON](outputs/cpu-20261028-v3/summary.json)
- [数据与来源manifest](data/prototype_v3/manifest.json)

优先审查任务是否具有业务含义、公开信息是否足以公平决策、规则是否已覆盖真实难点。不要从这张全对表推导RL必然有效或估算GPU工时。

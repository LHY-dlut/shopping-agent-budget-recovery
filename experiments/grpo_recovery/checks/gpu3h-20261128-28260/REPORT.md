# 真实20步GRPO与配对开发评测：2026-11-28

状态：**PILOT20_TRAINED + EXPORTED + ACTUAL_LORA_RELOADED + DEVELOPMENT_PAIRED_EVALUATED + BACKED_UP**。

结论：完整链路已经真实运行；**本次20步小试没有提高三个开发面板的正确率**。旧题与恢复首页逐题成功/失败集合相同，checkout各有一题得失、净变化为0。不能把工程验收、非零参数变化或修复推理适配器，写成RL能力提升。

## 结果：三面板独立，不合并首页与checkout

| 冻结面板 | SFT | SFT+GRPO（20步） | 正确率差 | 说明 |
|---|---:|---:|---:|---|
| 旧题首页24 | 19/24（79.17%） | 19/24（79.17%） | 0pp | 19题共同成功、5题共同未验证成功 |
| 恢复题首页36 | 26/36（72.22%） | 26/36（72.22%） | 0pp | 26题共同成功、10题共同失败 |
| 恢复题checkout36 | 27/36（75.00%） | 27/36（75.00%） | 0pp | 26题共同成功，SFT独有1、GRPO独有1 |

每模型96次真实任务执行，两模型合计192次；首页与checkout复用相同36个恢复task_id但起始状态/协议不同，不能称作192个独立任务或合并成功率。所有分母完整，缺失0。只保留各模型在本协议下的第一次尝试，未重试失败任务挑结果。

主指标是经过冻结规则认证的任务合同正确率，不等于原生strict-gold。原生gold_purchase且reward_valid=true另记：旧题18/24、恢复首页15/36、checkout17/36，两模型均相同。旧题中的needs_review_facts/needs_review_product保留，未用LLM猜评分；Judge面板null，口径为deterministic_only。

按来源组合重采样（每面板12组、组间来源无重叠），观察到的配对差95%区间：旧题[0,0]、恢复首页[0,0]、checkout[-8.33pp,+8.33pp]。前两项退化为0是因为这组样本逐题正确性完全相同，不证明总体效应严格为零。单训练seed、小开发面板，不作泛化或统计显著提升结论。

## 错误分解

恢复首页两模型相同：授权购买21、证据完整弃购5；超预算购买4、未授权SKU2、未知实际价格购买2、错误弃购1、上下文超限1。主页neither条件下只有5/12合格弃购，仍是明显短板；switch为11/12，within为10/12。

checkout两模型均为授权购买20、合格弃购7、超预算购买4、上下文超限1。SFT未授权SKU3/错误弃购1，GRPO未授权SKU2/错误弃购2；行为类型有变化，整体正确数没有变化。neither两模型均7/12，switch9/12，within11/12。

旧题两模型均：验证购买19、wrong_price2、needs_review_facts1、needs_review_product2。该24题是旧能力监测，不能代表全领域能力保留已证明。

## 真正训练了什么

- 模型：Qwen3.5-2B，固定base revision `15852e8c16360a2fea060d615a32b45270f8a8fc`。
- 起点：全assistant混合SFT control `mix-20261125-1856/control/merged`，完整权重SHA `f10d85456bc92256211778351fd1b9b4e3ccd054883797c7327ee9618b759262`。
- 训练池：997普通＋132恢复＝1129唯一任务；开发36、smoke6分开，原1000和旧998池未改。这里是**从1129池采样训练**，不是把1129条都训练了一遍。
- 固定学习设置：GRPO、组内std归一化关闭、token-mean、n=4、temperature=1.0、top_p=.9、KL loss .01、lr=1e-6、microbatch1、12K、每次最多256生成token、每题最多35环境动作。原生Reward v3与授权SKU合同奖励保留。
- 正式成功run：`grpo20-20261128T043453-metadatafix`，native run `grpo-train-20261128T051559Z-aa44d9e4`。
- 真正完成20个原生optimizer_step事件、20次独立AdamW测量；71批生成、9次跳过，均与更新数分开。
- 568个本地可训练张量，每张量32个固定位置，共18176个参数抽样值；20步梯度/参数样本均有限，参数差异均非零，逐步before/after指纹链连续。
- 梯度范数范围0.0974420–0.3273475；每步抽样L2变化2.7613e-5–7.6693e-5；初始至最终累计抽样L2为0.0005027247。**这些是抽样变化，不是完整模型/完整adapter的L2。**
- 原生训练进程05:16:05–05:49:28 UTC，约33分22秒，含初始化/生成/更新/保存；包括预检的native run约33分28秒。
- 每5更新保存，自己的actor checkpoint最多留1份；最终保留global_step_20，模型shard10981628705字节、optimizer187206699字节，extra_state、data进度与HF元数据齐全，整份检查点目录11188860265字节。没有删除历史实验检查点。
- RTX PRO 6000 Blackwell Server Edition、97887MiB。成功run的5秒设备采样峰值53991MiB，约52.73GiB；不是精确瞬时峰值，不能外推24K或其他配置。

## 训练信号的实际构成

记录的生成轨迹568条：普通520、恢复48；对应生成组142个：普通130、恢复12。

真正进入20步优化的是160条轨迹、40个组：普通152条/38组，恢复8条/2组。**恢复题只占有效训练组5%**，低于池中132/1129≈11.7%。不把池配比当成实际训练曝光。

两个有效恢复组分别是第4步within（奖励1,1,-.5,1）与第20步neither（奖励-1,.8,.8,-1）；有效switch组为0。详见本目录 `training-signal-analysis.json` 与证据内 `training-exposure-final.json`。

这说明该小试中恢复任务的有效信号很少，且核心弃购对照只在最后一步出现，是后续设计采样消融的具体线索；**不能仅凭这一轮断言它是无提升的唯一原因**。20步少、lr较小、greedy对小参数变化不敏感等也可能相关。不能得出GRPO整体无效。

## 导出与实际LoRA加载

复用官方 `verl.model_merger merge --backend fsdp` 导出最终第20步；基座与SFT起点**字节级一致**，不是仅目录存在。

真正训练增量在独立LoRA，权重SHA为：

`66a643ed438c8a9ac970e27fdace26c98fc4a46ea5578f0cb68f56ba38edc0ea`

不是旧两步smoke的1499…适配器。官方导出后按保存的A/B键生成精确目标路径，避免短名proj误匹配视觉Conv3d；不改权重。HF+PEFT实际加载后568个张量逐一与文件一致，`adapter_applied=true`，再进行全部GRPO任务。

两模型用同一冻结Chat V5、12K、greedy/pass@1、seed42、完整公开历史、相同tools、相同环境/索引和动作预算，无额外购买预算guard。vLLM原生renderer会把chat-tokenizer EOS与generation配置EOS合并，已用已安装源码核实；没有为本次修复改变GRPO学习配置。

SFT与GRPO第5步检查点保存的tokenizer在六条固定初始训练提示上的input_ids逐一完全相同（2133/2132/2132/2114/2113/2114），EOS均248046、pad均248044。仅说明这些固定提示的token对齐，不宣称所有输入定理。最初诊断错误使用BatchEncoding键数作为长度2，原件保留，随后提取真实input_ids纠正。

## 三个真实运行缺口与保留的失败

1. **HF EOS不匹配。** 原生生成配置EOS248044，chat tokenizer EOS248046。旧实现遇到im_end还继续生成假的user/tool_response直到256。原始token记录证明这一点。修复为两个合法结束符的并集；同一旧smoke适配器从256截断变为41token正常工具返回，256上限和截断拒绝未删除。这是推理适配修复，不是RL提升。
2. **第二轮Qwen模板参数类型。** OpenAI wire规范的function.arguments为JSON字符串，而模板需要mapping。一次V4任务在首次合法搜索后因模板TypeError失败。复用既有SFT normalize_messages_for_chat_template，只转换深拷贝；原消息/工具反馈不变。V4失败单独保留，正式两模型均用重新冻结的V5，未混用协议。
3. **混合worker可选元数据。** 第一次20步尝试在3个真实更新后，DataProto.concat发现trace_target长度4而batch8。部分worker完全缺少该可选字段。只改AgentLoop一处：每条输出都提供trace_target，缺失为None；保留原断言、全部样本和实际标签。CPU使用固定SDK concat源码复现/回归，服务器重新前检后独立重试。

原失败run `grpo20-20261128T043453` 的3次更新未到第5步检查点，不能恢复完整状态，故成功重试从同一SFT重新20步。**本模型是20步，不是3+17；两次尝试合计计算了23次更新。** 失败日志、三个参数样本记录和两个native run均在证据中。

学习算法、数据、奖励及模型起点没有为“凑20步”调整，未伪造奖励、删除断言或丢弃未完成任务。

## 效率结果的边界

共同成功任务的动作总数两模型相同：旧题154、恢复首页128、checkout55。生成token也基本相同（旧题3427→3422，另两面板3815/1400均不变），没有可靠的策略效率收益。

共同成功任务的中位延迟实测：旧题6.34→8.35秒，恢复首页4.49→6.15秒，checkout1.75→2.42秒。GRPO用叠加PEFT服务，而SFT已合并进基座；LoRA额外计算开销混入延迟，因此不能仅凭此表把全部变慢归因为RL策略退化。部署合并优化及数值等价验收另行安排，本轮未做。

## 本地验收与文件导航

本轮改动的CPU汇总命令实际 **62 passed、0 failed**，见 `../../tests-current-session-final.log`：EOS/消息规范化6、混合元数据及恢复奖励41、20步包装器8、导出/后处理门槛7。旧版本整个重建测试/历史旧奖励测试不属于这个选择集，不声称全仓green。较早本地HTTP曾因沙箱回环限制失败，正常本地权限复跑通过，日志保留。

核心代码均位于workspace `experiments/grpo_recovery/`，训练内核仅一处元数据修改在upstream：

| 文件 | 用途 |
|---|---|
| hf_eval_service.py、eval_protocol.py | EOS/输入格式适配与版本冻结；源码也封入证据 |
| diagnose_tool_generation.py | 原始token、EOS及LoRA逐张量诊断，不产生任务分数 |
| upstream/.../adapter/agent_loop.py | 可选私有字段统一None槽位 |
| run_pilot_session.py、grpo_smoke_probe.py | 原生20步入口、数学不变AdamW抽样与设备采样 |
| finish_pilot_session.py | 20步证明门槛、官方导出、基座精确等价、加载/评测串行执行 |
| collect_pilot_results.py | 基线不可变性、最终统计、失败/配置/源码/权重归档 |
| ready-metadata-v6/ | 单文件元数据训练修复包，数据/奖励/超参不变 |
| eval-v5/ | 正式两模型使用的固定消息适配/EOS协议；V3/V4历史不覆盖 |

主要原始文件：

- `evidence/session/final-results.json`：完整结果、检查点清单、更新/参数证据、两模型配对及资源数据。
- `evidence/session/evaluation-chat-v5/`：两模型逐题JSON、压缩轨迹、summary.json、by_task.csv、per_task.jsonl、REPORT.md。
- `evidence/session/retry-metadata-v6/pilot-verification.json`：20个原生事件与20次真实AdamW测量。
- `evidence/session/retry-metadata-v6/grpo20-v5-loaded.json`：实际加载新LoRA、568张量及EOS身份。
- `evidence/native-runs/`：失败3步和成功20步的原生配置/退出码/日志，及官方导出记录。
- `training-signal-analysis.json`：恢复任务有效组及累计参数抽样分析。

服务器保留最终完整检查点：

`/root/autodl-tmp/shopping-agent/outputs/pilots/grpo-recovery/grpo20-20261128T043453-metadatafix/global_step_20`

训练部署为 `/root/autodl-tmp/grpo-recovery-metadata-v6`，评测部署为 `/root/autodl-tmp/grpo-eval-chat-v5`。本地直接运行当前评测源码时需显式指定 `--protocol experiments/grpo_recovery/evaluation/protocol-v5.json`；旧V3冻结文件保留，不能用新源码重建旧版本。

## 备份、保护项与关机

| 归档 | 字节 | SHA256 |
|---|---:|---|
| pilot20-final-evidence.tar.gz | 1566110 | `4ad5ada989a72e33be30e6ff01d1b1819388cb6bc16fa37ed0176692de067aa8` |
| grpo20.adapter.tar.gz | 31041261 | `3081a5e924248cea5690f47feb939dcdeddc7844c35371410477609067595a97` |

两个包都已下载、逐包SHA核对、安全解包；适配器权重SHA还独立匹配实际服务回执。证据563成员，含失败尝试、固定协议、实际源码和完整评测；adapter归档5成员。完整11GB检查点留数据盘，小型adapter与结果已本地保全。

早期96条SFT基线备份与最终SFT的96份结果＋96份轨迹共192文件逐一字节匹配，没有在看到GRPO后改基线。

关机前pyproject/lock、原1000与旧998数据SHA均与原审核值一致；未重装ML依赖、下载新权重或删除旧实验。本次新run中间checkpoint按事先约定轮转。数据盘余16950222848字节，约16.95GB；下一轮独立大checkpoint训练前需要先做空间安排，不能直接再开第二个run。

2026-11-28 **14:03:03（UTC+8）**在全部结果及适配器本地校验后已发送平台关机信号，SSH远端关闭，复查Connection refused/退出255；账单状态未查询，不报虚构费用。接管12:34:53至关机约88分钟，未耗满用户授权三小时；容器此前已运行的时长单列、不冒充本轮精确计费时间。

## 仍未完成与下一步建议

Final-200、LLM Judge、完整optimizer/scheduler/data恢复及独立actor/rollout权重哈希核验仍为NOT_RUN。这一轮是**真实20步小试＋完整配对开发评测**，不是全量正式训练或最终效果验收。

下一步优先本地整理“恢复有效信号稀疏”的原因和错误轨迹，冻结一个采样消融：保持同源隔离、数据/奖励/学习设置，单独比较普通/恢复任务的有效组配额。它是有数据依据的候选，不预填能提升。先做CPU分层采样/恒奖励组回归与空间方案，再决定GPU预算；本轮未追加任何消融或100步训练。

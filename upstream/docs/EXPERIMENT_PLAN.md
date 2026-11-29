# 实验计划与验收门槛

## 当前执行方向（2026-11-29，本地审计后修订）

V7和V8真实两步smoke均仅更新一次、已停止；下方GPU未执行等描述属于其历史准备阶段。最新69项选定CPU回归及原生16轨迹重放支持：不再以每步普通1＋恢复1作为默认硬门槛。候选为均衡提案、有效完整两组优先、两类皆有则优先混合，原过滤/奖励/学习配置/1129池/ChatV5/12与120批及时间预算保持。V8记录只有两有效组，不能反事实宣称已够两次更新。新候选仅CPU可测，尚未接入SDK或形成上机包，先继续本地工作，保持GPU关闭。

19581标注修订单独待审、不混入采样对照；没有全局归一化或奖励放宽。冻结ChatV5应取上一部署包内的protocol，不能误用不同的通用暂存文件。详细证据、原因矩阵、未验证项和修正协议见workspace `experiments/grpo_recovery/checks/signal-audit-local-20261129/REPORT.md`。

## 配额机制已部署、CPU验收完成，GPU仍未执行

2026-11-28无卡实测完成quota-v7源码/SDK补丁部署、8项外层和8项内部命令、18次脚本fixture回放、6题真实HTTP及同端口重启/清理；两个真实配置检查均未导入引擎。原1129池、奖励和Chat V5不变，原数据/依赖配置哈希不变；不将这些CPU结果视为新模型得分。证据已下载校验并请求关机，SSH拒连。

下一步先审阅存储保留方案：当前仅剩16.94GB，两份已确认重复导出基座可释放约8.85GB但尚未删除；完整检查点没有本地全量备份。需给独立两步验收、其保存状态、pilot检查点轮换和导出留空间。新配额GPU有效率、梯度、速度、显存和模型收益仍NOT_RUN，不自动启动训练。完整结果与候选精确路径见workspace `experiments/grpo_recovery/checks/no-card-quota-20261128-28260/REPORT.md`。

## 新冻结的单项消融：恢复有效组配额（本地准备完成，GPU NOT_RUN）

已从保存的192次执行分析48条未验证成功轨迹。恢复首页重点错误是超预算购买、未授权规格/商品、实际价未知仍购买，以及过早弃购/上下文超限；不能期待一种采样改动解决全部错误。训练记录中44普通/4恢复组合格，46组暂存接受，实际只训练38普通/2恢复组；缺口来自提案稀少及窗口跳过后的丢弃，仍属观察性线索。

下一项仅改变采样：原1129唯一任务池内均衡普通/恢复提案，经原有有限、有效、非恒定奖励组过滤后，每次优化普通1组＋恢复1组，每组4条。不改变奖励、损失归一化、lr/KL、SFT起点、12K/256/35动作或Chat V5。均衡提案与过滤后接纳配额作为一项采样干预，不能分别归因。两步验收/20步小试分别新起，生成全局上限12/120，原每窗口3批/连续10次跳过不变；不足就如实失败，不制造信号或借配额。

主观察仍为恢复首页合同正确率、对应错误类型和实际有效曝光；旧题首页监测能力保留，checkout独立配对。复用既有96条SFT结果，不重试挑选；对比既有GRPO20时说明它是历史观测对照，同seed小试不足以证明总体收益。记录生成成本、每类及within/switch/neither实际优化组、唯一/重复任务和失败分母。新机制已138项选定CPU回归通过及小包校验，未部署、未GPU实测；不承诺提升。详见workspace `experiments/grpo_recovery/checks/quota-local-20261128/REPORT.md` 与 `QUOTA_NEXT_RUN.md`。

## 最新真实结果与下一步 — 2026-11-28

已完成真实20更新GRPO、完整状态保存、官方导出、实际568张量LoRA加载及SFT/GRPO各96次开发任务执行。新统一Chat V5协议下，两模型均为旧题首页19/24、恢复首页26/36、恢复checkout27/36，**本次未观察到正确率提升**。原生strict-gold另计，Judge面板缺失，Final-200未跑。不能将之前的截断/模板修复或参数变化写成RL能力收益。

成功run从固定全assistant SFT f10开始，使用原1129训练池和冻结学习/奖励设置；20个原生optimizer事件与20次AdamW抽样测量一致，梯度有限、参数变化非零。生成568条轨迹，优化160条，其中恢复任务仅8条/2个有效组（5%）。这是稀疏训练信号的观察，不足以证明无提升的唯一原因。第20步含完整model/optimizer/extra/data状态已保存；完整resume尚未实测。

第一次尝试在3更新后因可选trace_target跨worker缺列而失败，未到5步保存点；单字段填None修复后独立重试20，失败3不累计到成功模型。原生断言/样本/算法保留。EOS与wire参数规范化适配则在正式两模型基线前版本化冻结；全部192个SFT结果/轨迹文件训练后保持字节一致。

结果/adapter本地备份验证后14:03:03请求关机，SSH复查拒连，未查询计费。当前任务已结束，不追加训练。下一步只在本地分析同题错误与有效组曝光，优先冻结一个普通/恢复有效组配额的采样消融，保持模型/数据隔离/奖励与其余学习条件；不能依据开发结果不断试配置挑最好一次。下一次独立训练前需解决当前约16.95GB余量不足20GiB的空间门槛。详见workspace `experiments/grpo_recovery/checks/gpu3h-20261128-28260/REPORT.md`；旧日期段落均是历史阶段。

## 最新执行边界 — 2026-11-27

此前两步真实GRPO已取得有效更新、梯度/参数抽样变化、checkpoint、官方导出与精确adapter重载证据。当前在本地补齐v3修复部署、实际挂载LoRA的配对评测与独立20更新配置：选定178 passed、2 skipped、11个subtest passed；两个脚本actor合计192次原生环境回放通过。另有历史旧奖励测试收集错误已单独记录，不宣称全仓通过。这些离线回放不是模型成绩。

后续无卡阶段现已完成：约29.7MB历史adapter完整落地并核对568张量头部/284精确路径，v3修复按父指纹部署，8个CPU子命令全部退出0，18条服务器脚本回放通过，SFT与历史两步GRPO的文件回执登记完成。回执均为loaded=NOT_RUN，20更新命令保持PLANNED；依赖锁未变、无OOM事件。证据下载校验后11:41:04请求关机，SSH复查拒连，计费状态未查询。新HF+PEFT完整任务推理、20更新pilot、SFT对照及效果比较仍NOT_RUN，必须另行安排GPU执行。详细计划在workspace `experiments/grpo_recovery/NEXT_RUN.md`，最新验收为 `checks/no-card-v3-20261127T033428Z/REPORT.md`。本节优先于下方旧日期状态。

pilot从全assistant混合SFT f10重新开始，1129训练/36开发；n=4、temperature=1.0、12K、KL=.01、lr=1e-6、microbatch1，最多20次真实optimizer事件；生成与跳过分开。每5更新保存，只轮转新run的1个actor checkpoint，不删除历史结果。此采样设置不是已验证的最优方法，未达20次或超时不得算成功或自动追加预算。

三套冻结面板：旧题首页24、恢复题首页36、恢复题checkout36。历史26/36仅是checkout成绩；新协议统一12K/HF+PEFT、完整公开历史、相同工具/预算、无额外购买guard，需重新测SFT基线。训练增量在lora_adapter，评测须逐张量验证已挂载，不能只服务导出基座。合同正确率与原生strict-gold分开；重复/未知/缺失/超时与失败不丢弃，Judge为deterministic_only。开发面板不冒充新最终测试集，不用Final-200挑参数。

更新日期 2026-11-25。基线沿用 **Base → 工具轨迹 LoRA SFT → 在线 GRPO → 独立评测**。

## 当前阶段：恢复 GRPO 的本地准备

起点选全 assistant 混合 SFT，决策位置 mask 组保留为消融。新 GRPO 输入先排除全部已观察开发/最终评测来源及同源变体，再混合普通任务与授权双 SKU 的恢复任务。反事实任务必须注册独立 ID，不能通过 reset 原始任务冒充。原生 Reward v3 与新增任务合同奖励分别保存；普通题的严格成功和恢复题的合同正确率分别统计。

本地需完成精确数据等价/隔离、SFT 与 rollout 的 system/tools/JSON 输入一致性、同题奖励排序、完整短路径和取消释放验收。通过这些检查后，先做 AutoDL 无卡准备，再单独安排短 GRPO GPU 验收。当前配置为两个有效更新、12K 窗口、完整示范不截断。KL=.01 等只是待验证起步设置。20 更新 pilot 是另一个阶段，不能自动接在 smoke 后；先取得有效梯度、参数变化、保存/加载和 rollout 同步证据，再比较旧能力与恢复开发指标。真实 GRPO、恢复和 Final-200 仍为 NOT_RUN。

## 主线：用户约束变化后的商品替代与弃购决策

**研究问题**　在相同工具调用预算下，用户收紧价格或改变规格后，2B Agent 能否继续找到满足全部要求的商品与规格组合，并在确实无解时停止？应用场景为模拟导购的下单前决策。核心比较是可满足任务的完成率、错误购买风险以及为此付出的搜索成本。

**项目来源与个人增量**　已有 ShopSimulator、Reward v3、搜索与购买工具、课程 SFT、veRL 和按任务配对评测均可复用。v3 本来就区分目标购买、合法替代和合理停止。拟新增的工作是构造约束改变前后的任务组、用商品与规格证据认证合法终态、训练和评测模型如何改变决策。上游工作在项目说明中署名。[ShopSimulator 论文](https://arxiv.org/abs/2601.18225)

**论文借鉴**　采用 Contrast Sets 的局部决策边界思路，在同一原题上只改一个影响决策的条件。对交互任务的适配是把单一答案扩展为整个合法终态集合，并通过实际工具验证终态可达。另加入改变措辞或轻微调整预算后原方案依然合格的对照题，检验模型是否一见扰动就盲目换购。[Gardner 等，Evaluating Models’ Local Decision Boundaries via Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/)

| 工作包 | 执行内容 | 交付物与决策 |
| --- | --- | --- |
| 首次 GPU 验收 | 用户确认 D39 实例仍在。先在**原实例行**确认可开机的卡型、显存、单价和定时关机。若空闲卡在其他主机，先验证迁移后的系统环境、数据盘和模型。沿用已固定 revision 的 Qwen3.5-2B，在单张 RTX PRO 6000 96GB 上先做 2048 短生成和工具格式，再做 4608、2 条完整轨迹、2 次 LoRA 更新。 | 保存推理 report、输出、启动时间、显存采样和 train_summary。核对 global step、有限 loss、正梯度及 adapter 参数差值。时间足够再做显存阶梯。原会话预算参考 20 元、开机满 100 分钟收尾，按控制台实时报价换算并留出归档和停机时间。 |
| CPU 任务构造，与 GPU 验收并行 | 从训练来源先审 20 题，覆盖多件套、容量或尺寸和多个品类。为每个适合的来源制作原题、原方案仍合格、必须改选、认证无解等变体，保存无法构造的原因。冻结商品快照，逐个完整可购规格核对最终价格与要求。 | 每题保存修改前后指令、硬约束、合法集合、可达购买轨迹或无解扫描证据。字段缺失、选项组合或可达性存疑时标为未知并统计。人工独立复核首批，保留分歧。20 题用于验证标注与规则。 |
| 环境与规则基线 | 准备 ShopSimulator 独立环境与索引，重放教师轨迹，核对动作、规格价和终态。规则读取与模型相同的公开信息，执行下单前预算/规格检查、换候选、限步搜索和停止。全库扫描只作离线标注。 | 给出三类各自分母、规则成绩表和错误轨迹。对误判先排查搜索召回、解析与标签。预算变体和规格变体都要有可解释的失败案例，才追加大规模采集。 |
| 真实学生和 SFT | 先采 Base 的小批在线轨迹。短更新通过后，按显存实测完成原课程 SFT、合并并验证服务，再在相同开发任务采样。为反事实训练来源采少量合格教师示范。 | 配对比较规则、强 Prompt 加 Guard、原 SFT、加入扰动示范的 SFT。Guard 的输入权限与调用次数统一。记录过早弃购、错用基础款价、错买规格、搜索遗漏和无效调用。每题多采样用于诊断探索差异，主结果用固定单次决策协议。 |
| 在线 GRPO 与归因 | 在环境、veRL 动态采样补丁、训练依赖及真实 GRPO 更新/导出/同步验收后，才进入该项。冻结 SFT 起点，新增独立的反事实奖励配置，用可行性决定购买或停止的奖励，保留原始 v3 分项。比较继续 SFT、同预算学生采样后筛选成功轨迹继续 SFT、GRPO。 | 观察实际组内总奖励方差、跳过与有效更新次数及参数变化。对照登记 rollout 数、生成 token、GPU 小时和教师成本。预算宽裕优先增加独立来源与训练种子，第二模型规模用于复核主要结论。 |

**数据与实例依据**　历史真实画像覆盖 1073 条 SFT train、119 条 dev。最短完整轨迹 4016，4608 内有 42 条 stage-A 训练轨迹。GRPO 派生训练集 998 条，排除了两个 SFT dev ID，SFT train 和 GRPO train 仍有四个共享来源。上轮本地初筛在 1073 条训练任务中解析到 670 个预算上界，其中 233 条也通过已有规格筛选，150 条原预算落在同款可选规格的价格区间内。这 150 条需要逐题认证。例题 1940 要求三支笔刷、30 元以内，原商品的三支规格 26 元、单支最低 4 元。改为 25 元后，三支规格失效，单支违反数量要求。必须检查其他可达的三支套装才能确定正确终态。

**评测协议**　先按来源任务划分训练、开发与独立反事实测试，再生成变体。为共享商品、近重复指令和模板记录交叉情况，另报告留出品类表现。训练、开发与选阈值均避开 Final-200。反事实测试接受满足全部明确要求的任何商品和规格，允许同 ASIN 换规格。判无解需固定商品库范围并排除所有可达的合格规格；无法证明则保留未知。限步搜索未找到商品单独记录。原 Final-200 Clean 只在最终按原 gold_purchase 口径报告。

主指标为同一来源的原题和变体均决策正确的比例。同步报告可满足题正确购买率、认证无解题正确停止率、错买数/全部题、错买数/实际购买数、购买覆盖率、每题工具调用与累计 token。分母为零记空值。缺失、超时、未判和失败按冻结清单披露。区间按来源任务聚类，同一原题的四个变体只算一个独立来源。阈值校准可在数据量足够后作为扩展。先在独立校准集确定阈值，再在留出集画风险—覆盖曲线；宣称正式风险保证需另验证损失单调性、样本可交换性及所控制的分母。[Conformal Risk Control](https://arxiv.org/abs/2208.02814)

**决定继续投入的依据**　若强规则已经覆盖可靠标注的任务，交付任务集、验证器和规则边界。若真实学生反复出现规则无法妥善处理的替代搜索或停止错误，优先做扰动示范 SFT，再据剩余错误和可用奖励信号决定 GRPO。证据记忆作为备选，只有真实轨迹显示已观察的价格或规格证据丢失、混淆或被重复获取时再升级为主线。

**上机记录**　10 月 30 日无卡记录已核验数字权重文件、tokenizer 和三条 mask 样本，当时 ShopSimulator 索引/服务和 veRL 补丁仍待验。已知 vLLM/OpenCV 声明冲突和 NumPy 预检差异需随运行保留。此轮计划采用既有环境，不重锁依赖。逐步运行时显式共用 RUN_ID 并记录平台开机时间，检查 steps.tsv 和实际 report.json、train_summary.json；旧调度脚本的外层退出码不能单独认定成功，标准诊断 report 需单独归档。结束后确认平台关机。详细参数见 [GPU 会话 01](GPU_SESSION_01.md) 与 [阶段 B 真实记录](../PROGRESS.md)。

**面试展示顺序**　先展示一个原题与扰动题的真实回放，再展示规则和学生在相同信息下的不同决策，最后用按来源配对的正确率、风险和成本解释训练是否值得。当前可展示数据隔离修复、真实 tokenizer 长度画像及两个 CPU 候选验证。反事实任务认证、在线模型对照、训练增益以未来产出的日志和留出集结果为依据。

以下保留 2026-10-29 及更早的历史计划。

## 2026-10-29 历史计划：准备推理诊断，再验收训练更新

已完成的无卡SSH检查确认连接、资源、配置哈希与依赖冲突；没有真实模型推理、训练或GPU验收。依赖冲突不因SSH成功消失，也不能仅因一次Hello生成成功就标为整条链路兼容。本轮已实现阶段A本地入口并运行CPU回归，未连接/修改服务器、下载模型或运行训练。

顺序固定为：**本地补现有入口 → CPU模型来源/真实tokenizer/环境准备 → 独立GPU推理诊断 → SFT更新与保存加载验收 → 实测预算下的Base/SFT/原始GRPO基线 → 有证据再做消融**。每步前提、交付物与停止条件以 [AutoDL runbook最新分阶段计划](AUTODL_RUNBOOK.md#下一次上机的分阶段计划--2026-10-29) 为准，不再重复此前已完成的取证或强规则已全对的菜单实验。

阶段A现已实现：服务上下文/显存比例可配置；独立vLLM诊断限制2048上下文、单并发、每次最多128输出token，记录超时/取消/清理、schema和可选一次环境反馈；真实tokenizer画像入口与SFT共享processor/template/tools/mask；SFT smoke默认2048、最多4条完整训练轨迹、两次更新、不跑验证或合并。正式SFT默认24576不变。选定回归 **145 passed、2 skipped、0 failed**，数据审计34/34；[完整命令与fixture证据](OFFLINE_ACCEPTANCE.md#stage-a-local-entrypoints--2026-10-29)。这些均不是模型/GPU运行结果。

真实token画像、实际mask抽检、Linux服务进程生命周期、模型加载/更新/保存后重载/恢复仍分别NOT_RUN。画像报告p50/p90/p95/p99/max、严格超过24576的分子/分母/比例及失败数；无法计数时不冒充精确比例。没有完整可用短轨迹就停止，不截断轨迹制造smoke样本。无卡模式只处理模型文件和预处理元数据，不加载2B模型或vLLM引擎。config/processor检查不能证明worker视觉权重是否加载，设备采样显存也不能冒充精确worker分配峰值。

缺stage-C merged时不能直接把Base传给GRPO以绕过血缘检查。现有SFT超长样本整条拒绝，短配置结果不能证明24K可训练。Qwen3.5-2B含视觉结构，即使仅输入文本也不能先验排除OpenCV导入/运行风险。未修改服务器依赖覆盖、未删除训练预检，也未以无cv2报错清除兼容性阻塞。

第一笔GPU仅建议10元停止上限，范围是推理/工具接口诊断，不是训练效果或全链路交付承诺，且不构成执行授权。权重下载尽量在CPU阶段完成。当前价格/余额未知；冷启动、编译与排障均计时，到限即停止分析。原30元讨论和119条Base评测不自动追加到此次诊断。GPU成功后仍需实际有效更新、梯度/参数变化、保存加载和rollout同步证据，状态分别记录。

## 当前结论：Ask-or-Act简单菜单协议不支持立即投入训练

用户授权后，隔离原型位于 `../../experiments/ask_or_act_cpu/`。接受数据v3含24个SFT-train基础task（同时要求原商品tag=train），每题7个合成条件，共168个episode。24个商品事实保持原值；隐藏偏好在执行前冻结；预算和新需求明确标记合成。只在审阅的胶带/袖套功能组中跨商品比较，不以宽泛类目充当功能相同。原开发集和Final-200没有用于构造或调参。

四规则实跑672次、0执行错误。Never总决策正确120/168，Always/Slot/Context各168/168。Context提问96次，对比Slot120次减少20%；总工具调用2551对2575只减少约0.93%。这些都是CPU规则结果，不能记为SFT/GRPO收益。30项新增回归通过；实际脚本、数据来源、逐任务casebook、汇总和完整轨迹见 [原型说明](../../experiments/ask_or_act_cpu/README.md)。早期v1/v2因语义质量问题已隔离，不与v3比较为效果提升。

**当前停止扩大这套菜单任务的训练投入。** 在结构化槽位、封闭商品范围、有限答案和准确脚本用户前提下，强规则已覆盖这些条件。若继续方向，先验证自然语言约束映射、含糊用户或不完备检索中的真实缺口，并给强解析器/规则/prompt同等信息和预算；没有这些证据不自动启动模型或GPU，不故意削弱规则制造收益。168个episode共享24个来源，不作为168个独立样本。

## 此前候选：异常恢复任务的CPU审计

候选问题为：**在工具接口和业务约束变化时，小模型能否利用可观测状态，选择正确的恢复路径，并减少重复或错误操作？** 它尚未成为已实现的模型项目。购物基线尚无真实训练结果；无需先完成119条Base评测、课程SFT或GRPO，才允许进行独立CPU选题审计。

首轮审计已在本地完成，固定 ToolMisuseBench 源码提交 `b6ee3412f98d2058ee487e182a72b26c58046d51`，与购物运行时隔离。39项上游测试和14项语义诊断通过；“通过”表示成功验证了源码行为，包括发现的限制，不表示新研究目标已满足。原生timeout只在执行前注入；故障按全局调用序号触发；判分没有通用的重复副作用约束。它**不能原样支撑“写后响应丢失、核实后恢复、避免重复写入”**。详见 [审计证据](REPRODUCTION_AUDIT.md#toolmisusebench-cpu-audit--2026-10-21)。

在官方v0.2生成器产生的216条train诊断任务上，指令解析基线为166/216；隔离的“保留自己原始请求、有界重试”诊断规则为196/216，与相同216条任务移除故障后的196/216相同。该规则只读取公开Observation和自身动作，不读取gold或环境状态。这说明本切片额外的恢复失败可由简单规则消除；不证明跨接口泛化，更不证明响应丢失时盲重试安全。原生PolicyViolations仍有事件，目标成功率不能改称安全成功率。

后续顺序：

1. 仅在隔离CPU原型中评估补齐前/后提交故障、业务事件历史和明确副作用约束的工作量；暂不接入购物AgentLoop、不采集教师数据、不启动训练。
2. 若继续原型，先定义10个基础任务，每个生成正常、执行前失败、执行后响应丢失三个配对条件，共30个episode。10个任务需包含不同恢复情形，不能把30次运行当30个独立任务。本次已运行的30次fixture是同一CRUD模板的10个实体变体×正常/前置超时不重试/前置超时重试，**其中后置响应丢失为0次**，不充当上述原型完成证据。
3. 可观测规则和模型使用相同信息、工具及预算；隐藏状态Oracle只验证任务可解性和判分器。原生故障元数据含recoverability等标签，原型需明确哪些错误信息对双方公开，不能泄漏“是否已提交”的答案。
4. 用目标条件加禁止副作用判分，允许合法的不同终态；不可解任务独立标注合法中止结果。故障触发应绑定语义操作、该操作调用序号与任务，不以额外查询即可绕开的全局序号冒充相同故障。记录实际触发与未触发的分母。
5. 只有存在经复核的规则覆盖缺口，再确定一个独立改进版本；先Prompt/规则对照，再SFT，在线GRPO是否值得投入由真实轨迹决定。AWM保留为备选，不同时迁移多个环境。

正式对照冻结**评测**任务manifest、judge/判分器版本、故障定义和触发配置、seed、接口/观测、预算、prompt及解码设置。单一相同seed不保证不同调用策略经历相同故障。训练时可以有明确登记的课程或不同故障采样比例；不能把这些变化与评测协议变化混为一谈。新方向采用独立划分，不挪用购物Final-200调参。

## 外部审查修正后的判断边界

- 学生起始成功率低影响在线探索和GRPO有效组，不阻断由脚本、规划器或教师提供合格SFT轨迹；SFT须另外核验轨迹质量及assistant mask。
- 当前baseline关闭组内标准差归一化。此设置不产生奖励差异：若组内总奖励相等，中心化优势仍为零；全成功/全失败的二元标签不能代替多维总奖励判断。成功效率项只在对应profile启用时生效，不能当作所有baseline默认奖励。
- 85%/90%/5%等外部百分比仅是未验证的启发式讨论，不作为继续/停止训练的硬门槛。20条任务的观察结果不能证明性能上限；按失败性质、样本覆盖和成本判断。
- 撤下无法核验来源的“Repair Economics”及48/60、少28%调用等数字，不作为选题依据。
- 先保存服务器 `pip-check.txt`、`packages.txt`、`grpo-config.txt`、`exit-codes.txt` 和真实配置/METADATA，再区分阻断冲突与声明不一致并制定处理方案。单个cv2操作、静态源码检索或import成功都不放行GPU链路，不能删校验掩盖问题。
- 恢复入口须核对checkpoint血缘、配置/world size、分片完整性和输出冲突。假分片仅验证入口逻辑；实际optimizer/scheduler/RNG、数据进度、参数与rollout同步仍需真实恢复验收。

## 外部审查后的执行前核对

2026-10-28已收到并核对服务器原始取证包 `server-evidence-ZoobUk.tar.gz`：pip-check退出1，唯一实际声明冲突仍是vLLM要求OpenCV>=4.13.0而安装4.10.0.84；实际NumPy为1.26.4。baseline配置组合退出0，实际rollout checkpoint engine为naive，安装清单未列CuPy。无需为此补装CuPy，但也不解除依赖及真实模型/GPU门槛。SFT merged与派生GRPO数据的路径已确认；真实权重、revision及服务器数据内容仍未验收。两步smoke保持24K上下文、n=4和entropy计算，不能作为显存保障。该engine的权重传输与磁盘保存分开验收；恢复使用resume_path和实际FSDP分片/data.pt，受控恢复入口尚未实现。详见AutoDL手册2026-10-28取证节。

奖励适用性同时报告有效购买中的触发率、所有rollout中的触发率、组内惩罚差异和shaping前后组保留变化。当前代码在采样筛选前使用training_reward，因此原本等分的全成功组也可能因不同动作次数变成有效组。外部建议的5%/15%只是可讨论的工程阈值，尚未采纳为通行规则或论文结论；一次两步smoke的样本不足以决定完整消融规模。动态采样成本按实际生成/接受量测量，不套用其他任务示例的固定3倍。

## 保留的购物 AutoDL 方案：通过诊断后另行安排

- **主模型固定 Qwen3.5-2B。** 先完成已实现调用链的真实验收。4B 只作为可选筛选：同一冻结的 50-task 开发子集上比较未经本项目训练的模型效果/成本，另做独立输出的 stage-A SFT smoke 检查可训练性；不对两个规模同时展开四组训练。该小样本筛选不构成效果提升结论。若选择4B作为主模型，需在开大实验前重新登记其版本、硬件和整套同规模Base/SFT/GRPO对照。
- **先用已实现方案。** 第一批只有 Base → 课程SFT → 原始GRPO baseline；进度奖励、等分失败组辅助优势、任务抽样、步骤级信用均是未实现候选，不进入本次启动命令。已有 reward/dr-grpo/reward-dr-grpo 在baseline日志支持后才进行消融，保留原始Reward v3独立评测。
- **GRPO先导目标100次训练更新。** 保存/监控间隔25，实际有效optimizer事件另核验。2步smoke先行；100不是已证明足够的训练长度，不直接启动默认500。根据显存、耗时、有效组/更新及开发表现重新登记下一轮；四组若运行则统一100更新目标和单独输出/资源限额。
- **先登记本轮开机时间与金额上限。** 删除此前约100元/300–500元的未实测预算建议。后续首轮GPU按最多30元的止损建议重新核对当前余额和单价，仍需明确执行范围；它不是全部smoke或119条Base评测的完成保证。统计冷启动、加载、编译、排障及保存成本，按先达到的时间/金额上限停止。smoke之后是否增加开发评测取决于实测吞吐和剩余额度，不压缩评测质量或默认追加预算。未知显存/速度不预填，发生反复OOM、无有效更新、非有限数或血缘/数据不符停止扩展训练。
- **开发先行，Final后置。** 50-task probe是119开发集的固定子集，只用于可选模型筛选，完整开发比较仍为119；50条GRPO validation仍独立。开发完成并冻结方法/检查点后，再按正式授权执行Final-200，禁止据Final选模型规模、prompt、seed或奖励。
- **迁移当前快照。** 使用上机包内的文件校验清单，先校验再安装；包内包含当前未提交修改、冻结数据、派生998数据及Git血缘，不只克隆上游提交。P0尚缺的完整成本/错误分类统计仍如第6节标记，现有成功率/配对/已观测成本可先支持首轮诊断。

选择继续购物GPU验收并满足前提后，按 [AutoDL保留清单](AUTODL_RUNBOOK.md#保留的购物上机顺序2026-10-14) 分段执行。当前执行的是CPU候选环境审计，没有租卡、下载模型、推理、训练、合并或Final执行。

## 1. 当前证据与实验目标

当前状态为 **CODE_IMPLEMENTED + OFFLINE_TESTED**。已完成数据审计、命令规划、进程编排、synthetic 集成和确定性聚合；完整选定回归验收是 2026-10-09 的 221 passed / 2 skipped。本次2026-10-14上机准备另执行入口/编排专项13 passed和数据审计34/34，以及迁移包文件校验；没有真实训练或评测结果。

真实 tokenizer/processor、实际模型轨迹、GPU 更新、模型合并、checkpoint 恢复、导出与 rollout 权重同步、Final-200 和 Judge 均为 **NOT_RUN**；模型 revision 为 **UNRESOLVED**。fixture 成功、CPU 小张量变化与 dry-run 不构成训练或模型效果证据。

实验回答三个问题：

1. 当前数据上的 Base、强 SFT 和原始 GRPO 分别能完成多少严格购物任务？
2. 一项奖励改动与一项 GRPO 方法变体，分别怎样影响任务成功、约束错误及有效更新？
3. 额外的 RL 成本是否获得了继续 SFT 或有界提示词选择不能解释的收益？

参考工程目标为严格成功率相对强 SFT/原始 GRPO增加约 **5 个百分点**，或在质量保持的证据下将可比推理成本降低约 **15%**。这是待验证目标，不是验收必须“达标”的预填成绩，也不是统计显著性或非劣界值。Final 的 5 个百分点对应净增 10/200；开发集净增 6/119 约为 5.04 个百分点。若无提升，应交付完整负结果和原因分析。

租卡、实例创建、付费教师/Judge API、模型下载、实际推理、训练、合并和 Final 执行沿用现有权限边界；本计划更新不启动这些操作。本地代码、fixture 与检查工作可以继续。服务器命令见 [AutoDL 手册](AUTODL_RUNBOOK.md)。

## 2. 评论区经验如何落实到本项目

下表引用用户提供的上篇 37 条、下篇 15 条主评论。作者和复现者的说法是历史经验，没有作为本地验证结果。

| 评论区踩坑 | 本项目的检查与决策 |
|---|---|
| 上篇 1；下篇 4/8/9/10：小模型、96GB 甚至双卡仍可能 OOM，轨迹/激活/大词表/熵开销需要检查。 | 先测真实 token 长度与各阶段显存，定位加载、forward、backward、验证、rollout 或同步位置。48GB/96GB 不写为本项目最低要求；模型参数量不决定全部显存。 |
| 上篇 2；下篇 6/12：构造代码曾删除，数据量增加但旧训练成绩未更新。 | 保留实际数据构造/处理入口、代码版本和哈希，核验新数据自己的成绩；不把帖子数字移植成本地结果。 |
| 下篇 1/13：GRPO 提升小、约 100 step，prompt/继续 SFT 可能更便宜。 | 记录有效 optimizer step 与生成/跳过量；建立强 SFT 和有界继续 SFT 对照，测算额外成本；不预设延长训练就会提升。 |
| 下篇 2：action/response mask 与 thinking 易混淆。 | 真正检查模板与生成 token mask；工具观察/上下文不参与 loss。关闭 thinking 要有渲染证据，不能只看配置。 |
| 下篇 5：原 Final-200 设计被作者认为不合理，可能随机抽取。 | 使用既有 Final-200 Clean，保持哈希与完整分母；开发集选择全部参数。只报告可核验分层，不能按模型表现重抽测试集。 |
| 上篇 7/21；下篇 3：rubric/Judge 的用途和代码可用性不清，训练奖励与多维评测不同。 | 原始 Reward v3 定义独立评测；shaping 只作训练信号，rubric/Judge 另行验证，缺失保持 not_judged/deterministic_only。 |
| 上篇 25/34：安装网络超时、CUDA 版本不清，部分故障处理缺少记录。 | 锁定 Python/包与补丁，保存安装日志、退出码、实际版本及驱动信息；依赖/网络失败单独修复，不绕过权重或硬件校验。 |
| 上篇 5：单轮用户需求不包含多轮顾客对话。 | 本项目能力边界为一次需求下的多步工具决策；不宣称用户模拟、多轮意图澄清或真实电商落地已实现。 |

## 3. 数据与协议冻结

| 数据 | 数量及作用 | 使用边界 |
|---|---|---|
| Pure V4 SFT | 1192 总记录，1073 训练 / 119 开发 | 课程 A/B/C 累计 256/799/1073；标签来源与质量另行核验。 |
| 清洗 GRPO | 998 训练 | `outputs/derived/grpo-no-sft-dev/train.parquet`；原 1000 条仅去掉 SFT-dev 7682、14953，其他记录一致。 |
| GRPO validation | 50 | 独立训练监控，不与 119 合并或替换总体指标。 |
| 共同 development | 119 | `data/development/tasks.jsonl`；用于 prompt、checkpoint、奖励和方法选择。 |
| Final-200 Clean | 200 | `data/evaluation/tasks.jsonl`；当前仅完整性检查，方案冻结后统一最终评测。 |

共同开发集 SHA-256 为 `58d9531e37518fc18948ce598399ce32e23ae4d0c373368485bafd9e4cf9555d`；Final 为 `d99112a20ef47534c27a32e4b38229bf048dcc6b06fef2e3e919aac3093662f5`。998 条数据哈希为 `4fbcf47b3e6033c06e3e4d2dee0922eaf43aa899373dab31050ce1e6b952b0c4`。

119 开发、50 监控均与两类训练数据及 Final 隔离；四个已披露的 SFT-train/GRPO-train 复用 ID 8993、11298、12380、17219 保留。原始文件不改。新训练任务/修正轨迹先审计隔离与来源，不能把开发或 Final task_id 加入训练；开发失败可以用于识别错误类别，不能转成这些任务的训练答案。

冻结 Environment v2.1 / Reward v3 / observation v2 / tool schema v2。提示词、工具、投影、non-thinking、解码、上下文预算、动作上限、超时、模型 revision 和随机性设置进入运行清单。单轮需求与多步模型/工具交互分别描述。

## 4. 指标与完整分母

### 4.1 主结果表

| 指标 | 统计口径 |
|---|---|
| 严格成功数/率（唯一主质量指标） | 满足现有完整 `gold_purchase`、`reward_valid=true` 等条件 / 冻结 N；开发 N=119、Final N=200。失败、缺失、超时、invalid 均非成功。 |
| 配对改善/退化/净增 | 相同 task_id 的成功状态，净增=改善−退化；百分点差=净增/N×100。 |
| 有效替代购买 | 与严格成功分列；如报告综合需求完成率，先冻结完整有效终局定义并补回归，不以 purchase_success 单字段替代。 |
| 循环/超步数/运行失败 | 以冻结 N 为分母分别报告；未知或缺失留独立类别。预算/规格/提前购买须从可核验字段归类，wrong_purchase 不能直接等同某一原因。 |
| 推理成本 | 所有记录的 prompt/completion/total tokens、动作尝试、步骤、时间，附覆盖数、均值/中位数/p95；失败尝试成本保留。 |
| 可比成功成本 | 双方共同严格成功的 task_id 上做配对成本比较，披露共同成功数；同时保留全任务结果，避免幸存者选择。 |
| 每次成功成本 | 覆盖完整的一整批成本（含失败）/严格成功数；零成功或成本覆盖不全则不报告完整成本，保留不可计算原因。 |

超时是未完成尝试，不能拿其截断时间声称完成任务更快。缺失的成本字段保持 null，不补零。当前 mean reward/mean steps 等已有均值可能仅覆盖有记录任务，必须注明观测分母；不同完成覆盖下不能以这些均值替代固定分母成功率。训练 shaping reward 不用于替代原始终局 utility 或严格成功。

### 4.2 诊断与稳定性

- 训练：生成组数、接受组率、恒定奖励/无效组比例、重采样、跳过更新、有效 optimizer step、真实 rollout tokens、GPU 时间、显存峰值和异常。
- 数据/轨迹：输入与响应长度分布、工具观察 token 占比、截断/丢弃比例、证据覆盖、Guard 拒绝与错误类别。
- 成本：记录平台实际计费区间、GPU 数量/型号及单价，区分数据准备、训练和评测；没有账单/测量则不估填人民币金额。
- 统计：主比较预登记为“最终候选 vs 原始 GRPO”；“原始 GRPO vs 强 SFT”为重要次比较。逐 task bootstrap 与 McNemar 已有，其他比较作为探索性分析，不挑最小 p 值；有多重检验时披露其处理。
- task bootstrap 只反映固定模型在任务上的不确定性，不能代替训练 seed 变化；小分层报告样本数，不由几条任务外推普遍能力。
- 有限样本上的成功率相等不证明非劣。若主张质量保持，报告差值区间/退化、约束质量和覆盖；不足时缩小结论。

## 5. 执行阶段与停止条件

| 阶段 | 必做工作 | 通过/停止条件 |
|---|---|---|
| P0 本地准备与上机包 | 冻结当前工作目录含未提交代码；保留源码/配置/锁文件/数据及派生 manifest；补尚缺统计入口和回归；服务器重新审计、dry-run、真实 Hydra composition。 | 文件哈希、实际依赖与路径一致；缺依赖/数据不符先修复。规划可缺模型，执行不允许空权重目录。 |
| P1 真正模板、环境与 SFT smoke | 固定真实模型 revision；检查短/长、不同工具和多次调用的训练样本；验证 assistant spans、non-thinking、截断；用少量训练任务测环境；跑 stage-A 两步 smoke。 | 有限 loss/梯度、非零参数变化、实际更新与保存证据。adapter 再加载、完整 checkpoint 恢复单独验证；脚本完成不等于全部通过。 |
| P2 Base 与强 SFT | 最多两个开发 prompt 候选并冻结共同协议；Base 开发评测；正式 A→B→C、逐阶段开发诊断/合并；选一个共同 SFT 起点。 | 工具格式适配与决策改善分开；若 stage-C 退化先诊断，用新配置显式选择其他起点，四组统一路径/来源。 |
| P3 当前失败诊断 | 逐 task 比较、定位首个错误动作；核验预算/规格/搜索遗漏/证据不足/循环和基础设施；检查训练任务的示范质量和难度覆盖。 | 错误归类可复核；必要数据修正仅来自 train 或新隔离任务。若更新 SFT 起点，全部相关对照同步重建。 |
| P4 原始 GRPO smoke 与短程先导 | 用同一选定 SFT、998 数据和 baseline；核验有效组、梯度/参数、保存/加载、export、实时 rollout 同步；按实测登记正式预算和检查点。 | 无有效更新、非有限值、同步/恢复缺证据、重复 OOM 或基础设施不稳定则停止扩大训练。先导长度预登记，不能默认为100/500步一定合适。 |
| P5 有证据的 2×2 消融 | 仅当诊断支持候选时，执行 baseline/reward/dr-grpo/reward-dr-grpo；同起点、数据、协议、seed 和有效更新预算。 | 记录生成/token/时间等额外成本。成功或核验质量退化则不按 shaping reward 上升宣称改善；候选无适用证据允许不扩大。 |
| P6 稳定性与继续 SFT | 预算允许时 baseline 和开发选定候选各做3个预登记训练 seed；有界继续 SFT 对照；记录全部运行。 | 可先用42/123/2026，但实际传递与随机性必须核验；不足3 seed明确单次限制。不挑最好 seed；相同跨算法步数不称等算力。 |
| P7 冻结与 Final | 冻结 prompt/奖励/方法/训练预算/checkpoint/seed 策略/主比较；统一评测 Base/强SFT/原始GRPO/最终候选；Judge 独立可选。 | 同一200任务和完整分母；失败日志保留，不据Final返工调参或挑seed。若多seed结论就报告各预登记seed，不以task CI替代。 |
| P8 报告与交付 | 逐任务JSONL/CSV、summary、运行/模型lineage、实际成本；效果与配对表、错误分布、学习曲线、成功率-成本图、可追溯案例。 | 所有数字可追到文件；缺项NOT_RUN/not_judged，允许零/负收益；简历只写本地实际成果。 |

### P1/P4：OOM 与恢复专项验收

当前 SFT/GRPO 上下文目标为24576；GRPO prompt/response上限4096/20480、rollout=4、microbatch=1。当前 actor `entropy_coeff=0.0`，但 `calculate_entropy=true`；不能据零系数推断没有熵计算成本。

先测真实长度p50/p95/max、工具观察占比和丢弃率；分开记录训练、验证、rollout以及同步的峰值。失败记录具体阶段/配置/日志。按一次一个变化检查 microbatch/并发、token预算、offload、checkpointing和熵计算开销；Liger/FlashAttention或词表相关优化须确认固定版本与Qwen架构支持，分别登记是否实际启用。当前SDPA不写成FlashAttention2已启用。

压缩工具观察必须保留价格、规格、商品ID、合法动作与关键页脚，并重测任务质量；缩短轨迹/上下文或改变投影需新命名配置，所有主对照一致。短上下文smoke不能证明24K正式配置可运行。将24K目标改为较短目标必须明确登记范围，不声称完整复现。

恢复至少检查一次受控中断后的 Trainer/veRL完整checkpoint加载与step延续，记录adapter/optimizer/trainer/RNG状态实际保存与恢复情况。仅加载adapter或导出的HF模型属于权重加载，不能冒充恢复训练。rollout同步验证需要实际更新后的版本/权重与后续生成的可追溯绑定，只有磁盘参数变化不充分。

### P4/P5：预算、选型与公平性

先登记有效更新预算 `S_eff`、生成token上限 `T_rollout`、GPU时间/花费上限及固定检查点/停止规则；按先达到的上限停止，记录是否达到共同更新预算。因上限停止而更新次数不同的运行不能声称完成等更新对照。默认500步不是资源授权或合理训练长度证据。

四组先采用一个相同seed做有界先导；先导可选择方法，但不能当最终稳定结果。重复seed验证针对同一个选定SFT起点，若只重复GRPO则结论也只覆盖该起点下的GRPO随机性。继续SFT保留同样训练隔离，按预登记实际资源窗口比较，报告GPU时间/token差异；无此对照不声称RL胜过同资源的继续SFT。

步数惩罚与固定分母仍为探索性候选。原始机制已有重复/无新证据/最大步数终止及Reward v3惩罚；任何证据奖励提案都要列明新增可核验信号、来源与防刷分措施，不重命名上游已有能力。优先改善问题的依据来自真实baseline轨迹，不能由教师成功示范或评论推断学生失败频率。

## 6. 已有入口、待补代码与实际状态

| 工作 | 入口/代码 | 状态 |
|---|---|---|
| 数据分割、审计、画像、dev冻结 | `prepare_grpo_clean_split.py` / `audit_reproduction_data.py` / `profile_reproduction_data.py` | 已实现并有CPU证据；原采集重放仍未独立验证。 |
| 命令规划、配置组合、严格执行门槛 | `plan_pipeline.py` / `run_sft_curriculum.py` / `train_grpo.py` / `check_grpo_config.py` | dry-run已有；恢复配置已用本地隔离的真实 Hydra/veRL YAML 组合，远端执行兼容性待验。 |
| token spans、SFT更新、GRPO诊断/导出 | `inspect_sft_sample.py` / `train_lora_sft.py` / `verify_grpo_smoke.py` / `export_grpo.py` | 入口已有；GPU、完整恢复和live同步NOT_RUN，部分checker不宣布完整GPU通过。 |
| 服务、运行清单、状态与清理 | `service_control.py` / `run_control.py` | CPU/fixture证据；真实服务/故障恢复待验。 |
| 严格分母、配对、状态与已观测成本 | `aggregate_offline.py` / `evaluation/summary.py` / `evaluation/paired.py` | 已实现；GPU金额未测、Judge缺失。 |
| 完整结果展示 | 有界错误归类、中位数/p95、共同成功配对成本、每次成功成本及覆盖审计 | 待补离线聚合与回归，不写为已实现。 |
| 复现随机性与实际成本 | 训练/rollout/评测seed传递、显存/时间/账单与版本绑定 | 上机前核验入口并补真实记录；当前未确定的seed保持UNRESOLVED。 |
| 可选修正数据闭环 | train任务错误前状态重放、教师接续、环境复验及来源清单 | 未实现/未执行完整闭环；不能照搬他人“259条”等数量。 |

不新增购物训练路线、数据库、复杂前端或新框架；复用上游训练/环境/奖励/AgentLoop和现有本地入口。模型资源缺失不阻止上表本地待补项。当前优先完成本页开头的独立CPU选题验证；购物P0→P1保留为之后满足前提、明确范围时的安排。

## 已实现的探索性候选：成功效率奖励 × 固定长度归一化

### Current-data diagnosis (2026-10-09)

The executable profile is `outputs/audit/data-profile-20261009-final/summary.json`, with per-task structural measurements and a Markdown report. SFT train has mean 8.008 actions, median 8, p95 14, maximum 33; dev has mean 8.630, median 8, p95 17, maximum 33. Tool content contributes 73.25% and 73.16% respectively of measured textual characters (including assistant action names/arguments; excluding chat-template/schema framing). This is a character analysis, not token/memory measurement. Only 18 of all 1192 teacher trajectories exceed threshold 20; therefore the current efficiency candidate has limited teacher-data coverage. Student rollouts may differ, so no threshold was retuned from this statistic and no effectiveness conclusion follows.

The common development set is now frozen at `data/development/tasks.jsonl`: 119 sorted SFT-dev IDs, SHA-256 `58d9531e37518fc18948ce598399ce32e23ae4d0c373368485bafd9e4cf9555d`. It is disjoint from SFT train, derived GRPO train, GRPO validation and Final; GRPO's 50 validation IDs also have zero overlap with SFT train/dev. Four disclosed SFT-train/GRPO-train reuse IDs remain unchanged. All 998 derived records equal the original records after the two dev removals. No Final content was profiled.

Candidate hypotheses remain provisional:

- Reward: within valid successful groups, the success-only efficiency term may create relative reward variation and reduce redundant attempts. Falsify if strict success/evidence coverage declines, earlier purchasing increases, or group variation mainly rewards reduced verification. The sparse teacher coverage and already-existing no-progress termination argue for baseline-first testing; creating variance alone is not better task quality.
- Method: fixed response-budget normalization may change update scale/stability when valid generated lengths vary. Falsify if measured gradients/parameter deltas become too small or unstable, or equal-budget dev success/cost worsens. Baseline already uses token-mean and no reward-std normalization; full Dr.GRPO novelty or guaranteed memory savings is not claimed.
- Both: inspect whether shaping changes accepted-group rates and sampling cost. Report generation/skip/update counts separately, raw terminal reward independently, and the complete 2×2 design only if baseline diagnostics justify investing in these candidates.

The recorded teacher is `deepseek-v4-flash`, with unresolved teacher revision and no independently replayed raw collection lineage. Difficulty and constraint-risk distributions are teacher annotations. Sanitized teacher trajectories do not expose reliable runtime evidence coverage; real model failure frequencies and exact tokenizer/mask checks remain NOT_RUN.

用户选择在现有 GRPO 体系内做方法变体，并进行奖励消融。配置源为 `configs/grpo_profiles.json`，由 `profiles.py:resolve_profile` 解析；既可通过 `train_grpo.py --profile` 使用，也可由已有 `run_experiment.py` 实验注册表调用。

| profile | 注册表名称 | 训练奖励 | veRL loss 归一化 |
|---|---|---|---|
| baseline | grpo_baseline | 原始 Reward v3 | token-mean，标准差归一化关闭 |
| reward | grpo_success_efficiency | 成功购买效率代价 | 与 baseline 相同 |
| dr-grpo | grpo_dr_normalization | 原始 Reward v3 | seq-mean-token-sum-norm，固定因子 20480 |
| reward-dr-grpo | grpo_success_efficiency_dr | 成功购买效率代价 | 与 dr-grpo 相同 |

训练环境、终局核验和正式评测继续使用冻结的 Environment v2.1 / Reward v3。新奖励只在训练 AgentLoop 结束时应用，不修改环境奖励源码或 manifest：

```text
仅当正常终局、reward_valid=true、无基础设施异常，且为 gold/valid_alternative_purchase：
penalty = min(0.01 × max(action_attempt_count - 20, 0), 0.10)
R_train = R_terminal - penalty
其余结果不添加这项代价。
```

统计全部动作尝试，包括 Guard 拒绝；不奖励搜索次数、访问页面次数或自述的“新证据”。保留 `terminal_utility` 和 `environment_terminal_utility`，另记 `training_reward`、`efficiency_penalty`。gold 的最低训练奖励为 .90，有效替代的最低奖励为 .45，仍高于部分匹配购买最高 .25。阈值 20、系数 .01、上限 .10 是待验证的初始选择；此轮没有用开发集或 Final-200 调参。它仍可能让成功轨迹少核验商品，需检查证据覆盖、价格核验和提前购买错误；不能仅凭奖励值上升判定改进。

`extract_shopping_group_signals` 优先读取 `training_reward`；既有补丁调用参数名 `terminal_utilities` 保留。原始分数相同而效率代价不同的成功组可以产生相对优势；任一成员无效仍丢弃整组。原始奖励单独监控，避免训练代价改变正式成功定义。

归一化方案来自 [Dr.GRPO 论文](https://arxiv.org/abs/2503.20783) 的固定长度归一化思路，使用 [veRL v0.8.0 agg_loss](https://github.com/verl-project/verl/blob/v0.8.0/verl/trainer/ppo/core_algos.py) 和 [ppo_loss 配置传递](https://github.com/verl-project/verl/blob/v0.8.0/verl/workers/utils/losses.py) 的已有接口。该论文研究推理任务，不能据此断言购物任务有效。现有 baseline 已关闭组内奖励标准差归一化，且采用 token-mean；本次变体只把 batch 中有效 token 总数的分母替换为固定的 `global_batch_size × 20480`。对同一个 batch，两者主要区别是整体梯度尺度；不称作全新算法或完整 Dr.GRPO 复现，不承诺降低显存或提高成功率。两组都只对已有 response_mask 中的模型生成 token 计算损失。真实 tokenizer/mask 和 GPU 验证仍为 NOT_RUN。

若诊断后选择运行这四个候选，四组从同一个开发集选定的 SFT merged checkpoint 开始（默认 stage-C；其他起点须新配置与显式路径），固定其 revision、998 条训练数据、50 条验证数据、工具 schema、观测投影、提示词、seed、rollout=4、clip=.2、KL 关闭和动态采样配置。初始学习率均为 1e-6；固定分母会改变梯度尺度，应先在 smoke 检查梯度/参数变化。如后续在开发集校准学习率，需新命名配置并记录，不能继续称作只变归一化的严格对照。

主对照使用相同的有效 optimizer step 预算，并同时报告生成批数、被过滤组、跳过更新、生成 token 数、GPU 时间与实测显存峰值。成功效率奖励可能改变有效组比例，这本身会影响采样成本。保留未继续训练的 SFT checkpoint 作为必要对照；提示词在本轮四组中冻结。只比较这些组尚不能证明 RL 优于充分调优的 prompt 或扩大数据后的 SFT。

根据用户提供的帖子正文，作者的旧结果使用约 379 条 SFT 轨迹，而当前课程使用 1073 条训练记录；帖子中的 60.5%→62.0% 不能作为本地复现成绩。200 个任务上的 1.5 个百分点只相当于 3 个任务，仍需逐任务配对、随机 seed 和成本信息才能解释。评论中的 48G/96G 是历史经验，不是当前配置的最低显存保证。

先使用开发数据选择模型、参数和检查点。最后一次授权评测时，所有模型使用冻结的 Final-200 Clean 同一任务 manifest；保留失败、超时、缺失和 invalid，评测统一看原始 Reward v3，Judge 未运行则保持缺失。可用 `base`、`sft`、`sft_grpo`、`sft_grpo_reward`、`sft_grpo_dr`、`sft_grpo_reward_dr` 标签一次配对聚合。接受无提升或负提升的结论，不按正式测试集挑 seed、prompt 或 checkpoint。

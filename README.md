# 预算约束下购物 Agent 的买、换、弃决策后训练

## 最新消融（2026-12-01）

匹配学习率、seed42与40步预算的FIFO对照已跑完。V9 / FIFO：旧题19/24 vs 21/24；恢复首页31/36 vs 25/36、checkout32/36 vs 28/36；独立Blind-60为52/60 vs 51/60、54/60 vs 52/60。实际恢复优化组41 vs 12；生成98 vs 143批，跳过5 vs 19次。FIFO同时关闭非阻塞配额采样与普通策略失败转0分，两项各自贡献待单独消融。

本轮40次真实更新、568张量LoRA重载、432份压缩轨迹与冻结聚合复核完成，75.35分钟后下载核验并关机。只跑此臂，未追加Final-200。**[完整对比与证据](project-delivery/p1-lr40-fifo-20261201/REPORT.md)**。

## P0 独立盲测已完成（2026-11-30）

SFT/V9各完成Blind-60首页60题、checkout60题、Final-200首页200题，共640次首次执行。全部结果与640份压缩轨迹已本地核验，实例已关机。Blind-60首页47/60→52/60、checkout49/60→54/60，均+8.33pp；对应差值95%来源组bootstrap区间为[1.67,16.67]pp、[0,18.33]pp。Final-200有效购买及strict-gold为66.0%→64.5%，超预算率7.5%→3.0%，中位步数均8，V9推理延迟增加。

[完整P0对比、分层、代价与边界](project-delivery/p0-blind-eval-20261130/REPORT.md)。下方保留此前开发实验记录。

## 最新结果（2026-11-30）

V9完成40次真实更新、官方导出、LoRA实际重载与冻结ChatV5配对评测。旧首页19/24保持，恢复首页26/36→31/36、恢复checkout27/36→32/36，均+13.89pp，超预算购买均4→0。实际优化39普通/41恢复组，策略失败0分优化18条。整体约62.71分钟，LoRA已本地保存、实例已关机。

[完整汇总和边界](project-delivery/v9-pilot40-20261130/REPORT.md)。单seed开发验证；推理延迟增加，192份压缩轨迹已本地SHA/run_id核验并复核聚合结果。

## 最新进展：V9真实两步smoke已通过（2026-11-29）

- 4批生成、32条rollout、2次真实optimizer更新及2次AdamW测量，0跳过；首步允许0普通＋2恢复，实际累计优化1普通/3恢复。
- lr=1e-5，梯度范数0.27077/0.33348，固定位置参数delta L2为7.69e-4/7.03e-4；末步保存12个文件约11.19GB。
- 小证据已下载核验后关机。策略失败0分本轮未触发；1条环境float(None)错误仍整组过滤。
- **[本轮完整结果与证据](project-delivery/v9-smoke-20261129/REPORT.md)**。尚未运行40步pilot或新能力评测。40步验收器的2/20步限制及保存空间需先处理。

基于朋友开源项目与ShopSimulator的个人衍生研究项目。复用LoRA SFT、veRL在线GRPO与模拟环境，扩展预算反事实任务、可执行见证、混合回放、决策位置监督及有效训练信号分析。

**[统一项目入口](project-delivery/00_项目总览与接手说明.md)** · [全流程](project-delivery/01_全流程与阶段结果.md) · [实验台账](project-delivery/02_实验台账.csv) · [图表](project-delivery/05_图表/README.md) · [真实轨迹](project-delivery/06_典型轨迹/README.md) · [贡献/面试](project-delivery/08_贡献与简历面试.md)

## 真实结果（截至2026-11-29）

| 同协议比较 | 基线 | 全assistant混合SFT | 决策mask混合SFT |
| --- | ---: | ---: | ---: |
| 新来源36题：结算页恢复合格 | 12/36 | 26/36 | 29/36 |
| 同轮旧24题：首页合格 | 20/24 | 19/24 | 16/24 |

![混合SFT的恢复能力与旧能力取舍](project-delivery/05_图表/01_SFT恢复与旧能力取舍.png)

选全assistant为RL起点。真实20步GRPO及实际LoRA重载后，固定ChatV5三面板SFT/GRPO均为旧首页19/24、恢复首页26/36、恢复结算页27/36，**未观察到正确率提升**。此前V7/V8两次配额smoke均只完成一次更新而失败。非阻塞接纳后来在V9真实两步smoke中通过，见顶部最新进展；40步pilot仍未执行。

![GRPO配对结果](project-delivery/05_图表/02_GRPO20固定协议配对.png)

## 如何读这个仓库

```text
project-delivery/  总览、台账、图表、真实轨迹摘录、SHA验收
upstream/         基于449bba2起点、700fb7d及后续本地修改的源码快照
experiments/      本人外部实验构造/评测/审计脚本及选定小型数据证据
```

保留原workspace布局，源码脚本可按workspace相对路径定位。当前包不是完整环境或所有远端模型的备份；部分大原始数据、完整轨迹、环境缓存、模型/optimizer权重未上传，见[发布清单](PUBLICATION_MANIFEST.json)。历史脚本包含服务器路径占位和依赖，不应直接执行训练入口。

本轮仅整理已有结果，没有连接AutoDL、下载模型或追加训练。9项本地交付验收检查来源SHA、真实轨迹与协议/分母；公开源码副本另完成75项CPU回归与11个子测试，日志与JUnit在project-delivery内。69项训练信号审计侧CPU回归是前一轮记录。测试数量不是能力分数。

## 来源与许可边界

源项目：[YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon)，初始基线449bba2686a6ff07327cb3ea77e5f0f91ebb4239；环境：[ShopAgent-Team/ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator)。原作者许可衍生使用（用户明确陈述）。本仓库保留来源，不声称原环境/奖励/GRPO框架为本人原创，也不把上游README中的Final200/其他模型结果当作本人结果。

未发现本地上游根LICENSE，因此不擅自为上游代码、数据或图片另授许可；各组成部分权利归原作者，以各自来源条款为准。[源码来源记录](SOURCE_PROVENANCE.json)保留原HEAD及文件SHA。本项目不是论文同名算法复现或生产购物服务，无真实购买。

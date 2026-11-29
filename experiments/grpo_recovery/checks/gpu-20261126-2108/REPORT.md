# 两步真实 GRPO GPU smoke 验收

2026-11-26。状态 **TWO_EFFECTIVE_UPDATES_EXPORT_AND_MODEL_RELOAD_PASSED**。只完成有界 smoke，没有追加正式训练、20 更新 pilot 或 Final-200 评测。

## 实测结果

| 项目 | 第 1 次更新 | 第 2 次更新 |
|---|---:|---:|
| 原生 trainer optimizer_step | 1 | 2 |
| 实际 AdamW 测量调用 | 1 | 2 |
| 梯度范数 | 0.09371957 | 0.21819256 |
| 学习率 | 1e-6 | 1e-6 |
| 参数抽样 L2 变化 | 7.65697e-5 | 5.81586e-5 |
| 检查点 | global_step_1 | global_step_2 |
| 原生 update_weights 耗时 | 7.492 s | 7.602 s |

每步对 568 个有梯度的本地可训练张量各取 32 个固定位置，共 18176 个参数值。两步样本参数和梯度均有限，参数差异非零；第 2 步 before SHA 等于第 1 步 after SHA。**这些是参数抽样变化，不是全部参数的 L2。** 两个 trainer 事件与两次 AdamW 测量一致，不把生成或跳过算作更新。

单卡为 RTX PRO 6000 Blackwell Server Edition，97887 MiB。5 秒间隔设备采样峰值 **53637 MiB，约 52.4 GiB**；这不是精确瞬时峰值。本次 12K 配置没有 OOM，不能外推为 24K 或其他配置兼容性。

## 起点、数据与实际配置

- 使用全 assistant 混合 SFT merged，SHA256 `f10d85456bc92256211778351fd1b9b4e3ccd054883797c7327ee9618b759262`，base revision `15852e8c16360a2fea060d615a32b45270f8a8fc`。
- 使用已隔离的 6 条恢复训练 smoke 任务，保留 4096 prompt + 8192 response 的 12K 窗口、每次生成最多 256 token、每题最多 16 动作。
- 成功尝试实际使用 **n=4、temperature=1.0、epochs 上限=5、总有效更新上限=2、KL=.01、lr=1e-6、micro batch=1**。实际更新发生在 epoch 0 和 1，达到两次后退出，没有跑满五个 epoch。
- 原生组内差异过滤、奖励和算法没有关闭或改写，没有注入随机奖励。增加真实采样只是为了验收链路，不是正式对照实验配置。
- 第三次尝试生成 4 个 batch，共 32 条轨迹；两个更新各保留 2 个组、8 条轨迹。前一次另生成 12 条轨迹但零更新。本轮合计 44 条实际模型 rollout、2 次有效更新。
- ML 依赖没有重装或升级。`pyproject.toml`、`uv.lock` 仍匹配已审核指纹。OpenCV 声明冲突保留，限定范围的运行例外没有被当作依赖冲突已解决。

## 三次尝试与真实问题

| 尝试 | 实际结果 |
|---|---|
| `grpo-smoke-20261126-2050` | FSDP、vLLM 初始化通过；AgentLoop 实例化收到未展开的环境表达式，0 更新，失败保留。 |
| `grpo-smoke-20261126-2100` | 修正 Ray 配置传输为字面值后，真实 rollout/工具/奖励跑通。n=2 生成 12 条轨迹，6 个组奖励全部恒定，动态采样跳过；0 更新，未伪装成功。 |
| `grpo-smoke-20261126-2108` | n=4、温度 1.0，允许重复读训练样本但仍限定 2 次更新。产生真实组内差异，两次有效更新、梯度和参数样本变化均验证。 |

已核对固定 veRL 0.8.0 源码，其 `main_ppo.py` 把 Ray runtime_env 通过 `OmegaConf.to_container` 传输时未设 resolve。原配置中的 `${oc.env:...}` 因而作为环境变量值再次进入 worker。本次在进程边界按已准备的环境先展开，再将同值的字面量交给 Ray，没有放宽环境版本、模型或数据校验。

## 检查点、导出与模型重载

两份检查点均保存了 world_size=1 的 model、optimizer、scheduler/RNG extra_state，以及配置与数据进度。每份 model shard 约 10.98GB，完整检查点留存在服务器数据盘。

复用官方 `verl.model_merger merge --backend fsdp` 成功导出。导出基座字节 SHA 与原 SFT 起点相同，**训练增量保存在 `lora_adapter`，只加载导出根目录的基座不能代表更新后的 LoRA 策略**。

重载初次严格检查发现，上游导出器用短模块名 `proj` 推断目标，误匹配视觉 `patch_embed.proj` Conv3d，产生两个缺失 adapter key。没有删掉检查或忽略警告，而是根据已保存的 A/B 权重键生成 284 个精确模块路径，备份原配置。适配器权重 SHA 完全不变。

修正后重新加载导出基座和适配器，**568 个 LoRA 张量逐一匹配导出文件**，完成 10 token 短生成，耗时 6.06 秒，结果状态 `RELOADED_AND_GENERATED`。没有创建优化器或增加训练步骤。此项证明模型权重重载与推理，不代表完整训练状态恢复或购物任务评测。

同步路径实际执行两次，已有原生耗时记录；**独立 actor/rollout 权重哈希一致性比对尚未做**。完整 optimizer/scheduler/dataloader resume 也未运行。

## 保存的结果

本地证据包 `grpo-gpu-20261126-evidence.tar.gz` 已下载、解包并验证 SHA256：

`fce4167c2a52684b315791e6ca89c3d956de24412dc48a724e1a76d313fe5939`

95 个成员包括所有失败/成功尝试日志、实际配置、梯度、参数抽样、检查点清单、导出和两次重载检查，位于本目录 `evidence/`。主要摘要为 `evidence/evidence-summary.json`、`evidence/sessions/grpo-smoke-20261126-2108/verification.json`。

服务器完整结果目录：

`/root/autodl-tmp/shopping-agent/outputs/smoke/grpo-recovery/grpo-smoke-20261126-2108`

修正后的 adapter 权重 SHA 为 `1499e9f3f939cd1f62007186a0d2ab7afeb68c0930c190a85f7e7ffb1e66fcf4`。适配器归档约 29.7MB，SHA 为 `35cd0525afdfe08bf6605caa78d5ad28ecf458e041b91588679f1ad24134dc10`，保存在服务器该次 `outputs/audit/` 会话目录。**完整适配器包尚未完成本地下载**；为避免继续占用 GPU 等待慢传，残留文件已标 `.partial`。后续可在无卡模式续传，不需要再开 GPU。

## 代码固化与边界

本次成功会话脚本在 `experiments/grpo_recovery/gpu_session.py`，测量脚本为 `grpo_smoke_probe.py`；CPU 微型张量测试验证测量不改变 AdamW 更新结果。SDK 配置传输与导出目标修复随后已补入本地 `scripts/train_grpo.py`、`scripts/export_grpo.py`，新增回归 **7 passed**，相关原有回归 **60 passed、2 skipped**。两项跳过需要本机未安装的完整引擎/配置依赖；不与云端真实两步证据混算。

通用 CLI 的本地修复尚未同步到已离线实例。本次云端成功使用的是已记录的会话配置修复和经过验证的导出产物修复。下轮先在本地生成带父版本指纹的部署补包、无卡同步并补齐 adapter 本地备份，再考虑独立授权的 20 更新 pilot。不要直接复用旧默认入口，也不要把 smoke 的 n=4、温度 1.0 当作已经验证的最佳训练配置。

## 关机与未运行项

会话从首次 SSH 20:44 起设置了 45 分钟保底期限，21:29:12 到达。大文件传输中连接被重置，后续关机请求时 SSH 已拒绝连接；21:31 再测超时。已停止继续访问实例，控制台计费状态未查询，见 `shutdown-record.json`。本地日志已完整核验，适配器和检查点在数据盘保持完整。

正式训练、旧题/恢复开发集的模型配对对比、能力提升、完整恢复训练、独立 rollout 权重哈希核验和 Final-200 均未完成。**本轮成果是真实两步 GRPO 更新与保存/导出/模型重载的工程证据，不是效果提升结论。**

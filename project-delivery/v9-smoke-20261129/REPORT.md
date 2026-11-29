# V9真实两步smoke结果（2026-11-29）

**通过：4批生成、8组/32条真实rollout、2次原生optimizer更新＋2次独立AdamW测量，0跳过。** 首步实际0普通＋2恢复，第二步1普通＋1恢复；合计优化1普通/3恢复，恢复含1个switch与2个neither任务。

| 实测 | 第1步 | 第2步 |
| --- | ---: | ---: |
| 梯度范数 | 0.27077043 | 0.33348244 |
| 学习率 | 1e-5 | 1e-5 |
| 抽样参数delta L2 | 0.0007687473 | 0.0007033899 |
| 普通/恢复组 | 0/2 | 1/1 |

每次测量568张量、18176个固定位置，有限且变化非零；两步参数SHA链连续。第一步delta约为V8首步的10倍（V8约7.695e-5），两次任务流和梯度不同，不能单独归因于学习率。实际vLLM参数max_num_seqs=4，AgentLoopWorker共4个。

## 保存与关机

末步保存12个检查点文件，总量11,188,855,024字节（约11.19GB）。模型分片约10.98GB、LoRA optimizer分片约187MB，另有scheduler/RNG extra_state、data.pt与HF/tokenizer配置。记录清单并检查optimizer ZIP含实际tensor存储，没有在GPU阶段加载或传输完整状态。

小证据27成员/302,250字节，已下载并核验归档及逐文件SHA。归档SHA `6769336d98b7fce8d5a746500a2fa87d381da498faf053cb776993498a3c2fc4`。Pyproject/lock和两个原生reward文件前后指纹不变。设备5秒采样最高54,027MiB；这是设备采样值。

新实例bxzd6tbuce-c6a5f9af，用户确认复制完成后才启动。设备节点实际/dev/nvidia1（逻辑GPU0）；本轮预检修正了节点编号假定。原生训练入口14:57:52 UTC开始，V9 runner含初始化用时455.73秒。15:08:11 UTC（北京时间23:08:11）回收并验证证据后发送关机信号，随后SSH拒连。账单未查询。

当前空闲14,584,053,760字节（约14.58GB），完整新smoke状态保留在：

`/root/autodl-tmp/shopping-agent/outputs/pilots/grpo-recovery/v9-smoke-20261129T145708Z/global_step_2`

后续smoke-proof使用：`/root/autodl-tmp/shopping-agent/outputs/audit/v9-smoke-20261129T145708Z/v9-run.json`。

## 下一步

需另行复盘的一条异常：task21229/rollout0第一次工具调用返回 `ShopEnvironmentError: float() argument must be a string or a real number, not NoneType`；未产生接受动作，被记为基建/环境无效而整组过滤，其余三条同题成功。当前记录未保留失败调用参数和服务端完整堆栈，不能进一步断定根因。

先本地修正40步验收入口，再处理新smoke完整备份/空间，然后才开40步pilot与冻结ChatV5评测。本轮不启动pilot、导出或评测，不删检查点。

已定位的40步硬阻塞：`ready-v9/run_pilot_session.py::verify_updates`只接受2/20，V9 pilot传40会抛ValueError。已有最小CPU复现，见[pilot40-verifier-blocker.json](pilot40-verifier-blocker.json)。建议保留V9不可变包，另出仅修验收器的版本并补40步回归；不要训练结束后才处理。

可选安排：①推荐：修验收器＋无卡完整转存新smoke，明确授权后释放其远端副本，再跑40步；②保留远端smoke，迁移/增加空间后跑40步；③暂以本轮smoke交付，不追加GPU。当前14.58GB不足覆盖新pilot检查点＋导出和余量。

## 原始证据

[运行结果](evidence/session/v9-run.json) · [逐组轨迹与更新](evidence/training/training_diagnostics.jsonl) · [参数测量](evidence/session/optimizer-probe/optimizer-4367.jsonl) · [原生日志](evidence/native/grpo-train-20261129T145752Z-6f5a9e59/verl-train.log) · [验收回执](ACCEPTANCE.json)。

## Limitations

- 本轮是两步工程验收，模型能力评测、pilot40、导出及Final200未运行。
- 策略失败0分开关实际传入，但本轮生成与训练均未触发该类样本；真实GPU样本覆盖为0。task21229出现一次环境工具异常 float(None)，按 infrastructure_invalid 整组丢弃，没有把该异常当作可训练0分。原生价格未知分支本轮未抽到，保持CPU既有验证。
- 参数delta为固定位置抽样，不是全参数范数；完整恢复和独立rollout权重哈希未验证，完整检查点尚未本地备份。
- 原生日志退出阶段含DataLoader worker killed traceback；训练入口最终SUCCEEDED/退出0，2次更新及保存证据完整，原日志保留。

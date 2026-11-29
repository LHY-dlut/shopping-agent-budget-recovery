# GRPO Recovery V9（路线 B：信号疏通 + LoRA 学习率/步数/并发修正）

相比 V8（`ready-wait-v8`），本版在保持**同一 SFT 起点（`mix-20261125-1856/control/merged`）、同一 1129 题训练池、同一 ShopSimulator 原生 `reward.py`/`reward_features.py`、同一冻结 ChatV5 评测协议（`1e43f3...`）**的前提下，落地三项经过代码与实测证据支持的定向修正：

1. **非阻塞家庭偏好接纳（SDK Patch V6）**
   - `allow_flexible_fill: true`、`retain_same_policy_pending: true`、`deficit_only_generation: false`。
   - 保持每批 `1 普通 + 1 恢复` 均衡提案；接纳时两类均有信号优先 `1+1`，只有一类有信号时允许 `0+2` 或 `2+0` 立即成批推进更新，严守同 policy 版本等待、UID 去重与更新前清空。
2. **普通任务非终局策略失败判 0 分（对齐恢复任务口径）**
   - 通过 `SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO="true"` 开启（默认关闭，不影响历史兼容）。
   - 仅将普通任务中 `infrastructure_invalid=False` 且 `termination_reason` 属于 `too_many_guard_rejections`、`assistant_finished_without_environment_done`、`max_steps` 的轨迹判为合法 `0.0` 分（`sampling_invalid=False`），与同组成功轨迹形成负 advantage。
   - **价格未知（`reward_unverifiable` / `effective_price_axis_unselected`）与真正基础设施故障仍严格保持 `sampling_invalid=True` 整组丢弃**。
   - 额外记录有界 `rejected_tool_calls`（最多 5 条）、`native_reward_status` 与 `parent_loop_stop_context`。
3. **LoRA GRPO 学习率、有效步数与并发修正**
   - `lr`: `1.0e-6` → `1.0e-5`（pilot 配 `lr_warmup_steps_ratio: 0.05`，2 步 smoke 为 `0.0`）；保持 `kl_loss_coef: 0.01`、`norm_adv_by_std_in_grpo: false`、`loss_agg_mode: token-mean`。
   - `total_training_steps`: `20` → `40`（`save_freq: 40`, `max_actor_ckpt_to_keep: 1`，仅末步保存 1 份 ~11.19 GB 检查点，避免 22.38 GB 轮换峰值；`max_total_generation_batches: 200`）。
   - `rollout.max_num_seqs` 与 `agent.num_workers`: `2` → `4`（适配 RTX PRO 6000 96GB 与 `SHOPSIM_ENV_SLOTS=8`）。

## 上机前核查要点

- 服务器（`autodl-container-fxqnqh00m3-33ce0c1e`）上次清理两份重复基座并在 V8 smoke 后核验余 **~25.79 GB**（`25,788,014,592 B`）。由于 V9 pilot 采用 `save_freq: 40`（仅末步存 1 份 ~11.19 GB），不再触发双检查点 22.38 GB 轮换峰值，25.79 GB 空间余量充裕（若保留 2 步 smoke 检查点 ~11.19 GB 再跑 pilot + 4.5 GB 导出，约需 ~26.9 GB，故仍建议 smoke 验收后先转存/确认空间再跑 pilot）。
- 注意：不要使用远端旧工具 `/root/autodl-tmp/quota-staged-smoke-v2` 和旧 `quota_ablation.py`（硬编码了 V8 plan 与 1+1 硬配额），统一使用 V9 包内 `prepare_v9.py` 与 `v9_ablation.py`。
- 准备命令（无卡）：`python prepare_v9.py --project /root/autodl-tmp/shopping-agent --bundle /root/autodl-tmp/grpo-recovery-v9 --execute`
- 两步 smoke：`python v9_ablation.py run --project /root/autodl-tmp/shopping-agent --bundle /root/autodl-tmp/grpo-recovery-v9 --mode smoke --run-id v9-smoke-01 --session /root/autodl-tmp/shopping-agent/outputs/audit/v9-smoke-01 --execute`
- 40 步 pilot：`python v9_ablation.py run --project /root/autodl-tmp/shopping-agent --bundle /root/autodl-tmp/grpo-recovery-v9 --mode pilot --run-id v9-pilot40-01 --session /root/autodl-tmp/shopping-agent/outputs/audit/v9-pilot40-01 --smoke-proof <smoke>/v9-run.json --timeout-seconds 3600 --execute`

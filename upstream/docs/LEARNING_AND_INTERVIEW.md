# Code-linked learning notes

## 当前可如实使用的项目介绍

基于开源 ShopSimulator 与 veRL 复现并改造单次需求、多步工具交互的购物 Agent 后训练工程，接通课程 LoRA SFT、在线 GRPO、模型导出与独立评测入口；完成 1073 条 SFT 训练记录与 998 条 GRPO 训练任务的数据审计，排除开发集泄漏并冻结 119 个共同比较开发任务；实现奖励/损失归一化候选切换、运行失败与恢复管理、逐任务配对统计及离线集成验收。

当前个人贡献集中在复现诊断、数据隔离、执行编排、候选配置与评测统计。尚无真实模型/GPU训练或 Final-200 成绩；不填写成功率提升、训练费用或硬件稳定性。后续真实实验完成后，再加入原始 GRPO 与改进方案的同口径指标、成本和失败案例。上游环境奖励、已有动态采样和标准 GRPO 不作为个人原创算法。

## One SFT trajectory

Take a train task ID from `data/sft_curriculum/manifest.json` and find its row in `data/sft_pure_v4/all.jsonl`. `messages` alternate assistant tool calls and tool observations. `scripts/train_lora_sft.py` calls `load_supervised_examples`; `dataset.py:normalize_messages_for_chat_template` converts JSON-string call arguments to mappings for the Qwen template. `build_supervised_example` creates `input_ids`, `attention_mask`, and `labels`. Every token starts at `IGNORE_INDEX=-100`; assistant spans, including action name and arguments, receive their input token IDs as labels. The full trajectory remains input context. Overlong or template-inconsistent rows are dropped, not silently shortened. `tests/test_sft_training.py` demonstrates the mask with a synthetic tokenizer; a real Qwen tokenizer inspection is still required on the GPU machine.

## One GRPO group

`configs/grpo.yaml` sets `actor_rollout_ref.rollout.n: 4` and `algorithm.adv_estimator: grpo`. The veRL AgentLoop in `adapter/agent_loop.py` collects a multi-step trajectory from `adapter/tools.py` and the simulator. Reward v3 returns terminal feedback; dynamic sampling groups four rollouts of the same prompt. With `norm_adv_by_std_in_grpo: false`, advantage is centered on the group's mean reward without dividing by its standard deviation. The configured policy loss is PPO clip; KL reward and KL loss are disabled. The veRL patch decides whether a group has usable reward variation, bounds regeneration to 3 batches, and stops after 10 consecutive skipped updates. A skipped update is not an optimizer step. Exact tensors, response masks, and sampled log probabilities must be inspected in a live veRL smoke run before claiming the full gradient path works.

## Questions to answer from evidence

- Why do tool observations enter context while carrying `-100` labels? Point to `build_supervised_example` and its test.
- What does the stage-C merged path contain, and why must `GRPO_MODEL_PATH` name it explicitly? Point to `run_sft_curriculum.py` and `train_grpo.py`.
- How can a GRPO job print steps without a useful policy update? Point to the all-equal reward skip path and compare effective optimizer updates with parameter deltas.
- Why is the fixed Final denominator 200 even if a task times out? Point to `evaluation/results.py`, `summary.py`, and the frozen task list.

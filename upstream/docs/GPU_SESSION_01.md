# GPU 会话 01：C + D + 显存阶梯（执行清单，2026-10-30）

起草：Claude；DeepSeek 已逐条对照源码填写 `【按源码填】`、修正无法执行的假设，并集成脚本。
本清单只覆盖这一次有卡开机，不替代 runbook 的长期描述。

## 已确认的决定

- **预算**：上限 20 元；控制台设置**定时关机 2 小时**兜底；开机满 100 分钟无条件收尾。
- **环境准备（shopsim venv / 商品索引）本轮不做**：C 的 search 反馈记 `NOT_RUN`；之后单独在无卡模式用打好补丁的 `setup.sh --cpu-only` 执行（先 `git apply --check`）。veRL 补丁也不在本轮打。
- **D 用 accum=1、2 条样本、2 次更新**；付费开机前不改代码。
- **长度**：C `--max-model-len 2048`（诊断入口硬上限，见 §源码事实）；D `--max-length 4608`。
- 不开正式 SFT/GRPO/merge/Final-200；不安装/升级任何包；不改 `pyproject.toml`/`uv.lock`/主 venv。

## 范围

| 做 | 不做 |
|---|---|
| C：加载、短生成、工具调用格式解析（cv2 钩子开启） | 商品索引、ShopSimulator、veRL 补丁 |
| D：SFT smoke，max_length 4608，2 样本、2 次更新 | 正式 SFT、GRPO、merge、Final-200 |
| 显存阶梯：真实样本 5 个长度 × 4 种 loss 路径 | 安装 fla / flash-attn / liger 等任何包 |

## 开机前（短无卡会话，≤30 分钟，约 0.05 元）

> 实例当前已关机。下一步先以**无卡模式**开机完成 P1–P7，再关机，然后开 GPU。所有 GPU 前置检查都在这里做完，不占计费 GPU 时间。

### P1 上传（DeepSeek 执行）
仓库里已集成：
- `tools/cv2guard/sitecustomize.py` → `/root/autodl-tmp/cv2guard/sitecustomize.py`
- `scripts/memory_ladder.py`、`scripts/export_ladder_samples.py`、`scripts/check_diagnostic_prompt.py`、`scripts/gpu_session_01.sh`
记录每个文件的 SHA256。

### P2 阶梯脚本 CPU 自检（必须 `PASSED_CPU`，且开着 cv2 钩子）

```bash
cd /root/autodl-tmp/shopping-agent
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/tools/cv2guard:$PWD/src:$PWD"
export CV2_GUARD_LOG="$PWD/outputs/audit/gpu01-precheck/cv2_guard_selftest.log"
mkdir -p outputs/audit/gpu01-precheck
MODEL_DIR=$(cat outputs/audit/stage-b/model-path.txt)
.venv/bin/python scripts/memory_ladder.py --selftest-tiny --model-dir "$MODEL_DIR" \
  --lora-targets auto 2>&1 | tee outputs/audit/gpu01-precheck/memory_ladder_selftest.json
```

通过条件：`"status": "PASSED_CPU"`；`selected_equals_hf_full` 与 `fused_logprob_equals_full` 均 pass；
`lora_modules_by_kind` 出现预期类别（见 §源码事实）；cv2 日志里若有 `BLOCKED`，记录是哪个库在导入。
**失败就不要开 GPU**：先修脚本或退化为 `--modes selected,hf_full`（仍能回答 SFT 显存问题），并记录。

### P3 导出阶梯样本（项目自己的 builder）

```bash
.venv/bin/python scripts/export_ladder_samples.py \
  --model-dir "$MODEL_DIR" \
  --token-profile outputs/audit/stage-b/tokenizer-20261029T152138Z/token_per_task.jsonl \
  --output outputs/diagnostics/ladder_samples.jsonl 2>&1 | tee outputs/audit/gpu01-precheck/export_samples.json
```

通过条件：5 条样本（shortest / p50 / p95 / p99 / max_fit）。脚本会优先读取
`token_per_task.jsonl` 同目录的 `token_summary.json`，用画像自己发布的 train 组
p50/p95/p99（5728 / 11006.4 / 16793.5）作为目标，再从 ≤max_length 的真实 train 样本里取
最接近的长度（当前数据预期约 4016 / 5728 / 10946 / 16756 / 22466）；每条 `total_tokens`
与画像完全一致（脚本强校验）；`output_sha256` 与 `percentile_source` 记录在 `.meta.json`。
若画像路径不同，以 `outputs/audit/stage-b/profile-dir.txt` 为准。

### P4 C 的 prompt 长度（诊断入口硬上限 2048）

```bash
.venv/bin/python scripts/check_diagnostic_prompt.py --model-dir "$MODEL_DIR" \
  --max-model-len 2048 --max-new-tokens 128 \
  2>&1 | tee outputs/audit/gpu01-precheck/diagnostic_prompt.json
```

- `all_fit: true` → C 可以按 2048 运行。
- `all_fit: false` → **C 本次 BLOCKED**：`diagnose_model.py` 的 `--max-model-len` 被源码限制在 128..2048，
  不能靠改参数放大；不改代码的情况下只能记录 BLOCKED 并跳过 C（D/阶梯不受影响）。是否放宽该诊断上限，留到会话后决定。

### P5 D 的 dry-run（确认参数与计划）

```bash
.venv/bin/python scripts/run_sft_curriculum.py \
  --base-model "$MODEL_DIR" --base-revision "$(cat outputs/audit/stage-b/model-revision.txt)" \
  --smoke --max-length 4608 --smoke-train-count 2 --timeout-seconds 900 --dry-run
```

通过条件：打印的 `train_lora_sft.py` 命令含 `--max-length 4608`、`--max-steps 2`、
`--gradient-accumulation-steps 1`、`--train-count 2`、`--skip-validation`、`--capture-initial-adapter`；
正式链默认 24576 的回归已有测试（`tests/test_stage_a_diagnostics.py`）。

### P6 确认 LoRA 目标列表与模型类别

`--lora-targets auto` 直接从 `train_lora_sft.DEFAULT_TARGET_MODULES` 导入，避免手抄漂移。
P2 输出里检查 `lora_modules_by_kind`：预期 `self_attn.q_proj/k_proj/v_proj/o_proj`（6 层全注意力）、
`mlp.gate_proj/up_proj/down_proj`（24 层）、`linear_attn.in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj`
（18 层线性注意力）；`visual` 应为 0。若视觉塔被套上 LoRA，在梯度和正式 SFT 前先停下来讨论。

### P7 会话脚本语法检查

```bash
bash -n scripts/gpu_session_01.sh && echo SCRIPT_SYNTAX_OK
```

### P8 控制台
核对实时单价与余额 → 设**定时关机 2 小时** → 确认有空卡 → 以 GPU 模式开机（记下新 SSH 端点）。

## 开机后（S0–S4）

推荐逐步执行（便于在任何一步失败时保留证据）：

```bash
cd /root/autodl-tmp/shopping-agent
bash scripts/gpu_session_01.sh s0   # 环境、torch/CUDA、显存采样器
bash scripts/gpu_session_01.sh s1   # C 诊断（≤25 分钟）
bash scripts/gpu_session_01.sh s2   # D smoke（≤20 分钟）
bash scripts/gpu_session_01.sh s3   # 显存阶梯（≤35 分钟）
bash scripts/gpu_session_01.sh s4   # 收尾：bundle + 关机提醒
# 或者一次跑完（仍按 100 分钟硬上限）：bash scripts/gpu_session_01.sh all
```

脚本行为：每步独立 `timeout`；状态写 `outputs/diagnostics/<RUN_ID>/steps.tsv`；
C 遇到 cv2 钩子导致的失败会自动用 `CV2_GUARD=0` 重跑一次并保留两份日志；
D 同理；`s4` 打包 `outputs/diagnostics/$RUN_ID`、`outputs/smoke/sft-$RUN_ID` 与 `outputs/runs`。
**脚本不会关机**——最后必须在控制台关机并确认「已关机」。

### 通过条件

- **S0**：`torch.cuda.is_available() == True`；模型目录存在（权重 4,548,221,488 B）；SAMPLES 存在。
- **S1（C）**：退出码 0；`report.json` 有加载/首次生成耗时与生成内容；工具调用被
  `shopping_grpo.environment.tools.tool_call_to_action` 正确解析（记录实际格式，预期 Qwen XML
  `<tool_call><function=...><parameter=...>`）；`cv2_guard.log` 中有 vLLM 子进程的 `ACTIVE`/`BLOCKED` 记录；
  结束后无残留显存占用。C 失败不阻止 D/阶梯（不同栈），只有驱动/CUDA 级故障直接去 S4。
- **S2（D）**：`global_step == 2`；两步 loss 有限；每步 `grad_norm` 有限且 >0；adapter 张量相对
  `initial_adapter` 有变化且已保存；第 1 步 lora_A 梯度为 0、lora_B 非零属正常，第 2 步两者都应非零。
  注意：`--smoke-train-count 2` 的选择是**确定性哈希子集**（不是“最短两条”），但都在 4608 以内；
  记录 `train_data=` 行的统计与输出目录。
- **S3（阶梯）**：`env_facts.json` 中 `gdn_fast_path_available=false`（未装 fla，符合预期）、
  `lora_modules_under_visual=0`；每个长度 × 路径均有 `ok`/`oom` 记录与峰值 allocated/reserved；无 `error`；
  生成 `ladder.md`。

### 停止规则

- 任何一步超时或失败：保留日志，进入下一步（C 失败不阻断 D；D 失败仍做阶梯）；GPU 上现场排障累计 ≤10 分钟。
- 开机满 100 分钟：不再开始新步骤，直接 S4。
- 会话中不装包、不改配置、不调参；阶梯结果只在会话结束后用于决定正式 SFT 长度 / 是否实现监督位置 logits / GRPO 是否开 fused kernels。

## 无卡预检结果 — 2026-10-30 已通过（服务器，无卡 0.5 核 / 2 GiB）

证据：服务器 `outputs/audit/gpu01-precheck/`，本地 `outputs/handoff/gpu01-precheck/`。

| 检查 | 结果 |
|---|---|
| 工具上传与哈希 | 5 个脚本 + guard 与本地逐一致：memory_ladder `799249e0…`、export `05fb23c4…`、prompt `f3a2b943…`、session `a9eca1a5…`、sitecustomize `48d6b271…` |
| cv2 钩子 | guard 开启时 `import cv2` 被拦截并记录 BLOCKED；`CV2_GUARD=0` 时真实 cv2 可导入并写 DISABLED；子进程 ACTIVE 记录可见 |
| P2 阶梯自检 | **PASSED_CPU**：`selected` 与 `hf_full` 完全等价（rel_loss=0、rel_grad=0）；`logprob_fused` 与 `logprob_full` 一致（max abs Δlp=9.5e-7、rel_grad=6.0e-7）；LoRA 31 个模块、`visual=0` |
| P3 样本导出 | 5 条真实样本，token 数与画像**完全一致**：17189/4016、15329/5728、13712/10946、12718/16756、1863/22466；`sha256=72a93586…d33d59` |
| P4 C prompt | `short_text=18`、`tool_schema=340` token；+128 = 468 ≤ 2048 → **C 可运行** |
| P5 D dry-run | 计划命令含 `--max-length 4608 --train-count 2 --gradient-accumulation-steps 1 --max-steps 2 --skip-validation --capture-initial-adapter --revision <40hex>` |
| P7 脚本语法 | `bash -n scripts/gpu_session_01.sh` 通过（exit 0） |

预检中发现并已修复的两个问题（脚本已含）：
1. 0.5 核容器里 torch 默认数百线程使 CPU 自检极慢：CPU 预检统一 `OMP/MKL/OPENBLAS/NUMEXPR=1`，自检内部 `torch.set_num_threads(1)`，tiny 模型缩小（hidden=2×head_dim、T=96）。
2. 自检原先在 `model.train()` 下比较两次独立前向，LoRA dropout=0.05 造成梯度差约 41%：等价性检查改为 **eval + dropout=0 + 关闭梯度检查点**；GPU 阶梯仍保留与 SFT 一致的训练模式/dropout/梯度检查点。

真实模型 LoRA 覆盖（由模块路径外推）：6 层 full attention × 4 + 18 层 linear attention × 5 + 24 层 MLP × 3 ≈ **186 个 LoRA 模块**，视觉塔 0 个；
tiny 自检实测模块路径为 `base_model.model.model.language_model.layers.N.<linear_attn|self_attn|mlp>.<proj>`，与 SFT 加载路径一致。

## 源码事实（DeepSeek 已核对，供执行者对照）

- **LoRA 目标（12 个）**：`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj`；
  `r=16 alpha=32 dropout=0.05 bias=none task_type=CAUSAL_LM`（`scripts/train_lora_sft.py`）。
- **模型加载**：`AutoModelForMultimodalLM`（qwen3_5 多模态 → 由 `preprocessing.load_preprocessing_components` 判定），
  `torch_dtype=bf16`、`trust_remote_code=True`、`attn_implementation=sdpa`、`use_cache=False`、
  `enable_input_require_grads()` 在 LoRA 包装前调用；梯度检查点由 Trainer 以默认 `use_reentrant=False` 开启。
- **smoke wrapper**：`--max-steps 2`、`--gradient-accumulation-steps 1`、`--skip-validation`、
  `--capture-initial-adapter` 固定；`--smoke-train-count` 控制样本数；`--output-root` 可覆盖。
- **C 诊断**：`--max-model-len` 源码硬限制 128..2048；`inspect_processor` 在启动 vLLM 前测量 prompt，
  超限直接报错（不截断、不启动服务）；`serve_model.sh` 固定 `--tool-call-parser qwen3_coder`
  （无 `--language-model-only`；加它需要改代码，本轮不做）。
- **cv2 钩子**：经 `PYTHONPATH=$PWD/tools/cv2guard` 生效，不改 venv；每进程写 `ACTIVE`/`DISABLED`；
  `import cv2` 记录调用栈后抛 `ModuleNotFoundError`；`CV2_GUARD=0` 可单次关闭（重跑保留两份日志）。
- **环境**：未安装 `flash-attn` / `flash-linear-attention` / `causal-conv1d` / `liger-kernel` / `xformers`；
  已安装 `peft 0.20.0`、`datasets 5.0.1`、`accelerate 1.14.0`、`triton 3.6.0`。训练时 GDN 走纯 PyTorch 回退，
  更慢更占显存——阶梯测的正是这个配置；不要传 `--liger-kernel`。

## 集成与本地预检状态（DeepSeek，2026-10-30）

- 已集成：`tools/cv2guard/sitecustomize.py`、`scripts/memory_ladder.py`、`scripts/export_ladder_samples.py`、
  `scripts/check_diagnostic_prompt.py`、`scripts/gpu_session_01.sh`、本清单。
- 已在本地 Windows 验证（Python 3.14 / torch 2.12 CPU / transformers 5.7）：
  - cv2 钩子：真实 `cv2` 被拦截并写 `BLOCKED` 调用栈；`find_spec("cv2")` 不抛异常；子进程继承（ACTIVE 行数增加）；
    `CV2_GUARD=0` 时真实 cv2 可导入并写 `DISABLED`；非 cv2 导入不受影响。
  - `memory_ladder.py --selftest-tiny` 在本地因缺 `peft` 失败（预期）；`AutoConfig` 已能识别 `qwen3_5`，
    并出现与 Claude 描述一致的 fla/causal-conv1d 回退提示。**真正的 PASSED_CPU 必须在服务器无卡环境跑（P2）。**
  - P3 选择逻辑用真实画像+清单离线验证：目标 4016/5728/11006/16794/22466，候选 ID 已可稳定复现；
    真正导出仍需服务器 tokenizer（P3）。
  - `--lora-targets auto` 已从 `train_lora_sft.DEFAULT_TARGET_MODULES` 导入 12 个目标（与源码逐字一致）。
- 已由服务器无卡预检验证：`AutoModelForMultimodalLM` 的 `model`/`lm_head` 属性路径与 `from_pretrained` 参数、
  verl `FusedLinearForPPO` API、真实 tokenizer 导出、`bash -n`（详见上一节）。
- 仍需 GPU 验证：显存峰值/耗时、C 的真实加载与生成、D 的两次更新、阶梯的 OOM 边界；脚本失败不会自动关机，
  S4 会打印人工关机提醒。

## 结论边界

可声称：该 GPU/环境下纯文本（cv2 被拦截时）能加载与生成；4.6K/accum=1 的 LoRA 更新机制正常；
单进程 SFT/GRPO log-prob 路径在各长度的峰值显存与耗时。

不可声称：环境与工具反馈正常（NOT_RUN）；accum=8 行为；SFT 效果；GRPO/FSDP 显存；checkpoint 恢复；
24576 完整训练一定不 OOM（正式 SFT 前仍要先单独跑一步最长样本）。

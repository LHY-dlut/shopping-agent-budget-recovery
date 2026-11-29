# Offline acceptance — 2026-10-09

## Stage A local entrypoints — 2026-10-29

Latest selected regression: **145 passed, 2 skipped, 0 failed in 16.52 seconds** on Windows/Python 3.14.3. Skipped: pinned veRL loss/mask numerical verification and actual Hydra composition (dependencies absent). This is a selected CPU suite, not every repository test or Linux/GPU acceptance. No real tokenizer, weights, model inference, training, merge, paid compute or Final-200 evaluation ran in this round.

Exact final command (repository root, PowerShell; existing writable temporary directory):

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH="$PWD/src;$PWD"
$env:TEMP=(Resolve-Path outputs/test-tmp).Path
$env:TMP=$env:TEMP
python -m pytest -q -rs --tb=short tests/test_stage_a_diagnostics.py tests/test_sft_curriculum.py tests/test_sft_training.py tests/test_train_lora_sft_cli.py tests/test_data_profile.py tests/test_offline_pipeline.py tests/test_dependency_metadata.py tests/test_public_entrypoints.py tests/test_sft_ablation.py tests/test_prepare_sft_curriculum.py tests/test_merge_lora_adapter.py tests/test_experiment_config.py tests/test_grpo_profiles.py tests/test_setup_modes.py tests/test_smoke_shop_env.py --basetemp outputs/test-tmp/stage-a-4
```

Evidence in [stage-a-20261029](../outputs/audit/stage-a-20261029/):

- [Final pytest log](../outputs/audit/stage-a-20261029/tests-final.txt).
- [Standalone executed commands and exit codes](../outputs/audit/stage-a-20261029/commands.json): seven commands, all exit 0, covering diagnostic help/dry-run, formal and short SFT plans, service dry-run, tokenizer-profile dry-run and data audit. Each has a corresponding `.log` in that directory. PLANNED is not training success.
- [Data audit](../outputs/audit/stage-a-20261029/data-audit.json): **34 checks, 0 failures**. The derived 998 rows equal original 1000 minus IDs 7682/14953, preserving the remaining records.
- [Synthetic integration event report](../outputs/audit/stage-a-20261029/fixture-report.md), preserved [raw report](../outputs/audit/stage-a-20261029/fixtures/model-diagnostic-20261029T084300Z-aae08979/report.json), [run record](../outputs/audit/stage-a-20261029/fixtures/model-diagnostic-20261029T084300Z-aae08979/run.json) and [artifact hashes](../outputs/audit/stage-a-20261029/fixture-sha256.json).

The integration uses a fake processor/actor and scripted `ShopAgentEnv` transport: configuration → processor inspection → fake model startup → short response → actual tool-schema validation → environment reset/search/release → cleanup → SUCCEEDED/run report. `synthetic=true` and `training_acceptance=NOT_RUN` are retained. Its tiny CPU timings are not model latency, GPU performance or cost estimates. Regression tests separately inject invalid tool output, environment failure, process failure, timeout and cancellation; cleanup and nonzero return codes are asserted. Mock results are isolated from formal model/evaluation artifacts.

Intermediate results are retained rather than hidden: initial focused run 55 passed/14 failed (Windows platform probing launched a process during dry-run, two fixture expectations, and temporary-directory ACL errors); repaired focused run 69 passed ([round2](../outputs/audit/stage-a-20261029/tests-round2.txt)); expanded run 140 passed/5 failed/2 skipped ([round3](../outputs/audit/stage-a-20261029/tests-round3.txt)). The five failures were Git Bash being denied MSYS initialization by the execution sandbox before any tested shell command ran. The final same selected group ran with approved local execution and writable test temp; real Git Bash plus a fake vLLM executable tested argument quoting/forwarding. It performed no network, model or GPU work. Assertions were not removed; counts across runs must not be summed.

Coverage includes: formal three-train/three-merge command chain; smoke 2048 override, two-step/no-validation configuration; unchanged SFT→GRPO lineage and 998 data selection; empty/unpinned/wrong-revision local snapshots; help/dry-run without engine imports, subprocesses or writes; full token lengths including overlong rows, strict 24576 boundary and unknown-denominator handling; processor selection and assistant-mask semantics with fixtures; Chinese/space paths; owned service leases/PID reuse refusal, exits/cancellation/cleanup; fixture/formal isolation. Linux process-group behavior and real Qwen templates remain separate runtime acceptance items.

Implementation navigation:

| Purpose | Files/functions |
| --- | --- |
| Service resource settings and lifecycle | `scripts/serve_model.sh`; `scripts/service_control.py:service_plan/start_service/stop_service`; `scripts/run_control.py:RunRecord.run` |
| Fixed local model prerequisites | `scripts/model_artifacts.py:local_model_info` (presence, revision metadata, small-file hashes; not a full tensor integrity proof) |
| Bounded inference and optional one-search feedback | `scripts/diagnose_model.py:plan/inspect_processor/run_diagnostic/GpuSampler` |
| Shared preprocessing and full token profile | `training/sft/preprocessing.py:load_preprocessing_components`; `training/sft/dataset.py:inspect_supervised_example`; `scripts/profile_reproduction_data.py:token_profile`; `scripts/inspect_sft_sample.py` |
| Whole-trajectory short SFT smoke | `scripts/run_sft_curriculum.py:build_stage_commands`; `scripts/train_lora_sft.py` |
| New regressions | `tests/test_stage_a_diagnostics.py` |

The new real-model entries are **implemented, not run**. No visual-weight reachability, OpenCV compatibility, actual token quantiles, gradient/adapter change, checkpoint reload/resume, rollout synchronization or 24K resource claim follows from this suite. Follow the [current AutoDL runbook](AUTODL_RUNBOOK.md#阶段a已实现入口与后续命令) for CPU prerequisites and separately scheduled GPU diagnostics. Earlier dated suites below remain historical evidence.

## Current diagnostic continuation

Final selected regression: **221 passed, 2 skipped, 0 failed in 94.26 seconds**. The two skips are actual veRL loss/mask numerics and Hydra composition, because those dependencies are unavailable. CPU safetensors delta tests ran using tiny generated tensors; they are not trained-model weights. Embedded environment engine tests ran against fixtures; full simulator HTTP/catalog/model interaction remains NOT_RUN. This is a selected suite, not a claim that every repository test can collect or pass on Windows.

Exact final command (repository root, Windows PowerShell):

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='src;environments/ShopSimulator/shop_env'
$env:TMP=(Resolve-Path outputs/test-tmp).Path
$env:TEMP=$env:TMP
python -m pytest -q -rs tests/test_data_profile.py tests/test_paired_statistics.py tests/test_smoke_evidence.py tests/test_protocol_diagnostics.py tests/test_grpo_profiles.py tests/test_verl_dynamic_sampling.py tests/test_grpo_ablation.py tests/test_offline_pipeline.py tests/test_public_entrypoints.py tests/test_sft_curriculum.py tests/test_merge_lora_adapter.py tests/test_experiment_config.py tests/test_sft_training.py tests/test_benchmark.py tests/test_benchmark_cli.py tests/test_evaluation_dataset.py tests/test_prepare_sft_curriculum.py tests/test_rollout.py tests/test_observation_projection.py tests/test_context_window.py tests/test_eval_report.py tests/test_comparison_report.py environments/ShopSimulator/shop_env/tests --basetemp outputs/test-tmp/pytest-continuation-final-20261009 | Tee-Object -FilePath outputs/audit/continuation-final-tests-20261009.txt
```

Earlier stages are retained as evidence: initial focused suite 70 passed / 2 skipped; expanded suite 208 passed / 10 failed / 2 skipped; targeted repairs 39 passed. One failure came from the CPU smoke template's new required non-thinking argument. Nine were old observation/Reward fixtures, now migrated to the current structured search rows and Reward v3 terminal fields without removing assertions. A real search-page capacity guard was added so the structured path fails rather than exceeding configured `search_top_k`; the page-number assertion was updated to the actual v2 representation. Logs: `diagnosis-tests-20261009.txt`, `continuation-tests-20261009.txt`, `fixture-repair-tests-20261009.txt`, and the final log above under `outputs/audit/`.

Executed diagnostics/planning/integration:

```powershell
python scripts/profile_reproduction_data.py --output-dir outputs/audit/data-profile-20261009-final --development-dir data/development
python scripts/audit_reproduction_data.py --grpo-train outputs/derived/grpo-no-sft-dev/train.parquet --output outputs/audit/data-audit-20261009.json
python scripts/plan_pipeline.py --profile baseline --output outputs/audit/development-pipeline-20261009.json
python scripts/train_grpo.py --profile baseline --dry-run
python scripts/train_grpo.py --profile reward-dr-grpo --check-config
python scripts/audit_grpo_profiles.py
python scripts/evaluate_shop_benchmark.py --help
python scripts/verify_grpo_smoke.py --help
git diff --check
```

The profile, 34/34 data audit, planning, dry-run, integration and help commands completed. Config composition returned exit code **2 / BLOCKED_DEPENDENCY**, specifically missing Hydra. Model revision is UNRESOLVED; missing merged weights and Linux/CUDA remain genuine execution blockers. No weights were downloaded or model inference/merge/training/Final/Judge run.

Data profile artifacts: `outputs/audit/data-profile-20261009-final/{summary.json,per_task.jsonl,report.md}`. Common dev freeze: `data/development/{tasks.jsonl,manifest.json}` (119 tasks; task SHA-256 `58d9531e37518fc18948ce598399ce32e23ae4d0c373368485bafd9e4cf9555d`). Source splits remain unchanged. Train/dev average actions 8.008/8.630; p95 14/17; pooled tool-character proportions .7325/.7316. Above threshold 20: **13/1073 train and 5/119 dev**, without threshold retuning. These are teacher-data structural measurements, not token counts or current model failure rates.

Accepted four-arm synthetic integration: `outputs/fixtures/runs/offline-grpo-profiles-20261009T071912Z-3a94da9a/`, status SUCCEEDED, `synthetic=true`, CPU. Includes `run.json`, `fake-profile-actor.log`, `aggregate-profiles.log`, `arms/profile_checks.json`, arm JSONL and `aggregate/{per_task.jsonl,per_task.csv,summary.json,report.md}`. Four arms × six tasks, six pairs, unchanged synthetic success 2/6 per arm; all paired deltas zero. Degenerate zero-width fixture intervals are explicitly marked and do not prove efficacy. Summary SHA-256: `0a7e81283c66f0e448e69add2c10aea3fbf27eda2e8a87eb72c69f86ecb9919a`. Console evidence is `outputs/audit/offline-integration-20261009.txt`.

### Current changes and navigation

| Code/data | Purpose |
|---|---|
| `scripts/profile_reproduction_data.py:build_profile`, `freeze_development`; `data/development/` | Current-data profiles, exact derived equality, all split overlaps, immutable common dev task IDs with no teacher answers |
| `evaluation/paired.py:paired_binary_comparison`; `scripts/aggregate_offline.py:aggregate`, `operational_metrics` | Wins/regressions/ties, conditional task bootstrap/exploratory McNemar, nullable measured costs/evidence and full failure denominator |
| `evaluation/summary.py:_is_strict_success` | Reject gold-flag records with infrastructure-invalid/error state |
| `training/sft/dataset.py:build_supervised_example`; `train_lora_sft.py`; `inspect_sft_sample.py`; `smoke.py` | Explicit non-thinking template setting and its inspection/recording; preserve assistant-mask logic |
| `configs/grpo.yaml`; `check_grpo_runtime.py:validate_non_thinking`; `check_grpo_config.py`; `train_grpo.py` | Checked veRL template setting and protected override; real composition still dependency-blocked |
| `environment/context.py:VllmChatTokenCounter`; `evaluation/rollout.py:OpenAIChatClient`, `collect_for_task` | Matching generation/tokenizer kwargs; time, provider usage and attempted actions, retaining failed-call costs |
| `evaluate_shop_benchmark.py:execute_evaluation`; `evaluate.sh`; `plan_pipeline.py` | Frozen hash/unique-ID checks before inference, declared revision validation, key-redacted run state, development-first planning/wrapper |
| `environment/projection.py:project_observation` | Structured search-page capacity failure instead of accepting an over-capacity page |
| `verify_grpo_smoke.py:compare_weight_directories`, `inspect` | Chunked finite/nonzero CPU safetensors delta and generation-only group/skip/update diagnosis; live reload/sync/GPU still NOT_RUN |
| `tests/test_data_profile.py`, `test_paired_statistics.py`, `test_smoke_evidence.py`, `test_protocol_diagnostics.py` | Data mutation/leakage, paired uncertainty, real tiny tensor deltas, template/telemetry/failed/cancelled run regression |
| Updated SFT, public smoke, rollout, observation and benchmark CLI fixtures | Current protocol regression assertions retained |

Real tokenizer masks, GPU numerical updates, model-service source binding, checkpoint reload inference, rollout synchronization and complete Final/Judge panels remain NOT_RUN. The evaluation CLI records a declared base revision; server/service lineage must independently confirm it. Generation seed remains UNRESOLVED; bootstrap seed is recorded separately. AutoDL resource/budget choice remains unconfigured and must follow measured smoke memory/time, not comment-section hardware estimates.

## Earlier offline pipeline evidence

Status: **CODE_IMPLEMENTED + OFFLINE_TESTED**. This report records CPU and synthetic evidence only. No tokenizer/model inference, GPU training, model merge, Final-200 evaluation or Judge was run.

## Commands and results

From repository root on Windows PowerShell:

```powershell
$env:PYTHONPATH='src;environments/ShopSimulator/shop_env'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
python -m pytest -q tests/test_offline_pipeline.py tests/test_public_entrypoints.py tests/test_sft_curriculum.py tests/test_merge_lora_adapter.py tests/test_experiment_config.py tests/test_sft_training.py tests/test_benchmark.py tests/test_evaluation_dataset.py tests/test_prepare_sft_curriculum.py environments/ShopSimulator/shop_env/tests
```

Result: **82 passed in 15.65s**, 0 failed, 0 skipped in this selected suite. The suite includes the exact 998-row GRPO split, missing-model GRPO planning, subprocess launch failure/exit/timeout/cancellation, task-denominator behavior and marked offline orchestration.

```powershell
python scripts/offline_orchestration_smoke.py
python scripts/prepare_grpo_clean_split.py --output-dir outputs/derived/grpo-no-sft-dev
python scripts/audit_reproduction_data.py --grpo-train outputs/derived/grpo-no-sft-dev/train.parquet --output outputs/audit/data_audit_clean.json
git diff --check
```

The synthetic run returned `SUCCEEDED`, `validation_level=CPU`, `synthetic=true`. Its ignored local artifact directory is `outputs/fixtures/runs/offline-orchestration-20261008T133033Z-80a555b9/`, containing `run.json`, command logs, input config/task files, fake actor JSONL, per-task JSONL/CSV, `aggregate/summary.json` and `aggregate/report.md`. The aggregate reports **3 expected tasks, 1 strict synthetic success, 1 timeout, 1 wrong purchase, 0 missing, Judge not_judged**. `aggregate/summary.json` SHA-256: `cd92f1cd6e588704c5ddbbb894378c0f218335f1c514a24a0140b346d9278c9f`; `aggregate/per_task.jsonl` SHA-256: `b991bb6aa0c005baac1b54a5402c9743bc0b9f2cedb81e45b859d5835bae371c`. The fixture directory is ignored by Git; reproduce it with the command above.

The derived GRPO split was reused without overwrite: 998 rows, excluding only task IDs 7682 and 14953; SHA-256 `4fbcf47b3e6033c06e3e4d2dee0922eaf43aa899373dab31050ce1e6b952b0c4`. Data audit status: **PASSED_CPU, 34/34 checks**. Original 1000-row parquet remains unchanged.

## Limits

`scripts/check_grpo_config.py` reports `BLOCKED_DEPENDENCY` on this host because Hydra is absent. A separate broader test run previously recorded 163 passed and 9 failed in historical observation/rollout tests, with veRL-dependent and removed-API collection files excluded. This selected suite is not an all-project pass. The model revision remains `UNRESOLVED`; real model/GPU validation remains `NOT_RUN`.

## Current four-profile continuation acceptance

Final selected command (repository root, Windows PowerShell):

```powershell
New-Item -ItemType Directory -Force -Path outputs/test-tmp | Out-Null
$env:TMP=(Resolve-Path outputs/test-tmp).Path
$env:TEMP=$env:TMP
$env:PYTHONPATH='src;environments/ShopSimulator/shop_env'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
python -m pytest -q -rs tests/test_grpo_profiles.py tests/test_verl_dynamic_sampling.py tests/test_grpo_ablation.py tests/test_offline_pipeline.py tests/test_public_entrypoints.py tests/test_sft_curriculum.py tests/test_merge_lora_adapter.py tests/test_experiment_config.py tests/test_sft_training.py tests/test_benchmark.py tests/test_evaluation_dataset.py tests/test_prepare_sft_curriculum.py environments/ShopSimulator/shop_env/tests --basetemp outputs/test-tmp/pytest-profiles-final-3 | Tee-Object -FilePath outputs/audit/grpo-profile-tests.txt
```

Result: **146 passed, 2 skipped, 0 failed, 0 errors in 34.98s**. The two skips are the actual pinned veRL numerical loss/mask test (veRL absent) and real Hydra composition (Hydra absent). The CPU profile/config fixture is not a substitute for either. The test log is `outputs/audit/grpo-profile-tests.txt`; for another run use a new `--basetemp` directory.

The initial smaller suite had 60 passed, 12 failed, 1 skipped and 1 error. Four failures exposed Windows `platform.system()` spawning a version-query process during a strictly process-free plan; the GRPO/export planners now use `sys.platform`. The other failures/error were sandbox temp-directory access failures. Moving test temporary files into the writable project directory resolved them. Assertions were retained. Intermediate reruns had 73 passed/1 skipped, then 141, 143 and 144 passed with 2 skipped each. Final regression checks also cover stable pair direction, existing-file output blockers and parent-level override rejection; acceptance is above.

Executed additional commands:

```powershell
python scripts/train_grpo.py --profile reward-dr-grpo --dry-run
python scripts/run_experiment.py grpo_success_efficiency_dr --dry-run
python scripts/plan_pipeline.py --profile reward-dr-grpo --output outputs/audit/reward-dr-pipeline.json
python scripts/train_grpo.py --profile reward-dr-grpo --check-config
python scripts/audit_grpo_profiles.py
python scripts/audit_reproduction_data.py --grpo-train outputs/derived/grpo-no-sft-dev/train.parquet --output outputs/audit/grpo-profile-data-audit.json
git diff --check
```

All planning/fixture/data commands succeeded. The real config-composition attempt returned `BLOCKED_DEPENDENCY` for `No module named 'hydra'` (Python exit 2); it was not counted as a composed-config pass. Data audit: **34/34 passed**, derived data SHA unchanged at `4fbcf47b3e6033c06e3e4d2dee0922eaf43aa899373dab31050ce1e6b952b0c4`. Missing merged weights/tokenizer/lineage, model revision UNRESOLVED and non-Linux execution blockers remain explicit.

Accepted profile fixture: `outputs/fixtures/runs/offline-grpo-profiles-20261008T141809Z-05e530ee/`. Its `run.json` has `synthetic=true`, `validation_level=CPU`, `status=SUCCEEDED`. `fake-profile-actor.log` and `aggregate-profiles.log` record successful child exits. `arms/profile_checks.json` contains all four plans and group-selection checks; `arms/*.jsonl` are synthetic feedback records. `aggregate/` contains per-task JSONL/CSV, summary JSON and Markdown. There are **6 tasks per arm, 4 arms, 6 paired comparisons**, all with denominator 6, two strict gold successes and one valid alternative per arm. Outcomes are fixed fixtures, so pairwise success changes are exactly zero. Judge stays null; real model/GPU/Hydra/training effect stays NOT_RUN. Summary SHA-256: `d99491a6f63a909ebaa0174f7f6c89a354a05832c6fa6e06256bb0d50e45cbeb`.

Coverage includes bounded successful-purchase efficiency shaping, preserved outcome ordering and original utility, no added failure/early-stop reward, non-finite input rejection, shaped-score group selection and invalid-group rejection, four-arm SFT/998-row paths, Unicode paths, isolated smoke/export directories, resume argument propagation, inherited environment reset, conflicting normalization/data overrides, legacy length/TRACE refusal, synthetic process state and paired raw-score aggregation. Actual AgentLoop generation, tokenizer masking, gradients, parameter changes, Ray worker behavior, checkpoint reload, export/sync, real GPU smoke and Final-200/Judge remain unverified.

## Changed code navigation

| Files / functions | Implemented change |
|---|---|
| `configs/grpo_profiles.json`; `src/shopping_grpo/training/grpo/profiles.py:resolve_profile`, `validate_profile_config`, `validate_agent_profile`; `configs/experiments.json` | Four profile definitions, existing registry integration, loss/worker/AgentLoop consistency checks |
| `src/shopping_grpo/training/grpo/reward_profiles.py:apply_training_reward_profile`; `adapter/agent_loop.py:ShoppingToolAgentLoop.run`; `configs/agent_loop.yaml` | Successful-purchase bounded efficiency penalty, raw vs training reward, real AgentLoop output wiring |
| `src/shopping_grpo/training/grpo/dynamic_sampling.py:extract_shopping_group_signals`, `aggregate_shopping_metrics` | Train-score varying-group selection; separate original-utility and penalty metrics |
| `scripts/train_grpo.py:plan_command`, `resolved_output`; `scripts/plan_pipeline.py:build_plan`; `scripts/run_experiment.py:main` | Profile CLI, same SFT/clean-data inputs, checkpoint/export/evaluation labels, smoke isolation, recorded profile/hash, resume arguments and conflicting-override refusal |
| `configs/grpo.yaml`; `scripts/check_grpo_config.py`; `scripts/check_grpo_runtime.py` | Explicit loss-scale setting and Ray worker reward environment; checks of real composed config and planned paths before model execution |
| `scripts/export_grpo.py:build_plan` | Process-free platform check for Windows command planning |
| `scripts/aggregate_offline.py:aggregate` | Six supported model labels, all pairwise comparisons in stable order, full-manifest denominator and separate nullable training diagnostics |
| `scripts/audit_grpo_profiles.py:worker`, `main`; `tests/test_grpo_profiles.py` | Synthetic four-arm subprocess/feedback/reward/sampling/report flow; regression checks, dependency-based real numeric/config skips |

The existing architecture, experiment plan, AutoDL runbook, reproduction audit and progress files were updated from these implementations. These changes are in the working tree after commit `ef19d0a97996c732dcaae49f41ce620d3432cefc`; they were not pushed or published.

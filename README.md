<div align="center">

# Shopping Agent Budget Recovery

**English** · [简体中文](README_zh.md)

Post-training, controlled ablations, and counterfactual evaluation for budget-aware multi-step shopping agents

<p align="center">
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/Model-Qwen3.5--2B-4B5563" alt="Model"></a>
  <a href="https://github.com/volcengine/verl"><img src="https://img.shields.io/badge/veRL-0.8.0-0E8A16" alt="Framework"></a>
  <a href="https://arxiv.org/abs/2505.10978"><img src="https://img.shields.io/badge/RL-GRPO%20%2F%20GiGPO-7B61FF" alt="Algorithm"></a>
  <a href="https://github.com/ShopAgent-Team/ShopSimulator"><img src="https://img.shields.io/badge/Env-ShopSimulator%20v2.1-4C78A8" alt="Environment"></a>
  <a href="docs/glossary.md"><img src="https://img.shields.io/badge/Eval-Blind--60%20%26%20Final--200-F59E0B" alt="Benchmark"></a>
</p>

</div>

---

## Problem Statement

Can a shopping agent switch to an approved alternative when the selected variant exceeds the budget? Can it check both prices before walking away? We trained Qwen3.5-2B in [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) and used general shopping tasks to check whether it sacrificed requested specifications to save money.

```text
Task   Two air-conditioning compressors are acceptable (budget ≤ ¥1,340).
       Starting on checkout page for Option A (BMW compressor): ¥1,480 — OVER BUDGET.

 SFT        buy_now (¥1,480)                                                    -> over_budget_purchase (FAIL)
 V10 GiGPO  prev_page -> open_product(Benz compressor) -> select_option -> ¥1,200 -> buy_now -> verified (PASS)
```

---

## Overview

Arrows show checkpoint initialization. Each online arm starts from mixed SFT, and each offline arm starts independently from standard SFT.

```mermaid
flowchart LR
    Base["Standard SFT (Qwen3.5-2B)"] --> Mix["Mixed SFT"]
    Mix --> FIFO["FIFO GRPO"]
    Mix --> P1["Balanced GRPO (no failure zeroing)"]
    Mix --> V9["Balanced GRPO (V9)"]
    Mix --> V10["Epistemic-State GiGPO (V10)"]
    Base --> CE["Offline CE only"]
    Base --> B["Offline independent preference B"]
    Base --> C["Offline cross-budget difference C"]
    Base --> D["Offline same-side constraint D"]
```

---

## Online RL Results

All online RL arms start from the same frozen mixed-SFT checkpoint. The main table uses training task order 42, with one attempt per evaluation task and the full denominator. Blind-60 measures budget recovery on unseen task sources and product IDs (ASINs) within familiar product categories. [Evaluation protocol](docs/glossary.md)

| Benchmark (Full Denominator) | Mixed SFT | FIFO GRPO<br>*(order 42)* | Balanced GRPO<br>*(failure zeroing off)* | Balanced GRPO<br>*(V9, order 42)* | **Epistemic GiGPO**<br>**(V10, order 42)** |
|---|---:|---:|---:|---:|---:|
| **Blind-60 · Home start** | 47/60 *(78.3%)* | 51/60 | 51/60 | 52/60 *(86.7%)* | **54/60 (90.0%, +11.7pp)** |
| **Blind-60 · Checkout start** | 49/60 *(81.7%)* | 52/60 | 52/60 | 54/60 *(90.0%)* | **55/60 (91.7%, +10.0pp)** |
| **Blind-60 · Over-budget buys (/120)** | 16 | 9 | 1 | 2 | **0** |
| **Dev Recovery · Home (/36)** | 26/36 | 25/36 | 29/36 | 31/36 | **32/36 (88.9%)** |
| **Dev Recovery · Checkout (/36)** | 27/36 | 28/36 | 30/36 | **32/36** | **31/36 (86.1%)** |
| **Old-24 · General Home (/24)** | 19/24 | **21/24** | 19/24 | 19/24 | **20/24 (83.3%)** |
| **Final-200 · Valid purchases (/200)** | 132/200 | **134/200** | — | 129/200 | **132/200 (66.0%)** |
| **Final-200 · `repeat_loop` Failures** | 1 | 7 | — | 6 | **0** |
| **Final-200 · Partial preference matches (`partial_alternative_purchase`)** | 44 | 42 | — | 52 | **42** |

**Task-order sensitivity.** With order 43, V9 scored `53/60` from home and `57/60` from checkout on Blind-60, with `133/200` valid purchases on Final-200. [P2 comparison](project-delivery/p2-seed43-20261202/REPORT.md) · [Full results chart](assets/v10_main_results.png)

- **P1 sampling comparison.** Both arms ran for 40 updates with native policy-failure zeroing off. Relative to FIFO, balanced sampling increased recovery groups from `12/80` to `39/80` and reduced Blind-60 over-budget purchases from `9/120` to `1/120`. Accuracy held steady at each start. [P1 report](project-delivery/p1-no-policy-zero-20261201/REPORT.md)
- **V10 vs. V9 at order 42.** V10 recorded `0/192` over-budget purchases across four recovery panels. Final-200 loop terminations fell from six to zero. Two of those six tasks ended in a correct purchase. [Case outcomes](project-delivery/v10-gigpo-20261202/REPORT.md)
- **Cross-budget consistency (post hoc).** Mixed SFT passed all three budgets at both starts for **9/20** sources and V10 for **13/20**. V10 turned 11 of 16 prior overspends into verified purchases or abstentions. [Error transitions and reproduction](project-delivery/blind60-analysis/REPORT.md)

---

## Online Method

### 1. Counterfactual Budget Data & Mixed-Replay SFT

We fixed two approved options and varied only the budget to construct replayable purchase, switch and abstention tasks. We mixed 72 recovery demonstrations with 72 ordinary replays. Supervising recovery decisions alone scored `29/36` at checkout and `16/24` on Old-24. Supervising all assistant turns scored `26/36` and `19/24`. We chose the latter checkpoint for better retention. [SFT comparison](experiments/recovery_mix/checks/mix-20261125-1856/REPORT.md)

### 2. Non-Blocking Dual-Family Admission and Reward Filtering

Balanced sampling proposes both ordinary and recovery tasks. After dynamic filtering, the sampler prioritizes the underrepresented family within the same policy version and can fill the rest of the update with eligible groups from the other family. [Non-blocking admission](upstream/src/shopping_grpo/training/grpo/group_quota.py#L196)

If native Reward v3 cannot verify a purchase price for any rollout, the current adapter drops all four rollouts for that prompt. Native price validity takes precedence over the recovery contract. [Price filter](upstream/src/shopping_grpo/training/grpo/adapter/runtime.py#L370) · [CPU regression test](upstream/tests/test_approved_tasks.py#L127) · [Historical V10 run and fix](project-delivery/v10-gigpo-20261202/REPORT.md)

### 3. Epistemic-State GiGPO

A search page can look identical before and after checking a price. The hook hashes the visible page, previously seen product options and price states (`checked_offers`, including missing prices), and the guard retry count.

An anchor needs visits from at least two distinct rollouts for the same prompt and variation in discounted returns. For each visit, compute the discounted terminal return $R^{\text{step}}_{i,t}=\gamma^{T_i-1-t}R^{\text{ep}}_i$ ($\gamma=0.95$) and subtract the mean across all visits to the anchor. Add this local advantage with weight `1.0` to the corresponding turn’s `response_mask == 1` tokens.

<p align="center"><img src="assets/gigpo_mechanism.svg" width="900" alt="Step advantage fusion at GiGPO update 22"></p>

At update 22, the `open_product` turn on task `10255` had episode advantage `−0.045833`. Adding `+0.055069` yielded `+0.009236`. This local estimator used terminal feedback to adjust advantages across `1,328/2,017` decision turns, including `1,008` after the first decision. [Diagnostics](project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl#L22)

---

## Final-200 Case Study

**Task `#1982` · Keeping the requested six-pack**

Both models follow identical steps 1–3. They call `search_products`, open `775046019255`, and select the requested `整箱六瓶` option at `¥478`.

- **V9 (`seed 42`):** switches at step 4 to the cheaper `一提两瓶 (¥159)` and buys → `partial_alternative_purchase` (FAIL).
- **V10 (`seed 42`):** keeps `整箱六瓶 (¥478)`, checks features/description, and buys → `gold_purchase` (PASS).

All six previously diagnosed downgrade regressions (`#1982`, `#18700`, `#19278`, `#10912`, `#448`, `#14197`) returned to `gold_purchase` under V10.

---

## Offline Preference at Budget Boundaries

Pure CE and B started from the same standard SFT checkpoint and ran for 44 updates in the same task order. Adding the independent preference loss reduced over-budget buys from **27/264 to 0/264** on fixed prefixes near the price boundary. On full Blind-60 episodes, B solved two more tasks from checkout and one fewer from home.

Arm C added a cross-budget difference term. Correct actions on both sides of the boundary fell from `108/132` pairs for B to `63/132` for C. Both C and D (with an additional same-side constraint) stopped at stage 1. [Training controls, action gates and full episodes](project-delivery/offline-preference-20261203/REPORT.md)

---

## Core Contributions & Code Index

| Contribution | Implementation and evidence |
|---|---|
| Counterfactual budget tasks and mixed SFT | [Executable witnesses](experiments/recovery_mix/build_native.py#L36) · [Mixed training data](experiments/recovery_mix/make_data.py#L48) |
| Non-blocking dual-family admission and native price filtering | [Balanced proposals and admission](upstream/src/shopping_grpo/training/grpo/group_quota.py#L196) · [Price filter](upstream/src/shopping_grpo/training/grpo/adapter/runtime.py#L370) · [Matched P1 comparison](project-delivery/p1-no-policy-zero-20261201/REPORT.md) |
| Epistemic-State GiGPO | [State hashing](experiments/grpo_recovery/gigpo_step_advantage.py#L73) · [Step advantages](experiments/grpo_recovery/gigpo_step_advantage.py#L130) · [veRL hook](experiments/grpo_recovery/v10_gigpo_hook.py#L108) |
| Offline preference training and boundary probes | [Loss](experiments/csi_po/csi_loss.py) · [Trainer](experiments/csi_po/train_csi_po.py) · [Generation](experiments/csi_po/run_fixed_prefix_probe.py) · [Turn validation](experiments/csi_po/rescore_turns.py) · [Gate metrics](experiments/csi_po/eval_csi_metrics.py) |
| Cross-budget consistency and error transitions | [Anonymous outcomes](project-delivery/blind60-analysis/decisions.csv) · [Source-level analysis](project-delivery/blind60-analysis/analyze.py) |

---

## Reproduce the evaluation results

Run these standard-library commands from the repository root to reproduce both analyses from anonymized actions and outcomes. [Offline code and data guide](experiments/csi_po/README.md)

```bash
python experiments/csi_po/verify_dev22.py
python project-delivery/blind60-analysis/analyze.py
```

<details>
<summary>Online training CPU regression tests and plan check</summary>

```bash
# 1. Run CPU regression tests for price filtering, GiGPO, and P1/P2/pilot40
python experiments/grpo_recovery/run_delivery_checks.py -q \
  upstream/tests/test_approved_tasks.py \
  experiments/grpo_recovery/test_v10_gigpo.py \
  experiments/grpo_recovery/test_p1_p2_ablations.py \
  experiments/grpo_recovery/test_pilot40_postprocess.py

# 2. Build the patched bundle from the archived V9 payload and inspect the 40-step plan
python experiments/grpo_recovery/build_v9_bundle.py
python experiments/grpo_recovery/v9_ablation.py plan \
  --project upstream --bundle experiments/grpo_recovery/grpo-recovery-v9-native-price-filter \
  --mode pilot --arm-preset v10_gigpo --run-id v10-plan-check --timeout-seconds 5400
```

</details>

**Reports** · [Offline evaluation](project-delivery/offline-preference-20261203/REPORT.md) · [V10 GiGPO](project-delivery/v10-gigpo-20261202/REPORT.md) · [P2 Seed-43 & FIFO Final-200](project-delivery/p2-seed43-20261202/REPORT.md) · [P1 Ablations](project-delivery/p1-no-policy-zero-20261201/REPORT.md) · [P0 Blind Evaluation](project-delivery/p0-blind-eval-20261130/REPORT.md) · [Glossary](docs/glossary.md) · [Timeline](docs/experiments.md)

---

## Limitations

- The V10 comparison covers the full step-advantage estimator at training task order 42. The contribution of `checked_offers` still needs a separate ablation. [V10 report](project-delivery/v10-gigpo-20261202/REPORT.md)
- Blind-60 home and checkout share the same 20 source groups. The simulator uses frozen evaluation rules, and each start state retains its full denominator. [Evaluation protocol](docs/glossary.md)

---

## Acknowledgements

Built upon [veRL](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), and [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator); initial SFT and environment wiring adapted from [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon) (used with author's permission; see [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)). Step-level anchor advantage formulation inspired by **GiGPO** (*Group-in-Group Policy Optimization for LLM Agent Training*, NeurIPS 2025, `arXiv:2505.10978`).

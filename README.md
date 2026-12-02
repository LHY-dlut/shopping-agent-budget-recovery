# Budget-Aware Shopping Agent: From SFT to Epistemic-State GiGPO

**English** · [中文文档](README_zh.md)

Small LLM shopping agents suffer from severe **purchase inertia**: once they select a product, they tend to click `buy_now` even when the price violates the user's budget. Standard trajectory-level GRPO fixes part of this, yet introduces two failure modes—**indecision loops (`repeat_loop`)** and **over-downgrading** on general shopping tasks—because a single terminal scalar reward is broadcast uniformly across every intermediate step.

This project post-trains **Qwen3.5-2B (LoRA)** in [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) through a complete three-stage pipeline—**Counterfactual Mixed SFT → Non-Blocking Balanced GRPO → Epistemic-State GiGPO** (adapting NeurIPS 2025 *Group-in-Group Policy Optimization*, [`arXiv:2505.10978`](https://arxiv.org/abs/2505.10978))—achieving **90.0% / 91.7%** on unseen blind budget-recovery benchmarks with **zero over-budget purchases (0/192)** while eliminating `repeat_loop` (**6 → 0**) on `Final-200`.

```text
Task   Two air-conditioning compressors are acceptable (budget ≤ ¥1,340).
       Starting on checkout page for Option A (BMW compressor): ¥1,480 — OVER BUDGET.

 SFT        buy_now (¥1,480)                                                    -> over_budget_purchase  (FAIL)
 V10 GiGPO  prev_page -> open_product(Benz compressor) -> select_option -> ¥1,200 -> buy_now -> verified (PASS)
```

---

## Headline Results

<p align="center"><img src="assets/v10_main_results.png" width="940" alt="Main Results Dashboard"></p>

All models share the exact same frozen `Qwen3.5-2B` SFT starting weights, frozen native `ShopSimulator Reward v3`, single-attempt full denominators, and zero source/ASIN overlap between training, development (`ChatV5`), and blind evaluation (`Blind-60`, 20 unseen product categories).

| Benchmark (Full Denominator) | SFT | FIFO GRPO<br>*(seed 42)* | Balanced GRPO<br>*(no fail=0)* | Balanced GRPO<br>*(V9, seed 42)* | Balanced GRPO<br>*(V9, seed 43)* | **Epistemic GiGPO**<br>**(V10, seed 42)** |
|---|---:|---:|---:|---:|---:|---:|
| **Blind-60 · Home start** | 47/60 *(78.3%)* | 51/60 | 51/60 | 52/60 *(86.7%)* | 53/60 *(88.3%)* | **54/60 (90.0%, +11.7pp)** |
| **Blind-60 · Checkout start** | 49/60 *(81.7%)* | 52/60 | 52/60 | 54/60 *(90.0%)* | **57/60** *(95.0%)* | **55/60 (91.7%, +10.0pp)** |
| **Blind-60 · Over-budget buys (/120)** | 16 | 9 | 1 | 2 | **0** | **0** |
| **Dev Recovery · Home (/36)** | 26/36 | 25/36 | 29/36 | 31/36 | 31/36 | **32/36 (88.9%)** |
| **Dev Recovery · Checkout (/36)** | 27/36 | 28/36 | 30/36 | **32/36** | 29/36 | **31/36 (86.1%)** |
| **Old-24 · General Home (/24)** | 19/24 | **21/24** | 19/24 | 19/24 | 19/24 | **20/24 (83.3%)** |
| **Final-200 · Valid Gold Buy (/200)** | 132/200 | **134/200** | — | 129/200 | 133/200 | **132/200 (66.0%)** |
| **Final-200 · `repeat_loop` Failures** | 1 | 7 | — | 6 | 3 | **0** |
| **Final-200 · Over-Downgrades (`partial`)** | 44 | 42 | — | 52 | 38 | **42** |

**Key Takeaways (Single-Variable Causal Chain):**
1. **Why training harder isn't enough (`FIFO GRPO`):** Raising LoRA LR to `1e-5` for 40 steps improves general shopping (`Final-200` `134/200`, `Old-24` `21/24`), but recovery tasks represent only `12/80` optimized groups, leaving `9/120` blind over-budget violations and `7` Final-200 loops.
2. **What Non-Blocking Balanced Sampling solves (`V9`):** Maintaining balanced proposals with non-blocking family admission raises recovery exposure to `36–41/80` groups and cuts Blind-60 overspend to `0–2/120` across both task orders (`seed 42` & `seed 43`), but trajectory-uniform GRPO still suffers from `repeat_loop` (`6` on `seed 42`) and soft-budget over-downgrading (`52` partial purchases).
3. **What Epistemic-State GiGPO solves (`V10` vs `V9`, same `seed 42`):** Changing **only** the advantage estimator—zero reward-function modification—eliminates Final-200 `repeat_loop` (**6 → 0**), cures all 6 previously diagnosed over-downgrade regressions (**52 → 42** partial purchases, restoring `Final-200` **129 → 132/200**), pushes `Blind-60 Home` to **54/60 (90.0%)** and `Dev Recovery Home` to **32/36 (88.9%)**, with **0/192** over-budget violations across all recovery panels.

---

## Method

### 1. Budget-Counterfactual Data & Mixed-Replay SFT
For each source product pair, we keep the items fixed and vary only the budget constraint to form three verifiable regimes—**within budget (`buy`)**, **switch required (`switch`)**, and **both over budget (`neither`)**—each certified by an executable witness trajectory in `ShopSimulator`. Mixing recovery demonstrations with ordinary shopping replay (`72 + 72` samples, 72 LoRA updates) raises checkout recovery from `12/36` to `26/36` while preserving old-task capability (`20/24 → 19/24`; decision-position loss masking reaches `29/36` recovery at the cost of `16/24` old tasks, so full-assistant mixed SFT serves as the RL base).

### 2. Non-Blocking Dual-Family Balanced Admission (veRL 0.8.0)
In vanilla online GRPO, dynamic filtering drops constant-reward groups; an audit of our first 20-step run showed only `2/40` optimized groups were recovery tasks. Hard `1+1` quotas stalled after 1 update due to ordinary-group saturation. We implemented **non-blocking dual-family admission** with same-policy pending retention (`v9_ablation.py` + veRL patch V6): each step prefers `1 ordinary + 1 recovery` group without blocking when one family has zero variance, increasing effective recovery exposure from `5%` to `45–51%`.

### 3. Epistemic-State GiGPO (Step-Level Credit Assignment)

<p align="center"><img src="assets/gigpo_mechanism.png" width="900" alt="Epistemic-State GiGPO Mechanism"></p>

Standard GRPO assigns identical advantage $A^{\text{ep}}_i$ to every token in trajectory $i$. Adapting **GiGPO (`arXiv:2505.10978`)** to multi-step tool-use shopping:
- **Epistemic State Anchors (`gigpo_step_advantage.py`):** Before each assistant turn $t$, we hash strictly public observable state—current `(page_type, asin, selected_options, selected_price)` (or visible catalog ASINs on search pages), the sorted set of `checked_offers` observed in prior turns, and `guard_retries`. This cleanly separates pre-option vs. post-option product pages and pre-check vs. post-check search pages without leaking any hidden environment state.
- **Step-Level Anchor Grouping:** Across the $G=4$ rollouts of prompt `uid`, turns sharing the exact anchor hash across $\ge 2$ distinct rollouts (`min_distinct_rollouts=2`, preventing single-trajectory self-loop artifacts) form an anchor subgroup. Each turn receives discounted return $R^{\text{step}}_{i,t} = \gamma^{(T_i - 1) - t} R^{\text{ep}}_i$ ($\gamma = 0.95$) and mean-centered step advantage $A^{\text{step}}_{i,t}$ (matching Dr.GRPO's `norm_adv_by_std_in_grpo=false` scale).
- **Dual-Level Fusion:** Combined token advantage $A_{i,p} = A^{\text{ep}}_{i,p} + \omega \cdot A^{\text{step}}_{i,t}$ ($\omega = 1.0$) is applied strictly on `response_mask == 1` tokens of turn $t$ via a lightweight Ray `worker_process_setup_hook` (`v10_gigpo_hook.py`). Across 40 training steps (2,017 decision turns), GiGPO activated **264 non-home anchor groups** (`1,008` non-home turns, `65.8%` total turns) with **0 token-turn alignment mismatches** and only **4.3 ms/step** compute overhead.

---

## Real Case Study: Exact Fork Resolution (`Final-200 #1982`)

Both models share identical steps 1–3 on `Final-200` task `#1982` (`乐杜康 白酒 整箱 6瓶`): search → open product `775046019255` → select gold option `整箱六瓶 (¥478)`.
- **V9 Balanced GRPO (`seed 42`):** At step 4, treats the soft reference price as a hard cap, switches to `一提两瓶 (¥159)`, and buys → `partial_alternative_purchase` **(FAIL)**.
- **V10 Epistemic GiGPO (`seed 42`):** Stays on `整箱六瓶 (¥478)`, checks features/description, and buys → `gold_purchase` **(PASS)**.

All 6 of V9-42's over-downgrade regressions (`#1982, #18700, #19278, #10912, #448, #14197`) and all 6 of its `repeat_loop` failures (`#15638, #15991, #18790, #19069, #21643, #7506`) were resolved by V10 GiGPO.

---

## Repository Structure & Quick Start

```text
README.md / README_zh.md      Bilingual project overview (English / Chinese)
assets/                       Main results dashboard & GiGPO mechanism diagrams
docs/
  glossary.md                 Task regimes, metric definitions & protocol mapping
  experiments.md              Full chronological experiment ledger (CPU -> SFT -> V9 -> V10)
experiments/grpo_recovery/
  gigpo_step_advantage.py     Core Epistemic-State GiGPO tensor math & anchor hashing
  v10_gigpo_hook.py           Ray worker_process_setup_hook for veRL 0.8.0 integration
  v9_ablation.py              Unified planner/runner for V9, P1, P2, and V10 GiGPO arms
  test_v10_gigpo.py           CPU unit tests (anchor hashing, sign flips, Hydra composition)
project-delivery/             Detailed per-stage reports, aggregate JSONs & trace excerpts
upstream/                     Base SFT/veRL/ShopSimulator snapshot & dynamic-sampling patches
```

**CPU Verification (No GPU Required):**
```bash
# Run V10 GiGPO + P1/P2/pilot40 CPU contract & math regression tests
python experiments/grpo_recovery/run_delivery_checks.py -q \
  experiments/grpo_recovery/test_v10_gigpo.py \
  experiments/grpo_recovery/test_p1_p2_ablations.py \
  experiments/grpo_recovery/test_pilot40_postprocess.py

# Print composed V10 GiGPO 40-step training plan
python experiments/grpo_recovery/v9_ablation.py plan \
  --project upstream --bundle experiments/grpo_recovery/ready-v9 \
  --mode pilot --arm-preset v10_gigpo --run-id v10-plan-check --timeout-seconds 5400
```

**Detailed Reports:** [V10 GiGPO Report](project-delivery/v10-gigpo-20261202/REPORT.md) · [P2 Seed-43 & FIFO Final-200](project-delivery/p2-seed43-20261202/REPORT.md) · [P1 Ablations](project-delivery/p1-no-policy-zero-20261201/REPORT.md) · [P0 Blind Evaluation](project-delivery/p0-blind-eval-20261130/REPORT.md) · [Glossary](docs/glossary.md) · [Full Timeline](docs/experiments.md)

---

## Limitations

- **Single seed for V10 GiGPO:** V10 (`seed 42`) forms a strict single-variable control against V9 (`seed 42`); multi-seed replication for V10 remains future work (V9 itself was replicated across `seed 42` and `seed 43`).
- **General-task latency & soft-budget trade-off:** While V10 eliminates Final-200 `repeat_loop` (`6 → 0`) and cuts over-downgrades (`52 → 42`), its Final-200 soft-budget `wrong_purchase` (`20`) matches SFT (`19`) rather than V9-42 (`10`), and RL models exhibit higher per-task inference latency than SFT (`7.75s` vs `4.35s` median on Blind-60 Home).
- **Simulated environment:** All evaluations run on deterministic `ShopSimulator Reward v3` (no LLM judge or real transactions), and Blind-60's home/checkout panels share 20 unseen source groups.

## Acknowledgements

Built upon [veRL](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), and [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator); initial SFT and environment wiring adapted from [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon) (used with author's permission; see [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)). Step-level anchor advantage formulation inspired by **GiGPO** (*Group-in-Group Policy Optimization for LLM Agent Training*, NeurIPS 2025, `arXiv:2505.10978`).

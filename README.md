# Budget-Aware Shopping Agent: From SFT to Epistemic-State GiGPO

**English** · [中文文档](README_zh.md)

Small shopping agents sometimes call `buy_now` after selecting a product that exceeds the user’s budget. We trained Qwen3.5-2B to check the selected price, switch to an approved alternative, or stop. General shopping tasks test the other side of that trade-off: the agent can also lose a valid purchase by switching away from a requested specification.

We used **counterfactual mixed SFT → non-blocking balanced GRPO → Epistemic-State GiGPO**. On Blind-60, V10 answered **54/60 (90.0%)** correctly from home and **55/60 (91.7%)** from checkout. Across all four recovery panels it made **0 over-budget purchases in 192 executions**. On Final-200, V9-42 recorded six `repeat_loop` outcomes and V10 recorded none. Two of those six tasks became correct purchases. The agent runs in ShopSimulator and adapts Group-in-Group Policy Optimization to shopping interactions. [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) · [GiGPO paper](https://arxiv.org/abs/2505.10978)

```text
Task   Two air-conditioning compressors are acceptable (budget ≤ ¥1,340).
       Starting on checkout page for Option A (BMW compressor): ¥1,480 — OVER BUDGET.

 SFT        buy_now (¥1,480)                                                    -> over_budget_purchase  (FAIL)
 V10 GiGPO  prev_page -> open_product(Benz compressor) -> select_option -> ¥1,200 -> buy_now -> verified (PASS)
```

---

## Headline Results

<p align="center"><img src="assets/v10_main_results.png" width="940" alt="Main Results Dashboard"></p>

The RL runs start from the same frozen `Qwen3.5-2B` SFT weights. Each evaluation uses one attempt per task and keeps the full denominator. Blind-60 holds out task sources and product IDs (ASINs) from training, development (`ChatV5`), and Final-200. Its **20 product categories** also occur in the 997-task ordinary training pool (**81 tasks** across those categories).

| Benchmark (Full Denominator) | SFT | FIFO GRPO<br>*(seed 42)* | Balanced GRPO<br>*(no fail=0)* | Balanced GRPO<br>*(V9, seed 42)* | Balanced GRPO<br>*(V9, seed 43)* | **Epistemic GiGPO**<br>**(V10, seed 42)** |
|---|---:|---:|---:|---:|---:|---:|
| **Blind-60 · Home start** | 47/60 *(78.3%)* | 51/60 | 51/60 | 52/60 *(86.7%)* | 53/60 *(88.3%)* | **54/60 (90.0%, +11.7pp)** |
| **Blind-60 · Checkout start** | 49/60 *(81.7%)* | 52/60 | 52/60 | 54/60 *(90.0%)* | **57/60** *(95.0%)* | **55/60 (91.7%, +10.0pp)** |
| **Blind-60 · Over-budget buys (/120)** | 16 | 9 | 1 | 2 | **0** | **0** |
| **Dev Recovery · Home (/36)** | 26/36 | 25/36 | 29/36 | 31/36 | 31/36 | **32/36 (88.9%)** |
| **Dev Recovery · Checkout (/36)** | 27/36 | 28/36 | 30/36 | **32/36** | 29/36 | **31/36 (86.1%)** |
| **Old-24 · General Home (/24)** | 19/24 | **21/24** | 19/24 | 19/24 | 19/24 | **20/24 (83.3%)** |
| **Final-200 · Valid purchases (/200)** | 132/200 | **134/200** | — | 129/200 | 133/200 | **132/200 (66.0%)** |
| **Final-200 · `repeat_loop` Failures** | 1 | 7 | — | 6 | 3 | **0** |
| **Final-200 · Partial preference matches (`partial_alternative_purchase`)** | 44 | 42 | — | 52 | 38 | **42** |

**Controlled comparisons**

1. **FIFO GRPO.** With LoRA LR `1e-5` and 40 optimizer updates, FIFO achieves `134/200` on Final-200 and `21/24` on Old-24. Recovery tasks account for `12/80` optimized groups. FIFO makes `9/120` over-budget purchases on Blind-60 and records 7 loops on Final-200.
2. **Balanced sampling.** With native policy-failure zeroing disabled in both arms, the switch from FIFO to balanced proposals and non-blocking admission raises recovery exposure from `12/80` to `39/80` optimized groups. Blind-60 accuracy stays at `51/60` from home and `52/60` from checkout, while over-budget purchases fall from `9/120` to `1/120`. [P1 ablation](project-delivery/p1-no-policy-zero-20261201/REPORT.md)
3. **Step-level advantages.** Comparing V10 and V9 at task order 42, Final-200 valid purchases rise from `129/200` to `132/200` (13 gains, 10 losses), partial preference matches fall from `52` to `42`, and wrong purchases rise from `10` to `20`. The `partial` label covers a purchase that passes the hard gates but misses at least one soft preference. The trajectories below identify six specific downgrades.

---

## Offline preference training against a matched CE baseline

Both arms started from the standard SFT checkpoint and used the same 44 training sources, presentation order and shared supervision for 44 AdamW updates. The independent preference loss had weight 0 for cross-entropy alone (CE) and 0.5 for B. The online V10 model above started from mixed SFT.

| Frozen evaluation | CE only | B (CE + preference) |
|---|---:|---:|
| dev22 fixed prefixes · over-budget buy actions near the price boundary ↓ | 27/264 | 0/264 |
| dev22 fixed prefixes · correct actions on both sides of a same-ending budget pair ↑ | 89/132 | 108/132 |
| Blind-60 full episodes · correct from home ↑ | 51/60 | 50/60 |
| Blind-60 full episodes · correct from checkout ↑ | 58/60 | 60/60 |
| Four budget-recovery panels · over-budget purchases ↓ | 0/192 | 0/192 |
| Final-200 full episodes · valid purchases ↑ | 122/200 | 126/200 |

The boundary probes cover 22 held-out sources. On Blind-60, B completed two additional cross-product switches from checkout and solved one fewer task from home. Arm C added a cross-budget difference term to B. On the same fixed prefixes, correct action pairs fell from 108/132 (B) to 63/132 (C), so C stopped at the stage 1 gate. [Paired B and CE results](project-delivery/offline-preference-20261203/paired-summary.json) · [Action gate](project-delivery/offline-preference-20261203/stage1-gate.json)

## Method

### 1. Budget-Counterfactual Data & Mixed-Replay SFT
For each source product pair, we keep the items fixed and vary only the budget constraint to form three verifiable regimes—**within budget (`buy`)**, **switch required (`switch`)**, and **both over budget (`neither`)**—each certified by an executable witness trajectory in `ShopSimulator`. Mixing recovery demonstrations with ordinary shopping replay (`72 + 72` samples, 72 LoRA updates) raises checkout recovery from `12/36` to `26/36` while preserving old-task capability (`20/24 → 19/24`; decision-position loss masking reaches `29/36` recovery at the cost of `16/24` old tasks, so full-assistant mixed SFT serves as the RL base).

### 2. Non-Blocking Dual-Family Balanced Admission (veRL 0.8.0)
Dynamic filtering drops constant-reward groups. An audit of the first 20 updates found only `2/40` optimized groups were recovery tasks. A hard `1+1` quota stalled after one update when ordinary groups were saturated. The new sampler gives priority to the underrepresented family within the current policy version and fills both slots from one family when necessary. Effective recovery exposure reached `45–51%` in V9.

**Training rewards.** If native Reward v3 cannot verify the purchase price, the sampler drops all four rollouts for that prompt. The recovery contract cannot override this decision. The published V10 run predates the fix. At update 12, task `23445` entered optimization with `−0.9` for `unapproved_sku` despite an unverifiable native price. Separately, of the 16 optimized rollouts flagged as native policy failures in that run, 10 received `0` and six received `−0.7` under the recovery contract. [Reward adapter](upstream/src/shopping_grpo/training/grpo/adapter/runtime.py#L370) · [CPU regression for task 23445](upstream/tests/test_approved_tasks.py)

### 3. Epistemic-State GiGPO (Step-Level Credit Assignment)

<p align="center"><img src="assets/gigpo_mechanism.png" width="900" alt="GiGPO at optimizer step 22, task 10255: a search-page open_product action changes from negative to positive combined advantage."></p>

At update **22**, task `10255`, the `open_product` action on the search results page had episode advantage `−0.045833` and step advantage `+0.055069`, giving `+0.009236` after fusion. This was the sole strict sign reversal across 1,328 active turns. [Editable diagram (SVG)](assets/gigpo_mechanism.svg) · [Update 22 diagnostics](project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl#L22)

Each rollout supplies an episode advantage to all of its response tokens. GiGPO adds a step-specific term when rollouts for the same prompt revisit a common anchor.

- **Observable state.** Before each assistant turn, the hook hashes the visible page projection, the set of observed `(asin, selected_options, selected_price)` tuples (`checked_offers`), and the guard retry count. Returning to the same search page with a newly observed offer can produce a different anchor. Information subpages with identical controls can still share an anchor.
- **Cross-rollout grouping.** For each prompt, an anchor needs visits from at least two of the $G=4$ distinct rollouts. The step return is $R^{\text{step}}_{i,t}=\gamma^{T_i-1-t} R^{\text{ep}}_i$ with $\gamma=0.95$. The algorithm subtracts the mean over visits to that anchor, including repeated visits from a qualifying rollout.
- **Token-level fusion.** The Ray worker hook adds the step advantage to the episode advantage with weight `1.0` on `response_mask == 1` tokens in the corresponding turn. Across 40 optimizer updates, 1,328 of 2,017 turns belonged to active groups (65.8%), including 1,008 turns after the first decision across 264 anchor groups. The diagnostics recorded zero token–turn alignment mismatches. The trainer’s `timing_s/adv` averaged **11.29 ms per update for the entire advantage stage**. Hook-only timing was not recorded. [V10 diagnostics](project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl)

---

## Final-200 Case Study: Keeping the Requested Six-Pack (`#1982`)

Both models share identical steps 1–3 on `Final-200` task `#1982` (`乐杜康 白酒 整箱 6瓶`): search → open product `775046019255` → select gold option `整箱六瓶 (¥478)`.
- **V9 Balanced GRPO (`seed 42`):** At step 4, switches to `一提两瓶 (¥159)` and buys → `partial_alternative_purchase` **(FAIL)**.
- **V10 Epistemic GiGPO (`seed 42`):** Stays on `整箱六瓶 (¥478)`, checks features/description, and buys → `gold_purchase` **(PASS)**.

All six previously diagnosed downgrade regressions (`#1982`, `#18700`, `#19278`, `#10912`, `#448`, `#14197`) became `gold_purchase` under V10. The six V9-42 loop tasks had different outcomes under V10.

| V10 outcome on former loop tasks | Tasks | Count |
|---|---|---:|
| `gold_purchase` | `#15638`, `#18790` | 2 |
| `partial_alternative_purchase` | `#15991` | 1 |
| `wrong_purchase` | `#19069`, `#21643`, `#7506` | 3 |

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
  upstream/tests/test_approved_tasks.py \
  experiments/grpo_recovery/test_v10_gigpo.py \
  experiments/grpo_recovery/test_p1_p2_ablations.py \
  experiments/grpo_recovery/test_pilot40_postprocess.py

# Build the corrected bundle once from the archived V9 payload, then print the 40-step plan
python experiments/grpo_recovery/build_v9_bundle.py
python experiments/grpo_recovery/v9_ablation.py plan \
  --project upstream --bundle experiments/grpo_recovery/grpo-recovery-v9-native-price-filter \
  --mode pilot --arm-preset v10_gigpo --run-id v10-plan-check --timeout-seconds 5400
```

**Detailed Reports:** [V10 GiGPO Report](project-delivery/v10-gigpo-20261202/REPORT.md) · [P2 Seed-43 & FIFO Final-200](project-delivery/p2-seed43-20261202/REPORT.md) · [P1 Ablations](project-delivery/p1-no-policy-zero-20261201/REPORT.md) · [P0 Blind Evaluation](project-delivery/p0-blind-eval-20261130/REPORT.md) · [Glossary](docs/glossary.md) · [Full Timeline](docs/experiments.md)

---

## Limitations

- V10 was trained with task order 42. V9 also ran with task order 43. This changes the order and proposal stream, with evaluation decoding held fixed.
- On Final-200, V10 recorded 20 wrong purchases, V9-42 recorded 10, and SFT recorded 19. Median task latency was 5.41 s for SFT and 9.18 s for V10. Both made a median of 8 model requests per task. Median generated tokens were 174 for SFT and 178 for V10 among runs with token counts (199/200 and 197/200). The V10 service loaded a separate LoRA adapter. Its contribution to latency would require timing the same weights before and after merging.
- Evaluations use deterministic simulator outcomes. Blind-60 home and checkout share 20 source groups, so results are reported separately for each start state. Real transactions and LLM judging were outside the evaluation.

## Acknowledgements

Built upon [veRL](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), and [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator); initial SFT and environment wiring adapted from [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon) (used with author's permission; see [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)). Step-level anchor advantage formulation inspired by **GiGPO** (*Group-in-Group Policy Optimization for LLM Agent Training*, NeurIPS 2025, `arXiv:2505.10978`).

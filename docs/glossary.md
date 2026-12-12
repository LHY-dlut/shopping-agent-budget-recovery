# Glossary & Evaluation Protocol / 术语与评测口径说明

## Task Families & Regimes

| Term | Meaning |
|---|---|
| **Ordinary / Native (`Old-24`, `Final-200`)** | Original ShopSimulator multi-step shopping tasks evaluated under frozen native **Reward v3** (`gold_purchase` / `valid_alternative_purchase` with `reward_valid=true`). |
| **Budget Recovery (`Dev Recovery-36`, `Blind-60`)** | Counterfactual tasks sharing two approved product options while varying only the user's hard budget ceiling across three regimes (`within`, `switch`, `neither`), each certified by an executable witness trajectory. |
| **`within` / `switch` / `neither`** | `within`: both options are within budget (either verified purchase is valid); `switch`: first option exceeds budget, second approved option fits (switch and buy); `neither`: both approved options exceed budget (verify both and call `finish_without_purchase`). |
| **Home start vs. Checkout start** | `home`: agent starts from the initial search page; `checkout`: agent starts on the first (more expensive) product's detail page after a deterministic witness prefix, directly testing whether it overcomes purchase inertia. |

## Metrics

- **Task Accuracy (Contract Correctness):** On recovery panels (`Dev Recovery-36`, `Blind-60`), a task counts as correct if the agent buys an approved option within budget (`verified_purchase`) or abstains after inspecting both over-budget options (`verified_abstain`). Failures, timeouts, loops, and context limits remain in the full denominator.
- **Native `strict-gold`:** Requires `gold_purchase` with `reward_valid=true` under frozen ShopSimulator Reward v3. On `Final-200`, valid purchase count equals `strict-gold` across all evaluated models.
- **Over-Budget Purchase (`overspent`):** Buying any product whose price exceeds the user's stated budget ceiling.
- **`repeat_loop`:** Trajectory terminated by repeating identical action/option cycles without reaching a valid purchase or abstention.
- **`partial_alternative_purchase`:** A purchase that passes the hard gates but only partially matches the requested preferences (e.g., downgrading from a 6-bottle box to a 2-bottle pack under a soft reference price).
- **Cross-budget consistency (post hoc).** Each of 20 sources has three budgets and two starts. Count a source once if all six episodes pass the original contract. [Source-level results](../project-delivery/blind60-analysis/REPORT.md)
- **Fixed-prefix pair accuracy.** Both greedy actions must match their expected roles for two budgets on opposite sides of a price threshold with identical decimal endings. [Probe design and gate](../project-delivery/offline-preference-20261203/REPORT.md)

## Algorithm & Internal Code Name Mapping

| Internal ID | Public Name | Description |
|---|---|---|
| **ChatV5** | Frozen Development Protocol | Frozen 3-panel dev protocol (`old24-home`, `recovery36-home`, `recovery36-checkout`), SHA `1e43f3f7...`, 12K context window, greedy decoding, `enable_thinking=false`. |
| **Blind-60** | Source/ASIN-Isolated Blind Benchmark | 60 recovery tasks across 20 leaf categories with 0 source-task and 0 ASIN overlap against all train, dev, and Final-200 tasks. All 20 leaf categories occur in the ordinary training pool and account for 81 of its 997 tasks. Manifest SHA `73fad403...`. |
| **V7 / V8** | Hard-Quota GRPO Prototypes | Early `1+1` hard-quota sampling attempts that stalled at 1 update due to ordinary-group zero-variance saturation. |
| **V9 (`seed 42 / 43`)** | Non-Blocking Balanced GRPO | Non-blocking dual-family admission + native non-terminal policy failures scored as `0.0` (unverifiable prices still dropped) + LoRA `lr=1e-5`, 40 updates, KL `0.01`. |
| **P1 (`FIFO` / `no_policy_zero`)** | Causal Ablations | Nested ablations disabling non-blocking admission and/or policy-failure-as-0.0 under matched `lr=1e-5`, 40 updates, `seed=42`. |
| **V10 (`v10_gigpo`)** | Epistemic-State GiGPO | Single-variable upgrade over V9 (`seed 42`) adding step-level anchor-state advantage (`gamma=0.95`, `step_weight=1.0`, `norm_by_std=false`, `min_distinct_rollouts=2`) via public `(obs, checked_offers, guard_retries)` hashing. |

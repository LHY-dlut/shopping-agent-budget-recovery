# Experiment Timeline / 完整实验时间线

Every experiment—including negative results and stopped branches—is listed chronologically below.

| Date | Stage | Key Setup | Outcome & Main Finding | Report |
|---|---|---|---|---|
| 2026-10-28 | CPU Prototype (`ask-or-act`) | 24 sources / 168 conditions | Context rule scored `168/168`; dropped closed-form GPU training to avoid low-value modeling. | [README](../experiments/ask_or_act_cpu/README.md) |
| 2026-11-19 | CPU Rule Baseline (`buy-switch-abstain`) | 20 sources / 100 conditions | Main rule `86/100`; quantified option-evidence and false-abstain gaps. | [REPORT](../experiments/buy_switch_abstain_cpu/REPORT.md) |
| 2026-11-20 | Base & Initial SFT | `Qwen3.5-2B`, 48 LoRA updates | Base `0/24`, Standard SFT `20/24`; counterfactual budget probe exposed `18/20` purchase inertia. | [REPORT](../experiments/continuous_sft/checks/a98-20261120-1935/REPORT.md) |
| 2026-11-21 | Budget-Paired SFT | 36 updates on paired trajectories | Checkout overspend dropped `29 → 7/66`, but abstention & cross-product switching remained weak. | [REPORT](../experiments/budget_recovery/checks/a98-20261121-2137/REPORT.md) |
| 2026-11-25 | Mixed-Replay SFT vs. Decision Mask | `72 + 72` samples, 72 updates | All-assistant mixed SFT: checkout `12 → 26/36`, `old24` `19/24`; decision mask `29/36` but `old24` `16/24`. Selected all-assistant SFT as RL base. | [REPORT](../experiments/recovery_mix/checks/mix-20261125-1856/REPORT.md) |
| 2026-11-28 | GRPO-20 Baseline | `lr=1e-6`, 20 updates, random FIFO | **0 net gain** (`19/24`, `26/36`, `27/36`). Signal audit revealed only `2/40` optimized groups were recovery tasks. | [REPORT](../experiments/grpo_recovery/checks/gpu3h-20261128-28260/REPORT.md) |
| 2026-11-28–29 | Hard-Quota V7 / V8 & Signal Audit | Strict `1 ordinary + 1 recovery` quota | Both stalled at 1 update (ordinary groups mostly constant-reward or invalid). Designed non-blocking admission. | [Audit](../experiments/grpo_recovery/checks/signal-audit-local-20261129/REPORT.md) |
| 2026-11-30 | V9 Non-Blocking GRPO (40 steps, `seed 42`) | Non-blocking quota + policy fail=0 + `lr=1e-5` | `recovery36` home `26 → 31/36`, checkout `27 → 32/36` (`+13.9pp`), dev overspend `4 → 0`. | [REPORT](../project-delivery/v9-pilot40-20261130/REPORT.md) |
| 2026-11-30 | P0 Independent Blind Eval (`V9-42` vs `SFT`) | `Blind-60` (home/checkout) + `Final-200` | Blind-60 `47 → 52/60`, `49 → 54/60` (`+8.3pp`), overspend `16 → 2`; Final-200 `132 → 129/200` (`repeat_loop` `1 → 6`, `partial` `44 → 52`). | [REPORT](../project-delivery/p0-blind-eval-20261130/REPORT.md) |
| 2026-12-01 | P1 Causal Ablations (`FIFO` & `no_policy_zero`) | Matched `lr=1e-5`, 40 steps, `seed 42` | Isolated optimization vs. balanced sampling (overspend `9 → 1/120`) vs. policy-fail=0 (switch boost). | [FIFO](../project-delivery/p1-lr40-fifo-20261201/REPORT.md) · [NoFail0](../project-delivery/p1-no-policy-zero-20261201/REPORT.md) |
| 2026-12-02 | P2 Second Order (`V9-43`) + `FIFO Final-200` | `data.seed=43` + FIFO Final-200 | V9-43: Blind `53/60`, `57/60` (`0/120` overspend), Final-200 `133/200`; FIFO Final-200 `134/200` (`7` loops). | [REPORT](../project-delivery/p2-seed43-20261202/REPORT.md) |
| 2026-12-02 | **V10 Epistemic-State GiGPO (40 steps, `seed 42`)** | Single-variable GiGPO (`gamma=0.95, w=1.0`) over V9-42 | **Blind-60 `54/60` (90.0%) & `55/60` (91.7%), `0/192` recovery overspend; Final-200 `132/200` with `repeat_loop 6 → 0` and `partial 52 → 42`; `old24` `20/24`.** | [REPORT](../project-delivery/v10-gigpo-20261202/REPORT.md) |

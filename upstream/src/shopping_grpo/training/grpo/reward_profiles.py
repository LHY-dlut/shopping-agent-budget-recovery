"""Training-only reward shaping; frozen Environment v2.1/Reward v3 is untouched."""

from __future__ import annotations

import math
from collections.abc import Mapping

REWARD_PROFILES = {"terminal_v3", "success_efficiency_v1"}


def validate_reward_profile(profile, soft_threshold, penalty_per_attempt, max_penalty):
    if profile not in REWARD_PROFILES:
        raise ValueError(f"unknown training reward profile: {profile}")
    if isinstance(soft_threshold, bool) or int(soft_threshold) != soft_threshold or soft_threshold < 1:
        raise ValueError("efficiency soft threshold must be a positive integer")
    values = (float(penalty_per_attempt), float(max_penalty))
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("efficiency penalties must be finite and non-negative")
    # Frozen v3 has gold=1, alternative=.55, partial<=.25. Keep every successful
    # alternative above partial and every gold above the best alternative.
    if max_penalty >= 0.30:
        raise ValueError("efficiency cap must be below .30 to preserve outcome ordering")


def apply_training_reward_profile(
    reward: Mapping, state: Mapping, *, profile="terminal_v3",
    soft_threshold=20, penalty_per_attempt=0.01, max_penalty=0.10,
) -> dict:
    validate_reward_profile(profile, soft_threshold, penalty_per_attempt, max_penalty)
    result = dict(reward)
    raw = float(reward["terminal_utility"])
    total = float(reward["total"])
    if not math.isfinite(raw) or not math.isfinite(total):
        raise ValueError("training reward input must be finite")
    terminal = state.get("terminal_result") or {}
    task_purchase = reward.get("task_reward_type") == "approved_purchase"
    eligible = (
        state.get("reward_version") == "shopsimulator-reward-v3"
        and (task_purchase or state.get("reward_type") in {"gold_purchase", "valid_alternative_purchase"})
        and (task_purchase or state.get("reward_valid") is True)
        and state.get("done") is True
        and terminal.get("done") is True and terminal.get("over") is True
        and not state.get("error") and not state.get("infrastructure_invalid")
        and not reward.get("sampling_invalid")
        and bool(reward.get("purchase_success")) and raw > 0
    )
    penalty = 0.0
    if profile == "success_efficiency_v1" and eligible:
        attempts = state.get("action_attempt_count")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            raise ValueError("success efficiency requires a non-negative action_attempt_count")
        penalty = min(max(attempts - soft_threshold, 0) * penalty_per_attempt, max_penalty)
    result.update({
        "training_reward_profile": profile,
        "environment_terminal_utility": float(reward.get("native_terminal_utility", raw)),
        "efficiency_penalty": penalty,
        "training_reward": total - penalty,
        "total": total - penalty,
    })
    return result

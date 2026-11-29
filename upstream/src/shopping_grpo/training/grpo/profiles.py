"""Resolve the four controlled GRPO/reward ablations without GPU imports."""

from __future__ import annotations

import json
import os
from pathlib import Path

from shopping_grpo.training.grpo.reward_profiles import validate_reward_profile

ROOT = Path(os.environ.get("SHOPPING_GRPO_ROOT", Path(__file__).resolve().parents[4]))
PROFILE_CONFIG = ROOT / "configs/grpo_profiles.json"
PROFILE_NAMES = ("baseline", "reward", "dr-grpo", "reward-dr-grpo")
PROFILE_MODEL_LABELS = dict(zip(PROFILE_NAMES, ("sft_grpo", "sft_grpo_reward", "sft_grpo_dr", "sft_grpo_reward_dr")))


def resolve_profile(name: str) -> dict:
    document = json.loads(PROFILE_CONFIG.read_text(encoding="utf-8"))
    if document.get("schema_version") != "shopping-grpo-profiles-v1" or name not in PROFILE_NAMES:
        raise ValueError(f"invalid GRPO profile: {name}")
    profile = dict(document["profiles"][name])
    reward = document["reward"]
    validate_reward_profile(profile["reward_profile"], **reward)
    profile.update({"name": name, "reward_parameters": reward})
    fixed = name in {"dr-grpo", "reward-dr-grpo"}
    expected_mode = "seq-mean-token-sum-norm" if fixed else "token-mean"
    if profile["loss_agg_mode"] != expected_mode or profile["loss_scale_factor"] != (20480 if fixed else None):
        raise ValueError("profile loss normalization differs from the frozen ablation design")
    values = {
        "algorithm.adv_estimator": "grpo",
        "algorithm.norm_adv_by_std_in_grpo": False,
        "actor_rollout_ref.actor.loss_agg_mode": profile["loss_agg_mode"],
        "actor_rollout_ref.actor.loss_scale_factor": profile["loss_scale_factor"],
        "shopping_trace.enable": False,
    }
    def hydra_value(value):
        return "null" if value is None else str(value).lower() if isinstance(value, bool) else str(value)
    profile["hydra_overrides"] = [f"{key}={hydra_value(value)}" for key, value in values.items()]
    profile["environment"] = {
        "SHOPPING_GRPO_PROFILE": name,
        "SHOPPING_TRAINING_REWARD_PROFILE": profile["reward_profile"],
        "SHOPPING_EFFICIENCY_SOFT_THRESHOLD": str(reward["soft_threshold"]),
        "SHOPPING_EFFICIENCY_PENALTY_PER_ATTEMPT": str(reward["penalty_per_attempt"]),
        "SHOPPING_EFFICIENCY_MAX_PENALTY": str(reward["max_penalty"]),
        "SHOPPING_LENGTH_SHAPING_ENABLE": "false",
    }
    return profile


def validate_profile_config(config, name: str) -> None:
    """Check the actual composed veRL config, rather than trusting CLI strings."""
    profile = resolve_profile(name)
    actor = config["actor_rollout_ref"]["actor"]
    if (config["algorithm"]["adv_estimator"] != "grpo"
            or config["algorithm"]["norm_adv_by_std_in_grpo"] is not False
            or actor["loss_agg_mode"] != profile["loss_agg_mode"]
            or actor.get("loss_scale_factor") != profile["loss_scale_factor"]
            or config.get("shopping_trace", {}).get("enable", False)):
        raise ValueError("resolved GRPO algorithm differs from the selected profile")
    if profile["loss_scale_factor"] is not None and config["data"]["max_response_length"] != profile["loss_scale_factor"]:
        raise ValueError("fixed loss normalizer must equal the frozen response token budget")
    worker_env = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    validate_profile_environment(worker_env, name)


def validate_profile_environment(environment, name: str) -> None:
    for key, expected in resolve_profile(name)["environment"].items():
        if environment.get(key) != expected:
            raise ValueError(f"resolved reward environment differs from profile: {key}")


def validate_agent_profile(agent_entries, name: str) -> None:
    profile = resolve_profile(name)
    matches = [entry for entry in agent_entries if entry.get("name") == "shopping_tool_agent"]
    if len(matches) != 1:
        raise ValueError("profile requires exactly one shopping_tool_agent entry")
    agent = matches[0]
    expected = {"training_reward_profile": profile["reward_profile"],
                "efficiency_soft_threshold": profile["reward_parameters"]["soft_threshold"],
                "efficiency_penalty_per_attempt": profile["reward_parameters"]["penalty_per_attempt"],
                "efficiency_max_penalty": profile["reward_parameters"]["max_penalty"],
                "reward_mode": "constraint_aware", "reward_length_shaping_enable": False}
    for key, value in expected.items():
        actual = agent.get(key)
        # oc.env scalars may be strings; compare numbers after decoding.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                actual = float(actual)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid agent profile value: {key}") from exc
        elif isinstance(value, bool):
            actual = str(actual).lower()
            value = str(value).lower()
        if actual != value:
            raise ValueError(f"resolved AgentLoop reward differs from profile: {key}")

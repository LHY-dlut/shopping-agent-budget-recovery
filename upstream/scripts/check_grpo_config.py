#!/usr/bin/env python3
"""Compose the actual pinned veRL/Hydra configuration without loading a model."""

from __future__ import annotations

import json
import os
import sys
from importlib.metadata import distribution
from pathlib import Path


def compose_training_config(overrides):
    """Read installed pinned YAML without importing veRL/CUDA modules."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    dist = distribution("verl")
    if dist.version != "0.8.0":
        raise ValueError("configuration source must be verl==0.8.0")
    folder = Path(dist.locate_file("verl/trainer/config")).resolve()
    if not (folder / "ppo_trainer.yaml").is_file():
        raise ValueError("installed veRL YAML configuration is incomplete")
    GlobalHydra.instance().clear()
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base=None, config_dir=os.environ.get("GRPO_CONFIG_DIR", str(root / "configs"))):
        return compose(config_name=os.environ.get("GRPO_CONFIG_NAME", "grpo"),
                       overrides=[*[v for v in overrides if not v.startswith("hydra.searchpath=")],
                                  "hydra.searchpath=[" + json.dumps("file://" + folder.as_posix(), ensure_ascii=False) + "]"])


def main() -> None:
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        print(json.dumps({"status": "BLOCKED_DEPENDENCY", "reason": str(exc)}))
        raise SystemExit(2) from exc

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from shopping_grpo.training.grpo.profiles import validate_agent_profile, validate_profile_config, validate_profile_environment

    config = compose_training_config(sys.argv[1:])
    resolved = OmegaConf.to_container(config, resolve=True)
    try:
        from scripts.check_grpo_runtime import validate_non_thinking, validate_training_memory_budget, validate_recovery_protocol
    except ModuleNotFoundError:
        from check_grpo_runtime import validate_non_thinking, validate_training_memory_budget, validate_recovery_protocol
    validate_non_thinking(resolved)
    validate_training_memory_budget(config)
    validate_recovery_protocol(config)
    from shopping_grpo.training.grpo.group_quota import quota_settings
    quota_settings(resolved)
    name = os.environ.get("SHOPPING_GRPO_PROFILE", "baseline")
    validate_profile_config(resolved, name)
    validate_profile_environment(os.environ, name)
    agent_path = resolved["actor_rollout_ref"]["rollout"]["agent"]["agent_loop_config_path"]
    validate_agent_profile(OmegaConf.to_container(OmegaConf.load(agent_path), resolve=True), name)
    if resolved["data"]["train_files"] != __import__("os").environ["GRPO_TRAIN_FILE"]:
        raise SystemExit("resolved GRPO train file differs from planned input")
    if resolved["actor_rollout_ref"]["model"]["path"] != __import__("os").environ["GRPO_MODEL_PATH"]:
        raise SystemExit("resolved GRPO model differs from planned input")
    if resolved["data"]["val_files"] != os.environ["GRPO_VAL_FILE"]:
        raise SystemExit("resolved GRPO validation file differs from planned input")
    if resolved["trainer"]["default_local_dir"] != os.environ["GRPO_OUTPUT_DIR"]:
        raise SystemExit("resolved GRPO output differs from planned output")
    print(json.dumps({"status": "CONFIG_COMPOSED", "config": resolved,
                      "engine_modules_loaded": sorted(n for n in ("torch", "vllm", "verl", "transformers") if n in sys.modules)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

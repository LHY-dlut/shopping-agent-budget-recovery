"""Ray worker_process_setup_hook for V10 GiGPO (epistemic-state step-level credit assignment).

Installs the existing AdamW probe untouched, then conditionally activates:
1. Per-turn epistemic anchor recording in ShoppingToolAgentLoop (using only public JSON
   observations and exact response_mask token spans).
2. GiGPO dual-level advantage fusion inside verl.trainer.ppo.ray_trainer.compute_advantage,
   persisting per-step telemetry to SHOPPING_GIGPO_LOG_PATH.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
import time

from gigpo_step_advantage import (
    canonical_observation_anchor,
    compute_gigpo_advantages,
    extract_checked_offer,
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() == "true"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return float(raw)


def _append_jsonl(path_str: str | None, payload: dict) -> None:
    if not path_str:
        return
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def wrap_agent_loop() -> None:
    from shopping_grpo.training.grpo.adapter.agent_loop import ShoppingToolAgentLoop
    from shopping_grpo.training.grpo.adapter.runtime import current_runtime_state

    if getattr(ShoppingToolAgentLoop._handle_generating_state, "_shopping_gigpo_wrapped", False):
        return

    orig_gen = ShoppingToolAgentLoop._handle_generating_state
    orig_run = ShoppingToolAgentLoop.run

    @functools.wraps(orig_gen)
    async def wrapped_gen(self, agent_data, sampling_params, ignore_termination=False):
        runtime_state = current_runtime_state.get()
        start_idx = len(agent_data.response_mask)
        state_hash = None
        page_type = "unknown"
        if runtime_state is not None:
            latest_obs = str(runtime_state.get("latest_observation", ""))
            checked = runtime_state.setdefault("_gigpo_checked_offers", set())
            offer = extract_checked_offer(latest_obs)
            if offer is not None:
                checked.add(offer)
            guard_retries = int(runtime_state.get("consecutive_guard_rejections", 0))
            state_hash, page_type = canonical_observation_anchor(
                latest_obs,
                checked,
                guard_retries=guard_retries,
            )

        next_state = await orig_gen(self, agent_data, sampling_params, ignore_termination=ignore_termination)

        end_idx = len(agent_data.response_mask)
        if state_hash is not None and end_idx > start_idx:
            anchors = agent_data.extra_fields.setdefault("_gigpo_turn_anchors", [])
            anchors.append(
                {
                    "turn_index": len(anchors),
                    "start": int(start_idx),
                    "end": int(end_idx),
                    "state_hash": state_hash,
                    "page_type": page_type,
                }
            )
        return next_state

    @functools.wraps(orig_run)
    async def wrapped_run(self, sampling_params, **kwargs):
        output = await orig_run(self, sampling_params, **kwargs)
        anchors = output.extra_fields.pop("_gigpo_turn_anchors", None)
        shopping = output.extra_fields.get("shopping")
        if isinstance(shopping, dict):
            shopping["turn_anchors"] = list(anchors) if isinstance(anchors, list) else []
        return output

    wrapped_gen._shopping_gigpo_wrapped = True
    wrapped_run._shopping_gigpo_wrapped = True
    ShoppingToolAgentLoop._handle_generating_state = wrapped_gen
    ShoppingToolAgentLoop.run = wrapped_run


def wrap_compute_advantage(
    *,
    gamma: float,
    step_weight: float,
    norm_by_std: bool,
    exclude_step0: bool,
    log_path: str | None,
) -> None:
    import verl.trainer.ppo.ray_trainer as ray_trainer

    if getattr(ray_trainer.compute_advantage, "_shopping_gigpo_wrapped", False):
        return

    orig_compute = ray_trainer.compute_advantage
    step_counter = {"count": 0}

    @functools.wraps(orig_compute)
    def wrapped_compute(data, *args, **kwargs):
        result = orig_compute(data, *args, **kwargs)
        if "shopping" not in result.non_tensor_batch or "uid" not in result.non_tensor_batch:
            raise RuntimeError("GiGPO requires shopping and uid fields in batch.non_tensor_batch")
        updated_adv, gigpo_metrics = compute_gigpo_advantages(
            result.batch["advantages"],
            result.batch["token_level_rewards"],
            result.batch["response_mask"],
            result.non_tensor_batch["uid"].tolist(),
            result.non_tensor_batch["shopping"].tolist(),
            gamma=gamma,
            step_weight=step_weight,
            norm_by_std=norm_by_std,
            exclude_step0=exclude_step0,
        )
        if gigpo_metrics["gigpo/alignment_mismatches"] != 0.0:
            raise RuntimeError(
                f"GiGPO token-turn alignment mismatch detected: {gigpo_metrics}"
            )
        if gigpo_metrics["gigpo/rows_missing_anchors"] != 0.0:
            raise RuntimeError(
                f"GiGPO missing turn_anchors on rollout rows: {gigpo_metrics}"
            )
        result.batch["advantages"] = updated_adv
        step_counter["count"] += 1
        record = {
            "event": "gigpo_advantage_step",
            "step": step_counter["count"],
            "pid": os.getpid(),
            "unix_time": time.time(),
            "metrics": gigpo_metrics,
        }
        _append_jsonl(log_path, record)
        print("SHOPPING_GIGPO_STEP " + json.dumps(record, sort_keys=True), flush=True)
        return result

    wrapped_compute._shopping_gigpo_wrapped = True
    ray_trainer.compute_advantage = wrapped_compute


def install() -> None:
    import grpo_smoke_probe

    grpo_smoke_probe.install()
    if not _env_bool("SHOPPING_GIGPO_ENABLE", False):
        return
    gamma = _env_float("SHOPPING_GIGPO_GAMMA", 0.95)
    step_weight = _env_float("SHOPPING_GIGPO_STEP_WEIGHT", 1.0)
    norm_by_std = _env_bool("SHOPPING_GIGPO_NORM_BY_STD", False)
    exclude_step0 = _env_bool("SHOPPING_GIGPO_EXCLUDE_STEP0", False)
    log_path = os.environ.get("SHOPPING_GIGPO_LOG_PATH")

    wrap_agent_loop()
    try:
        wrap_compute_advantage(
            gamma=gamma,
            step_weight=step_weight,
            norm_by_std=norm_by_std,
            exclude_step0=exclude_step0,
            log_path=log_path,
        )
    except ModuleNotFoundError as exc:
        # Local CPU unit tests without veRL installed may only exercise AgentLoop wrapping.
        if exc.name and exc.name.startswith("verl"):
            return
        raise

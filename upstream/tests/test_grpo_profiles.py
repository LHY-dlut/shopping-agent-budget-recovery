"""Reward boundary, sampling, and launch regression checks without a model."""

import builtins
import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.plan_pipeline import build_plan
from scripts.aggregate_offline import aggregate
from scripts.offline_orchestration_smoke import fixture_trajectory
from scripts.run_experiment import build_experiment, load_registry, resolve_experiment, main as experiment_main
from scripts.train_grpo import DEFAULT_MODEL, DEFAULT_TRAIN_DATA, ROOT, build_command, parse_args, plan_command
from shopping_grpo.training.grpo.adapter.runtime import reward_breakdown
from shopping_grpo.training.grpo.dynamic_sampling import (
    aggregate_shopping_metrics, extract_shopping_group_signals, select_reward_varying_groups,
)
from shopping_grpo.training.grpo.profiles import (
    PROFILE_MODEL_LABELS, PROFILE_NAMES, resolve_profile, validate_agent_profile, validate_profile_config,
)
from shopping_grpo.training.grpo.reward_profiles import apply_training_reward_profile


def state(kind="gold_purchase", attempts=25, **overrides):
    values = {"gold_purchase": 1.0, "valid_alternative_purchase": .55,
              "partial_alternative_purchase": .25, "wrong_purchase": -.85,
              "early_abstain": -.35, "graceful_abstain": -.15,
              "max_steps": -.50, "repeat_loop": -.65}
    result = {"reward_version": "shopsimulator-reward-v3", "reward_type": kind,
              "reward_valid": True, "done": True, "terminal_result": {"done": True, "over": True},
              "final_reward": values[kind], "action_attempt_count": attempts,
              "steps": [{}] * 3, "error": None, "infrastructure_invalid": False}
    result.update(overrides)
    return result


def shaped(item, profile="success_efficiency_v1"):
    return apply_training_reward_profile(reward_breakdown(item), item, profile=profile)


@pytest.mark.parametrize("attempts, expected", [(0, 1), (20, 1), (21, .99), (25, .95), (35, .90), (100, .90)])
def test_success_penalty_counts_attempts_not_visible_steps_and_caps(attempts, expected):
    item = state(attempts=attempts)
    before = copy.deepcopy(item)
    result = shaped(item)
    assert result["training_reward"] == pytest.approx(expected)
    assert result["total"] == result["training_reward"]
    assert result["terminal_utility"] == result["environment_terminal_utility"] == 1
    assert item == before


def test_penalty_preserves_success_ordering_and_raw_metrics():
    gold = shaped(state(attempts=100))
    alternative = shaped(state("valid_alternative_purchase", attempts=100))
    partial = shaped(state("partial_alternative_purchase", attempts=1))
    assert gold["total"] > .55 > alternative["total"] > partial["total"]
    metrics = aggregate_shopping_metrics([{"reward": gold}])
    assert metrics["reward/terminal_utility_mean"] == 1
    assert metrics["reward/training_reward_mean"] == .9
    assert metrics["penalty/success_efficiency_mean"] == .1


@pytest.mark.parametrize("kind", ["partial_alternative_purchase", "wrong_purchase", "early_abstain", "graceful_abstain", "max_steps", "repeat_loop"])
def test_failure_does_not_gain_early_stop_or_search_bonus(kind):
    assert shaped(state(kind, attempts=1))["total"] == shaped(state(kind, attempts=100))["total"]


@pytest.mark.parametrize("overrides", [dict(done=False), dict(reward_valid=False),
    dict(infrastructure_invalid=True), dict(error="tool timeout"), dict(terminal_result={"done": True, "over": False})])
def test_incomplete_invalid_or_error_has_no_efficiency_shaping(overrides):
    assert shaped(state(**overrides))["efficiency_penalty"] == 0


def test_baseline_leaves_reward_values_unchanged():
    item = state(attempts=100)
    original = reward_breakdown(item)
    result = shaped(item, "terminal_v3")
    assert all(result[key] == value for key, value in original.items())
    assert result["training_reward"] == 1


@pytest.mark.parametrize("kwargs", [dict(max_penalty=.30), dict(max_penalty=math.nan),
    dict(penalty_per_attempt=-1), dict(penalty_per_attempt=math.inf), dict(soft_threshold=0),
    dict(soft_threshold=1.5), dict(profile="unknown")])
def test_invalid_reward_settings_fail(kwargs):
    item = state()
    with pytest.raises(ValueError):
        apply_training_reward_profile(reward_breakdown(item), item, **kwargs)


def test_sampler_keeps_successful_group_with_efficiency_difference():
    infos = [{"infrastructure_invalid": False, "reward": shaped(state(attempts=n))} for n in (20, 21, 25, 30)]
    scores, success, invalid, reasons = extract_shopping_group_signals(infos)
    indices, _ = select_reward_varying_groups(["task"] * 4, scores, terminal_utilities=scores,
                        purchase_success=success, sampling_invalid=invalid, sampling_invalid_reasons=reasons)
    assert indices == [0, 1, 2, 3]
    assert success == [True] * 4
    infos[2]["infrastructure_invalid"] = True
    scores, success, invalid, reasons = extract_shopping_group_signals(infos)
    indices, _ = select_reward_varying_groups(["task"] * 4, scores, terminal_utilities=scores,
                        purchase_success=success, sampling_invalid=invalid, sampling_invalid_reasons=reasons)
    assert indices == []
    infos[0]["reward"]["training_reward"] = float("nan")
    with pytest.raises(ValueError, match="not finite"):
        extract_shopping_group_signals(infos)


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_all_profiles_plan_same_sft_and_clean_data_without_loading(name):
    args = parse_args(["--profile", name, "--dry-run"])
    original_import = builtins.__import__
    def cpu_import(module, *args, **kwargs):
        if module.split(".")[0] in {"torch", "transformers", "verl", "vllm", "ray"}:
            raise AssertionError(f"planning tried GPU/model import: {module}")
        return original_import(module, *args, **kwargs)
    with patch("builtins.__import__", side_effect=cpu_import), \
         patch("subprocess.Popen", side_effect=AssertionError("planning must not spawn")):
        command, env, blockers = plan_command(args)
        pipeline = build_plan(profile=name)
    assert Path(env["GRPO_MODEL_PATH"]) == DEFAULT_MODEL
    assert Path(env["GRPO_TRAIN_FILE"]) == DEFAULT_TRAIN_DATA
    assert env["SHOPPING_LENGTH_SHAPING_ENABLE"] == "false"
    assert any("UNRESOLVED" in error for error in blockers)
    assert pipeline["grpo"]["output"] == env["GRPO_OUTPUT_DIR"]
    assert pipeline["evaluation"]["model_variants"][-1] == PROFILE_MODEL_LABELS[name]
    assert Path(pipeline["export"]["checkpoint"]).parent.parent == Path(env["GRPO_OUTPUT_DIR"])
    profile = resolve_profile(name)
    assert set(profile["hydra_overrides"]) <= set(command)
    with pytest.raises(SystemExit, match="execution blocked"):
        build_command(args)


def test_paths_resume_and_smoke_are_isolated(tmp_path):
    target = tmp_path / "中文 模型"
    args = parse_args(["--profile", "reward-dr-grpo", "--model", str(target), "--smoke", "--",
                       "trainer.resume_mode=resume_path", "trainer.resume_from_path=existing/checkpoint"])
    command, env, _ = plan_command(args)
    assert Path(env["GRPO_MODEL_PATH"]) == target
    assert "outputs/smoke/grpo-reward-dr-grpo" in Path(env["GRPO_OUTPUT_DIR"]).as_posix()
    assert "trainer.resume_from_path=existing/checkpoint" in command
    assert "trainer.total_training_steps=2" in command
    with patch.dict("os.environ", {"SHOPPING_TRAINING_REWARD_PROFILE": "bad", "SHOPPING_LENGTH_SHAPING_ENABLE": "true"}):
        _, env, _ = plan_command(parse_args(["--profile", "baseline"]))
    assert env["SHOPPING_TRAINING_REWARD_PROFILE"] == "terminal_v3"
    assert env["SHOPPING_LENGTH_SHAPING_ENABLE"] == "false"


@pytest.mark.parametrize("override", ["algorithm.adv_estimator=ppo", "+actor_rollout_ref.actor.loss_scale_factor=10",
    "actor_rollout_ref.actor={loss_scale_factor:10}", "data.train_files=data/grpo/train.parquet",
    "data.max_response_length=100", "shopping_trace.enable=true"])
def test_profile_conflicting_overrides_rejected(override):
    with pytest.raises(SystemExit, match="controlled"):
        plan_command(parse_args(["--profile", "dr-grpo", "--", override]))


def test_existing_experiment_registry_dispatches_new_profiles():
    registry = load_registry(ROOT / "configs/experiments.json")
    for name, profile in (("grpo_baseline", "baseline"), ("grpo_success_efficiency", "reward"),
                          ("grpo_dr_normalization", "dr-grpo"), ("grpo_success_efficiency_dr", "reward-dr-grpo")):
        command, _, _ = build_experiment(resolve_experiment(registry, name))
        args = parse_args(command[2:])
        _, env, _ = plan_command(args)
        assert env["SHOPPING_GRPO_PROFILE"] == profile


def test_invalid_output_file_is_a_blocker_and_other_overrides_are_preserved(tmp_path):
    output = tmp_path / "existing-file"
    output.write_text("retain this file", encoding="utf-8")
    command, _, blockers = plan_command(parse_args(["--smoke", "--output", str(output), "--",
                                                   "trainer.resume_from_path=None"]))
    assert "trainer.resume_from_path=None" in command
    assert any("output must be new or empty" in error for error in blockers)
    assert output.read_text(encoding="utf-8") == "retain this file"


@pytest.mark.parametrize("name", ["grpo_trace", "grpo_length_penalty_20"])
def test_old_arms_fail_explicitly_instead_of_silently_overriding_profile(name):
    with patch.object(sys, "argv", ["run_experiment.py", name, "--dry-run"]), \
            pytest.raises(SystemExit, match="outside the controlled"):
        experiment_main()


def test_composed_config_and_agent_guard():
    profile = resolve_profile("reward-dr-grpo")
    config = {"algorithm": {"adv_estimator": "grpo", "norm_adv_by_std_in_grpo": False},
              "actor_rollout_ref": {"actor": {"loss_agg_mode": profile["loss_agg_mode"], "loss_scale_factor": 20480}},
              "shopping_trace": {"enable": False}, "data": {"max_response_length": 20480},
              "ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": profile["environment"]}}}}
    validate_profile_config(config, "reward-dr-grpo")
    config["actor_rollout_ref"]["actor"]["loss_scale_factor"] = None
    with pytest.raises(ValueError, match="differs"):
        validate_profile_config(config, "reward-dr-grpo")
    agent = {"name": "shopping_tool_agent", "training_reward_profile": "success_efficiency_v1",
             "efficiency_soft_threshold": "20", "efficiency_penalty_per_attempt": "0.01", "efficiency_max_penalty": ".1",
             "reward_mode": "constraint_aware", "reward_length_shaping_enable": "false"}
    validate_agent_profile([agent], "reward-dr-grpo")
    agent["reward_length_shaping_enable"] = "true"
    with pytest.raises(ValueError, match="differs"):
        validate_agent_profile([agent], "reward-dr-grpo")


def test_real_verl_loss_normalizer_and_mask_cpu():
    torch = pytest.importorskip("torch", reason="real PyTorch numerical verification NOT_RUN")
    pytest.importorskip("verl", reason="pinned veRL numerical verification NOT_RUN")
    from importlib.metadata import version
    assert version("verl") == "0.8.0"
    from verl.trainer.ppo.core_algos import agg_loss
    loss = torch.tensor([[1., 1., 9., 9.], [2., 2., 2., 2.]], requires_grad=True)
    mask = torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 1.]])
    fixed = agg_loss(loss, mask, "seq-mean-token-sum-norm", loss_scale_factor=4)
    token = agg_loss(loss, mask, "token-mean")
    assert fixed.item() == pytest.approx(1.25)
    assert token.item() == pytest.approx(10 / 6)
    fixed.backward()
    assert torch.equal(loss.grad[0, 2:], torch.zeros(2))
    assert loss.grad[1, 0].item() == pytest.approx(1 / 8)


def test_real_hydra_composition_of_all_profiles_when_installed():
    pytest.importorskip("hydra", reason="real Hydra composition NOT_RUN: missing dependency")
    pytest.importorskip("verl", reason="pinned veRL config composition NOT_RUN")
    from omegaconf import OmegaConf
    from scripts.check_grpo_runtime import compose_runtime_config
    for name in PROFILE_NAMES:
        command, environment, _ = plan_command(parse_args(["--profile", name]))
        with patch.dict("os.environ", environment):
            config = compose_runtime_config(command[5:])
            resolved = OmegaConf.to_container(config, resolve=True)
            validate_profile_config(resolved, name)
            agent = OmegaConf.to_container(OmegaConf.load(ROOT / "configs/agent_loop.yaml"), resolve=True)
            validate_agent_profile(agent, name)


def test_synthetic_profiles_flow_does_not_claim_model_improvement():
    result = subprocess.run([sys.executable, str(ROOT / "scripts/audit_grpo_profiles.py")],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    directory = Path(info["fixture_run"])
    assert directory.is_relative_to(ROOT / "outputs/fixtures")
    assert info["training_effect"] == "NOT_RUN"
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert record["synthetic"] is True and record["status"] == "SUCCEEDED"
    checks = json.loads((directory / "arms/profile_checks.json").read_text(encoding="utf-8"))
    assert checks["gpu_validation"] == "NOT_RUN"
    assert checks["profiles"]["baseline"]["kept_indices"] == []
    assert checks["profiles"]["reward"]["kept_indices"] == [0, 1, 2, 3]
    summary = json.loads((directory / "aggregate/summary.json").read_text(encoding="utf-8"))
    assert summary["expected_tasks"] == 6 and summary["judge_panel"] is None
    assert len(summary["models"]) == 4 and len(summary["pairwise"]) == 6
    assert all(model["strict_successes"] == 2 for model in summary["models"].values())
    assert all(model["purchase_successes"] == 3 for model in summary["models"].values())
    assert all(pair["denominator"] == 6 and pair["success_rate_delta"] == 0 for pair in summary["pairwise"].values())


def test_multi_arm_pair_direction_is_stable_and_keeps_missing_denominator(tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"task_id": 1}\n{"task_id": 2}\n', encoding="utf-8")
    base = tmp_path / "base.jsonl"
    reward = tmp_path / "reward.jsonl"
    base.write_text(json.dumps(fixture_trajectory(1, "wrong_purchase")) + "\n", encoding="utf-8")
    reward.write_text(json.dumps(fixture_trajectory(1, "gold_purchase")) + "\n", encoding="utf-8")
    summary, _ = aggregate(tasks, {"sft_grpo_reward": reward, "base": base}, synthetic=True)
    assert list(summary["pairwise"]) == ["base_to_sft_grpo_reward"]
    comparison = summary["pairwise"]["base_to_sft_grpo_reward"]
    assert comparison["denominator"] == 2 and comparison["both_present"] == 1
    assert comparison["success_rate_delta"] == .5
    assert summary["models"]["sft_grpo_reward"]["missing_tasks"] == [2]

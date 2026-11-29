#!/usr/bin/env python3
"""在加载模型前拒绝污染或版本不匹配的 GRPO 环境。"""

from __future__ import annotations

import json
import math
import os
import sys
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path


EXPECTED_VERSIONS = {
    "verl": "0.8.0",
    "vllm": "0.25.1",
    "torch": "2.11.0",
    "transformers": "5.15.0.dev0",
    "ray": "2.56.1",
    "tensordict": "0.10.0",
    "numpy": "2.2.6",
    "swanlab": "0.9.1",
}
EXPECTED_TRANSFORMERS_REVISION = "7ea2320c76117e6742364808a666ef6f2fb40a67"
PATCH_MARKER = "SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V6"
MAX_SAFE_RESPONSE_LENGTH = 20480
MAX_SAFE_SEQUENCE_LENGTH = 24576
CURRENT_RUNTIME_FILES = {
    "observation.py": "environments/ShopSimulator/shop_env/web_agent_site/engine/observation.py",
    "pack_api.py": "environments/ShopSimulator/shop_env/shop_env/pack_api.py",
    "reward.py": "environments/ShopSimulator/shop_env/web_agent_site/engine/reward.py",
    "slot_lease_pool.py": "environments/ShopSimulator/shop_env/shop_env/slot_lease_pool.py",
    "web_agent_text_env.py": "environments/ShopSimulator/shop_env/web_agent_site/envs/web_agent_text_env.py",
}


def dependency_metadata_report(*, distribution_provider=None, version_provider=None, expected_versions=None):
    """Read installed METADATA only; never import engines or initialize CUDA."""
    from packaging.markers import default_environment
    from packaging.requirements import InvalidRequirement, Requirement

    distribution_provider = distribution_provider or distribution
    version_provider = version_provider or version
    expected_versions = expected_versions or EXPECTED_VERSIONS
    owners = ("verl", "vllm", "opencv-python-headless")
    environment = default_environment()
    environment["extra"] = ""
    installed = {}
    missing = []
    pin_mismatches = []
    violations = []
    metadata = {}
    for name in dict.fromkeys((*expected_versions, *owners)):
        try:
            installed[name] = version_provider(name)
        except PackageNotFoundError:
            missing.append(name)
    for name, expected in expected_versions.items():
        actual = installed.get(name)
        if actual is not None and actual.split("+", 1)[0] != expected:
            pin_mismatches.append({"package": name, "expected": expected, "installed": actual})
    for owner in owners:
        if owner not in installed:
            continue
        declared = list(distribution_provider(owner).requires or [])
        metadata[owner] = declared
        for text in declared:
            try:
                requirement = Requirement(text)
            except InvalidRequirement as exc:
                violations.append({"owner": owner, "requirement": text, "error": str(exc)})
                continue
            if requirement.marker and not requirement.marker.evaluate(environment):
                continue
            try:
                actual = version_provider(requirement.name)
            except PackageNotFoundError:
                violations.append({"owner": owner, "requirement": text, "installed": None})
                continue
            if requirement.specifier and not requirement.specifier.contains(actual, prereleases=True):
                violations.append({"owner": owner, "requirement": text, "installed": actual})
    status = "BLOCKED_DEPENDENCIES" if missing or violations else (
        "BLOCKED_VERSION_POLICY" if pin_mismatches else "METADATA_CHECKED"
    )
    return {"status": status, "python": sys.version.split()[0], "installed": installed,
            "missing": missing, "pin_mismatches": pin_mismatches, "violations": violations,
            "declared_requirements": metadata, "metadata_scope": list(owners),
            "scope_note": "Focused metadata check; run uv pip check for the whole environment. Overrides do not prove runtime compatibility.",
            "gpu_model_training": "NOT_RUN"}


def validate_reward_runtime_files(manifest, root):
    if manifest.get("lease_contract") != "explicit-client-release-v1":
        raise SystemExit(
            "Environment v2.1 manifest must select explicit-client-release-v1"
        )
    expected = manifest.get("runtime_files_sha256")
    if not isinstance(expected, dict) or set(expected) != set(CURRENT_RUNTIME_FILES):
        raise SystemExit(
            "Environment v2.1 manifest runtime_files_sha256 is missing or incomplete"
        )
    from shopping_grpo.environment.manifest import sha256_file

    mismatches = {}
    for name, relative_path in CURRENT_RUNTIME_FILES.items():
        actual = sha256_file(Path(root) / relative_path)
        if actual != expected[name]:
            mismatches[name] = {"expected": expected[name], "actual": actual}
    if mismatches:
        raise SystemExit(
            "Environment v2.1 runtime file hash mismatch: "
            + json.dumps(mismatches, sort_keys=True)
        )


def validate_environment_contract():
    required_version = os.environ.get(
        "SHOPPING_ENVIRONMENT_VERSION",
        "shopsimulator-environment-v2.1",
    )
    if required_version != "shopsimulator-environment-v2.1":
        raise SystemExit(
            "this repository supports only shopsimulator-environment-v2.1"
        )
    manifest_path = os.environ.get("SHOPPING_ENV_MANIFEST")
    if not manifest_path or not Path(manifest_path).is_file():
        raise SystemExit(
            f"{required_version} requires SHOPPING_ENV_MANIFEST pointing to a frozen manifest"
        )
    try:
        from shopping_grpo.environment.manifest import validate_manifest

        manifest = validate_manifest(
            json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        )
    except (ImportError, OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid {required_version} manifest: {exc}") from exc
    actual_environment_version = manifest.get(
        "environment_version",
        "shopsimulator-environment-v2.1",
    )
    if actual_environment_version != required_version:
        raise SystemExit(
            "environment manifest version mismatch: "
            f"expected {required_version}, got {actual_environment_version}"
        )
    tools_path = Path(
        os.environ.get(
            "SHOPPING_TOOL_CONFIG",
            Path(__file__).resolve().parents[1]
            / "configs/tools.json",
        )
    )
    tools = json.loads(tools_path.read_text(encoding="utf-8")).get("tools", [])
    tool_names = {
        item.get("tool_schema", {}).get("function", {}).get("name")
        for item in tools
    }
    if "finish_without_purchase" not in tool_names:
        raise SystemExit("Environment v2 tool config is missing finish_without_purchase")
    if int(manifest["max_steps"]) != 35:
        raise SystemExit("Environment v2 GRPO contract requires max_steps=35")
    validate_reward_runtime_files(
        manifest,
        Path(__file__).resolve().parents[1],
    )
    print(
        f"{required_version} manifest preflight passed: "
        + json.dumps(
            {
                "manifest": str(Path(manifest_path).resolve()),
                "shopsimulator_commit": manifest["shopsimulator_commit"],
                "observation_version": manifest["observation_version"],
                "reward_version": manifest["reward"]["version"],
                "search_version": manifest["search"]["version"],
                "lease_contract": manifest.get("lease_contract"),
                "runtime_file_count": len(manifest.get("runtime_files_sha256") or {}),
            },
            sort_keys=True,
        )
    )


def compose_runtime_config(overrides):
    try:
        from check_grpo_config import compose_training_config
    except ImportError:
        from scripts.check_grpo_config import compose_training_config
    return compose_training_config(overrides)


def validate_recovery_protocol(config):
    registry = os.environ.get("SHOPPING_TASK_REGISTRY")
    if not registry:
        return
    from shopping_grpo.environment.approved_tasks import digest
    from shopping_grpo.training.grpo.data_contract import validate_data
    from omegaconf import OmegaConf
    root = Path(__file__).resolve().parents[1]
    if digest(registry) != os.environ.get("SHOPPING_TASK_REGISTRY_SHA256"):
        raise SystemExit("recovery registry differs from planned hash")
    manifest = validate_data(config.data.train_files, root, registry)
    if Path(config.actor_rollout_ref.rollout.multi_turn.tool_config_path).resolve() != Path(registry).parent / manifest["tool_config_file"]:
        raise SystemExit("recovery tool schema differs from the SFT-aligned data contract")
    if Path(config.data.val_files).resolve() != Path(registry).parent / manifest["validation_file"]:
        raise SystemExit("recovery validation file differs")
    entries = OmegaConf.to_container(OmegaConf.load(config.actor_rollout_ref.rollout.agent.agent_loop_config_path), resolve=True)
    agent = next(e for e in entries if e["name"] == "shopping_tool_agent")
    if (agent.get("observation_format") != "json" or agent.get("expected_registry_sha256") != digest(registry)
            or int(agent["context_window_tokens"]) != int(config.actor_rollout_ref.rollout.max_model_len)
            or int(agent["max_steps"]) != int(os.environ.get("SHOPPING_GRPO_MAX_STEPS", "35"))
            or agent.get("context_compaction_enable") is not False):
        raise SystemExit("recovery observation, registry or context protocol mismatch")
    if int(config.actor_rollout_ref.rollout.multi_turn.max_tool_response_length) < 65536:
        raise SystemExit("raw JSON observation may be truncated")
    print("approved recovery data/JSON/reward protocol preflight passed")


def reviewed_runtime_evidence():
    """One narrowly frozen exception; every other dependency violation still blocks."""
    path = os.environ.get("SHOPPING_RUNTIME_EVIDENCE")
    if not path:
        return None
    from shopping_grpo.environment.approved_tasks import digest
    if digest(path) != os.environ.get("SHOPPING_RUNTIME_EVIDENCE_SHA256"):
        raise SystemExit("reviewed runtime evidence checksum mismatch")
    evidence = json.loads(Path(path).read_text(encoding="utf-8"))
    if (evidence.get("schema") != "reviewed-runtime-exception-v1"
            or evidence.get("override_versions") != {"numpy": "1.26.4", "opencv-python-headless": "4.10.0.84"}
            or evidence.get("allowed_conflict") != {"owner": "vllm", "requirement": "opencv-python-headless>=4.13.0", "installed": "4.10.0.84"}
            or evidence.get("grpo_validation") != "NOT_RUN"):
        raise SystemExit("unreviewed runtime exception")
    root = Path(__file__).resolve().parents[1]
    for relative, expected in evidence["protected_config"].items():
        if relative not in {"pyproject.toml", "uv.lock"} or digest(root / relative) != expected:
            raise SystemExit("server dependency configuration differs from reviewed evidence")
    if set(evidence["protected_config"]) != {"pyproject.toml", "uv.lock"}:
        raise SystemExit("incomplete protected dependency configuration")
    return evidence


def validate_dependency_report(report, evidence=None):
    if evidence is None:
        if report["status"] != "METADATA_CHECKED":
            raise SystemExit("GRPO dependency metadata preflight blocked: " + json.dumps(report, ensure_ascii=False))
        return
    if (report["missing"] or report["pin_mismatches"]
            or any(item != evidence["allowed_conflict"] for item in report["violations"])):
        raise SystemExit("runtime evidence does not cover current dependency violations: " + json.dumps(report))
    print(json.dumps({"status": "SCOPED_RUNTIME_EXCEPTION", "declared_conflicts": report["violations"],
                      "grpo_validation": "NOT_RUN", "source": evidence["source"]}))


def validate_transformers_revision():
    """The Qwen3.5 runtime uses one pinned upstream Transformers revision."""
    dist = distribution("transformers")
    direct_url = Path(dist.locate_file("transformers-5.15.0.dev0.dist-info/direct_url.json"))
    if not direct_url.is_file():
        raise SystemExit(
            "cannot verify pinned Transformers revision: direct_url.json is missing"
        )
    try:
        metadata = json.loads(direct_url.read_text(encoding="utf-8"))
        revision = metadata["vcs_info"]["commit_id"]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid Transformers direct_url.json: {exc}") from exc
    if revision != EXPECTED_TRANSFORMERS_REVISION:
        raise SystemExit(
            "incompatible Transformers revision: expected "
            f"{EXPECTED_TRANSFORMERS_REVISION}, got {revision}"
        )
    print(f"pinned Transformers revision preflight passed: {revision}")


def validate_dynamic_sampling(config, verl_source: Path, installed):
    dynamic_config = config.get("shopping_dynamic_sampling", {})
    if not bool(dynamic_config.get("enable", False)):
        return

    if installed.get("verl") != "0.8.0":
        raise SystemExit(
            f"shopping dynamic sampling requires verl==0.8.0, got {installed.get('verl')}"
        )
    ray_trainer = verl_source.parent / "trainer" / "ppo" / "ray_trainer.py"
    if not ray_trainer.is_file():
        raise SystemExit(f"cannot locate installed RayPPOTrainer source: {ray_trainer}")
    if PATCH_MARKER not in ray_trainer.read_text(encoding="utf-8"):
        raise SystemExit(
            "shopping dynamic sampling is enabled but the pinned veRL patch marker is missing; "
            "run scripts/apply_verl_dynamic_sampling_patch.py first"
        )

    try:
        from shopping_grpo.training.grpo.dynamic_sampling import (
            extract_shopping_group_signals,
            select_reward_varying_groups,
        )
    except ImportError as exc:
        raise SystemExit(f"shopping dynamic sampling helper is unavailable: {exc}") from exc
    utility, success, invalid, reasons = extract_shopping_group_signals(
        [
            {
                "infrastructure_invalid": False,
                "reward": {
                    "terminal_utility": reward,
                    "purchase_success": reward > 0,
                    "sampling_invalid": False,
                },
            }
            for reward in (0.0, 1.0, 0.0, 0.0)
        ]
    )
    indices, _ = select_reward_varying_groups(
        ["preflight"] * 4,
        [0.0, 1.0, 0.0, 0.0],
        terminal_utilities=utility,
        purchase_success=success,
        sampling_invalid=invalid,
        sampling_invalid_reasons=reasons,
    )
    if indices != [0, 1, 2, 3]:
        raise SystemExit("shopping dynamic sampling helper failed its import-time sanity check")

    if dynamic_config.get("metric") != "seq_reward":
        raise SystemExit("shopping_dynamic_sampling.metric must be seq_reward")
    if int(dynamic_config.get("max_num_gen_batches", 0)) <= 0:
        raise SystemExit("shopping_dynamic_sampling.max_num_gen_batches must be positive")
    if int(dynamic_config.get("max_consecutive_skipped_updates", 0)) <= 0:
        raise SystemExit(
            "shopping_dynamic_sampling.max_consecutive_skipped_updates must be positive"
        )
    reward_tolerance = float(dynamic_config.get("reward_tolerance", -1))
    if reward_tolerance < 0 or not math.isfinite(reward_tolerance):
        raise SystemExit("shopping_dynamic_sampling.reward_tolerance must be finite and non-negative")
    if not bool(config.algorithm.rollout_correction.get("bypass_mode", False)):
        raise SystemExit("shopping dynamic sampling requires rollout_correction.bypass_mode=true")
    if not bool(config.actor_rollout_ref.rollout.get("calculate_log_probs", False)):
        raise SystemExit("shopping dynamic sampling requires rollout.calculate_log_probs=true")

    print(
        "shopping dynamic sampling preflight passed: "
        + json.dumps(
            {
                "enable": True,
                "metric": str(dynamic_config.metric),
                "max_num_gen_batches": int(dynamic_config.max_num_gen_batches),
                "max_consecutive_skipped_updates": int(
                    dynamic_config.max_consecutive_skipped_updates
                ),
                "reward_tolerance": reward_tolerance,
                "ray_trainer": str(ray_trainer),
                "marker": PATCH_MARKER,
            },
            sort_keys=True,
        )
    )


def validate_trace(config):
    """Fail before model loading when the optional TRACE arm is inconsistent."""
    trace = config.get("shopping_trace", {})
    if not bool(trace.get("enable", False)):
        return
    if str(config["algorithm"]["adv_estimator"]).lower() != "grpo":
        raise SystemExit("shopping TRACE only supports GRPO")
    model = config["actor_rollout_ref"]["model"]
    lora_rank = int(model.get("lora", {}).get("rank", 0) or model.get("lora_rank", 0))
    if lora_rank <= 0:
        raise SystemExit("shopping TRACE requires LoRA to expose a frozen base reference")
    if int(config["trainer"]["n_gpus_per_node"]) != 1 or int(config["trainer"]["nnodes"]) != 1:
        raise SystemExit("shopping TRACE currently supports the repository's single-GPU recipe")
    values = {
        "epsilon": float(trace.get("epsilon", 0)),
        "discount": float(trace.get("discount", -1)),
        "terminal_weight": float(trace.get("terminal_weight", -1)),
        "outcome_weight": float(trace.get("outcome_weight", -1)),
        "turn_weight": float(trace.get("turn_weight", -1)),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise SystemExit("shopping TRACE hyperparameters must be finite")
    if values["epsilon"] <= 0 or int(trace.get("horizon", 0)) <= 0:
        raise SystemExit("shopping TRACE epsilon and horizon must be positive")
    if not 0 <= values["discount"] <= 1:
        raise SystemExit("shopping TRACE discount must be in [0, 1]")
    if min(values["terminal_weight"], values["outcome_weight"], values["turn_weight"]) < 0:
        raise SystemExit("shopping TRACE weights must be non-negative")
    if int(trace.get("max_sequence_length", 0)) != MAX_SAFE_SEQUENCE_LENGTH:
        raise SystemExit(
            f"shopping TRACE max_sequence_length must equal {MAX_SAFE_SEQUENCE_LENGTH}"
        )


def validate_swanlab_tracking(config):
    """Validate SwanLab only when the user explicitly enables it."""
    logger_backends = list(config.trainer.get("logger", []))
    if "swanlab" not in logger_backends:
        return
    forbidden = {"wandb", "tracking", "vemlp_wandb"} & set(logger_backends)
    if forbidden:
        raise SystemExit(
            "Reward v3 GRPO forbids W&B logger backends: "
            + ", ".join(sorted(forbidden))
        )
    if os.environ.get("SWANLAB_MODE") != "online":
        raise SystemExit("Reward v3 GRPO requires SWANLAB_MODE=online")
    if not os.environ.get("SWANLAB_API_KEY"):
        raise SystemExit(
            "Reward v3 GRPO requires SWANLAB_API_KEY in the launching environment"
        )
    log_dir = os.environ.get("SWANLAB_LOG_DIR")
    if not log_dir:
        raise SystemExit("Reward v3 GRPO requires SWANLAB_LOG_DIR")
    resolved_log_dir = Path(log_dir).resolve()
    if str(config.trainer.get("project_name")) != "shopping-grpo":
        raise SystemExit("Reward v3 GRPO SwanLab project must be shopping-grpo")
    print(
        "SwanLab online preflight passed: "
        + json.dumps(
            {
                "api_key": "present",
                "logger": logger_backends,
                "log_dir": str(resolved_log_dir),
                "mode": "online",
                "project": str(config.trainer.project_name),
                "run_name": str(config.trainer.experiment_name),
            },
            sort_keys=True,
        )
    )


def ppo_gradient_accumulation_steps(mini_batch_size: int, micro_batch_size: int) -> int:
    mini = int(mini_batch_size)
    micro = int(micro_batch_size)
    if mini <= 0 or micro <= 0:
        raise ValueError("PPO mini and micro batch sizes must be positive")
    if mini % micro:
        raise ValueError("PPO mini batch size must be divisible by micro batch size")
    return mini // micro


def validate_non_thinking(config):
    if config.get("data", {}).get("apply_chat_template_kwargs", {}).get("enable_thinking") is not False:
        raise SystemExit("current shopping protocol requires explicit enable_thinking=false")


def validate_training_memory_budget(config):
    prompt_length = int(config.data.max_prompt_length)
    response_length = int(config.data.max_response_length)
    total_length = prompt_length + response_length
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    reference = config.actor_rollout_ref.ref

    if response_length > MAX_SAFE_RESPONSE_LENGTH:
        raise SystemExit(
            "unsafe GRPO response budget: "
            f"max_response_length={response_length} exceeds {MAX_SAFE_RESPONSE_LENGTH}"
        )
    if total_length > MAX_SAFE_SEQUENCE_LENGTH:
        raise SystemExit(
            "unsafe GRPO sequence budget: "
            f"max_prompt_length + max_response_length = {total_length}, "
            f"limit is {MAX_SAFE_SEQUENCE_LENGTH}"
        )
    for name, value in (
        ("rollout.max_model_len", int(rollout.max_model_len)),
        ("rollout.max_num_batched_tokens", int(rollout.max_num_batched_tokens)),
        (
            "rollout.log_prob_max_token_len_per_gpu",
            int(rollout.log_prob_max_token_len_per_gpu),
        ),
        ("actor.ppo_max_token_len_per_gpu", int(actor.ppo_max_token_len_per_gpu)),
        ("ref.log_prob_max_token_len_per_gpu", int(reference.log_prob_max_token_len_per_gpu)),
    ):
        if value != total_length:
            raise SystemExit(
                f"unsafe or inconsistent GRPO memory budget: {name} must equal "
                f"{total_length}, got {value}"
            )
    if bool(actor.use_dynamic_bsz):
        raise SystemExit(
            "actor.use_dynamic_bsz must be false so configured PPO micro batches are enforced"
        )
    actor_micro_batch_size = int(actor.ppo_micro_batch_size_per_gpu)
    actor_mini_batch_size = int(actor.ppo_mini_batch_size)
    try:
        gradient_accumulation_steps = ppo_gradient_accumulation_steps(
            actor_mini_batch_size,
            actor_micro_batch_size,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if bool(rollout.log_prob_use_dynamic_bsz):
        raise SystemExit(
            "rollout.log_prob_use_dynamic_bsz must be false so "
            "log_prob_micro_batch_size_per_gpu=1 is enforced"
        )
    if int(rollout.log_prob_micro_batch_size_per_gpu) != 1:
        raise SystemExit("rollout.log_prob_micro_batch_size_per_gpu must equal 1")
    if bool(reference.log_prob_use_dynamic_bsz):
        raise SystemExit(
            "ref.log_prob_use_dynamic_bsz must be false so "
            "log_prob_micro_batch_size_per_gpu=1 is enforced"
        )
    if int(reference.log_prob_micro_batch_size_per_gpu) != 1:
        raise SystemExit("ref.log_prob_micro_batch_size_per_gpu must equal 1")

    print(
        "GRPO training memory budget preflight passed: "
        + json.dumps(
            {
                "max_prompt_length": prompt_length,
                "max_response_length": response_length,
                "max_sequence_length": total_length,
                "actor_mini_batch_size": actor_mini_batch_size,
                "actor_micro_batch_size_per_gpu": actor_micro_batch_size,
                "actor_gradient_accumulation_steps": gradient_accumulation_steps,
                "actor_dynamic_batch": False,
                "rollout_log_prob_micro_batch_size_per_gpu": 1,
                "rollout_log_prob_dynamic_batch": False,
                "reference_micro_batch_size_per_gpu": 1,
                "reference_dynamic_batch": False,
            },
            sort_keys=True,
        )
    )


def main():
    if "--dependency-report" in sys.argv[1:] or sys.argv[1:] in (["--help"], ["-h"]):
        import argparse

        parser = argparse.ArgumentParser(description=__doc__, epilog="Otherwise pass Hydra overrides for the full runtime preflight.")
        parser.add_argument("--dependency-report", action="store_true", help="report installed requirements and pin mismatches without importing engines")
        parser.parse_args()
        report = dependency_metadata_report()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["status"] != "METADATA_CHECKED":
            raise SystemExit(2)
        return
    evidence = reviewed_runtime_evidence()
    expected_versions = dict(EXPECTED_VERSIONS)
    if evidence:
        expected_versions.update(evidence["override_versions"])
    report = dependency_metadata_report(expected_versions=expected_versions) if evidence else dependency_metadata_report()
    validate_dependency_report(report, evidence)
    config = compose_runtime_config(sys.argv[1:])
    validate_non_thinking(config)
    validate_recovery_protocol(config)
    from shopping_grpo.training.grpo.profiles import validate_agent_profile, validate_profile_config, validate_profile_environment
    from omegaconf import OmegaConf

    profile = os.environ.get("SHOPPING_GRPO_PROFILE", "baseline")
    validate_profile_config(config, profile)
    validate_profile_environment(os.environ, profile)
    agent_path = config.actor_rollout_ref.rollout.agent.agent_loop_config_path
    validate_agent_profile(OmegaConf.to_container(OmegaConf.load(agent_path), resolve=True), profile)
    for actual, variable in ((config.data.train_files, "GRPO_TRAIN_FILE"),
                             (config.data.val_files, "GRPO_VAL_FILE"),
                             (config.actor_rollout_ref.model.path, "GRPO_MODEL_PATH"),
                             (config.trainer.default_local_dir, "GRPO_OUTPUT_DIR")):
        if str(actual) != os.environ.get(variable):
            raise SystemExit(f"resolved config differs from planned {variable}")
    validate_environment_contract()
    required_paths = {
        "GRPO_TRAIN_FILE": os.environ.get("GRPO_TRAIN_FILE"),
        "GRPO_VAL_FILE": os.environ.get("GRPO_VAL_FILE"),
    }
    missing = [name for name, value in required_paths.items() if not value or not Path(value).is_file()]
    if missing:
        raise SystemExit("missing GRPO parquet file(s): " + ", ".join(missing))
    validate_training_memory_budget(config)
    validate_trace(config)

    if sys.version_info[:2] != (3, 12):
        raise SystemExit(f"incompatible Python: expected 3.12, got {sys.version.split()[0]}")

    installed = {}
    for package, expected in expected_versions.items():
        try:
            installed[package] = version(package)
        except PackageNotFoundError as exc:
            raise SystemExit(f"missing GRPO dependency: {package}=={expected}") from exc
        if installed[package].split("+", 1)[0] != expected:
            raise SystemExit(
                f"incompatible GRPO dependency: expected {package}=={expected}, got {installed[package]}"
            )
    validate_transformers_revision()

    try:
        import torch
        import verl
        from verl.experimental.agent_loop.tool_parser import ToolParser
        from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
        from shopping_grpo.training.grpo.adapter.agent_loop import ShoppingToolAgentLoop
        from shopping_grpo.training.grpo.adapter.tools import ShopSimulatorTool
        from shopping_grpo.training.grpo.compat import install_torch_padding_fallback
        from verl.tools.base_tool import BaseTool
        from verl.utils.tracking import Tracking
    except ImportError as exc:
        raise SystemExit(
            "incompatible veRL 0.8 install: required AgentLoop/Tool APIs are unavailable; "
            f"original error: {exc}"
        ) from exc

    verl_source = Path(verl.__file__).resolve()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in the GRPO environment")
    if (
        not issubclass(ShoppingToolAgentLoop, ToolAgentLoop)
        or not issubclass(ShopSimulatorTool, BaseTool)
        or AgentState.TERMINATED.value != "terminated"
        or not hasattr(ToolAgentLoop, "_handle_processing_tools_state")
    ):
        raise SystemExit("incompatible veRL ToolAgentLoop lifecycle API")
    if "qwen3_coder" not in ToolParser._registry:
        raise SystemExit("veRL 0.8 built-in qwen3_coder parser is unavailable")
    if "swanlab" not in Tracking.supported_backend:
        raise SystemExit("veRL 0.8 SwanLab tracking backend is unavailable")
    validate_dynamic_sampling(config, verl_source, installed)
    validate_swanlab_tracking(config)
    install_torch_padding_fallback()
    print(
        "GRPO runtime preflight passed: "
        + ", ".join(f"{name}={value}" for name, value in installed.items())
        + f", source={verl_source}"
    )


if __name__ == "__main__":
    main()

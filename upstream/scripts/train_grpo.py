#!/usr/bin/env python3
"""Run the repository's single supported Shopping Agent GRPO recipe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    from scripts.run_control import RunRecord, sha256
except ModuleNotFoundError:
    from run_control import RunRecord, sha256

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/grpo.yaml"
DEFAULT_AGENT_CONFIG = ROOT / "configs/agent_loop.yaml"
DEFAULT_TOOL_CONFIG = ROOT / "configs/tools.json"
DEFAULT_MANIFEST = ROOT / "data/environment.json"
DEFAULT_MODEL = ROOT / "outputs/models/sft-curriculum/stage-c/merged"
DEFAULT_TRAIN_DATA = ROOT / "outputs/derived/grpo-no-sft-dev/train.parquet"
DEFAULT_VAL_DATA = ROOT / "data/grpo/validation.parquet"
DEFAULT_RECOVERY_CONFIG = ROOT / "configs/grpo_recovery.yaml"
DEFAULT_RECOVERY_SMOKE = ROOT / "configs/grpo_recovery_smoke.yaml"
DEFAULT_RECOVERY_AGENT = ROOT / "configs/agent_loop_recovery.yaml"
sys.path.insert(0, str(ROOT / "src"))
from shopping_grpo.training.grpo.profiles import PROFILE_CONFIG, PROFILE_NAMES, resolve_profile


def _model_has_weights(path: Path) -> bool:
    if (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file():
        return True
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = path / name
        if index.is_file():
            try:
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                return False
            return bool(shards) and all((path / shard).is_file() for shard in shards)
    return False


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="baseline",
                        help="controlled reward/normalization ablation")
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--val-data", type=Path, default=DEFAULT_VAL_DATA)
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    parser.add_argument("--output", type=Path, default=Path("outputs/models/grpo"))
    parser.add_argument(
        "--logger",
        choices=("console", "swanlab"),
        default="console",
    )
    parser.add_argument("--experiment-name", default="shopping-agent-grpo")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--task-registry", type=Path)
    parser.add_argument("--agent-config", type=Path, default=DEFAULT_AGENT_CONFIG)
    parser.add_argument("--tool-config", type=Path, default=DEFAULT_TOOL_CONFIG)
    parser.add_argument("--environment-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--runtime-evidence", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-config", action="store_true", help="compose real veRL/Hydra config if installed")
    parser.add_argument("--smoke", action="store_true", help="bounded GRPO smoke config; never a formal result")
    parser.add_argument("--model-revision", help="pinned base-model commit underlying the SFT merge")
    parser.add_argument("--timeout-seconds", type=float, help="wall-clock bound for the owned veRL training process")
    parser.add_argument("--required-updates", type=int, help="required native optimizer-update events for this bounded run")
    parser.add_argument(
        "hydra_overrides",
        nargs=argparse.REMAINDER,
        help="additional veRL Hydra overrides after --",
    )
    args = parser.parse_args(argv)
    if args.timeout_seconds is not None and (not __import__("math").isfinite(args.timeout_seconds) or args.timeout_seconds <= 0):
        parser.error("--timeout-seconds must be finite and positive")
    if args.required_updates is not None and args.required_updates < 1:
        parser.error("--required-updates must be positive")
    if args.smoke and args.required_updates not in (None, 2):
        parser.error("smoke requires exactly two effective updates")
    if args.task_registry:
        if args.config == DEFAULT_CONFIG:
            args.config = DEFAULT_RECOVERY_SMOKE if args.smoke else DEFAULT_RECOVERY_CONFIG
        if args.agent_config == DEFAULT_AGENT_CONFIG:
            args.agent_config = DEFAULT_RECOVERY_AGENT
    return args


def _validated_path(path: Path, description: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise SystemExit(f"{description} does not exist: {resolved}")
    return resolved


def _complete_args(args):
    """Keep programmatic pipeline callers on the same defaults as the CLI."""
    for key, default in vars(parse_args([])).items():
        if not hasattr(args, key):
            setattr(args, key, default)
    return args


def _derived_data_errors(path: Path, registry=None) -> list[str]:
    """The supported GRPO train input is the audited SFT-development-clean split."""
    manifest_path = path.parent / "manifest.json"
    if not path.is_file() or not manifest_path.is_file():
        return [f"derived GRPO data/manifest missing: {path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") == "shopping-grpo-approved-mixture-v1":
            if registry is None:
                return ["approved GRPO mixture requires --task-registry"]
            from shopping_grpo.training.grpo.data_contract import validate_data
            validate_data(path, ROOT, registry)
            return []
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        original = json.loads((ROOT / "data/grpo/metadata.json").read_text(encoding="utf-8"))
        sft_hash = hashlib.sha256((ROOT / "data/sft_curriculum/manifest.json").read_bytes()).hexdigest()
    except (OSError, KeyError, ImportError, ValueError, json.JSONDecodeError) as exc:
        return [f"cannot audit derived GRPO data: {exc}"]
    errors = []
    if actual != manifest.get("output_sha256"):
        errors.append("derived GRPO data hash mismatch")
    if manifest.get("source_sha256") != original["train"]["parquet_sha256"]:
        errors.append("derived GRPO parent hash mismatch")
    if manifest.get("sft_manifest_sha256") != sft_hash:
        errors.append("derived GRPO SFT split lineage mismatch")
    if manifest.get("excluded_sft_development_task_ids") != [7682, 14953] or manifest.get("rows") != 998:
        errors.append("derived GRPO split/count mismatch")
    return errors


def execution_blockers(args: argparse.Namespace) -> list[str]:
    args = _complete_args(args)
    blockers = []
    model = args.model.expanduser().resolve()
    if not model.is_dir() or not (model / "config.json").is_file() or not _model_has_weights(model):
        blockers.append(f"merged model config/weights missing: {model}")
    if not (model / "tokenizer_config.json").is_file():
        blockers.append(f"merged tokenizer configuration missing: {model}")
    if not args.model_revision:
        blockers.append("model revision UNRESOLVED; pass --model-revision with the pinned base commit")
    elif not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        blockers.append("model revision must be a pinned 40-hex commit")
    merge_manifest = model / "merge_manifest.json"
    if not merge_manifest.is_file():
        blockers.append(f"SFT merge lineage manifest missing: {merge_manifest}")
    else:
        try:
            lineage = json.loads(merge_manifest.read_text(encoding="utf-8"))["source"]["base_revision"]
            if args.model_revision and lineage != args.model_revision:
                blockers.append("SFT merge base revision differs from --model-revision")
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            blockers.append("SFT merge lineage manifest is invalid")
    blockers.extend(_derived_data_errors(args.train_data.expanduser().resolve(), getattr(args, "task_registry", None)))
    if getattr(args, "task_registry", None):
        try:
            manifest = json.loads((args.train_data.resolve().parent / "manifest.json").read_text(encoding="utf-8"))
            if args.val_data.resolve() != args.train_data.resolve().parent / manifest["validation_file"]:
                blockers.append("GRPO validation input differs from the approved data manifest")
            expected = manifest["model_source"]
            if args.model_revision != expected["base_revision"]:
                blockers.append("approved GRPO model revision differs from the selected SFT source")
            weight = model / "model.safetensors"
            if not weight.is_file() or sha256(weight) != expected["weight_sha256"]:
                blockers.append("approved GRPO start weights differ from the selected all-assistant SFT")
        except (OSError, KeyError, ValueError) as exc:
            blockers.append(f"approved GRPO source metadata unavailable: {exc}")
    if not args.val_data.is_file():
        blockers.append(f"GRPO validation parquet missing: {args.val_data}")
    if not args.config.is_file():
        blockers.append(f"GRPO config missing: {args.config}")
    for name in ("agent_config", "tool_config", "environment_manifest"):
        if not getattr(args, name).is_file():
            blockers.append(f"GRPO {name} missing: {getattr(args, name)}")
    if args.runtime_evidence and not args.runtime_evidence.is_file():
        blockers.append(f"GRPO runtime evidence missing: {args.runtime_evidence}")
    if not sys.platform.startswith("linux"):
        blockers.append("GRPO execution requires the reviewed Linux/CUDA environment")
    output = resolved_output(args)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        blockers.append(f"output must be new or empty: {output}")
    if args.logger == "swanlab" and not os.environ.get("SWANLAB_API_KEY"):
        blockers.append("SwanLab key missing")
    return blockers


def resolved_output(args: argparse.Namespace) -> Path:
    profile = getattr(args, "profile", "baseline")
    if args.output == Path("outputs/models/grpo"):
        suffix = "grpo" if profile == "baseline" else f"grpo-{profile}"
        return ROOT / "outputs" / ("smoke" if args.smoke else "models") / suffix
    return args.output.expanduser().resolve()


def plan_command(args: argparse.Namespace) -> tuple[list[str], dict[str, str], list[str]]:
    """Resolve the command without importing veRL, loading weights or touching CUDA."""
    args = _complete_args(args)
    model = args.model.expanduser().resolve()
    train_data = args.train_data.expanduser().resolve()
    val_data = args.val_data.expanduser().resolve()
    config = args.config.expanduser().resolve()
    output = resolved_output(args)
    profile = resolve_profile(getattr(args, "profile", "baseline"))
    if args.smoke and any("trainer.total_training_steps=" in value for value in args.hydra_overrides):
        raise SystemExit("smoke step count is fixed; do not override trainer.total_training_steps")
    extra = list(args.hydra_overrides)
    if extra[:1] == ["--"]:
        extra = extra[1:]
    protected = {item.split("=", 1)[0] for item in profile["hydra_overrides"]}
    protected.update({"data.train_files", "data.val_files", "actor_rollout_ref.model.path",
                      "trainer.default_local_dir", "data.apply_chat_template_kwargs.enable_thinking"})
    protected.update({"actor_rollout_ref.rollout.agent.agent_loop_config_path",
                      "actor_rollout_ref.rollout.multi_turn.tool_config_path", "hydra.searchpath"})
    if profile["loss_scale_factor"] is not None:
        protected.add("data.max_response_length")
    retained = []
    profile_values = dict(item.split("=", 1) for item in profile["hydra_overrides"])
    for value in extra:
        key = value.split("=", 1)[0].lstrip("+~")
        if key in profile_values and value == f"{key}={profile_values[key]}":
            continue  # Existing experiment launcher may repeat an identical setting.
        if key in protected or any(item.startswith(key + ".") for item in protected):
            raise SystemExit(f"override {key} is controlled by --profile or an explicit CLI path option")
        retained.append(value)
    extra = retained
    if args.smoke:
        extra.extend(("trainer.total_training_steps=2", "trainer.save_freq=1"))
        if args.task_registry is None:
            extra.append("trainer.test_freq=1")
    environment = dict(os.environ)
    environment.update({
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH")))),
        "SHOPPING_GRPO_ROOT": str(ROOT),
        "SHOPPING_ENVIRONMENT_VERSION": "shopsimulator-environment-v2.1",
        "SHOPPING_ENV_MANIFEST": str(args.environment_manifest.resolve()),
        "GRPO_MODEL_PATH": str(model),
        "GRPO_TRAIN_FILE": str(train_data),
        "GRPO_VAL_FILE": str(val_data),
        "GRPO_OUTPUT_DIR": str(output),
        "SHOPPING_GRPO_DIAGNOSTICS_PATH": str(output / "training_diagnostics.jsonl"),
        "SHOPSIM_BASE_URL": str(args.env_url),
        "SHOPPING_AGENT_LOOP_CONFIG": str(args.agent_config.resolve()),
        "SHOPPING_TOOL_CONFIG": str(args.tool_config.resolve()),
        "GRPO_CONFIG_NAME": config.stem,
        "GRPO_CONFIG_DIR": str(config.parent),
    })
    environment.update(profile["environment"])
    if args.task_registry:
        registry = args.task_registry.resolve()
        environment.update(SHOPPING_TASK_REGISTRY=str(registry),
                           SHOPPING_TASK_REGISTRY_SHA256=sha256(registry) if registry.is_file() else "UNRESOLVED",
                           SHOPPING_GRPO_MAX_STEPS="16" if args.smoke else "35")
    if args.runtime_evidence:
        environment["SHOPPING_RUNTIME_EVIDENCE"] = str(args.runtime_evidence.resolve())
        environment["SHOPPING_RUNTIME_EVIDENCE_SHA256"] = sha256(args.runtime_evidence) if args.runtime_evidence.is_file() else "UNRESOLVED"
    if args.logger == "swanlab":
        environment.update({"SWANLAB_MODE": "online", "SWANLAB_LOG_DIR": str(output / "swanlab")})
    logger_override = "trainer.logger=[console,swanlab]" if args.logger == "swanlab" else "trainer.logger=[console]"
    command = [sys.executable, "-m", "verl.trainer.main_ppo", f"--config-path={config.parent}",
               f"--config-name={config.stem}", logger_override,
               "hydra.searchpath=[pkg://verl/trainer/config]",
               f"trainer.experiment_name={args.experiment_name}-{profile['name']}",
               "actor_rollout_ref.rollout.agent.agent_loop_config_path=" + json.dumps(str(args.agent_config.resolve()), ensure_ascii=False),
               "actor_rollout_ref.rollout.multi_turn.tool_config_path=" + json.dumps(str(args.tool_config.resolve()), ensure_ascii=False),
               *profile["hydra_overrides"], *extra]
    blockers = execution_blockers(args)
    return command, environment, blockers


def build_command(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    command, environment, blockers = plan_command(args)
    if blockers:
        raise SystemExit("GRPO execution blocked:\n- " + "\n- ".join(blockers))
    return command, environment


def literal_ray_environment(command, environment):
    """veRL 0.8 serializes Ray runtime_env without resolving OmegaConf nodes."""
    try:
        from scripts.check_grpo_config import compose_training_config
    except ModuleNotFoundError:
        from check_grpo_config import compose_training_config
    from omegaconf import OmegaConf
    before = {key: os.environ.get(key) for key in environment}
    try:
        os.environ.update(environment)
        config = compose_training_config(command[5:])
        values = OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    if not isinstance(values, dict) or any("${" in str(value) for value in values.values()):
        raise ValueError("Ray worker environment has unresolved expressions")
    literals = {key: str(value) for key, value in values.items()}
    overrides = ["++ray_kwargs.ray_init.runtime_env.env_vars." + key + "=" + json.dumps(value, ensure_ascii=False)
                 for key, value in literals.items()]
    return [*command, *overrides], literals


def main() -> None:
    args = parse_args()
    command, environment, blockers = plan_command(args)
    audit = {
        "command": command,
        "model": environment["GRPO_MODEL_PATH"],
        "train_data": environment["GRPO_TRAIN_FILE"],
        "val_data": environment["GRPO_VAL_FILE"],
        "env_url": environment["SHOPSIM_BASE_URL"],
        "output": environment["GRPO_OUTPUT_DIR"],
        "logger": args.logger,
        "config": str(args.config.resolve()),
        "model_revision": args.model_revision or "UNRESOLVED",
        "mode": "smoke" if args.smoke else "train",
        "required_optimizer_updates": args.required_updates or (2 if args.smoke else 1),
        "profile": resolve_profile(args.profile),
        "profile_config_sha256": sha256(PROFILE_CONFIG),
        "validation": {"model": "NOT_RUN", "gpu": "NOT_RUN"},
        "execution_blockers": blockers,
    }
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    if args.check_config:
        raise SystemExit(subprocess.call([sys.executable, str(ROOT / "scripts/check_grpo_config.py"),
                                          *command[5:]], cwd=ROOT, env=environment))
    if blockers:
        raise SystemExit("GRPO execution blocked:\n- " + "\n- ".join(blockers))
    command, worker_environment = literal_ray_environment(command, environment)
    record = RunRecord(stage="grpo-smoke" if args.smoke else "grpo-train",
                       output_root=ROOT / "outputs/runs",
                       config={"model": environment["GRPO_MODEL_PATH"], "seed": "UNRESOLVED_UNTIL_CONFIG_COMPOSED",
                               "model_revision": args.model_revision,
                               "train_data": environment["GRPO_TRAIN_FILE"],
                               "train_sha256": sha256(Path(environment["GRPO_TRAIN_FILE"])),
                               "validation_data": environment["GRPO_VAL_FILE"],
                               "validation_sha256": sha256(Path(environment["GRPO_VAL_FILE"])),
                               "config": str(args.config), "config_sha256": sha256(args.config),
                               "profile": resolve_profile(args.profile),
                               "profile_config_sha256": sha256(PROFILE_CONFIG),
                               "output": environment["GRPO_OUTPUT_DIR"], "command": command,
                               "required_optimizer_updates": args.required_updates or (2 if args.smoke else 1),
                               "ray_worker_environment_sha256": hashlib.sha256(json.dumps(worker_environment, sort_keys=True).encode()).hexdigest()})
    Path(environment["GRPO_OUTPUT_DIR"]).mkdir(parents=True, exist_ok=True)
    preflight = [
        sys.executable,
        str(ROOT / "scripts/check_grpo_runtime.py"),
        *command[5:],
    ]
    record.run(preflight, cwd=ROOT, env=environment, name="verl-preflight", timeout_seconds=180)
    record.run(command, cwd=ROOT, env=environment, name="verl-train", timeout_seconds=args.timeout_seconds)
    diagnostics = Path(environment["SHOPPING_GRPO_DIAGNOSTICS_PATH"])
    if not diagnostics.is_file():
        record.transition("FAILED", failure="GRPO diagnostics missing after trainer exit")
        raise SystemExit("GRPO diagnostics missing after trainer exit")
    events = [json.loads(line).get("event") for line in diagnostics.read_text(encoding="utf-8").splitlines()]
    required_updates = args.required_updates or (2 if args.smoke else 1)
    actual_updates = events.count("optimizer_step")
    if actual_updates < required_updates or args.required_updates is not None and actual_updates != required_updates:
        record.transition("FAILED", failure=f"expected {required_updates} effective optimizer_step events, got {actual_updates}")
        raise SystemExit(f"expected {required_updates} effective optimizer_step events, got {actual_updates}")
    record.artifact("training_diagnostics", diagnostics)
    record.data['config']['actual_optimizer_updates'] = actual_updates
    record.transition("SUCCEEDED")


if __name__ == "__main__":
    main()

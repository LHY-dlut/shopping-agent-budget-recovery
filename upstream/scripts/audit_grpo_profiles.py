#!/usr/bin/env python3
"""Synthetic four-arm reward/config/sampling/aggregation integration; no model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from scripts.run_control import RunRecord, sha256
    from scripts.train_grpo import parse_args as parse_grpo, plan_command
    from scripts.offline_orchestration_smoke import fixture_trajectory
except ModuleNotFoundError:
    from run_control import RunRecord, sha256
    from train_grpo import parse_args as parse_grpo, plan_command
    from offline_orchestration_smoke import fixture_trajectory
from shopping_grpo.training.grpo.adapter.runtime import reward_breakdown
from shopping_grpo.training.grpo.dynamic_sampling import extract_shopping_group_signals, select_reward_varying_groups
from shopping_grpo.training.grpo.profiles import PROFILE_CONFIG, PROFILE_MODEL_LABELS, PROFILE_NAMES, resolve_profile
from shopping_grpo.training.grpo.reward_profiles import apply_training_reward_profile

LABELS = PROFILE_MODEL_LABELS


def fixture_state(kind, attempts):
    raw = {"gold_purchase": 1, "valid_alternative_purchase": .55,
           "partial_alternative_purchase": .25, "wrong_purchase": -.85, "timeout": 0}[kind]
    return {"reward_version": "shopsimulator-reward-v3", "reward_type": kind,
            "reward_valid": kind != "timeout", "done": kind != "timeout",
            "terminal_result": {"done": kind != "timeout", "over": kind != "timeout"},
            "final_reward": raw, "action_attempt_count": attempts,
            "error": "timeout" if kind == "timeout" else None,
            "infrastructure_invalid": kind == "timeout"}


def shape(item, profile):
    return apply_training_reward_profile(reward_breakdown(item), item,
                    profile=profile["reward_profile"], **profile["reward_parameters"])


def worker(config_path: Path, directory: Path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("synthetic") is not True:
        raise ValueError("audit worker accepts synthetic fixtures only")
    directory.mkdir(parents=True, exist_ok=False)
    report = {"synthetic": True, "validation_level": "CPU", "profiles": {},
              "model_validation": "NOT_RUN", "gpu_validation": "NOT_RUN",
              "real_hydra_composition": "NOT_RUN", "judge": "not_judged"}
    for name in config["profiles"]:
        profile = resolve_profile(name)
        command, env, blockers = plan_command(parse_grpo(["--profile", name, "--dry-run"]))
        records = []
        for task in config["tasks"]:
            item = fixture_state(task["outcome"], task["attempts"])
            reward = shape(item, profile)
            trajectory = fixture_trajectory(task["task_id"], task["outcome"])
            trajectory.update({"final_reward": item["final_reward"], "action_attempts": task["attempts"],
                               "infrastructure_invalid": item["infrastructure_invalid"],
                               "training_diagnostics": reward})
            trajectory["terminal_result"]["reward_detail"]["terminal_utility"] = reward["terminal_utility"]
            trajectory["terminal_result"]["reward_detail"]["purchase_success"] = bool(reward["purchase_success"])
            records.append(trajectory)
        path = directory / f"{name}.jsonl"
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
        infos = [{"infrastructure_invalid": False, "reward": shape(fixture_state("gold_purchase", n), profile)}
                 for n in (20, 21, 25, 30)]
        scores, success, invalid, reasons = extract_shopping_group_signals(infos)
        indices, _ = select_reward_varying_groups(["synthetic-gold"] * 4, scores,
                        terminal_utilities=scores, purchase_success=success,
                        sampling_invalid=invalid, sampling_invalid_reasons=reasons)
        expected_indices = [] if profile["reward_profile"] == "terminal_v3" else list(range(4))
        if indices != expected_indices:
            raise ValueError(f"synthetic group selection mismatch: {name}")
        report["profiles"][name] = {"profile": profile, "command": command,
                                  "model": env["GRPO_MODEL_PATH"], "train_data": env["GRPO_TRAIN_FILE"],
                                  "execution_blockers": blockers, "synthetic_group_scores": scores,
                                  "kept_indices": indices, "trajectory_path": str(path)}
    (directory / "profile_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"synthetic": True, "profiles_checked": len(report["profiles"])}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.config or not args.directory:
            parser.error("worker requires config and directory")
        if not args.directory.resolve().is_relative_to((ROOT / "outputs/fixtures").resolve()):
            raise ValueError("synthetic profile artifacts must stay under outputs/fixtures")
        worker(args.config, args.directory)
        return
    record = RunRecord(stage="offline-grpo-profiles", output_root=ROOT / "outputs/fixtures/runs",
                       synthetic=True, validation_level="CPU",
                       config={"profiles": PROFILE_NAMES, "profile_config_sha256": sha256(PROFILE_CONFIG),
                               "model_revision": "UNRESOLVED", "gpu_validation": "NOT_RUN"})
    directory = record.directory
    config = {"synthetic": True, "profiles": PROFILE_NAMES, "tasks": [
        {"task_id": 101, "outcome": "gold_purchase", "attempts": 20},
        {"task_id": 102, "outcome": "gold_purchase", "attempts": 35},
        {"task_id": 103, "outcome": "wrong_purchase", "attempts": 5},
        {"task_id": 104, "outcome": "partial_alternative_purchase", "attempts": 25},
        {"task_id": 105, "outcome": "valid_alternative_purchase", "attempts": 30},
        {"task_id": 106, "outcome": "timeout", "attempts": 2}]}
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    tasks_path = directory / "tasks.jsonl"
    tasks_path.write_text(''.join(json.dumps({"task_id": item["task_id"]}) + "\n" for item in config["tasks"]), encoding="utf-8")
    arms = directory / "arms"
    record.run([sys.executable, str(Path(__file__).resolve()), "--worker", "--config", str(config_path),
                "--directory", str(arms)], name="fake-profile-actor")
    command = [sys.executable, str(ROOT / "scripts/aggregate_offline.py"), "--tasks", str(tasks_path),
               "--output-dir", str(directory / "aggregate"), "--synthetic"]
    for name, label in LABELS.items():
        command.extend(("--run", f"{label}={arms / (name + '.jsonl')}"))
    record.run(command, name="aggregate-profiles")
    summary_path = directory / "aggregate/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["expected_tasks"] != 6 or len(summary["models"]) != 4 or len(summary["pairwise"]) != 6:
        record.transition("FAILED", failure="synthetic paired denominator mismatch")
        raise SystemExit("synthetic paired denominator mismatch")
    for key, path in (("config", config_path), ("tasks", tasks_path), ("profile_checks", arms / "profile_checks.json"),
                      ("summary", summary_path), ("per_task", directory / "aggregate/per_task.jsonl")):
        record.artifact(key, path)
    record.transition("SUCCEEDED")
    print(json.dumps({"fixture_run": str(directory), "status": "SUCCEEDED", "synthetic": True,
                      "validation_level": "CPU", "profiles": 4, "tasks_per_profile": 6,
                      "training_effect": "NOT_RUN", "summary_sha256": sha256(summary_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

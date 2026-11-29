#!/usr/bin/env python3
"""One read-only view of SFT -> merge -> GRPO -> export -> evaluation inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from scripts.run_sft_curriculum import build_stage_commands
    from scripts.train_grpo import DEFAULT_CONFIG, DEFAULT_MODEL, DEFAULT_TRAIN_DATA, DEFAULT_VAL_DATA, plan_command
    from scripts.export_grpo import build_plan as export_plan
except ModuleNotFoundError:
    from run_sft_curriculum import build_stage_commands
    from train_grpo import DEFAULT_CONFIG, DEFAULT_MODEL, DEFAULT_TRAIN_DATA, DEFAULT_VAL_DATA, plan_command
    from export_grpo import build_plan as export_plan

ROOT = Path(__file__).resolve().parents[1]
from shopping_grpo.training.grpo.profiles import PROFILE_MODEL_LABELS


def build_plan(*, smoke=False, base_revision=None, task_manifest=None, profile="baseline") -> dict:
    manifest_path = ROOT / "data/sft_curriculum/manifest.json"
    source = ROOT / "data/sft_pure_v4/all.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_root = ROOT / ("outputs/smoke/sft-curriculum" if smoke else "outputs/models/sft-curriculum")
    sft = build_stage_commands(manifest, manifest_path=manifest_path, source=source,
                               base_model="Qwen/Qwen3.5-2B", output_root=output_root,
                               python=sys.executable, stop_after_stage="a" if smoke else "c",
                               base_revision=base_revision, smoke=smoke)
    merged = DEFAULT_MODEL
    suffix = "grpo" if profile == "baseline" else f"grpo-{profile}"
    grpo_output = ROOT / "outputs" / ("smoke" if smoke else "models") / suffix
    args = argparse.Namespace(model=merged, train_data=DEFAULT_TRAIN_DATA,
                              val_data=DEFAULT_VAL_DATA, env_url="http://127.0.0.1:5700",
                              output=grpo_output, logger="console", experiment_name="shopping-agent-grpo",
                              config=DEFAULT_CONFIG, smoke=smoke, model_revision=base_revision,
                              hydra_overrides=[], profile=profile)
    grpo_argv, grpo_env, grpo_blockers = plan_command(args)
    actor = grpo_output / "global_step_<selected>/actor"
    exported = ROOT / "outputs" / ("smoke" if smoke else "models") / f"{suffix}-merged"
    evaluation_tasks = Path(task_manifest or ROOT / "data/development/tasks.jsonl")
    return {
        "status": "PLANNED", "validation_level": "STATIC", "mode": "smoke" if smoke else "formal",
        "model_revision": base_revision or "UNRESOLVED", "sft_source": str(source),
        "sft_manifest": str(manifest_path),
        "sft_stages": [{"stage": item["stage"], "train_argv": item["train"],
                        "merge_argv": None if smoke else item["merge"]} for item in sft],
        "sft_merged_for_grpo": str(merged),
        "grpo": {"argv": grpo_argv, "model": grpo_env["GRPO_MODEL_PATH"],
                 "profile": profile,
                 "train_data": grpo_env["GRPO_TRAIN_FILE"], "validation_data": grpo_env["GRPO_VAL_FILE"],
                 "output": grpo_env["GRPO_OUTPUT_DIR"], "diagnostics": grpo_env["SHOPPING_GRPO_DIAGNOSTICS_PATH"],
                 "execution_blockers": grpo_blockers},
        "export": export_plan(actor, exported),
        "evaluation": {"task_manifest": str(evaluation_tasks),
                       "purpose": "final" if evaluation_tasks.resolve() == (ROOT / "data/evaluation/tasks.jsonl").resolve() else "development/custom",
                       "actor_entry": str(ROOT / "scripts/evaluate_shop_benchmark.py"),
                       "aggregation_entry": str(ROOT / "scripts/aggregate_offline.py"),
                       "model_variants": ["base", "sft", PROFILE_MODEL_LABELS[profile]],
                       "execution_status": "NOT_RUN"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--base-revision")
    from shopping_grpo.training.grpo.profiles import PROFILE_NAMES
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="baseline")
    parser.add_argument("--task-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = build_plan(smoke=args.smoke, base_revision=args.base_revision,
                      task_manifest=args.task_manifest, profile=args.profile)
    payload = json.dumps(plan, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()

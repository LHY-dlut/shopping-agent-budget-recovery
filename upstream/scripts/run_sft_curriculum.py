#!/usr/bin/env python3
"""Run the fixed Pure V4 SFT curriculum with existing train/merge scripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path

try:
    from scripts.run_control import RunRecord, sha256
except ModuleNotFoundError:
    from run_control import RunRecord, sha256


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("a", "b", "c")


def build_stage_commands(
    manifest,
    *,
    manifest_path,
    source,
    base_model,
    output_root,
    python,
    start_stage="a",
    stop_after_stage="c",
    swanlab=False,
    swanlab_project="shopping-grpo-sft-curriculum",
    qlora=False,
    liger_kernel=False,
    resume_from_checkpoint=None,
    base_revision=None,
    smoke=False,
    max_length=None,
    smoke_train_count=4,
):
    max_length = max_length if max_length is not None else (2048 if smoke else 24576)
    if max_length < 1 or smoke_train_count < 1:
        raise ValueError("max length and smoke train count must be positive")
    start = STAGES.index(start_stage)
    stop = STAGES.index(stop_after_stage)
    if stop < start:
        raise ValueError("--stop-after-stage must be at or after --start-stage")

    commands = []
    for index, stage in enumerate(STAGES[start : stop + 1]):
        stage_config = manifest["stages"][stage]
        stage_root = Path(output_root) / f"stage-{stage}"
        model = (
            base_model
            if stage == "a"
            else str(Path(output_root) / f"stage-{STAGES[STAGES.index(stage) - 1]}" / "merged")
        )
        train = [
            str(python),
            str(ROOT / "scripts/train_lora_sft.py"),
            "--model",
            str(model),
            "--train",
            str(source),
            "--validation",
            str(source),
            "--curriculum-manifest",
            str(manifest_path),
            "--curriculum-stage",
            stage,
            "--output",
            str(stage_root / "adapter"),
            "--epochs",
            str(stage_config["epochs"]),
            "--learning-rate",
            str(stage_config["learning_rate"]),
            "--max-length",
            str(max_length),
            "--dtype",
            "bf16",
            "--attention-implementation",
            "sdpa",
            "--gradient-checkpointing",
            "--swanlab-run-name",
            f"pure-v4-stage-{stage}",
        ]
        if swanlab:
            train.extend(["--swanlab", "--swanlab-project", swanlab_project])
        if qlora:
            train.append("--qlora")
        if liger_kernel:
            train.append("--liger-kernel")
        if index == 0 and resume_from_checkpoint:
            train.extend(["--resume-from-checkpoint", str(resume_from_checkpoint)])
        if stage == "a" and base_revision:
            train.extend(["--revision", str(base_revision)])
        if smoke:
            train.extend(["--max-steps", "2", "--logging-steps", "1",
                          "--capture-initial-adapter", "--swanlab-mode", "local",
                          "--train-count", str(smoke_train_count), "--gradient-accumulation-steps", "1",
                          "--skip-validation"])
        merge = [
            str(python),
            str(ROOT / "scripts/merge_lora_adapter.py"),
            "--base-model",
            str(model),
            "--adapter",
            str(stage_root / "adapter"),
            "--output",
            str(stage_root / "merged"),
            "--bf16",
        ]
        if stage == "a" and base_revision:
            merge.extend(["--revision", str(base_revision)])
        commands.append({"stage": stage, "train": train, "merge": merge})
    return commands


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
    parser.add_argument(
        "--source", type=Path, default=ROOT / "data/sft_pure_v4/all.jsonl"
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/sft_curriculum/manifest.json"
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "outputs/models/sft-curriculum"
    )
    parser.add_argument("--start-stage", choices=STAGES, default="a")
    parser.add_argument("--stop-after-stage", choices=STAGES, default="c")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--swanlab-project", default="shopping-grpo-sft-curriculum")
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--liger-kernel", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--base-revision", help="pinned Qwen base commit; required for execution")
    parser.add_argument("--smoke", action="store_true", help="stage-A two-step smoke without merge")
    parser.add_argument("--max-length", type=int, help="formal default 24576; smoke default 2048; reject whole overlong rows")
    parser.add_argument("--smoke-train-count", type=int, default=4, help="select up to this many complete fitting train rows")
    parser.add_argument("--timeout-seconds", type=float, help="per-command deadline; smoke default 600 seconds")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.timeout_seconds is not None and (not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0):
        raise SystemExit("--timeout-seconds must be positive")
    args.max_length = args.max_length if args.max_length is not None else (2048 if args.smoke else 24576)
    if args.smoke and args.timeout_seconds is None:
        args.timeout_seconds = 600
    if args.smoke:
        if args.start_stage != "a" or args.stop_after_stage != "c":
            raise SystemExit("--smoke uses stage A only; omit stage selectors")
        args.stop_after_stage = "a"
        if args.output_root == ROOT / "outputs/models/sft-curriculum":
            args.output_root = ROOT / "outputs/smoke/sft-curriculum"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "shopping-sft-curriculum-v1":
        raise SystemExit("不支持的课程清单 schema_version")
    source_sha = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if source_sha != manifest.get("source", {}).get("sha256"):
        raise SystemExit("Pure V4 数据与课程清单 SHA256 不一致；请先重新生成并审查清单")
    try:
        commands = build_stage_commands(
            manifest,
            manifest_path=args.manifest,
            source=args.source,
            base_model=args.base_model,
            output_root=args.output_root,
            python=sys.executable,
            start_stage=args.start_stage,
            stop_after_stage=args.stop_after_stage,
            swanlab=args.swanlab,
            swanlab_project=args.swanlab_project,
            qlora=args.qlora,
            liger_kernel=args.liger_kernel,
            resume_from_checkpoint=args.resume_from_checkpoint,
            base_revision=args.base_revision,
            smoke=args.smoke,
            max_length=args.max_length,
            smoke_train_count=args.smoke_train_count,
        )
    except (KeyError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    if not args.dry_run:
        if not args.base_revision or not re.fullmatch(r"[0-9a-fA-F]{40}", args.base_revision):
            raise SystemExit("SFT execution blocked: pass --base-revision as a pinned 40-hex commit")
        if args.smoke:
            try:
                from scripts.model_artifacts import local_model_info
            except ModuleNotFoundError:
                from model_artifacts import local_model_info
            model_info = local_model_info(args.base_model, args.base_revision, require_weights=True)
            if model_info["execution_blockers"]:
                raise SystemExit("SFT smoke blocked: " + "; ".join(model_info["execution_blockers"]))
        if platform.system() != "Linux":
            raise SystemExit("SFT execution requires the reviewed Linux/CUDA environment")
        try:
            import torch
        except ImportError as exc:
            raise SystemExit("SFT execution requires installed torch") from exc
        if not torch.cuda.is_available():
            raise SystemExit("SFT execution requires CUDA")
        if args.resume_from_checkpoint:
            checkpoint = args.resume_from_checkpoint.resolve()
            if not checkpoint.is_dir() or not (checkpoint / "trainer_state.json").is_file():
                raise SystemExit("full SFT resume requires a checkpoint with trainer_state.json")
        for item in commands:
            stage_root = args.output_root / f"stage-{item['stage']}"
            adapter = stage_root / "adapter"
            merged = stage_root / "merged"
            if adapter.exists() and any(adapter.iterdir()) and not args.resume_from_checkpoint:
                raise SystemExit(f"refusing to overwrite adapter: {adapter}")
            if merged.exists() and any(merged.iterdir()):
                raise SystemExit(f"refusing to overwrite merged model: {merged}")

    record = None
    if not args.dry_run:
        record = RunRecord(stage="sft-smoke" if args.smoke else "sft-curriculum",
                           output_root=ROOT / "outputs/runs",
                           config={"base_model": args.base_model, "base_revision": args.base_revision,
                                   "seed": 42, "subset_seed": 42,
                                   "max_length": args.max_length, "smoke_train_count": args.smoke_train_count if args.smoke else None,
                                   "timeout_seconds": args.timeout_seconds,
                                   "source": str(args.source), "source_sha256": source_sha,
                                   "manifest": str(args.manifest), "manifest_sha256": sha256(args.manifest),
                                   "output_root": str(args.output_root), "start_stage": args.start_stage,
                                   "stop_after_stage": args.stop_after_stage,
                                   "resume_from_checkpoint": str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None})

    for command in commands:
        print(f"\n[stage {command['stage'].upper()}] train")
        print(shlex.join(command["train"]))
        if not args.smoke:
            print(f"[stage {command['stage'].upper()}] merge")
            print(shlex.join(command["merge"]))
        if args.dry_run:
            continue
        merged = args.output_root / f"stage-{command['stage']}" / "merged"
        if merged.exists() and any(merged.iterdir()):
            raise SystemExit(f"拒绝覆盖已完成阶段：{merged}")
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"} if args.smoke else None
        record.run(command["train"], name=f"stage-{command['stage']}-train", timeout_seconds=args.timeout_seconds,
                   env=environment)
        adapter = args.output_root / f"stage-{command['stage']}" / "adapter"
        if not (adapter / "adapter_config.json").is_file() or not (adapter / "train_summary.json").is_file():
            record.transition("FAILED", failure=f"SFT adapter/summary missing: {adapter}")
            raise SystemExit(f"SFT adapter/summary missing: {adapter}")
        record.artifact(f"stage-{command['stage']}-summary", adapter / "train_summary.json")
        if not args.smoke:
            record.run(command["merge"], name=f"stage-{command['stage']}-merge", timeout_seconds=args.timeout_seconds)
            if not (merged / "config.json").is_file() or not (merged / "merge_manifest.json").is_file():
                record.transition("FAILED", failure=f"merged model/manifest missing: {merged}")
                raise SystemExit(f"merged model/manifest missing: {merged}")
            record.artifact(f"stage-{command['stage']}-merge-manifest", merged / "merge_manifest.json")
    if args.dry_run:
        print("PLANNED; no training, merge or GPU acceptance performed")
        return
    if args.smoke:
        record.transition("SUCCEEDED")
        print("SFT smoke adapter only; no model merge or GRPO input produced")
        return
    record.transition("SUCCEEDED")
    last_stage = commands[-1]["stage"]
    label = "最终 GRPO 起点" if last_stage == "c" else "本次最后阶段输出"
    print(f"\n{label}：{args.output_root / f'stage-{last_stage}/merged'}")


if __name__ == "__main__":
    main()

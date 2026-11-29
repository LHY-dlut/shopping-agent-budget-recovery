#!/usr/bin/env python3
"""Plan or execute the pinned veRL FSDP actor export."""

from __future__ import annotations

import argparse
import json
import hashlib
import sys
from pathlib import Path

try:
    from scripts.run_control import ROOT, RunRecord
except ModuleNotFoundError:
    from run_control import ROOT, RunRecord


def build_plan(checkpoint: Path, output: Path) -> dict:
    checkpoint = checkpoint.expanduser().resolve()
    output = output.expanduser().resolve()
    argv = [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
            "--local_dir", str(checkpoint), "--target_dir", str(output), "--trust-remote-code"]
    blockers = []
    if not checkpoint.is_dir() or not any(checkpoint.iterdir()):
        blockers.append(f"veRL actor checkpoint missing or empty: {checkpoint}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        blockers.append(f"export output must be new or empty: {output}")
    if not sys.platform.startswith("linux"):
        blockers.append("veRL export requires the reviewed Linux environment")
    return {"argv": argv, "checkpoint": str(checkpoint), "output": str(output),
            "execution_blockers": blockers}


def exact_adapter_targets(output: Path) -> dict:
    """Avoid short-name collisions such as Linear proj versus Conv3d patch_embed.proj."""
    directory = Path(output) / "lora_adapter"
    config_path, weights = directory / "adapter_config.json", directory / "adapter_model.safetensors"
    if not config_path.is_file() and not weights.is_file():
        return {"status": "NOT_APPLICABLE"}
    if not config_path.is_file() or not weights.is_file():
        raise ValueError("incomplete exported LoRA adapter")
    from safetensors import safe_open
    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
    left = {key.split(".lora_A.")[0] for key in keys if ".lora_A." in key}
    right = {key.split(".lora_B.")[0] for key in keys if ".lora_B." in key}
    if not left or left != right or any(not key.startswith("base_model.model.") for key in left):
        raise ValueError("cannot infer exact exported adapter module pairs")
    targets = sorted(key.removeprefix("base_model.model.") for key in left)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    with weights.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {"status": "UNCHANGED", "adapter_sha256": checksum, "target_modules": len(targets), "tensor_keys": len(keys)}
    if config.get("target_modules") != targets:
        backup = config_path.with_name("adapter_config.before-exact-targets.json")
        if backup.exists():
            raise ValueError("export target configuration backup already exists; inspect before overwriting")
        backup.write_bytes(config_path.read_bytes())
        config["target_modules"] = targets
        temporary = config_path.with_suffix(".preparing")
        temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(config_path)
        report["status"] = "EXACT_MODULE_TARGETS_WRITTEN"
    (directory / "exact-targets-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/models/grpo-merged")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = build_plan(args.checkpoint, args.output)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    if plan["execution_blockers"]:
        raise SystemExit("export blocked:\n- " + "\n- ".join(plan["execution_blockers"]))
    record = RunRecord(stage="grpo-export", output_root=ROOT / "outputs/runs", config=plan)
    record.run(plan["argv"], name="verl-export")
    output = Path(plan["output"])
    if not (output / "config.json").is_file() or not any(output.glob("*.safetensors")):
        record.transition("FAILED", failure="exported config or safetensors missing")
        raise SystemExit("exported config or safetensors missing")
    try:
        adapter_report = exact_adapter_targets(output)
    except Exception as exc:
        record.transition("FAILED", failure=f"exported LoRA configuration invalid: {exc}")
        raise
    record.data["config"]["adapter_export"] = adapter_report
    record.artifact("exported_config", output / "config.json")
    record.transition("SUCCEEDED")


if __name__ == "__main__":
    main()

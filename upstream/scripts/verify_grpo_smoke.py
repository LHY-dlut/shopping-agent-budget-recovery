#!/usr/bin/env python3
"""Inspect real veRL diagnostics and artifacts after an authorized GPU smoke."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from contextlib import ExitStack
import hashlib


def weight_inventory(directory: Path) -> dict:
    """Resolve HF/LoRA safetensors only; never deserialize pickled checkpoints."""
    if not directory.is_dir():
        raise ValueError(f"weight directory missing: {directory}")
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("empty safetensors weight map")
        paths = {}
        for key, name in mapping.items():
            path = (directory / name).resolve()
            if not path.is_relative_to(directory.resolve()) or path.suffix != ".safetensors" or not path.is_file():
                raise ValueError("invalid/missing safetensors shard in weight map")
            paths[key] = path
        return paths
    files = list(directory.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError("unindexed weights must contain exactly one safetensors file")
    from safetensors import safe_open
    with safe_open(str(files[0]), framework="pt", device="cpu") as handle:
        return {key: files[0].resolve() for key in handle.keys()}


def compare_weight_directories(initial: Path, updated: Path, *, chunk_rows: int = 64) -> dict:
    """Measure all floating weight deltas on CPU, a first-axis chunk at a time."""
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    if initial.resolve() == updated.resolve():
        raise ValueError("initial and updated weight directories must differ")
    from safetensors import safe_open
    import torch
    before, after = weight_inventory(initial), weight_inventory(updated)
    if not before or set(before) != set(after):
        raise ValueError("initial/updated tensor keys mismatch")
    squared_deltas, changed_tensors, compared_values = [], 0, 0
    with ExitStack() as stack:
        handles = {path: stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
                   for path in set(before.values()) | set(after.values())}
        for key in sorted(before):
            left, right = handles[before[key]], handles[after[key]]
            left_slice, right_slice = left.get_slice(key), right.get_slice(key)
            shape = left_slice.get_shape()
            if shape != right_slice.get_shape():
                raise ValueError(f"tensor shape mismatch: {key}")
            changed = False
            ranges = range(0, shape[0], chunk_rows) if shape else [None]
            for start in ranges:
                a = left.get_tensor(key) if start is None else left_slice[start:start + chunk_rows]
                b = right.get_tensor(key) if start is None else right_slice[start:start + chunk_rows]
                if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
                    raise ValueError(f"non-finite checkpoint tensor: {key}")
                if a.is_floating_point() != b.is_floating_point():
                    raise ValueError(f"tensor dtype category mismatch: {key}")
                if not a.is_floating_point():
                    if not torch.equal(a, b):
                        raise ValueError(f"non-floating checkpoint state changed: {key}")
                    continue
                difference = b.double() - a.double()
                changed = changed or bool(torch.count_nonzero(difference).item())
                squared_deltas.append(float(difference.square().sum().item()))
                compared_values += a.numel()
            changed_tensors += int(changed)
    delta = math.sqrt(math.fsum(squared_deltas))
    if not compared_values or not math.isfinite(delta) or delta <= 0:
        raise ValueError("checkpoint has no finite nonzero floating parameter delta")
    def fingerprint(path):
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()
    return {"status": "PASSED_PARAMETER_DELTA_ONLY", "parameter_delta_l2": delta,
            "changed_tensors": changed_tensors, "compared_values": compared_values,
            "initial_files_sha256": {path.relative_to(initial.resolve()).as_posix(): fingerprint(path) for path in set(before.values())},
            "updated_files_sha256": {path.relative_to(updated.resolve()).as_posix(): fingerprint(path) for path in set(after.values())},
            "measurement_device": "cpu", "chunk_rows": chunk_rows,
            "limitation": "Artifact change alone does not prove optimizer provenance, reload inference or rollout synchronization."}


def inspect(diagnostics: Path, checkpoint: Path | None = None, export: Path | None = None,
            initial_weights: Path | None = None, updated_weights: Path | None = None) -> dict:
    if not diagnostics.is_file():
        raise ValueError(f"training diagnostics missing: {diagnostics}")
    events = [json.loads(line) for line in diagnostics.read_text(encoding="utf-8").splitlines() if line]
    counts = Counter(event.get("event") for event in events)
    generation_events = [event for event in events if event.get("event") == "generation_batch"]
    groups = [group for event in generation_events for group in event.get("groups") or []]
    group_reasons = Counter(group.get("drop_reason") or "kept" for group in groups)
    rollout_records = [item for event in generation_events for item in event.get("rollouts") or []]
    sampling = {"generation_batches": len(generation_events), "skipped_updates": counts["skipped_update"],
                "groups_observed": len(groups), "group_drop_reason_counts": dict(group_reasons),
                "constant_reward_group_rate": group_reasons["constant_reward"] / len(groups) if groups else None,
                "sampling_invalid_group_rate": group_reasons["sampling_invalid"] / len(groups) if groups else None,
                "accepted_groups": sum(group.get("accepted") is True for group in groups),
                "rollout_reward_type_counts": dict(Counter(item.get("reward_type", "unknown") for item in rollout_records)),
                "scope": "Generation events only, to avoid recounting rollouts in optimizer events."}
    updates = [event for event in events if event.get("event") == "optimizer_step"]
    gradient_values = []
    for event in updates:
        for key, value in (event.get("metrics") or {}).items():
            if "grad_norm" in key.lower() and isinstance(value, (int, float)):
                gradient_values.append(float(value))
    checkpoint_exists = checkpoint is not None and checkpoint.is_dir() and any(checkpoint.iterdir())
    export_exists = export is not None and (export / "config.json").is_file() and any(export.glob("*.safetensors"))
    checks = {
        "effective_optimizer_updates": len(updates) > 0,
        "finite_positive_gradient_logged": bool(gradient_values) and all(math.isfinite(v) and v > 0 for v in gradient_values),
        "checkpoint_present": bool(checkpoint_exists),
        "export_present": bool(export_exists),
    }
    if (initial_weights is None) != (updated_weights is None):
        raise ValueError("initial and updated weights must be supplied together")
    delta = compare_weight_directories(initial_weights, updated_weights) if initial_weights is not None else None
    return {"status": "PARTIAL_ARTIFACT_CHECKS_PASSED" if all(checks.values()) else "INCOMPLETE",
            "event_counts": dict(counts), "optimizer_steps": len(updates),
            "sampling_diagnostics": sampling,
            "gradient_norms": gradient_values, "checks": checks,
            "parameter_delta": delta, "checkpoint_reload_inference": "NOT_RUN", "rollout_weight_sync": "NOT_RUN",
            "gpu_acceptance": "NOT_RUN",
            "note": "Partial artifact/gradient checks are not complete GPU acceptance; live reload and synchronization evidence remain required."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial-weights", type=Path, help="original HF/LoRA safetensors directory; CPU artifact comparison")
    parser.add_argument("--updated-weights", type=Path, help="updated exported HF/LoRA directory")
    args = parser.parse_args()
    report = inspect(args.diagnostics, args.checkpoint, args.export, args.initial_weights, args.updated_weights)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if report["status"] != "PARTIAL_ARTIFACT_CHECKS_PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

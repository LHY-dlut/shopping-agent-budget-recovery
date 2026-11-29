#!/usr/bin/env python3
"""Export real pre-tokenized SFT samples for scripts/memory_ladder.py.

The samples are built with the project's own SFT builder (same processor/chat template,
tools, enable_thinking=false, whole-row rejection), so the ladder measures the same model
inputs as training. Every selected sample's total token count is cross-checked against the
stage-B real-tokenizer profile; a mismatch fails the export instead of silently drifting.

Output JSONL: one object per line: {"task_id", "input_ids", "labels", "total_tokens",
"supervised_tokens"}. Sidecar <output>.meta.json records source/profile hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from shopping_grpo.training.sft.dataset import inspect_supervised_example  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--revision", default=None, help="optional 40-hex revision metadata")
    parser.add_argument("--token-profile", type=Path, required=True,
                        help="stage-B token_per_task.jsonl from the real tokenizer profile")
    parser.add_argument("--source", type=Path, default=ROOT / "data/sft_pure_v4/all.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/sft_curriculum/manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/diagnostics/ladder_samples.jsonl")
    parser.add_argument("--max-length", type=int, default=24576)
    return parser.parse_args(argv)


def profile_lengths(path: Path) -> dict[int, int]:
    lengths: dict[int, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id, total = row.get("task_id"), row.get("total_tokens")
        if task_id is None or total is None:
            continue
        if row.get("status") == "REJECTED" and row.get("reason") in {"template_error", "no_supervised_tokens"}:
            continue
        lengths[int(task_id)] = int(total)
    return lengths


def train_ids(manifest_path: Path) -> set[int]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids: set[int] = set()
    for bucket in manifest["buckets"].values():
        ids.update(int(task_id) for task_id in bucket["train_task_ids"])
    return ids


def percentile(sorted_values: list[int], q: float) -> float:
    """Linear interpolation at (n-1)*q, matching profile_reproduction_data.distribution()."""
    if not sorted_values:
        raise ValueError("empty sample")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def profile_percentiles(profile_path: Path) -> dict[str, float] | None:
    """Prefer the profile's own published train-group p50/p95/p99 (identical method)."""
    summary_path = profile_path.parent / "token_summary.json"
    if not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    group = (summary.get("groups") or {}).get("train") or {}
    full = group.get("full_tokens") or {}
    if not all(isinstance(full.get(key), (int, float)) for key in ("p50", "p95", "p99")):
        return None
    return {"p50": full["p50"], "p95": full["p95"], "p99": full["p99"],
            "source": str(summary_path)}


def main(argv=None) -> int:
    args = parse_args(argv)
    lengths = profile_lengths(args.token_profile)
    keep_ids = train_ids(args.manifest)
    available = sorted(
        (length, task_id) for task_id, length in lengths.items() if task_id in keep_ids and length <= args.max_length
    )
    if len(available) < 5:
        raise SystemExit(f"not enough train samples <= {args.max_length}: {len(available)}")
    ordered_lengths = [length for length, _ in available]
    published = profile_percentiles(args.token_profile)
    if published:
        p50, p95, p99 = int(round(published["p50"])), int(round(published["p95"])), int(round(published["p99"]))
        percentile_source = published["source"]
    else:
        p50, p95, p99 = (int(round(percentile(ordered_lengths, q))) for q in (0.50, 0.95, 0.99))
        percentile_source = "computed from token_per_task (train, <= max_length)"
    targets = {
        "shortest": int(ordered_lengths[0]),
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max_fit": int(ordered_lengths[-1]),
    }
    pairs = list(available)  # (length, task_id) sorted by length
    chosen: dict[str, int] = {}
    chosen_lengths: dict[str, int] = {}
    used_ids: set[int] = set()
    for label, target in targets.items():
        candidates = [(abs(length - target), length, task_id)
                      for length, task_id in pairs if task_id not in used_ids]
        if not candidates:
            raise SystemExit(f"no unused sample available for {label}")
        _, length, task_id = min(candidates)
        chosen[label] = task_id
        chosen_lengths[label] = length
        used_ids.add(task_id)

    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {int(row["task_id"]): row for row in rows}
    missing = [task_id for task_id in chosen.values() if task_id not in by_id]
    if missing:
        raise SystemExit(f"selected task IDs missing from source: {missing}")

    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    from shopping_grpo.training.sft.preprocessing import load_preprocessing_components

    tokenizer, processor, multimodal = load_preprocessing_components(
        str(args.model_dir), AutoConfig, AutoTokenizer, AutoProcessor,
        revision=args.revision, local_files_only=True,
    )
    print(f"[tokenizer] multimodal={multimodal} processor={type(processor).__name__}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with args.output.open("w", encoding="utf-8") as handle:
        for label, task_id in chosen.items():
            row = by_id[task_id]
            inspected = inspect_supervised_example(
                row["messages"], row.get("tools") or [], tokenizer,
                args.max_length, processor,
            )
            if inspected["status"] != "KEPT" or inspected["example"] is None:
                raise SystemExit(
                    f"task {task_id} ({label}) rejected by builder: {inspected['status']} {inspected['reason']}"
                )
            total = int(inspected["total_tokens"])
            expected = lengths[task_id]
            if total != expected:
                raise SystemExit(
                    f"task {task_id} ({label}) token drift: builder={total} profile={expected}"
                )
            example = inspected["example"]
            record = {
                "task_id": task_id,
                "selection": label,
                "total_tokens": total,
                "supervised_tokens": int(inspected["supervised_tokens"]),
                "input_ids": example["input_ids"],
                "labels": example["labels"],
            }
            records.append({key: record[key] for key in
                            ("task_id", "selection", "total_tokens", "supervised_tokens")})
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    meta = {
        "model_dir": str(args.model_dir),
        "revision": args.revision,
        "max_length": args.max_length,
        "token_profile": str(args.token_profile),
        "token_profile_sha256": sha256_file(args.token_profile),
        "source": str(args.source),
        "source_sha256": sha256_file(args.source),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "percentile_source": percentile_source,
        "selection_targets": targets,
        "selected_lengths": chosen_lengths,
        "selected": records,
        "output_sha256": sha256_file(args.output),
    }
    meta_path = args.output.with_suffix(args.output.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "meta": str(meta_path), "records": records,
                      "output_sha256": meta["output_sha256"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
